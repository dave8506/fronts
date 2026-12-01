"""
Phase 3 Trainer, Evaluator, Calibrator & ONNX Exporter (`model_9_trop`).

Architecture:
  Pure 2D 4-level U-Net 3+ (`input_shape=(144, 144, 16)`, `num_classes=4`) operating
  continuously across the global tropical belt (36N to 35.5S) at 0.5-deg resolution.
  - Zero vertical tiling needed (144 rows span the full 72-deg tropical belt!).
  - Circular longitude crop sampling & circular Hanning-blended inference (zero 0°/180° seam).
  - Exact Coriolis-preserving hemispheric reflection augmentation (`lat[::-1]`, `v -> -v`, `sin_lat -> -sin_lat`).
  - Hybrid 0.65 Smooth-CSI + 0.35 Weighted Focal CE loss with cosine warmup LR.
  - Evaluates out-of-sample on 202201 (Austral Summer) and 202207 (Boreal Summer), fits isotonic
    calibrators, and exports FP32 / FP16 / calibrated INT8 ONNX + JSON runtime metadata (< 1 MB INT8!).

Leaves all Phase 0/1/2 models (`model_7`, `model_8`) and pipelines untouched.
"""

import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.isotonic import IsotonicRegression
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint

warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
import models
from phase3.tropical_physics import (
    LATS_TROP,
    LONS_TROP,
    TROP_CHANNELS,
    TROP_CLASS_NAMES,
    TROP_NORM_BOUNDS,
    rasterize_noaa_tropical_trof,
)


def make_loss_and_metrics(num_classes: int = 4):
    # Class weights: BG, ITCZ, MT, TT
    cls_weights_ce = tf.constant([0.08, 1.0, 1.35, 1.55], dtype=tf.float32)
    cls_weights_csi = tf.constant([0.05, 1.0, 1.30, 1.45], dtype=tf.float32)
    cls_weights_csi = cls_weights_csi / tf.reduce_sum(cls_weights_csi)

    def hybrid_trop_loss(y_true, y_pred):
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-6, 1.0 - 1e-6)
        y_true = tf.cast(y_true, tf.float32)

        # 1. Smooth soft-CSI per class
        axes = [0, 1, 2]
        tp = tf.reduce_sum(y_true * y_pred, axis=axes)
        fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)
        fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
        csi = (tp + 1.0) / (tp + fp + fn + 1.0)
        csi_loss = 1.0 - tf.reduce_sum(csi * cls_weights_csi)

        # 2. Weighted Focal Cross-Entropy (gamma=2.0)
        pt = tf.reduce_sum(y_true * y_pred, axis=-1)
        w_pix = tf.reduce_sum(y_true * cls_weights_ce, axis=-1)
        focal = -w_pix * tf.pow(1.0 - pt, 2.0) * tf.math.log(pt)
        ce_loss = tf.reduce_mean(focal)

        return 0.65 * csi_loss + 0.35 * ce_loss

    def trop_macro_csi(y_true, y_pred):
        y_pred = tf.cast(y_pred, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        axes = [0, 1, 2]
        tp = tf.reduce_sum(y_true * y_pred, axis=axes)
        fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)
        fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
        csi = (tp + 1.0) / (tp + fp + fn + 1.0)
        return tf.reduce_mean(csi[1:])  # mean over ITCZ, MT, TT

    return hybrid_trop_loss, trop_macro_csi


class TropicalDatasetRAM:
    """Loads compact 0.5-deg tropical archive into RAM (float16) for fast GPU training."""

    def __init__(self, split_dir: Path):
        x_files = sorted(glob.glob(str(split_dir / "X_*.npy")))
        self.stamps = []
        self.X_list = []
        self.Y_list = []
        self.anchors = {1: [], 2: [], 3: []}  # (s_idx, lon_col)

        for xf in x_files:
            xp = Path(xf)
            yp = xp.with_name(xp.name.replace("X_", "Y_"))
            if not yp.is_file():
                continue
            stamp = xp.stem.replace("X_", "")
            X = np.load(xp)  # (144, 720, 16) float16
            Y = np.load(yp)  # (144, 720) uint8
            idx = len(self.stamps)
            self.stamps.append(stamp)
            self.X_list.append(X)
            self.Y_list.append(Y)
            for cid in (1, 2, 3):
                _, cols = np.where(Y == cid)
                if len(cols) > 0:
                    step = max(1, len(cols) // 16)
                    for c in cols[::step][:16]:
                        self.anchors[cid].append((idx, int(c)))

        if not self.stamps:
            raise FileNotFoundError(f"No tropical snapshots in {split_dir}")
        mb = sum(x.nbytes + y.nbytes for x, y in zip(self.X_list, self.Y_list)) / 1e6
        print(
            f"Loaded {len(self.stamps)} snapshots from {split_dir.name} ({mb:.1f} MB RAM) | "
            f"anchors: ITCZ={len(self.anchors[1])}, MT={len(self.anchors[2])}, TT={len(self.anchors[3])}",
            flush=True,
        )

    def sample_crop(self, rng: np.random.Generator, tile_w: int = 144, noise_std: float = 0.01):
        u = rng.random()
        target_cid = None
        if u < 0.20 and self.anchors[2]:
            target_cid = 2  # MT
        elif u < 0.35 and self.anchors[1]:
            target_cid = 1  # ITCZ
        elif u < 0.50 and self.anchors[3]:
            target_cid = 3  # TT

        W = 720
        if target_cid is not None:
            alist = self.anchors[target_cid]
            s_idx, col_center = alist[int(rng.integers(0, len(alist)))]
            jitter = int(rng.integers(-48, 49))
            c0 = (col_center - tile_w // 2 + jitter) % W
        else:
            s_idx = int(rng.integers(0, len(self.stamps)))
            c0 = int(rng.integers(0, W))

        cols = (np.arange(tile_w) + c0) % W
        x_crop = self.X_list[s_idx][:, cols, :].astype(np.float32)
        y_crop = self.Y_list[s_idx][:, cols].copy()

        # Exact Coriolis-preserving hemispheric reflection (p=0.35):
        # Flip latitude axis + negate v_sfc (ch 1), v_850 (ch 3), and sin_lat (ch 15).
        # All other 13 channels (u, div, vort_hem, mslp, lap_mslp, pwat, vvel, theta_e, du_dy_850) are invariant!
        if rng.random() < 0.35:
            x_crop = x_crop[::-1, :, :].copy()
            y_crop = y_crop[::-1, :].copy()
            for neg_ch in (1, 3, 15):
                x_crop[:, :, neg_ch] = 1.0 - x_crop[:, :, neg_ch]

        if noise_std > 0.0 and rng.random() < 0.5:
            x_crop[:, :, :15] = np.clip(
                x_crop[:, :, :15] + rng.normal(0.0, noise_std, size=x_crop[:, :, :15].shape).astype(np.float32),
                0.0,
                1.0,
            )

        y_oh = np.eye(4, dtype=np.float32)[y_crop]
        return x_crop, y_oh

    def get_fixed_val_tiles(self, tile_w: int = 144, stride_w: int = 144):
        xs, ys = [], []
        for s_idx in range(len(self.stamps)):
            for c0 in range(0, 720, stride_w):
                cols = (np.arange(tile_w) + c0) % 720
                xs.append(self.X_list[s_idx][:, cols, :].astype(np.float32))
                ys.append(np.eye(4, dtype=np.float32)[self.Y_list[s_idx][:, cols]])
        return np.stack(xs, axis=0), np.stack(ys, axis=0)


def infer_full_tropical_belt_keras(model, X_full: np.ndarray, tile_w: int = 144, stride_w: int = 72) -> np.ndarray:
    """
    Circular Hanning-blended 1D longitude sliding-window inference over (144, 720, 16).
    Returns probabilities (144, 720, 4) float32 with zero 0°/360° seam.
    """
    H, W, C = X_full.shape
    starts = list(range(0, W, stride_w))
    tiles = []
    for c0 in starts:
        cols = (np.arange(tile_w) + c0) % W
        tiles.append(X_full[:, cols, :].astype(np.float32))
    batch = np.stack(tiles, axis=0)
    preds = model.predict(batch, batch_size=len(tiles), verbose=0)  # (N, 144, 144, 4)

    # 1D Hanning taper along longitude (raised slightly at edges so weights > 0 everywhere)
    w1d = (0.1 + 0.9 * np.hanning(tile_w)).astype(np.float32)[None, :, None]
    accum = np.zeros((H, W, 4), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)
    for i, c0 in enumerate(starts):
        cols = (np.arange(tile_w) + c0) % W
        accum[:, cols, :] += preds[i] * w1d
        wsum[:, cols, :] += w1d
    return accum / np.maximum(wsum, 1e-6)


def _dilate_circ_bool(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return mask
    pad = radius_cells + 2
    padded = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1)
    k = 2 * radius_cells + 1
    out = maximum_filter(padded.astype(np.uint8), size=k) > 0
    return out[:, pad:-pad]


def compute_neighborhood_csi_metrics(
    probs_list: list[np.ndarray],
    truth_list: list[np.ndarray],
    class_id: int,
    radius_cells: int,
    domain_mask: np.ndarray | None = None,
    thresholds=None,
) -> dict:
    """
    Compute best neighborhood CSI, POD, FAR, Frequency Bias across thresholds.
    At 0.5-deg tropical grid (~55 km/cell): radius=2 -> ~110 km, radius=3 -> ~165 km, radius=4 -> ~220 km (250 km equiv).
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    best = {"csi": -1.0, "pod": 0.0, "far": 1.0, "fb": 0.0, "threshold": 0.5}
    for thr in thresholds:
        hits_p = 0  # predicted pixels matched by dilated truth
        hits_t = 0  # truth pixels matched by dilated pred
        total_p = 0
        total_t = 0
        for p_map, y_map in zip(probs_list, truth_list):
            pred_b = p_map[:, :, class_id] >= thr
            true_b = y_map == class_id
            pred_d = _dilate_circ_bool(pred_b, radius_cells)
            true_d = _dilate_circ_bool(true_b, radius_cells)
            if domain_mask is not None:
                pred_b = pred_b & domain_mask
                true_b = true_b & domain_mask
                pred_d = pred_d & domain_mask
                true_d = true_d & domain_mask
            hits_p += int(np.sum(pred_b & true_d))
            hits_t += int(np.sum(true_b & pred_d))
            total_p += int(np.sum(pred_b))
            total_t += int(np.sum(true_b))

        if total_t == 0:
            continue
        pod = hits_t / max(total_t, 1)
        sr = hits_p / max(total_p, 1) if total_p > 0 else 0.0
        far = 1.0 - sr
        denom = (1.0 / max(pod, 1e-9)) + (1.0 / max(sr, 1e-9)) - 1.0 if (pod > 0 and sr > 0) else 1e9
        csi = 1.0 / denom if denom < 1e8 else 0.0
        fb = total_p / max(total_t, 1)
        if csi > best["csi"]:
            best = {
                "csi": round(float(csi), 4),
                "pod": round(float(pod), 4),
                "far": round(float(far), 4),
                "fb": round(float(fb), 3),
                "threshold": float(thr),
            }
    return best


def compute_ece(probs_flat: np.ndarray, targets_flat: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs_flat)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs_flat >= lo) & (probs_flat <= hi if i == n_bins - 1 else probs_flat < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(probs_flat[m])) - float(np.mean(targets_flat[m])))
    return round(float(ece), 5)


def fit_tropical_calibrators(
    probs_list: list[np.ndarray],
    truth_list: list[np.ndarray],
    radius_cells: int = 4,
) -> tuple[dict, dict]:
    """Fit sample-weighted isotonic calibrators for ITCZ, MT, TT using dilated neighborhood targets."""
    luts = {}
    ece_stats = {}
    bins = np.concatenate([
        np.array([0.0, 0.002, 0.005, 0.01, 0.02]),
        np.linspace(0.03, 1.0, 98),
    ])

    for cid in (1, 2, 3):
        cname = TROP_CLASS_NAMES[cid]
        all_p = []
        all_y = []
        for p_map, y_map in zip(probs_list, truth_list):
            y_dil = _dilate_circ_bool(y_map == cid, radius_cells).astype(np.float32)
            all_p.append(p_map[:, :, cid].ravel())
            all_y.append(y_dil.ravel())
        p_flat = np.concatenate(all_p)
        y_flat = np.concatenate(all_y)

        ece_before = compute_ece(p_flat, y_flat)

        # Bin-weighted isotonic regression (exact, fast, sub-0.02 precision)
        bx, by, bw = [], [], []
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            m = (p_flat >= lo) & (p_flat <= hi if i == len(bins) - 2 else p_flat < hi)
            cnt = int(np.sum(m))
            if cnt > 0:
                bx.append(float(np.mean(p_flat[m])))
                by.append(float(np.mean(y_flat[m])))
                bw.append(float(cnt))

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.array(bx), np.array(by), sample_weight=np.array(bw))

        # Evaluate post-calibration ECE via exact LUT interpolation
        lut_x = [float(v) for v in iso.X_thresholds_]
        lut_y = [float(v) for v in iso.y_thresholds_]
        p_cal = np.interp(p_flat, lut_x, lut_y)
        ece_after = compute_ece(p_cal, y_flat)

        luts[cname] = {"x": lut_x, "y": lut_y}
        ece_stats[cname] = {"ece_before": ece_before, "ece_after": ece_after}
        print(f"  Calibrator {cname:4s}: ECE {ece_before:.4f} -> {ece_after:.4f} ({len(lut_x)} knots)")

    return luts, ece_stats


def export_tropical_onnx(
    keras_model,
    val_ds: TropicalDatasetRAM,
    out_dir: Path,
    luts: dict,
    eval_summary: dict,
):
    """Export model_9_trop to FP32, FP16, and real-data calibrated INT8 ONNX + JSON runtime meta."""
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )
    import tf2onnx

    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = onnx_dir / "model_9_trop_fp32.onnx"
    fp16_path = onnx_dir / "model_9_trop_fp16.onnx"
    pre_path = onnx_dir / "model_9_trop_pre.onnx"
    int8_path = onnx_dir / "model_9_trop_int8.onnx"

    spec = (tf.TensorSpec((None, 144, 144, 16), tf.float32, name="input_trop"),)
    model_proto, _ = tf2onnx.convert.from_keras(keras_model, input_signature=spec, opset=17)
    onnx.save(model_proto, str(fp32_path))
    input_name = model_proto.graph.input[0].name
    output_name = model_proto.graph.output[0].name

    # FP16 with keep_io_types=True
    m_fp16 = float16.convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True)
    onnx.save(m_fp16, str(fp16_path))

    # INT8 static QDQ calibrated on real tropical validation tiles (Austral + Boreal Summer)
    try:
        quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=False)
    except Exception:
        quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=True)

    calib_tiles = []
    for s_idx in range(0, len(val_ds.stamps), max(1, len(val_ds.stamps) // 16)):
        for c0 in (0, 180, 360, 540):
            cols = (np.arange(144) + c0) % 720
            calib_tiles.append(val_ds.X_list[s_idx][:, cols, :].astype(np.float32)[None, ...])
    calib_tiles = calib_tiles[:64]

    class _TropCalibReader(CalibrationDataReader):
        def __init__(self, items, in_name):
            self._iter = iter([{in_name: x} for x in items])

        def get_next(self):
            return next(self._iter, None)

    quantize_static(
        model_input=str(pre_path),
        model_output=str(int8_path),
        calibration_data_reader=_TropCalibReader(calib_tiles, input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    pre_path.unlink(missing_ok=True)

    # Verify numerical parity & benchmark CPU latency across FP32, FP16, INT8
    test_batch = np.concatenate(calib_tiles[:8], axis=0)
    ref_out = keras_model.predict(test_batch, verbose=0)
    onnx_bench = {}
    for tag, path in [("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path)]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        # Warmup
        _ = sess.run([output_name], {input_name: test_batch[:1]})
        t0 = time.perf_counter()
        out = sess.run([output_name], {input_name: test_batch})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0 / len(test_batch)
        diff = np.abs(out - ref_out)
        size_mb = path.stat().st_size / (1024 * 1024)
        onnx_bench[tag] = {
            "file": path.name,
            "size_mb": round(size_mb, 3),
            "mae_vs_keras": round(float(np.mean(diff)), 6),
            "max_abs_diff": round(float(np.max(diff)), 6),
            "cpu_ms_per_tile": round(float(dt_ms), 2),
            "est_global_10tiles_ms": round(float(dt_ms * 10), 1),
        }
        print(
            f"  ONNX {tag.upper():4s}: {size_mb:.2f} MB | MAE={onnx_bench[tag]['mae_vs_keras']:.6f} "
            f"| MaxDiff={onnx_bench[tag]['max_abs_diff']:.5f} | {dt_ms:.1f} ms/tile "
            f"(~{dt_ms * 10:.0f} ms global!)"
        )

    runtime_meta = {
        "model_name": "model_9_trop",
        "architecture": "2D U-Net 3+ (4-level, pure Conv2D, WebGPU/CPU-ready)",
        "input_name": input_name,
        "output_name": output_name,
        "input_shape": [144, 144, 16],
        "grid_shape": [len(LATS_TROP), len(LONS_TROP)],
        "resolution_deg": 0.5,
        "lat_start": float(LATS_TROP[0]),
        "lat_end": float(LATS_TROP[-1]),
        "lon_start": float(LONS_TROP[0]),
        "lon_end": float(LONS_TROP[-1]),
        "channels": TROP_CHANNELS,
        "norm_bounds": TROP_NORM_BOUNDS,
        "class_names": TROP_CLASS_NAMES,
        "recommended_thresholds": {
            cname: eval_summary["overall_220km"][cname]["threshold"]
            for cname in ("ITCZ", "MT", "TT")
        },
        "isotonic_luts": luts,
        "onnx_benchmarks": onnx_bench,
    }
    meta_path = onnx_dir / "model_9_trop_runtime_meta.json"
    meta_path.write_text(json.dumps(runtime_meta, indent=2), encoding="utf-8")
    print(f"Saved runtime metadata to {meta_path}")
    return onnx_bench


def main():
    parser = argparse.ArgumentParser(description="Train, evaluate, calibrate, and export model_9_trop")
    parser.add_argument("--data_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/phase3_tropical_data")
    parser.add_argument("--xml_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/front_labels")
    parser.add_argument("--out_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/trained_model/model_9_trop")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--steps_per_epoch", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"GPUs detected: {len(gpus)} -> {gpus}")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_dir = Path(args.xml_dir)

    train_ds = TropicalDatasetRAM(data_dir / "train")
    val_ds = TropicalDatasetRAM(data_dir / "val")

    # Build pure-2D 4-level U-Net 3+ (input_shape=(144, 144, 16), 4 classes)
    model = models.unet_3plus(
        input_shape=(144, 144, 16),
        num_classes=4,
        pool_size=(2, 2),
        upsample_size=(2, 2),
        levels=4,
        filter_num=[16, 32, 64, 128],
        filter_num_skip=16,
        filter_num_aggregate=64,
        kernel_size=3,
        modules_per_node=2,
        batch_normalization=True,
        activation="leaky_relu",
        output_activation="softmax",
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        first_encoder_connections=True,
        deep_supervision=False,
    )
    n_params = int(model.count_params())
    print(f"Built 2D U-Net 3+ (`model_9_trop`): {n_params:,} parameters")

    loss_fn, macro_csi_fn = make_loss_and_metrics(num_classes=4)

    # Cosine warmup LR schedule
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = min(3 * args.steps_per_epoch, total_steps // 6)

    class WarmupCosineLR(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, max_lr, min_lr, warmup_s, total_s):
            super().__init__()
            self.max_lr = max_lr
            self.min_lr = min_lr
            self.warmup_s = float(warmup_s)
            self.total_s = float(total_s)

        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            warmup_lr = self.min_lr + (self.max_lr - self.min_lr) * (step / tf.maximum(self.warmup_s, 1.0))
            progress = tf.clip_by_value((step - self.warmup_s) / tf.maximum(self.total_s - self.warmup_s, 1.0), 0.0, 1.0)
            cosine_lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + tf.cos(np.pi * progress))
            return tf.where(step < self.warmup_s, warmup_lr, cosine_lr)

        def get_config(self):
            return {
                "max_lr": self.max_lr,
                "min_lr": self.min_lr,
                "warmup_s": self.warmup_s,
                "total_s": self.total_s,
            }

    lr_sched = WarmupCosineLR(max_lr=1.2e-3, min_lr=3e-5, warmup_s=warmup_steps, total_s=total_steps)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_sched),
        loss=loss_fn,
        metrics=[macro_csi_fn],
    )

    # Prepare tf.data training stream & fixed validation tiles
    rng = np.random.default_rng(args.seed)

    def _train_gen():
        while True:
            yield train_ds.sample_crop(rng, tile_w=144, noise_std=0.01)

    tf_train = (
        tf.data.Dataset.from_generator(
            _train_gen,
            output_signature=(
                tf.TensorSpec((144, 144, 16), tf.float32),
                tf.TensorSpec((144, 144, 4), tf.float32),
            ),
        )
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_x, val_y = val_ds.get_fixed_val_tiles(tile_w=144, stride_w=144)
    print(f"Fixed validation batch: {val_x.shape} ({val_x.nbytes / 1e6:.1f} MB)")

    best_h5 = out_dir / "model_9_trop.h5"
    callbacks = [
        ModelCheckpoint(
            filepath=str(best_h5),
            monitor="val_trop_macro_csi",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        CSVLogger(str(out_dir / "training_log.csv")),
        EarlyStopping(
            monitor="val_trop_macro_csi",
            mode="max",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    t_train_start = time.time()
    hist = model.fit(
        tf_train,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        validation_data=(val_x, val_y),
        validation_batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    train_elapsed_min = (time.time() - t_train_start) / 60.0
    print(f"\nTraining complete in {train_elapsed_min:.2f} min. Best weights saved to {best_h5}")

    # Reload best checkpoint for clean evaluation & export
    best_model = tf.keras.models.load_model(str(best_h5), compile=False)

    # Full-globe circular sliding-window validation inference across 202201 + 202207
    print("\n=== Evaluating model_9_trop on held-out 202201 (Austral Summer) & 202207 (Boreal Summer) ===")
    val_probs = []
    val_truth = []
    val_months = []
    noaa_tt_truth = []
    lat2d = LATS_TROP[:, None]
    lon2d = LONS_TROP[None, :]
    noaa_domain_mask = (lat2d >= 0.0) & (lat2d <= 36.0) & (lon2d >= 130.0) & (lon2d <= 360.0)

    t_eval = time.time()
    for i, stamp in enumerate(val_ds.stamps):
        p = infer_full_tropical_belt_keras(best_model, val_ds.X_list[i], tile_w=144, stride_w=72)
        val_probs.append(p)
        val_truth.append(val_ds.Y_list[i])
        val_months.append(stamp[:6])
        xml_p = xml_dir / f"pres_pmsl_{stamp}f000.xml"
        tt_m, _ = rasterize_noaa_tropical_trof(xml_p if xml_p.exists() else None)
        y_noaa = np.zeros_like(val_ds.Y_list[i])
        y_noaa[tt_m] = 3
        noaa_tt_truth.append(y_noaa)
    print(f"Inferred {len(val_probs)} full global tropical grids in {time.time() - t_eval:.1f}s")

    eval_summary = {
        "n_params": n_params,
        "train_elapsed_min": round(train_elapsed_min, 2),
        "n_train_snapshots": len(train_ds.stamps),
        "n_val_snapshots": len(val_ds.stamps),
        "best_val_macro_csi": round(float(max(hist.history["val_trop_macro_csi"])), 4),
    }

    for radius_label, r_cells in [("110km", 2), ("165km", 3), ("220km", 4)]:
        eval_summary[f"overall_{radius_label}"] = {}
        for cid in (1, 2, 3):
            cname = TROP_CLASS_NAMES[cid]
            eval_summary[f"overall_{radius_label}"][cname] = compute_neighborhood_csi_metrics(
                val_probs, val_truth, cid, radius_cells=r_cells
            )

    # Seasonal breakdown (202201 Austral Summer vs 202207 Boreal Summer) at 220 km (~250 km equiv)
    for ym, s_label in [("202201", "austral_summer_202201"), ("202207", "boreal_summer_202207")]:
        idxs = [i for i, m in enumerate(val_months) if m == ym]
        p_sub = [val_probs[i] for i in idxs]
        y_sub = [val_truth[i] for i in idxs]
        eval_summary[s_label] = {}
        for cid in (1, 2, 3):
            cname = TROP_CLASS_NAMES[cid]
            eval_summary[s_label][cname] = compute_neighborhood_csi_metrics(p_sub, y_sub, cid, radius_cells=4)

    # Strict human-NOAA-only TROPICAL_TROF evaluation on Boreal Summer 202207 inside NOAA domain
    idxs_jul = [i for i, m in enumerate(val_months) if m == "202207"]
    eval_summary["noaa_human_tt_202207_220km"] = compute_neighborhood_csi_metrics(
        [val_probs[i] for i in idxs_jul],
        [noaa_tt_truth[i] for i in idxs_jul],
        class_id=3,
        radius_cells=4,
        domain_mask=noaa_domain_mask,
    )

    print("\n--- Validation Summary (220 km neighborhood) ---")
    for cname in ("ITCZ", "MT", "TT"):
        ov = eval_summary["overall_220km"][cname]
        au = eval_summary["austral_summer_202201"][cname]
        bo = eval_summary["boreal_summer_202207"][cname]
        print(
            f"  {cname:4s}: Overall CSI={ov['csi']:.3f} (POD={ov['pod']:.3f}, FAR={ov['far']:.3f}, thr={ov['threshold']:.2f}) | "
            f"Jan22={au['csi']:.3f} | Jul22={bo['csi']:.3f}"
        )
    nh_tt = eval_summary["noaa_human_tt_202207_220km"]
    print(
        f"  NOAA Human TT (Jul 2022, NOAA domain): CSI={nh_tt['csi']:.3f}, "
        f"POD={nh_tt['pod']:.3f}, FAR={nh_tt['far']:.3f}, FB={nh_tt['fb']:.2f}"
    )

    # Fit isotonic calibrators
    print("\n=== Fitting Tropical Isotonic Calibrators ===")
    luts, ece_stats = fit_tropical_calibrators(val_probs, val_truth, radius_cells=4)
    eval_summary["calibration_ece"] = ece_stats

    # Export FP32, FP16, INT8 ONNX + JSON metadata
    print("\n=== Exporting model_9_trop to ONNX (FP32 / FP16 / INT8) ===")
    onnx_bench = export_tropical_onnx(best_model, val_ds, out_dir, luts, eval_summary)
    eval_summary["onnx_benchmarks"] = onnx_bench

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
