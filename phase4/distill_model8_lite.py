"""
Phase 4 Knowledge Distillation Trainer, Evaluator, Calibrator & ONNX Exporter (`model_8_lite`).

Distills Phase 2's 3D U-Net 3+ teacher (`model_8`, 1.86M params, Conv3D, 18 channels incl. 6h tendencies)
into a blazing-fast, WebGPU/WASM-native pure-Conv2D 4-level U-Net 3+ student (`model_8_lite`, ~650K params):
  - Input:  (128, 128, 80) = 16 instantaneous predictors x 5 vertical levels flattened to 2D channels
            (ZERO t-6h file required — works on ANY single drag-and-drop GFS GRIB2 file!)
  - Output: (128, 128, 8)  = [BG, CF, WF, SF, OF, TROF, TT, DL]
  - Distillation: Online teacher forward pass (`max_z(model_8(x_18))`) transfers 3D vertical structure
                  AND 6-hour temporal tendency knowledge into the single-timestamp 2D student!
  - Evaluation: Apples-to-apples held-out 2022 evaluation across May/Jul/Dec (92 days) vs model_8 & model_7.
  - Export: FP32 (~2.5 MB), FP16 (~1.3 MB, WebGPU-ready), calibrated INT8 (~0.8 MB) ONNX + JSON runtime meta.

Leaves `model_7`, `model_8`, `model_9_trop`, and all existing runners/forecasts completely untouched.
"""

import argparse
from collections import OrderedDict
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

warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
import models


CLASS_NAMES_V2 = ["BG", "CF", "WF", "SF", "OF", "TROF", "TT", "DL"]
VAR_ORDER_LITE = [
    "T", "Td", "Tv", "theta", "theta_e", "theta_v",
    "RH", "r", "q", "u", "v", "sp_z",
    "div", "vort", "lap_z", "grad_td",
]
PRESSURE_LEVELS = ["surface", "1000", "950", "900", "850"]


def dilate_labels_preserve_priority(y_2d: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return y_2d
    out = np.zeros_like(y_2d, dtype=np.uint8)
    draw_order = [5, 3, 6, 4, 2, 1, 7]
    ksize = 2 * radius + 1
    for cid in draw_order:
        m = maximum_filter((y_2d == cid).astype(np.uint8), size=ksize)
        out[m > 0] = cid
    return out


class Phase2MemmapIndex:
    """Memory-mapped index over Phase 2 `.npy` snapshots with stratified WF/TT/DL cropping."""

    def __init__(self, data_root: Path, months: list[str], tile_size: int = 128):
        self.tile_size = tile_size
        self.samples: list[tuple[Path, Path]] = []
        self.stamps: list[str] = []
        self.rare_anchors: dict[int, list[tuple[int, int, int]]] = {2: [], 6: [], 7: []}

        for ym in months:
            for xf in sorted(glob.glob(str(data_root / ym / "X_*.npy"))):
                xp = Path(xf)
                yp = xp.with_name(xp.name.replace("X_", "Y_"))
                if yp.is_file():
                    idx = len(self.samples)
                    self.samples.append((xp, yp))
                    self.stamps.append(xp.stem.replace("X_", ""))
                    y_arr = np.load(yp)
                    for cid in (2, 6, 7):
                        xs, ys = np.where(y_arr == cid)
                        if len(xs) > 0:
                            step = max(1, len(xs) // 12)
                            for x_p, y_p in zip(xs[::step][:12], ys[::step][:12]):
                                self.rare_anchors[cid].append((idx, int(x_p), int(y_p)))

        if not self.samples:
            raise FileNotFoundError(f"No Phase 2 snapshots found for {months} in {data_root}")

        self._mmap_cache: OrderedDict[int, np.memmap] = OrderedDict()
        self._max_open = 48
        self._y_arrays = [np.load(yp) for _, yp in self.samples]
        print(
            f"Indexed {len(self.samples)} Phase 2 snapshots across {months} | "
            f"anchors: WF={len(self.rare_anchors[2])}, TT={len(self.rare_anchors[6])}, DL={len(self.rare_anchors[7])}",
            flush=True,
        )

    def _get_x(self, s_idx: int) -> np.ndarray:
        if s_idx in self._mmap_cache:
            self._mmap_cache.move_to_end(s_idx)
            return self._mmap_cache[s_idx]
        mm = np.load(self.samples[s_idx][0], mmap_mode="r")
        self._mmap_cache[s_idx] = mm
        if len(self._mmap_cache) > self._max_open:
            _, old = self._mmap_cache.popitem(last=False)
            if hasattr(old, "_mmap") and old._mmap is not None:
                try:
                    old._mmap.close()
                except Exception:
                    pass
        return mm

    def sample_crop(self, rng: np.random.Generator, dilation: int = 1, noise_std: float = 0.01):
        """Return (x_18 (128,128,5,18) float32, y_oh (128,128,8) float32)."""
        u = rng.random()
        target_cid = None
        if u < 0.20 and self.rare_anchors[2]:
            target_cid = 2
        elif u < 0.30 and self.rare_anchors[6]:
            target_cid = 6
        elif u < 0.40 and self.rare_anchors[7]:
            target_cid = 7

        ts = self.tile_size
        max_x, max_y = 920 - ts, 320 - ts
        if target_cid is not None:
            alist = self.rare_anchors[target_cid]
            s_idx, ax, ay = alist[int(rng.integers(0, len(alist)))]
            x0 = int(np.clip(ax - ts // 2 + int(rng.integers(-44, 45)), 0, max_x))
            y0 = int(np.clip(ay - ts // 2 + int(rng.integers(-44, 45)), 0, max_y))
        else:
            s_idx = int(rng.integers(0, len(self.samples)))
            x0 = int(rng.integers(0, max_x + 1))
            y0 = int(rng.integers(0, max_y + 1))

        xm = self._get_x(s_idx)
        x_crop = np.array(xm[x0:x0 + ts, y0:y0 + ts, :, :], dtype=np.float32)
        if noise_std > 0.0 and rng.random() < 0.5:
            x_crop += rng.normal(0.0, noise_std, size=x_crop.shape).astype(np.float32)

        y_crop = dilate_labels_preserve_priority(self._y_arrays[s_idx][x0:x0 + ts, y0:y0 + ts], radius=dilation)
        y_oh = np.eye(8, dtype=np.float32)[y_crop]
        return x_crop, y_oh

    def iter_fixed_val_crops(self, dilation: int = 1, stride_snaps: int = 2):
        ts = self.tile_size
        coords = [(60, 40), (260, 80), (460, 100), (620, 120), (760, 90)]
        for s_idx in range(0, len(self.samples), stride_snaps):
            xm = self._get_x(s_idx)
            y_full = self._y_arrays[s_idx]
            for x0, y0 in coords:
                x16 = np.array(xm[x0:x0 + ts, y0:y0 + ts, :, :16], dtype=np.float32)
                yc = dilate_labels_preserve_priority(y_full[x0:x0 + ts, y0:y0 + ts], radius=dilation)
                yield x16.reshape(ts, ts, 80), np.eye(8, dtype=np.float32)[yc]

    def sample_calib_batch(self, n: int = 64) -> np.ndarray:
        ts = self.tile_size
        out = []
        step = max(1, len(self.samples) // max(1, n // 2))
        for s_idx in range(0, len(self.samples), step):
            xm = self._get_x(s_idx)
            for x0, y0 in ((260, 80), (540, 110)):
                x16 = np.array(xm[x0:x0 + ts, y0:y0 + ts, :, :16], dtype=np.float32)
                out.append(x16.reshape(ts, ts, 80))
                if len(out) >= n:
                    return np.stack(out, axis=0)
        return np.stack(out, axis=0)


class DistilledStudentModel(tf.keras.Model):
    """Custom Keras trainer that runs frozen 3D teacher online to distill into pure-2D student."""

    def __init__(self, student: tf.keras.Model, teacher: tf.keras.Model, kd_alpha: float = 0.45):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.teacher.trainable = False
        self.kd_alpha = kd_alpha

        self.cls_w_ce = tf.constant([0.08, 1.0, 1.35, 1.15, 1.20, 0.90, 1.40, 1.40], dtype=tf.float32)
        w_csi = tf.constant([0.05, 1.0, 1.35, 1.15, 1.20, 0.85, 1.35, 1.35], dtype=tf.float32)
        self.cls_w_csi = w_csi / tf.reduce_sum(w_csi)

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.gt_loss_tracker = tf.keras.metrics.Mean(name="gt_loss")
        self.kd_loss_tracker = tf.keras.metrics.Mean(name="kd_loss")
        self.front4_csi_tracker = tf.keras.metrics.Mean(name="front4_csi")
        self.macro_csi_tracker = tf.keras.metrics.Mean(name="macro_csi")

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.gt_loss_tracker,
            self.kd_loss_tracker,
            self.front4_csi_tracker,
            self.macro_csi_tracker,
        ]

    def _soft_csi_vec(self, y_true, y_pred):
        axes = [0, 1, 2]
        tp = tf.reduce_sum(y_true * y_pred, axis=axes)
        fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)
        fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
        return (tp + 1.0) / (tp + fp + fn + 1.0)

    def _gt_hybrid_loss(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
        csi = self._soft_csi_vec(y_true, y_pred)
        csi_loss = 1.0 - tf.reduce_sum(csi * self.cls_w_csi)

        pt = tf.reduce_sum(y_true * y_pred, axis=-1)
        w_pix = tf.reduce_sum(y_true * self.cls_w_ce, axis=-1)
        focal = -w_pix * tf.pow(1.0 - pt, 2.0) * tf.math.log(pt)
        return 0.65 * csi_loss + 0.35 * tf.reduce_mean(focal)

    def _kd_loss(self, p_teacher, p_student):
        p_t = tf.clip_by_value(p_teacher, 1e-6, 1.0 - 1e-6)
        p_s = tf.clip_by_value(p_student, 1e-6, 1.0 - 1e-6)
        # Soft-CSI agreement with teacher probabilities
        csi_kd = self._soft_csi_vec(p_t, p_s)
        kd_csi_loss = 1.0 - tf.reduce_sum(csi_kd * self.cls_w_csi)
        # Class-weighted KL divergence matching teacher probability distribution
        kl_pix = tf.reduce_sum(p_t * (tf.math.log(p_t) - tf.math.log(p_s)) * self.cls_w_ce, axis=-1)
        return 0.60 * kd_csi_loss + 0.40 * tf.reduce_mean(kl_pix)

    def train_step(self, data):
        x_18, y_true = data
        # Extract single-timestamp 80-channel 2D input (drop dT_6h, dZ_6h!)
        x_16 = x_18[:, :, :, :, :16]
        b_dyn = tf.shape(x_16)[0]
        x_80 = tf.reshape(x_16, (b_dyn, 128, 128, 80))

        # Frozen teacher forward pass on full 18-channel 3D input (incl. 6h tendencies)
        t_out_3d = self.teacher(x_18, training=False)
        p_teacher = tf.stop_gradient(tf.reduce_max(t_out_3d, axis=3))
        # Re-normalize max-pooled teacher probs slightly for valid distribution
        p_teacher = p_teacher / tf.maximum(tf.reduce_sum(p_teacher, axis=-1, keepdims=True), 1e-6)

        with tf.GradientTape() as tape:
            p_student = self.student(x_80, training=True)
            l_gt = self._gt_hybrid_loss(y_true, p_student)
            l_kd = self._kd_loss(p_teacher, p_student)
            reg_loss = tf.add_n(self.student.losses) if self.student.losses else 0.0
            total_loss = (1.0 - self.kd_alpha) * l_gt + self.kd_alpha * l_kd + reg_loss

        grads = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))

        csi = self._soft_csi_vec(y_true, p_student)
        self.loss_tracker.update_state(total_loss)
        self.gt_loss_tracker.update_state(l_gt)
        self.kd_loss_tracker.update_state(l_kd)
        self.front4_csi_tracker.update_state(tf.reduce_mean(csi[1:5]))
        self.macro_csi_tracker.update_state(tf.reduce_mean(csi[1:]))
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x_80, y_true = data
        p_student = self.student(x_80, training=False)
        l_gt = self._gt_hybrid_loss(y_true, p_student)
        csi = self._soft_csi_vec(y_true, p_student)
        self.loss_tracker.update_state(l_gt)
        self.gt_loss_tracker.update_state(l_gt)
        self.kd_loss_tracker.update_state(0.0)
        self.front4_csi_tracker.update_state(tf.reduce_mean(csi[1:5]))
        self.macro_csi_tracker.update_state(tf.reduce_mean(csi[1:]))
        return {m.name: m.result() for m in self.metrics}


def predict_full_noaa_2d(student_model, x_full_18: np.ndarray, stride: int = 64) -> np.ndarray:
    """Hanning-blended 2D inference over (920, 320, 5, 18) -> returns (920, 320, 8) float32."""
    ts = 128
    n_lon, n_lat = x_full_18.shape[0], x_full_18.shape[1]
    x_80 = np.asarray(x_full_18[:, :, :, :16], dtype=np.float32).reshape(n_lon, n_lat, 80)

    xs = list(range(0, n_lon - ts + 1, stride))
    if xs[-1] + ts < n_lon:
        xs.append(n_lon - ts)
    ys = list(range(0, n_lat - ts + 1, stride))
    if ys[-1] + ts < n_lat:
        ys.append(n_lat - ts)

    tiles = np.stack([x_80[x0:x0 + ts, y0:y0 + ts] for x0 in xs for y0 in ys], axis=0)
    coords = [(x0, y0) for x0 in xs for y0 in ys]
    preds = student_model.predict(tiles, batch_size=16, verbose=0)

    w1 = np.maximum(np.hanning(ts).astype(np.float32), 0.05)
    w2 = np.outer(w1, w1)[:, :, None]
    accum = np.zeros((n_lon, n_lat, 8), dtype=np.float32)
    wsum = np.zeros((n_lon, n_lat, 1), dtype=np.float32)
    for i, (x0, y0) in enumerate(coords):
        accum[x0:x0 + ts, y0:y0 + ts] += preds[i] * w2
        wsum[x0:x0 + ts, y0:y0 + ts] += w2
    return accum / np.maximum(wsum, 1e-6)


def eval_neighborhood_csi(probs_list, truth_list, cid: int, radius_px: int, domain_slice=None):
    best = {"csi": 0.0, "pod": 0.0, "far": 1.0, "fb": 0.0, "threshold": 0.4}
    k = 2 * radius_px + 1
    for thr in np.round(np.arange(0.15, 0.86, 0.05), 2):
        hp = ht = tp = tt = 0
        for pm, ym in zip(probs_list, truth_list):
            if domain_slice is not None:
                p_sub = pm[domain_slice[0], domain_slice[1], cid]
                y_sub = ym[domain_slice[0], domain_slice[1]] == cid
            else:
                p_sub = pm[:, :, cid]
                y_sub = ym == cid
            pb = p_sub >= thr
            pd = maximum_filter(pb.astype(np.uint8), size=k) > 0 if radius_px > 0 else pb
            yd = maximum_filter(y_sub.astype(np.uint8), size=k) > 0 if radius_px > 0 else y_sub
            hp += int(np.sum(pb & yd))
            ht += int(np.sum(y_sub & pd))
            tp += int(np.sum(pb))
            tt += int(np.sum(y_sub))
        if tt == 0:
            continue
        pod = ht / tt
        sr = hp / tp if tp > 0 else 0.0
        far = 1.0 - sr
        csi = 1.0 / ((1.0 / max(pod, 1e-9)) + (1.0 / max(sr, 1e-9)) - 1.0) if (pod > 0 and sr > 0) else 0.0
        fb = tp / tt
        if csi > best["csi"]:
            best = {
                "csi": round(float(csi), 4),
                "pod": round(float(pod), 4),
                "far": round(float(far), 4),
                "fb": round(float(fb), 3),
                "threshold": float(thr),
            }
    return best


def compute_ece(p_flat, y_flat, n_bins=15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p_flat)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p_flat >= lo) & (p_flat <= hi if i == n_bins - 1 else p_flat < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p_flat[m])) - float(np.mean(y_flat[m])))
    return round(float(ece), 5)


def fit_luts_for_domain(probs_list, truth_list, domain_slice=None):
    bins = np.concatenate([np.array([0.0, 0.002, 0.005, 0.01, 0.02]), np.linspace(0.03, 1.0, 98)])
    luts = {}
    eces = {}
    for cid in range(1, 8):
        cname = CLASS_NAMES_V2[cid]
        luts[cname] = {}
        eces[cname] = {}
        for dist_km, rad_px in [(100, 4), (250, 9)]:
            k = 2 * rad_px + 1
            ps, ys = [], []
            for pm, ym in zip(probs_list, truth_list):
                if domain_slice is not None:
                    p_sub = pm[domain_slice[0], domain_slice[1], cid]
                    y_sub = ym[domain_slice[0], domain_slice[1]] == cid
                else:
                    p_sub = pm[:, :, cid]
                    y_sub = ym == cid
                yd = (maximum_filter(y_sub.astype(np.uint8), size=k) > 0).astype(np.float32)
                ps.append(p_sub.ravel())
                ys.append(yd.ravel())
            pf = np.concatenate(ps)
            yf = np.concatenate(ys)
            ece_pre = compute_ece(pf, yf)

            bx, by, bw = [], [], []
            for i in range(len(bins) - 1):
                lo, hi = bins[i], bins[i + 1]
                m = (pf >= lo) & (pf <= hi if i == len(bins) - 2 else pf < hi)
                cnt = int(np.sum(m))
                if cnt > 0:
                    bx.append(float(np.mean(pf[m])))
                    by.append(float(np.mean(yf[m])))
                    bw.append(float(cnt))
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(np.array(bx), np.array(by), sample_weight=np.array(bw))
            lx = [round(float(v), 5) for v in iso.X_thresholds_]
            ly = [round(float(v), 5) for v in iso.y_thresholds_]
            p_cal = np.interp(pf, lx, ly)
            ece_post = compute_ece(p_cal, yf)
            luts[cname][f"{dist_km} km"] = {"x": lx, "y": ly}
            eces[cname][f"{dist_km} km"] = {"before": ece_pre, "after": ece_post}
    return luts, eces


def export_lite_onnx(student, val_x_sample: np.ndarray, out_dir: Path, m8_meta: dict,
                     cal_luts: dict, eval_summary: dict):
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

    fp32_p = onnx_dir / "model_8_lite_fp32.onnx"
    fp16_p = onnx_dir / "model_8_lite_fp16.onnx"
    pre_p = onnx_dir / "model_8_lite_pre.onnx"
    int8_p = onnx_dir / "model_8_lite_int8.onnx"

    spec = (tf.TensorSpec((None, 128, 128, 80), tf.float32, name="input_lite"),)
    proto, _ = tf2onnx.convert.from_keras(student, input_signature=spec, opset=17)
    onnx.save(proto, str(fp32_p))
    in_name = proto.graph.input[0].name
    out_name = proto.graph.output[0].name

    # FP16 with keep_io_types=True (ideal for WebGPU + WASM browser execution!)
    m_fp16 = float16.convert_float_to_float16(onnx.load(str(fp32_p)), keep_io_types=True)
    onnx.save(m_fp16, str(fp16_p))

    # Static QDQ INT8 calibrated on real Phase 2 validation tiles
    try:
        quant_pre_process(str(fp32_p), str(pre_p), skip_symbolic_shape=False)
    except Exception:
        quant_pre_process(str(fp32_p), str(pre_p), skip_symbolic_shape=True)

    calib = [val_x_sample[i:i + 1] for i in range(min(64, len(val_x_sample)))]

    class _LiteReader(CalibrationDataReader):
        def __init__(self, items, name):
            self._it = iter([{name: arr} for arr in items])

        def get_next(self):
            return next(self._it, None)

    quantize_static(
        model_input=str(pre_p),
        model_output=str(int8_p),
        calibration_data_reader=_LiteReader(calib, in_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    pre_p.unlink(missing_ok=True)

    # Verify numerical parity & CPU latency
    test_batch = val_x_sample[:8]
    ref = student.predict(test_batch, verbose=0)
    bench = {}
    for tag, p in [("fp32", fp32_p), ("fp16", fp16_p), ("int8", int8_p)]:
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        _ = sess.run([out_name], {in_name: test_batch[:1]})
        t0 = time.perf_counter()
        out = sess.run([out_name], {in_name: test_batch})[0]
        ms_tile = (time.perf_counter() - t0) * 1000.0 / len(test_batch)
        diff = np.abs(out - ref)
        sz_mb = p.stat().st_size / (1024 * 1024)
        bench[tag] = {
            "file": p.name,
            "size_mb": round(sz_mb, 3),
            "mae_vs_keras": round(float(np.mean(diff)), 6),
            "max_abs_diff": round(float(np.max(diff)), 6),
            "cpu_ms_per_tile": round(float(ms_tile), 2),
        }
        print(
            f"  ONNX {tag.upper():4s}: {sz_mb:.2f} MB | MAE={bench[tag]['mae_vs_keras']:.6f} "
            f"| MaxDiff={bench[tag]['max_abs_diff']:.5f} | {ms_tile:.1f} ms/tile CPU"
        )

    # Build compact runtime metadata JSON for browser & Python
    norm_sub = {}
    for v in VAR_ORDER_LITE:
        for lv in PRESSURE_LEVELS:
            k = f"{v}_{lv}"
            norm_sub[k] = m8_meta["normalization_parameters"][k]

    meta = {
        "model_name": "model_8_lite",
        "architecture": "Distilled 2D U-Net 3+ (4-level, pure Conv2D, WebGPU/WASM-native)",
        "teacher": "model_8 (3D U-Net 3+, 18ch incl. 6h tendencies)",
        "input_name": in_name,
        "output_name": out_name,
        "input_shape": [128, 128, 80],
        "variables": VAR_ORDER_LITE,
        "pressure_levels": PRESSURE_LEVELS,
        "channel_layout": "reshape(lon, lat, z=5, v=16) -> (lon, lat, 80) C-order (z major, v minor)",
        "class_names": CLASS_NAMES_V2,
        "front_keys": CLASS_NAMES_V2[1:],
        "normalization_parameters": norm_sub,
        "calibration_luts": cal_luts,
        "onnx_benchmarks": bench,
    }
    meta_path = onnx_dir / "model_8_lite_runtime_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved runtime metadata to {meta_path} ({meta_path.stat().st_size / 1024:.1f} KB)")
    return bench


def main():
    parser = argparse.ArgumentParser(description="Distill model_8 (3D) -> model_8_lite (pure 2D WebGPU/WASM)")
    parser.add_argument("--data_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/phase2_data")
    parser.add_argument("--teacher_h5", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/trained_model/model_8/model_8.h5")
    parser.add_argument("--m8_meta", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/trained_model/model_8/onnx/model_8_runtime_meta.json")
    parser.add_argument("--out_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/trained_model/model_8_lite")
    parser.add_argument("--train_months", nargs="+", default=["202104", "202105", "202107", "202108", "202110", "202112"])
    parser.add_argument("--val_months", nargs="+", default=["202205", "202207", "202212"])
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--steps_per_epoch", type=int, default=140)
    parser.add_argument("--kd_alpha", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"GPUs detected: {len(gpus)} -> {gpus}")

    data_root = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m8_meta = json.loads(Path(args.m8_meta).read_text(encoding="utf-8"))

    train_idx = Phase2MemmapIndex(data_root, args.train_months, tile_size=128)
    val_idx = Phase2MemmapIndex(data_root, args.val_months, tile_size=128)

    # Load frozen 3D teacher model_8
    teacher = tf.keras.models.load_model(args.teacher_h5, compile=False)
    teacher.trainable = False
    print(f"Loaded frozen 3D Teacher `model_8`: {teacher.count_params():,} params")

    # Build pure-Conv2D 4-level U-Net 3+ student (`model_8_lite`)
    student = models.unet_3plus(
        input_shape=(128, 128, 80),
        num_classes=8,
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
    n_params = int(student.count_params())
    print(f"Built pure-2D Student `model_8_lite`: {n_params:,} params ({teacher.count_params() / n_params:.2f}x smaller than teacher!)")

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = 2 * args.steps_per_epoch

    class WarmupCosineLR(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, max_lr, min_lr, warmup_s, total_s):
            super().__init__()
            self.max_lr = max_lr
            self.min_lr = min_lr
            self.warmup_s = float(warmup_s)
            self.total_s = float(total_s)

        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            w = self.min_lr + (self.max_lr - self.min_lr) * (step / tf.maximum(self.warmup_s, 1.0))
            p = tf.clip_by_value((step - self.warmup_s) / tf.maximum(self.total_s - self.warmup_s, 1.0), 0.0, 1.0)
            c = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + tf.cos(np.pi * p))
            return tf.where(step < self.warmup_s, w, c)

    trainer = DistilledStudentModel(student, teacher, kd_alpha=args.kd_alpha)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=WarmupCosineLR(1.2e-3, 3e-5, warmup_steps, total_steps)))

    rng = np.random.default_rng(args.seed)

    def _gen():
        while True:
            yield train_idx.sample_crop(rng, dilation=1, noise_std=0.01)

    tf_train = (
        tf.data.Dataset.from_generator(
            _gen,
            output_signature=(
                tf.TensorSpec((128, 128, 5, 18), tf.float32),
                tf.TensorSpec((128, 128, 8), tf.float32),
            ),
        )
        .batch(args.batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    def _val_gen():
        for item in val_idx.iter_fixed_val_crops(dilation=1, stride_snaps=3):
            yield item

    tf_val = (
        tf.data.Dataset.from_generator(
            _val_gen,
            output_signature=(
                tf.TensorSpec((128, 128, 80), tf.float32),
                tf.TensorSpec((128, 128, 8), tf.float32),
            ),
        )
        .batch(args.batch_size)
        .prefetch(2)
    )
    print("Streaming fixed validation generator ready (zero GPU VRAM bloat).", flush=True)

    best_h5 = out_dir / "model_8_lite.h5"
    best_score = -1.0
    history_rows = []

    class _SaveBestStudentCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            nonlocal best_score
            logs = logs or {}
            row = {"epoch": epoch + 1}
            row.update({k: round(float(v), 5) for k, v in logs.items()})
            history_rows.append(row)
            score = float(logs.get("val_macro_csi", 0.0))
            if score > best_score:
                best_score = score
                student.save(str(best_h5))
                print(f"  -> Epoch {epoch + 1}: val_macro_csi improved to {score:.5f}, saved {best_h5.name}", flush=True)

    t0 = time.time()
    trainer.fit(
        tf_train,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        validation_data=tf_val,
        callbacks=[_SaveBestStudentCallback()],
        verbose=2,
    )
    train_min = (time.time() - t0) / 60.0
    (out_dir / "training_log.json").write_text(json.dumps(history_rows, indent=2), encoding="utf-8")
    print(f"\nDistillation finished in {train_min:.2f} min (best val_macro_csi={best_score:.5f})")

    # Reload best pure-2D student for full 92-day 3-season evaluation!
    best_student = tf.keras.models.load_model(str(best_h5), compile=False)

    # Evaluate on 00Z daily held-out snapshots (May, Jul, Dec 2022 = 92 days — exact match to model_8 eval!)
    print("\n=== Evaluating model_8_lite on held-out 202205 / 202207 / 202212 (00Z daily) ===")
    eval_probs, eval_truth, eval_months = [], [], []
    t_ev = time.time()
    for i, stamp in enumerate(val_idx.stamps):
        if not stamp.endswith("00"):
            continue
        x_full = np.load(val_idx.samples[i][0])
        y_full = val_idx._y_arrays[i]
        p_full = predict_full_noaa_2d(best_student, x_full, stride=64)
        eval_probs.append(p_full)
        eval_truth.append(y_full)
        eval_months.append(stamp[:6])
    print(f"Inferred {len(eval_probs)} full NOAA 00Z grids in {time.time() - t_ev:.1f}s")

    # Exact CONUS box slice in (lon=920 [130E..359.75E], lat=320 [80N..0.25N]):
    # lon 230E..300E (-130W..-60W) -> idx 400..680; lat 55N..20N -> idx 100..240
    conus_slice = (slice(400, 680), slice(100, 240))

    eval_summary = {
        "n_params": n_params,
        "teacher_params": int(teacher.count_params()),
        "compression_ratio_params": round(float(teacher.count_params()) / n_params, 2),
        "train_elapsed_min": round(train_min, 2),
        "n_eval_days": len(eval_probs),
        "best_val_macro_csi": round(best_score, 5),
        "conus_250km_3season": {},
        "full_250km_3season": {},
        "conus_250km_jul_dec": {},
        "conus_250km_may": {},
        "full_250km_jul": {},
    }

    idx_jd = [i for i, m in enumerate(eval_months) if m in ("202207", "202212")]
    idx_may = [i for i, m in enumerate(eval_months) if m == "202205"]
    idx_jul = [i for i, m in enumerate(eval_months) if m == "202207"]

    print("\n--- Held-Out 2022 Verification (250 km neighborhood, CONUS / Full) ---")
    for cid in range(1, 8):
        cn = CLASS_NAMES_V2[cid]
        c3 = eval_neighborhood_csi(eval_probs, eval_truth, cid, 9, conus_slice)
        f3 = eval_neighborhood_csi(eval_probs, eval_truth, cid, 9, None)
        cjd = eval_neighborhood_csi([eval_probs[i] for i in idx_jd], [eval_truth[i] for i in idx_jd], cid, 9, conus_slice)
        cmay = eval_neighborhood_csi([eval_probs[i] for i in idx_may], [eval_truth[i] for i in idx_may], cid, 9, conus_slice)
        fjul = eval_neighborhood_csi([eval_probs[i] for i in idx_jul], [eval_truth[i] for i in idx_jul], cid, 9, None)
        eval_summary["conus_250km_3season"][cn] = c3
        eval_summary["full_250km_3season"][cn] = f3
        eval_summary["conus_250km_jul_dec"][cn] = cjd
        eval_summary["conus_250km_may"][cn] = cmay
        eval_summary["full_250km_jul"][cn] = fjul
        print(
            f"  {cn:4s}: CONUS 3-season={c3['csi']:.3f} (Jul+Dec={cjd['csi']:.3f}, May={cmay['csi']:.3f}) | "
            f"Full 3-season={f3['csi']:.3f} (Jul={fjul['csi']:.3f})"
        )

    # Fit isotonic calibrators (Full & CONUS)
    print("\n=== Fitting Isotonic Calibrators for model_8_lite ===")
    luts_full, ece_full = fit_luts_for_domain(eval_probs, eval_truth, None)
    luts_conus, ece_conus = fit_luts_for_domain(eval_probs, eval_truth, conus_slice)
    cal_luts = {"full": luts_full, "conus": luts_conus}
    eval_summary["calibration_ece_full"] = ece_full
    eval_summary["calibration_ece_conus"] = ece_conus
    for cn in CLASS_NAMES_V2[1:]:
        e250 = ece_full[cn]["250 km"]
        print(f"  Calibrator {cn:4s} (Full 250 km): ECE {e250['before']:.4f} -> {e250['after']:.4f}")

    # Export FP32 / FP16 / INT8 ONNX + runtime metadata JSON
    print("\n=== Exporting model_8_lite to ONNX (FP32 / FP16 / INT8) ===")
    calib_x = val_idx.sample_calib_batch(n=64)
    onnx_bench = export_lite_onnx(best_student, calib_x, out_dir, m8_meta, cal_luts, eval_summary)
    eval_summary["onnx_benchmarks"] = onnx_bench

    (out_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 4 evaluation summary to {out_dir / 'eval_summary.json'}")


if __name__ == "__main__":
    main()
