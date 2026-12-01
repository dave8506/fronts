"""
Phase 2 Trainer (`model_8`): 3D U-Net 3+ with 18 Physics Predictors, 8 Boundary Classes,
Stratified Rare-Class Cropping on Native WSL2 ext4, and Hybrid Smooth-CSI + Focal CE Loss.

Leaves existing `train_model.py`, `tf_data/`, and `trained_model/model_7/` completely untouched.
Saves all outputs to `trained_model/model_<N>/` (default: `model_8`).
"""

import argparse
from collections import OrderedDict
import glob
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.ndimage import maximum_filter
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
import models


CLASS_NAMES_V2 = ["BG", "CF", "WF", "SF", "OF", "TROF", "TT", "DL"]


def dilate_labels_preserve_priority(y_2d: np.ndarray, radius: int = 1) -> np.ndarray:
    """
    Dilate 2D integer boundary mask by `radius` pixels (3x3 for radius=1) while preserving
    sharper front classes over broader troughs when neighborhoods overlap.
    """
    if radius <= 0:
        return y_2d
    out = np.zeros_like(y_2d, dtype=np.uint8)
    # Apply from lowest priority (TROF=5) to highest priority (CF/WF/OF/DL)
    draw_order = [5, 3, 6, 4, 2, 1, 7]
    ksize = 2 * radius + 1
    for cid in draw_order:
        m = maximum_filter((y_2d == cid).astype(np.uint8), size=ksize)
        out[m > 0] = cid
    return out


class Ext4MemmapIndex:
    """Fast memory-mapped index over Phase 2 ext4 `.npy` snapshots with rare-class crop anchors."""

    def __init__(self, data_root: Path, months: list[str], tile_size: int = 128):
        self.tile_size = tile_size
        self.samples: list[tuple[Path, Path]] = []
        self.rare_anchors: dict[int, list[tuple[int, int, int]]] = {2: [], 6: [], 7: []}  # WF, TT, DL

        for ym in months:
            x_files = sorted(glob.glob(str(data_root / ym / "X_*.npy")))
            for xf in x_files:
                xp = Path(xf)
                yp = xp.with_name(xp.name.replace("X_", "Y_"))
                if yp.is_file():
                    idx = len(self.samples)
                    self.samples.append((xp, yp))
                    y_arr = np.load(yp)  # (920, 320) uint8 — tiny 294 KB on ext4
                    for cid in (2, 6, 7):
                        xs, ys = np.where(y_arr == cid)
                        if len(xs) > 0:
                            # Subsample up to 12 evenly spaced anchor pixels per snapshot
                            step = max(1, len(xs) // 12)
                            for x_p, y_p in zip(xs[::step][:12], ys[::step][:12]):
                                self.rare_anchors[cid].append((idx, int(x_p), int(y_p)))

        if not self.samples:
            raise FileNotFoundError(f"No Phase 2 .npy snapshots found for months {months} in {data_root}")

        # Bounded LRU cache of memmap handles (prevents hitting ulimit -n=1024 with 900+ snapshots)
        self._mmap_cache: OrderedDict[int, np.memmap] = OrderedDict()
        self._max_open_mmaps = 48
        self._y_arrays = [np.load(yp) for _, yp in self.samples]  # ~294 KB each -> <280 MB total RAM!

        print(
            f"Indexed {len(self.samples)} snapshots across {months} | "
            f"anchors: WF={len(self.rare_anchors[2])}, TT={len(self.rare_anchors[6])}, DL={len(self.rare_anchors[7])}",
            flush=True,
        )

    def _get_x_mmap(self, s_idx: int) -> np.ndarray:
        if s_idx in self._mmap_cache:
            self._mmap_cache.move_to_end(s_idx)
            return self._mmap_cache[s_idx]
        mm = np.load(self.samples[s_idx][0], mmap_mode="r")
        self._mmap_cache[s_idx] = mm
        if len(self._mmap_cache) > self._max_open_mmaps:
            _, old_mm = self._mmap_cache.popitem(last=False)
            if hasattr(old_mm, "_mmap") and old_mm._mmap is not None:
                try:
                    old_mm._mmap.close()
                except Exception:
                    pass
        return mm

    def sample_train_crop(self, rng: np.random.Generator, dilation: int = 1, noise_std: float = 0.012):
        """Sample one (128, 128, 5, 18) float32 input and (128, 128, 5, 8) float32 one-hot target."""
        u = rng.random()
        # 60% uniform random, 20% WF-focused, 10% TT-focused, 10% DL-focused
        target_cid = None
        if u < 0.20 and self.rare_anchors[2]:
            target_cid = 2
        elif u < 0.30 and self.rare_anchors[6]:
            target_cid = 6
        elif u < 0.40 and self.rare_anchors[7]:
            target_cid = 7

        ts = self.tile_size
        max_x = 920 - ts
        max_y = 320 - ts

        if target_cid is not None:
            alist = self.rare_anchors[target_cid]
            s_idx, ax, ay = alist[int(rng.integers(0, len(alist)))]
            jx = int(rng.integers(-44, 45))
            jy = int(rng.integers(-44, 45))
            x0 = int(np.clip(ax - ts // 2 + jx, 0, max_x))
            y0 = int(np.clip(ay - ts // 2 + jy, 0, max_y))
        else:
            s_idx = int(rng.integers(0, len(self.samples)))
            x0 = int(rng.integers(0, max_x + 1))
            y0 = int(rng.integers(0, max_y + 1))

        xm = self._get_x_mmap(s_idx)
        x_crop = np.array(xm[x0:x0 + ts, y0:y0 + ts, :, :], dtype=np.float32)
        if noise_std > 0.0 and rng.random() < 0.5:
            x_crop += rng.normal(0.0, noise_std, size=x_crop.shape).astype(np.float32)

        y_crop = dilate_labels_preserve_priority(self._y_arrays[s_idx][x0:x0 + ts, y0:y0 + ts], radius=dilation)
        y_oh = np.eye(8, dtype=np.float32)[y_crop]             # (128, 128, 8)
        y_3d = np.repeat(y_oh[:, :, np.newaxis, :], 5, axis=2) # (128, 128, 5, 8)
        return x_crop, y_3d

    def iter_fixed_val_crops(self, dilation: int = 1, stride_snapshots: int = 2):
        """Deterministic validation tile sweep (6 representative geographic tiles per snapshot)."""
        ts = self.tile_size
        tile_coords = [(64, 32), (256, 64), (448, 80), (560, 112), (672, 160), (768, 64)]
        for s_idx in range(0, len(self.samples), stride_snapshots):
            xm = self._get_x_mmap(s_idx)
            ya = self._y_arrays[s_idx]
            for x0, y0 in tile_coords:
                x_crop = np.array(xm[x0:x0 + ts, y0:y0 + ts, :, :], dtype=np.float32)
                y_crop = dilate_labels_preserve_priority(ya[x0:x0 + ts, y0:y0 + ts], radius=dilation)
                y_oh = np.eye(8, dtype=np.float32)[y_crop]
                y_3d = np.repeat(y_oh[:, :, np.newaxis, :], 5, axis=2)
                yield x_crop, y_3d


def make_hybrid_csi_focal_loss(csi_weights: list[float], focal_alpha: list[float],
                               csi_ratio: float = 0.65, gamma: float = 2.0, smooth: float = 1.0):
    """
    Hybrid Smooth-CSI + Weighted Focal Cross-Entropy loss:
    - Smooth-CSI (`smooth=1.0`) directly optimizes neighborhood-like overlap while remaining
      numerically stable when rare classes (TT/DL) are absent from a mini-batch.
    - Focal CE (`gamma=2.0`) provides smooth pixel-level calibration gradients and prevents
      extreme 0/1 softmax saturation.
    """
    w_csi = tf.constant(csi_weights, dtype=tf.float32)
    w_csi = w_csi / tf.reduce_sum(w_csi)
    alpha = tf.constant(focal_alpha, dtype=tf.float32)

    @tf.function
    def hybrid_loss(y_true, y_pred):
        y_t = tf.cast(y_true, tf.float32)
        y_p = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-6, 1.0 - 1e-6)

        # 1. Smooth multi-class soft CSI across batch + spatial + vertical dims
        axes = [0, 1, 2, 3]
        tp = tf.reduce_sum(y_p * y_t, axis=axes)
        fp = tf.reduce_sum(y_p * (1.0 - y_t), axis=axes)
        fn = tf.reduce_sum((1.0 - y_p) * y_t, axis=axes)
        csi_per_class = (tp + smooth) / (tp + fp + fn + smooth)
        csi_loss = 1.0 - tf.reduce_sum(csi_per_class * w_csi)

        # 2. Weighted Focal Cross-Entropy
        ce = -y_t * tf.math.log(y_p)
        focal = alpha * tf.pow(1.0 - y_p, gamma) * ce
        focal_loss = tf.reduce_mean(tf.reduce_sum(focal, axis=-1))

        return csi_ratio * csi_loss + (1.0 - csi_ratio) * focal_loss

    return hybrid_loss


def make_macro_boundary_csi_metric():
    """Unweighted mean soft CSI across the 7 foreground boundary classes (CF..DL, excluding BG)."""
    @tf.function
    def macro_csi(y_true, y_pred):
        y_t = tf.cast(y_true, tf.float32)[..., 1:]
        y_p = tf.cast(y_pred, tf.float32)[..., 1:]
        axes = [0, 1, 2, 3]
        tp = tf.reduce_sum(y_p * y_t, axis=axes)
        fp = tf.reduce_sum(y_p * (1.0 - y_t), axis=axes)
        fn = tf.reduce_sum((1.0 - y_p) * y_t, axis=axes)
        present = tf.cast((tp + fn) > 0.0, tf.float32)
        csi = tf.math.divide_no_nan(tp, tp + fp + fn)
        return tf.math.divide_no_nan(tf.reduce_sum(csi * present), tf.reduce_sum(present))

    return macro_csi


def make_core_front_csi_metric():
    """Mean soft CSI across the 4 core front types (CF, WF, SF, OF) for direct comparison with model_7."""
    @tf.function
    def front4_csi(y_true, y_pred):
        y_t = tf.cast(y_true, tf.float32)[..., 1:5]
        y_p = tf.cast(y_pred, tf.float32)[..., 1:5]
        axes = [0, 1, 2, 3]
        tp = tf.reduce_sum(y_p * y_t, axis=axes)
        fp = tf.reduce_sum(y_p * (1.0 - y_t), axis=axes)
        fn = tf.reduce_sum((1.0 - y_p) * y_t, axis=axes)
        csi = tf.math.divide_no_nan(tp, tp + fp + fn)
        return tf.reduce_mean(csi)

    return front4_csi


def main():
    parser = argparse.ArgumentParser(description="Train Phase 2 model_8 (18-channel, 8-class 3D U-Net 3+).")
    parser.add_argument("--data_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/phase2_data")
    parser.add_argument("--train_months", type=str, nargs="+",
                        default=["202104", "202105", "202107", "202108", "202110", "202112"])
    parser.add_argument("--val_months", type=str, nargs="+", default=["202205", "202207", "202212"])
    parser.add_argument("--model_dir", type=str, default="trained_model")
    parser.add_argument("--model_number", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps_per_epoch", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=4e-4)
    parser.add_argument("--dilation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=202608)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"Training on GPU: {gpus[0].name}", flush=True)
    else:
        print("WARNING: No GPU detected; training on CPU.", flush=True)

    data_root = Path(args.data_dir)
    with open(data_root / "dataset_v2_meta.json", "r", encoding="utf-8") as mf:
        ds_meta = json.load(mf)

    train_idx = Ext4MemmapIndex(data_root, args.train_months, tile_size=128)
    val_idx = Ext4MemmapIndex(data_root, args.val_months, tile_size=128)

    # Build streaming tf.data pipelines
    rng = np.random.default_rng(args.seed)

    def train_gen():
        while True:
            yield train_idx.sample_train_crop(rng, dilation=args.dilation, noise_std=0.012)

    val_list_len = len(val_idx.samples) * 6
    val_steps = max(1, val_list_len // args.batch_size)

    def val_gen():
        for item in val_idx.iter_fixed_val_crops(dilation=args.dilation, stride_snapshots=1):
            yield item

    sig = (
        tf.TensorSpec(shape=(128, 128, 5, 18), dtype=tf.float32),
        tf.TensorSpec(shape=(128, 128, 5, 8), dtype=tf.float32),
    )
    train_ds = (
        tf.data.Dataset.from_generator(train_gen, output_signature=sig)
        .batch(args.batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_generator(val_gen, output_signature=sig)
        .batch(args.batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Build 4-level 3D U-Net 3+ (18 input channels -> 8 boundary classes)
    model = models.unet_3plus(
        input_shape=(128, 128, 5, 18),
        num_classes=8,
        pool_size=(2, 2, 1),
        upsample_size=(2, 2, 1),
        levels=4,
        filter_num=[16, 32, 64, 128],
        filter_num_skip=16,
        filter_num_aggregate=64,
        kernel_size=(3, 3, 3),
        modules_per_node=2,
        batch_normalization=True,
        activation="leaky_relu",
        output_activation="softmax",
        padding="same",
        use_bias=True,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        first_encoder_connections=True,
        deep_supervision=False,
    )
    print(f"Built model_{args.model_number}: {model.count_params():,} parameters | input={model.input_shape} | output={model.output_shape}", flush=True)

    # Cosine decay learning rate with 2-epoch linear warmup
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = 2 * args.steps_per_epoch

    class WarmupCosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, max_lr, min_lr, warm_steps, tot_steps):
            super().__init__()
            self.max_lr = float(max_lr)
            self.min_lr = float(min_lr)
            self.warm_steps = float(warm_steps)
            self.tot_steps = float(tot_steps)

        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            warm_lr = self.max_lr * (step + 1.0) / tf.maximum(self.warm_steps, 1.0)
            progress = tf.clip_by_value((step - self.warm_steps) / tf.maximum(self.tot_steps - self.warm_steps, 1.0), 0.0, 1.0)
            cos_lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + tf.cos(np.pi * progress))
            return tf.where(step < self.warm_steps, warm_lr, cos_lr)

        def get_config(self):
            return {"max_lr": self.max_lr, "min_lr": self.min_lr, "warm_steps": self.warm_steps, "tot_steps": self.tot_steps}

    lr_sched = WarmupCosineSchedule(args.learning_rate, 1e-5, warmup_steps, total_steps)
    loss_fn = make_hybrid_csi_focal_loss(
        csi_weights=[0.5, 1.0, 1.2, 1.0, 1.0, 1.0, 1.2, 1.2],
        focal_alpha=[0.25, 1.0, 1.4, 1.0, 1.2, 0.9, 1.5, 1.8],
        csi_ratio=0.65,
        gamma=2.0,
        smooth=1.0,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_sched),
        loss=loss_fn,
        metrics=[make_macro_boundary_csi_metric(), make_core_front_csi_metric()],
    )

    out_dir = Path(args.model_dir) / f"model_{args.model_number}"
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out_dir / f"model_{args.model_number}.h5"
    hist_csv = out_dir / f"model_{args.model_number}_history.csv"

    callbacks = [
        ModelCheckpoint(
            filepath=str(h5_path),
            monitor="val_macro_csi",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_macro_csi",
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        CSVLogger(str(hist_csv), append=False),
    ]

    # Save properties & metadata before training so evaluation scripts always have schema
    props = {
        "model_number": args.model_number,
        "model_type": "unet_3plus",
        "phase": "phase2_v2",
        "classes": 8,
        "class_names": CLASS_NAMES_V2,
        "image_size": [128, 128],
        "deep_supervision": False,
        "first_encoder_connections": True,
        "activation": "leaky_relu",
        "filter_num": [16, 32, 64, 128],
        "filter_num_skip": 16,
        "filter_num_aggregate": 64,
        "modules_per_node": 2,
        "loss_string": "hybrid_smooth_csi_focal_ce",
        "learning_rate": args.learning_rate,
        "batch_sizes": [args.batch_size, args.batch_size],
        "steps_per_epoch": [args.steps_per_epoch, val_steps],
        "seed": args.seed,
        "train_months": args.train_months,
        "val_months": args.val_months,
        "normalization_parameters": ds_meta["normalization_parameters"],
        "dataset_properties": {
            "variables": ds_meta["variables"],
            "pressure_levels": ds_meta["pressure_levels"],
            "front_types": CLASS_NAMES_V2[1:],
            "front_dilation": args.dilation,
            "domain": "full",
            "hours_utc": ds_meta["hours_utc"],
            "normalization_parameters": ds_meta["normalization_parameters"],
        },
    }
    with open(out_dir / f"model_{args.model_number}_properties.pkl", "wb") as pf:
        pickle.dump(props, pf)
    with open(out_dir / f"model_{args.model_number}_config.json", "w", encoding="utf-8") as cf:
        json.dump(props, cf, indent=2)

    print(
        f"\n=== Starting model_{args.model_number} Training ({args.epochs} epochs × {args.steps_per_epoch} steps, "
        f"val={val_steps} batches) ===",
        flush=True,
    )
    t0 = time.time()
    model.fit(
        train_ds,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        validation_data=val_ds,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=2,
    )
    print(f"\n=== model_{args.model_number} Training Finished in {(time.time() - t0) / 60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
