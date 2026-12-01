"""
Export a trained Keras/TensorFlow 3D U-Net 3+ front model to lightweight ONNX runtimes
(FP32, FP16, and calibrated static INT8) plus a zero-dependency JSON runtime metadata
and isotonic calibration lookup table.

Existing model weights (`model_<N>.h5`) and properties (`model_<N>_properties.pkl`) are
opened strictly read-only. All exported files are written to `trained_model/model_<N>/onnx/`.
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
import pandas as pd
import tensorflow as tf
import tf2onnx
import xarray as xr

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from evaluation.evaluate_gfs_model import resolve_front_keys
from utils import data_utils


def load_phase2_calibration_tiles(phase2_data_dir: str, n_tiles: int = 24, tile_size: int = 128) -> np.ndarray:
    """Extract representative 128x128x5x18 tiles from Phase 2 float16 `.npy` snapshots for INT8 calibration."""
    x_files = sorted(glob.glob(os.path.join(phase2_data_dir, "*", "X_*.npy")))
    if not x_files:
        raise FileNotFoundError(f"No Phase 2 X_*.npy files found in {phase2_data_dir}")
    pick_idx = np.linspace(0, len(x_files) - 1, min(6, len(x_files)), dtype=int)
    tiles = []
    for idx in pick_idx:
        arr = np.load(x_files[idx]).astype(np.float32)  # (920, 320, 5, 18)
        n_lon, n_lat = arr.shape[0], arr.shape[1]
        for x0 in (64, 320, 540, min(n_lon - tile_size, 760)):
            y0 = min(n_lat - tile_size, 80)
            tiles.append(arr[x0:x0 + tile_size, y0:y0 + tile_size, :, :])
            if len(tiles) >= n_tiles:
                break
        if len(tiles) >= n_tiles:
            break
    batch = np.stack(tiles[:n_tiles], axis=0)
    print(f"  Loaded {len(batch)} real Phase 2 calibration tiles from {len(pick_idx)} snapshots: shape={batch.shape}", flush=True)
    return batch


def load_real_calibration_tiles(grib_nc_dir: str, var_order: list[str], pressure_levels: list[str],
                                norm_params: dict, n_tiles: int = 24, tile_size: int = 128) -> np.ndarray:
    """Extract representative 128x128x5x12 normalized GFS tiles for INT8 static calibration & parity tests."""
    nc_files = sorted(glob.glob(os.path.join(grib_nc_dir, "*", "gfs_*_f000_full.nc")))
    if not nc_files:
        nc_files = sorted(glob.glob(os.path.join(grib_nc_dir, "gfs_*_f000_full.nc")))
    if not nc_files:
        print("  WARNING: No GFS NetCDF files found for calibration; falling back to synthetic [0,1] tiles.", flush=True)
        rng = np.random.default_rng(42)
        return rng.uniform(0.1, 0.9, size=(n_tiles, tile_size, tile_size, len(pressure_levels), len(var_order))).astype(np.float32)

    # Pick up to 6 evenly spaced dates across available seasons
    pick_idx = np.linspace(0, len(nc_files) - 1, min(6, len(nc_files)), dtype=int)
    tiles = []
    for idx in pick_idx:
        ds = xr.open_dataset(nc_files[idx], engine="netcdf4")[var_order]
        ds = ds.sel(pressure_level=pressure_levels, longitude=slice(130.0, 359.75), latitude=slice(80.0, 0.25))
        if "forecast_hour" in ds.dims:
            ds = ds.isel(forecast_hour=0)
        if "time" in ds.dims:
            ds = ds.isel(time=0)
        norm_da = data_utils.normalize_variables(ds.copy(), normalization_parameters=norm_params).to_array()
        arr = norm_da.transpose("longitude", "latitude", "pressure_level", "variable").values.astype(np.float32)
        ds.close()

        n_lon, n_lat = arr.shape[0], arr.shape[1]
        # Grab 4 diverse geographic tiles per day (Pacific, West CONUS, East CONUS, Atlantic)
        for x0 in (64, 320, 540, min(n_lon - tile_size, 760)):
            y0 = min(n_lat - tile_size, 80)
            tiles.append(arr[x0:x0 + tile_size, y0:y0 + tile_size, :, :])
            if len(tiles) >= n_tiles:
                break
        if len(tiles) >= n_tiles:
            break

    batch = np.stack(tiles[:n_tiles], axis=0)
    print(f"  Loaded {len(batch)} real GFS calibration tiles from {len(pick_idx)} dates: shape={batch.shape}", flush=True)
    return batch


class TileCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, tiles: np.ndarray):
        self.input_name = input_name
        self.tiles = tiles
        self._idx = 0

    def get_next(self):
        if self._idx >= len(self.tiles):
            return None
        batch = self.tiles[self._idx:self._idx + 1]
        self._idx += 1
        return {self.input_name: batch}

    def rewind(self):
        self._idx = 0


def export_runtime_metadata_json(props: dict, model_number: int, front_keys: list[str], out_json: Path):
    """Serialize normalization stats, thresholds, and isotonic LUT curves to zero-dependency JSON."""
    ds_props = props["dataset_properties"]
    norm_params = props.get("normalization_parameters", data_utils.normalization_parameters)

    cal_luts = {}
    raw_cal = props.get("calibration_models", {})
    test_grid = np.linspace(0.0, 1.0, 501, dtype=np.float64)
    max_lut_err = 0.0

    for domain, front_map in raw_cal.items():
        cal_luts[domain] = {}
        for fkey, dist_map in front_map.items():
            cal_luts[domain][fkey] = {}
            for dist_label, iso in dist_map.items():
                x_thr = np.asarray(iso.X_thresholds_, dtype=np.float64)
                y_thr = np.asarray(iso.y_thresholds_, dtype=np.float64)
                # Verify np.interp matches sklearn IsotonicRegression.predict to machine precision
                err = float(np.max(np.abs(np.interp(test_grid, x_thr, y_thr) - iso.predict(test_grid))))
                max_lut_err = max(max_lut_err, err)
                cal_luts[domain][fkey][dist_label] = {
                    "x": [round(float(v), 6) for v in x_thr],
                    "y": [round(float(v), 6) for v in y_thr],
                }

    meta = {
        "model_number": int(model_number),
        "model_type": str(props.get("model_type", "unet_3plus")),
        "image_size": [int(v) for v in props.get("image_size", [128, 128])],
        "variables": list(ds_props["variables"]),
        "pressure_levels": list(ds_props["pressure_levels"]),
        "front_types": list(ds_props["front_types"]),
        "front_keys": list(front_keys),
        "normalization_parameters": {k: [float(v[0]), float(v[1])] for k, v in norm_params.items()},
        "front_obj_thresholds": props.get("front_obj_thresholds", {}),
        "calibration_luts": cal_luts,
        "calibration_lut_max_err": max_lut_err,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved runtime metadata & isotonic LUT ({out_json.stat().st_size / 1e3:.1f} KB, max LUT err={max_lut_err:.2e}): {out_json}", flush=True)


def benchmark_ort(onnx_path: Path, test_tiles: np.ndarray, ref_probs: np.ndarray,
                  providers: list[str], label: str) -> dict:
    """Measure latency and probability parity against TensorFlow FP32 reference."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active_providers = sess.get_providers()
    inp_name = sess.get_inputs()[0].name

    # Warmup on exact same batch shape so XLA/ORT JIT/allocations are excluded from steady-state latency
    _ = sess.run(None, {inp_name: test_tiles})

    t0 = time.time()
    out = sess.run(None, {inp_name: test_tiles})[0]
    elapsed_ms = (time.time() - t0) * 1000.0

    # Compare post-vertical-max front probabilities (channels 1..4) identically to operational inference
    probs = np.amax(out, axis=3)[..., 1:]
    abs_diff = np.abs(probs - ref_probs)
    mae = float(np.mean(abs_diff))
    p99 = float(np.percentile(abs_diff, 99.0))
    max_diff = float(np.max(abs_diff))

    res = {
        "label": label,
        "file": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "size_mb": round(onnx_path.stat().st_size / 1e6, 3),
        "providers": active_providers,
        "n_tiles": int(len(test_tiles)),
        "total_ms": round(elapsed_ms, 1),
        "ms_per_tile": round(elapsed_ms / len(test_tiles), 1),
        "prob_mae_vs_tf": round(mae, 6),
        "prob_p99_diff_vs_tf": round(p99, 6),
        "prob_max_diff_vs_tf": round(max_diff, 6),
    }
    print(
        f"  [{label:16s}] {res['size_mb']:6.2f} MB | {res['ms_per_tile']:6.1f} ms/tile | "
        f"MAE={mae:.6f} | P99={p99:.5f} | MaxDiff={max_diff:.5f} | providers={active_providers[0]}",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser(description="Export trained Keras model to FP32/FP16/INT8 ONNX + JSON runtime LUT.")
    parser.add_argument("--model_dir", type=str, default="trained_model")
    parser.add_argument("--model_number", type=int, default=7)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--grib_nc_dir", type=str, default="grib_nc")
    parser.add_argument("--phase2_data_dir", type=str, default=None,
                        help="Optional Phase 2 `.npy` directory for 18-channel model_8 INT8 calibration.")
    parser.add_argument("--cal_tiles", type=int, default=24)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)

    model_root = Path(args.model_dir) / f"model_{args.model_number}"
    h5_path = model_root / f"model_{args.model_number}.h5"
    props_path = model_root / f"model_{args.model_number}_properties.pkl"
    out_dir = model_root / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    props = pd.read_pickle(props_path)
    ds_props = props["dataset_properties"]
    var_order = ds_props["variables"]
    pressure_levels = ds_props["pressure_levels"]
    front_keys = resolve_front_keys(ds_props["front_types"])
    norm_params = props.get("normalization_parameters", data_utils.normalization_parameters)

    print(f"Loading Keras model (read-only): {h5_path} ({h5_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    model = tf.keras.models.load_model(h5_path, compile=False)

    # Export zero-dependency JSON metadata & isotonic calibration LUT
    meta_json = out_dir / f"model_{args.model_number}_runtime_meta.json"
    export_runtime_metadata_json(props, args.model_number, front_keys, meta_json)

    # Load real GFS tiles for calibration & parity verification
    if args.phase2_data_dir:
        cal_tiles = load_phase2_calibration_tiles(args.phase2_data_dir, n_tiles=args.cal_tiles)
    else:
        cal_tiles = load_real_calibration_tiles(
            args.grib_nc_dir, var_order, pressure_levels, norm_params, n_tiles=args.cal_tiles
        )
    test_tiles = cal_tiles[:4]

    # Reference TensorFlow prediction (warmup on exact batch shape + timed steady-state)
    _ = model.predict(test_tiles, batch_size=4, verbose=0)
    t0 = time.time()
    tf_out = model.predict(test_tiles, batch_size=4, verbose=0)
    tf_ms = (time.time() - t0) * 1000.0
    ref_probs = np.amax(tf_out, axis=3)[..., 1:]
    print(f"  [TF Baseline     ] {h5_path.stat().st_size / 1e6:6.2f} MB | {tf_ms / len(test_tiles):6.1f} ms/tile (GPU/TF)", flush=True)

    # 1. Export FP32 ONNX via tf.function (Keras 3 safe)
    fp32_path = out_dir / f"model_{args.model_number}_fp32.onnx"
    input_spec = (tf.TensorSpec((None, 128, 128, len(pressure_levels), len(var_order)), tf.float32, name="gfs_input"),)

    @tf.function(input_signature=input_spec)
    def serve_fn(gfs_input):
        return model(gfs_input, training=False)

    print(f"\nExporting FP32 ONNX (opset {args.opset})...", flush=True)
    model_proto, _ = tf2onnx.convert.from_function(
        serve_fn,
        input_signature=input_spec,
        opset=args.opset,
        output_path=str(fp32_path),
    )
    onnx.checker.check_model(str(fp32_path))
    print(f"  Exported {fp32_path} ({fp32_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. Export FP16 ONNX (FP16 weights/compute, FP32 I/O)
    fp16_path = out_dir / f"model_{args.model_number}_fp16.onnx"
    print("\nConverting FP32 ONNX -> FP16 ONNX (keep_io_types=True)...", flush=True)
    import warnings
    from onnxconverter_common import float16
    fp32_model = onnx.load(str(fp32_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fp16_model = float16.convert_float_to_float16(
            fp32_model,
            keep_io_types=True,
            op_block_list=["Softmax", "Resize", "BatchNormalization"],
        )
    onnx.save(fp16_model, str(fp16_path))
    print(f"  Exported {fp16_path} ({fp16_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 3. Export Static QDQ INT8 ONNX calibrated on real GFS tiles
    prep_path = out_dir / f".model_{args.model_number}_prep.onnx"
    int8_path = out_dir / f"model_{args.model_number}_int8.onnx"
    print(f"\nQuantizing FP32 ONNX -> Static QDQ INT8 ({len(cal_tiles)} real GFS tiles)...", flush=True)
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
    except ImportError:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    sess_tmp = ort.InferenceSession(str(prep_path), providers=["CPUExecutionProvider"])
    inp_name = sess_tmp.get_inputs()[0].name
    del sess_tmp

    reader = TileCalibrationReader(inp_name, cal_tiles)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        per_channel=True,
    )
    prep_path.unlink(missing_ok=True)
    print(f"  Exported {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 4. Run Parity & Latency Benchmarks
    print("\n=== ONNX Parity & Latency Benchmarks (4 real GFS tiles) ===", flush=True)
    avail = ort.get_available_providers()
    print(f"Available ORT providers: {avail}", flush=True)

    results = [{
        "label": "TF_FP32_Baseline",
        "file": h5_path.name,
        "size_bytes": h5_path.stat().st_size,
        "size_mb": round(h5_path.stat().st_size / 1e6, 3),
        "providers": ["TensorFlow_GPU" if gpus else "TensorFlow_CPU"],
        "n_tiles": int(len(test_tiles)),
        "total_ms": round(tf_ms, 1),
        "ms_per_tile": round(tf_ms / len(test_tiles), 1),
        "prob_mae_vs_tf": 0.0,
        "prob_p99_diff_vs_tf": 0.0,
        "prob_max_diff_vs_tf": 0.0,
    }]

    if "CUDAExecutionProvider" in avail:
        results.append(benchmark_ort(fp32_path, test_tiles, ref_probs, ["CUDAExecutionProvider", "CPUExecutionProvider"], "ORT_FP32_CUDA"))
        results.append(benchmark_ort(fp16_path, test_tiles, ref_probs, ["CUDAExecutionProvider", "CPUExecutionProvider"], "ORT_FP16_CUDA"))

    results.append(benchmark_ort(fp32_path, test_tiles, ref_probs, ["CPUExecutionProvider"], "ORT_FP32_CPU"))
    results.append(benchmark_ort(fp16_path, test_tiles, ref_probs, ["CPUExecutionProvider"], "ORT_FP16_CPU"))
    results.append(benchmark_ort(int8_path, test_tiles, ref_probs, ["CPUExecutionProvider"], "ORT_INT8_CPU"))

    bench_json = out_dir / "onnx_benchmark.json"
    with open(bench_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved ONNX benchmark results: {bench_json}", flush=True)


if __name__ == "__main__":
    main()
