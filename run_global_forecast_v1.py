"""
Phase 1 Operational Global & Lightweight Laptop Front Forecast Runner (v1).

Key upgrades over `run_live_forecast.py` (which remains untouched for the existing 6-hourly automation):
1. Global NH + SH Coverage (`--domain global`, 0-359.75 deg E, 90S-90N):
   - Circular prime-meridian longitude wrapping (zero seam across 0 deg / 180 deg).
   - Coriolis-preserving Southern Hemisphere mirroring: flips SH latitude axis and negates
     raw meridional wind (v -> -v) BEFORE normalization, runs inference, flips back, and
     smoothly cross-fades across the [-4S, +4N] equatorial belt.
2. Minimum-Hardware Lightweight ONNX Backend (`--backend onnx`, default):
   - Zero TensorFlow, CUDA, or scikit-learn imports required!
   - Pure-NumPy thermodynamic derivation (bit-for-bit parity with `utils/variables.py`) and
     JSON piecewise-linear isotonic calibration LUT (`model_<N>_runtime_meta.json`).
   - Supports FP32, FP16, and calibrated INT8 ONNX models across GPU (CUDA/DirectML/CoreML)
     or pure laptop CPU-only (`--device cpu`).
3. Global & Regional Synoptic Products saved separately under `forecasts_global/`:
   - Global Robinson map + CONUS + Europe/North Atlantic (Prime Meridian check) +
     Southern Hemisphere Australia/NZ/Southern Ocean zooms, compressed NetCDF4, RFC 7946
     GeoJSON, animated GIFs, and detailed latency/RAM telemetry manifest.
"""

import argparse
import datetime
import io
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import psutil
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import binary_closing, gaussian_filter
from skimage.morphology import remove_small_objects, skeletonize
from urllib3.util.retry import Retry
import xarray as xr


# Exact 25 predictor GRIB2 records + 1 optional MSLP record for synoptic map contours
REQUIRED_GFS_RECORDS = {
    ("TMP", "1000 mb"), ("UGRD", "1000 mb"), ("VGRD", "1000 mb"), ("RH", "1000 mb"), ("HGT", "1000 mb"),
    ("TMP", "950 mb"),  ("UGRD", "950 mb"),  ("VGRD", "950 mb"),  ("RH", "950 mb"),  ("HGT", "950 mb"),
    ("TMP", "900 mb"),  ("UGRD", "900 mb"),  ("VGRD", "900 mb"),  ("RH", "900 mb"),  ("HGT", "900 mb"),
    ("TMP", "850 mb"),  ("UGRD", "850 mb"),  ("VGRD", "850 mb"),  ("RH", "850 mb"),  ("HGT", "850 mb"),
    ("PRES", "surface"),
    ("TMP", "0.995 sigma level"), ("UGRD", "0.995 sigma level"),
    ("VGRD", "0.995 sigma level"), ("RH", "0.995 sigma level"),
}
OPTIONAL_GFS_RECORDS = {("PRMSL", "mean sea level")}

FRONT_SHORT_CODES = {
    "MERGED-CF": "CF",
    "MERGED-WF": "WF",
    "MERGED-SF": "SF",
    "MERGED-OF": "OF",
}
FRONT_HEX_COLORS = {
    "MERGED-CF": "#0050C8",
    "MERGED-WF": "#D62728",
    "MERGED-SF": "#1F9D2B",
    "MERGED-OF": "#7B2CBF",
}
FRONT_CMAPS = {
    "MERGED-CF": "Blues",
    "MERGED-WF": "Reds",
    "MERGED-SF": "Greens",
    "MERGED-OF": "Purples",
}
FRONT_DISPLAY_NAMES = {
    "MERGED-CF": "Cold Front",
    "MERGED-WF": "Warm Front",
    "MERGED-SF": "Stationary Front",
    "MERGED-OF": "Occluded Front",
}

# Physical constants matching utils/variables.py bit-for-bit
RD = 287.04
RV = 461.5
CPD = 1005.7
KD = RD / CPD
EPSILON = RD / RV
E_KNOT = 611.2
LV = 2.257e6


def _write_bytes_atomic(out_path: Path, payload: bytes, retries: int = 5):
    """Write bytes atomically via temp file + retry replace (WSL2/NTFS DrvFS lock-safe)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    last_exc = None
    for attempt in range(retries):
        try:
            with open(tmp_path, "wb") as f:
                f.write(payload)
            os.replace(tmp_path, out_path)
            return
        except OSError as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            time.sleep(0.4 * (attempt + 1))
    raise last_exc


def make_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FrontFinder-GlobalRunner/1.0"})
    return session


def aws_gfs_base_url(cycle_dt: datetime.datetime, fhr: int) -> str:
    ymd = cycle_dt.strftime("%Y%m%d")
    hh = cycle_dt.strftime("%H")
    if cycle_dt < datetime.datetime(2021, 3, 22, 0, tzinfo=datetime.timezone.utc):
        return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/gfs.t{hh}z.pgrb2.0p25.f{fhr:03d}"
    return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhr:03d}"


def nomads_gfs_filter_url(cycle_dt: datetime.datetime, fhr: int) -> str:
    ymd = cycle_dt.strftime("%Y%m%d")
    hh = cycle_dt.strftime("%H")
    return (
        "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
        f"?file=gfs.t{hh}z.pgrb2.0p25.f{fhr:03d}"
        "&lev_1000_mb=on&lev_950_mb=on&lev_900_mb=on&lev_850_mb=on"
        "&lev_surface=on&lev_0.995_sigma_level=on&lev_mean_sea_level=on"
        "&var_TMP=on&var_UGRD=on&var_VGRD=on&var_RH=on&var_HGT=on&var_PRES=on&var_PRMSL=on"
        f"&dir=%2Fgfs.{ymd}%2F{hh}%2Fatmos"
    )


def parse_cycle_arg(cycle_str: str, max_fhr: int, session: requests.Session,
                    source: str = "auto") -> datetime.datetime:
    if cycle_str.lower() != "latest":
        clean = cycle_str.replace("T", "").replace("-", "").replace(":", "").replace("Z", "").replace("z", "")
        if len(clean) != 10 or not clean.isdigit():
            raise ValueError(f"Invalid --cycle '{cycle_str}'. Use 'latest', 'YYYYMMDDHH', or 'YYYY-MM-DD-HH'.")
        dt = datetime.datetime.strptime(clean, "%Y%m%d%H").replace(tzinfo=datetime.timezone.utc)
        if dt.hour not in (0, 6, 12, 18):
            raise ValueError(f"GFS cycles run at 00, 06, 12, 18 UTC (got {dt.hour:02d}Z).")
        return dt

    now = datetime.datetime.now(datetime.timezone.utc)
    base_hour = (now.hour // 6) * 6
    anchor = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)

    print(f"Probing latest complete GFS 0.25-deg cycle (checking up to F{max_fhr:03d})...", flush=True)
    for step in range(10):
        cand = anchor - datetime.timedelta(hours=6 * step)
        if source in ("auto", "aws"):
            try:
                r = session.head(aws_gfs_base_url(cand, max_fhr) + ".idx", timeout=12)
                if r.status_code == 200:
                    print(f"  Selected live cycle from AWS S3: {cand:%Y-%m-%d %H}Z", flush=True)
                    return cand
            except requests.RequestException:
                pass
        if source in ("auto", "nomads"):
            ymd, hh = cand.strftime("%Y%m%d"), cand.strftime("%H")
            url = f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{max_fhr:03d}.idx"
            try:
                r = session.head(url, timeout=12)
                if r.status_code == 200:
                    print(f"  Selected live cycle from NOMADS: {cand:%Y-%m-%d %H}Z", flush=True)
                    return cand
            except requests.RequestException:
                pass

    raise RuntimeError(f"Could not locate an available GFS cycle with F{max_fhr:03d} within the last 60 hours.")


def _parse_idx_byte_ranges(idx_text: str):
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    parsed = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) >= 5:
            parsed.append((int(parts[1]), parts[3], parts[4]))

    wanted = REQUIRED_GFS_RECORDS | OPTIONAL_GFS_RECORDS
    matched_keys = set()
    raw_ranges = []
    for i, (offset, var, lvl) in enumerate(parsed):
        key = (var, lvl)
        if key in wanted and key not in matched_keys:
            matched_keys.add(key)
            end_byte = parsed[i + 1][0] - 1 if (i + 1) < len(parsed) else None
            raw_ranges.append((offset, end_byte))

    raw_ranges.sort(key=lambda x: x[0])
    coalesced = []
    for start, end in raw_ranges:
        if coalesced and coalesced[-1][1] is not None and start == coalesced[-1][1] + 1:
            coalesced[-1] = (coalesced[-1][0], end)
        else:
            coalesced.append((start, end))
    return coalesced, matched_keys


def download_gfs_subset(cycle_dt: datetime.datetime, fhr: int, dest_path: Path,
                        session: requests.Session, source: str = "auto") -> tuple[Path, float, float]:
    """Download 26 global GFS GRIB2 records (~23 MB). Returns (path, size_mb, download_sec)."""
    if dest_path.is_file() and dest_path.stat().st_size > 1_000_000:
        sz_mb = dest_path.stat().st_size / 1e6
        print(f"  [F{fhr:03d}] Using cached subset GRIB2 ({sz_mb:.1f} MB)", flush=True)
        return dest_path, sz_mb, 0.0

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".grib2.part")

    if source in ("auto", "aws"):
        base_url = aws_gfs_base_url(cycle_dt, fhr)
        try:
            t0 = time.time()
            idx_resp = session.get(base_url + ".idx", timeout=20)
            idx_resp.raise_for_status()
            ranges, matched = _parse_idx_byte_ranges(idx_resp.text)
            missing = REQUIRED_GFS_RECORDS - matched
            if missing:
                raise ValueError(f"Missing required records in S3 .idx: {sorted(missing)}")

            total_bytes = 0
            with open(tmp_path, "wb") as fout:
                for start, end in ranges:
                    hdr = {"Range": f"bytes={start}-{end}" if end is not None else f"bytes={start}-"}
                    r = session.get(base_url, headers=hdr, timeout=45)
                    r.raise_for_status()
                    fout.write(r.content)
                    total_bytes += len(r.content)

            tmp_path.replace(dest_path)
            dt_sec = time.time() - t0
            sz_mb = total_bytes / 1e6
            print(f"  [F{fhr:03d}] Downloaded {len(matched)} records via AWS S3 ({len(ranges)} chunks, {sz_mb:.1f} MB in {dt_sec:.1f}s)", flush=True)
            return dest_path, sz_mb, dt_sec
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            if source == "aws":
                raise
            print(f"  [F{fhr:03d}] AWS S3 failed ({exc}); falling back to NOMADS...", flush=True)

    t0 = time.time()
    url = nomads_gfs_filter_url(cycle_dt, fhr)
    with session.get(url, stream=True, timeout=90) as r:
        r.raise_for_status()
        total_bytes = 0
        with open(tmp_path, "wb") as fout:
            for chunk in r.iter_content(chunk_size=1 << 18):
                if chunk:
                    fout.write(chunk)
                    total_bytes += len(chunk)
    if total_bytes < 1_000_000:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"NOMADS GRIB filter returned unexpectedly small file ({total_bytes} B) for F{fhr:03d}.")
    tmp_path.replace(dest_path)
    dt_sec = time.time() - t0
    sz_mb = total_bytes / 1e6
    print(f"  [F{fhr:03d}] Downloaded subset GRIB2 via NOMADS ({sz_mb:.1f} MB in {dt_sec:.1f}s)", flush=True)
    return dest_path, sz_mb, dt_sec


def _derive_and_normalize_numpy(T: np.ndarray, u: np.ndarray, v: np.ndarray, RH: np.ndarray,
                                P: np.ndarray, sp_z: np.ndarray,
                                var_order: list[str], pressure_levels: list[str],
                                norm_params: dict) -> np.ndarray:
    """
    Pure-NumPy thermodynamic derivation + min-max normalization matching utils/variables.py
    and utils/data_utils.py bit-for-bit without importing TensorFlow.

    Inputs have shape (Z, lat, lon). Returns float32 array of shape (lon, lat, Z, V).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Vapor pressure & specific humidity
        es = E_KNOT * np.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / T)))
        e = RH * es
        w = EPSILON * e / (P - e)
        q = w / (w + 1.0)

        # Dewpoint (Vaisala 2013; T in K so T >= 0 branch matches utils/variables.py)
        vap_pres_hpa = (P * q) / (0.622 + 0.378 * q) / 100.0
        Td = (240.7263 / ((7.591386 / np.log10(vap_pres_hpa / 6.116441)) - 1.0)) + 273.15

        # Mixing ratio & virtual temperature
        e_td = E_KNOT * np.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / Td)))
        r_kgkg = EPSILON * e_td / (P - e_td)
        Tv = T * (1.0 + (r_kgkg / EPSILON)) / (1.0 + r_kgkg)
        r = r_kgkg * 1000.0  # g/kg

        # Potential, virtual potential, and equivalent potential temperature
        exner = np.power(1e5 / P, KD)
        theta = T * exner
        theta_v = Tv * exner
        rh_td = np.exp((LV / RV) * (1.0 / T - 1.0 / Td))
        theta_e = theta * np.power(rh_td, -r_kgkg * RV / CPD) * np.exp(LV * r_kgkg / (CPD * T))

    raw_map = {
        "T": T, "Td": Td, "Tv": Tv, "theta": theta, "theta_e": theta_e, "theta_v": theta_v,
        "RH": RH, "r": r, "q": q, "u": u, "v": v, "sp_z": sp_z,
    }

    n_z, n_lat, n_lon = T.shape
    n_vars = len(var_order)
    out = np.empty((n_lon, n_lat, n_z, n_vars), dtype=np.float32)

    for v_idx, vname in enumerate(var_order):
        arr = raw_map[vname].astype(np.float64, copy=False)  # (Z, lat, lon)
        for z_idx, plvl in enumerate(pressure_levels):
            max_val, min_val = norm_params[f"{vname}_{plvl}"]
            norm_slice = np.nan_to_num((arr[z_idx] - min_val) / (max_val - min_val))
            out[:, :, z_idx, v_idx] = norm_slice.T.astype(np.float32)
    return out


def load_raw_gfs_fields(grib_path: Path, pressure_levels: list[str],
                        domain: str = "global"):
    """Load raw unnormalized GFS fields (Z, lat, lon) + MSLP (lat, lon) from subset GRIB2."""
    pl_numeric = [int(lvl) for lvl in pressure_levels if lvl != "surface"]

    def _open(filter_keys: dict) -> xr.Dataset:
        ds = xr.open_dataset(
            str(grib_path),
            engine="cfgrib",
            backend_kwargs={"filter_by_keys": filter_keys, "indexpath": ""},
        )
        if ds["latitude"].values[0] < ds["latitude"].values[-1]:
            ds = ds.sortby("latitude", ascending=False)
        if domain == "regional":
            ds = ds.sel(longitude=slice(130.0, 359.75), latitude=slice(80.0, 0.25))
        return ds

    pl_ds = _open({"typeOfLevel": "isobaricInhPa"}).sel(isobaricInhPa=pl_numeric)
    sp_ds = _open({"typeOfLevel": "surface", "stepType": "instant"})
    sig_ds = _open({"typeOfLevel": "sigma", "stepType": "instant"})

    lons = pl_ds["longitude"].values.astype(np.float64)
    lats = pl_ds["latitude"].values.astype(np.float64)

    T_pl = pl_ds["t"].values.astype(np.float32)
    u_pl = pl_ds["u"].values.astype(np.float32)
    v_pl = pl_ds["v"].values.astype(np.float32)
    RH_pl = (pl_ds["r"].values / 100.0).astype(np.float32)
    z_pl = (pl_ds["gh"].values / 10.0).astype(np.float32)
    P_pl = np.empty_like(T_pl)
    for i, lvl in enumerate(pl_numeric):
        P_pl[i, ...] = float(lvl) * 100.0

    sp_pa = sp_ds["sp"].values.astype(np.float32)[np.newaxis, ...]
    T_sfc = sig_ds["t"].values.astype(np.float32)[np.newaxis, ...]
    u_sfc = sig_ds["u"].values.astype(np.float32)[np.newaxis, ...]
    v_sfc = sig_ds["v"].values.astype(np.float32)[np.newaxis, ...]
    RH_sfc = (sig_ds["r"].values / 100.0).astype(np.float32)[np.newaxis, ...]

    pl_ds.close()
    sp_ds.close()
    sig_ds.close()

    mslp_hpa = None
    try:
        msl_ds = _open({"typeOfLevel": "meanSea"})
        if "prmsl" in msl_ds:
            mslp_hpa = (msl_ds["prmsl"].values / 100.0).astype(np.float32)
        msl_ds.close()
    except Exception:
        mslp_hpa = None

    raw = {
        "T": np.concatenate([T_sfc, T_pl], axis=0),
        "u": np.concatenate([u_sfc, u_pl], axis=0),
        "v": np.concatenate([v_sfc, v_pl], axis=0),
        "RH": np.concatenate([RH_sfc, RH_pl], axis=0),
        "P": np.concatenate([sp_pa, P_pl], axis=0),
        "sp_z": np.concatenate([sp_pa / 100.0, z_pl], axis=0),
    }
    return raw, mslp_hpa, lons, lats


class InferenceEngine:
    """Unified TensorFlow or zero-TF ONNX Runtime inference engine."""

    def __init__(self, backend: str, model_root: Path, model_number: int,
                 precision: str = "fp16", device: str = "auto",
                 cpu_threads: int = 0, batch_size: int = 4):
        self.backend = backend
        self.batch_size = batch_size
        self.active_provider = ""

        if backend == "onnx":
            import onnxruntime as ort

            if device in ("auto", "gpu") and hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass

            onnx_path = model_root / "onnx" / f"model_{model_number}_{precision}.onnx"
            if not onnx_path.is_file():
                raise FileNotFoundError(
                    f"ONNX model not found: {onnx_path}. Run `python export_onnx.py --model_number {model_number}` first."
                )

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if cpu_threads > 0:
                sess_opts.intra_op_num_threads = cpu_threads

            avail = ort.get_available_providers()
            if device == "cpu":
                providers = ["CPUExecutionProvider"]
            elif device == "gpu":
                gpu_cands = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider") if p in avail]
                providers = gpu_cands + ["CPUExecutionProvider"]
            else:
                providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail]

            self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.num_classes = int(self.session.get_outputs()[0].shape[-1])
            self.active_provider = self.session.get_providers()[0]
            self.model_size_mb = onnx_path.stat().st_size / 1e6
            self.model_file = str(onnx_path)
            print(
                f"Loaded ONNX Engine: {onnx_path.name} ({self.model_size_mb:.2f} MB) | "
                f"provider={self.active_provider} | batch_size={batch_size}",
                flush=True,
            )

        elif backend == "tf":
            import tensorflow as tf
            gpus = tf.config.list_physical_devices("GPU")
            if device == "cpu":
                tf.config.set_visible_devices([], "GPU")
                self.active_provider = "TensorFlow_CPU"
            elif gpus:
                tf.config.experimental.set_memory_growth(gpus[0], True)
                self.active_provider = f"TensorFlow_GPU ({gpus[0].name})"
            else:
                self.active_provider = "TensorFlow_CPU"

            h5_path = model_root / f"model_{model_number}.h5"
            self.tf_model = tf.keras.models.load_model(h5_path, compile=False)
            self.num_classes = int(self.tf_model.output_shape[-1])
            self.model_size_mb = h5_path.stat().st_size / 1e6
            self.model_file = str(h5_path)
            print(
                f"Loaded TensorFlow Engine: {h5_path.name} ({self.model_size_mb:.2f} MB) | "
                f"provider={self.active_provider} | batch_size={batch_size}",
                flush=True,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def predict_tiles(self, tiles_batch: np.ndarray) -> np.ndarray:
        """Run batched inference on (N, 128, 128, 5, 12) tiles -> (N, 128, 128, num_classes) after vertical max."""
        n = len(tiles_batch)
        outs = []
        for i in range(0, n, self.batch_size):
            chunk = np.ascontiguousarray(tiles_batch[i:i + self.batch_size], dtype=np.float32)
            if self.backend == "onnx":
                pred = self.session.run(None, {self.input_name: chunk})[0]
            else:
                pred = self.tf_model.predict(chunk, batch_size=len(chunk), verbose=0)
            if pred.ndim == 5:
                pred = np.amax(pred, axis=3)
            outs.append(pred.astype(np.float32, copy=False))
        return np.concatenate(outs, axis=0)


def predict_grid_hanning(engine: InferenceEngine, norm_arr: np.ndarray,
                         tile_size: int = 128, stride: int = 64,
                         circular_lon: bool = False) -> np.ndarray:
    """
    Sliding-window Hanning-blended inference on (lon, lat, z, vars).
    When `circular_lon=True`, wraps 64 columns circularly on west & east edges so
    0 deg / 360 deg (Prime Meridian) has zero tile seam.
    Returns (lat, lon, num_front_classes) excluding background class 0.
    """
    orig_lon = norm_arr.shape[0]
    pad_lon = 64 if circular_lon else 0
    if pad_lon > 0:
        work = np.concatenate([norm_arr[-pad_lon:], norm_arr, norm_arr[:pad_lon]], axis=0)
    else:
        work = norm_arr

    n_lon, n_lat = work.shape[0], work.shape[1]
    lon_starts = list(range(0, max(1, n_lon - tile_size + 1), stride))
    if lon_starts[-1] + tile_size < n_lon:
        lon_starts.append(n_lon - tile_size)
    lat_starts = list(range(0, max(1, n_lat - tile_size + 1), stride))
    if lat_starts[-1] + tile_size < n_lat:
        lat_starts.append(n_lat - tile_size)

    tiles = []
    coords = []
    for x0 in lon_starts:
        for y0 in lat_starts:
            tiles.append(work[x0:x0 + tile_size, y0:y0 + tile_size, :, :])
            coords.append((x0, y0))

    preds = engine.predict_tiles(np.stack(tiles, axis=0))

    win_1d = np.maximum(np.hanning(tile_size).astype(np.float32), 0.05)
    win_2d = np.outer(win_1d, win_1d)[:, :, np.newaxis]

    prob_sum = np.zeros((n_lon, n_lat, engine.num_classes), dtype=np.float32)
    weight_sum = np.zeros((n_lon, n_lat, 1), dtype=np.float32)
    for idx, (x0, y0) in enumerate(coords):
        prob_sum[x0:x0 + tile_size, y0:y0 + tile_size, :] += preds[idx] * win_2d
        weight_sum[x0:x0 + tile_size, y0:y0 + tile_size, :] += win_2d

    stitched = prob_sum / np.maximum(weight_sum, 1e-6)
    if pad_lon > 0:
        stitched = stitched[pad_lon:pad_lon + orig_lon]
    return np.transpose(stitched[..., 1:], (1, 0, 2))


def predict_global_equivariant(engine: InferenceEngine, raw: dict, lats: np.ndarray,
                               var_order: list[str], pressure_levels: list[str],
                               norm_params: dict, stride: int = 64) -> tuple[np.ndarray, float, float]:
    """
    Coriolis-equivariant global NH + SH inference (90N -> 90S, 0 -> 359.75E):
      1. NH band (+90N to -8S): standard orientation + circular Prime Meridian wrap.
      2. SH band (+8N to -90S): mirror latitude axis (lat[::-1]) AND negate raw meridional
         wind (v -> -v) BEFORE normalization so SH clockwise cyclones & poleward-south
         baroclinic zones match NH training physics identically; mirror probabilities back.
      3. Smooth raised-cosine cross-fade across [-4S, +4N] equatorial belt.
    Returns (raw_probs (lat, lon, 4), prep_sec, infer_sec).
    """
    t_prep = 0.0
    t_inf = 0.0

    nh_idx = np.where(lats >= -8.0)[0]
    sh_idx = np.where(lats <= 8.0)[0]

    # --- 1. Northern Hemisphere band ---
    t0 = time.time()
    nh_norm = _derive_and_normalize_numpy(
        raw["T"][:, nh_idx, :], raw["u"][:, nh_idx, :], raw["v"][:, nh_idx, :],
        raw["RH"][:, nh_idx, :], raw["P"][:, nh_idx, :], raw["sp_z"][:, nh_idx, :],
        var_order, pressure_levels, norm_params,
    )
    t_prep += time.time() - t0

    t0 = time.time()
    nh_probs = predict_grid_hanning(engine, nh_norm, stride=stride, circular_lon=True)
    t_inf += time.time() - t0
    del nh_norm

    # --- 2. Southern Hemisphere band (Coriolis-mirrored: lat[::-1] and v -> -v) ---
    t0 = time.time()
    sh_rev = sh_idx[::-1]
    sh_norm = _derive_and_normalize_numpy(
        raw["T"][:, sh_rev, :], raw["u"][:, sh_rev, :], -raw["v"][:, sh_rev, :],
        raw["RH"][:, sh_rev, :], raw["P"][:, sh_rev, :], raw["sp_z"][:, sh_rev, :],
        var_order, pressure_levels, norm_params,
    )
    t_prep += time.time() - t0

    t0 = time.time()
    sh_probs_mirrored = predict_grid_hanning(engine, sh_norm, stride=stride, circular_lon=True)
    t_inf += time.time() - t0
    del sh_norm

    # Flip SH probabilities back to match original descending latitude ordering (+8N -> -90S)
    sh_probs = sh_probs_mirrored[::-1, :, :]

    # --- 3. Stitch hemispheres with smooth raised-cosine blend across [-4S, +4N] ---
    n_lat, n_lon = len(lats), raw["T"].shape[2]
    n_fronts = nh_probs.shape[-1]
    full_probs = np.zeros((n_lat, n_lon, n_fronts), dtype=np.float32)

    nh_full = np.zeros_like(full_probs)
    sh_full = np.zeros_like(full_probs)
    nh_full[nh_idx] = nh_probs
    sh_full[sh_idx] = sh_probs

    w_nh = np.clip(0.5 * (1.0 + np.sin(np.pi * np.clip(lats, -4.0, 4.0) / 8.0)), 0.0, 1.0).astype(np.float32)
    w_nh = w_nh[:, np.newaxis, np.newaxis]
    full_probs = w_nh * nh_full + (1.0 - w_nh) * sh_full
    return full_probs, t_prep, t_inf


def apply_calibration_lut(raw_probs: np.ndarray, front_keys: list[str], meta: dict,
                          calibration_km: int, domain_key: str = "full") -> np.ndarray:
    """Apply zero-dependency JSON piecewise-linear isotonic calibration lookup tables."""
    if calibration_km <= 0:
        return raw_probs.copy()
    luts = meta.get("calibration_luts", {}).get(domain_key, {})
    if not luts:
        return raw_probs.copy()

    cal_probs = np.empty_like(raw_probs, dtype=np.float32)
    dist_key = f"{calibration_km} km"
    for k_idx, fkey in enumerate(front_keys):
        curve = luts.get(fkey, {}).get(dist_key)
        if curve is None:
            cal_probs[..., k_idx] = raw_probs[..., k_idx]
        else:
            x_arr = np.asarray(curve["x"], dtype=np.float32)
            y_arr = np.asarray(curve["y"], dtype=np.float32)
            cal_probs[..., k_idx] = np.interp(raw_probs[..., k_idx], x_arr, y_arr).astype(np.float32)
    return cal_probs


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _polyline_length_km(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    return sum(_haversine_km(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1))


def _chaikin_smooth(pts: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return pts
    cur = pts
    for _ in range(iterations):
        nxt = [cur[0]]
        for i in range(len(cur) - 1):
            x0, y0 = cur[i]
            x1, y1 = cur[i + 1]
            nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _trace_skeleton_paths(skel: np.ndarray) -> list[list[tuple[int, int]]]:
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return []
    nodes = set(zip(ys.tolist(), xs.tolist()))
    adj = {}
    for (y, x) in nodes:
        adj[(y, x)] = [
            (y + dy, x + dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy != 0 or dx != 0) and (y + dy, x + dx) in nodes
        ]

    visited_edges = set()
    paths = []

    def _ek(a, b):
        return (a, b) if a <= b else (b, a)

    for start in [n for n, nbrs in adj.items() if len(nbrs) != 2]:
        for nb in adj[start]:
            ek = _ek(start, nb)
            if ek in visited_edges:
                continue
            path = [start, nb]
            visited_edges.add(ek)
            prev, cur = start, nb
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                nxt = n1 if n0 == prev else n0
                ek2 = _ek(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)

    for n, nbrs in adj.items():
        for nb in nbrs:
            ek = _ek(n, nb)
            if ek in visited_edges:
                continue
            path = [n, nb]
            visited_edges.add(ek)
            prev, cur = n, nb
            while True:
                cands = [c for c in adj[cur] if c != prev]
                if not cands:
                    break
                nxt = cands[0]
                ek2 = _ek(cur, nxt)
                if ek2 in visited_edges:
                    if nxt == n:
                        path.append(n)
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)
    return paths


def _split_antimeridian_rfc7946(pts_360: list[tuple[float, float]]) -> list[list[list[float]]]:
    segments = []
    current = []

    def _to_180(lon360: float) -> float:
        return lon360 - 360.0 if lon360 > 180.0 else lon360

    for i, (lon360, lat) in enumerate(pts_360):
        lon180 = _to_180(lon360)
        if i > 0:
            prev_lon360, prev_lat = pts_360[i - 1]
            prev_lon180 = _to_180(prev_lon360)
            if abs(lon180 - prev_lon180) > 180.0:
                denom = lon360 - prev_lon360
                t = (180.0 - prev_lon360) / denom if abs(denom) > 1e-9 else 0.5
                lat_cross = prev_lat + t * (lat - prev_lat)
                edge_prev = 180.0 if prev_lon180 > 0 else -180.0
                current.append([round(edge_prev, 3), round(lat_cross, 3)])
                if len(current) >= 2:
                    segments.append(current)
                current = [[round(-edge_prev, 3), round(lat_cross, 3)]]
        current.append([round(lon180, 3), round(lat, 3)])
    if len(current) >= 2:
        segments.append(current)
    return segments


def extract_deterministic_fronts(raw_probs: np.ndarray, cal_probs: np.ndarray,
                                 lons: np.ndarray, lats: np.ndarray,
                                 front_keys: list[str], raw_thresholds: dict[str, float],
                                 min_front_km: float, init_iso: str, valid_iso: str,
                                 fhr: int):
    n_lat, n_lon, n_fronts = raw_probs.shape
    exceeds = np.zeros((n_lat, n_lon, n_fronts), dtype=bool)
    for k_idx, fkey in enumerate(front_keys):
        exceeds[..., k_idx] = raw_probs[..., k_idx] >= raw_thresholds[fkey]

    masked_cal = np.where(exceeds, cal_probs, -1.0)
    winner = np.argmax(masked_cal, axis=-1)
    any_front = np.any(exceeds, axis=-1)

    skel_masks = np.zeros((n_lat, n_lon, n_fronts), dtype=np.uint8)
    plot_segments_180 = {fk: [] for fk in front_keys}
    geojson_features = []
    hemisphere_counts = {"NH": {FRONT_SHORT_CODES.get(fk, fk): 0 for fk in front_keys},
                         "SH": {FRONT_SHORT_CODES.get(fk, fk): 0 for fk in front_keys}}

    for k_idx, fkey in enumerate(front_keys):
        cls_mask = any_front & (winner == k_idx)
        if not np.any(cls_mask):
            continue
        cls_mask = binary_closing(cls_mask, structure=np.ones((3, 3), dtype=bool))
        try:
            cls_mask = remove_small_objects(cls_mask, max_size=4, connectivity=2)
        except TypeError:
            cls_mask = remove_small_objects(cls_mask, min_size=5, connectivity=2)
        if not np.any(cls_mask):
            continue

        skel = skeletonize(cls_mask)
        skel_masks[..., k_idx] = skel.astype(np.uint8)

        for path in _trace_skeleton_paths(skel):
            if len(path) < 2:
                continue
            pts_360 = [(float(lons[x]), float(lats[y])) for (y, x) in path]
            length_km = _polyline_length_km(pts_360)
            if length_km < min_front_km:
                continue

            smooth_360 = _chaikin_smooth(pts_360, iterations=2)
            segs_180 = _split_antimeridian_rfc7946(smooth_360)
            if not segs_180:
                continue
            plot_segments_180[fkey].extend(segs_180)

            ys = [y for (y, _) in path]
            xs = [x for (_, x) in path]
            mean_lat = float(np.mean([lats[y] for y in ys]))
            hemi = "NH" if mean_lat >= 0.0 else "SH"
            code = FRONT_SHORT_CODES.get(fkey, fkey)
            hemisphere_counts[hemi][code] += 1

            geom = (
                {"type": "LineString", "coordinates": segs_180[0]}
                if len(segs_180) == 1
                else {"type": "MultiLineString", "coordinates": segs_180}
            )
            geojson_features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "front_type": code,
                    "front_key": fkey,
                    "front_name": FRONT_DISPLAY_NAMES.get(fkey, fkey),
                    "hemisphere": hemi,
                    "init_time": init_iso,
                    "valid_time": valid_iso,
                    "forecast_hour": int(fhr),
                    "length_km": round(length_km, 1),
                    "mean_prob_calibrated": round(float(np.mean(cal_probs[ys, xs, k_idx])), 3),
                    "max_prob_calibrated": round(float(np.max(cal_probs[ys, xs, k_idx])), 3),
                    "mean_prob_raw": round(float(np.mean(raw_probs[ys, xs, k_idx])), 3),
                    "stroke": FRONT_HEX_COLORS.get(fkey, "#333333"),
                    "stroke-width": 2.5,
                },
            })

    return skel_masks, plot_segments_180, geojson_features, hemisphere_counts


def plot_synoptic_map(cal_probs: np.ndarray, plot_segments_180: dict,
                      mslp_hpa: np.ndarray | None, lons: np.ndarray, lats: np.ndarray,
                      front_keys: list[str], cycle_dt: datetime.datetime,
                      valid_dt: datetime.datetime, fhr: int, model_number: int,
                      calibration_km: int, map_view: str, backend_tag: str,
                      out_path: Path, is_global_grid: bool = True):
    """Render global (Robinson) or regional (CONUS, Europe/Prime-Meridian, SH/Aus-NZ) synoptic maps."""
    if map_view == "global":
        proj = ccrs.Robinson(central_longitude=0.0)
        figsize = (16, 8.2)
        extent = None
        view_title = "Global NH+SH Synoptic Front Forecast (Coriolis-Equivariant SH)"
    elif map_view == "conus":
        proj = ccrs.LambertConformal(central_longitude=-96.0, central_latitude=39.0, standard_parallels=(30.0, 50.0))
        figsize = (13, 8.0)
        extent = [-132.0, -60.25, 22.0, 56.5]
        view_title = "CONUS & North America Synoptic Front Forecast"
    elif map_view == "europe":
        proj = ccrs.LambertConformal(central_longitude=10.0, central_latitude=52.0, standard_parallels=(38.0, 62.0))
        figsize = (13, 8.0)
        extent = [-35.0, 50.0, 28.0, 72.0]
        view_title = "Europe & North Atlantic (Prime Meridian 0° Seam Verification)"
    elif map_view == "sh":
        proj = ccrs.PlateCarree(central_longitude=150.0)
        figsize = (14, 7.6)
        extent = [85.0, 215.0, -68.0, -8.0]
        view_title = "Southern Hemisphere — Australia, New Zealand & Southern Ocean"
    else:
        raise ValueError(f"Unknown map_view: {map_view}")

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": proj})
    if extent is None:
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="#f4f3ee", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e7f0f7", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e7f0f7", edgecolor="0.55", linewidth=0.3, zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.55 if map_view == "global" else 0.65, edgecolor="0.32", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.35 if map_view == "global" else 0.45, edgecolor="0.48", zorder=2)
    if map_view == "conus":
        ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="0.62", zorder=2)

    # Add cyclic longitude wrap for seamless global contours across 0 / 360 deg
    if is_global_grid:
        lons_cyc = np.append(lons, 360.0)
    else:
        lons_cyc = lons

    def _cyc(arr2d):
        if is_global_grid:
            c_arr, _ = add_cyclic_point(arr2d, coord=lons)
            return c_arr
        return arr2d

    if mslp_hpa is not None:
        mslp_smooth = gaussian_filter(mslp_hpa, sigma=1.4 if map_view != "global" else 1.8)
        iso_step = 6.0 if map_view == "global" else 4.0
        iso_levels = np.arange(936.0, 1060.0, iso_step)
        cs = ax.contour(
            lons_cyc, lats, _cyc(mslp_smooth), levels=iso_levels,
            colors="#555b66", linewidths=0.5 if map_view == "global" else 0.65, alpha=0.62,
            transform=ccrs.PlateCarree(), zorder=2.5,
        )
        if map_view != "global":
            ax.clabel(cs, iso_levels[::2], fmt="%d", fontsize=7.5, inline=True, inline_spacing=3)

    contour_levels = np.arange(0.15, 0.96, 0.15)
    legend_handles = []
    lw_front = 1.8 if map_view == "global" else 2.4
    lw_halo = 2.9 if map_view == "global" else 3.8

    for k_idx, fkey in enumerate(front_keys):
        cmap_name = FRONT_CMAPS.get(fkey, "Blues")
        hex_col = FRONT_HEX_COLORS.get(fkey, "#0050C8")
        disp_name = FRONT_DISPLAY_NAMES.get(fkey, fkey)

        p = cal_probs[:, :, k_idx]
        p_masked = np.where(p >= 0.15, p, np.nan)
        if np.any(~np.isnan(p_masked)):
            ax.contourf(
                lons_cyc, lats, _cyc(p_masked), levels=contour_levels, cmap=cmap_name,
                alpha=0.42, extend="max", transform=ccrs.PlateCarree(), zorder=3,
            )

        segs = plot_segments_180.get(fkey, [])
        for seg in segs:
            xs = [pt[0] for pt in seg]
            ys = [pt[1] for pt in seg]
            ax.plot(
                xs, ys, color=hex_col, linewidth=lw_front, solid_capstyle="round",
                path_effects=[pe.Stroke(linewidth=lw_halo, foreground="white", alpha=0.82), pe.Normal()],
                transform=ccrs.PlateCarree(), zorder=5,
            )

        legend_handles.append(
            plt.Line2D([0], [0], color=hex_col, lw=2.6, label=f"{disp_name} ({len(segs)} segs)")
        )

    if mslp_hpa is not None:
        step_lbl = "6 hPa" if map_view == "global" else "4 hPa"
        legend_handles.append(plt.Line2D([0], [0], color="#555b66", lw=0.9, label=f"GFS MSLP ({step_lbl} isobars)"))

    gl = ax.gridlines(
        draw_labels=(map_view != "global"), x_inline=False, y_inline=False,
        linewidth=0.3, color="gray", alpha=0.45, linestyle="--",
    )
    if map_view != "global":
        gl.top_labels = False
        gl.right_labels = False

    ax.legend(handles=legend_handles, loc="lower left", framealpha=0.92, fontsize=8.3, facecolor="white")
    cal_tag = f"Isotonic Cal ({calibration_km} km)" if calibration_km > 0 else "Uncalibrated"
    ax.set_title(
        f"FrontFinder AI Global v1 (Model {model_number} · {backend_tag}) — {view_title}\n"
        f"GFS 0.25° Init: {cycle_dt:%Y-%m-%d %H}Z  |  F{fhr:03d}  |  Valid: {valid_dt:%Y-%m-%d %H}Z  |  {cal_tag}",
        fontsize=11.0, fontweight="bold", pad=10,
    )

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    _write_bytes_atomic(out_path, buf.getvalue())


def build_forecast_gif(png_paths: list[Path], gif_path: Path, duration_ms: int = 850):
    from PIL import Image
    if len(png_paths) < 2:
        return
    frames = [Image.open(p).convert("RGB") for p in png_paths]
    base_size = frames[0].size
    frames = [im if im.size == base_size else im.resize(base_size, Image.Resampling.LANCZOS) for im in frames]
    durations = [duration_ms] * (len(frames) - 1) + [duration_ms * 2]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    for im in frames:
        im.close()
    _write_bytes_atomic(gif_path, buf.getvalue())
    print(f"Saved animated GIF: {gif_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="FrontFinder AI Phase 1 Global (NH+SH) & Lightweight ONNX/CPU Forecast Runner (v1)."
    )
    parser.add_argument("--model_dir", type=str, default="trained_model")
    parser.add_argument("--model_number", type=int, default=7)
    parser.add_argument("--domain", type=str, default="global", choices=["global", "regional"],
                        help="'global' (90S-90N, 0-360E Coriolis-equivariant) or 'regional' (NOAA Unified).")
    parser.add_argument("--backend", type=str, default="onnx", choices=["onnx", "tf"],
                        help="'onnx' (zero-TensorFlow laptop/GPU engine, default) or 'tf'.")
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp32", "fp16", "int8"],
                        help="ONNX model precision (default: fp16).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "cpu"],
                        help="Execution device: 'auto', 'gpu', or 'cpu' (pure laptop CPU-only mode).")
    parser.add_argument("--cpu_threads", type=int, default=0, help="ONNX CPU intra-op threads (0=auto).")
    parser.add_argument("--batch_size", type=int, default=4, help="Tile inference batch size (default: 4).")
    parser.add_argument("--tile_stride", type=int, default=64, help="Sliding-window tile stride (64=50% overlap, 96=fast).")
    parser.add_argument("--cycle", type=str, default="latest")
    parser.add_argument("--forecast_hours", type=int, nargs="+", default=[0, 24, 48])
    parser.add_argument("--outdir", type=str, default="forecasts_global")
    parser.add_argument("--calibration_km", type=int, default=250, choices=[0, 50, 100, 150, 200, 250])
    parser.add_argument("--skeleton_km", type=int, default=150, choices=[50, 100, 150, 200, 250])
    parser.add_argument("--min_front_km", type=float, default=150.0)
    parser.add_argument("--maps", type=str, nargs="+", default=["global", "conus", "europe", "sh"],
                        choices=["global", "conus", "europe", "sh"])
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "aws", "nomads"])
    parser.add_argument("--keep_grib", action="store_true")
    parser.add_argument("--no_maps", action="store_true", help="Skip PNG/GIF rendering (pure compute benchmark mode).")
    parser.add_argument("--no_nc", action="store_true", help="Skip NetCDF4 export (ultra-lightweight GeoJSON+maps mode).")
    parser.add_argument("--no_gif", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / 1e6

    def _track_rss():
        nonlocal peak_rss_mb
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / 1e6)

    fhrs = sorted(set(args.forecast_hours))
    model_root = Path(args.model_dir) / f"model_{args.model_number}"
    meta_json = model_root / "onnx" / f"model_{args.model_number}_runtime_meta.json"
    if not meta_json.is_file():
        raise FileNotFoundError(
            f"Runtime metadata JSON not found: {meta_json}. Run `python export_onnx.py --model_number {args.model_number}` first."
        )

    with open(meta_json, "r", encoding="utf-8") as mf:
        meta = json.load(mf)

    var_order = meta["variables"]
    pressure_levels = meta["pressure_levels"]
    front_keys = meta["front_keys"]
    norm_params = meta["normalization_parameters"]

    saved_thrs = meta.get("front_obj_thresholds", {}).get("full", {})
    default_thrs = {"MERGED-CF": 0.92, "MERGED-WF": 0.78, "MERGED-SF": 0.62, "MERGED-OF": 0.92}
    raw_thresholds = {
        fk: float(saved_thrs.get(fk, {}).get(str(args.skeleton_km), default_thrs.get(fk, 0.50)))
        for fk in front_keys
    }

    t_load0 = time.time()
    engine = InferenceEngine(
        backend=args.backend,
        model_root=model_root,
        model_number=args.model_number,
        precision=args.precision,
        device=args.device,
        cpu_threads=args.cpu_threads,
        batch_size=args.batch_size,
    )
    load_sec = time.time() - t_load0
    _track_rss()

    session = make_http_session()
    cycle_dt = parse_cycle_arg(args.cycle, max(fhrs), session, source=args.source)
    cycle_tag = cycle_dt.strftime("%Y%m%d%H")
    init_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    run_dir = Path(args.outdir) / f"gfs_{cycle_tag}"
    grib_dir = run_dir / "grib_subset"
    geojson_dir = run_dir / "geojson"
    run_dir.mkdir(parents=True, exist_ok=True)
    geojson_dir.mkdir(parents=True, exist_ok=True)

    backend_tag = (
        f"ONNX-{args.precision.upper()} ({'CPU' if 'CPU' in engine.active_provider else 'GPU'})"
        if args.backend == "onnx"
        else f"TF ({'CPU' if 'CPU' in engine.active_provider else 'GPU'})"
    )
    print(f"\n=== FrontFinder Global v1: {cycle_dt:%Y-%m-%d %H}Z | domain={args.domain} | {backend_tag} ===", flush=True)
    print(f"Output directory: {run_dir.resolve()}", flush=True)

    active_maps = [] if args.no_maps else (["conus"] if args.domain == "regional" else args.maps)
    map_pngs_by_view = {v: [] for v in active_maps}

    raw_all, cal_all, skel_all, mslp_all, valid_times = [], [], [], [], []
    all_features = []
    step_telemetry = []
    lons = lats = None

    for fhr in fhrs:
        t_step = time.time()
        valid_dt = cycle_dt + datetime.timedelta(hours=fhr)
        valid_iso = valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        grib_path = grib_dir / f"gfs_{cycle_tag}_f{fhr:03d}_subset.grib2"

        _, grib_mb, dl_sec = download_gfs_subset(cycle_dt, fhr, grib_path, session, source=args.source)

        t0 = time.time()
        raw, mslp_hpa, lons, lats = load_raw_gfs_fields(grib_path, pressure_levels, domain=args.domain)
        grib_read_sec = time.time() - t0
        _track_rss()

        if args.domain == "global":
            raw_probs, derive_sec, infer_sec = predict_global_equivariant(
                engine, raw, lats, var_order, pressure_levels, norm_params, stride=args.tile_stride
            )
        else:
            t0 = time.time()
            norm_arr = _derive_and_normalize_numpy(
                raw["T"], raw["u"], raw["v"], raw["RH"], raw["P"], raw["sp_z"],
                var_order, pressure_levels, norm_params,
            )
            derive_sec = time.time() - t0
            t0 = time.time()
            raw_probs = predict_grid_hanning(engine, norm_arr, stride=args.tile_stride, circular_lon=False)
            infer_sec = time.time() - t0
            del norm_arr

        del raw
        _track_rss()

        t0 = time.time()
        cal_probs = apply_calibration_lut(raw_probs, front_keys, meta, calibration_km=args.calibration_km, domain_key="full")
        skel_masks, plot_segs_180, fhr_features, hemi_counts = extract_deterministic_fronts(
            raw_probs, cal_probs, lons, lats, front_keys, raw_thresholds,
            min_front_km=args.min_front_km, init_iso=init_iso, valid_iso=valid_iso, fhr=fhr,
        )
        post_sec = time.time() - t0

        fhr_geojson = geojson_dir / f"gfs_{args.domain}_fronts_{cycle_tag}_f{fhr:03d}.geojson"
        _write_bytes_atomic(
            fhr_geojson,
            json.dumps({
                "type": "FeatureCollection",
                "metadata": {
                    "model_number": args.model_number,
                    "domain": args.domain,
                    "backend": backend_tag,
                    "init_time": init_iso,
                    "valid_time": valid_iso,
                    "forecast_hour": int(fhr),
                    "calibration_km": args.calibration_km,
                    "skeleton_km": args.skeleton_km,
                },
                "features": fhr_features,
            }, separators=(",", ":")).encode("utf-8"),
        )
        all_features.extend(fhr_features)

        t0 = time.time()
        for view in active_maps:
            out_png = run_dir / "maps" / view / f"gfs_{args.domain}_fronts_{cycle_tag}_f{fhr:03d}_{view}.png"
            plot_synoptic_map(
                cal_probs, plot_segs_180, mslp_hpa, lons, lats, front_keys,
                cycle_dt, valid_dt, fhr, args.model_number, args.calibration_km,
                map_view=view, backend_tag=backend_tag, out_path=out_png,
                is_global_grid=(args.domain == "global"),
            )
            map_pngs_by_view[view].append(out_png)
        map_sec = time.time() - t0
        _track_rss()

        if not args.no_nc:
            raw_all.append(raw_probs.astype(np.float32))
            cal_all.append(cal_probs.astype(np.float32))
            skel_all.append(skel_masks)
            mslp_all.append(mslp_hpa if mslp_hpa is not None else np.full((len(lats), len(lons)), np.nan, dtype=np.float32))
            valid_times.append(np.datetime64(valid_dt.replace(tzinfo=None)))

        step_total = time.time() - t_step
        step_telemetry.append({
            "forecast_hour": int(fhr),
            "valid_time": valid_iso,
            "grib_subset_mb": round(grib_mb, 2),
            "download_sec": round(dl_sec, 2),
            "grib_read_sec": round(grib_read_sec, 2),
            "derive_norm_sec": round(derive_sec, 2),
            "inference_sec": round(infer_sec, 2),
            "postprocess_sec": round(post_sec, 2),
            "map_render_sec": round(map_sec, 2),
            "total_step_sec": round(step_total, 2),
            "hemisphere_segments": hemi_counts,
        })
        print(
            f"  [F{fhr:03d}] dl={dl_sec:.1f}s | read={grib_read_sec:.1f}s | derive={derive_sec:.1f}s | "
            f"infer={infer_sec:.1f}s | post={post_sec:.1f}s | maps={map_sec:.1f}s | total={step_total:.1f}s | "
            f"NH={hemi_counts['NH']} SH={hemi_counts['SH']}",
            flush=True,
        )

        if not args.keep_grib and grib_path.is_file():
            grib_path.unlink(missing_ok=True)

    if not args.keep_grib and grib_dir.is_dir():
        try:
            grib_dir.rmdir()
        except OSError:
            pass

    combined_geojson = run_dir / f"gfs_{args.domain}_fronts_{cycle_tag}_all.geojson"
    _write_bytes_atomic(
        combined_geojson,
        json.dumps({
            "type": "FeatureCollection",
            "metadata": {
                "model_number": args.model_number,
                "domain": args.domain,
                "backend": backend_tag,
                "init_time": init_iso,
                "forecast_hours": fhrs,
                "calibration_km": args.calibration_km,
            },
            "features": all_features,
        }, separators=(",", ":")).encode("utf-8"),
    )
    print(f"\nSaved combined GeoJSON ({len(all_features)} segments, {combined_geojson.stat().st_size / 1e6:.2f} MB): {combined_geojson}", flush=True)

    out_nc_str = None
    if not args.no_nc and raw_all:
        raw_stack = np.stack(raw_all, axis=0)
        cal_stack = np.stack(cal_all, axis=0)
        skel_stack = np.stack(skel_all, axis=0)
        mslp_stack = np.stack(mslp_all, axis=0)

        data_vars = {"mslp_hpa": (("forecast_hour", "latitude", "longitude"), mslp_stack)}
        encoding = {"mslp_hpa": {"zlib": True, "complevel": 4}}
        for i, fk in enumerate(front_keys):
            code = FRONT_SHORT_CODES.get(fk, fk)
            data_vars[f"raw_prob_{code}"] = (("forecast_hour", "latitude", "longitude"), raw_stack[..., i])
            data_vars[f"cal_prob_{code}"] = (("forecast_hour", "latitude", "longitude"), cal_stack[..., i])
            data_vars[f"skeleton_{code}"] = (("forecast_hour", "latitude", "longitude"), skel_stack[..., i])
            encoding[f"raw_prob_{code}"] = {"zlib": True, "complevel": 4}
            encoding[f"cal_prob_{code}"] = {"zlib": True, "complevel": 4}
            encoding[f"skeleton_{code}"] = {"zlib": True, "complevel": 4}

        out_nc = run_dir / f"gfs_{args.domain}_fronts_{cycle_tag}.nc"
        tmp_nc = out_nc.with_name(f".{out_nc.name}.{os.getpid()}.tmp")
        nc_ds = xr.Dataset(
            data_vars=data_vars,
            coords={
                "forecast_hour": np.array(fhrs, dtype=np.int32),
                "valid_time": ("forecast_hour", np.array(valid_times)),
                "latitude": lats,
                "longitude": lons,
            },
            attrs={
                "title": f"FrontFinder AI Global v1 (Model {args.model_number}, {backend_tag})",
                "domain": args.domain,
                "init_time_utc": init_iso,
                "model_number": int(args.model_number),
                "backend": backend_tag,
                "calibration_km": int(args.calibration_km),
                "skeleton_km": int(args.skeleton_km),
                "sh_coriolis_mirror": "true" if args.domain == "global" else "false",
            },
        )
        nc_ds.to_netcdf(tmp_nc, mode="w", engine="netcdf4", encoding=encoding)
        nc_ds.close()
        for attempt in range(5):
            try:
                os.replace(tmp_nc, out_nc)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.5 * (attempt + 1))
        out_nc_str = str(out_nc)
        print(f"Saved compressed NetCDF4 ({out_nc.stat().st_size / 1e6:.1f} MB): {out_nc}", flush=True)

    gif_paths = {}
    if not args.no_gif and not args.no_maps and len(fhrs) > 1:
        for view, pngs in map_pngs_by_view.items():
            if len(pngs) > 1:
                gpath = run_dir / f"gfs_{args.domain}_fronts_{cycle_tag}_{view}.gif"
                build_forecast_gif(pngs, gpath)
                gif_paths[view] = str(gpath)

    _track_rss()
    manifest = {
        "runner": "run_global_forecast_v1.py",
        "model_number": args.model_number,
        "domain": args.domain,
        "backend": args.backend,
        "precision": args.precision if args.backend == "onnx" else "fp32",
        "active_provider": engine.active_provider,
        "model_file": engine.model_file,
        "model_size_mb": round(engine.model_size_mb, 3),
        "tile_stride": args.tile_stride,
        "init_time_utc": init_iso,
        "cycle_tag": cycle_tag,
        "forecast_hours": fhrs,
        "model_load_sec": round(load_sec, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "total_runtime_sec": round(time.time() - t_start, 1),
        "outputs": {
            "netcdf": out_nc_str,
            "combined_geojson": str(combined_geojson),
            "gifs": gif_paths,
            "maps": {v: [str(p) for p in ps] for v, ps in map_pngs_by_view.items()},
        },
        "steps": step_telemetry,
    }
    prec_tag = args.precision if args.backend == "onnx" else "fp32"
    manifest_path = run_dir / f"run_summary_{args.domain}_{args.backend}_{prec_tag}_{cycle_tag}.json"
    _write_bytes_atomic(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
    print(f"\n=== Global v1 Run Complete in {manifest['total_runtime_sec']:.1f}s | Peak RSS: {peak_rss_mb:.0f} MB ===", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
