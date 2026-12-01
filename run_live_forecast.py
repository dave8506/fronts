"""
Operational real-time GFS weather front forecasting runner powered by Model 7 (3D U-Net 3+).

Pipeline:
1. Discovers the latest complete operational GFS 0.25-deg cycle (or uses a specified cycle).
2. Downloads ONLY the 26 required GRIB2 records (~22 MB per forecast hour vs. ~520 MB full file)
   via AWS S3 `.idx` byte-range requests, with automatic fallback to NOAA NOMADS GRIB Filter.
3. Derives all 12 thermodynamic & kinematic predictor variables across 5 vertical levels
   (surface, 1000, 950, 900, 850 hPa) with exact parity to the training pipeline, plus MSLP
   isobars for synoptic visualization.
4. Runs Hanning-blended 50%-overlap tiled GPU/CPU inference with the trained 3D U-Net 3+.
5. Applies saved all-season IsotonicRegression probability calibration and extracts clean
   deterministic skeletonized front polylines.
6. Exports:
   - CF-compliant compressed NetCDF4 (`gfs_fronts_<cycle>.nc`)
   - RFC 7946 GeoJSON front polylines per forecast hour + combined (`geojson/*.geojson`)
   - Publication-quality synoptic forecast maps (CONUS & Full Domain) with 4 hPa MSLP isobars
   - Animated forecast loop GIFs (`gfs_fronts_<cycle>_<domain>.gif`)
   - Run manifest JSON (`run_summary_<cycle>.json`)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import binary_closing, gaussian_filter
from skimage.morphology import remove_small_objects, skeletonize
import tensorflow as tf
from urllib3.util.retry import Retry
import xarray as xr

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from evaluation.evaluate_gfs_model import predict_full_grid, resolve_front_keys
from utils import data_utils, settings, variables as wx_vars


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
FRONT_DISPLAY_NAMES = {
    "MERGED-CF": "Cold Front",
    "MERGED-WF": "Warm Front",
    "MERGED-SF": "Stationary Front",
    "MERGED-OF": "Occluded Front",
}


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
    session.headers.update({"User-Agent": "FrontFinder-LiveRunner/1.0"})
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
    """Resolve 'latest' or an explicit cycle string into a UTC datetime."""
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
            idx_url = aws_gfs_base_url(cand, max_fhr) + ".idx"
            try:
                r = session.head(idx_url, timeout=12)
                if r.status_code == 200:
                    print(f"  Selected live cycle from AWS S3: {cand:%Y-%m-%d %H}Z", flush=True)
                    return cand
            except requests.RequestException:
                pass
        if source in ("auto", "nomads"):
            ymd, hh = cand.strftime("%Y%m%d"), cand.strftime("%H")
            nomads_idx = f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{max_fhr:03d}.idx"
            try:
                r = session.head(nomads_idx, timeout=12)
                if r.status_code == 200:
                    print(f"  Selected live cycle from NOMADS: {cand:%Y-%m-%d %H}Z", flush=True)
                    return cand
            except requests.RequestException:
                pass

    raise RuntimeError(f"Could not locate an available GFS cycle with F{max_fhr:03d} within the last 60 hours.")


def _parse_idx_byte_ranges(idx_text: str) -> tuple[list[tuple[int, int | None]], set[tuple[str, str]]]:
    """Parse GFS .idx inventory and return coalesced byte ranges for required + optional records."""
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    parsed = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) >= 5:
            parsed.append((int(parts[1]), parts[3], parts[4]))

    wanted = REQUIRED_GFS_RECORDS | OPTIONAL_GFS_RECORDS
    matched_keys = set()
    raw_ranges: list[tuple[int, int | None]] = []

    for i, (offset, var, lvl) in enumerate(parsed):
        key = (var, lvl)
        if key in wanted and key not in matched_keys:
            matched_keys.add(key)
            end_byte = parsed[i + 1][0] - 1 if (i + 1) < len(parsed) else None
            raw_ranges.append((offset, end_byte))

    # Coalesce adjacent byte ranges to minimize HTTP round trips
    raw_ranges.sort(key=lambda x: x[0])
    coalesced: list[tuple[int, int | None]] = []
    for start, end in raw_ranges:
        if coalesced and coalesced[-1][1] is not None and start == coalesced[-1][1] + 1:
            coalesced[-1] = (coalesced[-1][0], end)
        else:
            coalesced.append((start, end))

    return coalesced, matched_keys


def download_gfs_subset(cycle_dt: datetime.datetime, fhr: int, dest_path: Path,
                        session: requests.Session, source: str = "auto") -> Path:
    """Download only the 26 needed GRIB2 records (~22 MB) via AWS S3 byte ranges or NOMADS filter."""
    if dest_path.is_file() and dest_path.stat().st_size > 1_000_000:
        print(f"  [F{fhr:03d}] Using cached subset GRIB2 ({dest_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".grib2.part")

    # 1. Primary: AWS S3 .idx byte-range fetch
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
            print(
                f"  [F{fhr:03d}] Downloaded {len(matched)} GRIB2 records via AWS S3 byte-range "
                f"({len(ranges)} chunks, {total_bytes / 1e6:.1f} MB in {time.time() - t0:.1f}s)",
                flush=True,
            )
            return dest_path
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if source == "aws":
                raise
            print(f"  [F{fhr:03d}] AWS S3 fetch failed ({exc}); falling back to NOMADS GRIB filter...", flush=True)

    # 2. Fallback: NOAA NOMADS GRIB Filter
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
        raise RuntimeError(f"NOMADS GRIB filter returned unexpectedly small response ({total_bytes} bytes) for F{fhr:03d}.")
    tmp_path.replace(dest_path)
    print(f"  [F{fhr:03d}] Downloaded subset GRIB2 via NOMADS ({total_bytes / 1e6:.1f} MB in {time.time() - t0:.1f}s)", flush=True)
    return dest_path


def preprocess_gfs_grib(grib_path: Path, var_order: list[str], pressure_levels: list[str],
                        norm_params: dict, lon_min: float = 130.0, lon_max: float = 359.75,
                        lat_min: float = 0.25, lat_max: float = 80.0):
    """
    Extract raw GFS fields from a subset GRIB2, slice to the NOAA Unified Surface Analysis domain,
    derive the 7 thermodynamic predictors identically to `convert_grib_to_netcdf.py`, and normalize.

    Returns
    -------
    norm_arr : np.ndarray of shape (lon, lat, z, vars), float32
    mslp_hpa : np.ndarray of shape (lat, lon), float32 or None
    lons     : np.ndarray of shape (lon,)
    lats     : np.ndarray of shape (lat,)
    """
    pl_numeric = [int(lvl) for lvl in pressure_levels if lvl != "surface"]

    def _open_slice(filter_keys: dict) -> xr.Dataset:
        ds = xr.open_dataset(
            str(grib_path),
            engine="cfgrib",
            backend_kwargs={"filter_by_keys": filter_keys, "indexpath": ""},
        )
        # Ensure latitude runs descending (90 -> -90) so slice(lat_max, lat_min) works consistently
        if ds["latitude"].values[0] < ds["latitude"].values[-1]:
            ds = ds.sortby("latitude", ascending=False)
        ds = ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
        return ds

    pl_ds = _open_slice({"typeOfLevel": "isobaricInhPa"}).sel(isobaricInhPa=pl_numeric)
    sp_ds = _open_slice({"typeOfLevel": "surface", "stepType": "instant"})
    sig_ds = _open_slice({"typeOfLevel": "sigma", "stepType": "instant"})

    lons = pl_ds["longitude"].values.astype(np.float64)
    lats = pl_ds["latitude"].values.astype(np.float64)

    # Isobaric arrays: (4, lat, lon)
    T_pl = pl_ds["t"].values.astype(np.float32)
    u_pl = pl_ds["u"].values.astype(np.float32)
    v_pl = pl_ds["v"].values.astype(np.float32)
    RH_pl = (pl_ds["r"].values / 100.0).astype(np.float32)
    z_pl = (pl_ds["gh"].values / 10.0).astype(np.float32)  # dam
    P_pl = np.empty_like(T_pl)
    for i, lvl in enumerate(pl_numeric):
        P_pl[i, ...] = float(lvl) * 100.0  # Pa

    # Surface / lowest sigma arrays: (1, lat, lon)
    sp_pa = sp_ds["sp"].values.astype(np.float32)[np.newaxis, ...]
    T_sfc = sig_ds["t"].values.astype(np.float32)[np.newaxis, ...]
    u_sfc = sig_ds["u"].values.astype(np.float32)[np.newaxis, ...]
    v_sfc = sig_ds["v"].values.astype(np.float32)[np.newaxis, ...]
    RH_sfc = (sig_ds["r"].values / 100.0).astype(np.float32)[np.newaxis, ...]

    pl_ds.close()
    sp_ds.close()
    sig_ds.close()

    # Optional MSLP for synoptic map contours
    mslp_hpa = None
    try:
        msl_ds = _open_slice({"typeOfLevel": "meanSea"})
        if "prmsl" in msl_ds:
            mslp_hpa = (msl_ds["prmsl"].values / 100.0).astype(np.float32)
        msl_ds.close()
    except Exception:
        mslp_hpa = None

    # Stack vertical levels in exact order: [surface, 1000, 950, 900, 850]
    T = np.concatenate([T_sfc, T_pl], axis=0)
    u = np.concatenate([u_sfc, u_pl], axis=0)
    v = np.concatenate([v_sfc, v_pl], axis=0)
    RH = np.concatenate([RH_sfc, RH_pl], axis=0)
    P = np.concatenate([sp_pa, P_pl], axis=0)
    sp_z = np.concatenate([sp_pa / 100.0, z_pl], axis=0)

    # Derive the 7 additional thermodynamic predictors identically to convert_grib_to_netcdf.py
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = wx_vars.specific_humidity_from_relative_humidity(RH, T, P)
        Td = wx_vars.dewpoint_from_specific_humidity(P, T, q)
        Tv = wx_vars.virtual_temperature_from_dewpoint(T, Td, P)
        r = wx_vars.mixing_ratio_from_dewpoint(Td, P) * 1000.0  # g/kg
        theta = wx_vars.potential_temperature(T, P)
        theta_e = wx_vars.equivalent_potential_temperature(T, Td, P)
        theta_v = wx_vars.virtual_potential_temperature(T, Td, P)

    dims = ("pressure_level", "latitude", "longitude")
    all_vars = {
        "T": (dims, T),
        "Td": (dims, Td),
        "Tv": (dims, Tv),
        "theta": (dims, theta),
        "theta_e": (dims, theta_e),
        "theta_v": (dims, theta_v),
        "RH": (dims, RH),
        "r": (dims, r),
        "q": (dims, q),
        "u": (dims, u),
        "v": (dims, v),
        "sp_z": (dims, sp_z),
    }
    ds = xr.Dataset(
        data_vars={k: all_vars[k] for k in var_order},
        coords={"pressure_level": pressure_levels, "latitude": lats, "longitude": lons},
    ).astype("float32")

    norm_da = data_utils.normalize_variables(ds, normalization_parameters=norm_params).to_array()
    # Shape: (longitude, latitude, pressure_level, variable)
    norm_arr = norm_da.transpose("longitude", "latitude", "pressure_level", "variable").values.astype(np.float32)
    return norm_arr, mslp_hpa, lons, lats


def apply_calibration(raw_probs: np.ndarray, front_keys: list[str], props: dict,
                      calibration_km: int, domain: str = "full") -> np.ndarray:
    """Apply saved IsotonicRegression calibrators to raw probabilities (lat, lon, n_fronts)."""
    if calibration_km <= 0:
        return raw_probs.copy()
    cal_models = props.get("calibration_models", {}).get(domain)
    if not cal_models:
        print(f"  WARNING: No calibration models found for domain='{domain}'; returning raw probabilities.", flush=True)
        return raw_probs.copy()

    cal_probs = np.empty_like(raw_probs, dtype=np.float32)
    dist_key = f"{calibration_km} km"
    for k_idx, fkey in enumerate(front_keys):
        iso = cal_models.get(fkey, {}).get(dist_key)
        if iso is None:
            cal_probs[..., k_idx] = raw_probs[..., k_idx]
        else:
            p = raw_probs[..., k_idx]
            cal_probs[..., k_idx] = iso.predict(p.ravel()).reshape(p.shape).astype(np.float32)
    return cal_probs


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def _polyline_length_km(coords_lonlat: list[tuple[float, float]]) -> float:
    if len(coords_lonlat) < 2:
        return 0.0
    return sum(
        _haversine_km(coords_lonlat[i][0], coords_lonlat[i][1], coords_lonlat[i + 1][0], coords_lonlat[i + 1][1])
        for i in range(len(coords_lonlat) - 1)
    )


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
    """Trace a 2D boolean skeleton into maximal ordered pixel chains (splitting cleanly at junctions)."""
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return []

    nodes = set(zip(ys.tolist(), xs.tolist()))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for (y, x) in nodes:
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = (y + dy, x + dx)
                if nb in nodes:
                    nbrs.append(nb)
        adj[(y, x)] = nbrs

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    paths: list[list[tuple[int, int]]] = []

    def _edge_key(a, b):
        return (a, b) if a <= b else (b, a)

    # 1. Start from all non-degree-2 vertices (endpoints and junctions)
    special = [n for n, nbrs in adj.items() if len(nbrs) != 2]
    for start in special:
        for nb in adj[start]:
            ek = _edge_key(start, nb)
            if ek in visited_edges:
                continue
            path = [start, nb]
            visited_edges.add(ek)
            prev, cur = start, nb
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                nxt = n1 if n0 == prev else n0
                ek2 = _edge_key(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)

    # 2. Any remaining unvisited edges belong to pure closed loops
    for n, nbrs in adj.items():
        for nb in nbrs:
            ek = _edge_key(n, nb)
            if ek in visited_edges:
                continue
            path = [n, nb]
            visited_edges.add(ek)
            prev, cur = n, nb
            while True:
                next_candidates = [c for c in adj[cur] if c != prev]
                if not next_candidates:
                    break
                nxt = next_candidates[0]
                ek2 = _edge_key(cur, nxt)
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
    """Convert [0, 360) lon points to RFC 7946 [-180, 180] segments split cleanly at +/-180 deg."""
    segments: list[list[list[float]]] = []
    current: list[list[float]] = []

    def _to_180(lon360: float) -> float:
        return lon360 - 360.0 if lon360 > 180.0 else lon360

    for i, (lon360, lat) in enumerate(pts_360):
        lon180 = _to_180(lon360)
        if i > 0:
            prev_lon360, prev_lat = pts_360[i - 1]
            prev_lon180 = _to_180(prev_lon360)
            if abs(lon180 - prev_lon180) > 180.0:
                # Linearly interpolate crossing latitude at lon360 = 180.0
                denom = (lon360 - prev_lon360)
                t = (180.0 - prev_lon360) / denom if abs(denom) > 1e-9 else 0.5
                lat_cross = prev_lat + t * (lat - prev_lat)
                edge_prev = 180.0 if prev_lon180 > 0 else -180.0
                edge_curr = -edge_prev
                current.append([round(edge_prev, 3), round(lat_cross, 3)])
                if len(current) >= 2:
                    segments.append(current)
                current = [[round(edge_curr, 3), round(lat_cross, 3)]]
        current.append([round(lon180, 3), round(lat, 3)])

    if len(current) >= 2:
        segments.append(current)
    return segments


def extract_deterministic_fronts(raw_probs: np.ndarray, cal_probs: np.ndarray,
                                 lons: np.ndarray, lats: np.ndarray,
                                 front_keys: list[str], raw_thresholds: dict[str, float],
                                 min_front_km: float, init_iso: str, valid_iso: str,
                                 fhr: int):
    """
    Extract mutually exclusive deterministic front skeletons, smoothed polylines (in 0..360 lon
    for Cartopy plotting), and RFC 7946 GeoJSON features.
    """
    n_lat, n_lon, n_fronts = raw_probs.shape
    exceeds = np.zeros((n_lat, n_lon, n_fronts), dtype=bool)
    for k_idx, fkey in enumerate(front_keys):
        exceeds[..., k_idx] = raw_probs[..., k_idx] >= raw_thresholds[fkey]

    # Resolve overlapping classes by highest calibrated probability at each pixel
    masked_cal = np.where(exceeds, cal_probs, -1.0)
    winner = np.argmax(masked_cal, axis=-1)
    any_front = np.any(exceeds, axis=-1)

    skel_masks = np.zeros((n_lat, n_lon, n_fronts), dtype=np.uint8)
    plot_polylines: dict[str, list[list[tuple[float, float]]]] = {fk: [] for fk in front_keys}
    geojson_features: list[dict] = []

    for k_idx, fkey in enumerate(front_keys):
        cls_mask = any_front & (winner == k_idx)
        if not np.any(cls_mask):
            continue
        # Bridge 1-pixel diagonal gaps, drop isolated speckles, and thin to 1px centerlines
        cls_mask = binary_closing(cls_mask, structure=np.ones((3, 3), dtype=bool))
        try:
            cls_mask = remove_small_objects(cls_mask, max_size=4, connectivity=2)
        except TypeError:
            cls_mask = remove_small_objects(cls_mask, min_size=5, connectivity=2)
        if not np.any(cls_mask):
            continue

        skel = skeletonize(cls_mask)
        skel_masks[..., k_idx] = skel.astype(np.uint8)

        raw_paths = _trace_skeleton_paths(skel)
        for path in raw_paths:
            if len(path) < 2:
                continue
            pts_360 = [(float(lons[x]), float(lats[y])) for (y, x) in path]
            length_km = _polyline_length_km(pts_360)
            if length_km < min_front_km:
                continue

            smooth_360 = _chaikin_smooth(pts_360, iterations=2)
            plot_polylines[fkey].append(smooth_360)

            ys = [y for (y, _) in path]
            xs = [x for (_, x) in path]
            p_cal_vals = cal_probs[ys, xs, k_idx]
            p_raw_vals = raw_probs[ys, xs, k_idx]

            segs = _split_antimeridian_rfc7946(smooth_360)
            if not segs:
                continue
            geom = (
                {"type": "LineString", "coordinates": segs[0]}
                if len(segs) == 1
                else {"type": "MultiLineString", "coordinates": segs}
            )
            geojson_features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "front_type": FRONT_SHORT_CODES.get(fkey, fkey),
                    "front_key": fkey,
                    "front_name": FRONT_DISPLAY_NAMES.get(fkey, fkey),
                    "init_time": init_iso,
                    "valid_time": valid_iso,
                    "forecast_hour": int(fhr),
                    "length_km": round(length_km, 1),
                    "mean_prob_calibrated": round(float(np.mean(p_cal_vals)), 3),
                    "max_prob_calibrated": round(float(np.max(p_cal_vals)), 3),
                    "mean_prob_raw": round(float(np.mean(p_raw_vals)), 3),
                    "stroke": FRONT_HEX_COLORS.get(fkey, "#333333"),
                    "stroke-width": 2.5,
                },
            })

    return skel_masks, plot_polylines, geojson_features


def _write_bytes_atomic(out_path: Path, payload: bytes, retries: int = 5):
    """Write bytes via a temp file + retry replace to avoid transient WSL2/NTFS DrvFS EINVAL/lock errors."""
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


def plot_operational_forecast_map(cal_probs: np.ndarray, plot_polylines: dict,
                                  mslp_hpa: np.ndarray | None, lons: np.ndarray, lats: np.ndarray,
                                  front_keys: list[str], cycle_dt: datetime.datetime,
                                  valid_dt: datetime.datetime, fhr: int, model_number: int,
                                  calibration_km: int, extent: list[float], domain_label: str,
                                  out_path: Path):
    """Render an operational synoptic front forecast chart with calibrated contours, skeletons, and MSLP isobars."""
    is_full = (extent[1] - extent[0]) > 120.0
    central_lon = 248.0 if is_full else 264.0
    proj = ccrs.Miller(central_longitude=central_lon) if is_full else ccrs.LambertConformal(
        central_longitude=264.0, central_latitude=39.0, standard_parallels=(30.0, 50.0)
    )
    figsize = (15, 7.6) if is_full else (13, 8.2)
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": proj})
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="#f4f3ee", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e7f0f7", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e7f0f7", edgecolor="0.55", linewidth=0.35, zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.65, edgecolor="0.32", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="0.45", zorder=2)
    ax.add_feature(cfeature.STATES, linewidth=0.32, edgecolor="0.62", zorder=2)

    # 1. Optional 4 hPa MSLP isobars for synoptic context
    if mslp_hpa is not None:
        mslp_smooth = gaussian_filter(mslp_hpa, sigma=1.4)
        iso_levels = np.arange(940.0, 1060.0, 4.0)
        cs = ax.contour(
            lons, lats, mslp_smooth, levels=iso_levels,
            colors="#555b66", linewidths=0.65, alpha=0.65,
            transform=ccrs.PlateCarree(), zorder=2.5,
        )
        ax.clabel(cs, iso_levels[::2], fmt="%d", fontsize=7.5, inline=True, inline_spacing=3)

    # 2. Calibrated front probability contours (soft shading)
    contour_levels = np.arange(0.15, 0.96, 0.15)
    legend_handles = []
    for k_idx, fkey in enumerate(front_keys):
        cmap_name = settings.CONTOUR_CMAPS.get(fkey, "Blues")
        hex_col = FRONT_HEX_COLORS.get(fkey, settings.FRONT_COLORS.get(fkey, "blue"))
        disp_name = FRONT_DISPLAY_NAMES.get(fkey, fkey)

        p = cal_probs[:, :, k_idx]
        p_masked = np.where(p >= 0.15, p, np.nan)
        if np.any(~np.isnan(p_masked)):
            ax.contourf(
                lons, lats, p_masked, levels=contour_levels, cmap=cmap_name,
                alpha=0.42, extend="max", transform=ccrs.PlateCarree(), zorder=3,
            )

        # 3. Deterministic skeletonized front polylines with crisp white halo
        lines = plot_polylines.get(fkey, [])
        for pts in lines:
            xs = [pt[0] for pt in pts]
            ys = [pt[1] for pt in pts]
            ax.plot(
                xs, ys, color=hex_col, linewidth=2.4, solid_capstyle="round",
                path_effects=[pe.Stroke(linewidth=3.8, foreground="white", alpha=0.85), pe.Normal()],
                transform=ccrs.PlateCarree(), zorder=5,
            )

        p_max = float(np.max(p))
        legend_handles.append(
            plt.Line2D(
                [0], [0], color=hex_col, lw=2.8,
                label=f"{disp_name} ({len(lines)} segs, max p={p_max:.2f})",
            )
        )

    if mslp_hpa is not None:
        legend_handles.append(plt.Line2D([0], [0], color="#555b66", lw=0.9, label="GFS MSLP (4 hPa isobars)"))

    gl = ax.gridlines(
        draw_labels=True, x_inline=False, y_inline=False,
        linewidth=0.3, color="gray", alpha=0.45, linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False

    ax.legend(handles=legend_handles, loc="lower left", framealpha=0.92, fontsize=8.5, facecolor="white")

    cal_tag = f"Isotonic Calibrated ({calibration_km} km)" if calibration_km > 0 else "Uncalibrated"
    ax.set_title(
        f"FrontFinder AI (Model {model_number} 3D U-Net 3+) — {domain_label}\n"
        f"GFS 0.25° Init: {cycle_dt:%Y-%m-%d %H}Z  |  F{fhr:03d}  |  Valid: {valid_dt:%Y-%m-%d %H}Z  |  {cal_tag}",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    _write_bytes_atomic(out_path, buf.getvalue())


def build_forecast_gif(png_paths: list[Path], gif_path: Path, duration_ms: int = 850):
    """Assemble an animated GIF forecast loop from ordered synoptic PNG maps."""
    from PIL import Image

    if len(png_paths) < 2:
        return
    frames = [Image.open(p).convert("RGB") for p in png_paths]
    # Normalize all frames to identical dimensions (matching frame 0)
    base_size = frames[0].size
    frames = [im if im.size == base_size else im.resize(base_size, Image.Resampling.LANCZOS) for im in frames]
    # Pause slightly longer on the final frame for readability
    durations = [duration_ms] * (len(frames) - 1) + [duration_ms * 2]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    for im in frames:
        im.close()
    _write_bytes_atomic(gif_path, buf.getvalue())
    print(f"Saved animated forecast loop: {gif_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Operational real-time GFS 0.25-deg weather front forecasting runner (Model 7 3D U-Net 3+)."
    )
    parser.add_argument("--model_dir", type=str, default="trained_model", help="Parent directory of trained models.")
    parser.add_argument("--model_number", type=int, default=7, help="Trained model number to run (default: 7).")
    parser.add_argument("--cycle", type=str, default="latest",
                        help="GFS cycle UTC: 'latest', 'YYYYMMDDHH', or 'YYYY-MM-DD-HH' (default: latest).")
    parser.add_argument("--forecast_hours", type=int, nargs="+", default=[0, 6, 12, 18, 24, 36, 48, 72, 96, 120],
                        help="Forecast hours to fetch and predict (default: 0 6 12 18 24 36 48 72 96 120).")
    parser.add_argument("--outdir", type=str, default="forecasts", help="Base output directory for forecasts.")
    parser.add_argument("--calibration_km", type=int, default=250, choices=[0, 50, 100, 150, 200, 250],
                        help="Neighborhood isotonic calibration radius in km, or 0 for raw probabilities (default: 250).")
    parser.add_argument("--skeleton_km", type=int, default=150, choices=[50, 100, 150, 200, 250],
                        help="Neighborhood radius whose peak-CSI threshold drives deterministic front skeletons (default: 150).")
    parser.add_argument("--skeleton_threshold", type=float, default=None,
                        help="Optional uniform raw probability threshold override for all front skeletons.")
    parser.add_argument("--min_front_km", type=float, default=150.0,
                        help="Minimum skeletonized front segment length in km to retain (default: 150 km).")
    parser.add_argument("--domains", type=str, nargs="+", default=["conus", "full"], choices=["conus", "full"],
                        help="Map domains to render (default: conus full).")
    parser.add_argument("--tile_stride", type=int, default=64, help="Sliding-window tile stride (default: 64).")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "aws", "nomads"],
                        help="GFS download source (default: auto = AWS S3 byte-range with NOMADS fallback).")
    parser.add_argument("--keep_grib", action="store_true", help="Retain temporary subset GRIB2 files after inference.")
    parser.add_argument("--no_gif", action="store_true", help="Skip generating animated forecast loop GIFs.")
    args = parser.parse_args()

    t_start = time.time()
    fhrs = sorted(set(args.forecast_hours))

    # Configure GPU memory growth
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU enabled: {gpus[0].name}", flush=True)
    else:
        print("No GPU detected; running inference on CPU.", flush=True)

    # Load model metadata, calibrators, and weights
    model_root = Path(args.model_dir) / f"model_{args.model_number}"
    props_path = model_root / f"model_{args.model_number}_properties.pkl"
    model_path = model_root / f"model_{args.model_number}.h5"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    props = pd.read_pickle(props_path)
    ds_props = props["dataset_properties"]
    var_order = ds_props["variables"]
    pressure_levels = ds_props["pressure_levels"]
    front_types = ds_props["front_types"]
    front_keys = resolve_front_keys(front_types)
    norm_params = props.get("normalization_parameters", data_utils.normalization_parameters)

    # Resolve per-front raw thresholds for deterministic front skeletons
    default_fallback_thrs = {"MERGED-CF": 0.90, "MERGED-WF": 0.78, "MERGED-SF": 0.62, "MERGED-OF": 0.90}
    saved_thrs = props.get("front_obj_thresholds", {}).get("full", {})
    raw_thresholds = {}
    for fk in front_keys:
        if args.skeleton_threshold is not None:
            raw_thresholds[fk] = float(args.skeleton_threshold)
        else:
            raw_thresholds[fk] = float(saved_thrs.get(fk, {}).get(str(args.skeleton_km), default_fallback_thrs.get(fk, 0.50)))

    print(f"Loading Model {args.model_number} ({props.get('model_type', 'unet_3plus')}, classes={front_keys})...", flush=True)
    print(f"  Calibration: {args.calibration_km} km | Skeleton thresholds ({args.skeleton_km} km peak-CSI): {raw_thresholds}", flush=True)
    model = tf.keras.models.load_model(model_path, compile=False)

    # Discover or parse cycle
    session = make_http_session()
    cycle_dt = parse_cycle_arg(args.cycle, max(fhrs), session, source=args.source)
    cycle_tag = cycle_dt.strftime("%Y%m%d%H")
    init_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    run_dir = Path(args.outdir) / f"gfs_{cycle_tag}"
    grib_dir = run_dir / "grib_subset"
    geojson_dir = run_dir / "geojson"
    run_dir.mkdir(parents=True, exist_ok=True)
    geojson_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Starting Live Forecast Run: GFS {cycle_dt:%Y-%m-%d %H}Z (F{fhrs[0]:03d}..F{fhrs[-1]:03d}) ===", flush=True)
    print(f"Output directory: {run_dir.resolve()}", flush=True)

    raw_all = []
    cal_all = []
    skel_all = []
    mslp_all = []
    valid_times = []
    all_geojson_features = []
    conus_pngs: list[Path] = []
    full_pngs: list[Path] = []
    per_fhr_stats = []
    lons = lats = None

    for fhr in fhrs:
        t_fhr = time.time()
        valid_dt = cycle_dt + datetime.timedelta(hours=fhr)
        valid_iso = valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        grib_path = grib_dir / f"gfs_{cycle_tag}_f{fhr:03d}_subset.grib2"

        # 1. Fetch subset GRIB2
        download_gfs_subset(cycle_dt, fhr, grib_path, session, source=args.source)

        # 2. Preprocess & derive 60 channels
        norm_arr, mslp_hpa, lons, lats = preprocess_gfs_grib(
            grib_path, var_order=var_order, pressure_levels=pressure_levels, norm_params=norm_params
        )

        # 3. Hanning-blended tiled inference
        raw_probs = predict_full_grid(model, norm_arr, tile_size=128, stride=args.tile_stride)

        # 4. Isotonic probability calibration
        cal_probs = apply_calibration(raw_probs, front_keys, props, calibration_km=args.calibration_km, domain="full")

        # 5. Deterministic skeletonization + GeoJSON export
        skel_masks, plot_polylines, fhr_features = extract_deterministic_fronts(
            raw_probs, cal_probs, lons, lats, front_keys, raw_thresholds,
            min_front_km=args.min_front_km, init_iso=init_iso, valid_iso=valid_iso, fhr=fhr,
        )

        fhr_geojson_path = geojson_dir / f"gfs_fronts_{cycle_tag}_f{fhr:03d}.geojson"
        _write_bytes_atomic(
            fhr_geojson_path,
            json.dumps({
                "type": "FeatureCollection",
                "metadata": {
                    "model_number": args.model_number,
                    "init_time": init_iso,
                    "valid_time": valid_iso,
                    "forecast_hour": int(fhr),
                    "calibration_km": args.calibration_km,
                    "skeleton_km": args.skeleton_km,
                    "min_front_km": args.min_front_km,
                },
                "features": fhr_features,
            }, separators=(",", ":")).encode("utf-8"),
        )
        all_geojson_features.extend(fhr_features)

        # 6. Render synoptic maps
        if "conus" in args.domains:
            conus_png = run_dir / "maps" / "conus" / f"gfs_fronts_{cycle_tag}_f{fhr:03d}_conus.png"
            plot_operational_forecast_map(
                cal_probs, plot_polylines, mslp_hpa, lons, lats, front_keys,
                cycle_dt, valid_dt, fhr, args.model_number, args.calibration_km,
                extent=[228.0, 299.75, 22.0, 56.5],
                domain_label="CONUS Synoptic Front Forecast",
                out_path=conus_png,
            )
            conus_pngs.append(conus_png)

        if "full" in args.domains:
            full_png = run_dir / "maps" / "full" / f"gfs_fronts_{cycle_tag}_f{fhr:03d}_full.png"
            plot_operational_forecast_map(
                cal_probs, plot_polylines, mslp_hpa, lons, lats, front_keys,
                cycle_dt, valid_dt, fhr, args.model_number, args.calibration_km,
                extent=[130.0, 359.75, 5.0, 75.0],
                domain_label="NOAA Unified Surface Analysis Domain",
                out_path=full_png,
            )
            full_pngs.append(full_png)

        raw_all.append(raw_probs.astype(np.float32))
        cal_all.append(cal_probs.astype(np.float32))
        skel_all.append(skel_masks)
        mslp_all.append(mslp_hpa if mslp_hpa is not None else np.full((len(lats), len(lons)), np.nan, dtype=np.float32))
        valid_times.append(np.datetime64(valid_dt.replace(tzinfo=None)))

        counts = {FRONT_SHORT_CODES.get(fk, fk): len(plot_polylines[fk]) for fk in front_keys}
        per_fhr_stats.append({
            "forecast_hour": int(fhr),
            "valid_time": valid_iso,
            "front_segments": counts,
            "max_cal_prob": {FRONT_SHORT_CODES.get(fk, fk): round(float(cal_probs[..., i].max()), 3) for i, fk in enumerate(front_keys)},
            "elapsed_sec": round(time.time() - t_fhr, 1),
        })
        print(
            f"  [F{fhr:03d}] Valid {valid_dt:%Y-%m-%d %H}Z | Segments: {counts} | {time.time() - t_fhr:.1f}s",
            flush=True,
        )

        # Clean up temporary GRIB2 unless --keep_grib was requested
        if not args.keep_grib and grib_path.is_file():
            grib_path.unlink(missing_ok=True)

    if not args.keep_grib and grib_dir.is_dir():
        try:
            grib_dir.rmdir()
        except OSError:
            pass

    # Save combined GeoJSON
    combined_geojson = run_dir / f"gfs_fronts_{cycle_tag}_all.geojson"
    _write_bytes_atomic(
        combined_geojson,
        json.dumps({
            "type": "FeatureCollection",
            "metadata": {
                "model_number": args.model_number,
                "init_time": init_iso,
                "forecast_hours": fhrs,
                "calibration_km": args.calibration_km,
                "skeleton_km": args.skeleton_km,
                "min_front_km": args.min_front_km,
            },
            "features": all_geojson_features,
        }, separators=(",", ":")).encode("utf-8"),
    )
    print(f"\nSaved combined GeoJSON ({len(all_geojson_features)} front segments): {combined_geojson}", flush=True)

    # Save compressed CF-style NetCDF4 dataset
    raw_stack = np.stack(raw_all, axis=0)    # (F, lat, lon, C)
    cal_stack = np.stack(cal_all, axis=0)
    skel_stack = np.stack(skel_all, axis=0)
    mslp_stack = np.stack(mslp_all, axis=0)

    data_vars = {
        "mslp_hpa": (("forecast_hour", "latitude", "longitude"), mslp_stack),
    }
    encoding = {"mslp_hpa": {"zlib": True, "complevel": 4}}
    for i, fk in enumerate(front_keys):
        code = FRONT_SHORT_CODES.get(fk, fk)
        data_vars[f"raw_prob_{code}"] = (("forecast_hour", "latitude", "longitude"), raw_stack[..., i])
        data_vars[f"cal_prob_{code}"] = (("forecast_hour", "latitude", "longitude"), cal_stack[..., i])
        data_vars[f"skeleton_{code}"] = (("forecast_hour", "latitude", "longitude"), skel_stack[..., i])
        encoding[f"raw_prob_{code}"] = {"zlib": True, "complevel": 4}
        encoding[f"cal_prob_{code}"] = {"zlib": True, "complevel": 4}
        encoding[f"skeleton_{code}"] = {"zlib": True, "complevel": 4}

    out_nc = run_dir / f"gfs_fronts_{cycle_tag}.nc"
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
            "title": f"FrontFinder AI Model {args.model_number} Live GFS 0.25-deg Front Forecast",
            "init_time_utc": init_iso,
            "model_number": int(args.model_number),
            "model_type": str(props.get("model_type", "unet_3plus")),
            "calibration_km": int(args.calibration_km),
            "skeleton_km": int(args.skeleton_km),
            "skeleton_raw_thresholds": json.dumps(raw_thresholds),
            "min_front_km": float(args.min_front_km),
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
    print(f"Saved compressed NetCDF4 ({out_nc.stat().st_size / 1e6:.1f} MB): {out_nc}", flush=True)

    # Assemble animated forecast loop GIFs
    gif_paths = {}
    if not args.no_gif and len(fhrs) > 1:
        if conus_pngs:
            g_conus = run_dir / f"gfs_fronts_{cycle_tag}_conus.gif"
            build_forecast_gif(conus_pngs, g_conus)
            gif_paths["conus"] = str(g_conus)
        if full_pngs:
            g_full = run_dir / f"gfs_fronts_{cycle_tag}_full.gif"
            build_forecast_gif(full_pngs, g_full)
            gif_paths["full"] = str(g_full)

    # Save run manifest
    manifest = {
        "model_number": args.model_number,
        "init_time_utc": init_iso,
        "cycle_tag": cycle_tag,
        "forecast_hours": fhrs,
        "calibration_km": args.calibration_km,
        "skeleton_km": args.skeleton_km,
        "skeleton_raw_thresholds": raw_thresholds,
        "min_front_km": args.min_front_km,
        "total_runtime_sec": round(time.time() - t_start, 1),
        "outputs": {
            "netcdf": str(out_nc),
            "combined_geojson": str(combined_geojson),
            "gifs": gif_paths,
            "conus_maps": [str(p) for p in conus_pngs],
            "full_maps": [str(p) for p in full_pngs],
        },
        "steps": per_fhr_stats,
    }
    manifest_path = run_dir / f"run_summary_{cycle_tag}.json"
    _write_bytes_atomic(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))

    print(f"\n=== Forecast Run Complete in {time.time() - t_start:.1f}s ===", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
