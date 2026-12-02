"""
Operational 14-Day Global 9-Boundary Front, Trough, Dryline & Tropical Forecast Runner (v3).

Designed for automated 6-hourly execution on every new GFS cycle (00Z / 06Z / 12Z / 18Z):
  - Best Full Accuracy Dual-Model Ensemble:
      1. `model_8` (Phase 2 3D U-Net 3+, 18 physics predictors incl. live 6h tendencies):
         Coriolis-equivariant NH + SH global inference at 0.25° for:
           CF (Cold Front), WF (Warm Front), SF (Stationary Front), OF (Occluded Front),
           TROF (Surface Trough), DL (Dryline), and NH TT (Tropical Wave).
         Defaults to full FP32 TensorFlow GPU (`--backend tf`) for peak Dryline & Warm Front
         accuracy and ~12-15 s/step global speed, with `--backend onnx` CPU fallback.
      2. `model_9_trop` (Phase 3 2D U-Net 3+, 16 tropical predictors incl. PWAT & 700/500 VVEL):
         Continuous cross-equatorial tropical belt (36°S-36°N, 0.5°, FP32 ONNX ~0.25 s/step) for:
           ITCZ / NETWC, Monsoonal Trough (MT), and Global Tropical Wave / Trough (TT).
  - Default 14-Day Lead-Time Schedule (43 steps):
      * 00h through 7 days (F000-F168): every 6 hours  (29 steps)
      * 7 days through 14 days (F180-F336): every 12 hours (14 steps)
  - 7 Operational Synoptic Domains (High-Res Maps + Animated GIF Loop for EVERY domain!):
      1. global    (Global Robinson, 90°S-90°N)
      2. conus     (CONUS & Western Atlantic / Caribbean)
      3. americas  (Central & South America)
      4. europe    (Europe & North Atlantic, seamless 0° Prime Meridian)
      5. mideast   (Middle East, North Africa & Arabian Sea)
      6. tropical  (Global Tropical & Monsoon Belt, 35°S-35°N Pacific-centered + 850 hPa winds)
      7. sh_aus    (Australia, Coral Sea, New Zealand & Southern Ocean)
  - Calibrated Boundary Probability Shading:
      Smooth, color-matched isotonic-calibrated probability shading halos rendered around all 9
      boundary types beneath crisp white-haloed deterministic front/trough/ITCZ/MT polylines.

Preserves all existing Phase 0-4 models, runners (`run_live_forecast.py`, `run_global_forecast_v1.py`,
`run_global_forecast_v2.py`), forecasts, and existing 6-hourly automation completely untouched.
Writes atomically under `forecasts_global_v3/gfs_<YYYYMMDDHH>/`.
"""

import argparse
import datetime
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import psutil
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import binary_closing, gaussian_filter, zoom
from skimage.morphology import remove_small_objects, skeletonize
from urllib3.util.retry import Retry
import xarray as xr

warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from phase3.tropical_physics import (
    LATS_TROP,
    LONS_TROP,
    derive_tropical_features,
    normalize_tropical_stack,
)


# Default 14-day schedule: 6-hourly 00h..168h (7 days) + 12-hourly 180h..336h (14 days) = 43 steps
DEFAULT_14DAY_FHRS = list(range(0, 169, 6)) + list(range(180, 337, 12))

# 29 GFS GRIB2 records (~27 MB/step vs ~524 MB full GFS = 19.4x bandwidth savings)
REQUIRED_GFS_RECORDS_V3 = {
    ("TMP", "1000 mb"), ("UGRD", "1000 mb"), ("VGRD", "1000 mb"), ("RH", "1000 mb"), ("HGT", "1000 mb"),
    ("TMP", "950 mb"),  ("UGRD", "950 mb"),  ("VGRD", "950 mb"),  ("RH", "950 mb"),  ("HGT", "950 mb"),
    ("TMP", "900 mb"),  ("UGRD", "900 mb"),  ("VGRD", "900 mb"),  ("RH", "900 mb"),  ("HGT", "900 mb"),
    ("TMP", "850 mb"),  ("UGRD", "850 mb"),  ("VGRD", "850 mb"),  ("RH", "850 mb"),  ("HGT", "850 mb"),
    ("PRES", "surface"),
    ("TMP", "0.995 sigma level"), ("UGRD", "0.995 sigma level"),
    ("VGRD", "0.995 sigma level"), ("RH", "0.995 sigma level"),
    ("PRMSL", "mean sea level"),
    ("VVEL", "700 mb"), ("VVEL", "500 mb"),
    ("PWAT", "entire atmosphere (considered as a single layer)"),
}

ALL_BOUNDARIES = ["CF", "WF", "SF", "OF", "TROF", "DL", "TT", "ITCZ", "MT"]
ALL_DOMAINS = ["global", "conus", "americas", "europe", "mideast", "tropical", "sh_aus"]

BOUNDARY_STYLE = {
    "CF":   {"name": "Cold Front",           "color": "#0050C8", "ls": "-",  "lw": 2.0, "source": "model_8", "shade_levels": [0.18, 0.35, 0.55, 0.75, 1.01], "shade_alphas": [0.16, 0.25, 0.34, 0.44]},
    "WF":   {"name": "Warm Front",           "color": "#D62728", "ls": "-",  "lw": 2.0, "source": "model_8", "shade_levels": [0.18, 0.35, 0.55, 0.75, 1.01], "shade_alphas": [0.16, 0.25, 0.34, 0.44]},
    "SF":   {"name": "Stationary Front",     "color": "#1F9D2B", "ls": "-",  "lw": 1.9, "source": "model_8", "shade_levels": [0.18, 0.35, 0.55, 0.75, 1.01], "shade_alphas": [0.15, 0.24, 0.32, 0.42]},
    "OF":   {"name": "Occluded Front",       "color": "#7B2CBF", "ls": "-",  "lw": 2.0, "source": "model_8", "shade_levels": [0.18, 0.35, 0.55, 0.75, 1.01], "shade_alphas": [0.17, 0.26, 0.36, 0.46]},
    "TROF": {"name": "Surface Trough",       "color": "#8B5A2B", "ls": "--", "lw": 1.5, "source": "model_8", "shade_levels": [0.28, 0.45, 0.65, 0.85, 1.01], "shade_alphas": [0.09, 0.14, 0.20, 0.26]},
    "DL":   {"name": "Dryline",              "color": "#D97706", "ls": "-.", "lw": 1.9, "source": "model_8", "shade_levels": [0.18, 0.35, 0.55, 0.75, 1.01], "shade_alphas": [0.18, 0.28, 0.38, 0.48]},
    "TT":   {"name": "Tropical Wave / TT",   "color": "#F97316", "ls": "--", "lw": 1.9, "source": "model_8+model_9_trop", "shade_levels": [0.20, 0.38, 0.58, 0.78, 1.01], "shade_alphas": [0.15, 0.24, 0.34, 0.42]},
    "ITCZ": {"name": "ITCZ / NETWC",         "color": "#00A8E8", "ls": "-",  "lw": 2.4, "source": "model_9_trop", "shade_levels": [0.20, 0.40, 0.62, 0.82, 1.01], "shade_alphas": [0.16, 0.25, 0.35, 0.45]},
    "MT":   {"name": "Monsoonal Trough",     "color": "#E11D48", "ls": "-.", "lw": 2.4, "source": "model_9_trop", "shade_levels": [0.20, 0.40, 0.62, 0.82, 1.01], "shade_alphas": [0.17, 0.27, 0.37, 0.47]},
}

# Draw order for shading (broadest/softest first, sharpest primary boundaries on top)
SHADE_DRAW_ORDER = ["TROF", "SF", "TT", "WF", "CF", "OF", "DL", "ITCZ", "MT"]

DEFAULT_RAW_THRESHOLDS = {
    "CF": 0.42,
    "WF": 0.36,
    "SF": 0.34,
    "OF": 0.38,
    "TROF": 0.36,
    "DL": 0.38,
    "TT": 0.35,
    "ITCZ": 0.62,
    "MT": 0.62,
}

# Physical constants matching utils/variables.py & phase2/build_phase2_dataset.py bit-for-bit
RD = 287.04
RV = 461.5
CPD = 1005.7
KD = RD / CPD
EPSILON = RD / RV
E_KNOT = 611.2
LV = 2.257e6


def _write_bytes_atomic(out_path: Path, payload: bytes, retries: int = 5):
    """Atomic temp-file + retry replace (WSL2/NTFS DrvFS lock-safe)."""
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
        total=5,
        backoff_factor=0.7,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FrontFinder-GlobalV3-14Day/3.0"})
    return session


def aws_gfs_base_url(cycle_dt: datetime.datetime, fhr: int) -> str:
    ymd = cycle_dt.strftime("%Y%m%d")
    hh = cycle_dt.strftime("%H")
    return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhr:03d}"


def detect_latest_complete_gfs_cycle(
    session: requests.Session,
    check_fhr: int = 336,
    wait_minutes: int = 20,
) -> datetime.datetime:
    """Find the most recent 6-hourly GFS cycle on AWS S3 with `check_fhr` published.

    If the newest actively publishing cycle (already has f120 on S3) has not yet
    finished uploading `check_fhr`, poll cleanly for up to `wait_minutes` instead of
    prematurely falling back to a 6-hour-old cycle.
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    base = now_utc.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=(base.hour // 6) * 6)

    # First locate the newest cycle that has actively published at least f120 (or f000)
    newest_active = None
    probe_mid = min(120, check_fhr)
    for back in range(0, 10):
        cand = base - datetime.timedelta(hours=6 * back)
        try:
            r = session.head(aws_gfs_base_url(cand, probe_mid) + ".idx", timeout=12)
            if r.status_code == 200:
                newest_active = cand
                break
        except Exception:
            continue

    if newest_active is not None:
        deadline = time.time() + max(0, wait_minutes) * 60
        attempt = 0
        while True:
            try:
                r = session.head(aws_gfs_base_url(newest_active, check_fhr) + ".idx", timeout=12)
                if r.status_code == 200:
                    return newest_active
            except Exception:
                pass
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            attempt += 1
            sleep_s = min(60, int(remaining))
            print(
                f"  Active cycle {newest_active:%Y-%m-%d %HZ} has F{probe_mid:03d} live but F{check_fhr:03d} "
                f"is still publishing on AWS S3; waiting {sleep_s}s (poll #{attempt}, {remaining/60:.1f}m left)...",
                flush=True,
            )
            time.sleep(sleep_s)

    for back in range(0, 10):
        cand = base - datetime.timedelta(hours=6 * back)
        try:
            r = session.head(aws_gfs_base_url(cand, check_fhr) + ".idx", timeout=12)
            if r.status_code == 200:
                return cand
        except Exception:
            continue
    # Fallback to latest cycle with f000
    for back in range(0, 10):
        cand = base - datetime.timedelta(hours=6 * back)
        try:
            r = session.head(aws_gfs_base_url(cand, 0) + ".idx", timeout=12)
            if r.status_code == 200:
                return cand
        except Exception:
            continue
    raise RuntimeError("Could not locate any recent GFS cycle on AWS S3.")


def _parse_idx_ranges(idx_text: str, required_keys: set) -> tuple[list, set]:
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    parsed = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) >= 5:
            parsed.append((int(parts[1]), parts[3], parts[4]))

    matched = set()
    ranges = []
    for i, (off, var, lvl) in enumerate(parsed):
        key = (var, lvl)
        if key in required_keys and key not in matched:
            matched.add(key)
            end = parsed[i + 1][0] - 1 if (i + 1) < len(parsed) else None
            ranges.append((off, end))

    ranges.sort(key=lambda r: r[0])
    coalesced = []
    for s, e in ranges:
        if coalesced and coalesced[-1][1] is not None and s == coalesced[-1][1] + 1:
            coalesced[-1] = (coalesced[-1][0], e)
        else:
            coalesced.append((s, e))
    return coalesced, matched


def download_gfs_subset_v3(
    session: requests.Session,
    cycle_dt: datetime.datetime,
    fhr: int,
    cache_dir: Path,
    tag: str | None = None,
) -> tuple[Path, float, float]:
    """Download 29-record GFS subset via AWS S3 .idx byte-ranges into /dev/shm (~27 MB)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = tag or f"gfs_{cycle_dt:%Y%m%d%H}_f{fhr:03d}_v3.grib2"
    dest_path = cache_dir / name
    if dest_path.is_file() and dest_path.stat().st_size > 15_000_000:
        return dest_path, dest_path.stat().st_size / 1e6, 0.0

    t0 = time.time()
    base_url = aws_gfs_base_url(cycle_dt, fhr)
    r_idx = session.get(base_url + ".idx", timeout=25)
    r_idx.raise_for_status()
    ranges, matched = _parse_idx_ranges(r_idx.text, REQUIRED_GFS_RECORDS_V3)
    if len(matched) < 25:
        raise RuntimeError(f"GFS .idx missing required records ({len(matched)}/29) for {base_url}")

    tmp_path = cache_dir / f".{name}.{os.getpid()}.tmp"
    total_bytes = 0
    with open(tmp_path, "wb") as fout:
        for s, e in ranges:
            hdr = {"Range": f"bytes={s}-{e}" if e is not None else f"bytes={s}-"}
            resp = session.get(base_url, headers=hdr, timeout=50)
            resp.raise_for_status()
            fout.write(resp.content)
            total_bytes += len(resp.content)
    os.replace(tmp_path, dest_path)
    return dest_path, total_bytes / 1e6, time.time() - t0


def load_raw_gfs_fields_v3(grib_path: Path, pressure_levels: list[str]) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    pl_numeric = [int(lvl) for lvl in pressure_levels if lvl != "surface"]

    def _open(filter_keys: dict) -> xr.Dataset:
        ds = xr.open_dataset(
            str(grib_path),
            engine="cfgrib",
            backend_kwargs={"filter_by_keys": filter_keys, "indexpath": ""},
        )
        if ds["latitude"].values[0] < ds["latitude"].values[-1]:
            ds = ds.sortby("latitude", ascending=False)
        return ds

    pl_ds = _open({"typeOfLevel": "isobaricInhPa", "shortName": "t"})
    u_ds = _open({"typeOfLevel": "isobaricInhPa", "shortName": "u"})
    v_ds = _open({"typeOfLevel": "isobaricInhPa", "shortName": "v"})
    r_ds = _open({"typeOfLevel": "isobaricInhPa", "shortName": "r"})
    gh_ds = _open({"typeOfLevel": "isobaricInhPa", "shortName": "gh"})
    sp_ds = _open({"typeOfLevel": "surface", "stepType": "instant"})
    sig_ds = _open({"typeOfLevel": "sigma", "stepType": "instant"})
    msl_ds = _open({"typeOfLevel": "meanSea", "shortName": "prmsl"})
    pw_ds = _open({"typeOfLevel": "atmosphereSingleLayer", "shortName": "pwat"})
    w_ds = _open({"typeOfLevel": "isobaricInhPa", "shortName": "w"})

    lons = pl_ds["longitude"].values.astype(np.float64)
    lats = pl_ds["latitude"].values.astype(np.float64)

    T_pl = pl_ds.sel(isobaricInhPa=pl_numeric)["t"].values.astype(np.float32)
    u_pl = u_ds.sel(isobaricInhPa=pl_numeric)["u"].values.astype(np.float32)
    v_pl = v_ds.sel(isobaricInhPa=pl_numeric)["v"].values.astype(np.float32)
    RH_pl = (r_ds.sel(isobaricInhPa=pl_numeric)["r"].values / 100.0).astype(np.float32)
    z_pl = (gh_ds.sel(isobaricInhPa=pl_numeric)["gh"].values / 10.0).astype(np.float32)
    P_pl = np.empty_like(T_pl)
    for i, lvl in enumerate(pl_numeric):
        P_pl[i, ...] = float(lvl) * 100.0

    sp_pa = sp_ds["sp"].values.astype(np.float32)[np.newaxis, ...]
    T_sfc = sig_ds["t"].values.astype(np.float32)[np.newaxis, ...]
    u_sfc = sig_ds["u"].values.astype(np.float32)[np.newaxis, ...]
    v_sfc = sig_ds["v"].values.astype(np.float32)[np.newaxis, ...]
    RH_sfc = (sig_ds["r"].values / 100.0).astype(np.float32)[np.newaxis, ...]

    prmsl_pa = msl_ds["prmsl"].values.astype(np.float32)
    pwat_mm = pw_ds["pwat"].values.astype(np.float32)
    w_lvls = w_ds["isobaricInhPa"].values
    idx700 = int(np.where(np.isclose(w_lvls, 700))[0][0])
    idx500 = int(np.where(np.isclose(w_lvls, 500))[0][0])
    vvel_700 = w_ds["w"].values[idx700].astype(np.float32)
    vvel_500 = w_ds["w"].values[idx500].astype(np.float32)

    for ds in (pl_ds, u_ds, v_ds, r_ds, gh_ds, sp_ds, sig_ds, msl_ds, pw_ds, w_ds):
        ds.close()

    raw_m8 = {
        "T": np.concatenate([T_sfc, T_pl], axis=0),
        "u": np.concatenate([u_sfc, u_pl], axis=0),
        "v": np.concatenate([v_sfc, v_pl], axis=0),
        "RH": np.concatenate([RH_sfc, RH_pl], axis=0),
        "P": np.concatenate([sp_pa, P_pl], axis=0),
        "sp_z": np.concatenate([sp_pa / 100.0, z_pl], axis=0),
        "mslp_hpa": prmsl_pa / 100.0,
        "pwat_mm": pwat_mm,
    }

    lat_slice = slice(216, 504, 2)
    lon_slice = slice(0, 1440, 2)
    idx850 = pl_numeric.index(850) + 1
    raw_trop = {
        "u_sfc": raw_m8["u"][0, lat_slice, lon_slice],
        "v_sfc": raw_m8["v"][0, lat_slice, lon_slice],
        "u_850": raw_m8["u"][idx850, lat_slice, lon_slice],
        "v_850": raw_m8["v"][idx850, lat_slice, lon_slice],
        "T_850": raw_m8["T"][idx850, lat_slice, lon_slice],
        "RH_850": raw_m8["RH"][idx850, lat_slice, lon_slice] * 100.0,
        "prmsl_pa": prmsl_pa[lat_slice, lon_slice],
        "pwat": pwat_mm[lat_slice, lon_slice],
        "vvel_700": vvel_700[lat_slice, lon_slice],
        "vvel_500": vvel_500[lat_slice, lon_slice],
    }
    return raw_m8, raw_trop, lons, lats


def _derive_18ch_normalized_numpy(
    T: np.ndarray, u: np.ndarray, v: np.ndarray, RH: np.ndarray,
    P: np.ndarray, sp_z: np.ndarray, lats_band: np.ndarray,
    dT_6h: np.ndarray, dZ_6h: np.ndarray,
    var_order: list[str], pressure_levels: list[str], norm_params: dict,
    circular_lon: bool = True,
) -> np.ndarray:
    T64 = T.astype(np.float64)
    u64 = u.astype(np.float64)
    v64 = v.astype(np.float64)
    RH64 = RH.astype(np.float64)
    P64 = P.astype(np.float64)
    spz64 = sp_z.astype(np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        es = E_KNOT * np.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / T64)))
        e = RH64 * es
        w = EPSILON * e / (P64 - e)
        q = w / (w + 1.0)
        vap_pres_hpa = (P64 * q) / (0.622 + 0.378 * q) / 100.0
        Td = (240.7263 / ((7.591386 / np.log10(vap_pres_hpa / 6.116441)) - 1.0)) + 273.15
        e_td = E_KNOT * np.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / Td)))
        r_kgkg = EPSILON * e_td / (P64 - e_td)
        Tv = T64 * (1.0 + (r_kgkg / EPSILON)) / (1.0 + r_kgkg)
        r = r_kgkg * 1000.0
        exner = np.power(1e5 / P64, KD)
        theta = T64 * exner
        theta_v = Tv * exner
        rh_td = np.exp((LV / RV) * (1.0 / T64 - 1.0 / Td))
        theta_e = theta * np.power(rh_td, -r_kgkg * RV / CPD) * np.exp(LV * r_kgkg / (CPD * T64))

    cos_lat = np.maximum(np.cos(np.radians(lats_band)), 0.12)[np.newaxis, :, np.newaxis]
    dx_m = (111195.0 * 0.25) * cos_lat
    dy_m = 111195.0 * 0.25

    def _ddx(arr):
        if circular_lon:
            return (np.roll(arr, -1, axis=2) - np.roll(arr, 1, axis=2)) / (2.0 * dx_m)
        return np.gradient(arr, axis=2) / dx_m

    du_dx = _ddx(u64)
    dv_dy = -np.gradient(v64, axis=1) / dy_m
    dv_dx = _ddx(v64)
    du_dy = -np.gradient(u64, axis=1) / dy_m
    div = (du_dx + dv_dy) * 1e5
    vort = (dv_dx - du_dy) * 1e5

    dx_100 = dx_m / 1e5
    dy_100 = dy_m / 1e5
    if circular_lon:
        d2z_dx2 = (np.roll(spz64, -1, axis=2) - 2.0 * spz64 + np.roll(spz64, 1, axis=2)) / (dx_100 ** 2)
        dtd_dx = (np.roll(Td, -1, axis=2) - np.roll(Td, 1, axis=2)) / (2.0 * dx_100)
    else:
        d2z_dx2 = np.gradient(np.gradient(spz64, axis=2) / dx_100, axis=2) / dx_100
        dtd_dx = np.gradient(Td, axis=2) / dx_100
    d2z_dy2 = np.gradient(np.gradient(spz64, axis=1) / dy_100, axis=1) / dy_100
    lap_z = d2z_dx2 + d2z_dy2
    dtd_dy = np.gradient(Td, axis=1) / dy_100
    grad_td = np.sqrt(dtd_dx ** 2 + dtd_dy ** 2)

    raw_map = {
        "T": T64, "Td": Td, "Tv": Tv, "theta": theta, "theta_e": theta_e, "theta_v": theta_v,
        "RH": RH64, "r": r, "q": q, "u": u64, "v": v64, "sp_z": spz64,
        "div": div, "vort": vort, "lap_z": lap_z, "grad_td": grad_td,
        "dT_6h": dT_6h.astype(np.float64), "dZ_6h": dZ_6h.astype(np.float64),
    }

    n_z, n_lat, n_lon = T.shape
    out = np.empty((n_lon, n_lat, n_z, len(var_order)), dtype=np.float32)
    clip_vars = {"div", "vort", "lap_z", "grad_td", "dT_6h", "dZ_6h"}
    for v_idx, vname in enumerate(var_order):
        arr = raw_map[vname]
        for z_idx, plvl in enumerate(pressure_levels):
            vmax, vmin = norm_params[f"{vname}_{plvl}"]
            normed = np.nan_to_num((arr[z_idx] - vmin) / (vmax - vmin), nan=0.0, posinf=1.0, neginf=0.0)
            if vname in clip_vars:
                normed = np.clip(normed, -1.5, 2.5)
            out[:, :, z_idx, v_idx] = normed.T.astype(np.float32)
    return out


class Model8Engine:
    """Supports full FP32 TensorFlow GPU (maximum accuracy + speed) OR zero-TF ONNX CPU."""

    def __init__(self, backend: str, repo_root: Path, precision: str = "int8", batch_size: int = 8):
        self.backend = backend
        self.batch_size = batch_size
        if backend == "tf":
            import tensorflow as tf
            gpus = tf.config.list_physical_devices("GPU")
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
            h5_path = repo_root / "trained_model" / "model_8" / "model_8.h5"
            self.tf_model = tf.keras.models.load_model(str(h5_path), compile=False)
            self.num_classes = int(self.tf_model.output_shape[-1])
            self.active_provider = f"TensorFlow_GPU ({gpus[0].name})" if gpus else "TensorFlow_CPU"
            self.file_name = h5_path.name
            self.size_mb = h5_path.stat().st_size / (1024 * 1024)
            print(f"Loaded model_8 (TF): {self.file_name} ({self.size_mb:.2f} MB) | {self.active_provider}", flush=True)
        else:
            import onnxruntime as ort
            onnx_path = repo_root / "trained_model" / "model_8" / "onnx" / f"model_8_{precision}.onnx"
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            self.num_classes = int(self.session.get_outputs()[0].shape[-1])
            self.active_provider = self.session.get_providers()[0]
            self.file_name = onnx_path.name
            self.size_mb = onnx_path.stat().st_size / (1024 * 1024)
            print(f"Loaded model_8 (ONNX): {self.file_name} ({self.size_mb:.2f} MB) | {self.active_provider}", flush=True)

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(0, len(x), self.batch_size):
            chunk = np.ascontiguousarray(x[i:i + self.batch_size], dtype=np.float32)
            if self.backend == "tf":
                pred = self.tf_model(chunk, training=False).numpy()
            else:
                pred = self.session.run([self.output_name], {self.input_name: chunk})[0]
            if pred.ndim == 5:
                pred = np.amax(pred, axis=3)
            outs.append(pred.astype(np.float32, copy=False))
        return np.concatenate(outs, axis=0)


class Model9TropEngine:
    """FP32 ONNX CPU runner for model_9_trop (~0.25 s global, exact Keras parity, zero GPU VRAM)."""

    def __init__(self, onnx_path: Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_provider = self.session.get_providers()[0]
        self.file_name = onnx_path.name
        self.size_mb = onnx_path.stat().st_size / (1024 * 1024)
        print(f"Loaded model_9_trop (ONNX): {self.file_name} ({self.size_mb:.2f} MB) | {self.active_provider}", flush=True)

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        chunk = np.ascontiguousarray(x, dtype=np.float32)
        return self.session.run([self.output_name], {self.input_name: chunk})[0].astype(np.float32, copy=False)


def _predict_m8_hanning(engine: Model8Engine, norm_arr: np.ndarray, stride: int = 96) -> np.ndarray:
    tile_size = 128
    orig_lon = norm_arr.shape[0]
    pad_lon = 64
    work = np.concatenate([norm_arr[-pad_lon:], norm_arr, norm_arr[:pad_lon]], axis=0)

    n_lon, n_lat = work.shape[0], work.shape[1]
    lon_starts = list(range(0, max(1, n_lon - tile_size + 1), stride))
    if lon_starts[-1] + tile_size < n_lon:
        lon_starts.append(n_lon - tile_size)
    lat_starts = list(range(0, max(1, n_lat - tile_size + 1), stride))
    if lat_starts[-1] + tile_size < n_lat:
        lat_starts.append(n_lat - tile_size)

    tiles = [work[x0:x0 + tile_size, y0:y0 + tile_size] for x0 in lon_starts for y0 in lat_starts]
    coords = [(x0, y0) for x0 in lon_starts for y0 in lat_starts]
    preds = engine.predict_batch(np.stack(tiles, axis=0))

    win_1d = np.maximum(np.hanning(tile_size).astype(np.float32), 0.05)
    win_2d = np.outer(win_1d, win_1d)[:, :, np.newaxis]
    prob_sum = np.zeros((n_lon, n_lat, engine.num_classes), dtype=np.float32)
    weight_sum = np.zeros((n_lon, n_lat, 1), dtype=np.float32)
    for idx, (x0, y0) in enumerate(coords):
        prob_sum[x0:x0 + tile_size, y0:y0 + tile_size] += preds[idx] * win_2d
        weight_sum[x0:x0 + tile_size, y0:y0 + tile_size] += win_2d

    stitched = prob_sum / np.maximum(weight_sum, 1e-6)
    stitched = stitched[pad_lon:pad_lon + orig_lon]
    return np.transpose(stitched[..., 1:], (1, 0, 2))


def infer_model8_global(
    engine: Model8Engine, raw_cur: dict, raw_prev: dict | None, dt_hours_prev: float,
    lats: np.ndarray, m8_meta: dict, stride: int = 96,
) -> tuple[np.ndarray, float, float]:
    var_order = m8_meta["variables"]
    plvls = m8_meta["pressure_levels"]
    norm_params = m8_meta["normalization_parameters"]

    if raw_prev is not None and dt_hours_prev > 0:
        scale = 6.0 / float(dt_hours_prev)
        dT_6h = (raw_cur["T"] - raw_prev["T"]) * scale
        dZ_6h = (raw_cur["sp_z"] - raw_prev["sp_z"]) * scale
    else:
        dT_6h = np.zeros_like(raw_cur["T"])
        dZ_6h = np.zeros_like(raw_cur["sp_z"])

    nh_idx = np.where(lats >= -8.0)[0]
    sh_idx = np.where(lats <= 8.0)[0]
    sh_rev = sh_idx[::-1]

    t_prep = 0.0
    t_inf = 0.0

    t0 = time.time()
    nh_norm = _derive_18ch_normalized_numpy(
        raw_cur["T"][:, nh_idx], raw_cur["u"][:, nh_idx], raw_cur["v"][:, nh_idx],
        raw_cur["RH"][:, nh_idx], raw_cur["P"][:, nh_idx], raw_cur["sp_z"][:, nh_idx],
        lats[nh_idx], dT_6h[:, nh_idx], dZ_6h[:, nh_idx],
        var_order, plvls, norm_params, circular_lon=True,
    )
    t_prep += time.time() - t0
    t0 = time.time()
    nh_probs = _predict_m8_hanning(engine, nh_norm, stride=stride)
    t_inf += time.time() - t0
    del nh_norm

    t0 = time.time()
    sh_norm = _derive_18ch_normalized_numpy(
        raw_cur["T"][:, sh_rev], raw_cur["u"][:, sh_rev], -raw_cur["v"][:, sh_rev],
        raw_cur["RH"][:, sh_rev], raw_cur["P"][:, sh_rev], raw_cur["sp_z"][:, sh_rev],
        np.abs(lats[sh_rev]), dT_6h[:, sh_rev], dZ_6h[:, sh_rev],
        var_order, plvls, norm_params, circular_lon=True,
    )
    t_prep += time.time() - t0
    t0 = time.time()
    sh_probs = _predict_m8_hanning(engine, sh_norm, stride=stride)[::-1, :, :]
    t_inf += time.time() - t0
    del sh_norm

    n_lat, n_lon = len(lats), raw_cur["T"].shape[2]
    nh_full = np.zeros((n_lat, n_lon, nh_probs.shape[-1]), dtype=np.float32)
    sh_full = np.zeros_like(nh_full)
    nh_full[nh_idx] = nh_probs
    sh_full[sh_idx] = sh_probs
    w_nh = np.clip(0.5 * (1.0 + np.sin(np.pi * np.clip(lats, -4.0, 4.0) / 8.0)), 0.0, 1.0).astype(np.float32)
    return w_nh[:, None, None] * nh_full + (1.0 - w_nh[:, None, None]) * sh_full, t_prep, t_inf


def infer_model9_tropical(engine: Model9TropEngine, raw_trop: dict) -> tuple[np.ndarray, dict, float, float]:
    t0 = time.time()
    feats = derive_tropical_features(raw_trop)
    X_full = normalize_tropical_stack(feats)
    t_prep = time.time() - t0

    t0 = time.time()
    H, W, _ = X_full.shape
    tile_w, stride_w = 144, 72
    starts = list(range(0, W, stride_w))
    tiles = [X_full[:, (np.arange(tile_w) + c0) % W, :] for c0 in starts]
    preds = engine.predict_batch(np.stack(tiles, axis=0))

    w1d = (0.1 + 0.9 * np.hanning(tile_w)).astype(np.float32)[None, :, None]
    accum = np.zeros((H, W, 4), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)
    for i, c0 in enumerate(starts):
        cols = (np.arange(tile_w) + c0) % W
        accum[:, cols, :] += preds[i] * w1d
        wsum[:, cols, :] += w1d
    probs_0p5 = (accum / np.maximum(wsum, 1e-6))[:, :, 1:]
    return probs_0p5, feats, t_prep, time.time() - t0


def apply_m8_calibration(raw_m8: np.ndarray, m8_meta: dict, cal_km: int = 250) -> np.ndarray:
    luts = m8_meta.get("calibration_luts", {}).get("full", {})
    if not luts or cal_km <= 0:
        return raw_m8.copy()
    cal = np.empty_like(raw_m8)
    dist_key = f"{cal_km} km"
    for i, fkey in enumerate(m8_meta["front_keys"]):
        curve = luts.get(fkey, {}).get(dist_key)
        if curve is None:
            cal[..., i] = raw_m8[..., i]
        else:
            cal[..., i] = np.interp(
                raw_m8[..., i],
                np.asarray(curve["x"], dtype=np.float32),
                np.asarray(curve["y"], dtype=np.float32),
            )
    return cal


def apply_trop_calibration(raw_trop: np.ndarray, trop_meta: dict) -> np.ndarray:
    luts = trop_meta.get("isotonic_luts", {})
    if not luts:
        return raw_trop.copy()
    cal = np.empty_like(raw_trop)
    for i, cname in enumerate(("ITCZ", "MT", "TT")):
        curve = luts.get(cname)
        if curve is None:
            cal[..., i] = raw_trop[..., i]
        else:
            cal[..., i] = np.interp(
                raw_trop[..., i],
                np.asarray(curve["x"], dtype=np.float32),
                np.asarray(curve["y"], dtype=np.float32),
            )
    return cal


def synthesize_9_boundaries_0p25(
    raw_m8: np.ndarray, cal_m8: np.ndarray,
    raw_trop_0p5: np.ndarray, cal_trop_0p5: np.ndarray,
    lats: np.ndarray, m8_keys: list[str],
) -> tuple[dict, dict]:
    n_lat, n_lon = len(lats), raw_m8.shape[1]
    abs_lat = np.abs(lats)[:, None]
    polar_gate = np.clip((83.0 - abs_lat) / 4.0, 0.0, 1.0).astype(np.float32)
    extratrop_gate = (np.clip((abs_lat - 5.0) / 6.0, 0.0, 1.0) * polar_gate).astype(np.float32)

    def _embed_trop(arr_0p5: np.ndarray) -> np.ndarray:
        out = np.zeros((n_lat, n_lon, 3), dtype=np.float32)
        up = zoom(arr_0p5, (2.0, 2.0, 1.0), order=1)
        lat_sub = np.abs(lats[216:504])[:, None, None]
        edge_w = np.clip((36.0 - lat_sub) / 3.0, 0.0, 1.0).astype(np.float32)
        out[216:504, :, :] = up * edge_w
        return out

    raw_trop_full = _embed_trop(raw_trop_0p5)
    cal_trop_full = _embed_trop(cal_trop_0p5)

    m8_idx = {k: i for i, k in enumerate(m8_keys)}
    raw_dict, cal_dict = {}, {}

    for code in ("CF", "WF", "SF", "OF", "DL"):
        raw_dict[code] = raw_m8[..., m8_idx[code]] * extratrop_gate
        cal_dict[code] = cal_m8[..., m8_idx[code]] * extratrop_gate

    trof_gate = (np.clip((abs_lat - 3.0) / 4.0, 0.0, 1.0) * polar_gate).astype(np.float32)
    raw_dict["TROF"] = raw_m8[..., m8_idx["TROF"]] * trof_gate
    cal_dict["TROF"] = cal_m8[..., m8_idx["TROF"]] * trof_gate

    nh_trop_w = ((lats >= 0.0) & (lats <= 30.0))[:, None].astype(np.float32)
    raw_tt_m8 = raw_m8[..., m8_idx["TT"]] * nh_trop_w
    cal_tt_m8 = cal_m8[..., m8_idx["TT"]] * nh_trop_w
    raw_dict["TT"] = np.maximum(raw_trop_full[..., 2], 0.55 * raw_tt_m8 + 0.45 * raw_trop_full[..., 2])
    cal_dict["TT"] = np.maximum(cal_trop_full[..., 2], 0.55 * cal_tt_m8 + 0.45 * cal_trop_full[..., 2])

    raw_dict["ITCZ"] = raw_trop_full[..., 0]
    cal_dict["ITCZ"] = cal_trop_full[..., 0]
    raw_dict["MT"] = raw_trop_full[..., 1]
    cal_dict["MT"] = cal_trop_full[..., 1]
    return raw_dict, cal_dict


# --- Vectorization & RFC 7946 GeoJSON ---
def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _polyline_length_km(pts: list[tuple[float, float]]) -> float:
    return sum(_haversine_km(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)) if len(pts) >= 2 else 0.0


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
    adj = {
        (y, x): [
            (y + dy, x + dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy != 0 or dx != 0) and (y + dy, x + dx) in nodes
        ]
        for (y, x) in nodes
    }
    visited_edges, paths = set(), []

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
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)
    return paths


def _split_antimeridian_rfc7946(pts_360: list[tuple[float, float]]) -> list[list[list[float]]]:
    segments, current = [], []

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


def extract_all_9_boundaries(
    raw_dict: dict, cal_dict: dict, lons: np.ndarray, lats: np.ndarray,
    thresholds: dict, min_km: float, cycle_dt: datetime.datetime, fhr: int,
) -> tuple[dict, dict]:
    valid_dt = cycle_dt + datetime.timedelta(hours=fhr)
    init_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    valid_iso = valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_label = f"Run: {cycle_dt:%Y-%m-%d %HZ} | F{fhr:03d} | Valid: {valid_dt:%Y-%m-%d %HZ}"

    features = []
    polylines_by_type = {k: [] for k in ALL_BOUNDARIES}

    for code in ALL_BOUNDARIES:
        style = BOUNDARY_STYLE[code]
        raw_p = raw_dict[code]
        cal_p = cal_dict[code]
        thr = thresholds.get(code, 0.38)
        sigma = 1.6 if code in ("ITCZ", "MT") else 1.0
        smooth_p = gaussian_filter(raw_p, sigma=sigma, mode=("nearest", "wrap"))
        mask = smooth_p >= thr
        if not np.any(mask):
            continue

        pad = 12
        mask_pad = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1)
        mask_pad = binary_closing(mask_pad, structure=np.ones((3, 3), dtype=bool))
        min_obj = 16 if code in ("ITCZ", "MT") else 6
        try:
            mask_pad = remove_small_objects(mask_pad, max_size=min_obj - 1, connectivity=2)
        except TypeError:
            mask_pad = remove_small_objects(mask_pad, min_size=min_obj, connectivity=2)

        skel = skeletonize(mask_pad)[:, pad:-pad]
        paths = _trace_skeleton_paths(skel)

        min_len_cls = max(min_km, 380.0) if code in ("ITCZ", "MT") else (220.0 if code in ("DL", "TT") else min_km)
        for path in paths:
            if len(path) < 4:
                continue
            pts_360 = [(float(lons[c]), float(lats[r])) for r, c in path]
            length_km = _polyline_length_km(pts_360)
            if length_km < min_len_cls:
                continue

            smoothed_360 = _chaikin_smooth(pts_360, iterations=2)
            polylines_by_type[code].append(smoothed_360)

            ys = [r for r, _ in path]
            xs = [c for _, c in path]
            max_cal = float(np.max(cal_p[ys, xs]))
            mean_cal = float(np.mean(cal_p[ys, xs]))
            max_raw = float(np.max(raw_p[ys, xs]))

            for seg in _split_antimeridian_rfc7946(smoothed_360):
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": seg},
                    "properties": {
                        "boundary_code": code,
                        "boundary_name": style["name"],
                        "source_model": style["source"],
                        "stroke": style["color"],
                        "line_style": style["ls"],
                        "length_km": round(length_km, 1),
                        "max_prob_cal": round(max_cal, 3),
                        "mean_prob_cal": round(mean_cal, 3),
                        "max_prob_raw": round(max_raw, 3),
                        "run_time_utc": init_iso,
                        "valid_time_utc": valid_iso,
                        "forecast_hour": fhr,
                        "timestamp_label": ts_label,
                    },
                })

    legend_meta = [
        {
            "code": c,
            "name": BOUNDARY_STYLE[c]["name"],
            "color": BOUNDARY_STYLE[c]["color"],
            "line_style": BOUNDARY_STYLE[c]["ls"],
            "source_model": BOUNDARY_STYLE[c]["source"],
            "count": len(polylines_by_type[c]),
        }
        for c in ALL_BOUNDARIES
    ]
    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "generator": "FrontFinder Global v3 (14-Day 9-Boundary Operational: model_8 + model_9_trop)",
            "run_time_utc": init_iso,
            "valid_time_utc": valid_iso,
            "forecast_hour": fhr,
            "timestamp_label": ts_label,
            "boundary_classes": ALL_BOUNDARIES,
            "legend": legend_meta,
        },
        "features": features,
    }
    return geojson, polylines_by_type


# --- Cartography with Calibrated Boundary Probability Shading ---
def _make_shade_colors(hex_color: str, alphas: list[float]) -> list[tuple]:
    r, g, b = to_rgb(hex_color)
    return [(r, g, b, a) for a in alphas]


def _plot_probability_shading(ax, cal_cyc_0p5: dict, lons_0p5_cyc: np.ndarray, lats_0p5: np.ndarray, codes: list[str]):
    """Render translucent isotonic-calibrated boundary probability halos beneath deterministic front lines."""
    for code in SHADE_DRAW_ORDER:
        if code not in codes:
            continue
        arr = cal_cyc_0p5.get(code)
        if arr is None or float(np.max(arr)) < BOUNDARY_STYLE[code]["shade_levels"][0]:
            continue
        st = BOUNDARY_STYLE[code]
        rgba_list = _make_shade_colors(st["color"], st["shade_alphas"])
        ax.contourf(
            lons_0p5_cyc, lats_0p5, arr,
            levels=st["shade_levels"],
            colors=rgba_list,
            transform=ccrs.PlateCarree(),
            zorder=3.2,
        )


def _plot_polylines(ax, polylines_by_type: dict, codes: list[str], lw_scale: float = 1.0):
    for code in codes:
        st = BOUNDARY_STYLE[code]
        lw = st["lw"] * lw_scale
        for pts in polylines_by_type.get(code, []):
            segs, cur = [], [pts[0]]
            for p in pts[1:]:
                if abs(p[0] - cur[-1][0]) > 180.0:
                    if len(cur) >= 2:
                        segs.append(cur)
                    cur = [p]
                else:
                    cur.append(p)
            if len(cur) >= 2:
                segs.append(cur)
            for seg in segs:
                xs = [p[0] for p in seg]
                ys = [p[1] for p in seg]
                ax.plot(
                    xs, ys,
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=lw,
                    transform=ccrs.PlateCarree(),
                    path_effects=[pe.Stroke(linewidth=lw + 1.5, foreground="white", alpha=0.88), pe.Normal()],
                    zorder=6 if code in ("ITCZ", "MT") else 5,
                )


def _build_legend_handles(codes: list[str]):
    handles = [
        mlines.Line2D([], [], color=BOUNDARY_STYLE[c]["color"], linestyle=BOUNDARY_STYLE[c]["ls"],
                      linewidth=BOUNDARY_STYLE[c]["lw"] + 0.4, label=f"{c}: {BOUNDARY_STYLE[c]['name']}")
        for c in codes
    ]
    handles.append(
        mpatches.Patch(facecolor="#64748B", alpha=0.28, edgecolor="none",
                       label="Shading: Calibrated Prob (18%–90%+)")
    )
    return handles


def _save_fig_atomic(fig, out_path: Path, dpi: int = 135):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _write_bytes_atomic(out_path, buf.getvalue())


def render_all_7_domains(
    polylines_by_type: dict,
    cal_dict: dict,
    mslp_hpa: np.ndarray,
    pwat_mm: np.ndarray,
    trop_feats: dict,
    lons: np.ndarray,
    lats: np.ndarray,
    cycle_dt: datetime.datetime,
    fhr: int,
    out_dir: Path,
):
    valid_dt = cycle_dt + datetime.timedelta(hours=fhr)
    days, rem_h = divmod(fhr, 24)
    lead_tag = f"+{days}d {rem_h:02d}h" if days > 0 else f"+{rem_h:02d}h"
    title_stamp = f"GFS Init {cycle_dt:%Y-%m-%d %HZ} | F{fhr:03d} ({lead_tag}) | Valid {valid_dt:%Y-%m-%d %HZ}"

    # Subsample smoothly to 0.5° for fast, silky-smooth probability shading & MSLP contourf across all 7 maps
    lats_05 = lats[::2]
    lons_05 = lons[::2]
    mslp_sm = gaussian_filter(mslp_hpa[::2, ::2], sigma=1.6, mode=("nearest", "wrap"))
    mslp_cyc, lons_05_cyc = add_cyclic_point(mslp_sm, coord=lons_05)
    pwat_sm = gaussian_filter(pwat_mm[::2, ::2], sigma=1.4, mode=("nearest", "wrap"))
    pwat_cyc, _ = add_cyclic_point(pwat_sm, coord=lons_05)

    cal_cyc_05 = {}
    for code in ALL_BOUNDARIES:
        sm = gaussian_filter(cal_dict[code][::2, ::2], sigma=0.8, mode=("nearest", "wrap"))
        cyc, _ = add_cyclic_point(sm, coord=lons_05)
        cal_cyc_05[code] = cyc

    maps_root = out_dir / "maps"

    # 1. GLOBAL ROBINSON (All 9 Boundaries + Probability Shading)
    fig = plt.figure(figsize=(15.5, 8.3))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.55, edgecolor="#4B5563", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#9CA3AF", zorder=2)
    ax.gridlines(linewidth=0.3, color="#9CA3AF", alpha=0.45, linestyle=":")
    _plot_probability_shading(ax, cal_cyc_05, lons_05_cyc, lats_05, ALL_BOUNDARIES)
    cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(956, 1052, 4),
                    colors="#475569", linewidths=0.45, alpha=0.55, transform=ccrs.PlateCarree(), zorder=4)
    ax.clabel(cs, levels=np.arange(960, 1048, 8), inline=True, fontsize=6.0, fmt="%d")
    _plot_polylines(ax, polylines_by_type, ALL_BOUNDARIES, lw_scale=0.92)
    ax.legend(handles=_build_legend_handles(ALL_BOUNDARIES), loc="lower center",
              bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=8.2, frameon=True, facecolor="white")
    ax.set_title(f"FrontFinder Global v3 — 9-Boundary Synoptic & Tropical Forecast\n{title_stamp}",
                 fontsize=12.5, fontweight="bold", pad=10)
    _save_fig_atomic(fig, maps_root / "global" / f"global_v3_F{fhr:03d}.png", dpi=135)

    # 2. TROPICAL & MONSOON BELT (35°S-35°N Pacific-Centered + Probability Shading + 850 hPa Winds + PWAT Contours)
    fig = plt.figure(figsize=(17.0, 6.3))
    proj_t = ccrs.PlateCarree(central_longitude=180)
    ax = fig.add_subplot(1, 1, 1, projection=proj_t)
    ax.set_extent([-180, 180, -35.0, 35.0], crs=proj_t)
    ax.add_feature(cfeature.LAND, facecolor="#F5F5F4", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#F0F7FC", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#374151", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#6B7280", zorder=2)
    ax.axhline(0, color="#111827", linewidth=0.75, linestyle="--", alpha=0.55, zorder=2.5)
    # Subtle soft PWAT >= 45 mm moisture envelope so boundary shading pops clearly on top
    ax.contourf(lons_05_cyc, lats_05, pwat_cyc, levels=[42, 52, 62, 85],
                colors=["#BAE6FD", "#7DD3FC", "#38BDF8"], alpha=0.22, transform=ccrs.PlateCarree(), zorder=1)
    trop_codes = ["ITCZ", "MT", "TT", "CF", "WF", "SF", "TROF"]
    _plot_probability_shading(ax, cal_cyc_05, lons_05_cyc, lats_05, trop_codes)
    skip = (slice(None, None, 6), slice(None, None, 10))
    ax.quiver(LONS_TROP[skip[1]], LATS_TROP[skip[0]],
              gaussian_filter(trop_feats["u_850"], 2.0, mode=("nearest", "wrap"))[skip],
              gaussian_filter(trop_feats["v_850"], 2.0, mode=("nearest", "wrap"))[skip],
              color="#334155", alpha=0.34, scale=430, width=0.0013, transform=ccrs.PlateCarree(), zorder=3.8)
    cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(992, 1032, 4),
                    colors="#475569", linewidths=0.55, alpha=0.62, transform=ccrs.PlateCarree(), zorder=4)
    ax.clabel(cs, inline=True, fontsize=6.4, fmt="%d")
    _plot_polylines(ax, polylines_by_type, trop_codes, lw_scale=1.12)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#6B7280", alpha=0.45)
    gl.top_labels = False
    gl.right_labels = False
    ax.legend(handles=_build_legend_handles(trop_codes), loc="lower center",
              bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8.3, frameon=True, facecolor="white")
    ax.set_title(f"FrontFinder Global v3 — Tropical Belt (ITCZ/NETWC, Monsoonal Troughs & Waves + PWAT >42mm)\n{title_stamp}",
                 fontsize=12.0, fontweight="bold")
    _save_fig_atomic(fig, maps_root / "tropical" / f"tropical_v3_F{fhr:03d}.png", dpi=135)

    # 3-7. REGIONAL DOMAINS (CONUS, C/S America, Europe 0°, Middle East, Australia/SH)
    zooms = [
        ("conus",    "CONUS & Western Atlantic (Fronts, Troughs, Drylines & Waves)", [-132, -55, 14, 56], 0,   (11.6, 7.2)),
        ("americas", "Central & South America (ITCZ, SACZ, Andes & SH Fronts)",      [-120, -30, -58, 32], 0, (10.8, 8.6)),
        ("europe",   "Europe & North Atlantic (0° Prime Meridian Continuity)",        [-45, 45, 25, 72], 0,   (11.6, 7.2)),
        ("mideast",  "Middle East, North Africa & Arabian Sea",                      [15, 78, 5, 48], 0,     (11.4, 7.4)),
        ("sh_aus",   "Australia, Coral Sea, NZ & Southern Ocean (MT + SH Fronts)",   [95, 185, -55, 5], 180, (11.6, 7.2)),
    ]
    for tag, subtitle, extent, clon, fsize in zooms:
        fig = plt.figure(figsize=fsize)
        proj = ccrs.PlateCarree(central_longitude=clon)
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        if clon == 180:
            ax.set_extent([extent[0] - 180, extent[1] - 180, extent[2], extent[3]], crs=proj)
        else:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#374151", zorder=2)
        ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#6B7280", zorder=2)
        if tag == "conus":
            ax.add_feature(cfeature.STATES, linewidth=0.35, edgecolor="#9CA3AF", zorder=2)
        if tag == "europe":
            ax.axvline(0, color="#6B7280", linewidth=0.7, linestyle=":", alpha=0.6)
        _plot_probability_shading(ax, cal_cyc_05, lons_05_cyc, lats_05, ALL_BOUNDARIES)
        cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(956, 1052, 4),
                        colors="#475569", linewidths=0.65, alpha=0.68, transform=ccrs.PlateCarree(), zorder=4)
        ax.clabel(cs, inline=True, fontsize=7.0, fmt="%d")
        _plot_polylines(ax, polylines_by_type, ALL_BOUNDARIES, lw_scale=1.08)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#9CA3AF", alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        ax.legend(handles=_build_legend_handles(ALL_BOUNDARIES), loc="lower center",
                  bbox_to_anchor=(0.5, -0.15), ncol=5, fontsize=7.8, frameon=True, facecolor="white")
        ax.set_title(f"FrontFinder Global v3 — {subtitle}\n{title_stamp}", fontsize=11.3, fontweight="bold")
        _save_fig_atomic(fig, maps_root / tag / f"{tag}_v3_F{fhr:03d}.png", dpi=135)


def build_all_7_gifs(out_dir: Path, fhrs: list[int], duration_ms: int = 500) -> dict:
    """Build animated GIF loops for EVERY ONE of the 7 domains."""
    if len(fhrs) < 2:
        return {}
    from PIL import Image

    loops_dir = out_dir / "loops"
    loops_dir.mkdir(parents=True, exist_ok=True)
    loop_paths = {}

    for domain in ALL_DOMAINS:
        frames = []
        for fhr in fhrs:
            p = out_dir / "maps" / domain / f"{domain}_v3_F{fhr:03d}.png"
            if p.is_file():
                im = Image.open(p).convert("RGB")
                # Quantize cleanly with adaptive palette to keep 43-frame GIFs crisp and compact
                frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        if len(frames) >= 2:
            buf = io.BytesIO()
            frames[0].save(
                buf, format="GIF", save_all=True, append_images=frames[1:],
                duration=duration_ms, loop=0, optimize=True,
            )
            gif_path = loops_dir / f"{domain}_v3_loop.gif"
            _write_bytes_atomic(gif_path, buf.getvalue())
            loop_paths[domain] = {
                "file": str(gif_path),
                "frames": len(frames),
                "size_mb": round(gif_path.stat().st_size / (1024 * 1024), 2),
            }
            print(f"  Built loop: {gif_path.name} ({len(frames)} frames, {loop_paths[domain]['size_mb']:.2f} MB)", flush=True)
    return loop_paths


def prune_old_cycles(out_root: Path, keep_cycles: int):
    """Keep only the most recent `keep_cycles` gfs_* folders to protect disk space."""
    if keep_cycles <= 0 or not out_root.is_dir():
        return
    dirs = sorted([d for d in out_root.iterdir() if d.is_dir() and d.name.startswith("gfs_")])
    while len(dirs) > keep_cycles:
        old = dirs.pop(0)
        print(f"Pruning old cycle directory: {old.name}", flush=True)
        shutil.rmtree(old, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="FrontFinder Global v3 — 14-Day 9-Boundary Operational Forecast Runner")
    parser.add_argument("--cycle", type=str, default="auto", help="YYYYMMDDHH or 'auto' (latest complete cycle)")
    parser.add_argument("--forecast_hours", nargs="+", type=int, default=None,
                        help="Custom forecast hours (default: 0..168 step 6 + 180..336 step 12 = 43 steps)")
    parser.add_argument("--backend", type=str, default="tf", choices=["tf", "onnx"],
                        help="Backend for model_8 (default: tf GPU full FP32; or onnx CPU)")
    parser.add_argument("--onnx_precision", type=str, default="int8", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--stride", type=int, default=96, help="model_8 sliding window stride (64 or 96)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--min_front_km", type=float, default=250.0)
    parser.add_argument("--out_root", type=str, default="forecasts_global_v3")
    parser.add_argument("--keep_cycles", type=int, default=4, help="Retain last N cycles on disk (0=unlimited)")
    parser.add_argument("--wait_minutes", type=int, default=20, help="Minutes to wait if newest active GFS cycle is still uploading max fhr")
    parser.add_argument("--gif_duration_ms", type=int, default=480)
    args = parser.parse_args()

    t_run_start = time.time()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    fhrs = sorted(set(args.forecast_hours)) if args.forecast_hours else list(DEFAULT_14DAY_FHRS)
    repo_root = Path(__file__).resolve().parent

    m8_meta = json.loads((repo_root / "trained_model/model_8/onnx/model_8_runtime_meta.json").read_text(encoding="utf-8"))
    m9_meta = json.loads((repo_root / "trained_model/model_9_trop/onnx/model_9_trop_runtime_meta.json").read_text(encoding="utf-8"))

    m8_engine = Model8Engine(args.backend, repo_root, precision=args.onnx_precision, batch_size=args.batch_size)
    m9_engine = Model9TropEngine(repo_root / "trained_model/model_9_trop/onnx/model_9_trop_fp32.onnx")

    session = make_http_session()
    if args.cycle.lower() == "auto":
        cycle_dt = detect_latest_complete_gfs_cycle(session, check_fhr=max(fhrs), wait_minutes=args.wait_minutes)
    else:
        cycle_dt = datetime.datetime.strptime(args.cycle, "%Y%m%d%H")

    out_root = repo_root / args.out_root
    out_dir = out_root / f"gfs_{cycle_dt:%Y%m%d%H}"
    (out_dir / "geojson").mkdir(parents=True, exist_ok=True)
    cache_dir = Path(f"/dev/shm/ff_v3_grib_{cycle_dt:%Y%m%d%H}_{os.getpid()}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== FrontFinder Global v3 | Cycle {cycle_dt:%Y-%m-%d %HZ} | "
        f"{len(fhrs)} steps (F{fhrs[0]:03d}..F{fhrs[-1]:03d}) | {len(ALL_DOMAINS)} domains + shading + loops ===",
        flush=True,
    )

    # Fetch prior 6h analysis (cycle_dt - 6h f000) so F000 has exact live 6h tendencies (dT_6h, dZ_6h)
    prev_dt = cycle_dt - datetime.timedelta(hours=6)
    prev_raw_m8 = None
    prev_fhr_val = -6
    try:
        prev_grib, p_mb, p_s = download_gfs_subset_v3(
            session, prev_dt, 0, cache_dir, tag=f"gfs_{prev_dt:%Y%m%d%H}_f000_prev6h.grib2"
        )
        prev_raw_m8_full, _, _, _ = load_raw_gfs_fields_v3(prev_grib, m8_meta["pressure_levels"])
        prev_raw_m8 = {"T": prev_raw_m8_full["T"], "sp_z": prev_raw_m8_full["sp_z"]}
        prev_grib.unlink(missing_ok=True)
        print(f"  Loaded t-6h analysis ({prev_dt:%Y-%m-%d %HZ}, {p_mb:.1f} MB in {p_s:.1f}s) for live F000 tendencies.", flush=True)
    except Exception as exc:
        print(f"  WARN: Could not fetch t-6h analysis ({exc}); F000 will use zero tendency.", flush=True)

    step_records = []
    completed_fhrs = []

    for idx_step, fhr in enumerate(fhrs, 1):
        t_step = time.time()
        try:
            grib_path, dl_mb, dl_sec = download_gfs_subset_v3(session, cycle_dt, fhr, cache_dir)
            raw_m8, raw_trop, lons, lats = load_raw_gfs_fields_v3(grib_path, m8_meta["pressure_levels"])
            grib_path.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  [F{fhr:03d}] SKIPPED (download/parse error: {exc})", flush=True)
            continue

        dt_prev = float(fhr - prev_fhr_val)
        raw_m8_probs, m8_prep_s, m8_inf_s = infer_model8_global(
            m8_engine, raw_m8, prev_raw_m8, dt_prev, lats, m8_meta, stride=args.stride
        )
        cal_m8_probs = apply_m8_calibration(raw_m8_probs, m8_meta, cal_km=250)

        raw_trop_probs, trop_feats, m9_prep_s, m9_inf_s = infer_model9_tropical(m9_engine, raw_trop)
        cal_trop_probs = apply_trop_calibration(raw_trop_probs, m9_meta)

        raw_dict, cal_dict = synthesize_9_boundaries_0p25(
            raw_m8_probs, cal_m8_probs, raw_trop_probs, cal_trop_probs, lats, m8_meta["front_keys"]
        )

        geojson, polylines = extract_all_9_boundaries(
            raw_dict, cal_dict, lons, lats, DEFAULT_RAW_THRESHOLDS, args.min_front_km, cycle_dt, fhr
        )

        t_io = time.time()
        _write_bytes_atomic(
            out_dir / "geojson" / f"fronts_global_v3_F{fhr:03d}.geojson",
            json.dumps(geojson, separators=(",", ":")).encode("utf-8"),
        )
        render_all_7_domains(
            polylines, cal_dict, raw_m8["mslp_hpa"], raw_m8["pwat_mm"], trop_feats,
            lons, lats, cycle_dt, fhr, out_dir
        )
        io_sec = time.time() - t_io

        prev_raw_m8 = {"T": raw_m8["T"], "sp_z": raw_m8["sp_z"]}
        prev_fhr_val = fhr
        completed_fhrs.append(fhr)

        rss_mb = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
        counts = {k: len(polylines[k]) for k in ALL_BOUNDARIES}
        step_sec = time.time() - t_step
        print(
            f"  [{idx_step:2d}/{len(fhrs)} F{fhr:03d}] {step_sec:.1f}s (dl={dl_sec:.1f}s, m8={m8_inf_s:.1f}s, "
            f"m9={m9_inf_s:.2f}s, 7maps={io_sec:.1f}s) | RAM={rss_mb:.0f} MB | {counts}",
            flush=True,
        )
        step_records.append({
            "fhr": fhr,
            "valid_time_utc": (cycle_dt + datetime.timedelta(hours=fhr)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "download_mb": round(dl_mb, 2),
            "download_sec": round(dl_sec, 2),
            "m8_prep_sec": round(m8_prep_s, 2),
            "m8_infer_sec": round(m8_inf_s, 2),
            "m9_infer_sec": round(m9_inf_s, 3),
            "maps_io_sec": round(io_sec, 2),
            "step_total_sec": round(step_sec, 2),
            "boundary_counts": counts,
        })

    shutil.rmtree(cache_dir, ignore_errors=True)

    print("\n=== Building Animated GIF Loops for All 7 Domains ===", flush=True)
    loop_info = build_all_7_gifs(out_dir, completed_fhrs, duration_ms=args.gif_duration_ms)

    prune_old_cycles(out_root, args.keep_cycles)

    total_disk_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    manifest = {
        "runner": "run_global_forecast_v3.py",
        "cycle_utc": cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_tag": f"{cycle_dt:%Y%m%d%H}",
        "forecast_hours_completed": completed_fhrs,
        "num_steps": len(completed_fhrs),
        "domains": ALL_DOMAINS,
        "boundary_classes": ALL_BOUNDARIES,
        "probability_shading_enabled": True,
        "models": {
            "model_8": {"file": m8_engine.file_name, "backend": args.backend, "provider": m8_engine.active_provider},
            "model_9_trop": {"file": m9_engine.file_name, "provider": m9_engine.active_provider},
        },
        "loops": loop_info,
        "peak_rss_mb": round(peak_rss_mb, 1),
        "total_runtime_sec": round(time.time() - t_run_start, 2),
        "total_output_mb": round(total_disk_mb, 2),
        "steps": step_records,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path = out_dir / f"manifest_{cycle_dt:%Y%m%d%H}.json"
    _write_bytes_atomic(manifest_path, manifest_bytes)
    _write_bytes_atomic(out_root / "latest_manifest.json", manifest_bytes)
    print(
        f"\n=== Complete! Cycle {cycle_dt:%Y-%m-%d %HZ} | {len(completed_fhrs)} steps | "
        f"7 domain loops | {total_disk_mb:.1f} MB | {manifest['total_runtime_sec']:.1f}s | Peak RAM {peak_rss_mb:.0f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
