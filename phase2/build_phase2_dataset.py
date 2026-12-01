"""
Phase 2 Dataset Builder (`model_8`): 6-Hourly Multi-Season GFS + NOAA Front/Trough/Dryline Archive.

Builds compact float16 predictor + uint8 label snapshots on fast native WSL2 ext4 storage
(default: `/home/dave8/fronts_phase2_data`) without modifying any existing `tf_data/`,
`grib_nc/`, `fronts_nc/`, or `model_7` files.

Upgrades over Phase 0/1 pipeline:
1. 6-hourly synoptic sampling (00, 06, 12, 18Z) via parallel AWS S3 `.idx` byte-range fetches
   (25 GRIB2 records = ~22 MB/step vs. ~520 MB full GFS, auto-cleaned after extraction).
2. 18 predictor variables x 5 vertical levels (surface, 1000, 950, 900, 850 hPa = 90 channels):
   - Core 12: T, Td, Tv, theta, theta_e, theta_v, RH, r, q, u, v, sp_z
   - Kinematic & Baric 4: div (horizontal divergence), vort (relative vorticity),
     lap_z (pressure/height trough curvature Laplacian), grad_td (dewpoint gradient magnitude)
   - Temporal Tendency 2: dT_6h (T(t) - T(t-6h)), dZ_6h (sp_z(t) - sp_z(t-6h))
3. 8-class boundary labels directly rasterized from NOAA Unified Surface Analysis XMLs
   (`front_labels/pres_pmsl_YYYYMMDDHHf000.xml`) with exact 0-360 deg alignment:
   - 0: Background
   - 1: Cold Front (CF, CF-F, CF-D)
   - 2: Warm Front (WF, WF-F, WF-D)
   - 3: Stationary Front (SF, SF-F, SF-D)
   - 4: Occluded Front (OF, OF-F, OF-D)
   - 5: Synoptic Surface Trough (TROF)
   - 6: Tropical Trough / Tropical Wave (TROPICAL_TROF)
   - 7: Dryline (DRY_LINE)
"""

import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import maximum_filter
from urllib3.util.retry import Retry
import xarray as xr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from utils import data_utils


# Exact 25 GRIB2 records required for all 18 predictors
REQUIRED_GFS_RECORDS = {
    ("TMP", "1000 mb"), ("UGRD", "1000 mb"), ("VGRD", "1000 mb"), ("RH", "1000 mb"), ("HGT", "1000 mb"),
    ("TMP", "950 mb"),  ("UGRD", "950 mb"),  ("VGRD", "950 mb"),  ("RH", "950 mb"),  ("HGT", "950 mb"),
    ("TMP", "900 mb"),  ("UGRD", "900 mb"),  ("VGRD", "900 mb"),  ("RH", "900 mb"),  ("HGT", "900 mb"),
    ("TMP", "850 mb"),  ("UGRD", "850 mb"),  ("VGRD", "850 mb"),  ("RH", "850 mb"),  ("HGT", "850 mb"),
    ("PRES", "surface"),
    ("TMP", "0.995 sigma level"), ("UGRD", "0.995 sigma level"),
    ("VGRD", "0.995 sigma level"), ("RH", "0.995 sigma level"),
}

PRESSURE_LEVELS = ["surface", "1000", "950", "900", "850"]
VAR_ORDER_V2 = [
    "T", "Td", "Tv", "theta", "theta_e", "theta_v",
    "RH", "r", "q", "u", "v", "sp_z",
    "div", "vort", "lap_z", "grad_td", "dT_6h", "dZ_6h",
]

# 8-class mapping from raw NOAA XML pgenType -> integer class (0=BG, 1..7=boundaries)
XML_TO_CLASS_V2 = {
    "COLD_FRONT": 1, "COLD_FRONT_FORM": 1, "COLD_FRONT_DISS": 1,
    "WARM_FRONT": 2, "WARM_FRONT_FORM": 2, "WARM_FRONT_DISS": 2,
    "STATIONARY_FRONT": 3, "STATIONARY_FRONT_FORM": 3, "STATIONARY_FRONT_DISS": 3,
    "OCCLUDED_FRONT": 4, "OCCLUDED_FRONT_FORM": 4, "OCCLUDED_FRONT_DISS": 4,
    "TROF": 5,
    "TROPICAL_TROF": 6,
    "DRY_LINE": 7,
}
CLASS_NAMES_V2 = ["BG", "CF", "WF", "SF", "OF", "TROF", "TT", "DL"]

# Normalization bounds [max, min] for the 6 new kinematic/baric/tendency predictors
EXTRA_NORM_PARAMS = {
    "div_surface":   [15.0, -15.0], "div_1000":   [15.0, -15.0], "div_950":   [15.0, -15.0], "div_900":   [15.0, -15.0], "div_850":   [15.0, -15.0],
    "vort_surface":  [25.0, -25.0], "vort_1000":  [25.0, -25.0], "vort_950":  [25.0, -25.0], "vort_900":  [25.0, -25.0], "vort_850":  [25.0, -25.0],
    "lap_z_surface": [8.0,  -8.0],  "lap_z_1000": [6.0,  -6.0],  "lap_z_950": [6.0,  -6.0],  "lap_z_900": [6.0,  -6.0],  "lap_z_850": [6.0,  -6.0],
    "grad_td_surface": [15.0, 0.0], "grad_td_1000": [15.0, 0.0], "grad_td_950": [15.0, 0.0], "grad_td_900": [15.0, 0.0], "grad_td_850": [15.0, 0.0],
    "dT_6h_surface": [12.0, -12.0], "dT_6h_1000": [10.0, -10.0], "dT_6h_950": [10.0, -10.0], "dT_6h_900": [10.0, -10.0], "dT_6h_850": [10.0, -10.0],
    "dZ_6h_surface": [15.0, -15.0], "dZ_6h_1000": [12.0, -12.0], "dZ_6h_950": [12.0, -12.0], "dZ_6h_900": [12.0, -12.0], "dZ_6h_850": [12.0, -12.0],
}

# Physical constants matching utils/variables.py
RD = 287.04
RV = 461.5
CPD = 1005.7
KD = RD / CPD
EPSILON = RD / RV
E_KNOT = 611.2
LV = 2.257e6

# Exact NOAA Unified Surface Analysis 0.25-deg grid (320 lat x 920 lon)
LONS_FULL = np.arange(130.0, 360.0, 0.25, dtype=np.float64)   # 920 cols: 130.0 .. 359.75
LATS_FULL = np.arange(80.0, 0.0, -0.25, dtype=np.float64)     # 320 rows: 80.0 .. 0.25


def get_norm_params_v2() -> dict:
    p = {k: [float(v[0]), float(v[1])] for k, v in data_utils.normalization_parameters.items()}
    p.update(EXTRA_NORM_PARAMS)
    return p


def make_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET", "HEAD"])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=24, pool_maxsize=24)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FrontFinder-Phase2Builder/1.0"})
    return session


def aws_gfs_f000_url(dt: datetime.datetime) -> str:
    ymd = dt.strftime("%Y%m%d")
    hh = dt.strftime("%H")
    if dt < datetime.datetime(2021, 3, 22, 0):
        return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/gfs.t{hh}z.pgrb2.0p25.f000"
    return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f000"


def _parse_idx_ranges(idx_text: str):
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
        if key in REQUIRED_GFS_RECORDS and key not in matched:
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


def fetch_raw_gfs_snapshot(dt: datetime.datetime, session: requests.Session) -> dict | None:
    """Download 25-record GFS f000 byte-range subset into temp file, extract (Z, 320, 920) arrays, and clean up."""
    base_url = aws_gfs_f000_url(dt)
    tmp_path = None
    try:
        idx_r = session.get(base_url + ".idx", timeout=20)
        if idx_r.status_code != 200:
            return None
        ranges, matched = _parse_idx_ranges(idx_r.text)
        if len(REQUIRED_GFS_RECORDS - matched) > 0:
            return None

        tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
        fd, tmp_str = tempfile.mkstemp(prefix=f"gfs_{dt:%Y%m%d%H}_", suffix=".grib2", dir=tmp_dir)
        tmp_path = Path(tmp_str)
        with os.fdopen(fd, "wb") as fout:
            for start, end in ranges:
                hdr = {"Range": f"bytes={start}-{end}" if end is not None else f"bytes={start}-"}
                r = session.get(base_url, headers=hdr, timeout=45)
                r.raise_for_status()
                fout.write(r.content)

        pl_num = [1000, 950, 900, 850]

        def _open(fkeys):
            ds = xr.open_dataset(str(tmp_path), engine="cfgrib", backend_kwargs={"filter_by_keys": fkeys, "indexpath": ""})
            if ds["latitude"].values[0] < ds["latitude"].values[-1]:
                ds = ds.sortby("latitude", ascending=False)
            return ds.sel(longitude=slice(130.0, 359.75), latitude=slice(80.0, 0.25))

        pl_ds = _open({"typeOfLevel": "isobaricInhPa"}).sel(isobaricInhPa=pl_num)
        sp_ds = _open({"typeOfLevel": "surface", "stepType": "instant"})
        sig_ds = _open({"typeOfLevel": "sigma", "stepType": "instant"})

        T_pl = pl_ds["t"].values.astype(np.float32)
        u_pl = pl_ds["u"].values.astype(np.float32)
        v_pl = pl_ds["v"].values.astype(np.float32)
        RH_pl = (pl_ds["r"].values / 100.0).astype(np.float32)
        z_pl = (pl_ds["gh"].values / 10.0).astype(np.float32)
        P_pl = np.empty_like(T_pl)
        for i, lvl in enumerate(pl_num):
            P_pl[i] = float(lvl) * 100.0

        sp_pa = sp_ds["sp"].values.astype(np.float32)[np.newaxis, ...]
        T_sfc = sig_ds["t"].values.astype(np.float32)[np.newaxis, ...]
        u_sfc = sig_ds["u"].values.astype(np.float32)[np.newaxis, ...]
        v_sfc = sig_ds["v"].values.astype(np.float32)[np.newaxis, ...]
        RH_sfc = (sig_ds["r"].values / 100.0).astype(np.float32)[np.newaxis, ...]

        pl_ds.close()
        sp_ds.close()
        sig_ds.close()

        T = np.concatenate([T_sfc, T_pl], axis=0)
        u = np.concatenate([u_sfc, u_pl], axis=0)
        v = np.concatenate([v_sfc, v_pl], axis=0)
        RH = np.concatenate([RH_sfc, RH_pl], axis=0)
        P = np.concatenate([sp_pa, P_pl], axis=0)
        sp_z = np.concatenate([sp_pa / 100.0, z_pl], axis=0)

        if T.shape != (5, 320, 920):
            return None
        return {"T": T, "u": u, "v": v, "RH": RH, "P": P, "sp_z": sp_z}
    except Exception as exc:
        print(f"    WARN fetch failed for {dt:%Y-%m-%d %H}Z: {exc}", flush=True)
        return None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def rasterize_noaa_xml_v2(xml_path: Path) -> np.ndarray | None:
    """
    Rasterize a NOAA Unified Surface Analysis XML directly onto (320, 920) (lat, lon)
    aligned exactly to LATS_FULL (80.0..0.25) and LONS_FULL (130.0..359.75).
    Returns uint8 array with classes 0..7 (BG, CF, WF, SF, OF, TROF, TT, DL).
    """
    if not xml_path.is_file():
        return None
    try:
        tree = ET.parse(str(xml_path), parser=ET.XMLParser(encoding="utf-8"))
        root = tree.getroot()
    except Exception:
        return None

    label_grid = np.zeros((len(LATS_FULL), len(LONS_FULL)), dtype=np.uint8)
    n_lines = 0

    # Priority order: draw TROF first so sharper primary fronts/drylines/TT take precedence on overlap
    lines_by_priority = []
    for line in root.iter("Line"):
        ptype = line.get("pgenType")
        cls_id = XML_TO_CLASS_V2.get(ptype)
        if cls_id is None:
            continue
        pts = [(float(pt.get("Lon")), float(pt.get("Lat"))) for pt in line.iter("Point")]
        if len(pts) < 2:
            continue
        prio = 0 if cls_id == 5 else (1 if cls_id in (3, 6) else 2)
        lines_by_priority.append((prio, cls_id, pts))

    if not lines_by_priority:
        return None

    lines_by_priority.sort(key=lambda x: x[0])
    for _, cls_id, pts in lines_by_priority:
        lons = np.array([p[0] for p in pts], dtype=np.float64)
        lats = np.array([p[1] for p in pts], dtype=np.float64)
        # Convert all longitudes cleanly to [0, 360)
        lons = np.where(lons < 0.0, lons + 360.0, lons)

        # Densify along each segment at <= 0.1 deg spacing (~10 km) for clean continuous 0.25 deg rasterization
        for i in range(len(lons) - 1):
            dlon = lons[i + 1] - lons[i]
            if abs(dlon) > 180.0:
                # Skip corrupt jump across 0/360 outside NOAA domain
                continue
            dlat = lats[i + 1] - lats[i]
            n_sub = max(2, int(np.ceil(max(abs(dlon), abs(dlat)) / 0.08)) + 1)
            seg_lon = np.linspace(lons[i], lons[i + 1], n_sub)
            seg_lat = np.linspace(lats[i], lats[i + 1], n_sub)

            in_dom = (seg_lon >= 129.875) & (seg_lon <= 359.875) & (seg_lat >= 0.125) & (seg_lat <= 80.125)
            if not np.any(in_dom):
                continue
            ix = np.clip(np.rint((seg_lon[in_dom] - 130.0) / 0.25).astype(np.int32), 0, len(LONS_FULL) - 1)
            iy = np.clip(np.rint((80.0 - seg_lat[in_dom]) / 0.25).astype(np.int32), 0, len(LATS_FULL) - 1)
            label_grid[iy, ix] = cls_id
            n_lines += 1

    return label_grid if n_lines > 0 else None


def compute_18ch_normalized(raw_cur: dict, raw_prev: dict | None, norm_params: dict) -> np.ndarray:
    """
    Compute all 18 predictors across 5 levels and normalize to float16 array of shape (920, 320, 5, 18).
    """
    T = raw_cur["T"].astype(np.float64)
    u = raw_cur["u"].astype(np.float64)
    v = raw_cur["v"].astype(np.float64)
    RH = raw_cur["RH"].astype(np.float64)
    P = raw_cur["P"].astype(np.float64)
    sp_z = raw_cur["sp_z"].astype(np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        es = E_KNOT * np.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / T)))
        e = RH * es
        w = EPSILON * e / (P - e)
        q = w / (w + 1.0)
        vap_pres_hpa = (P * q) / (0.622 + 0.378 * q) / 100.0
        Td = (240.7263 / ((7.591386 / np.log10(vap_pres_hpa / 6.116441)) - 1.0)) + 273.15
        e_td = E_KNOT * np.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / Td)))
        r_kgkg = EPSILON * e_td / (P - e_td)
        Tv = T * (1.0 + (r_kgkg / EPSILON)) / (1.0 + r_kgkg)
        r = r_kgkg * 1000.0
        exner = np.power(1e5 / P, KD)
        theta = T * exner
        theta_v = Tv * exner
        rh_td = np.exp((LV / RV) * (1.0 / T - 1.0 / Td))
        theta_e = theta * np.power(rh_td, -r_kgkg * RV / CPD) * np.exp(LV * r_kgkg / (CPD * T))

    # Metric grid spacing on 0.25-deg lat/lon grid (meters)
    # Note: LATS_FULL decreases with row index (80 -> 0.25), so dy_step is negative (-27,799 m)
    cos_lat = np.maximum(np.cos(np.radians(LATS_FULL)), 0.12)[np.newaxis, :, np.newaxis]  # (1, 320, 1)
    dx_m = (111195.0 * 0.25) * cos_lat
    dy_m = 111195.0 * 0.25  # northward is -axis1

    du_dx = np.gradient(u, axis=2) / dx_m
    dv_dy = -np.gradient(v, axis=1) / dy_m  # minus because axis 1 runs North -> South
    dv_dx = np.gradient(v, axis=2) / dx_m
    du_dy = -np.gradient(u, axis=1) / dy_m

    div = (du_dx + dv_dy) * 1e5     # 10^-5 s^-1
    vort = (dv_dx - du_dy) * 1e5    # 10^-5 s^-1

    # Baric/height trough curvature Laplacian (scaled to units / (100 km)^2)
    dx_100 = dx_m / 1e5
    dy_100 = dy_m / 1e5
    d2z_dx2 = np.gradient(np.gradient(sp_z, axis=2) / dx_100, axis=2) / dx_100
    d2z_dy2 = np.gradient(np.gradient(sp_z, axis=1) / dy_100, axis=1) / dy_100
    lap_z = d2z_dx2 + d2z_dy2

    # Horizontal dewpoint gradient magnitude |grad(Td)| in K / 100 km (dryline + front locator)
    dtd_dx = np.gradient(Td, axis=2) / dx_100
    dtd_dy = np.gradient(Td, axis=1) / dy_100
    grad_td = np.sqrt(dtd_dx ** 2 + dtd_dy ** 2)

    # 6-hour temporal tendencies (T(t) - T(t-6h), sp_z(t) - sp_z(t-6h))
    if raw_prev is not None:
        dT_6h = T - raw_prev["T"].astype(np.float64)
        dZ_6h = sp_z - raw_prev["sp_z"].astype(np.float64)
    else:
        dT_6h = np.zeros_like(T)
        dZ_6h = np.zeros_like(sp_z)

    raw_map = {
        "T": T, "Td": Td, "Tv": Tv, "theta": theta, "theta_e": theta_e, "theta_v": theta_v,
        "RH": RH, "r": r, "q": q, "u": u, "v": v, "sp_z": sp_z,
        "div": div, "vort": vort, "lap_z": lap_z, "grad_td": grad_td,
        "dT_6h": dT_6h, "dZ_6h": dZ_6h,
    }

    # Normalize & transpose to (lon=920, lat=320, z=5, vars=18) in float16
    out = np.empty((920, 320, 5, len(VAR_ORDER_V2)), dtype=np.float16)
    for v_idx, vname in enumerate(VAR_ORDER_V2):
        arr = raw_map[vname]
        for z_idx, plvl in enumerate(PRESSURE_LEVELS):
            vmax, vmin = norm_params[f"{vname}_{plvl}"]
            normed = np.nan_to_num((arr[z_idx] - vmin) / (vmax - vmin), nan=0.0, posinf=1.0, neginf=0.0)
            # Clip mild outliers for extreme gradients/tendencies to keep float16 & NN inputs stable
            if vname in ("div", "vort", "lap_z", "grad_td", "dT_6h", "dZ_6h"):
                normed = np.clip(normed, -1.5, 2.5)
            out[:, :, z_idx, v_idx] = normed.T.astype(np.float16)
    return out


def build_month(ym: str, xml_dir: Path, out_root: Path, norm_params: dict,
                hours: list[int], workers: int = 4, overwrite: bool = False):
    year, month = int(ym[:4]), int(ym[4:6])
    n_days = calendar.monthrange(year, month)[1]
    month_dir = out_root / ym
    month_dir.mkdir(parents=True, exist_ok=True)

    # Build ordered list of target timestamps + 1 preceding 6h anchor timestamp for exact dT_6h/dZ_6h on day 1 00Z
    target_dts = [
        datetime.datetime(year, month, d, h)
        for d in range(1, n_days + 1)
        for h in hours
    ]
    anchor_dt = target_dts[0] - datetime.timedelta(hours=6)

    # Check which timestamps already exist on disk (resume-safe, verify non-truncated X file)
    todo_dts = []
    for dt in target_dts:
        tag = dt.strftime("%Y%m%d%H")
        xp = month_dir / f"X_{tag}.npy"
        yp = month_dir / f"Y_{tag}.npy"
        if overwrite or not (xp.is_file() and yp.is_file() and xp.stat().st_size > 40_000_000):
            todo_dts.append(dt)

    if not todo_dts:
        print(f"[{ym}] All {len(target_dts)} snapshots already built — skipping.", flush=True)
        return

    print(f"\n=== Building Month {ym}: {len(todo_dts)}/{len(target_dts)} snapshots ({hours}Z) ===", flush=True)
    t_month = time.time()

    # Determine unique GFS timestamps needed (target + its t-6h predecessor)
    needed_gfs = set()
    for dt in todo_dts:
        needed_gfs.add(dt)
        needed_gfs.add(dt - datetime.timedelta(hours=6))
    needed_sorted = sorted(needed_gfs)

    # Process in rolling 2-day chunks (9 timestamps at a time) to bound RAM (< 2 GB) while keeping 4x download concurrency
    chunk_size = 8
    session = make_http_session()
    prev_raw_cache: dict[datetime.datetime, dict] = {}
    built_count = 0
    skipped_count = 0

    for start_i in range(0, len(todo_dts), chunk_size):
        batch_targets = todo_dts[start_i:start_i + chunk_size]
        batch_needed = sorted(
            {dt for dt in batch_targets} | {dt - datetime.timedelta(hours=6) for dt in batch_targets}
        )
        to_fetch = [dt for dt in batch_needed if dt not in prev_raw_cache]

        fetched: dict[datetime.datetime, dict | None] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_raw_gfs_snapshot, dt, session): dt for dt in to_fetch}
            for fut in as_completed(futs):
                dt = futs[fut]
                fetched[dt] = fut.result()

        raw_pool = {**prev_raw_cache, **{k: v for k, v in fetched.items() if v is not None}}

        for dt in batch_targets:
            tag = dt.strftime("%Y%m%d%H")
            raw_cur = raw_pool.get(dt)
            if raw_cur is None:
                skipped_count += 1
                continue

            xml_path = xml_dir / f"pres_pmsl_{tag}f000.xml"
            y_latlon = rasterize_noaa_xml_v2(xml_path)
            if y_latlon is None:
                skipped_count += 1
                continue

            raw_prev = raw_pool.get(dt - datetime.timedelta(hours=6))
            x_arr = compute_18ch_normalized(raw_cur, raw_prev, norm_params)  # (920, 320, 5, 18) float16
            # Store label aligned to (lon=920, lat=320) uint8 (matches x_arr first two axes!)
            y_arr = y_latlon.T.astype(np.uint8)

            np.save(month_dir / f"X_{tag}.npy", x_arr)
            np.save(month_dir / f"Y_{tag}.npy", y_arr)
            built_count += 1

        # Keep only the last timestamp of this chunk in cache for the next chunk's t-6h lookup
        last_dt = batch_targets[-1]
        prev_raw_cache = {last_dt: raw_pool[last_dt]} if last_dt in raw_pool else {}

        if (start_i // chunk_size) % 3 == 0 or (start_i + chunk_size) >= len(todo_dts):
            print(
                f"  [{ym}] Progress: {min(start_i + chunk_size, len(todo_dts))}/{len(todo_dts)} "
                f"(built={built_count}, skipped={skipped_count}, {time.time() - t_month:.1f}s)",
                flush=True,
            )

    print(f"=== Completed {ym}: built={built_count}, skipped={skipped_count} in {time.time() - t_month:.1f}s ===", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build Phase 2 6-hourly 18-variable ext4 dataset for model_8.")
    parser.add_argument("--months", type=str, nargs="+", required=True,
                        help="Months in YYYYMM format (e.g. 202104 202105 202107 202108 202110 202112).")
    parser.add_argument("--hours", type=int, nargs="+", default=[0, 6, 12, 18],
                        help="UTC hours to build (default: 0 6 12 18).")
    parser.add_argument("--xml_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/front_labels")
    parser.add_argument("--outdir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/phase2_data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)
    norm_params = get_norm_params_v2()

    meta_path = out_root / "dataset_v2_meta.json"
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump({
            "version": "phase2_v2",
            "variables": VAR_ORDER_V2,
            "pressure_levels": PRESSURE_LEVELS,
            "class_names": CLASS_NAMES_V2,
            "xml_to_class": XML_TO_CLASS_V2,
            "grid_shape_lon_lat_z_v": [920, 320, 5, len(VAR_ORDER_V2)],
            "lon_range": [130.0, 359.75],
            "lat_range": [80.0, 0.25],
            "hours_utc": args.hours,
            "normalization_parameters": norm_params,
        }, mf, indent=2)

    xml_dir = Path(args.xml_dir)
    for ym in args.months:
        build_month(ym, xml_dir, out_root, norm_params, hours=args.hours, workers=args.workers, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
