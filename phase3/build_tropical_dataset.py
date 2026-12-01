"""
Phase 3 Global Tropical Dataset Builder (`model_9_trop`).

Builds a compact, multi-season, 0.5-deg continuous global tropical archive (36N to 35.5S,
0E to 359.5E, 144 x 720 x 16 float16 predictors + uint8 4-class labels) on D: drive
(`phase3_tropical_data/`), using `/dev/shm` RAM buffers so zero temporary bytes touch C:.

Seasons:
  - Train (2021, 00Z & 12Z): 202101 (Austral Summer), 202104 (Equinox),
    202107 & 202108 (Boreal Summer / Peak Monsoon & Easterly Waves),
    202110 (Equinox/Retreat), 202112 (Austral Summer Onset) -> ~368 snapshots
  - Val   (2022, 00Z daily): 202201 (Austral Summer) + 202207 (Boreal Summer) -> 62 snapshots

Total disk footprint: ~1.45 GB on D: drive.
Zero existing Phase 0/1/2 models, datasets, or forecasts are modified.
"""

import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import xarray as xr

warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from phase3.tropical_physics import (
    LATS_TROP,
    LONS_TROP,
    TROP_CHANNELS,
    TROP_CLASS_NAMES,
    TROP_NORM_BOUNDS,
    TROPICAL_GFS_RECORDS,
    derive_tropical_features,
    generate_tropical_labels,
    normalize_tropical_stack,
)


def make_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=24, pool_maxsize=24)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FrontFinder-Phase3TropicalBuilder/1.0"})
    return session


def aws_gfs_f000_url(dt: datetime.datetime) -> str:
    ymd = dt.strftime("%Y%m%d")
    hh = dt.strftime("%H")
    # GFS v16 moved to /atmos/ subdirectory on 2021-03-22 12Z
    if dt < datetime.datetime(2021, 3, 22, 12):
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
        if key in TROPICAL_GFS_RECORDS and key not in matched:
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


def fetch_tropical_raw(dt: datetime.datetime, session: requests.Session) -> dict | None:
    """Download 10-record tropical GFS subset into /dev/shm and extract (144, 720) 0.5-deg arrays."""
    base_url = aws_gfs_f000_url(dt)
    tmp_path = Path(f"/dev/shm/p3_trop_{dt.strftime('%Y%m%d%H')}_{os.getpid()}_{time.time_ns() % 100000}.grib2")
    try:
        r_idx = session.get(base_url + ".idx", timeout=20)
        if r_idx.status_code != 200:
            # Fallback check opposite path format around March 2021 transition
            alt_url = (
                base_url.replace("/atmos/", "/")
                if "/atmos/" in base_url
                else base_url.replace("/gfs.t", "/atmos/gfs.t")
            )
            r_idx = session.get(alt_url + ".idx", timeout=20)
            if r_idx.status_code != 200:
                return None
            base_url = alt_url

        ranges, matched = _parse_idx_ranges(r_idx.text)
        if len(matched) < len(TROPICAL_GFS_RECORDS):
            return None

        with open(tmp_path, "wb") as f:
            for s, e in ranges:
                hdr = {"Range": f"bytes={s}-{e}" if e is not None else f"bytes={s}-"}
                resp = session.get(base_url, headers=hdr, timeout=40)
                if resp.status_code not in (200, 206):
                    return None
                f.write(resp.content)

        # 0.5-deg tropical slice: 36.0N (idx 216) down to -35.5S (idx 502) step 2 -> 144 rows
        lat_slice = slice(216, 504, 2)
        lon_slice = slice(0, 1440, 2)

        ds_iso = xr.open_dataset(
            tmp_path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "level": 850}},
        )
        ds_w = xr.open_dataset(
            tmp_path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "shortName": "w"}},
        )
        ds_sig = xr.open_dataset(
            tmp_path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "filter_by_keys": {"typeOfLevel": "sigma"}},
        )
        ds_msl = xr.open_dataset(
            tmp_path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "filter_by_keys": {"typeOfLevel": "meanSea", "shortName": "prmsl"}},
        )
        ds_pw = xr.open_dataset(
            tmp_path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "filter_by_keys": {"typeOfLevel": "atmosphereSingleLayer", "shortName": "pwat"}},
        )

        w_lvls = ds_w.isobaricInhPa.values
        idx700 = int(np.where(np.isclose(w_lvls, 700))[0][0])
        idx500 = int(np.where(np.isclose(w_lvls, 500))[0][0])

        raw = {
            "u_sfc": np.asarray(ds_sig["u"].values[lat_slice, lon_slice], dtype=np.float32),
            "v_sfc": np.asarray(ds_sig["v"].values[lat_slice, lon_slice], dtype=np.float32),
            "u_850": np.asarray(ds_iso["u"].values[lat_slice, lon_slice], dtype=np.float32),
            "v_850": np.asarray(ds_iso["v"].values[lat_slice, lon_slice], dtype=np.float32),
            "T_850": np.asarray(ds_iso["t"].values[lat_slice, lon_slice], dtype=np.float32),
            "RH_850": np.asarray(ds_iso["r"].values[lat_slice, lon_slice], dtype=np.float32),
            "prmsl_pa": np.asarray(ds_msl["prmsl"].values[lat_slice, lon_slice], dtype=np.float32),
            "pwat": np.asarray(ds_pw["pwat"].values[lat_slice, lon_slice], dtype=np.float32),
            "vvel_700": np.asarray(ds_w["w"].values[idx700, lat_slice, lon_slice], dtype=np.float32),
            "vvel_500": np.asarray(ds_w["w"].values[idx500, lat_slice, lon_slice], dtype=np.float32),
        }
        for ds in (ds_iso, ds_w, ds_sig, ds_msl, ds_pw):
            ds.close()
        return raw
    except Exception:
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


def list_month_timestamps(months: list[str], hours: list[int]) -> list[datetime.datetime]:
    out = []
    for ym in months:
        year = int(ym[:4])
        month = int(ym[4:6])
        ndays = calendar.monthrange(year, month)[1]
        for day in range(1, ndays + 1):
            for hh in hours:
                out.append(datetime.datetime(year, month, day, hh))
    return out


def process_one(
    dt: datetime.datetime,
    split_dir: Path,
    xml_dir: Path,
    session: requests.Session,
    overwrite: bool = False,
) -> dict:
    stamp = dt.strftime("%Y%m%d%H")
    x_path = split_dir / f"X_{stamp}.npy"
    y_path = split_dir / f"Y_{stamp}.npy"

    if (not overwrite) and x_path.exists() and y_path.exists():
        y_cached = np.load(y_path)
        counts = [int(np.sum(y_cached == c)) for c in range(4)]
        return {"stamp": stamp, "status": "cached", "counts": counts}

    raw = fetch_tropical_raw(dt, session)
    if raw is None:
        return {"stamp": stamp, "status": "failed"}

    feats = derive_tropical_features(raw)
    X = normalize_tropical_stack(feats).astype(np.float16)

    xml_path = xml_dir / f"pres_pmsl_{stamp}f000.xml"
    has_xml = xml_path.exists()
    Y, _ = generate_tropical_labels(feats, xml_path if has_xml else None)

    # Atomic save to avoid partial files on Windows/DrvFS
    x_tmp = split_dir / f".X_{stamp}.tmp.npy"
    y_tmp = split_dir / f".Y_{stamp}.tmp.npy"
    np.save(x_tmp, X)
    np.save(y_tmp, Y)
    os.replace(x_tmp, x_path)
    os.replace(y_tmp, y_path)

    counts = [int(np.sum(Y == c)) for c in range(4)]
    return {"stamp": stamp, "status": "ok", "has_xml": has_xml, "counts": counts}


def build_split(
    split_name: str,
    timestamps: list[datetime.datetime],
    out_dir: Path,
    xml_dir: Path,
    workers: int,
    overwrite: bool,
) -> dict:
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    session = make_http_session()

    t0 = time.time()
    ok_stamps = []
    failed_stamps = []
    class_totals = np.zeros(4, dtype=np.int64)
    xml_count = 0

    print(f"\n=== Building Phase 3 Tropical `{split_name}` split ({len(timestamps)} timestamps, {workers} workers) ===")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(process_one, dt, split_dir, xml_dir, session, overwrite): dt
            for dt in timestamps
        }
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res["status"] in ("ok", "cached"):
                ok_stamps.append(res["stamp"])
                class_totals += np.array(res["counts"], dtype=np.int64)
                if res.get("has_xml"):
                    xml_count += 1
            else:
                failed_stamps.append(res["stamp"])

            if done % 25 == 0 or done == len(timestamps):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                eta = (len(timestamps) - done) / max(rate, 1e-6)
                print(
                    f"  [{split_name}] {done}/{len(timestamps)} "
                    f"(ok={len(ok_stamps)}, fail={len(failed_stamps)}) "
                    f"elapsed={elapsed:.1f}s rate={rate:.2f}/s ETA={eta:.0f}s",
                    flush=True,
                )

    ok_stamps.sort()
    failed_stamps.sort()
    total_px = int(class_totals.sum())
    pcts = {
        TROP_CLASS_NAMES[c]: round(100.0 * float(class_totals[c]) / max(total_px, 1), 4)
        for c in range(4)
    }
    print(f"  [{split_name}] Complete: {len(ok_stamps)} ok, {len(failed_stamps)} failed, class % = {pcts}")
    return {
        "n_ok": len(ok_stamps),
        "n_failed": len(failed_stamps),
        "failed_stamps": failed_stamps,
        "stamps": ok_stamps,
        "class_pixel_counts": {TROP_CLASS_NAMES[c]: int(class_totals[c]) for c in range(4)},
        "class_pixel_pct": pcts,
        "xml_used_count": xml_count,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Build Phase 3 Global Tropical Dataset (0.5 deg, 144x720x16)")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/mnt/d/Shared_Documents/Dave/fronts/phase3_tropical_data",
    )
    parser.add_argument(
        "--xml_dir",
        type=str,
        default="/mnt/d/Shared_Documents/Dave/fronts/front_labels",
    )
    parser.add_argument(
        "--train_months",
        nargs="+",
        default=["202101", "202104", "202107", "202108", "202110", "202112"],
    )
    parser.add_argument("--train_hours", nargs="+", type=int, default=[0, 12])
    parser.add_argument("--val_months", nargs="+", default=["202201", "202207"])
    parser.add_argument("--val_hours", nargs="+", type=int, default=[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_dir = Path(args.xml_dir)

    train_ts = list_month_timestamps(args.train_months, args.train_hours)
    val_ts = list_month_timestamps(args.val_months, args.val_hours)

    train_info = build_split("train", train_ts, out_dir, xml_dir, args.workers, args.overwrite)
    val_info = build_split("val", val_ts, out_dir, xml_dir, args.workers, args.overwrite)

    meta = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "grid_shape": [len(LATS_TROP), len(LONS_TROP)],
        "resolution_deg": 0.5,
        "lat_range": [float(LATS_TROP[0]), float(LATS_TROP[-1])],
        "lon_range": [float(LONS_TROP[0]), float(LONS_TROP[-1])],
        "channels": TROP_CHANNELS,
        "num_channels": len(TROP_CHANNELS),
        "class_names": TROP_CLASS_NAMES,
        "num_classes": len(TROP_CLASS_NAMES),
        "norm_bounds": TROP_NORM_BOUNDS,
        "train": train_info,
        "val": val_info,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved metadata to {meta_path}")


if __name__ == "__main__":
    main()
