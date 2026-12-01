"""
Fit all-season isotonic probability calibrators and optimal CSI thresholds for a trained model.

Combines one or more evaluation statistics NetCDF files (e.g. summer + winter validation months),
fits sample-weighted IsotonicRegression calibrators for each front class and neighborhood radius
(50-250 km), evaluates odd/even-day out-of-sample reliability, and stores the calibrators and
peak-CSI thresholds in both `model_<N>_properties.pkl` and `calibration_summary.json`.
"""

import argparse
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
import xarray as xr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from evaluation.evaluate_gfs_model import resolve_front_keys
from utils import settings


def _compute_low_prob_bins(model_root: Path, model_number: int, domain: str,
                           front_keys: list[str], fronts_nc_dir: str,
                           boundaries: np.ndarray, eval_tags: list[str] | None = None):
    """Compute exact TP/FP counts in fine sub-0.02 probability bins so background pixels calibrate cleanly near 0."""
    import tensorflow as tf
    from utils import data_utils

    prob_dir = model_root / "probabilities"
    if eval_tags:
        prob_files = [str(prob_dir / f"model_{model_number}_pred_full_{tag}.nc") for tag in eval_tags]
        prob_files = [f for f in prob_files if os.path.isfile(f)]
    else:
        prob_files = sorted(glob.glob(str(prob_dir / f"model_{model_number}_pred_full_*.nc")))
    if not prob_files:
        return None

    low_edges = np.array([0.0, 0.001, 0.005, 0.01, 0.02], dtype=np.float64)
    n_low = len(low_edges) - 1
    tp_low = np.zeros((len(front_keys), len(boundaries), n_low), dtype=np.float64)
    fp_low = np.zeros((len(front_keys), len(boundaries), n_low), dtype=np.float64)

    for pfile in prob_files:
        pds = xr.open_dataset(pfile, engine="netcdf4")
        lons = pds["longitude"].values
        lats = pds["latitude"].values
        times = pd.to_datetime(pds["time"].values)

        if domain == "conus":
            lon_mask = (lons >= 228.0) & (lons <= 299.75)
            lat_mask = (lats >= 25.0) & (lats <= 56.75)
            pds = pds.isel(latitude=lat_mask, longitude=lon_mask)
            lons = pds["longitude"].values
            lats = pds["latitude"].values

        truth_list = []
        valid_t_idx = []
        for ti, ts in enumerate(times):
            ym = f"{ts.year}{ts.month:02d}"
            dt_str = f"{ts.year}{ts.month:02d}{ts.day:02d}{ts.hour:02d}"
            c1 = os.path.join(fronts_nc_dir, ym, f"FrontObjects_{dt_str}_full.nc")
            c2 = os.path.join(fronts_nc_dir, ym, f"FrontObjects_{dt_str}_f000_full.nc")
            ffile = c1 if os.path.isfile(c1) else c2
            if not os.path.isfile(ffile):
                continue
            fds = xr.open_dataset(ffile, engine="netcdf4")
            if "time" in fds.dims:
                fds = fds.isel(time=0)
            if "forecast_hour" in fds.dims:
                fds = fds.isel(forecast_hour=0)
            flons = np.where(fds["longitude"].values < 0, fds["longitude"].values + 360.0, fds["longitude"].values)
            fds = fds.assign_coords(longitude=flons).sortby("longitude")
            _, uniq = np.unique(fds["longitude"].values, return_index=True)
            fds = fds.isel(longitude=uniq).sel(
                longitude=slice(float(lons.min()), float(lons.max())),
                latitude=slice(float(lats.max()), float(lats.min())),
            )
            fds = data_utils.reformat_fronts(fds, ["MERGED-F"])
            truth_list.append(fds["identifier"].transpose("latitude", "longitude").values.astype(np.int32))
            valid_t_idx.append(ti)
            fds.close()

        if not truth_list:
            pds.close()
            continue

        truth_arr = np.stack(truth_list, axis=0)
        for f_idx, fkey in enumerate(front_keys):
            p_arr = pds[fkey].values[valid_t_idx]  # (T, H, W)
            gt_4d = tf.convert_to_tensor((truth_arr == (f_idx + 1)).astype(np.float32)[..., np.newaxis])
            for b_idx, dist_km in enumerate(boundaries):
                px_r = max(1, int(round(dist_km / 25.0)))
                ksize = 2 * px_r + 1
                gt_dil = tf.nn.max_pool2d(gt_4d, ksize=ksize, strides=1, padding="SAME")[..., 0].numpy() > 0.5
                for li in range(n_low):
                    in_bin = (p_arr >= low_edges[li]) & (p_arr < low_edges[li + 1])
                    tp_low[f_idx, b_idx, li] += float(np.sum(in_bin & gt_dil))
                    fp_low[f_idx, b_idx, li] += float(np.sum(in_bin & (~gt_dil)))
        pds.close()

    low_centers = 0.5 * (low_edges[:-1] + low_edges[1:])
    return low_centers, tp_low, fp_low


def _fit_curve_from_counts(tp_sum: np.ndarray, fp_sum: np.ndarray, thresholds: np.ndarray,
                           low_centers: np.ndarray | None = None,
                           low_tp: np.ndarray | None = None,
                           low_fp: np.ndarray | None = None):
    """Fit a sample-weighted isotonic calibrator from cumulative TP/FP counts across thresholds."""
    # Bin counts between adjacent thresholds: [thr[i], thr[i+1])
    tp_bin = np.maximum(-np.diff(tp_sum), 0.0)
    fp_bin = np.maximum(-np.diff(fp_sum), 0.0)
    # Include the top tail bin [thr[-1], 1.0]
    tp_tail = np.maximum(tp_sum[-1:], 0.0)
    fp_tail = np.maximum(fp_sum[-1:], 0.0)

    tp_bins = np.concatenate([tp_bin, tp_tail])
    fp_bins = np.concatenate([fp_bin, fp_tail])
    bin_centers = np.concatenate([
        0.5 * (thresholds[:-1] + thresholds[1:]),
        np.array([0.5 * (thresholds[-1] + 1.0)]),
    ])

    if low_centers is not None and low_tp is not None and low_fp is not None:
        tp_bins = np.concatenate([low_tp, tp_bins])
        fp_bins = np.concatenate([low_fp, fp_bins])
        bin_centers = np.concatenate([low_centers, bin_centers])

    n_bins = tp_bins + fp_bins
    valid = n_bins > 0
    x = bin_centers[valid]
    y = tp_bins[valid] / n_bins[valid]
    w = n_bins[valid]

    if low_centers is None:
        # Fallback background anchor when low-prob NetCDFs are unavailable
        x_fit = np.concatenate([[0.0, 0.01], x])
        y_fit = np.concatenate([[0.0, 0.01], y])
        w_fit = np.concatenate([[max(1.0, float(np.median(w)) * 0.5), max(1.0, float(np.median(w)) * 0.5)], w])
    else:
        x_fit = np.concatenate([[0.0], x])
        y_fit = np.concatenate([[0.0], y])
        w_fit = np.concatenate([[max(1.0, float(w[0]) * 0.1)], w])

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(x_fit, y_fit, sample_weight=w_fit)
    return iso, x, y, w


def _compute_ece(probs: np.ndarray, obs_freq: np.ndarray, weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    if total <= 0:
        return float("nan")
    return float(np.sum(weights * np.abs(probs - obs_freq)) / total)


def fit_domain_calibrators(model_root: Path, model_number: int, domain: str,
                           front_keys: list[str], eval_tags: list[str] | None = None,
                           fronts_nc_dir: str = "fronts_nc"):
    stats_dir = model_root / "statistics"
    if eval_tags:
        stats_files = [
            str(stats_dir / f"model_{model_number}_statistics_{domain}_{tag}.nc")
            for tag in eval_tags
        ]
        stats_files = [f for f in stats_files if os.path.isfile(f)]
    else:
        stats_files = sorted(glob.glob(str(stats_dir / f"model_{model_number}_statistics_{domain}_*.nc")))

    if not stats_files:
        raise FileNotFoundError(f"No statistics NetCDF files found for model_{model_number} domain='{domain}' in {stats_dir}")

    print(f"\n[{domain.upper()}] Combining {len(stats_files)} statistics file(s):", flush=True)
    for sf in stats_files:
        print(f"  - {os.path.basename(sf)}", flush=True)

    datasets = [xr.open_dataset(sf, engine="netcdf4") for sf in stats_files]
    combined = xr.concat(datasets, dim="time").sortby("time")
    for ds in datasets:
        ds.close()

    boundaries = combined["boundary"].values.astype(int)
    thresholds = combined["threshold"].values.astype(np.float64)
    n_times = int(combined.sizes["time"])
    print(f"  Total validation days: {n_times}", flush=True)

    low_res = _compute_low_prob_bins(
        model_root, model_number, domain, front_keys, fronts_nc_dir, boundaries, eval_tags=eval_tags
    )
    if low_res is not None:
        low_centers, tp_low_all, fp_low_all = low_res
        print("  Computed exact sub-0.02 low-probability background bins from validation predictions.", flush=True)
    else:
        low_centers = tp_low_all = fp_low_all = None

    domain_calibrators = {}
    domain_thresholds = {}
    domain_summary = {}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    boundary_colors = ["red", "purple", "brown", "darkorange", "darkgreen"]

    for f_idx, fkey in enumerate(front_keys):
        tp_t = combined[f"tp_temporal_{fkey}"].values.astype(np.float64)  # (T, B, K)
        fp_t = combined[f"fp_temporal_{fkey}"].values.astype(np.float64)
        fn_t = combined[f"fn_temporal_{fkey}"].values.astype(np.float64)

        domain_calibrators[fkey] = {}
        domain_thresholds[fkey] = {}
        domain_summary[fkey] = {}

        ax = axes_flat[f_idx] if f_idx < len(axes_flat) else None
        if ax is not None:
            ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.7, label="Perfect reliability")

        for b_idx, dist_km in enumerate(boundaries):
            tp_sum = tp_t[:, b_idx, :].sum(axis=0)
            fp_sum = fp_t[:, b_idx, :].sum(axis=0)
            fn_sum = fn_t[:, b_idx, :].sum(axis=0)

            denom = tp_sum + fp_sum + fn_sum
            csi = np.divide(tp_sum, denom, out=np.zeros_like(tp_sum), where=denom > 0)
            pod = np.divide(tp_sum, tp_sum + fn_sum, out=np.zeros_like(tp_sum), where=(tp_sum + fn_sum) > 0)
            sr = np.divide(tp_sum, tp_sum + fp_sum, out=np.zeros_like(tp_sum), where=(tp_sum + fp_sum) > 0)

            best_i = int(np.nanargmax(csi))
            best_raw_thr = float(thresholds[best_i])
            best_csi = float(csi[best_i])
            best_pod = float(pod[best_i])
            best_far = float(1.0 - sr[best_i]) if sr[best_i] > 0 else 1.0
            best_fb = float(pod[best_i] / sr[best_i]) if sr[best_i] > 0 else 0.0

            # Full-validation sample-weighted isotonic calibrator
            lc = low_centers
            ltp = tp_low_all[f_idx, b_idx] if tp_low_all is not None else None
            lfp = fp_low_all[f_idx, b_idx] if fp_low_all is not None else None
            iso, x_obs, y_obs, w_obs = _fit_curve_from_counts(tp_sum, fp_sum, thresholds, lc, ltp, lfp)
            best_cal_thr = float(iso.predict([best_raw_thr])[0])

            # Odd/even day out-of-sample reliability check
            odd_idx = np.arange(n_times) % 2 == 1
            even_idx = ~odd_idx
            iso_oos, _, _, _ = _fit_curve_from_counts(
                tp_t[odd_idx, b_idx, :].sum(axis=0),
                fp_t[odd_idx, b_idx, :].sum(axis=0),
                thresholds,
            )
            _, x_ev, y_ev, w_ev = _fit_curve_from_counts(
                tp_t[even_idx, b_idx, :].sum(axis=0),
                fp_t[even_idx, b_idx, :].sum(axis=0),
                thresholds,
            )
            raw_ece_oos = _compute_ece(x_ev, y_ev, w_ev)
            cal_ece_oos = _compute_ece(iso_oos.predict(x_ev), y_ev, w_ev)

            domain_calibrators[fkey][f"{dist_km} km"] = iso
            domain_thresholds[fkey][str(dist_km)] = best_raw_thr
            domain_summary[fkey][f"{dist_km} km"] = {
                "max_csi": round(best_csi, 4),
                "pod": round(best_pod, 4),
                "far": round(best_far, 4),
                "fb": round(best_fb, 4),
                "best_raw_threshold": round(best_raw_thr, 4),
                "best_calibrated_threshold": round(best_cal_thr, 4),
                "oos_ece_raw": round(raw_ece_oos, 4),
                "oos_ece_calibrated": round(cal_ece_oos, 4),
                "cal_prob_at_0p50": round(float(iso.predict([0.50])[0]), 4),
                "cal_prob_at_0p90": round(float(iso.predict([0.90])[0]), 4),
            }

            if ax is not None:
                col = boundary_colors[b_idx % len(boundary_colors)]
                ax.plot(x_obs, y_obs, color=col, lw=1.1, alpha=0.45, linestyle=":")
                grid_x = np.linspace(0.0, 1.0, 200)
                ax.plot(grid_x, iso.predict(grid_x), color=col, lw=2.0,
                        label=f"{dist_km} km (CSI={best_csi:.2f}, OOS ECE {raw_ece_oos:.3f}->{cal_ece_oos:.3f})")

        if ax is not None:
            ax.set_title(settings.FRONT_NAMES.get(fkey, fkey), fontweight="bold")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left", fontsize=7.5)

    for ax in axes[1, :]:
        ax.set_xlabel("Raw Forecast Probability")
    for ax in axes[:, 0]:
        ax.set_ylabel("Calibrated Probability / Observed Relative Frequency")

    fig.suptitle(
        f"Model {model_number} All-Season Isotonic Calibration — {domain.upper()} ({n_times} validation days)\n"
        f"(dotted = raw observed frequency, solid = fitted sample-weighted isotonic mapping)",
        fontsize=13, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = model_root / f"model_{model_number}_isotonic_calibration_{domain}.png"
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved calibration diagnostic plot: {out_png}", flush=True)

    combined.close()
    return domain_calibrators, domain_thresholds, domain_summary


def main():
    parser = argparse.ArgumentParser(description="Fit all-season isotonic calibrators for a trained fronts model.")
    parser.add_argument("--model_dir", type=str, default="trained_model")
    parser.add_argument("--model_number", type=int, default=7)
    parser.add_argument("--domains", type=str, nargs="+", default=["full", "conus"])
    parser.add_argument("--eval_tags", type=str, nargs="+", default=None,
                        help="Optional specific eval tags (e.g. 202207 202212). Defaults to all available stats files.")
    parser.add_argument("--fronts_nc_dir", type=str, default="fronts_nc",
                        help="Directory of NOAA front NetCDFs for exact sub-0.02 background calibration bins.")
    args = parser.parse_args()

    model_root = Path(args.model_dir) / f"model_{args.model_number}"
    props_path = model_root / f"model_{args.model_number}_properties.pkl"
    props = pd.read_pickle(props_path)

    front_types = props.get("dataset_properties", {}).get("front_types", props.get("front_types"))
    front_keys = resolve_front_keys(front_types)

    props.setdefault("calibration_models", {})
    props.setdefault("front_obj_thresholds", {})

    summary_all = {
        "model_number": args.model_number,
        "front_keys": front_keys,
        "domains": {},
    }

    for domain in args.domains:
        cals, thrs, summ = fit_domain_calibrators(
            model_root, args.model_number, domain, front_keys,
            eval_tags=args.eval_tags, fronts_nc_dir=args.fronts_nc_dir,
        )
        props["calibration_models"][domain] = cals
        props["front_obj_thresholds"][domain] = thrs
        summary_all["domains"][domain] = summ

        print(f"\n  Summary ({domain.upper()}, 150 km & 250 km):")
        for fkey in front_keys:
            s150 = summ[fkey]["150 km"]
            s250 = summ[fkey]["250 km"]
            print(
                f"    {fkey:10s} | 150km: CSI={s150['max_csi']:.3f} raw_thr={s150['best_raw_threshold']:.2f} "
                f"cal_thr={s150['best_calibrated_threshold']:.2f} OOS_ECE={s150['oos_ece_raw']:.3f}->{s150['oos_ece_calibrated']:.3f} "
                f"| 250km: CSI={s250['max_csi']:.3f} raw_thr={s250['best_raw_threshold']:.2f} "
                f"cal_thr={s250['best_calibrated_threshold']:.2f} OOS_ECE={s250['oos_ece_raw']:.3f}->{s250['oos_ece_calibrated']:.3f}"
            )

    with open(props_path, "wb") as f:
        pickle.dump(props, f)
    print(f"\nUpdated properties with calibrators & thresholds: {props_path}", flush=True)

    summary_json = model_root / "calibration_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_all, f, indent=2)
    print(f"Saved human-readable summary: {summary_json}", flush=True)


if __name__ == "__main__":
    main()
