"""
Phase 2 End-to-End Evaluation, All-Season Calibration & 7-Boundary Visualization (`model_8`).

Evaluates `model_8` (18 predictors, 8 classes: BG + CF, WF, SF, OF, TROF, TT, DL) on
independent 2022 validation months (`202205`, `202207`, `202212`) over both Full Domain and
strict CONUS, fits all-season isotonic calibrators + optimal CSI thresholds for all 7 boundary
classes, saves summary CSVs/JSON, and renders 7-boundary synoptic verification maps.
"""

import argparse
import glob
import json
import os
from pathlib import Path
import pickle
import sys
import time

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
import tensorflow as tf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from evaluation.evaluate_gfs_model import predict_full_grid


CLASS_CODES = ["CF", "WF", "SF", "OF", "TROF", "TT", "DL"]
CLASS_LABELS = {
    "CF": "Cold Front",
    "WF": "Warm Front",
    "SF": "Stationary Front",
    "OF": "Occluded Front",
    "TROF": "Surface Trough",
    "TT": "Tropical Trough",
    "DL": "Dryline",
}
CLASS_COLORS = {
    "CF": "#0050C8",
    "WF": "#D62728",
    "SF": "#1F9D2B",
    "OF": "#7B2CBF",
    "TROF": "#D48806",
    "TT": "#008B8B",
    "DL": "#8B4513",
}
CLASS_CMAPS = {
    "CF": "Blues",
    "WF": "Reds",
    "SF": "Greens",
    "OF": "Purples",
    "TROF": "YlOrBr",
    "TT": "GnBu",
    "DL": "copper_r",
}

LONS_FULL = np.arange(130.0, 360.0, 0.25, dtype=np.float64)
LATS_FULL = np.arange(80.0, 0.0, -0.25, dtype=np.float64)


def plot_7class_verification_map(probs: np.ndarray, truth: np.ndarray,
                                 lons: np.ndarray, lats: np.ndarray,
                                 date_label: str, model_number: int,
                                 out_path: Path, extent: list[float], title_suffix: str):
    """Plot predicted probabilities (>=0.20) for all 7 boundary classes overlaid with NOAA ground truth."""
    is_full = (extent[1] - extent[0]) > 120.0
    proj = ccrs.Miller(central_longitude=250.0) if is_full else ccrs.LambertConformal(
        central_longitude=264.0, central_latitude=39.0, standard_parallels=(30.0, 50.0)
    )
    fig, ax = plt.subplots(figsize=(15, 7.5) if is_full else (13, 8.0), subplot_kw={"projection": proj})
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f4f3ee", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e7f0f7", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="0.35", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.5", zorder=2)
    ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="0.65", zorder=2)

    levels = np.arange(0.20, 1.01, 0.15)
    handles = []
    # Plot troughs first so sharp fronts/drylines stay prominent
    draw_order = [4, 2, 5, 3, 1, 0, 6]
    for k_idx in draw_order:
        code = CLASS_CODES[k_idx]
        p = probs[:, :, k_idx]
        p_masked = np.where(p >= 0.20, p, np.nan)
        if np.any(~np.isnan(p_masked)):
            ax.contourf(
                lons, lats, p_masked, levels=levels, cmap=CLASS_CMAPS[code],
                alpha=0.45 if code == "TROF" else 0.55, transform=ccrs.PlateCarree(), zorder=2.5,
            )
        gt = (truth == (k_idx + 1))
        if np.any(gt):
            yy, xx = np.where(gt)
            ax.scatter(
                lons[xx], lats[yy], s=1.6 if is_full else 3.2,
                c=CLASS_COLORS[code], marker="s", linewidths=0, alpha=0.92,
                transform=ccrs.PlateCarree(), zorder=4,
            )

    for k_idx, code in enumerate(CLASS_CODES):
        pmax = float(probs[:, :, k_idx].max())
        gt_n = int(np.sum(truth == (k_idx + 1)))
        handles.append(
            plt.Line2D([0], [0], color=CLASS_COLORS[code], lw=2.8,
                       label=f"{CLASS_LABELS[code]} (max p={pmax:.2f}, gt={gt_n}px)")
        )

    gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False,
                      linewidth=0.3, color="gray", alpha=0.45, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    ax.legend(handles=handles, loc="lower left", framealpha=0.92, fontsize=8.0, ncol=2 if is_full else 1)
    ax.set_title(
        f"Model {model_number} (Phase 2 · 7-Boundary 3D U-Net 3+) vs. NOAA Ground Truth (solid)\n"
        f"{date_label} UTC — {title_suffix}",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_neighborhood_metrics(probs_all: np.ndarray, truth_all: np.ndarray,
                                 domain: str, eval_tag: str) -> tuple[pd.DataFrame, dict]:
    """Compute exact 50-250 km neighborhood CSI/POD/FAR/FB and OOS isotonic calibration for all 7 classes."""
    n_times = probs_all.shape[0]
    boundaries = np.array([50, 100, 150, 200, 250])
    thresholds = np.linspace(0.02, 0.98, 49)

    rows = []
    cal_models = {}
    opt_thresholds = {}
    cal_summary = {}

    for k_idx, code in enumerate(CLASS_CODES):
        p_np = probs_all[:, :, :, k_idx]  # (T, H, W)
        gt_base = (truth_all == (k_idx + 1)).astype(np.float32)
        gt_pix_total = int(gt_base.sum())
        if gt_pix_total == 0:
            for dist_km in (50, 150, 250):
                rows.append({
                    "domain": domain, "eval_tag": eval_tag, "front": code,
                    "neighborhood_km": dist_km, "gt_pixels": 0,
                    "max_csi": np.nan, "pod": np.nan, "far": np.nan, "fb": np.nan, "best_thr": np.nan,
                    "oos_ece_raw": np.nan, "oos_ece_cal": np.nan,
                })
            continue

        p_t = tf.convert_to_tensor(p_np, dtype=tf.float32)
        gt_t = tf.convert_to_tensor(gt_base, dtype=tf.float32)
        gt_4d = gt_t[..., tf.newaxis]

        # Precompute FN on unexpanded ground truth (per paper)
        fn_t = np.zeros((n_times, len(thresholds)), dtype=np.int64)
        for ti, thr in enumerate(thresholds):
            fn = tf.cast((p_t < thr) & (gt_t == 1.0), tf.int32)
            fn_t[:, ti] = tf.reduce_sum(fn, axis=(1, 2)).numpy()

        cal_models[code] = {}
        opt_thresholds[code] = {}
        cal_summary[code] = {}

        for b_idx, dist_km in enumerate(boundaries):
            ksize = 2 * (2 * (b_idx + 1)) + 1  # 5, 9, 13, 17, 21 px (~50..250 km)
            gt_dil = tf.nn.max_pool2d(gt_4d, ksize=ksize, strides=1, padding="SAME")[..., 0]
            gt_dil_np = gt_dil.numpy()

            tp_t = np.zeros((n_times, len(thresholds)), dtype=np.int64)
            fp_t = np.zeros((n_times, len(thresholds)), dtype=np.int64)
            for ti, thr in enumerate(thresholds):
                pos = p_t >= thr
                tp_t[:, ti] = tf.reduce_sum(tf.cast(pos & (gt_dil == 1.0), tf.int32), axis=(1, 2)).numpy()
                fp_t[:, ti] = tf.reduce_sum(tf.cast(pos & (gt_dil == 0.0), tf.int32), axis=(1, 2)).numpy()

            tp_sum = tp_t.sum(axis=0).astype(np.float64)
            fp_sum = fp_t.sum(axis=0).astype(np.float64)
            fn_sum = fn_t.sum(axis=0).astype(np.float64)

            denom = tp_sum + fp_sum + fn_sum
            csi = np.divide(tp_sum, denom, out=np.zeros_like(tp_sum), where=denom > 0)
            pod = np.divide(tp_sum, tp_sum + fn_sum, out=np.zeros_like(tp_sum), where=(tp_sum + fn_sum) > 0)
            sr = np.divide(tp_sum, tp_sum + fp_sum, out=np.zeros_like(tp_sum), where=(tp_sum + fp_sum) > 0)

            best_i = int(np.nanargmax(csi))
            best_thr = float(thresholds[best_i])
            best_csi = float(csi[best_i])
            best_pod = float(pod[best_i])
            best_far = float(1.0 - sr[best_i]) if sr[best_i] > 0 else 1.0
            best_fb = float(pod[best_i] / sr[best_i]) if sr[best_i] > 0 else 0.0

            # Exact binned isotonic regression including fine sub-0.02 background bins
            bin_edges = np.concatenate([[0.0, 0.001, 0.005, 0.01], thresholds, [1.0001]])
            bin_centers = 0.5 * (bin_edges[:-1] + np.minimum(bin_edges[1:], 1.0))

            def _bin_stats(mask_t):
                px = p_np[mask_t].ravel()
                gy = (gt_dil_np[mask_t] > 0.5).ravel()
                idx_b = np.clip(np.searchsorted(bin_edges, px, side="right") - 1, 0, len(bin_centers) - 1)
                n_b = np.bincount(idx_b, minlength=len(bin_centers)).astype(np.float64)
                tp_b = np.bincount(idx_b, weights=gy.astype(np.float64), minlength=len(bin_centers))
                return tp_b, n_b

            all_mask = np.ones(n_times, dtype=bool)
            tp_all_b, n_all_b = _bin_stats(all_mask)
            val_b = n_all_b > 0
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(bin_centers[val_b], tp_all_b[val_b] / n_all_b[val_b], sample_weight=n_all_b[val_b])

            # Odd -> Even out-of-sample ECE check (computed on >=0.02 active bins to match Phase 0/1 ECE)
            oos_ece_raw = oos_ece_cal = float("nan")
            if n_times >= 4:
                odd_m = (np.arange(n_times) % 2) == 1
                even_m = ~odd_m
                tp_o, n_o = _bin_stats(odd_m)
                tp_e, n_e = _bin_stats(even_m)
                vo = n_o > 0
                iso_oos = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso_oos.fit(bin_centers[vo], tp_o[vo] / n_o[vo], sample_weight=n_o[vo])
                # Evaluate over >= 0.02 bins (same domain as model_7 ECE)
                act = (bin_centers >= 0.02) & (n_e > 0)
                if np.any(act):
                    obs_e = tp_e[act] / n_e[act]
                    w_e = n_e[act]
                    oos_ece_raw = float(np.sum(w_e * np.abs(bin_centers[act] - obs_e)) / np.sum(w_e))
                    oos_ece_cal = float(np.sum(w_e * np.abs(iso_oos.predict(bin_centers[act]) - obs_e)) / np.sum(w_e))

            cal_models[code][f"{dist_km} km"] = iso
            opt_thresholds[code][str(dist_km)] = best_thr
            cal_summary[code][f"{dist_km} km"] = {
                "max_csi": round(best_csi, 4),
                "pod": round(best_pod, 4),
                "far": round(best_far, 4),
                "fb": round(best_fb, 4),
                "best_raw_threshold": round(best_thr, 4),
                "best_cal_threshold": round(float(iso.predict([best_thr])[0]), 4),
                "oos_ece_raw": round(oos_ece_raw, 4) if not np.isnan(oos_ece_raw) else None,
                "oos_ece_cal": round(oos_ece_cal, 4) if not np.isnan(oos_ece_cal) else None,
            }

            if dist_km in (50, 150, 250):
                rows.append({
                    "domain": domain, "eval_tag": eval_tag, "front": code,
                    "neighborhood_km": int(dist_km), "gt_pixels": gt_pix_total,
                    "max_csi": best_csi, "pod": best_pod, "far": best_far, "fb": best_fb,
                    "best_thr": best_thr, "oos_ece_raw": oos_ece_raw, "oos_ece_cal": oos_ece_cal,
                })

    return pd.DataFrame(rows), {"calibration_models": cal_models, "front_obj_thresholds": opt_thresholds, "summary": cal_summary}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 model_8 across all 7 boundary classes.")
    parser.add_argument("--data_dir", type=str, default="/mnt/d/Shared_Documents/Dave/fronts/phase2_data")
    parser.add_argument("--model_dir", type=str, default="trained_model")
    parser.add_argument("--model_number", type=int, default=8)
    parser.add_argument("--months", type=str, nargs="+", default=["202205", "202207", "202212"])
    parser.add_argument("--hours_filter", type=int, nargs="+", default=[0],
                        help="UTC hours to evaluate (default [0] = 00Z daily, matching model_7 evaluation protocol).")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"Evaluating on GPU: {gpus[0].name}", flush=True)

    data_root = Path(args.data_dir)
    model_root = Path(args.model_dir) / f"model_{args.model_number}"
    h5_path = model_root / f"model_{args.model_number}.h5"
    props_path = model_root / f"model_{args.model_number}_properties.pkl"
    stats_dir = model_root / "statistics"
    maps_dir = model_root / "maps"
    stats_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    props = pd.read_pickle(props_path)
    model = tf.keras.models.load_model(h5_path, compile=False)
    print(f"Loaded model_{args.model_number} ({model.input_shape} -> {model.output_shape})", flush=True)

    conus_lon_mask = (LONS_FULL >= 228.0) & (LONS_FULL <= 299.75)
    conus_lat_mask = (LATS_FULL >= 25.0) & (LATS_FULL <= 56.75)

    all_probs_list = []
    all_truth_list = []
    all_summaries = []

    for ym in args.months:
        x_files = sorted(glob.glob(str(data_root / ym / "X_*.npy")))
        selected = []
        for xf in x_files:
            tag = Path(xf).stem.replace("X_", "")
            if int(tag[8:10]) in args.hours_filter:
                yp = Path(xf).with_name(f"Y_{tag}.npy")
                if yp.is_file():
                    selected.append((tag, Path(xf), yp))

        print(f"\n=== Evaluating {ym} ({len(selected)} snapshots at {args.hours_filter}Z) ===", flush=True)
        t0 = time.time()
        m_probs = []
        m_truth = []
        best_dl_day = (-1, None, None, None)
        best_tt_day = (-1, None, None, None)

        for idx, (tag, xp, yp) in enumerate(selected):
            x_arr = np.load(xp).astype(np.float32)  # (920, 320, 5, 18)
            y_lonlat = np.load(yp)                  # (920, 320)
            y_latlon = y_lonlat.T                   # (320, 920)
            pred_probs = predict_full_grid(model, x_arr, tile_size=128, stride=64)  # (320, 920, 7)

            m_probs.append(pred_probs)
            m_truth.append(y_latlon)

            # Track peak Dryline & Tropical Trough days for visual case studies
            dl_cnt = int(np.sum(y_latlon == 7))
            tt_cnt = int(np.sum(y_latlon == 6))
            if dl_cnt > best_dl_day[0]:
                best_dl_day = (dl_cnt, tag, pred_probs, y_latlon)
            if tt_cnt > best_tt_day[0]:
                best_tt_day = (tt_cnt, tag, pred_probs, y_latlon)

            # Plot Dec 23 (same bomb cyclone benchmark date as model_7!) and Jul 10
            if tag in ("2022122300", "2022071000"):
                dlbl = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]} {tag[8:10]}:00"
                plot_7class_verification_map(
                    pred_probs, y_latlon, LONS_FULL, LATS_FULL, dlbl, args.model_number,
                    maps_dir / f"model_{args.model_number}_{tag}_full.png",
                    extent=[130.0, 359.75, 5.0, 75.0], title_suffix="Full Domain (7 Boundary Classes)"
                )
                plot_7class_verification_map(
                    pred_probs, y_latlon, LONS_FULL, LATS_FULL, dlbl, args.model_number,
                    maps_dir / f"model_{args.model_number}_{tag}_conus.png",
                    extent=[228.0, 299.75, 22.0, 58.0], title_suffix="CONUS Zoom (7 Boundary Classes)"
                )

            if (idx + 1) % 10 == 0 or (idx + 1) == len(selected):
                print(f"  [{ym}] Predicted {idx + 1}/{len(selected)} ({time.time() - t0:.1f}s)", flush=True)

        # Plot peak Dryline case (May) and peak Tropical Trough case (July)
        if ym == "202205" and best_dl_day[1] is not None:
            cnt, tag, pr, tr = best_dl_day
            dlbl = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]} {tag[8:10]}:00"
            plot_7class_verification_map(
                pr, tr, LONS_FULL, LATS_FULL, dlbl, args.model_number,
                maps_dir / f"model_{args.model_number}_{tag}_dryline_conus.png",
                extent=[228.0, 299.75, 22.0, 58.0], title_suffix=f"Peak Dryline Case (gt DL={cnt} px)"
            )
            print(f"  Plotted peak Dryline map: {tag} (gt DL={cnt} px)", flush=True)
        if ym == "202207" and best_tt_day[1] is not None:
            cnt, tag, pr, tr = best_tt_day
            dlbl = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]} {tag[8:10]}:00"
            plot_7class_verification_map(
                pr, tr, LONS_FULL, LATS_FULL, dlbl, args.model_number,
                maps_dir / f"model_{args.model_number}_{tag}_tropical_full.png",
                extent=[130.0, 359.75, 5.0, 75.0], title_suffix=f"Peak Tropical Trough Case (gt TT={cnt} px)"
            )
            print(f"  Plotted peak Tropical Trough map: {tag} (gt TT={cnt} px)", flush=True)

        probs_m = np.stack(m_probs, axis=0)
        truth_m = np.stack(m_truth, axis=0)
        all_probs_list.append(probs_m)
        all_truth_list.append(truth_m)

        df_full, _ = compute_neighborhood_metrics(probs_m, truth_m, domain="full", eval_tag=ym)
        df_full.to_csv(stats_dir / f"model_{args.model_number}_summary_metrics_{ym}.csv", index=False)
        print(f"\n  [{ym} FULL 250 km CSI]:")
        print(df_full[df_full["neighborhood_km"] == 250][["front", "gt_pixels", "max_csi", "pod", "far", "fb", "oos_ece_raw", "oos_ece_cal"]].to_string(index=False), flush=True)

        probs_c = probs_m[:, conus_lat_mask, :, :][:, :, conus_lon_mask, :]
        truth_c = truth_m[:, conus_lat_mask, :][:, :, conus_lon_mask]
        df_conus, _ = compute_neighborhood_metrics(probs_c, truth_c, domain="conus", eval_tag=ym)
        df_conus.to_csv(stats_dir / f"model_{args.model_number}_summary_metrics_{ym}_conus.csv", index=False)
        print(f"\n  [{ym} CONUS 250 km CSI]:")
        print(df_conus[df_conus["neighborhood_km"] == 250][["front", "gt_pixels", "max_csi", "pod", "far", "fb"]].to_string(index=False), flush=True)

        all_summaries.extend([df_full, df_conus])

    # Combined All-Season Calibration & Overall Metrics across all evaluated months
    probs_all = np.concatenate(all_probs_list, axis=0)
    truth_all = np.concatenate(all_truth_list, axis=0)
    print(f"\n=== Fitting Combined All-Season Isotonic Calibrators ({probs_all.shape[0]} validation days) ===", flush=True)
    df_all_full, cal_full = compute_neighborhood_metrics(probs_all, truth_all, domain="full", eval_tag="all_seasons")
    df_all_full.to_csv(stats_dir / f"model_{args.model_number}_summary_metrics_all_seasons.csv", index=False)

    probs_all_c = probs_all[:, conus_lat_mask, :, :][:, :, conus_lon_mask, :]
    truth_all_c = truth_all[:, conus_lat_mask, :][:, :, conus_lon_mask]
    df_all_conus, cal_conus = compute_neighborhood_metrics(probs_all_c, truth_all_c, domain="conus", eval_tag="all_seasons")
    df_all_conus.to_csv(stats_dir / f"model_{args.model_number}_summary_metrics_all_seasons_conus.csv", index=False)

    props["calibration_models"] = {
        "full": cal_full["calibration_models"],
        "conus": cal_conus["calibration_models"],
    }
    props["front_obj_thresholds"] = {
        "full": cal_full["front_obj_thresholds"],
        "conus": cal_conus["front_obj_thresholds"],
    }
    with open(props_path, "wb") as pf:
        pickle.dump(props, pf)

    cal_json = model_root / "calibration_summary.json"
    with open(cal_json, "w", encoding="utf-8") as cf:
        json.dump({"full": cal_full["summary"], "conus": cal_conus["summary"]}, cf, indent=2)

    print("\n=== ALL-SEASON COMBINED SUMMARY (FULL 250 km) ===")
    print(df_all_full[df_all_full["neighborhood_km"] == 250][["front", "gt_pixels", "max_csi", "pod", "far", "fb", "oos_ece_raw", "oos_ece_cal"]].to_string(index=False), flush=True)
    print("\n=== ALL-SEASON COMBINED SUMMARY (CONUS 250 km) ===")
    print(df_all_conus[df_all_conus["neighborhood_km"] == 250][["front", "gt_pixels", "max_csi", "pod", "far", "fb"]].to_string(index=False), flush=True)
    print(f"\nSaved calibrators to {props_path} and {cal_json}", flush=True)


if __name__ == "__main__":
    main()
