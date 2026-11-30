"""
End-to-end evaluation script for GFS 3D U-Net weather front models:
1. Generates full-domain probability predictions from GFS NetCDFs for a given month.
2. Plots synoptic prediction maps with NOAA ground-truth front overlays.
3. Computes 50-250 km neighborhood performance statistics (CSI, POD, FAR, FB, Reliability)
   and generates 4-panel performance diagrams for each front type.
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
import tensorflow as tf
import xarray as xr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from utils import data_utils, plotting_utils, settings


FRONT_KEYS_MAP = {
    "MERGED-F": ["MERGED-CF", "MERGED-WF", "MERGED-SF", "MERGED-OF"],
    "MERGED-F_BIN": ["MERGED-F_BIN"],
    "F_BIN": ["F_BIN"],
    "MERGED-ALL": ["MERGED-CF", "MERGED-WF", "MERGED-SF", "MERGED-OF", "MERGED-T", "INST", "DL"],
}


def resolve_front_keys(front_types: list[str]) -> list[str]:
    if len(front_types) == 1 and front_types[0] in FRONT_KEYS_MAP:
        return FRONT_KEYS_MAP[front_types[0]]
    return list(front_types)


def load_aligned_gfs_and_fronts(gfs_file: str, front_file: str, variables: list[str],
                                pressure_levels: list[str], front_types: list[str],
                                lon_min: float = 130.0, lon_max: float = 359.75,
                                lat_min: float = 0.25, lat_max: float = 80.0):
    """Load and align GFS predictors and NOAA fronts on a common 0-360 longitude grid."""
    gds = xr.open_dataset(gfs_file, engine="netcdf4")[variables]
    gds = gds.sel(pressure_level=pressure_levels,
                  longitude=slice(lon_min, lon_max),
                  latitude=slice(lat_max, lat_min))
    if "forecast_hour" in gds.dims:
        gds = gds.isel(forecast_hour=0)
    if "time" in gds.dims:
        gds = gds.isel(time=0)

    # Normalize variables identically to convert_netcdf_to_tf.py
    norm_da = data_utils.normalize_variables(gds.copy()).to_array()
    # Shape: (longitude, latitude, pressure_level, variable)
    norm_arr = norm_da.transpose("longitude", "latitude", "pressure_level", "variable").values.astype(np.float32)

    # Load and wrap front NetCDF longitudes from [-180, 180] to [0, 360)
    fds = xr.open_dataset(front_file, engine="netcdf4")
    if "time" in fds.dims:
        fds = fds.isel(time=0)
    if "forecast_hour" in fds.dims:
        fds = fds.isel(forecast_hour=0)
    flons = fds["longitude"].values.copy()
    flons = np.where(flons < 0, flons + 360.0, flons)
    fds = fds.assign_coords(longitude=flons).sortby("longitude")
    # Drop duplicate 180/360 if any
    _, unique_idx = np.unique(fds["longitude"].values, return_index=True)
    fds = fds.isel(longitude=unique_idx)
    fds = fds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
    fds = data_utils.reformat_fronts(fds, front_types)
    # Shape: (latitude, longitude)
    front_arr = fds["identifier"].transpose("latitude", "longitude").values.astype(np.int32)

    lons = gds["longitude"].values
    lats = gds["latitude"].values
    gds.close()
    fds.close()
    return norm_arr, front_arr, lons, lats


def predict_full_grid(model, norm_arr: np.ndarray, tile_size: int = 128, stride: int = 64) -> np.ndarray:
    """Run sliding-window inference over (lon, lat, z, vars) with smooth cosine-blended overlap."""
    n_lon, n_lat, n_z, _ = norm_arr.shape
    num_classes = model.output_shape[-1]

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
            tiles.append(norm_arr[x0:x0 + tile_size, y0:y0 + tile_size, :, :])
            coords.append((x0, y0))

    batch = np.stack(tiles, axis=0)
    preds = model.predict(batch, batch_size=4, verbose=0)
    # Max probability over vertical pressure levels -> (N_tiles, tile_lon, tile_lat, num_classes)
    if preds.ndim == 5:
        preds = np.amax(preds, axis=3)

    # Raised-cosine 2D blending window downweights zero-padded tile edges to eliminate seams
    win_1d = np.hanning(tile_size).astype(np.float32)
    win_1d = np.maximum(win_1d, 0.05)
    win_2d = np.outer(win_1d, win_1d)[:, :, np.newaxis]

    prob_sum = np.zeros((n_lon, n_lat, num_classes), dtype=np.float32)
    weight_sum = np.zeros((n_lon, n_lat, 1), dtype=np.float32)
    for idx, (x0, y0) in enumerate(coords):
        prob_sum[x0:x0 + tile_size, y0:y0 + tile_size, :] += preds[idx] * win_2d
        weight_sum[x0:x0 + tile_size, y0:y0 + tile_size, :] += win_2d

    stitched = prob_sum / np.maximum(weight_sum, 1e-6)
    # Return (latitude, longitude, num_front_classes) excluding background class 0
    return np.transpose(stitched[..., 1:], (1, 0, 2))


def plot_prediction_map(probs: np.ndarray, truth: np.ndarray, lons: np.ndarray, lats: np.ndarray,
                        front_keys: list[str], date_label: str, model_number: int,
                        out_path: Path, extent: list[float], title_suffix: str):
    """Plot predicted front probability contours overlaid with NOAA ground-truth fronts."""
    central_lon = 250 if extent[1] - extent[0] > 120 else 264
    proj = ccrs.Miller(central_longitude=central_lon)
    fig, ax = plt.subplots(figsize=(14, 7), subplot_kw={"projection": proj})
    ax.set_extent([extent[0], extent[1], extent[2], extent[3]], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="0.35")
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.5")
    ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="0.65")
    ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e8f1f8", zorder=0)

    levels = np.arange(0.15, 1.01, 0.15)
    legend_handles = []
    for k_idx, key in enumerate(front_keys):
        cmap_name = settings.CONTOUR_CMAPS.get(key, "Blues")
        color = settings.FRONT_COLORS.get(key, "blue")
        fname = settings.FRONT_NAMES.get(key, key)
        p = probs[:, :, k_idx]
        p_masked = np.where(p >= 0.15, p, np.nan)
        if np.any(~np.isnan(p_masked)):
            ax.contourf(lons, lats, p_masked, levels=levels, cmap=cmap_name,
                        alpha=0.55, transform=ccrs.PlateCarree(), zorder=2)

        # Overlay ground-truth NOAA front pixels (dilated 1px visually for readability)
        gt = (truth == (k_idx + 1))
        if np.any(gt):
            yy, xx = np.where(gt)
            ax.scatter(lons[xx], lats[yy], s=1.8, c=color, marker="s",
                       linewidths=0, alpha=0.9, transform=ccrs.PlateCarree(), zorder=4)
        legend_handles.append(plt.Line2D([0], [0], color=color, lw=3, label=f"{fname} (max p={p.max():.2f})"))

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    ax.legend(handles=legend_handles, loc="lower left", framealpha=0.9, fontsize=9)
    ax.set_title(
        f"Model {model_number} Front Probabilities (shaded >= 0.15) vs. NOAA Ground Truth (solid)\n"
        f"{date_label} UTC — {title_suffix}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def compute_neighborhood_stats_and_diagrams(probs_all: np.ndarray, truth_all: np.ndarray,
                                            lons: np.ndarray, lats: np.ndarray,
                                            times: np.ndarray, front_keys: list[str],
                                            model_dir: Path, model_number: int,
                                            domain: str = "full", n_boot: int = 500,
                                            eval_tag: str = "validation"):
    """Compute 50-250 km neighborhood TP/FP/TN/FN, save NetCDF stats, and plot 4-panel diagrams."""
    n_fronts = len(front_keys)
    n_times, n_lat, n_lon = truth_all.shape
    boundaries = np.array([50, 100, 150, 200, 250])
    thresholds = np.linspace(0.02, 0.98, 49)
    n_thresh = len(thresholds)

    tp_temporal = np.zeros((n_fronts, n_times, 5, n_thresh), dtype=np.int64)
    fp_temporal = np.zeros((n_fronts, n_times, 5, n_thresh), dtype=np.int64)
    fn_temporal = np.zeros((n_fronts, n_times, 5, n_thresh), dtype=np.int64)
    tp_spatial = np.zeros((n_fronts, n_lat, n_lon, 5, n_thresh), dtype=np.int32)
    fp_spatial = np.zeros((n_fronts, n_lat, n_lon, 5, n_thresh), dtype=np.int32)
    fn_spatial = np.zeros((n_fronts, n_lat, n_lon, 5, n_thresh), dtype=np.int32)

    summary_rows = []

    for f_idx, fkey in enumerate(front_keys):
        print(f"  Computing neighborhood stats for {fkey}...", flush=True)
        p_t = tf.convert_to_tensor(probs_all[:, :, :, f_idx], dtype=tf.float32)  # (T, H, W)
        gt_base = (truth_all == (f_idx + 1)).astype(np.float32)
        gt_base_t = tf.convert_to_tensor(gt_base, dtype=tf.float32)

        # FN is computed on unexpanded ground truth (per paper)
        for ti, thr in enumerate(thresholds):
            fn = tf.cast((p_t < thr) & (gt_base_t == 1.0), tf.int32)
            fn_sp = tf.reduce_sum(fn, axis=0).numpy()
            fn_tm = tf.reduce_sum(fn, axis=(1, 2)).numpy()
            for b in range(5):
                fn_spatial[f_idx, :, :, b, ti] = fn_sp
                fn_temporal[f_idx, :, b, ti] = fn_tm

        # TP/FP across 50, 100, 150, 200, 250 km neighborhoods (2, 4, 6, 8, 10 pixels at 0.25 deg)
        gt_4d = gt_base_t[..., tf.newaxis]  # (T, H, W, 1)
        for b in range(5):
            ksize = 2 * (2 * (b + 1)) + 1  # 5, 9, 13, 17, 21 pixels (~50..250 km radius)
            gt_dil = tf.nn.max_pool2d(gt_4d, ksize=ksize, strides=1, padding="SAME")[..., 0]
            for ti, thr in enumerate(thresholds):
                pred_pos = p_t >= thr
                tp = tf.cast(pred_pos & (gt_dil == 1.0), tf.int32)
                fp = tf.cast(pred_pos & (gt_dil == 0.0), tf.int32)
                tp_spatial[f_idx, :, :, b, ti] = tf.reduce_sum(tp, axis=0).numpy()
                fp_spatial[f_idx, :, :, b, ti] = tf.reduce_sum(fp, axis=0).numpy()
                tp_temporal[f_idx, :, b, ti] = tf.reduce_sum(tp, axis=(1, 2)).numpy()
                fp_temporal[f_idx, :, b, ti] = tf.reduce_sum(fp, axis=(1, 2)).numpy()

        # Bootstrap 95% confidence intervals
        rng = np.random.default_rng(42)
        boot_pod = np.zeros((n_boot, 5, n_thresh), dtype=np.float32)
        boot_sr = np.zeros((n_boot, 5, n_thresh), dtype=np.float32)
        for bi in range(n_boot):
            idx = rng.integers(0, n_times, size=n_times)
            tp_b = tp_temporal[f_idx, idx].sum(axis=0)
            fp_b = fp_temporal[f_idx, idx].sum(axis=0)
            fn_b = fn_temporal[f_idx, idx].sum(axis=0)
            boot_pod[bi] = np.divide(tp_b, tp_b + fn_b, out=np.zeros_like(tp_b, dtype=np.float32), where=(tp_b + fn_b) > 0)
            boot_sr[bi] = np.divide(tp_b, tp_b + fp_b, out=np.zeros_like(tp_b, dtype=np.float32), where=(tp_b + fp_b) > 0)

        ci_pod_lo = np.percentile(boot_pod, 2.5, axis=0)
        ci_pod_hi = np.percentile(boot_pod, 97.5, axis=0)
        ci_sr_lo = np.percentile(boot_sr, 2.5, axis=0)
        ci_sr_hi = np.percentile(boot_sr, 97.5, axis=0)

        tp_sum = tp_temporal[f_idx].sum(axis=0)
        fp_sum = fp_temporal[f_idx].sum(axis=0)
        fn_sum = fn_temporal[f_idx].sum(axis=0)

        pod = np.divide(tp_sum, tp_sum + fn_sum, out=np.zeros_like(tp_sum, dtype=np.float64), where=(tp_sum + fn_sum) > 0)
        sr = np.divide(tp_sum, tp_sum + fp_sum, out=np.zeros_like(tp_sum, dtype=np.float64), where=(tp_sum + fp_sum) > 0)
        csi = np.divide(tp_sum, tp_sum + fp_sum + fn_sum, out=np.zeros_like(tp_sum, dtype=np.float64), where=(tp_sum + fp_sum + fn_sum) > 0)

        # Reliability curve
        tp_diff = np.abs(np.diff(tp_sum, axis=1))
        fp_diff = np.abs(np.diff(fp_sum, axis=1))
        obs_rel_freq = np.divide(tp_diff, tp_diff + fp_diff, out=np.full_like(tp_diff, np.nan, dtype=np.float64), where=(tp_diff + fp_diff) > 0)

        # Plot 4-panel performance diagram
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.28, wspace=0.22)
        ax_csi = fig.add_subplot(gs[0, 0])
        ax_rel = fig.add_subplot(gs[0, 1])
        ax_tbl = fig.add_subplot(gs[1, 0])
        ax_map = fig.add_subplot(gs[1, 1], projection=ccrs.Miller(central_longitude=250))

        # Panel (a): CSI Performance Diagram
        sr_grid, pod_grid = np.meshgrid(np.linspace(0.001, 1.0, 101), np.linspace(0.001, 1.0, 101))
        csi_grid = 1.0 / ((1.0 / sr_grid) + (1.0 / pod_grid) - 1.0)
        fb_grid = pod_grid / sr_grid
        fb_levels = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
        cf = ax_csi.contourf(sr_grid, pod_grid, csi_grid, np.linspace(0, 1, 11), cmap="Blues")
        fig.colorbar(cf, ax=ax_csi, pad=0.02, label="Critical Success Index (CSI)")
        cs_fb = ax_csi.contour(sr_grid, pod_grid, fb_grid, fb_levels, colors="black", linewidths=0.5, linestyles="--")
        ax_csi.clabel(cs_fb, fb_levels, fontsize=8)

        ax_rel.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect Reliability")

        boundary_colors = ["red", "purple", "brown", "darkorange", "darkgreen"]
        cell_text = []
        for b, col in enumerate(boundary_colors):
            best_i = int(np.nanargmax(csi[b]))
            best_csi = csi[b, best_i]
            best_pod = pod[b, best_i]
            best_sr = sr[b, best_i]
            best_far = 1.0 - best_sr if best_sr > 0 else 1.0
            best_fb = best_pod / best_sr if best_sr > 0 else 0.0
            best_thr = thresholds[best_i]

            if b in (0, 2, 4):
                summary_rows.append({
                    "front": fkey, "neighborhood_km": int(boundaries[b]),
                    "max_csi": float(best_csi), "pod": float(best_pod),
                    "far": float(best_far), "fb": float(best_fb), "best_thr": float(best_thr)
                })

            cell_text.append([
                f"{best_csi:.3f}",
                f"{best_pod * 100:.1f}%",
                f"{best_far * 100:.1f}%",
                f"{best_fb:.2f}",
                f"{best_thr:.2f}",
            ])

            ax_csi.plot(sr[b], pod[b], color=col, linewidth=1.6, label=f"{boundaries[b]} km")
            ax_csi.plot(best_sr, best_pod, color=col, marker="*", markersize=11)
            ax_rel.plot(thresholds[1:], obs_rel_freq[b], color=col, linewidth=1.5, label=f"{boundaries[b]} km")

        # Out-of-sample isotonic calibration check (fit on odd days, evaluate on even days, 250 km)
        if n_times >= 4:
            gt_dil_250 = tf.nn.max_pool2d(gt_4d, ksize=21, strides=1, padding="SAME")[..., 0].numpy()
            p_np = probs_all[:, :, :, f_idx]
            odd_mask = np.arange(n_times) % 2 == 1
            even_mask = ~odd_mask
            x_fit = p_np[odd_mask].ravel()
            y_fit = gt_dil_250[odd_mask].ravel()
            # Subsample background slightly if huge so IsotonicRegression is fast
            rng_cal = np.random.default_rng(7)
            if len(x_fit) > 300_000:
                sub = rng_cal.choice(len(x_fit), size=300_000, replace=False)
                x_fit, y_fit = x_fit[sub], y_fit[sub]
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(x_fit, y_fit)
            p_cal = iso.predict(p_np[even_mask].ravel())
            y_eval = gt_dil_250[even_mask].ravel()
            bins = np.linspace(0.0, 1.0, 21)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            cal_freq = []
            for bi_idx in range(len(bins) - 1):
                m = (p_cal >= bins[bi_idx]) & (p_cal < bins[bi_idx + 1])
                cal_freq.append(float(y_eval[m].mean()) if m.sum() >= 20 else np.nan)
            ax_rel.plot(bin_centers, cal_freq, color="black", linestyle="-.", marker="o", markersize=3.5,
                        linewidth=1.6, label="250 km Isotonic Calibrated (OOS)")

        ax_csi.set_xlim(0, 1)
        ax_csi.set_ylim(0, 1)
        ax_csi.set_xlabel("Success Ratio (1 - FAR)")
        ax_csi.set_ylabel("Probability of Detection (POD)")
        ax_csi.set_title("a) CSI Performance Diagram (95% CI / Dec 2022 Val)", fontweight="bold")
        ax_csi.legend(loc="upper right", fontsize=8)
        ax_csi.grid(alpha=0.2)

        ax_rel.set_xlim(0, 1)
        ax_rel.set_ylim(0, 1)
        ax_rel.set_xlabel("Forecast Probability (uncalibrated)")
        ax_rel.set_ylabel("Observed Relative Frequency")
        ax_rel.set_title("b) Reliability Diagram", fontweight="bold")
        ax_rel.legend(loc="upper left", fontsize=8)
        ax_rel.grid(alpha=0.2)

        # Panel (c): Metrics table
        ax_tbl.axis("off")
        ax_tbl.set_title("c) Peak CSI Metrics by Neighborhood (Dec 2022 Val)", fontweight="bold", pad=12)
        tbl = ax_tbl.table(
            cellText=cell_text,
            rowLabels=[f"{b} km" for b in boundaries],
            rowColours=boundary_colors,
            colLabels=["Max CSI", "POD", "FAR", "FB", "Thr"],
            cellLoc="center",
            loc="center",
        )
        tbl.scale(1.0, 2.2)
        for (r, c), cell in tbl.get_celld().items():
            if c == -1:
                cell.set_alpha(0.55)
            cell.set_text_props(fontproperties=FontProperties(size="medium", weight="bold" if r == 0 else "normal"))

        # Panel (d): 250 km Spatial CSI Map
        denom_sp = tp_spatial[f_idx, :, :, 4, :] + fp_spatial[f_idx, :, :, 4, :] + fn_spatial[f_idx, :, :, 4, :]
        sp_csi = np.divide(tp_spatial[f_idx, :, :, 4, :], denom_sp,
                           out=np.zeros_like(denom_sp, dtype=np.float32), where=denom_sp > 0).max(axis=-1)
        sp_csi_masked = np.where(sp_csi >= 0.05, sp_csi, np.nan)
        ax_map.set_extent([lons.min(), lons.max(), lats.min(), lats.max()], crs=ccrs.PlateCarree())
        ax_map.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="0.3")
        ax_map.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="0.5")
        ax_map.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=0)
        csi_cmap = plotting_utils.truncated_colormap("gnuplot2", maxval=0.9, n=10)
        im = ax_map.pcolormesh(lons, lats, sp_csi_masked, vmin=0.05, vmax=1.0, cmap=csi_cmap,
                               alpha=0.75, transform=ccrs.PlateCarree(), zorder=2)
        fig.colorbar(im, ax=ax_map, orientation="horizontal", pad=0.06, shrink=0.85, label="Spatial Max CSI (250 km)")
        ax_map.set_title("d) 250 km Spatial Max CSI Map", fontweight="bold")

        fname_pretty = settings.FRONT_NAMES.get(fkey, fkey)
        fig.suptitle(f"Model {model_number}: {fname_pretty} — {eval_tag} ({domain.upper()}, {n_times} days)",
                     fontsize=16, fontweight="bold", y=0.98)
        out_png = model_dir / f"model_{model_number}" / f"performance_{fkey}_{eval_tag}_{domain}_gfs_f000.png"
        plt.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved {out_png}", flush=True)

    # Save aggregated NetCDF statistics
    stats_vars = {}
    for f_idx, fkey in enumerate(front_keys):
        stats_vars[f"tp_temporal_{fkey}"] = (("time", "boundary", "threshold"), tp_temporal[f_idx])
        stats_vars[f"fp_temporal_{fkey}"] = (("time", "boundary", "threshold"), fp_temporal[f_idx])
        stats_vars[f"fn_temporal_{fkey}"] = (("time", "boundary", "threshold"), fn_temporal[f_idx])
    stats_ds = xr.Dataset(
        data_vars=stats_vars,
        coords={"time": times, "boundary": boundaries, "threshold": thresholds},
    )
    stats_nc = model_dir / f"model_{model_number}" / "statistics" / f"model_{model_number}_statistics_{domain}_{eval_tag}.nc"
    stats_nc.parent.mkdir(parents=True, exist_ok=True)
    stats_ds.to_netcdf(stats_nc, mode="w", engine="netcdf4")
    print(f"  Saved {stats_nc}", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    suffix = "" if domain == "full" else f"_{domain}"
    tag_suffix = "" if eval_tag == "validation" else f"_{eval_tag}"
    summary_csv = model_dir / f"model_{model_number}" / "statistics" / f"model_{model_number}_summary_metrics{tag_suffix}{suffix}.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\n=== Summary Peak CSI Metrics ({domain.upper()}, {eval_tag}) ===")
    print(summary_df.to_string(index=False), flush=True)
    return summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="trained_model")
    parser.add_argument("--model_number", type=int, required=True)
    parser.add_argument("--grib_nc_dir", type=str, default="grib_nc")
    parser.add_argument("--fronts_nc_dir", type=str, default="fronts_nc")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--month", type=int, default=12)
    parser.add_argument("--lon_min", type=float, default=130.0)
    parser.add_argument("--lon_max", type=float, default=359.75)
    parser.add_argument("--domain_tag", type=str, default="full")
    parser.add_argument("--eval_tag", type=str, default="validation")
    parser.add_argument("--map_days", type=int, nargs="+", default=[1, 10, 20, 23])
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"Using GPU: {gpus[0]}", flush=True)

    model_dir = Path(args.model_dir)
    model_root = model_dir / f"model_{args.model_number}"
    props = pd.read_pickle(model_root / f"model_{args.model_number}_properties.pkl")
    ds_props = props["dataset_properties"]
    variables = ds_props["variables"]
    pressure_levels = ds_props["pressure_levels"]
    front_types = ds_props["front_types"]
    front_keys = resolve_front_keys(front_types)

    print(f"Loading model_{args.model_number} ({front_types} -> {front_keys})...", flush=True)
    model = tf.keras.models.load_model(model_root / f"model_{args.model_number}.h5", compile=False)

    ym = f"{args.year}{args.month:02d}"
    gfs_files = sorted(glob.glob(f"{args.grib_nc_dir}/{ym}/gfs_{ym}*00_f000_full.nc"))
    print(f"Found {len(gfs_files)} GFS NetCDF files for {ym}", flush=True)

    probs_list = []
    truth_list = []
    times_list = []
    lons = lats = None

    t0 = time.time()
    for idx, gfile in enumerate(gfs_files):
        base = os.path.basename(gfile)
        dt_str = base.split("_")[1]  # YYYYMMDD00
        day = int(dt_str[6:8])
        f_cand1 = f"{args.fronts_nc_dir}/{ym}/FrontObjects_{dt_str}_full.nc"
        f_cand2 = f"{args.fronts_nc_dir}/{ym}/FrontObjects_{dt_str}_f000_full.nc"
        ffile = f_cand1 if os.path.isfile(f_cand1) else f_cand2
        if not os.path.isfile(ffile):
            print(f"  Skipping {dt_str}: missing front NetCDF", flush=True)
            continue

        norm_arr, front_arr, lons, lats = load_aligned_gfs_and_fronts(
            gfile, ffile, variables, pressure_levels, front_types,
            lon_min=args.lon_min, lon_max=args.lon_max
        )
        pred_probs = predict_full_grid(model, norm_arr)
        probs_list.append(pred_probs)
        truth_list.append(front_arr)
        times_list.append(np.datetime64(f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:8]}T00"))

        if day in args.map_days:
            maps_dir = model_root / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            date_lbl = f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:8]} 00:00"
            plot_prediction_map(
                pred_probs, front_arr, lons, lats, front_keys, date_lbl, args.model_number,
                maps_dir / f"model_{args.model_number}_{dt_str}_full.png",
                extent=[args.lon_min, args.lon_max, 5.0, 75.0],
                title_suffix="Full Domain (Pacific + North America + Atlantic)"
            )
            if args.lon_max >= 300.0:
                plot_prediction_map(
                    pred_probs, front_arr, lons, lats, front_keys, date_lbl, args.model_number,
                    maps_dir / f"model_{args.model_number}_{dt_str}_conus.png",
                    extent=[228.0, 299.75, 22.0, 58.0],
                    title_suffix="CONUS Zoom"
                )
            print(f"  Plotted prediction maps for {dt_str}", flush=True)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(gfs_files):
            print(f"  Predicted {idx + 1}/{len(gfs_files)} days ({time.time() - t0:.1f}s)", flush=True)

    probs_all = np.stack(probs_list, axis=0)  # (T, lat, lon, n_fronts)
    truth_all = np.stack(truth_list, axis=0)  # (T, lat, lon)
    times_arr = np.array(times_list)

    # Save monthly probability NetCDF
    prob_nc = model_root / "probabilities" / f"model_{args.model_number}_pred_{args.domain_tag}_{ym}.nc"
    prob_nc.parent.mkdir(parents=True, exist_ok=True)
    prob_ds = xr.Dataset(
        data_vars={fk: (("time", "latitude", "longitude"), probs_all[:, :, :, i].astype(np.float32))
                   for i, fk in enumerate(front_keys)},
        coords={"time": times_arr, "latitude": lats, "longitude": lons},
    )
    encoding = {fk: {"zlib": True, "complevel": 4} for fk in front_keys}
    prob_ds.to_netcdf(prob_nc, mode="w", engine="netcdf4", encoding=encoding)
    print(f"Saved probabilities NetCDF: {prob_nc}", flush=True)

    # Compute neighborhood stats + 4-panel performance diagrams (Full domain)
    compute_neighborhood_stats_and_diagrams(
        probs_all, truth_all, lons, lats, times_arr, front_keys,
        model_dir, args.model_number, domain=args.domain_tag, eval_tag=args.eval_tag
    )

    # Also evaluate strict CONUS-only domain (228..299.75E, 25..56.75N) for paper comparison
    if args.domain_tag == "full" and lons.min() <= 228.0 and lons.max() >= 299.75:
        conus_lon_mask = (lons >= 228.0) & (lons <= 299.75)
        conus_lat_mask = (lats >= 25.0) & (lats <= 56.75)
        probs_conus = probs_all[:, conus_lat_mask, :, :][:, :, conus_lon_mask, :]
        truth_conus = truth_all[:, conus_lat_mask, :][:, :, conus_lon_mask]
        compute_neighborhood_stats_and_diagrams(
            probs_conus, truth_conus, lons[conus_lon_mask], lats[conus_lat_mask],
            times_arr, front_keys, model_dir, args.model_number, domain="conus", eval_tag=args.eval_tag
        )


if __name__ == "__main__":
    main()
