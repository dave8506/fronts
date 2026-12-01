"""
Phase 3 Tropical Physics & Synoptic Feature Extraction (`model_9_trop`).

Pure-NumPy, zero-TensorFlow module shared identically across:
- `phase3/build_tropical_dataset.py` (training/validation archive creation)
- `phase3/train_tropical_model.py` (training & evaluation)
- `run_global_forecast_v2.py` (operational 9-boundary global inference)

Domain: Continuous global tropical belt `36.0°N` to `-35.5°S` x `0.0°E` to `359.5°E`
at `0.5°` synoptic resolution (`144 x 720` grid, circular longitude derivatives).

16 Tropical Predictor Channels:
  0: u_sfc         (0.995 sigma zonal wind, m/s)
  1: v_sfc         (0.995 sigma meridional wind, m/s)
  2: u_850         (850 hPa zonal wind, m/s)
  3: v_850         (850 hPa meridional wind, m/s)
  4: div_sfc       (surface horizontal divergence, 1e-5 s^-1)
  5: div_850       (850 hPa horizontal divergence, 1e-5 s^-1)
  6: vort_sfc_hem  (hemispheric cyclonic relative vorticity sfc, 1e-5 s^-1)
  7: vort_850_hem  (hemispheric cyclonic relative vorticity 850, 1e-5 s^-1)
  8: mslp          (mean sea-level pressure, hPa)
  9: lap_mslp      (synoptic MSLP trough curvature Laplacian, hPa / (100 km)^2)
 10: pwat          (precipitable water, kg/m^2 = mm)
 11: vvel_700      (700 hPa vertical velocity omega, Pa/s, negative = ascent)
 12: vvel_500      (500 hPa vertical velocity omega, Pa/s, negative = ascent)
 13: theta_e_850   (850 hPa equivalent potential temperature, K)
 14: du_dy_850     (hemispheric cyclonic zonal wind shear -h*du/dy, 1e-5 s^-1)
 15: sin_lat       (sin(latitude), dimensionless)

4 Output Classes:
  0: BG   (Background)
  1: ITCZ (Intertropical Convergence Zone / NETWC)
  2: MT   (Monsoonal Trough)
  3: TT   (Tropical Trough / Easterly Wave)
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    gaussian_filter,
    label as cc_label,
    maximum_filter,
)
from skimage.morphology import skeletonize


# Exact 10 GRIB2 records needed for standalone tropical dataset building
TROPICAL_GFS_RECORDS = {
    ("TMP", "850 mb"),
    ("UGRD", "850 mb"),
    ("VGRD", "850 mb"),
    ("RH", "850 mb"),
    ("UGRD", "0.995 sigma level"),
    ("VGRD", "0.995 sigma level"),
    ("PRMSL", "mean sea level"),
    ("VVEL", "700 mb"),
    ("VVEL", "500 mb"),
    ("PWAT", "entire atmosphere (considered as a single layer)"),
}

# Grid definition: 0.5-deg global tropical belt (144 lat x 720 lon)
# Exact 2x subsample of GFS 0.25-deg global grid (lat index 108..395 step 2, lon 0..1439 step 2)
LATS_TROP = np.arange(36.0, -36.0, -0.5, dtype=np.float64)   # 144 rows: +36.0 .. -35.5
LONS_TROP = np.arange(0.0, 360.0, 0.5, dtype=np.float64)     # 720 cols: 0.0 .. 359.5

TROP_CHANNELS = [
    "u_sfc", "v_sfc", "u_850", "v_850",
    "div_sfc", "div_850", "vort_sfc_hem", "vort_850_hem",
    "mslp", "lap_mslp", "pwat", "vvel_700", "vvel_500",
    "theta_e_850", "du_dy_850", "sin_lat",
]

TROP_CLASS_NAMES = ["BG", "ITCZ", "MT", "TT"]

# Fixed physical min-max normalization bounds [max, min] -> mapped to [0, 1]
TROP_NORM_BOUNDS = {
    "u_sfc":        [30.0,  -30.0],
    "v_sfc":        [30.0,  -30.0],
    "u_850":        [35.0,  -35.0],
    "v_850":        [35.0,  -35.0],
    "div_sfc":      [10.0,  -10.0],
    "div_850":      [10.0,  -10.0],
    "vort_sfc_hem": [15.0,  -15.0],
    "vort_850_hem": [15.0,  -15.0],
    "mslp":         [1040.0, 980.0],
    "lap_mslp":     [4.0,   -4.0],
    "pwat":         [80.0,   0.0],
    "vvel_700":     [2.0,   -2.0],
    "vvel_500":     [2.0,   -2.0],
    "theta_e_850":  [370.0, 280.0],
    "du_dy_850":    [10.0,  -10.0],
    "sin_lat":      [0.6,   -0.6],
}

# Physical constants matching utils/variables.py
RD = 287.04
RV = 461.5
CPD = 1005.7
KD = RD / CPD
EPSILON = RD / RV
E_KNOT = 611.2
LV = 2.257e6
EARTH_R = 6_371_000.0


def smooth_circular(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smooth with wrap-around along longitude (axis=1) and nearest along latitude (axis=0)."""
    return gaussian_filter(arr.astype(np.float64), sigma=sigma, mode=("nearest", "wrap"))


def _compute_dx_dy(lats_deg: np.ndarray, dlon_deg: float = 0.5, dlat_deg: float = 0.5):
    """Return (dx_col, dy_scalar) in meters for 2D broadcasting (H, 1)."""
    lat_rad = np.deg2rad(lats_deg)[:, None]
    dy = EARTH_R * np.deg2rad(dlat_deg)
    dx = EARTH_R * np.maximum(np.cos(lat_rad), 0.1) * np.deg2rad(dlon_deg)
    return dx, dy


def _ddx_circ(f: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Centered circular zonal derivative df/dx on (H, W) grid."""
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * dx)


def _ddy_north(f: np.ndarray, dy: float) -> np.ndarray:
    """Centered northward meridional derivative df/dy (row 0 = northmost, row -1 = southmost)."""
    out = np.empty_like(f, dtype=np.float64)
    out[1:-1, :] = (f[:-2, :] - f[2:, :]) / (2.0 * dy)
    out[0, :] = (f[0, :] - f[1, :]) / dy
    out[-1, :] = (f[-2, :] - f[-1, :]) / dy
    return out


def compute_theta_e_850(T_850_K: np.ndarray, RH_850_pct: np.ndarray) -> np.ndarray:
    """Compute 850 hPa equivalent potential temperature (K) matching utils/variables.py."""
    T = T_850_K.astype(np.float64)
    RH = np.clip(RH_850_pct.astype(np.float64), 0.01, 100.0)
    T_c = T - 273.15
    es = E_KNOT * np.exp((17.67 * T_c) / (T_c + 243.5))
    e = np.clip((RH / 100.0) * es, 1e-3, None)
    p = 85000.0
    r = EPSILON * e / np.maximum(p - e, 100.0)
    theta = T * (100000.0 / p) ** KD
    # Bolton-style / utils/variables.py consistent theta_e
    theta_e = theta * np.exp((LV * r) / (CPD * T))
    return theta_e


def derive_tropical_features(raw: dict) -> dict:
    """
    Compute raw physical (un-normalized) 16 tropical fields on the (144, 720) 0.5-deg grid.

    `raw` must contain 2D float arrays of shape (144, 720) for:
      u_sfc, v_sfc, u_850, v_850, T_850, RH_850, prmsl_pa, pwat, vvel_700, vvel_500
    """
    dx, dy = _compute_dx_dy(LATS_TROP, dlon_deg=0.5, dlat_deg=0.5)
    lat_col = LATS_TROP[:, None]
    # Smooth hemispheric sign: +1 in NH, -1 in SH, smooth transition within +/-3 deg of equator
    hem_sign = np.tanh(lat_col / 3.0)

    u_sfc = raw["u_sfc"].astype(np.float64)
    v_sfc = raw["v_sfc"].astype(np.float64)
    u_850 = raw["u_850"].astype(np.float64)
    v_850 = raw["v_850"].astype(np.float64)
    mslp = raw["prmsl_pa"].astype(np.float64) / 100.0  # hPa
    pwat = np.clip(raw["pwat"].astype(np.float64), 0.0, 100.0)
    vvel_700 = raw["vvel_700"].astype(np.float64)
    vvel_500 = raw["vvel_500"].astype(np.float64)
    theta_e_850 = compute_theta_e_850(raw["T_850"], raw["RH_850"])

    # Mildly smooth winds (sigma=1.0 grid pt = 0.5 deg) before spatial derivatives to suppress grid noise
    u_sfc_s = smooth_circular(u_sfc, 1.0)
    v_sfc_s = smooth_circular(v_sfc, 1.0)
    u_850_s = smooth_circular(u_850, 1.0)
    v_850_s = smooth_circular(v_850, 1.0)
    mslp_s = smooth_circular(mslp, 1.5)

    div_sfc = (_ddx_circ(u_sfc_s, dx) + _ddy_north(v_sfc_s, dy)) * 1e5
    div_850 = (_ddx_circ(u_850_s, dx) + _ddy_north(v_850_s, dy)) * 1e5

    vort_sfc = (_ddx_circ(v_sfc_s, dx) - _ddy_north(u_sfc_s, dy)) * 1e5
    vort_850 = (_ddx_circ(v_850_s, dx) - _ddy_north(u_850_s, dy)) * 1e5
    vort_sfc_hem = hem_sign * vort_sfc
    vort_850_hem = hem_sign * vort_850

    # Hemispheric cyclonic zonal shear (-h * du/dy > 0 when westerlies equatorward, easterlies poleward)
    du_dy_850 = (-hem_sign * _ddy_north(u_850_s, dy)) * 1e5

    # Synoptic MSLP Laplacian in hPa / (100 km)^2 (positive = pressure trough)
    d2p_dx2 = (np.roll(mslp_s, -1, axis=1) - 2.0 * mslp_s + np.roll(mslp_s, 1, axis=1)) / (dx ** 2)
    d2p_dy2 = np.zeros_like(mslp_s)
    d2p_dy2[1:-1, :] = (mslp_s[:-2, :] - 2.0 * mslp_s[1:-1, :] + mslp_s[2:, :]) / (dy ** 2)
    d2p_dy2[0, :] = d2p_dy2[1, :]
    d2p_dy2[-1, :] = d2p_dy2[-2, :]
    lap_mslp = (d2p_dx2 + d2p_dy2) * (1e5 ** 2)

    sin_lat = np.broadcast_to(np.sin(np.deg2rad(lat_col)), u_sfc.shape).copy()

    return {
        "u_sfc": u_sfc,
        "v_sfc": v_sfc,
        "u_850": u_850,
        "v_850": v_850,
        "div_sfc": div_sfc,
        "div_850": div_850,
        "vort_sfc_hem": vort_sfc_hem,
        "vort_850_hem": vort_850_hem,
        "mslp": mslp,
        "lap_mslp": lap_mslp,
        "pwat": pwat,
        "vvel_700": vvel_700,
        "vvel_500": vvel_500,
        "theta_e_850": theta_e_850,
        "du_dy_850": du_dy_850,
        "sin_lat": sin_lat,
        # Keep un-smoothed T_850 for Sahel thermal trough verification during label generation
        "_T_850": raw["T_850"].astype(np.float64),
    }


def normalize_tropical_stack(feats: dict) -> np.ndarray:
    """Stack and min-max normalize the 16 tropical features to float32 (144, 720, 16) in [0, 1]."""
    H, W = len(LATS_TROP), len(LONS_TROP)
    X = np.empty((H, W, len(TROP_CHANNELS)), dtype=np.float32)
    for idx, name in enumerate(TROP_CHANNELS):
        vmax, vmin = TROP_NORM_BOUNDS[name]
        arr = (feats[name] - vmin) / (vmax - vmin)
        X[:, :, idx] = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return X


def _filter_min_component_size(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Remove small isolated blobs with circular wrap-around awareness along longitude."""
    if not np.any(mask):
        return mask
    pad = 16
    padded = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1)
    lbl, n = cc_label(padded, structure=np.ones((3, 3), dtype=np.int32))
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(lbl.ravel())
    keep = counts >= min_pixels
    keep[0] = False
    cleaned = keep[lbl]
    return cleaned[:, pad:-pad]


def _dilate_circular(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Circular-longitude binary dilation."""
    if radius <= 0 or not np.any(mask):
        return mask
    pad = radius + 2
    padded = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1)
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    struct = (x * x + y * y) <= (radius * radius)
    out = binary_dilation(padded, structure=struct)
    return out[:, pad:-pad]


def _close_and_skeletonize_circular(mask: np.ndarray, close_radius: int = 1) -> np.ndarray:
    """Close tiny 1-cell gaps and skeletonize with circular longitude wrap."""
    if not np.any(mask):
        return mask
    pad = 16
    padded = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1)
    if close_radius > 0:
        y, x = np.ogrid[-close_radius:close_radius + 1, -close_radius:close_radius + 1]
        struct = (x * x + y * y) <= (close_radius * close_radius)
        padded = binary_closing(padded, structure=struct)
    skel = skeletonize(padded)
    return skel[:, pad:-pad]


def rasterize_noaa_tropical_trof(xml_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """
    Rasterize human-analyzed NOAA `TROPICAL_TROF` polylines onto the (144, 720) 0.5-deg tropical grid.

    Returns:
      tt_mask: bool (144, 720) dilated +/-0.5 deg around NOAA TROPICAL_TROF polylines
      noaa_domain_mask: bool (144, 720) covering NOAA Unified Surface Analysis domain (130E-360E, 0N-36N)
    """
    H, W = len(LATS_TROP), len(LONS_TROP)
    tt_raw = np.zeros((H, W), dtype=bool)
    lat2d = LATS_TROP[:, None]
    lon2d = LONS_TROP[None, :]
    noaa_domain = (lat2d >= 0.0) & (lat2d <= 36.0) & (lon2d >= 130.0) & (lon2d <= 360.0)

    if xml_path is None or not xml_path.exists():
        return tt_raw, np.zeros((H, W), dtype=bool)

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception:
        return tt_raw, np.zeros((H, W), dtype=bool)

    for elem in root.iter("Line"):
        if elem.attrib.get("pgenType", "") != "TROPICAL_TROF":
            continue
        pts = []
        for pt in elem.findall("Point"):
            lat = float(pt.attrib["Lat"])
            lon = float(pt.attrib["Lon"]) % 360.0
            pts.append((lat, lon))
        if len(pts) < 2:
            continue
        for (lat1, lon1), (lat2, lon2) in zip(pts[:-1], pts[1:]):
            # Handle antimeridian wrap
            dlon = lon2 - lon1
            if dlon > 180.0:
                dlon -= 360.0
            elif dlon < -180.0:
                dlon += 360.0
            dist_deg = max(abs(lat2 - lat1), abs(dlon))
            n_steps = max(int(np.ceil(dist_deg / 0.15)), 2)
            for s in np.linspace(0.0, 1.0, n_steps):
                la = lat1 + s * (lat2 - lat1)
                lo = (lon1 + s * dlon) % 360.0
                if -35.5 <= la <= 36.0:
                    r = int(np.clip(round((36.0 - la) / 0.5), 0, H - 1))
                    c = int(round(lo / 0.5)) % W
                    tt_raw[r, c] = True

    tt_mask = _dilate_circular(tt_raw, radius=1)
    return tt_mask, noaa_domain


def generate_tropical_labels(
    feats: dict,
    xml_path: Path | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Generate physically-grounded hybrid 4-class synoptic tropical labels on (144, 720):
      0 = BG
      1 = ITCZ / NETWC (trade-wind confluence axis)
      2 = Monsoonal Trough (MT: equatorial-westerly vs poleward-easterly shear trough)
      3 = Tropical Trough / Easterly Wave (TT: NOAA human XML inside NOAA domain +
          global objective easterly-wave inverted troughs outside NOAA domain)

    Returns:
      y: uint8 (144, 720) with values in {0, 1, 2, 3}
      diagnostics: dict of raw continuous scores & thin axes for visual verification
    """
    H, W = len(LATS_TROP), len(LONS_TROP)
    lat_col = LATS_TROP[:, None]
    abs_lat = np.abs(lat_col)
    lon_row = LONS_TROP[None, :]
    sign_lat = np.where(lat_col >= 0.0, 1.0, -1.0)
    dx, dy = _compute_dx_dy(LATS_TROP, dlon_deg=0.5, dlat_deg=0.5)

    # Synoptic-scale smoothed fields (sigma=3.0 grid pts = 1.5 deg for crisp synoptic structure,
    # sigma=4.5 = 2.25 deg for broad trade/monsoon wind regimes)
    u850_s = smooth_circular(feats["u_850"], 3.5)
    v850_s = smooth_circular(feats["v_850"], 3.0)
    usfc_s = smooth_circular(feats["u_sfc"], 3.5)
    vsfc_s = smooth_circular(feats["v_sfc"], 3.0)
    u_low_s = 0.65 * u850_s + 0.35 * usfc_s

    mslp_s = smooth_circular(feats["mslp"], 3.5)
    pwat_s = smooth_circular(feats["pwat"], 3.0)
    te850_s = smooth_circular(feats["theta_e_850"], 3.0)
    T850_s = smooth_circular(feats["_T_850"], 3.0)
    w_mid_s = smooth_circular(0.5 * (feats["vvel_700"] + feats["vvel_500"]), 2.5)

    # Synoptic-scale kinematics directly from smoothed winds
    div_sfc_s = (_ddx_circ(usfc_s, dx) + _ddy_north(vsfc_s, dy)) * 1e5
    div_850_s = (_ddx_circ(u850_s, dx) + _ddy_north(v850_s, dy)) * 1e5
    vort_850_s = sign_lat * (_ddx_circ(v850_s, dx) - _ddy_north(u850_s, dy)) * 1e5
    du_dy_s = (-sign_lat * _ddy_north(u_low_s, dy)) * 1e5  # >0: westerlies equatorward, easterlies poleward

    # Meridional curvature of MSLP (d2p/dy2 > 0 = east-west oriented pressure trough!)
    d2p_dy2 = np.zeros_like(mslp_s)
    d2p_dy2[1:-1, :] = (mslp_s[:-2, :] - 2.0 * mslp_s[1:-1, :] + mslp_s[2:, :]) / (dy ** 2) * (1e5 ** 2)
    d2p_dx2 = (np.roll(mslp_s, -1, axis=1) - 2.0 * mslp_s + np.roll(mslp_s, 1, axis=1)) / (dx ** 2) * (1e5 ** 2)

    # ------------------------------------------------------------------
    # 1. MONSOONAL TROUGH (MT) — Class 2
    # ------------------------------------------------------------------
    # Check equatorward westerlies (3° to 9° equatorward) & poleward easterlies (2° to 8° poleward)
    # Row index increases southward (0 = 36N, 72 = 0N, 143 = 35.5S).
    # In NH (r < 72): equatorward is r + shift, poleward is r - shift.
    # In SH (r >= 72): equatorward is r - shift, poleward is r + shift.
    u_eq_max = np.full((H, W), -99.0, dtype=np.float64)
    u_pol_min = np.full((H, W), +99.0, dtype=np.float64)
    eq_idx_rows = np.arange(H)
    nh_rows = eq_idx_rows < 72
    for shift in range(4, 17, 2):  # 2.0 deg to 8.0 deg
        r_eq = np.where(nh_rows, np.minimum(eq_idx_rows + shift, H - 1), np.maximum(eq_idx_rows - shift, 0))
        r_pol = np.where(nh_rows, np.maximum(eq_idx_rows - shift, 0), np.minimum(eq_idx_rows + shift, H - 1))
        u_eq_max = np.maximum(u_eq_max, u_low_s[r_eq, :])
        u_pol_min = np.minimum(u_pol_min, u_low_s[r_pol, :])

    # Smooth zero-wind proximity factor: peaks when u_low_s ~ 0 m/s
    zero_u_peak = np.exp(-0.5 * (u_low_s / 3.0) ** 2)
    # Require genuine monsoon westerly-to-easterly reversal across the trough!
    has_monsoon_reversal = (u_eq_max > 1.8) & (u_pol_min < -0.5) & (du_dy_s > 0.65)

    # Tropical thermal/moisture envelope:
    # Either moist tropical monsoon (pwat > 36 mm, theta_e > 328 K)
    # OR Sahel/West African dry-monsoon thermal trough (8N-24N, 20W-40E, T_850 > 294 K, pwat > 20 mm)
    sahel_box = (lat_col >= 8.0) & (lat_col <= 24.0) & ((lon_row >= 340.0) | (lon_row <= 40.0))
    tropical_air = (
        ((pwat_s > 35.0) & (te850_s > 328.0))
        | (sahel_box & (T850_s > 294.0) & (pwat_s > 18.0) & (mslp_s < 1012.0))
    )
    # Geographic tropical monsoon belt: NH 3.5N-28.0N (Tibetan/Indo-Gangetic reach),
    # SH 3.5S-22.5S (Australian/Coral Sea/South Indian monsoon belt; excludes SH subtropics >23S)
    mt_lat_band = ((lat_col >= 3.5) & (lat_col <= 28.0)) | ((lat_col <= -3.5) & (lat_col >= -22.5))
    # Pressure trough or cyclonic vorticity
    mt_baric = (vort_850_s > 0.70) & ((mslp_s < 1013.5) | (d2p_dy2 > 0.04))

    mt_score = (
        zero_u_peak
        * np.clip(du_dy_s / 2.5, 0.0, 2.0)
        * np.clip(vort_850_s / 2.0, 0.0, 2.0)
        * np.clip((u_eq_max - 1.0) / 5.0, 0.0, 1.5)
    )
    mt_candidate = has_monsoon_reversal & tropical_air & mt_lat_band & mt_baric & (mt_score > 0.20)

    # Extract crisp 1D meridional ridge (local max along latitude within +/-3 deg = +/-6 rows)
    mt_local_max = mt_score == maximum_filter(mt_score, size=(13, 1), mode="nearest")
    mt_ridge = mt_candidate & mt_local_max
    # Connect closely adjacent ridge pixels and filter out short noise (< 8 cells = < 4 deg lon)
    mt_thick = _dilate_circular(mt_ridge, radius=1)
    mt_skel = _close_and_skeletonize_circular(mt_thick, close_radius=2)
    mt_skel = _filter_min_component_size(mt_skel, min_pixels=8)
    mt_mask = _dilate_circular(mt_skel, radius=1)

    # ------------------------------------------------------------------
    # 2. ITCZ / NETWC — Class 1
    # ------------------------------------------------------------------
    # Trade-wind confluence zone (easterlies/weak flow on both flanks, NOT monsoon westerly trough)
    spcz_lon = (lon_row >= 155.0) & (lon_row <= 235.0)
    itcz_lat_band = ((lat_col >= -15.5) & (lat_col <= 15.5)) | (spcz_lon & (lat_col >= -21.0) & (lat_col <= 15.5))

    # Meridional convergence (-dv_sfc/dy) and total low-level convergence (-div)
    dv_dy_conv = (-_ddy_north(vsfc_s, dy)) * 1e5
    conv_low = np.maximum(-div_sfc_s, 0.0) + 0.5 * np.maximum(-div_850_s, 0.0)
    ascent = np.maximum(-w_mid_s, 0.0)  # Pa/s upward

    # Pure trade-wind gate: exclude monsoon westerly regime (u_low_s > +2.0) & near existing MT
    mt_exclusion = _dilate_circular(mt_mask, radius=4)  # 2.0 deg buffer around MT
    easterly_regime = (u_low_s < 2.0) & (usfc_s < 2.5) & (~mt_exclusion)

    # Deep moist tropical belt (works cleanly across both summer and winter ocean basins)
    moist_convective = (pwat_s > 39.0) & (te850_s > 329.0) & (
        ((conv_low > 0.60) & (ascent > 0.012))
        | ((conv_low > 1.10) & (dv_dy_conv > 0.40))
    )

    itcz_score = (
        np.clip(conv_low / 1.5, 0.0, 2.5)
        * np.clip((pwat_s - 35.0) / 16.0, 0.0, 2.0)
        * np.clip((ascent + 0.02) / 0.08, 0.25, 2.0)
        * np.clip((3.0 - u_low_s) / 6.0, 0.1, 1.5)
    )
    itcz_candidate = itcz_lat_band & easterly_regime & moist_convective & (itcz_score > 0.26)

    # Meridional ridge extraction (local max along latitude within +/-4 deg = +/-8 rows)
    itcz_local_max = itcz_score == maximum_filter(itcz_score, size=(17, 1), mode="nearest")
    itcz_ridge = itcz_candidate & itcz_local_max
    itcz_thick = _dilate_circular(itcz_ridge, radius=1)
    itcz_skel = _close_and_skeletonize_circular(itcz_thick, close_radius=3)
    # Require synoptic continuity >= 10 cells (~5 deg longitude) to reject isolated convective cells
    itcz_skel = _filter_min_component_size(itcz_skel, min_pixels=10)
    itcz_mask = _dilate_circular(itcz_skel, radius=1) & (~mt_mask)

    # ------------------------------------------------------------------
    # 3. TROPICAL TROUGH / EASTERLY WAVE (TT) — Class 3
    # ------------------------------------------------------------------
    tt_noaa, noaa_domain = rasterize_noaa_tropical_trof(xml_path)

    # Outside NOAA domain (0E-130E NH, and all SH), detect objective easterly-wave inverted troughs
    # Signature: Easterly trades (u850 < -2.0 m/s), positive cyclonic dv/dx shear across the trough axis,
    # positive cyclonic vorticity, tropical air mass, meridionally oriented ridge (local max along longitude!)
    dv_dx_hem = sign_lat * _ddx_circ(v850_s, dx) * 1e5
    tt_lat_band = (abs_lat >= 5.0) & (abs_lat <= 27.0)
    tt_obj_score = (
        np.clip(dv_dx_hem / 1.5, 0.0, 2.0)
        * np.clip(vort_850_s / 1.8, 0.0, 2.0)
        * np.clip((pwat_s - 28.0) / 18.0, 0.0, 1.5)
        * np.clip((-u850_s - 1.5) / 5.0, 0.0, 1.5)
    )
    tt_obj_cand = (
        tt_lat_band
        & (u850_s < -2.0)
        & (dv_dx_hem > 0.85)
        & (vort_850_s > 0.90)
        & (te850_s > 327.0)
        & (pwat_s > 32.0)
        & (d2p_dx2 > 0.01)
        & (tt_obj_score > 0.35)
        & (~_dilate_circular(mt_mask | itcz_mask, radius=2))
    )
    # Zonal ridge extraction (easterly waves are oriented N-S / NE-SW, so local max along longitude!)
    tt_local_max = tt_obj_score == maximum_filter(tt_obj_score, size=(1, 13), mode="wrap")
    tt_obj_ridge = tt_obj_cand & tt_local_max
    tt_obj_thick = _dilate_circular(tt_obj_ridge, radius=1)
    tt_obj_skel = _close_and_skeletonize_circular(tt_obj_thick, close_radius=1)
    tt_obj_skel = _filter_min_component_size(tt_obj_skel, min_pixels=7)
    tt_obj_mask = _dilate_circular(tt_obj_skel, radius=1)

    if np.any(noaa_domain):
        # Trust human NOAA analysts inside NOAA domain; use objective easterly waves outside
        tt_mask = np.where(noaa_domain, tt_noaa, tt_obj_mask)
    else:
        tt_mask = tt_obj_mask

    # Assemble priority-ordered 4-class label map: MT > ITCZ > TT > BG
    y = np.zeros((H, W), dtype=np.uint8)
    y[tt_mask] = 3
    y[itcz_mask] = 1
    y[mt_mask] = 2

    diagnostics = {
        "mt_score": mt_score.astype(np.float32),
        "itcz_score": itcz_score.astype(np.float32),
        "tt_obj_score": tt_obj_score.astype(np.float32),
        "mt_skel": mt_skel,
        "itcz_skel": itcz_skel,
        "tt_noaa": tt_noaa,
        "u850_s": u850_s.astype(np.float32),
        "v850_s": v850_s.astype(np.float32),
        "pwat_s": pwat_s.astype(np.float32),
        "mslp_s": mslp_s.astype(np.float32),
    }
    return y, diagnostics
