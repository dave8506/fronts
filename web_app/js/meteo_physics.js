/**
 * FrontFinder AI — Pure-JavaScript Atmospheric Physics Engine (ES Module)
 *
 * Bit-for-bit browser port of:
 *   1. Phase 2/4 16-variable x 5-level thermodynamic + kinematic + baric predictor stack (80 channels)
 *      with circular longitude derivatives and exact Coriolis-preserving SH mirroring (`lat[::-1]`, `v -> -v`).
 *   2. Phase 3 16-channel continuous cross-equatorial tropical stack (144 x 720 at 0.5 deg).
 */

const RD = 287.04;
const RV = 461.5;
const CPD = 1005.7;
const KD = RD / CPD;
const EPSILON = RD / RV;
const E_KNOT = 611.2;
const LV = 2.257e6;
const EARTH_R = 6371000.0;
const DEG2RAD = Math.PI / 180.0;

const LEVELS_PA = [0, 100000, 95000, 90000, 85000];
const LEVEL_KEYS = ["surface", "1000", "950", "900", "850"];
const VAR_ORDER_LITE = [
  "T", "Td", "Tv", "theta", "theta_e", "theta_v",
  "RH", "r", "q", "u", "v", "sp_z",
  "div", "vort", "lap_z", "grad_td",
];
const CLIP_VARS = new Set(["div", "vort", "lap_z", "grad_td"]);

/**
 * Separable 2D Gaussian filter with circular longitude wrap (x) and nearest-edge latitude clamp (y).
 */
export function gaussianSmooth2D(src, H, W, sigma) {
  if (sigma <= 0.1) return new Float32Array(src);
  const rad = Math.max(1, Math.ceil(sigma * 3.0));
  const klen = 2 * rad + 1;
  const kernel = new Float32Array(klen);
  let sum = 0;
  const inv2s2 = 1.0 / (2.0 * sigma * sigma);
  for (let i = -rad; i <= rad; i++) {
    const v = Math.exp(-i * i * inv2s2);
    kernel[i + rad] = v;
    sum += v;
  }
  for (let i = 0; i < klen; i++) kernel[i] /= sum;

  // Horizontal pass (circular wrap)
  const tmp = new Float32Array(H * W);
  for (let r = 0; r < H; r++) {
    const rowOff = r * W;
    for (let c = 0; c < W; c++) {
      let acc = 0;
      for (let k = -rad; k <= rad; k++) {
        let cc = c + k;
        if (cc < 0) cc += W;
        else if (cc >= W) cc -= W;
        acc += src[rowOff + cc] * kernel[k + rad];
      }
      tmp[rowOff + c] = acc;
    }
  }

  // Vertical pass (nearest clamp)
  const out = new Float32Array(H * W);
  for (let r = 0; r < H; r++) {
    const rowOff = r * W;
    for (let c = 0; c < W; c++) {
      let acc = 0;
      for (let k = -rad; k <= rad; k++) {
        let rr = r + k;
        if (rr < 0) rr = 0;
        else if (rr >= H) rr = H - 1;
        acc += tmp[rr * W + c] * kernel[k + rad];
      }
      out[rowOff + c] = acc;
    }
  }
  return out;
}

/**
 * Build normalized 80-channel (lon, lat, 80) Float32Array for `model_8_lite` over a latitude band.
 *
 * `rawFields` has 29 Float32Arrays on (nj=721, ni=1440) global 0.25° grid (lat 90 -> -90, lon 0 -> 359.75).
 * When `mirrorSH === true`, reverses latitude ordering (`latRowIdx` descending -> ascending) AND negates
 * raw meridional wind (`v -> -v`) BEFORE spatial derivatives and normalization (exact Coriolis equivariance!).
 *
 * Channel layout matches Python: `x_16.reshape(nLon, nLat, 80)` => ch = z * 16 + vIdx.
 */
export function buildModel8LiteBandTensor(rawFields, ni, nj, latRows, mirrorSH, normParams) {
  const nLat = latRows.length;
  const nLon = ni;
  const planeSize = nLat * nLon;

  // Output transposed to (nLon, nLat, 80) to match model_8_lite training axis order (lon, lat, 80)
  const out = new Float32Array(nLon * nLat * 80);

  // Precompute metric spacings for each row in this band
  const dxM = new Float64Array(nLat);
  const dx100 = new Float64Array(nLat);
  const dyM = 111195.0 * 0.25;
  const dy100 = dyM / 1e5;
  for (let r = 0; r < nLat; r++) {
    const srcRow = latRows[r];
    const latDeg = 90.0 - srcRow * 0.25;
    const cosL = Math.max(Math.cos(Math.abs(latDeg) * DEG2RAD), 0.12);
    dxM[r] = 111195.0 * 0.25 * cosL;
    dx100[r] = dxM[r] / 1e5;
  }

  // Reusable level buffers (nLat x nLon)
  const T = new Float32Array(planeSize);
  const u = new Float32Array(planeSize);
  const v = new Float32Array(planeSize);
  const RH = new Float32Array(planeSize);
  const P = new Float32Array(planeSize);
  const spz = new Float32Array(planeSize);
  const Td = new Float32Array(planeSize);
  const Tv = new Float32Array(planeSize);
  const theta = new Float32Array(planeSize);
  const thetaE = new Float32Array(planeSize);
  const thetaV = new Float32Array(planeSize);
  const rMix = new Float32Array(planeSize);
  const qSpec = new Float32Array(planeSize);
  const div = new Float32Array(planeSize);
  const vort = new Float32Array(planeSize);
  const lapZ = new Float32Array(planeSize);
  const gradTd = new Float32Array(planeSize);

  const lvlPlanes = [T, Td, Tv, theta, thetaE, thetaV, RH, rMix, qSpec, u, v, spz, div, vort, lapZ, gradTd];

  for (let z = 0; z < 5; z++) {
    const plKey = LEVEL_KEYS[z];
    const isSfc = z === 0;
    const suf = isSfc ? "sfc" : plKey;

    const srcT = rawFields[`TMP_${suf}`];
    const srcU = rawFields[`UGRD_${suf}`];
    const srcV = rawFields[`VGRD_${suf}`];
    const srcRH = rawFields[`RH_${suf}`];
    const srcSP = isSfc ? rawFields["PRES_sfc"] : null;
    const srcGH = isSfc ? null : rawFields[`HGT_${plKey}`];
    const pConst = LEVELS_PA[z];
    const vSign = mirrorSH ? -1.0 : 1.0;

    // 1. Slice band & compute point-wise thermodynamics
    for (let r = 0; r < nLat; r++) {
      const srcOff = latRows[r] * ni;
      const dstOff = r * nLon;
      for (let c = 0; c < nLon; c++) {
        const idx = dstOff + c;
        const sIdx = srcOff + c;
        const Tv_K = srcT[sIdx];
        const rhFrac = Math.min(Math.max(srcRH[sIdx] / 100.0, 0.001), 1.0);
        const pPa = isSfc ? srcSP[sIdx] : pConst;
        const zVal = isSfc ? (pPa / 100.0) : (srcGH[sIdx] / 10.0);

        T[idx] = Tv_K;
        u[idx] = srcU[sIdx];
        v[idx] = srcV[sIdx] * vSign;
        RH[idx] = rhFrac;
        P[idx] = pPa;
        spz[idx] = zVal;

        const es = E_KNOT * Math.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / Tv_K)));
        const e = rhFrac * es;
        const w = (EPSILON * e) / Math.max(pPa - e, 10.0);
        const q = w / (w + 1.0);
        qSpec[idx] = q;

        const vapHpa = Math.max(((pPa * q) / (0.622 + 0.378 * q)) / 100.0, 1e-4);
        const logTerm = Math.log10(vapHpa / 6.116441);
        const tdK = (240.7263 / ((7.591386 / logTerm) - 1.0)) + 273.15;
        Td[idx] = isFinite(tdK) ? tdK : Tv_K - 20.0;

        const eTd = E_KNOT * Math.exp((LV / RV) * ((1.0 / 273.15) - (1.0 / Td[idx])));
        const rKg = (EPSILON * eTd) / Math.max(pPa - eTd, 10.0);
        Tv[idx] = Tv_K * (1.0 + rKg / EPSILON) / (1.0 + rKg);
        rMix[idx] = rKg * 1000.0;

        const exner = Math.pow(1e5 / Math.max(pPa, 1000.0), KD);
        const th = Tv_K * exner;
        theta[idx] = th;
        thetaV[idx] = Tv[idx] * exner;
        const rhTd = Math.max(Math.exp((LV / RV) * (1.0 / Tv_K - 1.0 / Td[idx])), 1e-4);
        thetaE[idx] = th * Math.pow(rhTd, -rKg * RV / CPD) * Math.exp((LV * rKg) / (CPD * Tv_K));
      }
    }

    // 2. Compute circular-longitude spatial kinematics (div, vort, lap_z, grad_td)
    for (let r = 0; r < nLat; r++) {
      const rUp = r > 0 ? r - 1 : 0;
      const rDn = r < nLat - 1 ? r + 1 : nLat - 1;
      const dySpan = (rUp === r || rDn === r) ? dyM : (2.0 * dyM);
      const dy100Span = (rUp === r || rDn === r) ? dy100 : (2.0 * dy100);
      const inv2dx = 1.0 / (2.0 * dxM[r]);
      const invDx100Sq = 1.0 / (dx100[r] * dx100[r]);
      const invDy100Sq = 1.0 / (dy100 * dy100);
      const inv2dx100 = 1.0 / (2.0 * dx100[r]);

      const rowOff = r * nLon;
      const upOff = rUp * nLon;
      const dnOff = rDn * nLon;

      for (let c = 0; c < nLon; c++) {
        const cW = c === 0 ? nLon - 1 : c - 1;
        const cE = c === nLon - 1 ? 0 : c + 1;
        const idx = rowOff + c;

        const duDx = (u[rowOff + cE] - u[rowOff + cW]) * inv2dx;
        const dvDx = (v[rowOff + cE] - v[rowOff + cW]) * inv2dx;
        // Axis 1 runs North -> South (or Pole -> Equator when SH mirrored), so northward derivative is (up - down) / dySpan
        const dvDy = (v[upOff + c] - v[dnOff + c]) / dySpan;
        const duDy = (u[upOff + c] - u[dnOff + c]) / dySpan;

        div[idx] = (duDx + dvDy) * 1e5;
        vort[idx] = (dvDx - duDy) * 1e5;

        const d2zDx2 = (spz[rowOff + cE] - 2.0 * spz[idx] + spz[rowOff + cW]) * invDx100Sq;
        const d2zDy2 = (r > 0 && r < nLat - 1)
          ? (spz[upOff + c] - 2.0 * spz[idx] + spz[dnOff + c]) * invDy100Sq
          : 0.0;
        lapZ[idx] = d2zDx2 + d2zDy2;

        const dtdDx = (Td[rowOff + cE] - Td[rowOff + cW]) * inv2dx100;
        const dtdDy = (Td[upOff + c] - Td[dnOff + c]) / dy100Span;
        gradTd[idx] = Math.sqrt(dtdDx * dtdDx + dtdDy * dtdDy);
      }
    }

    // 3. Normalize & scatter into (nLon, nLat, 80) C-order tensor
    for (let vIdx = 0; vIdx < 16; vIdx++) {
      const vname = VAR_ORDER_LITE[vIdx];
      const bounds = normParams[`${vname}_${plKey}`];
      const vmax = bounds[0], vmin = bounds[1];
      const invRange = 1.0 / (vmax - vmin);
      const doClip = CLIP_VARS.has(vname);
      const plane = lvlPlanes[vIdx];
      const ch = z * 16 + vIdx;

      for (let r = 0; r < nLat; r++) {
        const rowOff = r * nLon;
        for (let c = 0; c < nLon; c++) {
          let val = (plane[rowOff + c] - vmin) * invRange;
          if (!isFinite(val)) val = 0.0;
          else if (doClip) {
            if (val < -1.5) val = -1.5;
            else if (val > 2.5) val = 2.5;
          }
          out[(c * nLat + r) * 80 + ch] = val;
        }
      }
    }
  }

  return out;
}

/**
 * Build normalized 16-channel (144, 720, 16) Float32Array for `model_9_trop` (36.0N to -35.5S, 0.5 deg).
 * Matches `phase3/tropical_physics.py` bit-for-bit!
 */
export function buildModel9TropicalTensor(rawFields, ni, nj, tropMeta) {
  const H = 144, W = 720;
  const N = H * W;

  const uSfc = new Float32Array(N);
  const vSfc = new Float32Array(N);
  const u850 = new Float32Array(N);
  const v850 = new Float32Array(N);
  const mslp = new Float32Array(N);
  const pwat = new Float32Array(N);
  const w700 = new Float32Array(N);
  const w500 = new Float32Array(N);
  const thetaE850 = new Float32Array(N);

  const srcUSfc = rawFields["UGRD_sfc"];
  const srcVSfc = rawFields["VGRD_sfc"];
  const srcU850 = rawFields["UGRD_850"];
  const srcV850 = rawFields["VGRD_850"];
  const srcT850 = rawFields["TMP_850"];
  const srcRH850 = rawFields["RH_850"];
  const srcMSL = rawFields["PRMSL"];
  const srcPW = rawFields["PWAT"];
  const srcW700 = rawFields["VVEL_700"];
  const srcW500 = rawFields["VVEL_500"];

  // Exact 0.5-deg subsample: lat row 216 (36.0N) .. 502 (-35.5S) step 2; lon col 0..1438 step 2
  for (let r = 0; r < H; r++) {
    const srcRow = (216 + r * 2) * ni;
    const dstRow = r * W;
    for (let c = 0; c < W; c++) {
      const sIdx = srcRow + c * 2;
      const dIdx = dstRow + c;
      uSfc[dIdx] = srcUSfc[sIdx];
      vSfc[dIdx] = srcVSfc[sIdx];
      u850[dIdx] = srcU850[sIdx];
      v850[dIdx] = srcV850[sIdx];
      mslp[dIdx] = srcMSL ? (srcMSL[sIdx] / 100.0) : 1013.25;
      pwat[dIdx] = srcPW ? Math.min(Math.max(srcPW[sIdx], 0.0), 100.0) : 35.0;
      w700[dIdx] = srcW700 ? srcW700[sIdx] : 0.0;
      w500[dIdx] = srcW500 ? srcW500[sIdx] : 0.0;

      // 850 hPa theta_e matching phase3/tropical_physics.py
      const T = srcT850[sIdx];
      const RH = Math.min(Math.max(srcRH850[sIdx], 0.01), 100.0);
      const Tc = T - 273.15;
      const es = E_KNOT * Math.exp((17.67 * Tc) / (Tc + 243.5));
      const e = Math.max((RH / 100.0) * es, 1e-3);
      const rKg = (EPSILON * e) / Math.max(85000.0 - e, 100.0);
      const th = T * Math.pow(100000.0 / 85000.0, KD);
      thetaE850[dIdx] = th * Math.exp((LV * rKg) / (CPD * T));
    }
  }

  // Smooth winds (sigma=1.0) & MSLP (sigma=1.5) before spatial derivatives
  const uSfcS = gaussianSmooth2D(uSfc, H, W, 1.0);
  const vSfcS = gaussianSmooth2D(vSfc, H, W, 1.0);
  const u850S = gaussianSmooth2D(u850, H, W, 1.0);
  const v850S = gaussianSmooth2D(v850, H, W, 1.0);
  const mslpS = gaussianSmooth2D(mslp, H, W, 1.5);

  const divSfc = new Float32Array(N);
  const div850 = new Float32Array(N);
  const vortSfcH = new Float32Array(N);
  const vort850H = new Float32Array(N);
  const lapMslp = new Float32Array(N);
  const duDy850 = new Float32Array(N);
  const sinLat = new Float32Array(N);

  const dy = EARTH_R * 0.5 * DEG2RAD;
  const invDySq = 1.0 / (dy * dy);

  for (let r = 0; r < H; r++) {
    const latDeg = 36.0 - r * 0.5;
    const latRad = latDeg * DEG2RAD;
    const sinL = Math.sin(latRad);
    const hemSign = Math.tanh(latDeg / 3.0);
    const dx = EARTH_R * Math.max(Math.cos(latRad), 0.1) * 0.5 * DEG2RAD;
    const inv2dx = 1.0 / (2.0 * dx);
    const invDxSq = 1.0 / (dx * dx);

    const rUp = r > 0 ? r - 1 : 0;
    const rDn = r < H - 1 ? r + 1 : H - 1;
    const dySpan = (r === 0 || r === H - 1) ? dy : (2.0 * dy);

    const rowOff = r * W;
    const upOff = rUp * W;
    const dnOff = rDn * W;

    for (let c = 0; c < W; c++) {
      const cW = c === 0 ? W - 1 : c - 1;
      const cE = c === W - 1 ? 0 : c + 1;
      const i = rowOff + c;

      const dusDx = (uSfcS[rowOff + cE] - uSfcS[rowOff + cW]) * inv2dx;
      const dvsDy = (vSfcS[upOff + c] - vSfcS[dnOff + c]) / dySpan;
      const dvsDx = (vSfcS[rowOff + cE] - vSfcS[rowOff + cW]) * inv2dx;
      const dusDy = (uSfcS[upOff + c] - uSfcS[dnOff + c]) / dySpan;

      const du8Dx = (u850S[rowOff + cE] - u850S[rowOff + cW]) * inv2dx;
      const dv8Dy = (v850S[upOff + c] - v850S[dnOff + c]) / dySpan;
      const dv8Dx = (v850S[rowOff + cE] - v850S[rowOff + cW]) * inv2dx;
      const du8Dy = (u850S[upOff + c] - u850S[dnOff + c]) / dySpan;

      divSfc[i] = (dusDx + dvsDy) * 1e5;
      div850[i] = (du8Dx + dv8Dy) * 1e5;
      vortSfcH[i] = hemSign * (dvsDx - dusDy) * 1e5;
      vort850H[i] = hemSign * (dv8Dx - du8Dy) * 1e5;
      duDy850[i] = (-hemSign * du8Dy) * 1e5;

      const d2x = (mslpS[rowOff + cE] - 2.0 * mslpS[i] + mslpS[rowOff + cW]) * invDxSq;
      const d2y = (r > 0 && r < H - 1) ? (mslpS[upOff + c] - 2.0 * mslpS[i] + mslpS[dnOff + c]) * invDySq : 0.0;
      lapMslp[i] = (d2x + d2y) * 1e10;
      sinLat[i] = sinL;
    }
  }

  const chNames = tropMeta.channels;
  const bounds = tropMeta.norm_bounds;
  const planes = {
    u_sfc: uSfc, v_sfc: vSfc, u_850: u850, v_850: v850,
    div_sfc: divSfc, div_850: div850, vort_sfc_hem: vortSfcH, vort_850_hem: vort850H,
    mslp, lap_mslp: lapMslp, pwat, vvel_700: w700, vvel_500: w500,
    theta_e_850: thetaE850, du_dy_850: duDy850, sin_lat: sinLat,
  };

  const out = new Float32Array(N * 16);
  for (let ch = 0; ch < 16; ch++) {
    const name = chNames[ch];
    const [vmax, vmin] = bounds[name];
    const invR = 1.0 / (vmax - vmin);
    const arr = planes[name];
    for (let i = 0; i < N; i++) {
      let v = (arr[i] - vmin) * invR;
      if (v < 0.0) v = 0.0;
      else if (v > 1.0) v = 1.0;
      out[i * 16 + ch] = v;
    }
  }
  return out;
}
