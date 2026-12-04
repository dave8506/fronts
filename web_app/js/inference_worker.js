/**
 * FrontFinder AI — Zero-Server Offline Web Worker Inference Engine
 *
 * Runs completely inside the browser using vendored `onnxruntime-web`:
 *   - Automatically prefers WebGPU (`webgpu`), falling back seamlessly to SIMD WASM (`wasm`).
 *   - Decodes real NOAA GFS `.grib2` files via pure-JS Template 5.0/5.2/5.3 decoder (zero server!).
 *   - Runs BOTH pure-Conv2D ONNX models:
 *       1. `model_8_lite_fp16.onnx` (~1.3 MB, Coriolis-equivariant NH + SH, CF/WF/SF/OF/TROF/DL/TT)
 *       2. `model_9_trop_fp16.onnx` (1.25 MB, continuous 36S-36N, ITCZ/NETWC + Monsoonal Trough + TT)
 *   - Applies embedded JSON piecewise-linear isotonic calibration LUTs.
 *   - Downsamples output probability maps cleanly to 0.5° (361 x 720) for instant interactive
 *     client-side re-thresholding, heatmap rendering, and GeoJSON export!
 */

import * as ort from "../vendor/ort/ort.all.min.mjs";
import { parseGfsGrib2File } from "./grib2_decoder.js";
import { buildModel8LiteBandTensor, buildModel9TropicalTensor } from "./meteo_physics.js";

let ortConfigured = false;
let m8Session = null;
let m9Session = null;
let m8Meta = null;
let m9Meta = null;
let activeBackend = "initializing";

async function ensureOrtLoaded() {
  if (ortConfigured) return ort;
  ort.env.wasm.wasmPaths = new URL("../vendor/ort/", self.location.href).href;
  ort.env.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 4, 4);
  ort.env.wasm.simd = true;
  ortConfigured = true;
  return ort;
}

async function createSessionWithFallback(modelUrl, preferredBackend) {
  const providers = preferredBackend === "wasm"
    ? ["wasm"]
    : (typeof navigator !== "undefined" && "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"]);

  for (const ep of providers) {
    try {
      const sess = await ort.InferenceSession.create(modelUrl, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });
      return { sess, provider: ep };
    } catch (err) {
      console.warn(`[FrontFinder Worker] Provider '${ep}' unavailable for ${modelUrl}, trying fallback:`, err?.message || err);
    }
  }
  throw new Error(`Failed to initialize ONNX Runtime session for ${modelUrl}`);
}

async function initModels(preferredBackend = "auto") {
  await ensureOrtLoaded();
  if (m8Session && m9Session && preferredBackend === activeBackend) return;

  postMessage({ type: "progress", phase: "init", pct: 5, text: "Loading bundled pure-2D ONNX models (~2.6 MB total)..." });
  const [r8, r9] = await Promise.all([
    fetch("../models/model_8_lite_runtime_meta.json").then((r) => r.json()),
    fetch("../models/model_9_trop_runtime_meta.json").then((r) => r.json()),
  ]);
  m8Meta = r8;
  m9Meta = r9;

  // Use FP32 on WASM (fast native f32 SIMD) and FP16 on WebGPU (or FP16 if only FP16 bundled)
  const wantWebGPU = preferredBackend !== "wasm" && typeof navigator !== "undefined" && "gpu" in navigator;
  const m8File = wantWebGPU ? "../models/model_8_lite_fp16.onnx" : "../models/model_8_lite_fp32.onnx";
  const m9File = wantWebGPU ? "../models/model_9_trop_fp16.onnx" : "../models/model_9_trop_fp32.onnx";

  // Check if fp32 is bundled; fallback to fp16 cleanly
  async function pickUrl(primary, fallback) {
    try {
      const h = await fetch(primary, { method: "HEAD" });
      if (h.ok) return primary;
    } catch (_) {}
    return fallback;
  }

  const u8 = await pickUrl(m8File, "../models/model_8_lite_fp16.onnx");
  const u9 = await pickUrl(m9File, "../models/model_9_trop_fp16.onnx");

  const s8 = await createSessionWithFallback(u8, preferredBackend);
  const s9 = await createSessionWithFallback(u9, preferredBackend);
  m8Session = s8.sess;
  m9Session = s9.sess;
  activeBackend = s8.provider;

  postMessage({
    type: "ready",
    backend: activeBackend,
    m8Model: u8.split("/").pop(),
    m9Model: u9.split("/").pop(),
  });
}

function interpLUT(val, xs, ys) {
  const n = xs.length;
  if (val <= xs[0]) return ys[0];
  if (val >= xs[n - 1]) return ys[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= val) lo = mid;
    else hi = mid;
  }
  const t = (val - xs[lo]) / Math.max(xs[hi] - xs[lo], 1e-9);
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

function makeHanning1D(n, floor = 0.05) {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const h = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (n - 1)));
    w[i] = Math.max(h, floor);
  }
  return w;
}

/**
 * Circular-longitude Hanning-blended 2D inference for model_8_lite over (nLon, nLat, 80).
 * Returns Float32Array (nLat, nLon, 7) excluding BG class 0.
 */
async function inferModel8LiteBand(bandTensor, nLon, nLat, stride = 96, onTile = null) {
  const TS = 128;
  const CH = 80;
  const PAD = 64;
  const workLon = nLon + 2 * PAD;

  // Build tile coordinates with circular wrap along lon
  const lonStarts = [];
  for (let x = 0; x <= workLon - TS; x += stride) lonStarts.push(x);
  if (lonStarts[lonStarts.length - 1] + TS < workLon) lonStarts.push(workLon - TS);

  const latStarts = [];
  for (let y = 0; y <= nLat - TS; y += stride) latStarts.push(y);
  if (latStarts[latStarts.length - 1] + TS < nLat) latStarts.push(nLat - TS);

  const win1 = makeHanning1D(TS, 0.05);
  const win2 = new Float32Array(TS * TS);
  for (let x = 0; x < TS; x++) {
    for (let y = 0; y < TS; y++) {
      win2[x * TS + y] = win1[x] * win1[y];
    }
  }

  const probSum = new Float32Array(workLon * nLat * 7);
  const wSum = new Float32Array(workLon * nLat);
  const tileBuf = new Float32Array(TS * TS * CH);
  const inName = m8Meta.input_name;
  const outName = m8Meta.output_name;

  const totalTiles = lonStarts.length * latStarts.length;
  let doneTiles = 0;

  for (const x0 of lonStarts) {
    for (const y0 of latStarts) {
      // Extract (TS, TS, 80) tile with circular wrap on lon
      for (let dx = 0; dx < TS; dx++) {
        let srcLon = (x0 + dx - PAD) % nLon;
        if (srcLon < 0) srcLon += nLon;
        const srcBase = (srcLon * nLat + y0) * CH;
        const dstBase = (dx * TS) * CH;
        tileBuf.set(bandTensor.subarray(srcBase, srcBase + TS * CH), dstBase);
      }

      const tensor = new ort.Tensor("float32", tileBuf, [1, TS, TS, CH]);
      const res = await m8Session.run({ [inName]: tensor });
      const pred = res[outName].data; // (1, 128, 128, 8)
      tensor.dispose?.();
      res[outName].dispose?.();

      for (let dx = 0; dx < TS; dx++) {
        const wx = x0 + dx;
        for (let dy = 0; dy < TS; dy++) {
          const wy = y0 + dy;
          const w = win2[dx * TS + dy];
          const pOff = (dx * TS + dy) * 8;
          const dstPx = wx * nLat + wy;
          wSum[dstPx] += w;
          const dstCh = dstPx * 7;
          for (let k = 0; k < 7; k++) {
            probSum[dstCh + k] += pred[pOff + k + 1] * w;
          }
        }
      }

      doneTiles++;
      if (onTile) onTile(doneTiles, totalTiles);
    }
  }

  // Crop padding and transpose to (nLat, nLon, 7)
  const out = new Float32Array(nLat * nLon * 7);
  for (let c = 0; c < nLon; c++) {
    const wc = c + PAD;
    for (let r = 0; r < nLat; r++) {
      const sPx = wc * nLat + r;
      const invW = 1.0 / Math.max(wSum[sPx], 1e-6);
      const sCh = sPx * 7;
      const dCh = (r * nLon + c) * 7;
      for (let k = 0; k < 7; k++) {
        out[dCh + k] = probSum[sCh + k] * invW;
      }
    }
  }
  return out;
}

/**
 * Circular 1D Hanning-blended tropical inference for `model_9_trop` over (144, 720, 16).
 * Returns Float32Array (144, 720, 3) for [ITCZ, MT, TT].
 */
async function inferModel9Tropical(tropTensor) {
  const H = 144, W = 720, TW = 144, STRIDE = 72, CH = 16;
  const starts = [];
  for (let c0 = 0; c0 < W; c0 += STRIDE) starts.push(c0);

  const w1d = makeHanning1D(TW, 0.1);
  const accum = new Float32Array(H * W * 3);
  const wSum = new Float32Array(W);
  const tileBuf = new Float32Array(H * TW * CH);
  const inName = m9Meta.input_name;
  const outName = m9Meta.output_name;

  for (const c0 of starts) {
    for (let r = 0; r < H; r++) {
      const dstRow = r * TW * CH;
      const srcRow = r * W * CH;
      for (let dc = 0; dc < TW; dc++) {
        const sc = (c0 + dc) % W;
        const sOff = srcRow + sc * CH;
        const dOff = dstRow + dc * CH;
        for (let k = 0; k < CH; k++) tileBuf[dOff + k] = tropTensor[sOff + k];
      }
    }

    const tensor = new ort.Tensor("float32", tileBuf, [1, H, TW, CH]);
    const res = await m9Session.run({ [inName]: tensor });
    const pred = res[outName].data; // (1, 144, 144, 4)
    tensor.dispose?.();
    res[outName].dispose?.();

    for (let dc = 0; dc < TW; dc++) {
      const sc = (c0 + dc) % W;
      const w = w1d[dc];
      wSum[sc] += w;
      for (let r = 0; r < H; r++) {
        const pOff = (r * TW + dc) * 4;
        const dOff = (r * W + sc) * 3;
        accum[dOff]     += pred[pOff + 1] * w;
        accum[dOff + 1] += pred[pOff + 2] * w;
        accum[dOff + 2] += pred[pOff + 3] * w;
      }
    }
  }

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const invW = 1.0 / Math.max(wSum[c], 1e-6);
      const off = (r * W + c) * 3;
      accum[off] *= invW;
      accum[off + 1] *= invW;
      accum[off + 2] *= invW;
    }
  }
  return accum;
}

/**
 * Full end-to-end client-side pipeline: GRIB2 -> 16-var + 16-trop physics -> Dual ONNX -> 9-Boundary Synthesis.
 */
async function runFullAnalysis(fileOrBuf, options = {}) {
  const { domain = "global", stride = 96, preferredBackend = "auto" } = options;
  await initModels(preferredBackend);

  const tTotal0 = performance.now();

  // 1. Decode GRIB2 (or load pre-decoded demo snapshot)
  postMessage({ type: "progress", phase: "decode", pct: 8, text: "Decoding GRIB2 records locally in browser..." });
  const tDec0 = performance.now();
  const parsed = await parseGfsGrib2File(fileOrBuf, (p) => {
    postMessage({
      type: "progress",
      phase: "decode",
      pct: 8 + Math.round(p.pct * 0.17),
      text: `Decoding GRIB2: ${p.decodedMsgs}/29 records (${p.lastKey})...`,
    });
  });
  const decodeMs = performance.now() - tDec0;

  const { fields, meta } = parsed;
  if (!meta || !fields["TMP_850"] || !fields["UGRD_850"] || !fields["PRES_sfc"]) {
    throw new Error(`GRIB2 file is missing required GFS synoptic fields (found ${Object.keys(fields).length} records).`);
  }
  const ni = meta.ni, nj = meta.nj;

  // 2. Run model_9_trop (36N to -35.5S at 0.5 deg -> 144 x 720) — takes < 0.4 s!
  postMessage({ type: "progress", phase: "tropical", pct: 28, text: "Deriving 16 tropical physics channels (PWAT, VVEL, shear)..." });
  const tTrop0 = performance.now();
  const tropTensor = buildModel9TropicalTensor(fields, ni, nj, m9Meta);
  const tTropInf0 = performance.now();
  postMessage({ type: "progress", phase: "tropical", pct: 32, text: `Running model_9_trop (${activeBackend.toUpperCase()}) across 36°S–36°N...` });
  const tropRaw = await inferModel9Tropical(tropTensor); // (144, 720, 3) [ITCZ, MT, TT]
  const tropMs = performance.now() - tTrop0;
  const tropInfMs = performance.now() - tTropInf0;

  // 3. Run model_8_lite (Global NH + Coriolis-mirrored SH, OR NH-only fast mode)
  const nhRows = [];
  for (let r = 0; r < nj; r++) {
    const lat = 90.0 - r * 0.25;
    if (lat >= -8.0) nhRows.push(r);
  }
  const shRows = [];
  for (let r = 0; r < nj; r++) {
    const lat = 90.0 - r * 0.25;
    if (lat <= 8.0) shRows.push(r);
  }
  const shRowsMirrored = shRows.slice().reverse();

  const tM8Prep0 = performance.now();
  postMessage({ type: "progress", phase: "m8_nh", pct: 36, text: "Deriving 80-channel NH physics stack..." });
  const nhTensor = buildModel8LiteBandTensor(fields, ni, nj, nhRows, false, m8Meta.normalization_parameters);
  let m8PrepMs = performance.now() - tM8Prep0;

  const tM8Inf0 = performance.now();
  const nhProbs = await inferModel8LiteBand(nhTensor, ni, nhRows.length, stride, (d, tot) => {
    const span = domain === "global" ? 28 : 54;
    postMessage({
      type: "progress",
      phase: "m8_nh",
      pct: 40 + Math.round((d / tot) * span),
      text: `Running model_8_lite NH (${activeBackend.toUpperCase()}): tile ${d}/${tot}...`,
    });
  });
  let m8InfMs = performance.now() - tM8Inf0;

  let shProbs = null;
  if (domain === "global") {
    const tShPrep0 = performance.now();
    postMessage({ type: "progress", phase: "m8_sh", pct: 70, text: "Deriving Coriolis-mirrored SH physics stack (lat[::-1], v → -v)..." });
    const shTensor = buildModel8LiteBandTensor(fields, ni, nj, shRowsMirrored, true, m8Meta.normalization_parameters);
    m8PrepMs += performance.now() - tShPrep0;

    const tShInf0 = performance.now();
    const shMirrored = await inferModel8LiteBand(shTensor, ni, shRowsMirrored.length, stride, (d, tot) => {
      postMessage({
        type: "progress",
        phase: "m8_sh",
        pct: 72 + Math.round((d / tot) * 24),
        text: `Running model_8_lite SH (${activeBackend.toUpperCase()}): tile ${d}/${tot}...`,
      });
    });
    m8InfMs += performance.now() - tShInf0;

    // Flip SH probabilities back to descending latitude order (+8N -> -90S)
    shProbs = new Float32Array(shMirrored.length);
    const rowLen = ni * 7;
    for (let r = 0; r < shRows.length; r++) {
      const srcOff = (shRows.length - 1 - r) * rowLen;
      shProbs.set(shMirrored.subarray(srcOff, srcOff + rowLen), r * rowLen);
    }
  }

  // 4. Synthesize all 9 boundaries onto crisp 0.5° global grid (361 x 720) + Isotonic Calibration!
  postMessage({ type: "progress", phase: "synth", pct: 97, text: "Synthesizing 9 global boundaries & applying isotonic calibration..." });
  const outH = 361, outW = 720;
  const outN = outH * outW;

  const rawMaps = {};
  const calMaps = {};
  const ALL9 = ["CF", "WF", "SF", "OF", "TROF", "DL", "TT", "ITCZ", "MT"];
  for (const k of ALL9) {
    rawMaps[k] = new Float32Array(outN);
    calMaps[k] = new Float32Array(outN);
  }

  // Build row lookups for NH and SH
  const nhRowMap = new Int32Array(nj).fill(-1);
  nhRows.forEach((origR, i) => { nhRowMap[origR] = i; });
  const shRowMap = new Int32Array(nj).fill(-1);
  shRows.forEach((origR, i) => { shRowMap[origR] = i; });

  const m8Keys = m8Meta.front_keys; // ["CF","WF","SF","OF","TROF","TT","DL"]
  const m8Luts = m8Meta.calibration_luts?.full || {};
  const m9Luts = m9Meta.isotonic_luts || {};

  // Helper to apply isotonic LUT safely
  const calVal = (v, curve) => (curve ? interpLUT(v, curve.x, curve.y) : v);

  for (let r2 = 0; r2 < outH; r2++) {
    const origR = r2 * 2; // 0.5° row on 0.25° grid (0..720)
    const lat = 90.0 - r2 * 0.5;
    const absLat = Math.abs(lat);
    const polarGate = Math.min(Math.max((83.0 - absLat) / 4.0, 0.0), 1.0);
    const extratropGate = Math.min(Math.max((absLat - 5.0) / 6.0, 0.0), 1.0) * polarGate;
    const trofGate = Math.min(Math.max((absLat - 3.0) / 4.0, 0.0), 1.0) * polarGate;
    const wNH = domain === "global"
      ? Math.min(Math.max(0.5 * (1.0 + Math.sin(Math.PI * Math.min(Math.max(lat, -4.0), 4.0) / 8.0)), 0.0), 1.0)
      : (lat >= -8.0 ? 1.0 : 0.0);

    const iNH = nhRowMap[origR];
    const iSH = shProbs ? shRowMap[origR] : -1;

    // Tropical row index (36.0N -> r2 = 108; -35.5S -> r2 = 251)
    const tRow = r2 - 108;
    const inTrop = tRow >= 0 && tRow < 144;
    const tropEdgeW = inTrop ? Math.min(Math.max((36.0 - absLat) / 3.0, 0.0), 1.0) : 0.0;
    const inNHTrop = lat >= 0.0 && lat <= 30.0;

    const dstRowOff = r2 * outW;
    for (let c2 = 0; c2 < outW; c2++) {
      const origC = c2 * 2;
      const dstIdx = dstRowOff + c2;

      // Blend model_8_lite NH & SH
      const m8P = [0, 0, 0, 0, 0, 0, 0];
      if (iNH >= 0 && wNH > 0) {
        const off = (iNH * ni + origC) * 7;
        for (let k = 0; k < 7; k++) m8P[k] += nhProbs[off + k] * wNH;
      }
      if (iSH >= 0 && wNH < 1) {
        const off = (iSH * ni + origC) * 7;
        const wSH = 1.0 - wNH;
        for (let k = 0; k < 7; k++) m8P[k] += shProbs[off + k] * wSH;
      }

      // CF=0, WF=1, SF=2, OF=3, TROF=4, TT=5, DL=6
      for (const [idx, code] of [[0, "CF"], [1, "WF"], [2, "SF"], [3, "OF"], [6, "DL"]]) {
        const rv = m8P[idx] * extratropGate;
        rawMaps[code][dstIdx] = rv;
        calMaps[code][dstIdx] = calVal(m8P[idx], m8Luts[code]?.["250 km"]) * extratropGate;
      }
      rawMaps["TROF"][dstIdx] = m8P[4] * trofGate;
      calMaps["TROF"][dstIdx] = calVal(m8P[4], m8Luts["TROF"]?.["250 km"]) * trofGate;

      let itczR = 0, mtR = 0, ttTropR = 0;
      let itczC = 0, mtC = 0, ttTropC = 0;
      if (inTrop) {
        const tOff = (tRow * 720 + c2) * 3;
        itczR = tropRaw[tOff] * tropEdgeW;
        mtR = tropRaw[tOff + 1] * tropEdgeW;
        ttTropR = tropRaw[tOff + 2] * tropEdgeW;
        itczC = calVal(tropRaw[tOff], m9Luts["ITCZ"]) * tropEdgeW;
        mtC = calVal(tropRaw[tOff + 1], m9Luts["MT"]) * tropEdgeW;
        ttTropC = calVal(tropRaw[tOff + 2], m9Luts["TT"]) * tropEdgeW;
      }

      rawMaps["ITCZ"][dstIdx] = itczR;
      calMaps["ITCZ"][dstIdx] = itczC;
      rawMaps["MT"][dstIdx] = mtR;
      calMaps["MT"][dstIdx] = mtC;

      // Use dedicated model_9_trop for global TT (0.416 NOAA human CSI, clean low-FAR waves)
      rawMaps["TT"][dstIdx] = ttTropR;
      calMaps["TT"][dstIdx] = ttTropC;
    }
  }

  // Extract 1.0° MSLP (181 x 360) for smooth isobars + 0.5° PWAT (361 x 720) for moisture overlay
  const mslp1 = new Float32Array(181 * 360);
  const srcMSL = fields["PRMSL"];
  for (let r = 0; r < 181; r++) {
    const sr = Math.min(r * 4, nj - 1) * ni;
    for (let c = 0; c < 360; c++) {
      mslp1[r * 360 + c] = srcMSL ? (srcMSL[sr + c * 4] / 100.0) : 1013.25;
    }
  }
  const pwat05 = new Float32Array(outN);
  const srcPW = fields["PWAT"];
  if (srcPW) {
    for (let r = 0; r < outH; r++) {
      const sr = Math.min(r * 2, nj - 1) * ni;
      for (let c = 0; c < outW; c++) {
        pwat05[r * outW + c] = srcPW[sr + c * 2];
      }
    }
  }

  // Extract compact 0.5° (361 x 720) fields for NOAA physical front orientation & H/L/C/A centers
  const sub05 = (arr, scale = 1.0, fallback = 0.0) => {
    const dst = new Float32Array(outN);
    if (!arr) { dst.fill(fallback); return dst; }
    for (let r = 0; r < outH; r++) {
      const sr = Math.min(r * 2, nj - 1) * ni;
      const dr = r * outW;
      for (let c = 0; c < outW; c++) dst[dr + c] = arr[sr + c * 2] * scale;
    }
    return dst;
  };
  const mslp05 = sub05(fields["PRMSL"], 0.01, 1013.25);
  const sp05 = sub05(fields["PRES_sfc"], 0.01, 1013.25);
  const T850 = sub05(fields["TMP_850"], 1.0, 280.0);
  const Tsfc = sub05(fields["TMP_sfc"], 1.0, 285.0);
  const rh850 = sub05(fields["RH_850"], 0.01, 0.5);
  const rhSfc = sub05(fields["RH_sfc"], 0.01, 0.5);
  const u850 = sub05(fields["UGRD_850"], 1.0, 0.0);
  const v850 = sub05(fields["VGRD_850"], 1.0, 0.0);
  const usfc = sub05(fields["UGRD_sfc"], 1.0, 0.0);
  const vsfc = sub05(fields["VGRD_sfc"], 1.0, 0.0);
  const TdSfc = new Float32Array(outN);
  const thetaE850 = new Float32Array(outN);
  const wspdSfc = new Float32Array(outN);
  for (let i = 0; i < outN; i++) {
    const tcS = Tsfc[i] - 273.15;
    const esS = 6.112 * Math.exp((17.67 * tcS) / (tcS + 243.5));
    const eS = Math.max(1e-4, Math.min(1.0, Math.max(0.01, rhSfc[i])) * esS);
    const lnr = Math.log(eS / 6.112);
    TdSfc[i] = (243.5 * lnr) / (17.67 - lnr) + 273.15;

    const tc8 = T850[i] - 273.15;
    const es8 = 6.112 * Math.exp((17.67 * tc8) / (tc8 + 243.5));
    const e8 = Math.max(1e-4, Math.min(1.0, Math.max(0.01, rh850[i])) * es8);
    const r8 = (0.622 * e8) / Math.max(850.0 - e8, 10.0);
    thetaE850[i] = T850[i] * Math.pow(1000.0 / 850.0, 0.2854) * Math.exp((2.501e6 * r8) / (1005.7 * T850[i]));
    wspdSfc[i] = Math.hypot(usfc[i], vsfc[i]);
  }
  const symFields = { mslp05, sp05, T850, Tsfc, TdSfc, thetaE850, u850, v850, usfc, vsfc, wspdSfc };

  const totalMs = performance.now() - tTotal0;
  const telemetry = {
    backend: activeBackend,
    domain,
    stride,
    recordsDecoded: parsed.decodedMsgs,
    recordsScanned: parsed.scannedMsgs,
    decodeMs: Math.round(decodeMs),
    m8PrepMs: Math.round(m8PrepMs),
    m8InferMs: Math.round(m8InfMs),
    m9TotalMs: Math.round(tropMs),
    m9InferMs: Math.round(tropInfMs),
    totalMs: Math.round(totalMs),
  };

  // Transfer underlying ArrayBuffers zero-copy back to main thread!
  const transfer = [
    mslp1.buffer, pwat05.buffer,
    mslp05.buffer, sp05.buffer, T850.buffer, Tsfc.buffer, TdSfc.buffer,
    thetaE850.buffer, u850.buffer, v850.buffer, usfc.buffer, vsfc.buffer, wspdSfc.buffer,
  ];
  for (const k of ALL9) {
    transfer.push(rawMaps[k].buffer, calMaps[k].buffer);
  }

  postMessage({
    type: "result",
    meta,
    telemetry,
    gridH: outH,
    gridW: outW,
    rawMaps,
    calMaps,
    mslp1,
    pwat05,
    symFields,
  }, transfer);
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      await initModels(msg.preferredBackend || "auto");
    } else if (msg.type === "analyze_grib2") {
      await runFullAnalysis(msg.file, msg.options || {});
    } else if (msg.type === "analyze_url") {
      postMessage({ type: "progress", phase: "fetch", pct: 2, text: `Loading bundled real GFS GRIB2 sample (${msg.label || ""})...` });
      const r = await fetch(msg.url);
      if (!r.ok) throw new Error(`Could not fetch sample file (${r.status})`);
      const buf = await r.arrayBuffer();
      await runFullAnalysis(buf, msg.options || {});
    }
  } catch (err) {
    console.error("[FrontFinder Worker Error]", err);
    postMessage({ type: "error", message: err?.message || String(err) });
  }
};
