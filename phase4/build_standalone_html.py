"""
Phase 4 Standalone Double-Click `file://` HTML Builder (`phase4/build_standalone_html.py`).

Generates `web_app/FrontFinder_Standalone.html` + classic-script payloads in `web_app/standalone_assets/`
so a user can double-click `FrontFinder_Standalone.html` directly from Windows Explorer (`file:///...`)
with ZERO local server, ZERO Python, ZERO internet, and ZERO CORS / ES-Module / Worker errors!

How it bypasses Chromium's `file://` restrictions cleanly & safely:
  1. Uses classic `<script src="...">` tags (never `type="module"` or `fetch()` on local files).
  2. Passes `ort-wasm-simd-threaded.jsep.mjs` via a same-origin `Blob` URL in `ort.env.wasm.wasmPaths.mjs`
     and passes `ort-wasm-simd-threaded.jsep.wasm` directly via `ort.env.wasm.wasmBinary` (in-memory ArrayBuffer).
  3. Passes `model_8_lite_fp16.onnx` (1.28 MB) & `model_9_trop_fp16.onnx` (1.25 MB) directly as in-memory
     `Uint8Array` buffers to `ort.InferenceSession.create(...)`.
  4. Uses single-threaded SIMD WASM (`numThreads = 1`) / WebGPU (no COOP/COEP headers required!) and
     yields cleanly between tiles so the progress bar stays smooth without needing `new Worker()` on `file://`.
  5. Supports native Windows Explorer drag-and-drop / file picker for ANY NOAA GFS `.grib2` file AND
     lazy-loads the optional bundled GFS sample (`demo_grib_payload.js`) on demand via classic `<script>`.
"""

import base64
import json
from pathlib import Path
import re


def strip_es_module_syntax(js_code: str) -> str:
    """Convert our local ES module JS files into clean inline classic-script code."""
    # Remove both single-line and multi-line `import ... from "...";` blocks
    js_code = re.sub(r"(?m)^\s*import\s+[\s\S]*?from\s+[\"'][^\"']+[\"'];?\s*\n?", "", js_code)
    # Strip `export ` keyword prefix
    js_code = re.sub(r"(?m)^(\s*)export\s+(async\s+function|function|const|let|var|class)\b", r"\1\2", js_code)
    return js_code


def build_standalone(repo_root: Path):
    web = repo_root / "web_app"
    assets_dir = web / "standalone_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    ort_dir = web / "vendor" / "ort"
    mod_dir = web / "models"
    data_dir = web / "data"

    # Verify prerequisites
    req_files = [
        ort_dir / "ort.all.min.js",
        ort_dir / "ort-wasm-simd-threaded.jsep.mjs",
        ort_dir / "ort-wasm-simd-threaded.jsep.wasm",
        mod_dir / "model_8_lite_fp16.onnx",
        mod_dir / "model_8_lite_runtime_meta.json",
        mod_dir / "model_9_trop_fp16.onnx",
        mod_dir / "model_9_trop_runtime_meta.json",
        data_dir / "world_geo.json",
    ]
    for f in req_files:
        if not f.is_file():
            raise FileNotFoundError(f"Missing required asset: {f}. Run `python phase4/setup_webapp.py` first.")

    # 1. Pack ONNX Runtime JSEP MJS + WASM payload (supports WebGPU + SIMD WASM on file://!)
    mjs_text = (ort_dir / "ort-wasm-simd-threaded.jsep.mjs").read_text(encoding="utf-8")
    wasm_b64 = base64.b64encode((ort_dir / "ort-wasm-simd-threaded.jsep.wasm").read_bytes()).decode("ascii")
    ort_payload_path = assets_dir / "ort_jsep_payload.js"
    ort_payload_path.write_text(
        f"window.__FF_ORT_MJS = {json.dumps(mjs_text)};\n"
        f"window.__FF_ORT_WASM_B64 = {json.dumps(wasm_b64)};\n",
        encoding="utf-8",
    )
    print(f"Wrote {ort_payload_path.name} ({ort_payload_path.stat().st_size / 1e6:.2f} MB)")

    # 2. Pack World Coastlines + Both Pure-2D FP16 ONNX Models + Runtime Metadata (~3.6 MB!)
    world_geo = (data_dir / "world_geo.json").read_text(encoding="utf-8")
    m8_meta = (mod_dir / "model_8_lite_runtime_meta.json").read_text(encoding="utf-8")
    m9_meta = (mod_dir / "model_9_trop_runtime_meta.json").read_text(encoding="utf-8")
    m8_fp16_b64 = base64.b64encode((mod_dir / "model_8_lite_fp16.onnx").read_bytes()).decode("ascii")
    m9_fp16_b64 = base64.b64encode((mod_dir / "model_9_trop_fp16.onnx").read_bytes()).decode("ascii")
    m8_fp32_p = mod_dir / "model_8_lite_fp32.onnx"
    m9_fp32_p = mod_dir / "model_9_trop_fp32.onnx"

    models_payload_path = assets_dir / "models_payload.js"
    models_payload_path.write_text(
        f"window.__FF_WORLD_GEO = {world_geo};\n"
        f"window.__FF_M8_META = {m8_meta};\n"
        f"window.__FF_M9_META = {m9_meta};\n"
        f"window.__FF_M8_FP16_B64 = {json.dumps(m8_fp16_b64)};\n"
        f"window.__FF_M9_FP16_B64 = {json.dumps(m9_fp16_b64)};\n",
        encoding="utf-8",
    )
    print(f"Wrote {models_payload_path.name} ({models_payload_path.stat().st_size / 1e6:.2f} MB)")

    # Optional FP32 lazy payload for ultra-fast CPU-only WASM mode
    if m8_fp32_p.is_file() and m9_fp32_p.is_file():
        m8_32_b64 = base64.b64encode(m8_fp32_p.read_bytes()).decode("ascii")
        m9_32_b64 = base64.b64encode(m9_fp32_p.read_bytes()).decode("ascii")
        fp32_path = assets_dir / "models_fp32_payload.js"
        fp32_path.write_text(
            f"window.__FF_M8_FP32_B64 = {json.dumps(m8_32_b64)};\n"
            f"window.__FF_M9_FP32_B64 = {json.dumps(m9_32_b64)};\n",
            encoding="utf-8",
        )
        print(f"Wrote {fp32_path.name} ({fp32_path.stat().st_size / 1e6:.2f} MB)")

    # 3. Optional lazy-loaded real GFS sample payload (only loaded if user clicks "Run Bundled GFS Sample")
    sample_grib = data_dir / "sample_gfs_2026120118_29rec.grib2"
    if sample_grib.is_file():
        grib_b64 = base64.b64encode(sample_grib.read_bytes()).decode("ascii")
        demo_path = assets_dir / "demo_grib_payload.js"
        demo_path.write_text(
            f"window.__FF_DEMO_GRIB_B64 = {json.dumps(grib_b64)};\n",
            encoding="utf-8",
        )
        print(f"Wrote {demo_path.name} ({demo_path.stat().st_size / 1e6:.2f} MB, lazy-loaded on click)")

    # 4. Build standalone inline-compatible JS engine + UI
    css_code = (web / "css" / "style.css").read_text(encoding="utf-8")
    grib_js = strip_es_module_syntax((web / "js" / "grib2_decoder.js").read_text(encoding="utf-8"))
    phys_js = strip_es_module_syntax((web / "js" / "meteo_physics.js").read_text(encoding="utf-8"))
    vec_js = strip_es_module_syntax((web / "js" / "front_vectorizer.js").read_text(encoding="utf-8"))
    app_raw = strip_es_module_syntax((web / "js" / "app.js").read_text(encoding="utf-8"))

    # Replace Web Worker + fetch() calls in app.js with direct in-page async runner (100% file:// safe!)
    standalone_engine_js = r"""
// ============================================================================
// Standalone file:// In-Page ONNX Runtime Engine (Zero Server, Zero CORS!)
// ============================================================================
function b64ToUint8Array(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function loadClassicScriptOnce(src) {
  return new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[data-lazy="${src}"]`);
    if (existing) { resolve(); return; }
    const s = document.createElement("script");
    s.src = src;
    s.dataset.lazy = src;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(s);
  });
}

const yieldUI = () => new Promise((r) => setTimeout(r, 0));

const StandaloneEngine = {
  ortReady: false,
  m8Session: null,
  m9Session: null,
  activeBackend: "initializing",
  activePrecision: "fp16",
  m8Meta: null,
  m9Meta: null,
  ortWasmUrl: null,
  ortMjsUrl: null,

  async ensureOrt() {
    if (this.ortReady) return;
    if (!window.ort) throw new Error("onnxruntime-web failed to load from ./vendor/ort/ort.all.min.js");
    const ort = window.ort;
    // Configure single-threaded SIMD + same-origin in-memory Blob URLs for both MJS & WASM (100% file:// safe!)
    const mjsBlob = new Blob([window.__FF_ORT_MJS], { type: "text/javascript" });
    this.ortMjsUrl = URL.createObjectURL(mjsBlob);
    const wasmBytes = b64ToUint8Array(window.__FF_ORT_WASM_B64);
    const wasmBlob = new Blob([wasmBytes], { type: "application/wasm" });
    this.ortWasmUrl = URL.createObjectURL(wasmBlob);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = { mjs: this.ortMjsUrl, wasm: this.ortWasmUrl };
    this.m8Meta = window.__FF_M8_META;
    this.m9Meta = window.__FF_M9_META;
    this.ortReady = true;
  },

  async createSession(modelBytes, preferredBackend) {
    const ort = window.ort;
    const hasWebGPU = preferredBackend !== "wasm" && typeof navigator !== "undefined" && !!navigator.gpu && window.isSecureContext;
    const providers = hasWebGPU ? ["webgpu", "wasm"] : ["wasm"];
    let lastErr = null;
    for (const ep of providers) {
      try {
        const sess = await ort.InferenceSession.create(modelBytes, {
          executionProviders: [ep],
          graphOptimizationLevel: "all",
        });
        return { sess, provider: ep };
      } catch (e) {
        lastErr = e;
        console.warn(`[Standalone] Provider ${ep} failed, trying fallback:`, e?.message || e);
      }
    }
    throw lastErr || new Error("Failed to initialize ONNX Runtime session");
  },

  async init(preferredBackend = "auto", onProgress = null) {
    await this.ensureOrt();
    const hasWebGPU = preferredBackend !== "wasm" && typeof navigator !== "undefined" && !!navigator.gpu && window.isSecureContext;
    const wantWasmOnly = !hasWebGPU;
    if (this.m8Session && this.m9Session && ((wantWasmOnly && this.activeBackend === "wasm") || (!wantWasmOnly && this.activeBackend === "webgpu"))) {
      return { backend: this.activeBackend, precision: this.activePrecision };
    }
    if (onProgress) onProgress(4, "Initializing offline ONNX Runtime (zero-server file:// mode)...");
    await yieldUI();

    let m8Bytes, m9Bytes, prec = "fp16";
    if (wantWasmOnly) {
      try {
        await loadClassicScriptOnce("./standalone_assets/models_fp32_payload.js");
        if (window.__FF_M8_FP32_B64 && window.__FF_M9_FP32_B64) {
          m8Bytes = b64ToUint8Array(window.__FF_M8_FP32_B64);
          m9Bytes = b64ToUint8Array(window.__FF_M9_FP32_B64);
          prec = "fp32";
        }
      } catch (_) {}
    }
    if (!m8Bytes) {
      m8Bytes = b64ToUint8Array(window.__FF_M8_FP16_B64);
      m9Bytes = b64ToUint8Array(window.__FF_M9_FP16_B64);
      prec = "fp16";
    }

    const s8 = await this.createSession(m8Bytes, preferredBackend);
    const s9 = await this.createSession(m9Bytes, preferredBackend);
    this.m8Session = s8.sess;
    this.m9Session = s9.sess;
    this.activeBackend = s8.provider;
    this.activePrecision = prec;
    return { backend: this.activeBackend, precision: this.activePrecision };
  },

  interpLUT(val, xs, ys) {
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
  },

  makeHanning1D(n, floor = 0.05) {
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      w[i] = Math.max(0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (n - 1))), floor);
    }
    return w;
  },

  async inferM8Band(bandTensor, nLon, nLat, stride, onTile) {
    const ort = window.ort;
    const TS = 128, CH = 80, PAD = 64, workLon = nLon + 2 * PAD;
    const lonStarts = [];
    for (let x = 0; x <= workLon - TS; x += stride) lonStarts.push(x);
    if (lonStarts[lonStarts.length - 1] + TS < workLon) lonStarts.push(workLon - TS);
    const latStarts = [];
    for (let y = 0; y <= nLat - TS; y += stride) latStarts.push(y);
    if (latStarts[latStarts.length - 1] + TS < nLat) latStarts.push(nLat - TS);

    const win1 = this.makeHanning1D(TS, 0.05);
    const win2 = new Float32Array(TS * TS);
    for (let x = 0; x < TS; x++) for (let y = 0; y < TS; y++) win2[x * TS + y] = win1[x] * win1[y];

    const probSum = new Float32Array(workLon * nLat * 7);
    const wSum = new Float32Array(workLon * nLat);
    const tileBuf = new Float32Array(TS * TS * CH);
    const inName = this.m8Meta.input_name;
    const outName = this.m8Meta.output_name;
    const totalTiles = lonStarts.length * latStarts.length;
    let done = 0;

    for (const x0 of lonStarts) {
      for (const y0 of latStarts) {
        for (let dx = 0; dx < TS; dx++) {
          let srcLon = (x0 + dx - PAD) % nLon;
          if (srcLon < 0) srcLon += nLon;
          const srcBase = (srcLon * nLat + y0) * CH;
          tileBuf.set(bandTensor.subarray(srcBase, srcBase + TS * CH), dx * TS * CH);
        }
        const tensor = new ort.Tensor("float32", tileBuf, [1, TS, TS, CH]);
        const res = await this.m8Session.run({ [inName]: tensor });
        const pred = res[outName].data;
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
            for (let k = 0; k < 7; k++) probSum[dstCh + k] += pred[pOff + k + 1] * w;
          }
        }
        done++;
        if (onTile) onTile(done, totalTiles);
        if (done % 4 === 0) await yieldUI();
      }
    }

    const out = new Float32Array(nLat * nLon * 7);
    for (let c = 0; c < nLon; c++) {
      const wc = c + PAD;
      for (let r = 0; r < nLat; r++) {
        const sPx = wc * nLat + r;
        const invW = 1.0 / Math.max(wSum[sPx], 1e-6);
        const sCh = sPx * 7;
        const dCh = (r * nLon + c) * 7;
        for (let k = 0; k < 7; k++) out[dCh + k] = probSum[sCh + k] * invW;
      }
    }
    return out;
  },

  async inferM9Trop(tropTensor) {
    const ort = window.ort;
    const H = 144, W = 720, TW = 144, STRIDE = 72, CH = 16;
    const starts = [];
    for (let c0 = 0; c0 < W; c0 += STRIDE) starts.push(c0);
    const w1d = this.makeHanning1D(TW, 0.1);
    const accum = new Float32Array(H * W * 3);
    const wSum = new Float32Array(W);
    const tileBuf = new Float32Array(H * TW * CH);
    const inName = this.m9Meta.input_name;
    const outName = this.m9Meta.output_name;

    for (const c0 of starts) {
      for (let r = 0; r < H; r++) {
        const dstRow = r * TW * CH, srcRow = r * W * CH;
        for (let dc = 0; dc < TW; dc++) {
          const sc = (c0 + dc) % W;
          const sOff = srcRow + sc * CH, dOff = dstRow + dc * CH;
          for (let k = 0; k < CH; k++) tileBuf[dOff + k] = tropTensor[sOff + k];
        }
      }
      const tensor = new ort.Tensor("float32", tileBuf, [1, H, TW, CH]);
      const res = await this.m9Session.run({ [inName]: tensor });
      const pred = res[outName].data;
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
      await yieldUI();
    }
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const invW = 1.0 / Math.max(wSum[c], 1e-6);
        const off = (r * W + c) * 3;
        accum[off] *= invW; accum[off + 1] *= invW; accum[off + 2] *= invW;
      }
    }
    return accum;
  },

  async runAnalysis(fileOrBuf, options, onProgress) {
    const { domain = "global", stride = 96, preferredBackend = "auto" } = options;
    const eng = await this.init(preferredBackend, onProgress);
    const tTotal0 = performance.now();

    onProgress(8, "Decoding GRIB2 records locally in browser...");
    await yieldUI();
    const tDec0 = performance.now();
    const parsed = await parseGfsGrib2File(fileOrBuf, (p) => {
      onProgress(8 + Math.round(p.pct * 0.17), `Decoding GRIB2: ${p.decodedMsgs}/29 (${p.lastKey})...`);
    });
    const decodeMs = performance.now() - tDec0;
    const { fields, meta } = parsed;
    if (!meta || !fields["TMP_850"] || !fields["UGRD_850"] || !fields["PRES_sfc"]) {
      throw new Error(`GRIB2 file is missing required GFS synoptic fields (found ${Object.keys(fields).length} records).`);
    }
    const ni = meta.ni, nj = meta.nj;

    onProgress(28, "Deriving 16 tropical channels & running model_9_trop...");
    await yieldUI();
    const tTrop0 = performance.now();
    const tropTensor = buildModel9TropicalTensor(fields, ni, nj, this.m9Meta);
    const tTropInf0 = performance.now();
    const tropRaw = await this.inferM9Trop(tropTensor);
    const tropMs = performance.now() - tTrop0;
    const tropInfMs = performance.now() - tTropInf0;

    const nhRows = [], shRows = [];
    for (let r = 0; r < nj; r++) {
      const lat = 90.0 - r * 0.25;
      if (lat >= -8.0) nhRows.push(r);
      if (lat <= 8.0) shRows.push(r);
    }
    const shRowsMirrored = shRows.slice().reverse();

    onProgress(36, "Deriving 80-channel NH physics stack...");
    await yieldUI();
    const tM8Prep0 = performance.now();
    const nhTensor = buildModel8LiteBandTensor(fields, ni, nj, nhRows, false, this.m8Meta.normalization_parameters);
    let m8PrepMs = performance.now() - tM8Prep0;

    const tM8Inf0 = performance.now();
    const nhProbs = await this.inferM8Band(nhTensor, ni, nhRows.length, stride, (d, tot) => {
      const span = domain === "global" ? 28 : 54;
      onProgress(40 + Math.round((d / tot) * span), `Running model_8_lite NH (${eng.backend.toUpperCase()}): tile ${d}/${tot}...`);
    });
    let m8InfMs = performance.now() - tM8Inf0;

    let shProbs = null;
    if (domain === "global") {
      onProgress(70, "Deriving Coriolis-mirrored SH physics stack (lat[::-1], v -> -v)...");
      await yieldUI();
      const tSh0 = performance.now();
      const shTensor = buildModel8LiteBandTensor(fields, ni, nj, shRowsMirrored, true, this.m8Meta.normalization_parameters);
      m8PrepMs += performance.now() - tSh0;

      const tShInf0 = performance.now();
      const shMirrored = await this.inferM8Band(shTensor, ni, shRowsMirrored.length, stride, (d, tot) => {
        onProgress(72 + Math.round((d / tot) * 24), `Running model_8_lite SH (${eng.backend.toUpperCase()}): tile ${d}/${tot}...`);
      });
      m8InfMs += performance.now() - tShInf0;

      shProbs = new Float32Array(shMirrored.length);
      const rowLen = ni * 7;
      for (let r = 0; r < shRows.length; r++) {
        const srcOff = (shRows.length - 1 - r) * rowLen;
        shProbs.set(shMirrored.subarray(srcOff, srcOff + rowLen), r * rowLen);
      }
    }

    onProgress(97, "Synthesizing 9 global boundaries & applying isotonic calibration...");
    await yieldUI();
    const outH = 361, outW = 720, outN = outH * outW;
    const rawMaps = {}, calMaps = {};
    for (const k of ALL_BOUNDARIES) {
      rawMaps[k] = new Float32Array(outN);
      calMaps[k] = new Float32Array(outN);
    }

    const nhRowMap = new Int32Array(nj).fill(-1); nhRows.forEach((origR, i) => { nhRowMap[origR] = i; });
    const shRowMap = new Int32Array(nj).fill(-1); shRows.forEach((origR, i) => { shRowMap[origR] = i; });
    const m8Luts = this.m8Meta.calibration_luts?.full || {};
    const m9Luts = this.m9Meta.isotonic_luts || {};
    const calVal = (v, curve) => (curve ? this.interpLUT(v, curve.x, curve.y) : v);

    for (let r2 = 0; r2 < outH; r2++) {
      const origR = r2 * 2;
      const lat = 90.0 - r2 * 0.5;
      const absLat = Math.abs(lat);
      const polarGate = Math.min(Math.max((83.0 - absLat) / 4.0, 0.0), 1.0);
      const extratropGate = Math.min(Math.max((absLat - 5.0) / 6.0, 0.0), 1.0) * polarGate;
      const trofGate = Math.min(Math.max((absLat - 3.0) / 4.0, 0.0), 1.0) * polarGate;
      const wNH = domain === "global"
        ? Math.min(Math.max(0.5 * (1.0 + Math.sin(Math.PI * Math.min(Math.max(lat, -4.0), 4.0) / 8.0)), 0.0), 1.0)
        : (lat >= -8.0 ? 1.0 : 0.0);

      const iNH = nhRowMap[origR], iSH = shProbs ? shRowMap[origR] : -1;
      const tRow = r2 - 108, inTrop = tRow >= 0 && tRow < 144;
      const tropEdgeW = inTrop ? Math.min(Math.max((36.0 - absLat) / 3.0, 0.0), 1.0) : 0.0;
      const dstRowOff = r2 * outW;

      for (let c2 = 0; c2 < outW; c2++) {
        const origC = c2 * 2, dstIdx = dstRowOff + c2;
        const m8P = [0, 0, 0, 0, 0, 0, 0];
        if (iNH >= 0 && wNH > 0) {
          const off = (iNH * ni + origC) * 7;
          for (let k = 0; k < 7; k++) m8P[k] += nhProbs[off + k] * wNH;
        }
        if (iSH >= 0 && wNH < 1) {
          const off = (iSH * ni + origC) * 7, wSH = 1.0 - wNH;
          for (let k = 0; k < 7; k++) m8P[k] += shProbs[off + k] * wSH;
        }
        for (const [idx, code] of [[0, "CF"], [1, "WF"], [2, "SF"], [3, "OF"], [6, "DL"]]) {
          rawMaps[code][dstIdx] = m8P[idx] * extratropGate;
          calMaps[code][dstIdx] = calVal(m8P[idx], m8Luts[code]?.["250 km"]) * extratropGate;
        }
        rawMaps["TROF"][dstIdx] = m8P[4] * trofGate;
        calMaps["TROF"][dstIdx] = calVal(m8P[4], m8Luts["TROF"]?.["250 km"]) * trofGate;

        if (inTrop) {
          const tOff = (tRow * 720 + c2) * 3;
          rawMaps["ITCZ"][dstIdx] = tropRaw[tOff] * tropEdgeW;
          calMaps["ITCZ"][dstIdx] = calVal(tropRaw[tOff], m9Luts["ITCZ"]) * tropEdgeW;
          rawMaps["MT"][dstIdx]   = tropRaw[tOff + 1] * tropEdgeW;
          calMaps["MT"][dstIdx]   = calVal(tropRaw[tOff + 1], m9Luts["MT"]) * tropEdgeW;
          rawMaps["TT"][dstIdx]   = tropRaw[tOff + 2] * tropEdgeW;
          calMaps["TT"][dstIdx]   = calVal(tropRaw[tOff + 2], m9Luts["TT"]) * tropEdgeW;
        }
      }
    }

    const mslp1 = new Float32Array(181 * 360);
    const srcMSL = fields["PRMSL"];
    for (let r = 0; r < 181; r++) {
      const sr = Math.min(r * 4, nj - 1) * ni;
      for (let c = 0; c < 360; c++) mslp1[r * 360 + c] = srcMSL ? (srcMSL[sr + c * 4] / 100.0) : 1013.25;
    }
    const pwat05 = new Float32Array(outN);
    const srcPW = fields["PWAT"];
    if (srcPW) {
      for (let r = 0; r < outH; r++) {
        const sr = Math.min(r * 2, nj - 1) * ni;
        for (let c = 0; c < outW; c++) pwat05[r * outW + c] = srcPW[sr + c * 2];
      }
    }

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

    return {
      meta,
      telemetry: {
        backend: this.activeBackend,
        domain,
        stride,
        recordsDecoded: parsed.decodedMsgs,
        recordsScanned: parsed.scannedMsgs,
        decodeMs: Math.round(decodeMs),
        m8PrepMs: Math.round(m8PrepMs),
        m8InferMs: Math.round(m8InfMs),
        m9TotalMs: Math.round(tropMs),
        m9InferMs: Math.round(tropInfMs),
        totalMs: Math.round(performance.now() - tTotal0),
      },
      gridH: outH,
      gridW: outW,
      rawMaps,
      calMaps,
      mslp1,
      pwat05,
      symFields,
    };
  },
};
"""

    # Replace worker hooks in app.js with direct StandaloneEngine calls
    app_standalone = app_raw
    # Remove worker creation & message handler
    app_standalone = re.sub(
        r"// --- Web Worker Setup ---[\s\S]*?function setProgress",
        "function setProgress",
        app_standalone,
        count=1,
    )
    # Replace handleFiles & demoBtn handler cleanly up to Time Slider listeners
    app_standalone = re.sub(
        r"function handleFiles\(fileList\)\s*\{[\s\S]*?(?=\n// Time Slider)",
        r"""async function handleFiles(fileList) {
  const arr = Array.from(fileList || []).slice(0, MAX_FRAMES);
  if (arr.length === 0) return;
  stopPlayback();
  setBusy(true);
  try {
    for (let i = 0; i < arr.length; i++) {
      const f = arr[i];
      const prefix = arr.length > 1 ? `[File ${i + 1}/${arr.length}] ` : "";
      setProgress(2, `${prefix}Reading ${f.name} (${(f.size / 1e6).toFixed(1)} MB)...`);
      const res = await StandaloneEngine.runAnalysis(
        f,
        getRunOptions(),
        (pct, txt) => setProgress(pct, prefix + txt)
      );
      const isGpu = res.telemetry.backend === "webgpu";
      backendPill.textContent = `Engine: ${res.telemetry.backend.toUpperCase()} (${StandaloneEngine.activePrecision.toUpperCase()})`;
      backendPill.className = `pill ${isGpu ? "pill-gpu" : "pill-wasm"}`;
      onAnalysisResult(res);
    }
  } catch (err) {
    console.error(err);
    setProgress(0, `Error: ${err.message || err}`);
    alert(`FrontFinder Offline Engine Error:\n${err.message || err}`);
  } finally {
    setBusy(false);
  }
}

browseBtn.addEventListener("click", () => { fileInput.value = ""; fileInput.click(); });
fileInput.addEventListener("change", (e) => handleFiles(e.target.files));
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) handleFiles(e.dataTransfer.files);
});

clearFramesBtn.addEventListener("click", () => {
  stopPlayback();
  state.frames = [];
  state.activeIdx = -1;
  progressWrap.classList.add("hidden");
  syncActiveFrameUI();
  renderMap();
});

demoBtn.addEventListener("click", async () => {
  stopPlayback();
  setBusy(true);
  setProgress(1, "Loading bundled real NOAA GFS 2026-12-01 18Z sample (file:// offline)...");
  try {
    await loadClassicScriptOnce("./standalone_assets/demo_grib_payload.js");
    if (!window.__FF_DEMO_GRIB_B64) throw new Error("Bundled GFS sample payload not found in ./standalone_assets/demo_grib_payload.js");
    const gribBytes = b64ToUint8Array(window.__FF_DEMO_GRIB_B64);
    const res = await StandaloneEngine.runAnalysis(gribBytes, getRunOptions(), setProgress);
    const isGpu = res.telemetry.backend === "webgpu";
    backendPill.textContent = `Engine: ${res.telemetry.backend.toUpperCase()} (${StandaloneEngine.activePrecision.toUpperCase()})`;
    backendPill.className = `pill ${isGpu ? "pill-gpu" : "pill-wasm"}`;
    onAnalysisResult(res);
  } catch (err) {
    console.error(err);
    setProgress(0, `Error: ${err.message || err}`);
    alert(`FrontFinder Offline Engine Error:\n${err.message || err}`);
  } finally {
    setBusy(false);
  }
});
""",
        app_standalone,
        count=1,
    )
    # Replace boot() to use window.__FF_WORLD_GEO & StandaloneEngine.init()
    app_standalone = re.sub(
        r"// --- Startup ---[\s\S]*$",
        r"""// --- Startup (Zero-Server file:// Direct Boot!) ---
async function boot() {
  initLayerUI();
  state.geo = window.__FF_WORLD_GEO;
  renderMap();
  try {
    const info = await StandaloneEngine.init(backendSelect.value, setProgress);
    const isGpu = info.backend === "webgpu";
    backendPill.textContent = `Engine: ${info.backend.toUpperCase()} (${info.precision.toUpperCase()})`;
    backendPill.className = `pill ${isGpu ? "pill-gpu" : "pill-wasm"}`;
    progressWrap.classList.add("hidden");
  } catch (err) {
    console.error(err);
    backendPill.textContent = "Engine Error";
    setProgress(0, `Init Error: ${err.message || err}`);
  }
}
boot();
""",
        app_standalone,
        count=1,
    )

    # Extract body markup from index.html
    html_src = (web / "index.html").read_text(encoding="utf-8")
    body_match = re.search(r"<body>([\s\S]*?)<script", html_src)
    body_inner = body_match.group(1) if body_match else ""
    body_inner = body_inner.replace("Offline Browser v5", "Standalone file:// v5")

    standalone_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FrontFinder AI — Standalone Double-Click Offline Analyzer</title>
  <style>
{css_code}
  </style>
</head>
<body>
{body_inner}
  <!-- Classic scripts (zero CORS on file:// when double-clicked from Windows Explorer!) -->
  <script src="./vendor/ort/ort.all.min.js"></script>
  <script src="./standalone_assets/ort_jsep_payload.js"></script>
  <script src="./standalone_assets/models_payload.js"></script>
  <script>
(function() {{
"use strict";
{grib_js}

{phys_js}

{vec_js}

{standalone_engine_js}

{app_standalone}
}})();
  </script>
</body>
</html>
"""

    out_html = web / "FrontFinder_Standalone.html"
    out_html.write_text(standalone_html, encoding="utf-8")
    print(f"\nBuilt standalone double-click HTML: {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    print("Double-click `web_app/FrontFinder_Standalone.html` directly from Windows Explorer (no server required!)")


if __name__ == "__main__":
    build_standalone(Path(__file__).resolve().parent.parent)
