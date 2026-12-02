/**
 * FrontFinder AI — Zero-Server Offline Interactive Synoptic Browser Application
 */

import {
  ALL_BOUNDARIES,
  BOUNDARY_STYLE,
  DEFAULT_THRESHOLDS,
  extractIsobarSegments,
  vectorizeAll9Boundaries,
} from "./front_vectorizer.js";

// --- App State ---
const state = {
  geo: null,
  result: null,        // Worker result: { meta, telemetry, gridH, gridW, rawMaps, calMaps, mslp1, pwat05 }
  polylines: {},
  geojson: null,
  isobars: [],
  pwatOffscreen: null,
  heatOffscreen: null,
  visibleLayers: Object.fromEntries(ALL_BOUNDARIES.map((k) => [k, true])),
  thresholdOffset: 0.0,
  theme: "dark",
  heatmapClass: "none",
  showIsobars: true,
  showPwat: false,
  showBorders: true,
  // Interactive camera (equirectangular PlateCarree, lon in [-180, 180] or wrapped seamlessly)
  view: { centerLon: 0, centerLat: 10, zoom: 1.0 },
  dragging: false,
  dragStart: null,
};

const PRESETS = {
  global:    { centerLon: 0,    centerLat: 8,   zoom: 1.0 },
  conus:     { centerLon: -96,  centerLat: 37,  zoom: 4.1 },
  europe:    { centerLon: 4,    centerLat: 50,  zoom: 4.0 },
  tropical:  { centerLon: 180,  centerLat: 0,   zoom: 1.35 },
  australia: { centerLon: 138,  centerLat: -26, zoom: 3.4 },
};

// --- DOM References ---
const canvas = document.getElementById("mapCanvas");
const ctx = canvas.getContext("2d");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const demoBtn = document.getElementById("demoBtn");
const domainSelect = document.getElementById("domainSelect");
const backendSelect = document.getElementById("backendSelect");
const strideSelect = document.getElementById("strideSelect");
const themeSelect = document.getElementById("themeSelect");
const progressWrap = document.getElementById("progressWrap");
const progressText = document.getElementById("progressText");
const progressPct = document.getElementById("progressPct");
const progressFill = document.getElementById("progressFill");
const backendPill = document.getElementById("backendPill");
const layerList = document.getElementById("layerList");
const mapLegend = document.getElementById("mapLegend");
const cursorHud = document.getElementById("cursorHud");
const thrOffsetSlider = document.getElementById("thrOffsetSlider");
const thrOffsetVal = document.getElementById("thrOffsetVal");
const chkIsobars = document.getElementById("chkIsobars");
const chkPwat = document.getElementById("chkPwat");
const chkBorders = document.getElementById("chkBorders");
const heatmapSelect = document.getElementById("heatmapSelect");
const exportGeoBtn = document.getElementById("exportGeoBtn");
const exportPngBtn = document.getElementById("exportPngBtn");

// --- Web Worker Setup ---
const worker = new Worker("./js/inference_worker.js?v=4c", { type: "module" });

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "ready") {
    const isGpu = msg.backend === "webgpu";
    backendPill.textContent = `Engine: ${msg.backend.toUpperCase()} (${msg.m8Model.includes("fp16") ? "FP16" : "FP32"})`;
    backendPill.className = `pill ${isGpu ? "pill-gpu" : "pill-wasm"}`;
  } else if (msg.type === "progress") {
    setProgress(msg.pct, msg.text);
  } else if (msg.type === "result") {
    onAnalysisResult(msg);
  } else if (msg.type === "error") {
    setProgress(0, `Error: ${msg.message}`);
    setBusy(false);
    alert(`FrontFinder Offline Engine Error:\n${msg.message}`);
  }
};

function setProgress(pct, text) {
  progressWrap.classList.remove("hidden");
  progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  progressText.textContent = text;
  progressPct.textContent = `${Math.round(pct)}%`;
}

function setBusy(busy) {
  browseBtn.disabled = busy;
  demoBtn.disabled = busy;
}

// --- Build UI Layer Checkboxes & Legend ---
function initLayerUI() {
  layerList.innerHTML = "";
  mapLegend.innerHTML = "";

  for (const code of ALL_BOUNDARIES) {
    const st = BOUNDARY_STYLE[code];
    const row = document.createElement("div");
    row.className = "layer-item";
    const dashCss = st.dash.length ? `repeating-linear-gradient(90deg, ${st.color} 0 6px, transparent 6px 9px)` : st.color;
    row.innerHTML = `
      <label class="layer-left">
        <input type="checkbox" data-code="${code}" checked />
        <span class="swatch" style="background:${dashCss}"></span>
        <span><strong>${code}</strong> · ${st.name}</span>
      </label>
      <span class="layer-count" id="cnt_${code}">0</span>
    `;
    row.querySelector("input").addEventListener("change", (e) => {
      state.visibleLayers[code] = e.target.checked;
      renderMap();
    });
    layerList.appendChild(row);

    const leg = document.createElement("span");
    leg.className = "leg-item";
    leg.innerHTML = `<span class="swatch" style="width:14px;height:3px;background:${dashCss}"></span>${code}`;
    mapLegend.appendChild(leg);
  }
}

// --- Coordinate Projection (Seamless Wrapped Equirectangular PlateCarree) ---
function getScale() {
  const rect = canvas.getBoundingClientRect();
  return Math.min(rect.width / 360.0, rect.height / 172.0) * state.view.zoom;
}

function lonLatToScreen(lonDeg, latDeg, wrapRefLon = state.view.centerLon) {
  const rect = canvas.getBoundingClientRect();
  const scale = getScale();
  let dLon = lonDeg - wrapRefLon;
  while (dLon > 180) dLon -= 360;
  while (dLon < -180) dLon += 360;
  const x = rect.width * 0.5 + dLon * scale;
  const y = rect.height * 0.5 - (latDeg - state.view.centerLat) * scale;
  return [x, y];
}

function screenToLonLat(sx, sy) {
  const rect = canvas.getBoundingClientRect();
  const scale = getScale();
  let lon = state.view.centerLon + (sx - rect.width * 0.5) / scale;
  lon = ((lon + 180) % 360 + 360) % 360 - 180;
  const lat = state.view.centerLat - (sy - rect.height * 0.5) / scale;
  return [lon, lat];
}

// --- Offscreen Raster Helpers (PWAT & Probability Heatmap) ---
function buildRasterCanvas(data, H, W, colorFn) {
  const off = document.createElement("canvas");
  off.width = W;
  off.height = H;
  const octx = off.getContext("2d");
  const img = octx.createImageData(W, H);
  const px = img.data;
  for (let i = 0; i < H * W; i++) {
    const [r, g, b, a] = colorFn(data[i]);
    const o = i * 4;
    px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = a;
  }
  octx.putImageData(img, 0, 0);
  return off;
}

function rebuildHeatmapCanvas() {
  if (!state.result || state.heatmapClass === "none") {
    state.heatOffscreen = null;
    return;
  }
  const { calMaps, gridH, gridW } = state.result;
  const arr = calMaps[state.heatmapClass];
  const hex = BOUNDARY_STYLE[state.heatmapClass].color;
  const R = parseInt(hex.slice(1, 3), 16);
  const G = parseInt(hex.slice(3, 5), 16);
  const B = parseInt(hex.slice(5, 7), 16);
  state.heatOffscreen = buildRasterCanvas(arr, gridH, gridW, (v) => {
    if (v < 0.08) return [0, 0, 0, 0];
    const alpha = Math.min(210, Math.round(v * 235));
    return [R, G, B, alpha];
  });
}

function drawWrappedRaster(offCanvas, alpha = 1.0) {
  if (!offCanvas) return;
  const rect = canvas.getBoundingClientRect();
  const scale = getScale();
  const worldW = 360 * scale;
  const worldH = 180 * scale;
  const yTop = rect.height * 0.5 - (90 - state.view.centerLat) * scale;

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.imageSmoothingEnabled = true;
  // Draw 3 wrapped copies (-360, 0, +360) in lon [0..360] space so panning/180-centering is seamless!
  for (const shift of [-360, 0, 360]) {
    const xLeft = rect.width * 0.5 + (shift - state.view.centerLon) * scale;
    if (xLeft + worldW < -10 || xLeft > rect.width + 10) continue;
    ctx.drawImage(offCanvas, xLeft, yTop, worldW, worldH);
  }
  ctx.restore();
}

// --- Vectorize Polylines on Current Thresholds ---
function recomputeVectors() {
  if (!state.result) return;
  const { rawMaps, calMaps, gridH, gridW, meta } = state.result;
  const thrs = {};
  for (const k of ALL_BOUNDARIES) {
    thrs[k] = Math.min(0.92, Math.max(0.10, DEFAULT_THRESHOLDS[k] + state.thresholdOffset));
  }
  const vec = vectorizeAll9Boundaries(rawMaps, calMaps, gridH, gridW, 90.0, 0.5, 0.5, thrs, meta);
  state.polylines = vec.polylines;
  state.geojson = vec.geojson;

  let totalFeats = 0;
  for (const k of ALL_BOUNDARIES) {
    const n = state.polylines[k]?.length || 0;
    totalFeats += n;
    const el = document.getElementById(`cnt_${k}`);
    if (el) el.textContent = String(n);
  }
  document.getElementById("statCount").textContent = `${totalFeats} lines`;
  renderMap();
}

function onAnalysisResult(msg) {
  state.result = msg;
  setProgress(100, `Complete! (${(msg.telemetry.totalMs / 1000).toFixed(1)}s on ${msg.telemetry.backend.toUpperCase()})`);
  setBusy(false);

  // Telemetry stats
  const t = msg.telemetry;
  const refShort = msg.meta?.refTime ? msg.meta.refTime.replace("T", " ").slice(0, 16) : "GFS";
  document.getElementById("statCycle").textContent = `${refShort} F${String(msg.meta?.fhr ?? 0).padStart(3, "0")}`;
  document.getElementById("statDecode").textContent = `${(t.decodeMs / 1000).toFixed(2)}s (${t.recordsDecoded} rec)`;
  document.getElementById("statM8").textContent = `${(t.m8InferMs / 1000).toFixed(2)}s`;
  document.getElementById("statM9").textContent = `${t.m9InferMs} ms`;
  document.getElementById("statTotal").textContent = `${(t.totalMs / 1000).toFixed(2)}s`;

  // Precompute 4 hPa MSLP isobars & PWAT raster
  state.isobars = extractIsobarSegments(msg.mslp1, 181, 360, 90, 1.0, 1.0, 4);
  state.pwatOffscreen = buildRasterCanvas(msg.pwat05, msg.gridH, msg.gridW, (v) => {
    if (v < 22) return [0, 0, 0, 0];
    const f = Math.min(1, (v - 22) / 48);
    // Smooth cyan-teal-indigo PWAT ramp
    const r = Math.round(14 + (1 - f) * 30);
    const g = Math.round(165 - f * 85);
    const b = Math.round(215 + f * 35);
    const a = Math.round(35 + f * 125);
    return [r, g, b, a];
  });
  rebuildHeatmapCanvas();
  recomputeVectors();

  exportGeoBtn.disabled = false;
  exportPngBtn.disabled = false;
}

// --- Main Map Renderer ---
function renderMap() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const isDark = state.theme === "dark";
  ctx.fillStyle = isDark ? "#0a1628" : "#e8f1f8";
  ctx.fillRect(0, 0, rect.width, rect.height);

  const scale = getScale();

  // Helper to draw multi-copy wrapped lon/lat ring or line
  const drawGeoLines = (lines, stroke, fill, lw) => {
    for (const shift of [-360, 0, 360]) {
      ctx.beginPath();
      for (const pts of lines) {
        if (pts.length < 2) continue;
        let started = false;
        let prevLon = null;
        for (let i = 0; i < pts.length; i++) {
          const lon = pts[i][0] + shift;
          const lat = pts[i][1];
          const x = rect.width * 0.5 + (lon - state.view.centerLon) * scale;
          const y = rect.height * 0.5 - (lat - state.view.centerLat) * scale;
          if (!started || (prevLon !== null && Math.abs(lon - prevLon) > 120)) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
          prevLon = lon;
        }
      }
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
    }
  };

  // 1. Land polygons
  if (state.geo) {
    drawGeoLines(state.geo.land, null, isDark ? "#17253d" : "#f3f4f6", 0);
  }

  // 2. PWAT shading & Probability Heatmap rasters
  if (state.showPwat && state.pwatOffscreen) drawWrappedRaster(state.pwatOffscreen, 0.85);
  if (state.heatmapClass !== "none" && state.heatOffscreen) drawWrappedRaster(state.heatOffscreen, 0.72);

  // 3. Graticule & Equator & Prime Meridian
  if (state.showBorders) {
    ctx.save();
    ctx.strokeStyle = isDark ? "rgba(148, 163, 184, 0.14)" : "rgba(100, 116, 139, 0.22)";
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    for (let lat = -60; lat <= 60; lat += 30) {
      const y = rect.height * 0.5 - (lat - state.view.centerLat) * scale;
      ctx.moveTo(0, y); ctx.lineTo(rect.width, y);
    }
    for (let lon = -360; lon <= 540; lon += 30) {
      const x = rect.width * 0.5 + (lon - state.view.centerLon) * scale;
      if (x >= 0 && x <= rect.width) { ctx.moveTo(x, 0); ctx.lineTo(x, rect.height); }
    }
    ctx.stroke();

    // Equator dashed
    ctx.strokeStyle = isDark ? "rgba(56, 189, 248, 0.28)" : "rgba(30, 41, 59, 0.32)";
    ctx.setLineDash([5, 5]);
    const yEq = rect.height * 0.5 - (0 - state.view.centerLat) * scale;
    ctx.beginPath(); ctx.moveTo(0, yEq); ctx.lineTo(rect.width, yEq); ctx.stroke();
    ctx.restore();
  }

  // 4. Coastlines & country borders
  if (state.geo) {
    if (state.showBorders) {
      drawGeoLines(state.geo.borders, isDark ? "rgba(148, 163, 184, 0.22)" : "rgba(107, 114, 128, 0.35)", null, 0.7);
    }
    drawGeoLines(state.geo.coastlines, isDark ? "#64748b" : "#374151", null, 1.0);
  }

  // 5. 4 hPa MSLP Isobars
  if (state.showIsobars && state.isobars.length > 0) {
    ctx.save();
    ctx.strokeStyle = isDark ? "rgba(203, 213, 225, 0.32)" : "rgba(71, 85, 105, 0.55)";
    ctx.lineWidth = 0.85;
    for (const shift of [-360, 0, 360]) {
      ctx.beginPath();
      for (const iso of state.isobars) {
        for (const s of iso.segs) {
          const x0 = rect.width * 0.5 + (s[0] + shift - state.view.centerLon) * scale;
          const y0 = rect.height * 0.5 - (s[1] - state.view.centerLat) * scale;
          const x1 = rect.width * 0.5 + (s[2] + shift - state.view.centerLon) * scale;
          const y1 = rect.height * 0.5 - (s[3] - state.view.centerLat) * scale;
          if (Math.max(x0, x1) < -5 || Math.min(x0, x1) > rect.width + 5) continue;
          ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
        }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // 6. All 9 Synoptic & Tropical Boundaries (with crisp contrast halo!)
  for (const code of ALL_BOUNDARIES) {
    if (!state.visibleLayers[code]) continue;
    const lines = state.polylines[code];
    if (!lines || lines.length === 0) continue;
    const st = BOUNDARY_STYLE[code];
    const lw = st.width * Math.min(1.35, Math.max(0.9, Math.sqrt(state.view.zoom * 0.7)));

    for (const shift of [-360, 0, 360]) {
      // Build path once per shift
      const trace = () => {
        ctx.beginPath();
        for (const pts of lines) {
          let prevLon = null;
          for (let i = 0; i < pts.length; i++) {
            const lon = pts[i][0] + shift;
            const lat = pts[i][1];
            const x = rect.width * 0.5 + (lon - state.view.centerLon) * scale;
            const y = rect.height * 0.5 - (lat - state.view.centerLat) * scale;
            if (i === 0 || Math.abs(lon - prevLon) > 120) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
            prevLon = lon;
          }
        }
      };

      // Halo stroke
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.setLineDash(st.dash);
      ctx.strokeStyle = isDark ? "rgba(7, 13, 25, 0.85)" : "rgba(255, 255, 255, 0.90)";
      ctx.lineWidth = lw + 2.4;
      trace();
      ctx.stroke();

      // Foreground colored line
      ctx.strokeStyle = st.color;
      ctx.lineWidth = lw;
      trace();
      ctx.stroke();
      ctx.restore();
    }
  }
}

// --- Interactive Pan, Zoom & Cursor Probe ---
canvas.addEventListener("mousedown", (e) => {
  state.dragging = true;
  state.dragStart = { x: e.clientX, y: e.clientY, lon: state.view.centerLon, lat: state.view.centerLat };
});
window.addEventListener("mouseup", () => { state.dragging = false; });
window.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  if (state.dragging && state.dragStart) {
    const scale = getScale();
    const dx = e.clientX - state.dragStart.x;
    const dy = e.clientY - state.dragStart.y;
    state.view.centerLon = state.dragStart.lon - dx / scale;
    state.view.centerLat = Math.max(-75, Math.min(75, state.dragStart.lat + dy / scale));
    renderMap();
    return;
  }
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  if (sx < 0 || sy < 0 || sx > rect.width || sy > rect.height) return;
  const [lon, lat] = screenToLonLat(sx, sy);
  if (Math.abs(lat) > 90) return;

  if (!state.result) {
    cursorHud.textContent = `Cursor: ${lat.toFixed(1)}°, ${lon.toFixed(1)}° | Drop a GFS .grib2 file or click Run Bundled GFS Sample`;
    return;
  }
  const lon360 = ((lon % 360) + 360) % 360;
  const r2 = Math.max(0, Math.min(360, Math.round((90 - lat) / 0.5)));
  const c2 = Math.round(lon360 / 0.5) % 720;
  const idx = r2 * 720 + c2;
  const r1 = Math.max(0, Math.min(180, Math.round(90 - lat)));
  const c1 = Math.round(lon360) % 360;
  const mslp = state.result.mslp1[r1 * 360 + c1];
  const pwat = state.result.pwat05[idx];

  const probs = ALL_BOUNDARIES
    .map((k) => [k, state.result.calMaps[k][idx]])
    .filter(([, v]) => v >= 0.10)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`)
    .join(" · ");

  cursorHud.textContent = `${lat >= 0 ? lat.toFixed(1) + "°N" : (-lat).toFixed(1) + "°S"}, ${lon >= 0 ? lon.toFixed(1) + "°E" : (-lon).toFixed(1) + "°W"} | MSLP: ${mslp.toFixed(1)} hPa | PWAT: ${pwat.toFixed(0)} mm${probs ? " | " + probs : ""}`;
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.22 : 1 / 1.22;
  state.view.zoom = Math.max(0.85, Math.min(12.0, state.view.zoom * factor));
  renderMap();
}, { passive: false });

// --- Controls & File Handlers ---
function getRunOptions() {
  return {
    domain: domainSelect.value,
    preferredBackend: backendSelect.value,
    stride: Number(strideSelect.value),
  };
}

function handleFile(file) {
  if (!file) return;
  setBusy(true);
  setProgress(2, `Reading ${file.name} (${(file.size / 1e6).toFixed(1)} MB)...`);
  worker.postMessage({ type: "analyze_grib2", file, options: getRunOptions() });
}

browseBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});

demoBtn.addEventListener("click", () => {
  setBusy(true);
  setProgress(1, "Loading bundled real NOAA GFS 2026-12-01 18Z GRIB2 sample...");
  worker.postMessage({
    type: "analyze_url",
    url: "../data/sample_gfs_2026120118_29rec.grib2",
    label: "GFS 2026-12-01 18Z F000, 27 MB",
    options: getRunOptions(),
  });
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const p = PRESETS[btn.dataset.preset];
    state.view = { ...p };
    renderMap();
  });
});

document.getElementById("zoomInBtn").addEventListener("click", () => {
  state.view.zoom = Math.min(12, state.view.zoom * 1.35); renderMap();
});
document.getElementById("zoomOutBtn").addEventListener("click", () => {
  state.view.zoom = Math.max(0.85, state.view.zoom / 1.35); renderMap();
});
document.getElementById("resetViewBtn").addEventListener("click", () => {
  state.view = { ...PRESETS.global }; renderMap();
});

document.getElementById("allOnBtn").addEventListener("click", () => {
  ALL_BOUNDARIES.forEach((k) => { state.visibleLayers[k] = true; });
  layerList.querySelectorAll("input").forEach((i) => { i.checked = true; });
  renderMap();
});
document.getElementById("allOffBtn").addEventListener("click", () => {
  ALL_BOUNDARIES.forEach((k) => { state.visibleLayers[k] = false; });
  layerList.querySelectorAll("input").forEach((i) => { i.checked = false; });
  renderMap();
});

thrOffsetSlider.addEventListener("input", () => {
  state.thresholdOffset = Number(thrOffsetSlider.value);
  thrOffsetVal.textContent = (state.thresholdOffset >= 0 ? "+" : "") + state.thresholdOffset.toFixed(2);
  recomputeVectors();
});
chkIsobars.addEventListener("change", () => { state.showIsobars = chkIsobars.checked; renderMap(); });
chkPwat.addEventListener("change", () => { state.showPwat = chkPwat.checked; renderMap(); });
chkBorders.addEventListener("change", () => { state.showBorders = chkBorders.checked; renderMap(); });
themeSelect.addEventListener("change", () => { state.theme = themeSelect.value; renderMap(); });
heatmapSelect.addEventListener("change", () => {
  state.heatmapClass = heatmapSelect.value;
  rebuildHeatmapCanvas();
  renderMap();
});

exportGeoBtn.addEventListener("click", () => {
  if (!state.geojson) return;
  const blob = new Blob([JSON.stringify(state.geojson, null, 2)], { type: "application/geo+json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `frontfinder_offline_9boundary_${(state.result?.meta?.refTime || "gfs").replace(/[:T]/g, "_")}.geojson`;
  a.click();
});

exportPngBtn.addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = `frontfinder_offline_map_${(state.result?.meta?.refTime || "gfs").replace(/[:T]/g, "_")}.png`;
  a.click();
});

window.addEventListener("resize", renderMap);

// --- Startup ---
async function boot() {
  initLayerUI();
  state.geo = await fetch("./data/world_geo.json").then((r) => r.json());
  renderMap();
  worker.postMessage({ type: "init", preferredBackend: backendSelect.value });
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
}
boot();
