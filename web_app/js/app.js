/**
 * FrontFinder AI — Zero-Server Offline Interactive Synoptic Browser Application
 *
 * Features:
 *   - Up to 4 simultaneous GRIB2 forecast timestamps with Prev/Next/Play-Pause & Time Slider
 *   - UTC Model Run / Forecast Hour / Valid Time HUD on map + baked into PNG, GeoJSON & KML exports
 *   - 7 Regional Presets: Global, CONUS, C/S America, Europe (0°), Middle East, Tropical Belt, Australia/SH
 *   - RFC 7946 GeoJSON, styled Google Earth KML (colors + legend + timestamp), and Briefing-Ready PNG export
 */

import {
  ALL_BOUNDARIES,
  BOUNDARY_STYLE,
  DEFAULT_THRESHOLDS,
  buildKmlFromGeoJson,
  detectPressureCenters,
  extractIsobarSegments,
  filterCentersForZoom,
  formatGfsTimestamps,
  orientPolylinesPhysically,
  vectorizeAll9Boundaries,
} from "./front_vectorizer.js";

const MAX_FRAMES = 4;

// --- App State ---
const state = {
  geo: null,
  frames: [],          // Array of up to 4 processed frame objects, sorted chronologically by validMs
  activeIdx: -1,
  playTimer: null,
  fileQueue: [],       // Pending files for sequential worker processing
  queueTotal: 0,
  queueDone: 0,
  visibleLayers: Object.fromEntries(ALL_BOUNDARIES.map((k) => [k, true])),
  thresholdOffset: 0.0,
  theme: "dark",
  heatmapClass: "none",
  showNoaaSymbology: true,
  showPressureCenters: true,
  showIsobars: true,
  showPwat: false,
  showBorders: true,
  view: { centerLon: 0, centerLat: 8, zoom: 1.0 },
  dragging: false,
  dragStart: null,
};

const PRESETS = {
  global:    { centerLon: 0,    centerLat: 8,   zoom: 1.0 },
  conus:     { centerLon: -96,  centerLat: 37,  zoom: 4.1 },
  americas:  { centerLon: -74,  centerLat: -10, zoom: 2.25 },
  europe:    { centerLon: 4,    centerLat: 50,  zoom: 4.0 },
  mideast:   { centerLon: 48,   centerLat: 26,  zoom: 4.0 },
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
const clearFramesBtn = document.getElementById("clearFramesBtn");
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
const timeHud = document.getElementById("timeHud");
const timeNavBar = document.getElementById("timeNavBar");
const prevFrameBtn = document.getElementById("prevFrameBtn");
const playFrameBtn = document.getElementById("playFrameBtn");
const nextFrameBtn = document.getElementById("nextFrameBtn");
const timeSlider = document.getElementById("timeSlider");
const timeTicks = document.getElementById("timeTicks");
const frameCounter = document.getElementById("frameCounter");
const thrOffsetSlider = document.getElementById("thrOffsetSlider");
const thrOffsetVal = document.getElementById("thrOffsetVal");
const chkNoaaSymbology = document.getElementById("chkNoaaSymbology");
const chkPressureCenters = document.getElementById("chkPressureCenters");
const chkIsobars = document.getElementById("chkIsobars");
const chkPwat = document.getElementById("chkPwat");
const chkBorders = document.getElementById("chkBorders");
const heatmapSelect = document.getElementById("heatmapSelect");
const exportGeoBtn = document.getElementById("exportGeoBtn");
const exportKmlBtn = document.getElementById("exportKmlBtn");
const exportPngBtn = document.getElementById("exportPngBtn");

function getActiveFrame() {
  return state.activeIdx >= 0 && state.activeIdx < state.frames.length ? state.frames[state.activeIdx] : null;
}

// --- Web Worker Setup ---
const worker = new Worker("./js/inference_worker.js?v=4d", { type: "module" });

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "ready") {
    const isGpu = msg.backend === "webgpu";
    backendPill.textContent = `Engine: ${msg.backend.toUpperCase()} (${msg.m8Model.includes("fp16") ? "FP16" : "FP32"})`;
    backendPill.className = `pill ${isGpu ? "pill-gpu" : "pill-wasm"}`;
  } else if (msg.type === "progress") {
    const prefix = state.queueTotal > 1 ? `[File ${state.queueDone + 1}/${state.queueTotal}] ` : "";
    setProgress(msg.pct, prefix + msg.text);
  } else if (msg.type === "result") {
    onAnalysisResult(msg);
    state.queueDone++;
    if (state.fileQueue.length > 0) {
      const nextFile = state.fileQueue.shift();
      worker.postMessage({ type: "analyze_grib2", file: nextFile, options: getRunOptions() });
    } else {
      state.queueTotal = 0;
      state.queueDone = 0;
      setBusy(false);
    }
  } else if (msg.type === "error") {
    state.fileQueue = [];
    state.queueTotal = 0;
    state.queueDone = 0;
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

// --- Miniature SVG Swatches for NOAA Symbology in Sidebar & Map Legend ---
function buildNoaaSvgSwatch(code, w = 26, h = 14) {
  const st = BOUNDARY_STYLE[code];
  const cy = h * 0.55;
  if (code === "CF") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy}" x2="${w - 1}" y2="${cy}" stroke="#2563EB" stroke-width="2"/><polygon points="${w * 0.5 - 3.5},${cy} ${w * 0.5},${cy - 5.2} ${w * 0.5 + 3.5},${cy}" fill="#2563EB"/></svg>`;
  }
  if (code === "WF") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy}" x2="${w - 1}" y2="${cy}" stroke="#EF4444" stroke-width="2"/><path d="M ${w * 0.5 - 3.6} ${cy} A 3.6 3.6 0 0 1 ${w * 0.5 + 3.6} ${cy} Z" fill="#EF4444"/></svg>`;
  }
  if (code === "SF") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy}" x2="${w * 0.5}" y2="${cy}" stroke="#2563EB" stroke-width="2"/><line x1="${w * 0.5}" y1="${cy}" x2="${w - 1}" y2="${cy}" stroke="#EF4444" stroke-width="2"/><polygon points="${w * 0.25 - 3},${cy} ${w * 0.25},${cy - 4.5} ${w * 0.25 + 3},${cy}" fill="#2563EB"/><path d="M ${w * 0.75 - 3.2} ${cy} A 3.2 3.2 0 0 0 ${w * 0.75 + 3.2} ${cy} Z" fill="#EF4444"/></svg>`;
  }
  if (code === "OF") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy}" x2="${w - 1}" y2="${cy}" stroke="#A855F7" stroke-width="2"/><polygon points="${w * 0.28 - 2.8},${cy} ${w * 0.28},${cy - 4.4} ${w * 0.28 + 2.8},${cy}" fill="#A855F7"/><path d="M ${w * 0.72 - 3.0} ${cy} A 3.0 3.0 0 0 1 ${w * 0.72 + 3.0} ${cy} Z" fill="#A855F7"/></svg>`;
  }
  if (code === "DL") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy}" x2="${w - 1}" y2="${cy}" stroke="#F59E0B" stroke-width="1.8"/><path d="M ${w * 0.28 - 3} ${cy} A 3 3 0 0 1 ${w * 0.28 + 3} ${cy} M ${w * 0.72 - 3} ${cy} A 3 3 0 0 1 ${w * 0.72 + 3} ${cy}" fill="none" stroke="#F59E0B" stroke-width="1.7"/></svg>`;
  }
  if (code === "ITCZ") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy - 2.2}" x2="${w - 1}" y2="${cy - 2.2}" stroke="#EF4444" stroke-width="1.4"/><line x1="1" y1="${cy + 2.2}" x2="${w - 1}" y2="${cy + 2.2}" stroke="#EF4444" stroke-width="1.4"/><path d="M4 ${cy + 2.2} L8 ${cy - 2.2} M10 ${cy + 2.2} L14 ${cy - 2.2} M16 ${cy + 2.2} L20 ${cy - 2.2}" stroke="#EF4444" stroke-width="1.2"/></svg>`;
  }
  if (code === "MT") {
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy - 2.2}" x2="${w - 1}" y2="${cy - 2.2}" stroke="#EF4444" stroke-width="1.5"/><line x1="1" y1="${cy + 2.2}" x2="${w - 1}" y2="${cy + 2.2}" stroke="#EF4444" stroke-width="1.5"/></svg>`;
  }
  const dashAttr = st.dash.length ? `stroke-dasharray="${st.dash.join(",")}"` : "";
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex-shrink:0"><line x1="1" y1="${cy}" x2="${w - 1}" y2="${cy}" stroke="${st.darkColor || st.color}" stroke-width="2.2" ${dashAttr}/></svg>`;
}

// --- Build UI Layer Checkboxes & Legend ---
function initLayerUI() {
  layerList.innerHTML = "";
  mapLegend.innerHTML = "";

  for (const code of ALL_BOUNDARIES) {
    const st = BOUNDARY_STYLE[code];
    const row = document.createElement("div");
    row.className = "layer-item";
    row.innerHTML = `
      <label class="layer-left">
        <input type="checkbox" data-code="${code}" checked />
        ${buildNoaaSvgSwatch(code, 26, 14)}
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
    leg.innerHTML = `${buildNoaaSvgSwatch(code, 20, 12)}<span>${code}</span>`;
    mapLegend.appendChild(leg);
  }
  const legHL = document.createElement("span");
  legHL.className = "leg-item";
  legHL.innerHTML = `<strong style="color:#ef4444;margin-right:2px">L/C</strong><strong style="color:#3b82f6">H/A</strong>`;
  mapLegend.appendChild(legHL);
}

// --- Coordinate Projection ---
function getScale() {
  const rect = canvas.getBoundingClientRect();
  return Math.min(rect.width / 360.0, rect.height / 172.0) * state.view.zoom;
}

function screenToLonLat(sx, sy) {
  const rect = canvas.getBoundingClientRect();
  const scale = getScale();
  let lon = state.view.centerLon + (sx - rect.width * 0.5) / scale;
  lon = ((lon + 180) % 360 + 360) % 360 - 180;
  const lat = state.view.centerLat - (sy - rect.height * 0.5) / scale;
  return [lon, lat];
}

// --- Offscreen Raster Helpers ---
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

function rebuildHeatmapForFrame(frame) {
  if (!frame || state.heatmapClass === "none") {
    if (frame) frame.heatOffscreen = null;
    return;
  }
  const { calMaps, gridH, gridW } = frame.result;
  const arr = calMaps[state.heatmapClass];
  const hex = BOUNDARY_STYLE[state.heatmapClass].heatColor || BOUNDARY_STYLE[state.heatmapClass].color;
  const R = parseInt(hex.slice(1, 3), 16);
  const G = parseInt(hex.slice(3, 5), 16);
  const B = parseInt(hex.slice(5, 7), 16);
  frame.heatOffscreen = buildRasterCanvas(arr, gridH, gridW, (v) => {
    if (v < 0.08) return [0, 0, 0, 0];
    return [R, G, B, Math.min(210, Math.round(v * 235))];
  });
}

function vectorizeFrame(frame) {
  const { rawMaps, calMaps, gridH, gridW, meta } = frame.result;
  const thrs = {};
  for (const k of ALL_BOUNDARIES) {
    thrs[k] = Math.min(0.92, Math.max(0.10, DEFAULT_THRESHOLDS[k] + state.thresholdOffset));
  }
  const vec = vectorizeAll9Boundaries(rawMaps, calMaps, gridH, gridW, 90.0, 0.5, 0.5, thrs, meta);
  frame.polylines = frame.result.symFields
    ? orientPolylinesPhysically(vec.polylines, frame.result.symFields, frame.pressureCenters?.lows || [])
    : vec.polylines;
  frame.geojson = vec.geojson;
}

function recomputeVectorsAll() {
  for (const f of state.frames) vectorizeFrame(f);
  syncActiveFrameUI();
  renderMap();
}

// --- Multi-Frame Management (Up to 4 GRIB2 Timestamps) ---
function stopPlayback() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  playFrameBtn.textContent = "▶";
  playFrameBtn.classList.remove("playing");
}

function updateTimeNavUI() {
  const n = state.frames.length;
  if (n === 0) {
    timeNavBar.classList.add("hidden");
    clearFramesBtn.classList.add("hidden");
    timeHud.classList.add("hidden");
    exportGeoBtn.disabled = true;
    exportKmlBtn.disabled = true;
    exportPngBtn.disabled = true;
    return;
  }

  clearFramesBtn.classList.remove("hidden");
  timeHud.classList.remove("hidden");
  exportGeoBtn.disabled = false;
  exportKmlBtn.disabled = false;
  exportPngBtn.disabled = false;

  // Always show sleek time navigation bar when >= 2 frames are loaded (or show compact badge when 1)
  if (n >= 2) {
    timeNavBar.classList.remove("hidden");
  } else {
    timeNavBar.classList.add("hidden");
  }

  timeSlider.min = "0";
  timeSlider.max = String(Math.max(0, n - 1));
  timeSlider.value = String(state.activeIdx);
  prevFrameBtn.disabled = n < 2;
  nextFrameBtn.disabled = n < 2;
  playFrameBtn.disabled = n < 2;
  frameCounter.textContent = `${state.activeIdx + 1} / ${n}`;

  timeTicks.innerHTML = "";
  state.frames.forEach((f, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `time-tick-btn${idx === state.activeIdx ? " active" : ""}`;
    btn.textContent = f.ts.shortLabel;
    btn.title = f.ts.label;
    btn.addEventListener("click", () => {
      stopPlayback();
      selectFrame(idx);
    });
    timeTicks.appendChild(btn);
  });
}

function syncActiveFrameUI() {
  const frame = getActiveFrame();
  if (!frame) {
    for (const k of ALL_BOUNDARIES) {
      const el = document.getElementById(`cnt_${k}`);
      if (el) el.textContent = "0";
    }
    document.getElementById("statCycle").textContent = "—";
    document.getElementById("statDecode").textContent = "—";
    document.getElementById("statM8").textContent = "—";
    document.getElementById("statM9").textContent = "—";
    document.getElementById("statTotal").textContent = "—";
    document.getElementById("statCount").textContent = "—";
    updateTimeNavUI();
    return;
  }

  const t = frame.result.telemetry;
  timeHud.textContent = frame.ts.label;
  document.getElementById("statCycle").textContent = `${frame.ts.fhrStr} · ${frame.ts.validUtc}`;
  document.getElementById("statDecode").textContent = `${(t.decodeMs / 1000).toFixed(2)}s (${t.recordsDecoded} rec)`;
  document.getElementById("statM8").textContent = `${(t.m8InferMs / 1000).toFixed(2)}s`;
  document.getElementById("statM9").textContent = `${t.m9InferMs} ms`;
  document.getElementById("statTotal").textContent = `${(t.totalMs / 1000).toFixed(2)}s`;

  let totalFeats = 0;
  for (const k of ALL_BOUNDARIES) {
    const c = frame.polylines[k]?.length || 0;
    totalFeats += c;
    const el = document.getElementById(`cnt_${k}`);
    if (el) el.textContent = String(c);
  }
  document.getElementById("statCount").textContent = `${totalFeats} lines`;
  updateTimeNavUI();
}

function selectFrame(idx) {
  if (state.frames.length === 0) return;
  state.activeIdx = ((idx % state.frames.length) + state.frames.length) % state.frames.length;
  const f = getActiveFrame();
  if (state.heatmapClass !== "none" && !f.heatOffscreen) rebuildHeatmapForFrame(f);
  syncActiveFrameUI();
  renderMap();
}

function onAnalysisResult(msg) {
  const ts = formatGfsTimestamps(msg.meta?.refTime, msg.meta?.fhr ?? 0);
  const pwatOffscreen = buildRasterCanvas(msg.pwat05, msg.gridH, msg.gridW, (v) => {
    if (v < 22) return [0, 0, 0, 0];
    const f = Math.min(1, (v - 22) / 48);
    return [Math.round(14 + (1 - f) * 30), Math.round(165 - f * 85), Math.round(215 + f * 35), Math.round(35 + f * 125)];
  });

  const frame = {
    id: `${ts.runIso}_${ts.fhr}`,
    ts,
    result: msg,
    isobars: extractIsobarSegments(msg.mslp1, 181, 360, 90, 1.0, 1.0, 4),
    pressureCenters: msg.symFields ? detectPressureCenters(msg.symFields) : { lows: [], highs: [] },
    pwatOffscreen,
    heatOffscreen: null,
    polylines: {},
    geojson: null,
  };
  vectorizeFrame(frame);
  if (state.heatmapClass !== "none") rebuildHeatmapForFrame(frame);

  // Replace if same run+fhr already loaded; otherwise append (cap at MAX_FRAMES = 4)
  const existingIdx = state.frames.findIndex((x) => x.id === frame.id);
  if (existingIdx >= 0) {
    state.frames[existingIdx] = frame;
  } else {
    if (state.frames.length >= MAX_FRAMES) state.frames.shift();
    state.frames.push(frame);
  }
  state.frames.sort((a, b) => a.ts.validMs - b.ts.validMs);
  state.activeIdx = state.frames.findIndex((x) => x.id === frame.id);

  setProgress(100, `Complete! ${ts.shortLabel} (${(msg.telemetry.totalMs / 1000).toFixed(1)}s on ${msg.telemetry.backend.toUpperCase()}) · ${state.frames.length}/${MAX_FRAMES} frames`);
  syncActiveFrameUI();
  renderMap();
}

// --- Main Map Renderer (also reused for PNG export with baked-in Legend & UTC Timestamp!) ---
function drawWrappedRasterTo(targetCtx, rectW, rectH, scale, offCanvas, alpha = 1.0) {
  if (!offCanvas) return;
  const worldW = 360 * scale;
  const worldH = 180 * scale;
  const yTop = rectH * 0.5 - (90 - state.view.centerLat) * scale;
  targetCtx.save();
  targetCtx.globalAlpha = alpha;
  targetCtx.imageSmoothingEnabled = true;
  for (const shift of [-360, 0, 360]) {
    const xLeft = rectW * 0.5 + (shift - state.view.centerLon) * scale;
    if (xLeft + worldW < -10 || xLeft > rectW + 10) continue;
    targetCtx.drawImage(offCanvas, xLeft, yTop, worldW, worldH);
  }
  targetCtx.restore();
}

function drawSceneToContext(targetCtx, rectW, rectH, includeExportOverlays = false) {
  const frame = getActiveFrame();
  const isDark = state.theme === "dark";
  targetCtx.fillStyle = isDark ? "#0a1628" : "#e8f1f8";
  targetCtx.fillRect(0, 0, rectW, rectH);

  const scale = Math.min(rectW / 360.0, rectH / 172.0) * state.view.zoom;

  const drawGeoLines = (lines, stroke, fill, lw) => {
    for (const shift of [-360, 0, 360]) {
      targetCtx.beginPath();
      for (const pts of lines) {
        if (pts.length < 2) continue;
        let started = false, prevLon = null;
        for (let i = 0; i < pts.length; i++) {
          const lon = pts[i][0] + shift;
          const lat = pts[i][1];
          const x = rectW * 0.5 + (lon - state.view.centerLon) * scale;
          const y = rectH * 0.5 - (lat - state.view.centerLat) * scale;
          if (!started || (prevLon !== null && Math.abs(lon - prevLon) > 120)) {
            targetCtx.moveTo(x, y);
            started = true;
          } else {
            targetCtx.lineTo(x, y);
          }
          prevLon = lon;
        }
      }
      if (fill) { targetCtx.fillStyle = fill; targetCtx.fill(); }
      if (stroke) { targetCtx.strokeStyle = stroke; targetCtx.lineWidth = lw; targetCtx.stroke(); }
    }
  };

  // 1. Land polygons
  if (state.geo) drawGeoLines(state.geo.land, null, isDark ? "#17253d" : "#f3f4f6", 0);

  // 2. PWAT & Probability Heatmaps
  if (frame) {
    if (state.showPwat && frame.pwatOffscreen) drawWrappedRasterTo(targetCtx, rectW, rectH, scale, frame.pwatOffscreen, 0.85);
    if (state.heatmapClass !== "none" && frame.heatOffscreen) drawWrappedRasterTo(targetCtx, rectW, rectH, scale, frame.heatOffscreen, 0.72);
  }

  // 3. Graticule & Equator
  if (state.showBorders) {
    targetCtx.save();
    targetCtx.strokeStyle = isDark ? "rgba(148, 163, 184, 0.14)" : "rgba(100, 116, 139, 0.22)";
    targetCtx.lineWidth = 0.7;
    targetCtx.beginPath();
    for (let lat = -60; lat <= 60; lat += 30) {
      const y = rectH * 0.5 - (lat - state.view.centerLat) * scale;
      targetCtx.moveTo(0, y); targetCtx.lineTo(rectW, y);
    }
    for (let lon = -360; lon <= 540; lon += 30) {
      const x = rectW * 0.5 + (lon - state.view.centerLon) * scale;
      if (x >= 0 && x <= rectW) { targetCtx.moveTo(x, 0); targetCtx.lineTo(x, rectH); }
    }
    targetCtx.stroke();
    targetCtx.strokeStyle = isDark ? "rgba(56, 189, 248, 0.28)" : "rgba(30, 41, 59, 0.32)";
    targetCtx.setLineDash([5, 5]);
    const yEq = rectH * 0.5 - (0 - state.view.centerLat) * scale;
    targetCtx.beginPath(); targetCtx.moveTo(0, yEq); targetCtx.lineTo(rectW, yEq); targetCtx.stroke();
    targetCtx.restore();
  }

  // 4. Coastlines & borders
  if (state.geo) {
    if (state.showBorders) drawGeoLines(state.geo.borders, isDark ? "rgba(148, 163, 184, 0.22)" : "rgba(107, 114, 128, 0.35)", null, 0.7);
    drawGeoLines(state.geo.coastlines, isDark ? "#64748b" : "#374151", null, 1.0);
  }

  // 5. 4 hPa MSLP Isobars
  if (frame && state.showIsobars && frame.isobars.length > 0) {
    targetCtx.save();
    targetCtx.strokeStyle = isDark ? "rgba(203, 213, 225, 0.32)" : "rgba(71, 85, 105, 0.55)";
    targetCtx.lineWidth = 0.85;
    for (const shift of [-360, 0, 360]) {
      targetCtx.beginPath();
      for (const iso of frame.isobars) {
        for (const s of iso.segs) {
          const x0 = rectW * 0.5 + (s[0] + shift - state.view.centerLon) * scale;
          const y0 = rectH * 0.5 - (s[1] - state.view.centerLat) * scale;
          const x1 = rectW * 0.5 + (s[2] + shift - state.view.centerLon) * scale;
          const y1 = rectH * 0.5 - (s[3] - state.view.centerLat) * scale;
          if (Math.max(x0, x1) < -5 || Math.min(x0, x1) > rectW + 5) continue;
          targetCtx.moveTo(x0, y0); targetCtx.lineTo(x1, y1);
        }
      }
      targetCtx.stroke();
    }
    targetCtx.restore();
  }

  // 6. All 9 Synoptic & Tropical Boundaries (NOAA Screen-Space Symbology or Plain Lines)
  const interpScreenPoly = (pts, cumS, sq) => {
    const s = Math.max(0, Math.min(cumS[cumS.length - 1], sq));
    let lo = 0, hi = cumS.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (cumS[m] <= s) lo = m; else hi = m;
    }
    const ds = cumS[hi] - cumS[lo];
    const t = ds > 1e-6 ? (s - cumS[lo]) / ds : 0;
    return [pts[lo][0] + t * (pts[hi][0] - pts[lo][0]), pts[lo][1] + t * (pts[hi][1] - pts[lo][1])];
  };

  const drawNoaaSubPolyline = (pts, kind, lw, isDarkTheme) => {
    if (pts.length < 2) return;
    const cumS = new Float64Array(pts.length);
    for (let i = 1; i < pts.length; i++) {
      cumS[i] = cumS[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    }
    const totalS = cumS[pts.length - 1];
    if (totalS < 2) return;

    const haloCol = isDarkTheme ? "rgba(7, 13, 25, 0.88)" : "rgba(255, 255, 255, 0.92)";
    const cCold = isDarkTheme ? "#3B82F6" : "#0050C8";
    const cWarm = isDarkTheme ? "#EF4444" : "#D62728";
    const cOccl = isDarkTheme ? "#A855F7" : "#7B2CBF";
    const cDryl = isDarkTheme ? "#F59E0B" : "#C2620A";
    const cTrop = isDarkTheme ? "#F43F5E" : "#D62728";
    const sizePx = Math.min(9.5, Math.max(5.5, 5.2 + Math.sqrt(state.view.zoom) * 1.4));
    const spacingPx = Math.min(36, Math.max(24, sizePx * 4.2));

    const strokePts = (arr, col, w) => {
      if (arr.length < 2) return;
      targetCtx.beginPath();
      targetCtx.moveTo(arr[0][0], arr[0][1]);
      for (let i = 1; i < arr.length; i++) targetCtx.lineTo(arr[i][0], arr[i][1]);
      targetCtx.strokeStyle = col;
      targetCtx.lineWidth = w;
      targetCtx.stroke();
    };

    // NOTE: On HTML5 Canvas (+Y DOWN), geographic LEFT (+n_L) = (+dy/L, -dx/L)!
    const drawTri = (p0, p1, hPx, side, fillCol, haloW = 0) => {
      const dx = p1[0] - p0[0], dy = p1[1] - p0[1];
      const L = Math.hypot(dx, dy);
      if (L < 1e-4) return;
      const nx = (dy / L) * side, ny = (-dx / L) * side;
      const ax = 0.5 * (p0[0] + p1[0]) + nx * hPx;
      const ay = 0.5 * (p0[1] + p1[1]) + ny * hPx;
      targetCtx.beginPath();
      targetCtx.moveTo(p0[0], p0[1]);
      targetCtx.lineTo(ax, ay);
      targetCtx.lineTo(p1[0], p1[1]);
      targetCtx.closePath();
      if (haloW > 0) { targetCtx.strokeStyle = haloCol; targetCtx.lineWidth = haloW; targetCtx.stroke(); }
      targetCtx.fillStyle = fillCol;
      targetCtx.fill();
    };

    const drawSemi = (p0, p1, hPx, side, col, closed = true, haloW = 0, strokeW = 1.8) => {
      const dx = p1[0] - p0[0], dy = p1[1] - p0[1];
      const L = Math.hypot(dx, dy);
      if (L < 1e-4) return;
      const tx = dx / L, ty = dy / L;
      const nx = (dy / L) * side, ny = (-dx / L) * side;
      const mx = 0.5 * (p0[0] + p1[0]), my = 0.5 * (p0[1] + p1[1]);
      const hb = 0.5 * L;
      targetCtx.beginPath();
      for (let k = 0; k <= 10; k++) {
        const th = Math.PI * (1 - k / 10);
        const px = mx + hb * Math.cos(th) * tx + hPx * Math.sin(th) * nx;
        const py = my + hb * Math.cos(th) * ty + hPx * Math.sin(th) * ny;
        if (k === 0) targetCtx.moveTo(px, py); else targetCtx.lineTo(px, py);
      }
      if (closed) {
        targetCtx.closePath();
        if (haloW > 0) { targetCtx.strokeStyle = haloCol; targetCtx.lineWidth = haloW; targetCtx.stroke(); }
        targetCtx.fillStyle = col;
        targetCtx.fill();
      } else {
        if (haloW > 0) { targetCtx.strokeStyle = haloCol; targetCtx.lineWidth = strokeW + haloW; targetCtx.stroke(); }
        targetCtx.strokeStyle = col;
        targetCtx.lineWidth = strokeW;
        targetCtx.stroke();
      }
    };

    targetCtx.save();
    targetCtx.lineCap = "round";
    targetCtx.lineJoin = "round";
    targetCtx.setLineDash([]);

    if (kind === "itcz" || kind === "mt") {
      const gap = Math.max(3.6, sizePx * 0.65);
      const halfG = gap * 0.5;
      const railW = Math.max(1.2, lw * 0.72);
      const topPts = [], botPts = [];
      for (let i = 0; i < pts.length; i++) {
        const pPrev = pts[Math.max(0, i - 1)], pNext = pts[Math.min(pts.length - 1, i + 1)];
        const dx = pNext[0] - pPrev[0], dy = pNext[1] - pPrev[1];
        const L = Math.max(1e-4, Math.hypot(dx, dy));
        const nx = dy / L, ny = -dx / L;
        topPts.push([pts[i][0] + halfG * nx, pts[i][1] + halfG * ny]);
        botPts.push([pts[i][0] - halfG * nx, pts[i][1] - halfG * ny]);
      }
      strokePts(pts, haloCol, gap + railW + 2.4);
      strokePts(topPts, cTrop, railW);
      strokePts(botPts, cTrop, railW);
      if (kind === "itcz") {
        const hStep = Math.max(5.5, gap * 1.45);
        const nH = Math.max(2, Math.floor(totalS / hStep));
        const margin = 0.5 * (totalS - (nH - 1) * hStep);
        const hdx = 0.45 * gap;
        targetCtx.beginPath();
        for (let k = 0; k < nH; k++) {
          const sc = margin + k * hStep;
          const pA = interpScreenPoly(pts, cumS, Math.max(0, sc - hdx));
          const pB = interpScreenPoly(pts, cumS, Math.min(totalS, sc + hdx));
          const dx = pB[0] - pA[0], dy = pB[1] - pA[1];
          const L = Math.hypot(dx, dy);
          if (L < 1e-4) continue;
          const nx = dy / L, ny = -dx / L;
          targetCtx.moveTo(pA[0] - halfG * nx, pA[1] - halfG * ny);
          targetCtx.lineTo(pB[0] + halfG * nx, pB[1] + halfG * ny);
        }
        targetCtx.strokeStyle = cTrop;
        targetCtx.lineWidth = railW * 0.85;
        targetCtx.stroke();
      }
      targetCtx.restore();
      return;
    }

    if (kind === "stationary") {
      strokePts(pts, haloCol, lw + 2.4);
      const segStep = spacingPx * 0.88;
      const nSegs = Math.max(2, Math.round(totalS / segStep));
      const aSeg = totalS / nSegs;
      for (let k = 0; k < nSegs; k++) {
        const s0 = k * aSeg, s1 = (k + 1) * aSeg;
        const isBlue = (k % 2 === 0);
        const sub = [interpScreenPoly(pts, cumS, s0)];
        for (let i = 0; i < pts.length; i++) if (cumS[i] > s0 && cumS[i] < s1) sub.push(pts[i]);
        sub.push(interpScreenPoly(pts, cumS, s1));
        strokePts(sub, isBlue ? cCold : cWarm, lw);
        if (totalS >= 18) {
          const sc = 0.5 * (s0 + s1), hb = 0.56 * sizePx;
          if (sc - hb >= s0 - 1 && sc + hb <= s1 + 1) {
            const p0 = interpScreenPoly(pts, cumS, Math.max(0, sc - hb));
            const p1 = interpScreenPoly(pts, cumS, Math.min(totalS, sc + hb));
            if (isBlue) drawTri(p0, p1, 1.02 * sizePx, 1.0, cCold, 2.0);
            else drawSemi(p0, p1, 0.68 * sizePx, -1.0, cWarm, true, 2.0);
          }
        }
      }
      targetCtx.restore();
      return;
    }

    const baseCol = kind === "cold" ? cCold : (kind === "warm" ? cWarm : (kind === "occluded" ? cOccl : cDryl));
    strokePts(pts, haloCol, lw + 2.4);
    strokePts(pts, baseCol, lw);
    if (totalS >= 16) {
      const effSp = kind === "dryline" ? spacingPx * 0.58 : spacingPx;
      const nPips = Math.max(1, Math.floor(totalS / effSp));
      const margin = 0.5 * (totalS - (nPips - 1) * effSp);
      for (let k = 0; k < nPips; k++) {
        const sc = nPips === 1 ? 0.5 * totalS : margin + k * effSp;
        const hb = 0.58 * sizePx;
        const p0 = interpScreenPoly(pts, cumS, Math.max(0, sc - hb));
        const p1 = interpScreenPoly(pts, cumS, Math.min(totalS, sc + hb));
        if (kind === "cold") drawTri(p0, p1, 1.05 * sizePx, 1.0, cCold, 2.0);
        else if (kind === "warm") drawSemi(p0, p1, 0.68 * sizePx, 1.0, cWarm, true, 2.0);
        else if (kind === "occluded") {
          if (k % 2 === 0) drawTri(p0, p1, 1.02 * sizePx, 1.0, cOccl, 2.0);
          else drawSemi(p0, p1, 0.66 * sizePx, 1.0, cOccl, true, 2.0);
        } else if (kind === "dryline") {
          drawSemi(p0, p1, 0.65 * sizePx, 1.0, cDryl, false, 2.0, lw * 0.9);
        }
      }
    }
    targetCtx.restore();
  };

  if (frame) {
    const drawOrder = ["TROF", "TT", "ITCZ", "MT", "DL", "SF", "WF", "CF", "OF"];
    for (const code of drawOrder) {
      if (!state.visibleLayers[code]) continue;
      const lines = frame.polylines[code];
      if (!lines || lines.length === 0) continue;
      const st = BOUNDARY_STYLE[code];
      const lw = st.width * Math.min(1.35, Math.max(0.9, Math.sqrt(state.view.zoom * 0.7)));
      const useNoaa = state.showNoaaSymbology && !!st.pip;

      for (const shift of [-360, 0, 360]) {
        if (useNoaa) {
          for (const pts of lines) {
            let sub = [], prevLon = null;
            for (let i = 0; i < pts.length; i++) {
              const lon = pts[i][0] + shift;
              const lat = pts[i][1];
              const x = rectW * 0.5 + (lon - state.view.centerLon) * scale;
              const y = rectH * 0.5 - (lat - state.view.centerLat) * scale;
              if (i > 0 && Math.abs(lon - prevLon) > 120) {
                if (sub.length >= 2) drawNoaaSubPolyline(sub, st.pip, lw, isDark);
                sub = [[x, y]];
              } else {
                sub.push([x, y]);
              }
              prevLon = lon;
            }
            if (sub.length >= 2) drawNoaaSubPolyline(sub, st.pip, lw, isDark);
          }
        } else {
          const trace = () => {
            targetCtx.beginPath();
            for (const pts of lines) {
              let prevLon = null;
              for (let i = 0; i < pts.length; i++) {
                const lon = pts[i][0] + shift;
                const lat = pts[i][1];
                const x = rectW * 0.5 + (lon - state.view.centerLon) * scale;
                const y = rectH * 0.5 - (lat - state.view.centerLat) * scale;
                if (i === 0 || Math.abs(lon - prevLon) > 120) targetCtx.moveTo(x, y);
                else targetCtx.lineTo(x, y);
                prevLon = lon;
              }
            }
          };
          targetCtx.save();
          targetCtx.lineCap = "round";
          targetCtx.lineJoin = "round";
          targetCtx.setLineDash(st.dash);
          targetCtx.strokeStyle = isDark ? "rgba(7, 13, 25, 0.85)" : "rgba(255, 255, 255, 0.90)";
          targetCtx.lineWidth = lw + 2.4;
          trace(); targetCtx.stroke();
          targetCtx.strokeStyle = isDark ? (st.darkColor || st.color) : st.color;
          targetCtx.lineWidth = lw;
          trace(); targetCtx.stroke();
          targetCtx.restore();
        }
      }
    }

    // 6b. Synoptic L/H & Tropical C/A Pressure Centers
    if (state.showPressureCenters && frame.pressureCenters) {
      const filt = filterCentersForZoom(frame.pressureCenters, state.view.zoom);
      const allCenters = filt.lows.concat(filt.highs);
      const symFont = state.view.zoom < 1.8 ? "800 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
                                            : "800 19px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      const numFont = state.view.zoom < 1.8 ? "700 9.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
                                            : "700 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      const yOff = state.view.zoom < 1.8 ? 11 : 14;
      const haloStroke = isDark ? "rgba(7, 13, 25, 0.92)" : "rgba(255, 255, 255, 0.95)";

      targetCtx.save();
      targetCtx.textAlign = "center";
      targetCtx.lineJoin = "round";
      for (const shift of [-360, 0, 360]) {
        for (const c of allCenters) {
          const x = rectW * 0.5 + (c.lon180 + shift - state.view.centerLon) * scale;
          const y = rectH * 0.5 - (c.lat - state.view.centerLat) * scale;
          if (x < 8 || x > rectW - 8 || y < 8 || y > rectH - 8) continue;
          const symCol = c.isLow ? (isDark ? "#F87171" : "#D91E18") : (isDark ? "#60A5FA" : "#0044CC");
          const numCol = c.isLow ? (isDark ? "#FCA5A5" : "#991B1B") : (isDark ? "#93C5FD" : "#1E3A8A");
          const nearBot = y > rectH - 26;
          targetCtx.font = symFont;
          targetCtx.textBaseline = "middle";
          targetCtx.strokeStyle = haloStroke;
          targetCtx.lineWidth = 4.2;
          targetCtx.strokeText(c.kind, x, y);
          targetCtx.fillStyle = symCol;
          targetCtx.fillText(c.kind, x, y);
          if (c.stampPressure) {
            const ny = nearBot ? y - yOff : y + yOff;
            targetCtx.font = numFont;
            targetCtx.lineWidth = 3.0;
            targetCtx.strokeText(String(c.pHpa), x, ny);
            targetCtx.fillStyle = numCol;
            targetCtx.fillText(String(c.pHpa), x, ny);
          }
        }
      }
      targetCtx.restore();
    }
  }

  // 7. Baked-in Briefing Legend & UTC Timestamp for PNG Export!
  if (includeExportOverlays && frame) {
    const pad = 14;
    const panelBg = isDark ? "rgba(15, 23, 42, 0.90)" : "rgba(255, 255, 255, 0.93)";
    const panelBorder = isDark ? "#334155" : "#94a3b8";
    const textCol = isDark ? "#f1f5f9" : "#0f172a";

    const roundBox = (x, y, w, h, r = 8) => {
      targetCtx.beginPath();
      targetCtx.roundRect(x, y, w, h, r);
      targetCtx.fillStyle = panelBg;
      targetCtx.fill();
      targetCtx.strokeStyle = panelBorder;
      targetCtx.lineWidth = 1;
      targetCtx.stroke();
    };

    // Top-left Legend Bar (visible classes)
    const activeCodes = ALL_BOUNDARIES.filter((k) => state.visibleLayers[k]);
    targetCtx.save();
    targetCtx.font = "600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    const itemWidths = activeCodes.map((k) => 22 + targetCtx.measureText(`${k} ${BOUNDARY_STYLE[k].name}`).width + 14);
    const maxRowW = rectW - 2 * pad;
    const rows = [[]];
    let curW = 14;
    activeCodes.forEach((k, i) => {
      if (curW + itemWidths[i] > maxRowW && rows[rows.length - 1].length > 0) {
        rows.push([]);
        curW = 14;
      }
      rows[rows.length - 1].push({ code: k, w: itemWidths[i] });
      curW += itemWidths[i];
    });
    const legW = Math.min(maxRowW, Math.max(...rows.map((r) => 16 + r.reduce((a, b) => a + b.w, 0))));
    const legH = 14 + rows.length * 22;
    roundBox(pad, pad, legW, legH, 8);
    rows.forEach((row, rIdx) => {
      let cx = pad + 12;
      const cy = pad + 18 + rIdx * 22;
      for (const item of row) {
        const st = BOUNDARY_STYLE[item.code];
        targetCtx.save();
        targetCtx.strokeStyle = st.color;
        targetCtx.lineWidth = 3.2;
        targetCtx.setLineDash(st.dash);
        targetCtx.beginPath();
        targetCtx.moveTo(cx, cy);
        targetCtx.lineTo(cx + 16, cy);
        targetCtx.stroke();
        targetCtx.restore();
        targetCtx.fillStyle = textCol;
        targetCtx.textBaseline = "middle";
        targetCtx.fillText(`${item.code} ${st.name}`, cx + 22, cy);
        cx += item.w;
      }
    });

    // Bottom-right UTC Timestamp Badge
    const stampText = `FrontFinder AI  |  ${frame.ts.label}`;
    targetCtx.font = "700 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    const tw = targetCtx.measureText(stampText).width;
    const boxW = tw + 24;
    const boxH = 32;
    roundBox(rectW - pad - boxW, rectH - pad - boxH, boxW, boxH, 8);
    targetCtx.fillStyle = textCol;
    targetCtx.textBaseline = "middle";
    targetCtx.fillText(stampText, rectW - pad - boxW + 12, rectH - pad - boxH / 2);
    targetCtx.restore();
  }
}

function renderMap() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawSceneToContext(ctx, rect.width, rect.height, false);
}

// --- Interactive Pan, Zoom, Keyboard Arrows & Cursor Probe ---
canvas.addEventListener("mousedown", (e) => {
  state.dragging = true;
  state.dragStart = { x: e.clientX, y: e.clientY, lon: state.view.centerLon, lat: state.view.centerLat };
});
window.addEventListener("mouseup", () => { state.dragging = false; });
window.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  if (state.dragging && state.dragStart) {
    const scale = getScale();
    state.view.centerLon = state.dragStart.lon - (e.clientX - state.dragStart.x) / scale;
    state.view.centerLat = Math.max(-75, Math.min(75, state.dragStart.lat + (e.clientY - state.dragStart.y) / scale));
    renderMap();
    return;
  }
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  if (sx < 0 || sy < 0 || sx > rect.width || sy > rect.height) return;
  const [lon, lat] = screenToLonLat(sx, sy);
  if (Math.abs(lat) > 90) return;

  const frame = getActiveFrame();
  if (!frame) {
    cursorHud.textContent = `Cursor: ${lat.toFixed(1)}°, ${lon.toFixed(1)}° | Drop 1–4 GFS .grib2 files or click Bundled GFS Sample`;
    return;
  }
  const lon360 = ((lon % 360) + 360) % 360;
  const r2 = Math.max(0, Math.min(360, Math.round((90 - lat) / 0.5)));
  const c2 = Math.round(lon360 / 0.5) % 720;
  const idx = r2 * 720 + c2;
  const r1 = Math.max(0, Math.min(180, Math.round(90 - lat)));
  const c1 = Math.round(lon360) % 360;
  const mslp = frame.result.mslp1[r1 * 360 + c1];
  const pwat = frame.result.pwat05[idx];

  const probs = ALL_BOUNDARIES
    .map((k) => [k, frame.result.calMaps[k][idx]])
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

window.addEventListener("keydown", (e) => {
  if (state.frames.length < 2) return;
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (e.key === "ArrowLeft") { stopPlayback(); selectFrame(state.activeIdx - 1); }
  else if (e.key === "ArrowRight") { stopPlayback(); selectFrame(state.activeIdx + 1); }
});

// --- Controls & Multi-File Handlers (Up to 4 GRIB2 files!) ---
function getRunOptions() {
  return {
    domain: domainSelect.value,
    preferredBackend: backendSelect.value,
    stride: Number(strideSelect.value),
  };
}

function handleFiles(fileList) {
  const arr = Array.from(fileList || []).slice(0, MAX_FRAMES);
  if (arr.length === 0) return;
  stopPlayback();
  setBusy(true);
  state.fileQueue = arr.slice(1);
  state.queueTotal = arr.length;
  state.queueDone = 0;
  setProgress(2, `[File 1/${arr.length}] Reading ${arr[0].name} (${(arr[0].size / 1e6).toFixed(1)} MB)...`);
  worker.postMessage({ type: "analyze_grib2", file: arr[0], options: getRunOptions() });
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

demoBtn.addEventListener("click", () => {
  stopPlayback();
  setBusy(true);
  state.fileQueue = [];
  state.queueTotal = 1;
  state.queueDone = 0;
  setProgress(1, "Loading bundled real NOAA GFS 2026-12-01 18Z GRIB2 sample...");
  worker.postMessage({
    type: "analyze_url",
    url: "../data/sample_gfs_2026120118_29rec.grib2",
    label: "GFS 2026-12-01 18Z F000, 27 MB",
    options: getRunOptions(),
  });
});

// Time Slider & Prev/Next/Play-Pause
prevFrameBtn.addEventListener("click", () => { stopPlayback(); selectFrame(state.activeIdx - 1); });
nextFrameBtn.addEventListener("click", () => { stopPlayback(); selectFrame(state.activeIdx + 1); });
timeSlider.addEventListener("input", () => { stopPlayback(); selectFrame(Number(timeSlider.value)); });
playFrameBtn.addEventListener("click", () => {
  if (state.frames.length < 2) return;
  if (state.playTimer) {
    stopPlayback();
  } else {
    playFrameBtn.textContent = "⏸";
    playFrameBtn.classList.add("playing");
    state.playTimer = setInterval(() => selectFrame(state.activeIdx + 1), 900);
  }
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const p = PRESETS[btn.dataset.preset];
    if (p) { state.view = { ...p }; renderMap(); }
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
  recomputeVectorsAll();
});
if (chkNoaaSymbology) chkNoaaSymbology.addEventListener("change", () => { state.showNoaaSymbology = chkNoaaSymbology.checked; renderMap(); });
if (chkPressureCenters) chkPressureCenters.addEventListener("change", () => { state.showPressureCenters = chkPressureCenters.checked; renderMap(); });
chkIsobars.addEventListener("change", () => { state.showIsobars = chkIsobars.checked; renderMap(); });
chkPwat.addEventListener("change", () => { state.showPwat = chkPwat.checked; renderMap(); });
chkBorders.addEventListener("change", () => { state.showBorders = chkBorders.checked; renderMap(); });
themeSelect.addEventListener("change", () => { state.theme = themeSelect.value; renderMap(); });
heatmapSelect.addEventListener("change", () => {
  state.heatmapClass = heatmapSelect.value;
  for (const f of state.frames) rebuildHeatmapForFrame(f);
  renderMap();
});

// --- Exports: GeoJSON (with timestamp + legend), KML (colors + legend + timestamp), PNG (baked-in legend + timestamp) ---
exportGeoBtn.addEventListener("click", () => {
  const frame = getActiveFrame();
  if (!frame || !frame.geojson) return;
  const filtered = {
    ...frame.geojson,
    metadata: {
      ...frame.geojson.metadata,
      visible_layers: ALL_BOUNDARIES.filter((k) => state.visibleLayers[k]),
    },
    features: frame.geojson.features.filter((f) => state.visibleLayers[f.properties.boundary_code]),
  };
  const blob = new Blob([JSON.stringify(filtered, null, 2)], { type: "application/geo+json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `frontfinder_${frame.ts.fileTag}.geojson`;
  a.click();
});

exportKmlBtn.addEventListener("click", () => {
  const frame = getActiveFrame();
  if (!frame || !frame.geojson) return;
  const kmlText = buildKmlFromGeoJson(frame.geojson, state.visibleLayers);
  const blob = new Blob([kmlText], { type: "application/vnd.google-earth.kml+xml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `frontfinder_${frame.ts.fileTag}.kml`;
  a.click();
});

exportPngBtn.addEventListener("click", () => {
  const frame = getActiveFrame();
  if (!frame) return;
  const rect = canvas.getBoundingClientRect();
  const scaleOut = 2; // Crisp 2x retina export
  const off = document.createElement("canvas");
  off.width = Math.round(rect.width * scaleOut);
  off.height = Math.round(rect.height * scaleOut);
  const octx = off.getContext("2d");
  octx.setTransform(scaleOut, 0, 0, scaleOut, 0, 0);
  drawSceneToContext(octx, rect.width, rect.height, true);
  const a = document.createElement("a");
  a.href = off.toDataURL("image/png");
  a.download = `frontfinder_${frame.ts.fileTag}.png`;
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
