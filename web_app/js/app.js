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
  extractIsobarSegments,
  formatGfsTimestamps,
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
  const hex = BOUNDARY_STYLE[state.heatmapClass].color;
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
  frame.polylines = vec.polylines;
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

  // 6. All 9 Synoptic & Tropical Boundaries
  if (frame) {
    for (const code of ALL_BOUNDARIES) {
      if (!state.visibleLayers[code]) continue;
      const lines = frame.polylines[code];
      if (!lines || lines.length === 0) continue;
      const st = BOUNDARY_STYLE[code];
      const lw = st.width * Math.min(1.35, Math.max(0.9, Math.sqrt(state.view.zoom * 0.7)));

      for (const shift of [-360, 0, 360]) {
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

        targetCtx.strokeStyle = st.color;
        targetCtx.lineWidth = lw;
        trace(); targetCtx.stroke();
        targetCtx.restore();
      }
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
