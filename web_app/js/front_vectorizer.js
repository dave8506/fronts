/**
 * FrontFinder AI — Pure-JS Front Skeletonizer, Chaikin Smoother, RFC 7946 GeoJSON & MSLP Isobar Extractor
 */

import { gaussianSmooth2D } from "./meteo_physics.js";

export const ALL_BOUNDARIES = ["CF", "WF", "SF", "OF", "TROF", "DL", "TT", "ITCZ", "MT"];

export const BOUNDARY_STYLE = {
  CF:   { name: "Cold Front",           color: "#0050C8", darkColor: "#3B82F6", heatColor: "#2563EB", dash: [],      width: 2.3, pip: "cold",       source: "model_8_lite" },
  WF:   { name: "Warm Front",           color: "#D62728", darkColor: "#EF4444", heatColor: "#EF4444", dash: [],      width: 2.3, pip: "warm",       source: "model_8_lite" },
  SF:   { name: "Stationary Front",     color: "#0050C8", darkColor: "#3B82F6", heatColor: "#7E22CE", dash: [],      width: 2.3, pip: "stationary", source: "model_8_lite" },
  OF:   { name: "Occluded Front",       color: "#7B2CBF", darkColor: "#A855F7", heatColor: "#A855F7", dash: [],      width: 2.3, pip: "occluded",   source: "model_8_lite" },
  TROF: { name: "Surface Trough",       color: "#8B5A2B", darkColor: "#D97706", heatColor: "#B45309", dash: [7, 4],  width: 1.9, pip: null,         source: "model_8_lite" },
  DL:   { name: "Dryline",              color: "#C2620A", darkColor: "#F59E0B", heatColor: "#F59E0B", dash: [],      width: 2.1, pip: "dryline",    source: "model_8_lite" },
  TT:   { name: "Tropical Wave / TT",   color: "#F97316", darkColor: "#FB923C", heatColor: "#FB923C", dash: [6, 4],  width: 2.2, pip: null,         source: "model_8_lite+model_9_trop" },
  ITCZ: { name: "ITCZ / NETWC",         color: "#D62728", darkColor: "#F43F5E", heatColor: "#06B6D4", dash: [],      width: 1.8, pip: "itcz",       source: "model_9_trop" },
  MT:   { name: "Monsoonal Trough",     color: "#D62728", darkColor: "#F43F5E", heatColor: "#F43F5E", dash: [],      width: 1.8, pip: "mt",         source: "model_9_trop" },
};

export const DEFAULT_THRESHOLDS = {
  CF: 0.24, WF: 0.24, SF: 0.38, OF: 0.24,
  TROF: 0.65, DL: 0.22, TT: 0.34, ITCZ: 0.62, MT: 0.62,
};

function haversineKm(lon1, lat1, lon2, lat2) {
  const rad = Math.PI / 180;
  const p1 = lat1 * rad, p2 = lat2 * rad;
  const dp = (lat2 - lat1) * rad;
  let dl = (lon2 - lon1) * rad;
  if (dl > Math.PI) dl -= 2 * Math.PI;
  if (dl < -Math.PI) dl += 2 * Math.PI;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.min(1, Math.sqrt(a)));
}

function polylineLengthKm(pts) {
  let d = 0;
  for (let i = 0; i + 1 < pts.length; i++) {
    d += haversineKm(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
  }
  return d;
}

function chaikinSmooth(pts, iters = 2) {
  if (pts.length < 3) return pts;
  let cur = pts;
  for (let it = 0; it < iters; it++) {
    const nxt = [cur[0]];
    for (let i = 0; i + 1 < cur.length; i++) {
      const [x0, y0] = cur[i];
      let [x1, y1] = cur[i + 1];
      // Unwrap longitude locally for smooth 0/360 crossing
      if (x1 - x0 > 180) x1 -= 360;
      else if (x0 - x1 > 180) x1 += 360;
      const a0 = ((0.75 * x0 + 0.25 * x1) % 360 + 360) % 360;
      const a1 = ((0.25 * x0 + 0.75 * x1) % 360 + 360) % 360;
      nxt.push([a0, 0.75 * y0 + 0.25 * y1]);
      nxt.push([a1, 0.25 * y0 + 0.75 * y1]);
    }
    nxt.push(cur[cur.length - 1]);
    cur = nxt;
  }
  return cur;
}

/**
 * Binary 3x3 morphological closing (dilation followed by erosion) with circular longitude wrap.
 */
function binaryCloseCirc(mask, H, W) {
  const dil = new Uint8Array(H * W);
  for (let r = 0; r < H; r++) {
    const r0 = Math.max(0, r - 1), r1 = Math.min(H - 1, r + 1);
    for (let c = 0; c < W; c++) {
      if (!mask[r * W + c]) continue;
      for (let rr = r0; rr <= r1; rr++) {
        const ro = rr * W;
        const cW = c === 0 ? W - 1 : c - 1;
        const cE = c === W - 1 ? 0 : c + 1;
        dil[ro + cW] = 1;
        dil[ro + c] = 1;
        dil[ro + cE] = 1;
      }
    }
  }
  const ero = new Uint8Array(H * W);
  for (let r = 1; r < H - 1; r++) {
    for (let c = 0; c < W; c++) {
      if (!dil[r * W + c]) continue;
      const cW = c === 0 ? W - 1 : c - 1;
      const cE = c === W - 1 ? 0 : c + 1;
      if (
        dil[(r - 1) * W + cW] && dil[(r - 1) * W + c] && dil[(r - 1) * W + cE] &&
        dil[r * W + cW] && dil[r * W + cE] &&
        dil[(r + 1) * W + cW] && dil[(r + 1) * W + c] && dil[(r + 1) * W + cE]
      ) {
        ero[r * W + c] = 1;
      }
    }
  }
  return ero;
}

/**
 * Zhang-Suen morphological thinning on a binary (H x W) mask with circular longitude wrap.
 */
function zhangSuenThin(maskIn, H, W, maxIter = 16) {
  const img = new Uint8Array(maskIn);
  const toDel = [];

  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false;
    for (let step = 0; step < 2; step++) {
      toDel.length = 0;
      for (let r = 1; r < H - 1; r++) {
        const ro = r * W;
        const ru = (r - 1) * W;
        const rd = (r + 1) * W;
        for (let c = 0; c < W; c++) {
          if (!img[ro + c]) continue;
          const cW = c === 0 ? W - 1 : c - 1;
          const cE = c === W - 1 ? 0 : c + 1;

          const p2 = img[ru + c];
          const p3 = img[ru + cE];
          const p4 = img[ro + cE];
          const p5 = img[rd + cE];
          const p6 = img[rd + c];
          const p7 = img[rd + cW];
          const p8 = img[ro + cW];
          const p9 = img[ru + cW];

          const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (B < 2 || B > 6) continue;

          const A =
            ((p2 === 0 && p3 === 1) ? 1 : 0) +
            ((p3 === 0 && p4 === 1) ? 1 : 0) +
            ((p4 === 0 && p5 === 1) ? 1 : 0) +
            ((p5 === 0 && p6 === 1) ? 1 : 0) +
            ((p6 === 0 && p7 === 1) ? 1 : 0) +
            ((p7 === 0 && p8 === 1) ? 1 : 0) +
            ((p8 === 0 && p9 === 1) ? 1 : 0) +
            ((p9 === 0 && p2 === 1) ? 1 : 0);
          if (A !== 1) continue;

          if (step === 0) {
            if (p2 * p4 * p6 === 0 && p4 * p6 * p8 === 0) toDel.push(ro + c);
          } else {
            if (p2 * p4 * p8 === 0 && p2 * p6 * p8 === 0) toDel.push(ro + c);
          }
        }
      }
      if (toDel.length > 0) {
        changed = true;
        for (let i = 0; i < toDel.length; i++) img[toDel[i]] = 0;
      }
    }
    if (!changed) break;
  }
  return img;
}

/**
 * Trace 8-connected skeleton pixels into ordered polylines (with circular longitude wrap!).
 */
function traceSkeleton(skel, H, W) {
  const nodes = [];
  const adj = new Map();
  for (let r = 0; r < H; r++) {
    const ro = r * W;
    for (let c = 0; c < W; c++) {
      if (skel[ro + c]) {
        const id = ro + c;
        nodes.push(id);
        adj.set(id, []);
      }
    }
  }
  if (nodes.length === 0) return [];

  for (const id of nodes) {
    const r = Math.floor(id / W);
    const c = id - r * W;
    const list = adj.get(id);
    for (let dr = -1; dr <= 1; dr++) {
      const rr = r + dr;
      if (rr < 0 || rr >= H) continue;
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        let cc = c + dc;
        if (cc < 0) cc = W - 1;
        else if (cc >= W) cc = 0;
        const nid = rr * W + cc;
        if (adj.has(nid)) list.push(nid);
      }
    }
  }

  const visited = new Set();
  const edgeKey = (a, b) => (a < b ? `${a}_${b}` : `${b}_${a}`);
  const paths = [];

  // Start from endpoints & junctions first
  for (const start of nodes) {
    if (adj.get(start).length === 2) continue;
    for (const nb of adj.get(start)) {
      const ek = edgeKey(start, nb);
      if (visited.has(ek)) continue;
      visited.add(ek);
      const path = [start, nb];
      let prev = start, cur = nb;
      while (adj.get(cur).length === 2) {
        const nbrs = adj.get(cur);
        const nxt = nbrs[0] === prev ? nbrs[1] : nbrs[0];
        const ek2 = edgeKey(cur, nxt);
        if (visited.has(ek2)) break;
        visited.add(ek2);
        path.push(nxt);
        prev = cur;
        cur = nxt;
      }
      paths.push(path);
    }
  }

  // Remaining closed loops
  for (const start of nodes) {
    for (const nb of adj.get(start)) {
      const ek = edgeKey(start, nb);
      if (visited.has(ek)) continue;
      visited.add(ek);
      const path = [start, nb];
      let prev = start, cur = nb;
      while (true) {
        const cands = adj.get(cur).filter((x) => x !== prev);
        if (cands.length === 0) break;
        const nxt = cands[0];
        const ek2 = edgeKey(cur, nxt);
        if (visited.has(ek2)) break;
        visited.add(ek2);
        path.push(nxt);
        prev = cur;
        cur = nxt;
      }
      paths.push(path);
    }
  }

  return paths;
}

export function formatGfsTimestamps(refTime, fhr = 0) {
  const fhrNum = Number.isFinite(Number(fhr)) ? Math.round(Number(fhr)) : 0;
  const fhrStr = `F${String(fhrNum).padStart(3, "0")}`;
  let baseDate = null;
  if (refTime) {
    const d = new Date(refTime);
    if (!Number.isNaN(d.getTime())) baseDate = d;
  }
  if (!baseDate) {
    return {
      runUtc: "Unknown UTC",
      validUtc: "Unknown UTC",
      runIso: "",
      validIso: "",
      fhr: fhrNum,
      fhrStr,
      label: `Run: Unknown | ${fhrStr} | Valid: Unknown`,
      shortLabel: fhrStr,
      fileTag: `gfs_${fhrStr}`,
      validMs: fhrNum * 3600000,
    };
  }
  const fmtZ = (d) =>
    `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}-${String(d.getUTCDate()).padStart(2, "0")} ${String(d.getUTCHours()).padStart(2, "0")}Z`;
  const fmtCompact = (d) =>
    `${d.getUTCFullYear()}${String(d.getUTCMonth() + 1).padStart(2, "0")}${String(d.getUTCDate()).padStart(2, "0")}_${String(d.getUTCHours()).padStart(2, "0")}Z`;
  const validDate = new Date(baseDate.getTime() + fhrNum * 3600000);
  const runUtc = fmtZ(baseDate);
  const validUtc = fmtZ(validDate);
  return {
    runUtc,
    validUtc,
    runIso: baseDate.toISOString(),
    validIso: validDate.toISOString(),
    fhr: fhrNum,
    fhrStr,
    label: `Run: ${runUtc} | ${fhrStr} | Valid: ${validUtc}`,
    shortLabel: `${fhrStr} (${String(validDate.getUTCHours()).padStart(2, "0")}Z)`,
    fileTag: `${fmtCompact(baseDate)}_${fhrStr}`,
    validMs: validDate.getTime(),
  };
}

function hexToKmlColor(hex, alphaHex = "ff") {
  const h = hex.replace("#", "").padStart(6, "0");
  const rr = h.slice(0, 2);
  const gg = h.slice(2, 4);
  const bb = h.slice(4, 6);
  return `${alphaHex}${bb}${gg}${rr}`.toLowerCase();
}

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Build a complete Google Earth / GIS `.kml` document preserving exact boundary colors,
 * UTC timestamps (<TimeStamp>), per-class folders, and a rich HTML color-swatch Legend card.
 */
export function buildKmlFromGeoJson(geojson, visibleLayers = null) {
  const meta = geojson.metadata || {};
  const tsLabel = meta.timestamp_label || "FrontFinder AI Global Analysis";
  const validIso = meta.valid_time_utc || "";
  const features = (geojson.features || []).filter((f) => {
    const code = f.properties?.boundary_code;
    return !visibleLayers || visibleLayers[code] !== false;
  });

  // Group features by boundary_code
  const byCode = {};
  for (const code of ALL_BOUNDARIES) byCode[code] = [];
  for (const f of features) {
    const c = f.properties?.boundary_code;
    if (byCode[c]) byCode[c].push(f);
  }

  // Build HTML legend table for Document description (visible in Google Earth & GIS tools)
  const legendRows = ALL_BOUNDARIES.map((code) => {
    const st = BOUNDARY_STYLE[code];
    const cnt = byCode[code].length;
    const styleLabel = st.dash.length ? "dashed" : "solid";
    return `<tr><td style="padding:3px 6px;"><span style="display:inline-block;width:24px;height:4px;background:${st.color};vertical-align:middle;border-radius:2px;"></span></td><td style="padding:3px 6px;"><b>${code}</b></td><td style="padding:3px 6px;">${st.name} (${styleLabel})</td><td style="padding:3px 6px;text-align:right;">${cnt}</td></tr>`;
  }).join("");

  const descHtml = `<div style="font-family:sans-serif;font-size:12px;">
    <h3 style="margin:0 0 4px 0;">FrontFinder AI — 9-Boundary Synoptic &amp; Tropical Analysis</h3>
    <p style="margin:0 0 8px 0;"><b>${escapeXml(tsLabel)}</b></p>
    <table style="border-collapse:collapse;font-size:11px;">
      <thead><tr style="border-bottom:1px solid #999;"><th>Color</th><th>Code</th><th>Boundary Type</th><th>Lines</th></tr></thead>
      <tbody>${legendRows}</tbody>
    </table>
  </div>`;

  const stylesXml = ALL_BOUNDARIES.map((code) => {
    const st = BOUNDARY_STYLE[code];
    const kmlCol = hexToKmlColor(st.color, "ff");
    const width = (st.width * 1.35).toFixed(1);
    return `  <Style id="style_${code}">
    <LineStyle>
      <color>${kmlCol}</color>
      <width>${width}</width>
    </LineStyle>
  </Style>`;
  }).join("\n");

  const foldersXml = ALL_BOUNDARIES.map((code) => {
    const list = byCode[code];
    if (list.length === 0) return "";
    const st = BOUNDARY_STYLE[code];
    const pms = list.map((feat, idx) => {
      const p = feat.properties || {};
      const coords = (feat.geometry?.coordinates || [])
        .map(([lon, lat]) => `${lon},${lat},0`)
        .join(" ");
      const tsTag = validIso ? `      <TimeStamp><when>${escapeXml(validIso)}</when></TimeStamp>\n` : "";
      return `    <Placemark>
      <name>${escapeXml(`${code} #${idx + 1} (${p.length_km ?? 0} km)`)}</name>
      <description><![CDATA[<b>${escapeXml(st.name)} (${code})</b><br/>${escapeXml(tsLabel)}<br/>Length: ${p.length_km ?? 0} km | Max Cal Prob: ${Math.round((p.max_prob_cal ?? 0) * 100)}% | Model: ${escapeXml(p.source_model || st.source)}]]></description>
${tsTag}      <styleUrl>#style_${code}</styleUrl>
      <LineString>
        <tessellate>1</tessellate>
        <coordinates>${coords}</coordinates>
      </LineString>
    </Placemark>`;
    }).join("\n");

    return `  <Folder>
    <name>${escapeXml(`${code} — ${st.name} (${list.length})`)}</name>
${pms}
  </Folder>`;
  }).filter(Boolean).join("\n");

  const docTs = validIso ? `  <TimeStamp><when>${escapeXml(validIso)}</when></TimeStamp>\n` : "";
  return `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <name>${escapeXml(`FrontFinder AI | ${tsLabel}`)}</name>
  <description><![CDATA[${descHtml}]]></description>
${docTs}${stylesXml}
${foldersXml}
</Document>
</kml>
`;
}

/**
 * Vectorize all 9 boundary probability grids (on 0.5-deg display grid: 361 x 720 for ultra-fast interactive re-thresholding!)
 * into smoothed polylines + RFC 7946 GeoJSON FeatureCollection with UTC timestamps & legend metadata.
 */
export function vectorizeAll9Boundaries(rawProbMaps, calProbMaps, H, W, latStart, dLat, dLon, thresholds, metaInfo) {
  const polylines = {};
  const features = [];
  const ts = formatGfsTimestamps(metaInfo?.refTime, metaInfo?.fhr ?? 0);

  for (const code of ALL_BOUNDARIES) {
    polylines[code] = [];
    const rawP = rawProbMaps[code];
    const calP = calProbMaps[code];
    if (!rawP) continue;

    const thr = thresholds[code] ?? DEFAULT_THRESHOLDS[code];
    const sigma = (code === "ITCZ" || code === "MT") ? 1.2 : 0.8;
    const sm = gaussianSmooth2D(rawP, H, W, sigma);

    const mask = new Uint8Array(H * W);
    let any = false;
    for (let i = 0; i < sm.length; i++) {
      if (sm[i] >= thr) {
        mask[i] = 1;
        any = true;
      }
    }
    if (!any) continue;

    const closed = binaryCloseCirc(mask, H, W);
    const skel = zhangSuenThin(closed, H, W);
    const paths = traceSkeleton(skel, H, W);

    const minKm = (code === "ITCZ" || code === "MT") ? 360 : (code === "DL" || code === "TT" ? 200 : 240);
    const st = BOUNDARY_STYLE[code];

    for (const p of paths) {
      if (p.length < 3) continue;
      const pts360 = [];
      let maxCal = 0, sumCal = 0;
      for (const id of p) {
        const r = Math.floor(id / W);
        const c = id - r * W;
        const lon = c * dLon;
        const lat = latStart - r * dLat;
        pts360.push([lon, lat]);
        const cp = calP ? calP[id] : rawP[id];
        if (cp > maxCal) maxCal = cp;
        sumCal += cp;
      }
      const lenKm = polylineLengthKm(pts360);
      if (lenKm < minKm) continue;

      const smoothed = chaikinSmooth(pts360, 2);
      polylines[code].push(smoothed);

      // Split into RFC 7946 [-180, 180] antimeridian-safe GeoJSON segments
      const rfcSegs = splitAntimeridianRFC7946(smoothed);
      for (const seg of rfcSegs) {
        features.push({
          type: "Feature",
          geometry: { type: "LineString", coordinates: seg },
          properties: {
            boundary_code: code,
            boundary_name: st.name,
            source_model: st.source,
            stroke: st.color,
            line_style: st.dash.length ? "dashed" : "solid",
            length_km: Math.round(lenKm),
            max_prob_cal: Number(maxCal.toFixed(3)),
            mean_prob_cal: Number((sumCal / p.length).toFixed(3)),
            run_time_utc: ts.runIso,
            valid_time_utc: ts.validIso,
            forecast_hour: ts.fhr,
            timestamp_label: ts.label,
          },
        });
      }
    }
  }

  const legend = ALL_BOUNDARIES.map((code) => ({
    code,
    name: BOUNDARY_STYLE[code].name,
    color: BOUNDARY_STYLE[code].color,
    line_style: BOUNDARY_STYLE[code].dash.length ? "dashed" : "solid",
    source_model: BOUNDARY_STYLE[code].source,
    count: polylines[code].length,
  }));

  return {
    polylines,
    geojson: {
      type: "FeatureCollection",
      metadata: {
        generator: "FrontFinder AI Offline Browser PWA (model_8_lite + model_9_trop)",
        run_time_utc: ts.runIso,
        valid_time_utc: ts.validIso,
        forecast_hour: ts.fhr,
        timestamp_label: ts.label,
        boundary_classes: ALL_BOUNDARIES,
        legend,
      },
      features,
    },
  };
}

function splitAntimeridianRFC7946(pts360) {
  const segs = [];
  let cur = [];
  const to180 = (lon) => (lon > 180 ? lon - 360 : lon);
  for (let i = 0; i < pts360.length; i++) {
    const [lon360, lat] = pts360[i];
    const lon180 = to180(lon360);
    if (i > 0) {
      const prev180 = to180(pts360[i - 1][0]);
      if (Math.abs(lon180 - prev180) > 180) {
        if (cur.length >= 2) segs.push(cur);
        cur = [];
      }
    }
    cur.push([Number(lon180.toFixed(3)), Number(lat.toFixed(3))]);
  }
  if (cur.length >= 2) segs.push(cur);
  return segs;
}

/**
 * Lightweight Marching Squares 4 hPa MSLP isobar segment extractor on (H x W) 1.0-deg smoothed MSLP grid.
 */
export function extractIsobarSegments(mslpGrid, H, W, latStart = 90, dLat = 1.0, dLon = 1.0, stepHpa = 4) {
  const sm = gaussianSmooth2D(mslpGrid, H, W, 1.4);
  const levels = [];
  for (let lv = 960; lv <= 1048; lv += stepHpa) levels.push(lv);

  const out = [];
  for (const lv of levels) {
    const segs = [];
    for (let r = 0; r < H - 1; r++) {
      const lat0 = latStart - r * dLat;
      const lat1 = latStart - (r + 1) * dLat;
      const ro0 = r * W, ro1 = (r + 1) * W;
      for (let c = 0; c < W; c++) {
        const c1 = (c + 1) % W;
        const v00 = sm[ro0 + c], v10 = sm[ro0 + c1];
        const v01 = sm[ro1 + c], v11 = sm[ro1 + c1];

        let idx = 0;
        if (v00 >= lv) idx |= 1;
        if (v10 >= lv) idx |= 2;
        if (v11 >= lv) idx |= 4;
        if (v01 >= lv) idx |= 8;
        if (idx === 0 || idx === 15) continue;

        const lon0 = c * dLon;
        const lon1 = lon0 + dLon;
        const interp = (a, b) => Math.abs(b - a) < 1e-6 ? 0.5 : (lv - a) / (b - a);

        const top = () => [lon0 + interp(v00, v10) * dLon, lat0];
        const right = () => [lon1, lat0 - interp(v10, v11) * dLat];
        const bot = () => [lon0 + interp(v01, v11) * dLon, lat1];
        const left = () => [lon0, lat0 - interp(v00, v01) * dLat];

        const addSeg = (pA, pB) => segs.push([pA[0], pA[1], pB[0], pB[1]]);
        switch (idx) {
          case 1: case 14: addSeg(top(), left()); break;
          case 2: case 13: addSeg(top(), right()); break;
          case 3: case 12: addSeg(left(), right()); break;
          case 4: case 11: addSeg(right(), bot()); break;
          case 5: addSeg(top(), right()); addSeg(left(), bot()); break;
          case 6: case 9: addSeg(top(), bot()); break;
          case 7: case 8: addSeg(left(), bot()); break;
          case 10: addSeg(top(), left()); addSeg(right(), bot()); break;
        }
      }
    }
    if (segs.length > 0) out.push({ level: lv, segs });
  }
  return out;
}

// =============================================================================
// NOAA v4/v5 SYMBOLOGY PHYSICS: FRONT ORIENTATION & SYNOPTIC/TROPICAL H/L/C/A
// =============================================================================
function sampleGrid05Bilinear(field, H, W, lon360, lat) {
  const latC = Math.max(-89.5, Math.min(89.5, lat));
  const lonC = ((lon360 % 360) + 360) % 360;
  const r = (90.0 - latC) * 2.0;
  const c = lonC * 2.0;
  const r0 = Math.floor(r);
  const c0 = Math.floor(c) % W;
  const r1 = Math.min(r0 + 1, H - 1);
  const c1 = (c0 + 1) % W;
  const dr = r - r0;
  const dc = c - Math.floor(c);
  const v00 = field[r0 * W + c0], v01 = field[r0 * W + c1];
  const v10 = field[r1 * W + c0], v11 = field[r1 * W + c1];
  return (1 - dr) * ((1 - dc) * v00 + dc * v01) + dr * ((1 - dc) * v10 + dc * v11);
}

function offsetLonLatKm(lon360, lat, dxKm, dyKm) {
  const nLat = Math.max(-89.5, Math.min(89.5, lat + dyKm / 111.32));
  const cosL = Math.max(0.15, Math.cos((lat * Math.PI) / 180));
  const nLon = (((lon360 + dxKm / (111.32 * cosL)) % 360) + 360) % 360;
  return [nLon, nLat];
}

/**
 * Detect synoptic L/H, Greenland/Antarctic polar highs, and tropical C/A centers on the 0.5-deg global grid.
 * Uses documented TC genesis research (Knaff & Zehr 2007; Dvorak 1984; Ullrich & Zarzycki 2017):
 *   - Tropical A: never stamps pressure value
 *   - Tropical C: stamps pressure value ONLY if oceanic/coastal (sp >= 950 hPa), MSLP <= 1004 hPa,
 *     and (core 3-deg max sfc wind >= 15.0 m/s OR deep core MSLP <= 999 hPa).
 */
export function detectPressureCenters(symFields) {
  if (!symFields || !symFields.mslp05 || !symFields.sp05) return { lows: [], highs: [] };
  const H = 361, W = 720;
  const mslpRaw = symFields.mslp05;
  const spRaw = symFields.sp05;
  const wspd = symFields.wspdSfc;

  const mslpSm = gaussianSmooth2D(mslpRaw, H, W, 3.0); // 1.5° sigma on 0.5° grid
  const mslpRead = gaussianSmooth2D(mslpRaw, H, W, 0.8);
  const spSm = gaussianSmooth2D(spRaw, H, W, 1.3);

  const ringPts = (radCells) => {
    const offs = [];
    for (let k = 0; k < 16; k++) {
      const a = (k * 2 * Math.PI) / 16;
      offs.push([Math.round(radCells * Math.sin(a)), Math.round(radCells * Math.cos(a))]);
    }
    return offs;
  };
  const r5 = ringPts(10);  // 5.0° on 0.5° grid
  const r10 = ringPts(20); // 10.0° on 0.5° grid

  const medianProm = (r, c, offs, isLow) => {
    const vals = new Float32Array(offs.length);
    for (let i = 0; i < offs.length; i++) {
      const rr = Math.max(0, Math.min(H - 1, r + offs[i][0]));
      const cc = ((c + offs[i][1]) % W + W) % W;
      vals[i] = mslpSm[rr * W + cc];
    }
    vals.sort();
    const med = 0.5 * (vals[7] + vals[8]);
    return isLow ? (med - mslpSm[r * W + c]) : (mslpSm[r * W + c] - med);
  };

  const localMinSp = (r, c) => {
    let mn = 2000;
    for (let dr = -2; dr <= 2; dr++) {
      const rr = Math.max(0, Math.min(H - 1, r + dr));
      for (let dc = -2; dc <= 2; dc++) {
        const cc = ((c + dc) % W + W) % W;
        const v = spRaw[rr * W + cc];
        if (v < mn) mn = v;
      }
    }
    return mn;
  };

  const maxCoreWind = (r, c) => {
    if (!wspd) return 0;
    let mx = 0;
    for (let dr = -6; dr <= 6; dr++) {
      const rr = Math.max(0, Math.min(H - 1, r + dr));
      for (let dc = -6; dc <= 6; dc++) {
        const cc = ((c + dc) % W + W) % W;
        const v = wspd[rr * W + cc];
        if (v > mx) mx = v;
      }
    }
    return mx;
  };

  const winR = 6; // 6.5° x 6.5° window on 0.5° grid
  const lows = [], highs = [];

  for (let r = 20; r <= 346; r++) { // 80°N .. -83°S
    const lat = 90.0 - r * 0.5;
    const ro = r * W;
    for (let c = 0; c < W; c++) {
      const val = mslpSm[ro + c];
      let isMin = true, isMax = true;
      for (let dr = -winR; dr <= winR && (isMin || isMax); dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= H) continue;
        const rro = rr * W;
        for (let dc = -winR; dc <= winR; dc++) {
          if (dr === 0 && dc === 0) continue;
          const cc = ((c + dc) % W + W) % W;
          const v = mslpSm[rro + cc];
          if (v < val) isMin = false;
          if (v > val) isMax = false;
          if (!isMin && !isMax) break;
        }
      }
      if (!isMin && !isMax) continue;

      const spVal = spSm[ro + c];
      const spMinLoc = localMinSp(r, c);
      const terrainStd = spVal >= 865.0 && spMinLoc >= 840.0;
      const lon360 = c * 0.5;
      const lon180 = lon360 > 180 ? lon360 - 360 : lon360;
      const inTrop = Math.abs(lat) <= 23.5;

      if (isMin) {
        const isAntLo = lat < -65.0 && lat >= -82.0 && spVal >= 640.0;
        if (!terrainStd && !isAntLo) continue;
        let valTrue = 2000;
        for (let dr = -1; dr <= 1; dr++) {
          const rr = Math.max(0, Math.min(H - 1, r + dr));
          for (let dc = -1; dc <= 1; dc++) {
            const cc = ((c + dc) % W + W) % W;
            if (mslpRead[rr * W + cc] < valTrue) valTrue = mslpRead[rr * W + cc];
          }
        }
        const p5 = medianProm(r, c, r5, true);
        const p10 = medianProm(r, c, r10, true);
        if (!terrainStd) {
          if (!(valTrue <= 985.0 && p5 >= 4.0 && p10 >= 7.0)) continue;
        } else if (!(valTrue <= 1013.5 && (p5 >= 2.0 || p10 >= 3.5))) {
          continue;
        }
        const coreWind = inTrop ? maxCoreWind(r, c) : 0;
        const isPotTC = inTrop && spMinLoc >= 950.0 && valTrue <= 1004.0 && (coreWind >= 15.0 || valTrue <= 999.0);
        lows.push({
          kind: inTrop ? "C" : "L",
          isLow: true,
          lon360, lon180, lat,
          pHpa: Math.round(valTrue),
          stampPressure: !inTrop || isPotTC,
          isAntarctic: lat < -65.0,
          score: p5 + 0.40 * p10 + Math.max(0, 1015.0 - valTrue) * 0.20,
        });
      } else if (isMax) {
        const isGrnHi = lat > 62.0 && spVal >= 680.0;
        const isAntHi = lat < -65.0 && lat >= -83.5 && spVal >= 540.0;
        if (!terrainStd && !isGrnHi && !isAntHi) continue;
        let valTrue = 0;
        for (let dr = -1; dr <= 1; dr++) {
          const rr = Math.max(0, Math.min(H - 1, r + dr));
          for (let dc = -1; dc <= 1; dc++) {
            const cc = ((c + dc) % W + W) % W;
            if (mslpRead[rr * W + cc] > valTrue) valTrue = mslpRead[rr * W + cc];
          }
        }
        if (Math.abs(lat) < 14.0 && valTrue < 1020.0) continue;
        const p5 = medianProm(r, c, r5, false);
        const p10 = medianProm(r, c, r10, false);
        if (!terrainStd) {
          if (isAntHi) {
            if (!(valTrue >= 1020.0 && p5 >= 2.2 && p10 >= 6.0)) continue;
          } else if (!(valTrue >= 1018.0 && p5 >= 2.0 && p10 >= 5.0)) {
            continue;
          }
        } else {
          const isOcean = spMinLoc >= 980.0;
          const ok = isOcean
            ? (valTrue >= 1018.0 && (p5 >= 1.3 || (p5 >= 0.65 && p10 >= 1.6)))
            : (valTrue >= 1017.0 && (p5 >= 1.8 || (p5 >= 1.2 && p10 >= 2.8)));
          if (!ok) continue;
        }
        highs.push({
          kind: inTrop ? "A" : "H",
          isLow: false,
          lon360, lon180, lat,
          pHpa: Math.round(valTrue),
          stampPressure: !inTrop,
          isAntarctic: isAntHi,
          score: p5 + 0.55 * p10 + Math.max(0, valTrue - 1014.0) * 0.25,
        });
      }
    }
  }

  lows.sort((a, b) => b.score - a.score);
  highs.sort((a, b) => b.score - a.score);
  return { lows, highs };
}

/**
 * Physically orient CF/WF/SF/OF/DL polylines so geographic LEFT-hand normal (+n_L)
 * points in the true NOAA pip direction across both Northern and Southern Hemispheres.
 */
export function orientPolylinesPhysically(polylines, symFields, lowCenters) {
  if (!symFields || !symFields.T850) return polylines;
  const H = 361, W = 720;
  const T850 = symFields.T850;
  const Tsfc = symFields.Tsfc;
  const te850 = symFields.thetaE850;
  const Td = symFields.TdSfc;
  const u850 = symFields.u850, v850 = symFields.v850;
  const usfc = symFields.usfc, vsfc = symFields.vsfc;

  const oriented = {};
  for (const code of ALL_BOUNDARIES) {
    const lines = polylines[code] || [];
    if (!["CF", "WF", "SF", "OF", "DL"].includes(code)) {
      oriented[code] = lines;
      continue;
    }
    const out = [];
    for (const pts of lines) {
      if (pts.length < 2) { out.push(pts); continue; }
      let vT8 = 0, vTs = 0, vTe8 = 0, vTd = 0, vW8 = 0, vWs = 0, vCyc = 0, totL = 0;
      const step = Math.max(1, Math.floor(pts.length / 22));
      for (let i = 0; i < pts.length - 1; i += step) {
        const j = Math.min(i + step, pts.length - 1);
        const [lon0, lat0] = pts[i], [lon1, lat1] = pts[j];
        let dlon = ((lon1 - lon0 + 180) % 360 + 360) % 360 - 180;
        const dlat = lat1 - lat0;
        const mLat = 0.5 * (lat0 + lat1);
        const mLon = ((lon0 + 0.5 * dlon) % 360 + 360) % 360;
        const cosL = Math.max(0.15, Math.cos((mLat * Math.PI) / 180));
        const dx = dlon * 111.32 * cosL, dy = dlat * 111.32;
        const segL = Math.hypot(dx, dy);
        if (segL < 1.0) continue;
        const nlx = -dy / segL, nly = dx / segL;
        totL += segL;

        if (u850 && v850) {
          vW8 += segL * (sampleGrid05Bilinear(u850, H, W, mLon, mLat) * nlx + sampleGrid05Bilinear(v850, H, W, mLon, mLat) * nly);
        }
        if (usfc && vsfc) {
          vWs += segL * (sampleGrid05Bilinear(usfc, H, W, mLon, mLat) * nlx + sampleGrid05Bilinear(vsfc, H, W, mLon, mLat) * nly);
        }

        if (code === "CF" || code === "WF" || code === "SF") {
          for (const [dk, wd] of [[65, 0.35], [130, 0.40], [200, 0.25]]) {
            const [lL, aL] = offsetLonLatKm(mLon, mLat, nlx * dk, nly * dk);
            const [lR, aR] = offsetLonLatKm(mLon, mLat, -nlx * dk, -nly * dk);
            vT8 += segL * wd * (sampleGrid05Bilinear(T850, H, W, lL, aL) - sampleGrid05Bilinear(T850, H, W, lR, aR));
            if (Tsfc) vTs += segL * wd * (sampleGrid05Bilinear(Tsfc, H, W, lL, aL) - sampleGrid05Bilinear(Tsfc, H, W, lR, aR));
            if (te850) vTe8 += segL * wd * (sampleGrid05Bilinear(te850, H, W, lL, aL) - sampleGrid05Bilinear(te850, H, W, lR, aR));
          }
        } else if (code === "DL" && Td) {
          for (const [dk, wd] of [[55, 0.65], [110, 0.35]]) {
            const [lL, aL] = offsetLonLatKm(mLon, mLat, nlx * dk, nly * dk);
            const [lR, aR] = offsetLonLatKm(mLon, mLat, -nlx * dk, -nly * dk);
            vTd += segL * wd * (sampleGrid05Bilinear(Td, H, W, lL, aL) - sampleGrid05Bilinear(Td, H, W, lR, aR));
          }
        } else if (code === "OF" && lowCenters && lowCenters.length > 0) {
          let bestD = 1600, bestL = null;
          for (const lc of lowCenters) {
            const d = haversineKm(mLon, mLat, lc.lon360, lc.lat);
            if (d < bestD) { bestD = d; bestL = lc; }
          }
          if (bestL && bestD > 30) {
            const rlon = ((mLon - bestL.lon360 + 180) % 360 + 360) % 360 - 180;
            const rlat = mLat - bestL.lat;
            const rx = rlon * 111.32 * cosL, ry = rlat * 111.32;
            const rm = Math.hypot(rx, ry);
            if (rm > 1) {
              const cx = mLat >= 0 ? -ry / rm : ry / rm;
              const cy = mLat >= 0 ? rx / rm : -rx / rm;
              vCyc += segL * (cx * nlx + cy * nly);
            }
          }
        }
      }
      const inv = 1 / Math.max(totL, 1);
      const aT8 = vT8 * inv, aTs = vTs * inv, aTe8 = vTe8 * inv, aTd = vTd * inv;
      const aW8 = vW8 * inv, aWs = vWs * inv, aCyc = vCyc * inv;
      const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
      let flip = false;
      if (code === "CF") {
        flip = (0.70 * clip(aT8 / 2.0, -2.5, 2.5) + 0.25 * clip(aTe8 / 5.0, -2.0, 2.0) + 0.85 * clip(aW8 / 6.0, -2.5, 2.5) + 0.30 * clip(aWs / 5.0, -2.0, 2.0)) < 0;
      } else if (code === "WF") {
        flip = (-0.80 * clip(aT8 / 2.0, -2.5, 2.5) - 0.25 * clip(aTe8 / 5.0, -2.0, 2.0) + 0.50 * clip(aW8 / 6.0, -2.0, 2.0)) < 0;
      } else if (code === "SF") {
        flip = (0.75 * aT8 + 0.25 * aTs) < 0;
      } else if (code === "DL") {
        flip = aTd < 0;
      } else if (code === "OF") {
        flip = (1.6 * aCyc + 0.15 * clip(aW8, -15, 15)) < 0;
      }
      out.push(flip ? pts.slice().reverse() : pts);
    }
    oriented[code] = out;
  }
  return oriented;
}

export function filterCentersForZoom(centers, zoom) {
  if (!centers) return { lows: [], highs: [] };
  const isGlobal = zoom < 1.8;
  const minSame = isGlobal ? 1250 : 750;
  const minCross = isGlobal ? 850 : 520;
  const keepNMS = (list, existing, minS, minC, maxN) => {
    const out = [];
    for (const c of list) {
      if (out.some((k) => haversineKm(c.lon360, c.lat, k.lon360, k.lat) < minS)) continue;
      if (existing.some((k) => haversineKm(c.lon360, c.lat, k.lon360, k.lat) < minC)) continue;
      out.push(c);
      if (out.length >= maxN) break;
    }
    return out;
  };
  if (isGlobal) {
    const extraL = centers.lows.filter((c) => Math.abs(c.lat) > 23.5);
    const tropL = centers.lows.filter((c) => Math.abs(c.lat) <= 23.5);
    const midH = centers.highs.filter((c) => Math.abs(c.lat) > 23.5 && !c.isAntarctic);
    const tropH = centers.highs.filter((c) => Math.abs(c.lat) <= 23.5);
    const antH = centers.highs.filter((c) => c.isAntarctic);
    const kLE = keepNMS(extraL, [], 1250, 850, 20);
    const kLT = keepNMS(tropL, [], 1400, 950, 4);
    const lows = kLE.concat(kLT);
    const kHE = keepNMS(midH, kLE, 1250, 850, 18);
    const kHT = keepNMS(tropH, kLT, 1400, 950, 3);
    const kHA = keepNMS(antH, [], 1800, 1000, 2);
    return { lows, highs: kHE.concat(kHT, kHA) };
  }
  const lows = keepNMS(centers.lows, [], minSame, minCross, 35);
  const highs = keepNMS(centers.highs, lows, minSame, minCross, 35);
  return { lows, highs };
}
