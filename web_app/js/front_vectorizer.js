/**
 * FrontFinder AI — Pure-JS Front Skeletonizer, Chaikin Smoother, RFC 7946 GeoJSON & MSLP Isobar Extractor
 */

import { gaussianSmooth2D } from "./meteo_physics.js";

export const ALL_BOUNDARIES = ["CF", "WF", "SF", "OF", "TROF", "DL", "TT", "ITCZ", "MT"];

export const BOUNDARY_STYLE = {
  CF:   { name: "Cold Front",           color: "#2563EB", dash: [],      width: 2.5, source: "model_8_lite" },
  WF:   { name: "Warm Front",           color: "#EF4444", dash: [],      width: 2.5, source: "model_8_lite" },
  SF:   { name: "Stationary Front",     color: "#22C55E", dash: [],      width: 2.4, source: "model_8_lite" },
  OF:   { name: "Occluded Front",       color: "#A855F7", dash: [],      width: 2.5, source: "model_8_lite" },
  TROF: { name: "Surface Trough",       color: "#B45309", dash: [7, 4],  width: 1.9, source: "model_8_lite" },
  DL:   { name: "Dryline",              color: "#F59E0B", dash: [8, 3, 2, 3], width: 2.2, source: "model_8_lite" },
  TT:   { name: "Tropical Wave / TT",   color: "#FB923C", dash: [6, 4],  width: 2.2, source: "model_8_lite+model_9_trop" },
  ITCZ: { name: "ITCZ / NETWC",         color: "#06B6D4", dash: [],      width: 3.0, source: "model_9_trop" },
  MT:   { name: "Monsoonal Trough",     color: "#F43F5E", dash: [10, 4, 2, 4], width: 3.0, source: "model_9_trop" },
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

/**
 * Vectorize all 9 boundary probability grids (on 0.5-deg display grid: 361 x 720 for ultra-fast interactive re-thresholding!)
 * into smoothed polylines + RFC 7946 GeoJSON FeatureCollection.
 */
export function vectorizeAll9Boundaries(rawProbMaps, calProbMaps, H, W, latStart, dLat, dLon, thresholds, metaInfo) {
  const polylines = {};
  const features = [];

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
            length_km: Math.round(lenKm),
            max_prob_cal: Number(maxCal.toFixed(3)),
            mean_prob_cal: Number((sumCal / p.length).toFixed(3)),
            init_time_utc: metaInfo?.refTime || "",
            forecast_hour: metaInfo?.fhr ?? 0,
          },
        });
      }
    }
  }

  return {
    polylines,
    geojson: {
      type: "FeatureCollection",
      metadata: {
        generator: "FrontFinder AI Offline Browser PWA (model_8_lite + model_9_trop)",
        init_time_utc: metaInfo?.refTime || "",
        forecast_hour: metaInfo?.fhr ?? 0,
        boundary_classes: ALL_BOUNDARIES,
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
