/**
 * FrontFinder AI — Pure Zero-Dependency Client-Side GRIB2 Decoder (ES Module)
 *
 * Decodes real NOAA GFS 0.25° GRIB2 files directly inside the browser (Web Worker or main thread)
 * with ZERO server, ZERO WASM C-library dependencies, and low-RAM File.slice() scanning
 * (handles both 27 MB 29-record subsets AND full 524 MB operational GFS GRIB2 files!).
 *
 * Supported WMO GRIB2 Data Representation Templates:
 *   - Template 5.0: Grid Point Data — Simple Packing
 *   - Template 5.2: Grid Point Data — Complex Packing
 *   - Template 5.3: Grid Point Data — Complex Packing and Spatial Differencing (1st & 2nd order,
 *                   used by 100% of operational NOAA GFS 0.25° synoptic & tropical records)
 */

// Target fields needed for Global 9-Boundary inference (model_8_lite + model_9_trop)
export const REQUIRED_FIELD_SPECS = [
  // Isobaric 1000, 950, 900, 850 hPa
  ...([1000, 950, 900, 850].flatMap((lvl) => [
    { key: `TMP_${lvl}`,  disc: 0, cat: 0, num: 0, lvlType: 100, lvlPa: lvl * 100 },
    { key: `RH_${lvl}`,   disc: 0, cat: 1, num: 1, lvlType: 100, lvlPa: lvl * 100 },
    { key: `UGRD_${lvl}`, disc: 0, cat: 2, num: 2, lvlType: 100, lvlPa: lvl * 100 },
    { key: `VGRD_${lvl}`, disc: 0, cat: 2, num: 3, lvlType: 100, lvlPa: lvl * 100 },
    { key: `HGT_${lvl}`,  disc: 0, cat: 3, num: 5, lvlType: 100, lvlPa: lvl * 100 },
  ])),
  // Surface pressure & 0.995 sigma level
  { key: "PRES_sfc",    disc: 0, cat: 3, num: 0, lvlType: 1,   lvlPa: 0 },
  { key: "TMP_sfc",     disc: 0, cat: 0, num: 0, lvlType: 104, lvlSigma: 0.995 },
  { key: "RH_sfc",      disc: 0, cat: 1, num: 1, lvlType: 104, lvlSigma: 0.995 },
  { key: "UGRD_sfc",    disc: 0, cat: 2, num: 2, lvlType: 104, lvlSigma: 0.995 },
  { key: "VGRD_sfc",    disc: 0, cat: 2, num: 3, lvlType: 104, lvlSigma: 0.995 },
  // MSLP + Tropical PWAT & 700/500 hPa VVEL
  { key: "PRMSL",       disc: 0, cat: 3, num: 1, lvlType: 101, lvlPa: 0 },
  { key: "PWAT",        disc: 0, cat: 1, num: 3, lvlType: 200, lvlPa: 0 },
  { key: "VVEL_700",    disc: 0, cat: 2, num: 8, lvlType: 100, lvlPa: 70000 },
  { key: "VVEL_500",    disc: 0, cat: 2, num: 8, lvlType: 100, lvlPa: 50000 },
];

// Fallback surface levels if a custom GRIB2 has 2m T/RH and 10m U/V instead of 0.995 sigma
const FALLBACK_SURFACE_SPECS = [
  { key: "TMP_sfc",  disc: 0, cat: 0, num: 0, lvlType: 103, lvlPa: 2 },
  { key: "RH_sfc",   disc: 0, cat: 1, num: 1, lvlType: 103, lvlPa: 2 },
  { key: "UGRD_sfc", disc: 0, cat: 2, num: 2, lvlType: 103, lvlPa: 10 },
  { key: "VGRD_sfc", disc: 0, cat: 2, num: 3, lvlType: 103, lvlPa: 10 },
];

function readSignedMagInt16(dv, offset) {
  const raw = dv.getUint16(offset, false);
  const mag = raw & 0x7fff;
  return (raw & 0x8000) ? -mag : mag;
}

function readSignedMagIntN(bytes, offset, nOctets) {
  if (nOctets === 0) return 0;
  const first = bytes[offset];
  const isNeg = (first & 0x80) !== 0;
  let val = first & 0x7f;
  for (let i = 1; i < nOctets; i++) {
    val = val * 256 + bytes[offset + i];
  }
  return isNeg ? -val : val;
}

function readUnsignedIntN(bytes, offset, nOctets) {
  let val = 0;
  for (let i = 0; i < nOctets; i++) {
    val = val * 256 + bytes[offset + i];
  }
  return val;
}

class BitReader {
  constructor(bytes, byteOffset = 0) {
    this.bytes = bytes;
    this.bitPos = byteOffset * 8;
  }

  readBits(nBits) {
    if (nBits === 0) return 0;
    let val = 0;
    let remaining = nBits;
    while (remaining > 0) {
      const byteIdx = this.bitPos >> 3;
      const bitInByte = this.bitPos & 7;
      const avail = 8 - bitInByte;
      const take = remaining < avail ? remaining : avail;
      const shift = avail - take;
      const mask = (1 << take) - 1;
      val = (val * (1 << take)) + ((this.bytes[byteIdx] >> shift) & mask);
      this.bitPos += take;
      remaining -= take;
    }
    return val;
  }

  alignByte() {
    const rem = this.bitPos & 7;
    if (rem !== 0) {
      this.bitPos += (8 - rem);
    }
  }
}

function matchSpec(disc, cat, num, lvlType, lvlVal, specs) {
  for (const s of specs) {
    if (s.disc !== disc || s.cat !== cat || s.num !== num || s.lvlType !== lvlType) continue;
    if (s.lvlSigma !== undefined) {
      if (Math.abs(lvlVal - s.lvlSigma) < 0.01) return s.key;
    } else if (s.lvlType === 100 || s.lvlType === 103) {
      if (Math.abs(lvlVal - s.lvlPa) < 1.0) return s.key;
    } else {
      return s.key;
    }
  }
  return null;
}

/**
 * Unpack a single GRIB2 message buffer (Uint8Array) into grid metadata + Float32Array.
 */
export function decodeGrib2Message(msgBytes) {
  const dv = new DataView(msgBytes.buffer, msgBytes.byteOffset, msgBytes.byteLength);
  const disc = msgBytes[6];
  const msgLen = Number(dv.getBigUint64(8, false));

  let sPos = 16;
  let refTime = null;
  let fhr = 0;
  let ni = 0, nj = 0, lat1 = 90, lon1 = 0, lat2 = -90, lon2 = 359.75, di = 0.25, dj = 0.25, scanMode = 0;
  let pcat = -1, pnum = -1, lvlType = -1, lvlVal = 0;
  let sec5 = null;
  let bitmapBytes = null;
  let bitmapInd = 255;
  let sec7Offset = -1, sec7Len = 0;

  while (sPos < msgLen - 4) {
    if (msgBytes[sPos] === 0x37 && msgBytes[sPos + 1] === 0x37 && msgBytes[sPos + 2] === 0x37 && msgBytes[sPos + 3] === 0x37) {
      break;
    }
    const sLen = dv.getUint32(sPos, false);
    const sNum = msgBytes[sPos + 4];

    if (sNum === 1) {
      const year = dv.getUint16(sPos + 12, false);
      const month = msgBytes[sPos + 14];
      const day = msgBytes[sPos + 15];
      const hour = msgBytes[sPos + 16];
      const minute = msgBytes[sPos + 17];
      refTime = `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}T${String(hour).padStart(2, "0")}:${String(minute).padStart(2, "0")}Z`;
    } else if (sNum === 3) {
      const gdt = dv.getUint16(sPos + 12, false);
      if (gdt === 0) {
        // Lat/Lon equidistant cylindrical grid (Template 3.0)
        ni = dv.getUint32(sPos + 30, false);
        nj = dv.getUint32(sPos + 34, false);
        lat1 = readSignedMagIntN(msgBytes, sPos + 46, 4) / 1e6;
        lon1 = readSignedMagIntN(msgBytes, sPos + 50, 4) / 1e6;
        lat2 = readSignedMagIntN(msgBytes, sPos + 55, 4) / 1e6;
        lon2 = readSignedMagIntN(msgBytes, sPos + 59, 4) / 1e6;
        di = dv.getUint32(sPos + 63, false) / 1e6;
        dj = dv.getUint32(sPos + 67, false) / 1e6;
        scanMode = msgBytes[sPos + 71];
      }
    } else if (sNum === 4) {
      const pdt = dv.getUint16(sPos + 7, false);
      pcat = msgBytes[sPos + 9];
      pnum = msgBytes[sPos + 10];
      if (pdt === 0 || pdt === 8) {
        const unit = msgBytes[sPos + 17];
        const ft = dv.getInt32(sPos + 18, false);
        fhr = unit === 1 ? ft : (unit === 0 ? Math.round(ft / 60) : ft);
      }
      lvlType = msgBytes[sPos + 22];
      const sf = dv.getInt8(sPos + 23);
      const sv = dv.getUint32(sPos + 24, false);
      lvlVal = sv * Math.pow(10, -sf);
    } else if (sNum === 5) {
      const nPts = dv.getUint32(sPos + 5, false);
      const drt = dv.getUint16(sPos + 9, false);
      const R = dv.getFloat32(sPos + 11, false);
      const E = readSignedMagInt16(dv, sPos + 15);
      const D = readSignedMagInt16(dv, sPos + 17);
      const nBits = msgBytes[sPos + 19];
      sec5 = { nPts, drt, R, E, D, nBits, offset: sPos };
      if (drt === 2 || drt === 3) {
        sec5.missMgmt = msgBytes[sPos + 22];
        sec5.ng = dv.getUint32(sPos + 31, false);
        sec5.refGroupWidth = msgBytes[sPos + 35];
        sec5.bitsGroupWidth = msgBytes[sPos + 36];
        sec5.refGroupLen = dv.getUint32(sPos + 37, false);
        sec5.lenInc = msgBytes[sPos + 41];
        sec5.trueLastLen = dv.getUint32(sPos + 42, false);
        sec5.bitsScaledGroupLen = msgBytes[sPos + 46];
      }
      if (drt === 3) {
        sec5.orderSpatial = msgBytes[sPos + 47];
        sec5.extraOctets = msgBytes[sPos + 48];
      }
    } else if (sNum === 6) {
      bitmapInd = msgBytes[sPos + 5];
      if (bitmapInd === 0) {
        bitmapBytes = msgBytes.subarray(sPos + 6, sPos + sLen);
      }
    } else if (sNum === 7) {
      sec7Offset = sPos + 5;
      sec7Len = sLen - 5;
    }

    sPos += sLen;
  }

  if (!sec5 || sec7Offset < 0) {
    throw new Error("Incomplete GRIB2 message (missing Section 5 or 7).");
  }

  const totalGridPts = ni * nj;
  const nData = sec5.nPts;
  const scale2E = Math.pow(2, sec5.E);
  const scale10D = Math.pow(10, -sec5.D);
  const R = sec5.R;

  let packedInts = new Int32Array(nData);

  if (sec5.drt === 0) {
    // Template 5.0: Simple Packing
    const br = new BitReader(msgBytes, sec7Offset);
    if (sec5.nBits > 0) {
      for (let i = 0; i < nData; i++) {
        packedInts[i] = br.readBits(sec5.nBits);
      }
    }
  } else if (sec5.drt === 2 || sec5.drt === 3) {
    // Template 5.2 / 5.3: Complex Packing (+ optional 1st/2nd-order Spatial Differencing)
    let cursor = sec7Offset;
    let h1 = 0, h2 = 0, hMin = 0;
    const isSpatial = sec5.drt === 3 && sec5.orderSpatial > 0;
    if (isSpatial) {
      const hOct = sec5.extraOctets;
      h1 = readUnsignedIntN(msgBytes, cursor, hOct);
      cursor += hOct;
      if (sec5.orderSpatial === 2) {
        h2 = readUnsignedIntN(msgBytes, cursor, hOct);
        cursor += hOct;
      }
      hMin = readSignedMagIntN(msgBytes, cursor, hOct);
      cursor += hOct;
    }

    const br = new BitReader(msgBytes, cursor);
    const ng = sec5.ng;

    // 1. Group reference values
    const groupRefs = new Int32Array(ng);
    if (sec5.nBits > 0) {
      for (let g = 0; g < ng; g++) {
        groupRefs[g] = br.readBits(sec5.nBits);
      }
      br.alignByte();
    }

    // 2. Group widths
    const groupWidths = new Uint8Array(ng);
    for (let g = 0; g < ng; g++) {
      groupWidths[g] = sec5.refGroupWidth + (sec5.bitsGroupWidth > 0 ? br.readBits(sec5.bitsGroupWidth) : 0);
    }
    br.alignByte();

    // 3. Group lengths
    const groupLens = new Int32Array(ng);
    for (let g = 0; g < ng; g++) {
      const sc = sec5.bitsScaledGroupLen > 0 ? br.readBits(sec5.bitsScaledGroupLen) : 0;
      groupLens[g] = sec5.refGroupLen + sec5.lenInc * sc;
    }
    if (ng > 0) groupLens[ng - 1] = sec5.trueLastLen;
    br.alignByte();

    // 4. Packed group values
    let idx = 0;
    for (let g = 0; g < ng; g++) {
      const w = groupWidths[g];
      const L = groupLens[g];
      const ref = groupRefs[g];
      if (w === 0) {
        for (let j = 0; j < L && idx < nData; j++) {
          packedInts[idx++] = ref;
        }
      } else {
        for (let j = 0; j < L && idx < nData; j++) {
          packedInts[idx++] = ref + br.readBits(w);
        }
      }
    }

    // 5. Undo spatial differencing for Template 5.3
    if (isSpatial && nData > 0) {
      if (sec5.orderSpatial === 1) {
        packedInts[0] = h1;
        let prev = h1;
        for (let k = 1; k < nData; k++) {
          prev = prev + packedInts[k] + hMin;
          packedInts[k] = prev;
        }
      } else if (sec5.orderSpatial === 2) {
        packedInts[0] = h1;
        if (nData > 1) packedInts[1] = h2;
        let fPrev2 = h1;
        let fPrev1 = h2;
        for (let k = 2; k < nData; k++) {
          const cur = (2 * fPrev1) - fPrev2 + packedInts[k] + hMin;
          packedInts[k] = cur;
          fPrev2 = fPrev1;
          fPrev1 = cur;
        }
      }
    }
  } else {
    throw new Error(`Unsupported GRIB2 Data Representation Template 5.${sec5.drt}.`);
  }

  // Unscale into Float32Array (applying Section 6 bitmap if present)
  const values = new Float32Array(totalGridPts);
  if (bitmapInd === 0 && bitmapBytes) {
    let diIdx = 0;
    for (let i = 0; i < totalGridPts; i++) {
      const bit = (bitmapBytes[i >> 3] >> (7 - (i & 7))) & 1;
      if (bit) {
        values[i] = (R + packedInts[diIdx++] * scale2E) * scale10D;
      } else {
        values[i] = NaN;
      }
    }
  } else {
    for (let i = 0; i < totalGridPts; i++) {
      values[i] = (R + packedInts[i] * scale2E) * scale10D;
    }
  }

  // Normalize row ordering to North-to-South (90N -> -90S) if South-to-North scanned
  const isSouthToNorth = (scanMode & 0x40) !== 0;
  if (isSouthToNorth && nj > 1) {
    const flipped = new Float32Array(totalGridPts);
    for (let r = 0; r < nj; r++) {
      const srcRow = (nj - 1 - r) * ni;
      flipped.set(values.subarray(srcRow, srcRow + ni), r * ni);
    }
    values.set(flipped);
    const tmp = lat1; lat1 = lat2; lat2 = tmp;
  }

  return {
    disc, cat: pcat, num: pnum, lvlType, lvlVal,
    ni, nj, lat1, lon1, lat2, lon2, di, dj, scanMode,
    refTime, fhr, drt: sec5.drt,
    values,
  };
}

/**
 * Inspect only the lightweight header (~256 bytes) of a GRIB2 message to decide whether to decode it.
 * Enables streaming a full 524 MB operational GFS GRIB2 file via File.slice() using < 30 MB RAM!
 */
function peekGrib2Header(hdrBytes) {
  const dv = new DataView(hdrBytes.buffer, hdrBytes.byteOffset, hdrBytes.byteLength);
  const disc = hdrBytes[6];
  const totalLen = Number(dv.getBigUint64(8, false));
  let sPos = 16;
  let pcat = -1, pnum = -1, lvlType = -1, lvlVal = 0;
  while (sPos + 5 <= hdrBytes.length) {
    const sLen = dv.getUint32(sPos, false);
    const sNum = hdrBytes[sPos + 4];
    if (sNum === 4 && sPos + 28 <= hdrBytes.length) {
      pcat = hdrBytes[sPos + 9];
      pnum = hdrBytes[sPos + 10];
      lvlType = hdrBytes[sPos + 22];
      const sf = dv.getInt8(sPos + 23);
      const sv = dv.getUint32(sPos + 24, false);
      lvlVal = sv * Math.pow(10, -sf);
      break;
    }
    if (sLen === 0 || sPos + sLen > hdrBytes.length) break;
    sPos += sLen;
  }
  return { disc, totalLen, pcat, pnum, lvlType, lvlVal };
}

/**
 * Stream-scan a browser `File` (or `Blob` / `ArrayBuffer`) and decode ONLY the 29 GFS records
 * needed for FrontFinder Global 9-Boundary inference.
 */
export async function parseGfsGrib2File(fileOrBuffer, onProgress = null) {
  const isBuffer = fileOrBuffer instanceof ArrayBuffer || ArrayBuffer.isView(fileOrBuffer);
  const totalBytes = isBuffer ? fileOrBuffer.byteLength : fileOrBuffer.size;
  const fullU8 = isBuffer
    ? (fileOrBuffer instanceof ArrayBuffer ? new Uint8Array(fileOrBuffer) : new Uint8Array(fileOrBuffer.buffer, fileOrBuffer.byteOffset, fileOrBuffer.byteLength))
    : null;

  async function readSlice(offset, length) {
    const end = Math.min(offset + length, totalBytes);
    if (fullU8) return fullU8.subarray(offset, end);
    const ab = await fileOrBuffer.slice(offset, end).arrayBuffer();
    return new Uint8Array(ab);
  }

  const fields = {};
  const fallbacks = {};
  let meta = null;
  let pos = 0;
  let scannedMsgs = 0;
  let decodedMsgs = 0;

  while (pos + 16 <= totalBytes) {
    const hdr = await readSlice(pos, 320);
    if (hdr[0] !== 0x47 || hdr[1] !== 0x52 || hdr[2] !== 0x49 || hdr[3] !== 0x42) {
      // Search forward for next 'GRIB' magic marker within a 64 KB chunk
      const scanChunk = await readSlice(pos, 65536);
      let found = -1;
      for (let i = 1; i + 3 < scanChunk.length; i++) {
        if (scanChunk[i] === 0x47 && scanChunk[i + 1] === 0x52 && scanChunk[i + 2] === 0x49 && scanChunk[i + 3] === 0x42) {
          found = i;
          break;
        }
      }
      if (found < 0) break;
      pos += found;
      continue;
    }

    const info = peekGrib2Header(hdr);
    if (info.totalLen < 32 || pos + info.totalLen > totalBytes) break;
    scannedMsgs++;

    const primaryKey = matchSpec(info.disc, info.pcat, info.pnum, info.lvlType, info.lvlVal, REQUIRED_FIELD_SPECS);
    const fbKey = primaryKey ? null : matchSpec(info.disc, info.pcat, info.pnum, info.lvlType, info.lvlVal, FALLBACK_SURFACE_SPECS);
    const targetKey = primaryKey || (fbKey && !fields[fbKey] ? fbKey : null);

    if (targetKey && !fields[targetKey]) {
      const msgBytes = await readSlice(pos, info.totalLen);
      const decoded = decodeGrib2Message(msgBytes);
      if (primaryKey) {
        fields[primaryKey] = decoded.values;
      } else {
        fallbacks[fbKey] = decoded.values;
      }
      decodedMsgs++;
      if (!meta) {
        meta = {
          ni: decoded.ni,
          nj: decoded.nj,
          lat1: decoded.lat1,
          lon1: decoded.lon1,
          lat2: decoded.lat2,
          lon2: decoded.lon2,
          di: decoded.di,
          dj: decoded.dj,
          refTime: decoded.refTime,
          fhr: decoded.fhr,
          drt: decoded.drt,
        };
      }
      if (onProgress) {
        onProgress({
          phase: "decode",
          pct: Math.min(99, Math.round((pos / totalBytes) * 100)),
          decodedMsgs,
          scannedMsgs,
          lastKey: targetKey,
        });
      }
      // Early exit if all 29 primary records have already been decoded!
      if (Object.keys(fields).length >= REQUIRED_FIELD_SPECS.length) break;
    }

    pos += info.totalLen;
  }

  // Merge fallback 2m/10m surface fields if 0.995 sigma wasn't present
  for (const [k, v] of Object.entries(fallbacks)) {
    if (!fields[k]) fields[k] = v;
  }

  return { fields, meta, scannedMsgs, decodedMsgs };
}
