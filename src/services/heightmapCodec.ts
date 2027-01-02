export type TerrainExportSnapshot = {
  gridSize: number;
  worldSizeM: number;
  terrain: Float32Array;
  obstacleTop?: Float32Array | null;
};

export type EncodedTerrainAssets = {
  pngBytes: Uint8Array;
  raw16Bytes: Uint8Array;
  metaJson: string;
  minHeightM: number;
  maxHeightM: number;
  gridSize: number;
  previewDataUrl: string;
};

export type TopographicTemplateId = 'alpine_canyon' | 'fjord_coast' | 'crater_atoll';

export type TopographicTemplateSpec = {
  id: TopographicTemplateId;
  label: string;
  subtitle: string;
  initialWaterLevel: number;
};

export const TOPOGRAPHIC_TEMPLATES: ReadonlyArray<TopographicTemplateSpec> = [
  {
    id: 'alpine_canyon',
    label: 'Alpen-Canyon',
    subtitle: 'Steiles Gebirgstal mit Schlucht & Speicherbecken',
    initialWaterLevel: 0.72,
  },
  {
    id: 'fjord_coast',
    label: 'Fjord-Küste',
    subtitle: 'Tiefer Gletscherfjord mit vorgelagerter Insel',
    initialWaterLevel: 0.68,
  },
  {
    id: 'crater_atoll',
    label: 'Krater-Atoll',
    subtitle: 'Ringwall-Lagune mit offenem Gezeitenkanal',
    initialWaterLevel: 0.62,
  },
];

// IEEE 802.3 CRC32 table for PNG chunk checksums
const PNG_CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function pngCrc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = PNG_CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; i++) {
    a = (a + bytes[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function writeU32BE(buf: Uint8Array, offset: number, val: number): void {
  buf[offset] = (val >>> 24) & 0xff;
  buf[offset + 1] = (val >>> 16) & 0xff;
  buf[offset + 2] = (val >>> 8) & 0xff;
  buf[offset + 3] = val & 0xff;
}

function buildPngChunk(type: string, data: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(12 + data.length);
  writeU32BE(chunk, 0, data.length);
  chunk[4] = type.charCodeAt(0);
  chunk[5] = type.charCodeAt(1);
  chunk[6] = type.charCodeAt(2);
  chunk[7] = type.charCodeAt(3);
  chunk.set(data, 8);
  const crcInput = chunk.subarray(4, 8 + data.length);
  writeU32BE(chunk, 8 + data.length, pngCrc32(crcInput));
  return chunk;
}

/**
 * Pure zero-dependency lossless 8-bit grayscale PNG encoder (RFC 2083 + zlib store blocks).
 * Works identically in Node.js unit tests and browsers.
 */
export function encodeGrayscalePng(
  width: number,
  height: number,
  pixels: Uint8Array,
): Uint8Array {
  const rowStride = width + 1; // 1 filter byte (0 = None) + width grayscale bytes
  const rawImage = new Uint8Array(rowStride * height);
  for (let y = 0; y < height; y++) {
    const rowOff = y * rowStride;
    rawImage[rowOff] = 0; // Filter type 0 (None)
    rawImage.set(pixels.subarray(y * width, (y + 1) * width), rowOff + 1);
  }

  // Wrap rawImage in valid zlib stream with uncompressed DEFLATE store blocks (max 65535 bytes each)
  const maxBlock = 65535;
  const blockCount = Math.max(1, Math.ceil(rawImage.length / maxBlock));
  const zlibLen = 2 + rawImage.length + blockCount * 5 + 4;
  const zlibData = new Uint8Array(zlibLen);
  zlibData[0] = 0x78; // CMF: DEFLATE, 32K window
  zlibData[1] = 0x01; // FLG: no dict, check bits valid ((0x78*256 + 0x01) % 31 === 0)

  let zOff = 2;
  let srcOff = 0;
  for (let b = 0; b < blockCount; b++) {
    const remaining = rawImage.length - srcOff;
    const len = Math.min(maxBlock, remaining);
    const isFinal = b === blockCount - 1 ? 1 : 0;
    zlibData[zOff++] = isFinal;
    zlibData[zOff++] = len & 0xff;
    zlibData[zOff++] = (len >>> 8) & 0xff;
    const nlen = ~len & 0xffff;
    zlibData[zOff++] = nlen & 0xff;
    zlibData[zOff++] = (nlen >>> 8) & 0xff;
    zlibData.set(rawImage.subarray(srcOff, srcOff + len), zOff);
    zOff += len;
    srcOff += len;
  }
  writeU32BE(zlibData, zOff, adler32(rawImage));

  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8; // 8-bit depth
  ihdr[9] = 0; // Color type 0 = Grayscale
  ihdr[10] = 0; // Compression
  ihdr[11] = 0; // Filter
  ihdr[12] = 0; // Interlace = None

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdrChunk = buildPngChunk('IHDR', ihdr);
  const idatChunk = buildPngChunk('IDAT', zlibData);
  const iendChunk = buildPngChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(sig.length + ihdrChunk.length + idatChunk.length + iendChunk.length);
  let o = 0;
  out.set(sig, o);
  o += sig.length;
  out.set(ihdrChunk, o);
  o += ihdrChunk.length;
  out.set(idatChunk, o);
  o += idatChunk.length;
  out.set(iendChunk, o);
  return out;
}

/**
 * Encodes normalized elevations into 16-bit unsigned Little-Endian .raw bytes
 * (native import format for Unity Terrain & Unreal Engine 5 Landscape).
 */
export function encodeHeightmapRaw16(
  combinedElevation: Float32Array,
  minH: number,
  maxH: number,
): Uint8Array {
  const span = Math.max(1e-5, maxH - minH);
  const out = new Uint8Array(combinedElevation.length * 2);
  const view = new DataView(out.buffer);
  for (let i = 0; i < combinedElevation.length; i++) {
    const norm = Math.max(0, Math.min(1, (combinedElevation[i] - minH) / span));
    const u16 = Math.round(norm * 65535);
    view.setUint16(i * 2, u16, true);
  }
  return out;
}

function uint8ToBase64(bytes: Uint8Array): string {
  if (typeof btoa === 'function') {
    let binary = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }
  return Buffer.from(bytes).toString('base64');
}

export function buildTerrainExportAssets(
  snapshot: TerrainExportSnapshot,
  unitScale = 1,
): EncodedTerrainAssets {
  const n = snapshot.gridSize;
  const count = n * n;
  const combined = new Float32Array(count);
  let minH = Infinity;
  let maxH = -Infinity;

  for (let i = 0; i < count; i++) {
    const b = snapshot.terrain[i] ?? 0;
    const obs = snapshot.obstacleTop ? snapshot.obstacleTop[i] ?? 0 : 0;
    const h = Math.max(b, obs);
    combined[i] = h;
    if (h < minH) minH = h;
    if (h > maxH) maxH = h;
  }

  if (!Number.isFinite(minH)) minH = 0;
  if (!Number.isFinite(maxH) || maxH <= minH + 1e-5) maxH = minH + 1;

  const span = maxH - minH;
  const gray8 = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    const norm = Math.max(0, Math.min(1, (combined[i] - minH) / span));
    gray8[i] = Math.round(norm * 255);
  }

  const pngBytes = encodeGrayscalePng(n, n, gray8);
  const raw16Bytes = encodeHeightmapRaw16(combined, minH, maxH);
  const previewDataUrl = `data:image/png;base64,${uint8ToBase64(pngBytes)}`;

  const meta = {
    schema: 'tinyaqua.heightmap.v1',
    gridSize: n,
    worldSizeM: snapshot.worldSizeM,
    worldSizeEngineUnits: Number((snapshot.worldSizeM * unitScale).toFixed(2)),
    minElevationM: Number(minH.toFixed(4)),
    maxElevationM: Number(maxH.toFixed(4)),
    elevationSpanM: Number(span.toFixed(4)),
    elevationSpanEngineUnits: Number((span * unitScale).toFixed(3)),
    includesIntactAndBreachedObstacles: Boolean(snapshot.obstacleTop),
    files: {
      png8Bit: 'heightmap_terrain.png',
      raw16BitLittleEndian: 'heightmap_terrain_16bit.raw',
    },
    importHints: {
      unity: `Terrain Settings -> Import Raw -> Depth: 16 bit, Resolution: ${n}x${n}, Byte Order: Windows (Little-Endian), Terrain Width/Length: ${snapshot.worldSizeM}m, Height: ${span.toFixed(2)}m`,
      unreal5: `Landscape Mode -> Import from File -> Select heightmap_terrain.png or .raw -> Z-Scale = ${(span * 100 / 512).toFixed(4)}`,
      godot4: `Assign heightmap_terrain.png to Terrain3D / Shader displacement with vertical scale ${span.toFixed(3)} m`,
    },
  };

  return {
    pngBytes,
    raw16Bytes,
    metaJson: JSON.stringify(meta, null, 2),
    minHeightM: minH,
    maxHeightM: maxH,
    gridSize: n,
    previewDataUrl,
  };
}

/**
 * Generates deterministic high-relief topographic heightmaps (values in 0..1.45 m)
 * so users can test real-world landforms immediately or compare with dragged files.
 */
export function generateTopographicTemplate(
  template: TopographicTemplateId,
  gridSize: number,
): Float32Array {
  const out = new Float32Array(gridSize * gridSize);
  const inv = 1 / Math.max(1, gridSize - 1);

  for (let z = 0; z < gridSize; z++) {
    const nz = z * inv * 2 - 1; // -1..1
    for (let x = 0; x < gridSize; x++) {
      const nx = x * inv * 2 - 1; // -1..1
      let h = 0.2;

      if (template === 'alpine_canyon') {
        const meander = Math.sin(nx * 2.4) * 0.24;
        const distChannel = Math.abs(nz - meander);
        const canyonWalls = Math.min(1.25, Math.pow(distChannel * 1.45, 1.45) * 1.35);
        const slope = (1 - (nx + 1) * 0.5) * 0.42;
        const ridge =
          0.11 * Math.sin(nx * 7.5 + nz * 4.2) +
          0.07 * Math.cos(nx * 13.0 - nz * 9.5);
        // Natural rocky sill near upper reservoir
        const sill = Math.exp(-Math.pow((nx + 0.35) * 6.5, 2)) * (distChannel < 0.22 ? 0.14 : 0.36);
        h = 0.08 + canyonWalls + slope + ridge * (0.35 + distChannel) + sill;
      } else if (template === 'fjord_coast') {
        const fjordAxis = Math.abs(nz - Math.sin(nx * 1.8) * 0.18);
        const cliff = Math.min(1.3, Math.max(0, (fjordAxis - 0.22) * 2.4));
        const seaFloor = Math.max(0, (nx + 0.55) * 0.45);
        const islandDist = Math.hypot(nx - 0.32, nz + 0.02);
        const island = Math.exp(-islandDist * islandDist * 18) * 0.88;
        const detail = 0.06 * Math.sin(nx * 9.2) * Math.cos(nz * 8.4);
        h = 0.06 + cliff * (0.55 + 0.45 * Math.max(0, -nx + 0.5)) + seaFloor * 0.35 + island + detail;
      } else {
        // crater_atoll
        const r = Math.hypot(nx, nz);
        const angle = Math.atan2(nz, nx);
        const breach = Math.exp(-Math.pow(angle - 0.2, 2) * 9.5);
        const ring = Math.exp(-Math.pow((r - 0.62) * 5.2, 2)) * (1.18 - breach * 0.92);
        const centralPeak = Math.exp(-r * r * 14) * 0.64;
        const outerShelf = Math.max(0, (r - 0.72) * 0.25);
        const ripple = 0.05 * Math.sin(angle * 7 + r * 9);
        h = 0.09 + ring + centralPeak + outerShelf + ripple;
      }

      out[z * gridSize + x] = Math.max(0.02, Math.min(1.65, h));
    }
  }
  return out;
}

/**
 * Decodes raw 16-bit Little-Endian (.raw/.r16) or ASCII/Binary PGM (.pgm) heightmaps
 * into a square Float32Array scaled to 0..heightScaleM.
 */
export function decodeRawOrPgmHeightmap(
  bytes: Uint8Array,
  filename: string,
  heightScaleM = 1.45,
): { heightmap: Float32Array; gridSize: number } | null {
  const lower = filename.toLowerCase();

  // Check PGM (P2 ASCII or P5 Binary)
  if (lower.endsWith('.pgm') || (bytes[0] === 0x50 && (bytes[1] === 0x32 || bytes[1] === 0x35))) {
    const isBinary = bytes[1] === 0x35;
    let idx = 2;
    const tokens: string[] = [];
    const readToken = (): string | null => {
      while (idx < bytes.length) {
        const c = bytes[idx];
        if (c === 35) {
          // '#' comment line
          while (idx < bytes.length && bytes[idx] !== 10) idx++;
        } else if (c <= 32) {
          idx++;
        } else {
          break;
        }
      }
      if (idx >= bytes.length) return null;
      const start = idx;
      while (idx < bytes.length && bytes[idx] > 32) idx++;
      return new TextDecoder().decode(bytes.subarray(start, idx));
    };

    while (tokens.length < 3) {
      const t = readToken();
      if (!t) return null;
      tokens.push(t);
    }
    const w = parseInt(tokens[0], 10);
    const h = parseInt(tokens[1], 10);
    const maxVal = parseInt(tokens[2], 10) || 255;
    if (!w || !h || w < 4 || h < 4) return null;

    const size = Math.min(w, h);
    const out = new Float32Array(size * size);
    if (isBinary) {
      idx++; // single whitespace after maxVal
      const twoByte = maxVal > 255;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const srcIdx = y * w + x;
          let val = 0;
          if (twoByte && idx + srcIdx * 2 + 1 < bytes.length) {
            val = (bytes[idx + srcIdx * 2] << 8) | bytes[idx + srcIdx * 2 + 1];
          } else if (idx + srcIdx < bytes.length) {
            val = bytes[idx + srcIdx];
          }
          out[y * size + x] = 0.04 + (val / maxVal) * heightScaleM;
        }
      }
    } else {
      for (let i = 0; i < w * h; i++) {
        const t = readToken();
        if (!t) break;
        const x = i % w;
        const y = Math.floor(i / w);
        if (x < size && y < size) {
          out[y * size + x] = 0.04 + (parseFloat(t) / maxVal) * heightScaleM;
        }
      }
    }
    return { heightmap: out, gridSize: size };
  }

  // Raw 16-bit Little-Endian (.raw / .r16)
  if (lower.endsWith('.raw') || lower.endsWith('.r16')) {
    const pixelCount = Math.floor(bytes.byteLength / 2);
    const side = Math.round(Math.sqrt(pixelCount));
    if (side < 4 || side * side !== pixelCount) return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(pixelCount);
    for (let i = 0; i < pixelCount; i++) {
      const u16 = view.getUint16(i * 2, true);
      out[i] = 0.04 + (u16 / 65535) * heightScaleM;
    }
    return { heightmap: out, gridSize: side };
  }

  return null;
}

/**
 * Browser-side image decoder for dragged/uploaded PNG, JPG, or WebP heightmap images.
 */
export async function decodeImageFileToHeightmap(
  file: File,
  targetSize = 96,
  heightScaleM = 1.45,
): Promise<{ heightmap: Float32Array; gridSize: number }> {
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.raw') || lower.endsWith('.r16') || lower.endsWith('.pgm')) {
    const buf = new Uint8Array(await file.arrayBuffer());
    const decoded = decodeRawOrPgmHeightmap(buf, file.name, heightScaleM);
    if (!decoded) {
      throw new Error('Ungültige .raw/.pgm Datei (erwartet quadratische 16-Bit RAW oder PGM)');
    }
    return decoded;
  }

  const bitmapUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Bilddatei konnte nicht geladen werden'));
      el.src = bitmapUrl;
    });
    const canvas = document.createElement('canvas');
    canvas.width = targetSize;
    canvas.height = targetSize;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D-Canvas nicht verfügbar');
    ctx.drawImage(img, 0, 0, targetSize, targetSize);
    const pixels = ctx.getImageData(0, 0, targetSize, targetSize).data;
    const out = new Float32Array(targetSize * targetSize);
    for (let i = 0; i < targetSize * targetSize; i++) {
      const p = i * 4;
      // Rec.709 luminance
      const lum = (0.2126 * pixels[p] + 0.7152 * pixels[p + 1] + 0.0722 * pixels[p + 2]) / 255;
      out[i] = 0.04 + lum * heightScaleM;
    }
    return { heightmap: out, gridSize: targetSize };
  } finally {
    URL.revokeObjectURL(bitmapUrl);
  }
}
