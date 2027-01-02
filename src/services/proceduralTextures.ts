import * as THREE from 'three';
import { WORLD_SIZE } from './waterEngine';

function seededRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Tileable 2D value noise with integer period for seamless procedural PBR maps.
 */
function tileHash(ix: number, iy: number, period: number, seed: number): number {
  const wx = ((ix % period) + period) % period;
  const wy = ((iy % period) + period) % period;
  let h = (wx * 374761393 + wy * 668265263 + seed * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function tileNoise(u: number, v: number, period: number, seed: number): number {
  const x = u * period;
  const y = v * period;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = tileHash(ix, iy, period, seed);
  const b = tileHash(ix + 1, iy, period, seed);
  const c = tileHash(ix, iy + 1, period, seed);
  const d = tileHash(ix + 1, iy + 1, period, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function tileFbm(
  u: number,
  v: number,
  basePeriod: number,
  octaves: number,
  seed: number,
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  for (let o = 0; o < octaves; o++) {
    sum += tileNoise(u, v, p, seed + o * 97) * amp;
    norm += amp;
    p *= 2;
    amp *= 0.5;
  }
  return sum / norm;
}

/**
 * Seamless tileable 2D Voronoi cellular noise returning:
 * f1 (distance to nearest center), edge (f2 - f1, sharp fracture/pebble crevices), and id ([0..1] per cell).
 */
function tileVoronoi(
  u: number,
  v: number,
  period: number,
  seed: number,
): { f1: number; edge: number; id: number } {
  const x = u * period;
  const y = v * period;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  let f1 = 99;
  let f2 = 99;
  let id = 0;

  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const cx = ix + ox;
      const cy = iy + oy;
      const rx = tileHash(cx, cy, period, seed);
      const ry = tileHash(cx, cy, period, seed + 173);
      const dx = cx + rx - x;
      const dy = cy + ry - y;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        id = tileHash(cx, cy, period, seed + 389);
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  return { f1, edge: f2 - f1, id };
}

/**
 * Converts a scalar heightfield [0..1] into a seamless tangent-space Normal Map
 * using a 3x3 Sobel operator (R=Nx, G=Ny, B=Nz).
 */
function buildNormalMapFromHeight(
  height: Float32Array,
  size: number,
  strength: number,
  wrapX = true,
  wrapY = true,
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    const sample = (x: number, y: number): number => {
      const sx = wrapX
        ? ((x % size) + size) % size
        : Math.max(0, Math.min(size - 1, x));
      const sy = wrapY
        ? ((y % size) + size) % size
        : Math.max(0, Math.min(size - 1, y));
      return height[sy * size + sx];
    };

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const tl = sample(x - 1, y - 1);
        const t = sample(x, y - 1);
        const tr = sample(x + 1, y - 1);
        const l = sample(x - 1, y);
        const r = sample(x + 1, y);
        const bl = sample(x - 1, y + 1);
        const b = sample(x, y + 1);
        const br = sample(x + 1, y + 1);

        const dX = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
        const dY = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
        const dZ = 1.0;
        const invLen = 1 / Math.sqrt(dX * dX + dY * dY + dZ * dZ);

        const idx = (y * size + x) * 4;
        data[idx] = Math.round(((-dX * invLen) * 0.5 + 0.5) * 255);
        data[idx + 1] = Math.round(((dY * invLen) * 0.5 + 0.5) * 255);
        data[idx + 2] = Math.round(((dZ * invLen) * 0.5 + 0.5) * 255);
        data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = wrapX ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = wrapY ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.anisotropy = 16;
  tex.needsUpdate = true;
  return tex;
}

function buildRoughnessMap(
  rough: Float32Array,
  size: number,
  wrapX = true,
  wrapY = true,
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    for (let i = 0; i < size * size; i++) {
      const v = Math.max(0, Math.min(255, Math.round(rough[i] * 255)));
      const p = i * 4;
      data[p] = v;
      data[p + 1] = v;
      data[p + 2] = v;
      data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = wrapX ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = wrapY ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.anisotropy = 16;
  tex.needsUpdate = true;
  return tex;
}

export type PbrTextureSet = {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
};

/**
 * Ultra-lightweight 16x16 neutral PBR placeholder (< 0.2 ms) upgraded asynchronously
 * with photorealistic PBR scans so startup never stalls on procedural Voronoi/FBM synthesis.
 */
export function createPlaceholderPbrSet(
  hexColor = '#8a949e',
  roughness = 0.72,
  repeat = 2,
): PbrTextureSet {
  const size = 16;

  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const cCtx = colCanvas.getContext('2d');
  if (cCtx) {
    cCtx.fillStyle = hexColor;
    cCtx.fillRect(0, 0, size, size);
  }

  const nrmCanvas = document.createElement('canvas');
  nrmCanvas.width = size;
  nrmCanvas.height = size;
  const nCtx = nrmCanvas.getContext('2d');
  if (nCtx) {
    nCtx.fillStyle = 'rgb(128,128,255)';
    nCtx.fillRect(0, 0, size, size);
  }

  const rghCanvas = document.createElement('canvas');
  rghCanvas.width = size;
  rghCanvas.height = size;
  const rCtx = rghCanvas.getContext('2d');
  if (rCtx) {
    const g = Math.max(0, Math.min(255, Math.round(roughness * 255)));
    rCtx.fillStyle = `rgb(${g},${g},${g})`;
    rCtx.fillRect(0, 0, size, size);
  }

  const configure = (canvas: HTMLCanvasElement, isColor: boolean): THREE.CanvasTexture => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat, repeat);
    tex.anisotropy = 4;
    if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  };

  const map = configure(colCanvas, true);
  const normalMap = configure(nrmCanvas, false);
  const roughnessMap = configure(rghCanvas, false);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 512x512 Photorealistic weathered hydraulic concrete PBR set (albedo + Sobel normal + roughness)
 * with wood-imprinted formwork panels, tie-rod rust drips, Voronoi hairline cracks, and damp algae waterline.
 */
export function createConcreteTextures(): PbrTextureSet {
  const size = 512;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    const rand = seededRand(91823);

    for (let y = 0; y < size; y++) {
      const v = y / size;
      const wetFactor = Math.max(0, (v - 0.60) / 0.40);
      const boardGrain = tileNoise(0.15, v, 36, 107);
      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = y * size + x;
        const macro = tileFbm(u, v, 4, 4, 11);
        const micro = tileFbm(u, v, 28, 3, 37);
        const fineGrit = rand();
        const pore = fineGrit > 0.982 ? -0.28 : (fineGrit - 0.5) * 0.05;

        // Subtle Voronoi hairline weathering cracks
        const crackCell = tileVoronoi(u + macro * 0.04, v + macro * 0.04, 5, 191);
        const crack = crackCell.edge < 0.022 ? (1 - crackCell.edge / 0.022) * 0.55 : 0;

        // Chamfered horizontal formwork seams every 128px & vertical panel joints every 256px
        const seamH = y % 128 < 3 ? 1 - (y % 128) * 0.25 : 0;
        const seamV = x % 256 < 2 ? 0.85 : 0;
        const seam = Math.max(seamH, seamV);

        // Tie-rod circular recesses + vertical rust/mineral drip streak beneath each tie hole
        const cx = ((x + 64) % 128) - 64;
        const cy = ((y + 64) % 128) - 64;
        const tieDist = Math.sqrt(cx * cx + cy * cy);
        const tieHole = tieDist < 6.0 ? Math.max(0, 1 - tieDist / 6.0) : 0;
        const dripMask =
          Math.abs(cx) < 5.5 && cy > 0 && cy < 58
            ? Math.exp(-(cx * cx) / 7.5) * (1 - cy / 58) * (0.55 + macro * 0.45)
            : 0;

        // Slight panel-to-panel tonal variation
        const panelId = Math.floor(y / 128) * 7 + Math.floor(x / 256) * 13;
        const panelShift = (tileHash(panelId, 1, 32, 55) - 0.5) * 12;

        const h =
          0.54 +
          (macro - 0.5) * 0.20 +
          (micro - 0.5) * 0.16 +
          (boardGrain - 0.5) * 0.05 +
          pore -
          seam * 0.38 -
          tieHole * 0.52 -
          crack * 0.42;
        height[idx] = Math.max(0, Math.min(1, h));

        // Realistic warm-grey architectural concrete with mineral speckles
        let r = 148 + panelShift + (macro - 0.5) * 34 + (micro - 0.5) * 26 + (fineGrit - 0.5) * 14;
        let g = 147 + panelShift + (macro - 0.5) * 31 + (micro - 0.5) * 24 + (fineGrit - 0.5) * 13;
        let b = 144 + panelShift + (macro - 0.5) * 27 + (micro - 0.5) * 20 + (fineGrit - 0.5) * 12;

        // Baked crevice AO for joints, tie holes, pores, and cracks
        const ao = Math.max(0.28, 1 - seam * 0.40 - tieHole * 0.52 - crack * 0.45 + Math.min(0, pore) * 0.8);
        r *= ao;
        g *= ao;
        b *= ao;

        // Iron-oxide rust drip staining under tie-rod bolts
        if (dripMask > 0.02) {
          const rust = dripMask * 0.55;
          r = r * (1 - rust) + 118 * rust;
          g = g * (1 - rust) + 76 * rust;
          b = b * (1 - rust) + 48 * rust;
        }

        // Rich capillary waterline darkening + organic moss/algae film near submerged base
        if (wetFactor > 0) {
          const dampShade = 1 - Math.pow(wetFactor, 0.85) * 0.48;
          const mossNoise = tileFbm(u, v, 10, 3, 88);
          const mossMask = Math.max(0, (mossNoise - 0.40) * 1.9) * wetFactor;
          r = r * dampShade * (1 - mossMask * 0.55) + 34 * mossMask * 0.55;
          g = g * dampShade * (1 - mossMask * 0.35) + 64 * mossMask * 0.45;
          b = b * dampShade * (1 - mossMask * 0.58) + 30 * mossMask * 0.45;
        }

        const p = idx * 4;
        data[p] = Math.max(0, Math.min(255, Math.round(r)));
        data[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
        data[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
        data[p + 3] = 255;

        // Dry matte concrete (~0.88), wet glossy waterline (~0.18)
        rough[idx] = Math.max(
          0.16,
          Math.min(0.96, 0.86 + (micro - 0.5) * 0.14 + crack * 0.1 - wetFactor * 0.62),
        );
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.ClampToEdgeWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;
  map.needsUpdate = true;

  const normalMap = buildNormalMapFromHeight(height, size, 3.6, true, false);
  const roughnessMap = buildRoughnessMap(rough, size, true, false);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 512x512 Photorealistic road asphalt PBR set for the 3D bridge deck
 * with multi-mineral aggregate, tar-sealed cracks, tire wear polish, and chipped lane paint.
 */
export function createAsphaltTextures(): PbrTextureSet {
  const size = 256;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    const rand = seededRand(30719);

    for (let y = 0; y < size; y++) {
      const v = y / size;
      const tireDist1 = Math.abs(v - 0.30);
      const tireDist2 = Math.abs(v - 0.70);
      const tireTrack =
        Math.exp(-tireDist1 * tireDist1 * 185) +
        Math.exp(-tireDist2 * tireDist2 * 185);

      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = y * size + x;
        const macro = tileFbm(u, v, 4, 3, 73);
        const grit = tileNoise(u, v, 64, 91);
        const pebble = rand();
        const crackCell = tileVoronoi(u + macro * 0.05, v + macro * 0.05, 4, 313);
        const tarCrack = crackCell.edge < 0.018 ? 1 - crackCell.edge / 0.018 : 0;

        const aggBump = pebble > 0.85 ? 0.24 : (pebble - 0.5) * 0.28;
        const h = 0.52 + (grit - 0.5) * 0.42 + aggBump - tireTrack * 0.10 - tarCrack * 0.30;
        height[idx] = Math.max(0, Math.min(1, h));

        let base = 48 + (macro - 0.5) * 18 + (grit - 0.5) * 28 + (pebble > 0.86 ? 28 : pebble < 0.14 ? -14 : 0);
        base -= tireTrack * 10;
        // Dark glossy bitumen tar crack seal
        base = base * (1 - tarCrack * 0.55) + 18 * tarCrack * 0.55;

        let r = base;
        let g = base + 1;
        let b = base + 3;

        // Weathered white edge lines & dashed center road marking with aggregate chipping
        const isEdgeLine = Math.abs(v - 0.08) < 0.016 || Math.abs(v - 0.92) < 0.016;
        const isCenterDash = Math.abs(v - 0.5) < 0.014 && (u * 4) % 1 < 0.48;
        const paintWear = Math.max(0, Math.min(1, 0.74 + (grit - 0.5) * 0.48 - (pebble > 0.88 ? 0.25 : 0)));
        if (isEdgeLine || isCenterDash) {
          r = r * (1 - paintWear) + 224 * paintWear;
          g = g * (1 - paintWear) + 226 * paintWear;
          b = b * (1 - paintWear) + 216 * paintWear;
        }

        const p = idx * 4;
        data[p] = Math.max(0, Math.min(255, Math.round(r)));
        data[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
        data[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
        data[p + 3] = 255;

        rough[idx] = Math.max(
          0.26,
          Math.min(0.96, 0.86 - tireTrack * 0.28 - tarCrack * 0.42 + (grit - 0.5) * 0.14),
        );
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;
  map.needsUpdate = true;

  const normalMap = buildNormalMapFromHeight(height, size, 3.2, true, true);
  const roughnessMap = buildRoughnessMap(rough, size, true, true);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 256x256 Heavy brushed hydraulic steel PBR set (sluice gates, railings, structural frames)
 * with anisotropic micro-scratches, welded bevel seams, domed rivets, and localized rust patina.
 */
export function createSteelTextures(): PbrTextureSet {
  const size = 256;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    for (let y = 0; y < size; y++) {
      const v = y / size;
      const brushLine = tileNoise(0.25, v, 64, 211);
      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = y * size + x;
        const fineBrush = tileNoise(u * 0.25, v, 96, 223);
        const patina = tileFbm(u, v, 5, 3, 241);

        // Welded steel plate seams & domed rivet heads
        const seam = x % 128 < 2 || y % 128 < 2 ? 1 : 0;
        const rx = ((x + 10) % 24) - 10;
        const ry = ((y + 10) % 128) - 10;
        const rivetDist = Math.sqrt(rx * rx + ry * ry);
        const rivet = rivetDist < 2.8 ? Math.sqrt(Math.max(0, 1 - (rivetDist / 2.8) ** 2)) : 0;
        const rivetHalo = rivetDist >= 2.8 && rivetDist < 6.5 ? (1 - (rivetDist - 2.8) / 3.7) * 0.65 : 0;

        const h =
          0.5 +
          (brushLine - 0.5) * 0.08 +
          (fineBrush - 0.5) * 0.07 -
          seam * 0.28 +
          rivet * 0.44;
        height[idx] = Math.max(0, Math.min(1, h));

        const base =
          108 + (brushLine - 0.5) * 20 + (patina - 0.5) * 22 - seam * 32 + rivet * 24;
        const rust = Math.min(1, Math.max(0, patina - 0.60) * 1.65 + rivetHalo * patina);
        const r = base + rust * 58;
        const g = base + 3 + rust * 14;
        const b = base + 10 - rust * 24;

        const p = idx * 4;
        data[p] = Math.max(0, Math.min(255, Math.round(r)));
        data[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
        data[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
        data[p + 3] = 255;

        rough[idx] = Math.max(
          0.14,
          Math.min(0.88, 0.26 + (fineBrush - 0.5) * 0.14 + rust * 0.52),
        );
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;
  map.needsUpdate = true;

  const normalMap = buildNormalMapFromHeight(height, size, 2.8, true, true);
  const roughnessMap = buildRoughnessMap(rough, size, true, true);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 256x256 Natural weathered timber plank PBR set (albedo + Sobel normal + roughness)
 * with organic wood grain, knots, bevel grooves, and nail heads for floating FSI crates.
 */
export function createWoodTextures(): PbrTextureSet {
  const size = 256;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    for (let y = 0; y < size; y++) {
      const v = y / size;
      const plankIdx = Math.floor(y / 64);
      const plankOffset = plankIdx * 0.37;
      const plankShade = 0.90 + tileHash(plankIdx, 3, 16, 409) * 0.20;
      const groove = y % 64 < 2 ? 1 - (y % 64) * 0.4 : 0;

      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = y * size + x;
        const warp = tileFbm(u + plankOffset, v, 3, 3, 401) * 0.16;
        // Organic wood knot distortion
        const kx = ((u + plankOffset) % 1) - 0.55;
        const ky = ((v * 4) % 1) - 0.48;
        const knotDist = Math.sqrt(kx * kx * 5.0 + ky * ky * 1.4);
        const knotWarp = Math.exp(-knotDist * 5.5) * 0.45;
        const ring = Math.sin((v * 28 + warp * 14 + knotWarp * 6) * Math.PI * 2) * 0.5 + 0.5;
        const fiber = tileNoise(u, v * 12, 32, 419);

        const border = x < 14 || x >= size - 14 || y < 14 || y >= size - 14 ? 1 : 0;

        const h =
          0.5 +
          (ring - 0.5) * 0.18 +
          (fiber - 0.5) * 0.14 -
          groove * 0.48 +
          border * 0.20 -
          knotWarp * 0.15;
        height[idx] = Math.max(0, Math.min(1, h));

        const knotDark = 1 - Math.min(0.45, knotWarp * 1.1);
        const shade =
          (0.76 + ring * 0.26 + (fiber - 0.5) * 0.14) *
          plankShade *
          knotDark *
          (1 - groove * 0.58);
        const tint = border ? 0.84 : 1.0;
        const r = 162 * shade * tint;
        const g = 108 * shade * tint;
        const b = 64 * shade * tint;

        const p = idx * 4;
        data[p] = Math.max(0, Math.min(255, Math.round(r)));
        data[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
        data[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
        data[p + 3] = 255;

        rough[idx] = Math.max(0.38, Math.min(0.94, 0.74 - ring * 0.16 + groove * 0.22));
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;
  map.needsUpdate = true;

  const normalMap = buildNormalMapFromHeight(height, size, 3.0, true, true);
  const roughnessMap = buildRoughnessMap(rough, size, true, true);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 512x512 Photorealistic Voronoi riverbed cobble, fractured granite & stratified rock PBR set
 * used for both triplanar terrain shading and the 4-sided geological cross-section skirt.
 */
export function createRockStrataTextures(): PbrTextureSet {
  const size = 512;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    const rand = seededRand(55109);

    for (let y = 0; y < size; y++) {
      const v = y / size;
      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = y * size + x;
        const f1 = tileFbm(u, v, 5, 4, 503);
        const f2 = tileFbm(u, v, 18, 3, 541);

        // Dual-scale Voronoi stones/cobbles & rock fracture plates
        const cobble = tileVoronoi(u + (f1 - 0.5) * 0.05, v + (f1 - 0.5) * 0.05, 11, 577);
        const microStone = tileVoronoi(u, v, 26, 601);

        // Rounded pebble dome height with crisp recessed crevices between stones
        const cobbleCrevice = Math.min(1, cobble.edge / 0.14);
        const cobbleDome = Math.pow(cobbleCrevice, 0.55) * (0.72 + cobble.id * 0.28);
        const microCrevice = Math.min(1, microStone.edge / 0.16);
        const strata = Math.sin((v * 12 + f1 * 2.4) * Math.PI * 2) * 0.5 + 0.5;
        const mineralSpeck = (rand() - 0.5) * 0.08;

        const h =
          0.24 * f1 +
          0.38 * cobbleDome +
          0.18 * microCrevice +
          0.15 * strata +
          0.05 * f2 +
          mineralSpeck;
        height[idx] = Math.max(0, Math.min(1, h));

        // Realistic per-stone mineral color variation (granite, warm sandstone, dark basalt)
        const creviceAo = 0.42 + 0.58 * Math.min(1, cobbleCrevice * 1.15);
        const stoneTone = 96 + cobble.id * 56 + f1 * 34 + strata * 20 + (f2 - 0.5) * 22;
        const warmShift = (cobble.id - 0.45) * 24 + (f1 - 0.5) * 14;
        const quartz = rand() > 0.965 ? 28 : 0;

        const r = (stoneTone + warmShift + quartz) * creviceAo;
        const g = (stoneTone + warmShift * 0.52 + quartz) * creviceAo;
        const b = (stoneTone - warmShift * 0.48 + quartz) * creviceAo;

        const p = idx * 4;
        data[p] = Math.max(0, Math.min(255, Math.round(r)));
        data[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
        data[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
        data[p + 3] = 255;

        // Smooth river-worn stone tops (~0.58), rough dark crevices (~0.95)
        rough[idx] = Math.max(0.42, Math.min(0.96, 0.92 - cobbleDome * 0.34));
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;
  map.needsUpdate = true;

  const normalMap = buildNormalMapFromHeight(height, size, 4.4, true, true);
  const roughnessMap = buildRoughnessMap(rough, size, true, true);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 256x256 Crystalline glacial ice PBR set with Voronoi fracture facets & internal frost veins.
 */
export function createIceTextures(): PbrTextureSet {
  const size = 256;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  if (ctx) {
    const img = ctx.createImageData(size, size);
    const data = img.data;
    const rand = seededRand(64019);
    for (let y = 0; y < size; y++) {
      const v = y / size;
      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = y * size + x;
        const n1 = tileFbm(u, v, 5, 3, 613);
        const facet = tileVoronoi(u + (n1 - 0.5) * 0.04, v + (n1 - 0.5) * 0.04, 7, 647);
        const crack = facet.edge < 0.045 ? Math.pow(1 - facet.edge / 0.045, 2.2) : 0;
        const bubble = rand() > 0.992 ? 0.45 : 0;

        height[idx] = Math.max(
          0,
          Math.min(1, 0.5 + (n1 - 0.5) * 0.24 + (facet.id - 0.5) * 0.14 - crack * 0.48),
        );

        const r = 186 + n1 * 38 + facet.id * 16 + crack * 62 + bubble * 40;
        const g = 224 + n1 * 22 + facet.id * 10 + crack * 28 + bubble * 22;
        const b = 246 + n1 * 8 + crack * 8;

        const p = idx * 4;
        data[p] = Math.max(0, Math.min(255, Math.round(r)));
        data[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
        data[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
        data[p + 3] = 255;

        rough[idx] = Math.max(0.04, Math.min(0.68, 0.08 + crack * 0.52 + (n1 - 0.5) * 0.08));
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;
  map.needsUpdate = true;

  const normalMap = buildNormalMapFromHeight(height, size, 3.0, true, true);
  const roughnessMap = buildRoughnessMap(rough, size, true, true);

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * 256x256 Seamless tileable capillary water normal map for crisp dual-scrolling photographic micro-ripples.
 */
export function createWaterNormalTexture(): THREE.CanvasTexture {
  const size = 256;
  const height = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Multi-band organic capillary + gravity ripple spectrum (zero grid repetition)
      const fMacro = tileFbm(u, v, 4, 4, 709);
      const fMid = tileFbm(u + 0.31, v + 0.67, 10, 4, 743);
      const fCap = tileFbm(u + 0.73, v + 0.19, 24, 3, 811);
      const swell =
        Math.sin((u * 2 + v * 1) * Math.PI * 2) * 0.11 +
        Math.cos((u * 1 - v * 3) * Math.PI * 2) * 0.085 +
        Math.sin((u * 5 + v * 4) * Math.PI * 2) * 0.042 +
        Math.cos((u * 7 - v * 6) * Math.PI * 2) * 0.022;
      height[y * size + x] =
        0.5 +
        (fMacro - 0.5) * 0.42 +
        (fMid - 0.5) * 0.34 +
        (fCap - 0.5) * 0.19 +
        swell;
    }
  }
  return buildNormalMapFromHeight(height, size, 3.8, true, true);
}

/**
 * Generates a soft radial Gaussian droplet/mist sprite for spray, foam, and steam particles.
 */
export function createMistSpriteTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size * 0.5;
    const grad = ctx.createRadialGradient(half, half, 1, half, half, half);
    grad.addColorStop(0.0, 'rgba(255, 255, 255, 0.95)');
    grad.addColorStop(0.38, 'rgba(240, 250, 255, 0.55)');
    grad.addColorStop(0.75, 'rgba(220, 242, 255, 0.12)');
    grad.addColorStop(1.0, 'rgba(220, 242, 255, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds a 4-sided vertical perimeter skirt BufferGeometry (4 * n * 2 vertices)
 * with UV coordinates so geological PBR rock textures wrap cleanly along all 4 sides.
 */
export function buildPerimeterSkirtGeometry(n: number): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const vertCount = 4 * n * 2;
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  const sideNormals: Array<[number, number, number]> = [
    [0, 0, -1], // North (z = 0)
    [0, 0, 1], // South (z = n-1)
    [-1, 0, 0], // West  (x = 0)
    [1, 0, 0], // East  (x = n-1)
  ];

  for (let side = 0; side < 4; side++) {
    const baseV = side * n * 2;
    const [nx, ny, nz] = sideNormals[side];

    for (let i = 0; i < n; i++) {
      const frac = i / (n - 1);
      const t = (frac - 0.5) * WORLD_SIZE;
      let wx = 0;
      let wz = 0;
      if (side === 0) {
        wx = t;
        wz = -WORLD_SIZE * 0.5;
      } else if (side === 1) {
        wx = t;
        wz = WORLD_SIZE * 0.5;
      } else if (side === 2) {
        wx = -WORLD_SIZE * 0.5;
        wz = t;
      } else {
        wx = WORLD_SIZE * 0.5;
        wz = t;
      }

      const vTop = (baseV + i * 2) * 3;
      const vBot = (baseV + i * 2 + 1) * 3;
      positions[vTop] = wx;
      positions[vTop + 1] = 0;
      positions[vTop + 2] = wz;
      positions[vBot] = wx;
      positions[vBot + 1] = -0.2;
      positions[vBot + 2] = wz;

      normals[vTop] = nx;
      normals[vTop + 1] = ny;
      normals[vTop + 2] = nz;
      normals[vBot] = nx;
      normals[vBot + 1] = ny;
      normals[vBot + 2] = nz;

      const uvTop = (baseV + i * 2) * 2;
      const uvBot = (baseV + i * 2 + 1) * 2;
      uvs[uvTop] = frac * 3.0;
      uvs[uvTop + 1] = 1.0;
      uvs[uvBot] = frac * 3.0;
      uvs[uvBot + 1] = 0.0;

      if (i < n - 1) {
        const a = baseV + i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        if (side === 0 || side === 3) {
          indices.push(a, c, b, b, c, d);
        } else {
          indices.push(a, b, c, b, d, c);
        }
      }
    }
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

/**
 * Updates the 4 perimeter walls of a skirt geometry in-place (zero allocations).
 */
export function updatePerimeterSkirt(
  geo: THREE.BufferGeometry,
  n: number,
  terrain: Float32Array,
  water: Float32Array | null,
  floorY: number,
  obstacle?: Uint8Array | null,
  obstacleTop?: Float32Array | null,
): void {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  if (pos.count !== 4 * n * 2) return;

  for (let side = 0; side < 4; side++) {
    const baseV = side * n * 2;
    for (let i = 0; i < n; i++) {
      let gridIdx = 0;
      if (side === 0) gridIdx = i; // z = 0
      else if (side === 1) gridIdx = (n - 1) * n + i; // z = n-1
      else if (side === 2) gridIdx = i * n; // x = 0
      else gridIdx = i * n + (n - 1); // x = n-1

      const b = terrain[gridIdx];
      if (water) {
        const h = water[gridIdx];
        const isObs = obstacle ? obstacle[gridIdx] !== 0 : false;
        const effBed =
          isObs && obstacleTop && obstacleTop[gridIdx] > b ? obstacleTop[gridIdx] : b;
        const topY = h > 0.008 ? effBed + h : b;
        pos.setY(baseV + i * 2, topY);
        pos.setY(baseV + i * 2 + 1, isObs && h > 0.008 ? effBed : b);
      } else {
        pos.setY(baseV + i * 2, b);
        pos.setY(baseV + i * 2 + 1, Math.min(b - 0.02, floorY));
      }
    }
  }
  pos.needsUpdate = true;
}

/**
 * Computes multi-scale tangent-space Normal Map (fine detail + macro relief) and calibrated Roughness Map
 * directly into target HTMLCanvasElements so existing THREE.CanvasTextures can be upgraded in-place.
 */
function writeMultiScaleNormalAndRoughness(
  height: Float32Array,
  rough: Float32Array,
  size: number,
  strength: number,
  nrmCanvas: HTMLCanvasElement,
  rghCanvas: HTMLCanvasElement,
): void {
  const tmp = new Float32Array(size * size);
  const macro = new Float32Array(size * size);
  const isPow2 = (size & (size - 1)) === 0;
  const mask = size - 1;
  const wrap = isPow2
    ? (v: number) => v & mask
    : (v: number) => ((v % size) + size) % size;

  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      tmp[row + x] =
        (height[row + wrap(x - 2)] +
          height[row + wrap(x - 1)] * 2 +
          height[row + x] * 3 +
          height[row + wrap(x + 1)] * 2 +
          height[row + wrap(x + 2)]) *
        (1 / 9);
    }
  }

  for (let y = 0; y < size; y++) {
    const r0 = wrap(y - 2) * size;
    const r1 = wrap(y - 1) * size;
    const r2 = y * size;
    const r3 = wrap(y + 1) * size;
    const r4 = wrap(y + 2) * size;
    for (let x = 0; x < size; x++) {
      macro[r2 + x] =
        (tmp[r0 + x] + tmp[r1 + x] * 2 + tmp[r2 + x] * 3 + tmp[r3 + x] * 2 + tmp[r4 + x]) *
        (1 / 9);
    }
  }

  nrmCanvas.width = size;
  nrmCanvas.height = size;
  const nCtx = nrmCanvas.getContext('2d');
  if (nCtx) {
    const nImg = nCtx.createImageData(size, size);
    const nData = nImg.data;
    const xM1 = new Int32Array(size);
    const xP1 = new Int32Array(size);
    const xM2 = new Int32Array(size);
    const xP2 = new Int32Array(size);
    for (let x = 0; x < size; x++) {
      xM1[x] = wrap(x - 1);
      xP1[x] = wrap(x + 1);
      xM2[x] = wrap(x - 2);
      xP2[x] = wrap(x + 2);
    }

    const fineWeight = 0.58 * strength;
    const macroWeight = 0.42 * strength;

    for (let y = 0; y < size; y++) {
      const yM1 = wrap(y - 1) * size;
      const y0 = y * size;
      const yP1 = wrap(y + 1) * size;
      const yM2 = wrap(y - 2) * size;
      const yP2 = wrap(y + 2) * size;

      for (let x = 0; x < size; x++) {
        const xm1 = xM1[x];
        const xp1 = xP1[x];
        const xm2 = xM2[x];
        const xp2 = xP2[x];

        const fTL = height[yM1 + xm1];
        const fT = height[yM1 + x];
        const fTR = height[yM1 + xp1];
        const fL = height[y0 + xm1];
        const fR = height[y0 + xp1];
        const fBL = height[yP1 + xm1];
        const fB = height[yP1 + x];
        const fBR = height[yP1 + xp1];

        const fDX = fTR + 2 * fR + fBR - (fTL + 2 * fL + fBL);
        const fDY = fBL + 2 * fB + fBR - (fTL + 2 * fT + fTR);

        const mTL = macro[yM2 + xm2];
        const mT = macro[yM2 + x];
        const mTR = macro[yM2 + xp2];
        const mL = macro[y0 + xm2];
        const mR = macro[y0 + xp2];
        const mBL = macro[yP2 + xm2];
        const mB = macro[yP2 + x];
        const mBR = macro[yP2 + xp2];

        const mDX = mTR + 2 * mR + mBR - (mTL + 2 * mL + mBL);
        const mDY = mBL + 2 * mB + mBR - (mTL + 2 * mT + mTR);

        const dX = fDX * fineWeight + mDX * macroWeight;
        const dY = fDY * fineWeight + mDY * macroWeight;
        const invLen = 1 / Math.sqrt(dX * dX + dY * dY + 1.0);

        const idx = (y0 + x) << 2;
        nData[idx] = ((-dX * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
        nData[idx + 1] = ((dY * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
        nData[idx + 2] = ((invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
        nData[idx + 3] = 255;
      }
    }
    nCtx.putImageData(nImg, 0, 0);
  }

  rghCanvas.width = size;
  rghCanvas.height = size;
  const rCtx = rghCanvas.getContext('2d');
  if (rCtx) {
    const rImg = rCtx.createImageData(size, size);
    const rData = rImg.data;
    const total = size * size;
    for (let i = 0; i < total; i++) {
      let v = (rough[i] * 255 + 0.5) | 0;
      if (v < 0) v = 0;
      else if (v > 255) v = 255;
      const p = i << 2;
      rData[p] = v;
      rData[p + 1] = v;
      rData[p + 2] = v;
      rData[p + 3] = 255;
    }
    rCtx.putImageData(rImg, 0, 0);
  }
}

/**
 * Upgrades an existing PbrTextureSet in-place from a real photographic PBR scan URL.
 * Disposes old immutable WebGL2 storage whenever canvas dimensions change so GPU upload is 100% clean.
 */
export async function upgradePbrSetFromImageUrl(
  target: PbrTextureSet,
  imageUrl: string,
  options?: {
    size?: number;
    normalStrength?: number;
    minRough?: number;
    maxRough?: number;
    repeat?: number;
  },
): Promise<boolean> {
  if (typeof document === 'undefined' || typeof Image === 'undefined') {
    return false;
  }
  const img = await new Promise<HTMLImageElement | null>((resolve) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => resolve(null);
    el.src = imageUrl;
  });
  if (!img) return false;

  const size = options?.size ?? 512;
  const colCanvas = target.map.image as HTMLCanvasElement;
  const nrmCanvas = target.normalMap.image as HTMLCanvasElement;
  const rghCanvas = target.roughnessMap.image as HTMLCanvasElement;
  if (!colCanvas || !nrmCanvas || !rghCanvas) return false;

  const resizedCol = colCanvas.width !== size || colCanvas.height !== size;
  const resizedNrm = nrmCanvas.width !== size || nrmCanvas.height !== size;
  const resizedRgh = rghCanvas.width !== size || rghCanvas.height !== size;

  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');
  if (!ctx) return false;

  ctx.drawImage(img, 0, 0, size, size);
  const imgData = ctx.getImageData(0, 0, size, size);
  const d = imgData.data;
  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  const minR = options?.minRough ?? 0.36;
  const maxR = options?.maxRough ?? 0.92;
  const strength = options?.normalStrength ?? 3.8;

  for (let i = 0; i < size * size; i++) {
    const p = i * 4;
    const lum = (0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]) / 255;
    height[i] = lum;
    rough[i] = Math.max(minR, Math.min(maxR, maxR - lum * (maxR - minR)));
  }

  writeMultiScaleNormalAndRoughness(height, rough, size, strength, nrmCanvas, rghCanvas);

  const rep = options?.repeat;
  if (rep && rep > 0) {
    target.map.repeat.set(rep, rep);
    target.normalMap.repeat.set(rep, rep);
    target.roughnessMap.repeat.set(rep, rep);
  }

  if (resizedCol) target.map.dispose();
  if (resizedNrm) target.normalMap.dispose();
  if (resizedRgh) target.roughnessMap.dispose();

  target.map.colorSpace = THREE.SRGBColorSpace;
  target.map.needsUpdate = true;
  target.normalMap.needsUpdate = true;
  target.roughnessMap.needsUpdate = true;
  return true;
}

/**
 * Converts a real photographic image (data URL or blob URL) into a full PBR texture set
 * (sRGB albedo map + multi-scale Sobel tangent-space normalMap + luminance-derived roughnessMap) with 16x anisotropy.
 */
export async function buildPbrSetFromImageUrl(
  imageUrl: string,
  options?: {
    size?: number;
    normalStrength?: number;
    minRough?: number;
    maxRough?: number;
  },
): Promise<PbrTextureSet> {
  const size = options?.size ?? 512;
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Foto-Textur konnte nicht geladen werden.'));
    el.src = imageUrl;
  });

  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');
  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  const minR = options?.minRough ?? 0.36;
  const maxR = options?.maxRough ?? 0.92;
  const strength = options?.normalStrength ?? 3.8;

  if (ctx) {
    ctx.drawImage(img, 0, 0, size, size);
    const imgData = ctx.getImageData(0, 0, size, size);
    const d = imgData.data;
    for (let i = 0; i < size * size; i++) {
      const p = i * 4;
      const lum = (0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]) / 255;
      height[i] = lum;
      rough[i] = Math.max(minR, Math.min(maxR, maxR - lum * (maxR - minR)));
    }
  }

  const nrmCanvas = document.createElement('canvas');
  const rghCanvas = document.createElement('canvas');
  writeMultiScaleNormalAndRoughness(height, rough, size, strength, nrmCanvas, rghCanvas);

  const map = new THREE.CanvasTexture(colCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  map.needsUpdate = true;

  const normalMap = new THREE.CanvasTexture(nrmCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.anisotropy = 4;
  normalMap.needsUpdate = true;

  const roughnessMap = new THREE.CanvasTexture(rghCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.anisotropy = 4;
  roughnessMap.needsUpdate = true;

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * Pure multi-scale Sobel tangent-space normal + calibrated roughness packer (RGBA8: RGB=normal, A=roughness).
 * Used by WebGPU PBR texture arrays so both WebGL2 and WebGPU share identical photographic surface micro-relief.
 */
export function computePackedNormalRoughness(
  rgba: Uint8ClampedArray | Uint8Array,
  size: number,
  normalStrength = 3.6,
  minRough = 0.36,
  maxRough = 0.92,
): Uint8Array {
  const total = size * size;
  const height = new Float32Array(total);
  const rough = new Float32Array(total);
  const span = maxRough - minRough;

  for (let i = 0; i < total; i++) {
    const p = i << 2;
    const lum = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) * (1 / 255);
    height[i] = lum;
    let r = maxRough - lum * span;
    if (r < minRough) r = minRough;
    else if (r > maxRough) r = maxRough;
    rough[i] = r;
  }

  const tmp = new Float32Array(total);
  const macro = new Float32Array(total);
  const isPow2 = (size & (size - 1)) === 0;
  const mask = size - 1;
  const wrap = isPow2
    ? (v: number) => v & mask
    : (v: number) => ((v % size) + size) % size;

  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      tmp[row + x] =
        (height[row + wrap(x - 2)] +
          height[row + wrap(x - 1)] * 2 +
          height[row + x] * 3 +
          height[row + wrap(x + 1)] * 2 +
          height[row + wrap(x + 2)]) *
        (1 / 9);
    }
  }

  for (let y = 0; y < size; y++) {
    const r0 = wrap(y - 2) * size;
    const r1 = wrap(y - 1) * size;
    const r2 = y * size;
    const r3 = wrap(y + 1) * size;
    const r4 = wrap(y + 2) * size;
    for (let x = 0; x < size; x++) {
      macro[r2 + x] =
        (tmp[r0 + x] + tmp[r1 + x] * 2 + tmp[r2 + x] * 3 + tmp[r3 + x] * 2 + tmp[r4 + x]) *
        (1 / 9);
    }
  }

  const xM1 = new Int32Array(size);
  const xP1 = new Int32Array(size);
  const xM2 = new Int32Array(size);
  const xP2 = new Int32Array(size);
  for (let x = 0; x < size; x++) {
    xM1[x] = wrap(x - 1);
    xP1[x] = wrap(x + 1);
    xM2[x] = wrap(x - 2);
    xP2[x] = wrap(x + 2);
  }

  const out = new Uint8Array(total * 4);
  const fineWeight = 0.58 * normalStrength;
  const macroWeight = 0.42 * normalStrength;

  for (let y = 0; y < size; y++) {
    const yM1 = wrap(y - 1) * size;
    const y0 = y * size;
    const yP1 = wrap(y + 1) * size;
    const yM2 = wrap(y - 2) * size;
    const yP2 = wrap(y + 2) * size;

    for (let x = 0; x < size; x++) {
      const xm1 = xM1[x];
      const xp1 = xP1[x];
      const xm2 = xM2[x];
      const xp2 = xP2[x];

      const fDX =
        height[yM1 + xp1] +
        2 * height[y0 + xp1] +
        height[yP1 + xp1] -
        (height[yM1 + xm1] + 2 * height[y0 + xm1] + height[yP1 + xm1]);
      const fDY =
        height[yP1 + xm1] +
        2 * height[yP1 + x] +
        height[yP1 + xp1] -
        (height[yM1 + xm1] + 2 * height[yM1 + x] + height[yM1 + xp1]);

      const mDX =
        macro[yM2 + xp2] +
        2 * macro[y0 + xp2] +
        macro[yP2 + xp2] -
        (macro[yM2 + xm2] + 2 * macro[y0 + xm2] + macro[yP2 + xm2]);
      const mDY =
        macro[yP2 + xm2] +
        2 * macro[yP2 + x] +
        macro[yP2 + xp2] -
        (macro[yM2 + xm2] + 2 * macro[yM2 + x] + macro[yM2 + xp2]);

      const dX = fDX * fineWeight + mDX * macroWeight;
      const dY = fDY * fineWeight + mDY * macroWeight;
      const invLen = 1 / Math.sqrt(dX * dX + dY * dY + 1.0);

      const idx = (y0 + x) << 2;
      out[idx] = ((-dX * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
      out[idx + 1] = ((dY * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
      out[idx + 2] = ((invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
      let rByte = (rough[y0 + x] * 255 + 0.5) | 0;
      if (rByte < 0) rByte = 0;
      else if (rByte > 255) rByte = 255;
      out[idx + 3] = rByte;
    }
  }
  return out;
}

/**
 * Loads a photorealistic PBR texture scan into tightly packed RGBA8 albedo and packed
 * normal+roughness byte buffers ready for WebGPU `queue.writeTexture` array layer uploads.
 */
export async function loadPbrLayerPixels(
  imageUrl: string,
  options?: {
    size?: number;
    normalStrength?: number;
    minRough?: number;
    maxRough?: number;
  },
): Promise<{ albedo: Uint8Array; normalRough: Uint8Array } | null> {
  if (typeof document === 'undefined' || typeof Image === 'undefined') {
    return null;
  }
  const img = await new Promise<HTMLImageElement | null>((resolve) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => resolve(null);
    el.src = imageUrl;
  });
  if (!img) return null;

  const size = options?.size ?? 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.drawImage(img, 0, 0, size, size);
  const imgData = ctx.getImageData(0, 0, size, size);
  const albedo = new Uint8Array(imgData.data);
  const normalRough = computePackedNormalRoughness(
    imgData.data,
    size,
    options?.normalStrength ?? 3.6,
    options?.minRough ?? 0.36,
    options?.maxRough ?? 0.92,
  );
  return { albedo, normalRough };
}



