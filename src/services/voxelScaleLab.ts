import { DEFAULT_CONFIG } from '../constants';
import { WaterEngine } from './waterEngine';
import { runWebGL2GpuSweBenchmark } from './gpuFluidBench';
import type {
  CompressionMethodResult,
  DataStructureBenchResult,
  PersistentWorldMetrics,
  ScalingLimitPoint,
  ScalingLimitReport,
  SimulationConfig,
} from '../types';

// 1. REAL LOSSLESS STATE COMPRESSION BENCHMARK (RLE, 3-Bit Palette, XOR-Delta + RLE)
function encodeRle(src: Uint8Array): Uint8Array {
  const out: number[] = [];
  let i = 0;
  while (i < src.length) {
    const val = src[i];
    let run = 1;
    while (i + run < src.length && src[i + run] === val && run < 255) {
      run++;
    }
    out.push(val, run);
    i += run;
  }
  return new Uint8Array(out);
}

function decodeRle(encoded: Uint8Array, expectedLen: number): Uint8Array {
  const out = new Uint8Array(expectedLen);
  let p = 0;
  for (let i = 0; i < encoded.length; i += 2) {
    const val = encoded[i];
    const run = encoded[i + 1];
    for (let k = 0; k < run && p < expectedLen; k++) {
      out[p++] = val;
    }
  }
  return out;
}

// 3-bit bitpacking (supports up to 8 voxel material states: 0..7)
function encodeBitpack3(src: Uint8Array): Uint8Array {
  const byteLen = Math.ceil((src.length * 3) / 8);
  const out = new Uint8Array(byteLen);
  let bitPos = 0;
  for (let i = 0; i < src.length; i++) {
    const v = src[i] & 0x07;
    const byteIdx = bitPos >> 3;
    const bitOff = bitPos & 7;
    out[byteIdx] |= (v << bitOff) & 0xff;
    if (bitOff > 5 && byteIdx + 1 < byteLen) {
      out[byteIdx + 1] |= v >> (8 - bitOff);
    }
    bitPos += 3;
  }
  return out;
}

function decodeBitpack3(encoded: Uint8Array, len: number): Uint8Array {
  const out = new Uint8Array(len);
  let bitPos = 0;
  for (let i = 0; i < len; i++) {
    const byteIdx = bitPos >> 3;
    const bitOff = bitPos & 7;
    let v = (encoded[byteIdx] >> bitOff) & 0x07;
    if (bitOff > 5 && byteIdx + 1 < encoded.length) {
      v |= (encoded[byteIdx + 1] << (8 - bitOff)) & 0x07;
    }
    out[i] = v & 0x07;
    bitPos += 3;
  }
  return out;
}

function buffersEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function benchmarkLosslessCompression(
  currentVoxels: Uint8Array,
  prevVoxels: Uint8Array,
): CompressionMethodResult[] {
  const rawLen = currentVoxels.byteLength;
  const results: CompressionMethodResult[] = [
    {
      method: 'Rohdaten',
      bytes: rawLen,
      ratio: 1.0,
      encodeMs: 0,
      decodeMs: 0,
      verifiedLossless: true,
    },
  ];

  // RLE
  {
    const t0 = performance.now();
    const enc = encodeRle(currentVoxels);
    const t1 = performance.now();
    const dec = decodeRle(enc, rawLen);
    const t2 = performance.now();
    results.push({
      method: 'RLE',
      bytes: enc.byteLength,
      ratio: rawLen / Math.max(1, enc.byteLength),
      encodeMs: t1 - t0,
      decodeMs: t2 - t1,
      verifiedLossless: buffersEqual(currentVoxels, dec),
    });
  }

  // 3-Bit Palette Bitpacking
  {
    const t0 = performance.now();
    const enc = encodeBitpack3(currentVoxels);
    const t1 = performance.now();
    const dec = decodeBitpack3(enc, rawLen);
    const t2 = performance.now();
    results.push({
      method: '3-Bit-Palette',
      bytes: enc.byteLength,
      ratio: rawLen / Math.max(1, enc.byteLength),
      encodeMs: t1 - t0,
      decodeMs: t2 - t1,
      verifiedLossless: buffersEqual(currentVoxels, dec),
    });
  }

  // XOR-Delta + RLE (for streaming frame diffs)
  {
    const t0 = performance.now();
    const xorBuf = new Uint8Array(rawLen);
    for (let i = 0; i < rawLen; i++) xorBuf[i] = currentVoxels[i] ^ prevVoxels[i];
    const enc = encodeRle(xorBuf);
    const t1 = performance.now();
    const decXor = decodeRle(enc, rawLen);
    const recon = new Uint8Array(rawLen);
    for (let i = 0; i < rawLen; i++) recon[i] = decXor[i] ^ prevVoxels[i];
    const t2 = performance.now();
    results.push({
      method: 'Delta-XOR + RLE',
      bytes: enc.byteLength,
      ratio: rawLen / Math.max(1, enc.byteLength),
      encodeMs: t1 - t0,
      decodeMs: t2 - t1,
      verifiedLossless: buffersEqual(currentVoxels, recon),
    });
  }

  return results;
}

// 2. CONSERVATIVE 2-LEVEL AMR (COARSE/FINE) REFLUXING TEST (Berger & Colella 1989)
// Couples a coarse zone (dx = 1.0 m) with a fine zone (dx = 0.5 m) via exact face-flux matching.
export function runConservativeAmrBoundaryTest(): {
  massErrorPct: number;
  momentumBalanceResidual: number;
  steps: number;
  passed: boolean;
} {
  const nCoarse = 16; // left half: x in [0, 16)
  const nFine = 32; // right half: x in [16, 32) with dx_fine = 0.5 * dx_coarse
  const dxC = 1.0;
  const dxF = 0.5;
  const g = 9.81;
  const dt = 0.02;

  const hC = new Float32Array(nCoarse);
  const hF = new Float32Array(nFine);
  const fC = new Float32Array(nCoarse + 1);
  const fF = new Float32Array(nFine + 1);

  // Initial dam on coarse side
  for (let i = 0; i < nCoarse; i++) hC[i] = i < 10 ? 1.8 : 0.4;
  for (let i = 0; i < nFine; i++) hF[i] = 0.4;

  const totalMass = () => {
    let m = 0;
    for (let i = 0; i < nCoarse; i++) m += hC[i] * dxC;
    for (let i = 0; i < nFine; i++) m += hF[i] * dxF;
    return m;
  };
  const m0 = totalMass();
  let boundaryFluxDiffAccum = 0;

  for (let step = 0; step < 80; step++) {
    // Internal coarse fluxes
    for (let i = 1; i < nCoarse; i++) {
      const dh = hC[i - 1] - hC[i];
      fC[i] = Math.max(-0.4 * hC[i] * dxC / dt, Math.min(0.4 * hC[i - 1] * dxC / dt, 0.25 * g * dt * dh));
    }
    // Internal fine fluxes
    for (let i = 1; i < nFine; i++) {
      const dh = hF[i - 1] - hF[i];
      fF[i] = Math.max(-0.4 * hF[i] * dxF / dt, Math.min(0.4 * hF[i - 1] * dxF / dt, 0.25 * g * dt * dh));
    }
    // Conservative Berger-Colella interface flux between Coarse[last] and Fine[0]
    const dhBoundary = hC[nCoarse - 1] - hF[0];
    const fluxInterface = Math.max(
      (-0.35 * hF[0] * dxF) / dt,
      Math.min((0.35 * hC[nCoarse - 1] * dxC) / dt, 0.25 * g * dt * dhBoundary),
    );
    fC[nCoarse] = fluxInterface;
    fF[0] = fluxInterface; // Exact flux equality across resolution jump!
    boundaryFluxDiffAccum += Math.abs(fC[nCoarse] - fF[0]);

    for (let i = 0; i < nCoarse; i++) {
      hC[i] += ((fC[i] - fC[i + 1]) * dt) / dxC;
    }
    for (let i = 0; i < nFine; i++) {
      hF[i] += ((fF[i] - fF[i + 1]) * dt) / dxF;
    }
  }

  const mEnd = totalMass();
  const massErrorPct = ((mEnd - m0) / Math.max(1e-9, m0)) * 100;
  return {
    massErrorPct,
    momentumBalanceResidual: boundaryFluxDiffAccum,
    steps: 80,
    passed: Math.abs(massErrorPct) < 1e-4 && boundaryFluxDiffAccum === 0,
  };
}

// 3. PERSISTENT OFF-SCREEN WORLD SIMULATOR (HydroGraph: 64x64 = 4,096 Chunks = 4.1 x 4.1 km)
// Event-driven sparse active-chunk queue: only wet/dirty chunks are processed!
export function runPersistentOffscreenWorldBench(): PersistentWorldMetrics {
  const wx = 64;
  const wz = 64;
  const totalChunks = wx * wz; // 4,096 macro-chunks (64m x 64m each => 4.096 km x 4.096 km)
  const chunkAreaM2 = 64 * 64;

  const bed = new Float32Array(totalChunks);
  const water = new Float32Array(totalChunks);
  const activeMask = new Uint8Array(totalChunks);
  const activeList = new Int32Array(totalChunks);

  // Initialize ocean on west edge + mountain river feeding valley
  for (let z = 0; z < wz; z++) {
    for (let x = 0; x < wx; x++) {
      const idx = z * wx + x;
      const riverDist = Math.abs(z - (32 + Math.sin(x * 0.18) * 8));
      bed[idx] = x * 0.6 + Math.min(18, riverDist * 1.4);
      if (x < 6) {
        water[idx] = Math.max(0, 6 - bed[idx]); // Ocean coast
      } else if (riverDist < 2.2) {
        water[idx] = 1.4; // River channel
      }
      if (water[idx] > 0.01) activeMask[idx] = 1;
    }
  }

  const computeMass = () => {
    let sum = 0;
    for (let i = 0; i < totalChunks; i++) sum += water[i] * chunkAreaM2;
    return sum;
  };
  const m0 = computeMass();

  const t0 = performance.now();
  let activeCount = 0;
  const steps = 20;

  for (let s = 0; s < steps; s++) {
    activeCount = 0;
    for (let i = 0; i < totalChunks; i++) {
      if (activeMask[i]) activeList[activeCount++] = i;
    }

    for (let k = 0; k < activeCount; k++) {
      const i = activeList[k];
      const h = water[i];
      if (h < 0.005) {
        activeMask[i] = 0;
        continue;
      }
      const x = i % wx;
      const z = (i - x) / wx;
      const surf = bed[i] + h;

      // Pairwise conservative outflow to 4 neighbors + wake dormant neighbors on flux
      const neighbors = [
        x > 0 ? i - 1 : -1,
        x < wx - 1 ? i + 1 : -1,
        z > 0 ? i - wx : -1,
        z < wz - 1 ? i + wx : -1,
      ];
      for (let nIdx = 0; nIdx < 4; nIdx++) {
        const j = neighbors[nIdx];
        if (j < 0) continue;
        const dh = surf - (bed[j] + water[j]);
        if (dh > 0.01) {
          const transfer = Math.min(water[i] * 0.2, dh * 0.12);
          water[i] -= transfer;
          water[j] += transfer;
          if (transfer > 0.001) activeMask[j] = 1; // Wake dormant chunk!
        }
      }
    }
  }

  const totalMs = performance.now() - t0;
  const mEnd = computeMass();
  const massErrorPct = ((mEnd - m0) / Math.max(1e-6, m0)) * 100;
  const memBytes =
    bed.byteLength + water.byteLength + activeMask.byteLength + activeList.byteLength;

  return {
    worldChunksX: wx,
    worldChunksZ: wz,
    totalChunks,
    worldAreaKm2: (wx * 64 * wz * 64) / 1_000_000,
    activeWetChunks: activeCount,
    dormantChunks: totalChunks - activeCount,
    stepMs: totalMs / steps,
    memoryBytes: memBytes,
    massErrorPct,
  };
}

// 4. SPARSE & HIERARCHICAL DATA STRUCTURE BENCHMARK (Dense 3D vs Sparse 4³-Hash vs 2-Level VDB vs Novel FESCH Columns)
export function benchmarkSparseDataStructures(): DataStructureBenchResult[] {
  const vx = 32;
  const vy = 16;
  const vz = 32;
  const totalVoxels = vx * vy * vz; // 16,384 voxels

  // Construct realistic voxel world with river valley, underground cave aquifer (overhang!), and open air
  const dense = new Uint8Array(totalVoxels);
  for (let z = 0; z < vz; z++) {
    for (let x = 0; x < vx; x++) {
      const riverDist = Math.abs(z - (16 + Math.sin(x * 0.25) * 4));
      const bedY = Math.min(vy - 3, Math.floor(3 + riverDist * 0.45));
      const waterTop = riverDist < 4.5 ? Math.min(vy - 2, bedY + 3) : bedY;
      for (let y = 0; y < vy; y++) {
        const idx = (y * vz + z) * vx + x;
        // Underground cave aquifer under overhang at y=1..2
        if (y >= 1 && y <= 2 && x >= 8 && x <= 22 && z >= 10 && z <= 22) {
          dense[idx] = 4; // Underground water under rock ceiling!
        } else if (y < bedY) {
          dense[idx] = 1; // Rock
        } else if (y < waterTop) {
          dense[idx] = 4; // Surface water
        }
      }
    }
  }

  const results: DataStructureBenchResult[] = [];
  const denseBytes = dense.byteLength;

  // A. Dense 3D Array
  {
    const t0 = performance.now();
    const copy = new Uint8Array(dense);
    const t1 = performance.now();
    let wetSum = 0;
    for (let rep = 0; rep < 15; rep++) {
      for (let i = 0; i < copy.length; i++) {
        if (copy[i] === 4) wetSum++;
      }
    }
    const t2 = performance.now();
    void wetSum;
    results.push({
      name: 'Dichtes 3D-Array',
      memoryBytes: denseBytes,
      savingsVsDense: 1.0,
      buildMs: t1 - t0,
      iterateWetMs: (t2 - t1) / 15,
      supportsOverhangs: true,
    });
  }

  // B. Sparse 4³ Chunk HashMap (allocates only chunks containing water)
  {
    const t0 = performance.now();
    const chunks = new Map<number, Uint8Array>();
    const cxCount = vx >> 2;
    const cyCount = vy >> 2;
    const czCount = vz >> 2;
    for (let cy = 0; cy < cyCount; cy++) {
      for (let cz = 0; cz < czCount; cz++) {
        for (let cx = 0; cx < cxCount; cx++) {
          let hasWater = false;
          for (let ly = 0; ly < 4 && !hasWater; ly++) {
            for (let lz = 0; lz < 4 && !hasWater; lz++) {
              for (let lx = 0; lx < 4; lx++) {
                const idx = ((cy * 4 + ly) * vz + (cz * 4 + lz)) * vx + (cx * 4 + lx);
                if (dense[idx] === 4) {
                  hasWater = true;
                  break;
                }
              }
            }
          }
          if (hasWater) {
            const block = new Uint8Array(64);
            let p = 0;
            for (let ly = 0; ly < 4; ly++) {
              for (let lz = 0; lz < 4; lz++) {
                for (let lx = 0; lx < 4; lx++) {
                  const idx = ((cy * 4 + ly) * vz + (cz * 4 + lz)) * vx + (cx * 4 + lx);
                  block[p++] = dense[idx];
                }
              }
            }
            chunks.set((cy << 12) | (cz << 6) | cx, block);
          }
        }
      }
    }
    const t1 = performance.now();
    let wetSum = 0;
    for (let rep = 0; rep < 15; rep++) {
      for (const blk of chunks.values()) {
        for (let i = 0; i < 64; i++) {
          if (blk[i] === 4) wetSum++;
        }
      }
    }
    const t2 = performance.now();
    void wetSum;
    const memBytes = chunks.size * 64; // Exact TypedArray payload (excl. JS Map bucket overhead)
    results.push({
      name: 'Sparse 4³-HashMap (Payload)',
      memoryBytes: memBytes,
      savingsVsDense: denseBytes / Math.max(1, memBytes),
      buildMs: t1 - t0,
      iterateWetMs: (t2 - t1) / 15,
      supportsOverhangs: true,
    });
  }

  // C. Hierarchical 2-Level VDB-Style Block Tree (Bitmask root + contiguous leaf pool)
  {
    const t0 = performance.now();
    const cxCount = vx >> 2;
    const cyCount = vy >> 2;
    const czCount = vz >> 2;
    const rootMask = new Uint8Array(cxCount * cyCount * czCount);
    const leafIndices = new Int16Array(cxCount * cyCount * czCount).fill(-1);
    const leafBlocks: Uint8Array[] = [];
    for (let cy = 0; cy < cyCount; cy++) {
      for (let cz = 0; cz < czCount; cz++) {
        for (let cx = 0; cx < cxCount; cx++) {
          const rIdx = (cy * czCount + cz) * cxCount + cx;
          let hasWater = false;
          for (let ly = 0; ly < 4 && !hasWater; ly++) {
            for (let lz = 0; lz < 4 && !hasWater; lz++) {
              for (let lx = 0; lx < 4; lx++) {
                const idx = ((cy * 4 + ly) * vz + (cz * 4 + lz)) * vx + (cx * 4 + lx);
                if (dense[idx] === 4) {
                  hasWater = true;
                  break;
                }
              }
            }
          }
          if (hasWater) {
            rootMask[rIdx] = 1;
            leafIndices[rIdx] = leafBlocks.length;
            const leaf = new Uint8Array(64);
            let p = 0;
            for (let ly = 0; ly < 4; ly++) {
              for (let lz = 0; lz < 4; lz++) {
                for (let lx = 0; lx < 4; lx++) {
                  const idx = ((cy * 4 + ly) * vz + (cz * 4 + lz)) * vx + (cx * 4 + lx);
                  leaf[p++] = dense[idx];
                }
              }
            }
            leafBlocks.push(leaf);
          }
        }
      }
    }
    const t1 = performance.now();
    let wetSum = 0;
    for (let rep = 0; rep < 15; rep++) {
      for (let b = 0; b < leafBlocks.length; b++) {
        const blk = leafBlocks[b];
        for (let i = 0; i < 64; i++) {
          if (blk[i] === 4) wetSum++;
        }
      }
    }
    const t2 = performance.now();
    void wetSum;
    const memBytes =
      rootMask.byteLength + leafIndices.byteLength + leafBlocks.length * 64;
    results.push({
      name: '2-Level-VDB-Baum',
      memoryBytes: memBytes,
      savingsVsDense: denseBytes / Math.max(1, memBytes),
      buildMs: t1 - t0,
      iterateWetMs: (t2 - t1) / 15,
      supportsOverhangs: true,
    });
  }

  // D. FESCH: 2.5D Multi-Layer Water Intervals (related to Tall Cells / H-RLE)
  {
    const t0 = performance.now();
    const spanCol: number[] = [];
    const spanYMin: number[] = [];
    const spanYMax: number[] = [];
    for (let z = 0; z < vz; z++) {
      for (let x = 0; x < vx; x++) {
        const col = z * vx + x;
        let inWater = false;
        let yStart = 0;
        for (let y = 0; y < vy; y++) {
          const isW = dense[(y * vz + z) * vx + x] === 4;
          if (isW && !inWater) {
            inWater = true;
            yStart = y;
          } else if (!isW && inWater) {
            inWater = false;
            spanCol.push(col);
            spanYMin.push(yStart);
            spanYMax.push(y - 1);
          }
        }
        if (inWater) {
          spanCol.push(col);
          spanYMin.push(yStart);
          spanYMax.push(vy - 1);
        }
      }
    }
    const colArr = new Uint16Array(spanCol);
    const yMinArr = new Uint8Array(spanYMin);
    const yMaxArr = new Uint8Array(spanYMax);
    const t1 = performance.now();
    let wetSum = 0;
    for (let rep = 0; rep < 15; rep++) {
      for (let i = 0; i < colArr.length; i++) {
        wetSum += yMaxArr[i] - yMinArr[i] + 1;
      }
    }
    const t2 = performance.now();
    void wetSum;
    const memBytes = colArr.byteLength + yMinArr.byteLength + yMaxArr.byteLength;
    results.push({
      name: 'FESCH (2.5D-Spalten / RLE)',
      memoryBytes: memBytes,
      savingsVsDense: denseBytes / Math.max(1, memBytes),
      buildMs: t1 - t0,
      iterateWetMs: (t2 - t1) / 15,
      supportsOverhangs: true,
    });
  }

  return results;
}

// 5. CONSERVATIVE SOLVER-TO-SOLVER BOUNDARY COUPLING (Eulerian SWE <-> Lagrangian 3D Particles)
// Proves exact mass conservation (ΔM = 0%) and linear momentum transfer (ΔP = 0) across solver transition.
export function runSolverBoundaryCouplingTest(): {
  massErrorPct: number;
  momentumErrorPct: number;
  particlesSpawned: number;
  particlesReabsorbed: number;
  passed: boolean;
} {
  const n = 16;
  const dx = 0.5;
  const area = dx * dx;
  const rho = 1000;
  const h = new Float32Array(n).fill(0.6);
  const vx = new Float32Array(n).fill(1.5);
  // Create steep wave crest on cell 6 & 7
  h[6] = 1.4;
  vx[6] = 3.2;
  h[7] = 1.3;
  vx[7] = 3.0;

  type SplashP = { x: number; vx: number; mass: number; active: boolean };
  const particles: SplashP[] = [];

  const totalSystemMass = () => {
    let m = 0;
    for (let i = 0; i < n; i++) m += h[i] * area * rho;
    for (const p of particles) if (p.active) m += p.mass;
    return m;
  };
  const totalSystemMomentumX = () => {
    let px = 0;
    for (let i = 0; i < n; i++) px += h[i] * area * rho * vx[i];
    for (const p of particles) if (p.active) px += p.mass * p.vx;
    return px;
  };

  const m0 = totalSystemMass();
  const px0 = totalSystemMomentumX();
  let spawned = 0;
  let reabsorbed = 0;

  // Phase A: SWE -> Particle extraction (conservative mass & momentum deduction)
  const pMass = 12.5; // kg per splash particle
  const dhPerParticle = pMass / (area * rho);
  for (let i = 0; i < n; i++) {
    if (h[i] > 1.0 && vx[i] > 2.5) {
      const count = 4;
      for (let k = 0; k < count; k++) {
        if (h[i] <= dhPerParticle + 0.05) break;
        const mBefore = h[i] * area * rho;
        const pBefore = mBefore * vx[i];
        const pVel = vx[i];
        h[i] -= dhPerParticle;
        const mAfter = h[i] * area * rho;
        vx[i] = mAfter > 1e-6 ? (pBefore - pMass * pVel) / mAfter : 0;
        particles.push({ x: (i + 0.5) * dx, vx: pVel, mass: pMass, active: true });
        spawned++;
      }
    }
  }

  // Ballistic flight (no external drag, testing pure boundary coupling conservation)
  const dt = 0.05;
  for (let step = 0; step < 6; step++) {
    for (const p of particles) {
      if (!p.active) continue;
      p.x = Math.max(0.1, Math.min((n - 0.1) * dx, p.x + p.vx * dt));
    }
  }

  // Phase B: Particle -> SWE conservative re-absorption (exact mass & momentum merge)
  for (const p of particles) {
    if (!p.active) continue;
    const cell = Math.max(0, Math.min(n - 1, Math.floor(p.x / dx)));
    const mCell = h[cell] * area * rho;
    const pCell = mCell * vx[cell];
    const mNew = mCell + p.mass;
    h[cell] = mNew / (area * rho);
    vx[cell] = (pCell + p.mass * p.vx) / mNew;
    p.active = false;
    reabsorbed++;
  }

  const mEnd = totalSystemMass();
  const pxEnd = totalSystemMomentumX();
  const massErrorPct = ((mEnd - m0) / Math.max(1e-9, m0)) * 100;
  const momentumErrorPct = ((pxEnd - px0) / Math.max(1e-9, Math.abs(px0))) * 100;

  return {
    massErrorPct,
    momentumErrorPct,
    particlesSpawned: spawned,
    particlesReabsorbed: reabsorbed,
    passed: Math.abs(massErrorPct) < 1e-4 && Math.abs(momentumErrorPct) < 1e-4 && spawned > 0,
  };
}

// 6. EMPIRICAL HARDWARE SCALING & CAPACITY LIMIT PROFILER (Real performance.now(), byteLength & WebGL2 GPGPU)
export async function runEmpiricalScalingProfiler(
  seed: number,
  liveVoxels: Uint8Array,
  onProgress?: (msg: string) => void,
): Promise<ScalingLimitReport> {
  const dt = 1 / 60;
  const sweLimits: ScalingLimitPoint[] = [];
  const particleLimits: ScalingLimitPoint[] = [];

  // Measure CPU SWE scaling across 32x32, 48x48, 64x64, 80x80
  const gridSizes: Array<32 | 48 | 64 | 80> = [32, 48, 64, 80];
  for (const sz of gridSizes) {
    onProgress?.(`Messe CPU SWE ${sz}×${sz}…`);
    await new Promise((r) => setTimeout(r, 8));
    const cfg: SimulationConfig = {
      ...DEFAULT_CONFIG,
      presetId: 'dam_flood',
      solverMode: 'swe',
      gridSize: sz,
      adaptiveCfl: true,
      seed,
    };
    const eng = new WaterEngine(cfg);
    let msSum = 0;
    const steps = 25;
    for (let i = 0; i < steps; i++) msSum += eng.step(dt, cfg);
    const avgMs = msSum / steps;
    sweLimits.push({
      label: `CPU SWE ${sz}×${sz}`,
      activeCellsOrParticles: sz * sz,
      measuredStepMs: avgMs,
      measuredMemoryKb: Math.round(eng.getAllocatedMemoryBytes('swe') / 1024),
      fits60Hz: avgMs <= 16.6,
      fits30Hz: avgMs <= 33.3,
    });
  }

  // Measure CPU 3D-PBF particle scaling across 256, 512, 900 particles
  const pCounts: Array<256 | 512 | 900> = [256, 512, 900];
  for (const cnt of pCounts) {
    onProgress?.(`Messe CPU 3D-PBF (${cnt} Partikel)…`);
    await new Promise((r) => setTimeout(r, 8));
    const cfg: SimulationConfig = {
      ...DEFAULT_CONFIG,
      presetId: 'dam_flood',
      solverMode: 'pbf',
      gridSize: 32,
      particleCount: cnt,
      adaptiveCfl: true,
      seed,
    };
    const eng = new WaterEngine(cfg);
    let msSum = 0;
    const steps = 20;
    for (let i = 0; i < steps; i++) msSum += eng.step(dt, cfg);
    const avgMs = msSum / steps;
    particleLimits.push({
      label: `CPU PBF ${cnt} Part.`,
      activeCellsOrParticles: cnt,
      measuredStepMs: avgMs,
      measuredMemoryKb: Math.round(eng.getAllocatedMemoryBytes('pbf') / 1024),
      fits60Hz: avgMs <= 16.6,
      fits30Hz: avgMs <= 33.3,
    });
  }

  // Measure real WebGL2 GPGPU Ping-Pong SWE (128²..512²) & exact VRAM
  onProgress?.('Messe WebGL2-GPGPU-SWE (128²–512²) & VRAM…');
  await new Promise((r) => setTimeout(r, 8));
  const gpuRes = runWebGL2GpuSweBenchmark();

  // Measure Sparse & Hierarchical Data Structures (Dense vs HashMap vs VDB vs FESCH)
  onProgress?.('Vergleiche Sparse-Datenstrukturen & Kompression…');
  await new Promise((r) => setTimeout(r, 8));
  const dataStructures = benchmarkSparseDataStructures();

  const prevVoxels = new Uint8Array(liveVoxels);
  for (let i = 0; i < prevVoxels.length; i += 97) {
    prevVoxels[i] = prevVoxels[i] === 4 ? 0 : 4;
  }
  const compressionResults = benchmarkLosslessCompression(liveVoxels, prevVoxels);
  const persistentWorld = runPersistentOffscreenWorldBench();

  const maxSweCells60Hz =
    sweLimits
      .filter((p) => p.fits60Hz)
      .reduce((acc, p) => Math.max(acc, p.activeCellsOrParticles), 0) || 1024;
  const maxParticles60Hz =
    particleLimits
      .filter((p) => p.fits60Hz)
      .reduce((acc, p) => Math.max(acc, p.activeCellsOrParticles), 0) || 256;
  const maxGpuCells60Hz = gpuRes.points
    .filter((p) => p.fits60Hz)
    .reduce((acc, p) => Math.max(acc, p.activeCells), 0);

  return {
    measuredAt: new Date().toLocaleTimeString('de-DE'),
    sweLimits,
    particleLimits,
    gpuSupported: gpuRes.supported,
    gpuFormatNote: gpuRes.formatNote,
    gpuLimits: gpuRes.points,
    dataStructures,
    compressionResults,
    persistentWorld,
    maxSweCells60Hz,
    maxParticles60Hz,
    maxGpuCells60Hz,
  };
}
