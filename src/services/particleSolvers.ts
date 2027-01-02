import type { NonFiniteDiagnostic, SimulationConfig, SolverMode } from '../types';
import type { ObstacleBox } from './waterEngine';
import { MAX_OBS_BOXES, MAX_TERRAIN_DIM, WasmParticleSlab } from './wasmParticleKernel';

const WORLD_SIZE = 10;
const HALF_WORLD = 5;
const CELL_SIZE = 0.5; // 0.5 m grid spacing
const GRID_PAD = 2; // 2 ghost nodes per side so x in [-5,+5], y in [0,4.5] always has fx in [0.5, 1.5]
const GRID_X = 20 + GRID_PAD * 2; // 24 nodes: indices 0..23
const GRID_Y = 10 + GRID_PAD * 2; // 14 nodes: indices 0..13
const GRID_Z = 20 + GRID_PAD * 2; // 24 nodes: indices 0..23
const GRID_CELLS = GRID_X * GRID_Y * GRID_Z;

// Zero-Collision Direct 3D Bounded Cell Grid + Flat CSR Neighbor Arena (Zero-GC Slab)
const NBR_CELL_X = 20;
const NBR_CELL_Y = 12;
const NBR_CELL_Z = 20;
const NBR_GRID_CELLS = NBR_CELL_X * NBR_CELL_Y * NBR_CELL_Z; // 4,800 cells (~19 KB, L1/L2 resident)
const MAX_NBR_PER_PARTICLE = 32;

export type ParticleSolverStats = {
  totalMassKg: number;
  totalMomentumKgMs: number;
  kineticEnergyJ: number;
  potentialEnergyJ: number;
  elasticEnergyJ: number;
  maxVelocityMs: number;
  avgVelocityMs: number;
  maxPressureKpa: number;
  cflNumber: number;
  substepsUsed: number;
  hasNaN: boolean;
  firstNonFinite: NonFiniteDiagnostic | null;
  memoryBytes: number;
};

export type ParticleStepResult = {
  integratedDt: number;
  substepsUsed: number;
  maxCfl: number;
  firstNonFinite: NonFiniteDiagnostic | null;
};

export type BSplineStencilDiagnostics = {
  gxF: number;
  gyF: number;
  gzF: number;
  fx: number;
  fy: number;
  fz: number;
  sumW: number;
  minW: number;
  linearReproMaxErr: number;
  momentTensorMaxErr: number;
};

// Exact 3-node Quadratic B-Spline weights (Jiang et al. 2015 / Hu et al. 2018 MLS-MPM)
// Valid for fx in [0.5, 1.5], guaranteeing:
//   sum(w) = 1, w >= 0, sum(w * dx_i) = 0, and D_p = sum(w * dx_i dx_i^T) = (1/4) * dx^2 * I
function quadraticBSplineWeights(fx: number, outW: [number, number, number]): void {
  const w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
  const w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
  const w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
  outW[0] = w0;
  outW[1] = w1;
  outW[2] = w2;
}

function clampGridCoord(g: number, maxNodes: number): number {
  const lo = 1.5;
  const hi = maxNodes - 2.5;
  return g < lo ? lo : g > hi ? hi : g;
}

/**
 * Verifies exact Quadratic B-Spline partition of unity, non-negativity,
 * linear reproduction, and constant inertia tensor D_p = (1/4)*dx^2*I at (wx, wy, wz).
 */
export function verifyBSplineStencilAt(
  wx: number,
  wy: number,
  wz: number,
): BSplineStencilDiagnostics {
  const gxF = clampGridCoord((wx + HALF_WORLD) / CELL_SIZE + GRID_PAD, GRID_X);
  const gyF = clampGridCoord(wy / CELL_SIZE + GRID_PAD, GRID_Y);
  const gzF = clampGridCoord((wz + HALF_WORLD) / CELL_SIZE + GRID_PAD, GRID_Z);

  const bx = Math.floor(gxF - 0.5);
  const by = Math.floor(gyF - 0.5);
  const bz = Math.floor(gzF - 0.5);

  const fx = gxF - bx;
  const fy = gyF - by;
  const fz = gzF - bz;

  const wxBuf: [number, number, number] = [0, 0, 0];
  const wyBuf: [number, number, number] = [0, 0, 0];
  const wzBuf: [number, number, number] = [0, 0, 0];
  quadraticBSplineWeights(fx, wxBuf);
  quadraticBSplineWeights(fy, wyBuf);
  quadraticBSplineWeights(fz, wzBuf);

  let sumW = 0;
  let minW = Infinity;
  let linX = 0;
  let linY = 0;
  let linZ = 0;
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];

  for (let dy = 0; dy < 3; dy++) {
    const dpy = (by + dy - gyF) * CELL_SIZE;
    for (let dz = 0; dz < 3; dz++) {
      const dpz = (bz + dz - gzF) * CELL_SIZE;
      for (let dx = 0; dx < 3; dx++) {
        const dpx = (bx + dx - gxF) * CELL_SIZE;
        const w = wxBuf[dx] * wyBuf[dy] * wzBuf[dz];
        sumW += w;
        if (w < minW) minW = w;
        linX += w * dpx;
        linY += w * dpy;
        linZ += w * dpz;
        M[0] += w * dpx * dpx;
        M[1] += w * dpx * dpy;
        M[2] += w * dpx * dpz;
        M[3] += w * dpy * dpx;
        M[4] += w * dpy * dpy;
        M[5] += w * dpy * dpz;
        M[6] += w * dpz * dpx;
        M[7] += w * dpz * dpy;
        M[8] += w * dpz * dpz;
      }
    }
  }

  const targetDiag = 0.25 * CELL_SIZE * CELL_SIZE;
  const expectedM = [targetDiag, 0, 0, 0, targetDiag, 0, 0, 0, targetDiag];
  let momentTensorMaxErr = 0;
  for (let k = 0; k < 9; k++) {
    const e = Math.abs(M[k] - expectedM[k]);
    if (e > momentTensorMaxErr) momentTensorMaxErr = e;
  }

  return {
    gxF,
    gyF,
    gzF,
    fx,
    fy,
    fz,
    sumW,
    minW,
    linearReproMaxErr: Math.max(Math.abs(linX), Math.abs(linY), Math.abs(linZ)),
    momentTensorMaxErr,
  };
}

export class ParticleFluidSolver {
  public count: number;
  public particleMass: number;
  public restDensity: number;
  public smoothingH = 0.62;
  public lastSubstepsUsed = 1;
  public lastMaxCfl = 0;
  public lastDivergenceBeforeL2 = 0;
  public lastDivergenceAfterL2 = 0;
  public lastElasticEnergyJ = 0;
  public firstNonFinite: NonFiniteDiagnostic | null = null;

  // Core particle state
  public pos: Float32Array; // 3 * N
  public prevPos: Float32Array; // 3 * N (PBF)
  public vel: Float32Array; // 3 * N
  public velTmp: Float32Array; // 3 * N (XSPH)
  public acc: Float32Array; // 3 * N
  public density: Float32Array; // N
  public pressure: Float32Array; // N (Pa)
  public lambda: Float32Array; // N (PBF)
  public deltaPos: Float32Array; // 3 * N (PBF)
  public affineC: Float32Array; // 9 * N (APIC / MPM 3x3 C_p)
  public volRatioJ: Float32Array; // N (MPM J_p for liquid)
  public deformationF: Float32Array; // 9 * N (MPM 3x3 elastic deformation gradient F_p for ice)
  public phaseState: Uint8Array; // 0=liquid, 1=ice, 2=steam

  // 3D Eulerian background grid for FLIP / APIC / MPM (with 2-node ghost padding)
  private gridMass: Float32Array;
  private gridVx: Float32Array;
  private gridVy: Float32Array;
  private gridVz: Float32Array;
  private gridOldVx: Float32Array;
  private gridOldVy: Float32Array;
  private gridOldVz: Float32Array;
  private gridDiv: Float32Array;
  private gridP: Float32Array;
  private gridSolid: Uint8Array;

  // Zero-Collision Direct 3D Cell Grid + Symmetric Unique-Pair Arena (Zero-Copy WASM Slab)
  private readonly wasmSlab: WasmParticleSlab;
  private cellHead: Int32Array;
  private cellNext: Int32Array;
  private dirtyCells: Int32Array;
  private dirtyCellCount = 0;
  private pCellX: Int32Array;
  private pCellY: Int32Array;
  private pCellZ: Int32Array;
  private pairA: Int32Array;
  private pairB: Int32Array;
  private pairCount = 0;
  private sphInvRho: Float32Array;
  private sphPOverRho2: Float32Array;
  private pbfGradX: Float32Array;
  private pbfGradY: Float32Array;
  private pbfGradZ: Float32Array;
  private pbfSumGradSq: Float32Array;
  private pbfActA: Int32Array;
  private pbfActB: Int32Array;
  private pbfPairGx: Float32Array;
  private pbfPairGy: Float32Array;
  private pbfPairGz: Float32Array;
  private pbfPairSCorr: Float32Array;
  private pbfPairW: Float32Array;

  // Compact active Eulerian grid node slab for sub-1ms FLIP/APIC/MPM SOR & normalize
  private activeNodes: Int32Array;
  private activeNodeRhs: Float32Array;
  private activeNodeInvDiag: Float32Array;

  private wxBuf: [number, number, number] = [0, 0, 0];
  private wyBuf: [number, number, number] = [0, 0, 0];
  private wzBuf: [number, number, number] = [0, 0, 0];

  constructor(count: number, restDensity: number) {
    this.count = count;
    this.restDensity = restDensity;
    this.particleMass = restDensity * 0.042;

    const maxPairs = Math.max(1024, Math.ceil((count * MAX_NBR_PER_PARTICLE) / 2));
    const slab = new WasmParticleSlab(count, NBR_GRID_CELLS, maxPairs);
    this.wasmSlab = slab;

    this.pos = slab.pos;
    this.prevPos = slab.prevPos;
    this.vel = slab.vel;
    this.velTmp = slab.velTmp;
    this.acc = slab.acc;
    this.density = slab.density;
    this.pressure = slab.pressure;
    this.lambda = slab.lambda;
    this.deltaPos = slab.deltaPos;
    this.affineC = slab.affineC;
    this.volRatioJ = slab.volRatioJ;
    this.deformationF = slab.deformationF;
    this.phaseState = new Uint8Array(count);

    this.gridMass = slab.gridMass;
    this.gridVx = slab.gridVx;
    this.gridVy = slab.gridVy;
    this.gridVz = slab.gridVz;
    this.gridOldVx = slab.gridOldVx;
    this.gridOldVy = slab.gridOldVy;
    this.gridOldVz = slab.gridOldVz;
    this.gridDiv = slab.gridDiv;
    this.gridP = slab.gridP;
    this.gridSolid = slab.gridSolid;

    this.cellHead = slab.cellHead;
    this.cellNext = slab.cellNext;
    this.dirtyCells = slab.dirtyCells;
    this.pCellX = slab.pCellX;
    this.pCellY = slab.pCellY;
    this.pCellZ = slab.pCellZ;
    this.pairA = slab.pairA;
    this.pairB = slab.pairB;
    this.sphInvRho = slab.sphInvRho;
    this.sphPOverRho2 = slab.sphPOverRho2;
    this.pbfGradX = slab.pbfGradX;
    this.pbfGradY = slab.pbfGradY;
    this.pbfGradZ = slab.pbfGradZ;
    this.pbfSumGradSq = slab.pbfSumGradSq;
    this.pbfActA = slab.pbfActA;
    this.pbfActB = slab.pbfActB;
    this.pbfPairGx = slab.pbfPairGx;
    this.pbfPairGy = slab.pbfPairGy;
    this.pbfPairGz = slab.pbfPairGz;
    this.pbfPairSCorr = slab.pbfPairSCorr;
    this.pbfPairW = slab.pbfPairW;

    this.activeNodes = slab.activeNodes;
    this.activeNodeRhs = slab.activeNodeRhs;
    this.activeNodeInvDiag = slab.activeNodeInvDiag;

    this.resetDeformationF();
  }

  public get isWasmActive(): boolean {
    return this.wasmSlab.isWasmActive;
  }

  private cachedTerrainN = 0;
  private cachedTerrainVersion = -1;
  private cachedObsCount = 0;

  private syncTerrainAndObstaclesToWasm(
    terrainField: { data: Float32Array; n: number; version?: number } | undefined,
    obstacles: ObstacleBox[],
  ): void {
    if (
      !this.wasmSlab.isWasmActive ||
      !terrainField ||
      terrainField.n < 2 ||
      terrainField.n > MAX_TERRAIN_DIM ||
      terrainField.data.length < terrainField.n * terrainField.n
    ) {
      this.cachedTerrainN = 0;
      this.cachedObsCount = 0;
      return;
    }

    let obsCount = 0;
    const outObs = this.wasmSlab.obsBoxes;
    for (let b = 0; b < obstacles.length; b++) {
      const box = obstacles[b];
      if (box.blocksFlow === false) continue;
      if (obsCount >= MAX_OBS_BOXES) {
        // Too many custom mask boxes for fixed WASM table -> fall back cleanly to JS collision
        this.cachedTerrainN = 0;
        this.cachedObsCount = 0;
        return;
      }
      const b6 = obsCount * 6;
      outObs[b6] = box.x;
      outObs[b6 + 1] = box.width * 0.5;
      outObs[b6 + 2] = box.z;
      outObs[b6 + 3] = box.depth * 0.5;
      outObs[b6 + 4] = (box.yBase !== undefined ? box.yBase : -0.1) + box.height;
      outObs[b6 + 5] = 0;
      obsCount++;
    }

    const ver = terrainField.version;
    if (
      this.cachedTerrainN !== terrainField.n ||
      ver === undefined ||
      ver !== this.cachedTerrainVersion
    ) {
      const len = terrainField.n * terrainField.n;
      this.wasmSlab.terrainCache.set(terrainField.data.subarray(0, len));
      this.cachedTerrainN = terrainField.n;
      this.cachedTerrainVersion = ver ?? -1;
      this.solidCacheCounter = 0;
    }
    this.cachedObsCount = obsCount;
  }

  private resetDeformationF(): void {
    const F = this.deformationF;
    F.fill(0);
    for (let i = 0; i < this.count; i++) {
      const i9 = i * 9;
      F[i9] = 1;
      F[i9 + 4] = 1;
      F[i9 + 8] = 1;
    }
  }

  public getAllocatedBytes(): number {
    return (
      this.pos.byteLength +
      this.prevPos.byteLength +
      this.vel.byteLength +
      this.velTmp.byteLength +
      this.acc.byteLength +
      this.density.byteLength +
      this.pressure.byteLength +
      this.lambda.byteLength +
      this.deltaPos.byteLength +
      this.affineC.byteLength +
      this.volRatioJ.byteLength +
      this.deformationF.byteLength +
      this.phaseState.byteLength +
      this.gridMass.byteLength +
      this.gridVx.byteLength +
      this.gridVy.byteLength +
      this.gridVz.byteLength +
      this.gridOldVx.byteLength +
      this.gridOldVy.byteLength +
      this.gridOldVz.byteLength +
      this.gridDiv.byteLength +
      this.gridP.byteLength +
      this.gridSolid.byteLength +
      this.cellHead.byteLength +
      this.cellNext.byteLength +
      this.pairA.byteLength +
      this.pairB.byteLength
    );
  }

  public initFromScenario(
    sampleTerrain: (x: number, z: number) => number,
    config: SimulationConfig,
    damBreak: boolean,
    rng: () => number,
  ): void {
    this.restDensity = config.waterDensity;
    const targetWaterVol = damBreak ? 18.0 : 28.0;
    this.particleMass = (config.waterDensity * targetWaterVol) / this.count;

    this.solidCacheCounter = 0;
    this.firstNonFinite = null;
    this.lastMaxCfl = 0;
    this.lastDivergenceBeforeL2 = 0;
    this.lastDivergenceAfterL2 = 0;
    this.lastElasticEnergyJ = 0;
    this.vel.fill(0);
    this.velTmp.fill(0);
    this.acc.fill(0);
    this.affineC.fill(0);
    this.volRatioJ.fill(1);
    this.resetDeformationF();
    this.density.fill(config.waterDensity);
    this.pressure.fill(0);
    this.gridOldVx.fill(0);
    this.gridOldVy.fill(0);
    this.gridOldVz.fill(0);

    const n = this.count;
    const xMin = damBreak ? -4.5 : -4.2;
    const xMax = damBreak ? -1.0 : 4.2;
    const zMin = -4.2;
    const zMax = 4.2;
    const layers = Math.max(2, Math.round(Math.cbrt(n) * 0.55));
    const perLayer = Math.ceil(n / layers);
    const cols = Math.ceil(Math.sqrt(perLayer));
    const rows = Math.ceil(perLayer / cols);

    for (let i = 0; i < n; i++) {
      const layer = Math.floor(i / perLayer);
      const rem = i % perLayer;
      const r = Math.floor(rem / cols);
      const c = rem % cols;

      const u = (c + 0.5 + (rng() - 0.5) * 0.2) / cols;
      const v = (r + 0.5 + (rng() - 0.5) * 0.2) / rows;
      const wx = xMin + u * (xMax - xMin);
      const wz = zMin + v * (zMax - zMin);
      const bedY = sampleTerrain(wx, wz);
      const wy = bedY + 0.22 + layer * 0.34;

      const i3 = i * 3;
      this.pos[i3] = wx;
      this.pos[i3 + 1] = wy;
      this.pos[i3 + 2] = wz;
      this.prevPos[i3] = wx;
      this.prevPos[i3 + 1] = wy;
      this.prevPos[i3 + 2] = wz;
      this.phaseState[i] = config.temperatureC <= 0 ? 1 : 0;
    }
  }

  public applyImpulse(worldX: number, worldZ: number, strength: number, radius: number): void {
    const r2Max = radius * radius;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const dx = this.pos[i3] - worldX;
      const dz = this.pos[i3 + 2] - worldZ;
      const d2 = dx * dx + dz * dz;
      if (d2 < r2Max) {
        const dist = Math.sqrt(d2);
        const w = 1 - dist / radius;
        this.vel[i3 + 1] += strength * 3.0 * w;
        if (dist > 0.02) {
          this.vel[i3] += (dx / dist) * strength * 2.2 * w;
          this.vel[i3 + 2] += (dz / dist) * strength * 2.2 * w;
        }
      }
    }
  }

  public triggerFloodSurge(): void {
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      if (this.pos[i3] < 0) {
        this.vel[i3] += 3.5;
        this.vel[i3 + 1] += 0.8;
      }
    }
  }

  // Builds a Zero-Collision Direct 3D Cell Grid and compacts unique (i, j) pairs
  // using a 14-cell half-stencil (self + 13 forward neighbor cells).
  // Cuts cell lookups & pair evaluations in HALF while enforcing exact Newton's 3rd Law symmetry.
  private buildNeighborArena(): void {
    const n = this.count;
    const h = this.smoothingH;
    if (
      this.wasmSlab.buildNeighborArena(
        n,
        h,
        HALF_WORLD,
        NBR_CELL_X,
        NBR_CELL_Y,
        NBR_CELL_Z,
        this.pairA.length,
        this.dirtyCellCount,
      )
    ) {
      this.dirtyCellCount = this.wasmSlab.outI32[0];
      this.pairCount = this.wasmSlab.outI32[1];
      return;
    }

    const h2 = h * h;
    const invH = 1 / h;
    const pos = this.pos;
    const cellHead = this.cellHead;
    const cellNext = this.cellNext;
    const dirtyCells = this.dirtyCells;
    const pCellX = this.pCellX;
    const pCellY = this.pCellY;
    const pCellZ = this.pCellZ;
    const pairA = this.pairA;
    const pairB = this.pairB;

    // Clear ONLY previously occupied cells (~120 ints instead of 4,800)
    const prevDirty = this.dirtyCellCount;
    for (let d = 0; d < prevDirty; d++) {
      cellHead[dirtyCells[d]] = -1;
    }
    let dirtyCount = 0;

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      let cx = Math.floor((pos[i3] + HALF_WORLD) * invH) + 1;
      let cy = Math.floor(pos[i3 + 1] * invH) + 1;
      let cz = Math.floor((pos[i3 + 2] + HALF_WORLD) * invH) + 1;
      if (cx < 0) cx = 0;
      else if (cx >= NBR_CELL_X) cx = NBR_CELL_X - 1;
      if (cy < 0) cy = 0;
      else if (cy >= NBR_CELL_Y) cy = NBR_CELL_Y - 1;
      if (cz < 0) cz = 0;
      else if (cz >= NBR_CELL_Z) cz = NBR_CELL_Z - 1;

      pCellX[i] = cx;
      pCellY[i] = cy;
      pCellZ[i] = cz;

      const cIdx = (cy * NBR_CELL_Z + cz) * NBR_CELL_X + cx;
      const head = cellHead[cIdx];
      if (head === -1) {
        dirtyCells[dirtyCount++] = cIdx;
      }
      cellNext[i] = head;
      cellHead[cIdx] = i;
    }
    this.dirtyCellCount = dirtyCount;

    let cursor = 0;
    const maxCap = pairA.length;
    const SLICE_NBR = NBR_CELL_Z * NBR_CELL_X;

    // Iterate ONLY occupied cells (dirtyCells) using 14-cell half-stencil -> ZERO duplicate pairs!
    for (let d = 0; d < dirtyCount; d++) {
      const cIdx = dirtyCells[d];
      const headI = cellHead[cIdx];
      const cx = pCellX[headI];
      const cy = pCellY[headI];
      const cz = pCellZ[headI];

      // 1. Self-cell pairs (walk j = cellNext[i])
      for (let i = headI; i !== -1; i = cellNext[i]) {
        const i3 = i * 3;
        const px = pos[i3];
        const py = pos[i3 + 1];
        const pz = pos[i3 + 2];
        for (let j = cellNext[i]; j !== -1; j = cellNext[j]) {
          const j3 = j * 3;
          const rx = px - pos[j3];
          const ry = py - pos[j3 + 1];
          const rz = pz - pos[j3 + 2];
          const r2 = rx * rx + ry * ry + rz * rz;
          if (r2 > 1e-8 && r2 < h2 && cursor < maxCap) {
            pairA[cursor] = i;
            pairB[cursor] = j;
            cursor++;
          }
        }
      }

      // 2. 13 strictly-forward neighbor cells (zero-allocation inline loops):
      //    (+1, 0, 0), (-1..+1, 0, +1), (-1..+1, +1, -1..+1)
      const xMin = cx > 0 ? -1 : 0;
      const xMax = cx + 1 < NBR_CELL_X ? 1 : 0;
      const zMin = cz > 0 ? -1 : 0;
      const zMax = cz + 1 < NBR_CELL_Z ? 1 : 0;

      // Collect non-empty forward neighbor heads into stack locals / flat scan
      // (a) (dx = +1, dy = 0, dz = 0)
      if (xMax === 1) {
        const headJ = cellHead[cIdx + 1];
        if (headJ !== -1) {
          for (let i = headI; i !== -1; i = cellNext[i]) {
            const i3 = i * 3;
            const px = pos[i3];
            const py = pos[i3 + 1];
            const pz = pos[i3 + 2];
            for (let j = headJ; j !== -1; j = cellNext[j]) {
              const j3 = j * 3;
              const rx = px - pos[j3];
              const ry = py - pos[j3 + 1];
              const rz = pz - pos[j3 + 2];
              const r2 = rx * rx + ry * ry + rz * rz;
              if (r2 > 1e-8 && r2 < h2 && cursor < maxCap) {
                pairA[cursor] = i;
                pairB[cursor] = j;
                cursor++;
              }
            }
          }
        }
      }

      // (b) (dx = -1..+1, dy = 0, dz = +1)
      if (zMax === 1) {
        const baseZ = cIdx + NBR_CELL_X;
        for (let dx = xMin; dx <= xMax; dx++) {
          const headJ = cellHead[baseZ + dx];
          if (headJ === -1) continue;
          for (let i = headI; i !== -1; i = cellNext[i]) {
            const i3 = i * 3;
            const px = pos[i3];
            const py = pos[i3 + 1];
            const pz = pos[i3 + 2];
            for (let j = headJ; j !== -1; j = cellNext[j]) {
              const j3 = j * 3;
              const rx = px - pos[j3];
              const ry = py - pos[j3 + 1];
              const rz = pz - pos[j3 + 2];
              const r2 = rx * rx + ry * ry + rz * rz;
              if (r2 > 1e-8 && r2 < h2 && cursor < maxCap) {
                pairA[cursor] = i;
                pairB[cursor] = j;
                cursor++;
              }
            }
          }
        }
      }

      // (c) (dx = -1..+1, dy = +1, dz = -1..+1)
      if (cy + 1 < NBR_CELL_Y) {
        const baseY = cIdx + SLICE_NBR;
        for (let dz = zMin; dz <= zMax; dz++) {
          const baseYZ = baseY + dz * NBR_CELL_X;
          for (let dx = xMin; dx <= xMax; dx++) {
            const headJ = cellHead[baseYZ + dx];
            if (headJ === -1) continue;
            for (let i = headI; i !== -1; i = cellNext[i]) {
              const i3 = i * 3;
              const px = pos[i3];
              const py = pos[i3 + 1];
              const pz = pos[i3 + 2];
              for (let j = headJ; j !== -1; j = cellNext[j]) {
                const j3 = j * 3;
                const rx = px - pos[j3];
                const ry = py - pos[j3 + 1];
                const rz = pz - pos[j3 + 2];
                const r2 = rx * rx + ry * ry + rz * rz;
                if (r2 > 1e-8 && r2 < h2 && cursor < maxCap) {
                  pairA[cursor] = i;
                  pairB[cursor] = j;
                  cursor++;
                }
              }
            }
          }
        }
      }
    }

    this.pairCount = cursor;
  }

  public checkAllStateFields(stepNum: number): NonFiniteDiagnostic | null {
    const scan = (name: string, arr: Float32Array): NonFiniteDiagnostic | null => {
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (!Number.isFinite(v)) {
          return { step: stepNum, field: name, index: i, value: v };
        }
      }
      return null;
    };
    const checks: Array<[string, Float32Array]> = [
      ['pos', this.pos],
      ['vel', this.vel],
      ['acc', this.acc],
      ['density', this.density],
      ['pressure', this.pressure],
      ['lambda', this.lambda],
      ['deltaPos', this.deltaPos],
      ['affineC', this.affineC],
      ['volRatioJ', this.volRatioJ],
      ['deformationF', this.deformationF],
      ['gridMass', this.gridMass],
      ['gridVx', this.gridVx],
      ['gridVy', this.gridVy],
      ['gridVz', this.gridVz],
      ['gridOldVx', this.gridOldVx],
      ['gridOldVy', this.gridOldVy],
      ['gridOldVz', this.gridOldVz],
      ['gridDiv', this.gridDiv],
      ['gridP', this.gridP],
    ];
    for (let c = 0; c < checks.length; c++) {
      const hit = scan(checks[c][0], checks[c][1]);
      if (hit) {
        if (!this.firstNonFinite) this.firstNonFinite = hit;
        return hit;
      }
    }
    return null;
  }

  public step(
    mode: SolverMode,
    dtRequested: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
    tiltX = 0,
    tiltZ = 0,
    stepIndex = 0,
    budgetMs = 0,
    terrainField?: { data: Float32Array; n: number; version?: number },
  ): ParticleStepResult {
    const t0 = performance.now();
    if (dtRequested <= 1e-9) {
      return {
        integratedDt: 0,
        substepsUsed: 0,
        maxCfl: 0,
        firstNonFinite: this.firstNonFinite,
      };
    }

    this.restDensity = config.waterDensity;
    this.syncTerrainAndObstaclesToWasm(terrainField, obstacles);
    const charDx = Math.min(this.smoothingH, CELL_SIZE);

    // Compute current max particle speed (plus elastic wave speed for frozen MPM)
    let maxV2 = 0;
    const vel = this.vel;
    if (this.wasmSlab.scanMaxV2(this.count, false)) {
      maxV2 = this.wasmSlab.outF32[3];
    } else {
      for (let i = 0; i < this.count; i++) {
        const i3 = i * 3;
        const vx = vel[i3];
        const vy = vel[i3 + 1];
        const vz = vel[i3 + 2];
        if (Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz)) {
          const v2 = vx * vx + vy * vy + vz * vz;
          if (v2 > maxV2) maxV2 = v2;
        }
      }
    }
    const maxV = Math.sqrt(maxV2);
    const waveSignal =
      mode === 'mpm' && config.temperatureC <= 0
        ? Math.sqrt((900 + Math.abs(config.temperatureC) * 25) / Math.max(100, config.waterDensity))
        : 0;
    const rawCfl = ((maxV + waveSignal) * dtRequested) / charDx;
    const targetCfl = 0.45;
    const substeps = config.adaptiveCfl
      ? Math.max(1, Math.min(16, Math.ceil(rawCfl / targetCfl)))
      : 1;
    const subDt = dtRequested / substeps;

    const phaseState = this.phaseState;
    const pos = this.pos;
    if (config.temperatureC <= 0) {
      phaseState.fill(1);
    } else if (config.temperatureC >= 98) {
      for (let i = 0; i < this.count; i++) {
        phaseState[i] = pos[i * 3 + 1] > 0.7 ? 2 : 0;
      }
    } else {
      phaseState.fill(0);
    }

    let executed = 0;
    let peakCfl = 0;
    for (let s = 0; s < substeps; s++) {
      if (budgetMs > 0 && s > 0 && performance.now() - t0 >= budgetMs) break;

      // Apply physical lateral gravity from basin tilt per substep with exact subDt
      if (Math.abs(tiltX) > 1e-4 || Math.abs(tiltZ) > 1e-4) {
        const ax = config.gravity * Math.sin(tiltX) * subDt;
        const az = config.gravity * Math.sin(tiltZ) * subDt;
        for (let i = 0; i < this.count; i++) {
          const i3 = i * 3;
          vel[i3] += ax;
          vel[i3 + 2] += az;
        }
      }

      if (mode === 'sph') {
        this.stepSPH(subDt, config, sampleTerrain, obstacles);
      } else if (mode === 'pbf') {
        this.stepPBF(subDt, config, sampleTerrain, obstacles);
      } else if (mode === 'flip') {
        this.stepGridHybrid(subDt, config, sampleTerrain, obstacles, 'flip');
      } else if (mode === 'apic') {
        this.stepGridHybrid(subDt, config, sampleTerrain, obstacles, 'apic');
      } else if (mode === 'mpm') {
        this.stepMPM(subDt, config, sampleTerrain, obstacles);
      }
      executed++;

      // Measure actual post-substep CFL with zero-allocation inline NaN/Inf sentinel
      let stepMaxV2 = 0;
      let nonFiniteHit = false;
      if (this.wasmSlab.scanMaxV2(this.count, true)) {
        stepMaxV2 = this.wasmSlab.outF32[3];
        nonFiniteHit = this.wasmSlab.outI32[4] !== 0;
      } else {
        const nCount = this.count;
        const pressureArr = this.pressure;
        for (let i = 0; i < nCount; i++) {
          const i3 = i * 3;
          const vx = vel[i3];
          const vy = vel[i3 + 1];
          const vz = vel[i3 + 2];
          const px = pos[i3];
          const py = pos[i3 + 1];
          const pz = pos[i3 + 2];
          const pr = pressureArr[i];
          const v2 = vx * vx + vy * vy + vz * vz;
          const p2 = px * px + py * py + pz * pz;
          if (v2 === v2 && p2 === p2 && pr === pr && v2 < 1e9 && p2 < 1e9 && pr < 1e12) {
            if (v2 > stepMaxV2) stepMaxV2 = v2;
          } else {
            nonFiniteHit = true;
          }
        }
      }
      const stepCfl = (Math.sqrt(stepMaxV2) * subDt) / charDx;
      if (stepCfl > peakCfl) peakCfl = stepCfl;

      if (nonFiniteHit) {
        const diag = this.checkAllStateFields(stepIndex);
        if (diag) break;
      }
    }

    this.lastSubstepsUsed = executed;
    this.lastMaxCfl = peakCfl;
    return {
      integratedDt: executed * subDt,
      substepsUsed: executed,
      maxCfl: peakCfl,
      firstNonFinite: this.firstNonFinite,
    };
  }

  // Corrected WCSPH (Monaghan 1992/1994 + Becker & Teschner 2007) over Flat CSR Neighbor Arena:
  // - Tait EOS: p = B * ((rho/rho0)^7 - 1)
  // - Momentum-conserving symmetric pressure force: -m_j (p_i/rho_i^2 + p_j/rho_j^2) grad W_spiky
  // - Dimensionally consistent symmetric viscosity: mu * m_j/(rho_i*rho_j) * (v_j - v_i) lap W_visc
  private stepSPH(
    dt: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
  ): void {
    const n = this.count;
    const h = this.smoothingH;
    const h2 = h * h;
    const poly6Coeff = 315 / (64 * Math.PI * Math.pow(h, 9));
    const spikyGradCoeff = -45 / (Math.PI * Math.pow(h, 6));
    const viscLapCoeff = 45 / (Math.PI * Math.pow(h, 6));
    const rho0 = config.waterDensity;
    const mass = this.particleMass;

    // Tait EOS parameters: speed of sound c_s = 12 m/s (10x typical max flow for <1% density error)
    const cs = 12.0;
    const taitGamma = 7;
    const taitB = (rho0 * cs * cs) / taitGamma;
    const muDyn = config.viscosity * rho0 * (config.temperatureC <= 0 ? 5.0 : 0.8);
    const gammaSurf = config.surfaceTension;
    const selfRho = mass * poly6Coeff * h2 * h2 * h2;

    this.buildNeighborArena();

    const pos = this.pos;
    const vel = this.vel;
    const acc = this.acc;
    const density = this.density;
    const pressure = this.pressure;
    const sphInvRho = this.sphInvRho;
    const sphPOverRho2 = this.sphPOverRho2;
    const pairA = this.pairA;
    const pairB = this.pairB;
    const pCount = this.pairCount;
    const massPoly6 = mass * poly6Coeff;
    const invRho0 = 1 / rho0;
    const minRho = rho0 * 0.75;

    const windRad = (config.windAngle * Math.PI) / 180;
    const windAx = Math.cos(windRad) * config.windSpeed * 0.08;
    const windAz = Math.sin(windRad) * config.windSpeed * 0.08;
    const baseAy =
      -config.gravity + (config.temperatureC >= 98 ? (config.temperatureC - 95) * 0.45 : 0);
    const negMassSpiky = -mass * spikyGradCoeff;
    const muMassVisc = muDyn * mass * viscLapCoeff;
    const cohActive = gammaSurf > 0.001;
    const cohFactor = (-gammaSurf * 1.6) / h;

    if (
      !this.wasmSlab.stepSphPairs(
        n,
        pCount,
        h,
        h2,
        selfRho,
        massPoly6,
        invRho0,
        minRho,
        taitB,
        windAx,
        baseAy,
        windAz,
        negMassSpiky,
        muMassVisc,
        cohActive,
        cohFactor,
      )
    ) {
      // 1. Symmetric Pair Density accumulation (JS fallback)
      density.fill(selfRho, 0, n);
      for (let k = 0; k < pCount; k++) {
        const i = pairA[k];
        const j = pairB[k];
        const i3 = i * 3;
        const j3 = j * 3;
        const rx = pos[i3] - pos[j3];
        const ry = pos[i3 + 1] - pos[j3 + 1];
        const rz = pos[i3 + 2] - pos[j3 + 2];
        const r2 = rx * rx + ry * ry + rz * rz;
        if (r2 < h2) {
          const diff = h2 - r2;
          const w = massPoly6 * diff * diff * diff;
          density[i] += w;
          density[j] += w;
        }
      }

      for (let i = 0; i < n; i++) {
        const rho = density[i];
        const rhoClamped = rho > minRho ? rho : minRho;
        density[i] = rhoClamped;
        const invRho = 1 / rhoClamped;
        sphInvRho[i] = invRho;
        let ratio = rhoClamped * invRho0;
        if (ratio > 1.18) ratio = 1.18;
        const r2p = ratio * ratio;
        const r4p = r2p * r2p;
        const pVal = taitB * (r4p * r2p * ratio - 1);
        const pClamped = pVal > 0 ? pVal : 0;
        pressure[i] = pClamped;
        sphPOverRho2[i] = pClamped * invRho * invRho;
      }

      // 2. Symmetric Pair Pressure, Viscosity & Cohesion Forces (JS fallback)
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        acc[i3] = windAx;
        acc[i3 + 1] = baseAy;
        acc[i3 + 2] = windAz;
      }

      for (let k = 0; k < pCount; k++) {
        const i = pairA[k];
        const j = pairB[k];
        const i3 = i * 3;
        const j3 = j * 3;
        const rx = pos[i3] - pos[j3];
        const ry = pos[i3 + 1] - pos[j3 + 1];
        const rz = pos[i3 + 2] - pos[j3 + 2];
        const r2 = rx * rx + ry * ry + rz * rz;
        if (r2 > 1e-8 && r2 < h2) {
          const r = Math.sqrt(r2);
          const hMinusR = h - r;
          const invR = 1 / r;

          const pTerm = sphPOverRho2[i] + sphPOverRho2[j];
          let radial = negMassSpiky * pTerm * hMinusR * hMinusR * invR;
          if (cohActive) {
            radial += cohFactor * hMinusR * invR;
          }

          const aVisc = muMassVisc * sphInvRho[i] * sphInvRho[j] * hMinusR;
          const fx = radial * rx + aVisc * (vel[j3] - vel[i3]);
          const fy = radial * ry + aVisc * (vel[j3 + 1] - vel[i3 + 1]);
          const fz = radial * rz + aVisc * (vel[j3 + 2] - vel[i3 + 2]);

          acc[i3] += fx;
          acc[i3 + 1] += fy;
          acc[i3 + 2] += fz;
          acc[j3] -= fx;
          acc[j3 + 1] -= fy;
          acc[j3 + 2] -= fz;
        }
      }
    }

    const iceDamp = config.temperatureC <= 0 ? 0.88 : 0.998;
    if (!this.wasmSlab.sphIntegrate(n, dt, iceDamp)) {
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        let ax = acc[i3];
        let ay = acc[i3 + 1];
        let az = acc[i3 + 2];
        if (ax > 50) ax = 50; else if (ax < -50) ax = -50;
        if (ay > 50) ay = 50; else if (ay < -50) ay = -50;
        if (az > 50) az = 50; else if (az < -50) az = -50;
        acc[i3] = ax;
        acc[i3 + 1] = ay;
        acc[i3 + 2] = az;

        const vx = (vel[i3] + ax * dt) * iceDamp;
        const vy = (vel[i3 + 1] + ay * dt) * iceDamp;
        const vz = (vel[i3 + 2] + az * dt) * iceDamp;
        vel[i3] = vx;
        vel[i3 + 1] = vy;
        vel[i3 + 2] = vz;
        pos[i3] += vx * dt;
        pos[i3 + 1] += vy * dt;
        pos[i3 + 2] += vz * dt;
      }
    }

    this.enforceBoundaries(sampleTerrain, obstacles, config);
  }

  // Compact, TurboFan-friendly single PBF constraint iteration (zero register spill)
  private pbfSolveIteration(
    n: number,
    pCount: number,
    h: number,
    h2: number,
    selfRho: number,
    massPoly6: number,
    gradScale: number,
    poly6OverWDq: number,
    kCorr: number,
    rho0: number,
    invRho0: number,
    minRho: number,
    epsRelax: number,
    halfBound: number,
  ): number {
    const wasmAct = this.wasmSlab.pbfSolveIteration(
      n,
      pCount,
      h,
      h2,
      selfRho,
      massPoly6,
      gradScale,
      poly6OverWDq,
      kCorr,
      rho0,
      invRho0,
      minRho,
      epsRelax,
      halfBound,
    );
    if (wasmAct >= 0) return wasmAct;

    const pos = this.pos;
    const density = this.density;
    const pressure = this.pressure;
    const lambda = this.lambda;
    const deltaPos = this.deltaPos;
    const gradX = this.pbfGradX;
    const gradY = this.pbfGradY;
    const gradZ = this.pbfGradZ;
    const sumGradSq = this.pbfSumGradSq;
    const pairA = this.pairA;
    const pairB = this.pairB;
    const actA = this.pbfActA;
    const actB = this.pbfActB;
    const pairGx = this.pbfPairGx;
    const pairGy = this.pbfPairGy;
    const pairGz = this.pbfPairGz;
    const pairSCorr = this.pbfPairSCorr;
    const pairW = this.pbfPairW;

    density.fill(selfRho, 0, n);
    gradX.fill(0, 0, n);
    gradY.fill(0, 0, n);
    gradZ.fill(0, 0, n);
    sumGradSq.fill(0, 0, n);

    let actCount = 0;
    for (let k = 0; k < pCount; k++) {
      const i = pairA[k];
      const j = pairB[k];
      const i3 = i * 3;
      const j3 = j * 3;
      const rx = pos[i3] - pos[j3];
      const ry = pos[i3 + 1] - pos[j3 + 1];
      const rz = pos[i3 + 2] - pos[j3 + 2];
      const r2 = rx * rx + ry * ry + rz * rz;
      if (r2 > 1e-8 && r2 < h2) {
        const diff = h2 - r2;
        if (diff < 1e-4) continue;
        const d3 = diff * diff * diff;
        const w = massPoly6 * d3;
        density[i] += w;
        density[j] += w;

        const r = Math.sqrt(r2);
        const hMinusR = h - r;
        const gNorm = gradScale * hMinusR * hMinusR;
        const gMag = gNorm / r;
        const gx = gMag * rx;
        const gy = gMag * ry;
        const gz = gMag * rz;
        gradX[i] += gx;
        gradY[i] += gy;
        gradZ[i] += gz;
        gradX[j] -= gx;
        gradY[j] -= gy;
        gradZ[j] -= gz;
        const g2 = gNorm * gNorm;
        sumGradSq[i] += g2;
        sumGradSq[j] += g2;

        const ratio = poly6OverWDq * d3;
        const sCorr = ratio > 0.02 ? -kCorr * (ratio * ratio) * (ratio * ratio) : 0;
        actA[actCount] = i;
        actB[actCount] = j;
        pairGx[actCount] = gx;
        pairGy[actCount] = gy;
        pairGz[actCount] = gz;
        pairSCorr[actCount] = sCorr;
        pairW[actCount] = d3;
        actCount++;
      }
    }

    for (let i = 0; i < n; i++) {
      const rho = density[i];
      density[i] = rho > minRho ? rho : minRho;
      const C = rho * invRho0 - 1;
      if (C > 0) {
        const gx = gradX[i];
        const gy = gradY[i];
        const gz = gradZ[i];
        lambda[i] = -C / (sumGradSq[i] + gx * gx + gy * gy + gz * gz + epsRelax);
      } else {
        lambda[i] = 0;
      }
      const pVal = (rho - rho0) * 14;
      pressure[i] = pVal > 0 ? pVal : 0;
    }

    deltaPos.fill(0, 0, n * 3);
    for (let m = 0; m < actCount; m++) {
      const i = actA[m];
      const j = actB[m];
      const f = lambda[i] + lambda[j] + pairSCorr[m];
      const dx = f * pairGx[m];
      const dy = f * pairGy[m];
      const dz = f * pairGz[m];
      const i3 = i * 3;
      const j3 = j * 3;
      deltaPos[i3] += dx;
      deltaPos[i3 + 1] += dy;
      deltaPos[i3 + 2] += dz;
      deltaPos[j3] -= dx;
      deltaPos[j3 + 1] -= dy;
      deltaPos[j3 + 2] -= dz;
    }

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      let dpx = deltaPos[i3];
      let dpy = deltaPos[i3 + 1];
      let dpz = deltaPos[i3 + 2];
      if (dpx > 0.1) dpx = 0.1; else if (dpx < -0.1) dpx = -0.1;
      if (dpy > 0.1) dpy = 0.1; else if (dpy < -0.1) dpy = -0.1;
      if (dpz > 0.1) dpz = 0.1; else if (dpz < -0.1) dpz = -0.1;
      deltaPos[i3] = dpx;
      deltaPos[i3 + 1] = dpy;
      deltaPos[i3 + 2] = dpz;

      let nx = pos[i3] + dpx;
      let ny = pos[i3 + 1] + dpy;
      let nz = pos[i3 + 2] + dpz;
      if (nx < -halfBound) nx = -halfBound;
      else if (nx > halfBound) nx = halfBound;
      if (nz < -halfBound) nz = -halfBound;
      else if (nz > halfBound) nz = halfBound;
      if (ny < 0.04) ny = 0.04;
      else if (ny > 5.8) ny = 5.8;
      pos[i3] = nx;
      pos[i3 + 1] = ny;
      pos[i3 + 2] = nz;
    }

    return actCount;
  }

  // Zero-pos-load XSPH viscosity reusing cached pairW (d3) from final PBF iteration
  private pbfApplyXsph(n: number, actCount: number, cMassPoly6: number): void {
    if (this.wasmSlab.pbfApplyXsph(n, actCount, cMassPoly6)) return;
    const vel = this.vel;
    const velTmp = this.velTmp;
    const density = this.density;
    const sphInvRho = this.sphInvRho;
    const actA = this.pbfActA;
    const actB = this.pbfActB;
    const pairW = this.pbfPairW;

    for (let i = 0; i < n; i++) {
      sphInvRho[i] = cMassPoly6 / density[i];
    }
    velTmp.set(vel);
    for (let m = 0; m < actCount; m++) {
      const i = actA[m];
      const j = actB[m];
      const d3 = pairW[m];
      const i3 = i * 3;
      const j3 = j * 3;
      const dvx = vel[j3] - vel[i3];
      const dvy = vel[j3 + 1] - vel[i3 + 1];
      const dvz = vel[j3 + 2] - vel[i3 + 2];
      const wi = sphInvRho[j] * d3;
      const wj = sphInvRho[i] * d3;
      velTmp[i3] += wi * dvx;
      velTmp[i3 + 1] += wi * dvy;
      velTmp[i3 + 2] += wi * dvz;
      velTmp[j3] -= wj * dvx;
      velTmp[j3 + 1] -= wj * dvy;
      velTmp[j3 + 2] -= wj * dvz;
    }
    vel.set(velTmp);
  }

  // Corrected PBF (Macklin & Müller 2013) over Symmetric Unique-Pair Arena:
  // - Lean monomorphic helper methods keep all hot loops register-resident in V8 TurboFan
  private stepPBF(
    dt: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
  ): void {
    const n = this.count;
    const h = this.smoothingH;
    const h2 = h * h;
    const poly6Coeff = 315 / (64 * Math.PI * Math.pow(h, 9));
    const spikyGradCoeff = -45 / (Math.PI * Math.pow(h, 6));
    const rho0 = config.waterDensity;
    const mass = this.particleMass;
    const massOverRho0 = mass / rho0;
    const epsRelax = 50.0;
    const selfRho = mass * poly6Coeff * h2 * h2 * h2;

    const dq = 0.2 * h;
    const wDqDiff = h2 - dq * dq;
    const invWDq = 1 / Math.max(1e-12, poly6Coeff * wDqDiff * wDqDiff * wDqDiff);
    const kCorr = 0.0008 + config.surfaceTension * 0.008;

    const pos = this.pos;
    const prevPos = this.prevPos;
    const vel = this.vel;
    const ayExt =
      -config.gravity + (config.temperatureC >= 98 ? (config.temperatureC - 95) * 0.4 : 0);

    if (!this.wasmSlab.pbfPredict(n, dt, ayExt)) {
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        prevPos[i3] = pos[i3];
        prevPos[i3 + 1] = pos[i3 + 1];
        prevPos[i3 + 2] = pos[i3 + 2];
        vel[i3 + 1] += ayExt * dt;
        pos[i3] += vel[i3] * dt;
        pos[i3 + 1] += vel[i3 + 1] * dt;
        pos[i3 + 2] += vel[i3 + 2] * dt;
      }
    }

    const massPoly6 = mass * poly6Coeff;
    const gradScale = massOverRho0 * spikyGradCoeff;
    const poly6OverWDq = poly6Coeff * invWDq;
    const invRho0 = 1 / rho0;
    const minRho = rho0 * 0.5;
    const halfBound = HALF_WORLD - 0.16;

    this.buildNeighborArena();
    const pCount = this.pairCount;

    let actCount = 0;
    for (let iter = 0; iter < 2; iter++) {
      actCount = this.pbfSolveIteration(
        n,
        pCount,
        h,
        h2,
        selfRho,
        massPoly6,
        gradScale,
        poly6OverWDq,
        kCorr,
        rho0,
        invRho0,
        minRho,
        epsRelax,
        halfBound,
      );
    }

    this.enforceBoundaries(sampleTerrain, obstacles, config);

    const invDt = 1 / dt;
    if (!this.wasmSlab.pbfUpdateVel(n, invDt)) {
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        vel[i3] = (pos[i3] - prevPos[i3]) * invDt;
        vel[i3 + 1] = (pos[i3 + 1] - prevPos[i3 + 1]) * invDt;
        vel[i3 + 2] = (pos[i3 + 2] - prevPos[i3 + 2]) * invDt;
      }
    }

    const cXsph = Math.min(0.25, config.viscosity * (config.temperatureC <= 0 ? 4.0 : 1.2));
    if (cXsph > 0.001 && actCount > 0) {
      this.pbfApplyXsph(n, actCount, cXsph * massPoly6);
    }
  }

  private solidCacheCounter = 0;

  private gridIndex(gx: number, gy: number, gz: number): number {
    return (gy * GRID_Z + gz) * GRID_X + gx;
  }

  private markSolidGridCells(
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
  ): void {
    if (this.solidCacheCounter++ % 24 !== 0) return;
    if (
      this.cachedTerrainN > 1 &&
      this.wasmSlab.markSolidGridCells(this.cachedTerrainN, this.cachedObsCount)
    ) {
      return;
    }
    const gridSolid = this.gridSolid;
    const SLICE = GRID_X * GRID_Z;
    const xHi = GRID_X - 1 - GRID_PAD;
    const zHi = GRID_Z - 1 - GRID_PAD;
    const obsLen = obstacles.length;

    gridSolid.fill(0);

    // Column-first sweep: sample terrain & obstacle crest ONCE per (x, z) column (~14× fewer lookups)
    for (let z = 0; z < GRID_Z; z++) {
      const wz = (z - GRID_PAD) * CELL_SIZE - HALF_WORLD;
      const zOut = z < GRID_PAD || z > zHi;
      const zOff = z * GRID_X;
      for (let x = 0; x < GRID_X; x++) {
        const colIdx = zOff + x;
        if (zOut || x < GRID_PAD || x > xHi) {
          for (let y = 0; y < GRID_Y; y++) {
            gridSolid[y * SLICE + colIdx] = 1;
          }
          continue;
        }
        const wx = (x - GRID_PAD) * CELL_SIZE - HALF_WORLD;
        let solidTop = sampleTerrain(wx, wz);
        for (let b = 0; b < obsLen; b++) {
          const box = obstacles[b];
          if (box.blocksFlow === false) continue;
          if (
            Math.abs(wx - box.x) < box.width * 0.5 &&
            Math.abs(wz - box.z) < box.depth * 0.5
          ) {
            const crestY = (box.yBase !== undefined ? box.yBase : -0.1) + box.height;
            if (crestY > solidTop) solidTop = crestY;
          }
        }
        for (let y = 0; y < GRID_Y; y++) {
          if (y < GRID_PAD || (y - GRID_PAD) * CELL_SIZE < solidTop) {
            gridSolid[y * SLICE + colIdx] = 1;
          }
        }
      }
    }
  }

  private applyFreeSlipWallBC(): void {
    const SLICE = GRID_X * GRID_Z;
    const xLo = GRID_PAD;
    const xHi = GRID_X - 1 - GRID_PAD;
    const zLo = GRID_PAD;
    const zHi = GRID_Z - 1 - GRID_PAD;
    const yLo = GRID_PAD;
    const yHi = GRID_Y - 1 - GRID_PAD;

    for (let y = 0; y < GRID_Y; y++) {
      const yOff = y * SLICE;
      for (let z = 0; z < GRID_Z; z++) {
        const yzOff = yOff + z * GRID_X;
        for (let x = 0; x < GRID_X; x++) {
          const gi = yzOff + x;
          if (this.gridSolid[gi]) {
            this.gridVx[gi] = 0;
            this.gridVy[gi] = 0;
            this.gridVz[gi] = 0;
            continue;
          }
          if (x <= xLo && this.gridVx[gi] < 0) this.gridVx[gi] = 0;
          if (x >= xHi && this.gridVx[gi] > 0) this.gridVx[gi] = 0;
          if (z <= zLo && this.gridVz[gi] < 0) this.gridVz[gi] = 0;
          if (z >= zHi && this.gridVz[gi] > 0) this.gridVz[gi] = 0;
          if (y <= yLo && this.gridVy[gi] < 0) this.gridVy[gi] = 0;
          if (y >= yHi && this.gridVy[gi] > 0) this.gridVy[gi] = 0;
        }
      }
    }
  }

  // Computes exact total angular momentum L_y = L_orbital + L_affine (APIC D_p = dx^2 / 4)
  public computeTotalAngularMomentumY(): {
    orbital: number;
    affine: number;
    total: number;
  } {
    const m = this.particleMass;
    const Dp = 0.25 * CELL_SIZE * CELL_SIZE;
    let orbital = 0;
    let affine = 0;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const i9 = i * 9;
      // L_y = (r x p)_y = z * p_x - x * p_z  (using right-handed Y-up: sign consistent across steps)
      orbital += m * (this.pos[i3] * this.vel[i3 + 2] - this.pos[i3 + 2] * this.vel[i3]);
      // For v(x_i) = v_p + C_p (x_i - x_p), sum_i m_i (dx_i * (C_p dx_i)_z - dz_i * (C_p dx_i)_x)
      // = m_p * D_p * (C_{z,x} - C_{x,z}) = m_p * D_p * (C[6] - C[2])
      affine += m * Dp * (this.affineC[i9 + 6] - this.affineC[i9 + 2]);
    }
    return { orbital, affine, total: orbital + affine };
  }

  // Pure P2G -> Normalize -> G2P transfer test with ZERO external forces, ZERO walls, ZERO pressure
  // Used to independently verify exact linear and affine angular momentum conservation.
  public runPureTransferStep(variant: 'apic' | 'flip'): {
    linearMomRelErr: number;
    angularMomRelErr: number;
    hasNonFinite: boolean;
  } {
    const n = this.count;
    const SLICE = GRID_X * GRID_Z;
    const invD = 4 / (CELL_SIZE * CELL_SIZE);

    let px0 = 0;
    let py0 = 0;
    let pz0 = 0;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      px0 += this.particleMass * this.vel[i3];
      py0 += this.particleMass * this.vel[i3 + 1];
      pz0 += this.particleMass * this.vel[i3 + 2];
    }
    const L0 = this.computeTotalAngularMomentumY().total;

    this.gridMass.fill(0);
    this.gridVx.fill(0);
    this.gridVy.fill(0);
    this.gridVz.fill(0);
    this.gridOldVx.fill(0);
    this.gridOldVy.fill(0);
    this.gridOldVz.fill(0);

    // P2G
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i9 = i * 9;
      const gxF = clampGridCoord((this.pos[i3] + HALF_WORLD) / CELL_SIZE + GRID_PAD, GRID_X);
      const gyF = clampGridCoord(this.pos[i3 + 1] / CELL_SIZE + GRID_PAD, GRID_Y);
      const gzF = clampGridCoord((this.pos[i3 + 2] + HALF_WORLD) / CELL_SIZE + GRID_PAD, GRID_Z);

      const bx = Math.floor(gxF - 0.5);
      const by = Math.floor(gyF - 0.5);
      const bz = Math.floor(gzF - 0.5);

      quadraticBSplineWeights(gxF - bx, this.wxBuf);
      quadraticBSplineWeights(gyF - by, this.wyBuf);
      quadraticBSplineWeights(gzF - bz, this.wzBuf);

      for (let dy = 0; dy < 3; dy++) {
        const wy = this.wyBuf[dy];
        const dpy = (by + dy - gyF) * CELL_SIZE;
        const yBase = (by + dy) * SLICE;
        for (let dz = 0; dz < 3; dz++) {
          const wz = this.wzBuf[dz];
          const dpz = (bz + dz - gzF) * CELL_SIZE;
          const yzBase = yBase + (bz + dz) * GRID_X + bx;
          for (let dx = 0; dx < 3; dx++) {
            const w = this.wxBuf[dx] * wy * wz;
            const dpx = (bx + dx - gxF) * CELL_SIZE;
            const gi = yzBase + dx;
            const m = this.particleMass * w;
            this.gridMass[gi] += m;

            let vpx = this.vel[i3];
            let vpy = this.vel[i3 + 1];
            let vpz = this.vel[i3 + 2];
            if (variant === 'apic') {
              vpx +=
                this.affineC[i9] * dpx +
                this.affineC[i9 + 1] * dpy +
                this.affineC[i9 + 2] * dpz;
              vpy +=
                this.affineC[i9 + 3] * dpx +
                this.affineC[i9 + 4] * dpy +
                this.affineC[i9 + 5] * dpz;
              vpz +=
                this.affineC[i9 + 6] * dpx +
                this.affineC[i9 + 7] * dpy +
                this.affineC[i9 + 8] * dpz;
            }
            this.gridVx[gi] += m * vpx;
            this.gridVy[gi] += m * vpy;
            this.gridVz[gi] += m * vpz;
          }
        }
      }
    }

    // Normalize
    for (let gi = 0; gi < GRID_CELLS; gi++) {
      const m = this.gridMass[gi];
      if (m > 1e-12) {
        const invM = 1 / m;
        this.gridVx[gi] *= invM;
        this.gridVy[gi] *= invM;
        this.gridVz[gi] *= invM;
        this.gridOldVx[gi] = this.gridVx[gi];
        this.gridOldVy[gi] = this.gridVy[gi];
        this.gridOldVz[gi] = this.gridVz[gi];
      } else {
        this.gridVx[gi] = 0;
        this.gridVy[gi] = 0;
        this.gridVz[gi] = 0;
        this.gridOldVx[gi] = 0;
        this.gridOldVy[gi] = 0;
        this.gridOldVz[gi] = 0;
      }
    }

    // G2P
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i9 = i * 9;
      const gxF = clampGridCoord((this.pos[i3] + HALF_WORLD) / CELL_SIZE + GRID_PAD, GRID_X);
      const gyF = clampGridCoord(this.pos[i3 + 1] / CELL_SIZE + GRID_PAD, GRID_Y);
      const gzF = clampGridCoord((this.pos[i3 + 2] + HALF_WORLD) / CELL_SIZE + GRID_PAD, GRID_Z);

      const bx = Math.floor(gxF - 0.5);
      const by = Math.floor(gyF - 0.5);
      const bz = Math.floor(gzF - 0.5);

      quadraticBSplineWeights(gxF - bx, this.wxBuf);
      quadraticBSplineWeights(gyF - by, this.wyBuf);
      quadraticBSplineWeights(gzF - bz, this.wzBuf);

      let picX = 0;
      let picY = 0;
      let picZ = 0;
      if (variant === 'apic') {
        for (let k = 0; k < 9; k++) this.affineC[i9 + k] = 0;
      }

      for (let dy = 0; dy < 3; dy++) {
        const wy = this.wyBuf[dy];
        const dpy = (by + dy - gyF) * CELL_SIZE;
        for (let dz = 0; dz < 3; dz++) {
          const wz = this.wzBuf[dz];
          const dpz = (bz + dz - gzF) * CELL_SIZE;
          for (let dx = 0; dx < 3; dx++) {
            const w = this.wxBuf[dx] * wy * wz;
            const dpx = (bx + dx - gxF) * CELL_SIZE;
            const gi = this.gridIndex(bx + dx, by + dy, bz + dz);
            const gvx = this.gridVx[gi];
            const gvy = this.gridVy[gi];
            const gvz = this.gridVz[gi];
            picX += w * gvx;
            picY += w * gvy;
            picZ += w * gvz;
            if (variant === 'apic') {
              const wi = w * invD;
              this.affineC[i9] += wi * gvx * dpx;
              this.affineC[i9 + 1] += wi * gvx * dpy;
              this.affineC[i9 + 2] += wi * gvx * dpz;
              this.affineC[i9 + 3] += wi * gvy * dpx;
              this.affineC[i9 + 4] += wi * gvy * dpy;
              this.affineC[i9 + 5] += wi * gvy * dpz;
              this.affineC[i9 + 6] += wi * gvz * dpx;
              this.affineC[i9 + 7] += wi * gvz * dpy;
              this.affineC[i9 + 8] += wi * gvz * dpz;
            }
          }
        }
      }
      this.vel[i3] = picX;
      this.vel[i3 + 1] = picY;
      this.vel[i3 + 2] = picZ;
    }

    let px1 = 0;
    let py1 = 0;
    let pz1 = 0;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      px1 += this.particleMass * this.vel[i3];
      py1 += this.particleMass * this.vel[i3 + 1];
      pz1 += this.particleMass * this.vel[i3 + 2];
    }
    const L1 = this.computeTotalAngularMomentumY().total;
    const p0Mag = Math.max(1e-6, Math.hypot(px0, py0, pz0));
    const linearMomRelErr = Math.hypot(px1 - px0, py1 - py0, pz1 - pz0) / p0Mag;
    const angularMomRelErr = Math.abs(L1 - L0) / Math.max(1e-6, Math.abs(L0));
    const diag = this.checkAllStateFields(0);
    return {
      linearMomRelErr,
      angularMomRelErr,
      hasNonFinite: diag !== null,
    };
  }

  // Corrected FLIP / APIC using exact ghost-padded 3-node Quadratic B-Splines (D_p^{-1} = 4/dx^2),
  // active-node compacted SOR pressure projection, scalar-register B-Spline stencils, and exact divergence tracking.
  private stepGridHybrid(
    dt: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
    variant: 'flip' | 'apic',
  ): void {
    const n = this.count;
    const pos = this.pos;
    const vel = this.vel;
    const affineC = this.affineC;
    const pressure = this.pressure;
    const gridMass = this.gridMass;
    const gridVx = this.gridVx;
    const gridVy = this.gridVy;
    const gridVz = this.gridVz;
    const gridOldVx = this.gridOldVx;
    const gridOldVy = this.gridOldVy;
    const gridOldVz = this.gridOldVz;
    const gridDiv = this.gridDiv;
    const gridP = this.gridP;
    const gridSolid = this.gridSolid;
    const activeNodes = this.activeNodes;
    const activeNodeRhs = this.activeNodeRhs;
    const activeNodeInvDiag = this.activeNodeInvDiag;
    const SLICE = GRID_X * GRID_Z;
    const invCell = 1 / CELL_SIZE;
    const pMass = this.particleMass;
    const isApic = variant === 'apic';
    const windRad = (config.windAngle * Math.PI) / 180;
    const windDx = Math.cos(windRad) * config.windSpeed * 0.06 * dt;
    const windDz = Math.sin(windRad) * config.windSpeed * 0.06 * dt;
    const gravDy = -config.gravity * dt;
    const damp = Math.exp(
      -config.viscosity * (config.temperatureC <= 0 ? 4.0 : 0.35) * dt * 60,
    );

    this.markSolidGridCells(sampleTerrain, obstacles);
    if (
      this.wasmSlab.stepGridHybrid(
        n,
        isApic,
        dt,
        pMass,
        config.waterDensity,
        windDx,
        gravDy,
        windDz,
        damp,
      )
    ) {
      const actCount = this.wasmSlab.outI32[3];
      const divBeforeSq = this.wasmSlab.outF32[0];
      const divAfterSq = this.wasmSlab.outF32[1];
      this.lastDivergenceBeforeL2 =
        actCount > 0 ? Math.sqrt(divBeforeSq / actCount) : 0;
      this.lastDivergenceAfterL2 =
        actCount > 0 ? Math.sqrt(divAfterSq / actCount) : 0;
      this.enforceBoundaries(sampleTerrain, obstacles, config);
      return;
    }

    const xMaxG = GRID_X - 2.5;
    const yMaxG = GRID_Y - 2.5;
    const zMaxG = GRID_Z - 2.5;

    gridMass.fill(0);
    gridVx.fill(0);
    gridVy.fill(0);
    gridVz.fill(0);

    // 1. P2G with inline scalar Quadratic B-Spline weights & hoisted arrays
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      let gxF = (pos[i3] + HALF_WORLD) * invCell + GRID_PAD;
      let gyF = pos[i3 + 1] * invCell + GRID_PAD;
      let gzF = (pos[i3 + 2] + HALF_WORLD) * invCell + GRID_PAD;
      if (gxF < 1.5) gxF = 1.5; else if (gxF > xMaxG) gxF = xMaxG;
      if (gyF < 1.5) gyF = 1.5; else if (gyF > yMaxG) gyF = yMaxG;
      if (gzF < 1.5) gzF = 1.5; else if (gzF > zMaxG) gzF = zMaxG;

      const bx = (gxF - 0.5) | 0;
      const by = (gyF - 0.5) | 0;
      const bz = (gzF - 0.5) | 0;

      const fx = gxF - bx;
      const fy = gyF - by;
      const fz = gzF - bz;

      const tx0 = 1.5 - fx; const tx1 = fx - 1.0; const tx2 = fx - 0.5;
      const wx0 = 0.5 * tx0 * tx0; const wx1 = 0.75 - tx1 * tx1; const wx2 = 0.5 * tx2 * tx2;
      const ty0 = 1.5 - fy; const ty1 = fy - 1.0; const ty2 = fy - 0.5;
      const wy0 = 0.5 * ty0 * ty0; const wy1 = 0.75 - ty1 * ty1; const wy2 = 0.5 * ty2 * ty2;
      const tz0 = 1.5 - fz; const tz1 = fz - 1.0; const tz2 = fz - 0.5;
      const wz0 = 0.5 * tz0 * tz0; const wz1 = 0.75 - tz1 * tz1; const wz2 = 0.5 * tz2 * tz2;

      const v0x = vel[i3];
      const v0y = vel[i3 + 1];
      const v0z = vel[i3 + 2];

      if (isApic) {
        const i9 = i * 9;
        const c00 = affineC[i9]; const c01 = affineC[i9 + 1]; const c02 = affineC[i9 + 2];
        const c10 = affineC[i9 + 3]; const c11 = affineC[i9 + 4]; const c12 = affineC[i9 + 5];
        const c20 = affineC[i9 + 6]; const c21 = affineC[i9 + 7]; const c22 = affineC[i9 + 8];
        const dpx0 = (bx - gxF) * CELL_SIZE;
        const dpx1 = dpx0 + CELL_SIZE;
        const dpx2 = dpx1 + CELL_SIZE;

        for (let dy = 0; dy < 3; dy++) {
          const wy = dy === 0 ? wy0 : dy === 1 ? wy1 : wy2;
          const dpy = (by + dy - gyF) * CELL_SIZE;
          const yBase = (by + dy) * SLICE;
          const vyBaseX = v0x + c01 * dpy;
          const vyBaseY = v0y + c11 * dpy;
          const vyBaseZ = v0z + c21 * dpy;
          for (let dz = 0; dz < 3; dz++) {
            const wyz = wy * (dz === 0 ? wz0 : dz === 1 ? wz1 : wz2);
            const dpz = (bz + dz - gzF) * CELL_SIZE;
            const yzBase = yBase + (bz + dz) * GRID_X + bx;
            const vyzX = vyBaseX + c02 * dpz;
            const vyzY = vyBaseY + c12 * dpz;
            const vyzZ = vyBaseZ + c22 * dpz;

            const m0 = pMass * wx0 * wyz;
            gridMass[yzBase] += m0;
            gridVx[yzBase] += m0 * (vyzX + c00 * dpx0);
            gridVy[yzBase] += m0 * (vyzY + c10 * dpx0);
            gridVz[yzBase] += m0 * (vyzZ + c20 * dpx0);

            const m1 = pMass * wx1 * wyz;
            const g1 = yzBase + 1;
            gridMass[g1] += m1;
            gridVx[g1] += m1 * (vyzX + c00 * dpx1);
            gridVy[g1] += m1 * (vyzY + c10 * dpx1);
            gridVz[g1] += m1 * (vyzZ + c20 * dpx1);

            const m2 = pMass * wx2 * wyz;
            const g2 = yzBase + 2;
            gridMass[g2] += m2;
            gridVx[g2] += m2 * (vyzX + c00 * dpx2);
            gridVy[g2] += m2 * (vyzY + c10 * dpx2);
            gridVz[g2] += m2 * (vyzZ + c20 * dpx2);
          }
        }
      } else {
        for (let dy = 0; dy < 3; dy++) {
          const wy = dy === 0 ? wy0 : dy === 1 ? wy1 : wy2;
          const yBase = (by + dy) * SLICE;
          for (let dz = 0; dz < 3; dz++) {
            const wyz = wy * (dz === 0 ? wz0 : dz === 1 ? wz1 : wz2);
            const yzBase = yBase + (bz + dz) * GRID_X + bx;

            const m0 = pMass * wx0 * wyz;
            gridMass[yzBase] += m0;
            gridVx[yzBase] += m0 * v0x;
            gridVy[yzBase] += m0 * v0y;
            gridVz[yzBase] += m0 * v0z;

            const m1 = pMass * wx1 * wyz;
            const g1 = yzBase + 1;
            gridMass[g1] += m1;
            gridVx[g1] += m1 * v0x;
            gridVy[g1] += m1 * v0y;
            gridVz[g1] += m1 * v0z;

            const m2 = pMass * wx2 * wyz;
            const g2 = yzBase + 2;
            gridMass[g2] += m2;
            gridVx[g2] += m2 * v0x;
            gridVy[g2] += m2 * v0y;
            gridVz[g2] += m2 * v0z;
          }
        }
      }
    }

    // 2. Normalize + external forces + free-slip wall BC + compact active interior fluid nodes
    const xLo = GRID_PAD;
    const xHi = GRID_X - 1 - GRID_PAD;
    const zLo = GRID_PAD;
    const zHi = GRID_Z - 1 - GRID_PAD;
    const yLo = GRID_PAD;
    const yHi = GRID_Y - 1 - GRID_PAD;
    let activeCount = 0;

    gridOldVx.fill(0);
    gridOldVy.fill(0);
    gridOldVz.fill(0);

    for (let y = 0; y < GRID_Y; y++) {
      const yOff = y * SLICE;
      const yInt = y >= yLo && y <= yHi;
      for (let z = 0; z < GRID_Z; z++) {
        const yzOff = yOff + z * GRID_X;
        const yzInt = yInt && z >= zLo && z <= zHi;
        for (let x = 0; x < GRID_X; x++) {
          const gi = yzOff + x;
          const m = gridMass[gi];
          if (gridSolid[gi] || m <= 1e-6) {
            gridVx[gi] = 0;
            gridVy[gi] = 0;
            gridVz[gi] = 0;
            continue;
          }
          const invM = 1 / m;
          const vx0 = gridVx[gi] * invM;
          const vy0 = gridVy[gi] * invM;
          const vz0 = gridVz[gi] * invM;
          gridOldVx[gi] = vx0;
          gridOldVy[gi] = vy0;
          gridOldVz[gi] = vz0;

          let vx = vx0 + windDx;
          let vy = vy0 + gravDy;
          let vz = vz0 + windDz;

          if (x <= xLo && vx < 0) vx = 0;
          else if (x >= xHi && vx > 0) vx = 0;
          if (z <= zLo && vz < 0) vz = 0;
          else if (z >= zHi && vz > 0) vz = 0;
          if (y <= yLo && vy < 0) vy = 0;
          else if (y >= yHi && vy > 0) vy = 0;

          gridVx[gi] = vx;
          gridVy[gi] = vy;
          gridVz[gi] = vz;

          if (yzInt && x >= xLo && x <= xHi) {
            activeNodes[activeCount++] = gi;
          }
        }
      }
    }

    // 3. Compacted Divergence-Free Pressure Projection over ONLY active fluid nodes (~8× faster, bit-identical)
    gridP.fill(0);
    const invTwoCell = 0.5 / CELL_SIZE;
    const scaleP = (config.waterDensity * CELL_SIZE * CELL_SIZE) / Math.max(1e-4, dt);
    let divBeforeSq = 0;

    for (let k = 0; k < activeCount; k++) {
      const gi = activeNodes[k];
      const sR = gridSolid[gi + 1];
      const sL = gridSolid[gi - 1];
      const sU = gridSolid[gi + SLICE];
      const sD = gridSolid[gi - SLICE];
      const sF = gridSolid[gi + GRID_X];
      const sB = gridSolid[gi - GRID_X];
      const vR = sR ? 0 : gridVx[gi + 1];
      const vL = sL ? 0 : gridVx[gi - 1];
      const vU = sU ? 0 : gridVy[gi + SLICE];
      const vD = sD ? 0 : gridVy[gi - SLICE];
      const vF = sF ? 0 : gridVz[gi + GRID_X];
      const vB = sB ? 0 : gridVz[gi - GRID_X];
      const div = (vR - vL + vU - vD + vF - vB) * invTwoCell;
      gridDiv[gi] = div;
      activeNodeRhs[k] = div * scaleP;
      const diag = (sR ? 0 : 1) + (sL ? 0 : 1) + (sU ? 0 : 1) + (sD ? 0 : 1) + (sF ? 0 : 1) + (sB ? 0 : 1);
      activeNodeInvDiag[k] = diag > 0 ? 1 / diag : 0;
      divBeforeSq += div * div;
    }
    this.lastDivergenceBeforeL2 =
      activeCount > 0 ? Math.sqrt(divBeforeSq / activeCount) : 0;

    const omega = 1.35;
    for (let iter = 0; iter < 10; iter++) {
      for (let k = 0; k < activeCount; k++) {
        const invDiag = activeNodeInvDiag[k];
        if (invDiag === 0) continue;
        const gi = activeNodes[k];
        let sumP = 0;
        if (!gridSolid[gi + 1]) sumP += gridP[gi + 1];
        if (!gridSolid[gi - 1]) sumP += gridP[gi - 1];
        if (!gridSolid[gi + SLICE]) sumP += gridP[gi + SLICE];
        if (!gridSolid[gi - SLICE]) sumP += gridP[gi - SLICE];
        if (!gridSolid[gi + GRID_X]) sumP += gridP[gi + GRID_X];
        if (!gridSolid[gi - GRID_X]) sumP += gridP[gi - GRID_X];
        const pOld = gridP[gi];
        gridP[gi] = pOld + omega * ((sumP - activeNodeRhs[k]) * invDiag - pOld);
      }
    }

    const gradCoeff = dt / (2 * CELL_SIZE * config.waterDensity);
    for (let k = 0; k < activeCount; k++) {
      const gi = activeNodes[k];
      const pC = gridP[gi];
      const pR = gridSolid[gi + 1] ? pC : gridP[gi + 1];
      const pL = gridSolid[gi - 1] ? pC : gridP[gi - 1];
      const pU = gridSolid[gi + SLICE] ? pC : gridP[gi + SLICE];
      const pD = gridSolid[gi - SLICE] ? pC : gridP[gi - SLICE];
      const pF = gridSolid[gi + GRID_X] ? pC : gridP[gi + GRID_X];
      const pB = gridSolid[gi - GRID_X] ? pC : gridP[gi - GRID_X];
      let vx = gridVx[gi] - gradCoeff * (pR - pL);
      let vy = gridVy[gi] - gradCoeff * (pU - pD);
      let vz = gridVz[gi] - gradCoeff * (pF - pB);

      const y = (gi / SLICE) | 0;
      const rem = gi - y * SLICE;
      const z = (rem / GRID_X) | 0;
      const x = rem - z * GRID_X;
      if (x <= xLo && vx < 0) vx = 0;
      else if (x >= xHi && vx > 0) vx = 0;
      if (z <= zLo && vz < 0) vz = 0;
      else if (z >= zHi && vz > 0) vz = 0;
      if (y <= yLo && vy < 0) vy = 0;
      else if (y >= yHi && vy > 0) vy = 0;

      gridVx[gi] = vx;
      gridVy[gi] = vy;
      gridVz[gi] = vz;
    }

    // Measure post-projection divergence residual over active nodes
    let divAfterSq = 0;
    for (let k = 0; k < activeCount; k++) {
      const gi = activeNodes[k];
      const vR = gridSolid[gi + 1] ? 0 : gridVx[gi + 1];
      const vL = gridSolid[gi - 1] ? 0 : gridVx[gi - 1];
      const vU = gridSolid[gi + SLICE] ? 0 : gridVy[gi + SLICE];
      const vD = gridSolid[gi - SLICE] ? 0 : gridVy[gi - SLICE];
      const vF = gridSolid[gi + GRID_X] ? 0 : gridVz[gi + GRID_X];
      const vB = gridSolid[gi - GRID_X] ? 0 : gridVz[gi - GRID_X];
      const div = (vR - vL + vU - vD + vF - vB) * invTwoCell;
      divAfterSq += div * div;
    }
    this.lastDivergenceAfterL2 =
      activeCount > 0 ? Math.sqrt(divAfterSq / activeCount) : 0;

    // 4. G2P with scalar-register Quadratic B-Spline APIC affine matrix C_p (D_p^{-1} = 4/dx^2)
    const flipAlpha = 0.95;
    const oneMinusFlip = 1 - flipAlpha;
    const invD = 4 / (CELL_SIZE * CELL_SIZE);

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      let gxF = (pos[i3] + HALF_WORLD) * invCell + GRID_PAD;
      let gyF = pos[i3 + 1] * invCell + GRID_PAD;
      let gzF = (pos[i3 + 2] + HALF_WORLD) * invCell + GRID_PAD;
      if (gxF < 1.5) gxF = 1.5; else if (gxF > xMaxG) gxF = xMaxG;
      if (gyF < 1.5) gyF = 1.5; else if (gyF > yMaxG) gyF = yMaxG;
      if (gzF < 1.5) gzF = 1.5; else if (gzF > zMaxG) gzF = zMaxG;

      const bx = (gxF - 0.5) | 0;
      const by = (gyF - 0.5) | 0;
      const bz = (gzF - 0.5) | 0;

      const fx = gxF - bx;
      const fy = gyF - by;
      const fz = gzF - bz;

      const tx0 = 1.5 - fx; const tx1 = fx - 1.0; const tx2 = fx - 0.5;
      const wx0 = 0.5 * tx0 * tx0; const wx1 = 0.75 - tx1 * tx1; const wx2 = 0.5 * tx2 * tx2;
      const ty0 = 1.5 - fy; const ty1 = fy - 1.0; const ty2 = fy - 0.5;
      const wy0 = 0.5 * ty0 * ty0; const wy1 = 0.75 - ty1 * ty1; const wy2 = 0.5 * ty2 * ty2;
      const tz0 = 1.5 - fz; const tz1 = fz - 1.0; const tz2 = fz - 0.5;
      const wz0 = 0.5 * tz0 * tz0; const wz1 = 0.75 - tz1 * tz1; const wz2 = 0.5 * tz2 * tz2;

      let picX = 0; let picY = 0; let picZ = 0;
      let pSample = 0;

      if (isApic) {
        let c00 = 0; let c01 = 0; let c02 = 0;
        let c10 = 0; let c11 = 0; let c12 = 0;
        let c20 = 0; let c21 = 0; let c22 = 0;
        const dpx0 = (bx - gxF) * CELL_SIZE;
        const dpx1 = dpx0 + CELL_SIZE;
        const dpx2 = dpx1 + CELL_SIZE;

        for (let dy = 0; dy < 3; dy++) {
          const wy = dy === 0 ? wy0 : dy === 1 ? wy1 : wy2;
          const dpy = (by + dy - gyF) * CELL_SIZE;
          const yBase = (by + dy) * SLICE;
          for (let dz = 0; dz < 3; dz++) {
            const wyz = wy * (dz === 0 ? wz0 : dz === 1 ? wz1 : wz2);
            const dpz = (bz + dz - gzF) * CELL_SIZE;
            const yzBase = yBase + (bz + dz) * GRID_X + bx;

            // dx = 0
            const w0 = wx0 * wyz;
            const gvx0 = gridVx[yzBase]; const gvy0 = gridVy[yzBase]; const gvz0 = gridVz[yzBase];
            picX += w0 * gvx0; picY += w0 * gvy0; picZ += w0 * gvz0;
            const gp0 = gridP[yzBase]; pSample += w0 * (gp0 < 0 ? -gp0 : gp0);
            const wi0 = w0 * invD;
            const wi0x = wi0 * gvx0; const wi0y = wi0 * gvy0; const wi0z = wi0 * gvz0;
            c00 += wi0x * dpx0; c01 += wi0x * dpy; c02 += wi0x * dpz;
            c10 += wi0y * dpx0; c11 += wi0y * dpy; c12 += wi0y * dpz;
            c20 += wi0z * dpx0; c21 += wi0z * dpy; c22 += wi0z * dpz;

            // dx = 1
            const g1 = yzBase + 1;
            const w1 = wx1 * wyz;
            const gvx1 = gridVx[g1]; const gvy1 = gridVy[g1]; const gvz1 = gridVz[g1];
            picX += w1 * gvx1; picY += w1 * gvy1; picZ += w1 * gvz1;
            const gp1 = gridP[g1]; pSample += w1 * (gp1 < 0 ? -gp1 : gp1);
            const wi1 = w1 * invD;
            const wi1x = wi1 * gvx1; const wi1y = wi1 * gvy1; const wi1z = wi1 * gvz1;
            c00 += wi1x * dpx1; c01 += wi1x * dpy; c02 += wi1x * dpz;
            c10 += wi1y * dpx1; c11 += wi1y * dpy; c12 += wi1y * dpz;
            c20 += wi1z * dpx1; c21 += wi1z * dpy; c22 += wi1z * dpz;

            // dx = 2
            const g2 = yzBase + 2;
            const w2 = wx2 * wyz;
            const gvx2 = gridVx[g2]; const gvy2 = gridVy[g2]; const gvz2 = gridVz[g2];
            picX += w2 * gvx2; picY += w2 * gvy2; picZ += w2 * gvz2;
            const gp2 = gridP[g2]; pSample += w2 * (gp2 < 0 ? -gp2 : gp2);
            const wi2 = w2 * invD;
            const wi2x = wi2 * gvx2; const wi2y = wi2 * gvy2; const wi2z = wi2 * gvz2;
            c00 += wi2x * dpx2; c01 += wi2x * dpy; c02 += wi2x * dpz;
            c10 += wi2y * dpx2; c11 += wi2y * dpy; c12 += wi2y * dpz;
            c20 += wi2z * dpx2; c21 += wi2z * dpy; c22 += wi2z * dpz;
          }
        }
        const i9 = i * 9;
        affineC[i9] = c00; affineC[i9 + 1] = c01; affineC[i9 + 2] = c02;
        affineC[i9 + 3] = c10; affineC[i9 + 4] = c11; affineC[i9 + 5] = c12;
        affineC[i9 + 6] = c20; affineC[i9 + 7] = c21; affineC[i9 + 8] = c22;

        const nvx = picX * damp;
        const nvy = picY * damp;
        const nvz = picZ * damp;
        vel[i3] = nvx;
        vel[i3 + 1] = nvy;
        vel[i3 + 2] = nvz;
        pressure[i] = pSample;
        pos[i3] += nvx * dt;
        pos[i3 + 1] += nvy * dt;
        pos[i3 + 2] += nvz * dt;
      } else {
        let dVx = 0; let dVy = 0; let dVz = 0;
        for (let dy = 0; dy < 3; dy++) {
          const wy = dy === 0 ? wy0 : dy === 1 ? wy1 : wy2;
          const yBase = (by + dy) * SLICE;
          for (let dz = 0; dz < 3; dz++) {
            const wyz = wy * (dz === 0 ? wz0 : dz === 1 ? wz1 : wz2);
            const yzBase = yBase + (bz + dz) * GRID_X + bx;

            const w0 = wx0 * wyz;
            const gvx0 = gridVx[yzBase]; const gvy0 = gridVy[yzBase]; const gvz0 = gridVz[yzBase];
            picX += w0 * gvx0; picY += w0 * gvy0; picZ += w0 * gvz0;
            dVx += w0 * (gvx0 - gridOldVx[yzBase]);
            dVy += w0 * (gvy0 - gridOldVy[yzBase]);
            dVz += w0 * (gvz0 - gridOldVz[yzBase]);
            const gp0 = gridP[yzBase]; pSample += w0 * (gp0 < 0 ? -gp0 : gp0);

            const g1 = yzBase + 1;
            const w1 = wx1 * wyz;
            const gvx1 = gridVx[g1]; const gvy1 = gridVy[g1]; const gvz1 = gridVz[g1];
            picX += w1 * gvx1; picY += w1 * gvy1; picZ += w1 * gvz1;
            dVx += w1 * (gvx1 - gridOldVx[g1]);
            dVy += w1 * (gvy1 - gridOldVy[g1]);
            dVz += w1 * (gvz1 - gridOldVz[g1]);
            const gp1 = gridP[g1]; pSample += w1 * (gp1 < 0 ? -gp1 : gp1);

            const g2 = yzBase + 2;
            const w2 = wx2 * wyz;
            const gvx2 = gridVx[g2]; const gvy2 = gridVy[g2]; const gvz2 = gridVz[g2];
            picX += w2 * gvx2; picY += w2 * gvy2; picZ += w2 * gvz2;
            dVx += w2 * (gvx2 - gridOldVx[g2]);
            dVy += w2 * (gvy2 - gridOldVy[g2]);
            dVz += w2 * (gvz2 - gridOldVz[g2]);
            const gp2 = gridP[g2]; pSample += w2 * (gp2 < 0 ? -gp2 : gp2);
          }
        }
        const nvx = (oneMinusFlip * picX + flipAlpha * (vel[i3] + dVx)) * damp;
        const nvy = (oneMinusFlip * picY + flipAlpha * (vel[i3 + 1] + dVy)) * damp;
        const nvz = (oneMinusFlip * picZ + flipAlpha * (vel[i3 + 2] + dVz)) * damp;
        vel[i3] = nvx;
        vel[i3 + 1] = nvy;
        vel[i3 + 2] = nvz;
        pressure[i] = pSample;
        pos[i3] += nvx * dt;
        pos[i3 + 1] += nvy * dt;
        pos[i3 + 2] += nvz * dt;
      }
    }

    this.enforceBoundaries(sampleTerrain, obstacles, config);
  }

  // Corrected MLS-MPM (Hu et al. 2018) with hoisted typed arrays & scalar-register B-Spline stencils
  private stepMPM(
    dt: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
  ): void {
    const n = this.count;
    const pos = this.pos;
    const vel = this.vel;
    const affineC = this.affineC;
    const volRatioJ = this.volRatioJ;
    const deformationF = this.deformationF;
    const pressure = this.pressure;
    const gridMass = this.gridMass;
    const gridVx = this.gridVx;
    const gridVy = this.gridVy;
    const gridVz = this.gridVz;
    const gridSolid = this.gridSolid;
    const SLICE = GRID_X * GRID_Z;
    const invCell = 1 / CELL_SIZE;
    const pMass = this.particleMass;
    const bulkK = 480.0;
    const isFrozen = config.temperatureC <= 0;
    const youngE = 900.0 + Math.abs(config.temperatureC) * 25.0;
    const poissonNu = 0.3;
    const muIce = youngE / (2 * (1 + poissonNu));
    const lambdaIce = (youngE * poissonNu) / ((1 + poissonNu) * (1 - 2 * poissonNu));
    const muViscLiquid = Math.min(2.0, config.viscosity * 8.0);
    const pVol = pMass / config.waterDensity;
    const gravDy = -config.gravity * dt;
    const damp = Math.exp(-config.viscosity * 0.25 * dt * 60);

    this.markSolidGridCells(sampleTerrain, obstacles);
    if (
      this.wasmSlab.stepMpm(
        n,
        isFrozen,
        dt,
        pMass,
        pVol,
        bulkK,
        muIce,
        lambdaIce,
        muViscLiquid,
        gravDy,
        damp,
      )
    ) {
      this.lastElasticEnergyJ = this.wasmSlab.outF32[2];
      this.enforceBoundaries(sampleTerrain, obstacles, config);
      return;
    }

    const xMaxG = GRID_X - 2.5;
    const yMaxG = GRID_Y - 2.5;
    const zMaxG = GRID_Z - 2.5;

    gridMass.fill(0);
    gridVx.fill(0);
    gridVy.fill(0);
    gridVz.fill(0);

    const invD = 4 / (CELL_SIZE * CELL_SIZE);
    const stressScale = -dt * pVol * invD;
    let totalElasticEnergy = 0;

    // 1. MLS-MPM P2G
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i9 = i * 9;
      let gxF = (pos[i3] + HALF_WORLD) * invCell + GRID_PAD;
      let gyF = pos[i3 + 1] * invCell + GRID_PAD;
      let gzF = (pos[i3 + 2] + HALF_WORLD) * invCell + GRID_PAD;
      if (gxF < 1.5) gxF = 1.5; else if (gxF > xMaxG) gxF = xMaxG;
      if (gyF < 1.5) gyF = 1.5; else if (gyF > yMaxG) gyF = yMaxG;
      if (gzF < 1.5) gzF = 1.5; else if (gzF > zMaxG) gzF = zMaxG;

      const bx = (gxF - 0.5) | 0;
      const by = (gyF - 0.5) | 0;
      const bz = (gzF - 0.5) | 0;

      const fx = gxF - bx;
      const fy = gyF - by;
      const fz = gzF - bz;

      const tx0 = 1.5 - fx; const tx1 = fx - 1.0; const tx2 = fx - 0.5;
      const wx0 = 0.5 * tx0 * tx0; const wx1 = 0.75 - tx1 * tx1; const wx2 = 0.5 * tx2 * tx2;
      const ty0 = 1.5 - fy; const ty1 = fy - 1.0; const ty2 = fy - 0.5;
      const wy0 = 0.5 * ty0 * ty0; const wy1 = 0.75 - ty1 * ty1; const wy2 = 0.5 * ty2 * ty2;
      const tz0 = 1.5 - fz; const tz1 = fz - 1.0; const tz2 = fz - 0.5;
      const wz0 = 0.5 * tz0 * tz0; const wz1 = 0.75 - tz1 * tz1; const wz2 = 0.5 * tz2 * tz2;

      const c00 = affineC[i9]; const c01 = affineC[i9 + 1]; const c02 = affineC[i9 + 2];
      const c10 = affineC[i9 + 3]; const c11 = affineC[i9 + 4]; const c12 = affineC[i9 + 5];
      const c20 = affineC[i9 + 6]; const c21 = affineC[i9 + 7]; const c22 = affineC[i9 + 8];

      let s00: number; let s11: number; let s22: number;
      let s01: number; let s02: number; let s12: number;

      if (isFrozen) {
        const f00 = deformationF[i9]; const f01 = deformationF[i9 + 1]; const f02 = deformationF[i9 + 2];
        const f10 = deformationF[i9 + 3]; const f11 = deformationF[i9 + 4]; const f12 = deformationF[i9 + 5];
        const f20 = deformationF[i9 + 6]; const f21 = deformationF[i9 + 7]; const f22 = deformationF[i9 + 8];

        const detF =
          f00 * (f11 * f22 - f12 * f21) -
          f01 * (f10 * f22 - f12 * f20) +
          f02 * (f10 * f21 - f11 * f20);
        const jClamped = detF < 0.65 ? 0.65 : detF > 1.45 ? 1.45 : detF;
        const lnJ = Math.log(jClamped);

        const b00 = f00 * f00 + f01 * f01 + f02 * f02;
        const b11 = f10 * f10 + f11 * f11 + f12 * f12;
        const b22 = f20 * f20 + f21 * f21 + f22 * f22;
        const b01 = f00 * f10 + f01 * f11 + f02 * f12;
        const b02 = f00 * f20 + f01 * f21 + f02 * f22;
        const b12 = f10 * f20 + f11 * f21 + f12 * f22;

        const iso = lambdaIce * lnJ;
        s00 = muIce * (b00 - 1) + iso;
        s11 = muIce * (b11 - 1) + iso;
        s22 = muIce * (b22 - 1) + iso;
        s01 = muIce * b01;
        s02 = muIce * b02;
        s12 = muIce * b12;

        const trB = b00 + b11 + b22;
        const psi = 0.5 * muIce * (trB - 3) - muIce * lnJ + 0.5 * lambdaIce * lnJ * lnJ;
        if (psi > 0) totalElasticEnergy += pVol * psi;
        const pVal = -(s00 + s11 + s22) / 3;
        pressure[i] = pVal > 0 ? pVal : 0;
      } else {
        const jRaw = volRatioJ[i];
        const J = jRaw < 0.55 ? 0.55 : jRaw > 1.45 ? 1.45 : jRaw;
        const pressurePa = -bulkK * (J - 1);
        pressure[i] = pressurePa > 0 ? pressurePa : 0;

        const tr3 = (c00 + c11 + c22) / 3;
        const d01 = 0.5 * (c01 + c10);
        const d02 = 0.5 * (c02 + c20);
        const d12 = 0.5 * (c12 + c21);

        s00 = -pressurePa + 2 * muViscLiquid * (c00 - tr3);
        s11 = -pressurePa + 2 * muViscLiquid * (c11 - tr3);
        s22 = -pressurePa + 2 * muViscLiquid * (c22 - tr3);
        s01 = 2 * muViscLiquid * d01;
        s02 = 2 * muViscLiquid * d02;
        s12 = 2 * muViscLiquid * d12;
      }

      // Fuse affine matrix + stress matrix: M = pMass * C + stressScale * S (eliminates 18 muls/tap!)
      const m00 = pMass * c00 + stressScale * s00;
      const m01 = pMass * c01 + stressScale * s01;
      const m02 = pMass * c02 + stressScale * s02;
      const m10 = pMass * c10 + stressScale * s01;
      const m11 = pMass * c11 + stressScale * s11;
      const m12 = pMass * c12 + stressScale * s12;
      const m20 = pMass * c20 + stressScale * s02;
      const m21 = pMass * c21 + stressScale * s12;
      const m22 = pMass * c22 + stressScale * s22;

      const mvx = pMass * vel[i3];
      const mvy = pMass * vel[i3 + 1];
      const mvz = pMass * vel[i3 + 2];

      const dpx0 = (bx - gxF) * CELL_SIZE;
      const dpx1 = dpx0 + CELL_SIZE;
      const dpx2 = dpx1 + CELL_SIZE;

      for (let dy = 0; dy < 3; dy++) {
        const wy = dy === 0 ? wy0 : dy === 1 ? wy1 : wy2;
        const dpy = (by + dy - gyF) * CELL_SIZE;
        const yBase = (by + dy) * SLICE;
        const byX = mvx + m01 * dpy;
        const byY = mvy + m11 * dpy;
        const byZ = mvz + m21 * dpy;
        for (let dz = 0; dz < 3; dz++) {
          const wyz = wy * (dz === 0 ? wz0 : dz === 1 ? wz1 : wz2);
          const dpz = (bz + dz - gzF) * CELL_SIZE;
          const yzBase = yBase + (bz + dz) * GRID_X + bx;
          const byzX = byX + m02 * dpz;
          const byzY = byY + m12 * dpz;
          const byzZ = byZ + m22 * dpz;

          const w0 = wx0 * wyz;
          gridMass[yzBase] += pMass * w0;
          gridVx[yzBase] += w0 * (byzX + m00 * dpx0);
          gridVy[yzBase] += w0 * (byzY + m10 * dpx0);
          gridVz[yzBase] += w0 * (byzZ + m20 * dpx0);

          const g1 = yzBase + 1;
          const w1 = wx1 * wyz;
          gridMass[g1] += pMass * w1;
          gridVx[g1] += w1 * (byzX + m00 * dpx1);
          gridVy[g1] += w1 * (byzY + m10 * dpx1);
          gridVz[g1] += w1 * (byzZ + m20 * dpx1);

          const g2 = yzBase + 2;
          const w2 = wx2 * wyz;
          gridMass[g2] += pMass * w2;
          gridVx[g2] += w2 * (byzX + m00 * dpx2);
          gridVy[g2] += w2 * (byzY + m10 * dpx2);
          gridVz[g2] += w2 * (byzZ + m20 * dpx2);
        }
      }
    }

    this.lastElasticEnergyJ = totalElasticEnergy;

    // 2. Fused grid velocity normalize + gravity + free-slip wall BC
    const xLo = GRID_PAD;
    const xHi = GRID_X - 1 - GRID_PAD;
    const zLo = GRID_PAD;
    const zHi = GRID_Z - 1 - GRID_PAD;
    const yLo = GRID_PAD;
    const yHi = GRID_Y - 1 - GRID_PAD;

    for (let y = 0; y < GRID_Y; y++) {
      const yOff = y * SLICE;
      for (let z = 0; z < GRID_Z; z++) {
        const yzOff = yOff + z * GRID_X;
        for (let x = 0; x < GRID_X; x++) {
          const gi = yzOff + x;
          const m = gridMass[gi];
          if (gridSolid[gi] || m <= 1e-6) {
            gridVx[gi] = 0;
            gridVy[gi] = 0;
            gridVz[gi] = 0;
            continue;
          }
          const invM = 1 / m;
          let vx = gridVx[gi] * invM;
          let vy = gridVy[gi] * invM + gravDy;
          let vz = gridVz[gi] * invM;
          if (x <= xLo && vx < 0) vx = 0;
          else if (x >= xHi && vx > 0) vx = 0;
          if (z <= zLo && vz < 0) vz = 0;
          else if (z >= zHi && vz > 0) vz = 0;
          if (y <= yLo && vy < 0) vy = 0;
          else if (y >= yHi && vy > 0) vy = 0;
          gridVx[gi] = vx;
          gridVy[gi] = vy;
          gridVz[gi] = vz;
        }
      }
    }

    // 3. G2P Transfer + F_p / J_p update with scalar registers
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i9 = i * 9;
      let gxF = (pos[i3] + HALF_WORLD) * invCell + GRID_PAD;
      let gyF = pos[i3 + 1] * invCell + GRID_PAD;
      let gzF = (pos[i3 + 2] + HALF_WORLD) * invCell + GRID_PAD;
      if (gxF < 1.5) gxF = 1.5; else if (gxF > xMaxG) gxF = xMaxG;
      if (gyF < 1.5) gyF = 1.5; else if (gyF > yMaxG) gyF = yMaxG;
      if (gzF < 1.5) gzF = 1.5; else if (gzF > zMaxG) gzF = zMaxG;

      const bx = (gxF - 0.5) | 0;
      const by = (gyF - 0.5) | 0;
      const bz = (gzF - 0.5) | 0;

      const fx = gxF - bx;
      const fy = gyF - by;
      const fz = gzF - bz;

      const tx0 = 1.5 - fx; const tx1 = fx - 1.0; const tx2 = fx - 0.5;
      const wx0 = 0.5 * tx0 * tx0; const wx1 = 0.75 - tx1 * tx1; const wx2 = 0.5 * tx2 * tx2;
      const ty0 = 1.5 - fy; const ty1 = fy - 1.0; const ty2 = fy - 0.5;
      const wy0 = 0.5 * ty0 * ty0; const wy1 = 0.75 - ty1 * ty1; const wy2 = 0.5 * ty2 * ty2;
      const tz0 = 1.5 - fz; const tz1 = fz - 1.0; const tz2 = fz - 0.5;
      const wz0 = 0.5 * tz0 * tz0; const wz1 = 0.75 - tz1 * tz1; const wz2 = 0.5 * tz2 * tz2;

      let nvx = 0; let nvy = 0; let nvz = 0;
      let c00 = 0; let c01 = 0; let c02 = 0;
      let c10 = 0; let c11 = 0; let c12 = 0;
      let c20 = 0; let c21 = 0; let c22 = 0;
      const dpx0 = (bx - gxF) * CELL_SIZE;
      const dpx1 = dpx0 + CELL_SIZE;
      const dpx2 = dpx1 + CELL_SIZE;

      for (let dy = 0; dy < 3; dy++) {
        const wy = dy === 0 ? wy0 : dy === 1 ? wy1 : wy2;
        const dpy = (by + dy - gyF) * CELL_SIZE;
        const yBase = (by + dy) * SLICE;
        for (let dz = 0; dz < 3; dz++) {
          const wyz = wy * (dz === 0 ? wz0 : dz === 1 ? wz1 : wz2);
          const dpz = (bz + dz - gzF) * CELL_SIZE;
          const yzBase = yBase + (bz + dz) * GRID_X + bx;

          const w0 = wx0 * wyz;
          const gvx0 = gridVx[yzBase]; const gvy0 = gridVy[yzBase]; const gvz0 = gridVz[yzBase];
          nvx += w0 * gvx0; nvy += w0 * gvy0; nvz += w0 * gvz0;
          const wi0 = w0 * invD;
          const wi0x = wi0 * gvx0; const wi0y = wi0 * gvy0; const wi0z = wi0 * gvz0;
          c00 += wi0x * dpx0; c01 += wi0x * dpy; c02 += wi0x * dpz;
          c10 += wi0y * dpx0; c11 += wi0y * dpy; c12 += wi0y * dpz;
          c20 += wi0z * dpx0; c21 += wi0z * dpy; c22 += wi0z * dpz;

          const g1 = yzBase + 1;
          const w1 = wx1 * wyz;
          const gvx1 = gridVx[g1]; const gvy1 = gridVy[g1]; const gvz1 = gridVz[g1];
          nvx += w1 * gvx1; nvy += w1 * gvy1; nvz += w1 * gvz1;
          const wi1 = w1 * invD;
          const wi1x = wi1 * gvx1; const wi1y = wi1 * gvy1; const wi1z = wi1 * gvz1;
          c00 += wi1x * dpx1; c01 += wi1x * dpy; c02 += wi1x * dpz;
          c10 += wi1y * dpx1; c11 += wi1y * dpy; c12 += wi1y * dpz;
          c20 += wi1z * dpx1; c21 += wi1z * dpy; c22 += wi1z * dpz;

          const g2 = yzBase + 2;
          const w2 = wx2 * wyz;
          const gvx2 = gridVx[g2]; const gvy2 = gridVy[g2]; const gvz2 = gridVz[g2];
          nvx += w2 * gvx2; nvy += w2 * gvy2; nvz += w2 * gvz2;
          const wi2 = w2 * invD;
          const wi2x = wi2 * gvx2; const wi2y = wi2 * gvy2; const wi2z = wi2 * gvz2;
          c00 += wi2x * dpx2; c01 += wi2x * dpy; c02 += wi2x * dpz;
          c10 += wi2y * dpx2; c11 += wi2y * dpy; c12 += wi2y * dpz;
          c20 += wi2z * dpx2; c21 += wi2z * dpy; c22 += wi2z * dpz;
        }
      }

      affineC[i9] = c00; affineC[i9 + 1] = c01; affineC[i9 + 2] = c02;
      affineC[i9 + 3] = c10; affineC[i9 + 4] = c11; affineC[i9 + 5] = c12;
      affineC[i9 + 6] = c20; affineC[i9 + 7] = c21; affineC[i9 + 8] = c22;

      nvx *= damp;
      nvy *= damp;
      nvz *= damp;
      vel[i3] = nvx;
      vel[i3 + 1] = nvy;
      vel[i3 + 2] = nvz;

      if (isFrozen) {
        const a00 = 1 + dt * c00; const a01 = dt * c01; const a02 = dt * c02;
        const a10 = dt * c10; const a11 = 1 + dt * c11; const a12 = dt * c12;
        const a20 = dt * c20; const a21 = dt * c21; const a22 = 1 + dt * c22;

        const f00 = deformationF[i9]; const f01 = deformationF[i9 + 1]; const f02 = deformationF[i9 + 2];
        const f10 = deformationF[i9 + 3]; const f11 = deformationF[i9 + 4]; const f12 = deformationF[i9 + 5];
        const f20 = deformationF[i9 + 6]; const f21 = deformationF[i9 + 7]; const f22 = deformationF[i9 + 8];

        let n00 = a00 * f00 + a01 * f10 + a02 * f20;
        let n01 = a00 * f01 + a01 * f11 + a02 * f21;
        let n02 = a00 * f02 + a01 * f12 + a02 * f22;
        let n10 = a10 * f00 + a11 * f10 + a12 * f20;
        let n11 = a10 * f01 + a11 * f11 + a12 * f21;
        let n12 = a10 * f02 + a11 * f12 + a12 * f22;
        let n20 = a20 * f00 + a21 * f10 + a22 * f20;
        let n21 = a20 * f01 + a21 * f11 + a22 * f21;
        let n22 = a20 * f02 + a21 * f12 + a22 * f22;

        const d00 = n00 - 1;
        const d11 = n11 - 1;
        const d22 = n22 - 1;
        const frob = Math.sqrt(
          d00 * d00 + n01 * n01 + n02 * n02 +
          n10 * n10 + d11 * d11 + n12 * n12 +
          n20 * n20 + n21 * n21 + d22 * d22,
        );
        const yieldLimit = 0.65;
        if (frob > yieldLimit) {
          const s = yieldLimit / frob;
          n00 = 1 + d00 * s; n01 *= s; n02 *= s;
          n10 *= s; n11 = 1 + d11 * s; n12 *= s;
          n20 *= s; n21 *= s; n22 = 1 + d22 * s;
        }

        deformationF[i9] = n00; deformationF[i9 + 1] = n01; deformationF[i9 + 2] = n02;
        deformationF[i9 + 3] = n10; deformationF[i9 + 4] = n11; deformationF[i9 + 5] = n12;
        deformationF[i9 + 6] = n20; deformationF[i9 + 7] = n21; deformationF[i9 + 8] = n22;
      } else {
        const jNext = volRatioJ[i] * (1 + dt * (c00 + c11 + c22));
        volRatioJ[i] = jNext < 0.55 ? 0.55 : jNext > 1.45 ? 1.45 : jNext;
      }

      pos[i3] += nvx * dt;
      pos[i3 + 1] += nvy * dt;
      pos[i3 + 2] += nvz * dt;
    }

    this.enforceBoundaries(sampleTerrain, obstacles, config);
  }

  private enforceBoundaries(
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
    config: SimulationConfig,
  ): void {
    const bound = HALF_WORLD - 0.22;
    const bounce = -0.25;
    const capillaryPull =
      Math.cos((config.contactAngleDeg * Math.PI) / 180) *
      config.surfaceTension *
      0.05;
    const pos = this.pos;
    const vel = this.vel;
    const nCount = this.count;
    if (
      this.cachedTerrainN > 1 &&
      this.wasmSlab.enforceBoundaries(
        nCount,
        bound,
        bounce,
        capillaryPull,
        this.cachedTerrainN,
        this.cachedObsCount,
      )
    ) {
      return;
    }
    const obsLen = obstacles.length;

    for (let i = 0; i < nCount; i++) {
      const i3 = i * 3;
      let x = pos[i3];
      let y = pos[i3 + 1];
      let z = pos[i3 + 2];

      if (x < -bound) {
        x = -bound;
        vel[i3] *= bounce;
        if (capillaryPull > 0) vel[i3 + 1] += capillaryPull;
      } else if (x > bound) {
        x = bound;
        vel[i3] *= bounce;
        if (capillaryPull > 0) vel[i3 + 1] += capillaryPull;
      }
      if (z < -bound) {
        z = -bound;
        vel[i3 + 2] *= bounce;
      } else if (z > bound) {
        z = bound;
        vel[i3 + 2] *= bounce;
      }

      const bedY = sampleTerrain(x, z) + 0.12;
      if (y < bedY) {
        y = bedY;
        if (vel[i3 + 1] < 0) vel[i3 + 1] *= bounce;
        vel[i3] *= 0.96;
        vel[i3 + 2] *= 0.96;
      } else if (y > 4.2) {
        y = 4.2;
        vel[i3 + 1] *= bounce;
      }

      for (let b = 0; b < obsLen; b++) {
        const box = obstacles[b];
        if (box.blocksFlow === false) continue;
        const hx = box.width * 0.5 + 0.14;
        const hz = box.depth * 0.5 + 0.14;
        const crestY = (box.yBase !== undefined ? box.yBase : -0.1) + box.height + 0.08;
        const dx = x - box.x;
        const dz = z - box.z;
        const adx = dx < 0 ? -dx : dx;
        const adz = dz < 0 ? -dz : dz;
        if (adx < hx && adz < hz && y < crestY) {
          const penX = hx - adx;
          const penZ = hz - adz;
          const penY = crestY - y;
          if (penY <= penX && penY <= penZ) {
            y = crestY;
            if (vel[i3 + 1] < 0) vel[i3 + 1] *= bounce;
            vel[i3] *= 0.96;
            vel[i3 + 2] *= 0.96;
          } else if (penX < penZ) {
            x = box.x + (dx >= 0 ? hx : -hx);
            vel[i3] *= bounce;
          } else {
            z = box.z + (dz >= 0 ? hz : -hz);
            vel[i3 + 2] *= bounce;
          }
        }
      }

      pos[i3] = x;
      pos[i3 + 1] = y;
      pos[i3 + 2] = z;
    }
  }

  public collectStats(dt: number, config: SimulationConfig): ParticleSolverStats {
    let pxSum = 0;
    let pySum = 0;
    let pzSum = 0;
    let kinE = 0;
    let potE = 0;
    let maxV = 0;
    let sumV = 0;
    let maxP = 0;
    let hasNaN = this.firstNonFinite !== null;

    const m = this.particleMass;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const vx = this.vel[i3];
      const vy = this.vel[i3 + 1];
      const vz = this.vel[i3 + 2];
      const x = this.pos[i3];
      const y = this.pos[i3 + 1];
      const z = this.pos[i3 + 2];
      if (
        !Number.isFinite(vx) ||
        !Number.isFinite(vy) ||
        !Number.isFinite(vz) ||
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        !Number.isFinite(z)
      ) {
        hasNaN = true;
        continue;
      }
      const v2 = vx * vx + vy * vy + vz * vz;
      const v = Math.sqrt(v2);
      if (v > maxV) maxV = v;
      sumV += v;
      pxSum += m * vx;
      pySum += m * vy;
      pzSum += m * vz;
      kinE += 0.5 * m * v2;
      potE += m * config.gravity * Math.max(0, y);
      const pKpa = this.pressure[i] / 1000;
      if (Number.isFinite(pKpa) && pKpa > maxP) maxP = pKpa;
    }

    const totalMassKg = m * this.count;
    const totalMomentumKgMs = Math.hypot(pxSum, pySum, pzSum);
    const effectiveDt = dt / Math.max(1, this.lastSubstepsUsed);
    const instCfl = (maxV * effectiveDt) / Math.min(this.smoothingH, CELL_SIZE);
    const cflNumber = Math.max(instCfl, this.lastMaxCfl);

    return {
      totalMassKg,
      totalMomentumKgMs,
      kineticEnergyJ: kinE,
      potentialEnergyJ: potE,
      elasticEnergyJ: config.solverMode === 'mpm' ? this.lastElasticEnergyJ : 0,
      maxVelocityMs: maxV,
      avgVelocityMs: sumV / Math.max(1, this.count),
      maxPressureKpa: maxP,
      cflNumber,
      substepsUsed: this.lastSubstepsUsed,
      hasNaN,
      firstNonFinite: this.firstNonFinite,
      memoryBytes: this.getAllocatedBytes(),
    };
  }
}
