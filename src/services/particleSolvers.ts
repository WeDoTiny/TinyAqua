import type { NonFiniteDiagnostic, SimulationConfig, SolverMode } from '../types';
import type { ObstacleBox } from './waterEngine';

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

  // Zero-Collision Direct 3D Cell Grid + Flat CSR Neighbor Arena (Pre-allocated TypedArray Slab)
  private cellHead: Int32Array;
  private cellNext: Int32Array;
  private nbrOffset: Int32Array;
  private nbrIndex: Int32Array;

  private wxBuf: [number, number, number] = [0, 0, 0];
  private wyBuf: [number, number, number] = [0, 0, 0];
  private wzBuf: [number, number, number] = [0, 0, 0];

  constructor(count: number, restDensity: number) {
    this.count = count;
    this.restDensity = restDensity;
    this.particleMass = restDensity * 0.042;

    this.pos = new Float32Array(count * 3);
    this.prevPos = new Float32Array(count * 3);
    this.vel = new Float32Array(count * 3);
    this.velTmp = new Float32Array(count * 3);
    this.acc = new Float32Array(count * 3);
    this.density = new Float32Array(count);
    this.pressure = new Float32Array(count);
    this.lambda = new Float32Array(count);
    this.deltaPos = new Float32Array(count * 3);
    this.affineC = new Float32Array(count * 9);
    this.volRatioJ = new Float32Array(count);
    this.deformationF = new Float32Array(count * 9);
    this.phaseState = new Uint8Array(count);

    this.gridMass = new Float32Array(GRID_CELLS);
    this.gridVx = new Float32Array(GRID_CELLS);
    this.gridVy = new Float32Array(GRID_CELLS);
    this.gridVz = new Float32Array(GRID_CELLS);
    this.gridOldVx = new Float32Array(GRID_CELLS);
    this.gridOldVy = new Float32Array(GRID_CELLS);
    this.gridOldVz = new Float32Array(GRID_CELLS);
    this.gridDiv = new Float32Array(GRID_CELLS);
    this.gridP = new Float32Array(GRID_CELLS);
    this.gridSolid = new Uint8Array(GRID_CELLS);

    this.cellHead = new Int32Array(NBR_GRID_CELLS);
    this.cellNext = new Int32Array(count);
    this.nbrOffset = new Int32Array(count + 1);
    this.nbrIndex = new Int32Array(count * MAX_NBR_PER_PARTICLE);

    this.resetDeformationF();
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
      this.nbrOffset.byteLength +
      this.nbrIndex.byteLength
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

  // Builds a Zero-Collision Direct 3D Cell Grid and compacts all r < h neighbors
  // ONCE per substep into a cache-linear Flat CSR (Compressed Sparse Row) Arena.
  // Eliminates repeated 27-cell pointer-chasing across SPH Density/Force and PBF 3x(Lambda+DeltaPos)+XSPH.
  private buildNeighborArena(): void {
    const n = this.count;
    const h = this.smoothingH;
    const h2 = h * h;
    const invH = 1 / h;
    const pos = this.pos;
    const cellHead = this.cellHead;
    const cellNext = this.cellNext;
    const nbrOffset = this.nbrOffset;
    const nbrIndex = this.nbrIndex;

    cellHead.fill(-1);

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

      const cIdx = (cy * NBR_CELL_Z + cz) * NBR_CELL_X + cx;
      cellNext[i] = cellHead[cIdx];
      cellHead[cIdx] = i;
    }

    let cursor = 0;
    const maxCap = nbrIndex.length;

    for (let i = 0; i < n; i++) {
      nbrOffset[i] = cursor;
      const i3 = i * 3;
      const px = pos[i3];
      const py = pos[i3 + 1];
      const pz = pos[i3 + 2];

      let cx = Math.floor((px + HALF_WORLD) * invH) + 1;
      let cy = Math.floor(py * invH) + 1;
      let cz = Math.floor((pz + HALF_WORLD) * invH) + 1;
      if (cx < 0) cx = 0;
      else if (cx >= NBR_CELL_X) cx = NBR_CELL_X - 1;
      if (cy < 0) cy = 0;
      else if (cy >= NBR_CELL_Y) cy = NBR_CELL_Y - 1;
      if (cz < 0) cz = 0;
      else if (cz >= NBR_CELL_Z) cz = NBR_CELL_Z - 1;

      const x0 = cx > 0 ? cx - 1 : 0;
      const x1 = cx + 1 < NBR_CELL_X ? cx + 1 : NBR_CELL_X - 1;
      const y0 = cy > 0 ? cy - 1 : 0;
      const y1 = cy + 1 < NBR_CELL_Y ? cy + 1 : NBR_CELL_Y - 1;
      const z0 = cz > 0 ? cz - 1 : 0;
      const z1 = cz + 1 < NBR_CELL_Z ? cz + 1 : NBR_CELL_Z - 1;

      const particleLimit = Math.min(maxCap, cursor + MAX_NBR_PER_PARTICLE);

      outer: for (let ny = y0; ny <= y1; ny++) {
        const yOff = ny * NBR_CELL_Z;
        for (let nz = z0; nz <= z1; nz++) {
          const yzOff = (yOff + nz) * NBR_CELL_X;
          for (let nx = x0; nx <= x1; nx++) {
            let j = cellHead[yzOff + nx];
            while (j !== -1) {
              if (j !== i) {
                const j3 = j * 3;
                const rx = px - pos[j3];
                const ry = py - pos[j3 + 1];
                const rz = pz - pos[j3 + 2];
                const r2 = rx * rx + ry * ry + rz * rz;
                if (r2 > 1e-8 && r2 < h2) {
                  nbrIndex[cursor++] = j;
                  if (cursor >= particleLimit) break outer;
                }
              }
              j = cellNext[j];
            }
          }
        }
      }
    }
    nbrOffset[n] = cursor;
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
    const charDx = Math.min(this.smoothingH, CELL_SIZE);

    // Compute current max particle speed (plus elastic wave speed for frozen MPM)
    let maxV2 = 0;
    const vel = this.vel;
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

      // Measure actual post-substep CFL and check all state fields without hiding NaNs
      let stepMaxV2 = 0;
      for (let i = 0; i < this.count; i++) {
        const i3 = i * 3;
        const vx = vel[i3];
        const vy = vel[i3 + 1];
        const vz = vel[i3 + 2];
        if (Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz)) {
          const v2 = vx * vx + vy * vy + vz * vz;
          if (v2 > stepMaxV2) stepMaxV2 = v2;
        }
      }
      const stepCfl = (Math.sqrt(stepMaxV2) * subDt) / charDx;
      if (stepCfl > peakCfl) peakCfl = stepCfl;

      const diag = this.checkAllStateFields(stepIndex);
      if (diag) break;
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
    const density = this.density;
    const pressure = this.pressure;
    const nbrOffset = this.nbrOffset;
    const nbrIndex = this.nbrIndex;

    // 1. Density & Tait Pressure (linear CSR streaming)
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const px = pos[i3];
      const py = pos[i3 + 1];
      const pz = pos[i3 + 2];

      let rho = selfRho;
      const start = nbrOffset[i];
      const end = nbrOffset[i + 1];
      for (let k = start; k < end; k++) {
        const j3 = nbrIndex[k] * 3;
        const rx = px - pos[j3];
        const ry = py - pos[j3 + 1];
        const rz = pz - pos[j3 + 2];
        const r2 = rx * rx + ry * ry + rz * rz;
        if (r2 < h2) {
          const diff = h2 - r2;
          rho += mass * poly6Coeff * diff * diff * diff;
        }
      }

      const rhoClamped = Math.max(rho0 * 0.75, rho);
      density[i] = rhoClamped;
      const ratio = Math.min(1.18, rhoClamped / rho0);
      const r2p = ratio * ratio;
      const r4p = r2p * r2p;
      pressure[i] = Math.max(0, taitB * (r4p * r2p * ratio - 1));
    }

    // 2. Conservative Pressure, Viscosity & Cohesion Forces (linear CSR streaming)
    const windRad = (config.windAngle * Math.PI) / 180;
    const windAx = Math.cos(windRad) * config.windSpeed * 0.08;
    const windAz = Math.sin(windRad) * config.windSpeed * 0.08;
    const baseAy =
      -config.gravity + (config.temperatureC >= 98 ? (config.temperatureC - 95) * 0.45 : 0);

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const px = pos[i3];
      const py = pos[i3 + 1];
      const pz = pos[i3 + 2];
      const vix = vel[i3];
      const viy = vel[i3 + 1];
      const viz = vel[i3 + 2];

      let ax = windAx;
      let ay = baseAy;
      let az = windAz;

      const pi = pressure[i];
      const rhoI = density[i];
      const piOverRhoI2 = pi / (rhoI * rhoI);

      const start = nbrOffset[i];
      const end = nbrOffset[i + 1];
      for (let k = start; k < end; k++) {
        const j = nbrIndex[k];
        const j3 = j * 3;
        const rx = px - pos[j3];
        const ry = py - pos[j3 + 1];
        const rz = pz - pos[j3 + 2];
        const r2 = rx * rx + ry * ry + rz * rz;
        if (r2 > 1e-8 && r2 < h2) {
          const r = Math.sqrt(r2);
          const hMinusR = h - r;
          const invR = 1 / r;
          const rhoJ = density[j];

          // Monaghan conservative pressure acceleration
          const pTerm = piOverRhoI2 + pressure[j] / (rhoJ * rhoJ);
          const aPress = -mass * pTerm * spikyGradCoeff * hMinusR * hMinusR * invR;
          ax += aPress * rx;
          ay += aPress * ry;
          az += aPress * rz;

          // Dimensionally consistent symmetric viscosity acceleration
          const aVisc = (muDyn * mass * viscLapCoeff * hMinusR) / (rhoI * rhoJ);
          ax += aVisc * (vel[j3] - vix);
          ay += aVisc * (vel[j3 + 1] - viy);
          az += aVisc * (vel[j3 + 2] - viz);

          // Surface tension cohesion
          if (gammaSurf > 0.001) {
            const coh = (-gammaSurf * 1.6 * (hMinusR / h)) * invR;
            ax += coh * rx;
            ay += coh * ry;
            az += coh * rz;
          }
        }
      }

      this.acc[i3] = Math.max(-50, Math.min(50, ax));
      this.acc[i3 + 1] = Math.max(-50, Math.min(50, ay));
      this.acc[i3 + 2] = Math.max(-50, Math.min(50, az));
    }

    const iceDamp = config.temperatureC <= 0 ? 0.88 : 0.998;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      vel[i3] = (vel[i3] + this.acc[i3] * dt) * iceDamp;
      vel[i3 + 1] = (vel[i3 + 1] + this.acc[i3 + 1] * dt) * iceDamp;
      vel[i3 + 2] = (vel[i3 + 2] + this.acc[i3 + 2] * dt) * iceDamp;
      pos[i3] += vel[i3] * dt;
      pos[i3 + 1] += vel[i3 + 1] * dt;
      pos[i3 + 2] += vel[i3 + 2] * dt;
    }

    this.enforceBoundaries(sampleTerrain, obstacles, config);
  }

  // Corrected PBF (Macklin & Müller 2013) over Flat CSR Neighbor Arena:
  // - Proper m_j factor in deltaPos Eq. (12)
  // - Exact tensile instability correction s_corr = -k * (W(r)/W(dq))^4 Eq. (13)
  // - Momentum-conserving XSPH viscosity Eq. (17)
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

    // Reference kernel W_poly6(0.2*h, h) for Eq. (13) s_corr
    const dq = 0.2 * h;
    const wDqDiff = h2 - dq * dq;
    const invWDq = 1 / Math.max(1e-12, poly6Coeff * wDqDiff * wDqDiff * wDqDiff);
    const kCorr = 0.0008 + config.surfaceTension * 0.008;

    const pos = this.pos;
    const prevPos = this.prevPos;
    const vel = this.vel;
    const density = this.density;
    const pressure = this.pressure;
    const lambda = this.lambda;
    const deltaPos = this.deltaPos;
    const ayExt =
      -config.gravity + (config.temperatureC >= 98 ? (config.temperatureC - 95) * 0.4 : 0);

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

    // Build Flat CSR Neighbor Arena ONCE for all 3 solver iterations + XSPH
    this.buildNeighborArena();
    const nbrOffset = this.nbrOffset;
    const nbrIndex = this.nbrIndex;

    const pbfIters = n >= 900 ? 2 : 3;
    for (let iter = 0; iter < pbfIters; iter++) {
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        const px = pos[i3];
        const py = pos[i3 + 1];
        const pz = pos[i3 + 2];

        let rho = selfRho;
        let gradIx = 0;
        let gradIy = 0;
        let gradIz = 0;
        let sumGradSq = 0;

        const start = nbrOffset[i];
        const end = nbrOffset[i + 1];
        for (let k = start; k < end; k++) {
          const j3 = nbrIndex[k] * 3;
          const rx = px - pos[j3];
          const ry = py - pos[j3 + 1];
          const rz = pz - pos[j3 + 2];
          const r2 = rx * rx + ry * ry + rz * rz;
          if (r2 > 1e-8 && r2 < h2) {
            const diff = h2 - r2;
            rho += mass * poly6Coeff * diff * diff * diff;
            const r = Math.sqrt(r2);
            const hMinusR = h - r;
            const gMag = (massOverRho0 * spikyGradCoeff * hMinusR * hMinusR) / r;
            const gx = gMag * rx;
            const gy = gMag * ry;
            const gz = gMag * rz;
            gradIx += gx;
            gradIy += gy;
            gradIz += gz;
            sumGradSq += gx * gx + gy * gy + gz * gz;
          }
        }

        density[i] = Math.max(rho0 * 0.5, rho);
        const C = Math.max(0, rho / rho0 - 1);
        sumGradSq += gradIx * gradIx + gradIy * gradIy + gradIz * gradIz;
        lambda[i] = -C / (sumGradSq + epsRelax);
        pressure[i] = Math.max(0, (rho - rho0) * 14);
      }

      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        const px = pos[i3];
        const py = pos[i3 + 1];
        const pz = pos[i3 + 2];
        const lamI = lambda[i];

        let dpx = 0;
        let dpy = 0;
        let dpz = 0;

        const start = nbrOffset[i];
        const end = nbrOffset[i + 1];
        for (let k = start; k < end; k++) {
          const j = nbrIndex[k];
          const j3 = j * 3;
          const rx = px - pos[j3];
          const ry = py - pos[j3 + 1];
          const rz = pz - pos[j3 + 2];
          const r2 = rx * rx + ry * ry + rz * rz;
          if (r2 > 1e-8 && r2 < h2) {
            const r = Math.sqrt(r2);
            const diff = h2 - r2;
            const ratio = poly6Coeff * diff * diff * diff * invWDq;
            const r2Ratio = ratio * ratio;
            const sCorr = -kCorr * r2Ratio * r2Ratio;
            const hMinusR = h - r;
            // Eq. (12) with proper mass factor m_j / rho_0
            const scale =
              (massOverRho0 * (lamI + lambda[j] + sCorr) * spikyGradCoeff * hMinusR * hMinusR) / r;
            dpx += scale * rx;
            dpy += scale * ry;
            dpz += scale * rz;
          }
        }

        deltaPos[i3] = Math.max(-0.1, Math.min(0.1, dpx));
        deltaPos[i3 + 1] = Math.max(-0.1, Math.min(0.1, dpy));
        deltaPos[i3 + 2] = Math.max(-0.1, Math.min(0.1, dpz));
      }

      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        pos[i3] += deltaPos[i3];
        pos[i3 + 1] += deltaPos[i3 + 1];
        pos[i3 + 2] += deltaPos[i3 + 2];
      }

      this.enforceBoundaries(sampleTerrain, obstacles, config);
    }

    const invDt = 1 / dt;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      vel[i3] = (pos[i3] - prevPos[i3]) * invDt;
      vel[i3 + 1] = (pos[i3 + 1] - prevPos[i3 + 1]) * invDt;
      vel[i3 + 2] = (pos[i3 + 2] - prevPos[i3 + 2]) * invDt;
    }

    // Eq. (17) Momentum-conserving XSPH viscosity (reusing Flat CSR Neighbor Arena)
    const cXsph = Math.min(0.25, config.viscosity * (config.temperatureC <= 0 ? 4.0 : 1.2));
    if (cXsph > 0.001) {
      const velTmp = this.velTmp;
      velTmp.set(vel);
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        const px = pos[i3];
        const py = pos[i3 + 1];
        const pz = pos[i3 + 2];
        const vix = vel[i3];
        const viy = vel[i3 + 1];
        const viz = vel[i3 + 2];
        let dvx = 0;
        let dvy = 0;
        let dvz = 0;
        const start = nbrOffset[i];
        const end = nbrOffset[i + 1];
        for (let k = start; k < end; k++) {
          const j = nbrIndex[k];
          const j3 = j * 3;
          const rx = px - pos[j3];
          const ry = py - pos[j3 + 1];
          const rz = pz - pos[j3 + 2];
          const r2 = rx * rx + ry * ry + rz * rz;
          if (r2 < h2) {
            const diff = h2 - r2;
            const w = (mass / density[j]) * poly6Coeff * diff * diff * diff;
            dvx += w * (vel[j3] - vix);
            dvy += w * (vel[j3 + 1] - viy);
            dvz += w * (vel[j3 + 2] - viz);
          }
        }
        velTmp[i3] += cXsph * dvx;
        velTmp[i3 + 1] += cXsph * dvy;
        velTmp[i3 + 2] += cXsph * dvz;
      }
      vel.set(velTmp);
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
    this.gridSolid.fill(0);
    for (let y = 0; y < GRID_Y; y++) {
      const wy = (y - GRID_PAD) * CELL_SIZE;
      for (let z = 0; z < GRID_Z; z++) {
        const wz = (z - GRID_PAD) * CELL_SIZE - HALF_WORLD;
        for (let x = 0; x < GRID_X; x++) {
          const gi = (y * GRID_Z + z) * GRID_X + x;
          if (
            x < GRID_PAD ||
            x > GRID_X - 1 - GRID_PAD ||
            z < GRID_PAD ||
            z > GRID_Z - 1 - GRID_PAD ||
            y < GRID_PAD
          ) {
            this.gridSolid[gi] = 1;
            continue;
          }
          const wx = (x - GRID_PAD) * CELL_SIZE - HALF_WORLD;
          if (wy < sampleTerrain(wx, wz)) {
            this.gridSolid[gi] = 1;
            continue;
          }
          for (let b = 0; b < obstacles.length; b++) {
            const box = obstacles[b];
            if (box.blocksFlow === false) continue;
            if (
              Math.abs(wx - box.x) < box.width * 0.5 &&
              Math.abs(wz - box.z) < box.depth * 0.5 &&
              wy < box.height
            ) {
              this.gridSolid[gi] = 1;
              break;
            }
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
  // full empty-node clearing (incl. gridOldV), Neumann pressure BC, and divergence residual tracking.
  private stepGridHybrid(
    dt: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
    variant: 'flip' | 'apic',
  ): void {
    const n = this.count;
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
    const SLICE = GRID_X * GRID_Z;

    gridMass.fill(0);
    gridVx.fill(0);
    gridVy.fill(0);
    gridVz.fill(0);
    this.markSolidGridCells(sampleTerrain, obstacles);

    // 1. P2G with ghost-padded Quadratic B-Spline stencil (fx, fy, fz strictly in [0.5, 1.5])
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
            const gi = yzBase + dx;
            const m = this.particleMass * w;
            gridMass[gi] += m;

            let vpx = this.vel[i3];
            let vpy = this.vel[i3 + 1];
            let vpz = this.vel[i3 + 2];

            if (variant === 'apic') {
              const dpx = (bx + dx - gxF) * CELL_SIZE;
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

            gridVx[gi] += m * vpx;
            gridVy[gi] += m * vpy;
            gridVz[gi] += m * vpz;
          }
        }
      }
    }

    const windRad = (config.windAngle * Math.PI) / 180;
    const windAx = Math.cos(windRad) * config.windSpeed * 0.06;
    const windAz = Math.sin(windRad) * config.windSpeed * 0.06;

    // 2. Normalize + external forces + COMPLETE clearing of empty & solid nodes (incl. gridOldV)
    for (let gi = 0; gi < GRID_CELLS; gi++) {
      const m = gridMass[gi];
      if (gridSolid[gi] || m <= 1e-6) {
        gridVx[gi] = 0;
        gridVy[gi] = 0;
        gridVz[gi] = 0;
        gridOldVx[gi] = 0;
        gridOldVy[gi] = 0;
        gridOldVz[gi] = 0;
        continue;
      }
      const invM = 1 / m;
      const vx = gridVx[gi] * invM;
      const vy = gridVy[gi] * invM;
      const vz = gridVz[gi] * invM;
      gridOldVx[gi] = vx;
      gridOldVy[gi] = vy;
      gridOldVz[gi] = vz;

      gridVx[gi] = vx + windAx * dt;
      gridVy[gi] = vy - config.gravity * dt;
      gridVz[gi] = vz + windAz * dt;
    }

    this.applyFreeSlipWallBC();

    // 3. Divergence-Free Pressure Projection with Neumann solid wall BC & Dirichlet p=0 air BC
    gridP.fill(0);
    gridDiv.fill(0);
    const invTwoCell = 0.5 / CELL_SIZE;
    let divBeforeSq = 0;
    let activeFluidNodes = 0;

    for (let y = GRID_PAD; y <= GRID_Y - 1 - GRID_PAD; y++) {
      const yOff = y * SLICE;
      for (let z = GRID_PAD; z <= GRID_Z - 1 - GRID_PAD; z++) {
        const yzOff = yOff + z * GRID_X;
        for (let x = GRID_PAD; x <= GRID_X - 1 - GRID_PAD; x++) {
          const gi = yzOff + x;
          if (gridSolid[gi] || gridMass[gi] <= 1e-6) continue;
          const vR = gridSolid[gi + 1] ? 0 : gridVx[gi + 1];
          const vL = gridSolid[gi - 1] ? 0 : gridVx[gi - 1];
          const vU = gridSolid[gi + SLICE] ? 0 : gridVy[gi + SLICE];
          const vD = gridSolid[gi - SLICE] ? 0 : gridVy[gi - SLICE];
          const vF = gridSolid[gi + GRID_X] ? 0 : gridVz[gi + GRID_X];
          const vB = gridSolid[gi - GRID_X] ? 0 : gridVz[gi - GRID_X];
          const div = (vR - vL + vU - vD + vF - vB) * invTwoCell;
          gridDiv[gi] = div;
          divBeforeSq += div * div;
          activeFluidNodes++;
        }
      }
    }
    this.lastDivergenceBeforeL2 =
      activeFluidNodes > 0 ? Math.sqrt(divBeforeSq / activeFluidNodes) : 0;

    const scaleP = (config.waterDensity * CELL_SIZE * CELL_SIZE) / Math.max(1e-4, dt);
    const omega = 1.35;
    for (let iter = 0; iter < 10; iter++) {
      for (let y = GRID_PAD; y <= GRID_Y - 1 - GRID_PAD; y++) {
        const yOff = y * SLICE;
        for (let z = GRID_PAD; z <= GRID_Z - 1 - GRID_PAD; z++) {
          const yzOff = yOff + z * GRID_X;
          for (let x = GRID_PAD; x <= GRID_X - 1 - GRID_PAD; x++) {
            const gi = yzOff + x;
            if (gridSolid[gi] || gridMass[gi] <= 1e-6) continue;
            let diag = 0;
            let sumP = 0;
            if (!gridSolid[gi + 1]) {
              diag++;
              sumP += gridP[gi + 1];
            }
            if (!gridSolid[gi - 1]) {
              diag++;
              sumP += gridP[gi - 1];
            }
            if (!gridSolid[gi + SLICE]) {
              diag++;
              sumP += gridP[gi + SLICE];
            }
            if (!gridSolid[gi - SLICE]) {
              diag++;
              sumP += gridP[gi - SLICE];
            }
            if (!gridSolid[gi + GRID_X]) {
              diag++;
              sumP += gridP[gi + GRID_X];
            }
            if (!gridSolid[gi - GRID_X]) {
              diag++;
              sumP += gridP[gi - GRID_X];
            }
            if (diag === 0) continue;
            const pTarget = (sumP - gridDiv[gi] * scaleP) / diag;
            gridP[gi] += omega * (pTarget - gridP[gi]);
          }
        }
      }
    }

    const gradCoeff = dt / (2 * CELL_SIZE * config.waterDensity);
    for (let y = GRID_PAD; y <= GRID_Y - 1 - GRID_PAD; y++) {
      const yOff = y * SLICE;
      for (let z = GRID_PAD; z <= GRID_Z - 1 - GRID_PAD; z++) {
        const yzOff = yOff + z * GRID_X;
        for (let x = GRID_PAD; x <= GRID_X - 1 - GRID_PAD; x++) {
          const gi = yzOff + x;
          if (gridSolid[gi] || gridMass[gi] <= 1e-6) continue;
          const pC = gridP[gi];
          const pR = gridSolid[gi + 1] ? pC : gridP[gi + 1];
          const pL = gridSolid[gi - 1] ? pC : gridP[gi - 1];
          const pU = gridSolid[gi + SLICE] ? pC : gridP[gi + SLICE];
          const pD = gridSolid[gi - SLICE] ? pC : gridP[gi - SLICE];
          const pF = gridSolid[gi + GRID_X] ? pC : gridP[gi + GRID_X];
          const pB = gridSolid[gi - GRID_X] ? pC : gridP[gi - GRID_X];
          gridVx[gi] -= gradCoeff * (pR - pL);
          gridVy[gi] -= gradCoeff * (pU - pD);
          gridVz[gi] -= gradCoeff * (pF - pB);
        }
      }
    }

    this.applyFreeSlipWallBC();

    // Measure post-projection divergence residual
    let divAfterSq = 0;
    for (let y = GRID_PAD; y <= GRID_Y - 1 - GRID_PAD; y++) {
      const yOff = y * SLICE;
      for (let z = GRID_PAD; z <= GRID_Z - 1 - GRID_PAD; z++) {
        const yzOff = yOff + z * GRID_X;
        for (let x = GRID_PAD; x <= GRID_X - 1 - GRID_PAD; x++) {
          const gi = yzOff + x;
          if (gridSolid[gi] || gridMass[gi] <= 1e-6) continue;
          const vR = gridSolid[gi + 1] ? 0 : gridVx[gi + 1];
          const vL = gridSolid[gi - 1] ? 0 : gridVx[gi - 1];
          const vU = gridSolid[gi + SLICE] ? 0 : gridVy[gi + SLICE];
          const vD = gridSolid[gi - SLICE] ? 0 : gridVy[gi - SLICE];
          const vF = gridSolid[gi + GRID_X] ? 0 : gridVz[gi + GRID_X];
          const vB = gridSolid[gi - GRID_X] ? 0 : gridVz[gi - GRID_X];
          const div = (vR - vL + vU - vD + vF - vB) * invTwoCell;
          divAfterSq += div * div;
        }
      }
    }
    this.lastDivergenceAfterL2 =
      activeFluidNodes > 0 ? Math.sqrt(divAfterSq / activeFluidNodes) : 0;

    // 4. G2P with exact Quadratic B-Spline APIC affine matrix C_p (D_p^{-1} = 4/dx^2)
    const flipAlpha = 0.95;
    const invD = 4 / (CELL_SIZE * CELL_SIZE);
    const damp = Math.exp(
      -config.viscosity * (config.temperatureC <= 0 ? 4.0 : 0.35) * dt * 60,
    );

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
      let dVx = 0;
      let dVy = 0;
      let dVz = 0;
      let pSample = 0;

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
            const gi = this.gridIndex(bx + dx, by + dy, bz + dz);
            const gvx = this.gridVx[gi];
            const gvy = this.gridVy[gi];
            const gvz = this.gridVz[gi];

            picX += w * gvx;
            picY += w * gvy;
            picZ += w * gvz;
            dVx += w * (gvx - this.gridOldVx[gi]);
            dVy += w * (gvy - this.gridOldVy[gi]);
            dVz += w * (gvz - this.gridOldVz[gi]);
            pSample += w * Math.abs(this.gridP[gi]);

            if (variant === 'apic') {
              const dpx = (bx + dx - gxF) * CELL_SIZE;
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

      if (variant === 'flip') {
        this.vel[i3] = ((1 - flipAlpha) * picX + flipAlpha * (this.vel[i3] + dVx)) * damp;
        this.vel[i3 + 1] =
          ((1 - flipAlpha) * picY + flipAlpha * (this.vel[i3 + 1] + dVy)) * damp;
        this.vel[i3 + 2] =
          ((1 - flipAlpha) * picZ + flipAlpha * (this.vel[i3 + 2] + dVz)) * damp;
      } else {
        this.vel[i3] = picX * damp;
        this.vel[i3 + 1] = picY * damp;
        this.vel[i3 + 2] = picZ * damp;
      }

      this.pressure[i] = pSample;
      this.pos[i3] += this.vel[i3] * dt;
      this.pos[i3 + 1] += this.vel[i3 + 1] * dt;
      this.pos[i3 + 2] += this.vel[i3 + 2] * dt;
    }

    this.enforceBoundaries(sampleTerrain, obstacles, config);
  }

  // Corrected MLS-MPM (Hu et al. 2018):
  // - Ghost-padded 3-node Quadratic B-Splines with exact D_p^{-1} = 4/dx^2
  // - Liquid (T > 0°C): Weakly compressible Newtonian fluid (J_p EOS + CFL-safe viscous stress)
  // - Ice (T <= 0°C): Frame-indifferent Neo-Hookean elastoplastic solid with stored 3x3 F_p
  //   Kirchhoff stress tau = mu_e*(F*F^T - I) + lambda_e*ln(J_F)*I and elastic energy Psi(F).
  private stepMPM(
    dt: number,
    config: SimulationConfig,
    sampleTerrain: (x: number, z: number) => number,
    obstacles: ObstacleBox[],
  ): void {
    const n = this.count;
    this.gridMass.fill(0);
    this.gridVx.fill(0);
    this.gridVy.fill(0);
    this.gridVz.fill(0);
    this.markSolidGridCells(sampleTerrain, obstacles);

    const bulkK = 480.0;
    const isFrozen = config.temperatureC <= 0;
    // Numerically CFL-scaled Neo-Hookean ice stiffness (E_eff ~ 900..1200 Pa at dx=0.5 m)
    // so elastic shear wave speed c_e ~ 1.3..1.8 m/s remains strictly CFL-stable.
    const youngE = 900.0 + Math.abs(config.temperatureC) * 25.0;
    const poissonNu = 0.3;
    const muIce = youngE / (2 * (1 + poissonNu));
    const lambdaIce = (youngE * poissonNu) / ((1 + poissonNu) * (1 - 2 * poissonNu));
    const muViscLiquid = Math.min(2.0, config.viscosity * 8.0);
    const pVol = this.particleMass / config.waterDensity;
    const invD = 4 / (CELL_SIZE * CELL_SIZE);
    const stressScale = -dt * pVol * invD;
    let totalElasticEnergy = 0;

    // 1. MLS-MPM P2G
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

      let s00: number;
      let s11: number;
      let s22: number;
      let s01: number;
      let s02: number;
      let s12: number;

      if (isFrozen) {
        // Exact Neo-Hookean Kirchhoff stress tau = mu*(F*F^T - I) + lambda*ln(J_F)*I
        const f00 = this.deformationF[i9];
        const f01 = this.deformationF[i9 + 1];
        const f02 = this.deformationF[i9 + 2];
        const f10 = this.deformationF[i9 + 3];
        const f11 = this.deformationF[i9 + 4];
        const f12 = this.deformationF[i9 + 5];
        const f20 = this.deformationF[i9 + 6];
        const f21 = this.deformationF[i9 + 7];
        const f22 = this.deformationF[i9 + 8];

        const detF =
          f00 * (f11 * f22 - f12 * f21) -
          f01 * (f10 * f22 - f12 * f20) +
          f02 * (f10 * f21 - f11 * f20);
        const jClamped = Math.max(0.65, Math.min(1.45, detF));
        const lnJ = Math.log(jClamped);

        // Left Cauchy-Green tensor B = F * F^T (symmetric)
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
        this.pressure[i] = Math.max(0, -(s00 + s11 + s22) / 3);
      } else {
        // Weakly compressible Newtonian liquid
        const J = Math.max(0.55, Math.min(1.45, this.volRatioJ[i]));
        const pressurePa = -bulkK * (J - 1);
        this.pressure[i] = Math.max(0, pressurePa);

        const c00 = this.affineC[i9];
        const c11 = this.affineC[i9 + 4];
        const c22 = this.affineC[i9 + 8];
        const tr3 = (c00 + c11 + c22) / 3;
        const d01 = 0.5 * (this.affineC[i9 + 1] + this.affineC[i9 + 3]);
        const d02 = 0.5 * (this.affineC[i9 + 2] + this.affineC[i9 + 6]);
        const d12 = 0.5 * (this.affineC[i9 + 5] + this.affineC[i9 + 7]);

        s00 = -pressurePa + 2 * muViscLiquid * (c00 - tr3);
        s11 = -pressurePa + 2 * muViscLiquid * (c11 - tr3);
        s22 = -pressurePa + 2 * muViscLiquid * (c22 - tr3);
        s01 = 2 * muViscLiquid * d01;
        s02 = 2 * muViscLiquid * d02;
        s12 = 2 * muViscLiquid * d12;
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

            const m = this.particleMass * w;
            this.gridMass[gi] += m;

            const affX =
              this.vel[i3] +
              this.affineC[i9] * dpx +
              this.affineC[i9 + 1] * dpy +
              this.affineC[i9 + 2] * dpz;
            const affY =
              this.vel[i3 + 1] +
              this.affineC[i9 + 3] * dpx +
              this.affineC[i9 + 4] * dpy +
              this.affineC[i9 + 5] * dpz;
            const affZ =
              this.vel[i3 + 2] +
              this.affineC[i9 + 6] * dpx +
              this.affineC[i9 + 7] * dpy +
              this.affineC[i9 + 8] * dpz;

            const fx = s00 * dpx + s01 * dpy + s02 * dpz;
            const fy = s01 * dpx + s11 * dpy + s12 * dpz;
            const fz = s02 * dpx + s12 * dpy + s22 * dpz;

            this.gridVx[gi] += m * affX + w * stressScale * fx;
            this.gridVy[gi] += m * affY + w * stressScale * fy;
            this.gridVz[gi] += m * affZ + w * stressScale * fz;
          }
        }
      }
    }

    this.lastElasticEnergyJ = totalElasticEnergy;

    // 2. Grid velocity update with solid boundaries
    for (let gi = 0; gi < GRID_CELLS; gi++) {
      const m = this.gridMass[gi];
      if (this.gridSolid[gi] || m <= 1e-6) {
        this.gridVx[gi] = 0;
        this.gridVy[gi] = 0;
        this.gridVz[gi] = 0;
        continue;
      }
      const invM = 1 / m;
      this.gridVx[gi] = this.gridVx[gi] * invM;
      this.gridVy[gi] = this.gridVy[gi] * invM - config.gravity * dt;
      this.gridVz[gi] = this.gridVz[gi] * invM;
    }
    this.applyFreeSlipWallBC();

    // 3. G2P Transfer + F_p / J_p update
    const damp = Math.exp(-config.viscosity * 0.25 * dt * 60);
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

      let nvx = 0;
      let nvy = 0;
      let nvz = 0;
      for (let k = 0; k < 9; k++) this.affineC[i9 + k] = 0;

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

            nvx += w * gvx;
            nvy += w * gvy;
            nvz += w * gvz;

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

      this.vel[i3] = nvx * damp;
      this.vel[i3 + 1] = nvy * damp;
      this.vel[i3 + 2] = nvz * damp;

      if (isFrozen) {
        // Update elastic deformation gradient F^{n+1} = (I + dt * C_p) * F^n
        const a00 = 1 + dt * this.affineC[i9];
        const a01 = dt * this.affineC[i9 + 1];
        const a02 = dt * this.affineC[i9 + 2];
        const a10 = dt * this.affineC[i9 + 3];
        const a11 = 1 + dt * this.affineC[i9 + 4];
        const a12 = dt * this.affineC[i9 + 5];
        const a20 = dt * this.affineC[i9 + 6];
        const a21 = dt * this.affineC[i9 + 7];
        const a22 = 1 + dt * this.affineC[i9 + 8];

        const f00 = this.deformationF[i9];
        const f01 = this.deformationF[i9 + 1];
        const f02 = this.deformationF[i9 + 2];
        const f10 = this.deformationF[i9 + 3];
        const f11 = this.deformationF[i9 + 4];
        const f12 = this.deformationF[i9 + 5];
        const f20 = this.deformationF[i9 + 6];
        const f21 = this.deformationF[i9 + 7];
        const f22 = this.deformationF[i9 + 8];

        let n00 = a00 * f00 + a01 * f10 + a02 * f20;
        let n01 = a00 * f01 + a01 * f11 + a02 * f21;
        let n02 = a00 * f02 + a01 * f12 + a02 * f22;
        let n10 = a10 * f00 + a11 * f10 + a12 * f20;
        let n11 = a10 * f01 + a11 * f11 + a12 * f21;
        let n12 = a10 * f02 + a11 * f12 + a12 * f22;
        let n20 = a20 * f00 + a21 * f10 + a22 * f20;
        let n21 = a20 * f01 + a21 * f11 + a22 * f21;
        let n22 = a20 * f02 + a21 * f12 + a22 * f22;

        // Plasticity / fracture yield cap on ||F - I||_F to prevent extreme distortion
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
          n00 = 1 + d00 * s;
          n01 *= s;
          n02 *= s;
          n10 *= s;
          n11 = 1 + d11 * s;
          n12 *= s;
          n20 *= s;
          n21 *= s;
          n22 = 1 + d22 * s;
        }

        this.deformationF[i9] = n00;
        this.deformationF[i9 + 1] = n01;
        this.deformationF[i9 + 2] = n02;
        this.deformationF[i9 + 3] = n10;
        this.deformationF[i9 + 4] = n11;
        this.deformationF[i9 + 5] = n12;
        this.deformationF[i9 + 6] = n20;
        this.deformationF[i9 + 7] = n21;
        this.deformationF[i9 + 8] = n22;
      } else {
        const traceC = this.affineC[i9] + this.affineC[i9 + 4] + this.affineC[i9 + 8];
        this.volRatioJ[i] = Math.max(
          0.55,
          Math.min(1.45, this.volRatioJ[i] * (1 + dt * traceC)),
        );
      }

      this.pos[i3] += this.vel[i3] * dt;
      this.pos[i3 + 1] += this.vel[i3 + 1] * dt;
      this.pos[i3 + 2] += this.vel[i3 + 2] * dt;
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

    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      let x = this.pos[i3];
      let y = this.pos[i3 + 1];
      let z = this.pos[i3 + 2];

      if (x < -bound) {
        x = -bound;
        this.vel[i3] *= bounce;
        if (capillaryPull > 0) this.vel[i3 + 1] += capillaryPull;
      } else if (x > bound) {
        x = bound;
        this.vel[i3] *= bounce;
        if (capillaryPull > 0) this.vel[i3 + 1] += capillaryPull;
      }
      if (z < -bound) {
        z = -bound;
        this.vel[i3 + 2] *= bounce;
      } else if (z > bound) {
        z = bound;
        this.vel[i3 + 2] *= bounce;
      }

      const bedY = sampleTerrain(x, z) + 0.12;
      if (y < bedY) {
        y = bedY;
        if (this.vel[i3 + 1] < 0) this.vel[i3 + 1] *= bounce;
        this.vel[i3] *= 0.96;
        this.vel[i3 + 2] *= 0.96;
      } else if (y > 4.2) {
        y = 4.2;
        this.vel[i3 + 1] *= bounce;
      }

      for (let b = 0; b < obstacles.length; b++) {
        const box = obstacles[b];
        if (box.blocksFlow === false) continue;
        const hx = box.width * 0.5 + 0.14;
        const hz = box.depth * 0.5 + 0.14;
        const dx = x - box.x;
        const dz = z - box.z;
        if (Math.abs(dx) < hx && Math.abs(dz) < hz && y < box.height) {
          if (hx - Math.abs(dx) < hz - Math.abs(dz)) {
            x = box.x + Math.sign(dx || 1) * hx;
            this.vel[i3] *= bounce;
          } else {
            z = box.z + Math.sign(dz || 1) * hz;
            this.vel[i3 + 2] *= bounce;
          }
        }
      }

      this.pos[i3] = x;
      this.pos[i3 + 1] = y;
      this.pos[i3 + 2] = z;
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
