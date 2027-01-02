import { EXPERIMENT_PRESETS } from '../constants';
import { ParticleFluidSolver } from './particleSolvers';
import { WasmSweSlab } from './wasmSweKernel';
import {
  computeGridHydrodynamicImpact,
  computePointHydrodynamicImpact,
} from './hydrodynamicImpact';
import { computeMolecularDensityState } from './molecularDensity';
import type {
  AnalyticalReference,
  ConservationMetrics,
  CustomScenario,
  NonFiniteDiagnostic,
  ObstacleLayout,
  ProbeData,
  SimulationConfig,
  SolverMode,
  TelemetrySample,
  VoxelStats,
} from '../types';

export const WORLD_SIZE = 10;
export const MAX_PARTICLES = 640;
export const MAX_DEBRIS = 48;

export const VOXEL_X = 16;
export const VOXEL_Y = 8;
export const VOXEL_Z = 16;
export const VOXEL_COUNT = VOXEL_X * VOXEL_Y * VOXEL_Z;
const CHUNK_DIM = 4;

// Voxel material states: 0=Air, 1=Rock, 2=DrySoil, 3=SaturatedSoil, 4=Water, 5=Ice

export type FloatingBody = {
  id: string;
  label: string;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  rotX: number;
  rotZ: number;
  size: number;
  densityMultiplier: number;
  submergence: number;
  buoyancyForceN: number;
  gravityForceN: number;
  color: string;
};

export type ObstacleBox = {
  id?: number;
  x: number;
  z: number;
  width: number;
  depth: number;
  height: number;
  yBase?: number;
  blocksFlow?: boolean;
  kind?: 'concrete' | 'bridge_deck' | 'bridge_pier' | 'railing' | 'steel_gate';
  hp?: number;
  maxHp?: number;
  stress?: number;
  destroyed?: boolean;
};

export function getObstacleCrestY(box: ObstacleBox): number {
  const yBase = box.yBase !== undefined ? box.yBase : -0.1;
  return yBase + box.height;
}

export type DebrisChunk = {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  vRotX: number;
  vRotY: number;
  vRotZ: number;
  sx: number;
  sy: number;
  sz: number;
  kind: 'concrete' | 'bridge_deck' | 'steel_gate';
};

export function isParticleSolver(mode: SolverMode): boolean {
  return (
    mode === 'sph' ||
    mode === 'pbf' ||
    mode === 'flip' ||
    mode === 'apic' ||
    mode === 'mpm'
  );
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function computeRleBytes(arr: Uint8Array): number {
  if (arr.length === 0) return 0;
  let runs = 1;
  let runLen = 1;
  let prev = arr[0];
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] === prev && runLen < 255) {
      runLen++;
    } else {
      runs++;
      prev = arr[i];
      runLen = 1;
    }
  }
  return runs * 2;
}

export class WaterEngine {
  public n: number;
  public dx: number;
  public time = 0;
  public timeDebtSec = 0;
  public lastIntegratedDt = 0;
  public maxCflObserved = 0;
  public firstNonFinite: NonFiniteDiagnostic | null = null;
  public stepCount = 0;
  public lastSubstepsUsed = 1;
  public terrainVersion = 1;
  public obstaclesVersion = 1;
  public voxelsVersion = 1;
  public tiltX = 0;
  public tiltZ = 0;

  private wasmSlab!: WasmSweSlab;
  public terrain!: Float32Array;
  public initialTerrain!: Float32Array;
  public water!: Float32Array;
  public groundwater!: Float32Array;
  public groundwaterTmp!: Float32Array;
  public fluxL!: Float32Array;
  public fluxR!: Float32Array;
  public fluxT!: Float32Array;
  public fluxB!: Float32Array;
  public velX!: Float32Array;
  public velZ!: Float32Array;
  public vorticity!: Float32Array;
  public sediment!: Float32Array;
  public sedimentTmp!: Float32Array;
  public ice!: Float32Array;
  public obstacle!: Uint8Array;
  public obstacleTop!: Float32Array;
  private effBed!: Float32Array;
  private eta!: Float32Array;
  private hasObstacles = false;
  private hasSediment = false;
  private cflGuardFactor = 1.0;

  // Dynamic 3D Voxel World with bidirectional material states
  public voxels: Uint8Array;
  private prevVoxels: Uint8Array;
  private lastDirtyChunkBytesPerSec = 0;

  public particleSolver: ParticleFluidSolver;
  public obstacleBoxes: ObstacleBox[] = [];
  public bodies: FloatingBody[] = [];

  public pPos: Float32Array;
  public pVel: Float32Array;
  public pLife: Float32Array;
  public pMaxLife: Float32Array;
  public pKind: Uint8Array;
  private pCursor = 0;

  private rng: () => number;
  private hasIce = false;
  private lastEvaporationLs = 0;
  private evaporatedMassKg = 0;
  private initialMassKg = 1;
  private initialDamHeight = 1.4;
  private lastDt = 1 / 60;
  private destructionAccumSec = 0;
  private voxelAccumSec = 0;
  private erosionAccumSec = 0;
  private erosionPhase = 0;
  private erosionStageDt = 0;
  private gwAccumSec = 0;

  private allocateGridSlab(n: number): void {
    const len = n * n;
    const slab = new WasmSweSlab(n);
    this.wasmSlab = slab;
    this.terrain = slab.terrain;
    this.initialTerrain = new Float32Array(len);
    this.water = slab.water;
    this.groundwater = slab.groundwater;
    this.groundwaterTmp = new Float32Array(0);
    // fluxR & fluxB alias the signed Arakawa-C face-flux views (qx, qz) directly inside WASM linear memory
    this.fluxL = new Float32Array(len);
    this.fluxR = slab.qx;
    this.fluxT = new Float32Array(len);
    this.fluxB = slab.qz;
    this.velX = slab.velX;
    this.velZ = slab.velZ;
    this.vorticity = slab.vorticity;
    this.sediment = slab.sediment;
    this.sedimentTmp = slab.sedimentTmp;
    this.ice = slab.ice;
    this.obstacle = slab.obstacle;
    this.obstacleTop = slab.obstacleTop;
    this.effBed = slab.effBed;
    this.eta = slab.eta;
  }

  constructor(config: SimulationConfig) {
    this.n = config.gridSize;
    this.dx = WORLD_SIZE / (this.n - 1);
    this.rng = mulberry32(config.seed);

    this.allocateGridSlab(this.n);

    this.voxels = new Uint8Array(VOXEL_COUNT);
    this.prevVoxels = new Uint8Array(VOXEL_COUNT);

    this.particleSolver = new ParticleFluidSolver(
      config.particleCount,
      config.waterDensity,
    );

    this.pPos = new Float32Array(MAX_PARTICLES * 3);
    this.pVel = new Float32Array(MAX_PARTICLES * 3);
    this.pLife = new Float32Array(MAX_PARTICLES);
    this.pMaxLife = new Float32Array(MAX_PARTICLES);
    this.pKind = new Uint8Array(MAX_PARTICLES);

    this.reset(config);
  }

  public reset(config: SimulationConfig): void {
    if (this.n !== config.gridSize) {
      this.n = config.gridSize;
      this.dx = WORLD_SIZE / (this.n - 1);
      this.allocateGridSlab(this.n);
    }

    if (this.particleSolver.count !== config.particleCount) {
      this.particleSolver = new ParticleFluidSolver(
        config.particleCount,
        config.waterDensity,
      );
    }

    this.time = 0;
    this.timeDebtSec = 0;
    this.lastIntegratedDt = 0;
    this.maxCflObserved = 0;
    this.firstNonFinite = null;
    this.destructionAccumSec = 0;
    this.voxelAccumSec = 0;
    this.erosionAccumSec = 0;
    this.erosionPhase = 0;
    this.erosionStageDt = 0;
    this.gwAccumSec = 0;
    this.stepCount = 0;
    this.lastSubstepsUsed = 1;
    this.hasSediment = false;
    this.cflGuardFactor = 1.0;
    this.rng = mulberry32(config.seed);
    this.fluxL.fill(0);
    this.fluxR.fill(0);
    this.fluxT.fill(0);
    this.fluxB.fill(0);
    this.velX.fill(0);
    this.velZ.fill(0);
    this.vorticity.fill(0);
    this.sediment.fill(0);
    this.groundwater.fill(0);
    this.ice.fill(0);
    this.hasIce = config.temperatureC < 0;
    this.pLife.fill(0);
    this.lastEvaporationLs = 0;
    this.evaporatedMassKg = 0;

    const preset =
      EXPERIMENT_PRESETS.find((p) => p.id === config.presetId) ??
      EXPERIMENT_PRESETS[0];

    const n = this.n;
    for (let z = 0; z < n; z++) {
      const nz = (z / (n - 1)) * 2 - 1;
      for (let x = 0; x < n; x++) {
        const nx = (x / (n - 1)) * 2 - 1;
        const idx = z * n + x;
        let b = 0;

        if (preset.terrainType === 'flat_reference') {
          b = 0.05;
        } else if (preset.terrainType === 'dam_valley') {
          const valley = Math.pow(Math.abs(nz), 1.8) * 1.05;
          const slope = (1 - nx) * 0.22;
          const ridge = Math.sin(nx * 4.5) * Math.cos(nz * 3.5) * 0.06;
          b = valley + slope + ridge;
        } else if (preset.terrainType === 'tsunami_coast') {
          const coastSlope = Math.max(0, (nx + 0.1) * 1.15);
          b = 0.05 + coastSlope + Math.sin(nz * 5.0) * 0.05 * Math.max(0, nx);
        } else if (preset.terrainType === 'river') {
          const meander = Math.sin(nx * 2.6) * 0.36;
          const distFromChannel = Math.abs(nz - meander);
          const channel = Math.min(1.2, Math.pow(distFromChannel * 1.7, 1.55));
          const slope = (1 - nx) * 0.45;
          b = channel + slope + Math.sin(nx * 9 + nz * 7) * 0.03;
        } else if (preset.terrainType === 'thermal_caldera') {
          const r = Math.hypot(nx, nz);
          b = Math.pow(r, 2.2) * 1.1 + Math.exp(-r * r * 14) * 0.2;
        } else {
          const edge = Math.max(0, Math.max(Math.abs(nx), Math.abs(nz)) - 0.85) * 2.0;
          b = 0.1 + edge + Math.sin(nx * 3.0) * 0.04;
        }

        this.terrain[idx] = b;
        this.initialTerrain[idx] = b;

        let h = Math.max(0, preset.initialWaterLevel - b);
        if (preset.damBreak && nx < -0.18) {
          h = Math.max(h, 1.65 - b);
        }
        if (preset.tsunamiPulse && nx < -0.55) {
          const pulse = Math.max(0, Math.cos(((nx + 0.78) / 0.25) * Math.PI * 0.5));
          h += pulse * 1.15;
          const vx0 = 2.6 * pulse;
          this.velX[idx] = vx0;
          this.fluxR[idx] = vx0 * h * this.dx;
        }
        this.water[idx] = h;

        if (config.temperatureC < 0 && h > 0.05) {
          this.ice[idx] = Math.min(0.28, Math.abs(config.temperatureC) * 0.012);
        }
      }
    }

    this.initialDamHeight = preset.damBreak ? 1.4 : preset.initialWaterLevel;
    this.applyObstacles(config.obstacleLayout);
    this.initFloatingBodies();

    this.particleSolver.initFromScenario(
      (wx, wz) => this.sampleTerrainHeight(wx, wz),
      config,
      Boolean(preset.damBreak),
      this.rng,
    );

    this.tiltX = 0;
    this.tiltZ = 0;
    this.terrainVersion++;
    this.syncVoxelsBidirectional(1 / 60);
    this.initialMassKg = this.computeTotalMassKg(config);
  }

  public getDamBreakReference(): { xDam: number; h0: number; elapsedSec: number } {
    return {
      xDam: -0.18 * (WORLD_SIZE * 0.5),
      h0: Math.max(0.25, this.initialDamHeight),
      elapsedSec: this.time,
    };
  }

  public getEffectiveBed(idx: number): number {
    if (this.obstacle[idx]) {
      const top = this.obstacleTop[idx];
      const b = this.terrain[idx];
      return top > b ? top : b;
    }
    return this.terrain[idx];
  }

  public sampleTerrainHeight(worldX: number, worldZ: number): number {
    const idx = this.worldToIndex(worldX, worldZ);
    return this.terrain[idx];
  }

  public applyObstacles(layout: ObstacleLayout): void {
    this.obstacle.fill(0);
    this.obstacleTop.fill(0);
    this.obstacleBoxes = [];
    const n = this.n;

    if (layout === 'bridge') {
      // 3D Arch/Pier Bridge: water flows realistically UNDER the roadway deck and AROUND the 3 piers
      this.obstacleBoxes.push(
        { x: 0.0, z: -3.2, width: 1.05, depth: 0.85, height: 1.55, kind: 'bridge_pier', blocksFlow: true },
        { x: 0.0, z: 0.0, width: 1.05, depth: 0.9, height: 1.55, kind: 'bridge_pier', blocksFlow: true },
        { x: 0.0, z: 3.2, width: 1.05, depth: 0.85, height: 1.55, kind: 'bridge_pier', blocksFlow: true },
        // Elevated bridge roadway deck (does NOT block water underneath!)
        { x: 0.0, z: 0.0, width: 1.75, depth: 10.0, yBase: 1.48, height: 0.24, kind: 'bridge_deck', blocksFlow: false },
        // Bridge side parapets / guardrails
        { x: -0.82, z: 0.0, width: 0.12, depth: 10.0, yBase: 1.72, height: 0.24, kind: 'railing', blocksFlow: false },
        { x: 0.82, z: 0.0, width: 0.12, depth: 10.0, yBase: 1.72, height: 0.24, kind: 'railing', blocksFlow: false },
      );
    } else if (layout === 'dam') {
      this.obstacleBoxes.push(
        { x: -0.6, z: -2.8, width: 0.55, depth: 3.4, height: 1.55, kind: 'concrete', blocksFlow: true },
        { x: -0.6, z: 2.8, width: 0.55, depth: 3.4, height: 1.55, kind: 'concrete', blocksFlow: true },
      );
    } else if (layout === 'sluice') {
      // Hydraulic Sluice & Venturi Weir Canal
      this.obstacleBoxes.push(
        { x: -1.8, z: -2.8, width: 3.2, depth: 0.5, height: 1.45, kind: 'concrete', blocksFlow: true },
        { x: -1.8, z: 2.8, width: 3.2, depth: 0.5, height: 1.45, kind: 'concrete', blocksFlow: true },
        { x: 0.2, z: -3.2, width: 0.55, depth: 3.6, height: 1.62, kind: 'concrete', blocksFlow: true },
        { x: 0.2, z: 3.2, width: 0.55, depth: 3.6, height: 1.62, kind: 'concrete', blocksFlow: true },
        // Elevated steel sluice gate gantry beam over the narrow spillway
        { x: 0.2, z: 0.0, width: 0.48, depth: 3.2, yBase: 1.52, height: 0.32, kind: 'steel_gate', blocksFlow: false },
      );
    } else if (layout === 'harbor') {
      // Coastal Harbor Breakwater & Protected Inner Basin
      this.obstacleBoxes.push(
        { x: -0.8, z: -2.0, width: 0.65, depth: 5.8, height: 1.4, kind: 'concrete', blocksFlow: true },
        { x: 1.5, z: 0.85, width: 4.2, depth: 0.65, height: 1.4, kind: 'concrete', blocksFlow: true },
        { x: 2.2, z: -2.2, width: 0.65, depth: 2.2, height: 1.35, kind: 'bridge_pier', blocksFlow: true },
      );
    } else if (layout === 'pillars') {
      this.obstacleBoxes.push(
        { x: -1.4, z: -1.3, width: 0.75, depth: 0.75, height: 1.45, kind: 'bridge_pier', blocksFlow: true },
        { x: -1.4, z: 1.3, width: 0.75, depth: 0.75, height: 1.45, kind: 'bridge_pier', blocksFlow: true },
        { x: 1.5, z: 0.0, width: 0.85, depth: 0.85, height: 1.45, kind: 'bridge_pier', blocksFlow: true },
      );
    } else if (layout === 'channel') {
      this.obstacleBoxes.push(
        { x: -1.2, z: -1.6, width: 0.65, depth: 1.3, height: 1.4, kind: 'concrete', blocksFlow: true },
        { x: 0.4, z: 1.2, width: 0.65, depth: 1.4, height: 1.4, kind: 'concrete', blocksFlow: true },
        { x: 2.0, z: -1.1, width: 0.65, depth: 1.3, height: 1.4, kind: 'concrete', blocksFlow: true },
      );
    }

    for (const box of this.obstacleBoxes) {
      if (box.blocksFlow === false) continue;
      const minX = box.x - box.width * 0.5;
      const maxX = box.x + box.width * 0.5;
      const minZ = box.z - box.depth * 0.5;
      const maxZ = box.z + box.depth * 0.5;
      const crestY = getObstacleCrestY(box);

      for (let z = 0; z < n; z++) {
        const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
        if (wz < minZ || wz > maxZ) continue;
        for (let x = 0; x < n; x++) {
          const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
          if (wx >= minX && wx <= maxX) {
            const idx = z * n + x;
            const prevBed = this.getEffectiveBed(idx);
            const prevSurf = prevBed + this.water[idx];
            this.obstacle[idx] = 1;
            if (crestY > this.obstacleTop[idx]) {
              this.obstacleTop[idx] = crestY;
            }
            const nextBed = this.getEffectiveBed(idx);
            this.water[idx] = Math.max(0, prevSurf - nextBed);
          }
        }
      }
    }
    this.obstaclesVersion++;
  }

  private initFloatingBodies(): void {
    this.bodies = [
      {
        id: 'wood',
        label: 'Holzkiste',
        x: 0.9,
        y: 1.1,
        z: -0.6,
        vx: 0,
        vy: 0,
        vz: 0,
        rotX: 0,
        rotZ: 0,
        size: 0.6,
        densityMultiplier: 0.85,
        submergence: 0.5,
        buoyancyForceN: 0,
        gravityForceN: 0,
        color: '#d97706',
      },
      {
        id: 'buoy',
        label: 'Messboje',
        x: 2.1,
        y: 1.1,
        z: 0.9,
        vx: 0,
        vy: 0,
        vz: 0,
        rotX: 0,
        rotZ: 0,
        size: 0.52,
        densityMultiplier: 1.0,
        submergence: 0.5,
        buoyancyForceN: 0,
        gravityForceN: 0,
        color: '#ef4444',
      },
      {
        id: 'ice',
        label: 'Eisblock',
        x: -1.6,
        y: 1.1,
        z: 0.3,
        vx: 0,
        vy: 0,
        vz: 0,
        rotX: 0,
        rotZ: 0,
        size: 0.56,
        densityMultiplier: 1.35,
        submergence: 0.7,
        buoyancyForceN: 0,
        gravityForceN: 0,
        color: '#bae6fd',
      },
    ];
  }

  public applyImpulse(
    worldX: number,
    worldZ: number,
    strength = 0.65,
    radius = 0.95,
    solverMode: SolverMode = 'swe',
  ): void {
    if (isParticleSolver(solverMode)) {
      this.particleSolver.applyImpulse(worldX, worldZ, strength, radius);
      return;
    }
    const n = this.n;
    for (let z = 1; z < n - 1; z++) {
      const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
      const dz = wz - worldZ;
      if (Math.abs(dz) > radius) continue;
      for (let x = 1; x < n - 1; x++) {
        const idx = z * n + x;
        if (this.obstacle[idx] && this.water[idx] < 0.01) continue;
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        const dx = wx - worldX;
        const dist = Math.hypot(dx, dz);
        if (dist < radius) {
          const falloff = Math.cos((dist / radius) * Math.PI * 0.5);
          this.water[idx] = Math.max(0, this.water[idx] + strength * falloff * 0.32);
          if (dist > 0.02) {
            this.velX[idx] += (dx / dist) * strength * falloff * 1.4;
            this.velZ[idx] += (dz / dist) * strength * falloff * 1.4;
          }
        }
      }
    }
  }

  public modifyWaterBrush(
    worldX: number,
    worldZ: number,
    deltaHeight: number,
    radius = 1.05,
    solverMode: SolverMode = 'swe',
    config?: SimulationConfig,
  ): void {
    if (isParticleSolver(solverMode)) {
      const ps = this.particleSolver;
      const bedY = this.sampleTerrainHeight(worldX, worldZ);
      let moved = 0;
      const maxMove = Math.max(8, Math.floor(ps.count * 0.05));
      for (let i = 0; i < ps.count; i++) {
        const i3 = i * 3;
        if (deltaHeight > 0) {
          if (moved < maxMove && i % 4 === (this.stepCount & 3)) {
            const ang = this.rng() * Math.PI * 2;
            const r = this.rng() * radius * 0.45;
            ps.pos[i3] = worldX + Math.cos(ang) * r;
            ps.pos[i3 + 1] = bedY + 1.35 + this.rng() * 0.45;
            ps.pos[i3 + 2] = worldZ + Math.sin(ang) * r;
            ps.vel[i3] = (this.rng() - 0.5) * 0.4;
            ps.vel[i3 + 1] = -1.8;
            ps.vel[i3 + 2] = (this.rng() - 0.5) * 0.4;
            moved++;
          }
        } else {
          const dx = ps.pos[i3] - worldX;
          const dz = ps.pos[i3 + 2] - worldZ;
          const d2 = dx * dx + dz * dz;
          if (d2 < radius * radius) {
            const dist = Math.max(0.05, Math.sqrt(d2));
            ps.vel[i3] += (dx / dist) * 4.5;
            ps.vel[i3 + 2] += (dz / dist) * 4.5;
          }
        }
      }
      return;
    }

    const n = this.n;
    const r2Max = radius * radius;
    for (let z = 1; z < n - 1; z++) {
      const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
      const dz = wz - worldZ;
      if (Math.abs(dz) > radius) continue;
      for (let x = 1; x < n - 1; x++) {
        const idx = z * n + x;
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        const dx = wx - worldX;
        const d2 = dx * dx + dz * dz;
        if (d2 < r2Max) {
          const dist = Math.sqrt(d2);
          const falloff = Math.cos((dist / radius) * Math.PI * 0.5);
          if (deltaHeight > 0) {
            this.water[idx] = Math.min(2.6, this.water[idx] + deltaHeight * falloff);
          } else {
            const remove = Math.abs(deltaHeight) * falloff;
            const nextH = Math.max(0, this.water[idx] - remove);
            this.water[idx] = nextH;
            if (nextH < 0.005) {
              this.velX[idx] = 0;
              this.velZ[idx] = 0;
              this.ice[idx] = Math.max(0, this.ice[idx] - remove);
            }
          }
        }
      }
    }
    if (config) {
      this.initialMassKg = this.computeTotalMassKg(config);
    }
  }

  public adjustGlobalWaterLevel(deltaHeight: number, config: SimulationConfig): void {
    const len = this.n * this.n;
    if (deltaHeight <= -10) {
      this.water.fill(0);
      this.ice.fill(0);
      this.velX.fill(0);
      this.velZ.fill(0);
      this.fluxL.fill(0);
      this.fluxR.fill(0);
      this.fluxT.fill(0);
      this.fluxB.fill(0);
      this.vorticity.fill(0);
    } else {
      for (let i = 0; i < len; i++) {
        if (deltaHeight > 0) {
          if (this.obstacle[i] && this.water[i] <= 0.001) continue;
          this.water[i] = Math.min(2.6, this.water[i] + deltaHeight);
        } else {
          const nextH = Math.max(0, this.water[i] + deltaHeight);
          this.water[i] = nextH;
          if (nextH < 0.005) {
            this.velX[i] = 0;
            this.velZ[i] = 0;
            this.ice[i] = Math.max(0, this.ice[i] + deltaHeight);
          }
        }
      }
    }
    this.initialMassKg = this.computeTotalMassKg(config);
  }

  public sculptTerrain(
    worldX: number,
    worldZ: number,
    delta = 0.18,
    radius = 1.0,
  ): void {
    const n = this.n;
    for (let z = 1; z < n - 1; z++) {
      const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
      const dz = wz - worldZ;
      if (Math.abs(dz) > radius) continue;
      for (let x = 1; x < n - 1; x++) {
        const idx = z * n + x;
        if (this.obstacle[idx]) continue;
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        const dist = Math.hypot(wx - worldX, dz);
        if (dist < radius) {
          const w = Math.cos((dist / radius) * Math.PI * 0.5);
          this.terrain[idx] = Math.max(-0.4, Math.min(2.4, this.terrain[idx] + delta * w));
        }
      }
    }
    this.terrainVersion++;
  }

  public setTilt(tiltX: number, tiltZ: number): void {
    this.tiltX = Math.max(-0.32, Math.min(0.32, tiltX));
    this.tiltZ = Math.max(-0.32, Math.min(0.32, tiltZ));
  }

  public breachObstacleAt(
    worldX: number,
    worldZ: number,
    radius = 1.25,
  ): boolean {
    const n = this.n;
    let breachedAny = false;
    for (let z = 1; z < n - 1; z++) {
      const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
      const dz = wz - worldZ;
      if (Math.abs(dz) > radius) continue;
      for (let x = 1; x < n - 1; x++) {
        const idx = z * n + x;
        if (!this.obstacle[idx]) continue;
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        if (Math.hypot(wx - worldX, dz) <= radius) {
          this.obstacle[idx] = 0;
          this.obstacleTop[idx] = 0;
          breachedAny = true;
          this.velX[idx] += (this.rng() - 0.5) * 0.8;
          this.velZ[idx] += (this.rng() - 0.5) * 0.8;
        }
      }
    }

    const nextBoxes: ObstacleBox[] = [];
    for (let i = 0; i < this.obstacleBoxes.length; i++) {
      const box = this.obstacleBoxes[i];
      const dx = Math.max(0, Math.abs(worldX - box.x) - box.width * 0.5);
      const dz = Math.max(0, Math.abs(worldZ - box.z) - box.depth * 0.5);
      if (Math.hypot(dx, dz) <= radius * 0.85) {
        breachedAny = true;
        const yBase = box.yBase ?? 0.2;
        for (let k = 0; k < 10; k++) {
          this.spawnParticle(
            box.x + (this.rng() - 0.5) * Math.min(1.6, box.width),
            yBase + this.rng() * box.height,
            box.z + (this.rng() - 0.5) * Math.min(1.6, box.depth),
            (this.rng() - 0.5) * 2.4,
            1.4 + this.rng() * 2.2,
            (this.rng() - 0.5) * 2.4,
            0.9 + this.rng() * 0.6,
            1,
          );
        }
      } else {
        nextBoxes.push(box);
      }
    }

    if (breachedAny) {
      this.obstacleBoxes = nextBoxes;
      this.obstaclesVersion++;
      this.voxelsVersion++;
    }
    return breachedAny;
  }

  public applyHeightmap(
    heightmap: Float32Array,
    srcSize: number,
    config: SimulationConfig,
    waterFillLevel = 0.55,
  ): void {
    const n = this.n;
    this.obstacle.fill(0);
    this.obstacleTop.fill(0);
    this.obstacleBoxes = [];
    this.fluxL.fill(0);
    this.fluxR.fill(0);
    this.fluxT.fill(0);
    this.fluxB.fill(0);
    this.velX.fill(0);
    this.velZ.fill(0);
    this.vorticity.fill(0);
    this.sediment.fill(0);
    this.ice.fill(0);
    this.hasIce = false;

    let minH = Infinity;
    let maxH = -Infinity;
    for (let z = 0; z < n; z++) {
      const sz = Math.min(srcSize - 1, Math.round((z / Math.max(1, n - 1)) * (srcSize - 1)));
      for (let x = 0; x < n; x++) {
        const sx = Math.min(srcSize - 1, Math.round((x / Math.max(1, n - 1)) * (srcSize - 1)));
        const h = heightmap[sz * srcSize + sx];
        const idx = z * n + x;
        this.terrain[idx] = h;
        this.initialTerrain[idx] = h;
        if (h < minH) minH = h;
        if (h > maxH) maxH = h;
      }
    }

    const targetSurface = minH + Math.max(0.28, (maxH - minH) * waterFillLevel);
    for (let i = 0; i < n * n; i++) {
      this.water[i] = Math.max(0, Math.min(2.2, targetSurface - this.terrain[i]));
      this.groundwater[i] = 0.08;
    }

    this.initialMassKg = this.computeTotalMassKg(config);
    this.terrainVersion++;
    this.obstaclesVersion++;
    this.syncVoxelsBidirectional(this.lastDt);
  }

  public applyObstacleMask(
    mask: Uint8Array,
    srcSize: number,
    config: SimulationConfig,
    wallHeight = 1.45,
  ): number {
    const n = this.n;
    this.obstacle.fill(0);
    this.obstacleTop.fill(0);
    this.obstacleBoxes = [];
    this.fluxL.fill(0);
    this.fluxR.fill(0);
    this.fluxT.fill(0);
    this.fluxB.fill(0);

    for (let i = 0; i < n * n; i++) {
      this.terrain[i] = 0.12;
      this.initialTerrain[i] = 0.12;
    }

    const maskCrestY = 0.08 + wallHeight;
    for (let z = 1; z < n - 1; z++) {
      const sz = Math.min(srcSize - 1, Math.round((z / Math.max(1, n - 1)) * (srcSize - 1)));
      for (let x = 1; x < n - 1; x++) {
        const sx = Math.min(srcSize - 1, Math.round((x / Math.max(1, n - 1)) * (srcSize - 1)));
        const idx = z * n + x;
        if (mask[sz * srcSize + sx]) {
          this.obstacle[idx] = 1;
          this.obstacleTop[idx] = maskCrestY;
          this.water[idx] = 0;
          this.velX[idx] = 0;
          this.velZ[idx] = 0;
        } else {
          this.water[idx] = Math.max(this.water[idx], 0.42);
        }
      }
    }

    const boxes: ObstacleBox[] = [];
    const cellW = WORLD_SIZE / (n - 1);
    const step = n > 64 ? 2 : 1;
    for (let z = 1; z < n - 1 && boxes.length < 160; z += step) {
      let runStart = -1;
      for (let x = 1; x <= n - 1; x++) {
        const solid = x < n - 1 && this.obstacle[z * n + x] === 1;
        if (solid && runStart < 0) {
          runStart = x;
        } else if (!solid && runStart >= 0) {
          const runLen = x - runStart;
          const midX = ((runStart + x - 1) * 0.5 / (n - 1) - 0.5) * WORLD_SIZE;
          const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
          boxes.push({
            x: midX,
            z: wz,
            width: Math.max(cellW * 1.05, runLen * cellW * 1.04),
            depth: cellW * step * 1.08,
            height: wallHeight,
            yBase: 0.08,
            kind: 'concrete',
          });
          runStart = -1;
          if (boxes.length >= 160) break;
        }
      }
    }

    this.obstacleBoxes = boxes;
    this.initialMassKg = this.computeTotalMassKg(config);
    this.terrainVersion++;
    this.obstaclesVersion++;
    this.syncVoxelsBidirectional(this.lastDt);
    return boxes.length;
  }

  public applyHandWake(
    worldX: number,
    worldZ: number,
    vx: number,
    vz: number,
    gesture: 'stir' | 'pinch' | 'fist',
    solverMode: SolverMode,
    config: SimulationConfig,
  ): void {
    const clampedX = Math.max(-WORLD_SIZE * 0.46, Math.min(WORLD_SIZE * 0.46, worldX));
    const clampedZ = Math.max(-WORLD_SIZE * 0.46, Math.min(WORLD_SIZE * 0.46, worldZ));

    if (gesture === 'pinch') {
      this.modifyWaterBrush(clampedX, clampedZ, 0.14, 1.05, solverMode, config);
      return;
    }

    if (gesture === 'fist') {
      this.breachObstacleAt(clampedX, clampedZ, 1.2);
      this.applyImpulse(clampedX, clampedZ, 1.15, 1.15, solverMode);
      return;
    }

    if (isParticleSolver(solverMode)) {
      this.particleSolver.applyImpulse(clampedX, clampedZ, 0.75, 1.1);
      return;
    }

    const n = this.n;
    const radius = 1.1;
    const pushX = Math.max(-2.6, Math.min(2.6, vx));
    const pushZ = Math.max(-2.6, Math.min(2.6, vz));
    const speed = Math.hypot(pushX, pushZ);
    if (speed < 0.08) return;

    for (let z = 1; z < n - 1; z++) {
      const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
      const dz = wz - clampedZ;
      if (Math.abs(dz) > radius) continue;
      for (let x = 1; x < n - 1; x++) {
        const idx = z * n + x;
        if (this.water[idx] < 0.02) continue;
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        const dist = Math.hypot(wx - clampedX, dz);
        if (dist < radius) {
          const w = Math.cos((dist / radius) * Math.PI * 0.5);
          const h = this.water[idx];
          this.velX[idx] = Math.max(-4.5, Math.min(4.5, this.velX[idx] + pushX * w * 0.35));
          this.velZ[idx] = Math.max(-4.5, Math.min(4.5, this.velZ[idx] + pushZ * w * 0.35));
          this.fluxR[idx] += pushX * w * h * this.dx * 0.28;
          this.fluxB[idx] += pushZ * w * h * this.dx * 0.28;
        }
      }
    }
  }

  public editVoxelColumn(worldX: number, worldZ: number, placeSolid: boolean): void {
    const vx = Math.max(
      0,
      Math.min(VOXEL_X - 1, Math.floor(((worldX + WORLD_SIZE * 0.5) / WORLD_SIZE) * VOXEL_X)),
    );
    const vz = Math.max(
      0,
      Math.min(VOXEL_Z - 1, Math.floor(((worldZ + WORLD_SIZE * 0.5) / WORLD_SIZE) * VOXEL_Z)),
    );
    const cellW = WORLD_SIZE / VOXEL_X;
    const cx = (vx + 0.5) * cellW - WORLD_SIZE * 0.5;
    const cz = (vz + 0.5) * cellW - WORLD_SIZE * 0.5;
    this.sculptTerrain(cx, cz, placeSolid ? 0.42 : -0.42, cellW * 0.95);
    this.syncVoxelsBidirectional(this.lastDt);
  }

  public triggerFloodWave(solverMode: SolverMode = 'swe'): void {
    if (isParticleSolver(solverMode)) {
      this.particleSolver.triggerFloodSurge();
      return;
    }
    const n = this.n;
    for (let z = 1; z < n - 1; z++) {
      for (let x = 1; x < Math.floor(n * 0.24); x++) {
        const idx = z * n + x;
        if (!this.obstacle[idx]) {
          this.water[idx] = Math.min(2.6, this.water[idx] + 0.85);
          this.velX[idx] += 2.2;
          this.fluxR[idx] += 2.2 * this.water[idx] * this.dx;
        }
      }
    }
  }

  private spawnParticle(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    maxLife: number,
    kind: number,
  ): void {
    const i = this.pCursor;
    this.pCursor = (this.pCursor + 1) % MAX_PARTICLES;
    const i3 = i * 3;
    this.pPos[i3] = x;
    this.pPos[i3 + 1] = y;
    this.pPos[i3 + 2] = z;
    this.pVel[i3] = vx;
    this.pVel[i3 + 1] = vy;
    this.pVel[i3 + 2] = vz;
    this.pLife[i] = maxLife;
    this.pMaxLife[i] = maxLife;
    this.pKind[i] = kind;
  }

  public checkSweNonFinite(stepNum: number): NonFiniteDiagnostic | null {
    const fields: Array<[string, Float32Array]> = [
      ['water', this.water],
      ['velX', this.velX],
      ['velZ', this.velZ],
      ['terrain', this.terrain],
      ['groundwater', this.groundwater],
      ['ice', this.ice],
      ['sediment', this.sediment],
      ['fluxL', this.fluxL],
      ['fluxR', this.fluxR],
      ['fluxT', this.fluxT],
      ['fluxB', this.fluxB],
      ['vorticity', this.vorticity],
    ];
    for (let f = 0; f < fields.length; f++) {
      const arr = fields[f][1];
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (!Number.isFinite(v)) {
          const hit: NonFiniteDiagnostic = { step: stepNum, field: fields[f][0], index: i, value: v };
          if (!this.firstNonFinite) this.firstNonFinite = hit;
          return hit;
        }
      }
    }
    return null;
  }

  public step(
    dtRaw: number,
    config: SimulationConfig,
    options?: { enforceRealtimeBudget?: boolean },
  ): number {
    const t0 = performance.now();
    const enforceRealtimeBudget = options?.enforceRealtimeBudget ?? true;
    const budgetMs = enforceRealtimeBudget ? 10.0 : 0; // 10 ms is a soft target, never falsified
    const dtRequested = Math.max(0, Math.min(0.05, dtRaw));
    if (dtRequested <= 1e-9) {
      this.lastIntegratedDt = 0;
      return performance.now() - t0;
    }

    this.timeDebtSec += dtRequested;
    if (enforceRealtimeBudget && this.timeDebtSec > 0.25) {
      // Bound runaway debt only in interactive UI mode after tab suspension
      this.timeDebtSec = 0.25;
    }

    const nextStepNum = this.stepCount + 1;
    let integratedDt = 0;

    if (isParticleSolver(config.solverMode)) {
      const res = this.particleSolver.step(
        config.solverMode,
        this.timeDebtSec,
        config,
        (wx, wz) => this.sampleTerrainHeight(wx, wz),
        this.obstacleBoxes,
        this.tiltX,
        this.tiltZ,
        nextStepNum,
        budgetMs,
        { data: this.terrain, n: this.n, version: this.terrainVersion },
      );
      integratedDt = res.integratedDt;
      this.timeDebtSec = Math.max(0, this.timeDebtSec - integratedDt);
      this.lastSubstepsUsed = res.substepsUsed;
      if (res.maxCfl > this.maxCflObserved) this.maxCflObserved = res.maxCfl;
      if (res.firstNonFinite && !this.firstNonFinite) {
        this.firstNonFinite = res.firstNonFinite;
      }
      this.time += integratedDt;
      this.projectParticlesToSurfaceHint();
    } else if (config.solverMode === 'gerstner') {
      integratedDt = this.timeDebtSec;
      this.timeDebtSec = 0;
      this.lastSubstepsUsed = 1;
      this.time += integratedDt;
      this.stepGerstner(integratedDt, config);
    } else {
      // Compiled WASM Staggered Arakawa-C SWE Kernel on zero-copy shared linear memory
      const slab = this.wasmSlab;
      const out = slab.outParams;
      slab.prePass();

      const maxH = out[0];
      const maxV2 = out[1];
      const preNonFinite = out[2] > 0.5;
      this.hasObstacles = out[3] > 0.5;

      if (preNonFinite) {
        this.checkSweNonFinite(nextStepNum);
      }

      const targetCfl = 0.47;
      const cWave0 = Math.sqrt(config.gravity * maxH);
      const charSpeed = Math.max(
        (Math.sqrt(maxV2) + cWave0) * this.cflGuardFactor,
        1.35 * cWave0 * this.cflGuardFactor,
      );
      const rawCfl = (charSpeed * this.timeDebtSec) / this.dx;
      const substeps = config.adaptiveCfl
        ? Math.max(1, Math.min(16, Math.ceil(rawCfl / targetCfl)))
        : 1;
      const subDt = this.timeDebtSec / substeps;

      // Precompute substep-invariant physical coefficients once
      const dx = this.dx;
      const g = config.gravity;
      // Molecular density increases intermolecular viscosity & cohesive packing stiffness
      const densityRatio = Math.max(0.65, Math.min(1.5, config.waterDensity / 1000));
      const tempViscFactor = Math.max(0.36, Math.min(2.0, 1.38 - config.temperatureC * 0.014));
      const molViscBoost = Math.pow(densityRatio, 1.15);
      const baseDamping = Math.exp(-config.viscosity * tempViscFactor * molViscBoost * 5.0 * subDt);
      const manningN2 = 0.00055 * (0.6 + config.viscosity * 18) * (0.85 + 0.15 * densityRatio);
      const gDtManning = g * subDt * manningN2;
      const windRad = (config.windAngle * Math.PI) / 180;
      // Lighter water responds more easily to wind shear (1 / densityRatio)
      const windHeadScale = (0.0009 * dx) / Math.max(0.7, densityRatio);
      const windFx = Math.cos(windRad) * config.windSpeed * windHeadScale + Math.sin(this.tiltX) * dx;
      const windFz = Math.sin(windRad) * config.windSpeed * windHeadScale + Math.sin(this.tiltZ) * dx;
      // Capillary head coefficient bounded by explicit biharmonic stability limit
      const capCoeff = Math.min(
        0.025,
        ((config.surfaceTension / Math.max(100, config.waterDensity * Math.max(0.5, g))) / (dx * dx)) *
          2.0,
      );
      let actualSubsteps = 0;
      let peakSubCfl = 0;
      // Stagger capillary pass on even frames (2x capped coeff) so Ultra 96x96 stays strictly < 1.0 ms
      const runCapThisFrame = capCoeff > 1e-6 && ((nextStepNum & 1) === 0 || this.n <= 64);
      const frameCapCoeff = runCapThisFrame
        ? Math.min(0.025, capCoeff * substeps * (this.n > 64 ? 2.0 : 1.0))
        : 0;
      for (let s = 0; s < substeps; s++) {
        if (budgetMs > 0 && s > 0 && performance.now() - t0 >= budgetMs) break;

        if (config.inflowRate > 0.001) {
          this.applySweInflow(subDt, config.inflowRate);
        }

        slab.stepSweSubstep(
          subDt,
          dx,
          g,
          baseDamping,
          gDtManning,
          windFx,
          windFz,
          s === substeps - 1 ? frameCapCoeff : 0,
          this.hasIce,
        );
        actualSubsteps++;

        const stepCfl =
          ((Math.sqrt(out[1]) + Math.sqrt(g * out[0])) * subDt) / dx;
        if (stepCfl > peakSubCfl) peakSubCfl = stepCfl;
        if (stepCfl > this.maxCflObserved) this.maxCflObserved = stepCfl;

        if (out[2] > 0.5) {
          const diag = this.checkSweNonFinite(nextStepNum);
          if (diag) break;
        }
      }

      if (peakSubCfl > 0.48) {
        this.cflGuardFactor = Math.min(1.85, this.cflGuardFactor * 1.15);
      } else if (peakSubCfl < 0.40 && this.cflGuardFactor > 1.0) {
        this.cflGuardFactor = Math.max(1.0, this.cflGuardFactor * 0.95);
      }

      integratedDt = actualSubsteps * subDt;
      this.timeDebtSec = Math.max(0, this.timeDebtSec - integratedDt);
      this.lastSubstepsUsed = actualSubsteps;
      this.time += integratedDt;

      // Coupled physical processes advance by the EXACT elapsed integratedDt in compiled WASM
      if (integratedDt > 0) {
        // Conservative wet-face Lax diffusion (staggered when Ultra runs >=3 substeps to stay < 1 ms)
        if (this.n <= 64 || actualSubsteps < 3 || (nextStepNum & 1) === 0) {
          const laxScale = this.n > 64 && actualSubsteps >= 3 ? 1.6 : 1.0;
          slab.stepLaxDiffusion(Math.min(0.11, 0.06 * laxScale * (integratedDt / 0.0167)));
        }

        // Geomorphic erosion (erosion/dep -> talus -> advection) & subsurface Darcy groundwater
        // run on staggered phases so vorticity executes every frame (~0.005ms SIMD128) and
        // no single frame accumulates multiple scalar passes.
        let ranErosion = false;
        let erosionMask = 0;
        let eDt = integratedDt;
        if (config.erosionRate > 0.005) {
          if (this.erosionPhase === 0) {
            this.erosionAccumSec += integratedDt;
            if (this.erosionAccumSec >= 0.1) {
              this.erosionStageDt = this.erosionAccumSec;
              this.erosionAccumSec = 0;
              erosionMask = 1; // Erosion & deposition
              eDt = this.erosionStageDt;
              this.erosionPhase = 1;
              ranErosion = true;
            }
          } else if (this.erosionPhase === 1) {
            erosionMask = 2; // Mass-conserving talus slumping
            eDt = this.erosionStageDt;
            this.erosionPhase = this.hasSediment ? 2 : 0;
            ranErosion = true;
          } else {
            erosionMask = 4; // Sediment semi-Lagrangian advection
            eDt = this.erosionStageDt;
            this.erosionPhase = 0;
            ranErosion = true;
          }
        } else {
          this.erosionPhase = 0;
        }

        if (ranErosion) {
          this.hasSediment = slab.stepVortErosion(
            dx,
            eDt,
            config.turbulenceStrength,
            config.erosionRate * 0.032,
            config.erosionRate * 0.024,
            config.sedimentCapacity * 0.14,
            0.72 * dx,
            Math.min(0.25, config.erosionRate * 0.4 * eDt) * 0.5,
            erosionMask,
            this.hasSediment,
          );
        } else {
          slab.stepVortErosion(
            dx,
            integratedDt,
            config.turbulenceStrength,
            0,
            0,
            0,
            0.72 * dx,
            0,
            0,
            this.hasSediment,
          );
        }

        if (config.inflowRate > 0.35) {
          this.applySweRainfall(integratedDt, config.inflowRate);
        }

        if (config.permeabilityKs > 0.0001) {
          this.gwAccumSec += integratedDt;
          if (!ranErosion && actualSubsteps <= 3 && this.gwAccumSec >= 0.1) {
            const gDt = this.gwAccumSec;
            this.gwAccumSec = 0;
            slab.stepGroundwater(dx, gDt, config.permeabilityKs, this.hasObstacles);
          }
        }
        this.stepPhaseTransition(integratedDt, config);
      }
    }

    this.lastIntegratedDt = integratedDt;
    this.lastDt = integratedDt > 0 ? integratedDt : dtRequested;
    this.stepCount = nextStepNum;

    if (integratedDt > 0) {
      if (config.buoyancyEnabled) {
        this.stepBuoyancy(integratedDt, config);
      }

      if (config.destructionEnabled && this.obstacleBoxes.length > 0) {
        this.destructionAccumSec += integratedDt;
        if (this.destructionAccumSec >= 0.08) {
          this.stepHydraulicDestruction(this.destructionAccumSec, config);
          this.destructionAccumSec = 0;
        }
      }

      if (
        !isParticleSolver(config.solverMode) &&
        (config.showParticles || config.temperatureC >= 86)
      ) {
        this.stepVisualParticles(integratedDt, config);
      }

      if (config.voxelMode) {
        this.voxelAccumSec += integratedDt;
        if (this.voxelAccumSec >= 0.05) {
          this.syncVoxelsBidirectional(this.voxelAccumSec);
          this.voxelAccumSec = 0;
        }
      }
    }

    return performance.now() - t0;
  }

  private stepHydraulicDestruction(dt: number, config: SimulationConfig): void {
    const rho = config.waterDensity;
    const g = config.gravity;
    const pad = Math.max(0.32, this.dx * 1.4);
    const aeratedC = 75 + Math.max(0, (rho - 900) * 0.08);

    for (let i = 0; i < this.obstacleBoxes.length; i++) {
      const box = this.obstacleBoxes[i];
      // Elevated roadway decks & railings do not experience direct hydrostatic head
      if (box.kind === 'bridge_deck' || box.kind === 'railing') continue;

      const idxL = this.worldToIndex(box.x - box.width * 0.5 - pad, box.z);
      const idxR = this.worldToIndex(box.x + box.width * 0.5 + pad, box.z);
      const idxT = this.worldToIndex(box.x, box.z - box.depth * 0.5 - pad);
      const idxB = this.worldToIndex(box.x, box.z + box.depth * 0.5 + pad);

      // Real hydrodynamic wall-impact pressure: hydrostatic + ram stagnation + bore slamming + aerated water-hammer
      const pImpactNormal = (idx: number, dirSignX: number, dirSignZ: number) => {
        const h = this.water[idx];
        if (h < 0.01) return 0;
        const vx = this.velX[idx];
        const vz = this.velZ[idx];
        const vn = Math.max(0, vx * dirSignX + vz * dirSignZ);
        const v2 = vx * vx + vz * vz;
        const pStat = rho * g * h;
        const pDyn = 0.5 * rho * v2;
        const fr = vn / Math.sqrt(Math.max(0.05, g * h));
        const cSlam = Math.max(0, Math.min(1.5, (fr - 0.5) * 1.1));
        const pSlam = cSlam * 0.5 * rho * vn * vn;
        const pHammer = vn > 0.35 ? rho * aeratedC * vn * 0.14 : 0;
        return pStat + pDyn + pSlam + pHammer;
      };

      const diffX = Math.abs(pImpactNormal(idxL, 1, 0) - pImpactNormal(idxR, -1, 0));
      const diffZ = Math.abs(pImpactNormal(idxT, 0, 1) - pImpactNormal(idxB, 0, -1));
      const loadPa = Math.max(diffX, diffZ);

      // Structural yield threshold: concrete ~16.5 kPa, reinforced steel gate ~26 kPa
      const yieldPa = box.kind === 'steel_gate' ? 26000 : 16500;
      if (box.maxHp === undefined) box.maxHp = 100;
      if (box.hp === undefined) box.hp = box.maxHp;

      if (loadPa > yieldPa) {
        const excessRatio = (loadPa - yieldPa) / yieldPa;
        box.stress = Math.min(1, excessRatio);
        box.hp -= excessRatio * 55 * dt;
        if (box.hp <= 0) {
          const breachR = Math.max(1.0, Math.min(1.6, Math.max(box.width, box.depth) * 0.6));
          this.breachObstacleAt(box.x, box.z, breachR);
          return; // One breach per check keeps cascades smooth and dramatic
        }
      } else {
        box.stress = Math.max(0, (box.stress ?? 0) * 0.9);
      }
    }
  }

  private projectParticlesToSurfaceHint(): void {
    const n = this.n;
    const water = this.water;
    const velX = this.velX;
    const velZ = this.velZ;
    water.fill(0);
    velX.fill(0);
    velZ.fill(0);
    const ps = this.particleSolver;
    const pos = ps.pos;
    const vel = ps.vel;
    const count = ps.count;
    const cellArea = this.dx * this.dx;
    const volPerParticle = ps.particleMass / Math.max(1, ps.restDensity);
    const dh = Math.min(0.45, volPerParticle / cellArea);
    const invWorld = (n - 1) / WORLD_SIZE;
    const halfWorld = WORLD_SIZE * 0.5;
    const nM1 = n - 1;

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const gx = (pos[i3] + halfWorld) * invWorld;
      const gz = (pos[i3 + 2] + halfWorld) * invWorld;
      const ix = gx | 0;
      const iz = gz | 0;
      if (gx < 0 || ix >= nM1 || gz < 0 || iz >= nM1) continue;
      const fx = gx - ix;
      const fz = gz - iz;
      const omFx = 1 - fx;
      const omFz = 1 - fz;

      const idx00 = iz * n + ix;
      const idx10 = idx00 + 1;
      const idx01 = idx00 + n;
      const idx11 = idx01 + 1;

      const h00 = water[idx00] + dh * omFx * omFz;
      const h10 = water[idx10] + dh * fx * omFz;
      const h01 = water[idx01] + dh * omFx * fz;
      const h11 = water[idx11] + dh * fx * fz;
      water[idx00] = h00 > 2.6 ? 2.6 : h00;
      water[idx10] = h10 > 2.6 ? 2.6 : h10;
      water[idx01] = h01 > 2.6 ? 2.6 : h01;
      water[idx11] = h11 > 2.6 ? 2.6 : h11;

      velX[idx00] = velX[idx00] * 0.7 + vel[i3] * 0.3;
      velZ[idx00] = velZ[idx00] * 0.7 + vel[i3 + 2] * 0.3;
    }
  }

  private stepGerstner(dt: number, config: SimulationConfig): void {
    const n = this.n;
    const windRad = (config.windAngle * Math.PI) / 180;
    const wxDir = Math.cos(windRad);
    const wzDir = Math.sin(windRad);
    const amp = Math.max(0.05, config.waveAmplitude) * (0.35 + config.windSpeed * 0.045);
    const g = config.gravity;
    const t = this.time;
    const turb = config.turbulenceStrength;
    const stepW = WORLD_SIZE / (n - 1);
    const halfW = WORLD_SIZE * 0.5;
    const params = this.wasmSlab.gerstnerParams;

    // Pack 4 Gerstner wave phasor recurrences (12 trig calls total instead of 4*n*n!)
    const packWave = (idx: number, dx: number, dz: number, k: number, a: number, q: number) => {
      const omega = Math.sqrt(g * k);
      const phi0 = k * (dx * -halfW + dz * -halfW) - omega * t;
      const dPhiX = k * dx * stepW;
      const dPhiZ = k * dz * stepW;
      const b = idx * 10;
      params[b] = Math.sin(phi0);
      params[b + 1] = Math.cos(phi0);
      params[b + 2] = Math.sin(dPhiX);
      params[b + 3] = Math.cos(dPhiX);
      params[b + 4] = Math.sin(dPhiZ);
      params[b + 5] = Math.cos(dPhiZ);
      params[b + 6] = a;
      params[b + 7] = a * omega * dx;
      params[b + 8] = a * omega * dz;
      params[b + 9] = q * a * k * turb;
    };

    packWave(0, wxDir, wzDir, 1.15, amp * 0.45, 0.45);
    packWave(1, wxDir * 0.8 - wzDir * 0.6, wzDir * 0.8 + wxDir * 0.6, 2.05, amp * 0.25, 0.35);
    packWave(2, wxDir * 0.8 + wzDir * 0.6, wzDir * 0.8 - wxDir * 0.6, 3.3, amp * 0.14, 0.25);
    packWave(3, -wzDir, wxDir, 4.9, amp * 0.08 * turb, 0.2);

    this.wasmSlab.stepGerstner(1.1);
    void dt;
  }

  private applySweInflow(dt: number, inflowRate: number): void {
    const n = this.n;
    const water = this.water;
    const effBed = this.effBed;
    const eta = this.eta;
    const obstacle = this.obstacle;
    const inflowVol = inflowRate * dt * 0.32;
    for (let z = 2; z < n - 2; z++) {
      const idx = z * n + 2;
      if (obstacle[idx] === 0) {
        const hNext = water[idx] + inflowVol;
        const hClamped = hNext > 2.8 ? 2.8 : hNext;
        water[idx] = hClamped;
        eta[idx] = effBed[idx] + hClamped;
      }
    }
  }

  private applySweRainfall(dt: number, inflowRate: number): void {
    const rainAdd = (inflowRate - 0.35) * dt * 0.01;
    if (rainAdd <= 0) return;
    const len = this.n * this.n;
    const water = this.water;
    const obstacle = this.obstacle;
    for (let i = 0; i < len; i++) {
      if (obstacle[i] === 0) {
        water[i] += rainAdd;
      }
    }
  }

  private stepPhaseTransition(dt: number, config: SimulationConfig): void {
    const temp = config.temperatureC;
    if (temp >= 0 && temp <= 60 && !this.hasIce) {
      this.lastEvaporationLs = 0;
      return;
    }

    const n = this.n;
    const len = n * n;
    const water = this.water;
    const ice = this.ice;
    const obstacle = this.obstacle;
    const velX = this.velX;
    const velZ = this.velZ;
    const ICE_DENSITY = 917; // kg/m^3 (~9% volume expansion on freezing)
    const waterToIce = config.waterDensity / ICE_DENSITY;
    const iceToWater = ICE_DENSITY / config.waterDensity;
    const MAX_ICE = 0.55;
    let totalEvapVol = 0;

    if (temp < 0) {
      const baseFreezeRate = Math.abs(temp) * 0.0052 * dt;
      let anyIce = false;
      for (let i = 0; i < len; i++) {
        const h = water[i];
        if (h > 0.015 && ice[i] < MAX_ICE) {
          const shallowBoost = h < 0.35 ? 1.55 : 1.0;
          const maxWaterFreeze = Math.min(
            h - 0.015,
            (MAX_ICE - ice[i]) * iceToWater,
            baseFreezeRate * shallowBoost,
          );
          if (maxWaterFreeze > 0) {
            water[i] -= maxWaterFreeze;
            ice[i] += maxWaterFreeze * waterToIce;
            const damp = Math.max(0.75, 1 - ice[i] * 0.65);
            velX[i] *= damp;
            velZ[i] *= damp;
          }
        }
        if (ice[i] > 0) anyIce = true;
      }
      this.hasIce = anyIce;
    } else if (this.hasIce) {
      const meltRateIce = (temp + 1.5) * 0.0065 * dt;
      let anyIce = false;
      for (let i = 0; i < len; i++) {
        const iceH = ice[i];
        if (iceH > 0) {
          const dIce = Math.min(iceH, meltRateIce);
          const nextIce = iceH - dIce;
          ice[i] = nextIce;
          water[i] += dIce * iceToWater;
          if (nextIce > 0) anyIce = true;
        }
      }
      this.hasIce = anyIce;
    }

    if (temp > 60) {
      const isBoiling = temp >= 98;
      const normT = (temp - 60) / 60;
      const evapIntensity =
        Math.pow(normT, 2.2) * (isBoiling ? 0.055 : 0.016);
      const cellArea = this.dx * this.dx;
      const boilStrength = isBoiling
        ? Math.min(1.0, (temp - 97) / 23) * 0.24
        : 0;

      for (let i = 0; i < len; i++) {
        const h = water[i];
        if (h > 0.018) {
          const dH = Math.min(h * 0.035, evapIntensity * dt);
          water[i] = h - dH;
          totalEvapVol += dH * cellArea;

          if (isBoiling && this.rng() < 0.075) {
            velX[i] += (this.rng() - 0.5) * boilStrength;
            velZ[i] += (this.rng() - 0.5) * boilStrength;
          }
        }
      }
    }
    this.evaporatedMassKg += totalEvapVol * config.waterDensity;
    this.lastEvaporationLs = (totalEvapVol / Math.max(0.001, dt)) * 1000;
  }

  private stepBuoyancy(dt: number, config: SimulationConfig): void {
    const g = config.gravity;
    const rhoW = config.waterDensity;
    const halfBound = WORLD_SIZE * 0.5 - 0.55;
    const n = this.n;
    const isSwe = !isParticleSolver(config.solverMode) && config.solverMode !== 'gerstner';

    for (const body of this.bodies) {
      const flowIdx = this.worldToIndex(body.x, body.z);
      const bedY = this.getEffectiveBed(flowIdx);
      const waterH = this.water[flowIdx];
      const surfElev = bedY + waterH;
      const iceThick = this.ice[flowIdx];
      const vol = body.size * body.size * body.size;
      const crossArea = body.size * body.size;
      const bodyDensity = config.buoyancyBodyDensity * body.densityMultiplier;
      const mass = Math.max(1, bodyDensity * vol);

      const bottomY = body.y - body.size * 0.5;
      const prevSub = body.submergence;
      const subDepth = Math.max(0, Math.min(body.size, surfElev - bottomY));
      const subRatio = waterH > 0.03 ? subDepth / body.size : 0;
      body.submergence = subRatio;

      const fGravity = mass * g;
      const fBuoyancy = rhoW * (vol * subRatio) * g;
      body.gravityForceN = fGravity;
      body.buoyancyForceN = fBuoyancy;

      const iceLock = Math.max(0.08, 1 - iceThick * 3.0);

      // Quadratic hydrodynamic vertical drag: F_d = -0.5 * rho * C_d * A * |vy| * vy + linear viscous damping
      const cDragY = 1.05;
      const fDragY =
        -0.5 * rhoW * cDragY * crossArea * subRatio * Math.abs(body.vy) * body.vy -
        body.vy * mass * (0.35 + subRatio * 2.4);
      body.vy += ((fBuoyancy - fGravity + fDragY) / mass) * dt;
      body.y += body.vy * dt;

      const minY = bedY + body.size * 0.5;
      if (body.y < minY) {
        body.y = minY;
        if (body.vy < 0) body.vy *= -0.22;
      }

      if (subRatio > 0.04) {
        const relVx = this.velX[flowIdx] - body.vx;
        const relVz = this.velZ[flowIdx] - body.vz;
        const relSpd = Math.hypot(relVx, relVz);
        const wetArea = crossArea * subRatio;
        const cDragH = 1.05;
        // Quadratic hydrodynamic horizontal drag + Froude-Krylov wave-slope surge force (both linear in rhoW!)
        const iR0 = this.worldToIndex(body.x + 0.3, body.z);
        const iL0 = this.worldToIndex(body.x - 0.3, body.z);
        const iF0 = this.worldToIndex(body.x, body.z + 0.3);
        const iB0 = this.worldToIndex(body.x, body.z - 0.3);
        const dEtaX =
          (this.getEffectiveBed(iR0) + this.water[iR0] - (this.getEffectiveBed(iL0) + this.water[iL0])) /
          0.6;
        const dEtaZ =
          (this.getEffectiveBed(iF0) + this.water[iF0] - (this.getEffectiveBed(iB0) + this.water[iB0])) /
          0.6;
        const fWaveX = -rhoW * (vol * subRatio) * g * Math.max(-1.6, Math.min(1.6, dEtaX)) * 0.85 * iceLock;
        const fWaveZ = -rhoW * (vol * subRatio) * g * Math.max(-1.6, Math.min(1.6, dEtaZ)) * 0.85 * iceLock;
        const fDragX = 0.5 * rhoW * cDragH * wetArea * relSpd * relVx * iceLock;
        const fDragZ = 0.5 * rhoW * cDragH * wetArea * relSpd * relVz * iceLock;
        const ax = Math.max(-28, Math.min(28, (fDragX + fWaveX) / mass));
        const az = Math.max(-28, Math.min(28, (fDragZ + fWaveZ) / mass));
        body.vx += ax * dt;
        body.vz += az * dt;

        // True Two-Way FSI: moving/plunging body injects conservative momentum wakes into SWE fluxes (ΔM = 0)
        if (isSwe && !this.obstacle[flowIdx]) {
          const gx = flowIdx % n;
          const gz = Math.floor(flowIdx / n);
          if (gx > 1 && gx < n - 2 && gz > 1 && gz < n - 2) {
            const plungeMag = Math.max(0, -body.vy) * (subRatio > prevSub ? 0.14 : 0.05);
            const wakeMag = Math.min(0.18, Math.hypot(body.vx, body.vz) * 0.045 * subRatio);
            const push = (plungeMag + wakeMag) * this.dx * this.dx;
            if (push > 1e-4) {
              this.fluxR[flowIdx] += push * (body.vx > 0 ? 1.4 : 0.6);
              this.fluxR[flowIdx - 1] -= push * (body.vx < 0 ? 1.4 : 0.6);
              this.fluxB[flowIdx] += push * (body.vz > 0 ? 1.4 : 0.6);
              this.fluxB[flowIdx - n] -= push * (body.vz < 0 ? 1.4 : 0.6);
            }
          }
        }

        // Plunge splash droplets when body hits water with speed
        if (config.showParticles && body.vy < -0.55 && prevSub < 0.25 && subRatio >= 0.25) {
          for (let s = 0; s < 8; s++) {
            const ang = (s / 8) * Math.PI * 2 + this.rng() * 0.5;
            const rSpd = 0.6 + this.rng() * 0.9;
            this.spawnParticle(
              body.x + Math.cos(ang) * body.size * 0.45,
              surfElev + 0.06,
              body.z + Math.sin(ang) * body.size * 0.45,
              Math.cos(ang) * rSpd,
              0.8 + Math.min(1.8, Math.abs(body.vy) * 0.65),
              Math.sin(ang) * rSpd,
              0.65,
              0,
            );
          }
        }
      } else {
        body.vx *= Math.exp(-1.5 * dt);
        body.vz *= Math.exp(-1.5 * dt);
      }

      body.x += body.vx * dt;
      body.z += body.vz * dt;

      // Tank wall reflection
      if (body.x < -halfBound) {
        body.x = -halfBound;
        if (body.vx < 0) body.vx *= -0.45;
      } else if (body.x > halfBound) {
        body.x = halfBound;
        if (body.vx > 0) body.vx *= -0.45;
      }
      if (body.z < -halfBound) {
        body.z = -halfBound;
        if (body.vz < 0) body.vz *= -0.45;
      } else if (body.z > halfBound) {
        body.z = halfBound;
        if (body.vz > 0) body.vz *= -0.45;
      }

      // Real AABB collision against static obstacles (dams, pillars, channel walls, bridge piers)
      // Bodies riding above the physical wall crest can pass over when water overtops the obstacle
      const halfB = body.size * 0.5;
      for (const box of this.obstacleBoxes) {
        if (box.blocksFlow === false) continue;
        const minX = box.x - box.width * 0.5 - halfB;
        const maxX = box.x + box.width * 0.5 + halfB;
        const minZ = box.z - box.depth * 0.5 - halfB;
        const maxZ = box.z + box.depth * 0.5 + halfB;
        const crestY = getObstacleCrestY(box);
        if (body.x > minX && body.x < maxX && body.z > minZ && body.z < maxZ && body.y - halfB < crestY - 0.04) {
          const penL = body.x - minX;
          const penR = maxX - body.x;
          const penT = body.z - minZ;
          const penB = maxZ - body.z;
          const minPen = Math.min(penL, penR, penT, penB);
          if (minPen === penL) {
            body.x = minX;
            if (body.vx > 0) body.vx *= -0.42;
          } else if (minPen === penR) {
            body.x = maxX;
            if (body.vx < 0) body.vx *= -0.42;
          } else if (minPen === penT) {
            body.z = minZ;
            if (body.vz > 0) body.vz *= -0.42;
          } else {
            body.z = maxZ;
            if (body.vz < 0) body.vz *= -0.42;
          }
        }
      }

      const iR = this.worldToIndex(body.x + 0.3, body.z);
      const iL = this.worldToIndex(body.x - 0.3, body.z);
      const iF = this.worldToIndex(body.x, body.z + 0.3);
      const iB = this.worldToIndex(body.x, body.z - 0.3);
      const sR = this.getEffectiveBed(iR) + this.water[iR];
      const sL = this.getEffectiveBed(iL) + this.water[iL];
      const sF = this.getEffectiveBed(iF) + this.water[iF];
      const sB = this.getEffectiveBed(iB) + this.water[iB];
      const targetRotZ = Math.atan2(sR - sL, 0.6) * subRatio;
      const targetRotX = -Math.atan2(sF - sB, 0.6) * subRatio;
      body.rotX += (targetRotX - body.rotX) * Math.min(1, dt * 6);
      body.rotZ += (targetRotZ - body.rotZ) * Math.min(1, dt * 6);
    }

    // Elastic rigid-body to rigid-body collisions
    for (let i = 0; i < this.bodies.length; i++) {
      for (let j = i + 1; j < this.bodies.length; j++) {
        const a = this.bodies[i];
        const b = this.bodies[j];
        const dx = b.x - a.x;
        const dz = b.z - a.z;
        const dist = Math.sqrt(dx * dx + dz * dz);
        const minDist = (a.size + b.size) * 0.55;
        if (dist > 1e-4 && dist < minDist) {
          const nx = dx / dist;
          const nz = dz / dist;
          const overlap = (minDist - dist) * 0.5;
          a.x -= nx * overlap;
          a.z -= nz * overlap;
          b.x += nx * overlap;
          b.z += nz * overlap;
          const relVn = (b.vx - a.vx) * nx + (b.vz - a.vz) * nz;
          if (relVn < 0) {
            const jImp = -0.68 * relVn;
            a.vx -= jImp * nx;
            a.vz -= jImp * nz;
            b.vx += jImp * nx;
            b.vz += jImp * nz;
          }
        }
      }
    }
  }

  private stepVisualParticles(dt: number, config: SimulationConfig): void {
    const n = this.n;
    const windRad = (config.windAngle * Math.PI) / 180;
    const windAx = Math.cos(windRad) * config.windSpeed * 0.35;
    const windAz = Math.sin(windRad) * config.windSpeed * 0.35;
    const isBoiling = config.temperatureC >= 98;
    const isSteaming = config.temperatureC >= 86;
    const spawnBudget = isBoiling ? 26 : isSteaming ? 18 : 14;

    for (let k = 0; k < spawnBudget; k++) {
      const gx = 1 + Math.floor(this.rng() * (n - 2));
      const gz = 1 + Math.floor(this.rng() * (n - 2));
      const idx = gz * n + gx;
      if (this.water[idx] < 0.04) continue;

      const wx = (gx / (n - 1) - 0.5) * WORLD_SIZE;
      const wz = (gz / (n - 1) - 0.5) * WORLD_SIZE;
      const surfY = this.getEffectiveBed(idx) + this.water[idx];

      if (isSteaming) {
        const steamProb = isBoiling
          ? 0.85
          : Math.min(0.7, (config.temperatureC - 82) / 24);
        if (this.rng() < steamProb) {
          this.spawnParticle(
            wx,
            surfY + 0.05,
            wz,
            (this.rng() - 0.5) * 0.38 + windAx * 0.3,
            (isBoiling ? 1.35 : 0.9) + this.rng() * 1.1,
            (this.rng() - 0.5) * 0.38 + windAz * 0.3,
            isBoiling ? 1.55 : 1.3,
            2,
          );
          continue;
        }
      }

      if (!config.showParticles) continue;

      const vx = this.velX[idx];
      const vz = this.velZ[idx];
      const spd = Math.sqrt(vx * vx + vz * vz);
      if (Math.abs(this.vorticity[idx]) > 0.65 || spd > 1.55) {
        this.spawnParticle(
          wx,
          surfY + 0.04,
          wz,
          vx * 0.65 + (this.rng() - 0.5) * 0.35,
          0.45 + Math.min(1.6, spd * 0.34),
          vz * 0.65 + (this.rng() - 0.5) * 0.35,
          0.6,
          0,
        );
      } else if (this.sediment[idx] > 0.015 && this.rng() < 0.4) {
        this.spawnParticle(
          wx,
          this.terrain[idx] + this.water[idx] * 0.4,
          wz,
          vx * 0.75,
          0.06,
          vz * 0.75,
          0.7,
          1,
        );
      }
    }

    for (let i = 0; i < MAX_PARTICLES; i++) {
      if (this.pLife[i] <= 0) continue;
      this.pLife[i] -= dt;
      const i3 = i * 3;
      const kind = this.pKind[i];
      if (kind === 2) {
        // Buoyant steam plume drifting with wind
        this.pVel[i3] += windAx * 0.45 * dt;
        this.pVel[i3 + 2] += windAz * 0.45 * dt;
        this.pVel[i3 + 1] += 0.35 * dt;
      } else if (kind === 0) {
        // Ballistic spray droplets with wind drift & gravity
        this.pVel[i3] += windAx * 0.25 * dt;
        this.pVel[i3 + 2] += windAz * 0.25 * dt;
        this.pVel[i3 + 1] -= config.gravity * 0.72 * dt;
      } else {
        this.pVel[i3 + 1] -= 0.35 * dt;
      }

      this.pPos[i3] += this.pVel[i3] * dt;
      this.pPos[i3 + 1] += this.pVel[i3 + 1] * dt;
      this.pPos[i3 + 2] += this.pVel[i3 + 2] * dt;
    }
  }

  private syncVoxelsBidirectional(dt: number): void {
    const n = this.n;
    const nM1 = n - 1;
    const cellH = 2.4 / VOXEL_Y;
    const voxels = this.voxels;
    const terrain = this.terrain;
    const groundwater = this.groundwater;
    const obstacle = this.obstacle;
    const obstacleTop = this.obstacleTop;
    const water = this.water;
    const ice = this.ice;
    const vxSlice = VOXEL_Z * VOXEL_X;
    let changedVoxels = 0;

    for (let vz = 0; vz < VOXEL_Z; vz++) {
      const gz = Math.round(((vz + 0.5) / VOXEL_Z) * nM1);
      const row2d = (gz < 0 ? 0 : gz > nM1 ? nM1 : gz) * n;
      const vzOff = vz * VOXEL_X;
      for (let vx = 0; vx < VOXEL_X; vx++) {
        const gx = Math.round(((vx + 0.5) / VOXEL_X) * nM1);
        const idx2d = row2d + (gx < 0 ? 0 : gx > nM1 ? nM1 : gx);
        const b = terrain[idx2d];
        const gw = groundwater[idx2d];
        const isObs = obstacle[idx2d] === 1;
        const obsTop = isObs ? obstacleTop[idx2d] : 0;
        const effBed = isObs && obsTop > b ? obsTop : b;
        const hW = water[idx2d];
        const surf = effBed + hW;
        const hasWater = hW > 0.04;
        const hasIce = ice[idx2d] > 0.04;
        const soilCode = gw > 0.06 ? 3 : 2;
        const colBase = vzOff + vx;

        for (let vy = 0; vy < VOXEL_Y; vy++) {
          const yMid = (vy + 0.5) * cellH;
          const vIdx = vy * vxSlice + colBase;
          let nextVal = 0;
          if (isObs && yMid <= obsTop) {
            nextVal = 1;
          } else if (yMid <= b) {
            nextVal = soilCode;
          } else if (hasWater && yMid <= surf) {
            nextVal = hasIce && yMid > surf - cellH ? 5 : 4;
          }
          if (voxels[vIdx] !== nextVal) {
            voxels[vIdx] = nextVal;
            changedVoxels++;
          }
        }
      }
    }

    if (changedVoxels > 0) {
      this.voxelsVersion++;
    }
    this.lastDirtyChunkBytesPerSec = Math.round(
      (changedVoxels * 2) / Math.max(0.016, dt * 6),
    );
  }

  public computeVoxelStats(): VoxelStats {
    let solidVoxels = 0;
    let saturatedSoilVoxels = 0;
    let waterVoxels = 0;
    let iceVoxels = 0;
    for (let i = 0; i < VOXEL_COUNT; i++) {
      const m = this.voxels[i];
      if (m === 1 || m === 2) solidVoxels++;
      else if (m === 3) saturatedSoilVoxels++;
      else if (m === 4) waterVoxels++;
      else if (m === 5) iceVoxels++;
    }

    const cxCount = VOXEL_X / CHUNK_DIM;
    const cyCount = VOXEL_Y / CHUNK_DIM;
    const czCount = VOXEL_Z / CHUNK_DIM;
    const totalChunks = cxCount * cyCount * czCount;
    let activeChunks = 0;

    for (let cy = 0; cy < cyCount; cy++) {
      for (let cz = 0; cz < czCount; cz++) {
        for (let cx = 0; cx < cxCount; cx++) {
          let nonEmpty = false;
          for (let ly = 0; ly < CHUNK_DIM && !nonEmpty; ly++) {
            for (let lz = 0; lz < CHUNK_DIM && !nonEmpty; lz++) {
              for (let lx = 0; lx < CHUNK_DIM; lx++) {
                const vx = cx * CHUNK_DIM + lx;
                const vy = cy * CHUNK_DIM + ly;
                const vz = cz * CHUNK_DIM + lz;
                if (this.voxels[(vy * VOXEL_Z + vz) * VOXEL_X + vx] !== 0) {
                  nonEmpty = true;
                  break;
                }
              }
            }
          }
          if (nonEmpty) activeChunks++;
        }
      }
    }

    let active2d = 0;
    const len2d = this.n * this.n;
    for (let i = 0; i < len2d; i++) {
      if (Math.hypot(this.velX[i], this.velZ[i]) > 0.08 || this.water[i] > 0.05) {
        active2d++;
      }
    }

    const rawBytes = this.voxels.byteLength;
    const rleCompressedBytes = computeRleBytes(this.voxels);

    return {
      totalVoxels: VOXEL_COUNT,
      solidVoxels,
      saturatedSoilVoxels,
      waterVoxels,
      iceVoxels,
      activeChunks,
      totalChunks,
      rawBytes,
      rleCompressedBytes,
      compressionRatio: rawBytes / Math.max(1, rleCompressedBytes),
      activeCellRatioPct: (active2d / Math.max(1, len2d)) * 100,
      dirtyChunkStreamBytesPerSec: this.lastDirtyChunkBytesPerSec,
    };
  }

  public computeTotalMassKg(config: SimulationConfig): number {
    if (isParticleSolver(config.solverMode)) {
      return this.particleSolver.particleMass * this.particleSolver.count;
    }
    const cellArea = this.dx * this.dx;
    let waterVol = 0;
    let iceVol = 0;
    for (let i = 0; i < this.n * this.n; i++) {
      waterVol += this.water[i] + this.groundwater[i];
      iceVol += this.ice[i];
    }
    return waterVol * cellArea * config.waterDensity + iceVol * cellArea * 917 + this.evaporatedMassKg;
  }

  public setReferenceState(config: SimulationConfig, damHeight: number): void {
    this.initialMassKg = this.computeTotalMassKg(config);
    this.initialDamHeight = damHeight;
  }

  public getAllocatedMemoryBytes(solverMode: SolverMode): number {
    const gridBytes =
      this.terrain.byteLength +
      this.initialTerrain.byteLength +
      this.water.byteLength +
      this.groundwater.byteLength +
      this.groundwaterTmp.byteLength +
      this.fluxL.byteLength +
      this.fluxR.byteLength +
      this.fluxT.byteLength +
      this.fluxB.byteLength +
      this.velX.byteLength +
      this.velZ.byteLength +
      this.vorticity.byteLength +
      this.sediment.byteLength +
      this.sedimentTmp.byteLength +
      this.ice.byteLength +
      this.obstacle.byteLength +
      this.obstacleTop.byteLength +
      this.voxels.byteLength +
      this.prevVoxels.byteLength;

    const visualBytes =
      this.pPos.byteLength +
      this.pVel.byteLength +
      this.pLife.byteLength +
      this.pMaxLife.byteLength +
      this.pKind.byteLength;
    const solverBytes = this.particleSolver.getAllocatedBytes();
    if (isParticleSolver(solverMode)) {
      return gridBytes + visualBytes + solverBytes;
    }
    return gridBytes + visualBytes + solverBytes;
  }

  public worldToIndex(worldX: number, worldZ: number): number {
    const gx = Math.max(
      0,
      Math.min(this.n - 1, Math.round((worldX / WORLD_SIZE + 0.5) * (this.n - 1))),
    );
    const gz = Math.max(
      0,
      Math.min(this.n - 1, Math.round((worldZ / WORLD_SIZE + 0.5) * (this.n - 1))),
    );
    return gz * this.n + gx;
  }

  public sampleProbe(
    worldX: number,
    worldZ: number,
    config: SimulationConfig,
  ): ProbeData {
    const idx = this.worldToIndex(worldX, worldZ);
    const h = this.water[idx];
    const gw = this.groundwater[idx];
    const b = this.terrain[idx];
    const effBed = this.getEffectiveBed(idx);
    const analyticalPressureKpa = (config.waterDensity * config.gravity * h) / 1000;
    const velocityMs = Math.hypot(this.velX[idx], this.velZ[idx]);
    const dynamicPressureKpa = (0.5 * config.waterDensity * velocityMs * velocityMs) / 1000;
    const totalPressureKpa = analyticalPressureKpa + dynamicPressureKpa;
    const cWave = Math.sqrt(Math.max(1e-6, config.gravity * Math.max(h, 1e-4)));
    const froudeNumber = h > 0.005 ? velocityMs / cWave : 0;
    // Physical temperature-dependent kinematic viscosity of water (20°C ≈ 1.004e-6 m²/s; 0°C ≈ 1.79e-6; 80°C ≈ 0.36e-6)
    const tempViscFactor = Math.max(0.36, Math.min(2.0, 1.38 - config.temperatureC * 0.014));
    const nuPhysical = 1.004e-6 * tempViscFactor * Math.max(0.1, config.viscosity / 0.02);
    const reynoldsNumber = h > 0.005 ? (velocityMs * h) / nuPhysical : 0;
    const iceThickness = this.ice[idx];
    const phase: ProbeData['phase'] =
      config.temperatureC <= 0 && (iceThickness > 0.02 || isParticleSolver(config.solverMode))
        ? 'Eis'
        : config.temperatureC >= 98
          ? 'Dampf'
          : 'Flüssig';

    return {
      x: worldX,
      z: worldZ,
      waterDepth: h,
      groundwaterDepth: gw,
      terrainHeight: b,
      surfaceElevation: effBed + h,
      pressureKpa: analyticalPressureKpa,
      analyticalPressureKpa,
      dynamicPressureKpa,
      totalPressureKpa,
      froudeNumber,
      reynoldsNumber,
      velocityMs,
      vorticity: this.vorticity[idx],
      sediment: this.sediment[idx],
      erosionDelta: b - this.initialTerrain[idx],
      iceThickness,
      temperatureC: config.temperatureC,
      phase,
    };
  }

  public collectTelemetry(
    fps: number,
    physicsMs: number,
    config: SimulationConfig,
    probePos: { x: number; z: number } | null,
  ): TelemetrySample {
    const n = this.n;
    const len = n * n;
    const cellArea = this.dx * this.dx;

    let sumDepth = 0;
    let wetCount = 0;
    let maxWave = 0;
    let sumVel = 0;
    let maxVel = 0;
    let maxFroude = 0;
    let maxPressure = 0;
    let sumVort = 0;
    let sumSed = 0;
    let frozenCells = 0;
    let surfaceVol = 0;
    let iceVol = 0;
    let gwVol = 0;
    let pxSum = 0;
    let pzSum = 0;
    let kineticE = 0;
    let potentialE = 0;
    let hasNaN = false;

    for (let i = 0; i < len; i++) {
      const h = this.water[i];
      const gw = this.groundwater[i];
      gwVol += gw * cellArea;
      iceVol += this.ice[i] * cellArea;
      if (!Number.isFinite(h) || !Number.isFinite(this.velX[i])) {
        hasNaN = true;
        continue;
      }
      if (h > 0) {
        surfaceVol += h * cellArea;
      }
      if (h > 0.008) {
        wetCount++;
        sumDepth += h;
        const effBed = this.getEffectiveBed(i);
        const elev = effBed + h;
        if (elev > maxWave) maxWave = elev;
        const pKpa = (config.waterDensity * config.gravity * h) / 1000;
        if (pKpa > maxPressure) maxPressure = pKpa;
        const v2 = this.velX[i] * this.velX[i] + this.velZ[i] * this.velZ[i];
        const v = Math.sqrt(v2);
        if (v > maxVel) maxVel = v;
        if (h >= 0.03) {
          const fr = v / Math.sqrt(Math.max(0.04, config.gravity * h));
          if (fr > maxFroude) maxFroude = fr;
        }
        sumVel += v;
        sumVort += Math.abs(this.vorticity[i]);
        const cellMass = config.waterDensity * h * cellArea;
        pxSum += cellMass * this.velX[i];
        pzSum += cellMass * this.velZ[i];
        kineticE += 0.5 * cellMass * v2;
        potentialE += cellMass * config.gravity * (effBed + 0.5 * h);
        if (this.ice[i] > 0.03) frozenCells++;
      }
      sumSed += this.sediment[i] * cellArea * 2650;
    }

    let conservation: ConservationMetrics;
    if (isParticleSolver(config.solverMode)) {
      const pStats = this.particleSolver.collectStats(this.lastIntegratedDt || this.lastDt, config);
      const massErr =
        ((pStats.totalMassKg - this.initialMassKg) / Math.max(1e-6, this.initialMassKg)) *
        100;
      const elasticE = this.particleSolver.lastElasticEnergyJ;
      const nonFinite = this.firstNonFinite ?? this.particleSolver.firstNonFinite;
      const anyNonFinite = pStats.hasNaN || nonFinite !== null;
      conservation = {
        initialMassKg: this.initialMassKg,
        currentMassKg: pStats.totalMassKg,
        surfaceWaterMassKg: pStats.totalMassKg,
        groundwaterMassKg: 0,
        evaporatedMassKg: 0,
        massErrorPct: massErr,
        totalMomentumKgMs: pStats.totalMomentumKgMs,
        kineticEnergyJ: pStats.kineticEnergyJ,
        potentialEnergyJ: pStats.potentialEnergyJ,
        elasticEnergyJ: elasticE,
        totalEnergyJ: pStats.kineticEnergyJ + pStats.potentialEnergyJ + elasticE,
        cflNumber: pStats.cflNumber,
        substepsUsed: pStats.substepsUsed,
        maxVelocityMs: pStats.maxVelocityMs,
        isStable: !anyNonFinite && pStats.cflNumber <= 0.6,
        hasNaN: anyNonFinite,
        firstNonFinite: nonFinite,
        timeDebtSec: this.timeDebtSec,
        integratedDt: this.lastIntegratedDt,
        stepCount: this.stepCount,
      };
      maxPressure = Math.max(maxPressure, pStats.maxPressureKpa);
      sumVel = pStats.avgVelocityMs * Math.max(1, wetCount);
      kineticE = pStats.kineticEnergyJ;
    } else {
      const surfaceMass = surfaceVol * config.waterDensity;
      const iceMass = iceVol * 917;
      const gwMass = gwVol * config.waterDensity;
      const currentMass = surfaceMass + iceMass + gwMass + this.evaporatedMassKg;
      const massErr =
        ((currentMass - this.initialMassKg) / Math.max(1e-6, this.initialMassKg)) * 100;
      const cWave = Math.sqrt(config.gravity * Math.max(0.01, maxWave));
      const effDt = (this.lastIntegratedDt || this.lastDt) / Math.max(1, this.lastSubstepsUsed);
      const cfl = ((maxVel + cWave) * effDt) / this.dx;
      const anyNonFinite = hasNaN || this.firstNonFinite !== null;

      conservation = {
        initialMassKg: this.initialMassKg,
        currentMassKg: currentMass,
        surfaceWaterMassKg: surfaceMass,
        groundwaterMassKg: gwMass,
        evaporatedMassKg: this.evaporatedMassKg,
        massErrorPct: massErr,
        totalMomentumKgMs: Math.hypot(pxSum, pzSum),
        kineticEnergyJ: kineticE,
        potentialEnergyJ: potentialE,
        elasticEnergyJ: 0,
        totalEnergyJ: kineticE + potentialE,
        cflNumber: cfl,
        substepsUsed: this.lastSubstepsUsed,
        maxVelocityMs: maxVel,
        isStable: !anyNonFinite && cfl <= 0.55,
        hasNaN: anyNonFinite,
        firstNonFinite: this.firstNonFinite,
        timeDebtSec: this.timeDebtSec,
        integratedDt: this.lastIntegratedDt,
        stepCount: this.stepCount,
      };
    }

    const denom = Math.max(1, wetCount);
    const avgDepth = sumDepth / denom;
    const probeH = probePos
      ? this.water[this.worldToIndex(probePos.x, probePos.z)]
      : avgDepth;

    const tubeRadiusM = 0.002;
    const jurinRiseM =
      (2 * config.surfaceTension * Math.cos((config.contactAngleDeg * Math.PI) / 180)) /
      Math.max(1, config.waterDensity * config.gravity * tubeRadiusM);

    const analytical: AnalyticalReference = {
      hydrostaticPressureAtProbeKpa: (config.waterDensity * config.gravity * probeH) / 1000,
      shallowWaveCelerityMs: Math.sqrt(config.gravity * Math.max(0.001, avgDepth)),
      jurinCapillaryRiseMm: jurinRiseM * 1000,
      ritterDamFrontVelocityMs: 2 * Math.sqrt(config.gravity * Math.max(0.05, this.initialDamHeight)),
    };

    const waterTris = isParticleSolver(config.solverMode)
      ? this.particleSolver.count * 20
      : (n - 1) * (n - 1) * 2;
    const terrainTris = (n - 1) * (n - 1) * 2;

    const effectiveMaxFroude = isParticleSolver(config.solverMode)
      ? conservation.maxVelocityMs / Math.sqrt(Math.max(0.04, config.gravity * Math.max(0.05, avgDepth)))
      : maxFroude;

    const molForSound = computeMolecularDensityState({
      waterDensityKgM3: config.waterDensity,
      temperatureC: config.temperatureC,
      pressureKpa: analytical.hydrostaticPressureAtProbeKpa,
    });

    const impact = isParticleSolver(config.solverMode)
      ? computePointHydrodynamicImpact({
          waterDensityKgM3: config.waterDensity,
          gravityMs2: config.gravity,
          depthM: Math.max(0.15, avgDepth),
          velocityMs: conservation.maxVelocityMs,
          frontWidthM: 3.2,
          steepness: Math.min(1.5, conservation.maxVelocityMs * 0.25),
          pureSoundSpeedMs: molForSound.speedOfSoundMs,
        })
      : computeGridHydrodynamicImpact({
          n: this.n,
          dx: this.dx,
          water: this.water,
          velX: this.velX,
          velZ: this.velZ,
          obstacle: this.obstacle,
          waterDensityKgM3: config.waterDensity,
          gravityMs2: config.gravity,
          pureSoundSpeedMs: molForSound.speedOfSoundMs,
        });

    return {
      time: this.time,
      fps,
      physicsMs,
      avgDepth,
      maxWaveHeight: maxWave,
      avgVelocity: sumVel / denom,
      maxPressureKpa: maxPressure,
      turbulenceIndex: sumVort / denom,
      sedimentMassKg: sumSed,
      iceCoveragePct:
        isParticleSolver(config.solverMode) && config.temperatureC <= 0
          ? 100
          : (frozenCells / denom) * 100,
      evaporationRateLs: this.lastEvaporationLs,
      kineticEnergyJ: kineticE,
      triangles: waterTris + terrainTris,
      maxFroude: effectiveMaxFroude,
      impact,
      conservation,
      analytical,
      voxelStats: this.computeVoxelStats(),
    };
  }
}
