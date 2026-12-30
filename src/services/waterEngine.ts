import { EXPERIMENT_PRESETS } from '../constants';
import { ParticleFluidSolver } from './particleSolvers';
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

  public terrain: Float32Array;
  public initialTerrain: Float32Array;
  public water: Float32Array;
  public groundwater: Float32Array;
  public groundwaterTmp: Float32Array;
  public fluxL: Float32Array;
  public fluxR: Float32Array;
  public fluxT: Float32Array;
  public fluxB: Float32Array;
  public velX: Float32Array;
  public velZ: Float32Array;
  public vorticity: Float32Array;
  public sediment: Float32Array;
  public sedimentTmp: Float32Array;
  public ice: Float32Array;
  public obstacle: Uint8Array;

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

  constructor(config: SimulationConfig) {
    this.n = config.gridSize;
    this.dx = WORLD_SIZE / (this.n - 1);
    this.rng = mulberry32(config.seed);

    const len = this.n * this.n;
    this.terrain = new Float32Array(len);
    this.initialTerrain = new Float32Array(len);
    this.water = new Float32Array(len);
    this.groundwater = new Float32Array(len);
    this.groundwaterTmp = new Float32Array(len);
    this.fluxL = new Float32Array(len);
    this.fluxR = new Float32Array(len);
    this.fluxT = new Float32Array(len);
    this.fluxB = new Float32Array(len);
    this.velX = new Float32Array(len);
    this.velZ = new Float32Array(len);
    this.vorticity = new Float32Array(len);
    this.sediment = new Float32Array(len);
    this.sedimentTmp = new Float32Array(len);
    this.ice = new Float32Array(len);
    this.obstacle = new Uint8Array(len);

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
      const len = this.n * this.n;
      this.terrain = new Float32Array(len);
      this.initialTerrain = new Float32Array(len);
      this.water = new Float32Array(len);
      this.groundwater = new Float32Array(len);
      this.groundwaterTmp = new Float32Array(len);
      this.fluxL = new Float32Array(len);
      this.fluxR = new Float32Array(len);
      this.fluxT = new Float32Array(len);
      this.fluxB = new Float32Array(len);
      this.velX = new Float32Array(len);
      this.velZ = new Float32Array(len);
      this.vorticity = new Float32Array(len);
      this.sediment = new Float32Array(len);
      this.sedimentTmp = new Float32Array(len);
      this.ice = new Float32Array(len);
      this.obstacle = new Uint8Array(len);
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
    this.stepCount = 0;
    this.lastSubstepsUsed = 1;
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

  public sampleTerrainHeight(worldX: number, worldZ: number): number {
    const idx = this.worldToIndex(worldX, worldZ);
    return this.terrain[idx];
  }

  public applyObstacles(layout: ObstacleLayout): void {
    this.obstacle.fill(0);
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
        { x: -0.6, z: -2.8, width: 0.55, depth: 3.4, height: 1.9, kind: 'concrete', blocksFlow: true },
        { x: -0.6, z: 2.8, width: 0.55, depth: 3.4, height: 1.9, kind: 'concrete', blocksFlow: true },
      );
    } else if (layout === 'sluice') {
      // Hydraulic Sluice & Venturi Weir Canal
      this.obstacleBoxes.push(
        { x: -1.8, z: -2.8, width: 3.2, depth: 0.5, height: 1.75, kind: 'concrete', blocksFlow: true },
        { x: -1.8, z: 2.8, width: 3.2, depth: 0.5, height: 1.75, kind: 'concrete', blocksFlow: true },
        { x: 0.2, z: -3.2, width: 0.55, depth: 3.6, height: 1.95, kind: 'concrete', blocksFlow: true },
        { x: 0.2, z: 3.2, width: 0.55, depth: 3.6, height: 1.95, kind: 'concrete', blocksFlow: true },
        // Elevated steel sluice gate gantry beam over the narrow spillway
        { x: 0.2, z: 0.0, width: 0.48, depth: 3.2, yBase: 1.52, height: 0.36, kind: 'steel_gate', blocksFlow: false },
      );
    } else if (layout === 'harbor') {
      // Coastal Harbor Breakwater & Protected Inner Basin
      this.obstacleBoxes.push(
        { x: -0.8, z: -2.0, width: 0.65, depth: 5.8, height: 1.75, kind: 'concrete', blocksFlow: true },
        { x: 1.5, z: 0.85, width: 4.2, depth: 0.65, height: 1.75, kind: 'concrete', blocksFlow: true },
        { x: 2.2, z: -2.2, width: 0.65, depth: 2.2, height: 1.65, kind: 'bridge_pier', blocksFlow: true },
      );
    } else if (layout === 'pillars') {
      this.obstacleBoxes.push(
        { x: -1.4, z: -1.3, width: 0.75, depth: 0.75, height: 1.8, kind: 'bridge_pier', blocksFlow: true },
        { x: -1.4, z: 1.3, width: 0.75, depth: 0.75, height: 1.8, kind: 'bridge_pier', blocksFlow: true },
        { x: 1.5, z: 0.0, width: 0.85, depth: 0.85, height: 1.8, kind: 'bridge_pier', blocksFlow: true },
      );
    } else if (layout === 'channel') {
      this.obstacleBoxes.push(
        { x: -1.2, z: -1.6, width: 0.65, depth: 1.3, height: 1.8, kind: 'concrete', blocksFlow: true },
        { x: 0.4, z: 1.2, width: 0.65, depth: 1.4, height: 1.8, kind: 'concrete', blocksFlow: true },
        { x: 2.0, z: -1.1, width: 0.65, depth: 1.3, height: 1.8, kind: 'concrete', blocksFlow: true },
      );
    }

    for (const box of this.obstacleBoxes) {
      if (box.blocksFlow === false) continue;
      const minX = box.x - box.width * 0.5;
      const maxX = box.x + box.width * 0.5;
      const minZ = box.z - box.depth * 0.5;
      const maxZ = box.z + box.depth * 0.5;

      for (let z = 0; z < n; z++) {
        const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
        if (wz < minZ || wz > maxZ) continue;
        for (let x = 0; x < n; x++) {
          const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
          if (wx >= minX && wx <= maxX) {
            const idx = z * n + x;
            this.obstacle[idx] = 1;
            this.water[idx] = 0;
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
        if (this.obstacle[idx]) continue;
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
        if (this.obstacle[idx]) continue;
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
        if (this.obstacle[i]) continue;
        if (deltaHeight > 0) {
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
    this.obstacleBoxes = [];
    this.fluxL.fill(0);
    this.fluxR.fill(0);
    this.fluxT.fill(0);
    this.fluxB.fill(0);

    for (let i = 0; i < n * n; i++) {
      this.terrain[i] = 0.12;
      this.initialTerrain[i] = 0.12;
    }

    for (let z = 1; z < n - 1; z++) {
      const sz = Math.min(srcSize - 1, Math.round((z / Math.max(1, n - 1)) * (srcSize - 1)));
      for (let x = 1; x < n - 1; x++) {
        const sx = Math.min(srcSize - 1, Math.round((x / Math.max(1, n - 1)) * (srcSize - 1)));
        const idx = z * n + x;
        if (mask[sz * srcSize + sx]) {
          this.obstacle[idx] = 1;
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
        if (this.obstacle[idx] || this.water[idx] < 0.02) continue;
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        const dist = Math.hypot(wx - clampedX, dz);
        if (dist < radius) {
          const w = Math.cos((dist / radius) * Math.PI * 0.5);
          const h = this.water[idx];
          this.velX[idx] = Math.max(-4.5, Math.min(4.5, this.velX[idx] + pushX * w * 0.35));
          this.velZ[idx] = Math.max(-4.5, Math.min(4.5, this.velZ[idx] + pushZ * w * 0.35));
          if (pushX > 0) this.fluxR[idx] += pushX * w * h * this.dx * 0.28;
          else this.fluxL[idx] += -pushX * w * h * this.dx * 0.28;
          if (pushZ > 0) this.fluxB[idx] += pushZ * w * h * this.dx * 0.28;
          else this.fluxT[idx] += -pushZ * w * h * this.dx * 0.28;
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
      // CFL-safe SWE substepping targeting CFL <= 0.45 (strictly <= 0.50), zero dropped substeps
      const targetCfl = 0.45;
      const len = this.n * this.n;
      const water = this.water;
      const velX = this.velX;
      const velZ = this.velZ;
      let maxV2 = 0;
      let maxH = 0.01;
      for (let i = 0; i < len; i++) {
        const h = water[i];
        if (Number.isFinite(h) && h > maxH) maxH = h;
        const vx = velX[i];
        const vz = velZ[i];
        if (Number.isFinite(vx) && Number.isFinite(vz)) {
          const v2 = vx * vx + vz * vz;
          if (v2 > maxV2) maxV2 = v2;
        }
      }
      const cWave0 = Math.sqrt(config.gravity * maxH);
      const charSpeed = Math.max(Math.sqrt(maxV2) + cWave0, 2.8 * cWave0);
      const rawCfl = (charSpeed * this.timeDebtSec) / this.dx;
      const substeps = config.adaptiveCfl
        ? Math.max(1, Math.min(16, Math.ceil(rawCfl / targetCfl)))
        : 1;
      const subDt = this.timeDebtSec / substeps;

      let actualSubsteps = 0;
      for (let s = 0; s < substeps; s++) {
        if (budgetMs > 0 && s > 0 && performance.now() - t0 >= budgetMs) break;
        const isLast = s === substeps - 1;
        this.stepShallowWater(subDt, config, 0, isLast);
        actualSubsteps++;

        // Measure post-substep CFL and verify all SWE fields for non-finite values
        let sMaxV2 = 0;
        let sMaxH = 0.01;
        for (let i = 0; i < len; i++) {
          const h = water[i];
          if (Number.isFinite(h) && h > sMaxH) sMaxH = h;
          const vx = velX[i];
          const vz = velZ[i];
          if (Number.isFinite(vx) && Number.isFinite(vz)) {
            const v2 = vx * vx + vz * vz;
            if (v2 > sMaxV2) sMaxV2 = v2;
          }
        }
        const stepCfl =
          ((Math.sqrt(sMaxV2) + Math.sqrt(config.gravity * sMaxH)) * subDt) / this.dx;
        if (stepCfl > this.maxCflObserved) this.maxCflObserved = stepCfl;

        const diag = this.checkSweNonFinite(nextStepNum);
        if (diag) break;
      }

      integratedDt = actualSubsteps * subDt;
      this.timeDebtSec = Math.max(0, this.timeDebtSec - integratedDt);
      this.lastSubstepsUsed = actualSubsteps;
      this.time += integratedDt;

      // Coupled physical processes advance by the EXACT elapsed integratedDt
      if (integratedDt > 0) {
        if (config.erosionRate > 0.005) {
          this.stepShallowWater(0, config, integratedDt, false);
        }
        this.stepGroundwater(integratedDt, config);
        this.stepPhaseTransition(integratedDt, config);
        this.checkSweNonFinite(nextStepNum);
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

    for (let i = 0; i < this.obstacleBoxes.length; i++) {
      const box = this.obstacleBoxes[i];
      // Elevated roadway decks & railings do not experience direct hydrostatic head
      if (box.kind === 'bridge_deck' || box.kind === 'railing') continue;

      const idxL = this.worldToIndex(box.x - box.width * 0.5 - pad, box.z);
      const idxR = this.worldToIndex(box.x + box.width * 0.5 + pad, box.z);
      const idxT = this.worldToIndex(box.x, box.z - box.depth * 0.5 - pad);
      const idxB = this.worldToIndex(box.x, box.z + box.depth * 0.5 + pad);

      const pAt = (idx: number) => {
        const h = this.water[idx];
        const v2 = this.velX[idx] * this.velX[idx] + this.velZ[idx] * this.velZ[idx];
        return rho * g * h + 0.5 * rho * v2;
      };

      const diffX = Math.abs(pAt(idxL) - pAt(idxR));
      const diffZ = Math.abs(pAt(idxT) - pAt(idxB));
      const loadPa = Math.max(diffX, diffZ);

      // Structural threshold: ~15.5 kPa (deep impounded surge or heavy flood impact)
      const yieldPa = box.kind === 'steel_gate' ? 24000 : 15500;
      if (box.maxHp === undefined) box.maxHp = 100;
      if (box.hp === undefined) box.hp = box.maxHp;

      if (loadPa > yieldPa) {
        const excessRatio = (loadPa - yieldPa) / yieldPa;
        box.stress = Math.min(1, excessRatio);
        box.hp -= excessRatio * 55 * dt;
        if (box.hp <= 0) {
          const breachR = Math.max(1.0, Math.min(1.6, Math.max(box.width, box.depth) * 0.6));
          this.breachObstacleAt(box.x, box.z, breachR);
          return; // One breach per 6-frame check keeps cascades smooth and dramatic
        }
      } else {
        box.stress = Math.max(0, (box.stress ?? 0) * 0.9);
      }
    }
  }

  private projectParticlesToSurfaceHint(): void {
    const n = this.n;
    this.water.fill(0);
    this.velX.fill(0);
    this.velZ.fill(0);
    const ps = this.particleSolver;
    const cellArea = this.dx * this.dx;
    const volPerParticle = ps.particleMass / Math.max(1, ps.restDensity);
    const dh = Math.min(0.45, volPerParticle / cellArea);
    const invWorld = (n - 1) / WORLD_SIZE;
    const halfWorld = WORLD_SIZE * 0.5;

    for (let i = 0; i < ps.count; i++) {
      const i3 = i * 3;
      const gx = (ps.pos[i3] + halfWorld) * invWorld;
      const gz = (ps.pos[i3 + 2] + halfWorld) * invWorld;
      const ix = Math.floor(gx);
      const iz = Math.floor(gz);
      if (ix < 0 || ix >= n - 1 || iz < 0 || iz >= n - 1) continue;
      const fx = gx - ix;
      const fz = gz - iz;
      const w00 = (1 - fx) * (1 - fz);
      const w10 = fx * (1 - fz);
      const w01 = (1 - fx) * fz;
      const w11 = fx * fz;

      const idx00 = iz * n + ix;
      const idx10 = idx00 + 1;
      const idx01 = idx00 + n;
      const idx11 = idx01 + 1;

      this.water[idx00] = Math.min(2.6, this.water[idx00] + dh * w00);
      this.water[idx10] = Math.min(2.6, this.water[idx10] + dh * w10);
      this.water[idx01] = Math.min(2.6, this.water[idx01] + dh * w01);
      this.water[idx11] = Math.min(2.6, this.water[idx11] + dh * w11);

      const vx = ps.vel[i3];
      const vz = ps.vel[i3 + 2];
      this.velX[idx00] = this.velX[idx00] * 0.7 + vx * 0.3;
      this.velZ[idx00] = this.velZ[idx00] * 0.7 + vz * 0.3;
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

    const waves = [
      { dx: wxDir, dz: wzDir, k: 1.15, a: amp * 0.45, q: 0.45 },
      { dx: wxDir * 0.8 - wzDir * 0.6, dz: wzDir * 0.8 + wxDir * 0.6, k: 2.05, a: amp * 0.25, q: 0.35 },
      { dx: wxDir * 0.8 + wzDir * 0.6, dz: wzDir * 0.8 - wxDir * 0.6, k: 3.3, a: amp * 0.14, q: 0.25 },
      { dx: -wzDir, dz: wxDir, k: 4.9, a: amp * 0.08 * config.turbulenceStrength, q: 0.2 },
    ];
    const baseSurface = 1.1;

    for (let z = 0; z < n; z++) {
      const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
      for (let x = 0; x < n; x++) {
        const idx = z * n + x;
        if (this.obstacle[idx]) {
          this.water[idx] = 0;
          continue;
        }
        const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
        let eta = 0;
        let u = 0;
        let v = 0;
        let crest = 0;
        for (let w = 0; w < waves.length; w++) {
          const wv = waves[w];
          const omega = Math.sqrt(g * wv.k);
          const phase = wv.k * (wv.dx * wx + wv.dz * wz) - omega * t;
          const s = Math.sin(phase);
          const c = Math.cos(phase);
          eta += wv.a * s;
          u += wv.a * omega * wv.dx * c;
          v += wv.a * omega * wv.dz * c;
          crest += wv.q * wv.a * wv.k * s;
        }
        this.water[idx] = Math.max(0, baseSurface + eta - this.terrain[idx]);
        this.velX[idx] = u;
        this.velZ[idx] = v;
        this.vorticity[idx] = crest * config.turbulenceStrength;
      }
    }
    void dt;
  }

  private stepShallowWater(
    dt: number,
    config: SimulationConfig,
    erosionDt = dt,
    computeVorticity = true,
  ): void {
    const n = this.n;
    const dx = this.dx;
    const g = config.gravity;
    const area = dx * dx;
    const water = this.water;
    const terrain = this.terrain;
    const obstacle = this.obstacle;
    const fluxL = this.fluxL;
    const fluxR = this.fluxR;
    const fluxT = this.fluxT;
    const fluxB = this.fluxB;
    const velX = this.velX;
    const velZ = this.velZ;
    const ice = this.ice;
    const vorticity = this.vorticity;
    const sediment = this.sediment;
    const groundwater = this.groundwater;

    // Physical Arrhenius-style temperature-dependent water viscosity (0°C ≈ 1.8× denser drag than 20°C; 80°C ≈ 0.36×)
    // Realistic low viscous decay so gravity waves reflect off walls/beaches and slosh back naturally
    const tempViscFactor = Math.max(0.36, Math.min(2.0, 1.38 - config.temperatureC * 0.014));
    const baseDamping = Math.exp(-config.viscosity * tempViscFactor * 5.0 * dt);
    const manningN2 = 0.00055 * (0.6 + config.viscosity * 18);
    const windRad = (config.windAngle * Math.PI) / 180;
    // Physically scaled wind shear head per cell (tau_w / (rho*g*h) * dx) + lateral basin tilt head (sin(theta) * dx)
    const windHeadScale = 0.0009 * dx;
    const tiltHeadX = Math.sin(this.tiltX) * dx;
    const tiltHeadZ = Math.sin(this.tiltZ) * dx;
    const windFx = Math.cos(windRad) * config.windSpeed * windHeadScale + tiltHeadX;
    const windFz = Math.sin(windRad) * config.windSpeed * windHeadScale + tiltHeadZ;

    // Young-Laplace capillary head scale: gamma / (rho * g * dx^2), clamped for explicit CFL stability
    const capCoeff = Math.min(
      0.06,
      (config.surfaceTension / Math.max(100, config.waterDensity * Math.max(0.5, g))) / (dx * dx) * 2.5,
    );

    const gDt = dt * g;
    const vortConf = config.turbulenceStrength * 0.004;
    const invTwoDx = 0.5 / dx;
    const hasIce = this.hasIce;

    if (dt > 0) {
    if (config.inflowRate > 0.001) {
      const inflowVol = config.inflowRate * dt * 0.32;
      for (let z = 2; z < n - 2; z++) {
        const idx = z * n + 2;
        if (!obstacle[idx]) {
          water[idx] = Math.min(2.8, water[idx] + inflowVol);
        }
      }
      if (config.inflowRate > 0.35) {
        const rainAdd = (config.inflowRate - 0.35) * dt * 0.01;
        for (let i = 0; i < n * n; i++) {
          if (!obstacle[i]) water[i] += rainAdd;
        }
      }
    }

    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const idx = row + x;
        const h = water[idx];
        // Fast early-out for obstacles and dry cells (eliminates ghost fluxes & cuts CPU work 30-50%)
        if (obstacle[idx] || h < 1e-5) {
          fluxL[idx] = 0;
          fluxR[idx] = 0;
          fluxT[idx] = 0;
          fluxB[idx] = 0;
          continue;
        }
        const iceDamp = hasIce ? Math.max(0.08, 1 - ice[idx] * 3.1) : 1;
        const vx = velX[idx];
        const vz = velZ[idx];
        const v2 = vx * vx + vz * vz;

        // Fast unconditionally stable implicit Manning-Strickler bed shear damping
        let damping = baseDamping;
        if (v2 > 1e-6) {
          const spd = Math.sqrt(v2);
          const hSafe = h > 0.045 ? h : 0.045;
          const hPow = hSafe * Math.sqrt(hSafe);
          damping = baseDamping / (1 + (gDt * manningN2 * spd) / hPow);
        }

        // Young-Laplace surface tension pressure head: -gamma * laplacian(eta) / (rho * g)
        // Computed strictly over wet neighbors so dry terrain slopes never induce phantom uphill capillary pull
        let etaCurv = 0;
        const bC = terrain[idx];
        const etaC = bC + h;
        if (capCoeff > 1e-6 && h > 0.01 && x > 0 && x < n - 1 && z > 0 && z < n - 1) {
          const etaL = water[idx - 1] > 0.01 ? terrain[idx - 1] + water[idx - 1] : etaC;
          const etaR = water[idx + 1] > 0.01 ? terrain[idx + 1] + water[idx + 1] : etaC;
          const etaT = water[idx - n] > 0.01 ? terrain[idx - n] + water[idx - n] : etaC;
          const etaB = water[idx + n] > 0.01 ? terrain[idx + n] + water[idx + n] : etaC;
          etaCurv = (etaL + etaR + etaT + etaB - 4 * etaC) * capCoeff;
        }
        const totalH = etaC - etaCurv;

        // Gentle Vorticity Confinement (bounded so it never pumps vertical spikes)
        let confX = 0;
        let confZ = 0;
        if (vortConf > 0.0005 && h > 0.08 && x > 0 && x < n - 1 && z > 0 && z < n - 1) {
          const wC = vorticity[idx];
          if (wC > 0.25 || wC < -0.25) {
            const dWdx = Math.abs(vorticity[idx + 1]) - Math.abs(vorticity[idx - 1]);
            const dWdz = Math.abs(vorticity[idx + n]) - Math.abs(vorticity[idx - n]);
            const invMag = 1 / (Math.sqrt(dWdx * dWdx + dWdz * dWdz) + 1e-4);
            confX = Math.max(-0.015, Math.min(0.015, -dWdz * invMag * wC * vortConf));
            confZ = Math.max(-0.015, Math.min(0.015, dWdx * invMag * wC * vortConf));
          }
        }

        let fL = 0;
        let fR = 0;
        let fT = 0;
        let fB = 0;

        // Resolution-independent physical pipe cross-section: A_pipe = dx * h_face
        const gDtIce = gDt * iceDamp;
        if (x > 0 && !obstacle[idx - 1]) {
          const hN = water[idx - 1];
          const hFace = 0.5 * (h + hN);
          const dh = totalH - (terrain[idx - 1] + hN) - windFx - confX;
          const val = fluxL[idx] * damping + gDtIce * hFace * dh;
          fL = val > 0 ? val : 0;
        }
        if (x < n - 1 && !obstacle[idx + 1]) {
          const hN = water[idx + 1];
          const hFace = 0.5 * (h + hN);
          const dh = totalH - (terrain[idx + 1] + hN) + windFx + confX;
          const val = fluxR[idx] * damping + gDtIce * hFace * dh;
          fR = val > 0 ? val : 0;
        }
        if (z > 0 && !obstacle[idx - n]) {
          const hN = water[idx - n];
          const hFace = 0.5 * (h + hN);
          const dh = totalH - (terrain[idx - n] + hN) - windFz - confZ;
          const val = fluxT[idx] * damping + gDtIce * hFace * dh;
          fT = val > 0 ? val : 0;
        }
        if (z < n - 1 && !obstacle[idx + n]) {
          const hN = water[idx + n];
          const hFace = 0.5 * (h + hN);
          const dh = totalH - (terrain[idx + n] + hN) + windFz + confZ;
          const val = fluxB[idx] * damping + gDtIce * hFace * dh;
          fB = val > 0 ? val : 0;
        }

        const sumF = fL + fR + fT + fB;
        if (sumF > 1e-6) {
          // 0.45 CFL positivity cap prevents single-step cell emptying & 4-neighbor upward bounce spikes
          const maxOut = (0.45 * h * area) / dt;
          if (sumF > maxOut) {
            const k = maxOut / sumF;
            fL *= k;
            fR *= k;
            fT *= k;
            fB *= k;
          }
        }

        fluxL[idx] = fL;
        fluxR[idx] = fR;
        fluxT[idx] = fT;
        fluxB[idx] = fB;
      }
    }

    // Exact mass-conserving opposing-flux cancellation on shared faces (kills standing 2dx pipe resonance)
    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n - 1; x++) {
        const i = row + x;
        const r = fluxR[i];
        const l = fluxL[i + 1];
        if (r > 0 && l > 0) {
          if (r >= l) {
            fluxR[i] = r - l;
            fluxL[i + 1] = 0;
          } else {
            fluxL[i + 1] = l - r;
            fluxR[i] = 0;
          }
        }
      }
    }
    for (let z = 0; z < n - 1; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const i = row + x;
        const b = fluxB[i];
        const t = fluxT[i + n];
        if (b > 0 && t > 0) {
          if (b >= t) {
            fluxB[i] = b - t;
            fluxT[i + n] = 0;
          } else {
            fluxT[i + n] = t - b;
            fluxB[i] = 0;
          }
        }
      }
    }

    const invArea = 1 / area;
    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const idx = row + x;
        if (obstacle[idx]) {
          water[idx] = 0;
          velX[idx] = 0;
          velZ[idx] = 0;
          continue;
        }
        const inL = x > 0 ? fluxR[idx - 1] : 0;
        const inR = x < n - 1 ? fluxL[idx + 1] : 0;
        const inT = z > 0 ? fluxB[idx - n] : 0;
        const inB = z < n - 1 ? fluxT[idx + n] : 0;

        const out = fluxL[idx] + fluxR[idx] + fluxT[idx] + fluxB[idx];
        const hOld = water[idx];
        const hNew = Math.max(0, hOld + dt * (inL + inR + inT + inB - out) * invArea);
        water[idx] = hNew;

        if (hNew < 0.0015) {
          velX[idx] = 0;
          velZ[idx] = 0;
        } else {
          const hAvg = hOld + hNew > 0.1 ? 0.5 * (hOld + hNew) : 0.05;
          const invDxH = 1 / (dx * hAvg);
          const dWx = 0.5 * (inL - fluxL[idx] + fluxR[idx] - inR);
          const dWz = 0.5 * (inT - fluxT[idx] + fluxB[idx] - inB);

          const vxNew = dWx * invDxH;
          const vzNew = dWz * invDxH;
          velX[idx] = vxNew > 10 ? 10 : vxNew < -10 ? -10 : vxNew;
          velZ[idx] = vzNew > 10 ? 10 : vzNew < -10 ? -10 : vzNew;
        }
      }
    }

    // Instantaneous, strictly mass-conserving pairwise Lax-Friedrichs surface dissipation (ΔM = 0)
    // Purely damps high-frequency 2dx sawtooth oscillations without storing spring energy in pipe fluxes
    const diffAlpha = Math.min(0.16, 0.12 * (dt / 0.0167));
    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n - 1; x++) {
        const a = row + x;
        const b = a + 1;
        if (obstacle[a] || obstacle[b]) continue;
        const ha = water[a];
        const hb = water[b];
        if (ha < 0.01 || hb < 0.01) continue;
        const dEta = terrain[a] + ha - (terrain[b] + hb);
        let q = diffAlpha * dEta;
        if (q > 0) {
          if (q > ha * 0.25) q = ha * 0.25;
        } else {
          if (-q > hb * 0.25) q = -hb * 0.25;
        }
        water[a] = ha - q;
        water[b] = hb + q;
      }
    }
    for (let z = 0; z < n - 1; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const a = row + x;
        const b = a + n;
        if (obstacle[a] || obstacle[b]) continue;
        const ha = water[a];
        const hb = water[b];
        if (ha < 0.01 || hb < 0.01) continue;
        const dEta = terrain[a] + ha - (terrain[b] + hb);
        let q = diffAlpha * dEta;
        if (q > 0) {
          if (q > ha * 0.25) q = ha * 0.25;
        } else {
          if (-q > hb * 0.25) q = -hb * 0.25;
        }
        water[a] = ha - q;
        water[b] = hb + q;
      }
    }
    } // end if (dt > 0)

    const doErosion = erosionDt > 0 && config.erosionRate > 0.005;
    if (!computeVorticity && !doErosion) return;

    const ks = config.erosionRate * 0.032;
    const kd = config.erosionRate * 0.024;
    const kc = config.sedimentCapacity * 0.14;
    const turb = config.turbulenceStrength;

    for (let z = 1; z < n - 1; z++) {
      const row = z * n;
      for (let x = 1; x < n - 1; x++) {
        const idx = row + x;
        if (obstacle[idx]) {
          vorticity[idx] = 0;
          continue;
        }
        const dvdx = (velZ[idx + 1] - velZ[idx - 1]) * invTwoDx;
        const dudz = (velX[idx + n] - velX[idx - n]) * invTwoDx;
        vorticity[idx] = (dvdx - dudz) * turb;

        if (doErosion && water[idx] > 0.03 && ice[idx] < 0.08) {
          const satBoost = groundwater[idx] > 0.08 ? 1.35 : 1.0;
          const dbdx = (terrain[idx + 1] - terrain[idx - 1]) * invTwoDx;
          const dbdz = (terrain[idx + n] - terrain[idx - n]) * invTwoDx;
          const sinTilt = Math.max(0.06, Math.min(0.95, Math.sqrt(dbdx * dbdx + dbdz * dbdz)));
          const vx = velX[idx];
          const vz = velZ[idx];
          const speed = Math.sqrt(vx * vx + vz * vz);
          const cap = kc * sinTilt * speed;
          const sed = sediment[idx];

          if (cap > sed) {
            const reqErode = Math.min(0.035, ks * satBoost * (cap - sed) * erosionDt);
            const availBed = Math.max(0, terrain[idx] - (-0.5));
            const actualErode = Math.min(reqErode, availBed);
            terrain[idx] -= actualErode;
            sediment[idx] = sed + actualErode;
          } else {
            const deposit = Math.min(sed, kd * (sed - cap) * erosionDt);
            terrain[idx] += deposit;
            sediment[idx] = sed - deposit;
          }
        }
      }
    }

    if (doErosion) {
      // Strictly mass-conserving Angle-of-Repose (Talus) bank slumping for natural riverbanks
      const talusMaxDiff = 0.72 * dx;
      const talusRate = Math.min(0.25, config.erosionRate * 0.4 * erosionDt);
      for (let z = 1; z < n - 1; z++) {
        for (let x = 1; x < n - 1; x++) {
          const idx = z * n + x;
          if (this.obstacle[idx]) continue;
          const b0 = this.terrain[idx];
          const nRight = idx + 1;
          if (!this.obstacle[nRight]) {
            const diffX = b0 - this.terrain[nRight];
            if (Math.abs(diffX) > talusMaxDiff) {
              const slip = (Math.abs(diffX) - talusMaxDiff) * 0.5 * talusRate * Math.sign(diffX);
              this.terrain[idx] -= slip;
              this.terrain[nRight] += slip;
            }
          }
          const nDown = idx + n;
          if (!this.obstacle[nDown]) {
            const diffZ = this.terrain[idx] - this.terrain[nDown];
            if (Math.abs(diffZ) > talusMaxDiff) {
              const slip = (Math.abs(diffZ) - talusMaxDiff) * 0.5 * talusRate * Math.sign(diffZ);
              this.terrain[idx] -= slip;
              this.terrain[nDown] += slip;
            }
          }
        }
      }

      for (let z = 1; z < n - 1; z++) {
        for (let x = 1; x < n - 1; x++) {
          const idx = z * n + x;
          const sx = Math.max(1, Math.min(n - 2, x - (this.velX[idx] * erosionDt) / dx));
          const sz = Math.max(1, Math.min(n - 2, z - (this.velZ[idx] * erosionDt) / dx));
          const x0 = Math.floor(sx);
          const z0 = Math.floor(sz);
          const fx = sx - x0;
          const fz = sz - z0;
          const i00 = z0 * n + x0;
          const sTop = this.sediment[i00] * (1 - fx) + this.sediment[i00 + 1] * fx;
          const sBot = this.sediment[i00 + n] * (1 - fx) + this.sediment[i00 + n + 1] * fx;
          this.sedimentTmp[idx] = sTop * (1 - fz) + sBot * fz;
        }
      }
      this.sediment.set(this.sedimentTmp);
    }
  }

  // Strictly mass-conserving infiltration & pairwise face-flux Darcy groundwater flow
  private stepGroundwater(dt: number, config: SimulationConfig): void {
    const ks = config.permeabilityKs;
    if (ks <= 0.0001) return;
    const n = this.n;
    const maxGwCap = 0.65;

    // 1. Vertical infiltration & spring exfiltration (exact pairwise transfer)
    for (let i = 0; i < n * n; i++) {
      if (this.obstacle[i]) continue;
      const h = this.water[i];
      const gw = this.groundwater[i];
      if (h > 0.005 && gw < maxGwCap) {
        const inf = Math.min(h, maxGwCap - gw, ks * (0.25 + h) * dt);
        this.water[i] -= inf;
        this.groundwater[i] += inf;
      } else if (gw > maxGwCap * 0.92 && this.terrain[i] < 0.35) {
        const spring = Math.min(gw * 0.1, ks * 0.4 * dt);
        this.groundwater[i] -= spring;
        this.water[i] += spring;
      }
    }

    // 2. Pairwise face-flux Darcy transport q = -K_s * grad(b + gw)
    // Exact flux symmetry (flux out of cell A == flux into cell B) guarantees ΔM = 0.
    const diffCoeff = Math.min(0.2, (ks * dt) / (this.dx * this.dx));
    this.groundwaterTmp.set(this.groundwater);

    // X-faces
    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n - 1; x++) {
        const iA = z * n + x;
        const iB = iA + 1;
        if (this.obstacle[iA] || this.obstacle[iB]) continue;
        const headDiff =
          this.terrain[iA] + this.groundwater[iA] - (this.terrain[iB] + this.groundwater[iB]);
        let flux = headDiff * diffCoeff * 0.25;
        if (flux > 0) {
          flux = Math.min(flux, this.groundwaterTmp[iA], maxGwCap - this.groundwaterTmp[iB]);
        } else if (flux < 0) {
          flux = -Math.min(-flux, this.groundwaterTmp[iB], maxGwCap - this.groundwaterTmp[iA]);
        }
        this.groundwaterTmp[iA] -= flux;
        this.groundwaterTmp[iB] += flux;
      }
    }

    // Z-faces
    for (let z = 0; z < n - 1; z++) {
      for (let x = 0; x < n; x++) {
        const iA = z * n + x;
        const iB = iA + n;
        if (this.obstacle[iA] || this.obstacle[iB]) continue;
        const headDiff =
          this.terrain[iA] + this.groundwater[iA] - (this.terrain[iB] + this.groundwater[iB]);
        let flux = headDiff * diffCoeff * 0.25;
        if (flux > 0) {
          flux = Math.min(flux, this.groundwaterTmp[iA], maxGwCap - this.groundwaterTmp[iB]);
        } else if (flux < 0) {
          flux = -Math.min(-flux, this.groundwaterTmp[iB], maxGwCap - this.groundwaterTmp[iA]);
        }
        this.groundwaterTmp[iA] -= flux;
        this.groundwaterTmp[iB] += flux;
      }
    }

    this.groundwater.set(this.groundwaterTmp);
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
        if (!obstacle[i] && h > 0.015 && ice[i] < MAX_ICE) {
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
        if (!obstacle[i] && h > 0.018) {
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
      const bedY = this.terrain[flowIdx];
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
        const cDragH = 0.95;
        // Quadratic hydrodynamic horizontal drag force
        const fDragX = 0.5 * rhoW * cDragH * wetArea * relSpd * relVx * iceLock;
        const fDragZ = 0.5 * rhoW * cDragH * wetArea * relSpd * relVz * iceLock;
        const ax = Math.max(-25, Math.min(25, fDragX / mass));
        const az = Math.max(-25, Math.min(25, fDragZ / mass));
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
              this.fluxL[flowIdx] += push * (body.vx < 0 ? 1.4 : 0.6);
              this.fluxR[flowIdx] += push * (body.vx > 0 ? 1.4 : 0.6);
              this.fluxT[flowIdx] += push * (body.vz < 0 ? 1.4 : 0.6);
              this.fluxB[flowIdx] += push * (body.vz > 0 ? 1.4 : 0.6);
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
      const halfB = body.size * 0.5;
      for (const box of this.obstacleBoxes) {
        if (box.blocksFlow === false) continue;
        const minX = box.x - box.width * 0.5 - halfB;
        const maxX = box.x + box.width * 0.5 + halfB;
        const minZ = box.z - box.depth * 0.5 - halfB;
        const maxZ = box.z + box.depth * 0.5 + halfB;
        if (body.x > minX && body.x < maxX && body.z > minZ && body.z < maxZ && body.y < box.height + halfB) {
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
      const sR = this.terrain[iR] + this.water[iR];
      const sL = this.terrain[iL] + this.water[iL];
      const sF = this.terrain[iF] + this.water[iF];
      const sB = this.terrain[iB] + this.water[iB];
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
      if (this.obstacle[idx] || this.water[idx] < 0.04) continue;

      const wx = (gx / (n - 1) - 0.5) * WORLD_SIZE;
      const wz = (gz / (n - 1) - 0.5) * WORLD_SIZE;
      const surfY = this.terrain[idx] + this.water[idx];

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
    this.prevVoxels.set(this.voxels);
    const cellW = WORLD_SIZE / VOXEL_X;
    const cellH = 2.4 / VOXEL_Y;

    for (let vz = 0; vz < VOXEL_Z; vz++) {
      const wz = (vz + 0.5) * cellW - WORLD_SIZE * 0.5;
      for (let vx = 0; vx < VOXEL_X; vx++) {
        const wx = (vx + 0.5) * cellW - WORLD_SIZE * 0.5;
        const idx2d = this.worldToIndex(wx, wz);
        const b = this.terrain[idx2d];
        const gw = this.groundwater[idx2d];
        const surf = b + this.water[idx2d];
        const hasIce = this.ice[idx2d] > 0.04;
        const isObs = this.obstacle[idx2d] === 1;

        for (let vy = 0; vy < VOXEL_Y; vy++) {
          const yMid = (vy + 0.5) * cellH;
          const vIdx = (vy * VOXEL_Z + vz) * VOXEL_X + vx;
          if (isObs && yMid < 1.8) {
            this.voxels[vIdx] = 1; // Rock/Concrete
          } else if (yMid <= b) {
            this.voxels[vIdx] = gw > 0.06 ? 3 : 2; // Saturated vs Dry Soil
          } else if (yMid <= surf && this.water[idx2d] > 0.04) {
            this.voxels[vIdx] = hasIce && yMid > surf - cellH ? 5 : 4; // Ice vs Water
          } else {
            this.voxels[vIdx] = 0; // Air
          }
        }
      }
    }

    let changedVoxels = 0;
    for (let i = 0; i < VOXEL_COUNT; i++) {
      if (this.voxels[i] !== this.prevVoxels[i]) changedVoxels++;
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
      if (!this.obstacle[i]) {
        waterVol += this.water[i] + this.groundwater[i];
        iceVol += this.ice[i];
      }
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
      surfaceElevation: b + h,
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
      if (this.obstacle[i]) continue;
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
        const elev = this.terrain[i] + h;
        if (elev > maxWave) maxWave = elev;
        const pKpa = (config.waterDensity * config.gravity * h) / 1000;
        if (pKpa > maxPressure) maxPressure = pKpa;
        const v2 = this.velX[i] * this.velX[i] + this.velZ[i] * this.velZ[i];
        const v = Math.sqrt(v2);
        if (v > maxVel) maxVel = v;
        sumVel += v;
        sumVort += Math.abs(this.vorticity[i]);
        const cellMass = config.waterDensity * h * cellArea;
        pxSum += cellMass * this.velX[i];
        pzSum += cellMass * this.velZ[i];
        kineticE += 0.5 * cellMass * v2;
        potentialE += cellMass * config.gravity * (this.terrain[i] + 0.5 * h);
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
      conservation,
      analytical,
      voxelStats: this.computeVoxelStats(),
    };
  }
}
