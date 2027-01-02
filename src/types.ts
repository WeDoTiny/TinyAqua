import type { HydrodynamicImpactMetrics } from './services/hydrodynamicImpact';

export type SolverMode =
  | 'swe'
  | 'sph'
  | 'pbf'
  | 'flip'
  | 'apic'
  | 'mpm'
  | 'gerstner';

export type RenderMode =
  | 'pbr'
  | 'toon'
  | 'pressure'
  | 'velocity'
  | 'froude'
  | 'molecular'
  | 'erosion'
  | 'wireframe';

export type ToolMode =
  | 'orbit'
  | 'tilt'
  | 'water'
  | 'destroy'
  | 'impulse'
  | 'terrain'
  | 'voxel'
  | 'probe';

export type InspectorTab =
  | 'lab'
  | 'ai'
  | 'physics'
  | 'system'
  | 'verification'
  | 'benchmark'
  | 'docs';

export type ObstacleLayout =
  | 'none'
  | 'bridge'
  | 'dam'
  | 'sluice'
  | 'pillars'
  | 'harbor'
  | 'channel';

export type SimulationConfig = {
  presetId: string;
  solverMode: SolverMode;
  renderMode: RenderMode;
  gridSize: 32 | 48 | 64 | 80 | 96;
  particleCount: 256 | 512 | 900 | 1400;
  adaptiveCfl: boolean;
  gravity: number; // m/s^2
  waterDensity: number; // kg/m^3
  viscosity: number; // dynamic/kinematic viscosity factor
  surfaceTension: number; // N/m (water @ 20C = 0.0728)
  contactAngleDeg: number; // degrees
  permeabilityKs: number; // Darcy conductivity
  windSpeed: number; // m/s
  windAngle: number; // degrees
  waveAmplitude: number; // m
  turbulenceStrength: number;
  inflowRate: number;
  erosionRate: number;
  sedimentCapacity: number;
  temperatureC: number; // -20 to 120 °C
  obstacleLayout: ObstacleLayout;
  destructionEnabled?: boolean;
  voxelMode: boolean;
  showGroundwater: boolean;
  showForceVectors: boolean;
  showVelocityField?: boolean;
  showParticles: boolean;
  buoyancyBodyDensity: number; // kg/m^3
  buoyancyEnabled: boolean;
  seed: number;
};

export type NonFiniteDiagnostic = {
  step: number;
  field: string;
  index: number;
  value: number;
};

export type ConservationMetrics = {
  initialMassKg: number;
  currentMassKg: number;
  surfaceWaterMassKg: number;
  groundwaterMassKg: number;
  evaporatedMassKg: number;
  massErrorPct: number;
  totalMomentumKgMs: number;
  kineticEnergyJ: number;
  potentialEnergyJ: number;
  elasticEnergyJ?: number;
  totalEnergyJ: number;
  cflNumber: number;
  substepsUsed: number;
  maxVelocityMs: number;
  isStable: boolean;
  hasNaN: boolean;
  firstNonFinite?: NonFiniteDiagnostic | null;
  timeDebtSec?: number;
  integratedDt?: number;
  stepCount: number;
};

export type AnalyticalReference = {
  hydrostaticPressureAtProbeKpa: number;
  shallowWaveCelerityMs: number;
  jurinCapillaryRiseMm: number;
  ritterDamFrontVelocityMs: number;
};

export type VoxelStats = {
  totalVoxels: number;
  solidVoxels: number;
  saturatedSoilVoxels: number;
  waterVoxels: number;
  iceVoxels: number;
  activeChunks: number;
  totalChunks: number;
  rawBytes: number;
  rleCompressedBytes: number;
  compressionRatio: number;
  activeCellRatioPct: number;
  dirtyChunkStreamBytesPerSec: number;
};

export type HardwareCapabilities = {
  webgl2Supported: boolean;
  webgpuSupported: boolean;
  maxTextureSize: number;
  hardwareConcurrency: number;
};

export type TelemetrySample = {
  time: number;
  fps: number;
  physicsMs: number;
  avgDepth: number;
  maxWaveHeight: number;
  avgVelocity: number;
  maxPressureKpa: number;
  turbulenceIndex: number;
  sedimentMassKg: number;
  iceCoveragePct: number;
  evaporationRateLs: number;
  kineticEnergyJ: number;
  triangles: number;
  maxFroude?: number;
  impact?: HydrodynamicImpactMetrics;
  conservation: ConservationMetrics;
  analytical: AnalyticalReference;
  voxelStats: VoxelStats;
};

export type ProbeData = {
  x: number;
  z: number;
  waterDepth: number;
  groundwaterDepth: number;
  terrainHeight: number;
  surfaceElevation: number;
  pressureKpa: number;
  analyticalPressureKpa: number;
  dynamicPressureKpa: number;
  totalPressureKpa: number;
  froudeNumber: number;
  reynoldsNumber: number;
  velocityMs: number;
  vorticity: number;
  sediment: number;
  erosionDelta: number;
  iceThickness: number;
  temperatureC: number;
  phase: 'Eis' | 'Flüssig' | 'Dampf';
};

export type BenchmarkResult = {
  id: string;
  timestamp: string;
  scenarioName: string;
  solverMode: SolverMode;
  gridSize: number;
  particleCount: number;
  framesSimulated: number;
  dtFixed: number;
  integratedSimSeconds?: number;
  timeDebtSeconds?: number;
  measuredAvgStepMs: number;
  measuredP95StepMs: number;
  measuredMaxStepMs: number;
  exceeded10msCount?: number;
  achievableSimHz: number;
  measuredMemoryBytes: number;
  massErrorPct: number;
  finalCfl: number;
  maxCfl?: number;
  hasNonFinite?: boolean;
  firstNonFiniteNote?: string | null;
  totalEnergyJ: number;
  isStable: boolean;
  seed: number;
};

export type ValidationTestResult = {
  id: string;
  title: string;
  category:
    | 'Erhaltung'
    | 'Analytisch'
    | 'Konvergenz'
    | 'Stabilität'
    | 'Grenzen'
    | 'Solver-Test'
    | 'Kompression'
    | 'Skalierung';
  passed: boolean;
  measuredSummary: string;
  referenceSummary: string;
  details: string;
  durationMs: number;
};

export type CompressionMethodResult = {
  method: 'Rohdaten' | 'RLE' | '3-Bit-Palette' | 'Delta-XOR + RLE';
  bytes: number;
  ratio: number;
  encodeMs: number;
  decodeMs: number;
  verifiedLossless: boolean;
};

export type PersistentWorldMetrics = {
  worldChunksX: number;
  worldChunksZ: number;
  totalChunks: number;
  worldAreaKm2: number;
  activeWetChunks: number;
  dormantChunks: number;
  stepMs: number;
  memoryBytes: number;
  massErrorPct: number;
};

export type ScalingLimitPoint = {
  label: string;
  activeCellsOrParticles: number;
  measuredStepMs: number;
  measuredMemoryKb: number;
  fits60Hz: boolean;
  fits30Hz: boolean;
};

export type GpuBenchmarkPoint = {
  label: string;
  gridSize: number;
  activeCells: number;
  measuredStepMs: number;
  measuredVramKb: number;
  textureFormat: string;
  fits60Hz: boolean;
  fits30Hz: boolean;
};

export type DataStructureBenchResult = {
  name: string;
  memoryBytes: number;
  savingsVsDense: number;
  buildMs: number;
  iterateWetMs: number;
  supportsOverhangs: boolean;
};

export type FeschScaleTierResult = {
  tierLabel: string; // e.g. '10k', '100k', '1M', '10M', '100M'
  dims: string;
  representedVoxels: number;
  storedVoxels: number;
  activeVoxels: number;
  simulatedVoxelsPerStep: number;
  spanCount: number;
  avgSpansPerWetColumn: number;
  feschMemoryKb: number;
  denseEquivalentMb: number;
  stepMs: number;
  massErrorPct: number;
};

export type FeschFragmentationCase = {
  regime: 'Best-Case (Geschichtet)' | 'Durchschnitt (Höhlen)' | 'Worst-Case (3D-Gischt)';
  avgSpansPerCol: number;
  denseBytes: number;
  vdbBytes: number;
  feschBytes: number;
  denseIterMs: number;
  vdbIterMs: number;
  feschIterMs: number;
  feschWinsMemory: boolean;
  verdict: string;
};

export type FeschLongTermHorizon = {
  horizonLabel: '10 Minuten' | '6 Stunden' | '7 Tage';
  simulatedSeconds: number;
  stepsExecuted: number;
  dtSeconds: number;
  wallClockMs: number;
  massErrorPct: number;
  hasNaN: boolean;
  passed: boolean;
};

export type FeschResearchReport = {
  measuredAt: string;
  scaleTiers: FeschScaleTierResult[];
  fragmentationCases: FeschFragmentationCase[];
  longTermHorizons: FeschLongTermHorizon[];
  splitMergeMassErrPct: number;
  confinedPressurePassed: boolean;
  trappedAirResistanceRatio: number;
  losslessRoundTripExact: boolean;
};

export type ScalingLimitReport = {
  measuredAt: string;
  sweLimits: ScalingLimitPoint[];
  particleLimits: ScalingLimitPoint[];
  gpuSupported: boolean;
  gpuFormatNote: string;
  gpuLimits: GpuBenchmarkPoint[];
  dataStructures: DataStructureBenchResult[];
  compressionResults: CompressionMethodResult[];
  persistentWorld: PersistentWorldMetrics;
  maxSweCells60Hz: number;
  maxParticles60Hz: number;
  maxGpuCells60Hz: number;
};

export type AuditCorrection = {
  id: string;
  solver: string;
  defect: string;
  correction: string;
  reference: string;
};

export type ExperimentPreset = {
  id: string;
  name: string;
  shortTag: string;
  category: 'referenz' | 'katastrophe' | 'physik' | 'voxel';
  description: string;
  config: Partial<SimulationConfig>;
  terrainType:
    | 'basin'
    | 'river'
    | 'dam_valley'
    | 'tsunami_coast'
    | 'thermal_caldera'
    | 'flat_reference';
  initialWaterLevel: number;
  damBreak?: boolean;
  tsunamiPulse?: boolean;
};

export type SolverDocEntry = {
  id: SolverMode;
  name: string;
  classification: 'Eulerisch' | 'Lagrangesch' | 'Hybrid' | 'Analytisch (Visuell)';
  costTag: string;
  summary: string;
  governingEquations: string[];
  references: string[];
  assumptions: string[];
  limitations: string[];
  engineUseCase: string;
};

export type WaterSystemParams = {
  salinityPsu: number; // 0 (Süßwasser) bis 40 PSU (Meerwasser/Salzsee)
  co2Ppm: number; // 280 (vorindustriell) bis 900 ppm
  nutrientLoadMgL: number; // Nitrat/Phosphat-Äquivalent (0..25 mg/L)
  urbanSealingPct: number; // Bodenversiegelung (0..95 %)
  humanWithdrawalMmYr: number; // Trinkwasser, Agrar, Industrie (0..900 mm/a)
  globalWarmingDeltaC: number; // Klimaerwärmung Delta T (0..4.5 °C)
};

export type CustomScenario = {
  id: string;
  name: string;
  description: string;
  terrainType: ExperimentPreset['terrainType'];
  initialWaterLevel: number;
  damBreak: boolean;
  tsunamiPulse: boolean;
  config: SimulationConfig;
  heightmapMedia?: PersistedMediaRef | null;
  heightScale?: number;
  heightInvert?: boolean;
};

export type PersistedMediaRef = {
  mediaId: string;
  mimeType: string;
  name: string;
};

export type ImageModelChoice =
  | '🍌 Nano Banana 3'
  | '🍌 Nano Banana 2.1'
  | '🍌 Nano Banana 2 Lite';

export type ProbeHistoryPoint = {
  t: number;
  depth: number;
  speed: number;
  pressureKpa: number;
  froude: number;
};

export type LocalAiPersistedState = {
  scenarioPrompt: string;
  imageModel: ImageModelChoice;
  aiTerrainTex: PersistedMediaRef | null;
  aiConcreteTex: PersistedMediaRef | null;
  aiAsphaltTex: PersistedMediaRef | null;
  depthMedia: PersistedMediaRef | null;
  depthHeightScale: number;
  depthInvert: boolean;
  cvMedia: PersistedMediaRef | null;
  cvMode: 'walls' | 'edges';
  cvThreshold: number;
  cvInvert: boolean;
  handSensitivity: number;
};

export type GraphicsBackendPreference = 'auto' | 'webgpu' | 'webgl2' | 'cpu2d';
export type ActiveGraphicsBackend = 'webgpu' | 'webgl2' | 'cpu2d';
export type ToneMappingMode = 'agx' | 'aces';

export type GraphicsSettings = {
  backendPreference: GraphicsBackendPreference;
  renderScale: number; // 0.5 .. 2.0 (decoupled from simulation grid & dt)
  adaptiveResolution: boolean;
  toneMapping: ToneMappingMode;
  enableSsr: boolean;
  enableGtao: boolean;
  enablePcss: boolean;
  enableCaustics: boolean;
  enableVolumetricFog: boolean;
  enableBloom: boolean;
  enableTaa: boolean;
};

export type GpuRuntimeDiagnostics = {
  activeBackend: ActiveGraphicsBackend;
  webgpuAvailable: boolean;
  webgl2Available: boolean;
  adapterName: string;
  adapterVendor: string;
  adapterArch: string;
  maxTextureDimension2D: number;
  maxBufferSizeMb: number;
  features: string[];
  timestampQuerySupported: boolean;
  pipelineStatus: 'ok' | 'fallback' | 'error';
  fallbackReason: string | null;
  renderWidth: number;
  renderHeight: number;
  renderScaleActual: number;
  renderCpuMs: number;
  renderGpuMs: number | null;
  frameMs: number;
  fps: number;
  drawCalls: number;
  gpuMemoryEstimateKb: number;
};

export type PersistedAppState = {
  config: SimulationConfig;
  activeTab: InspectorTab;
  systemParams?: WaterSystemParams;
  graphics?: GraphicsSettings;
  validationSuiteVersion?: string;
  localAi: LocalAiPersistedState;
  customScenarios: CustomScenario[];
  benchmarks: BenchmarkResult[];
  validationResults: ValidationTestResult[];
  scalingReport: ScalingLimitReport | null;
  feschReport: FeschResearchReport | null;
  hasSeenIntro: boolean;
};
