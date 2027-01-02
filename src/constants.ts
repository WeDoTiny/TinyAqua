import { DEFAULT_WATER_SYSTEM_PARAMS } from './services/waterSystemsModel';
import type {
  ExperimentPreset,
  GraphicsSettings,
  PersistedAppState,
  RenderMode,
  SimulationConfig,
  SolverDocEntry,
} from './types';

export const VALIDATION_SUITE_VERSION = 'pass02-15';

export const DEFAULT_GRAPHICS_SETTINGS: GraphicsSettings = {
  backendPreference: 'auto',
  renderScale: 1.0,
  adaptiveResolution: true,
  toneMapping: 'agx',
  enableSsr: true,
  enableGtao: true,
  enablePcss: true,
  enableCaustics: true,
  enableVolumetricFog: true,
  enableBloom: true,
  enableTaa: true,
};

export const DEFAULT_CONFIG: SimulationConfig = {
  presetId: 'dam_flood',
  solverMode: 'swe',
  renderMode: 'pbr',
  gridSize: 48,
  particleCount: 512,
  adaptiveCfl: true,
  gravity: 9.81,
  waterDensity: 1000,
  viscosity: 0.02,
  surfaceTension: 0.0728,
  contactAngleDeg: 25,
  permeabilityKs: 0.015,
  windSpeed: 3.5,
  windAngle: 25,
  waveAmplitude: 0.35,
  turbulenceStrength: 0.7,
  inflowRate: 0.0,
  erosionRate: 0.55,
  sedimentCapacity: 0.75,
  temperatureC: 18,
  obstacleLayout: 'dam',
  destructionEnabled: true,
  voxelMode: false,
  showGroundwater: true,
  showForceVectors: true,
  showVelocityField: false,
  showParticles: true,
  buoyancyBodyDensity: 520,
  buoyancyEnabled: true,
  seed: 4201,
};

export const IMAGE_MODEL_OPTIONS = [
  { id: '🍌 Nano Banana 3' as const, label: 'Nano Banana 3', tag: 'Standard' },
  { id: '🍌 Nano Banana 2.1' as const, label: 'Nano Banana 2.1', tag: 'Ausgewogen' },
  { id: '🍌 Nano Banana 2 Lite' as const, label: 'Nano Banana 2 Lite', tag: 'Schnell' },
];

export const DEFAULT_LOCAL_AI_STATE = {
  scenarioPrompt: '',
  imageModel: '🍌 Nano Banana 3' as const,
  aiTerrainTex: null,
  aiConcreteTex: null,
  aiAsphaltTex: null,
  depthMedia: null,
  depthHeightScale: 1.5,
  depthInvert: false,
  cvMedia: null,
  cvMode: 'walls' as const,
  cvThreshold: 128,
  cvInvert: false,
  handSensitivity: 1.0,
};

export const DEFAULT_PERSISTED_STATE: PersistedAppState = {
  config: DEFAULT_CONFIG,
  activeTab: 'lab',
  systemParams: DEFAULT_WATER_SYSTEM_PARAMS,
  localAi: DEFAULT_LOCAL_AI_STATE,
  customScenarios: [],
  benchmarks: [],
  validationResults: [],
  scalingReport: null,
  feschReport: null,
  hasSeenIntro: false,
};

export const EXPERIMENT_PRESETS: ExperimentPreset[] = [
  {
    id: 'dam_flood',
    name: 'Dammbruch & Sturzflut (Ritter-Test)',
    shortTag: 'Dammbruch',
    category: 'katastrophe',
    description:
      'Klassisches Referenz- & Katastrophenszenario: Gestaute Wassersäule bricht ins Tal. Vergleichbar mit der analytischen Ritter-Wellenfront.',
    terrainType: 'dam_valley',
    initialWaterLevel: 0.25,
    damBreak: true,
    config: {
      solverMode: 'swe',
      renderMode: 'pbr',
      windSpeed: 0,
      waveAmplitude: 0,
      turbulenceStrength: 0.85,
      inflowRate: 0,
      erosionRate: 0.8,
      sedimentCapacity: 0.9,
      permeabilityKs: 0.01,
      temperatureC: 16,
      obstacleLayout: 'dam',
      voxelMode: false,
      buoyancyEnabled: true,
      buoyancyBodyDensity: 520,
    },
  },
  {
    id: 'bridge_test',
    name: 'Brücken- & Pfeiler-Testplattform',
    shortTag: 'Brücke',
    category: 'physik',
    description:
      'Fließendes Flussbett unter einer 3D-Pfeilerbrücke: Ideal zum Testen von Umströmung, Kármán-Wirbeln, Hochwasser & Aggregatzuständen.',
    terrainType: 'river',
    initialWaterLevel: 0.68,
    config: {
      solverMode: 'swe',
      renderMode: 'pbr',
      windSpeed: 2.0,
      waveAmplitude: 0.15,
      turbulenceStrength: 0.9,
      inflowRate: 0.45,
      erosionRate: 0.45,
      sedimentCapacity: 0.7,
      permeabilityKs: 0.012,
      temperatureC: 18,
      obstacleLayout: 'bridge',
      voxelMode: false,
      buoyancyEnabled: true,
      buoyancyBodyDensity: 500,
    },
  },
  {
    id: 'hydrostatic_ref',
    name: 'Hydrostatik & Massenerhaltung',
    shortTag: 'Referenz',
    category: 'referenz',
    description:
      'Geschlossenes ebenes Becken ohne Zufluss/Wind zur exakten Überprüfung von Massenerhaltung (ΔM ≈ 0 %), Impuls und P = ρ·g·h.',
    terrainType: 'flat_reference',
    initialWaterLevel: 1.0,
    config: {
      solverMode: 'pbf',
      renderMode: 'pressure',
      windSpeed: 0,
      waveAmplitude: 0,
      turbulenceStrength: 0.2,
      inflowRate: 0,
      erosionRate: 0,
      sedimentCapacity: 0,
      permeabilityKs: 0,
      temperatureC: 20,
      obstacleLayout: 'none',
      voxelMode: false,
      buoyancyEnabled: true,
      buoyancyBodyDensity: 600,
    },
  },
  {
    id: 'tsunami_coast',
    name: 'Tsunami-Auflauf & Küstenerosion',
    shortTag: 'Tsunami',
    category: 'katastrophe',
    description:
      'Hochenergetische Wellenfront läuft auf eine ansteigende Küste auf, erzeugt starke Bodenerosion und Sedimenttransport.',
    terrainType: 'tsunami_coast',
    initialWaterLevel: 0.75,
    tsunamiPulse: true,
    config: {
      solverMode: 'swe',
      renderMode: 'velocity',
      windSpeed: 6,
      windAngle: 0,
      waveAmplitude: 0.5,
      turbulenceStrength: 1.1,
      inflowRate: 0,
      erosionRate: 1.4,
      sedimentCapacity: 1.3,
      permeabilityKs: 0.02,
      temperatureC: 15,
      obstacleLayout: 'pillars',
      voxelMode: false,
      buoyancyEnabled: true,
      buoyancyBodyDensity: 480,
    },
  },
  {
    id: 'groundwater_rain',
    name: 'Starkregen, Versickerung & Grundwasser',
    shortTag: 'Grundwasser',
    category: 'physik',
    description:
      'Untersucht Darcy-Grundwasserfluss, Bodenversickerung (K_s), Oberflächenabfluss und Flusserosion in einem Flusstal.',
    terrainType: 'river',
    initialWaterLevel: 0.18,
    config: {
      solverMode: 'swe',
      renderMode: 'erosion',
      windSpeed: 1.5,
      waveAmplitude: 0.1,
      turbulenceStrength: 0.45,
      inflowRate: 0.65,
      erosionRate: 1.25,
      sedimentCapacity: 1.15,
      permeabilityKs: 0.08,
      temperatureC: 14,
      obstacleLayout: 'none',
      showGroundwater: true,
      voxelMode: false,
      buoyancyEnabled: false,
    },
  },
  {
    id: 'capillary_fsi',
    name: 'Oberflächenspannung, Kapillarität & FSI',
    shortTag: 'Kapillar/SPH',
    category: 'physik',
    description:
      'Partikelbasierte Untersuchung von Kohäsion, Oberflächenspannung (γ), Kontaktwinkel und Festkörper-Flüssigkeits-Interaktion.',
    terrainType: 'basin',
    initialWaterLevel: 0.9,
    config: {
      solverMode: 'sph',
      renderMode: 'pbr',
      surfaceTension: 0.12,
      contactAngleDeg: 15,
      viscosity: 0.03,
      windSpeed: 0,
      waveAmplitude: 0,
      inflowRate: 0,
      erosionRate: 0,
      permeabilityKs: 0,
      temperatureC: 20,
      obstacleLayout: 'channel',
      voxelMode: false,
      buoyancyEnabled: true,
      buoyancyBodyDensity: 500,
    },
  },
  {
    id: 'voxel_multiphase',
    name: 'Dynamische Voxel-Welt & Thermodynamik',
    shortTag: 'Voxel/MPM',
    category: 'voxel',
    description:
      'Interaktive Voxel-Umgebung mit RLE-Kompression, Chunk-Streaming und temperaturabhängigem Phasenübergang (Eis / Flüssig / Dampf).',
    terrainType: 'thermal_caldera',
    initialWaterLevel: 0.85,
    config: {
      solverMode: 'mpm',
      renderMode: 'pbr',
      temperatureC: -8,
      viscosity: 0.04,
      windSpeed: 2,
      inflowRate: 0,
      erosionRate: 0.15,
      permeabilityKs: 0.02,
      obstacleLayout: 'none',
      voxelMode: true,
      buoyancyEnabled: true,
      buoyancyBodyDensity: 917,
    },
  },
];

export const SOLVER_DOCS: SolverDocEntry[] = [
  {
    id: 'swe',
    name: 'SWE – Flachwassergleichungen',
    classification: 'Eulerisch',
    costTag: 'Niedrig–Mittel',
    summary:
      '2D-Höhenfeld-Verfahren (Saint-Venant / virtuelles Rohr-Modell nach Mei et al.) mit gekoppelter Erosion und Darcy-Grundwasser.',
    governingEquations: [
      '∂h/∂t + ∇·(h u) = R − I  (Kontinuität mit Regen R & Versickerung I)',
      '∂(h u)/∂t + ∇·(h u⊗u) + g h ∇(b + h) = −ν u + τ_wind',
      'q_gw = −K_s ∇H_gw  (Darcy-Grundwasserfluss)',
    ],
    references: [
      'Barré de Saint-Venant (1871): Théorie du mouvement non permanent des eaux',
      'Mei, Decaudin & Hu (2007): Fast Hydraulic Erosion Simulation and Visualization on GPU',
    ],
    assumptions: [
      'Hydrostatische Druckverteilung über die Tiefe (P = ρ·g·h)',
      'Vertikal gemittelte Horizontalgeschwindigkeit u(x,z)',
      'Keine überbrechenden 3D-Wellen (eindeutige Höhe h(x,z))',
    ],
    limitations: [
      'Kann keine 3D-Gischt-Überhänge oder geschlossene Höhlen direkt abbilden',
      'CFL-Bedingung begrenzt maximalen Zeitschritt bei extremen Geschwindigkeiten',
    ],
    engineUseCase:
      'Ideal für Flüsse, Seen, Überschwemmungen, Erosion und große Spielkarten bei konstanter O(N²)-Speicherlast.',
  },
  {
    id: 'sph',
    name: 'SPH – Smoothed Particle Hydrodynamics',
    classification: 'Lagrangesch',
    costTag: 'Mittel–Hoch',
    summary:
      'Gitterfreies 3D-Partikelverfahren mit Poly6-/Spiky-Kernen, schwach kompressibler Zustandsgleichung und Kohäsions-Oberflächenspannung.',
    governingEquations: [
      'ρ_i = Σ_j m_j W_poly6(r_ij, h)',
      'p_i = k · max(0, ρ_i − ρ_0)  (WCSPH Zustandsgleichung)',
      'a_i = −Σ_j m_j (p_i/ρ_i² + p_j/ρ_j²) ∇W_spiky + ν Σ_j m_j (v_j−v_i)/ρ_j ∇²W_visc + f_γ + g',
    ],
    references: [
      'Monaghan (1992): Smoothed Particle Hydrodynamics, Annu. Rev. Astron. Astrophys.',
      'Müller, Charypar & Gross (2003): Particle-Based Fluid Simulation for Interactive Applications (SCA)',
    ],
    assumptions: [
      'Schwach kompressible Flüssigkeit (WCSPH) mit konstanter Partikelmasse m_i',
      'Räumliches Hashing mit Suchradius h für O(N)-Nachbarsuche',
    ],
    limitations: [
      'Hohe Steifigkeit k erfordert kleine Zeitschritte zur Wahrung der Stabilität',
      'Oberflächenrekonstruktion (Marching Cubes / Screen-Space) für Spiele nötig',
    ],
    engineUseCase:
      'Geeignet für lokale 3D-Spritzer, Kapillar-/Tropfeneffekte, Zauber-/Flüssigkeits-Effekte und FSI.',
  },
  {
    id: 'pbf',
    name: 'PBF – Position Based Fluids',
    classification: 'Lagrangesch',
    costTag: 'Mittel–Hoch',
    summary:
      'Iterativer Positions-Projektions-Solver für nahezu inkompressibles 3D-Wasser bei großen, stabilen Zeitschritten.',
    governingEquations: [
      'C_i(p) = ρ_i / ρ_0 − 1 = 0  (Dichte-Nebenbedingung)',
      'λ_i = −C_i / (Σ_k |∇_{p_k} C_i|² + ε)',
      'Δp_i = (1/ρ_0) Σ_j (λ_i + λ_j + s_corr) ∇W_spiky(p_i − p_j, h)',
    ],
    references: [
      'Macklin & Müller (2013): Position Based Fluids, ACM Transactions on Graphics (SIGGRAPH)',
    ],
    assumptions: [
      'Inkompressibilität wird iterativ (3–4 Jacobi-Iterationen) direkt auf Positionen projiziert',
      'XSPH-Viskosität stabilisiert kohärente Bewegung ohne übermäßige Dämpfung',
    ],
    limitations: [
      'Künstliche Energiedissipation bei wenigen Iterationen',
      'Spannungskorrektur s_corr erfordert Feinabstimmung gegen Partikel-Clustering',
    ],
    engineUseCase:
      'Sehr populär in Echtzeit-Engines (NVIDIA FleX / PhysX) wegen hoher Stabilität bei 60 Hz.',
  },
  {
    id: 'flip',
    name: 'FLIP – Fluid-Implicit-Particle',
    classification: 'Hybrid',
    costTag: 'Hoch',
    summary:
      'Hybrides Partikel-Gitter-Verfahren: Partikel speichern Geschwindigkeit, das Euler-Gitter löst die inkompressible Druckprojektion.',
    governingEquations: [
      'P2G: u_grid = Σ_p w_ip v_p / Σ_p w_ip',
      '∇²p = (ρ / Δt) ∇·u*  ⇒  u^{n+1} = u* − (Δt / ρ) ∇p',
      'G2P: v_p^{n+1} = (1−α) u_grid^{n+1} + α (v_p^n + u_grid^{n+1} − u_grid^n),  α = 0.95',
    ],
    references: [
      'Brackbill & Ruppel (1986): FLIP: A Method for Adaptively Zoned Particle-in-Cell Calculations',
      'Zhu & Bridson (2005): Animating Sand as a Fluid, ACM SIGGRAPH',
    ],
    assumptions: [
      'Divergenzfreies Geschwindigkeitsfeld durch iterative Gitter-Druckprojektion',
      '95 % FLIP + 5 % PIC Blend reduziert numerische Diffusion gegenüber reinem PIC',
    ],
    limitations: [
      'Kann bei α → 1 hochfrequentes Geschwindigkeitsrauschen (Ringing) zeigen',
      'Erfordert sowohl Partikel- als auch Gitter-Speicher',
    ],
    engineUseCase:
      'Standard für energiereiche, spritzende 3D-Wasserszenen (VFX & High-End-Spiele).',
  },
  {
    id: 'apic',
    name: 'APIC – Affine Particle-In-Cell',
    classification: 'Hybrid',
    costTag: 'Hoch',
    summary:
      'Erweitert PIC/FLIP um eine lokale affine Geschwindigkeitsmatrix C_p pro Partikel zur Erhaltung von Linear- und Drehimpuls.',
    governingEquations: [
      'P2G: (m v)_i = Σ_p w_ip m_p (v_p + C_p (x_i − x_p))',
      'G2P: v_p^{n+1} = Σ_i w_ip v_i^{n+1},  C_p^{n+1} = (4/Δx²) Σ_i w_ip v_i^{n+1} (x_i − x_p)^T',
    ],
    references: [
      'Jiang, Schroeder, Selle, Teran & Stomakhin (2015): The Affine Particle-In-Cell Method, ACM SIGGRAPH',
    ],
    assumptions: [
      'Lokale lineare Geschwindigkeitsapproximation erhält Wirbel und Drehimpuls ohne FLIP-Rauschen',
      'Trilineare / quadratische B-Spline-Gewichte auf dem Hintergrundgitter',
    ],
    limitations: [
      'Höherer Speicherbedarf pro Partikel durch 3×3-Matrix C_p (+36 Bytes/Partikel)',
    ],
    engineUseCase:
      'Hervorragend für turbulente Strömungen und Wirbel mit hoher visueller Ruhe.',
  },
  {
    id: 'mpm',
    name: 'MPM – Material Point Method (MLS-MPM)',
    classification: 'Hybrid',
    costTag: 'Hoch',
    summary:
      'Kontinuumsmechanischer Hybrid-Solver mit Volumendeformation J_p und Cauchy-Spannung – simuliert flüssiges Wasser sowie viskoelastisches Eis/Matsch.',
    governingEquations: [
      'J_p^{n+1} = J_p^n (1 + Δt · tr(C_p))  (Volumenerhaltung / Kompression)',
      'σ_p = −K(J_p − 1)I + 2 μ(T) dev(C_p)  (Zustands- & Scherspannung)',
      'f_i = −Σ_p V_p^0 σ_p ∇w_ip  (MLS-MPM Impulsübertrag auf das Gitter)',
    ],
    references: [
      'Sulsky, Chen & Schreyer (1994): A Particle Method for History-Dependent Materials',
      'Hu et al. (2018): A Moving Least Squares Material Point Method with Displacement Discontinuity (SIGGRAPH)',
    ],
    assumptions: [
      'Temperaturabhängiger Schermodul μ(T): flüssig (>0 °C), zunehmend starr/viskoelastisch (≤0 °C)',
      'Zwei-Wege-Kopplung mit Terrain und dynamischen Voxel-Randbedingungen',
    ],
    limitations: [
      'Kleine Zeitschritte bei sehr steifen Festkörper-/Eis-Parametern erforderlich',
    ],
    engineUseCase:
      'Unübertroffen für Mehrphasen-Szenen (Wasser, Eis, Schnee, Matsch, Erdrutsche) in einem einheitlichen Solver.',
  },
  {
    id: 'gerstner',
    name: 'Gerstner-Spektrum (Analytisch)',
    classification: 'Analytisch (Visuell)',
    costTag: 'Sehr niedrig',
    summary:
      'Geschlossene analytische Überlagerung trochoidaler Tiefwasserwellen – rein visuell/kinematisch ohne Massentransport oder Hindernis-Kollision.',
    governingEquations: [
      'η(x,z,t) = Σ_k A_k sin(k·x − ω_k t),   ω_k = √(g |k|)',
      'u(x,z,t) = Σ_k A_k ω_k (k_x/|k|) cos(k·x − ω_k t)',
    ],
    references: [
      'Gerstner (1802): Theorie der Wellen',
      'Tessendorf (2001): Simulating Ocean Water, SIGGRAPH Course Notes',
    ],
    assumptions: [
      'Unbegrenztes Tiefwasser ohne echte Boden- oder Hindernis-Reflektion',
      'Keine Massenerhaltung bei lokalen Eingriffen',
    ],
    limitations: [
      'Kein physikalischer Abfluss, keine Erosion, keine echten Überschwemmungen',
    ],
    engineUseCase:
      'Industriestandard für offene Ozeane und entfernte LOD-Kacheln in Computerspielen (GPU-Vertex-Shader).',
  },
];

export const RENDER_OPTIONS: Array<{
  id: RenderMode;
  label: string;
  origin: 'visual' | 'measured';
}> = [
  { id: 'pbr', label: 'PBR Realistisch', origin: 'visual' },
  { id: 'toon', label: 'Stilisiert (Toon)', origin: 'visual' },
  { id: 'pressure', label: 'Druck & Tiefe (kPa)', origin: 'measured' },
  { id: 'velocity', label: 'Strömung & Wirbel', origin: 'measured' },
  { id: 'froude', label: 'Froude & Stoßwellen', origin: 'measured' },
  { id: 'molecular', label: 'Moleküldichte (nm⁻³)', origin: 'measured' },
  { id: 'erosion', label: 'Erosion & Sediment', origin: 'measured' },
  { id: 'wireframe', label: 'Drahtgitter (LOD)', origin: 'measured' },
];

export const GRID_RESOLUTIONS: Array<{
  size: 32 | 48 | 64 | 80 | 96;
  label: string;
  tier: string;
}> = [
  { size: 32, label: '32×32', tier: 'LOD2' },
  { size: 48, label: '48×48', tier: 'Schnell' },
  { size: 64, label: '64×64', tier: 'Standard' },
  { size: 80, label: '80×80', tier: 'Hoch' },
  { size: 96, label: '96×96', tier: 'Ultra' },
];

export const PARTICLE_COUNTS: Array<256 | 512 | 900 | 1400> = [256, 512, 900, 1400];

export const OBSTACLE_OPTIONS: Array<{
  id: SimulationConfig['obstacleLayout'];
  label: string;
}> = [
  { id: 'none', label: 'Freies Becken' },
  { id: 'bridge', label: '3D-Pfeilerbrücke' },
  { id: 'dam', label: 'Staudamm-Spalt' },
  { id: 'sluice', label: 'Schleuse & Wehr' },
  { id: 'harbor', label: 'Hafenmole' },
  { id: 'pillars', label: 'Pfeiler-Array' },
  { id: 'channel', label: 'Schikanenkanal' },
];

export const AUDIT_CORRECTIONS = [
  {
    id: 'AUD-01',
    solver: 'SPH',
    defect:
      'Nicht-impulserhaltender Druckterm (p_i+p_j)/(2ρ_iρ_j), lineare Steifigkeit und fehlende 1/ρ_i-Skalierung bei Viskosität.',
    correction:
      'Umstellung auf Monaghans symmetrische Impulsform (p_i/ρ_i² + p_j/ρ_j²), Tait-Zustandsgleichung (γ=7, c_s=12 m/s) und symmetrische Viskositätsbeschleunigung μ·m_j/(ρ_i·ρ_j).',
    reference: 'Monaghan (1992, 1994); Becker & Teschner (2007) WCSPH',
  },
  {
    id: 'AUD-02',
    solver: 'PBF',
    defect:
      'Fehlender Massefaktor m_j in Δp_i, konstantes s_corr statt Kernverhältnis und globale Dämpfung statt XSPH.',
    correction:
      'Korrekter Faktor m_j/ρ_0 in Gl. (12), exakte Zuginstabilitäts-Korrektur s_corr = −k·(W(r)/W(0.2h))⁴ (Gl. 13) und impulserhaltende XSPH-Viskosität (Gl. 17).',
    reference: 'Macklin & Müller (2013) Position Based Fluids, SIGGRAPH',
  },
  {
    id: 'AUD-03',
    solver: 'FLIP / APIC',
    defect:
      'Trilineare Gewichte mit D_p⁻¹=4/Δx² (mathematisch inkonsistent) und fehlende Festkörper-Randbedingungen auf dem 3D-Gitter vor Druckprojektion.',
    correction:
      '3-Knoten-quadratische B-Spline-Gewichte (exaktes D_p⁻¹=4/Δx²) und explizite Solid-Cell-Maskierung (u·n = 0) vor Jacobi-Druckprojektion.',
    reference: 'Jiang et al. (2015) APIC; Zhu & Bridson (2005) FLIP',
  },
  {
    id: 'AUD-04',
    solver: 'MLS-MPM',
    defect:
      'Nur Diagonaleinträge im Cauchy-Spannungstensor (fehlende Scherspannungen σ_xy, σ_xz, σ_yz).',
    correction:
      'Vollständiger symmetrischer 3×3-Cauchy-Spannungstensor mit deviatorischer Scherspannung 2μ(T)·dev(D) und exakten quadratischen B-Splines.',
    reference: 'Hu et al. (2018) MLS-MPM, ACM SIGGRAPH',
  },
  {
    id: 'AUD-05',
    solver: 'SWE & Partikel',
    defect:
      'Fester Einzelschritt ohne CFL-Überwachung konnte bei 80×80-Gittern oder hoher Gravitation CFL > 1 verletzen.',
    correction:
      'Adaptives CFL-Substepping (Ziel CFL_eff ≤ 0.45) für SWE und alle Partikel-/Hybrid-Solver integriert.',
    reference: 'Courant, Friedrichs & Lewy (1928); Mei et al. (2007)',
  },
  {
    id: 'AUD-06',
    solver: 'Voxel-Kopplung',
    defect:
      'Voxel-Gitter war zuvor nur einseitige Visualisierung ohne Materialzustands-Rückkopplung.',
    correction:
      'Bidirektionale Materialzustände (Fels, trockener/gesättigter Boden, Wasser, Eis): Grundwasser-Sättigung erhöht Bodenerosionsrate (+35 %), Voxel-Abbau/Bau ändert Strömung direkt.',
    reference: 'Darcy (1856); Sparse Voxel RLE-Streaming-Architektur',
  },
  {
    id: 'AUD-07',
    solver: 'Darcy-Grundwasser',
    defect:
      'Zellweises Clamping im Grundwasser-Diffusionsschritt konnte an trockenen/gesättigten Rändern geringe Massenverluste verursachen.',
    correction:
      'Umstellung auf strikt massenerhaltenden paarweisen Flächenfluss (X- und Z-Kanten symmetrisch begrenzt durch Quellwasser & Zielkapazität, ΔM ≈ 0).',
    reference: 'Darcy (1856); Finite-Volumen-Flussbilanzierung',
  },
  {
    id: 'AUD-08',
    solver: 'Validierung & AMR-Grenzen',
    defect:
      'Konvergenztest prüfte zuvor nur skalare Gesamtenergie ohne L₁/L₂/L∞-Fehlernormen, Konvergenzordnung p oder konservative Auflösungsübergänge.',
    correction:
      'Erweiterung auf 10 Referenztests: L₁/L₂/L∞-Normen + Ordnung p, 300-Schritte-Stabilität, Berger-Colella-Refluxing, SWE↔Partikel-Grenzkopplung, APIC-Wirbeltest & MLS-MPM-Phasentest.',
    reference: 'Berger & Colella (1989) AMR; LeVeque (2002)',
  },
  {
    id: 'AUD-09',
    solver: 'SWE & Erosion',
    defect:
      'Viskositätsdämpfung (1−1.8ν) skalierte nicht mit adaptivem Substep-dt; Grundgestein-Clamping erzeugte Sedimentmasse und Faktor 0.997 vernichtete Schwebstoff.',
    correction:
      'Umstellung auf zeitschritt-invariante Exponentialdämpfung exp(−108ν·dt), streng konservatives Erosions-Clamping am Grundgestein und Entfernung der künstlichen 0.997-Sedimentsenke.',
    reference: 'Mei, Decaudin & Hu (2007); Massenerhaltung in Erosionsmodellen',
  },
  {
    id: 'AUD-10',
    solver: 'Export & GPU/Sparse-Labor',
    defect:
      'Exportierte Algorithmus-Referenzen enthielten teils veraltete SPH/FLIP-Formeln; GPU- und Sparse-Datenstrukturen waren zuvor nur theoretisch dokumentiert.',
    correction:
      'Synchronisierung aller Engine-Exports mit dem geprüften Quellcode plus echter WebGL2-GPGPU-SWE-Benchmark (VRAM & ms) sowie Vergleich Dicht/Sparse-Hash/VDB-Blockbaum/FESCH-Spalten.',
    reference: 'Museth (2013) VDB; WebGL2 EXT_color_buffer_float GPGPU',
  },
  {
    id: 'AUD-11',
    solver: 'Thermodynamik / Phasenübergang',
    defect:
      'Eisbildung und Schmelzen veränderten zuvor die Eisdicke ohne entsprechende Massenentnahme/-rückführung aus der flüssigen Wassersäule und ohne Eis-Dichteverhältnis (917 kg/m³).',
    correction:
      'Streng massenerhaltende Umrechnung d_ice = d_water·(ρ_w/917) beim Gefrieren/Schmelzen sowie Einbeziehung der Eismasse in die Gesamtmassenbilanz (ΔM ≈ 0 %).',
    reference: 'Massenerhaltung bei Phasenübergängen (ρ_Eis = 917 kg/m³)',
  },
  {
    id: 'AUD-12',
    solver: 'GPU-Messung & FESCH-Einordnung',
    defect:
      'WebGL2-GPGPU-Messung enthielt Erstkompilierungs-Overhead ohne Warm-up; 2.5D-Spalten wurden als "Neu" statt als Variante von Tall Cells / H-RLE eingeordnet.',
    correction:
      '3 ungemessene GPU-Warm-up-Schritte + korrektes RGBA16F-Texturformat + ehrliche Round-Trip-Kennzeichnung; Einordnung von FESCH neben Tall Cells (2006/2011) & H-RLE (2006) mit Worst-Case-Verwerfung.',
    reference: 'Irving et al. (2006) Tall Cells; Chentanez & Müller (2011); Houston et al. (2006) H-RLE',
  },
] as const;

// Enforce bounded, supported settings before allocating solver arrays from browser storage.
const validConfigShape = (raw: unknown): boolean => {
  if (!raw || typeof raw !== 'object') return false;
  const cfg = raw as Record<string, unknown>;
  if (![32,48,64,80,96].includes(cfg.gridSize as number) ||
      ![256,512,900,1400].includes(cfg.particleCount as number) ||
      !['swe','sph','pbf','flip','apic','mpm','gerstner'].includes(cfg.solverMode as string) ||
      !['pbr','toon','pressure','velocity','froude','molecular','erosion','wireframe'].includes(cfg.renderMode as string) ||
      !['none','bridge','dam','sluice','pillars','harbor','channel'].includes(cfg.obstacleLayout as string)) return false;
  const ranges: Record<string,[number,number]> = {
    gravity:[0.1,100], waterDensity:[1,2000], viscosity:[0,1], surfaceTension:[0,1],
    contactAngleDeg:[0,180], permeabilityKs:[0,1], windSpeed:[0,100], windAngle:[-360,360],
    waveAmplitude:[0,20], turbulenceStrength:[0,10], inflowRate:[0,10], erosionRate:[0,10],
    sedimentCapacity:[0,10], temperatureC:[-100,200], buoyancyBodyDensity:[1,5000],
    seed:[0,4294967295],
  };
  return Object.entries(ranges).every(([key,[lo,hi]]) =>
    typeof cfg[key] === 'number' && Number.isFinite(cfg[key]) && (cfg[key] as number)>=lo && (cfg[key] as number)<=hi);
};

export function isValidPersistedState(raw: unknown): raw is PersistedAppState {
  if (!raw || typeof raw !== 'object') return false;
  const obj = raw as Record<string, unknown>;
  if (!obj.config || typeof obj.config !== 'object') return false;
  if (!validConfigShape(obj.config)) return false;
  const cfg = obj.config as Record<string, unknown>;
  if (
    typeof cfg.presetId !== 'string' ||
    typeof cfg.solverMode !== 'string' ||
    typeof cfg.renderMode !== 'string' ||
    typeof cfg.gridSize !== 'number' ||
    typeof cfg.particleCount !== 'number' ||
    typeof cfg.adaptiveCfl !== 'boolean' ||
    typeof cfg.gravity !== 'number' ||
    typeof cfg.surfaceTension !== 'number' ||
    typeof cfg.contactAngleDeg !== 'number' ||
    typeof cfg.permeabilityKs !== 'number' ||
    typeof cfg.voxelMode !== 'boolean' ||
    typeof cfg.showGroundwater !== 'boolean' ||
    typeof cfg.temperatureC !== 'number'
  ) {
    return false;
  }
  if (!['lab','ai','physics','system','verification','benchmark','docs'].includes(obj.activeTab as string)) return false;
  if (!obj.localAi || typeof obj.localAi !== 'object') return false;
  const ai = obj.localAi as Record<string, unknown>;
  if (
    typeof ai.scenarioPrompt !== 'string' ||
    (ai.imageModel !== '🍌 Nano Banana 3' &&
      ai.imageModel !== '🍌 Nano Banana 2.1' &&
      ai.imageModel !== '🍌 Nano Banana 2 Lite') ||
    (ai.aiTerrainTex !== null && typeof ai.aiTerrainTex !== 'object') ||
    (ai.aiConcreteTex !== null && typeof ai.aiConcreteTex !== 'object') ||
    (ai.aiAsphaltTex !== null && typeof ai.aiAsphaltTex !== 'object') ||
    typeof ai.depthHeightScale !== 'number' ||
    typeof ai.depthInvert !== 'boolean' ||
    (ai.cvMode !== 'walls' && ai.cvMode !== 'edges') ||
    typeof ai.cvThreshold !== 'number' ||
    typeof ai.cvInvert !== 'boolean' ||
    typeof ai.handSensitivity !== 'number'
  ) {
    return false;
  }
  if (!Array.isArray(obj.benchmarks)) return false;
  if (!Array.isArray(obj.validationResults)) return false;
  if (!Array.isArray(obj.customScenarios) || obj.customScenarios.length > 20 ||
      !obj.customScenarios.every((entry: unknown) => entry && typeof entry === 'object' &&
        validConfigShape((entry as Record<string, unknown>).config))) return false;
  if (obj.scalingReport !== null && typeof obj.scalingReport !== 'object') return false;
  if (obj.feschReport !== null && typeof obj.feschReport !== 'object') return false;
  if (obj.graphics !== undefined) {
    if (!obj.graphics || typeof obj.graphics !== 'object') return false;
    const gfx = obj.graphics as Record<string, unknown>;
    if (typeof gfx.renderScale !== 'number' || !Number.isFinite(gfx.renderScale) ||
        gfx.renderScale < 0.5 || gfx.renderScale > 2 ||
        !['auto','webgpu','webgl2','cpu2d'].includes(gfx.backendPreference as string)) return false;
  }
  if (typeof obj.hasSeenIntro !== 'boolean') return false;
  return true;
}
