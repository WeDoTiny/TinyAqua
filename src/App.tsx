import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Anchor,
  Atom,
  BarChart3,
  BookOpen,
  Box,
  Camera,
  Check,
  ChevronDown,
  CloudRain,
  Code2,
  Compass,
  Cpu,
  Download,
  Droplets,
  FileJson,
  FileText,
  Flame,
  Gauge,
  Globe,
  Hammer,
  Info,
  Layers,
  Maximize2,
  Minimize2,
  Minus,
  Mountain,
  Move,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Save,
  ShieldCheck,
  SkipForward,
  Sliders,
  Snowflake,
  Square,
  Sun,
  Table,
  Target,
  Thermometer,
  Trash2,
  Upload,
  Video,
  Volume2,
  VolumeX,
  Wind,
  Zap,
} from 'lucide-react';
import {
  DEFAULT_GRAPHICS_SETTINGS,
  DEFAULT_LOCAL_AI_STATE,
  DEFAULT_PERSISTED_STATE,
  EXPERIMENT_PRESETS,
  GRID_RESOLUTIONS,
  OBSTACLE_OPTIONS,
  PARTICLE_COUNTS,
  RENDER_OPTIONS,
  SOLVER_DOCS,
  VALIDATION_SUITE_VERSION,
  isValidPersistedState,
} from './constants';
import { useFlowState } from './hooks/useFlowState';
import { useSimulationLoop } from './hooks/useSimulationLoop';
import { Flow } from './platform/browser';
import {
  downloadCanvasPng,
  downloadRecordedVideo,
  exportCsvTelemetry,
  exportJsonReport,
  exportMarkdownSummary,
  exportProbeCsv,
  saveCanvasToGallery,
} from './services/exportService';
import {
  estimateDepthHeightmap,
  type AiScenarioSpec,
} from './services/localAiService';
import { buildPbrSetFromImageUrl } from './services/proceduralTextures';
import { WORLD_SIZE, WaterEngine, isParticleSolver } from './services/waterEngine';
import { SKY_PRESET_LIST, type SkyPresetId } from './services/skyAtmosphere';
import { WaterAudioEngine } from './services/waterAudioEngine';
import {
  TOPOGRAPHIC_TEMPLATES,
  decodeImageFileToHeightmap,
  generateTopographicTemplate,
  type TerrainExportSnapshot,
  type TopographicTemplateId,
} from './services/heightmapCodec';
import {
  runScientificValidationSuite,
  VALIDATION_SUITE_TEST_COUNT,
} from './services/validationSuite';
import { runEmpiricalScalingProfiler } from './services/voxelScaleLab';
import { runFullFeschResearchSuite } from './services/feschResearchLab';
import { DEFAULT_WATER_SYSTEM_PARAMS } from './services/waterSystemsModel';
import {
  computeMolecularDensityState,
  massDensityToNumberDensityNm3,
  numberDensityToMassDensityKgM3,
} from './services/molecularDensity';
import type {
  AiPhotoTexturePack,
  CameraPresetId,
} from './components/WaterViewport3D';
import { ViewportRouter } from './components/ViewportRouter';
import { LocalAiPanel, type HandCursorState } from './components/LocalAiPanel';
import { TelemetryCharts } from './components/TelemetryCharts';
import { DocumentationPanel } from './components/DocumentationPanel';
import { WaterSystemsPanel } from './components/WaterSystemsPanel';
import { MolecularDensityInspector } from './components/MolecularDensityInspector';
import { IntroModal } from './components/IntroModal';
import { GameEngineExportModal } from './components/GameEngineExportModal';
import { CrossSectionDrawer } from './components/CrossSectionDrawer';
import { HydroWitnessPanel } from './components/HydroWitnessPanel';
import {
  LiquidRippleOverlay,
  useLiquidRipples,
} from './components/LiquidSurface';
import type {
  BenchmarkResult,
  CustomScenario,
  GpuRuntimeDiagnostics,
  GraphicsSettings,
  HardwareCapabilities,
  InspectorTab,
  LocalAiPersistedState,
  PersistedAppState,
  PersistedMediaRef,
  ProbeData,
  ProbeHistoryPoint,
  SimulationConfig,
  SolverMode,
  TelemetrySample,
  ToolMode,
  WaterSystemParams,
} from './types';

function detectHardwareCapabilities(): HardwareCapabilities {
  let webgl2Supported = false;
  let maxTextureSize = 0;
  try {
    const testCanvas = document.createElement('canvas');
    const gl = testCanvas.getContext('webgl2');
    if (gl) {
      webgl2Supported = true;
      maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    webgl2Supported = false;
  }
  const webgpuSupported = typeof navigator !== 'undefined' && 'gpu' in navigator;
  const hardwareConcurrency =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 1;
  return {
    webgl2Supported,
    webgpuSupported,
    maxTextureSize,
    hardwareConcurrency,
  };
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  onChange: (v: number) => void;
}) {
  const pct =
    max > min ? Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100)) : 50;
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-sky-50/85">{label}</span>
        <span
          className="text-cyan-200 tabular-nums font-medium"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          {step < 0.01
            ? value.toFixed(4)
            : step < 0.1
              ? value.toFixed(2)
              : step < 1
                ? value.toFixed(1)
                : Math.round(value)}
          {unit ? ` ${unit}` : ''}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ ['--pct' as string]: `${pct.toFixed(1)}%` }}
        className="liquid-slider w-full"
      />
    </div>
  );
}

const COMPARATIVE_SOLVERS: SolverMode[] = ['swe', 'sph', 'pbf', 'flip', 'apic', 'mpm'];

function useHydratedPbrTexture(
  mediaId: string | null,
  options: { normalStrength: number; minRough: number; maxRough: number },
): AiPhotoTexturePack['terrain'] {
  const [textureSet, setTextureSet] = useState<AiPhotoTexturePack['terrain']>(null);
  const { normalStrength, minRough, maxRough } = options;

  useEffect(() => {
    let cancelled = false;
    let built: AiPhotoTexturePack['terrain'] = null;
    if (!mediaId) {
      setTextureSet((prev) => {
        prev?.dispose();
        return null;
      });
      return;
    }
    (async () => {
      try {
        const res = await Flow.media.getBase64({ mediaId });
        const url = `data:${res.mimeType};base64,${res.base64}`;
        const set = await buildPbrSetFromImageUrl(url, {
          normalStrength,
          minRough,
          maxRough,
        });
        if (cancelled) {
          set.dispose();
          return;
        }
        built = set;
        setTextureSet((prev) => {
          prev?.dispose();
          return set;
        });
      } catch {
        // Keep procedural fallback if media hydration fails
      }
    })();
    return () => {
      cancelled = true;
      if (built) built.dispose();
    };
  }, [mediaId, normalStrength, minRough, maxRough]);

  return textureSet;
}

export function App() {
  const [appState, setAppState, hydrated] = useFlowState<PersistedAppState>(
    'tinyaqua.app.v10',
    DEFAULT_PERSISTED_STATE,
    isValidPersistedState,
  );

  const {
    config,
    activeTab,
    localAi,
    customScenarios,
    benchmarks,
    validationResults,
    scalingReport,
    feschReport,
    hasSeenIntro,
  } = appState;
  const hardware = useMemo(() => detectHardwareCapabilities(), []);

  // Hydrate persisted PBR photo textures into 3-map PBR sets with automatic GPU disposal
  const terrainTex = useHydratedPbrTexture(localAi.aiTerrainTex?.mediaId ?? null, {
    normalStrength: 4.2,
    minRough: 0.45,
    maxRough: 0.94,
  });
  const concreteTex = useHydratedPbrTexture(localAi.aiConcreteTex?.mediaId ?? null, {
    normalStrength: 3.4,
    minRough: 0.52,
    maxRough: 0.95,
  });
  const asphaltTex = useHydratedPbrTexture(localAi.aiAsphaltTex?.mediaId ?? null, {
    normalStrength: 3.0,
    minRough: 0.42,
    maxRough: 0.92,
  });
  const aiTextures = useMemo<AiPhotoTexturePack>(
    () => ({ terrain: terrainTex, concrete: concreteTex, asphalt: asphaltTex }),
    [terrainTex, concreteTex, asphaltTex],
  );

  const [isPlaying, setIsPlaying] = useState(true);
  const [stepSignal, setStepSignal] = useState(0);
  const [toolMode, setToolMode] = useState<ToolMode>('orbit');
  const [terrainRaise, setTerrainRaise] = useState(true);
  const [obstacleRevision, setObstacleRevision] = useState(0);
  const [tiltAngles, setTiltAngles] = useState<{ x: number; z: number }>({ x: 0, z: 0 });
  const [customScenarioName, setCustomScenarioName] = useState('');
  const [probePos, setProbePos] = useState<{ x: number; z: number } | null>({
    x: 0.4,
    z: 0.2,
  });
  const [telemetry, setTelemetry] = useState<TelemetrySample | null>(null);
  const [telemetryHistory, setTelemetryHistory] = useState<TelemetrySample[]>([]);
  const [probeData, setProbeData] = useState<ProbeData | null>(null);
  const [probeHistory, setProbeHistory] = useState<ProbeHistoryPoint[]>([]);
  const [showIntro, setShowIntro] = useState(false);
  const [showEngineExport, setShowEngineExport] = useState(false);
  const [terrainSnapshotForExport, setTerrainSnapshotForExport] =
    useState<TerrainExportSnapshot | null>(null);
  const [skyPreset, setSkyPreset] = useState<SkyPresetId>('noon');
  const [audioEnabled, setAudioEnabled] = useState(false);
  const audioEngineRef = useRef<WaterAudioEngine | null>(null);
  const [isDraggingHeightmap, setIsDraggingHeightmap] = useState(false);
  const heightmapInputRef = useRef<HTMLInputElement | null>(null);
  const [showAdvancedEnv, setShowAdvancedEnv] = useState(false);
  const [showGpuDetails, setShowGpuDetails] = useState(false);
  const [showCustomScenarios, setShowCustomScenarios] = useState(false);
  const [showProbeDrawer, setShowProbeDrawer] = useState(false);
  const [cameraPreset, setCameraPreset] = useState<CameraPresetId>('iso');
  const [cameraPresetNonce, setCameraPresetNonce] = useState(0);
  const [showCrossSection, setShowCrossSection] = useState(false);
  const [cinemaMode, setCinemaMode] = useState(false);
  const topHudRipples = useLiquidRipples();
  const dockRipples = useLiquidRipples();

  const handleSelectCameraPreset = useCallback((preset: CameraPresetId) => {
    setCameraPreset(preset);
    setCameraPresetNonce((n) => n + 1);
  }, []);

  const [isRecordingVideo, setIsRecordingVideo] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const recordTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const [benchmarkFrames, setBenchmarkFrames] = useState<60 | 120 | 240>(120);
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [benchmarkStatusText, setBenchmarkStatusText] = useState('');
  const [isValidating, setIsValidating] = useState(false);
  const [validationStatusText, setValidationStatusText] = useState('');
  const [isProfilingScaling, setIsProfilingScaling] = useState(false);
  const [scalingStatusText, setScalingStatusText] = useState('');
  const [isRunningFesch, setIsRunningFesch] = useState(false);
  const [feschStatusText, setFeschStatusText] = useState('');

  const [saveStatus, setSaveStatus] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [exportMessage, setExportMessage] = useState<string | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showToast = useCallback((msg: string, durationMs = 2800) => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setExportMessage(msg);
    toastTimerRef.current = setTimeout(() => {
      setExportMessage(null);
      toastTimerRef.current = null;
    }, durationMs);
  }, []);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const renderBeforeCaptureRef = useRef<(() => void) | null>(null);
  const handCursorRef = useRef<HandCursorState>({
    active: false,
    x: 0,
    z: 0,
    gesture: 'stir',
  });
  const engineHolderRef = useRef<WaterEngine | null>(null);
  if (engineHolderRef.current === null) {
    engineHolderRef.current = new WaterEngine(config);
  }
  const engineRef = engineHolderRef as React.RefObject<WaterEngine>;
  const prevStructuralRef = useRef({
    gridSize: config.gridSize,
    particleCount: config.particleCount,
    obstacleLayout: config.obstacleLayout,
  });

  useEffect(() => {
    const autostart =
      typeof window !== 'undefined' &&
      new URLSearchParams(window.location.search).get('autostart') === '1';
    if (hydrated && !hasSeenIntro && !autostart) {
      setShowIntro(true);
    }
  }, [hydrated, hasSeenIntro]);

  useEffect(() => {
    const prev = prevStructuralRef.current;
    if (
      prev.gridSize !== config.gridSize ||
      prev.particleCount !== config.particleCount
    ) {
      prev.gridSize = config.gridSize;
      prev.particleCount = config.particleCount;
      prev.obstacleLayout = config.obstacleLayout;
      engineRef.current.reset(config);
      setObstacleRevision((r) => r + 1);
      setTiltAngles({ x: 0, z: 0 });
    } else if (prev.obstacleLayout !== config.obstacleLayout) {
      prev.obstacleLayout = config.obstacleLayout;
      engineRef.current.applyObstacles(config.obstacleLayout);
      setObstacleRevision((r) => r + 1);
    }
  }, [config]);

  const systemParams = appState.systemParams ?? DEFAULT_WATER_SYSTEM_PARAMS;
  const graphics: GraphicsSettings = appState.graphics ?? DEFAULT_GRAPHICS_SETTINGS;
  const [gpuDiag, setGpuDiag] = useState<GpuRuntimeDiagnostics | null>(null);

  const handleGpuDiagnostics = useCallback((diag: GpuRuntimeDiagnostics) => {
    setGpuDiag(diag);
  }, []);

  const updateGraphics = useCallback(
    (patch: Partial<GraphicsSettings>) => {
      setAppState((prev) => ({
        ...prev,
        graphics: {
          ...(prev.graphics ?? DEFAULT_GRAPHICS_SETTINGS),
          ...patch,
        },
      }));
    },
    [setAppState],
  );

  const updateConfig = useCallback(
    (patch: Partial<SimulationConfig>) => {
      setAppState((prev) => ({
        ...prev,
        config: { ...prev.config, ...patch },
      }));
    },
    [setAppState],
  );

  const updateSystemParams = useCallback(
    (patch: Partial<WaterSystemParams>) => {
      setAppState((prev) => ({
        ...prev,
        systemParams: {
          ...(prev.systemParams ?? DEFAULT_WATER_SYSTEM_PARAMS),
          ...patch,
        },
      }));
    },
    [setAppState],
  );

  const updateLocalAi = useCallback(
    (patch: Partial<LocalAiPersistedState>) => {
      setAppState((prev) => ({
        ...prev,
        localAi: {
          ...(prev.localAi ?? DEFAULT_LOCAL_AI_STATE),
          ...patch,
        },
      }));
    },
    [setAppState],
  );

  const setActiveTab = useCallback(
    (tab: InspectorTab) => {
      setAppState((prev) => ({ ...prev, activeTab: tab }));
    },
    [setAppState],
  );

  const handleSelectPreset = useCallback(
    (presetId: string) => {
      const preset = EXPERIMENT_PRESETS.find((p) => p.id === presetId);
      if (!preset) return;
      const nextConfig: SimulationConfig = {
        ...config,
        ...preset.config,
        presetId: preset.id,
      };
      setAppState((prev) => ({ ...prev, config: nextConfig }));
      engineRef.current.reset(nextConfig);
      setObstacleRevision((r) => r + 1);
      setTiltAngles({ x: 0, z: 0 });
      setTelemetryHistory([]);
    },
    [config, setAppState],
  );

  const handleSaveCustomScenario = useCallback(() => {
    const trimmed = customScenarioName.trim();
    const preset = EXPERIMENT_PRESETS.find((p) => p.id === config.presetId);
    const scenario: CustomScenario = {
      id: `custom-${Date.now().toString(36)}`,
      name: trimmed || `Szenario ${customScenarios.length + 1}`,
      description: `${config.solverMode.toUpperCase()} · ${config.gridSize}² · ${config.temperatureC}°C · ${config.obstacleLayout}`,
      terrainType: preset?.terrainType ?? 'basin',
      initialWaterLevel: preset?.initialWaterLevel ?? 0.65,
      damBreak: Boolean(preset?.damBreak),
      tsunamiPulse: Boolean(preset?.tsunamiPulse),
      config: { ...config },
    };
    setAppState((prev) => ({
      ...prev,
      customScenarios: [scenario, ...prev.customScenarios].slice(0, 20),
    }));
    setCustomScenarioName('');
    showToast(`Szenario „${scenario.name}“ gespeichert`, 2600);
  }, [config, customScenarioName, customScenarios.length, setAppState, showToast]);

  const handleSaveAiScenario = useCallback(
    (spec: AiScenarioSpec, heightmapMedia: PersistedMediaRef | null) => {
      const scenario: CustomScenario = {
        id: `ai-${Date.now().toString(36)}`,
        name: spec.name,
        description: spec.description,
        terrainType: spec.terrainType,
        initialWaterLevel: spec.initialWaterLevel,
        damBreak: spec.damBreak,
        tsunamiPulse: spec.tsunamiPulse,
        config: { ...config },
        heightmapMedia,
        heightScale: (localAi ?? DEFAULT_LOCAL_AI_STATE).depthHeightScale,
        heightInvert: (localAi ?? DEFAULT_LOCAL_AI_STATE).depthInvert,
      };
      setAppState((prev) => ({
        ...prev,
        customScenarios: [scenario, ...prev.customScenarios].slice(0, 20),
      }));
      showToast(
        heightmapMedia
          ? `KI-Preset „${spec.name}“ (inkl. 3D-Terrain) gespeichert`
          : `KI-Preset „${spec.name}“ gespeichert`,
      );
    },
    [config, localAi, setAppState, showToast],
  );

  const handleLoadCustomScenario = useCallback(
    async (scenario: CustomScenario) => {
      setAppState((prev) => ({ ...prev, config: { ...scenario.config } }));
      engineRef.current.reset(scenario.config);
      setObstacleRevision((r) => r + 1);
      setTiltAngles({ x: 0, z: 0 });
      setTelemetryHistory([]);
      setProbeHistory([]);

      if (scenario.heightmapMedia) {
        try {
          showToast(`Lade 3D-Terrain für „${scenario.name}“…`, 6000);
          const { base64, mimeType } = await Flow.media.getBase64({
            mediaId: scenario.heightmapMedia.mediaId,
          });
          const dataUrl = `data:${mimeType};base64,${base64}`;
          const res = await estimateDepthHeightmap(
            dataUrl,
            scenario.config.gridSize,
            {
              heightScale: scenario.heightScale ?? 1.5,
              invert: Boolean(scenario.heightInvert),
              smoothPasses: 2,
            },
          );
          engineRef.current.applyHeightmap(
            res.heightmap,
            res.gridSize,
            scenario.config,
            scenario.initialWaterLevel,
          );
          setObstacleRevision((r) => r + 1);
          showToast(`3D-Terrain „${scenario.name}“ geladen`, 2600);
        } catch {
          showToast(
            `Preset „${scenario.name}“ geladen (3D-Höhenkarte nicht mehr verfügbar)`,
          );
        }
      } else if (scenario.damBreak || scenario.tsunamiPulse) {
        engineRef.current.triggerFloodWave(scenario.config.solverMode);
      }
    },
    [setAppState, showToast],
  );

  const handleDeleteCustomScenario = useCallback(
    (id: string) => {
      setAppState((prev) => ({
        ...prev,
        customScenarios: prev.customScenarios.filter((s) => s.id !== id),
      }));
    },
    [setAppState],
  );

  const handleReset = useCallback(() => {
    engineRef.current.reset(config);
    setObstacleRevision((r) => r + 1);
    setTiltAngles({ x: 0, z: 0 });
    setTelemetryHistory([]);
  }, [config]);

  const handleEngineMutated = useCallback(
    (msg: string) => {
      setObstacleRevision((r) => r + 1);
      showToast(msg);
    },
    [showToast],
  );

  const handleResetTilt = useCallback(() => {
    engineRef.current.setTilt(0, 0);
    setTiltAngles({ x: 0, z: 0 });
  }, []);

  const handleTriggerFlood = useCallback(() => {
    engineRef.current.triggerFloodWave(config.solverMode);
  }, [config.solverMode]);

  const handleTelemetry = useCallback(
    (sample: TelemetrySample, probe: ProbeData | null) => {
      setTelemetry(sample);
      setProbeData(probe);
      audioEngineRef.current?.updateFromTelemetry({
        avgVelocityMs: sample.avgVelocity,
        maxVelocityMs: sample.conservation.maxVelocityMs,
        kineticEnergyJ: sample.kineticEnergyJ,
        maxFroude: sample.maxFroude ?? 0,
        turbulenceIndex: sample.turbulenceIndex,
        temperatureC: config.temperatureC,
        isPlaying,
      });
      setTelemetryHistory((prev) => {
        const next = [...prev, sample];
        return next.length > 180 ? next.slice(next.length - 180) : next;
      });
      if (probe) {
        setProbeHistory((prev) => {
          const pt: ProbeHistoryPoint = {
            t: sample.time,
            depth: probe.waterDepth,
            speed: probe.velocityMs,
            pressureKpa: probe.pressureKpa,
            froude: probe.froudeNumber,
          };
          const next = [...prev, pt];
          return next.length > 120 ? next.slice(next.length - 120) : next;
        });
      }
    },
    [config.temperatureC, isPlaying],
  );

  const handleObstaclesChanged = useCallback(() => {
    setObstacleRevision((r) => r + 1);
  }, []);

  const handleTiltChange = useCallback((x: number, z: number) => {
    setTiltAngles({ x, z });
  }, []);

  // Single central, renderer-independent simulation & telemetry clock (PASS03-A)
  useSimulationLoop({
    engineRef,
    config,
    isPlaying,
    stepSignal,
    probePos,
    onTelemetry: handleTelemetry,
    onObstaclesChanged: handleObstaclesChanged,
  });

  const handleProbeSelect = useCallback((x: number, z: number) => {
    setProbePos({ x, z });
    setProbeHistory([]);
  }, []);

  useEffect(() => {
    if (!isPlaying && audioEngineRef.current?.isEnabled()) {
      audioEngineRef.current.updateFromTelemetry({
        avgVelocityMs: 0,
        maxVelocityMs: 0,
        kineticEnergyJ: 0,
        maxFroude: 0,
        turbulenceIndex: 0,
        temperatureC: config.temperatureC,
        isPlaying: false,
      });
    }
  }, [isPlaying, config.temperatureC]);

  useEffect(() => {
    return () => {
      audioEngineRef.current?.dispose();
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      if (recordTimerRef.current) clearInterval(recordTimerRef.current);
      const rec = mediaRecorderRef.current;
      if (rec && rec.state !== 'inactive') {
        try {
          rec.stop();
        } catch {
          // Ignore teardown error
        }
      }
    };
  }, []);

  const handleToggleAudio = useCallback(async () => {
    if (!audioEngineRef.current) {
      audioEngineRef.current = new WaterAudioEngine();
    }
    const next = !audioEnabled;
    const active = await audioEngineRef.current.setEnabled(next);
    setAudioEnabled(active);
    showToast(active ? 'Physikbasiertes Wasser-Audio aktiviert' : 'Wasser-Audio stummgeschaltet');
  }, [audioEnabled, showToast]);

  const handleApplyTopographicTemplate = useCallback(
    (templateId: TopographicTemplateId) => {
      const spec = TOPOGRAPHIC_TEMPLATES.find((t) => t.id === templateId);
      if (!spec) return;
      const hm = generateTopographicTemplate(templateId, config.gridSize);
      engineRef.current.applyHeightmap(hm, config.gridSize, config, spec.initialWaterLevel);
      setObstacleRevision((r) => r + 1);
      setTelemetryHistory([]);
      setProbeHistory([]);
      showToast(`3D-Gelände geladen: ${spec.label}`);
    },
    [config, showToast],
  );

  const handleImportHeightmapFile = useCallback(
    async (file: File) => {
      try {
        const decoded = await decodeImageFileToHeightmap(file, config.gridSize, 1.48);
        engineRef.current.applyHeightmap(decoded.heightmap, decoded.gridSize, config, 0.62);
        setObstacleRevision((r) => r + 1);
        setTelemetryHistory([]);
        setProbeHistory([]);
        showToast(`Höhenkarte importiert: ${file.name} (${decoded.gridSize}×${decoded.gridSize})`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : 'Höhenkarte konnte nicht geladen werden');
      }
    },
    [config, showToast],
  );

  const handleApplyAiScenario = useCallback(
    (spec: AiScenarioSpec) => {
      const terrainToPreset: Record<AiScenarioSpec['terrainType'], string> = {
        dam_valley: 'dam_flood',
        river: 'bridge_test',
        tsunami_coast: 'tsunami_coast',
        flat_reference: 'hydrostatic_ref',
        basin: 'groundwater_rain',
        thermal_caldera: 'capillary_fsi',
      };
      const targetPresetId = terrainToPreset[spec.terrainType] ?? 'dam_flood';
      const nextConfig: SimulationConfig = {
        ...config,
        presetId: targetPresetId,
        obstacleLayout: spec.obstacleLayout,
        temperatureC: spec.temperatureC,
        inflowRate: spec.rainRate,
        windSpeed: spec.windSpeed,
        destructionEnabled: spec.destructionEnabled,
      };
      setAppState((prev) => ({ ...prev, config: nextConfig }));
      engineRef.current.reset(nextConfig);
      if (spec.initialWaterLevel > 0.3) {
        engineRef.current.adjustGlobalWaterLevel(
          Math.max(-0.4, Math.min(0.8, spec.initialWaterLevel - 0.55)),
          nextConfig,
        );
      }
      if (spec.damBreak || spec.tsunamiPulse) {
        engineRef.current.triggerFloodWave(nextConfig.solverMode);
      }
      setObstacleRevision((r) => r + 1);
      setTiltAngles({ x: 0, z: 0 });
      setTelemetryHistory([]);
      setProbeHistory([]);
      showToast(`KI-Szenario aktiv: ${spec.name}`);
    },
    [config, setAppState, showToast],
  );

  const handleExportProbeCsv = async () => {
    if (probeHistory.length === 0) {
      showToast('Noch keine Sonden-Messpunkte vorhanden');
      return;
    }
    try {
      await exportProbeCsv(probeHistory, probePos);
      showToast(`Sonden-CSV (${probeHistory.length} Punkte) exportiert`);
    } catch {
      showToast('Sonden-CSV-Export fehlgeschlagen');
    }
  };

  const handleToggleVideoRecording = () => {
    if (isRecordingVideo) {
      if (recordTimerRef.current) {
        clearInterval(recordTimerRef.current);
        recordTimerRef.current = null;
      }
      const rec = mediaRecorderRef.current;
      if (rec && rec.state !== 'inactive') {
        rec.stop();
      }
      setIsRecordingVideo(false);
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas || typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      showToast('Video-Aufnahme wird in diesem Browser nicht unterstützt');
      return;
    }

    try {
      const stream = canvas.captureStream(30);
      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : MediaRecorder.isTypeSupported('video/webm')
          ? 'video/webm'
          : '';
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4_000_000 })
        : new MediaRecorder(stream);

      recordedChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recordedChunksRef.current.push(ev.data);
        }
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(recordedChunksRef.current, { type: 'video/webm' });
        recordedChunksRef.current = [];
        if (blob.size < 100) {
          showToast('Aufnahme war zu kurz');
          return;
        }
        try {
          showToast('Exportiere 3D-Video (WebM)…');
          await downloadRecordedVideo(blob, config.presetId);
          showToast('3D-Video erfolgreich heruntergeladen');
        } catch {
          showToast('Video-Download fehlgeschlagen');
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start(250);
      setRecordingSeconds(0);
      setIsRecordingVideo(true);
      recordTimerRef.current = setInterval(() => {
        setRecordingSeconds((s) => s + 1);
      }, 1000);
      showToast('3D-Video-Aufnahme gestartet (erneut klicken zum Stoppen)');
    } catch {
      showToast('Video-Aufnahme konnte nicht gestartet werden');
    }
  };

  // Real measured benchmark executor (zero simulated/invented metrics, zero dropped substeps)
  const executeMeasuredSolverRun = async (
    solverMode: SolverMode,
    frames: number,
  ): Promise<BenchmarkResult> => {
    const runConfig: SimulationConfig = { ...config, solverMode };
    const benchEngine = new WaterEngine(runConfig);
    const dtFixed = 1 / 60;
    const stepTimes: number[] = [];
    let exceeded10msCount = 0;
    const batchSize = 15;

    for (let f = 0; f < frames; f += batchSize) {
      const end = Math.min(frames, f + batchSize);
      for (let i = f; i < end; i++) {
        const ms = benchEngine.step(dtFixed, runConfig, { enforceRealtimeBudget: false });
        stepTimes.push(ms);
        if (ms > 10.0) exceeded10msCount++;
      }
      await new Promise((r) => setTimeout(r, 8));
    }

    const avgStepMs =
      stepTimes.reduce((acc, v) => acc + v, 0) / Math.max(1, stepTimes.length);
    const sorted = [...stepTimes].sort((a, b) => a - b);
    const p95Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
    const p95StepMs = sorted[p95Idx] ?? avgStepMs;
    const maxStepMs = sorted[sorted.length - 1] ?? avgStepMs;
    const achievableSimHz = 1000 / Math.max(0.01, avgStepMs);

    const finalTelemetry = benchEngine.collectTelemetry(
      achievableSimHz,
      avgStepMs,
      runConfig,
      probePos,
    );
    const measuredMemoryBytes = benchEngine.getAllocatedMemoryBytes(solverMode);
    const preset = EXPERIMENT_PRESETS.find((p) => p.id === config.presetId);
    const nf = finalTelemetry.conservation.firstNonFinite ?? null;

    return {
      id: `BM-${solverMode.toUpperCase()}-${Date.now().toString(36).slice(-4).toUpperCase()}`,
      timestamp: new Date().toLocaleTimeString('de-DE'),
      scenarioName: preset?.shortTag ?? config.presetId,
      solverMode,
      gridSize: runConfig.gridSize,
      particleCount: runConfig.particleCount,
      framesSimulated: frames,
      dtFixed,
      integratedSimSeconds: benchEngine.time,
      timeDebtSeconds: benchEngine.timeDebtSec,
      measuredAvgStepMs: avgStepMs,
      measuredP95StepMs: p95StepMs,
      measuredMaxStepMs: maxStepMs,
      exceeded10msCount,
      achievableSimHz,
      measuredMemoryBytes,
      massErrorPct: finalTelemetry.conservation.massErrorPct,
      finalCfl: finalTelemetry.conservation.cflNumber,
      maxCfl: Math.max(benchEngine.maxCflObserved, finalTelemetry.conservation.cflNumber),
      totalEnergyJ: finalTelemetry.conservation.totalEnergyJ,
      isStable: finalTelemetry.conservation.isStable && !finalTelemetry.conservation.hasNaN,
      hasNonFinite: finalTelemetry.conservation.hasNaN,
      firstNonFiniteNote: nf ? `step ${nf.step}: ${nf.field}[${nf.index}]=${nf.value}` : undefined,
      seed: runConfig.seed,
    };
  };

  const handleRunSingleBenchmark = async () => {
    if (isBenchmarking) return;
    setIsBenchmarking(true);
    setBenchmarkStatusText(`Messe ${config.solverMode.toUpperCase()}…`);
    try {
      const result = await executeMeasuredSolverRun(
        config.solverMode,
        benchmarkFrames,
      );
      setAppState((prev) => ({
        ...prev,
        benchmarks: [result, ...prev.benchmarks].slice(0, 30),
      }));
      showToast(
        `${result.solverMode.toUpperCase()}: Ø ${result.measuredAvgStepMs.toFixed(2)} ms/Schritt (ΔM ${result.massErrorPct.toFixed(2)}%)`,
      );
    } finally {
      setIsBenchmarking(false);
      setBenchmarkStatusText('');
    }
  };

  const handleRunComparativeSuite = async () => {
    if (isBenchmarking) return;
    setIsBenchmarking(true);
    try {
      const results: BenchmarkResult[] = [];
      for (let i = 0; i < COMPARATIVE_SOLVERS.length; i++) {
        const solver = COMPARATIVE_SOLVERS[i];
        setBenchmarkStatusText(
          `Vergleich ${i + 1}/${COMPARATIVE_SOLVERS.length}: ${solver.toUpperCase()}…`,
        );
        const res = await executeMeasuredSolverRun(solver, benchmarkFrames);
        results.push(res);
      }
      setAppState((prev) => ({
        ...prev,
        benchmarks: [...results, ...prev.benchmarks].slice(0, 30),
      }));
      showToast('6-Solver-Vergleich unter identischen Bedingungen abgeschlossen');
    } finally {
      setIsBenchmarking(false);
      setBenchmarkStatusText('');
    }
  };

  const handleRunValidationSuite = async () => {
    if (isValidating || isBenchmarking || isProfilingScaling) return;
    setIsValidating(true);
    try {
      const results = await runScientificValidationSuite(config.seed, (label) =>
        setValidationStatusText(label),
      );
      setAppState((prev) => ({
        ...prev,
        validationResults: results,
        validationSuiteVersion: VALIDATION_SUITE_VERSION,
      }));
      const passedCount = results.filter((r) => r.passed).length;
      showToast(
        `Validierungs-Suite: ${passedCount}/${results.length} Referenztests bestanden`,
      );
    } finally {
      setIsValidating(false);
      setValidationStatusText('');
    }
  };

  const handleRunScalingProfiler = async () => {
    if (isProfilingScaling || isBenchmarking || isValidating || isRunningFesch) return;
    setIsProfilingScaling(true);
    setScalingStatusText('Starte Skalierungs- & Welt-Profiler…');
    try {
      const report = await runEmpiricalScalingProfiler(
        config.seed,
        engineRef.current.voxels,
        (msg) => setScalingStatusText(msg),
      );
      setAppState((prev) => ({
        ...prev,
        scalingReport: report,
      }));
      showToast(
        `60-Hz-Limit gemessen: ${report.maxSweCells60Hz} SWE-Zellen | ${report.maxParticles60Hz} Partikel`,
      );
    } finally {
      setIsProfilingScaling(false);
      setScalingStatusText('');
    }
  };

  const handleRunFeschResearch = async () => {
    if (isRunningFesch || isProfilingScaling || isBenchmarking || isValidating) return;
    setIsRunningFesch(true);
    setFeschStatusText('Starte FESCH-Systemstudie (10k–100M Voxel)…');
    try {
      const report = await runFullFeschResearchSuite((msg) => setFeschStatusText(msg));
      setAppState((prev) => ({
        ...prev,
        feschReport: report,
      }));
      const t100 = report.scaleTiers.find((t) => t.tierLabel === '100M');
      showToast(
        `FESCH-Studie abgeschlossen (${t100 ? `100M Voxel: ${t100.stepMs.toFixed(2)} ms` : 'alle Stufen gemessen'})`,
      );
    } finally {
      setIsRunningFesch(false);
      setFeschStatusText('');
    }
  };

  const handleDeleteBenchmark = (id: string) => {
    setAppState((prev) => ({
      ...prev,
      benchmarks: prev.benchmarks.filter((b) => b.id !== id),
    }));
  };

  const handleSaveSnapshot = async () => {
    if (!canvasRef.current || saveStatus === 'saving') return;
    setSaveStatus('saving');
    try {
      renderBeforeCaptureRef.current?.();
      await saveCanvasToGallery(canvasRef.current, config.presetId);
      setSaveStatus('saved');
      showToast('Snapshot-Download gestartet');
      setTimeout(() => setSaveStatus('idle'), 2200);
    } catch {
      setSaveStatus('error');
      setTimeout(() => setSaveStatus('idle'), 2200);
    }
  };

  const handleDownloadPng = async () => {
    if (!canvasRef.current) return;
    try {
      renderBeforeCaptureRef.current?.();
      await downloadCanvasPng(canvasRef.current);
      showToast('PNG-Snapshot exportiert');
    } catch {
      showToast('PNG-Export fehlgeschlagen');
    }
  };

  const handleExportJson = async () => {
    try {
      await exportJsonReport({
        config,
        systemParams,
        latestTelemetry: telemetry,
        telemetryHistory,
        probe: probeData,
        benchmarks,
        validationResults,
        scalingReport,
        feschReport,
        hardware,
      });
      showToast('JSON-Forschungsdaten exportiert');
    } catch {
      showToast('JSON-Export fehlgeschlagen');
    }
  };

  const handleExportCsv = async () => {
    try {
      await exportCsvTelemetry(telemetryHistory, benchmarks);
      showToast('CSV-Messdaten exportiert');
    } catch {
      showToast('CSV-Export fehlgeschlagen');
    }
  };

  const handleExportMd = async () => {
    try {
      await exportMarkdownSummary({
        config,
        systemParams,
        latestTelemetry: telemetry,
        benchmarks,
        validationResults,
        scalingReport,
        feschReport,
        hardware,
      });
      showToast('Wissenschaftlicher Markdown-Bericht exportiert');
    } catch {
      showToast('Markdown-Export fehlgeschlagen');
    }
  };

  const handleExportAlgorithm = useCallback(() => {
    const eng = engineRef.current;
    setTerrainSnapshotForExport({
      gridSize: eng.n,
      worldSizeM: WORLD_SIZE,
      terrain: new Float32Array(eng.terrain),
      obstacleTop: new Float32Array(eng.obstacleTop),
    });
    setShowEngineExport(true);
  }, []);

  const phaseLabel =
    config.temperatureC <= 0
      ? 'Eis'
      : config.temperatureC >= 95
        ? 'Dampf'
        : 'Flüssig';

  useEffect(() => {
    const TOOL_KEYS: ToolMode[] = [
      'orbit',
      'tilt',
      'water',
      'destroy',
      'impulse',
      'terrain',
      'voxel',
      'probe',
    ];
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      const key = e.key.toLowerCase();
      if (e.code === 'Space') {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (key === 's') {
        setIsPlaying(false);
        setStepSignal((s) => s + 1);
      } else if (key === 'r') {
        handleReset();
      } else if (key === 'f') {
        handleTriggerFlood();
      } else if (key === 'h') {
        setCinemaMode((c) => !c);
      } else if (key === 'p') {
        setShowCrossSection((v) => !v);
      } else if (key >= '1' && key <= '8') {
        const nextTool = TOOL_KEYS[Number(key) - 1];
        if (nextTool === 'voxel') {
          updateConfig({ voxelMode: true });
          setToolMode('voxel');
        } else if (nextTool) {
          setToolMode(nextTool);
          if (nextTool !== 'orbit' && config.voxelMode) {
            updateConfig({ voxelMode: false });
          }
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [config.voxelMode, handleReset, handleTriggerFlood, updateConfig]);

  return (
    <div className="relative h-full w-full min-h-0 overflow-hidden bg-[#060b14] text-slate-100 select-none">

      <IntroModal
        open={showIntro}
        onClose={() => {
          setShowIntro(false);
          if (!hasSeenIntro) {
            setAppState((prev) => ({ ...prev, hasSeenIntro: true }));
          }
        }}
      />

      <GameEngineExportModal
        open={showEngineExport}
        config={config}
        terrainSnapshot={terrainSnapshotForExport}
        onClose={() => setShowEngineExport(false)}
        onNotify={showToast}
      />

      {/* MAIN 3D VIEWPORT (with Drag & Drop Heightmap Support) */}
      <main
        data-testid="viewport-stage"
        data-state={isPlaying ? 'playing' : 'paused'}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isDraggingHeightmap) setIsDraggingHeightmap(true);
        }}
        onDragLeave={(e) => {
          if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
          setIsDraggingHeightmap(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setIsDraggingHeightmap(false);
          const file = e.dataTransfer.files?.[0];
          if (file) {
            void handleImportHeightmapFile(file);
          }
        }}
        className="relative w-full h-full overflow-hidden bg-[#060b14]"
      >
        <div className="absolute inset-0">
          <ViewportRouter
            canvasRef={canvasRef}
            renderBeforeCaptureRef={renderBeforeCaptureRef}
            engineRef={engineRef}
            config={config}
            graphics={graphics}
            isPlaying={isPlaying}
            stepSignal={stepSignal}
            toolMode={toolMode}
            probePos={probePos}
            onProbeSelect={handleProbeSelect}
            onTelemetry={handleTelemetry}
            onDiagnostics={handleGpuDiagnostics}
            terrainRaise={terrainRaise}
            obstacleRevision={obstacleRevision}
            onObstaclesChanged={handleObstaclesChanged}
            onTiltChange={handleTiltChange}
            handCursorRef={handCursorRef}
            aiTextures={aiTextures}
            cameraPreset={cameraPreset}
            cameraPresetNonce={cameraPresetNonce}
            skyPreset={skyPreset}
          />
        </div>

        {isDraggingHeightmap && (
          <div className="absolute inset-3 z-30 rounded-2xl border-2 border-dashed border-cyan-300/75 bg-slate-950/75 flex flex-col items-center justify-center gap-2 text-center pointer-events-none">
            <Upload size={28} className="text-cyan-300" />
            <div className="text-sm font-semibold text-white">
              Höhenkarte hier ablegen (.png, .jpg, .raw, .pgm)
            </div>
            <div className="text-xs text-sky-200/75">
              Formt sofort das 3D-Becken und flutet das neue Gelände
            </div>
          </div>
        )}

        {/* Unified Liquid-Glass Top HUD Row */}
        <div
          className={`absolute top-2.5 left-2.5 z-10 flex items-start justify-between gap-2 pointer-events-none ${
            cinemaMode ? 'right-2.5 md:right-[108px]' : 'right-2.5 md:right-[338px]'
          }`}
        >
          {/* Left Stack: Primary Controls + Camera Presets */}
          <div className="flex flex-col items-start gap-1.5 min-w-0 pointer-events-auto">
            <div
              onClick={topHudRipples.triggerRipple}
              className="liquid-glass-hud flex items-center gap-0.5 rounded-full px-1.5 py-1 max-w-full overflow-x-auto"
            >
              <LiquidRippleOverlay ripples={topHudRipples.ripples} />
              <button
                type="button"
                onClick={() => setIsPlaying((p) => !p)}
                title={isPlaying ? 'Pause (Leertaste)' : 'Starten (Leertaste)'}
                aria-label={isPlaying ? 'Simulation pausieren' : 'Simulation starten'}
                className={`liquid-btn p-1.5 sm:p-2 rounded-full cursor-pointer shrink-0 ${
                  isPlaying
                    ? 'bg-sky-400/25 text-white hover:bg-sky-400/35'
                    : 'bg-emerald-400/25 text-emerald-100 hover:bg-emerald-400/35'
                }`}
              >
                {isPlaying ? <Pause size={15} /> : <Play size={15} />}
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setStepSignal((s) => s + 1);
                }}
                title="Einzelschritt 1/60s (S)"
                aria-label="Einzelschritt ausführen"
                className="liquid-btn p-1.5 sm:p-2 rounded-full text-sky-100/80 hover:text-white hover:bg-white/10 cursor-pointer shrink-0"
              >
                <SkipForward size={15} />
              </button>
              <button
                type="button"
                onClick={handleReset}
                title="Experiment zurücksetzen (R)"
                aria-label="Experiment zurücksetzen"
                className="liquid-btn p-1.5 sm:p-2 rounded-full text-sky-100/80 hover:text-white hover:bg-white/10 cursor-pointer shrink-0"
              >
                <RotateCcw size={15} />
              </button>
              <div className="hidden sm:block w-px h-4 bg-white/12 mx-1 shrink-0" />
              <button
                type="button"
                onClick={handleTriggerFlood}
                title="Flutwelle auslösen (F)"
                aria-label="Flutwelle auslösen"
                className="liquid-btn flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-xs font-medium text-cyan-200 hover:text-white hover:bg-sky-400/18 cursor-pointer shrink-0 whitespace-nowrap"
              >
                <CloudRain size={14} />
                <span className="hidden 2xl:inline">Flutwelle</span>
              </button>
              <button
                type="button"
                onClick={() => engineRef.current.adjustGlobalWaterLevel(0.24, config)}
                title="Wasser gleichmäßig hinzufügen (+0,24 m)"
                aria-label="Wasser hinzufügen"
                className="liquid-btn hidden sm:flex items-center gap-1 px-2 py-1.5 rounded-full text-xs font-medium text-sky-100/85 hover:text-white hover:bg-white/10 cursor-pointer shrink-0 whitespace-nowrap"
              >
                <Plus size={14} />
                <span className="hidden 2xl:inline">Wasser</span>
              </button>
              <button
                type="button"
                onClick={() => engineRef.current.adjustGlobalWaterLevel(-0.24, config)}
                title="Wasser ablassen (−0,24 m)"
                aria-label="Wasser ablassen"
                className="liquid-btn hidden sm:flex items-center gap-1 px-2 py-1.5 rounded-full text-xs font-medium text-sky-100/85 hover:text-amber-200 hover:bg-white/10 cursor-pointer shrink-0 whitespace-nowrap"
              >
                <Minus size={14} />
                <span className="hidden 2xl:inline">Ablassen</span>
              </button>
              <button
                type="button"
                onClick={() => engineRef.current.adjustGlobalWaterLevel(-100, config)}
                title="Becken komplett leeren"
                className="liquid-btn hidden 2xl:block px-2.5 py-1.5 rounded-full text-[11px] font-medium text-rose-200/85 hover:text-rose-100 hover:bg-rose-400/18 cursor-pointer shrink-0 whitespace-nowrap"
              >
                Leeren
              </button>
              <div className="hidden sm:block w-px h-4 bg-white/12 mx-1 shrink-0" />
              <button
                type="button"
                onClick={() => setShowCrossSection((v) => !v)}
                title="Live-Querschnittsprofil anzeigen (P)"
                aria-label="Live-Querschnittsprofil umschalten"
                className={`liquid-btn flex items-center gap-1 px-2 py-1.5 rounded-full text-xs font-medium cursor-pointer shrink-0 whitespace-nowrap ${
                  showCrossSection
                    ? 'liquid-glass-chip-active'
                    : 'text-sky-100/80 hover:text-white hover:bg-white/10'
                }`}
              >
                <Activity size={14} />
                <span className="hidden 2xl:inline">Profil</span>
              </button>
              <button
                type="button"
                data-testid="open-engine-export-btn"
                onClick={handleExportAlgorithm}
                title="Wasser-Code & Terrain-Heightmaps für Game-Engines exportieren (Unity, Unreal, Godot, Three.js, WebGPU)"
                aria-label="Game-Engine Code exportieren"
                className={`liquid-btn flex items-center gap-1 px-2.5 py-1.5 rounded-full text-xs font-medium cursor-pointer shrink-0 whitespace-nowrap ${
                  showEngineExport
                    ? 'liquid-glass-chip-active'
                    : 'text-cyan-200/90 hover:text-white hover:bg-white/10'
                }`}
              >
                <Code2 size={14} />
                <span className="hidden xl:inline">Engine</span>
              </button>
              <button
                type="button"
                data-testid="toggle-audio-btn"
                onClick={() => void handleToggleAudio()}
                title={audioEnabled ? 'Wasser-Audio stummschalten' : 'Physikbasiertes Wasser-Audio einschalten'}
                aria-label={audioEnabled ? 'Wasser-Audio stummschalten' : 'Wasser-Audio einschalten'}
                className={`liquid-btn p-1.5 sm:p-2 rounded-full cursor-pointer shrink-0 ${
                  audioEnabled
                    ? 'bg-emerald-400/24 text-emerald-100'
                    : 'text-sky-100/80 hover:text-white hover:bg-white/10'
                }`}
              >
                {audioEnabled ? <Volume2 size={15} /> : <VolumeX size={15} />}
              </button>
              <button
                type="button"
                onClick={handleDownloadPng}
                title="3D-Snapshot als PNG herunterladen"
                aria-label="3D-Snapshot als PNG herunterladen"
                className="liquid-btn hidden sm:block p-1.5 sm:p-2 rounded-full text-sky-100/80 hover:text-white hover:bg-white/10 cursor-pointer shrink-0"
              >
                <Camera size={15} />
              </button>
              <button
                type="button"
                onClick={handleSaveSnapshot}
                disabled={saveStatus === 'saving'}
                title="Snapshot lokal herunterladen"
                aria-label="Snapshot lokal speichern"
                className={`liquid-btn hidden md:block p-1.5 sm:p-2 rounded-full cursor-pointer shrink-0 ${
                  saveStatus === 'saved'
                    ? 'bg-emerald-400/22 text-emerald-200'
                    : saveStatus === 'error'
                      ? 'bg-rose-400/22 text-rose-200'
                      : 'text-sky-100/80 hover:text-white hover:bg-white/10'
                }`}
              >
                {saveStatus === 'saved' ? <Check size={15} /> : <Save size={15} />}
              </button>
              <button
                type="button"
                onClick={handleToggleVideoRecording}
                title={
                  isRecordingVideo
                    ? 'Video-Aufnahme stoppen & herunterladen (WebM)'
                    : '3D-Simulation als Video aufnehmen (WebM)'
                }
                aria-label={isRecordingVideo ? 'Video-Aufnahme stoppen' : 'Video aufnehmen'}
                className={`liquid-btn hidden md:flex items-center gap-1 px-2 py-1.5 rounded-full text-xs font-medium cursor-pointer shrink-0 ${
                  isRecordingVideo
                    ? 'bg-rose-500/30 text-rose-100'
                    : 'text-sky-100/80 hover:text-rose-200 hover:bg-white/10'
                }`}
              >
                {isRecordingVideo ? (
                  <>
                    <Square size={12} className="fill-rose-400 text-rose-400" />
                    <span
                      className="tabular-nums text-[11px]"
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {Math.floor(recordingSeconds / 60)}:
                      {String(recordingSeconds % 60).padStart(2, '0')}
                    </span>
                  </>
                ) : (
                  <Video size={15} />
                )}
              </button>
              <button
                type="button"
                onClick={() => setCinemaMode((c) => !c)}
                title={cinemaMode ? 'Seitenleiste einblenden (H)' : 'Vollbild-Ansicht (H)'}
                aria-label={cinemaMode ? 'Seitenleiste einblenden' : 'Vollbild-Ansicht aktivieren'}
                className={`liquid-btn hidden sm:block p-1.5 sm:p-2 rounded-full cursor-pointer shrink-0 ${
                  cinemaMode
                    ? 'liquid-glass-chip-active'
                    : 'text-sky-100/80 hover:text-white hover:bg-white/10'
                }`}
              >
                {cinemaMode ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
              </button>
              <button
                type="button"
                onClick={() => setShowIntro(true)}
                title="Über TinyAqua"
                aria-label="Über TinyAqua öffnen"
                className="liquid-btn p-1.5 sm:p-2 rounded-full text-sky-200/75 hover:text-white hover:bg-white/10 cursor-pointer shrink-0"
              >
                <Info size={15} />
              </button>
            </div>

            {/* Secondary Row: Compact 3D Camera View Presets (hidden in flat CPU 2D view) */}
            {gpuDiag?.activeBackend !== 'cpu2d' && (
              <div
                className="liquid-glass-hud hidden sm:flex items-center gap-0.5 rounded-full p-0.5"
              >
                {(
                  [
                    { id: 'iso', label: 'Iso' },
                    { id: 'top', label: 'Oben' },
                    { id: 'side', label: 'Seite' },
                    { id: 'closeup', label: 'Nah' },
                  ] as const
                ).map((cam) => (
                  <button
                    key={cam.id}
                    type="button"
                    onClick={() => handleSelectCameraPreset(cam.id)}
                    title={`Kamera-Ansicht: ${cam.label}`}
                    className={`liquid-glass-chip px-3 py-1 rounded-full text-[11px] font-medium cursor-pointer whitespace-nowrap ${
                      cameraPreset === cam.id ? 'liquid-glass-chip-active' : ''
                    }`}
                  >
                    {cam.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Right Cluster: Aerospace Mission Telemetry + 1-Click Phase Switcher */}
          <div
            data-testid="mission-telemetry-hud"
            className="liquid-glass-hud pointer-events-auto shrink-0 flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[11px]"
          >
            <span
              className="text-sky-300 font-bold text-[10px] uppercase tracking-wider"
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {config.solverMode}
            </span>
            <span className="text-sky-200/25">·</span>
            <span
              className="text-sky-50 tabular-nums"
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {telemetry ? telemetry.physicsMs.toFixed(1) : '0.0'}ms
            </span>
            <span className="text-sky-200/25 hidden lg:inline">·</span>
            <span
              className={`hidden lg:inline tabular-nums ${
                telemetry?.conservation.isStable ? 'text-emerald-300' : 'text-amber-300'
              }`}
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              CFL {telemetry ? telemetry.conservation.cflNumber.toFixed(2) : '0.00'}
            </span>
            {(() => {
              const fr = telemetry?.maxFroude ?? 0;
              const regimeShort =
                fr >= 1.08
                  ? 'Sup'
                  : fr >= 0.92
                    ? 'Trans'
                    : fr >= 0.04
                      ? 'Sub'
                      : 'Ruhe';
              const frColor =
                fr >= 1.08
                  ? 'text-rose-300'
                  : fr >= 0.92
                    ? 'text-amber-300'
                    : fr >= 0.04
                      ? 'text-cyan-300'
                      : 'text-sky-200/70';
              const massErr = telemetry?.conservation.massErrorPct ?? 0;
              const molQuick = computeMolecularDensityState({
                waterDensityKgM3: config.waterDensity,
                temperatureC: config.temperatureC,
                salinityPsu: systemParams.salinityPsu,
              });
              const molLabel =
                molQuick.phase === 'vapor'
                  ? `${molQuick.moleculesPerNm3.toFixed(2)}/nm³`
                  : `${molQuick.moleculesPerNm3.toFixed(1)}/nm³`;
              return (
                <>
                  <span className="text-sky-200/25 hidden xl:inline">·</span>
                  <span
                    title={`Froude-Regime (${regimeShort})`}
                    className={`hidden xl:inline tabular-nums ${frColor}`}
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    Fr {fr.toFixed(2)}
                  </span>
                  <span className="text-sky-200/25 hidden 2xl:inline">·</span>
                  <span
                    title="Massenerhaltungsfehler ΔM"
                    className={`hidden 2xl:inline tabular-nums ${
                      Math.abs(massErr) < 0.5 ? 'text-emerald-300' : 'text-amber-300'
                    }`}
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    ΔM {Math.abs(massErr) < 0.005 ? '0.00' : massErr.toFixed(2)}%
                  </span>
                  <span className="text-sky-200/25 hidden xl:inline">·</span>
                  <span
                    title={
                      telemetry?.impact
                        ? `Wasser-Wucht: ${telemetry.impact.totalForceKn.toFixed(1)} kN (≈ ${telemetry.impact.equivalentMassTons.toFixed(2)} t) · ${telemetry.impact.severityLabel}`
                        : 'Hydrodynamische Wasser-Wucht (kN)'
                    }
                    data-testid="hud-impact-readout"
                    className={`hidden xl:inline tabular-nums ${
                      telemetry?.impact?.severity === 'catastrophic'
                        ? 'text-rose-300 font-semibold'
                        : telemetry?.impact?.severity === 'flood' || telemetry?.impact?.severity === 'surge'
                          ? 'text-amber-300'
                          : 'text-sky-100'
                    }`}
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    {telemetry?.impact ? telemetry.impact.totalForceKn.toFixed(1) : '0.0'}kN
                  </span>
                  <span className="text-sky-200/25 hidden lg:inline">·</span>
                  <button
                    type="button"
                    data-testid="open-molecular-density-btn"
                    onClick={() => {
                      setCinemaMode(false);
                      setActiveTab('physics');
                    }}
                    title="Moleküldichte (H₂O/nm³) & Molekül-Mikroskop öffnen"
                    className="hidden lg:inline-flex items-center gap-1 text-cyan-300 hover:text-white transition-colors cursor-pointer tabular-nums whitespace-nowrap shrink-0"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <Atom size={11} className="shrink-0" />
                    <span>{molLabel}</span>
                  </button>
                </>
              );
            })()}
            <span className="hidden sm:inline text-white/15">|</span>
            <div className="hidden sm:flex items-center gap-0.5">
              <button
                type="button"
                onClick={() => updateConfig({ temperatureC: -12 })}
                title="Gefrieren (−12 °C / Eis)"
                aria-label="Temperatur auf minus 12 Grad setzen (Eis)"
                className={`liquid-glass-chip p-1 rounded-full cursor-pointer ${
                  phaseLabel === 'Eis'
                    ? 'liquid-glass-chip-active'
                    : ''
                }`}
              >
                <Snowflake size={13} />
              </button>
              <button
                type="button"
                onClick={() => updateConfig({ temperatureC: 20 })}
                title="Flüssig (20 °C)"
                aria-label="Temperatur auf 20 Grad setzen (Flüssig)"
                className={`liquid-glass-chip p-1 rounded-full cursor-pointer ${
                  phaseLabel === 'Flüssig'
                    ? 'liquid-glass-chip-active'
                    : ''
                }`}
              >
                <Droplets size={13} />
              </button>
              <button
                type="button"
                onClick={() => updateConfig({ temperatureC: 108 })}
                title="Sieden & Dampf (108 °C)"
                aria-label="Temperatur auf 108 Grad setzen (Dampf)"
                className={`liquid-glass-chip p-1 rounded-full cursor-pointer ${
                  phaseLabel === 'Dampf'
                    ? 'liquid-glass-chip-active'
                    : ''
                }`}
              >
                <Flame size={13} />
              </button>
            </div>
            <span
              className="text-[11px] text-sky-50 font-medium tabular-nums"
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {config.temperatureC}°C
            </span>
          </div>
        </div>

        {/* Live 2D Hydraulic Cross-Section Profile Overlay */}
        {showCrossSection && (
          <div className="absolute bottom-16 left-3 z-10 pointer-events-none">
            <CrossSectionDrawer
              engineRef={engineRef}
              config={config}
              probePos={probePos}
              onClose={() => setShowCrossSection(false)}
            />
          </div>
        )}

        {/* Bottom-Center Interactive Liquid-Glass 3D Tool Dock */}
        <div
          onClick={dockRipples.triggerRipple}
          className={`liquid-glass-hud absolute bottom-3 left-1/2 -translate-x-1/2 z-10 flex items-center gap-0.5 rounded-full p-1 max-w-[96%] overflow-x-auto ${
            cinemaMode ? '' : 'md:left-[calc(50%-164px)]'
          }`}
        >
          <LiquidRippleOverlay ripples={dockRipples.ripples} />
          {(
            [
              { id: 'orbit', label: 'Kamera', icon: Compass, title: 'Kamera drehen/schwenken (Maus 3 funktioniert immer)' },
              { id: 'tilt', label: 'Kippen', icon: Move, title: 'Becken neigen & Wasser schwappen lassen (Rechts: 0° Ausrichten) • Maus 3: Kamera' },
              { id: 'water', label: 'Wasser', icon: Droplets, title: 'Links: Wasser hinzufügen • Rechts: Wasser entfernen • Maus 3: Kamera' },
              { id: 'destroy', label: 'Zerstören', icon: Hammer, title: 'Dämme, Brücken & Wände durchbrechen • Maus 3: Kamera' },
              { id: 'impulse', label: 'Impuls', icon: Zap, title: 'Wellenimpuls setzen • Maus 3: Kamera' },
              { id: 'terrain', label: 'Gelände', icon: Mountain, title: 'Gelände formen (Rechts: Senken) • Maus 3: Kamera' },
              { id: 'voxel', label: 'Voxel', icon: Box, title: 'Voxel-Modus • Maus 3: Kamera' },
              { id: 'probe', label: 'Sonde', icon: Target, title: 'Messsonde platzieren • Maus 3: Kamera' },
            ] as const
          ).map((t) => {
            const Icon = t.icon;
            const active = toolMode === t.id;
            return (
              <button
                key={t.id}
                type="button"
                title={t.title}
                onClick={() => {
                  if (t.id === 'voxel') {
                    if (config.voxelMode && toolMode === 'voxel') {
                      updateConfig({ voxelMode: false });
                      setToolMode('orbit');
                    } else {
                      updateConfig({ voxelMode: true });
                      setToolMode('voxel');
                    }
                  } else {
                    setToolMode(t.id);
                    if (t.id !== 'orbit' && config.voxelMode) {
                      updateConfig({ voxelMode: false });
                    }
                  }
                }}
                className={`liquid-btn flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium cursor-pointer whitespace-nowrap ${
                  active
                    ? 'liquid-dock-active font-semibold'
                    : 'text-sky-100/80 hover:text-white hover:bg-white/10'
                }`}
              >
                <Icon size={14} />
                <span className="hidden sm:inline">{t.label}</span>
              </button>
            );
          })}

          {toolMode === 'water' && (
            <span className="ml-1 px-2.5 py-1 text-[10px] font-medium text-sky-200/85 whitespace-nowrap">
              Links + / Rechts − · Maus 3 Kamera
            </span>
          )}

          {(Math.abs(tiltAngles.x) > 0.01 || Math.abs(tiltAngles.z) > 0.01) && (
            <button
              type="button"
              onClick={handleResetTilt}
              title="Becken wieder waagerecht (0°) ausrichten"
              className="liquid-glass-pill ml-1 px-3 py-1.5 rounded-full text-[11px] font-semibold text-sky-100 cursor-pointer whitespace-nowrap"
            >
              0° Ausrichten
            </button>
          )}

          {(toolMode === 'terrain' || toolMode === 'voxel') && (
            <button
              type="button"
              onClick={() => setTerrainRaise((r) => !r)}
              className="liquid-glass-pill ml-1 px-3 py-1.5 rounded-full text-[11px] font-semibold text-amber-200 cursor-pointer whitespace-nowrap"
            >
              {toolMode === 'voxel'
                ? terrainRaise
                  ? '+ Block'
                  : '− Abbau'
                : terrainRaise
                  ? '+ Heben'
                  : '− Senken'}
            </button>
          )}

          {config.voxelMode && (
            <button
              type="button"
              onClick={() => {
                updateConfig({ voxelMode: false });
                if (toolMode === 'voxel') setToolMode('orbit');
              }}
              title="Voxel-Modus beenden und zur normalen 3D-Ansicht zurückkehren"
              className="liquid-btn ml-1 px-3 py-1.5 rounded-full text-[11px] font-semibold bg-rose-500/24 text-rose-100 hover:bg-rose-500/36 cursor-pointer whitespace-nowrap"
            >
              Zurück zu 3D
            </button>
          )}
        </div>

        {/* Liquid-Glass Toast */}
        {exportMessage && (
          <div className="liquid-glass-hud liquid-toast-enter absolute bottom-16 left-1/2 -translate-x-1/2 z-20 px-4 py-1.5 rounded-full text-sky-50 text-xs font-medium">
            {exportMessage}
          </div>
        )}
      </main>

      {/* COLLAPSED RIGHT-EDGE WATER-GLASS HANDLE */}
      {cinemaMode && (
        <button
          type="button"
          data-testid="expand-sidebar-btn"
          onClick={() => setCinemaMode(false)}
          title="Menü ausklappen (H)"
          aria-label="Menü ausklappen"
          className="liquid-glass-hud liquid-btn fixed md:absolute top-2.5 right-2.5 z-30 flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold text-sky-50 hover:text-white cursor-pointer whitespace-nowrap"
        >
          <PanelRightOpen size={15} className="text-cyan-300" />
          <span>Menü</span>
        </button>
      )}

      {/* FLOATING COLLAPSIBLE WATER-LIQUID TRANSPARENT INSPECTOR */}
      <aside
        data-testid="inspector-sidebar"
        aria-hidden={cinemaMode}
        className={`liquid-glass-sidebar fixed md:absolute top-2.5 right-2.5 bottom-2.5 z-30 w-[calc(100%-20px)] max-w-[324px] md:w-[320px] rounded-[24px] flex flex-col overflow-hidden transition-[transform,opacity] duration-200 ease-[cubic-bezier(0.16,1,0.3,1)] ${
          cinemaMode
            ? 'translate-x-[calc(100%+24px)] opacity-0 pointer-events-none'
            : 'translate-x-0 opacity-100 pointer-events-auto'
        }`}
      >
        {/* Streamlined 4-Tab Liquid Capsule Header + Collapse Handle */}
        <div className="liquid-glass-tabs flex items-center gap-1.5 shrink-0 px-2.5 py-2">
          <div className="liquid-glass-inset grid grid-cols-4 flex-1 min-w-0 p-0.5 rounded-full gap-0.5">
            {(
              [
                {
                  id: 'lab',
                  label: 'Labor',
                  icon: Layers,
                  isActive: activeTab === 'lab',
                  onSelect: () => setActiveTab('lab'),
                },
                {
                  id: 'physics',
                  label: 'Physik',
                  icon: Sliders,
                  isActive: activeTab === 'physics' || activeTab === 'system',
                  onSelect: () => setActiveTab(activeTab === 'system' ? 'system' : 'physics'),
                },
                {
                  id: 'ai',
                  label: 'KI-Lab',
                  icon: Cpu,
                  isActive: activeTab === 'ai',
                  onSelect: () => setActiveTab('ai'),
                },
                {
                  id: 'analysis',
                  label: 'Analyse',
                  icon: ShieldCheck,
                  isActive:
                    activeTab === 'verification' ||
                    activeTab === 'benchmark' ||
                    activeTab === 'docs',
                  onSelect: () =>
                    setActiveTab(
                      activeTab === 'benchmark' || activeTab === 'docs'
                        ? activeTab
                        : 'verification',
                    ),
                },
              ] as const
            ).map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={tab.onSelect}
                  className={`liquid-glass-chip flex items-center justify-center gap-1 py-1.5 rounded-full text-[11px] font-medium cursor-pointer whitespace-nowrap ${
                    tab.isActive ? 'liquid-glass-chip-active font-semibold' : ''
                  }`}
                >
                  <Icon size={11} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>
          <button
            type="button"
            data-testid="collapse-sidebar-btn"
            onClick={() => setCinemaMode(true)}
            title="Menü einklappen (H)"
            aria-label="Menü einklappen"
            className="liquid-btn p-1.5 rounded-full text-sky-100/80 hover:text-white hover:bg-white/10 cursor-pointer shrink-0"
          >
            <PanelRightClose size={15} />
          </button>
        </div>

        {/* Sub-Navigation for Physik (Hydrodynamik | Ökosystem) */}
        {(activeTab === 'physics' || activeTab === 'system') && (
          <div className="px-3.5 pt-2.5 pb-0.5 shrink-0">
            <div className="liquid-glass-inset grid grid-cols-2 gap-0.5 p-0.5 rounded-full">
              <button
                type="button"
                onClick={() => setActiveTab('physics')}
                className={`liquid-glass-chip flex items-center justify-center gap-1 py-1 rounded-full text-[11px] font-medium cursor-pointer ${
                  activeTab === 'physics' ? 'liquid-glass-chip-active' : ''
                }`}
              >
                <Sliders size={11} />
                <span>Hydrodynamik</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('system')}
                className={`liquid-glass-chip flex items-center justify-center gap-1 py-1 rounded-full text-[11px] font-medium cursor-pointer ${
                  activeTab === 'system' ? 'liquid-glass-chip-active' : ''
                }`}
              >
                <Globe size={11} />
                <span>Ökosystem</span>
              </button>
            </div>
          </div>
        )}

        {/* Sub-Navigation for Analyse (Prüfung | Bench | Doku) */}
        {(activeTab === 'verification' || activeTab === 'benchmark' || activeTab === 'docs') && (
          <div className="px-3.5 pt-2.5 pb-0.5 shrink-0">
            <div className="liquid-glass-inset grid grid-cols-3 gap-0.5 p-0.5 rounded-full">
              <button
                type="button"
                onClick={() => setActiveTab('verification')}
                className={`liquid-glass-chip flex items-center justify-center gap-1 py-1 rounded-full text-[11px] font-medium cursor-pointer ${
                  activeTab === 'verification' ? 'liquid-glass-chip-active' : ''
                }`}
              >
                <ShieldCheck size={11} />
                <span>Prüfung</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('benchmark')}
                className={`liquid-glass-chip flex items-center justify-center gap-1 py-1 rounded-full text-[11px] font-medium cursor-pointer ${
                  activeTab === 'benchmark' ? 'liquid-glass-chip-active' : ''
                }`}
              >
                <BarChart3 size={11} />
                <span>Bench</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('docs')}
                className={`liquid-glass-chip flex items-center justify-center gap-1 py-1 rounded-full text-[11px] font-medium cursor-pointer ${
                  activeTab === 'docs' ? 'liquid-glass-chip-active' : ''
                }`}
              >
                <BookOpen size={11} />
                <span>Doku</span>
              </button>
            </div>
          </div>
        )}

        {/* Compact Scrollable Tab Body */}
        <div
          key={activeTab}
          className="liquid-panel-enter flex-1 min-h-0 overflow-y-auto px-3.5 py-2 space-y-1.5"
        >
          {/* TAB 1: COMPACT LABOR (ZERO ENDLESS SCROLLING) */}
          {activeTab === 'lab' && (() => {
            const activePreset = EXPERIMENT_PRESETS.find((p) => p.id === config.presetId);
            const activeSolverDoc = SOLVER_DOCS.find((s) => s.id === config.solverMode);
            return (
            <>
              {/* 1. Experimente — Recessed Liquid Trough */}
              <section className="liquid-glass-section space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold tracking-tight text-white">Experiment</span>
                  <span className="text-[10px] text-cyan-200/85 truncate">
                    {activePreset?.shortTag ?? config.presetId}
                  </span>
                </div>
                <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-2 gap-0.5">
                  {EXPERIMENT_PRESETS.map((preset) => {
                    const selected = config.presetId === preset.id;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        title={`${preset.name} — ${preset.description}`}
                        onClick={() => handleSelectPreset(preset.id)}
                        className={`liquid-glass-chip px-2 py-[3px] rounded-lg text-[10.5px] font-medium text-left truncate cursor-pointer ${
                          selected ? 'liquid-glass-chip-active font-semibold' : ''
                        }`}
                      >
                        {preset.shortTag}
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* 1b. Moleküldichte (Direkt-Regler) & Realistische Wasser-Wucht */}
              {(() => {
                const labMol = computeMolecularDensityState({
                  waterDensityKgM3: config.waterDensity,
                  temperatureC: config.temperatureC,
                  salinityPsu: systemParams.salinityPsu,
                });
                const nVal = massDensityToNumberDensityNm3(config.waterDensity);
                const minN = 23.4;
                const maxN = 46.8;
                const pctN = Math.max(0, Math.min(100, ((nVal - minN) / (maxN - minN)) * 100));
                const impact = telemetry?.impact;
                const impactColor =
                  impact?.severity === 'catastrophic'
                    ? 'text-rose-300'
                    : impact?.severity === 'flood' || impact?.severity === 'surge'
                      ? 'text-amber-300'
                      : impact?.severity === 'flow'
                        ? 'text-cyan-200'
                        : 'text-sky-100';
                return (
                  <section
                    data-testid="lab-density-impact-card"
                    className="liquid-glass-section space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1.5 text-[11px] font-semibold text-white min-w-0">
                        <Atom size={12} className="text-cyan-300 shrink-0" />
                        <span className="truncate">Moleküldichte & Wucht</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => setActiveTab('physics')}
                        title="Interaktives H₂O-Molekül-Mikroskop öffnen"
                        className="liquid-glass-pill px-2 py-0.5 rounded-full text-[9.5px] font-medium text-cyan-200 cursor-pointer shrink-0"
                      >
                        Mikroskop
                      </button>
                    </div>

                    {/* Direct Molecular Density Slider (700..1400 kg/m³ <-> 23.4..46.8 H₂O/nm³) */}
                    <div className="space-y-1">
                      <div
                        className="flex items-center justify-between text-[10px] tabular-nums"
                        style={{ fontFamily: "'JetBrains Mono', monospace" }}
                      >
                        <span className="text-cyan-200 font-semibold">
                          {labMol.phase === 'vapor'
                            ? `${labMol.moleculesPerNm3.toFixed(3)} H₂O/nm³`
                            : `${labMol.moleculesPerNm3.toFixed(2)} H₂O/nm³`}
                        </span>
                        <span className="text-sky-100/75">
                          ρ {Math.round(labMol.effectiveMassDensityKgM3)} · n={labMol.refractiveIndexN.toFixed(3)} · ×{labMol.buoyancyLiftRatio.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        data-testid="lab-molecular-density-slider"
                        aria-label="Moleküldichte direkt variieren"
                        min={minN}
                        max={maxN}
                        step={0.1}
                        value={Number(nVal.toFixed(2))}
                        onChange={(e) => {
                          const rho = Math.round(
                            Math.max(
                              700,
                              Math.min(1400, numberDensityToMassDensityKgM3(parseFloat(e.target.value))),
                            ),
                          );
                          updateConfig({ waterDensity: rho });
                        }}
                        style={{ ['--pct' as string]: `${pctN.toFixed(1)}%` }}
                        className="liquid-slider w-full"
                      />
                      <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-4 gap-0.5">
                        {[
                          { label: 'Leicht', rho: 780, sal: 0 },
                          { label: '4 °C', rho: 1000, sal: 0 },
                          { label: 'Ozean', rho: 1025, sal: 35 },
                          { label: 'Sole', rho: 1280, sal: 40 },
                        ].map((p) => {
                          const active = Math.abs(config.waterDensity - p.rho) <= 18;
                          return (
                            <button
                              key={p.label}
                              type="button"
                              onClick={() => {
                                updateSystemParams({ salinityPsu: p.sal });
                                updateConfig({ waterDensity: p.rho });
                              }}
                              className={`liquid-glass-chip py-[3px] px-1 rounded-lg text-[10px] font-medium cursor-pointer truncate ${
                                active ? 'liquid-glass-chip-active' : ''
                              }`}
                            >
                              {p.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* Real-Time Hydrodynamic Impact Force ("Wasser-Wucht") */}
                    <div
                      data-testid="live-impact-readout"
                      className="liquid-glass-inset rounded-xl py-1 px-1 grid grid-cols-3 text-center"
                    >
                      <div className="px-1">
                        <div className="text-[9px] text-sky-100/60">Wasser-Wucht</div>
                        <div
                          className={`text-[11px] font-bold tabular-nums ${impactColor}`}
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {impact ? impact.totalForceKn.toFixed(1) : '0.0'} kN
                        </div>
                        <div
                          className="text-[9px] text-sky-100/65 tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          ≈ {impact ? impact.equivalentMassTons.toFixed(2) : '0.00'} t
                        </div>
                      </div>
                      <div className="border-x border-white/[0.08] px-1">
                        <div className="text-[9px] text-sky-100/60">Stoßdruck</div>
                        <div
                          className="text-[11px] font-bold text-white tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {impact ? impact.peakImpactPressureKpa.toFixed(1) : '0.0'} kPa
                        </div>
                        <div
                          className="text-[9px] text-sky-100/65 tabular-nums truncate"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          WH +{impact ? Math.round(impact.waterHammerKpa) : 0}
                        </div>
                      </div>
                      <div className="px-1">
                        <div className="text-[9px] text-sky-100/60">Leistung</div>
                        <div
                          className="text-[11px] font-bold text-emerald-200 tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {impact ? impact.hydraulicPowerKw.toFixed(1) : '0.0'} kW
                        </div>
                        <div className="text-[9px] text-sky-100/70 truncate">
                          {impact ? impact.severityLabel : 'Ruhig'}
                        </div>
                      </div>
                    </div>
                  </section>
                );
              })()}

              {/* 2. Solver + Visualisierung — Recessed Optical Troughs */}
              <section className="liquid-glass-section space-y-1.5">
                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold text-white">Solver</span>
                    <span className="text-[10px] text-sky-200/75 truncate">
                      {activeSolverDoc?.name.split('–')[1]?.trim() ?? activeSolverDoc?.name}
                    </span>
                  </div>
                  <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-4 gap-0.5">
                    {SOLVER_DOCS.map((s) => {
                      const active = config.solverMode === s.id;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          title={`${s.name} (${s.classification})`}
                          onClick={() => updateConfig({ solverMode: s.id })}
                          className={`liquid-glass-chip py-[3px] px-1 rounded-lg text-[10px] font-bold uppercase text-center cursor-pointer truncate ${
                            active ? 'liquid-glass-chip-active' : ''
                          }`}
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {s.id === 'gerstner' ? 'Gerst.' : s.id}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold text-white">Ansicht</span>
                    <span className="text-[10px] text-sky-200/70">Vis. / Mess.</span>
                  </div>
                  <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-2 gap-0.5">
                    {RENDER_OPTIONS.map((r) => {
                      const active = config.renderMode === r.id;
                      return (
                        <button
                          key={r.id}
                          type="button"
                          title={r.label}
                          onClick={() => updateConfig({ renderMode: r.id })}
                          className={`liquid-glass-chip px-2 py-[3px] rounded-lg text-[10px] font-medium text-left cursor-pointer truncate ${
                            active ? 'liquid-glass-chip-active' : ''
                          }`}
                        >
                          {r.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </section>

              {/* 3. Himmel & Gelände — Two Sleek Single-Line Troughs */}
              <section className="liquid-glass-section space-y-1">
                <div className="flex items-center gap-2">
                  <Sun size={12} className="text-amber-300 shrink-0" />
                  <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-4 gap-0.5 flex-1 min-w-0">
                    {SKY_PRESET_LIST.map((preset) => {
                      const active = skyPreset === preset.id;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          onClick={() => setSkyPreset(preset.id)}
                          className={`liquid-glass-chip py-[3px] px-1 rounded-lg text-[10px] font-medium cursor-pointer truncate ${
                            active ? 'liquid-glass-chip-active' : ''
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Mountain size={12} className="text-cyan-300 shrink-0" />
                  <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-3 gap-0.5 flex-1 min-w-0">
                    {TOPOGRAPHIC_TEMPLATES.map((tpl) => (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => handleApplyTopographicTemplate(tpl.id)}
                        title={`${tpl.label}: ${tpl.subtitle} (oder Heightmap direkt ins Becken ziehen)`}
                        className="liquid-glass-chip py-[3px] px-1.5 rounded-lg text-[10px] font-medium cursor-pointer truncate"
                      >
                        {tpl.label.split('-')[0]}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => heightmapInputRef.current?.click()}
                    title="Eigene Heightmap-Datei laden (.png, .jpg, .raw, .pgm)"
                    aria-label="Heightmap-Datei laden"
                    className="liquid-glass-pill p-1 rounded-lg text-cyan-200 hover:text-white cursor-pointer shrink-0"
                  >
                    <Upload size={12} />
                  </button>
                  <input
                    ref={heightmapInputRef}
                    type="file"
                    accept=".png,.jpg,.jpeg,.webp,.raw,.r16,.pgm"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleImportHeightmapFile(f);
                      e.target.value = '';
                    }}
                  />
                </div>
              </section>

              {/* 4. Grafik-Pipeline & HDR Tone Mapping (Compact + Expandable Diagnostics) */}
              <section className="liquid-glass-section space-y-1">
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="text-[11px] font-semibold text-white">Grafik</span>
                    <span
                      className={`text-[9.5px] font-bold uppercase ${
                        gpuDiag?.activeBackend === 'webgpu'
                          ? 'text-emerald-300'
                          : gpuDiag?.activeBackend === 'webgl2'
                            ? 'text-cyan-300'
                            : 'text-amber-300'
                      }`}
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {gpuDiag?.activeBackend ?? '…'}
                    </span>
                  </div>
                  <div className="flex items-center gap-1">
                    <div className="liquid-glass-inset p-0.5 rounded-lg flex items-center gap-0.5">
                      {(
                        [
                          { id: 'auto', label: 'Auto' },
                          { id: 'webgpu', label: 'GPU' },
                          { id: 'webgl2', label: 'GL2' },
                        ] as const
                      ).map((b) => (
                        <button
                          key={b.id}
                          type="button"
                          title={`Backend: ${b.id.toUpperCase()}`}
                          onClick={() => updateGraphics({ backendPreference: b.id })}
                          className={`liquid-glass-chip px-1.5 py-0.5 rounded-md text-[10px] font-semibold cursor-pointer ${
                            graphics.backendPreference === b.id ? 'liquid-glass-chip-active' : ''
                          }`}
                        >
                          {b.label}
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      aria-expanded={showGpuDetails}
                      onClick={() => setShowGpuDetails((v) => !v)}
                      title="GPU-Diagnose & Effekte ein-/ausklappen"
                      className="p-1 rounded-full text-sky-200/75 hover:text-white hover:bg-white/10 cursor-pointer"
                    >
                      <ChevronDown
                        size={13}
                        className={`transition-transform ${showGpuDetails ? 'rotate-180' : ''}`}
                      />
                    </button>
                  </div>
                </div>

                {/* HDR Tone Mapping (AgX / ACES — active in WebGPU & WebGL2) */}
                {gpuDiag?.activeBackend !== 'cpu2d' && (
                  <div className="flex items-center justify-between text-[10.5px]">
                    <span className="text-sky-100/80">Tone Mapping (HDR)</span>
                    <div className="liquid-glass-inset p-0.5 rounded-lg flex gap-0.5">
                      {(['agx', 'aces'] as const).map((tm) => (
                        <button
                          key={tm}
                          type="button"
                          data-testid={`tonemap-${tm}-btn`}
                          onClick={() => updateGraphics({ toneMapping: tm })}
                          className={`liquid-glass-chip px-2 py-0.5 rounded-md text-[10px] uppercase font-semibold cursor-pointer ${
                            graphics.toneMapping === tm ? 'liquid-glass-chip-active' : ''
                          }`}
                        >
                          {tm}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {showGpuDetails && (
                  <div className="space-y-1.5 pt-1">
                    {gpuDiag?.activeBackend === 'webgpu' && (
                      <div className="space-y-1.5">
                        <SliderField
                          label="Render-Skala"
                          value={graphics.renderScale}
                          min={0.5}
                          max={2.0}
                          step={0.1}
                          unit="×"
                          onChange={(v) => updateGraphics({ renderScale: v })}
                        />
                        <div className="liquid-glass-inset p-1 rounded-xl grid grid-cols-2 gap-0.5 text-[10px]">
                          {(
                            [
                              ['enableSsr', 'SSR Reflexion'],
                              ['enableGtao', 'GTAO + SSGI'],
                              ['enablePcss', 'PCSS Schatten'],
                              ['enableCaustics', 'Caustics'],
                              ['enableVolumetricFog', 'Vol. Nebel'],
                              ['enableBloom', 'Bloom (HDR)'],
                              ['enableTaa', 'TAA Glättung'],
                              ['adaptiveResolution', 'Adapt. Skala'],
                            ] as const
                          ).map(([key, label]) => (
                            <button
                              key={key}
                              type="button"
                              onClick={() => updateGraphics({ [key]: !graphics[key] })}
                              className={`liquid-glass-chip px-1.5 py-0.5 rounded-lg text-left cursor-pointer truncate ${
                                graphics[key] ? 'liquid-glass-chip-active' : 'opacity-70'
                              }`}
                            >
                              {graphics[key] ? '✓ ' : '○ '}
                              {label}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                    {gpuDiag && (
                      <div
                        className="liquid-glass-inset p-2 rounded-xl text-[9.5px] space-y-0.5 text-sky-100/80 tabular-nums"
                        style={{ fontFamily: "'JetBrains Mono', monospace" }}
                      >
                        <div className="truncate text-white" title={gpuDiag.adapterName}>
                          {gpuDiag.adapterName}
                        </div>
                        <div className="flex justify-between">
                          <span>{gpuDiag.renderWidth}×{gpuDiag.renderHeight} ({gpuDiag.renderScaleActual.toFixed(1)}×)</span>
                          <span>CPU {(telemetry?.physicsMs ?? 0).toFixed(2)}ms · R {gpuDiag.renderCpuMs.toFixed(1)}ms</span>
                        </div>
                        {gpuDiag.fallbackReason && (
                          <div className="text-amber-200 leading-tight">{gpuDiag.fallbackReason}</div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </section>

              {/* 5. Collapsible Accordion: Auflösung, Voxel-Welt & Umgebung */}
              <section className="liquid-glass-section space-y-2">
                <button
                  type="button"
                  aria-expanded={showAdvancedEnv}
                  onClick={() => setShowAdvancedEnv((v) => !v)}
                  className="w-full flex items-center justify-between gap-2 text-left cursor-pointer"
                >
                  <span className="text-[11px] font-semibold text-white">
                    Auflösung, Voxel &amp; Hindernisse
                  </span>
                  <span
                    className="inline-flex items-center gap-1 text-[10px] text-cyan-200/85 tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <span>{config.gridSize}²</span>
                    <ChevronDown
                      size={13}
                      className={`transition-transform ${showAdvancedEnv ? 'rotate-180' : ''}`}
                    />
                  </span>
                </button>
                {showAdvancedEnv && (
                  <div className="space-y-2 pt-1">
                    <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-5 gap-0.5">
                      {GRID_RESOLUTIONS.map((g) => {
                        const active = config.gridSize === g.size;
                        return (
                          <button
                            key={g.size}
                            type="button"
                            onClick={() => updateConfig({ gridSize: g.size })}
                            className={`liquid-glass-chip py-1 px-0.5 rounded-lg text-center cursor-pointer ${
                              active ? 'liquid-glass-chip-active' : ''
                            }`}
                          >
                            <div
                              className="text-[10.5px] font-semibold"
                              style={{ fontFamily: "'JetBrains Mono', monospace" }}
                            >
                              {g.label}
                            </div>
                          </button>
                        );
                      })}
                    </div>

                    {isParticleSolver(config.solverMode) && (
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-[10.5px] text-sky-100/80">
                          Partikel ({config.solverMode.toUpperCase()}):
                        </span>
                        <div className="liquid-glass-inset p-0.5 rounded-lg flex gap-0.5">
                          {PARTICLE_COUNTS.map((cnt) => (
                            <button
                              key={cnt}
                              type="button"
                              onClick={() => updateConfig({ particleCount: cnt })}
                              className={`liquid-glass-chip px-1.5 py-0.5 rounded-md text-[10px] cursor-pointer ${
                                config.particleCount === cnt ? 'liquid-glass-chip-active font-semibold' : ''
                              }`}
                              style={{ fontFamily: "'JetBrains Mono', monospace" }}
                            >
                              {cnt}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="liquid-glass-inset p-1 rounded-xl grid grid-cols-2 gap-0.5">
                      {OBSTACLE_OPTIONS.map((o) => {
                        const active = config.obstacleLayout === o.id;
                        return (
                          <button
                            key={o.id}
                            type="button"
                            onClick={() => updateConfig({ obstacleLayout: o.id })}
                            className={`liquid-glass-chip px-2 py-1 rounded-lg text-[10.5px] font-medium cursor-pointer truncate ${
                              active ? 'liquid-glass-chip-active' : ''
                            }`}
                          >
                            {o.label}
                          </button>
                        );
                      })}
                    </div>

                    <div className="grid grid-cols-2 gap-x-2 gap-y-1 pt-0.5 text-[10.5px]">
                      <label className="flex items-center gap-1.5 text-emerald-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={config.adaptiveCfl}
                          onChange={(e) => updateConfig({ adaptiveCfl: e.target.checked })}
                          className="accent-emerald-400 rounded"
                        />
                        Adaptives CFL
                      </label>
                      <label className="flex items-center gap-1.5 text-cyan-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={config.voxelMode}
                          onChange={(e) => {
                            const checked = e.target.checked;
                            updateConfig({ voxelMode: checked });
                            if (!checked && toolMode === 'voxel') setToolMode('orbit');
                          }}
                          className="accent-cyan-400 rounded"
                        />
                        Voxel-Welt
                      </label>
                      <label className="flex items-center gap-1.5 text-sky-100/85 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={config.showGroundwater}
                          onChange={(e) => updateConfig({ showGroundwater: e.target.checked })}
                          className="accent-cyan-400 rounded"
                        />
                        Grundwasser
                      </label>
                      <label className="flex items-center gap-1.5 text-sky-100/85 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={config.buoyancyEnabled}
                          onChange={(e) => updateConfig({ buoyancyEnabled: e.target.checked })}
                          className="accent-cyan-400 rounded"
                        />
                        FSI-Körper
                      </label>
                      <label className="flex items-center gap-1.5 text-sky-100/85 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={config.showForceVectors}
                          onChange={(e) => updateConfig({ showForceVectors: e.target.checked })}
                          className="accent-cyan-400 rounded"
                        />
                        Kraftvektoren
                      </label>
                      <label className="flex items-center gap-1.5 text-sky-100/85 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={Boolean(config.showVelocityField)}
                          onChange={(e) => updateConfig({ showVelocityField: e.target.checked })}
                          className="accent-cyan-400 rounded"
                        />
                        Strömungsfeld
                      </label>
                      <label className="flex items-center gap-1.5 text-rose-200 cursor-pointer col-span-2">
                        <input
                          type="checkbox"
                          checked={Boolean(config.destructionEnabled)}
                          onChange={(e) => updateConfig({ destructionEnabled: e.target.checked })}
                          className="accent-rose-400 rounded"
                        />
                        Hydraulische Zerstörung (Dammbruch)
                      </label>
                    </div>
                  </div>
                )}
              </section>

              {/* 6. Collapsible Accordion: Eigene Szenarien */}
              <section className="liquid-glass-section space-y-2">
                <button
                  type="button"
                  aria-expanded={showCustomScenarios}
                  onClick={() => setShowCustomScenarios((v) => !v)}
                  className="w-full flex items-center justify-between gap-2 text-left cursor-pointer"
                >
                  <span className="text-[11px] font-semibold text-white">
                    Eigene Szenarien
                  </span>
                  <span className="inline-flex items-center gap-1 text-[10px] text-sky-200/75 tabular-nums">
                    <span>{customScenarios.length}</span>
                    <ChevronDown
                      size={13}
                      className={`transition-transform ${showCustomScenarios ? 'rotate-180' : ''}`}
                    />
                  </span>
                </button>
                {showCustomScenarios && (
                  <div className="space-y-1.5 pt-1">
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={customScenarioName}
                        onChange={(e) => setCustomScenarioName(e.target.value)}
                        placeholder="Setup benennen…"
                        className="liquid-glass-inset flex-1 min-w-0 px-2.5 py-1 rounded-lg text-[11px] text-white placeholder:text-sky-200/45 focus:outline-none focus:border-cyan-300/60"
                      />
                      <button
                        type="button"
                        onClick={handleSaveCustomScenario}
                        className="liquid-btn liquid-btn-primary px-2.5 py-1 rounded-lg text-[11px] font-semibold cursor-pointer shrink-0"
                      >
                        + Neu
                      </button>
                    </div>
                    {customScenarios.length > 0 && (
                      <div className="space-y-1 max-h-32 overflow-y-auto">
                        {customScenarios.map((sc) => (
                          <div
                            key={sc.id}
                            className="liquid-glass-inset flex items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-lg"
                          >
                            <button
                              type="button"
                              onClick={() => void handleLoadCustomScenario(sc)}
                              className="min-w-0 flex-1 text-left cursor-pointer group"
                            >
                              <div className="text-[11px] font-medium text-white group-hover:text-cyan-200 truncate">
                                {sc.name}
                              </div>
                            </button>
                            <button
                              type="button"
                              onClick={() => handleDeleteCustomScenario(sc.id)}
                              title="Szenario löschen"
                              className="p-0.5 rounded text-sky-200/60 hover:text-rose-300 cursor-pointer shrink-0"
                            >
                              <Trash2 size={11} />
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </section>

              {/* 7. Collapsible Compact Messsonde (Live KPI strip inline + expandable sparkline) */}
              <section className="liquid-glass-section space-y-2">
                <button
                  type="button"
                  aria-expanded={showProbeDrawer}
                  onClick={() => setShowProbeDrawer((v) => !v)}
                  className="w-full flex items-center justify-between gap-1.5 text-left cursor-pointer"
                >
                  <span className="flex items-center gap-1.5 text-[11px] font-semibold text-white shrink-0">
                    <Target size={11} className="text-cyan-300" />
                    <span>Sonde</span>
                  </span>
                  <span
                    className="flex items-center gap-1.5 text-[10px] tabular-nums truncate"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    {probeData ? (
                      <>
                        <span className="text-cyan-200">{probeData.waterDepth.toFixed(2)}m</span>
                        <span className="text-sky-200/35">·</span>
                        <span className="text-amber-200">{probeData.velocityMs.toFixed(1)}m/s</span>
                        <span className="text-sky-200/35">·</span>
                        <span className="text-rose-200">{probeData.pressureKpa.toFixed(1)}kPa</span>
                      </>
                    ) : (
                      <span className="text-sky-200/60">inaktiv</span>
                    )}
                    <ChevronDown
                      size={13}
                      className={`text-sky-200/75 transition-transform shrink-0 ${showProbeDrawer ? 'rotate-180' : ''}`}
                    />
                  </span>
                </button>

                {showProbeDrawer && (
                  <div className="space-y-1.5 pt-1">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] text-sky-100/70">
                        Live-Zeitreihe ({probeHistory.length} Pkt.)
                      </span>
                      <button
                        type="button"
                        onClick={() => void handleExportProbeCsv()}
                        disabled={probeHistory.length === 0}
                        className="liquid-glass-pill inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold disabled:opacity-40 cursor-pointer"
                      >
                        <Download size={10} />
                        <span>CSV</span>
                      </button>
                    </div>
                    {probeData && probeHistory.length > 2 ? (() => {
                      const w = 300;
                      const h = 48;
                      const maxDepth = Math.max(0.5, ...probeHistory.map((p) => p.depth));
                      const maxSpeed = Math.max(0.5, ...probeHistory.map((p) => p.speed));
                      const maxPress = Math.max(2, ...probeHistory.map((p) => p.pressureKpa));
                      const toPath = (vals: number[], maxVal: number) =>
                        vals
                          .map((v, i) => {
                            const x = (i / Math.max(1, vals.length - 1)) * w;
                            const y = h - 4 - (Math.min(v, maxVal) / maxVal) * (h - 8);
                            return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
                          })
                          .join(' ');
                      return (
                        <div className="liquid-glass-inset rounded-xl p-1.5">
                          <svg
                            viewBox={`0 0 ${w} ${h}`}
                            className="w-full h-11 overflow-visible"
                            preserveAspectRatio="none"
                          >
                            <path
                              d={toPath(probeHistory.map((p) => p.depth), maxDepth)}
                              fill="none"
                              stroke="#22d3ee"
                              strokeWidth="1.8"
                            />
                            <path
                              d={toPath(probeHistory.map((p) => p.speed), maxSpeed)}
                              fill="none"
                              stroke="#fbbf24"
                              strokeWidth="1.4"
                              strokeDasharray="3 2"
                            />
                            <path
                              d={toPath(probeHistory.map((p) => p.pressureKpa), maxPress)}
                              fill="none"
                              stroke="#fb7185"
                              strokeWidth="1.4"
                            />
                          </svg>
                          <div className="flex items-center justify-between text-[9px] text-sky-100/70 mt-0.5">
                            <span className="text-cyan-300">─ Tiefe</span>
                            <span className="text-amber-300">┄ Tempo</span>
                            <span className="text-rose-300">─ Druck</span>
                            <span style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                              Fr {probeData.froudeNumber.toFixed(2)}
                            </span>
                          </div>
                        </div>
                      );
                    })() : (
                      <p className="text-[10.5px] text-sky-100/65">
                        Mit dem Werkzeug „Sonde“ ins 3D-Becken klicken, um Messkurven aufzuzeichnen.
                      </p>
                    )}
                  </div>
                )}
              </section>
            </>
            );
          })()}

          {/* TAB 2: KI-LAB (LOKALE BROWSER-KI) */}
          {activeTab === 'ai' && (
            <LocalAiPanel
              engineRef={engineRef}
              config={config}
              aiState={localAi ?? DEFAULT_LOCAL_AI_STATE}
              onUpdateAiState={updateLocalAi}
              onApplyAiScenario={handleApplyAiScenario}
              onSaveAiScenario={handleSaveAiScenario}
              onEngineMutated={handleEngineMutated}
              handCursorRef={handCursorRef}
            />
          )}

          {/* TAB 3: PHYSIK */}
          {activeTab === 'physics' && (
            <>
              <MolecularDensityInspector
                config={config}
                systemParams={systemParams}
                telemetry={telemetry}
                onUpdateConfig={updateConfig}
                onUpdateSystemParams={updateSystemParams}
              />

              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-cyan-200">
                  <Wind size={13} />
                  <span>Strömung, Spannung &amp; Kapillarität</span>
                </div>
                <SliderField
                  label="Gravitation (g)"
                  value={config.gravity}
                  min={1.6}
                  max={20}
                  step={0.1}
                  unit="m/s²"
                  onChange={(v) => updateConfig({ gravity: v })}
                />
                <SliderField
                  label="Viskosität"
                  value={config.viscosity}
                  min={0.002}
                  max={0.12}
                  step={0.002}
                  onChange={(v) => updateConfig({ viscosity: v })}
                />
                <SliderField
                  label="Oberflächenspannung (γ)"
                  value={config.surfaceTension}
                  min={0}
                  max={0.25}
                  step={0.005}
                  unit="N/m"
                  onChange={(v) => updateConfig({ surfaceTension: v })}
                />
                <SliderField
                  label="Kontaktwinkel (θ)"
                  value={config.contactAngleDeg}
                  min={0}
                  max={135}
                  step={5}
                  unit="°"
                  onChange={(v) => updateConfig({ contactAngleDeg: v })}
                />
                <SliderField
                  label="Windgeschwindigkeit"
                  value={config.windSpeed}
                  min={0}
                  max={25}
                  step={0.5}
                  unit="m/s"
                  onChange={(v) => updateConfig({ windSpeed: v })}
                />
                <SliderField
                  label="Turbulenz-Stärke"
                  value={config.turbulenceStrength}
                  min={0}
                  max={2}
                  step={0.05}
                  onChange={(v) => updateConfig({ turbulenceStrength: v })}
                />
              </section>

              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-amber-200">
                  <Mountain size={13} />
                  <span>Erosion, Versickerung &amp; Grundwasser</span>
                </div>
                <SliderField
                  label="Boden-Durchlässigkeit (K_s)"
                  value={config.permeabilityKs}
                  min={0}
                  max={0.15}
                  step={0.005}
                  unit="m/s"
                  onChange={(v) => updateConfig({ permeabilityKs: v })}
                />
                <SliderField
                  label="Starkregen / Zufluss"
                  value={config.inflowRate}
                  min={0}
                  max={1.5}
                  step={0.05}
                  onChange={(v) => updateConfig({ inflowRate: v })}
                />
                <SliderField
                  label="Hydraulische Erosionsrate"
                  value={config.erosionRate}
                  min={0}
                  max={2}
                  step={0.05}
                  onChange={(v) => updateConfig({ erosionRate: v })}
                />
                <SliderField
                  label="Sedimentkapazität"
                  value={config.sedimentCapacity}
                  min={0}
                  max={2}
                  step={0.05}
                  onChange={(v) => updateConfig({ sedimentCapacity: v })}
                />
              </section>

              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-200">
                  <Anchor size={13} />
                  <span>Auftrieb &amp; Dichte</span>
                </div>
                <SliderField
                  label="Wasserdichte (ρ)"
                  value={config.waterDensity}
                  min={800}
                  max={1300}
                  step={10}
                  unit="kg/m³"
                  onChange={(v) => updateConfig({ waterDensity: v })}
                />
                <SliderField
                  label="Körperdichte (Basis)"
                  value={config.buoyancyBodyDensity}
                  min={200}
                  max={1400}
                  step={20}
                  unit="kg/m³"
                  onChange={(v) => updateConfig({ buoyancyBodyDensity: v })}
                />
              </section>

              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-sky-200">
                  <Thermometer size={13} />
                  <span>Thermodynamik (Eis / Flüssig / Dampf)</span>
                </div>
                <SliderField
                  label="Temperatur"
                  value={config.temperatureC}
                  min={-20}
                  max={120}
                  step={1}
                  unit="°C"
                  onChange={(v) => updateConfig({ temperatureC: v })}
                />
                <div className="liquid-glass-inset p-0.5 rounded-xl grid grid-cols-3 gap-0.5">
                  <button
                    type="button"
                    onClick={() => updateConfig({ temperatureC: -12 })}
                    className={`liquid-glass-chip py-1 px-1.5 rounded-lg text-[10.5px] flex items-center justify-center gap-1 cursor-pointer ${
                      phaseLabel === 'Eis' ? 'liquid-glass-chip-active' : ''
                    }`}
                  >
                    <Snowflake size={11} /> −12 °C
                  </button>
                  <button
                    type="button"
                    onClick={() => updateConfig({ temperatureC: 20 })}
                    className={`liquid-glass-chip py-1 px-1.5 rounded-lg text-[10.5px] flex items-center justify-center gap-1 cursor-pointer ${
                      phaseLabel === 'Flüssig' ? 'liquid-glass-chip-active' : ''
                    }`}
                  >
                    <Droplets size={11} /> 20 °C
                  </button>
                  <button
                    type="button"
                    onClick={() => updateConfig({ temperatureC: 108 })}
                    className={`liquid-glass-chip py-1 px-1.5 rounded-lg text-[10.5px] flex items-center justify-center gap-1 cursor-pointer ${
                      phaseLabel === 'Dampf' ? 'liquid-glass-chip-active' : ''
                    }`}
                  >
                    <Flame size={11} /> 108 °C
                  </button>
                </div>
              </section>
            </>
          )}

          {/* TAB 2.5: MULTISKALEN-SYSTEMFORSCHUNG (MOLEKULAR -> GLOBAL) */}
          {activeTab === 'system' && (
            <WaterSystemsPanel
              config={config}
              systemParams={systemParams}
              telemetry={telemetry}
              onUpdateSystemParams={updateSystemParams}
              onUpdateConfig={updateConfig}
            />
          )}

          {/* TAB 3: VERIFIKATION & MESSUNG */}
          {activeTab === 'verification' && (
            <>
              {/* Reproducible Scientific Validation Suite (count derived from suite) */}
              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
                    <ShieldCheck size={14} />
                    <span>Wissenschaftliche Validierungs-Suite</span>
                  </div>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-semibold">
                    {VALIDATION_SUITE_TEST_COUNT} Tests
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 leading-snug">
                  Prüft alle 6 Solver + Hydrostatik/Darcy, Ritter (1892), L₁/L₂/L∞ &amp; Ordnung p,
                  CFL ≤ 0,50, AMR-Refluxing, SWE↔Partikel, APIC-Wirbel, MLS-MPM Neo-Hooke, FESCH
                  Split/Merge, 7-Tage-Stabilität &amp; 3 gezielte Regressionen (B-Spline, Transfer, Divergenz).
                </p>
                <button
                  type="button"
                  disabled={isValidating || isBenchmarking || isProfilingScaling || isRunningFesch}
                  onClick={handleRunValidationSuite}
                  className="w-full py-2 px-3 rounded-lg bg-gradient-to-r from-emerald-500 to-cyan-500 hover:from-emerald-400 hover:to-cyan-400 disabled:opacity-60 text-slate-950 text-xs font-bold cursor-pointer transition-all"
                >
                  {isValidating
                    ? validationStatusText || 'Validiere…'
                    : `Alle ${VALIDATION_SUITE_TEST_COUNT} Referenztests ausführen`}
                </button>

                {validationResults.length > 0 &&
                  (appState.validationSuiteVersion !== VALIDATION_SUITE_VERSION ||
                    validationResults.length !== VALIDATION_SUITE_TEST_COUNT) && (
                    <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/35 text-[10px] text-amber-200 leading-snug">
                      Hinweis: Angezeigte Ergebnisse stammen aus einem älteren gespeicherten Lauf (
                      {validationResults.length} Tests). Klicke oben auf „Alle{' '}
                      {VALIDATION_SUITE_TEST_COUNT} Referenztests ausführen“ für aktuelle
                      PASS02-Messwerte.
                    </div>
                  )}

                {validationResults.length > 0 && (
                  <div className="space-y-1.5 pt-1">
                    {validationResults.map((vr) => (
                      <div
                        key={vr.id}
                        className={`p-2 rounded-lg border text-[10px] space-y-0.5 ${
                          vr.passed
                            ? 'bg-emerald-500/8 border-emerald-500/30'
                            : 'bg-rose-500/10 border-rose-500/35'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-white">
                            {vr.title}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded font-bold shrink-0 ${
                              vr.passed
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : 'bg-rose-500/20 text-rose-300'
                            }`}
                          >
                            {vr.passed ? 'PASS' : 'FAIL'}
                          </span>
                        </div>
                        <div
                          className="text-cyan-200"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {vr.measuredSummary}
                        </div>
                        <div className="text-slate-400">{vr.referenceSummary}</div>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* Interactive HydroWitness Analytical & Research Suites (R0.2b-R0.5c) */}
              <HydroWitnessPanel onToast={showToast} />

              {/* Conservation & Stability */}
              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-300">
                    <ShieldCheck size={14} />
                    <span>Erhaltungsgrößen &amp; Stabilität</span>
                  </div>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-semibold">
                    Gemessen ({telemetry?.conservation.substepsUsed ?? 1}× Substep)
                  </span>
                </div>

                {telemetry ? (
                  <div
                    className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-[11px] tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="flex justify-between">
                      <span className="text-slate-400">Start M₀:</span>
                      <span className="text-slate-200">
                        {telemetry.conservation.initialMassKg.toFixed(0)} kg
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Aktuell M:</span>
                      <span className="text-white">
                        {telemetry.conservation.currentMassKg.toFixed(0)} kg
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Fehler ΔM:</span>
                      <span
                        className={
                          Math.abs(telemetry.conservation.massErrorPct) < 1
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                        }
                      >
                        {telemetry.conservation.massErrorPct.toFixed(3)} %
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Impuls |P|:</span>
                      <span className="text-cyan-300">
                        {telemetry.conservation.totalMomentumKgMs.toFixed(0)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">E_kin:</span>
                      <span className="text-slate-200">
                        {telemetry.conservation.kineticEnergyJ.toFixed(0)} J
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">E_pot:</span>
                      <span className="text-slate-200">
                        {telemetry.conservation.potentialEnergyJ.toFixed(0)} J
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">CFL-Zahl:</span>
                      <span
                        className={
                          telemetry.conservation.cflNumber < 1
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                        }
                      >
                        {telemetry.conservation.cflNumber.toFixed(3)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Status:</span>
                      <span
                        className={
                          telemetry.conservation.isStable
                            ? 'text-emerald-400'
                            : 'text-rose-400'
                        }
                      >
                        {telemetry.conservation.hasNaN
                          ? 'NaN!'
                          : telemetry.conservation.isStable
                            ? 'Stabil'
                            : 'CFL > 1'}
                      </span>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-400">Warte auf Messdaten…</p>
                )}
              </section>

              {/* Analytical Reference Values */}
              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-sky-300">
                    <Activity size={14} />
                    <span>Analytische Referenzwerte</span>
                  </div>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 font-semibold">
                    Analytisch
                  </span>
                </div>
                {telemetry && (
                  <div
                    className="space-y-1 text-[11px] tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="flex justify-between">
                      <span className="text-slate-400">Hydrostatik P=ρgh (Sonde):</span>
                      <span className="text-sky-200">
                        {telemetry.analytical.hydrostaticPressureAtProbeKpa.toFixed(2)} kPa
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Wellentempo c=√(gh):</span>
                      <span className="text-sky-200">
                        {telemetry.analytical.shallowWaveCelerityMs.toFixed(2)} m/s
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Jurin-Kapillarstieg (r=2mm):</span>
                      <span className="text-sky-200">
                        {telemetry.analytical.jurinCapillaryRiseMm.toFixed(2)} mm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Ritter-Front 2√(gh₀):</span>
                      <span className="text-sky-200">
                        {telemetry.analytical.ritterDamFrontVelocityMs.toFixed(2)} m/s
                      </span>
                    </div>
                  </div>
                )}
              </section>

              {/* Voxel Compression, Streaming & Adaptive Cells */}
              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
                    <Box size={14} />
                    <span>Voxel-Speicher, RLE &amp; Streaming</span>
                  </div>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-semibold">
                    Gemessen
                  </span>
                </div>
                {telemetry && (
                  <div
                    className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="flex justify-between">
                      <span className="text-slate-400">Chunks:</span>
                      <span className="text-white">
                        {telemetry.voxelStats.activeChunks}/{telemetry.voxelStats.totalChunks}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">RLE-Faktor:</span>
                      <span className="text-emerald-300">
                        {telemetry.voxelStats.compressionRatio.toFixed(2)}×
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Roh → RLE:</span>
                      <span className="text-slate-200">
                        {telemetry.voxelStats.rawBytes}→{telemetry.voxelStats.rleCompressedBytes}B
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Aktiv-Zellen:</span>
                      <span className="text-cyan-300">
                        {telemetry.voxelStats.activeCellRatioPct.toFixed(0)} %
                      </span>
                    </div>
                    <div className="flex justify-between col-span-2">
                      <span className="text-slate-400">Delta-Streaming:</span>
                      <span className="text-amber-300">
                        {telemetry.voxelStats.dirtyChunkStreamBytesPerSec} Bytes/s
                      </span>
                    </div>
                  </div>
                )}
              </section>

              {/* Local 3D Sensor Probe */}
              <section className="liquid-glass-section space-y-1.5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
                    <Target size={14} />
                    <span>3D-Messsonde (Lokal)</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setToolMode('probe')}
                    className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25 cursor-pointer"
                  >
                    Setzen
                  </button>
                </div>
                {probeData && (
                  <div
                    className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="flex justify-between">
                      <span className="text-slate-400">Tiefe h:</span>
                      <span className="text-white">{probeData.waterDepth.toFixed(3)} m</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Grundw.:</span>
                      <span className="text-sky-300">
                        {(probeData.groundwaterDepth * 100).toFixed(1)} cm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Tempo |v|:</span>
                      <span className="text-emerald-300">{probeData.velocityMs.toFixed(2)} m/s</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Erosion Δb:</span>
                      <span className="text-amber-300">
                        {(probeData.erosionDelta * 100).toFixed(1)} cm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Staudruck p_dyn:</span>
                      <span className="text-cyan-200">
                        {probeData.dynamicPressureKpa.toFixed(2)} kPa
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Bernoulli p_ges:</span>
                      <span className="text-white">
                        {probeData.totalPressureKpa.toFixed(2)} kPa
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Froude Fr:</span>
                      <span
                        className={
                          probeData.froudeNumber >= 1
                            ? 'text-amber-300'
                            : 'text-emerald-300'
                        }
                      >
                        {probeData.froudeNumber.toFixed(2)}{' '}
                        {probeData.froudeNumber >= 1 ? '(schießend)' : '(strömend)'}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Reynolds Re:</span>
                      <span className="text-sky-200">
                        {probeData.reynoldsNumber >= 1e5
                          ? probeData.reynoldsNumber.toExponential(1)
                          : probeData.reynoldsNumber.toFixed(0)}
                      </span>
                    </div>
                  </div>
                )}
              </section>

              <TelemetryCharts history={telemetryHistory} />
            </>
          )}

          {/* TAB 4: BENCHMARK & EXPORTE */}
          {activeTab === 'benchmark' && (
            <>
              <section className="liquid-glass-section space-y-2.5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
                    <Cpu size={14} />
                    <span>Echte CPU-Messung (performance.now)</span>
                  </div>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-semibold">
                    Ungefälscht
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Misst reale Schrittzeiten (Ø, P95, Max), echte Speicher-Bytes,
                  Massenerhaltungsfehler und CFL-Stabilität bei festem Zeitschritt
                  (dt = 1/60 s) und deterministischem Seed.
                </p>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">
                      Deterministischer Seed
                    </label>
                    <input
                      type="number"
                      value={config.seed}
                      onChange={(e) =>
                        updateConfig({
                          seed: Math.max(1, parseInt(e.target.value, 10) || 1),
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-white"
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">
                      Schritte (dt = 1/60 s)
                    </label>
                    <div className="grid grid-cols-3 gap-1">
                      {([60, 120, 240] as const).map((f) => (
                        <button
                          key={f}
                          type="button"
                          onClick={() => setBenchmarkFrames(f)}
                          className={`py-1.5 rounded-lg text-xs font-medium border cursor-pointer ${
                            benchmarkFrames === f
                              ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                              : 'bg-slate-950 border-slate-800 text-slate-400'
                          }`}
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <button
                    type="button"
                    disabled={isBenchmarking}
                    onClick={handleRunSingleBenchmark}
                    className="w-full py-2 px-3 rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 hover:from-cyan-400 hover:to-sky-400 disabled:opacity-60 text-slate-950 text-xs font-bold flex items-center justify-center gap-2 transition-all cursor-pointer"
                  >
                    <Gauge size={14} />
                    {isBenchmarking
                      ? benchmarkStatusText
                      : `Aktiven Solver (${config.solverMode.toUpperCase()}) messen`}
                  </button>
                  <button
                    type="button"
                    disabled={isBenchmarking || isProfilingScaling || isValidating}
                    onClick={handleRunComparativeSuite}
                    className="w-full py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-60 border border-cyan-500/40 text-cyan-200 text-xs font-semibold flex items-center justify-center gap-2 transition-all cursor-pointer"
                  >
                    <BarChart3 size={14} />
                    Alle 6 Solver (SWE–MPM) identisch vergleichen
                  </button>
                  <button
                    type="button"
                    disabled={isBenchmarking || isProfilingScaling || isValidating || isRunningFesch}
                    onClick={handleRunScalingProfiler}
                    className="w-full py-2 px-3 rounded-xl bg-indigo-500/15 hover:bg-indigo-500/25 disabled:opacity-60 border border-indigo-400/40 text-indigo-200 text-xs font-semibold flex items-center justify-center gap-2 transition-all cursor-pointer"
                  >
                    <Layers size={14} />
                    {isProfilingScaling
                      ? scalingStatusText || 'Messe Skalierungsgrenzen…'
                      : 'CPU/GPU-Limits, Sparse & 4.096-Chunk-Welt messen'}
                  </button>
                  <button
                    type="button"
                    disabled={isBenchmarking || isProfilingScaling || isValidating || isRunningFesch}
                    onClick={handleRunFeschResearch}
                    className="w-full py-2 px-3 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 disabled:opacity-60 border border-amber-400/40 text-amber-200 text-xs font-semibold flex items-center justify-center gap-2 transition-all cursor-pointer"
                  >
                    <Activity size={14} />
                    {isRunningFesch
                      ? feschStatusText || 'FESCH-Studie läuft…'
                      : 'FESCH-Studie: 10k–100M Voxel, Worst-Case & 7 Tage'}
                  </button>
                </div>
              </section>

              {/* FESCH Research Study Results (10k..100M, Fragmentation Regimes, 10m/6h/7d) */}
              {feschReport && (
                <section className="liquid-glass-section space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1.5 text-xs font-bold text-amber-300">
                      <Activity size={14} />
                      <span>FESCH-Systemstudie (10k–100M Voxel)</span>
                    </div>
                    <span className="text-[9px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-200 font-semibold">
                      Gemessen {feschReport.measuredAt}
                    </span>
                  </div>

                  {/* Staggered 10k..100M Table */}
                  <div className="space-y-1">
                    <div className="text-[10px] font-semibold text-slate-300">
                      Gestaffelte Skalierung (Repräsentiert / Simuliert / RAM / Schritt):
                    </div>
                    <div
                      className="space-y-1 text-[9.5px] tabular-nums"
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {feschReport.scaleTiers.map((t) => (
                        <div
                          key={t.tierLabel}
                          className="p-1.5 rounded bg-slate-950/80 border border-slate-800 space-y-0.5"
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-amber-300 font-bold">
                              {t.tierLabel} ({t.dims})
                            </span>
                            <span className="text-cyan-200">{t.stepMs.toFixed(2)} ms</span>
                            <span className="text-emerald-300">{t.feschMemoryKb} KB</span>
                            <span className="text-slate-500">
                              vs {t.denseEquivalentMb.toFixed(1)}MB
                            </span>
                          </div>
                          <div className="text-slate-400">
                            Gesp: {t.storedVoxels.toLocaleString('de-DE')} | Sim:{' '}
                            {t.simulatedVoxelsPerStep.toLocaleString('de-DE')} | ΔM:{' '}
                            {t.massErrorPct.toFixed(4)}%
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Best / Average / Worst-Case Fragmentation */}
                  <div className="space-y-1 pt-1 border-t border-slate-800">
                    <div className="text-[10px] font-semibold text-slate-300">
                      Fragmentierungs-Stresstest (32³ = 32.768 Voxel):
                    </div>
                    <div
                      className="space-y-1 text-[9.5px] tabular-nums"
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {feschReport.fragmentationCases.map((c) => (
                        <div
                          key={c.regime}
                          className={`p-1.5 rounded border space-y-0.5 ${
                            c.feschWinsMemory
                              ? 'bg-emerald-500/5 border-emerald-500/25'
                              : 'bg-rose-500/8 border-rose-500/30'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-white font-semibold">{c.regime}</span>
                            <span className="text-slate-400">
                              k̄={c.avgSpansPerCol.toFixed(1)}
                            </span>
                          </div>
                          <div className="text-slate-300">
                            Dicht: {(c.denseBytes / 1024).toFixed(1)}KB | VDB:{' '}
                            {(c.vdbBytes / 1024).toFixed(1)}KB | FESCH:{' '}
                            {(c.feschBytes / 1024).toFixed(1)}KB
                          </div>
                          <div
                            className={
                              c.feschWinsMemory ? 'text-emerald-300' : 'text-rose-300'
                            }
                          >
                            {c.verdict}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Long-Term Validation (10m / 6h / 7d) */}
                  <div className="space-y-1 pt-1 border-t border-slate-800">
                    <div className="text-[10px] font-semibold text-slate-300">
                      Langzeitvalidierung (Minuten / Stunden / Tage):
                    </div>
                    <div
                      className="space-y-1 text-[9.5px] tabular-nums"
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {feschReport.longTermHorizons.map((h) => (
                        <div
                          key={h.horizonLabel}
                          className="flex items-center justify-between px-2 py-1 rounded bg-slate-950/75 border border-slate-800"
                        >
                          <span className="text-slate-200">{h.horizonLabel}</span>
                          <span className="text-slate-400">{h.stepsExecuted} Schr.</span>
                          <span className="text-emerald-300">
                            ΔM {h.massErrorPct.toFixed(5)}%
                          </span>
                          <span className="text-cyan-200">{h.wallClockMs.toFixed(1)}ms</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </section>
              )}

              {/* Empirical Hardware Limits, Lossless Compression & Persistent 4096-Chunk World */}
              {scalingReport && (
                <section className="liquid-glass-section space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1.5 text-xs font-bold text-indigo-300">
                      <Layers size={14} />
                      <span>Empirische Grenzen &amp; Kompression</span>
                    </div>
                    <span className="text-[9px] px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-200 font-semibold">
                      Gemessen {scalingReport.measuredAt}
                    </span>
                  </div>

                  {/* 60 Hz / 30 Hz Measured Limits */}
                  <div
                    className="grid grid-cols-3 gap-1 text-[10px] tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="p-1.5 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-400 block text-[9px]">CPU SWE 60Hz</span>
                      <span className="text-emerald-300 font-bold">
                        {scalingReport.maxSweCells60Hz.toLocaleString('de-DE')}
                      </span>
                    </div>
                    <div className="p-1.5 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-400 block text-[9px]">GPU SWE 60Hz</span>
                      <span className="text-sky-300 font-bold">
                        {scalingReport.maxGpuCells60Hz > 0
                          ? scalingReport.maxGpuCells60Hz.toLocaleString('de-DE')
                          : 'n.v.'}
                      </span>
                    </div>
                    <div className="p-1.5 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-400 block text-[9px]">3D-PBF 60Hz</span>
                      <span className="text-cyan-300 font-bold">
                        {scalingReport.maxParticles60Hz} Part.
                      </span>
                    </div>
                  </div>

                  {/* CPU SWE & PBF Scaling Points */}
                  <div
                    className="space-y-1 text-[10px] tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    {[...scalingReport.sweLimits, ...scalingReport.particleLimits].map((pt) => (
                      <div
                        key={pt.label}
                        className="flex items-center justify-between px-2 py-1 rounded bg-slate-950/70 border border-slate-800/80"
                      >
                        <span className="text-slate-300">{pt.label}</span>
                        <span className="text-slate-400">{pt.measuredMemoryKb} KB</span>
                        <span className="text-cyan-200">{pt.measuredStepMs.toFixed(2)} ms</span>
                        <span
                          className={`px-1 rounded font-bold ${
                            pt.fits60Hz
                              ? 'bg-emerald-500/20 text-emerald-300'
                              : pt.fits30Hz
                                ? 'bg-amber-500/20 text-amber-300'
                                : 'bg-rose-500/20 text-rose-300'
                          }`}
                        >
                          {pt.fits60Hz ? '60Hz' : pt.fits30Hz ? '30Hz' : '<30Hz'}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Real WebGL2 GPGPU Ping-Pong SWE & VRAM */}
                  <div className="space-y-1 pt-1 border-t border-slate-800">
                    <div className="text-[10px] font-semibold text-sky-300">
                      {scalingReport.gpuFormatNote}:
                    </div>
                    {scalingReport.gpuLimits.length > 0 ? (
                      <div
                        className="space-y-1 text-[10px] tabular-nums"
                        style={{ fontFamily: "'JetBrains Mono', monospace" }}
                      >
                        {scalingReport.gpuLimits.map((g) => (
                          <div
                            key={g.label}
                            className="flex items-center justify-between px-2 py-1 rounded bg-slate-950/70 border border-sky-500/20"
                          >
                            <span className="text-sky-200">{g.label}</span>
                            <span className="text-slate-400">{g.measuredVramKb} KB VRAM</span>
                            <span className="text-cyan-200">{g.measuredStepMs.toFixed(2)} ms</span>
                            <span
                              className={`px-1 rounded font-bold ${
                                g.fits60Hz
                                  ? 'bg-emerald-500/20 text-emerald-300'
                                  : 'bg-amber-500/20 text-amber-300'
                              }`}
                            >
                              {g.fits60Hz ? '60Hz' : '30Hz'}
                            </span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="text-[10px] text-slate-400">
                        Kein Float-FBO auf diesem Gerät verfügbar.
                      </div>
                    )}
                  </div>

                  {/* Sparse & Hierarchical Data Structures (incl. Novel FESCH 2.5D) */}
                  {scalingReport.dataStructures.length > 0 && (
                    <div className="space-y-1 pt-1 border-t border-slate-800">
                      <div className="text-[10px] font-semibold text-slate-300">
                        Sparse-Datenstrukturen (16.384 Voxel + Höhlen):
                      </div>
                      <div
                        className="space-y-1 text-[10px] tabular-nums"
                        style={{ fontFamily: "'JetBrains Mono', monospace" }}
                      >
                        {scalingReport.dataStructures.map((d) => (
                          <div
                            key={d.name}
                            className="flex items-center justify-between px-2 py-1 rounded bg-slate-950/70 border border-slate-800/80"
                          >
                            <span className="text-slate-200 truncate max-w-[140px]">
                              {d.name}
                            </span>
                            <span className="text-slate-400">
                              {(d.memoryBytes / 1024).toFixed(1)} KB
                            </span>
                            <span className="text-emerald-300 font-semibold">
                              {d.savingsVsDense.toFixed(1)}×
                            </span>
                            <span className="text-cyan-200">
                              {d.iterateWetMs.toFixed(3)}ms
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Lossless Compression Comparison */}
                  <div className="space-y-1 pt-1 border-t border-slate-800">
                    <div className="text-[10px] font-semibold text-slate-300">
                      Verlustfreie Voxel-Kompression (Bit-exakt geprüft):
                    </div>
                    <div
                      className="space-y-1 text-[10px] tabular-nums"
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {scalingReport.compressionResults.map((c) => (
                        <div
                          key={c.method}
                          className="flex items-center justify-between px-2 py-1 rounded bg-slate-950/70 border border-slate-800/80"
                        >
                          <span className="text-slate-200">{c.method}</span>
                          <span className="text-slate-400">{c.bytes} B</span>
                          <span className="text-emerald-300 font-semibold">
                            {c.ratio.toFixed(2)}×
                          </span>
                          <span
                            className={
                              c.verifiedLossless ? 'text-emerald-400' : 'text-rose-400'
                            }
                          >
                            {c.verifiedLossless ? 'Exakt' : 'Err'}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Persistent 4,096-Chunk Off-Screen HydroGraph World */}
                  <div
                    className="p-2 rounded-lg bg-slate-950 border border-slate-800 text-[10px] space-y-0.5 tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="text-indigo-300 font-semibold">
                      Off-Screen HydroGraph ({scalingReport.persistentWorld.totalChunks.toLocaleString('de-DE')} Chunks ·{' '}
                      {scalingReport.persistentWorld.worldAreaKm2.toFixed(1)} km²)
                    </div>
                    <div className="text-slate-300">
                      Schritt: {scalingReport.persistentWorld.stepMs.toFixed(3)} ms · RAM:{' '}
                      {(scalingReport.persistentWorld.memoryBytes / 1024).toFixed(1)} KB
                    </div>
                    <div className="text-slate-400">
                      Aktiv: {scalingReport.persistentWorld.activeWetChunks} | Ruhend:{' '}
                      {scalingReport.persistentWorld.dormantChunks} | ΔM:{' '}
                      {scalingReport.persistentWorld.massErrorPct.toFixed(5)}%
                    </div>
                  </div>
                </section>
              )}

              {/* Measured Benchmark Results */}
              <section className="space-y-2">
                <h3
                  className="text-xs font-bold uppercase tracking-wider text-slate-400"
                  style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}
                >
                  Gemessene Läufe ({benchmarks.length})
                </h3>

                {benchmarks.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
                    Starte einen Einzel- oder 6-Solver-Vergleichslauf für echte
                    Messdaten.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {benchmarks.map((b) => (
                      <div
                        key={b.id}
                        className="liquid-glass-inset rounded-xl p-2.5 space-y-1.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-white truncate">
                              {b.solverMode.toUpperCase()} · {b.scenarioName} ·{' '}
                              {b.framesSimulated} Schritte
                            </div>
                            <div className="text-[10px] text-slate-400">
                              Seed {b.seed} · {b.gridSize}×{b.gridSize} · {b.particleCount} Part.
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                b.hasNonFinite
                                  ? 'bg-rose-500/20 text-rose-300'
                                  : b.isStable
                                    ? 'bg-emerald-500/15 text-emerald-300'
                                    : 'bg-amber-500/15 text-amber-300'
                              }`}
                            >
                              {b.hasNonFinite ? 'NaN!' : b.isStable ? 'Stabil' : 'CFL!'}
                            </span>
                            <button
                              type="button"
                              onClick={() => handleDeleteBenchmark(b.id)}
                              title="Löschen"
                              className="p-1 text-slate-500 hover:text-rose-400 cursor-pointer"
                            >
                              <Trash2 size={13} />
                            </button>
                          </div>
                        </div>

                        <div
                          className="grid grid-cols-4 gap-1 pt-1 border-t border-slate-800/80 text-[10px] tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          <div>
                            <span className="text-slate-500 block">Ø / P95 ms</span>
                            <span className="text-cyan-300 font-semibold">
                              {b.measuredAvgStepMs.toFixed(2)}/{b.measuredP95StepMs.toFixed(2)}
                            </span>
                          </div>
                          <div>
                            <span className="text-slate-500 block">Max ms</span>
                            <span
                              className={
                                b.measuredMaxStepMs > 10 ? 'text-amber-300 font-semibold' : 'text-slate-200'
                              }
                            >
                              {b.measuredMaxStepMs.toFixed(2)}
                            </span>
                          </div>
                          <div>
                            <span className="text-slate-500 block">CFL max</span>
                            <span className="text-emerald-300">
                              {(b.maxCfl ?? b.finalCfl).toFixed(3)}
                            </span>
                          </div>
                          <div>
                            <span className="text-slate-500 block">RAM</span>
                            <span className="text-slate-200">
                              {(b.measuredMemoryBytes / 1024).toFixed(0)}KB
                            </span>
                          </div>
                        </div>
                        <div
                          className="flex flex-wrap items-center justify-between gap-x-2 text-[9.5px] text-slate-400 tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          <span>
                            t_int={(b.integratedSimSeconds ?? b.framesSimulated * b.dtFixed).toFixed(2)}s
                            {(b.timeDebtSeconds ?? 0) > 1e-4
                              ? ` (Schuld ${(b.timeDebtSeconds ?? 0).toFixed(3)}s)`
                              : ''}
                          </span>
                          <span>ΔM={b.massErrorPct.toFixed(3)}%</span>
                          {(b.exceeded10msCount ?? 0) > 0 && (
                            <span className="text-amber-300">
                              &gt;10ms: {b.exceeded10msCount}×
                            </span>
                          )}
                          {b.firstNonFiniteNote && (
                            <span className="text-rose-300">{b.firstNonFiniteNote}</span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* Structured Exports */}
              <section className="liquid-glass-section space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-bold text-slate-200">
                  <Download size={14} className="text-cyan-400" />
                  <span>Forschungs- &amp; Engine-Exporte</span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={handleExportJson}
                    className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 cursor-pointer"
                  >
                    <FileJson size={13} className="text-cyan-400" />
                    JSON-Daten
                  </button>
                  <button
                    type="button"
                    onClick={handleExportCsv}
                    className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 cursor-pointer"
                  >
                    <Table size={13} className="text-emerald-400" />
                    CSV-Reihe
                  </button>
                  <button
                    type="button"
                    onClick={handleExportMd}
                    className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 cursor-pointer"
                  >
                    <FileText size={13} className="text-amber-400" />
                    Doku (.md)
                  </button>
                  <button
                    type="button"
                    onClick={handleExportAlgorithm}
                    className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 cursor-pointer"
                  >
                    <Code2 size={13} className="text-sky-400" />
                    Game-Engine
                  </button>
                </div>

                <button
                  type="button"
                  onClick={handleSaveSnapshot}
                  disabled={saveStatus === 'saving'}
                  className="w-full py-2 px-3 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-cyan-200 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  {saveStatus === 'saved' ? (
                    <>
                      <Check size={14} className="text-emerald-400" />
                      Snapshot-Download gestartet
                    </>
                  ) : saveStatus === 'saving' ? (
                    'Speichere Snapshot…'
                  ) : (
                    <>
                      <Save size={14} />
                      Snapshot lokal herunterladen
                    </>
                  )}
                </button>
              </section>
            </>
          )}

          {/* TAB 5: WISSENSCHAFTLICHE DOKUMENTATION */}
          {activeTab === 'docs' && (
            <DocumentationPanel
              activeSolver={config.solverMode}
              hardware={hardware}
              benchmarks={benchmarks}
              validationResults={validationResults}
              scalingReport={scalingReport}
              feschReport={feschReport}
              onExportCode={handleExportAlgorithm}
            />
          )}
        </div>
      </aside>
    </div>
  );
}

export default App;
