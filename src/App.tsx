import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Anchor,
  BarChart3,
  BookOpen,
  Box,
  Camera,
  Check,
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
  Minus,
  Mountain,
  Move,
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
  Table,
  Target,
  Thermometer,
  Trash2,
  Video,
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
  exportSolverAlgorithmCode,
  saveCanvasToGallery,
} from './services/exportService';
import {
  estimateDepthHeightmap,
  type AiScenarioSpec,
} from './services/localAiService';
import { buildPbrSetFromImageUrl } from './services/proceduralTextures';
import { WaterEngine, isParticleSolver } from './services/waterEngine';
import {
  runScientificValidationSuite,
  VALIDATION_SUITE_TEST_COUNT,
} from './services/validationSuite';
import { runEmpiricalScalingProfiler } from './services/voxelScaleLab';
import { runFullFeschResearchSuite } from './services/feschResearchLab';
import { DEFAULT_WATER_SYSTEM_PARAMS } from './services/waterSystemsModel';
import type { AiPhotoTexturePack } from './components/WaterViewport3D';
import { ViewportRouter } from './components/ViewportRouter';
import { LocalAiPanel, type HandCursorState } from './components/LocalAiPanel';
import { TelemetryCharts } from './components/TelemetryCharts';
import { DocumentationPanel } from './components/DocumentationPanel';
import { WaterSystemsPanel } from './components/WaterSystemsPanel';
import { IntroModal } from './components/IntroModal';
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
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-300">{label}</span>
        <span
          className="text-cyan-300 tabular-nums font-medium"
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
        className="w-full h-2 rounded-lg appearance-none cursor-pointer bg-slate-800 accent-cyan-400"
      />
    </div>
  );
}

const COMPARATIVE_SOLVERS: SolverMode[] = ['swe', 'sph', 'pbf', 'flip', 'apic', 'mpm'];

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

  const [aiTextures, setAiTextures] = useState<AiPhotoTexturePack>({
    terrain: null,
    concrete: null,
    asphalt: null,
  });

  // In the standalone edition ML resources are loaded only by an explicit feature action.

  // Hydrate persisted AI photo textures (terrain, concrete, asphalt) into 3-map PBR sets
  // and strictly dispose replaced GPU textures to keep VRAM leak-free.
  const terrainTexId = localAi.aiTerrainTex?.mediaId ?? null;
  const concreteTexId = localAi.aiConcreteTex?.mediaId ?? null;
  const asphaltTexId = localAi.aiAsphaltTex?.mediaId ?? null;

  useEffect(() => {
    let cancelled = false;
    let built: AiPhotoTexturePack['terrain'] = null;
    if (!terrainTexId) {
      setAiTextures((prev) => {
        prev.terrain?.dispose();
        return prev.terrain ? { ...prev, terrain: null } : prev;
      });
      return;
    }
    (async () => {
      try {
        const res = await Flow.media.getBase64({ mediaId: terrainTexId });
        const url = `data:${res.mimeType};base64,${res.base64}`;
        const set = await buildPbrSetFromImageUrl(url, {
          normalStrength: 4.2,
          minRough: 0.45,
          maxRough: 0.94,
        });
        if (cancelled) {
          set.dispose();
          return;
        }
        built = set;
        setAiTextures((prev) => {
          prev.terrain?.dispose();
          return { ...prev, terrain: set };
        });
      } catch {
        // Keep procedural fallback if media hydration fails
      }
    })();
    return () => {
      cancelled = true;
      if (built) built.dispose();
    };
  }, [terrainTexId]);

  useEffect(() => {
    let cancelled = false;
    let built: AiPhotoTexturePack['concrete'] = null;
    if (!concreteTexId) {
      setAiTextures((prev) => {
        prev.concrete?.dispose();
        return prev.concrete ? { ...prev, concrete: null } : prev;
      });
      return;
    }
    (async () => {
      try {
        const res = await Flow.media.getBase64({ mediaId: concreteTexId });
        const url = `data:${res.mimeType};base64,${res.base64}`;
        const set = await buildPbrSetFromImageUrl(url, {
          normalStrength: 3.4,
          minRough: 0.52,
          maxRough: 0.95,
        });
        if (cancelled) {
          set.dispose();
          return;
        }
        built = set;
        setAiTextures((prev) => {
          prev.concrete?.dispose();
          return { ...prev, concrete: set };
        });
      } catch {
        // Keep procedural fallback if media hydration fails
      }
    })();
    return () => {
      cancelled = true;
      if (built) built.dispose();
    };
  }, [concreteTexId]);

  useEffect(() => {
    let cancelled = false;
    let built: AiPhotoTexturePack['asphalt'] = null;
    if (!asphaltTexId) {
      setAiTextures((prev) => {
        prev.asphalt?.dispose();
        return prev.asphalt ? { ...prev, asphalt: null } : prev;
      });
      return;
    }
    (async () => {
      try {
        const res = await Flow.media.getBase64({ mediaId: asphaltTexId });
        const url = `data:${res.mimeType};base64,${res.base64}`;
        const set = await buildPbrSetFromImageUrl(url, {
          normalStrength: 3.0,
          minRough: 0.42,
          maxRough: 0.92,
        });
        if (cancelled) {
          set.dispose();
          return;
        }
        built = set;
        setAiTextures((prev) => {
          prev.asphalt?.dispose();
          return { ...prev, asphalt: set };
        });
      } catch {
        // Keep procedural fallback if media hydration fails
      }
    })();
    return () => {
      cancelled = true;
      if (built) built.dispose();
    };
  }, [asphaltTexId]);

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
    if (hydrated && !hasSeenIntro) {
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
    setExportMessage(`Szenario „${scenario.name}“ gespeichert`);
    setTimeout(() => setExportMessage(null), 2600);
  }, [config, customScenarioName, customScenarios.length, setAppState]);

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
      setExportMessage(
        heightmapMedia
          ? `KI-Preset „${spec.name}“ (inkl. 3D-Terrain) gespeichert`
          : `KI-Preset „${spec.name}“ gespeichert`,
      );
      setTimeout(() => setExportMessage(null), 2800);
    },
    [config, localAi, setAppState],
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
          setExportMessage(`Lade 3D-Terrain für „${scenario.name}“…`);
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
          setExportMessage(`3D-Terrain „${scenario.name}“ geladen`);
          setTimeout(() => setExportMessage(null), 2600);
        } catch {
          setExportMessage(`Preset „${scenario.name}“ geladen (3D-Höhenkarte nicht mehr verfügbar)`);
          setTimeout(() => setExportMessage(null), 2800);
        }
      } else if (scenario.damBreak || scenario.tsunamiPulse) {
        engineRef.current.triggerFloodWave(scenario.config.solverMode);
      }
    },
    [setAppState],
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

  const handleEngineMutated = useCallback((msg: string) => {
    setObstacleRevision((r) => r + 1);
    setExportMessage(msg);
    setTimeout(() => setExportMessage(null), 2800);
  }, []);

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
    [],
  );

  const handleObstaclesChanged = useCallback(() => {
    setObstacleRevision((r) => r + 1);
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

  const showToast = (msg: string) => {
    setExportMessage(msg);
    setTimeout(() => setExportMessage(null), 2800);
  };

  useEffect(() => {
    return () => {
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
    [config, setAppState],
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

  const handleExportAlgorithm = async () => {
    try {
      await exportSolverAlgorithmCode(config.solverMode, config);
      showToast(`Engine-Algorithmus (${config.solverMode.toUpperCase()}) exportiert`);
    } catch {
      showToast('Algorithmus-Export fehlgeschlagen');
    }
  };

  const phaseLabel =
    config.temperatureC <= 0
      ? 'Eis'
      : config.temperatureC >= 95
        ? 'Dampf'
        : 'Flüssig';

  return (
    <div className="flex flex-col md:flex-row h-full w-full min-h-0 overflow-hidden bg-[#060b14] text-slate-100 select-none">
      <link
        rel="stylesheet"
        href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap"
      />

      <IntroModal
        open={showIntro}
        onClose={() => {
          setShowIntro(false);
          if (!hasSeenIntro) {
            setAppState((prev) => ({ ...prev, hasSeenIntro: true }));
          }
        }}
      />

      {/* MAIN 3D VIEWPORT */}
      <main className="order-1 relative w-full h-[44vh] min-h-[260px] shrink-0 md:h-full md:min-h-0 md:min-w-0 md:flex-1 overflow-hidden bg-[#060b14]">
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
            onObstaclesChanged={() => setObstacleRevision((r) => r + 1)}
            onTiltChange={(x, z) => setTiltAngles({ x, z })}
            handCursorRef={handCursorRef}
            aiTextures={aiTextures}
          />
        </div>

        {/* Top-Left Compact Controls */}
        <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-1.5">
          <div className="flex items-center gap-1 rounded-xl bg-slate-950/85 backdrop-blur-md border border-slate-800/90 p-1 shadow-lg">
            <button
              type="button"
              onClick={() => setIsPlaying((p) => !p)}
              title={isPlaying ? 'Pause' : 'Starten'}
              className={`p-2 rounded-lg transition-colors cursor-pointer ${
                isPlaying
                  ? 'bg-cyan-500/20 text-cyan-300 hover:bg-cyan-500/30'
                  : 'bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30'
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
              title="Einzelschritt (1/60s)"
              className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <SkipForward size={15} />
            </button>
            <button
              type="button"
              onClick={handleReset}
              title="Experiment zurücksetzen"
              className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <RotateCcw size={15} />
            </button>
            <div className="w-px h-5 bg-slate-800 mx-0.5" />
            <button
              type="button"
              onClick={handleTriggerFlood}
              title="Flutwelle auslösen"
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-sky-500/15 text-sky-300 hover:bg-sky-500/25 transition-colors cursor-pointer"
            >
              <CloudRain size={14} />
              <span className="hidden sm:inline">Flutwelle</span>
            </button>
            <button
              type="button"
              onClick={() => engineRef.current.adjustGlobalWaterLevel(0.24, config)}
              title="Wasser gleichmäßig hinzufügen (+0,24 m)"
              className="flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25 transition-colors cursor-pointer"
            >
              <Plus size={13} />
              <span className="hidden md:inline">Wasser</span>
            </button>
            <button
              type="button"
              onClick={() => engineRef.current.adjustGlobalWaterLevel(-0.24, config)}
              title="Wasser ablassen (−0,24 m)"
              className="flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium bg-amber-500/15 text-amber-300 hover:bg-amber-500/25 transition-colors cursor-pointer"
            >
              <Minus size={13} />
              <span className="hidden md:inline">Ablassen</span>
            </button>
            <button
              type="button"
              onClick={() => engineRef.current.adjustGlobalWaterLevel(-100, config)}
              title="Becken komplett leeren"
              className="px-2 py-1.5 rounded-lg text-[11px] font-medium text-rose-300 hover:bg-rose-500/20 transition-colors cursor-pointer"
            >
              Leeren
            </button>
            <div className="w-px h-5 bg-slate-800 mx-0.5" />
            <button
              type="button"
              onClick={handleDownloadPng}
              title="3D-Snapshot als PNG herunterladen"
              className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <Camera size={15} />
            </button>
            <button
              type="button"
              onClick={handleSaveSnapshot}
              disabled={saveStatus === 'saving'}
              title="Snapshot lokal herunterladen"
              className={`p-2 rounded-lg transition-colors cursor-pointer ${
                saveStatus === 'saved'
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : saveStatus === 'error'
                    ? 'bg-rose-500/20 text-rose-300'
                    : 'text-slate-300 hover:text-cyan-300 hover:bg-slate-800'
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
              className={`flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                isRecordingVideo
                  ? 'bg-rose-500/25 text-rose-200 ring-1 ring-rose-400/60'
                  : 'text-slate-300 hover:text-rose-300 hover:bg-slate-800'
              }`}
            >
              {isRecordingVideo ? (
                <>
                  <Square size={12} className="fill-rose-400 text-rose-400 animate-pulse" />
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
              onClick={() => setShowIntro(true)}
              title="Über TinyAqua"
              className="p-2 rounded-lg text-slate-400 hover:text-cyan-300 hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <Info size={15} />
            </button>
          </div>
        </div>

        {/* Top-Right Compact Telemetry Pill + 1-Click Phase Switcher */}
        <div className="absolute top-3 right-3 z-10 flex items-center gap-2 rounded-xl bg-slate-950/85 backdrop-blur-md border border-slate-800/90 px-2.5 py-1.5 text-xs shadow-lg">
          <span
            className="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 font-bold text-[10px] uppercase"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {config.solverMode}
          </span>
          <span
            className="text-slate-100 tabular-nums"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {telemetry ? telemetry.physicsMs.toFixed(1) : '0.0'} ms
          </span>
          <span className="text-slate-700 hidden sm:inline">|</span>
          <span
            className={`hidden sm:inline tabular-nums ${
              telemetry?.conservation.isStable ? 'text-emerald-400' : 'text-amber-400'
            }`}
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            CFL {telemetry ? telemetry.conservation.cflNumber.toFixed(2) : '0.00'}
          </span>
          <span className="text-slate-700">|</span>
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              onClick={() => updateConfig({ temperatureC: -12 })}
              title="Gefrieren (−12 °C / Eis)"
              className={`p-1 rounded-md transition-colors cursor-pointer ${
                phaseLabel === 'Eis'
                  ? 'bg-sky-400/25 text-sky-200 ring-1 ring-sky-400/50'
                  : 'text-slate-400 hover:text-sky-300 hover:bg-slate-800'
              }`}
            >
              <Snowflake size={13} />
            </button>
            <button
              type="button"
              onClick={() => updateConfig({ temperatureC: 20 })}
              title="Flüssig (20 °C)"
              className={`p-1 rounded-md transition-colors cursor-pointer ${
                phaseLabel === 'Flüssig'
                  ? 'bg-cyan-400/25 text-cyan-200 ring-1 ring-cyan-400/50'
                  : 'text-slate-400 hover:text-cyan-300 hover:bg-slate-800'
              }`}
            >
              <Droplets size={13} />
            </button>
            <button
              type="button"
              onClick={() => updateConfig({ temperatureC: 108 })}
              title="Sieden & Dampf (108 °C)"
              className={`p-1 rounded-md transition-colors cursor-pointer ${
                phaseLabel === 'Dampf'
                  ? 'bg-amber-400/25 text-amber-200 ring-1 ring-amber-400/50'
                  : 'text-slate-400 hover:text-amber-300 hover:bg-slate-800'
              }`}
            >
              <Flame size={13} />
            </button>
            <span
              className="ml-1 text-[11px] text-slate-200 font-medium tabular-nums"
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {config.temperatureC}°C
            </span>
          </div>
        </div>

        {/* Bottom-Center Interactive 3D Tool Dock */}
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 flex items-center gap-1 rounded-xl bg-slate-950/85 backdrop-blur-md border border-slate-800/90 p-1 shadow-xl max-w-[96%] overflow-x-auto">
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
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
                  active
                    ? 'bg-cyan-500 text-slate-950 shadow-sm'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/80'
                }`}
              >
                <Icon size={14} />
                <span className="hidden sm:inline">{t.label}</span>
              </button>
            );
          })}

          {toolMode === 'water' && (
            <span className="ml-1 px-2 py-1 rounded-lg text-[10px] font-medium bg-cyan-500/15 text-cyan-200 border border-cyan-500/30 whitespace-nowrap">
              Links + / Rechts − · Maus 3 Kamera
            </span>
          )}

          {(Math.abs(tiltAngles.x) > 0.01 || Math.abs(tiltAngles.z) > 0.01) && (
            <button
              type="button"
              onClick={handleResetTilt}
              title="Becken wieder waagerecht (0°) ausrichten"
              className="ml-1 px-2 py-1.5 rounded-lg text-[11px] font-semibold bg-sky-500/20 text-sky-200 border border-sky-500/40 hover:bg-sky-500/30 cursor-pointer whitespace-nowrap"
            >
              0° Ausrichten
            </button>
          )}

          {(toolMode === 'terrain' || toolMode === 'voxel') && (
            <button
              type="button"
              onClick={() => setTerrainRaise((r) => !r)}
              className="ml-1 px-2 py-1.5 rounded-lg text-[11px] font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/40 cursor-pointer"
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
              className="ml-1 px-2.5 py-1.5 rounded-lg text-[11px] font-semibold bg-rose-500/20 text-rose-200 border border-rose-500/40 hover:bg-rose-500/30 transition-colors cursor-pointer whitespace-nowrap"
            >
              Zurück zu 3D
            </button>
          )}
        </div>

        {/* Export / Benchmark Toast */}
        {exportMessage && (
          <div className="absolute bottom-14 left-1/2 -translate-x-1/2 z-20 px-3.5 py-1.5 rounded-full bg-cyan-500/95 text-slate-950 text-xs font-semibold shadow-lg">
            {exportMessage}
          </div>
        )}
      </main>

      {/* INSPECTOR SIDEBAR */}
      <aside className="order-2 flex-1 min-h-0 flex flex-col w-full md:w-[385px] lg:w-[415px] md:flex-none md:shrink-0 md:h-full bg-[#0b1322] border-t md:border-t-0 md:border-l border-slate-800/90 overflow-hidden">
        {/* 7-Tab Navigation */}
        <div className="grid grid-cols-7 border-b border-slate-800 bg-[#080f1c] shrink-0">
          {(
            [
              { id: 'lab', label: 'Labor', icon: Layers },
              { id: 'ai', label: 'KI-Lab', icon: Cpu },
              { id: 'physics', label: 'Physik', icon: Sliders },
              { id: 'system', label: 'System', icon: Globe },
              { id: 'verification', label: 'Prüfung', icon: ShieldCheck },
              { id: 'benchmark', label: 'Bench', icon: BarChart3 },
              { id: 'docs', label: 'Doku', icon: BookOpen },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`flex flex-col items-center justify-center gap-1 py-2.5 text-[10px] font-medium border-b-2 transition-colors cursor-pointer ${
                  active
                    ? 'border-cyan-400 text-cyan-300 bg-cyan-500/5'
                    : 'border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
                }`}
              >
                <Icon size={14} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* Scrollable Tab Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-4">
          {/* TAB 1: LABOR */}
          {activeTab === 'lab' && (
            <>
              <section className="space-y-2">
                <h3
                  className="text-xs font-bold uppercase tracking-wider text-slate-400"
                  style={{ fontFamily: "'Space Grotesk', sans-serif" }}
                >
                  Referenz- &amp; 3D-Experimente
                </h3>
                <div className="space-y-1.5">
                  {EXPERIMENT_PRESETS.map((preset) => {
                    const selected = config.presetId === preset.id;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => handleSelectPreset(preset.id)}
                        className={`w-full text-left p-2.5 rounded-xl border transition-all cursor-pointer ${
                          selected
                            ? 'bg-cyan-500/12 border-cyan-400/60 shadow-sm'
                            : 'bg-slate-900/60 border-slate-800/80 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 mb-0.5">
                          <span className="text-xs font-semibold text-white">
                            {preset.name}
                          </span>
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300 font-medium shrink-0">
                            {preset.shortTag}
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400 leading-snug">
                          {preset.description}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </section>

              <section className="space-y-2">
                <h3
                  className="text-xs font-bold uppercase tracking-wider text-slate-400"
                  style={{ fontFamily: "'Space Grotesk', sans-serif" }}
                >
                  Numerisches Verfahren (Solver)
                </h3>
                <div className="grid grid-cols-2 gap-1.5">
                  {SOLVER_DOCS.map((s) => {
                    const active = config.solverMode === s.id;
                    return (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => updateConfig({ solverMode: s.id })}
                        className={`p-2 rounded-xl border text-left transition-all cursor-pointer ${
                          active
                            ? 'bg-sky-500/18 border-sky-400/70 text-white'
                            : 'bg-slate-900/60 border-slate-800/80 text-slate-300 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span
                            className="text-xs font-bold uppercase"
                            style={{ fontFamily: "'JetBrains Mono', monospace" }}
                          >
                            {s.id}
                          </span>
                          <span className="text-[9px] px-1 py-0.5 rounded bg-slate-800 text-slate-300">
                            {s.classification === 'Analytisch (Visuell)'
                              ? 'Visuell'
                              : s.classification}
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-400 mt-0.5 line-clamp-2">
                          {s.name.split('–')[1]?.trim() ?? s.name}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </section>

              <section className="space-y-2">
                <h3
                  className="text-xs font-bold uppercase tracking-wider text-slate-400"
                  style={{ fontFamily: "'Space Grotesk', sans-serif" }}
                >
                  Rendering- &amp; Visualisierungsmodus
                </h3>
                <div className="grid grid-cols-2 gap-1.5">
                  {RENDER_OPTIONS.map((r) => {
                    const active = config.renderMode === r.id;
                    return (
                      <button
                        key={r.id}
                        type="button"
                        onClick={() => updateConfig({ renderMode: r.id })}
                        className={`px-2.5 py-2 rounded-lg text-xs font-medium border text-left transition-all cursor-pointer flex items-center justify-between gap-1 ${
                          active
                            ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                            : 'bg-slate-900/60 border-slate-800 text-slate-300 hover:border-slate-700'
                        }`}
                      >
                        <span className="truncate">{r.label}</span>
                        <span className="text-[9px] text-slate-400 shrink-0">
                          {r.origin === 'visual' ? 'Vis.' : 'Mess.'}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* WebGPU / WebGL2 / CPU Grafik-Pipeline (entkoppelt von Physik-Auflösung & dt) */}
              <section className="rounded-xl bg-slate-900/80 border border-cyan-500/25 p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[11px] font-bold uppercase tracking-wider text-cyan-300"
                    style={{ fontFamily: "'Space Grotesk', sans-serif" }}
                  >
                    Grafik-Pipeline
                  </span>
                  <span
                    className={`text-[9.5px] px-1.5 py-0.5 rounded font-bold uppercase ${
                      gpuDiag?.activeBackend === 'webgpu'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : gpuDiag?.activeBackend === 'webgl2'
                          ? 'bg-sky-500/20 text-sky-300'
                          : 'bg-amber-500/20 text-amber-300'
                    }`}
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    {gpuDiag?.activeBackend ?? 'prüfe…'}
                  </span>
                </div>

                {/* Backend Selection */}
                <div className="grid grid-cols-4 gap-1">
                  {(
                    [
                      { id: 'auto', label: 'Auto' },
                      { id: 'webgpu', label: 'WebGPU' },
                      { id: 'webgl2', label: 'WebGL2' },
                      { id: 'cpu2d', label: 'CPU 2D' },
                    ] as const
                  ).map((b) => (
                    <button
                      key={b.id}
                      type="button"
                      onClick={() => updateGraphics({ backendPreference: b.id })}
                      className={`py-1 rounded text-[10px] font-semibold border cursor-pointer ${
                        graphics.backendPreference === b.id
                          ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                          : 'bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700'
                      }`}
                    >
                      {b.label}
                    </button>
                  ))}
                </div>

                {/* WebGPU Pipeline Controls (decoupled from physics grid/dt) */}
                {gpuDiag?.activeBackend === 'webgpu' && (
                  <div className="space-y-1.5 pt-1 border-t border-slate-800/80">
                    <SliderField
                      label="Render-Skala (nur Grafik)"
                      value={graphics.renderScale}
                      min={0.5}
                      max={2.0}
                      step={0.1}
                      unit="×"
                      onChange={(v) => updateGraphics({ renderScale: v })}
                    />
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-slate-400">Tone Mapping (HDR)</span>
                      <div className="flex gap-1">
                        {(['agx', 'aces'] as const).map((tm) => (
                          <button
                            key={tm}
                            type="button"
                            onClick={() => updateGraphics({ toneMapping: tm })}
                            className={`px-2 py-0.5 rounded uppercase font-semibold border cursor-pointer ${
                              graphics.toneMapping === tm
                                ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                                : 'bg-slate-950 border-slate-800 text-slate-400'
                            }`}
                          >
                            {tm}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-1 text-[10px]">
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
                          className={`px-2 py-1 rounded border text-left transition-colors cursor-pointer ${
                            graphics[key]
                              ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
                              : 'bg-slate-950 border-slate-800 text-slate-500'
                          }`}
                        >
                          {graphics[key] ? '✓ ' : '○ '}
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Honest Live Hardware & Timing Diagnostics */}
                {gpuDiag && (
                  <div
                    className="p-2 rounded-lg bg-slate-950/90 border border-slate-800/90 text-[9.5px] space-y-0.5 text-slate-300 tabular-nums"
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    <div className="truncate text-slate-200" title={gpuDiag.adapterName}>
                      Adapter: {gpuDiag.adapterName}
                    </div>
                    <div className="flex justify-between">
                      <span>Auflösung: {gpuDiag.renderWidth}×{gpuDiag.renderHeight}</span>
                      <span>Skala: {gpuDiag.renderScaleActual.toFixed(2)}×</span>
                    </div>
                    <div className="flex justify-between">
                      <span>CPU-Physik: {(telemetry?.physicsMs ?? 0).toFixed(2)} ms</span>
                      <span>CPU-Render: {gpuDiag.renderCpuMs.toFixed(2)} ms</span>
                    </div>
                    <div className="flex justify-between">
                      <span>
                        GPU-Zeit: {gpuDiag.renderGpuMs !== null ? `${gpuDiag.renderGpuMs.toFixed(2)} ms` : 'n/a'}
                      </span>
                      <span>
                        Frame: {gpuDiag.frameMs > 0 ? `${gpuDiag.frameMs.toFixed(1)} ms` : 'n/a'}
                      </span>
                    </div>
                    {gpuDiag.gpuMemoryEstimateKb > 0 && (
                      <div className="flex justify-between text-slate-400">
                        <span>Draws: {gpuDiag.drawCalls}</span>
                        <span>RT-VRAM: ~{(gpuDiag.gpuMemoryEstimateKb / 1024).toFixed(1)} MB</span>
                      </div>
                    )}
                    {gpuDiag.fallbackReason && (
                      <div className="text-amber-300 pt-0.5 leading-tight">
                        Hinweis: {gpuDiag.fallbackReason}
                      </div>
                    )}
                    <div className="text-slate-500 pt-0.5 leading-tight">
                      Bewusst nicht integriert: DDGI, VCT, Path Tracing, ReSTIR (Echtzeit-/Rausch-Tradeoff bei 4K/60–120 FPS).
                    </div>
                  </div>
                )}
              </section>

              <section className="space-y-2">
                <h3
                  className="text-xs font-bold uppercase tracking-wider text-slate-400"
                  style={{ fontFamily: "'Space Grotesk', sans-serif" }}
                >
                  Auflösung, Voxel-Welt &amp; Umgebung
                </h3>
                <div className="grid grid-cols-5 gap-1">
                  {GRID_RESOLUTIONS.map((g) => {
                    const active = config.gridSize === g.size;
                    return (
                      <button
                        key={g.size}
                        type="button"
                        onClick={() => updateConfig({ gridSize: g.size })}
                        className={`py-1.5 px-1 rounded-lg border text-center transition-all cursor-pointer ${
                          active
                            ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                            : 'bg-slate-900/60 border-slate-800 text-slate-300 hover:border-slate-700'
                        }`}
                      >
                        <div
                          className="text-xs font-semibold"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {g.label}
                        </div>
                        <div className="text-[9px] text-slate-400">{g.tier}</div>
                      </button>
                    );
                  })}
                </div>

                {isParticleSolver(config.solverMode) && (
                  <div className="flex items-center justify-between gap-2 pt-1">
                    <span className="text-xs text-slate-300">
                      Fluid-Partikel ({config.solverMode.toUpperCase()}):
                    </span>
                    <div className="flex gap-1">
                      {PARTICLE_COUNTS.map((cnt) => (
                        <button
                          key={cnt}
                          type="button"
                          onClick={() => updateConfig({ particleCount: cnt })}
                          className={`px-2 py-1 rounded text-xs border cursor-pointer ${
                            config.particleCount === cnt
                              ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                              : 'bg-slate-900 border-slate-800 text-slate-400'
                          }`}
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {cnt}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-1.5 pt-1">
                  {OBSTACLE_OPTIONS.map((o) => {
                    const active = config.obstacleLayout === o.id;
                    return (
                      <button
                        key={o.id}
                        type="button"
                        onClick={() => updateConfig({ obstacleLayout: o.id })}
                        className={`px-2.5 py-1.5 rounded-lg text-xs border transition-colors cursor-pointer ${
                          active
                            ? 'bg-slate-800 border-cyan-400/60 text-white'
                            : 'bg-slate-900/50 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {o.label}
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-wrap gap-x-3 gap-y-1.5 pt-1">
                  <label className="flex items-center gap-1.5 text-xs text-emerald-300 cursor-pointer font-medium">
                    <input
                      type="checkbox"
                      checked={config.adaptiveCfl}
                      onChange={(e) =>
                        updateConfig({ adaptiveCfl: e.target.checked })
                      }
                      className="accent-emerald-400 rounded"
                    />
                    Adaptives CFL-Substepping
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-cyan-200 cursor-pointer font-medium">
                    <input
                      type="checkbox"
                      checked={config.voxelMode}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        updateConfig({ voxelMode: checked });
                        if (!checked && toolMode === 'voxel') {
                          setToolMode('orbit');
                        }
                      }}
                      className="accent-cyan-400 rounded"
                    />
                    Dynamische Voxel-Welt
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.showGroundwater}
                      onChange={(e) =>
                        updateConfig({ showGroundwater: e.target.checked })
                      }
                      className="accent-cyan-400 rounded"
                    />
                    Grundwasser
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.buoyancyEnabled}
                      onChange={(e) =>
                        updateConfig({ buoyancyEnabled: e.target.checked })
                      }
                      className="accent-cyan-400 rounded"
                    />
                    FSI-Körper
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.showForceVectors}
                      onChange={(e) =>
                        updateConfig({ showForceVectors: e.target.checked })
                      }
                      className="accent-cyan-400 rounded"
                    />
                    Kraftvektoren
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(config.showVelocityField)}
                      onChange={(e) =>
                        updateConfig({ showVelocityField: e.target.checked })
                      }
                      className="accent-cyan-400 rounded"
                    />
                    Strömungsfeld
                  </label>
                  <label
                    className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer"
                    title="Automatischer Damm- und Wandbruch bei kritischem Wasserdruck"
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(config.destructionEnabled)}
                      onChange={(e) =>
                        updateConfig({ destructionEnabled: e.target.checked })
                      }
                      className="accent-rose-400 rounded"
                    />
                    Hydraulische Zerstörung
                  </label>
                </div>
              </section>

              {/* Eigene Szenarien speichern & laden */}
              <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-2">
                <h3
                  className="text-xs font-bold uppercase tracking-wider text-slate-400"
                  style={{ fontFamily: "'Space Grotesk', sans-serif" }}
                >
                  Eigene Szenarien ({customScenarios.length})
                </h3>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    value={customScenarioName}
                    onChange={(e) => setCustomScenarioName(e.target.value)}
                    placeholder="Name für aktuelles Setup…"
                    className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg text-xs bg-slate-950 border border-slate-700 text-white placeholder:text-slate-500 focus:outline-none focus:border-cyan-400"
                  />
                  <button
                    type="button"
                    onClick={handleSaveCustomScenario}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500/20 text-cyan-200 border border-cyan-500/40 hover:bg-cyan-500/30 transition-colors cursor-pointer shrink-0"
                  >
                    + Speichern
                  </button>
                </div>
                {customScenarios.length > 0 && (
                  <div className="space-y-1 max-h-36 overflow-y-auto">
                    {customScenarios.map((sc) => (
                      <div
                        key={sc.id}
                        className="flex items-center justify-between gap-2 p-2 rounded-lg bg-slate-950/70 border border-slate-800/90"
                      >
                        <button
                          type="button"
                          onClick={() => void handleLoadCustomScenario(sc)}
                          className="min-w-0 flex-1 text-left cursor-pointer group"
                        >
                          <div className="flex items-center gap-1.5">
                            <span className="text-xs font-medium text-white group-hover:text-cyan-300 truncate">
                              {sc.name}
                            </span>
                            {sc.heightmapMedia && (
                              <span className="px-1 py-0.5 rounded text-[8px] font-semibold bg-cyan-500/20 text-cyan-200 border border-cyan-500/35 shrink-0">
                                3D-Terrain
                              </span>
                            )}
                          </div>
                          <div className="text-[10px] text-slate-400 truncate">
                            {sc.description}
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteCustomScenario(sc.id)}
                          title="Szenario löschen"
                          className="p-1 rounded text-slate-500 hover:text-rose-300 hover:bg-slate-800 cursor-pointer shrink-0"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* Messsonde: Live-Messkurven & CSV-Export */}
              <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-cyan-300">
                    <Target size={13} />
                    <span>Messsonde &amp; Live-Kurven</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleExportProbeCsv()}
                    disabled={probeHistory.length === 0}
                    title="Sonden-Zeitreihe (Tiefe, Geschwindigkeit, Druck, Froude) als CSV exportieren"
                    className="flex items-center gap-1 px-2 py-1 rounded-md text-[10px] font-semibold bg-cyan-500/15 text-cyan-200 border border-cyan-500/35 hover:bg-cyan-500/25 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer transition-colors"
                  >
                    <Download size={11} />
                    <span>Sonden-CSV ({probeHistory.length})</span>
                  </button>
                </div>

                {probeData ? (
                  <>
                    <div className="grid grid-cols-3 gap-1.5 text-center">
                      <div className="rounded-lg bg-slate-950/75 border border-slate-800 px-2 py-1.5">
                        <div className="text-[9px] text-slate-400">Tiefe h</div>
                        <div
                          className="text-xs font-semibold text-cyan-300 tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {probeData.waterDepth.toFixed(2)} m
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/75 border border-slate-800 px-2 py-1.5">
                        <div className="text-[9px] text-slate-400">Tempo |v|</div>
                        <div
                          className="text-xs font-semibold text-amber-300 tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {probeData.velocityMs.toFixed(2)} m/s
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/75 border border-slate-800 px-2 py-1.5">
                        <div className="text-[9px] text-slate-400">Druck p</div>
                        <div
                          className="text-xs font-semibold text-rose-300 tabular-nums"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {probeData.pressureKpa.toFixed(2)} kPa
                        </div>
                      </div>
                    </div>

                    {probeHistory.length > 2 && (() => {
                      const w = 320;
                      const h = 58;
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
                        <div className="rounded-lg bg-slate-950/80 border border-slate-800/90 p-2">
                          <svg
                            viewBox={`0 0 ${w} ${h}`}
                            className="w-full h-14 overflow-visible"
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
                              strokeWidth="1.5"
                              strokeDasharray="3 2"
                            />
                            <path
                              d={toPath(probeHistory.map((p) => p.pressureKpa), maxPress)}
                              fill="none"
                              stroke="#fb7185"
                              strokeWidth="1.4"
                            />
                          </svg>
                          <div className="flex items-center justify-between text-[9px] text-slate-400 mt-1">
                            <span className="text-cyan-300">─ Tiefe</span>
                            <span className="text-amber-300">┄ Tempo</span>
                            <span className="text-rose-300">─ Druck</span>
                            <span style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                              Fr {probeData.froudeNumber.toFixed(2)}
                            </span>
                          </div>
                        </div>
                      );
                    })()}
                  </>
                ) : (
                  <p className="text-[11px] text-slate-400">
                    Klicke mit dem Werkzeug „Sonde“ ins 3D-Becken, um lokale Messkurven aufzuzeichnen.
                  </p>
                )}
              </section>
            </>
          )}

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
              <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-3">
                <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
                  <Wind size={14} />
                  <span>Strömungsmechanik, Oberflächenspannung &amp; Kapillarität</span>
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

              <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-3">
                <div className="flex items-center gap-1.5 text-xs font-bold text-amber-300">
                  <Mountain size={14} />
                  <span>Erosion, Versickerung &amp; Grundwasser (Darcy)</span>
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

              <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-3">
                <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-300">
                  <Anchor size={14} />
                  <span>Festkörper-Flüssigkeits-Interaktion (Auftrieb)</span>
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

              <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-3">
                <div className="flex items-center gap-1.5 text-xs font-bold text-sky-300">
                  <Thermometer size={14} />
                  <span>Thermodynamik &amp; Mehrphasen (Eis / Flüssig / Dampf)</span>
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
                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    type="button"
                    onClick={() => updateConfig({ temperatureC: -12 })}
                    className="py-1.5 px-2 rounded-lg bg-sky-500/15 border border-sky-400/30 text-[11px] text-sky-200 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <Snowflake size={12} /> −12 °C
                  </button>
                  <button
                    type="button"
                    onClick={() => updateConfig({ temperatureC: 20 })}
                    className="py-1.5 px-2 rounded-lg bg-cyan-500/15 border border-cyan-400/30 text-[11px] text-cyan-200 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <Droplets size={12} /> 20 °C
                  </button>
                  <button
                    type="button"
                    onClick={() => updateConfig({ temperatureC: 108 })}
                    className="py-1.5 px-2 rounded-lg bg-amber-500/15 border border-amber-400/30 text-[11px] text-amber-200 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <Flame size={12} /> 108 °C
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
              <section className="rounded-xl bg-slate-900/90 border border-cyan-500/35 p-3 space-y-2.5">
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

              {/* Conservation & Stability */}
              <section className="rounded-xl bg-slate-900/85 border border-emerald-500/30 p-3 space-y-2">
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
              <section className="rounded-xl bg-slate-900/80 border border-sky-500/30 p-3 space-y-2">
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
              <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-3 space-y-2">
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
              <section className="rounded-xl bg-slate-900/80 border border-cyan-500/30 p-3 space-y-1.5">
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
              <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-3 space-y-3">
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
                <section className="rounded-xl bg-slate-900/90 border border-amber-500/35 p-3 space-y-2.5">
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
                <section className="rounded-xl bg-slate-900/90 border border-indigo-500/35 p-3 space-y-2.5">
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
                  style={{ fontFamily: "'Space Grotesk', sans-serif" }}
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
                        className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5 space-y-1.5"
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
              <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-3 space-y-2">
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
                    Engine (.txt)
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
