import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Flow } from '../platform/browser';
import { DrawingUtils, HandLandmarker } from '@mediapipe/tasks-vision';
import {
  Camera,
  CameraOff,
  Cpu,
  Hand,
  ImagePlus,
  Layers,
  Mountain,
  RefreshCw,
  Save,
  Scan,
  Sparkles,
  Trash2,
  Wand2,
} from 'lucide-react';
import { IMAGE_MODEL_OPTIONS } from '../constants';
import {
  classifyHandGesture,
  createLocalHandLandmarker,
  estimateDepthHeightmap,
  extractFloorplanObstacles,
  generateAiScenarioSpec,
  type AiScenarioSpec,
  type HandGestureType,
} from '../services/localAiService';
import { WORLD_SIZE, type WaterEngine } from '../services/waterEngine';
import type {
  LocalAiPersistedState,
  PersistedMediaRef,
  SimulationConfig,
} from '../types';

export type HandCursorState = {
  active: boolean;
  x: number;
  z: number;
  gesture: HandGestureType;
};

type LocalAiPanelProps = {
  engineRef: React.MutableRefObject<WaterEngine>;
  config: SimulationConfig;
  aiState: LocalAiPersistedState;
  onUpdateAiState: (patch: Partial<LocalAiPersistedState>) => void;
  onApplyAiScenario: (spec: AiScenarioSpec) => void;
  onSaveAiScenario: (spec: AiScenarioSpec, heightmapMedia: PersistedMediaRef | null) => void;
  onEngineMutated: (toastMsg: string) => void;
  handCursorRef: React.MutableRefObject<HandCursorState>;
};

const SCENARIO_EXAMPLES = [
  'Alpenstausee mit Staumauer, Starkregen & Dammbruch',
  'Hafenbecken mit Wellenbrechern & starkem Tsunami',
  'Gefrorener Gebirgsfluss bei -10 °C mit Brücke',
];

export function LocalAiPanel({
  engineRef,
  config,
  aiState,
  onUpdateAiState,
  onApplyAiScenario,
  onSaveAiScenario,
  onEngineMutated,
  handCursorRef,
}: LocalAiPanelProps) {
  const depthDropRef = useRef<HTMLDivElement>(null);
  const cvDropRef = useRef<HTMLDivElement>(null);
  const [depthHover, setDepthHover] = useState(false);
  const [cvHover, setCvHover] = useState(false);
  const [resolvedUrls, setResolvedUrls] = useState<Record<string, string>>({});

  const [scenarioRunning, setScenarioRunning] = useState(false);
  const [scenarioAerialRunning, setScenarioAerialRunning] = useState(false);
  const [scenarioStatus, setScenarioStatus] = useState<string | null>(null);
  const [scenarioError, setScenarioError] = useState<string | null>(null);
  const [lastGenerated, setLastGenerated] = useState<{
    spec: AiScenarioSpec;
    heightmapMedia: PersistedMediaRef | null;
  } | null>(null);
  const [texGenSlot, setTexGenSlot] = useState<'terrain' | 'concrete' | 'asphalt' | null>(null);
  const [texGenError, setTexGenError] = useState<string | null>(null);

  const [depthRunning, setDepthRunning] = useState(false);
  const [depthProgress, setDepthProgress] = useState(0);
  const [depthPreview, setDepthPreview] = useState<string | null>(null);
  const [depthStats, setDepthStats] = useState<string | null>(null);
  const [depthError, setDepthError] = useState<string | null>(null);

  const [cvRunning, setCvRunning] = useState(false);
  const [cvPreview, setCvPreview] = useState<string | null>(null);
  const [cvStats, setCvStats] = useState<string | null>(null);
  const [cvError, setCvError] = useState<string | null>(null);

  const [handActive, setHandActive] = useState(false);
  const [handLoading, setHandLoading] = useState(false);
  const [handGestureLabel, setHandGestureLabel] = useState<string>('Keine Hand erkannt');
  const [handError, setHandError] = useState<string | null>(null);
  const handCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cameraStreamRef = useRef<{ stop: () => Promise<void> } | null>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const lastHandPosRef = useRef<{ x: number; z: number; t: number } | null>(null);
  const lastVideoTsRef = useRef<number>(0);
  const configRef = useRef(config);
  const sensitivityRef = useRef(aiState.handSensitivity);
  configRef.current = config;
  sensitivityRef.current = aiState.handSensitivity;

  useEffect(() => {
    let cancelled = false;
    const refs = [aiState.depthMedia, aiState.cvMedia].filter(
      (m): m is PersistedMediaRef => m !== null,
    );
    for (const item of refs) {
      if (resolvedUrls[item.mediaId]) continue;
      Flow.media
        .getUrl({ mediaId: item.mediaId })
        .then(({ url }) => {
          if (!cancelled) {
            setResolvedUrls((prev) => ({ ...prev, [item.mediaId]: url }));
          }
        })
        .catch(() => {
          if (cancelled) return;
          if (aiState.depthMedia?.mediaId === item.mediaId) {
            onUpdateAiState({ depthMedia: null });
          }
          if (aiState.cvMedia?.mediaId === item.mediaId) {
            onUpdateAiState({ cvMedia: null });
          }
        });
    }
    return () => {
      cancelled = true;
    };
  }, [aiState.depthMedia, aiState.cvMedia, onUpdateAiState, resolvedUrls]);

  useEffect(() => {
    const unregisterDepth = Flow.media.registerDropTarget({
      element: depthDropRef,
      id: 'local-ai-depth-drop',
      filter: 'image',
      onHoverChange: setDepthHover,
      onDrop: (media) => {
        setDepthPreview(null);
        setDepthError(null);
        onUpdateAiState({
          depthMedia: {
            mediaId: media.mediaId,
            mimeType: media.mimeType,
            name: media.name,
          },
        });
      },
    });

    const unregisterCv = Flow.media.registerDropTarget({
      element: cvDropRef,
      id: 'local-ai-cv-drop',
      filter: 'image',
      onHoverChange: setCvHover,
      onDrop: (media) => {
        setCvPreview(null);
        setCvError(null);
        onUpdateAiState({
          cvMedia: {
            mediaId: media.mediaId,
            mimeType: media.mimeType,
            name: media.name,
          },
        });
      },
    });

    return () => {
      unregisterDepth();
      unregisterCv();
    };
  }, [onUpdateAiState]);

  const stopHandTracking = useCallback(async () => {
    handCursorRef.current = { active: false, x: 0, z: 0, gesture: 'stir' };
    lastHandPosRef.current = null;
    const stream = cameraStreamRef.current;
    cameraStreamRef.current = null;
    if (stream) {
      try {
        await stream.stop();
      } catch {
        // Ignore teardown errors
      }
    }
    if (handLandmarkerRef.current) {
      try {
        handLandmarkerRef.current.close();
      } catch {
        // Ignore teardown errors
      }
      handLandmarkerRef.current = null;
    }
    setHandActive(false);
    setHandLoading(false);
    setHandGestureLabel('Kamera gestoppt');
  }, [handCursorRef]);

  useEffect(() => {
    return () => {
      void stopHandTracking();
    };
  }, [stopHandTracking]);

  const handlePickMedia = async (target: 'depth' | 'cv') => {
    try {
      const picked = await Flow.media.select({ filter: 'image' });
      if (!picked) return;
      const ref: PersistedMediaRef = {
        mediaId: picked.mediaId,
        mimeType: picked.mimeType,
        name: picked.name,
      };
      if (target === 'depth') {
        setDepthPreview(null);
        setDepthError(null);
        onUpdateAiState({ depthMedia: ref });
      } else {
        setCvPreview(null);
        setCvError(null);
        onUpdateAiState({ cvMedia: ref });
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Auswahl fehlgeschlagen.';
      if (target === 'depth') setDepthError(msg);
      else setCvError(msg);
    }
  };

  const handleCameraCaptureForDepth = async () => {
    try {
      setDepthError(null);
      const photo = await Flow.camera.capture({ facingMode: 'environment' });
      const uploaded = await Flow.upload({
        base64: photo.base64,
        mimeType: 'image/png',
        name: 'Terrain-Foto',
        isHidden: true,
      });
      setDepthPreview(null);
      onUpdateAiState({
        depthMedia: {
          mediaId: uploaded.mediaId,
          mimeType: photo.mimeType || 'image/png',
          name: 'Kamera-Foto',
        },
      });
    } catch (err) {
      setDepthError(
        err instanceof Error ? err.message : 'Kamera-Aufnahme abgebrochen.',
      );
    }
  };

  const handleRunDepthTerrain = async () => {
    if (!aiState.depthMedia || depthRunning) return;
    setDepthRunning(true);
    setDepthError(null);
    setDepthProgress(5);
    try {
      const { base64, mimeType } = await Flow.media.getBase64({
        mediaId: aiState.depthMedia.mediaId,
      });
      const dataUrl = `data:${mimeType};base64,${base64}`;
      const res = await estimateDepthHeightmap(
        dataUrl,
        config.gridSize,
        {
          heightScale: aiState.depthHeightScale,
          invert: aiState.depthInvert,
          smoothPasses: 2,
        },
        (pct) => setDepthProgress(pct),
      );
      setDepthPreview(res.previewDataUrl);
      setDepthStats(
        `${res.gridSize}×${res.gridSize} Höhenkarte • ${Math.round(res.inferenceMs)} ms lokal`,
      );
      engineRef.current.applyHeightmap(res.heightmap, res.gridSize, config, 0.52);
      onEngineMutated('3D-Gelände lokal aus Tiefenkarte erzeugt');
    } catch (err) {
      setDepthError(
        err instanceof Error ? err.message : 'Tiefenschätzung fehlgeschlagen.',
      );
    } finally {
      setDepthRunning(false);
      setDepthProgress(0);
    }
  };

  const handleRunOpenCvScan = async () => {
    if (!aiState.cvMedia || cvRunning) return;
    setCvRunning(true);
    setCvError(null);
    try {
      const { base64, mimeType } = await Flow.media.getBase64({
        mediaId: aiState.cvMedia.mediaId,
      });
      const dataUrl = `data:${mimeType};base64,${base64}`;
      const res = await extractFloorplanObstacles(dataUrl, config.gridSize, {
        mode: aiState.cvMode,
        threshold: aiState.cvThreshold,
        invert: aiState.cvInvert,
      });
      setCvPreview(res.previewDataUrl);
      const boxCount = engineRef.current.applyObstacleMask(
        res.obstacleMask,
        res.gridSize,
        config,
        1.45,
      );
      setCvStats(
        `${res.contourCount} Konturen • ${boxCount} 3D-Wände (${res.wallCoveragePct.toFixed(1)}%) • ${Math.round(res.processMs)} ms`,
      );
      onEngineMutated(`Grundriss gescannt: ${boxCount} 3D-Hindernisse geladen`);
    } catch (err) {
      setCvError(
        err instanceof Error ? err.message : 'OpenCV-Analyse fehlgeschlagen.',
      );
    } finally {
      setCvRunning(false);
    }
  };

  const handleStartHandTracking = async () => {
    if (handLoading || handActive) return;
    setHandLoading(true);
    setHandError(null);
    try {
      const landmarker = await createLocalHandLandmarker();
      handLandmarkerRef.current = landmarker;

      const stream = await Flow.camera.stream({
        facingMode: 'user',
        frameRate: 24,
        resolution: 'low',
      });
      cameraStreamRef.current = stream;
      setHandActive(true);
      setHandLoading(false);
      setHandGestureLabel('Hand vor die Kamera halten…');

      stream.onFrame(({ bitmap, width, height }) => {
        try {
          const canvas = handCanvasRef.current;
          const detector = handLandmarkerRef.current;
          if (!canvas || !detector) return;
          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
          }
          const ctx = canvas.getContext('2d');
          if (!ctx) return;

          ctx.save();
          ctx.scale(-1, 1);
          ctx.drawImage(bitmap, -width, 0, width, height);
          ctx.restore();

          const now = performance.now();
          const ts = now > lastVideoTsRef.current ? now : lastVideoTsRef.current + 1;
          lastVideoTsRef.current = ts;

          const result = detector.detectForVideo(canvas, ts);
          if (result.landmarks && result.landmarks.length > 0) {
            const drawingUtils = new DrawingUtils(ctx);
            for (const lm of result.landmarks) {
              drawingUtils.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, {
                color: '#22d3ee',
                lineWidth: 2,
              });
              drawingUtils.drawLandmarks(lm, { color: '#f43f5e', radius: 3 });
            }

            const primary = classifyHandGesture(result.landmarks[0]);
            const worldX = ((1 - primary.normX) - 0.5) * WORLD_SIZE * 0.9;
            const worldZ = (primary.normY - 0.5) * WORLD_SIZE * 0.9;

            const prev = lastHandPosRef.current;
            let vx = 0;
            let vz = 0;
            if (prev) {
              const dtSec = Math.max(0.016, (now - prev.t) / 1000);
              const sens = sensitivityRef.current;
              vx = ((worldX - prev.x) / dtSec) * 0.35 * sens;
              vz = ((worldZ - prev.z) / dtSec) * 0.35 * sens;
            }
            lastHandPosRef.current = { x: worldX, z: worldZ, t: now };
            handCursorRef.current = {
              active: true,
              x: worldX,
              z: worldZ,
              gesture: primary.gesture,
            };

            engineRef.current.applyHandWake(
              worldX,
              worldZ,
              vx,
              vz,
              primary.gesture,
              configRef.current.solverMode,
              configRef.current,
            );

            setHandGestureLabel(
              primary.gesture === 'pinch'
                ? 'Pinch erkannt → Wasser +'
                : primary.gesture === 'fist'
                  ? 'Faust erkannt → Schockwelle & Bruch'
                  : 'Offene Hand → Wellen rühren',
            );
          } else {
            handCursorRef.current.active = false;
            lastHandPosRef.current = null;
            setHandGestureLabel('Keine Hand im Bild');
          }
        } finally {
          bitmap.close();
        }
      });
    } catch (err) {
      await stopHandTracking();
      setHandError(
        err instanceof Error
          ? err.message
          : 'Hand-Tracking konnte nicht gestartet werden.',
      );
    }
  };

  const handleGenerateScenario = async () => {
    const prompt = aiState.scenarioPrompt.trim();
    if (!prompt || scenarioRunning || scenarioAerialRunning) return;
    setScenarioRunning(true);
    setScenarioError(null);
    setScenarioStatus('Analysiere Beschreibung & berechne Physik-Setup…');
    try {
      const spec = await generateAiScenarioSpec(prompt);
      onApplyAiScenario(spec);
      setLastGenerated({ spec, heightmapMedia: null });
      setScenarioStatus(`Aktiviert: ${spec.name} (${spec.temperatureC} °C, ${spec.obstacleLayout})`);
    } catch (err) {
      setScenarioError(
        err instanceof Error ? err.message : 'KI-Szenario konnte nicht erstellt werden.',
      );
      setScenarioStatus(null);
    } finally {
      setScenarioRunning(false);
    }
  };

  const handleGenerateAerialTerrain = async () => {
    const prompt = aiState.scenarioPrompt.trim();
    if (!prompt || scenarioRunning || scenarioAerialRunning) return;
    setScenarioAerialRunning(true);
    setScenarioError(null);
    setScenarioStatus('1/3: Entwerfe Szenario & Luftbild-Prompt…');
    try {
      const spec = await generateAiScenarioSpec(prompt);
      onApplyAiScenario(spec);
      const chosenModel = aiState.imageModel || '🍌 Nano Banana 3';
      setScenarioStatus(`2/3: Generiere Top-Down-Luftbild (${chosenModel})…`);
      const generated = await Flow.generate.image({
        prompt: spec.aerialImagePrompt,
        aspectRatio: '1:1',
        modelDisplayName: chosenModel,
      });
      const mediaRef: PersistedMediaRef = {
        mediaId: generated.mediaId,
        mimeType: 'image/png',
        name: `KI-Luftbild: ${spec.name}`,
      };
      // Persist mediaId immediately per storage rules
      onUpdateAiState({
        depthMedia: mediaRef,
      });
      setScenarioStatus('3/3: Lokale Tiefen-KI formt 3D-Terrain…');
      const { base64, mimeType } = await Flow.media.getBase64({
        mediaId: generated.mediaId,
      });
      const dataUrl = `data:${mimeType};base64,${base64}`;
      const res = await estimateDepthHeightmap(
        dataUrl,
        configRef.current.gridSize,
        {
          heightScale: aiState.depthHeightScale,
          invert: aiState.depthInvert,
          smoothPasses: 2,
        },
        (pct) => setDepthProgress(pct),
      );
      engineRef.current.applyHeightmap(
        res.heightmap,
        res.gridSize,
        configRef.current,
        spec.initialWaterLevel,
      );
      setDepthPreview(res.previewDataUrl);
      setDepthStats(
        `${res.gridSize}×${res.gridSize} Höhenkarte • ${Math.round(res.inferenceMs)} ms lokal`,
      );
      setLastGenerated({ spec, heightmapMedia: mediaRef });
      setScenarioStatus(`3D-Luftbild-Terrain aktiv: ${spec.name}`);
      onEngineMutated(`KI-Luftbild → 3D-Terrain geladen (${spec.name})`);
    } catch (err) {
      setScenarioError(
        err instanceof Error ? err.message : 'Luftbild-Terrain konnte nicht erzeugt werden.',
      );
      setScenarioStatus(null);
    } finally {
      setScenarioAerialRunning(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl bg-cyan-500/10 border border-cyan-500/30 p-2.5 flex items-start gap-2">
        <Cpu size={15} className="text-cyan-300 shrink-0 mt-0.5" />
        <div className="text-[11px] text-cyan-100/90 leading-snug">
          <span className="font-semibold text-cyan-200">KI-Szenario-Generator &amp; lokale Browser-KI (0 Credits):</span>{' '}
          Szenarien per Text erzeugen oder Fotos/Grundrisse/Handgesten lokal in WebGPU/WASM verarbeiten.
        </div>
      </div>

      {/* 0. KI-SZENARIO-GENERATOR */}
      <section className="rounded-xl bg-slate-900/70 border border-indigo-500/30 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-indigo-300">
            <Wand2 size={14} />
            <span>KI-Szenario-Generator (Flow-only)</span>
          </div>
          <span className="text-[9px] px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-200">
            Text → 3D-Setup
          </span>
        </div>

        <p className="text-xs text-amber-300">Cloud-Text- und Bildgenerierung ist in dieser eigenständigen Ausgabe nicht verfügbar. Lokale Analysefunktionen sind davon unabhängig.</p>
        <textarea
          rows={2}
          value={aiState.scenarioPrompt}
          onChange={(e) => onUpdateAiState({ scenarioPrompt: e.target.value })}
          placeholder="Beschreibe ein Wasser-Experiment, z. B. „Steiles Gebirgstal mit Staumauer, Starkregen und Dammbruch“…"
          className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-2 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-indigo-400 resize-none"
        />

        <div className="flex flex-wrap gap-1">
          {SCENARIO_EXAMPLES.map((ex) => (
            <button
              key={ex}
              type="button"
              onClick={() => onUpdateAiState({ scenarioPrompt: ex })}
              className="px-2 py-0.5 rounded-md text-[10px] bg-slate-800/80 text-slate-300 hover:bg-indigo-500/20 hover:text-indigo-200 transition-colors cursor-pointer text-left"
            >
              {ex}
            </button>
          ))}
        </div>

        {/* Bildmodell-Auswahl für 3D-Luftbild-Terrain */}
        <div className="space-y-1">
          <div className="text-[10px] font-medium text-slate-400">
            Bildmodell für 3D-Luftbild-Terrain
          </div>
          <div className="grid grid-cols-3 gap-1">
            {IMAGE_MODEL_OPTIONS.map((m) => {
              const active = (aiState.imageModel || '🍌 Nano Banana 3') === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onUpdateAiState({ imageModel: m.id })}
                  className={`px-1.5 py-1 rounded-lg border text-center transition-colors cursor-pointer ${
                    active
                      ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100'
                      : 'bg-slate-950/70 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                  }`}
                >
                  <div className="text-[10px] font-semibold truncate">{m.label}</div>
                  <div className="text-[8px] opacity-75">{m.tag}</div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={true}
            onClick={() => void handleGenerateScenario()}
            className="flex items-center justify-center gap-1.5 px-2.5 py-2 rounded-lg text-[11px] font-semibold bg-indigo-500/25 text-indigo-100 border border-indigo-400/50 hover:bg-indigo-500/35 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {scenarioRunning ? <RefreshCw size={12} className="animate-spin" /> : <Wand2 size={12} />}
            <span>{scenarioRunning ? 'Erzeuge…' : 'Szenario anwenden'}</span>
          </button>
          <button
            type="button"
            disabled={true}
            onClick={() => void handleGenerateAerialTerrain()}
            title={`Generiert ein Luftbild mit ${aiState.imageModel || '🍌 Nano Banana 3'} und formt daraus per lokaler Tiefen-KI echtes 3D-Terrain`}
            className="flex items-center justify-center gap-1.5 px-2.5 py-2 rounded-lg text-[11px] font-semibold bg-cyan-500/20 text-cyan-100 border border-cyan-400/45 hover:bg-cyan-500/30 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {scenarioAerialRunning ? (
              <RefreshCw size={12} className="animate-spin" />
            ) : (
              <Sparkles size={12} />
            )}
            <span>{scenarioAerialRunning ? 'Generiere…' : '3D-Luftbild-Terrain'}</span>
          </button>
        </div>

        {lastGenerated && (
          <button
            type="button"
            onClick={() => onSaveAiScenario(lastGenerated.spec, lastGenerated.heightmapMedia)}
            className="w-full flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] font-semibold bg-emerald-500/20 text-emerald-200 border border-emerald-400/45 hover:bg-emerald-500/30 transition-colors cursor-pointer"
          >
            <Save size={12} />
            <span>
              „{lastGenerated.spec.name}“ als eigenes Preset speichern
              {lastGenerated.heightmapMedia ? ' (inkl. 3D-Terrain)' : ''}
            </span>
          </button>
        )}

        {scenarioStatus && (
          <div className="text-[11px] text-indigo-200 bg-indigo-500/10 border border-indigo-500/30 rounded-lg px-2.5 py-1.5">
            {scenarioStatus}
          </div>
        )}
        {scenarioError && (
          <div className="text-[11px] text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-2.5 py-1.5">
            {scenarioError}
          </div>
        )}
      </section>

      {/* 0B. FOTOREALISTISCHE KI-TEXTUREN (ECHTE PBR-FOTOS) */}
      <section className="rounded-xl bg-slate-900/70 border border-amber-500/30 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-amber-300">
            <Sparkles size={14} />
            <span>Fotorealistische KI-Texturen (PBR)</span>
          </div>
          {(aiState.aiTerrainTex || aiState.aiConcreteTex || aiState.aiAsphaltTex) && (
            <button
              type="button"
              onClick={() => {
                onUpdateAiState({
                  aiTerrainTex: null,
                  aiConcreteTex: null,
                  aiAsphaltTex: null,
                });
                onEngineMutated('Prozedurale PBR-Texturen wiederhergestellt');
              }}
              className="text-[10px] text-slate-400 hover:text-rose-300 cursor-pointer"
            >
              Zurücksetzen
            </button>
          )}
        </div>
        <p className="text-[11px] text-slate-400 leading-snug">
          Cloud-Texturgenerierung ist hier nicht verfügbar. Die prozeduralen PBR-Texturen stehen weiterhin zur Verfügung.
        </p>
        <div className="grid grid-cols-3 gap-1.5">
          {(
            [
              {
                slot: 'terrain' as const,
                label: 'Flussbett & Fels',
                active: Boolean(aiState.aiTerrainTex),
                prompt:
                  'Seamless tileable top-down orthographic macro photograph of natural river pebbles, wet alpine granite gravel, and weathered stone cobbles, flat even overcast studio lighting, no cast shadows, ultra sharp 8k PBR albedo texture, no text',
                stateKey: 'aiTerrainTex' as const,
              },
              {
                slot: 'concrete' as const,
                label: 'Beton & Damm',
                active: Boolean(aiState.aiConcreteTex),
                prompt:
                  'Seamless tileable front-facing orthographic photograph of weathered raw architectural concrete dam wall with subtle formwork seams, mineral pores, and light damp water patina, flat even overcast lighting, no harsh shadows, ultra sharp PBR albedo texture, no text',
                stateKey: 'aiConcreteTex' as const,
              },
              {
                slot: 'asphalt' as const,
                label: 'Asphalt & Brücke',
                active: Boolean(aiState.aiAsphaltTex),
                prompt:
                  'Seamless tileable top-down orthographic photograph of realistic weathered dark road asphalt with fine crushed granite mineral aggregate and subtle worn texture, flat even overcast lighting, no cast shadows, ultra sharp PBR albedo texture, no text',
                stateKey: 'aiAsphaltTex' as const,
              },
            ] as const
          ).map((item) => {
            const busy = texGenSlot === item.slot;
            return (
              <button
                key={item.slot}
                type="button"
                disabled={true}
                onClick={async () => {
                  setTexGenSlot(item.slot);
                  setTexGenError(null);
                  try {
                    const model = aiState.imageModel || '🍌 Nano Banana 3';
                    const res = await Flow.generate.image({
                      prompt: item.prompt,
                      aspectRatio: '1:1',
                      modelDisplayName: model,
                    });
                    onUpdateAiState({
                      [item.stateKey]: {
                        mediaId: res.mediaId,
                        mimeType: 'image/png',
                        name: `PBR ${item.label}`,
                      },
                    });
                    onEngineMutated(`Foto-Textur „${item.label}“ aktiviert`);
                  } catch (err) {
                    setTexGenError(
                      err instanceof Error
                        ? err.message
                        : `Textur „${item.label}“ konnte nicht erzeugt werden.`,
                    );
                  } finally {
                    setTexGenSlot(null);
                  }
                }}
                className={`px-2 py-2 rounded-lg border text-center transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                  item.active
                    ? 'bg-amber-500/20 border-amber-400 text-amber-100'
                    : 'bg-slate-950/75 border-slate-800 text-slate-300 hover:border-amber-400/50 hover:text-white'
                }`}
              >
                <div className="flex items-center justify-center gap-1 text-[10px] font-semibold">
                  {busy && <RefreshCw size={10} className="animate-spin shrink-0" />}
                  <span className="truncate">{item.label}</span>
                </div>
                <div className="text-[9px] mt-0.5 opacity-75">
                  {busy ? 'Generiere…' : item.active ? 'Foto aktiv' : 'Foto erzeugen'}
                </div>
              </button>
            );
          })}
        </div>
        {texGenError && (
          <div className="text-[11px] text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-2.5 py-1.5">
            {texGenError}
          </div>
        )}
      </section>

      {/* 1. DEPTH ANYTHING V2 */}
      <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
            <Mountain size={14} />
            <span>1. Foto → 3D-Gelände (Depth Anything v2)</span>
          </div>
          <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
            WebGPU/WASM
          </span>
        </div>

        <div
          ref={depthDropRef}
          onClick={() => void handlePickMedia('depth')}
          className={`relative rounded-xl border border-dashed p-2.5 text-center transition-colors cursor-pointer ${
            depthHover
              ? 'border-cyan-400 bg-cyan-500/15'
              : 'border-slate-700 bg-slate-950/60 hover:border-slate-500'
          }`}
        >
          {depthHover && (
            <div className="pointer-events-none absolute inset-0 rounded-xl bg-cyan-500/15 flex items-center justify-center text-xs font-semibold text-cyan-200">
              Bild hier ablegen
            </div>
          )}
          {aiState.depthMedia ? (
            <div className="flex items-center gap-2.5 text-left">
              {resolvedUrls[aiState.depthMedia.mediaId] ? (
                <img
                  src={resolvedUrls[aiState.depthMedia.mediaId]}
                  alt={aiState.depthMedia.name}
                  className="w-12 h-12 rounded-lg object-cover border border-slate-700 shrink-0"
                />
              ) : (
                <div className="w-12 h-12 rounded-lg bg-slate-800 animate-pulse shrink-0" />
              )}
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-white truncate">
                  {aiState.depthMedia.name}
                </div>
                <div className="text-[10px] text-slate-400">
                  Klicken oder Bild von diesem Gerät ziehen
                </div>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setDepthPreview(null);
                  onUpdateAiState({ depthMedia: null });
                }}
                title="Bild entfernen"
                className="p-1.5 rounded-lg text-slate-400 hover:text-rose-300 hover:bg-slate-800 cursor-pointer"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ) : (
            <div className="py-1.5 flex flex-col items-center gap-1 text-slate-400">
              <ImagePlus size={18} className="text-cyan-400" />
              <span className="text-[11px] font-medium text-slate-300">
                Foto von diesem Gerät wählen oder hierher ziehen
              </span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void handleCameraCaptureForDepth()}
            className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 transition-colors cursor-pointer"
          >
            <Camera size={13} />
            <span>Foto aufnehmen</span>
          </button>
          <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer px-2">
            <input
              type="checkbox"
              checked={aiState.depthInvert}
              onChange={(e) => onUpdateAiState({ depthInvert: e.target.checked })}
              className="accent-cyan-400 rounded"
            />
            Invertieren
          </label>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-slate-300">Relief-Höhe</span>
            <span
              className="text-cyan-300 tabular-nums"
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {aiState.depthHeightScale.toFixed(1)} m
            </span>
          </div>
          <input
            type="range"
            min={0.4}
            max={2.4}
            step={0.1}
            value={aiState.depthHeightScale}
            onChange={(e) =>
              onUpdateAiState({ depthHeightScale: parseFloat(e.target.value) })
            }
            className="w-full h-1.5 rounded-lg appearance-none cursor-pointer bg-slate-800 accent-cyan-400"
          />
        </div>

        <button
          type="button"
          disabled={!aiState.depthMedia || depthRunning}
          onClick={() => void handleRunDepthTerrain()}
          className="w-full flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-cyan-500 text-slate-950 hover:bg-cyan-400 disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer"
        >
          {depthRunning ? (
            <>
              <RefreshCw size={13} className="animate-spin" />
              <span>
                Berechne Tiefenkarte… {depthProgress > 0 ? `${depthProgress}%` : ''}
              </span>
            </>
          ) : (
            <>
              <Sparkles size={13} />
              <span>Auf 3D-Gelände anwenden</span>
            </>
          )}
        </button>

        {depthPreview && (
          <div className="space-y-1">
            <img
              src={depthPreview}
              alt="Tiefenkarte"
              className="w-full h-24 object-cover rounded-lg border border-slate-700"
            />
            {depthStats && (
              <div className="text-[10px] text-emerald-300">{depthStats}</div>
            )}
          </div>
        )}
        {depthError && (
          <div className="text-[11px] text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg p-2">
            {depthError}
          </div>
        )}
      </section>

      {/* 2. OPENCV.JS */}
      <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-amber-300">
            <Scan size={14} />
            <span>2. Grundriss- &amp; Karten-Scanner (OpenCV)</span>
          </div>
          <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
            WASM CV
          </span>
        </div>

        <div
          ref={cvDropRef}
          onClick={() => void handlePickMedia('cv')}
          className={`relative rounded-xl border border-dashed p-2.5 text-center transition-colors cursor-pointer ${
            cvHover
              ? 'border-amber-400 bg-amber-500/15'
              : 'border-slate-700 bg-slate-950/60 hover:border-slate-500'
          }`}
        >
          {cvHover && (
            <div className="pointer-events-none absolute inset-0 rounded-xl bg-amber-500/15 flex items-center justify-center text-xs font-semibold text-amber-200">
              Grundriss / Skizze ablegen
            </div>
          )}
          {aiState.cvMedia ? (
            <div className="flex items-center gap-2.5 text-left">
              {resolvedUrls[aiState.cvMedia.mediaId] ? (
                <img
                  src={resolvedUrls[aiState.cvMedia.mediaId]}
                  alt={aiState.cvMedia.name}
                  className="w-12 h-12 rounded-lg object-cover border border-slate-700 shrink-0"
                />
              ) : (
                <div className="w-12 h-12 rounded-lg bg-slate-800 animate-pulse shrink-0" />
              )}
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-white truncate">
                  {aiState.cvMedia.name}
                </div>
                <div className="text-[10px] text-slate-400">
                  Skizze, Karte oder Bauplan
                </div>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setCvPreview(null);
                  onUpdateAiState({ cvMedia: null });
                }}
                title="Bild entfernen"
                className="p-1.5 rounded-lg text-slate-400 hover:text-rose-300 hover:bg-slate-800 cursor-pointer"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ) : (
            <div className="py-1.5 flex flex-col items-center gap-1 text-slate-400">
              <Layers size={18} className="text-amber-400" />
              <span className="text-[11px] font-medium text-slate-300">
                Grundriss oder Karte wählen / ziehen
              </span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => onUpdateAiState({ cvMode: 'walls' })}
            className={`py-1.5 px-2 rounded-lg text-[11px] font-medium border cursor-pointer ${
              aiState.cvMode === 'walls'
                ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                : 'bg-slate-950/60 border-slate-800 text-slate-400'
            }`}
          >
            Wände (Schwellenwert)
          </button>
          <button
            type="button"
            onClick={() => onUpdateAiState({ cvMode: 'edges' })}
            className={`py-1.5 px-2 rounded-lg text-[11px] font-medium border cursor-pointer ${
              aiState.cvMode === 'edges'
                ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                : 'bg-slate-950/60 border-slate-800 text-slate-400'
            }`}
          >
            Kanten (Canny)
          </button>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex-1 space-y-1">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-300">Empfindlichkeit</span>
              <span
                className="text-amber-300 tabular-nums"
                style={{ fontFamily: "'JetBrains Mono', monospace" }}
              >
                {aiState.cvThreshold}
              </span>
            </div>
            <input
              type="range"
              min={40}
              max={220}
              step={4}
              value={aiState.cvThreshold}
              onChange={(e) =>
                onUpdateAiState({ cvThreshold: parseInt(e.target.value, 10) })
              }
              className="w-full h-1.5 rounded-lg appearance-none cursor-pointer bg-slate-800 accent-amber-400"
            />
          </div>
          {aiState.cvMode === 'walls' && (
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer pt-3">
              <input
                type="checkbox"
                checked={aiState.cvInvert}
                onChange={(e) => onUpdateAiState({ cvInvert: e.target.checked })}
                className="accent-amber-400 rounded"
              />
              Invert.
            </label>
          )}
        </div>

        <button
          type="button"
          disabled={!aiState.cvMedia || cvRunning}
          onClick={() => void handleRunOpenCvScan()}
          className="w-full flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-amber-400 text-slate-950 hover:bg-amber-300 disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer"
        >
          {cvRunning ? (
            <>
              <RefreshCw size={13} className="animate-spin" />
              <span>Scanne Konturen mit OpenCV…</span>
            </>
          ) : (
            <>
              <Scan size={13} />
              <span>Als 3D-Wände &amp; Kanäle laden</span>
            </>
          )}
        </button>

        {cvPreview && (
          <div className="space-y-1">
            <img
              src={cvPreview}
              alt="OpenCV Konturen"
              className="w-full h-24 object-cover rounded-lg border border-slate-700"
            />
            {cvStats && (
              <div className="text-[10px] text-emerald-300">{cvStats}</div>
            )}
          </div>
        )}
        {cvError && (
          <div className="text-[11px] text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg p-2">
            {cvError}
          </div>
        )}
      </section>

      {/* 3. MEDIAPIPE */}
      <section className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-300">
            <Hand size={14} />
            <span>3. Live-Handsteuerung (MediaPipe)</span>
          </div>
          <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
            Echtzeit
          </span>
        </div>

        <p className="text-[11px] text-slate-400 leading-snug">
          <strong className="text-slate-200">Offene Hand:</strong> Wellen rühren ·{' '}
          <strong className="text-slate-200">Pinch:</strong> Wasser + ·{' '}
          <strong className="text-slate-200">Faust:</strong> Schockwelle &amp; Dammbruch.
        </p>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-slate-300">Bewegungs-Stärke</span>
            <span
              className="text-emerald-300 tabular-nums"
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {aiState.handSensitivity.toFixed(1)}×
            </span>
          </div>
          <input
            type="range"
            min={0.4}
            max={2.2}
            step={0.1}
            value={aiState.handSensitivity}
            onChange={(e) =>
              onUpdateAiState({ handSensitivity: parseFloat(e.target.value) })
            }
            className="w-full h-1.5 rounded-lg appearance-none cursor-pointer bg-slate-800 accent-emerald-400"
          />
        </div>

        {!handActive ? (
          <button
            type="button"
            disabled={handLoading}
            onClick={() => void handleStartHandTracking()}
            className="w-full flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-emerald-400 text-slate-950 hover:bg-emerald-300 disabled:opacity-50 transition-colors cursor-pointer"
          >
            {handLoading ? (
              <>
                <RefreshCw size={13} className="animate-spin" />
                <span>Lade MediaPipe Hand-Modell…</span>
              </>
            ) : (
              <>
                <Camera size={13} />
                <span>Kamera &amp; Hand-Tracking starten</span>
              </>
            )}
          </button>
        ) : (
          <button
            type="button"
            onClick={() => void stopHandTracking()}
            className="w-full flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-rose-500/20 text-rose-200 border border-rose-500/40 hover:bg-rose-500/30 transition-colors cursor-pointer"
          >
            <CameraOff size={13} />
            <span>Hand-Tracking stoppen</span>
          </button>
        )}

        <div className={handActive ? 'space-y-1.5' : 'hidden'}>
          <canvas
            ref={handCanvasRef}
            className="w-full rounded-lg border border-emerald-500/40 bg-slate-950 block"
          />
          <div className="text-[11px] font-medium text-emerald-300 text-center">
            {handGestureLabel}
          </div>
        </div>

        {handError && (
          <div className="text-[11px] text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg p-2">
            {handError}
          </div>
        )}
      </section>
    </div>
  );
}
