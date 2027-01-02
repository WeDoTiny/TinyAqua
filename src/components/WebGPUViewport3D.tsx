import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import {
  TinyAquaWebGPURenderer,
  type WebGPUProbeResult,
} from '../services/webgpuRenderer';
import { WORLD_SIZE, WaterEngine } from '../services/waterEngine';
import type { CameraPresetId } from './WaterViewport3D';
import type {
  GpuRuntimeDiagnostics,
  GraphicsSettings,
  ProbeData,
  SimulationConfig,
  TelemetrySample,
  ToolMode,
} from '../types';

const WEBGPU_CAMERA_PRESETS: Record<
  CameraPresetId,
  { yaw: number; pitch: number; dist: number; target: [number, number, number] }
> = {
  iso: { yaw: 0.78, pitch: 0.56, dist: 14.6, target: [0, 0.35, 0] },
  top: { yaw: 0.01, pitch: 1.48, dist: 13.8, target: [0, 0, 0] },
  side: { yaw: 0.01, pitch: 0.21, dist: 12.9, target: [0, 0.55, 0] },
  closeup: { yaw: 0.77, pitch: 0.44, dist: 8.5, target: [0, 0.4, 0] },
};

export type WebGPUViewport3DProps = {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  renderBeforeCaptureRef?: React.MutableRefObject<(() => void) | null>;
  engineRef: React.MutableRefObject<WaterEngine>;
  config: SimulationConfig;
  graphics: GraphicsSettings;
  probeResult: WebGPUProbeResult;
  webgl2Available: boolean;
  isPlaying: boolean;
  stepSignal: number;
  toolMode: ToolMode;
  probePos: { x: number; z: number } | null;
  onProbeSelect: (x: number, z: number) => void;
  onTelemetry: (sample: TelemetrySample, probe: ProbeData | null) => void;
  onDiagnostics: (diag: GpuRuntimeDiagnostics) => void;
  onFallback: (reason: string) => void;
  terrainRaise: boolean;
  onObstaclesChanged?: () => void;
  onTiltChange?: (tiltX: number, tiltZ: number) => void;
  cameraPreset?: CameraPresetId;
  cameraPresetNonce?: number;
};

export const WebGPUViewport3D: React.FC<WebGPUViewport3DProps> = React.memo(({
  canvasRef,
  renderBeforeCaptureRef,
  engineRef,
  config,
  graphics,
  probeResult,
  webgl2Available,
  isPlaying,
  stepSignal,
  toolMode,
  probePos,
  onProbeSelect,
  onTelemetry,
  onDiagnostics,
  onFallback,
  terrainRaise,
  onObstaclesChanged,
  onTiltChange,
  cameraPreset = 'iso',
  cameraPresetNonce = 0,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<TinyAquaWebGPURenderer | null>(null);

  // Latest props ref so RAF loop never re-initializes the GPU device on config changes
  const stateRef = useRef({
    config,
    graphics,
    isPlaying,
    toolMode,
    probePos,
    terrainRaise,
    onProbeSelect,
    onTelemetry,
    onDiagnostics,
    onObstaclesChanged,
    onTiltChange,
  });
  stateRef.current = {
    config,
    graphics,
    isPlaying,
    toolMode,
    probePos,
    terrainRaise,
    onProbeSelect,
    onTelemetry,
    onDiagnostics,
    onObstaclesChanged,
    onTiltChange,
  };

  // Orbit camera spherical state
  const camRef = useRef({
    yaw: 0.78,
    pitch: 0.56,
    dist: 13.8,
    target: new THREE.Vector3(0, 0.35, 0),
    pos: new THREE.Vector3(8.8, 7.6, 9.2),
    dragging: false,
    dragButton: 0,
    lastX: 0,
    lastY: 0,
  });

  const lastStepSignalRef = useRef(stepSignal);

  useEffect(() => {
    if (cameraPresetNonce <= 0) return;
    const spec = WEBGPU_CAMERA_PRESETS[cameraPreset] ?? WEBGPU_CAMERA_PRESETS.iso;
    const c = camRef.current;
    c.yaw = spec.yaw;
    c.pitch = spec.pitch;
    c.dist = spec.dist;
    c.target.set(spec.target[0], spec.target[1], spec.target[2]);
  }, [cameraPreset, cameraPresetNonce]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let cancelled = false;
    let rafId = 0;
    let renderer: TinyAquaWebGPURenderer | null = null;

    let lastFrameTime = performance.now();
    let smoothedFps = 60;
    let lastTelemetryTime = 0;
    let lastResizeAdjustTime = 0;
    let adaptiveScale = stateRef.current.graphics.renderScale;

    let containerCssW = container.clientWidth || 640;
    let containerCssH = container.clientHeight || 480;
    const resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver((entries) => {
            const rect = entries[0]?.contentRect;
            if (rect && rect.width > 0 && rect.height > 0) {
              containerCssW = rect.width;
              containerCssH = rect.height;
            }
          })
        : null;
    resizeObserver?.observe(container);

    const updateCamPos = () => {
      const c = camRef.current;
      const cosP = Math.cos(c.pitch);
      c.pos.set(
        c.target.x + c.dist * cosP * Math.sin(c.yaw),
        c.target.y + c.dist * Math.sin(c.pitch),
        c.target.z + c.dist * cosP * Math.cos(c.yaw),
      );
    };
    updateCamPos();

    const syncCanvasSize = () => {
      if (!renderer || !canvas) return;
      const dpr = Math.min(2.0, window.devicePixelRatio || 1);
      const scale = stateRef.current.graphics.adaptiveResolution
        ? adaptiveScale
        : stateRef.current.graphics.renderScale;
      const w = Math.max(64, Math.round(containerCssW * dpr * scale));
      const h = Math.max(64, Math.round(containerCssH * dpr * scale));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        renderer.resize(w, h);
      }
    };

    let fallbackTriggered = false;
    const triggerFallback = (reason: string) => {
      if (cancelled || fallbackTriggered) return;
      fallbackTriggered = true;
      cancelAnimationFrame(rafId);
      if (renderBeforeCaptureRef) renderBeforeCaptureRef.current = null;
      rendererRef.current?.dispose();
      rendererRef.current = null;
      renderer = null;
      onFallback(reason);
    };

    (async () => {
      try {
        renderer = await TinyAquaWebGPURenderer.create(canvas, probeResult, triggerFallback);
        if (cancelled || fallbackTriggered) {
          renderer.dispose();
          return;
        }
        rendererRef.current = renderer;
        syncCanvasSize();

        if (renderBeforeCaptureRef) {
          renderBeforeCaptureRef.current = () => {
            if (!rendererRef.current) return;
            const st = stateRef.current;
            rendererRef.current.renderFrame(
              engineRef.current,
              st.config,
              st.graphics,
              camRef.current.pos,
              camRef.current.target,
              st.probePos,
            );
          };
        }

        const loop = (now: number) => {
          if (cancelled || fallbackTriggered || !renderer) return;
          const frameMs = Math.max(0.5, now - lastFrameTime);
          lastFrameTime = now;
          smoothedFps = smoothedFps * 0.9 + (1000 / frameMs) * 0.1;

          const st = stateRef.current;
          const engine = engineRef.current;

          // 1. Hysteresis-damped adaptive render resolution (cooldown >= 750ms avoids texture reallocation thrash)
          if (st.graphics.adaptiveResolution) {
            const targetScale = st.graphics.renderScale;
            const smoothedMs = 1000 / Math.max(10, smoothedFps);
            if (now - lastResizeAdjustTime >= 750) {
              if (smoothedMs > 22.0 && adaptiveScale > 0.6) {
                adaptiveScale = Math.max(0.6, Number((adaptiveScale - 0.05).toFixed(2)));
                lastResizeAdjustTime = now;
              } else if (smoothedMs < 13.0 && adaptiveScale < targetScale) {
                adaptiveScale = Math.min(targetScale, Number((adaptiveScale + 0.05).toFixed(2)));
                lastResizeAdjustTime = now;
              }
            }
          } else {
            adaptiveScale = st.graphics.renderScale;
          }
          syncCanvasSize();

          // 2. WebGPU Render Frame (reads state advanced by central useSimulationLoop)
          updateCamPos();
          let gpuStats;
          try {
            gpuStats = renderer.renderFrame(
              engine,
              st.config,
              st.graphics,
              camRef.current.pos,
              camRef.current.target,
              st.probePos,
            );
          } catch (frameErr) {
            triggerFallback(
              frameErr instanceof Error
                ? `WebGPU-Renderfehler: ${frameErr.message}`
                : 'WebGPU-Renderfehler',
            );
            return;
          }

          // 3. Emit active WebGPU diagnostics ONLY after at least one error-free GPU frame is verified
          if (renderer.isFrameVerified() && now - lastTelemetryTime >= 420) {
            lastTelemetryTime = now;
            st.onDiagnostics(
              renderer.getDiagnostics(
                gpuStats.renderCpuMs,
                gpuStats.renderGpuMs,
                frameMs,
                smoothedFps,
                gpuStats.drawCalls,
                gpuStats.gpuMemoryEstimateKb,
                adaptiveScale,
                webgl2Available,
              ),
            );
          }

          rafId = requestAnimationFrame(loop);
        };

        rafId = requestAnimationFrame(loop);
      } catch (err) {
        triggerFallback(
          err instanceof Error ? err.message : 'WebGPU-Pipeline konnte nicht erstellt werden',
        );
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      if (renderBeforeCaptureRef) renderBeforeCaptureRef.current = null;
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, [canvasRef, engineRef, onFallback, probeResult, renderBeforeCaptureRef, webgl2Available]);

  // Raycast pointer onto water/basin plane (y = 0.5) for interactive tools
  const pickWorldXZ = (clientX: number, clientY: number): { x: number; z: number } | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ndcY = -(((clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);

    const aspect = rect.width / Math.max(1, rect.height);
    const cam = new THREE.PerspectiveCamera(42, aspect, 0.1, 120);
    cam.position.copy(camRef.current.pos);
    cam.lookAt(camRef.current.target);
    cam.updateMatrixWorld();
    cam.updateProjectionMatrix();

    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), cam);
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.4);
    const hit = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(plane, hit)) return null;
    const half = WORLD_SIZE * 0.5;
    if (Math.abs(hit.x) > half || Math.abs(hit.z) > half) return null;
    return { x: hit.x, z: hit.z };
  };

  const applyInteractiveTool = (wx: number, wz: number, isRightClick: boolean) => {
    const st = stateRef.current;
    const engine = engineRef.current;
    if (st.toolMode === 'probe') {
      st.onProbeSelect(wx, wz);
    } else if (st.toolMode === 'water') {
      engine.modifyWaterBrush(wx, wz, isRightClick ? -0.32 : 0.28, 1.15, st.config.solverMode, st.config);
    } else if (st.toolMode === 'impulse') {
      engine.applyImpulse(wx, wz, 0.8, 0.95, st.config.solverMode);
    } else if (st.toolMode === 'terrain') {
      engine.sculptTerrain(wx, wz, isRightClick || !st.terrainRaise ? -0.16 : 0.16, 1.0);
    } else if (st.toolMode === 'destroy') {
      const breached = engine.breachObstacleAt(wx, wz, 1.25);
      engine.applyImpulse(wx, wz, 0.9, 1.1, st.config.solverMode);
      if (breached) st.onObstaclesChanged?.();
    } else if (st.toolMode === 'voxel') {
      const place = isRightClick ? false : st.terrainRaise;
      engine.editVoxelColumn(wx, wz, place);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const c = camRef.current;
    c.dragging = true;
    c.dragButton = e.button;
    c.lastX = e.clientX;
    c.lastY = e.clientY;

    const st = stateRef.current;
    if (e.button === 1) return; // Middle mouse always orbits
    if (st.toolMode === 'tilt' && e.button === 2) {
      engineRef.current.setTilt(0, 0);
      st.onTiltChange?.(0, 0);
      return;
    }
    if (st.toolMode !== 'orbit' && st.toolMode !== 'tilt') {
      const hit = pickWorldXZ(e.clientX, e.clientY);
      if (hit) applyInteractiveTool(hit.x, hit.z, e.button === 2);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = camRef.current;
    if (!c.dragging) return;
    const dx = e.clientX - c.lastX;
    const dy = e.clientY - c.lastY;
    c.lastX = e.clientX;
    c.lastY = e.clientY;

    const st = stateRef.current;
    if (c.dragButton === 1 || (st.toolMode === 'orbit' && c.dragButton === 0)) {
      c.yaw -= dx * 0.0075;
      c.pitch = Math.max(0.14, Math.min(1.42, c.pitch + dy * 0.0065));
    } else if (st.toolMode === 'orbit' && c.dragButton === 2) {
      const panScale = c.dist * 0.0014;
      const rightX = Math.cos(c.yaw);
      const rightZ = -Math.sin(c.yaw);
      c.target.x -= rightX * dx * panScale;
      c.target.z -= rightZ * dx * panScale;
      c.target.y = Math.max(-1, Math.min(4, c.target.y + dy * panScale));
    } else if (st.toolMode === 'tilt' && c.dragButton === 0) {
      const nextX = Math.max(-0.32, Math.min(0.32, engineRef.current.tiltX + dx * 0.003));
      const nextZ = Math.max(-0.32, Math.min(0.32, engineRef.current.tiltZ + dy * 0.003));
      engineRef.current.setTilt(nextX, nextZ);
      st.onTiltChange?.(nextX, nextZ);
    } else if (st.toolMode === 'water' || st.toolMode === 'terrain' || st.toolMode === 'destroy') {
      const hit = pickWorldXZ(e.clientX, e.clientY);
      if (hit) applyInteractiveTool(hit.x, hit.z, c.dragButton === 2);
    }
  };

  const handlePointerUp = () => {
    camRef.current.dragging = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    camRef.current.dist = Math.max(5.0, Math.min(24.0, camRef.current.dist * (1 + e.deltaY * 0.001)));
  };

  return (
    <div ref={containerRef} className="w-full h-full relative select-none">
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerUp}
        onWheel={handleWheel}
        onContextMenu={(e) => e.preventDefault()}
        className="w-full h-full block cursor-grab active:cursor-grabbing"
      />
    </div>
  );
});
