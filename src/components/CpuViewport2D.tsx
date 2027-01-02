import React, { useEffect, useRef } from 'react';
import { WORLD_SIZE, WaterEngine, isParticleSolver } from '../services/waterEngine';
import type {
  GpuRuntimeDiagnostics,
  ProbeData,
  SimulationConfig,
  TelemetrySample,
  ToolMode,
} from '../types';

export type CpuViewport2DProps = {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  engineRef: React.MutableRefObject<WaterEngine>;
  config: SimulationConfig;
  isPlaying: boolean;
  stepSignal: number;
  toolMode: ToolMode;
  probePos: { x: number; z: number } | null;
  onProbeSelect: (x: number, z: number) => void;
  onTelemetry: (sample: TelemetrySample, probe: ProbeData | null) => void;
  onDiagnostics: (diag: GpuRuntimeDiagnostics) => void;
  fallbackReason: string | null;
  terrainRaise: boolean;
  onObstaclesChanged?: () => void;
};

export const CpuViewport2D: React.FC<CpuViewport2DProps> = ({
  canvasRef,
  engineRef,
  config,
  isPlaying,
  stepSignal,
  toolMode,
  probePos,
  onProbeSelect,
  onTelemetry,
  onDiagnostics,
  fallbackReason,
  terrainRaise,
  onObstaclesChanged,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef({
    config,
    isPlaying,
    stepSignal,
    toolMode,
    probePos,
    terrainRaise,
    fallbackReason,
    onProbeSelect,
    onTelemetry,
    onDiagnostics,
    onObstaclesChanged,
  });
  stateRef.current = {
    config,
    isPlaying,
    stepSignal,
    toolMode,
    probePos,
    terrainRaise,
    fallbackReason,
    onProbeSelect,
    onTelemetry,
    onDiagnostics,
    onObstaclesChanged,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastTime = performance.now();
    let smoothedFps = 60;
    let lastDiag = 0;

    const render = (now: number) => {
      const frameMs = Math.max(0.5, now - lastTime);
      lastTime = now;
      smoothedFps = smoothedFps * 0.9 + (1000 / frameMs) * 0.1;

      const st = stateRef.current;
      const eng = engineRef.current;

      const tDraw0 = performance.now();
      const rect = container.getBoundingClientRect();
      const w = Math.max(320, Math.round(rect.width));
      const h = Math.max(240, Math.round(rect.height));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      // Clear background
      ctx.fillStyle = '#070c16';
      ctx.fillRect(0, 0, w, h);

      // Square scientific top-down field + bottom cross-section strip
      const pad = 28;
      const crossH = Math.min(90, Math.floor(h * 0.18));
      const mapSize = Math.max(120, Math.min(w - pad * 2, h - crossH - pad * 2.6));
      const ox = Math.floor((w - mapSize) * 0.5);
      const oy = Math.floor(pad * 1.6);
      const n = eng.n;
      const cellPx = mapSize / n;

      // Render 2D scientific height / velocity / pressure field
      for (let z = 0; z < n; z++) {
        for (let x = 0; x < n; x++) {
          const idx = z * n + x;
          if (eng.obstacle[idx]) {
            const wd = eng.water[idx];
            if (wd > 0.01) {
              const t = Math.min(1, wd / 0.45);
              ctx.fillStyle = `rgb(${Math.round(56 + t * 20)}, ${Math.round(138 + t * 68)}, ${Math.round(188 + t * 55)})`;
            } else {
              ctx.fillStyle = '#475569';
            }
          } else {
            const wd = eng.water[idx];
            const b = eng.terrain[idx];
            const ice = eng.ice[idx];
            if (wd < 0.005 && ice < 0.01) {
              const shade = Math.max(24, Math.min(130, Math.round(45 + b * 55)));
              ctx.fillStyle = `rgb(${shade}, ${Math.round(shade * 0.94)}, ${Math.round(shade * 0.85)})`;
            } else if (st.config.renderMode === 'velocity') {
              const spd = Math.hypot(eng.velX[idx], eng.velZ[idx]);
              const t = Math.min(1, spd / 4.5);
              ctx.fillStyle = `rgb(${Math.round(20 + t * 50)}, ${Math.round(70 + t * 170)}, ${Math.round(140 + t * 30)})`;
            } else if (st.config.renderMode === 'froude') {
              const spd = Math.hypot(eng.velX[idx], eng.velZ[idx]);
              const fr = spd / Math.sqrt(Math.max(0.04, st.config.gravity * wd));
              if (Math.abs(fr - 1.0) < 0.08) {
                ctx.fillStyle = '#fef3c7';
              } else if (fr < 1.0) {
                const t = Math.min(1, fr);
                ctx.fillStyle = `rgb(${Math.round(18 + t * 22)}, ${Math.round(44 + t * 145)}, ${Math.round(135 + t * 90)})`;
              } else {
                const t = Math.min(1, (fr - 1.0) / 1.4);
                ctx.fillStyle = `rgb(${Math.round(240 + t * 15)}, ${Math.round(165 - t * 115)}, ${Math.round(26 + t * 28)})`;
              }
            } else if (st.config.renderMode === 'pressure') {
              const t = Math.min(1, wd / 1.8);
              ctx.fillStyle = `rgb(${Math.round(30 + t * 215)}, ${Math.round(90 - t * 20)}, ${Math.round(180 - t * 140)})`;
            } else if (st.config.renderMode === 'molecular') {
              if (st.config.temperatureC >= 99) {
                ctx.fillStyle = '#fb923c';
              } else if (ice > 0.02 || st.config.temperatureC <= 0) {
                ctx.fillStyle = '#bae6fd';
              } else {
                const t = Math.max(0, Math.min(1, (st.config.waterDensity - 850) / 400 + wd * 0.12));
                ctx.fillStyle = `rgb(${Math.round(18 + t * 180)}, ${Math.round(70 + t * 145)}, ${Math.round(165 + (1 - t) * 70)})`;
              }
            } else if (ice > 0.02 || st.config.temperatureC <= 0) {
              ctx.fillStyle = '#bae6fd';
            } else {
              const t = Math.min(1, wd / 1.6);
              ctx.fillStyle = `rgb(${Math.round(16 + (1 - t) * 30)}, ${Math.round(95 + (1 - t) * 55)}, ${Math.round(150 + t * 65)})`;
            }
          }
          ctx.fillRect(
            ox + Math.floor(x * cellPx),
            oy + Math.floor(z * cellPx),
            Math.ceil(cellPx),
            Math.ceil(cellPx),
          );
        }
      }

      // Draw 3D solver particles if active
      if (isParticleSolver(st.config.solverMode)) {
        const ps = eng.particleSolver;
        ctx.fillStyle = st.config.temperatureC <= 0 ? '#e0f2fe' : '#38bdf8';
        for (let i = 0; i < ps.count; i++) {
          const i3 = i * 3;
          const u = ps.pos[i3] / WORLD_SIZE + 0.5;
          const v = ps.pos[i3 + 2] / WORLD_SIZE + 0.5;
          if (u < 0 || u > 1 || v < 0 || v > 1) continue;
          ctx.fillRect(ox + u * mapSize - 1.5, oy + v * mapSize - 1.5, 3, 3);
        }
      }

      // Probe reticle
      if (st.probePos) {
        const px = ox + (st.probePos.x / WORLD_SIZE + 0.5) * mapSize;
        const pz = oy + (st.probePos.z / WORLD_SIZE + 0.5) * mapSize;
        ctx.strokeStyle = '#22d3ee';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(px, pz, 7, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Frame border
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, mapSize, mapSize);

      // Centerline cross-section h(x) + b(x)
      const cx0 = ox;
      const cy0 = oy + mapSize + 14;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(cx0, cy0, mapSize, crossH);
      ctx.strokeStyle = '#1e293b';
      ctx.strokeRect(cx0, cy0, mapSize, crossH);

      const zMid = Math.floor(n / 2);
      ctx.beginPath();
      ctx.moveTo(cx0, cy0 + crossH);
      for (let x = 0; x < n; x++) {
        const idx = zMid * n + x;
        const eta = Math.min(2.6, eng.getEffectiveBed(idx) + eng.water[idx]);
        const px = cx0 + (x / (n - 1)) * mapSize;
        const py = cy0 + crossH - (eta / 2.6) * (crossH - 8);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(cx0 + mapSize, cy0 + crossH);
      ctx.closePath();
      ctx.fillStyle = 'rgba(56, 189, 248, 0.45)';
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(cx0, cy0 + crossH);
      for (let x = 0; x < n; x++) {
        const idx = zMid * n + x;
        const b = Math.min(2.6, eng.getEffectiveBed(idx));
        const px = cx0 + (x / (n - 1)) * mapSize;
        const py = cy0 + crossH - (b / 2.6) * (crossH - 8);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(cx0 + mapSize, cy0 + crossH);
      ctx.closePath();
      ctx.fillStyle = '#475569';
      ctx.fill();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px JetBrains Mono, monospace';
      ctx.fillText(
        `CPU-2D-Wissenschaftsansicht (${st.config.solverMode.toUpperCase()} · ${n}×${n}) · Schnitt z=0`,
        cx0 + 6,
        cy0 + 13,
      );

      const drawMs = performance.now() - tDraw0;

      if (now - lastDiag >= 240) {
        lastDiag = now;
        st.onDiagnostics({
          activeBackend: 'cpu2d',
          webgpuAvailable: false,
          webgl2Available: false,
          adapterName: 'CPU-2D-Canvas (keine GPU aktiv)',
          adapterVendor: 'CPU',
          adapterArch: '2D-Canvas',
          maxTextureDimension2D: 0,
          maxBufferSizeMb: 0,
          features: [],
          timestampQuerySupported: false,
          pipelineStatus: 'fallback',
          fallbackReason: st.fallbackReason ?? 'Kein WebGPU/WebGL2-Kontext verfügbar',
          renderWidth: w,
          renderHeight: h,
          renderScaleActual: 1,
          renderCpuMs: drawMs,
          renderGpuMs: null,
          frameMs,
          fps: smoothedFps,
          drawCalls: 1,
          gpuMemoryEstimateKb: 0,
        });
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [canvasRef, engineRef]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;
    const pad = 28;
    const crossH = Math.min(90, Math.floor(h * 0.18));
    const mapSize = Math.max(120, Math.min(w - pad * 2, h - crossH - pad * 2.6));
    const ox = (w - mapSize) * 0.5;
    const oy = pad * 1.6;
    const u = (e.clientX - rect.left - ox) / mapSize;
    const v = (e.clientY - rect.top - oy) / mapSize;
    if (u < 0 || u > 1 || v < 0 || v > 1) return;
    const wx = (u - 0.5) * WORLD_SIZE;
    const wz = (v - 0.5) * WORLD_SIZE;
    const st = stateRef.current;
    if (st.toolMode === 'probe' || st.toolMode === 'orbit') {
      st.onProbeSelect(wx, wz);
    } else if (st.toolMode === 'water') {
      engineRef.current.modifyWaterBrush(wx, wz, e.button === 2 ? -0.32 : 0.28, 1.15, st.config.solverMode, st.config);
    } else if (st.toolMode === 'impulse') {
      engineRef.current.applyImpulse(wx, wz, 0.8, 0.95, st.config.solverMode);
    } else if (st.toolMode === 'terrain') {
      engineRef.current.sculptTerrain(wx, wz, st.terrainRaise ? 0.16 : -0.16, 1.0);
    } else if (st.toolMode === 'destroy') {
      const breached = engineRef.current.breachObstacleAt(wx, wz, 1.25);
      engineRef.current.applyImpulse(wx, wz, 0.9, 1.1, st.config.solverMode);
      if (breached) st.onObstaclesChanged?.();
    } else if (st.toolMode === 'voxel') {
      engineRef.current.editVoxelColumn(wx, wz, e.button === 2 ? false : st.terrainRaise);
    }
  };

  return (
    <div ref={containerRef} className="w-full h-full relative bg-slate-950">
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        onContextMenu={(e) => e.preventDefault()}
        className="w-full h-full block cursor-crosshair"
      />
      {fallbackReason && (
        <div className="absolute top-14 left-3 z-10 max-w-md rounded-lg bg-amber-950/90 border border-amber-500/40 px-2.5 py-1.5 text-[11px] text-amber-200 shadow-lg">
          <strong className="font-semibold">CPU-2D-Fallback aktiv:</strong> {fallbackReason}.
          Alle Solver, 15 Referenztests, Benchmarks &amp; Exporte bleiben voll nutzbar.
        </div>
      )}
    </div>
  );
};
