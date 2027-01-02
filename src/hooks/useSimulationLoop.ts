import { useEffect, useRef } from 'react';
import type { MutableRefObject } from 'react';
import type { WaterEngine } from '../services/waterEngine';
import type { ProbeData, SimulationConfig, SolverMode, TelemetrySample } from '../types';

export type SimulationClockState = {
  lastFrameMs: number;
  lastStepSignal: number;
  lastObstaclesVersion: number;
  lastSolverMode: SolverMode | null;
  lastGridSize: number | null;
  lastPresetId: string | null;
  lastStepCount: number;
  frames: number;
  dtSum: number;
  physSum: number;
  lastTelemetryMs: number;
};

export function createSimulationClockState(
  initialStepSignal: number,
  initialObstaclesVersion: number,
  nowMs: number,
): SimulationClockState {
  return {
    lastFrameMs: nowMs,
    lastStepSignal: initialStepSignal,
    lastObstaclesVersion: initialObstaclesVersion,
    lastSolverMode: null,
    lastGridSize: null,
    lastPresetId: null,
    lastStepCount: 0,
    frames: 0,
    dtSum: 0,
    physSum: 0,
    lastTelemetryMs: nowMs,
  };
}

/**
 * Pure single-clock tick helper (also used for deterministic Node acceptance verification).
 *
 * Guarantees:
 * - Exactly ONE central simulation driver calls engine.step() in interactive mode.
 * - Paused with unchanged stepSignal => 0 steps.
 * - Monotonic stepSignal increment => +1 outer tick with dt = 1/60 s (internal CFL substeps separate)
 *   and immediate telemetry/probe update.
 * - Playing => continuous dt-clamped stepping independent of active renderer (WebGPU / WebGL2 / CPU-2D).
 */
export function advanceSimulationTick(
  engine: WaterEngine,
  config: SimulationConfig,
  isPlaying: boolean,
  stepSignal: number,
  probePos: { x: number; z: number } | null,
  clock: SimulationClockState,
  nowMs: number,
  callbacks: {
    onTelemetry: (sample: TelemetrySample, probe: ProbeData | null) => void;
    onObstaclesChanged?: () => void;
  },
): { stepped: boolean; physMs: number; reportedTelemetry: boolean } {
  const rawDeltaSec = Math.max(0.001, (nowMs - clock.lastFrameMs) / 1000);
  const deltaSec = Math.min(1 / 60, rawDeltaSec);
  clock.lastFrameMs = nowMs;

  // Flush averaging window on solver/grid/preset switch or reset so prior timings never bleed across
  const modeOrResetChanged =
    (clock.lastSolverMode !== null && clock.lastSolverMode !== config.solverMode) ||
    (clock.lastGridSize !== null && clock.lastGridSize !== config.gridSize) ||
    (clock.lastPresetId !== null && clock.lastPresetId !== config.presetId) ||
    engine.stepCount < clock.lastStepCount;
  if (modeOrResetChanged) {
    clock.frames = 0;
    clock.dtSum = 0;
    clock.physSum = 0;
    clock.lastTelemetryMs = nowMs;
  }
  clock.lastSolverMode = config.solverMode;
  clock.lastGridSize = config.gridSize;
  clock.lastPresetId = config.presetId;

  let physMs = 0;
  let stepped = false;

  const shouldSingleStep = stepSignal !== clock.lastStepSignal;
  if (shouldSingleStep) {
    clock.lastStepSignal = stepSignal;
    physMs = engine.step(1 / 60, config, { enforceRealtimeBudget: false });
    stepped = true;
  } else if (isPlaying) {
    physMs = engine.step(deltaSec, config);
    stepped = true;
  }
  clock.lastStepCount = engine.stepCount;

  if (engine.obstaclesVersion !== clock.lastObstaclesVersion) {
    clock.lastObstaclesVersion = engine.obstaclesVersion;
    callbacks.onObstaclesChanged?.();
  }

  clock.frames++;
  clock.dtSum += deltaSec;
  clock.physSum += physMs;

  let reportedTelemetry = false;
  if (shouldSingleStep || nowMs - clock.lastTelemetryMs >= 380) {
    const fps = clock.dtSum > 0 ? clock.frames / clock.dtSum : 60;
    const avgPhys = clock.frames > 0 ? clock.physSum / clock.frames : physMs;
    const telemetry = engine.collectTelemetry(fps, avgPhys, config, probePos);
    const probe = probePos
      ? engine.sampleProbe(probePos.x, probePos.z, config)
      : null;
    callbacks.onTelemetry(telemetry, probe);
    clock.frames = 0;
    clock.dtSum = 0;
    clock.physSum = 0;
    clock.lastTelemetryMs = nowMs;
    reportedTelemetry = true;
  }

  return { stepped, physMs, reportedTelemetry };
}

type UseSimulationLoopParams = {
  engineRef: MutableRefObject<WaterEngine>;
  config: SimulationConfig;
  isPlaying: boolean;
  stepSignal: number;
  probePos: { x: number; z: number } | null;
  onTelemetry: (sample: TelemetrySample, probe: ProbeData | null) => void;
  onObstaclesChanged?: () => void;
};

/**
 * Single central, renderer-independent simulation & telemetry clock (PASS03-A).
 * Mounted ONCE at App level; WebGPU, WebGL2, and CPU-2D viewports only read engine state and render.
 */
export function useSimulationLoop({
  engineRef,
  config,
  isPlaying,
  stepSignal,
  probePos,
  onTelemetry,
  onObstaclesChanged,
}: UseSimulationLoopParams): void {
  const latestRef = useRef({
    config,
    isPlaying,
    stepSignal,
    probePos,
    onTelemetry,
    onObstaclesChanged,
  });
  latestRef.current = {
    config,
    isPlaying,
    stepSignal,
    probePos,
    onTelemetry,
    onObstaclesChanged,
  };

  useEffect(() => {
    const now0 = performance.now();
    const clock = createSimulationClockState(
      latestRef.current.stepSignal,
      engineRef.current.obstaclesVersion,
      now0,
    );

    // Emit initial telemetry snapshot immediately so UI is populated on first frame
    const st0 = latestRef.current;
    const tel0 = engineRef.current.collectTelemetry(60, 0, st0.config, st0.probePos);
    const probe0 = st0.probePos
      ? engineRef.current.sampleProbe(st0.probePos.x, st0.probePos.z, st0.config)
      : null;
    st0.onTelemetry(tel0, probe0);

    let rafId = 0;
    const tick = (nowMs: number) => {
      const st = latestRef.current;
      advanceSimulationTick(
        engineRef.current,
        st.config,
        st.isPlaying,
        st.stepSignal,
        st.probePos,
        clock,
        nowMs,
        {
          onTelemetry: st.onTelemetry,
          onObstaclesChanged: st.onObstaclesChanged,
        },
      );
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
    };
  }, [engineRef]);
}
