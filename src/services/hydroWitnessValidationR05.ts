/**
 * HydroWitness R0.5 / R0.5a / R0.5b — Executable Validation & A/B Benchmark Suite.
 *
 * Strictly isolated research validation: does NOT modify R0.2b, R0.3, R0.4c,
 * productive WaterEngine, or UI.
 *
 * Structure:
 *   - All 7 original R0.5 scenarios & gates preserved unchanged for fair comparison.
 *   - Separate R0.5a hardened checks:
 *       * R05A-STRICT-4ENVELOPE-AUDIT
 *       * R05A-NEGATIVE-CONTROLS (N1..N6)
 *       * R05A-OPTIMIZATION-AB-BENCHMARK
 *   - Separate R0.5b causal signed modal error ledger checks:
 *       * R05B-BASELINE-VS-LEDGER-AB (interleaved warm-up + 9 pairs: r05a-scalar vs
 *         r05b-signed-ledger vs fixed M=9 across all 7 identical cases)
 *       * R05B-NEW-CONTROLS (B1..B5: multi-switch reversal reference check, missing history /
 *         hidden high mode -> UNAUFGELÖST, wake upgrade energy/momentum guard, held-out
 *         reversal case, exact (M,dt) cache collision & ySample coordinate mismatch controls)
 */

import {
  type AdaptiveBudgetSpec,
  type AdaptiveColumnRunResult,
  type AdaptiveControllerConfig,
  type AnalyticalModalInitialSpec,
  type EnvelopeVerificationStatus,
  type ErrorTrackerMode,
  type ModelSwitchEvent,
  type OptimizationMode,
  type PiecewiseConstantForcingSegment,
  type TimeSeriesErrorMetrics,
  buildEigenLevelConstants,
  compareTimeSeriesAgainstReference,
  evaluateCandidateWakeUpgrade,
  evaluateIndependentAnalyticalReference,
  runAdaptiveVerticalColumn,
} from './hydroWitnessAdaptiveColumn';
import type { VerticalColumnParams } from './hydroWitnessVerticalColumn';

export type ModeComparisonRow = {
  caseId: string;
  label: string;
  adaptiveStatus: string;
  fixedSmallStatus: string;
  fixedLargeStatus: string;
  adaptiveFinalM: number;
  adaptiveSwitchesAcceptedCommitted: number;
  adaptiveSwitchesRejectedEnergyCommitted: number;
  adaptiveAbortedAttempts: number;
  adaptiveIsOfflineReplay: boolean;
  adaptiveModeStepsCommitted: number;
  adaptiveModeStepsTotal: number;
  fixedSmallModeSteps: number;
  fixedLargeModeSteps: number;
  adaptiveAvgWallMs: number;
  fixedSmallAvgWallMs: number;
  fixedLargeAvgWallMs: number;
  refWallMs: number;
  adaptiveMaxProfErr: number;
  adaptiveMaxGridRmsErr: number;
  fixedSmallMaxProfErr: number;
  fixedLargeMaxProfErr: number;
  adaptiveMaxMomErr: number;
  adaptiveMaxFluxErr: number;
  adaptiveMaxEnergyErr: number;
  envelopeVerificationStatus: EnvelopeVerificationStatus;
  uncertifiedFraction: number;
  adaptiveDiscMomRes: number;
  adaptiveDiscEngRes: number;
  adaptiveModelRedLoss: number;
};

export type OptimizationABRow = {
  caseId: string;
  unoptMedianMs: number;
  unoptP95Ms: number;
  optMedianMs: number;
  optP95Ms: number;
  medianRatioOptOverUnopt: number;
  candidateEvalsUnopt: number;
  candidateEvalsOpt: number;
  transferEvalsUnopt: number;
  transferEvalsOpt: number;
  totalModeStepsUnopt: number;
  totalModeStepsOpt: number;
  maxStateDiff: number;
  exactSwitchAndStatusMatch: boolean;
};

export type LedgerBaselineABRow = {
  caseId: string;
  r05aStatus: string;
  r05bStatus: string;
  fixedM9Status: string;
  r05aMedianMs: number;
  r05aP95Ms: number;
  r05bMedianMs: number;
  r05bP95Ms: number;
  fixedM9MedianMs: number;
  fixedM9P95Ms: number;
  r05aModeStepsCommitted: number;
  r05aModeStepsTotal: number;
  r05bModeStepsCommitted: number;
  r05bModeStepsTotal: number;
  fixedM9ModeSteps: number;
  r05aReplays: number;
  r05bReplays: number;
  r05aSwitchesCommitted: number;
  r05bSwitchesCommitted: number;
  r05bLedgerOps: number;
  r05bLedgerMemoryBytes: number;
  r05aMaxProfErr: number;
  r05bMaxProfErr: number;
  r05aMaxIntervalBudgetRatio: number;
  r05bMaxIntervalBudgetRatio: number;
  r05aEnvelopeStatus: EnvelopeVerificationStatus;
  r05bEnvelopeStatus: EnvelopeVerificationStatus;
};

export type R05ValidationCheck = {
  id: string;
  group: 'R05-OLD' | 'R05A-NEW' | 'R05B-NEW' | 'R05C-NEW';
  passed: boolean;
  summary: string;
  detail: Record<string, unknown>;
  sampleSwitches: ModelSwitchEvent[];
};

export type R05ValidationReport = {
  passedCount: number;
  totalCount: number;
  old7PassedCount: number;
  r05aPassedCount: number;
  r05aTotalCount: number;
  r05bPassedCount: number;
  r05bTotalCount: number;
  r05cPassedCount: number;
  r05cTotalCount: number;
  totalWallMs: number;
  benchmarkWarmupRuns: number;
  benchmarkTimedRuns: number;
  hasNonTrivialCommittedSwitchWithoutGateViolation: boolean;
  checks: R05ValidationCheck[];
  comparisons: ModeComparisonRow[];
  optimizationAB: OptimizationABRow[];
  ledgerBaselineAB: LedgerBaselineABRow[];
};

function makeCellCenterGrid(depth: number, ny = 64): Float64Array {
  const y = new Float64Array(ny);
  const dy = depth / ny;
  for (let i = 0; i < ny; i++) {
    y[i] = (i + 0.5) * dy;
  }
  return y;
}

function percentile(values: number[], p: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 0) return NaN;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return NaN;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

const DEFAULT_LEVELS = [1, 3, 5, 9];
const BENCHMARK_WARMUP_RUNS = 2;
const BENCHMARK_TIMED_RUNS = 9;

type ScenarioDef = {
  caseId: string;
  label: string;
  params: VerticalColumnParams;
  initial: AnalyticalModalInitialSpec;
  forcing: PiecewiseConstantForcingSegment[];
  adaptiveConfig: AdaptiveControllerConfig;
  smallM?: number;
  largeM?: number;
  refInitialOverride?: AnalyticalModalInitialSpec;
};

function runTimedMedian(fn: () => AdaptiveColumnRunResult): {
  result: AdaptiveColumnRunResult;
  medianWallMs: number;
} {
  for (let w = 0; w < BENCHMARK_WARMUP_RUNS; w++) {
    fn();
  }
  let result!: AdaptiveColumnRunResult;
  const times: number[] = [];
  for (let r = 0; r < BENCHMARK_TIMED_RUNS; r++) {
    const t0 = performance.now();
    result = fn();
    times.push(performance.now() - t0);
  }
  return { result, medianWallMs: median(times) };
}

function runSideBySideScenario(
  sc: ScenarioDef,
  optMode: OptimizationMode = 'optimized',
): {
  adaptive: AdaptiveColumnRunResult;
  fixedSmall: AdaptiveColumnRunResult;
  fixedLarge: AdaptiveColumnRunResult;
  mAdap: TimeSeriesErrorMetrics;
  mSmall: TimeSeriesErrorMetrics;
  mLarge: TimeSeriesErrorMetrics;
  row: ModeComparisonRow;
} {
  const smallM = sc.smallM ?? 1;
  const largeM = sc.largeM ?? 9;
  const ySample = makeCellCenterGrid(sc.params.depth, 64);

  const ref = evaluateIndependentAnalyticalReference(
    sc.params,
    sc.refInitialOverride ?? sc.initial,
    sc.forcing,
    sc.adaptiveConfig.dt,
    ySample,
    128,
  );

  const cfgBase: AdaptiveControllerConfig = { ...sc.adaptiveConfig, optimizationMode: optMode };

  const adapTimed = runTimedMedian(() =>
    runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgBase, ySample),
  );
  const smallTimed = runTimedMedian(() =>
    runAdaptiveVerticalColumn(
      sc.params,
      sc.initial,
      sc.forcing,
      { ...cfgBase, fixedLevel: smallM },
      ySample,
    ),
  );
  const largeTimed = runTimedMedian(() =>
    runAdaptiveVerticalColumn(
      sc.params,
      sc.initial,
      sc.forcing,
      { ...cfgBase, fixedLevel: largeM },
      ySample,
    ),
  );

  const adaptive = adapTimed.result;
  const fixedSmall = smallTimed.result;
  const fixedLarge = largeTimed.result;

  const mAdap = compareTimeSeriesAgainstReference(adaptive, ref, sc.params);
  const mSmall = compareTimeSeriesAgainstReference(fixedSmall, ref, sc.params);
  const mLarge = compareTimeSeriesAgainstReference(fixedLarge, ref, sc.params);

  const row: ModeComparisonRow = {
    caseId: sc.caseId,
    label: sc.label,
    adaptiveStatus: adaptive.targetStatus,
    fixedSmallStatus: fixedSmall.targetStatus,
    fixedLargeStatus: fixedLarge.targetStatus,
    adaptiveFinalM: adaptive.finalM,
    adaptiveSwitchesAcceptedCommitted: adaptive.acceptedUpgrades + adaptive.acceptedDowngrades,
    adaptiveSwitchesRejectedEnergyCommitted: adaptive.rejectedEnergyIncreases,
    adaptiveAbortedAttempts: adaptive.abortedAttempts.length,
    adaptiveIsOfflineReplay: adaptive.isOfflineReplayFromT0,
    adaptiveModeStepsCommitted: adaptive.modeSteps,
    adaptiveModeStepsTotal: adaptive.totalModeStepsWithReplays,
    fixedSmallModeSteps: fixedSmall.totalModeStepsWithReplays,
    fixedLargeModeSteps: fixedLarge.totalModeStepsWithReplays,
    adaptiveAvgWallMs: adapTimed.medianWallMs,
    fixedSmallAvgWallMs: smallTimed.medianWallMs,
    fixedLargeAvgWallMs: largeTimed.medianWallMs,
    refWallMs: ref.wallMs,
    adaptiveMaxProfErr: mAdap.maxProfileRmsError,
    adaptiveMaxGridRmsErr: mAdap.maxGridPointRmsError,
    fixedSmallMaxProfErr: mSmall.maxProfileRmsError,
    fixedLargeMaxProfErr: mLarge.maxProfileRmsError,
    adaptiveMaxMomErr: mAdap.maxMomentumError,
    adaptiveMaxFluxErr: mAdap.maxFluxError,
    adaptiveMaxEnergyErr: mAdap.maxEnergyError,
    envelopeVerificationStatus: mAdap.envelopeVerificationStatus,
    uncertifiedFraction: mAdap.uncertifiedFraction,
    adaptiveDiscMomRes: Math.hypot(
      adaptive.balance.discreteMomentumResidualX,
      adaptive.balance.discreteMomentumResidualZ,
    ),
    adaptiveDiscEngRes: Math.abs(adaptive.balance.discreteEnergyResidual),
    adaptiveModelRedLoss: adaptive.balance.cumModelReductionEnergyLoss,
  };

  return { adaptive, fixedSmall, fixedLarge, mAdap, mSmall, mLarge, row };
}

function buildSevenOriginalScenarios(): ScenarioDef[] {
  const baseParams: VerticalColumnParams = {
    depth: 1.0,
    viscosity: 0.01,
    density: 1000,
  };

  const standardBudget: AdaptiveBudgetSpec = {
    profileAbsTol: 5e-3,
    profileRelTol: 0.03,
    fluxAbsTol: 5e-3,
    fluxRelTol: 0.06,
    energyAbsTol: 5.0,
    energyRelTol: 0.06,
  };

  const g0 = Math.SQRT2 / (0.5 * Math.PI);
  const g6 = Math.SQRT2 / (6.5 * Math.PI);
  const hiddenC6 = 0.65;

  const forcingC6: PiecewiseConstantForcingSegment[] = [];
  for (let i = 0; i < 10; i++) {
    const t0 = i * 0.2;
    forcingC6.push({ tStart: t0, tEnd: t0 + 0.2, ax: i % 2 === 0 ? 0.32 : 0.14, az: 0.0 });
  }

  return [
    {
      caseId: 'R05-C1',
      label: 'Exact Rest',
      params: baseParams,
      initial: {
        coeffsX: [],
        coeffsZ: [],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
        preconditionNote: 'Exact zero initial state u(y,0)=v(y,0)=0',
      },
      forcing: [{ tStart: 0, tEnd: 1.0, ax: 0, az: 0 }],
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 1,
        dt: 0.05,
        budget: standardBudget,
        downRatioThreshold: 0.5,
        minDwellTime: 0.15,
        minDwellSteps: 3,
      },
    },
    {
      caseId: 'R05-C2',
      label: 'Weak Shear Decay',
      params: baseParams,
      initial: {
        coeffsX: [0.35],
        coeffsZ: [0.15],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
        preconditionNote: 'Exact single fundamental mode k=0, zero tail',
      },
      forcing: [{ tStart: 0, tEnd: 2.0, ax: 0, az: 0 }],
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 1,
        dt: 0.1,
        budget: standardBudget,
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 2,
      },
    },
    {
      caseId: 'R05-C3',
      label: 'Strong Shear Forcing Switch',
      params: baseParams,
      initial: {
        coeffsX: [0.05],
        coeffsZ: [0.0],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
        preconditionNote: 'Quiet fundamental mode start before strong oblique forcing pulse',
      },
      forcing: [
        { tStart: 0.0, tEnd: 0.4, ax: 0.0, az: 0.0 },
        { tStart: 0.4, tEnd: 1.0, ax: 0.85, az: -0.45 },
        { tStart: 1.0, tEnd: 1.6, ax: 0.0, az: 0.0 },
      ],
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 1,
        dt: 0.05,
        budget: {
          profileAbsTol: 1.2e-2,
          profileRelTol: 0.05,
          fluxAbsTol: 1.5e-2,
          fluxRelTol: 0.08,
          energyAbsTol: 15.0,
          energyRelTol: 0.08,
        },
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 4,
      },
    },
    {
      caseId: 'R05-C4',
      label: 'Hidden High Mode (No Proof)',
      params: baseParams,
      initial: {
        coeffsX: [0.4],
        coeffsZ: [0],
        tailBoundStatus: 'UNKNOWN',
        preconditionNote: 'Unknown high-mode content with identical depth mean',
      },
      refInitialOverride: {
        coeffsX: [0.4 - (g6 / g0) * hiddenC6, 0, 0, 0, 0, 0, hiddenC6],
        coeffsZ: [0],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
      },
      forcing: [{ tStart: 0, tEnd: 0.6, ax: 0, az: 0 }],
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 3,
        dt: 0.05,
        budget: standardBudget,
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 2,
      },
    },
    {
      caseId: 'R05-C5',
      label: 'Multi-Switch & Energy Guard',
      params: { depth: 1.0, viscosity: 0.04, density: 1000 },
      initial: {
        coeffsX: [0.02],
        coeffsZ: [0.0],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
        preconditionNote: 'Clean k=0 start for multi-switch & energy-guard test',
      },
      forcing: [
        { tStart: 0.0, tEnd: 0.35, ax: 1.2, az: 0.0 },
        { tStart: 0.35, tEnd: 0.95, ax: 0.0, az: 0.0 },
        { tStart: 0.95, tEnd: 1.15, ax: -1.4, az: 0.0 },
        { tStart: 1.15, tEnd: 1.95, ax: 0.0, az: 0.0 },
        { tStart: 1.95, tEnd: 2.35, ax: 1.3, az: 0.0 },
      ],
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 1,
        dt: 0.05,
        budget: {
          profileAbsTol: 0.035,
          profileRelTol: 0.08,
          fluxAbsTol: 0.06,
          fluxRelTol: 0.14,
          energyAbsTol: 60.0,
          energyRelTol: 0.14,
        },
        downRatioThreshold: 0.55,
        minDwellTime: 0.15,
        minDwellSteps: 3,
        allowCheckpointReplay: false,
      },
    },
    {
      caseId: 'R05-C6',
      label: 'Threshold Anti-Chatter',
      params: baseParams,
      initial: {
        coeffsX: [0.25],
        coeffsZ: [0.0],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
        preconditionNote: 'Near-threshold forcing oscillation to test hysteresis stability',
      },
      forcing: forcingC6,
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 1,
        dt: 0.05,
        budget: {
          profileAbsTol: 0.015,
          profileRelTol: 0.04,
          fluxAbsTol: 0.02,
          fluxRelTol: 0.08,
          energyAbsTol: 20.0,
          energyRelTol: 0.08,
        },
        downRatioThreshold: 0.5,
        minDwellTime: 0.25,
        minDwellSteps: 5,
        allowCheckpointReplay: true,
        maxReplays: 2,
      },
    },
    {
      caseId: 'R05-C7',
      label: 'Held-Out Oblique New Params',
      params: { depth: 1.6, viscosity: 0.018, density: 1025 },
      initial: {
        coeffsX: [0.18, -0.02],
        coeffsZ: [-0.12, 0.015],
        initialTailNormBound: 0,
        tailBoundStatus: 'CERTIFIED',
        preconditionNote: 'Held-out 2-mode oblique initial state',
      },
      forcing: [
        { tStart: 0.0, tEnd: 0.4, ax: 0.05, az: -0.04 },
        { tStart: 0.4, tEnd: 1.1, ax: 0.65, az: 0.55 },
        { tStart: 1.1, tEnd: 1.8, ax: -0.1, az: 0.05 },
      ],
      adaptiveConfig: {
        levels: DEFAULT_LEVELS,
        initialLevel: 3,
        dt: 0.05,
        budget: {
          profileAbsTol: 0.015,
          profileRelTol: 0.045,
          fluxAbsTol: 0.03,
          fluxRelTol: 0.09,
          energyAbsTol: 30.0,
          energyRelTol: 0.09,
        },
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 4,
        allowCheckpointReplay: true,
        maxReplays: 2,
      },
    },
  ];
}

// ============================================================================
// MAIN SUITE RUNNER
// ============================================================================

export function runHydroWitnessR05Suite(): R05ValidationReport {
  const tSuiteStart = performance.now();
  const checks: R05ValidationCheck[] = [];
  const comparisons: ModeComparisonRow[] = [];
  const scenarios = buildSevenOriginalScenarios();

  const runs: Array<ReturnType<typeof runSideBySideScenario>> = [];
  for (const sc of scenarios) {
    const r = runSideBySideScenario(sc, 'optimized');
    runs.push(r);
    comparisons.push(r.row);
  }

  // ---- OLD 7 GATES (strictly unchanged criteria, evaluated on committed trajectory) ----
  // C1
  {
    const res = runs[0];
    const passed =
      res.adaptive.targetStatus === 'RESOLVED' &&
      res.adaptive.exactLogicalRest === true &&
      res.adaptive.finalM === 1 &&
      res.adaptive.switches.length === 0 &&
      res.mAdap.maxProfileRmsError === 0 &&
      res.mAdap.maxEnergyError === 0 &&
      Number.isFinite(res.adaptive.finalEnvelope.budgetRatio) &&
      res.adaptive.finalEnvelope.budgetRatio === 0;
    checks.push({
      id: 'R05-C1-EXACT-REST',
      group: 'R05-OLD',
      passed,
      summary: `status=${res.adaptive.targetStatus}, M=${res.adaptive.finalM}, switches=${res.adaptive.switches.length}, maxProfErr=${res.mAdap.maxProfileRmsError}`,
      detail: { exactLogicalRest: res.adaptive.exactLogicalRest, modeSteps: res.adaptive.modeSteps },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // C2
  {
    const res = runs[1];
    const passed =
      res.adaptive.targetStatus === 'RESOLVED' &&
      res.adaptive.finalM === 1 &&
      res.adaptive.switches.length === 0 &&
      res.mAdap.maxProfileRmsError < 1e-14 &&
      res.row.adaptiveDiscMomRes < 1e-12 &&
      res.row.adaptiveDiscEngRes < 1e-9 &&
      res.mAdap.maxEnvelopeViolationProfile <= 1e-14;
    checks.push({
      id: 'R05-C2-WEAK-SHEAR',
      group: 'R05-OLD',
      passed,
      summary: `status=${res.adaptive.targetStatus}, M=${res.adaptive.finalM}, maxProfErr=${res.mAdap.maxProfileRmsError.toExponential(2)}, discMomRes=${res.row.adaptiveDiscMomRes.toExponential(2)}`,
      detail: {
        maxProfileRmsError: res.mAdap.maxProfileRmsError,
        discMomRes: res.row.adaptiveDiscMomRes,
        discEngRes: res.row.adaptiveDiscEngRes,
      },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // C3
  {
    const res = runs[2];
    const passed =
      res.adaptive.targetStatus === 'RESOLVED' &&
      res.adaptive.acceptedUpgrades >= 1 &&
      res.mAdap.maxProfileRmsError < 0.25 * res.mSmall.maxProfileRmsError &&
      res.mAdap.maxEnvelopeViolationProfile <= 1e-12 &&
      res.mAdap.maxEnvelopeViolationEnergy <= 1e-9 &&
      res.row.adaptiveDiscMomRes < 1e-11 &&
      res.row.adaptiveDiscEngRes < 1e-8 &&
      Math.hypot(
        res.adaptive.balance.cumMissingBasisForcingX,
        res.adaptive.balance.cumMissingBasisForcingZ,
      ) > 0;
    checks.push({
      id: 'R05-C3-STRONG-SHEAR-FORCING-SWITCH',
      group: 'R05-OLD',
      passed,
      summary: `status=${res.adaptive.targetStatus}, upgrades=${res.adaptive.acceptedUpgrades}, maxProfErr=${res.mAdap.maxProfileRmsError.toExponential(2)} vs M1=${res.mSmall.maxProfileRmsError.toExponential(2)}`,
      detail: {
        acceptedUpgrades: res.adaptive.acceptedUpgrades,
        adaptiveMaxProfErr: res.mAdap.maxProfileRmsError,
        fixedSmallMaxProfErr: res.mSmall.maxProfileRmsError,
      },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // C4
  {
    const res = runs[3];
    const passed =
      res.adaptive.targetStatus === 'UNAUFGELÖST' &&
      res.adaptive.acceptedDowngrades === 0 &&
      res.adaptive.finalM === 9 &&
      res.adaptive.finalEnvelope.boundStatus === 'UNKNOWN';
    checks.push({
      id: 'R05-C4-HIDDEN-HIGH-MODE-NO-PROOF',
      group: 'R05-OLD',
      passed,
      summary: `status=${res.adaptive.targetStatus}, finalM=${res.adaptive.finalM}, downgrades=${res.adaptive.acceptedDowngrades}, envStatus=${res.mAdap.envelopeVerificationStatus}`,
      detail: {
        targetStatus: res.adaptive.targetStatus,
        envelopeVerificationStatus: res.mAdap.envelopeVerificationStatus,
        uncertifiedFraction: res.mAdap.uncertifiedFraction,
      },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // C5
  {
    const res = runs[4];
    const maxAcceptedMomJump = res.adaptive.switches
      .filter((s) => s.status === 'ACCEPTED_UPGRADE' || s.status === 'ACCEPTED_DOWNGRADE')
      .reduce((acc, s) => Math.max(acc, Math.hypot(s.deltaMomentumX, s.deltaMomentumZ)), 0);
    const maxAcceptedEnergyJump = res.adaptive.switches
      .filter((s) => s.status === 'ACCEPTED_UPGRADE' || s.status === 'ACCEPTED_DOWNGRADE')
      .reduce((acc, s) => Math.max(acc, s.deltaKineticEnergy), -Infinity);
    const passed =
      res.adaptive.targetStatus === 'RESOLVED' &&
      res.adaptive.acceptedUpgrades >= 2 &&
      res.adaptive.acceptedDowngrades >= 1 &&
      res.adaptive.rejectedEnergyIncreases >= 1 &&
      maxAcceptedMomJump < 1e-13 &&
      maxAcceptedEnergyJump <= 1e-14 &&
      res.adaptive.balance.cumModelReductionEnergyLoss > 0 &&
      res.row.adaptiveDiscMomRes < 1e-11 &&
      res.row.adaptiveDiscEngRes < 1e-7 &&
      res.mAdap.maxEnvelopeViolationProfile <= 1e-12;
    checks.push({
      id: 'R05-C5-MULTI-SWITCH-AND-REJECTED-ENERGY',
      group: 'R05-OLD',
      passed,
      summary: `up=${res.adaptive.acceptedUpgrades}, down=${res.adaptive.acceptedDowngrades}, rejEnergy=${res.adaptive.rejectedEnergyIncreases}, redLoss=${res.adaptive.balance.cumModelReductionEnergyLoss.toExponential(2)} J/m², maxMomJump=${maxAcceptedMomJump.toExponential(1)}`,
      detail: {
        acceptedUpgrades: res.adaptive.acceptedUpgrades,
        acceptedDowngrades: res.adaptive.acceptedDowngrades,
        rejectedEnergyIncreases: res.adaptive.rejectedEnergyIncreases,
        cumModelReductionEnergyLoss: res.adaptive.balance.cumModelReductionEnergyLoss,
      },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // C6
  {
    const res = runs[5];
    const acceptedTotal = res.adaptive.acceptedUpgrades + res.adaptive.acceptedDowngrades;
    const passed =
      res.adaptive.targetStatus === 'RESOLVED' &&
      res.adaptive.acceptedUpgrades >= 1 &&
      acceptedTotal <= 4 &&
      res.mAdap.maxEnvelopeViolationProfile <= 1e-12 &&
      res.row.adaptiveDiscMomRes < 1e-11 &&
      res.row.adaptiveDiscEngRes < 1e-8;
    checks.push({
      id: 'R05-C6-THRESHOLD-CHATTER-HYSTERESIS',
      group: 'R05-OLD',
      passed,
      summary: `status=${res.adaptive.targetStatus}, committedSwitches=${acceptedTotal} over ${res.adaptive.steps} steps (offlineReplays=${res.adaptive.replayCount}), finalM=${res.adaptive.finalM}`,
      detail: {
        committedSwitches: acceptedTotal,
        abortedAttempts: res.adaptive.abortedAttempts.length,
        isOfflineReplayFromT0: res.adaptive.isOfflineReplayFromT0,
        finalM: res.adaptive.finalM,
      },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // C7
  {
    const res = runs[6];
    const passed =
      res.adaptive.targetStatus === 'RESOLVED' &&
      res.adaptive.acceptedUpgrades + res.adaptive.acceptedDowngrades >= 1 &&
      res.mAdap.maxProfileRmsError < 0.5 * res.mSmall.maxProfileRmsError &&
      res.mAdap.maxEnvelopeViolationProfile <= 1e-12 &&
      res.mAdap.maxEnvelopeViolationEnergy <= 1e-8 &&
      res.row.adaptiveDiscMomRes < 1e-11 &&
      res.row.adaptiveDiscEngRes < 1e-7;
    checks.push({
      id: 'R05-C7-HELDOUT-NEW-PARAMS',
      group: 'R05-OLD',
      passed,
      summary: `status=${res.adaptive.targetStatus}, committedSwitches=${res.adaptive.acceptedUpgrades + res.adaptive.acceptedDowngrades} (offlineReplays=${res.adaptive.replayCount}), maxProfErr=${res.mAdap.maxProfileRmsError.toExponential(2)}`,
      detail: {
        committedSwitches: res.adaptive.acceptedUpgrades + res.adaptive.acceptedDowngrades,
        abortedAttempts: res.adaptive.abortedAttempts.length,
        isOfflineReplayFromT0: res.adaptive.isOfflineReplayFromT0,
      },
      sampleSwitches: res.adaptive.switches,
    });
  }

  // ==========================================================================
  // NEW R0.5a CHECK 8: Strict 4-Envelope + ε_ref + Committed Trajectory Audit
  // ==========================================================================
  {
    const certifiedIndices = [0, 1, 2, 4, 5, 6]; // C1, C2, C3, C5, C6, C7
    const allValid = runs.every(
      (r) => r.mAdap.comparisonStatus === 'VALID' && r.adaptive.committedTrajectoryComplete,
    );
    const allCertVerified = certifiedIndices.every(
      (idx) =>
        runs[idx].mAdap.envelopeVerificationStatus === 'VERIFIED' &&
        runs[idx].mAdap.uncertifiedSampleCount === 0,
    );
    const c4UncertHonest =
      runs[3].mAdap.envelopeVerificationStatus === 'UNBESTIMMT' &&
      runs[3].mAdap.uncertifiedFraction === 1;
    const allCommittedTagged = runs.every((r) =>
      r.adaptive.switches.every(
        (sw) => sw.committed === true && sw.attemptId === r.adaptive.committedAttemptId,
      ),
    );
    const allAbortedTagged = runs.every((r) =>
      r.adaptive.abortedAttempts.every(
        (ab) => ab.attemptId < r.adaptive.committedAttemptId && ab.switches.every((sw) => !sw.committed),
      ),
    );

    const passed =
      allValid && allCertVerified && c4UncertHonest && allCommittedTagged && allAbortedTagged;
    checks.push({
      id: 'R05A-STRICT-4ENVELOPE-AUDIT',
      group: 'R05A-NEW',
      passed,
      summary: `valid=${allValid}, 4envVerified(6/6)=${allCertVerified}, C4=UNBESTIMMT(${c4UncertHonest}), attemptIsolation=${allCommittedTagged && allAbortedTagged}`,
      detail: {
        statuses: runs.map((r, i) => ({
          caseId: scenarios[i].caseId,
          comp: r.mAdap.comparisonStatus,
          env: r.mAdap.envelopeVerificationStatus,
          uncertFrac: r.mAdap.uncertifiedFraction,
          aborted: r.adaptive.abortedAttempts.length,
        })),
      },
      sampleSwitches: [],
    });
  }

  // ==========================================================================
  // NEW R0.5a CHECK 9: Deterministic Negative Controls (N1..N6)
  // ==========================================================================
  {
    const baseSc = scenarios[2]; // C3
    const ySample = makeCellCenterGrid(baseSc.params.depth, 64);
    const refC3 = evaluateIndependentAnalyticalReference(
      baseSc.params,
      baseSc.initial,
      baseSc.forcing,
      baseSc.adaptiveConfig.dt,
      ySample,
      128,
    );
    const cleanRun = runs[2].adaptive;

    // N1: Truncated, empty, shifted-timestamp, and NaN time series MUST return INVALID
    const truncRun: AdaptiveColumnRunResult = {
      ...cleanRun,
      samples: cleanRun.samples.slice(0, cleanRun.samples.length - 3),
    };
    const emptyRun: AdaptiveColumnRunResult = { ...cleanRun, samples: [] };
    const shiftedSamples = cleanRun.samples.map((s, idx) =>
      idx === 5 ? { ...s, time: s.time + 0.01 } : s,
    );
    const shiftedRun: AdaptiveColumnRunResult = { ...cleanRun, samples: shiftedSamples };
    const nanSamples = cleanRun.samples.map((s, idx) => {
      if (idx !== 4) return s;
      const badProf = Float64Array.from(s.uProfile);
      badProf[3] = NaN;
      return { ...s, uProfile: badProf };
    });
    const nanRun: AdaptiveColumnRunResult = { ...cleanRun, samples: nanSamples };

    const mTrunc = compareTimeSeriesAgainstReference(truncRun, refC3, baseSc.params);
    const mEmpty = compareTimeSeriesAgainstReference(emptyRun, refC3, baseSc.params);
    const mShift = compareTimeSeriesAgainstReference(shiftedRun, refC3, baseSc.params);
    const mNan = compareTimeSeriesAgainstReference(nanRun, refC3, baseSc.params);
    const n1Pass =
      mTrunc.comparisonStatus === 'INVALID' &&
      mEmpty.comparisonStatus === 'INVALID' &&
      mShift.comparisonStatus === 'INVALID' &&
      mNan.comparisonStatus === 'INVALID';

    // N2: Missing envelope coverage & overlapping ε_ref MUST report UNBESTIMMT (never VERIFIED)
    const partialUncertSamples = cleanRun.samples.map((s, idx) =>
      idx === 6
        ? { ...s, envelope: { ...s.envelope, boundStatus: 'ESTIMATED' as const } }
        : s,
    );
    const mPartialUncert = compareTimeSeriesAgainstReference(
      { ...cleanRun, samples: partialUncertSamples },
      refC3,
      baseSc.params,
    );
    const overlapRef = {
      ...refC3,
      samples: refC3.samples.map((r, idx) =>
        idx === 10 ? { ...r, refTailBound: 0.5 } : r,
      ),
    };
    const mOverlap = compareTimeSeriesAgainstReference(cleanRun, overlapRef, baseSc.params);
    const n2Pass =
      mPartialUncert.envelopeVerificationStatus === 'UNBESTIMMT' &&
      mPartialUncert.uncertifiedSampleCount === 1 &&
      mOverlap.envelopeVerificationStatus === 'UNBESTIMMT';

    // N3: Deliberately oversized momentum & flux errors MUST report VIOLATED
    const badMomSamples = cleanRun.samples.map((s, idx) =>
      idx === 8 ? { ...s, observables: { ...s.observables, uBar: s.observables.uBar + 0.25 } } : s,
    );
    const mBadMom = compareTimeSeriesAgainstReference(
      { ...cleanRun, samples: badMomSamples },
      refC3,
      baseSc.params,
    );
    const badFluxSamples = cleanRun.samples.map((s, idx) =>
      idx === 8
        ? { ...s, observables: { ...s.observables, fluxXZ: s.observables.fluxXZ + 0.5 } }
        : s,
    );
    const mBadFlux = compareTimeSeriesAgainstReference(
      { ...cleanRun, samples: badFluxSamples },
      refC3,
      baseSc.params,
    );
    const n3Pass =
      mBadMom.envelopeVerificationStatus === 'VIOLATED' &&
      mBadFlux.envelopeVerificationStatus === 'VIOLATED';

    // N4: Mid-step budget violation during zero-crossing forcing reversal (endpoints have large |U_M|,
    //     midpoint crosses 0 so relative tolerance shrinks to profileAbsTol mid-step!)
    const revParams: VerticalColumnParams = { depth: 1.0, viscosity: 0.005, density: 1000 };
    const revInit: AnalyticalModalInitialSpec = {
      coeffsX: [0.4],
      coeffsZ: [0],
      initialTailNormBound: 0,
      tailBoundStatus: 'CERTIFIED',
    };
    // Over dt=0.4s with ax=-2.2, c0 goes from +0.4 through 0 (around t≈0.2s) to ≈ -0.4!
    // At endpoints |u_M|≈0.4 => tol ≈ 0.015 + 1.5*0.4 = 0.615 (> eTail ≈ 0.35 => endRatio < 1.0);
    // at midpoint u_M crosses 0 => tol ≈ 0.015 (< eTail => intervalRatio >> 1.0)!
    const revForcing: PiecewiseConstantForcingSegment[] = [
      { tStart: 0, tEnd: 0.4, ax: -2.2, az: 0 },
    ];
    const revBudget: AdaptiveBudgetSpec = {
      profileAbsTol: 0.015,
      profileRelTol: 1.5,
      fluxAbsTol: 0.5,
      fluxRelTol: 2.0,
      energyAbsTol: 500.0,
      energyRelTol: 2.0,
    };
    const revFixedM1 = runAdaptiveVerticalColumn(
      revParams,
      revInit,
      revForcing,
      {
        levels: DEFAULT_LEVELS,
        fixedLevel: 1,
        dt: 0.4,
        budget: revBudget,
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 1,
        intervalSubdivisions: 4,
      },
      makeCellCenterGrid(revParams.depth, 32),
    );
    const revEndRatio = revFixedM1.finalEnvelope.budgetRatio;
    const revIntervalRatio = revFixedM1.finalEnvelope.intervalMaxBudgetRatio;
    const n4Pass =
      revEndRatio < 1.0 &&
      revIntervalRatio > 1.0 &&
      revFixedM1.targetStatus === 'UNAUFGELÖST';

    // N5: Replay with aborted switches MUST NOT inflate committed switch counter
    // Explicitly run C6 under r05a-scalar (which triggers 1 offline replay; r05b-signed-ledger
    // eliminates the replay on C6) so replay aborted-attempt isolation is genuinely exercised.
    const replaySc = scenarios[5];
    const replayRun = runAdaptiveVerticalColumn(
      replaySc.params,
      replaySc.initial,
      replaySc.forcing,
      { ...replaySc.adaptiveConfig, errorTrackerMode: 'r05a-scalar' },
      makeCellCenterGrid(replaySc.params.depth, 64),
    );
    const abortedSwitchTotal = replayRun.abortedAttempts.reduce(
      (sum, a) => sum + a.switches.length,
      0,
    );
    const n5Pass =
      replayRun.replayCount >= 1 &&
      replayRun.isOfflineReplayFromT0 === true &&
      replayRun.abortedAttempts.length === replayRun.replayCount &&
      abortedSwitchTotal >= 1 &&
      replayRun.totalModeStepsWithReplays > replayRun.modeSteps &&
      replayRun.switches.every((sw) => sw.committed === true && sw.attemptId === replayRun.committedAttemptId);

    // N6: Invalid configurations safely rejected
    const badConfigFns: Array<() => unknown> = [
      () =>
        runAdaptiveVerticalColumn(
          baseSc.params,
          baseSc.initial,
          baseSc.forcing,
          { ...baseSc.adaptiveConfig, dt: -0.05 },
          ySample,
        ),
      () =>
        runAdaptiveVerticalColumn(
          baseSc.params,
          baseSc.initial,
          baseSc.forcing,
          {
            ...baseSc.adaptiveConfig,
            budget: { ...baseSc.adaptiveConfig.budget, profileAbsTol: 0 },
          },
          ySample,
        ),
      () =>
        runAdaptiveVerticalColumn(
          baseSc.params,
          baseSc.initial,
          baseSc.forcing,
          { ...baseSc.adaptiveConfig, downRatioThreshold: 1.5 },
          ySample,
        ),
      () =>
        runAdaptiveVerticalColumn(
          baseSc.params,
          { ...baseSc.initial, coeffsX: [NaN] },
          baseSc.forcing,
          baseSc.adaptiveConfig,
          ySample,
        ),
      () =>
        runAdaptiveVerticalColumn(
          baseSc.params,
          baseSc.initial,
          baseSc.forcing,
          baseSc.adaptiveConfig,
          new Float64Array(0),
        ),
      () =>
        runAdaptiveVerticalColumn(
          baseSc.params,
          baseSc.initial,
          [
            { tStart: 0, tEnd: 0.5, ax: 0, az: 0 },
            { tStart: 0.6, tEnd: 1.0, ax: 0, az: 0 }, // gap!
          ],
          baseSc.adaptiveConfig,
          ySample,
        ),
    ];
    let rejectedCount = 0;
    for (const fn of badConfigFns) {
      try {
        fn();
      } catch {
        rejectedCount++;
      }
    }
    const n6Pass = rejectedCount === badConfigFns.length;

    const passed = n1Pass && n2Pass && n3Pass && n4Pass && n5Pass && n6Pass;
    checks.push({
      id: 'R05A-NEGATIVE-CONTROLS',
      group: 'R05A-NEW',
      passed,
      summary: `N1(badSeries)=${n1Pass}, N2(uncert/overlap)=${n2Pass}, N3(mom/fluxViol)=${n3Pass}, N4(midStepRev end=${revEndRatio.toFixed(2)} int=${revIntervalRatio.toFixed(2)})=${n4Pass}, N5(replayIsol)=${n5Pass}, N6(badCfg=${rejectedCount}/${badConfigFns.length})=${n6Pass}`,
      detail: {
        n1Pass,
        n2Pass,
        n3Pass,
        n4Pass,
        revEndRatio,
        revIntervalRatio,
        n5Pass,
        n6Pass,
        rejectedCount,
      },
      sampleSwitches: [],
    });
  }

  // ==========================================================================
  // NEW R0.5a CHECK 10: Interleaved A/B Benchmark (Unoptimized vs Optimized)
  // ==========================================================================
  const optimizationAB: OptimizationABRow[] = [];
  {
    const AB_WARMUP = 2;
    const AB_PAIRS = 9;
    let allEquivalent = true;

    for (const sc of scenarios) {
      const ySample = makeCellCenterGrid(sc.params.depth, 64);
      const cfgUnopt: AdaptiveControllerConfig = {
        ...sc.adaptiveConfig,
        optimizationMode: 'unoptimized',
      };
      const cfgOpt: AdaptiveControllerConfig = {
        ...sc.adaptiveConfig,
        optimizationMode: 'optimized',
      };

      // Warm-up both
      for (let w = 0; w < AB_WARMUP; w++) {
        runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgUnopt, ySample);
        runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgOpt, ySample);
      }

      const timesUnopt: number[] = [];
      const timesOpt: number[] = [];
      let resUnopt!: AdaptiveColumnRunResult;
      let resOpt!: AdaptiveColumnRunResult;

      // Interleaved AB / BA execution to eliminate ordering/JIT bias
      for (let r = 0; r < AB_PAIRS; r++) {
        if (r % 2 === 0) {
          const t0 = performance.now();
          resUnopt = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgUnopt, ySample);
          timesUnopt.push(performance.now() - t0);

          const t1 = performance.now();
          resOpt = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgOpt, ySample);
          timesOpt.push(performance.now() - t1);
        } else {
          const t1 = performance.now();
          resOpt = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgOpt, ySample);
          timesOpt.push(performance.now() - t1);

          const t0 = performance.now();
          resUnopt = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgUnopt, ySample);
          timesUnopt.push(performance.now() - t0);
        }
      }

      // Verify identical physics, switches, status, balances, and final profile within 1e-13
      let maxStateDiff = 0;
      const lastU = resUnopt.samples[resUnopt.samples.length - 1];
      const lastO = resOpt.samples[resOpt.samples.length - 1];
      for (let i = 0; i < lastU.uProfile.length; i++) {
        const du = Math.abs(lastU.uProfile[i] - lastO.uProfile[i]);
        const dv = Math.abs(lastU.vProfile[i] - lastO.vProfile[i]);
        if (du > maxStateDiff) maxStateDiff = du;
        if (dv > maxStateDiff) maxStateDiff = dv;
      }
      const exactSwitchAndStatusMatch =
        resUnopt.targetStatus === resOpt.targetStatus &&
        resUnopt.finalM === resOpt.finalM &&
        resUnopt.acceptedUpgrades === resOpt.acceptedUpgrades &&
        resUnopt.acceptedDowngrades === resOpt.acceptedDowngrades &&
        resUnopt.rejectedEnergyIncreases === resOpt.rejectedEnergyIncreases &&
        resUnopt.replayCount === resOpt.replayCount &&
        resUnopt.totalModeStepsWithReplays === resOpt.totalModeStepsWithReplays &&
        maxStateDiff < 1e-13;

      if (!exactSwitchAndStatusMatch) allEquivalent = false;

      const uMed = median(timesUnopt);
      const oMed = median(timesOpt);
      optimizationAB.push({
        caseId: sc.caseId,
        unoptMedianMs: uMed,
        unoptP95Ms: percentile(timesUnopt, 95),
        optMedianMs: oMed,
        optP95Ms: percentile(timesOpt, 95),
        medianRatioOptOverUnopt: oMed / uMed,
        candidateEvalsUnopt: resUnopt.candidateEvaluations,
        candidateEvalsOpt: resOpt.candidateEvaluations,
        transferEvalsUnopt: resUnopt.transferEvaluations,
        transferEvalsOpt: resOpt.transferEvaluations,
        totalModeStepsUnopt: resUnopt.totalModeStepsWithReplays,
        totalModeStepsOpt: resOpt.totalModeStepsWithReplays,
        maxStateDiff,
        exactSwitchAndStatusMatch,
      });
    }

    const sumUnoptMed = optimizationAB.reduce((s, r) => s + r.unoptMedianMs, 0);
    const sumOptMed = optimizationAB.reduce((s, r) => s + r.optMedianMs, 0);
    const realSpeedupFactor = sumUnoptMed / sumOptMed;

    checks.push({
      id: 'R05A-OPTIMIZATION-AB-BENCHMARK',
      group: 'R05A-NEW',
      passed: allEquivalent && sumOptMed < sumUnoptMed,
      summary: `equiv=${allEquivalent}, sumMedian unopt=${sumUnoptMed.toFixed(2)}ms -> opt=${sumOptMed.toFixed(2)}ms (${realSpeedupFactor.toFixed(2)}x real wall speedup across all 7 cases)`,
      detail: {
        allEquivalent,
        sumUnoptMed,
        sumOptMed,
        realSpeedupFactor,
      },
      sampleSwitches: [],
    });
  }

  // ==========================================================================
  // NEW R0.5b CHECK 11: Interleaved A/B Baseline (R0.5a scalar) vs R0.5b Ledger vs Fixed M=9
  // ==========================================================================
  const ledgerBaselineAB: LedgerBaselineABRow[] = [];
  {
    const AB_WARMUP = 2;
    const AB_PAIRS = 9;
    let allValidAndVerified = true;
    let anyDefiniteViolation = false;
    let c5R05aStatus = '';
    let c5R05bStatus = '';
    let c5R05bReplays = -1;

    for (const sc of scenarios) {
      const ySample = makeCellCenterGrid(sc.params.depth, 64);
      const ref = evaluateIndependentAnalyticalReference(
        sc.params,
        sc.refInitialOverride ?? sc.initial,
        sc.forcing,
        sc.adaptiveConfig.dt,
        ySample,
        128,
      );
      const cfgR05a: AdaptiveControllerConfig = {
        ...sc.adaptiveConfig,
        optimizationMode: 'optimized',
        errorTrackerMode: 'r05a-scalar' as ErrorTrackerMode,
      };
      const cfgR05b: AdaptiveControllerConfig = {
        ...sc.adaptiveConfig,
        optimizationMode: 'optimized',
        errorTrackerMode: 'r05b-signed-ledger' as ErrorTrackerMode,
      };
      const cfgFixedM9: AdaptiveControllerConfig = {
        ...sc.adaptiveConfig,
        optimizationMode: 'optimized',
        errorTrackerMode: 'r05b-signed-ledger' as ErrorTrackerMode,
        fixedLevel: sc.largeM ?? 9,
      };

      for (let w = 0; w < AB_WARMUP; w++) {
        runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgR05a, ySample);
        runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgR05b, ySample);
        runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgFixedM9, ySample);
      }

      const timesA: number[] = [];
      const timesB: number[] = [];
      const timesF: number[] = [];
      let resA!: AdaptiveColumnRunResult;
      let resB!: AdaptiveColumnRunResult;
      let resF!: AdaptiveColumnRunResult;

      // Rotated 3-way interleaving across 9 rounds to neutralize JIT/ordering bias
      for (let r = 0; r < AB_PAIRS; r++) {
        const order = r % 3;
        const runA = () => {
          const t0 = performance.now();
          resA = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgR05a, ySample);
          timesA.push(performance.now() - t0);
        };
        const runB = () => {
          const t0 = performance.now();
          resB = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgR05b, ySample);
          timesB.push(performance.now() - t0);
        };
        const runF = () => {
          const t0 = performance.now();
          resF = runAdaptiveVerticalColumn(sc.params, sc.initial, sc.forcing, cfgFixedM9, ySample);
          timesF.push(performance.now() - t0);
        };
        if (order === 0) {
          runA();
          runB();
          runF();
        } else if (order === 1) {
          runB();
          runF();
          runA();
        } else {
          runF();
          runA();
          runB();
        }
      }

      const mA = compareTimeSeriesAgainstReference(resA, ref, sc.params);
      const mB = compareTimeSeriesAgainstReference(resB, ref, sc.params);
      const expectCertified = sc.caseId !== 'R05-C4';
      const expectedEnv = expectCertified ? 'VERIFIED' : 'UNBESTIMMT';
      if (
        mA.comparisonStatus !== 'VALID' ||
        mB.comparisonStatus !== 'VALID' ||
        mA.envelopeVerificationStatus !== expectedEnv ||
        mB.envelopeVerificationStatus !== expectedEnv
      ) {
        allValidAndVerified = false;
      }
      if (mA.definiteEnvelopeViolation > 0 || mB.definiteEnvelopeViolation > 0) {
        anyDefiniteViolation = true;
      }
      if (sc.caseId === 'R05-C5') {
        c5R05aStatus = resA.targetStatus;
        c5R05bStatus = resB.targetStatus;
        c5R05bReplays = resB.replayCount;
      }

      ledgerBaselineAB.push({
        caseId: sc.caseId,
        r05aStatus: resA.targetStatus,
        r05bStatus: resB.targetStatus,
        fixedM9Status: resF.targetStatus,
        r05aMedianMs: median(timesA),
        r05aP95Ms: percentile(timesA, 95),
        r05bMedianMs: median(timesB),
        r05bP95Ms: percentile(timesB, 95),
        fixedM9MedianMs: median(timesF),
        fixedM9P95Ms: percentile(timesF, 95),
        r05aModeStepsCommitted: resA.modeSteps,
        r05aModeStepsTotal: resA.totalModeStepsWithReplays,
        r05bModeStepsCommitted: resB.modeSteps,
        r05bModeStepsTotal: resB.totalModeStepsWithReplays,
        fixedM9ModeSteps: resF.totalModeStepsWithReplays,
        r05aReplays: resA.replayCount,
        r05bReplays: resB.replayCount,
        r05aSwitchesCommitted: resA.acceptedUpgrades + resA.acceptedDowngrades,
        r05bSwitchesCommitted: resB.acceptedUpgrades + resB.acceptedDowngrades,
        r05bLedgerOps: resB.ledgerOperations,
        r05bLedgerMemoryBytes: resB.ledgerMemoryBytes,
        r05aMaxProfErr: mA.maxProfileRmsError,
        r05bMaxProfErr: mB.maxProfileRmsError,
        r05aMaxIntervalBudgetRatio: resA.maxIntervalBudgetRatio,
        r05bMaxIntervalBudgetRatio: resB.maxIntervalBudgetRatio,
        r05aEnvelopeStatus: mA.envelopeVerificationStatus,
        r05bEnvelopeStatus: mB.envelopeVerificationStatus,
      });
    }

    const sumR05aMed = ledgerBaselineAB.reduce((s, r) => s + r.r05aMedianMs, 0);
    const sumR05bMed = ledgerBaselineAB.reduce((s, r) => s + r.r05bMedianMs, 0);
    const sumM9Med = ledgerBaselineAB.reduce((s, r) => s + r.fixedM9MedianMs, 0);
    const sumR05aSteps = ledgerBaselineAB.reduce((s, r) => s + r.r05aModeStepsTotal, 0);
    const sumR05bSteps = ledgerBaselineAB.reduce((s, r) => s + r.r05bModeStepsTotal, 0);
    const sumM9Steps = ledgerBaselineAB.reduce((s, r) => s + r.fixedM9ModeSteps, 0);

    const passed = allValidAndVerified && !anyDefiniteViolation;
    checks.push({
      id: 'R05B-BASELINE-VS-LEDGER-AB',
      group: 'R05B-NEW',
      passed,
      summary: `all4EnvValid=${allValidAndVerified}, defViol=${anyDefiniteViolation}, C5(r05a=${c5R05aStatus}, r05b=${c5R05bStatus}, replays=${c5R05bReplays}), sumMed r05a=${sumR05aMed.toFixed(2)}ms / r05b=${sumR05bMed.toFixed(2)}ms / M9=${sumM9Med.toFixed(2)}ms, totalModeSteps ${sumR05aSteps}/${sumR05bSteps}/${sumM9Steps}`,
      detail: {
        allValidAndVerified,
        anyDefiniteViolation,
        c5R05aStatus,
        c5R05bStatus,
        c5R05bReplays,
        sumR05aMed,
        sumR05bMed,
        sumM9Med,
        sumR05aSteps,
        sumR05bSteps,
        sumM9Steps,
      },
      sampleSwitches: [],
    });
  }

  // ==========================================================================
  // NEW R0.5b CHECK 12: R0.5b Deterministic Controls (B1..B5)
  // ==========================================================================
  {
    const c5Row = ledgerBaselineAB.find((r) => r.caseId === 'R05-C5')!;
    const c5Run = runs[4].adaptive;
    // B1: Independent analytical modal reference check on multi-switch sign-reversal (C5)
    //     with non-zero transfer correction under r05b-signed-ledger
    const b1Pass =
      c5Run.errorTrackerMode === 'r05b-signed-ledger' &&
      c5Row.r05bEnvelopeStatus === 'VERIFIED' &&
      c5Run.acceptedUpgrades >= 1 &&
      c5Run.acceptedDowngrades >= 1 &&
      c5Run.replayCount === 0 &&
      c5Row.r05bMaxIntervalBudgetRatio < c5Row.r05aMaxIntervalBudgetRatio;

    // B2: Missing/inconsistent history & hidden high mode -> UNAUFGELÖST, no false RESOLVED
    const c4Sc = scenarios[3];
    const ySampleC4 = makeCellCenterGrid(c4Sc.params.depth, 64);
    const b2Hidden = runAdaptiveVerticalColumn(
      c4Sc.params,
      c4Sc.initial,
      c4Sc.forcing,
      { ...c4Sc.adaptiveConfig, errorTrackerMode: 'r05b-signed-ledger' },
      ySampleC4,
    );
    const b2MissingHist = runAdaptiveVerticalColumn(
      c4Sc.params,
      {
        coeffsX: [0.2],
        coeffsZ: [0.0],
        tailBoundStatus: 'UNKNOWN',
        preconditionNote: 'Missing history control',
      },
      c4Sc.forcing,
      { ...c4Sc.adaptiveConfig, errorTrackerMode: 'r05b-signed-ledger' },
      ySampleC4,
    );
    const b2Pass =
      b2Hidden.targetStatus === 'UNAUFGELÖST' &&
      b2Hidden.finalEnvelope.boundStatus !== 'CERTIFIED' &&
      b2MissingHist.targetStatus === 'UNAUFGELÖST' &&
      b2MissingHist.finalEnvelope.boundStatus !== 'CERTIFIED';

    // B3: Candidate wake upgrade guard (identical depth mean + energy increase rejected;
    //     momentum-preserving energy-decreasing wake accepted; invalid input rejected)
    const wakeParams: VerticalColumnParams = { depth: 1.0, viscosity: 0.015, density: 1000 };
    const lc1Wake = buildEigenLevelConstants(1, wakeParams);
    const lc3Wake = buildEigenLevelConstants(3, wakeParams);
    const cxOld1 = new Float64Array([0.3]);
    const czOld1 = new Float64Array([0.0]);
    // (a) Energy-increasing wake with identical depth-mean (k=1 & k=2 cancel in depth mean:
    //     gamma_1 * c1 + gamma_2 * c2 = 0 -> c2 = -(5/3) * c1 => cxNew[0] unchanged, K strictly increases)
    const c1Wake = 0.06;
    const c2Wake = -(5 / 3) * c1Wake;
    const wakeEnergyInc = evaluateCandidateWakeUpgrade(
      cxOld1,
      czOld1,
      new Float64Array([0, c1Wake, c2Wake]),
      new Float64Array([0, 0, 0]),
      lc1Wake,
      lc3Wake,
      wakeParams,
    );
    // (b) Momentum-preserving, energy-decreasing wake (c1 = 0.08 compensated on k=0 -> dK < 0, dMom = 0)
    const wakeEnergyDec = evaluateCandidateWakeUpgrade(
      cxOld1,
      czOld1,
      new Float64Array([0, 0.08, 0]),
      new Float64Array([0, 0, 0]),
      lc1Wake,
      lc3Wake,
      wakeParams,
    );
    // (c) Invalid wake input (NaN / non-upgrade)
    const wakeInvalid = evaluateCandidateWakeUpgrade(
      cxOld1,
      czOld1,
      new Float64Array([0, NaN, 0]),
      new Float64Array([0, 0, 0]),
      lc1Wake,
      lc3Wake,
      wakeParams,
    );
    const b3Pass =
      wakeEnergyInc.accepted === false &&
      wakeEnergyInc.reason === 'REJECTED_WAKE_ENERGY_INCREASE' &&
      Math.abs(wakeEnergyInc.deltaMomentumX) < 1e-12 &&
      wakeEnergyInc.deltaKineticEnergy > 0 &&
      wakeEnergyDec.accepted === true &&
      wakeEnergyDec.reason === 'ACCEPTED' &&
      Math.abs(wakeEnergyDec.deltaMomentumX) < 1e-12 &&
      wakeEnergyDec.deltaKineticEnergy <= 0 &&
      wakeInvalid.accepted === false &&
      wakeInvalid.reason === 'INVALID_INPUT';

    // B4: New held-out parameter case with different reversal duration & oblique direction
    const heldOutParams: VerticalColumnParams = { depth: 1.4, viscosity: 0.012, density: 1015 };
    const heldOutInit: AnalyticalModalInitialSpec = {
      coeffsX: [0.15],
      coeffsZ: [-0.08],
      initialTailNormBound: 0,
      tailBoundStatus: 'CERTIFIED',
      preconditionNote: 'R0.5b held-out reversal case',
    };
    const heldOutForcing: PiecewiseConstantForcingSegment[] = [
      { tStart: 0.0, tEnd: 0.45, ax: 0.65, az: -0.45 },
      { tStart: 0.45, tEnd: 1.15, ax: 0.0, az: 0.0 },
      { tStart: 1.15, tEnd: 1.55, ax: -0.7, az: 0.5 },
      { tStart: 1.55, tEnd: 2.25, ax: 0.0, az: 0.0 },
    ];
    const yHeldOut = makeCellCenterGrid(heldOutParams.depth, 64);
    const heldOutCfg: AdaptiveControllerConfig = {
      levels: DEFAULT_LEVELS,
      initialLevel: 1,
      dt: 0.05,
      budget: {
        profileAbsTol: 0.03,
        profileRelTol: 0.075,
        fluxAbsTol: 0.06,
        fluxRelTol: 0.14,
        energyAbsTol: 60.0,
        energyRelTol: 0.14,
      },
      downRatioThreshold: 0.55,
      minDwellTime: 0.15,
      minDwellSteps: 3,
      allowCheckpointReplay: false,
      errorTrackerMode: 'r05b-signed-ledger',
      optimizationMode: 'optimized',
    };
    const heldOutRun = runAdaptiveVerticalColumn(
      heldOutParams,
      heldOutInit,
      heldOutForcing,
      heldOutCfg,
      yHeldOut,
    );
    const heldOutRunR05a = runAdaptiveVerticalColumn(
      heldOutParams,
      heldOutInit,
      heldOutForcing,
      { ...heldOutCfg, errorTrackerMode: 'r05a-scalar' },
      yHeldOut,
    );
    const heldOutRef = evaluateIndependentAnalyticalReference(
      heldOutParams,
      heldOutInit,
      heldOutForcing,
      heldOutCfg.dt,
      yHeldOut,
      128,
    );
    const heldOutMetrics = compareTimeSeriesAgainstReference(heldOutRun, heldOutRef, heldOutParams);
    const b4Pass =
      heldOutMetrics.comparisonStatus === 'VALID' &&
      heldOutMetrics.envelopeVerificationStatus === 'VERIFIED' &&
      heldOutRun.replayCount === 0 &&
      heldOutRun.acceptedUpgrades >= 1 &&
      (heldOutRun.targetStatus === 'RESOLVED') === (heldOutRun.maxIntervalBudgetRatio <= 1.0) &&
      heldOutRun.maxIntervalBudgetRatio < heldOutRunR05a.maxIntervalBudgetRatio;

    // B5: Technical hardening controls:
    // (5a) Exact numeric (M, dt) propagator cache: dt differing at 13th/14th digit must not collide
    const cacheParams: VerticalColumnParams = { depth: 1.0, viscosity: 0.02, density: 1000 };
    const cacheInit: AnalyticalModalInitialSpec = {
      coeffsX: [0.3, -0.04, 0.01],
      coeffsZ: [0.0, 0.0, 0.0],
      initialTailNormBound: 0,
      tailBoundStatus: 'CERTIFIED',
      preconditionNote: 'Exact (M,dt) cache collision control',
    };
    const dtA = 0.05;
    const dtB = 0.05 + 1e-13;
    const cacheForcing: PiecewiseConstantForcingSegment[] = [
      { tStart: 0.0, tEnd: dtA, ax: 0.8, az: 0.0 },
      { tStart: dtA, tEnd: dtA + dtB, ax: 0.8, az: 0.0 },
    ];
    const yCache = makeCellCenterGrid(cacheParams.depth, 32);
    const cacheOpt = runAdaptiveVerticalColumn(
      cacheParams,
      cacheInit,
      cacheForcing,
      {
        levels: DEFAULT_LEVELS,
        fixedLevel: 3,
        dt: 0.1,
        budget: scenarios[0].adaptiveConfig.budget,
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 1,
        optimizationMode: 'optimized',
      },
      yCache,
    );
    const cacheUnopt = runAdaptiveVerticalColumn(
      cacheParams,
      cacheInit,
      cacheForcing,
      {
        levels: DEFAULT_LEVELS,
        fixedLevel: 3,
        dt: 0.1,
        budget: scenarios[0].adaptiveConfig.budget,
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 1,
        optimizationMode: 'unoptimized',
      },
      yCache,
    );
    let cacheMaxDiff = 0;
    const lastCacheOpt = cacheOpt.samples[cacheOpt.samples.length - 1];
    const lastCacheUnopt = cacheUnopt.samples[cacheUnopt.samples.length - 1];
    for (let k = 0; k < lastCacheOpt.coeffsX.length; k++) {
      const d = Math.abs(lastCacheOpt.coeffsX[k] - lastCacheUnopt.coeffsX[k]);
      if (d > cacheMaxDiff) cacheMaxDiff = d;
    }
    const b5aPass = cacheMaxDiff < 1e-14;

    // (5b) Coordinate-exact ySample check: same length 64, different coordinates -> INVALID
    const sc0 = scenarios[0];
    const yRef64 = makeCellCenterGrid(sc0.params.depth, 64);
    const yShifted64 = new Float64Array(64);
    for (let j = 0; j < 64; j++) {
      yShifted64[j] = ((j + 0.35) / 64) * sc0.params.depth;
    }
    const runShifted = runAdaptiveVerticalColumn(
      sc0.params,
      sc0.initial,
      sc0.forcing,
      sc0.adaptiveConfig,
      yShifted64,
    );
    const refOrig = evaluateIndependentAnalyticalReference(
      sc0.params,
      sc0.initial,
      sc0.forcing,
      sc0.adaptiveConfig.dt,
      yRef64,
      128,
    );
    const coordMismatchMetrics = compareTimeSeriesAgainstReference(runShifted, refOrig, sc0.params);
    const b5bPass =
      coordMismatchMetrics.comparisonStatus === 'INVALID' &&
      coordMismatchMetrics.envelopeVerificationStatus === 'INVALID';

    const passed = b1Pass && b2Pass && b3Pass && b4Pass && b5aPass && b5bPass;
    checks.push({
      id: 'R05B-NEW-CONTROLS',
      group: 'R05B-NEW',
      passed,
      summary: `B1(C5ref+tighter)=${b1Pass}, B2(hidden/missing->UNAUFGELÖST)=${b2Pass}, B3(wakeGuard)=${b3Pass}, B4(heldOutRev)=${b4Pass}, B5a(dtCache diff=${cacheMaxDiff.toExponential(1)})=${b5aPass}, B5b(yCoordMismatch->INVALID)=${b5bPass}`,
      detail: {
        b1Pass,
        b2Pass,
        b3Pass,
        b4Pass,
        b5aPass,
        cacheMaxDiff,
        b5bPass,
        heldOutStatus: heldOutRun.targetStatus,
        heldOutSwitches: heldOutRun.acceptedUpgrades + heldOutRun.acceptedDowngrades,
        heldOutMaxProfErr: heldOutMetrics.maxProfileRmsError,
      },
      sampleSwitches: heldOutRun.switches.slice(0, 6),
    });
  }

  // ==========================================================================
  // NEW R0.5c CHECK 13: Unknown Initial Remainder & Numerical Hardening Counterexamples
  // ==========================================================================
  {
    const budgetLoose: AdaptiveBudgetSpec = {
      profileAbsTol: 2.0,
      profileRelTol: 0.1,
      fluxAbsTol: 5.0,
      fluxRelTol: 0.2,
      energyAbsTol: 5000.0,
      energyRelTol: 0.2,
    };

    // C1: Exact user counterexample:
    //   h=1m, nu=0.01m^2/s, known prefix k=0 (len=1), unknown initial mode k=1 with norm 1,
    //   no forcing, T=1s => exact true remainder = exp(-0.01 * (1.5*pi)^2) = 0.800862426...
    const pC1: VerticalColumnParams = { depth: 1.0, viscosity: 0.01, density: 1000 };
    const yC1 = makeCellCenterGrid(pC1.depth, 64);
    const fZero1s: PiecewiseConstantForcingSegment[] = [{ tStart: 0, tEnd: 1.0, ax: 0, az: 0 }];
    const initSolverC1: AnalyticalModalInitialSpec = {
      coeffsX: [0.0],
      coeffsZ: [0.0],
      initialTailNormBound: 1.0,
      tailBoundStatus: 'CERTIFIED',
      preconditionNote: 'R0.5c counterexample: known prefix k=0, unknown k=1 with norm 1',
    };
    // True k=1 mode ONLY in validator reference (never passed to solver)
    const initTrueC1: AnalyticalModalInitialSpec = {
      coeffsX: [0.0, 1.0],
      coeffsZ: [0.0, 0.0],
      initialTailNormBound: 0.0,
      tailBoundStatus: 'CERTIFIED',
      preconditionNote: 'Validator ground truth with k=1 norm 1',
    };
    const exactK1At1s = Math.exp(-0.01 * Math.pow(1.5 * Math.PI, 2) * 1.0);

    const runC1LedgerM9 = runAdaptiveVerticalColumn(
      pC1,
      initSolverC1,
      fZero1s,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 1,
        dt: 0.1,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 2,
        errorTrackerMode: 'r05b-signed-ledger',
      },
      yC1,
    );
    const runC1LedgerM15 = runAdaptiveVerticalColumn(
      pC1,
      initSolverC1,
      fZero1s,
      {
        levels: [1, 3, 5, 15],
        initialLevel: 1,
        dt: 0.1,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 2,
        errorTrackerMode: 'r05b-signed-ledger',
      },
      yC1,
    );
    const runC1ScalarM9 = runAdaptiveVerticalColumn(
      pC1,
      initSolverC1,
      fZero1s,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 1,
        dt: 0.1,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 2,
        errorTrackerMode: 'r05a-scalar',
      },
      yC1,
    );

    const refTrueC1 = evaluateIndependentAnalyticalReference(pC1, initTrueC1, fZero1s, 0.1, yC1, 128);
    const refUnknown64 = evaluateIndependentAnalyticalReference(pC1, initSolverC1, fZero1s, 0.1, yC1, 64);
    const refUnknown128 = evaluateIndependentAnalyticalReference(pC1, initSolverC1, fZero1s, 0.1, yC1, 128);

    const mC1Ledger = compareTimeSeriesAgainstReference(runC1LedgerM9, refTrueC1, pC1);
    const mC1Scalar = compareTimeSeriesAgainstReference(runC1ScalarM9, refTrueC1, pC1);
    const mC1UnknownRef = compareTimeSeriesAgainstReference(runC1LedgerM9, refUnknown128, pC1);

    const boundC1M9 = runC1LedgerM9.finalEnvelope.profileErrorBound;
    const boundC1M15 = runC1LedgerM15.finalEnvelope.profileErrorBound;
    const boundC1Scalar = runC1ScalarM9.finalEnvelope.profileErrorBound;
    const refUnkBound64 = refUnknown64.referenceTruncationBound;
    const refUnkBound128 = refUnknown128.referenceTruncationBound;

    const c1Pass =
      boundC1M9 >= exactK1At1s &&
      boundC1M9 < exactK1At1s * 1.001 &&
      Math.abs(boundC1M9 - boundC1M15) < 1e-12 &&
      boundC1Scalar >= exactK1At1s &&
      refUnkBound64 >= exactK1At1s &&
      Math.abs(refUnkBound64 - refUnkBound128) < 1e-12 &&
      mC1Ledger.comparisonStatus === 'VALID' &&
      mC1Ledger.envelopeVerificationStatus === 'VERIFIED' &&
      mC1Scalar.comparisonStatus === 'VALID' &&
      mC1Scalar.envelopeVerificationStatus === 'VERIFIED' &&
      mC1UnknownRef.envelopeVerificationStatus === 'UNBESTIMMT';

    // C2: Asymmetric known prefix lengths (x len=3, z len=1), unknown mode in v at k=1
    const initSolverC2: AnalyticalModalInitialSpec = {
      coeffsX: [0.2, 0.05, 0.01],
      coeffsZ: [0.1],
      initialTailNormBound: 0.6,
      tailBoundStatus: 'CERTIFIED',
      preconditionNote: 'Asymmetric known prefix: x knows 0..2, z knows only 0',
    };
    const initTrueC2: AnalyticalModalInitialSpec = {
      coeffsX: [0.2, 0.05, 0.01],
      coeffsZ: [0.1, 0.6, 0.0],
      initialTailNormBound: 0.0,
      tailBoundStatus: 'CERTIFIED',
    };
    const runC2Ledger = runAdaptiveVerticalColumn(
      pC1,
      initSolverC2,
      fZero1s,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 3,
        dt: 0.1,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 2,
        errorTrackerMode: 'r05b-signed-ledger',
      },
      yC1,
    );
    const runC2Scalar = runAdaptiveVerticalColumn(
      pC1,
      initSolverC2,
      fZero1s,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 3,
        dt: 0.1,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.2,
        minDwellSteps: 2,
        errorTrackerMode: 'r05a-scalar',
      },
      yC1,
    );
    const refTrueC2 = evaluateIndependentAnalyticalReference(pC1, initTrueC2, fZero1s, 0.1, yC1, 128);
    const mC2Ledger = compareTimeSeriesAgainstReference(runC2Ledger, refTrueC2, pC1);
    const mC2Scalar = compareTimeSeriesAgainstReference(runC2Scalar, refTrueC2, pC1);
    const expectedC2MinUnk = 0.6 * exactK1At1s;
    const c2Pass =
      (runC2Ledger.finalEnvelope.eUnknownInitial ?? 0) >= expectedC2MinUnk &&
      (runC2Scalar.finalEnvelope.eUnknownInitial ?? 0) >= expectedC2MinUnk &&
      mC2Ledger.envelopeVerificationStatus === 'VERIFIED' &&
      mC2Scalar.envelopeVerificationStatus === 'VERIFIED';

    // C3: Unknown mode beyond Mmax=9 (k=10) with active forcing & accepted switches/transfers:
    //     unknown initial remainder must decay strictly at mu_10 (invariant under switches/Mmax)
    const zeros10 = new Array<number>(10).fill(0);
    const initSolverC3: AnalyticalModalInitialSpec = {
      coeffsX: [0.25, ...zeros10.slice(1)],
      coeffsZ: [...zeros10],
      knownPrefixLengthX: 10,
      knownPrefixLengthZ: 10,
      unknownTailMinMode: 10,
      initialTailNormBound: 0.4,
      tailBoundStatus: 'CERTIFIED',
      preconditionNote: 'Unknown mode strictly beyond Mmax=9 at k>=10',
    };
    const initTrueC3: AnalyticalModalInitialSpec = {
      coeffsX: [0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.4],
      coeffsZ: new Array<number>(11).fill(0),
      initialTailNormBound: 0,
      tailBoundStatus: 'CERTIFIED',
    };
    const fC3: PiecewiseConstantForcingSegment[] = [
      { tStart: 0.0, tEnd: 0.35, ax: 1.0, az: 0.0 },
      { tStart: 0.35, tEnd: 0.9, ax: 0.0, az: 0.0 },
    ];
    const runC3M9 = runAdaptiveVerticalColumn(
      pC1,
      initSolverC3,
      fC3,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 1,
        dt: 0.05,
        budget: {
          profileAbsTol: 0.5,
          profileRelTol: 0.1,
          fluxAbsTol: 1.0,
          fluxRelTol: 0.2,
          energyAbsTol: 1000.0,
          energyRelTol: 0.2,
        },
        downRatioThreshold: 0.55,
        minDwellTime: 0.15,
        minDwellSteps: 3,
        errorTrackerMode: 'r05b-signed-ledger',
      },
      yC1,
    );
    const refTrueC3 = evaluateIndependentAnalyticalReference(pC1, initTrueC3, fC3, 0.05, yC1, 128);
    const mC3 = compareTimeSeriesAgainstReference(runC3M9, refTrueC3, pC1);
    const exactK10At09 = 0.4 * Math.exp(-0.01 * Math.pow(10.5 * Math.PI, 2) * 0.9);
    const c3UnkFinal = runC3M9.finalEnvelope.eUnknownInitial ?? 0;
    const c3Pass =
      c3UnkFinal >= exactK10At09 &&
      c3UnkFinal < exactK10At09 * 1.001 &&
      mC3.comparisonStatus === 'VALID' &&
      mC3.envelopeVerificationStatus === 'VERIFIED';

    // C4: Underflow counterexample: known c_10 = 1e-200 (k=10 >= Mmax=9), zero forcing
    //     Must NEVER underflow to 0 and must NEVER be classified as exactLogicalRest
    const c10Tiny = new Array<number>(11).fill(0);
    c10Tiny[10] = 1e-200;
    const initTiny: AnalyticalModalInitialSpec = {
      coeffsX: c10Tiny,
      coeffsZ: new Array<number>(11).fill(0),
      initialTailNormBound: 0,
      tailBoundStatus: 'CERTIFIED',
    };
    const fZeroShort: PiecewiseConstantForcingSegment[] = [{ tStart: 0, tEnd: 0.05, ax: 0, az: 0 }];
    const runTinyLedger = runAdaptiveVerticalColumn(
      pC1,
      initTiny,
      fZeroShort,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 1,
        dt: 0.05,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 1,
        errorTrackerMode: 'r05b-signed-ledger',
      },
      yC1,
    );
    const runTinyScalar = runAdaptiveVerticalColumn(
      pC1,
      initTiny,
      fZeroShort,
      {
        levels: [1, 3, 5, 9],
        initialLevel: 1,
        dt: 0.05,
        budget: budgetLoose,
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 1,
        errorTrackerMode: 'r05a-scalar',
      },
      yC1,
    );
    const c4Pass =
      runTinyLedger.exactLogicalRest === false &&
      runTinyScalar.exactLogicalRest === false &&
      runTinyLedger.samples[0].envelope.profileErrorBound >= 1e-200 &&
      runTinyLedger.finalEnvelope.profileErrorBound > 0 &&
      runTinyScalar.samples[0].envelope.profileErrorBound >= 1e-200 &&
      runTinyScalar.finalEnvelope.profileErrorBound > 0;

    // C5: Signed cancellation of large opposing contributions over 200 steps:
    //     dRoundAbs must remain strictly > 0 even when signed dx cancels toward 0,
    //     and all 4 envelopes must remain VERIFIED across all 200 steps.
    const fCancel: PiecewiseConstantForcingSegment[] = [];
    const nCancelPairs = 100; // 200 steps total
    for (let i = 0; i < nCancelPairs; i++) {
      const t0 = i * 0.02;
      fCancel.push({ tStart: t0, tEnd: t0 + 0.01, ax: 1e5, az: 0 });
      fCancel.push({ tStart: t0 + 0.01, tEnd: t0 + 0.02, ax: -1e5, az: 0 });
    }
    const initCancel: AnalyticalModalInitialSpec = {
      coeffsX: [0],
      coeffsZ: [0],
      initialTailNormBound: 0,
      tailBoundStatus: 'CERTIFIED',
    };
    const runCancel = runAdaptiveVerticalColumn(
      pC1,
      initCancel,
      fCancel,
      {
        levels: [1, 3, 5, 9],
        fixedLevel: 1,
        dt: 0.01,
        budget: {
          profileAbsTol: 1e6,
          profileRelTol: 0.5,
          fluxAbsTol: 1e12,
          fluxRelTol: 0.5,
          energyAbsTol: 1e15,
          energyRelTol: 0.5,
        },
        downRatioThreshold: 0.5,
        minDwellTime: 0.1,
        minDwellSteps: 1,
        errorTrackerMode: 'r05b-signed-ledger',
      },
      yC1,
    );
    const refCancel = evaluateIndependentAnalyticalReference(pC1, initCancel, fCancel, 0.01, yC1, 128);
    const mCancel = compareTimeSeriesAgainstReference(runCancel, refCancel, pC1);
    const cancelRoundAbs = runCancel.finalEnvelope.dRoundAbs ?? 0;
    const c5Pass =
      runCancel.steps === 200 &&
      cancelRoundAbs > 0 &&
      runCancel.finalEnvelope.profileErrorBound >= cancelRoundAbs &&
      mCancel.comparisonStatus === 'VALID' &&
      mCancel.envelopeVerificationStatus === 'VERIFIED';

    // C6: True exact logical rest + C5 null-tail re-check without replay
    const restRun = runs[0].adaptive;
    const c5Recheck = runs[4].adaptive;
    const c6Pass =
      restRun.exactLogicalRest === true &&
      restRun.finalEnvelope.profileErrorBound === 0 &&
      (restRun.finalEnvelope.dRoundAbs ?? 0) === 0 &&
      (restRun.finalEnvelope.eUnknownInitial ?? 0) === 0 &&
      c5Recheck.targetStatus === 'RESOLVED' &&
      c5Recheck.replayCount === 0 &&
      runs[4].mAdap.envelopeVerificationStatus === 'VERIFIED';

    const passed = c1Pass && c2Pass && c3Pass && c4Pass && c5Pass && c6Pass;
    checks.push({
      id: 'R05C-COUNTEREXAMPLES-AND-NUMERICS',
      group: 'R05C-NEW',
      passed,
      summary: `C1(unkK1=${boundC1M9.toFixed(6)}>=${exactK1At1s.toFixed(6)}, M9==M15, ref=${refUnkBound128.toFixed(6)}, unkRef=UNBESTIMMT)=${c1Pass}, C2(asymPrefix)=${c2Pass}, C3(unkK10=${c3UnkFinal.toExponential(3)})=${c3Pass}, C4(1e-200=${runTinyLedger.finalEnvelope.profileErrorBound.toExponential(2)})=${c4Pass}, C5(cancel200 dRound=${cancelRoundAbs.toExponential(2)})=${c5Pass}, C6(exactRest+C5)=${c6Pass}`,
      detail: {
        c1Pass,
        exactK1At1s,
        boundC1M9,
        boundC1M15,
        boundC1Scalar,
        refUnkBound64,
        refUnkBound128,
        mC1UnknownRefStatus: mC1UnknownRef.envelopeVerificationStatus,
        c2Pass,
        c3Pass,
        c3UnkFinal,
        exactK10At09,
        c4Pass,
        tinyLedgerFinalBound: runTinyLedger.finalEnvelope.profileErrorBound,
        tinyScalarFinalBound: runTinyScalar.finalEnvelope.profileErrorBound,
        c5Pass,
        cancelRoundAbs,
        c6Pass,
        c5Status: c5Recheck.targetStatus,
        c5MaxIntervalRatio: c5Recheck.maxIntervalBudgetRatio,
      },
      sampleSwitches: [],
    });
  }

  const old7Checks = checks.filter((c) => c.group === 'R05-OLD');
  const r05aChecks = checks.filter((c) => c.group === 'R05A-NEW');
  const r05bChecks = checks.filter((c) => c.group === 'R05B-NEW');
  const r05cChecks = checks.filter((c) => c.group === 'R05C-NEW');
  const old7PassedCount = old7Checks.filter((c) => c.passed).length;
  const r05aPassedCount = r05aChecks.filter((c) => c.passed).length;
  const r05bPassedCount = r05bChecks.filter((c) => c.passed).length;
  const r05cPassedCount = r05cChecks.filter((c) => c.passed).length;
  const passedCount = checks.filter((c) => c.passed).length;
  const totalCount = checks.length;

  const hasNonTrivialCommittedSwitchWithoutGateViolation =
    old7PassedCount === old7Checks.length &&
    r05aPassedCount === r05aChecks.length &&
    r05bPassedCount === r05bChecks.length &&
    r05cPassedCount === r05cChecks.length &&
    comparisons.some(
      (r) => r.adaptiveSwitchesAcceptedCommitted >= 1 && r.adaptiveStatus === 'RESOLVED',
    );

  return {
    passedCount,
    totalCount,
    old7PassedCount,
    r05aPassedCount,
    r05aTotalCount: r05aChecks.length,
    r05bPassedCount,
    r05bTotalCount: r05bChecks.length,
    r05cPassedCount,
    r05cTotalCount: r05cChecks.length,
    totalWallMs: performance.now() - tSuiteStart,
    benchmarkWarmupRuns: BENCHMARK_WARMUP_RUNS,
    benchmarkTimedRuns: BENCHMARK_TIMED_RUNS,
    hasNonTrivialCommittedSwitchWithoutGateViolation,
    checks,
    comparisons,
    optimizationAB,
    ledgerBaselineAB,
  };
}
