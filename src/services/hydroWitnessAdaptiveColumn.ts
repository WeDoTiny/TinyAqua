/**
 * HydroWitness R0.5a — Hardened & Benchmarked Adaptive Vertical Water-Column Demonstrator.
 *
 * Strictly isolated research module: does NOT modify R0.2b, R0.3, R0.4c,
 * productive WaterEngine, or UI.
 *
 * Physical model (constant depth h, Newtonian kinematic viscosity ν, NO turbulence):
 *   ∂u/∂t = ν ∂²u/∂y² + a_x(t),   y ∈ [0, h]
 *   ∂v/∂t = ν ∂²v/∂y² + a_z(t),   y ∈ [0, h]
 *   Bottom (y = 0):       no-slip      u(0, t) = 0,     v(0, t) = 0
 *   Free surface (y = h): stress-free  ∂u/∂y(h, t) = 0, ∂v/∂y(h, t) = 0
 *
 * Nested analytical orthonormal eigenbasis on ζ = y/h ∈ [0, 1]:
 *   ψ_k(ζ) = √2 sin(λ_k ζ),   λ_k = (k + 1/2) π,   k = 0, 1, 2, ...
 *   μ_k = ν λ_k² / h²   [1/s]
 *   γ_k = ∫_0^1 ψ_k(ζ) dζ = √2 / λ_k
 *   γ_⊥,M = √(1 - Σ_{k=0}^{M-1} γ_k²)
 *
 * R0.5a hardening additions:
 *   1. Replay attempt separation: each attempt has an attemptId; tentative/aborted replay
 *      attempts are stored separately in abortedAttempts so their switches NEVER inflate
 *      committed switch counters. Offline replay from t=0 is explicitly tagged
 *      (isOfflineReplayFromT0), while all replay steps/mode-steps/wall-time remain in total cost.
 *   2. Interval-wide continuous error & budget checks: exploits componentwise monotonicity of
 *      each modal ODE c_k(t) on constant-forcing steps (with bounded analytic sub-intervals when
 *      velocity swings across zero), plus checks at t=0 and switch moments. Relative norm
 *      reference is explicitly u_M (represented modal norm), never claimed as true PDE norm.
 *   3. Hardened reference comparison: forbids silent truncation via min(length), enforces exact
 *      timestamp/grid/finiteness alignment, computes exact orthonormal modal coefficient L2-RMS
 *      error (separately from 64-point grid RMS), checks ALL 4 envelopes (profile, both depth
 *      momenta, all 3 momentum-flux components, kinetic energy), tracks uncertified time
 *      fractions, and propagates reference truncation ε_ref consistently (VERIFIED / UNBESTIMMT /
 *      VIOLATED / INVALID).
 *   4. Strict input validation rejecting non-finite/invalid config, tolerances, dt, schedule,
 *      ySample, or coefficients.
 *   5. Optional identical-physics caching (optimizationMode: 'unoptimized' | 'optimized') for
 *      fixed-grid sin(λ_k ζ) table and (M, dt) exponential/φ propagators without mutating
 *      historical samples or removing any checks.
 */

import type {
  BoundCertificationStatus,
  ColumnObservables,
  VerticalColumnParams,
} from './hydroWitnessVerticalColumn';

// ============================================================================
// 1. NUMERICAL HELPERS (STABLE EXPONENTIALS & CONSERVATIVE ROUNDING)
// ============================================================================

const EPS_ROUND = Number.EPSILON; // 2^-52 ≈ 2.22e-16

function roundUpNonNeg(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? Infinity : NaN;
  if (x <= 0) return 0;
  return Math.max(x * (1 + 8 * EPS_ROUND), x + Number.MIN_VALUE);
}

/** Conservative upper bound on exp(-mu * dt) for mu >= 0, dt >= 0. */
function decayFactorUpper(mu: number, dt: number): number {
  if (!Number.isFinite(mu) || !Number.isFinite(dt) || mu < 0 || dt < 0) return NaN;
  const x = mu * dt;
  if (!Number.isFinite(x)) return NaN;
  if (x === 0) return 1;
  const raw = Math.exp(-x);
  return Math.min(1, Math.max(raw * (1 + 8 * EPS_ROUND), Number.MIN_VALUE));
}

/** Stable conservative upper bound on ∫_0^dt exp(-mu * s) ds = -expm1(-mu*dt)/mu. */
function decayIntegralUpper(mu: number, dt: number): number {
  if (!Number.isFinite(mu) || !Number.isFinite(dt) || mu < 0 || dt < 0) return NaN;
  if (dt === 0) return 0;
  if (mu === 0) return roundUpNonNeg(dt);
  const x = mu * dt;
  if (!Number.isFinite(x)) return roundUpNonNeg(1 / mu);
  if (x < 1e-7) return roundUpNonNeg(dt);
  const val = -Math.expm1(-x) / mu;
  if (!Number.isFinite(val) || val <= 0) return roundUpNonNeg(Math.min(dt, 1 / mu));
  return Math.min(roundUpNonNeg(dt), roundUpNonNeg(val));
}

/** Stable evaluation of φ_1(mu, dt) = (1 - exp(-mu*dt)) / mu. */
export function stablePhi1(mu: number, dt: number): number {
  if (dt === 0) return 0;
  if (mu === 0) return dt;
  const x = mu * dt;
  if (x < 1e-6) {
    return dt * (1 - x * (0.5 - x * (1 / 6 - x / 24)));
  }
  return -Math.expm1(-x) / mu;
}

/** Stable evaluation of φ_2(mu, dt) = (dt - φ_1(mu, dt)) / mu. */
export function stablePhi2(mu: number, dt: number): number {
  if (dt === 0) return 0;
  if (mu === 0) return 0.5 * dt * dt;
  const x = mu * dt;
  if (x < 1e-4) {
    return dt * dt * (0.5 - x * (1 / 6 - x * (1 / 24 - x / 120)));
  }
  return (dt - stablePhi1(mu, dt)) / mu;
}

function exactModalSqIntegral(
  c0: number,
  forcingCoeff: number,
  mu: number,
  dt: number,
  phi1Mu?: number,
  phi1TwoMu?: number,
): number {
  if (dt === 0) return 0;
  const x = mu * dt;
  if (x < 1e-3) {
    const nodes = [0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262];
    const weights = [0.1739274225687269, 0.3260725774312731, 0.3260725774312731, 0.1739274225687269];
    let sum = 0;
    for (let q = 0; q < 4; q++) {
      const s = dt * nodes[q];
      const cs = c0 * Math.exp(-mu * s) + forcingCoeff * stablePhi1(mu, s);
      sum += weights[q] * cs * cs;
    }
    return dt * sum;
  }
  const B = forcingCoeff / mu;
  const A = c0 - B;
  const i1 = phi1Mu !== undefined ? phi1Mu : stablePhi1(mu, dt);
  const i2 = phi1TwoMu !== undefined ? phi1TwoMu : stablePhi1(2 * mu, dt);
  const val = B * B * dt + 2 * A * B * i1 + A * A * i2;
  return val > 0 ? val : 0;
}

// ============================================================================
// 2. ANALYTICAL NESTED EIGENBASIS & PROPAGATOR CACHE
// ============================================================================

export type EigenLevelConstants = {
  nModes: number;
  lambda: Float64Array;
  mu: Float64Array;
  gamma: Float64Array;
  gammaSqSum: number;
  gammaPerp: number;
  muFirstOmitted: number;
  mu0: number;
};

type StepPropagatorCacheEntry = {
  dt: number;
  dec: Float64Array;
  phi1: Float64Array;
  phi2: Float64Array;
  phi1TwoMu: Float64Array;
  decMUpper: number;
  intMUpper: number;
};

type PropagatorCache = Map<number, Map<number, StepPropagatorCacheEntry>>;

function buildStepPropagator(lc: EigenLevelConstants, dt: number): StepPropagatorCacheEntry {
  const M = lc.nModes;
  const dec = new Float64Array(M);
  const phi1 = new Float64Array(M);
  const phi2 = new Float64Array(M);
  const phi1TwoMu = new Float64Array(M);
  for (let k = 0; k < M; k++) {
    const mu = lc.mu[k];
    dec[k] = Math.exp(-mu * dt);
    phi1[k] = stablePhi1(mu, dt);
    phi2[k] = stablePhi2(mu, dt);
    phi1TwoMu[k] = stablePhi1(2 * mu, dt);
  }
  return {
    dt,
    dec,
    phi1,
    phi2,
    phi1TwoMu,
    decMUpper: decayFactorUpper(lc.muFirstOmitted, dt),
    intMUpper: decayIntegralUpper(lc.muFirstOmitted, dt),
  };
}

/** Exact numeric (M, dt) lookup — no string quantization or Float64 key collisions. */
function getOrBuildPropagator(
  cache: PropagatorCache,
  lc: EigenLevelConstants,
  dt: number,
): StepPropagatorCacheEntry {
  let byDt = cache.get(lc.nModes);
  if (byDt === undefined) {
    byDt = new Map<number, StepPropagatorCacheEntry>();
    cache.set(lc.nModes, byDt);
  }
  let entry = byDt.get(dt);
  if (entry === undefined) {
    entry = buildStepPropagator(lc, dt);
    byDt.set(dt, entry);
  }
  return entry;
}

/** Overflow/underflow-safe scaled L2 norm for paired arrays (ax, az) of length len. */
function scaledPairNorm(ax: Float64Array, az: Float64Array, len: number): number {
  let acc = 0;
  for (let k = 0; k < len; k++) {
    const vx = ax[k];
    const vz = az[k];
    if (!Number.isFinite(vx) || !Number.isFinite(vz)) return NaN;
    if (vx !== 0 || vz !== 0) {
      acc = Math.hypot(acc, vx, vz);
    }
  }
  return acc;
}

/** Iterative Math.hypot L2 norm over a slice [startIdx, endIdx) — zero underflow/overflow even at 1e-300..1e+300. */
function hypotSlicePairNorm(
  arrX: ArrayLike<number>,
  arrZ: ArrayLike<number>,
  startIdx: number,
  endIdx: number,
): number {
  let acc = 0;
  for (let k = startIdx; k < endIdx; k++) {
    const ux = k < arrX.length ? arrX[k] : 0;
    const vz = k < arrZ.length ? arrZ[k] : 0;
    if (!Number.isFinite(ux) || !Number.isFinite(vz)) return NaN;
    if (ux !== 0 || vz !== 0) {
      acc = Math.hypot(acc, ux, vz);
    }
  }
  return acc;
}

/** Conservative upper-rounded product of two non-negative finite numbers that never silently underflows positive products to 0. */
function mulUpperPositive(a: number, b: number): number {
  if (!Number.isFinite(a) || !Number.isFinite(b) || a < 0 || b < 0) return NaN;
  if (a === 0 || b === 0) return 0;
  const p = a * b;
  if (!Number.isFinite(p)) return Infinity;
  return p === 0 ? Number.MIN_VALUE : roundUpNonNeg(p);
}

/** Exact analytical eigenvalue decay rate μ_k = ν * ((k + 0.5)π)^2 / h^2 for mode index k >= 0. */
export function eigenDecayRate(k: number, params: VerticalColumnParams): number {
  const lk = (k + 0.5) * Math.PI;
  return (params.viscosity * lk * lk) / (params.depth * params.depth);
}

export function buildEigenLevelConstants(
  nModes: number,
  params: VerticalColumnParams,
): EigenLevelConstants {
  const { depth: h, viscosity: nu } = params;
  const lambda = new Float64Array(nModes);
  const mu = new Float64Array(nModes);
  const gamma = new Float64Array(nModes);
  const invH2 = 1 / (h * h);

  let gammaSqSum = 0;
  for (let k = 0; k < nModes; k++) {
    const lk = (k + 0.5) * Math.PI;
    lambda[k] = lk;
    mu[k] = nu * lk * lk * invH2;
    const gk = Math.SQRT2 / lk;
    gamma[k] = gk;
    gammaSqSum += gk * gk;
  }

  let tailSum = 0;
  const mEnd = nModes + 4096;
  for (let k = mEnd - 1; k >= nModes; k--) {
    const lk = (k + 0.5) * Math.PI;
    tailSum += 2 / (lk * lk);
  }
  const remUpper = 2 / (Math.PI * Math.PI * (mEnd - 0.5));
  const tailUpper = roundUpNonNeg(tailSum + remUpper);
  const gammaPerp = roundUpNonNeg(Math.sqrt(Math.max(0, Math.min(1, tailUpper))));

  const lM = (nModes + 0.5) * Math.PI;
  const muFirstOmitted = nu * lM * lM * invH2;
  const l0 = 0.5 * Math.PI;
  const mu0 = nu * l0 * l0 * invH2;

  return {
    nModes,
    lambda,
    mu,
    gamma,
    gammaSqSum,
    gammaPerp,
    muFirstOmitted,
    mu0,
  };
}

function buildBasisSinTable(maxModes: number, ySample: Float64Array, depth: number): Float64Array {
  const ny = ySample.length;
  const table = new Float64Array(maxModes * ny);
  for (let k = 0; k < maxModes; k++) {
    const lk = (k + 0.5) * Math.PI;
    const base = k * ny;
    for (let i = 0; i < ny; i++) {
      table[base + i] = Math.SQRT2 * Math.sin(lk * (ySample[i] / depth));
    }
  }
  return table;
}

// ============================================================================
// 3. PUBLIC TYPES
// ============================================================================

export type PiecewiseConstantForcingSegment = {
  tStart: number;
  tEnd: number;
  ax: number;
  az: number;
};

export type AnalyticalModalInitialSpec = {
  coeffsX: number[];
  coeffsZ: number[];
  /** Explicit certified known prefix length for u (defaults to coeffsX.length; zero-padding is NOT proof of higher modes) */
  knownPrefixLengthX?: number;
  /** Explicit certified known prefix length for v (defaults to coeffsZ.length; zero-padding is NOT proof of higher modes) */
  knownPrefixLengthZ?: number;
  /** Certified minimum mode index k_min where initialTailNormBound may have support (defaults to min(knownPrefixX, knownPrefixZ)) */
  unknownTailMinMode?: number;
  initialTailNormBound?: number;
  tailBoundStatus: BoundCertificationStatus;
  preconditionNote?: string;
};

export type AdaptiveBudgetSpec = {
  profileAbsTol: number;
  profileRelTol: number;
  fluxAbsTol: number;
  fluxRelTol: number;
  energyAbsTol: number;
  energyRelTol: number;
};

export type OptimizationMode = 'unoptimized' | 'optimized';
export type ErrorTrackerMode = 'r05a-scalar' | 'r05b-signed-ledger';

export type AdaptiveControllerConfig = {
  levels: number[];
  initialLevel?: number;
  dt: number;
  budget: AdaptiveBudgetSpec;
  downRatioThreshold: number;
  minDwellTime: number;
  minDwellSteps: number;
  allowCheckpointReplay?: boolean;
  maxReplays?: number;
  fixedLevel?: number;
  /** Number of analytic sub-intervals per step for interval-wide budget checks (default 4, max 8) */
  intervalSubdivisions?: number;
  /** Identical-physics caching toggle for clean A/B benchmarking (default 'optimized') */
  optimizationMode?: OptimizationMode;
  /** Error-tracking model: 'r05a-scalar' baseline vs 'r05b-signed-ledger' (default 'r05b-signed-ledger') */
  errorTrackerMode?: ErrorTrackerMode;
};

export type SwitchDecisionStatus =
  | 'ACCEPTED_UPGRADE'
  | 'ACCEPTED_DOWNGRADE'
  | 'REJECTED_ENERGY_INCREASE'
  | 'REJECTED_BUDGET_EXCEEDED'
  | 'REJECTED_UNCERTIFIED_STATE'
  | 'REPLAY_TRIGGERED';

export type ModelSwitchEvent = {
  attemptId: number;
  committed: boolean;
  time: number;
  stepIndex: number;
  fromM: number;
  toM: number;
  status: SwitchDecisionStatus;
  reason: string;
  budgetRatioBefore: number;
  budgetRatioAfter: number;
  deltaMomentumX: number;
  deltaMomentumZ: number;
  deltaKineticEnergy: number;
  transferErrorNorm: number;
};

export type AbortedAttemptRecord = {
  attemptId: number;
  startM: number;
  abortTime: number;
  stepsExecuted: number;
  modeStepsExecuted: number;
  switches: ModelSwitchEvent[];
};

export type ErrorEnvelopeSnapshot = {
  boundStatus: BoundCertificationStatus;
  eInSpace: number;
  eTail: number;
  /** Separate homogeneous unknown initial remainder decaying at μ_{k_min} (never folded into μ_M / μ_{Mmax}) */
  eUnknownInitial?: number;
  /** Conservative additive Float64 rounding error account for signed modal cancellation */
  dRoundAbs?: number;
  profileErrorBound: number;
  momentumErrorBound: number;
  fluxErrorBound: number;
  energyErrorBound: number;
  /** Budget ratio at this instant (relative tolerances referenced to represented modal norm u_M) */
  budgetRatio: number;
  /** Conservative continuous-interval max budget ratio over the preceding step [t_{n-1}, t_n] */
  intervalMaxBudgetRatio: number;
};

export type BalanceBreakdown = {
  deltaMomentumX: number;
  deltaMomentumZ: number;
  cumPhysicalForcingX: number;
  cumPhysicalForcingZ: number;
  cumProjectedForcingX: number;
  cumProjectedForcingZ: number;
  cumMissingBasisForcingX: number;
  cumMissingBasisForcingZ: number;
  cumWallShearX: number;
  cumWallShearZ: number;
  cumTransferMomentumJumpX: number;
  cumTransferMomentumJumpZ: number;
  discreteMomentumResidualX: number;
  discreteMomentumResidualZ: number;
  deltaKineticEnergy: number;
  cumForcingWork: number;
  cumViscousDissipation: number;
  cumModelReductionEnergyLoss: number;
  discreteEnergyResidual: number;
};

export type AdaptiveTimeSample = {
  time: number;
  activeM: number;
  /** Immutable snapshot of active modal coefficients (exact orthonormal representation) */
  coeffsX: Float64Array;
  coeffsZ: Float64Array;
  observables: ColumnObservables;
  uProfile: Float64Array;
  vProfile: Float64Array;
  envelope: ErrorEnvelopeSnapshot;
};

export type TargetResolutionStatus = 'RESOLVED' | 'UNAUFGELÖST';

export type AdaptiveColumnRunResult = {
  targetStatus: TargetResolutionStatus;
  unresolvedReason?: string;
  committedAttemptId: number;
  committedTrajectoryComplete: boolean;
  /** True when the final trajectory required an offline checkpoint replay from t=0 (NOT a causal live switch) */
  isOfflineReplayFromT0: boolean;
  finalTime: number;
  finalM: number;
  steps: number;
  totalStepsWithReplays: number;
  modeSteps: number;
  totalModeStepsWithReplays: number;
  /** Total candidate envelope evaluations performed by controller (including replays) */
  candidateEvaluations: number;
  /** Total downgrade transfer evaluations performed by controller (including replays) */
  transferEvaluations: number;
  /** Total signed modal ledger mode-updates/evaluations (0 in r05a-scalar mode) */
  ledgerOperations: number;
  /** Bytes allocated for signed modal error ledger state (0 in r05a-scalar mode) */
  ledgerMemoryBytes: number;
  replayCount: number;
  wallMs: number;
  optimizationMode: OptimizationMode;
  errorTrackerMode: ErrorTrackerMode;
  exactLogicalRest: boolean;
  envelopeCaveat: string;
  /** Immutable copy of evaluation grid coordinates ySample [m] for coordinate-exact validation */
  ySample: Float64Array;
  /** Committed final-attempt switch log ONLY (aborted replay attempts are separated below) */
  switches: ModelSwitchEvent[];
  /** Tentatively executed and aborted replay attempts (never counted in committed switch totals) */
  abortedAttempts: AbortedAttemptRecord[];
  /** Committed final-attempt switch counts ONLY */
  acceptedUpgrades: number;
  acceptedDowngrades: number;
  rejectedEnergyIncreases: number;
  rejectedBudgetDowngrades: number;
  rejectedUncertifiedDowngrades: number;
  balance: BalanceBreakdown;
  finalObservables: ColumnObservables;
  finalEnvelope: ErrorEnvelopeSnapshot;
  /** Maximum continuous-interval budget ratio observed across t=0, switch moments, and all intervals */
  maxIntervalBudgetRatio: number;
  samples: AdaptiveTimeSample[];
};

// ============================================================================
// 4. OBSERVABLES & PROFILE EVALUATION
// ============================================================================

export function computeObservablesFromEigenCoeffs(
  cx: Float64Array,
  cz: Float64Array,
  lc: EigenLevelConstants,
  params: VerticalColumnParams,
): ColumnObservables {
  const { depth: h, viscosity: nu, density: rho } = params;
  const M = lc.nModes;
  let uBar = 0;
  let vBar = 0;
  let uSq = 0;
  let vSq = 0;
  let uv = 0;
  let shearX = 0;
  let shearZ = 0;

  for (let k = 0; k < M; k++) {
    const ux = cx[k];
    const vz = cz[k];
    const gk = lc.gamma[k];
    uBar += gk * ux;
    vBar += gk * vz;
    uSq += ux * ux;
    vSq += vz * vz;
    uv += ux * vz;
    const wShear = Math.SQRT2 * lc.lambda[k];
    shearX += wShear * ux;
    shearZ += wShear * vz;
  }

  const varU = Math.max(0, uSq - uBar * uBar);
  const varV = Math.max(0, vSq - vBar * vBar);
  const covUV = uv - uBar * vBar;
  const kineticMean = 0.5 * rho * h * (uBar * uBar + vBar * vBar);
  const kineticExcess = 0.5 * rho * h * (varU + varV);

  return {
    uBar,
    vBar,
    varU,
    varV,
    covUV,
    fluxXX: h * uSq,
    fluxZZ: h * vSq,
    fluxXZ: h * uv,
    kineticMean,
    kineticExcess,
    kineticTotal: 0.5 * rho * h * (uSq + vSq),
    tauBxOverRho: (nu / h) * shearX,
    tauBzOverRho: (nu / h) * shearZ,
  };
}

export function evaluateEigenProfile(
  cx: Float64Array,
  cz: Float64Array,
  lc: EigenLevelConstants,
  ySample: Float64Array,
  depth: number,
  sinTable?: Float64Array,
): { u: Float64Array; v: Float64Array } {
  const ny = ySample.length;
  const u = new Float64Array(ny);
  const v = new Float64Array(ny);
  const M = lc.nModes;

  if (sinTable !== undefined) {
    for (let k = 0; k < M; k++) {
      const ckX = cx[k];
      const ckZ = cz[k];
      if (ckX === 0 && ckZ === 0) continue;
      const base = k * ny;
      for (let i = 0; i < ny; i++) {
        const psi = sinTable[base + i];
        u[i] += ckX * psi;
        v[i] += ckZ * psi;
      }
    }
    return { u, v };
  }

  for (let i = 0; i < ny; i++) {
    const zeta = ySample[i] / depth;
    let ui = 0;
    let vi = 0;
    for (let k = 0; k < M; k++) {
      const psi = Math.SQRT2 * Math.sin(lc.lambda[k] * zeta);
      ui += cx[k] * psi;
      vi += cz[k] * psi;
    }
    u[i] = ui;
    v[i] = vi;
  }
  return { u, v };
}

function modalVelocityNorm(cx: Float64Array, cz: Float64Array, M: number): number {
  let maxAbs = 0;
  for (let k = 0; k < M; k++) {
    const ax = Math.abs(cx[k]);
    const az = Math.abs(cz[k]);
    if (ax > maxAbs) maxAbs = ax;
    if (az > maxAbs) maxAbs = az;
  }
  if (maxAbs === 0) return 0;
  const inv = 1 / maxAbs;
  let sumSq = 0;
  for (let k = 0; k < M; k++) {
    const sx = cx[k] * inv;
    const sz = cz[k] * inv;
    sumSq += sx * sx + sz * sz;
  }
  return maxAbs * Math.sqrt(sumSq);
}

// ============================================================================
// 5. INSTANTANEOUS & CONTINUOUS-INTERVAL ERROR ENVELOPE EVALUATION
// ============================================================================

function computeErrorEnvelope(
  eInSpace: number,
  eTail: number,
  eUnknownInitial: number,
  boundStatus: BoundCertificationStatus,
  uNormMin: number,
  uNormMax: number,
  params: VerticalColumnParams,
  budget: AdaptiveBudgetSpec,
  intervalMaxBudgetRatioOverride?: number,
): ErrorEnvelopeSnapshot {
  if (
    boundStatus !== 'CERTIFIED' ||
    !Number.isFinite(eInSpace) ||
    !Number.isFinite(eTail) ||
    !Number.isFinite(eUnknownInitial) ||
    !Number.isFinite(uNormMin) ||
    !Number.isFinite(uNormMax) ||
    eInSpace < 0 ||
    eTail < 0 ||
    eUnknownInitial < 0 ||
    uNormMin < 0 ||
    uNormMax < 0
  ) {
    const finiteNonNeg =
      Number.isFinite(eInSpace) &&
      Number.isFinite(eTail) &&
      Number.isFinite(eUnknownInitial) &&
      eInSpace >= 0 &&
      eTail >= 0 &&
      eUnknownInitial >= 0;
    return {
      boundStatus: finiteNonNeg ? boundStatus : 'UNKNOWN',
      eInSpace,
      eTail,
      eUnknownInitial,
      profileErrorBound: Infinity,
      momentumErrorBound: Infinity,
      fluxErrorBound: Infinity,
      energyErrorBound: Infinity,
      budgetRatio: Infinity,
      intervalMaxBudgetRatio: Infinity,
    };
  }

  const { depth: h, density: rho } = params;
  const eTot =
    eInSpace === 0 && eTail === 0 && eUnknownInitial === 0
      ? 0
      : roundUpNonNeg(roundUpNonNeg(eInSpace + eTail) + eUnknownInitial);
  const momErr = roundUpNonNeg(h * eTot);
  const fluxErr = roundUpNonNeg(h * eTot * (2 * uNormMax + eTot));
  const energyErr = roundUpNonNeg(0.5 * rho * h * eTot * (2 * uNormMax + eTot));

  // Relative norm reference is explicitly u_M (represented modal norm), never claimed as true PDE norm
  const profDenom = budget.profileAbsTol + budget.profileRelTol * uNormMin;
  const fluxDenom = budget.fluxAbsTol + budget.fluxRelTol * (h * uNormMin * uNormMin);
  const energyDenom =
    budget.energyAbsTol + budget.energyRelTol * (0.5 * rho * h * uNormMin * uNormMin);

  const rProf = eTot === 0 ? 0 : eTot / profDenom;
  const rFlux = fluxErr === 0 ? 0 : fluxErr / fluxDenom;
  const rEnergy = energyErr === 0 ? 0 : energyErr / energyDenom;
  const ratio = Math.max(rProf, rFlux, rEnergy);

  return {
    boundStatus: 'CERTIFIED',
    eInSpace,
    eTail,
    eUnknownInitial,
    profileErrorBound: eTot,
    momentumErrorBound: momErr,
    fluxErrorBound: fluxErr,
    energyErrorBound: energyErr,
    budgetRatio: ratio,
    intervalMaxBudgetRatio:
      intervalMaxBudgetRatioOverride !== undefined
        ? Math.max(ratio, intervalMaxBudgetRatioOverride)
        : ratio,
  };
}

/**
 * Computes a mathematically sound continuous-interval upper bound on budgetRatio over [0, dt]
 * using componentwise monotonicity of each modal ODE c_k(t) under constant forcing (ax, az):
 *   - Within any sub-interval [s0, s1], c_k(s) lies monotonically between c_k(s0) and c_k(s1),
 *     yielding exact componentwise |c_k|_min and |c_k|_max => U_M_min <= U_M(s) <= U_M_max.
 *   - eInSpace(s) and eUnknownInitial(s) are monotonically non-increasing => max at s0.
 *   - eTail(s) is monotone between eTail(s0) and eTail(s1) => max = max(eTail(s0), eTail(s1)).
 *   - eUnknownInitial decays strictly at μ_{k_min} (independent of M and switches).
 */
function predictNextStepIntervalEnvelope(
  cxStart: Float64Array,
  czStart: Float64Array,
  eInSpaceStart: number,
  muInSpaceStart: number,
  eTailStart: number,
  eUnknownStart: number,
  muUnknownMin: number,
  boundStatus: BoundCertificationStatus,
  lcCand: EigenLevelConstants,
  params: VerticalColumnParams,
  ax: number,
  az: number,
  dt: number,
  budget: AdaptiveBudgetSpec,
  subdivisions: number,
  propCache?: PropagatorCache,
): ErrorEnvelopeSnapshot {
  if (boundStatus !== 'CERTIFIED') {
    return computeErrorEnvelope(
      eInSpaceStart,
      eTailStart,
      eUnknownStart,
      boundStatus,
      0,
      0,
      params,
      budget,
    );
  }

  const M = lcCand.nModes;
  const subDt = dt / subdivisions;
  const aNorm = Math.hypot(ax, az);
  const effMuIn = Number.isFinite(muInSpaceStart) ? muInSpaceStart : lcCand.mu0;
  const resM = roundUpNonNeg(lcCand.gammaPerp * aNorm);

  const prop = propCache !== undefined ? getOrBuildPropagator(propCache, lcCand, subDt) : undefined;

  const decInSub = decayFactorUpper(effMuIn, subDt);
  const decUnkSub = decayFactorUpper(muUnknownMin, subDt);
  const decMSub = prop !== undefined ? prop.decMUpper : decayFactorUpper(lcCand.muFirstOmitted, subDt);
  const intMSub = prop !== undefined ? prop.intMUpper : decayIntegralUpper(lcCand.muFirstOmitted, subDt);

  const curX = new Float64Array(M);
  const curZ = new Float64Array(M);
  for (let k = 0; k < M; k++) {
    curX[k] = cxStart[k];
    curZ[k] = czStart[k];
  }

  let curEIn = eInSpaceStart;
  let curETail = eTailStart;
  let curEUnk = eUnknownStart;
  let maxIntervalRatio = 0;

  const uStart = modalVelocityNorm(curX, curZ, M);
  const envStart = computeErrorEnvelope(
    curEIn,
    curETail,
    curEUnk,
    boundStatus,
    uStart,
    uStart,
    params,
    budget,
  );
  if (envStart.budgetRatio > maxIntervalRatio) maxIntervalRatio = envStart.budgetRatio;

  const minXBuf = new Float64Array(M);
  const minZBuf = new Float64Array(M);
  const maxXBuf = new Float64Array(M);
  const maxZBuf = new Float64Array(M);

  for (let s = 0; s < subdivisions; s++) {
    for (let k = 0; k < M; k++) {
      const dec = prop !== undefined ? prop.dec[k] : Math.exp(-lcCand.mu[k] * subDt);
      const p1 = prop !== undefined ? prop.phi1[k] : stablePhi1(lcCand.mu[k], subDt);
      const g = lcCand.gamma[k];

      const x0 = curX[k];
      const z0 = curZ[k];
      const x1 = x0 * dec + ax * g * p1;
      const z1 = z0 * dec + az * g * p1;

      minXBuf[k] = (x0 <= 0 && x1 >= 0) || (x1 <= 0 && x0 >= 0) ? 0 : Math.min(Math.abs(x0), Math.abs(x1));
      maxXBuf[k] = Math.max(Math.abs(x0), Math.abs(x1));
      minZBuf[k] = (z0 <= 0 && z1 >= 0) || (z1 <= 0 && z0 >= 0) ? 0 : Math.min(Math.abs(z0), Math.abs(z1));
      maxZBuf[k] = Math.max(Math.abs(z0), Math.abs(z1));

      curX[k] = x1;
      curZ[k] = z1;
    }

    const nextEIn = mulUpperPositive(decInSub, curEIn);
    const nextEUnk = mulUpperPositive(decUnkSub, curEUnk);
    const tailDec = mulUpperPositive(decMSub, curETail);
    const tailAdd = mulUpperPositive(intMSub, resM);
    const nextETail = roundUpNonNeg(tailDec + tailAdd);

    const subEInMax = curEIn;
    const subEUnkMax = curEUnk;
    const subETailMax = Math.max(curETail, nextETail);
    const subEnv = computeErrorEnvelope(
      subEInMax,
      subETailMax,
      subEUnkMax,
      boundStatus,
      scaledPairNorm(minXBuf, minZBuf, M),
      scaledPairNorm(maxXBuf, maxZBuf, M),
      params,
      budget,
    );
    if (subEnv.budgetRatio > maxIntervalRatio) maxIntervalRatio = subEnv.budgetRatio;

    curEIn = nextEIn;
    curETail = nextETail;
    curEUnk = nextEUnk;
  }

  const uEnd = modalVelocityNorm(curX, curZ, M);
  return computeErrorEnvelope(
    curEIn,
    curETail,
    curEUnk,
    boundStatus,
    uEnd,
    uEnd,
    params,
    budget,
    maxIntervalRatio,
  );
}

// ============================================================================
// 5B. R0.5b/R0.5c CAUSAL SIGNED MODAL ERROR LEDGER
//     - Signed modal discrepancy d on 0 <= k < Mmax (+ additive cancellation rounding dRoundAbs)
//     - Known + forced orthogonal remainder eBeyondMax on k >= Mmax
//     - Separate homogeneous unknown initial remainder eUnknownInitial decaying at μ_{k_min}
// ============================================================================

type SignedModalErrorLedger = {
  maxM: number;
  dx: Float64Array; // d_{x,k} = c_{phys,x,k} - c_{repr,x,k} for 0 <= k < maxM
  dz: Float64Array; // d_{z,k} = c_{phys,z,k} - c_{repr,z,k} for 0 <= k < maxM
  /** Conservative additive Float64 rounding error account for signed decay/addition/transfer cancellation */
  dRoundAbs: number;
  /** Scalar upper bound on known + forced orthogonal remainder subspace k >= maxM (disjoint from 0..maxM-1) */
  eBeyondMax: number;
  /** Separate homogeneous unknown initial remainder decaying strictly at μ_{unknownMinMode} */
  eUnknownInitial: number;
  /** Certified minimum mode index k_min of eUnknownInitial */
  unknownMinMode: number;
  /** Analytical decay rate μ_{unknownMinMode} */
  muUnknownMin: number;
  /** Last timestamp at which the ledger was causally synchronized */
  lastTime: number;
  /** False if history is missing, non-finite, or chronologically inconsistent */
  valid: boolean;
};

/**
 * Computes conservative error envelope from:
 *   1. Signed modal vector d on V_{Mmax} = span{ψ_0..ψ_{Mmax-1}} + additive rounding account dRoundAbs
 *   2. Orthogonal known+forced remainder eBeyondMax on V_{Mmax}^⊥ (k >= Mmax)
 *   3. Homogeneous unknown initial remainder eUnknownInitial supported on k >= unknownMinMode:
 *      - If unknownMinMode >= Mmax (provably disjoint from 0..Mmax-1):
 *          E_tot <= hypot(dEff, eBeyondMax + eUnknownInitial)
 *      - Otherwise (may overlap with both d and eBeyondMax):
 *          E_tot <= hypot(dEff, eBeyondMax) + eUnknownInitial
 *        and momentum bound NEVER subtracts any unknown mean component.
 */
function computeLedgerErrorEnvelope(
  dNormMax: number,
  dRoundAbs: number,
  eBeyondMax: number,
  eUnknownInitial: number,
  unknownMinMode: number,
  boundStatus: BoundCertificationStatus,
  uNormMin: number,
  uNormMax: number,
  lcMax: EigenLevelConstants,
  params: VerticalColumnParams,
  budget: AdaptiveBudgetSpec,
  intervalMaxBudgetRatioOverride?: number,
): ErrorEnvelopeSnapshot {
  if (
    boundStatus !== 'CERTIFIED' ||
    !Number.isFinite(dNormMax) ||
    !Number.isFinite(dRoundAbs) ||
    !Number.isFinite(eBeyondMax) ||
    !Number.isFinite(eUnknownInitial) ||
    !Number.isFinite(uNormMin) ||
    !Number.isFinite(uNormMax) ||
    dNormMax < 0 ||
    dRoundAbs < 0 ||
    eBeyondMax < 0 ||
    eUnknownInitial < 0 ||
    uNormMin < 0 ||
    uNormMax < 0
  ) {
    const finiteNonNeg =
      Number.isFinite(dNormMax) &&
      Number.isFinite(dRoundAbs) &&
      Number.isFinite(eBeyondMax) &&
      Number.isFinite(eUnknownInitial) &&
      dNormMax >= 0 &&
      dRoundAbs >= 0 &&
      eBeyondMax >= 0 &&
      eUnknownInitial >= 0;
    return {
      boundStatus: finiteNonNeg ? boundStatus : 'UNKNOWN',
      eInSpace: dNormMax,
      eTail: eBeyondMax,
      eUnknownInitial,
      dRoundAbs,
      profileErrorBound: Infinity,
      momentumErrorBound: Infinity,
      fluxErrorBound: Infinity,
      energyErrorBound: Infinity,
      budgetRatio: Infinity,
      intervalMaxBudgetRatio: Infinity,
    };
  }

  const { depth: h, density: rho } = params;
  const dRelGuarded =
    dNormMax === 0 ? 0 : roundUpNonNeg(dNormMax * (1 + 16 * lcMax.nModes * EPS_ROUND));
  const dEff =
    dRelGuarded === 0 && dRoundAbs === 0 ? 0 : roundUpNonNeg(dRelGuarded + dRoundAbs);

  const gammaMaxNorm = Math.sqrt(Math.min(1, lcMax.gammaSqSum));
  let eTot: number;
  let momErr: number;

  if (eUnknownInitial === 0) {
    eTot = dEff === 0 && eBeyondMax === 0 ? 0 : roundUpNonNeg(Math.hypot(dEff, eBeyondMax));
    momErr = roundUpNonNeg(h * Math.min(eTot, gammaMaxNorm * dEff + lcMax.gammaPerp * eBeyondMax));
  } else if (unknownMinMode >= lcMax.nModes) {
    // Provably disjoint from 0..Mmax-1: both eBeyondMax and eUnknownInitial lie in V_{Mmax}^⊥
    const eHigh = roundUpNonNeg(eBeyondMax + eUnknownInitial);
    eTot = roundUpNonNeg(Math.hypot(dEff, eHigh));
    momErr = roundUpNonNeg(h * Math.min(eTot, gammaMaxNorm * dEff + lcMax.gammaPerp * eHigh));
  } else {
    // May overlap with both d (kMin..Mmax-1) and eBeyondMax (k >= Mmax): safe triangle inequality
    const eKnown = dEff === 0 && eBeyondMax === 0 ? 0 : roundUpNonNeg(Math.hypot(dEff, eBeyondMax));
    eTot = roundUpNonNeg(eKnown + eUnknownInitial);
    // Conservative momentum bound: never subtract unknown mean component (||γ_{⊥,kmin}|| <= 1)
    momErr = roundUpNonNeg(
      h * Math.min(eTot, gammaMaxNorm * dEff + lcMax.gammaPerp * eBeyondMax + eUnknownInitial),
    );
  }

  const fluxErr = roundUpNonNeg(h * eTot * (2 * uNormMax + eTot));
  const energyErr = roundUpNonNeg(0.5 * rho * h * eTot * (2 * uNormMax + eTot));

  const profDenom = budget.profileAbsTol + budget.profileRelTol * uNormMin;
  const fluxDenom = budget.fluxAbsTol + budget.fluxRelTol * (h * uNormMin * uNormMin);
  const energyDenom =
    budget.energyAbsTol + budget.energyRelTol * (0.5 * rho * h * uNormMin * uNormMin);

  const rProf = eTot === 0 ? 0 : eTot / profDenom;
  const rFlux = fluxErr === 0 ? 0 : fluxErr / fluxDenom;
  const rEnergy = energyErr === 0 ? 0 : energyErr / energyDenom;
  const ratio = Math.max(rProf, rFlux, rEnergy);

  return {
    boundStatus: 'CERTIFIED',
    eInSpace: dEff,
    eTail: eBeyondMax,
    eUnknownInitial,
    dRoundAbs,
    profileErrorBound: eTot,
    momentumErrorBound: momErr,
    fluxErrorBound: fluxErr,
    energyErrorBound: energyErr,
    budgetRatio: ratio,
    intervalMaxBudgetRatio:
      intervalMaxBudgetRatioOverride !== undefined
        ? Math.max(ratio, intervalMaxBudgetRatioOverride)
        : ratio,
  };
}

/**
 * Predicts continuous-interval error envelope using the causal signed modal ledger:
 *   - Active modes 0 <= k < M:       d'_k = -μ_k d_k            (monotone decay)
 *   - Inactive modes M <= k < Mmax:  d'_k = -μ_k d_k + γ_k a    (monotone approach to equilibrium)
 *   - Additive cancellation rounding dRoundAbs decays at μ_0 + per-substep magnitude rounding
 *   - Known + forced orthogonal remainder k >= Mmax: eBeyond decays at μ_{Mmax} + γ_{⊥,Mmax} |a|
 *   - Homogeneous unknown initial remainder: eUnknownInitial decays strictly at μ_{k_min}
 */
function predictNextStepIntervalEnvelopeLedger(
  cxStart: Float64Array,
  czStart: Float64Array,
  dxStart: Float64Array,
  dzStart: Float64Array,
  dRoundStart: number,
  eBeyondStart: number,
  eUnknownStart: number,
  unknownMinMode: number,
  muUnknownMin: number,
  ledgerValid: boolean,
  boundStatus: BoundCertificationStatus,
  activeM: number,
  lcMax: EigenLevelConstants,
  params: VerticalColumnParams,
  ax: number,
  az: number,
  dt: number,
  budget: AdaptiveBudgetSpec,
  subdivisions: number,
  propCache?: PropagatorCache,
): { envelope: ErrorEnvelopeSnapshot; ops: number } {
  if (boundStatus !== 'CERTIFIED' || !ledgerValid) {
    return {
      envelope: computeLedgerErrorEnvelope(
        Infinity,
        Infinity,
        Infinity,
        eUnknownStart,
        unknownMinMode,
        boundStatus === 'CERTIFIED' ? 'UNKNOWN' : boundStatus,
        0,
        0,
        lcMax,
        params,
        budget,
      ),
      ops: 0,
    };
  }

  const maxM = lcMax.nModes;
  const subDt = dt / subdivisions;
  const aNorm = Math.hypot(ax, az);
  const resBeyond = roundUpNonNeg(lcMax.gammaPerp * aNorm);
  const propMax = propCache !== undefined ? getOrBuildPropagator(propCache, lcMax, subDt) : undefined;
  const decBeyond = propMax !== undefined ? propMax.decMUpper : decayFactorUpper(lcMax.muFirstOmitted, subDt);
  const intBeyond = propMax !== undefined ? propMax.intMUpper : decayIntegralUpper(lcMax.muFirstOmitted, subDt);
  const dec0Sub = decayFactorUpper(lcMax.mu0, subDt);
  const decUnkSub = decayFactorUpper(muUnknownMin, subDt);

  const curX = new Float64Array(activeM);
  const curZ = new Float64Array(activeM);
  for (let k = 0; k < activeM; k++) {
    curX[k] = cxStart[k];
    curZ[k] = czStart[k];
  }
  const curDx = new Float64Array(maxM);
  const curDz = new Float64Array(maxM);
  for (let k = 0; k < maxM; k++) {
    curDx[k] = dxStart[k];
    curDz[k] = dzStart[k];
  }

  let curDRound = dRoundStart;
  let curEBeyond = eBeyondStart;
  let curEUnk = eUnknownStart;
  let maxIntervalRatio = 0;
  let ops = 0;

  // Check instant at start of interval (t = t_n / post-transfer)
  const uStart = scaledPairNorm(curX, curZ, activeM);
  const dStart = scaledPairNorm(curDx, curDz, maxM);
  const envStart = computeLedgerErrorEnvelope(
    dStart,
    curDRound,
    curEBeyond,
    curEUnk,
    unknownMinMode,
    boundStatus,
    uStart,
    uStart,
    lcMax,
    params,
    budget,
  );
  if (envStart.budgetRatio > maxIntervalRatio) maxIntervalRatio = envStart.budgetRatio;

  const minXBuf = new Float64Array(activeM);
  const minZBuf = new Float64Array(activeM);
  const maxXBuf = new Float64Array(activeM);
  const maxZBuf = new Float64Array(activeM);
  const maxDxBuf = new Float64Array(maxM);
  const maxDzBuf = new Float64Array(maxM);

  for (let s = 0; s < subdivisions; s++) {
    let stepRoundMagAcc = 0;
    let underflowFloorAcc = 0;

    for (let k = 0; k < activeM; k++) {
      const dec = propMax !== undefined ? propMax.dec[k] : Math.exp(-lcMax.mu[k] * subDt);
      const p1 = propMax !== undefined ? propMax.phi1[k] : stablePhi1(lcMax.mu[k], subDt);
      const g = lcMax.gamma[k];

      const x0 = curX[k];
      const z0 = curZ[k];
      const x1 = x0 * dec + ax * g * p1;
      const z1 = z0 * dec + az * g * p1;

      minXBuf[k] = (x0 <= 0 && x1 >= 0) || (x1 <= 0 && x0 >= 0) ? 0 : Math.min(Math.abs(x0), Math.abs(x1));
      maxXBuf[k] = Math.max(Math.abs(x0), Math.abs(x1));
      minZBuf[k] = (z0 <= 0 && z1 >= 0) || (z1 <= 0 && z0 >= 0) ? 0 : Math.min(Math.abs(z0), Math.abs(z1));
      maxZBuf[k] = Math.max(Math.abs(z0), Math.abs(z1));
      curX[k] = x1;
      curZ[k] = z1;

      // Active mode signed discrepancy decays purely: d'_k = -mu_k d_k
      const dx0 = curDx[k];
      const dz0 = curDz[k];
      const dx1 = dx0 * dec;
      const dz1 = dz0 * dec;
      if (dx0 !== 0 || dz0 !== 0) {
        stepRoundMagAcc = Math.hypot(stepRoundMagAcc, dx0 * dec, dz0 * dec);
        if ((dx0 !== 0 && dx1 === 0) || (dz0 !== 0 && dz1 === 0)) {
          underflowFloorAcc = Math.hypot(underflowFloorAcc, Number.MIN_VALUE);
        }
      }
      maxDxBuf[k] = Math.max(Math.abs(dx0), Math.abs(dx1));
      maxDzBuf[k] = Math.max(Math.abs(dz0), Math.abs(dz1));
      curDx[k] = dx1;
      curDz[k] = dz1;
      ops++;
    }

    for (let k = activeM; k < maxM; k++) {
      const dec = propMax !== undefined ? propMax.dec[k] : Math.exp(-lcMax.mu[k] * subDt);
      const p1 = propMax !== undefined ? propMax.phi1[k] : stablePhi1(lcMax.mu[k], subDt);
      const g = lcMax.gamma[k];

      // Inactive mode signed discrepancy evolves causally: d'_k = -mu_k d_k + gamma_k a
      const dx0 = curDx[k];
      const dz0 = curDz[k];
      const termDecX = dx0 * dec;
      const termDecZ = dz0 * dec;
      const termForcX = ax * g * p1;
      const termForcZ = az * g * p1;
      const dx1 = termDecX + termForcX;
      const dz1 = termDecZ + termForcZ;
      if (termDecX !== 0 || termForcX !== 0 || termDecZ !== 0 || termForcZ !== 0) {
        stepRoundMagAcc = Math.hypot(
          stepRoundMagAcc,
          Math.abs(termDecX) + Math.abs(termForcX),
          Math.abs(termDecZ) + Math.abs(termForcZ),
        );
        if ((dx0 !== 0 && termDecX === 0) || (dz0 !== 0 && termDecZ === 0)) {
          underflowFloorAcc = Math.hypot(underflowFloorAcc, Number.MIN_VALUE);
        }
      }
      maxDxBuf[k] = Math.max(Math.abs(dx0), Math.abs(dx1));
      maxDzBuf[k] = Math.max(Math.abs(dz0), Math.abs(dz1));
      curDx[k] = dx1;
      curDz[k] = dz1;
      ops++;
    }

    const roundAdd = roundUpNonNeg(mulUpperPositive(16 * EPS_ROUND, stepRoundMagAcc) + underflowFloorAcc);
    const nextDRound = roundUpNonNeg(mulUpperPositive(dec0Sub, curDRound) + roundAdd);
    const beyondDec = mulUpperPositive(decBeyond, curEBeyond);
    const beyondAdd = mulUpperPositive(intBeyond, resBeyond);
    const nextEBeyond = roundUpNonNeg(beyondDec + beyondAdd);
    const nextEUnk = mulUpperPositive(decUnkSub, curEUnk);

    const subDNormMax = scaledPairNorm(maxDxBuf, maxDzBuf, maxM);
    const subDRoundMax = Math.max(curDRound, nextDRound);
    const subEBeyondMax = Math.max(curEBeyond, nextEBeyond);
    const subEUnkMax = curEUnk;
    const subEnv = computeLedgerErrorEnvelope(
      subDNormMax,
      subDRoundMax,
      subEBeyondMax,
      subEUnkMax,
      unknownMinMode,
      boundStatus,
      scaledPairNorm(minXBuf, minZBuf, activeM),
      scaledPairNorm(maxXBuf, maxZBuf, activeM),
      lcMax,
      params,
      budget,
    );
    if (subEnv.budgetRatio > maxIntervalRatio) maxIntervalRatio = subEnv.budgetRatio;
    curDRound = nextDRound;
    curEBeyond = nextEBeyond;
    curEUnk = nextEUnk;
  }

  const uEnd = scaledPairNorm(curX, curZ, activeM);
  const dEnd = scaledPairNorm(curDx, curDz, maxM);
  return {
    envelope: computeLedgerErrorEnvelope(
      dEnd,
      curDRound,
      curEBeyond,
      curEUnk,
      unknownMinMode,
      boundStatus,
      uEnd,
      uEnd,
      lcMax,
      params,
      budget,
      maxIntervalRatio,
    ),
    ops,
  };
}

/**
 * Standalone physical guard for optional wake-reconstruction upgrades (not enabled by default
 * unless signed ledger alone cannot resolve the budget). Enforces exact depth-momentum
 * preservation via minimal γ_low compensation and strictly rejects any kinetic energy increase.
 */
export type WakeUpgradeGuardResult = {
  accepted: boolean;
  reason: 'ACCEPTED' | 'REJECTED_WAKE_ENERGY_INCREASE' | 'REJECTED_WAKE_MOMENTUM_VIOLATION' | 'INVALID_INPUT';
  cxNew?: Float64Array;
  czNew?: Float64Array;
  deltaMomentumX: number;
  deltaMomentumZ: number;
  deltaKineticEnergy: number;
};

export function evaluateCandidateWakeUpgrade(
  cxOld: Float64Array,
  czOld: Float64Array,
  wakeDx: Float64Array,
  wakeDz: Float64Array,
  lcOld: EigenLevelConstants,
  lcNew: EigenLevelConstants,
  params: VerticalColumnParams,
): WakeUpgradeGuardResult {
  const fromM = lcOld.nModes;
  const toM = lcNew.nModes;
  if (toM <= fromM || wakeDx.length < toM || wakeDz.length < toM) {
    return {
      accepted: false,
      reason: 'INVALID_INPUT',
      deltaMomentumX: NaN,
      deltaMomentumZ: NaN,
      deltaKineticEnergy: NaN,
    };
  }
  const cxNew = new Float64Array(toM);
  const czNew = new Float64Array(toM);
  for (let k = 0; k < fromM; k++) {
    cxNew[k] = cxOld[k];
    czNew[k] = czOld[k];
  }
  let wakeMeanX = 0;
  let wakeMeanZ = 0;
  for (let k = fromM; k < toM; k++) {
    if (!Number.isFinite(wakeDx[k]) || !Number.isFinite(wakeDz[k])) {
      return {
        accepted: false,
        reason: 'INVALID_INPUT',
        deltaMomentumX: NaN,
        deltaMomentumZ: NaN,
        deltaKineticEnergy: NaN,
      };
    }
    cxNew[k] = wakeDx[k];
    czNew[k] = wakeDz[k];
    wakeMeanX += lcNew.gamma[k] * wakeDx[k];
    wakeMeanZ += lcNew.gamma[k] * wakeDz[k];
  }
  // Minimal L2 compensation along γ_low to preserve both depth-momentum components exactly
  const invLowSq = 1 / lcOld.gammaSqSum;
  for (let k = 0; k < fromM; k++) {
    cxNew[k] -= (wakeMeanX * invLowSq) * lcOld.gamma[k];
    czNew[k] -= (wakeMeanZ * invLowSq) * lcOld.gamma[k];
  }
  const obsOld = computeObservablesFromEigenCoeffs(cxOld, czOld, lcOld, params);
  const obsNew = computeObservablesFromEigenCoeffs(cxNew, czNew, lcNew, params);
  const dMomX = params.depth * (obsNew.uBar - obsOld.uBar);
  const dMomZ = params.depth * (obsNew.vBar - obsOld.vBar);
  const dK = obsNew.kineticTotal - obsOld.kineticTotal;
  const momTol = 1e-12 * params.depth * (1 + Math.hypot(obsOld.uBar, obsOld.vBar));
  if (Math.hypot(dMomX, dMomZ) > momTol) {
    return {
      accepted: false,
      reason: 'REJECTED_WAKE_MOMENTUM_VIOLATION',
      deltaMomentumX: dMomX,
      deltaMomentumZ: dMomZ,
      deltaKineticEnergy: dK,
    };
  }
  if (dK > 0) {
    return {
      accepted: false,
      reason: 'REJECTED_WAKE_ENERGY_INCREASE',
      deltaMomentumX: dMomX,
      deltaMomentumZ: dMomZ,
      deltaKineticEnergy: dK,
    };
  }
  return {
    accepted: true,
    reason: 'ACCEPTED',
    cxNew,
    czNew,
    deltaMomentumX: dMomX,
    deltaMomentumZ: dMomZ,
    deltaKineticEnergy: dK,
  };
}

// ============================================================================
// 6. PHYSICAL MODEL-SWITCH TRANSFER (MOMENTUM-PRESERVING + ENERGY GUARD)
// ============================================================================

type TransferCandidate = {
  cxNew: Float64Array;
  czNew: Float64Array;
  eInSpaceNew: number;
  muInSpaceNew: number;
  eTailNew: number;
  deltaMomentumX: number;
  deltaMomentumZ: number;
  deltaKineticEnergy: number;
  transferErrorNorm: number;
  energyIncreased: boolean;
};

function buildUpgradeTransfer(
  cxOld: Float64Array,
  czOld: Float64Array,
  eInSpaceOld: number,
  muInSpaceOld: number,
  eTailOld: number,
  lcOld: EigenLevelConstants,
  toM: number,
): TransferCandidate {
  const fromM = cxOld.length;
  const cxNew = new Float64Array(toM);
  const czNew = new Float64Array(toM);
  for (let k = 0; k < fromM; k++) {
    cxNew[k] = cxOld[k];
    czNew[k] = czOld[k];
  }
  const eInSpaceNew =
    eInSpaceOld === 0 && eTailOld === 0 ? 0 : roundUpNonNeg(eInSpaceOld + eTailOld);
  const muInSpaceNew =
    eInSpaceOld === 0
      ? lcOld.muFirstOmitted
      : eTailOld === 0
        ? muInSpaceOld
        : Math.min(muInSpaceOld, lcOld.muFirstOmitted);
  return {
    cxNew,
    czNew,
    eInSpaceNew,
    muInSpaceNew,
    eTailNew: 0,
    deltaMomentumX: 0,
    deltaMomentumZ: 0,
    deltaKineticEnergy: 0,
    transferErrorNorm: 0,
    energyIncreased: false,
  };
}

function buildDowngradeTransfer(
  cxOld: Float64Array,
  czOld: Float64Array,
  eInSpaceOld: number,
  muInSpaceOld: number,
  eTailOld: number,
  lcOld: EigenLevelConstants,
  lcNew: EigenLevelConstants,
  params: VerticalColumnParams,
): TransferCandidate {
  const fromM = lcOld.nModes;
  const toM = lcNew.nModes;
  const { depth: h } = params;

  const cxNew = new Float64Array(toM);
  const czNew = new Float64Array(toM);
  for (let k = 0; k < toM; k++) {
    cxNew[k] = cxOld[k];
    czNew[k] = czOld[k];
  }

  let dropMeanX = 0;
  let dropMeanZ = 0;
  let dropSq = 0;
  for (let k = toM; k < fromM; k++) {
    const ux = cxOld[k];
    const vz = czOld[k];
    dropMeanX += lcOld.gamma[k] * ux;
    dropMeanZ += lcOld.gamma[k] * vz;
    dropSq += ux * ux + vz * vz;
  }

  const invGammaLowSq = 1 / lcNew.gammaSqSum;
  const alphaX = dropMeanX * invGammaLowSq;
  const alphaZ = dropMeanZ * invGammaLowSq;

  let corrSq = 0;
  for (let k = 0; k < toM; k++) {
    const dcx = alphaX * lcNew.gamma[k];
    const dcz = alphaZ * lcNew.gamma[k];
    cxNew[k] += dcx;
    czNew[k] += dcz;
    corrSq += dcx * dcx + dcz * dcz;
  }

  const obsOld = computeObservablesFromEigenCoeffs(cxOld, czOld, lcOld, params);
  const obsNew = computeObservablesFromEigenCoeffs(cxNew, czNew, lcNew, params);

  const deltaMomentumX = h * (obsNew.uBar - obsOld.uBar);
  const deltaMomentumZ = h * (obsNew.vBar - obsOld.vBar);
  const deltaKineticEnergy = obsNew.kineticTotal - obsOld.kineticTotal;

  const energyEps = dropSq === 0 ? 1e-15 * Math.max(1e-30, obsOld.kineticTotal) : 0;
  const energyIncreased = deltaKineticEnergy > energyEps;

  const eDrop = dropSq === 0 ? 0 : roundUpNonNeg(Math.sqrt(dropSq));
  const eCorr = corrSq === 0 ? 0 : roundUpNonNeg(Math.sqrt(corrSq));
  const transferErrorNorm =
    eDrop === 0 && eCorr === 0 ? 0 : roundUpNonNeg(Math.hypot(eDrop, eCorr));

  const eInSpaceNew = eInSpaceOld === 0 && eCorr === 0 ? 0 : roundUpNonNeg(eInSpaceOld + eCorr);
  const muInSpaceNew = eCorr > 0 ? lcNew.mu0 : muInSpaceOld;
  const eTailNew = eTailOld === 0 && eDrop === 0 ? 0 : roundUpNonNeg(eTailOld + eDrop);

  return {
    cxNew,
    czNew,
    eInSpaceNew,
    muInSpaceNew,
    eTailNew,
    deltaMomentumX,
    deltaMomentumZ,
    deltaKineticEnergy,
    transferErrorNorm,
    energyIncreased,
  };
}

// ============================================================================
// 7. STRICT INPUT VALIDATION & STEP SCHEDULE
// ============================================================================

type StepSegment = {
  tStart: number;
  tEnd: number;
  dt: number;
  ax: number;
  az: number;
};

function validateBudgetSpec(budget: AdaptiveBudgetSpec): void {
  if (!budget || typeof budget !== 'object') {
    throw new Error('budget specification is required');
  }
  const absFields: Array<[string, number]> = [
    ['profileAbsTol', budget.profileAbsTol],
    ['fluxAbsTol', budget.fluxAbsTol],
    ['energyAbsTol', budget.energyAbsTol],
  ];
  for (const [name, val] of absFields) {
    if (!Number.isFinite(val) || val <= 0) {
      throw new Error(`Invalid budget.${name}: must be finite and > 0 (got ${val})`);
    }
  }
  const relFields: Array<[string, number]> = [
    ['profileRelTol', budget.profileRelTol],
    ['fluxRelTol', budget.fluxRelTol],
    ['energyRelTol', budget.energyRelTol],
  ];
  for (const [name, val] of relFields) {
    if (!Number.isFinite(val) || val < 0) {
      throw new Error(`Invalid budget.${name}: must be finite and >= 0 (got ${val})`);
    }
  }
}

function validateControllerConfig(config: AdaptiveControllerConfig): {
  levels: number[];
  subdivisions: number;
  maxReplays: number;
  optimizationMode: OptimizationMode;
} {
  if (!config || typeof config !== 'object') {
    throw new Error('controller config is required');
  }
  validateBudgetSpec(config.budget);
  if (!Number.isFinite(config.dt) || config.dt <= 0) {
    throw new Error(`Invalid config.dt: must be finite and > 0 (got ${config.dt})`);
  }
  if (!Number.isFinite(config.downRatioThreshold) || config.downRatioThreshold <= 0 || config.downRatioThreshold > 1) {
    throw new Error(`Invalid config.downRatioThreshold: must be in (0, 1] (got ${config.downRatioThreshold})`);
  }
  if (!Number.isFinite(config.minDwellTime) || config.minDwellTime < 0) {
    throw new Error(`Invalid config.minDwellTime: must be finite and >= 0 (got ${config.minDwellTime})`);
  }
  if (!Number.isInteger(config.minDwellSteps) || config.minDwellSteps < 0) {
    throw new Error(`Invalid config.minDwellSteps: must be integer >= 0 (got ${config.minDwellSteps})`);
  }
  if (!Array.isArray(config.levels) || config.levels.length === 0) {
    throw new Error('config.levels must be a non-empty array of positive integers');
  }
  const levels = [...config.levels].sort((a, b) => a - b);
  for (let i = 0; i < levels.length; i++) {
    if (!Number.isInteger(levels[i]) || levels[i] < 1) {
      throw new Error(`Invalid level ${levels[i]} in config.levels`);
    }
    if (i > 0 && levels[i] <= levels[i - 1]) {
      throw new Error('config.levels must contain strictly increasing positive integers');
    }
  }
  if (config.maxReplays !== undefined && (!Number.isInteger(config.maxReplays) || config.maxReplays < 0)) {
    throw new Error(`Invalid config.maxReplays: must be integer >= 0 (got ${config.maxReplays})`);
  }
  const subdivisions = config.intervalSubdivisions ?? 4;
  if (!Number.isInteger(subdivisions) || subdivisions < 1 || subdivisions > 8) {
    throw new Error(`Invalid config.intervalSubdivisions: must be integer in [1, 8] (got ${subdivisions})`);
  }
  const maxReplays = config.allowCheckpointReplay ? (config.maxReplays ?? 2) : 0;
  const optimizationMode: OptimizationMode = config.optimizationMode ?? 'optimized';
  return { levels, subdivisions, maxReplays, optimizationMode };
}

function validateYSample(ySample: Float64Array, depth: number): void {
  if (!(ySample instanceof Float64Array) || ySample.length === 0) {
    throw new Error('ySample must be a non-empty Float64Array');
  }
  for (let i = 0; i < ySample.length; i++) {
    const y = ySample[i];
    if (!Number.isFinite(y) || y < 0 || y > depth) {
      throw new Error(`Invalid ySample[${i}]=${y}: must be finite and in [0, ${depth}]`);
    }
  }
}

function buildStepSchedule(
  segments: PiecewiseConstantForcingSegment[],
  dtMax: number,
): StepSegment[] {
  if (!Array.isArray(segments) || segments.length === 0) {
    throw new Error('Forcing segments must be a non-empty array');
  }
  if (!Number.isFinite(dtMax) || dtMax <= 0) {
    throw new Error('Time step dt must be finite and > 0');
  }

  const schedule: StepSegment[] = [];
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (
      !Number.isFinite(seg.tStart) ||
      !Number.isFinite(seg.tEnd) ||
      !Number.isFinite(seg.ax) ||
      !Number.isFinite(seg.az) ||
      seg.tEnd <= seg.tStart
    ) {
      throw new Error(`Invalid forcing segment at index ${i}`);
    }
    if (i === 0 && Math.abs(seg.tStart) > 1e-15) {
      throw new Error('First forcing segment must start at t = 0');
    }
    if (i > 0 && Math.abs(seg.tStart - segments[i - 1].tEnd) > 1e-12) {
      throw new Error(`Forcing segments must be contiguous at index ${i}`);
    }
    const dur = seg.tEnd - seg.tStart;
    const nSub = Math.max(1, Math.ceil(dur / dtMax - 1e-12));
    const subDt = dur / nSub;
    for (let s = 0; s < nSub; s++) {
      const ts = seg.tStart + s * subDt;
      const te = s === nSub - 1 ? seg.tEnd : seg.tStart + (s + 1) * subDt;
      schedule.push({
        tStart: ts,
        tEnd: te,
        dt: te - ts,
        ax: seg.ax,
        az: seg.az,
      });
    }
  }
  return schedule;
}

function validateInitialSpec(initial: AnalyticalModalInitialSpec): {
  valid: boolean;
  maxLen: number;
  knownPrefixX: number;
  knownPrefixZ: number;
  unknownMinMode: number;
  boundStatus: BoundCertificationStatus;
  tailBound: number;
  allCoeffsZero: boolean;
} {
  if (!initial || !Array.isArray(initial.coeffsX) || !Array.isArray(initial.coeffsZ)) {
    throw new Error('initial.coeffsX and initial.coeffsZ must be arrays');
  }
  const knownPrefixX = initial.knownPrefixLengthX ?? initial.coeffsX.length;
  const knownPrefixZ = initial.knownPrefixLengthZ ?? initial.coeffsZ.length;
  const prefixValid =
    Number.isInteger(knownPrefixX) &&
    knownPrefixX >= 0 &&
    knownPrefixX <= initial.coeffsX.length &&
    Number.isInteger(knownPrefixZ) &&
    knownPrefixZ >= 0 &&
    knownPrefixZ <= initial.coeffsZ.length;

  const maxLen = Math.max(initial.coeffsX.length, initial.coeffsZ.length);
  let allZero = true;
  for (let k = 0; k < maxLen; k++) {
    const ux = k < initial.coeffsX.length ? initial.coeffsX[k] : 0;
    const vz = k < initial.coeffsZ.length ? initial.coeffsZ[k] : 0;
    if (!Number.isFinite(ux) || !Number.isFinite(vz)) {
      throw new Error(`Non-finite initial modal coefficient at k=${k}`);
    }
    if (ux !== 0 || vz !== 0) allZero = false;
  }

  if (!prefixValid) {
    return {
      valid: false,
      maxLen,
      knownPrefixX: 0,
      knownPrefixZ: 0,
      unknownMinMode: 0,
      boundStatus: 'UNKNOWN',
      tailBound: Infinity,
      allCoeffsZero: false,
    };
  }

  // Zero-padding of the shorter component is NOT a proof of its higher modes.
  const minKnownPrefix = Math.min(knownPrefixX, knownPrefixZ);
  let unknownMinMode = minKnownPrefix;
  if (initial.unknownTailMinMode !== undefined) {
    if (
      !Number.isInteger(initial.unknownTailMinMode) ||
      initial.unknownTailMinMode < 0 ||
      initial.unknownTailMinMode > minKnownPrefix
    ) {
      return {
        valid: false,
        maxLen,
        knownPrefixX,
        knownPrefixZ,
        unknownMinMode: 0,
        boundStatus: 'UNKNOWN',
        tailBound: Infinity,
        allCoeffsZero: false,
      };
    }
    unknownMinMode = initial.unknownTailMinMode;
  }

  const status: BoundCertificationStatus = initial.tailBoundStatus ?? 'UNKNOWN';
  if (status === 'CERTIFIED') {
    const tb = initial.initialTailNormBound;
    if (typeof tb !== 'number' || !Number.isFinite(tb) || tb < 0) {
      return {
        valid: false,
        maxLen,
        knownPrefixX,
        knownPrefixZ,
        unknownMinMode: 0,
        boundStatus: 'UNKNOWN',
        tailBound: Infinity,
        allCoeffsZero: false,
      };
    }
    return {
      valid: true,
      maxLen,
      knownPrefixX,
      knownPrefixZ,
      unknownMinMode,
      boundStatus: 'CERTIFIED',
      tailBound: tb,
      allCoeffsZero: allZero && tb === 0,
    };
  }
  return {
    valid: true,
    maxLen,
    knownPrefixX,
    knownPrefixZ,
    unknownMinMode,
    boundStatus: status,
    tailBound:
      typeof initial.initialTailNormBound === 'number' &&
      Number.isFinite(initial.initialTailNormBound) &&
      initial.initialTailNormBound >= 0
        ? initial.initialTailNormBound
        : Infinity,
    allCoeffsZero: false,
  };
}

// ============================================================================
// 8. CORE ADAPTIVE VERTICAL-COLUMN SOLVER
// ============================================================================

export function runAdaptiveVerticalColumn(
  params: VerticalColumnParams,
  initial: AnalyticalModalInitialSpec,
  forcingSegments: PiecewiseConstantForcingSegment[],
  config: AdaptiveControllerConfig,
  ySample: Float64Array,
): AdaptiveColumnRunResult {
  const tWallStart = performance.now();

  if (
    !params ||
    !Number.isFinite(params.depth) ||
    params.depth <= 0 ||
    !Number.isFinite(params.viscosity) ||
    params.viscosity <= 0 ||
    !Number.isFinite(params.density) ||
    params.density <= 0
  ) {
    throw new Error('Physical parameters h, nu, rho must be finite and > 0');
  }
  validateYSample(ySample, params.depth);
  const { levels, subdivisions, maxReplays, optimizationMode } = validateControllerConfig(config);

  const isFixed = typeof config.fixedLevel === 'number';
  const fixedM = config.fixedLevel;
  if (isFixed && (!Number.isInteger(fixedM) || (fixedM as number) < 1)) {
    throw new Error('config.fixedLevel must be a positive integer');
  }

  const activeLevels = isFixed
    ? Array.from(new Set([...levels, fixedM as number])).sort((a, b) => a - b)
    : levels;
  const levelMap = new Map<number, EigenLevelConstants>();
  for (const m of activeLevels) {
    levelMap.set(m, buildEigenLevelConstants(m, params));
  }

  const schedule = buildStepSchedule(forcingSegments, config.dt);
  const expectedTargetTime = forcingSegments[forcingSegments.length - 1].tEnd;
  const initInfo = validateInitialSpec(initial);
  const allForcingZero = forcingSegments.every((s) => s.ax === 0 && s.az === 0);
  const exactLogicalRest =
    initInfo.valid && initInfo.boundStatus === 'CERTIFIED' && initInfo.allCoeffsZero && allForcingZero;

  // Identical-physics caches enabled ONLY in 'optimized' mode (exact numeric M & dt keys)
  const useCache = optimizationMode === 'optimized';
  const errorTrackerMode: ErrorTrackerMode = config.errorTrackerMode ?? 'r05b-signed-ledger';
  const useLedger = errorTrackerMode === 'r05b-signed-ledger';
  const maxActiveM = activeLevels[activeLevels.length - 1];
  const lcMax = levelMap.get(maxActiveM)!;
  const sinTable = useCache ? buildBasisSinTable(maxActiveM, ySample, params.depth) : undefined;
  const propCache: PropagatorCache | undefined = useCache ? new Map() : undefined;

  let replayCount = 0;
  let attemptId = 0;
  let totalStepsWithReplays = 0;
  let totalModeStepsWithReplays = 0;
  let candidateEvaluations = 0;
  let transferEvaluations = 0;
  let ledgerOperations = 0;
  const ledgerMemoryBytes = useLedger ? 2 * maxActiveM * Float64Array.BYTES_PER_ELEMENT : 0;

  let startM = isFixed
    ? (fixedM as number)
    : config.initialLevel !== undefined
      ? config.initialLevel
      : levels[0];
  if (!levelMap.has(startM)) {
    throw new Error(`initialLevel ${startM} is not in levels`);
  }

  const abortedAttempts: AbortedAttemptRecord[] = [];
  let replayFloorM = levels[0];
  let replayFloorUntilTime = -Infinity;
  const muUnknownMin = eigenDecayRate(initInfo.unknownMinMode, params);

  while (true) {
    const attemptSwitches: ModelSwitchEvent[] = [];
    let currentM = startM;
    let lc = levelMap.get(currentM)!;

    let cx: Float64Array = new Float64Array(currentM);
    let cz: Float64Array = new Float64Array(currentM);
    for (let k = 0; k < currentM; k++) {
      cx[k] = k < initInfo.knownPrefixX ? initial.coeffsX[k] : 0;
      cz[k] = k < initInfo.knownPrefixZ ? initial.coeffsZ[k] : 0;
    }

    const knownMaxLen = Math.max(initInfo.knownPrefixX, initInfo.knownPrefixZ);
    const knownXSlice = initial.coeffsX.slice(0, initInfo.knownPrefixX);
    const knownZSlice = initial.coeffsZ.slice(0, initInfo.knownPrefixZ);

    // Underflow-safe iterative hypot norm for known truncated modes (never underflows 1e-200 to 0)
    const eTruncInit = roundUpNonNeg(hypotSlicePairNorm(knownXSlice, knownZSlice, currentM, knownMaxLen));
    let eInSpace = 0;
    let muInSpace = Infinity;
    // Scalar R0.5a: eTail holds ONLY known/forced modes k >= currentM; unknown initial remainder is separate!
    let eTail = initInfo.boundStatus === 'CERTIFIED' ? eTruncInit : Infinity;
    let eUnknownInitial = initInfo.boundStatus === 'CERTIFIED' ? initInfo.tailBound : Infinity;
    let boundStatus: BoundCertificationStatus = initInfo.boundStatus;

    // Causal signed modal error ledger for 0 <= k < maxActiveM + orthogonal remainder k >= maxActiveM
    // + separate homogeneous unknown initial remainder decaying strictly at μ_{unknownMinMode}
    const eBeyondInitTrunc = roundUpNonNeg(
      hypotSlicePairNorm(knownXSlice, knownZSlice, maxActiveM, knownMaxLen),
    );
    const ledger: SignedModalErrorLedger = {
      maxM: maxActiveM,
      dx: new Float64Array(maxActiveM),
      dz: new Float64Array(maxActiveM),
      dRoundAbs: 0,
      eBeyondMax: initInfo.boundStatus === 'CERTIFIED' ? eBeyondInitTrunc : Infinity,
      eUnknownInitial,
      unknownMinMode: initInfo.unknownMinMode,
      muUnknownMin,
      lastTime: 0,
      valid: initInfo.boundStatus === 'CERTIFIED',
    };
    if (useLedger && ledger.valid) {
      for (let k = currentM; k < maxActiveM; k++) {
        ledger.dx[k] = k < initInfo.knownPrefixX ? initial.coeffsX[k] : 0;
        ledger.dz[k] = k < initInfo.knownPrefixZ ? initial.coeffsZ[k] : 0;
        ledgerOperations++;
      }
    }

    let targetStatus: TargetResolutionStatus =
      boundStatus === 'CERTIFIED' ? 'RESOLVED' : 'UNAUFGELÖST';
    let unresolvedReason: string | undefined =
      boundStatus === 'CERTIFIED'
        ? undefined
        : `Anfangszustand ohne zertifizierte Tail-Schranke (Status: ${boundStatus})`;

    let lastSwitchTime = -Infinity;
    let stepsSinceSwitch = config.minDwellSteps;
    let hadPriorCoarseningOrTruncation = eTruncInit > 0;

    // Initial state budget check at t = 0
    const initObs = computeObservablesFromEigenCoeffs(cx, cz, lc, params);
    const initMomX = params.depth * initObs.uBar;
    const initMomZ = params.depth * initObs.vBar;
    const initKinetic = initObs.kineticTotal;
    const initUNorm = modalVelocityNorm(cx, cz, currentM);
    const initEnv = useLedger
      ? computeLedgerErrorEnvelope(
          scaledPairNorm(ledger.dx, ledger.dz, maxActiveM),
          ledger.dRoundAbs,
          ledger.eBeyondMax,
          ledger.eUnknownInitial,
          ledger.unknownMinMode,
          boundStatus,
          initUNorm,
          initUNorm,
          lcMax,
          params,
          config.budget,
        )
      : computeErrorEnvelope(
          eInSpace,
          eTail,
          eUnknownInitial,
          boundStatus,
          initUNorm,
          initUNorm,
          params,
          config.budget,
        );
    let maxIntervalBudgetRatio = initEnv.intervalMaxBudgetRatio;
    if (boundStatus === 'CERTIFIED' && initEnv.budgetRatio > 1.0 && isFixed) {
      targetStatus = 'UNAUFGELÖST';
      unresolvedReason = `Anfangszustand bei t=0 überschreitet Budget (ratio=${initEnv.budgetRatio.toFixed(3)})`;
    }

    let cumPhysicalForcingX = 0;
    let cumPhysicalForcingZ = 0;
    let cumProjectedForcingX = 0;
    let cumProjectedForcingZ = 0;
    let cumMissingBasisForcingX = 0;
    let cumMissingBasisForcingZ = 0;
    let cumWallShearX = 0;
    let cumWallShearZ = 0;
    let cumTransferMomentumJumpX = 0;
    let cumTransferMomentumJumpZ = 0;
    let cumForcingWork = 0;
    let cumViscousDissipation = 0;
    let cumModelReductionEnergyLoss = 0;

    const samples: AdaptiveTimeSample[] = [];
    const initProf = evaluateEigenProfile(cx, cz, lc, ySample, params.depth, sinTable);
    samples.push({
      time: 0,
      activeM: currentM,
      coeffsX: Float64Array.from(cx),
      coeffsZ: Float64Array.from(cz),
      observables: initObs,
      uProfile: initProf.u,
      vProfile: initProf.v,
      envelope: initEnv,
    });

    let runSteps = 0;
    let runModeSteps = 0;
    let triggerReplayNextM: number | null = null;
    let triggerReplayUntilTime = -Infinity;

    for (let stepIdx = 0; stepIdx < schedule.length; stepIdx++) {
      const seg = schedule[stepIdx];
      const { tStart, dt, ax, az } = seg;

      // Chronology integrity check for causal signed ledger
      if (useLedger && ledger.valid && Math.abs(tStart - ledger.lastTime) > 1e-12) {
        ledger.valid = false;
        boundStatus = 'UNKNOWN';
      }

      const predictForCandidate = (
        cX: Float64Array,
        cZ: Float64Array,
        candM: number,
        lcCand: EigenLevelConstants,
        scalarEIn: number,
        scalarMuIn: number,
        scalarETail: number,
        candDx?: Float64Array,
        candDz?: Float64Array,
        candDRound?: number,
      ): ErrorEnvelopeSnapshot => {
        if (useLedger) {
          const out = predictNextStepIntervalEnvelopeLedger(
            cX,
            cZ,
            candDx ?? ledger.dx,
            candDz ?? ledger.dz,
            candDRound ?? ledger.dRoundAbs,
            ledger.eBeyondMax,
            ledger.eUnknownInitial,
            ledger.unknownMinMode,
            ledger.muUnknownMin,
            ledger.valid,
            boundStatus,
            candM,
            lcMax,
            params,
            ax,
            az,
            dt,
            config.budget,
            subdivisions,
            propCache,
          );
          ledgerOperations += out.ops;
          return out.envelope;
        }
        return predictNextStepIntervalEnvelope(
          cX,
          cZ,
          scalarEIn,
          scalarMuIn,
          scalarETail,
          eUnknownInitial,
          muUnknownMin,
          boundStatus,
          lcCand,
          params,
          ax,
          az,
          dt,
          config.budget,
          subdivisions,
          propCache,
        );
      };

      // ---- Adaptive Model-Switch Controller (skipped in fixedLevel mode) ----
      let stepIntervalRatio = 0;
      if (!isFixed) {
        candidateEvaluations++;
        const predCurr = predictForCandidate(cx, cz, currentM, lc, eInSpace, muInSpace, eTail);
        stepIntervalRatio = predCurr.intervalMaxBudgetRatio;

        if (boundStatus !== 'CERTIFIED') {
          const maxM = levels[levels.length - 1];
          if (currentM < maxM) {
            const up = buildUpgradeTransfer(cx, cz, eInSpace, muInSpace, eTail, lc, maxM);
            attemptSwitches.push({
              attemptId,
              committed: true,
              time: tStart,
              stepIndex: stepIdx,
              fromM: currentM,
              toM: maxM,
              status: 'ACCEPTED_UPGRADE',
              reason: `Uncertified state (${boundStatus}): escalate to max M=${maxM}, no downgrade`,
              budgetRatioBefore: predCurr.intervalMaxBudgetRatio,
              budgetRatioAfter: Infinity,
              deltaMomentumX: 0,
              deltaMomentumZ: 0,
              deltaKineticEnergy: 0,
              transferErrorNorm: 0,
            });
            cx = up.cxNew;
            cz = up.czNew;
            currentM = maxM;
            lc = levelMap.get(currentM)!;
            lastSwitchTime = tStart;
            stepsSinceSwitch = 0;
          }
          targetStatus = 'UNAUFGELÖST';
          unresolvedReason = `Unzertifizierter Zustand (${boundStatus}): keine sichere Herabstufung möglich`;
        } else if (predCurr.intervalMaxBudgetRatio > 1.0) {
          let chosenM: number | null = null;
          let chosenUp: TransferCandidate | null = null;
          let chosenPred: ErrorEnvelopeSnapshot | null = null;

          for (const candM of levels) {
            if (candM <= currentM) continue;
            const lcCand = levelMap.get(candM)!;
            const upCand = buildUpgradeTransfer(cx, cz, eInSpace, muInSpace, eTail, lc, candM);
            candidateEvaluations++;
            // On zero-padded upgrade, c_repr_old - c_repr_new === 0, so signed ledger dx/dz is unchanged!
            const predCand = predictForCandidate(
              upCand.cxNew,
              upCand.czNew,
              candM,
              lcCand,
              upCand.eInSpaceNew,
              upCand.muInSpaceNew,
              upCand.eTailNew,
            );
            if (predCand.intervalMaxBudgetRatio <= 1.0) {
              chosenM = candM;
              chosenUp = upCand;
              chosenPred = predCand;
              break;
            }
          }

          if (chosenM !== null && chosenUp !== null && chosenPred !== null) {
            attemptSwitches.push({
              attemptId,
              committed: true,
              time: tStart,
              stepIndex: stepIdx,
              fromM: currentM,
              toM: chosenM,
              status: 'ACCEPTED_UPGRADE',
              reason: `Interval budgetRatio ${predCurr.intervalMaxBudgetRatio.toFixed(3)} > 1.0 -> upgrade to M=${chosenM}`,
              budgetRatioBefore: predCurr.intervalMaxBudgetRatio,
              budgetRatioAfter: chosenPred.intervalMaxBudgetRatio,
              deltaMomentumX: 0,
              deltaMomentumZ: 0,
              deltaKineticEnergy: 0,
              transferErrorNorm: 0,
            });
            cx = chosenUp.cxNew;
            cz = chosenUp.czNew;
            eInSpace = chosenUp.eInSpaceNew;
            muInSpace = chosenUp.muInSpaceNew;
            eTail = chosenUp.eTailNew;
            currentM = chosenM;
            lc = levelMap.get(currentM)!;
            lastSwitchTime = tStart;
            stepsSinceSwitch = 0;
            stepIntervalRatio = chosenPred.intervalMaxBudgetRatio;
          } else {
            const maxM = levels[levels.length - 1];
            const hasRecoverablePriorLoss = useLedger
              ? hadPriorCoarseningOrTruncation || scaledPairNorm(ledger.dx, ledger.dz, maxActiveM) > 0
              : hadPriorCoarseningOrTruncation || eInSpace > 0 || eTail > 0;
            if (hasRecoverablePriorLoss && replayCount < maxReplays && startM < maxM) {
              const nextStartIdx = levels.findIndex((m) => m > startM);
              const nextStartM = nextStartIdx >= 0 ? levels[nextStartIdx] : maxM;
              attemptSwitches.push({
                attemptId,
                committed: false,
                time: tStart,
                stepIndex: stepIdx,
                fromM: currentM,
                toM: nextStartM,
                status: 'REPLAY_TRIGGERED',
                reason: `Offline replay from t=0 at M=${nextStartM} (interval ratio=${predCurr.intervalMaxBudgetRatio.toFixed(3)} infeasible)`,
                budgetRatioBefore: predCurr.intervalMaxBudgetRatio,
                budgetRatioAfter: NaN,
                deltaMomentumX: 0,
                deltaMomentumZ: 0,
                deltaKineticEnergy: 0,
                transferErrorNorm: 0,
              });
              triggerReplayNextM = nextStartM;
              triggerReplayUntilTime = tStart;
              break;
            }

            if (currentM < maxM) {
              const upMax = buildUpgradeTransfer(cx, cz, eInSpace, muInSpace, eTail, lc, maxM);
              const lcMaxCand = levelMap.get(maxM)!;
              candidateEvaluations++;
              const predMax = predictForCandidate(
                upMax.cxNew,
                upMax.czNew,
                maxM,
                lcMaxCand,
                upMax.eInSpaceNew,
                upMax.muInSpaceNew,
                upMax.eTailNew,
              );
              attemptSwitches.push({
                attemptId,
                committed: true,
                time: tStart,
                stepIndex: stepIdx,
                fromM: currentM,
                toM: maxM,
                status: 'ACCEPTED_UPGRADE',
                reason: `Budget exceeded even at M=${maxM} (interval ratio=${predMax.intervalMaxBudgetRatio.toFixed(3)}): escalate & mark UNAUFGELÖST`,
                budgetRatioBefore: predCurr.intervalMaxBudgetRatio,
                budgetRatioAfter: predMax.intervalMaxBudgetRatio,
                deltaMomentumX: 0,
                deltaMomentumZ: 0,
                deltaKineticEnergy: 0,
                transferErrorNorm: 0,
              });
              cx = upMax.cxNew;
              cz = upMax.czNew;
              eInSpace = upMax.eInSpaceNew;
              muInSpace = upMax.muInSpaceNew;
              eTail = upMax.eTailNew;
              currentM = maxM;
              lc = lcMaxCand;
              lastSwitchTime = tStart;
              stepsSinceSwitch = 0;
              stepIntervalRatio = predMax.intervalMaxBudgetRatio;
            }
            targetStatus = 'UNAUFGELÖST';
            unresolvedReason = `Fehlerbudget im Intervall ab t=${tStart.toFixed(4)}s selbst auf höchster Stufe M=${maxM} überschritten`;
          }
        } else {
          const dwellOk =
            tStart - lastSwitchTime >= config.minDwellTime - 1e-12 &&
            stepsSinceSwitch >= config.minDwellSteps;
          const activeFloorM = tStart <= replayFloorUntilTime + 1e-12 ? replayFloorM : levels[0];

          if (
            dwellOk &&
            currentM > activeFloorM &&
            predCurr.intervalMaxBudgetRatio <= config.downRatioThreshold
          ) {
            for (const candM of levels) {
              if (candM < activeFloorM) continue;
              if (candM >= currentM) break;
              const lcCand = levelMap.get(candM)!;
              transferEvaluations++;
              const down = buildDowngradeTransfer(
                cx,
                cz,
                eInSpace,
                muInSpace,
                eTail,
                lc,
                lcCand,
                params,
              );

              let candDx: Float64Array | undefined;
              let candDz: Float64Array | undefined;
              let candDRound: number | undefined;
              if (useLedger) {
                // Signed transfer update: d_k_new = d_k_old + (c_repr_old,k - c_repr_new,k)
                // Plus conservative additive Float64 rounding account for cancellation/addition
                candDx = Float64Array.from(ledger.dx);
                candDz = Float64Array.from(ledger.dz);
                let transferMagAcc = 0;
                for (let k = 0; k < currentM; k++) {
                  const newX = k < candM ? down.cxNew[k] : 0;
                  const newZ = k < candM ? down.czNew[k] : 0;
                  const oldDx = candDx[k];
                  const oldDz = candDz[k];
                  candDx[k] = oldDx + (cx[k] - newX);
                  candDz[k] = oldDz + (cz[k] - newZ);
                  const mx = Math.abs(oldDx) + Math.abs(cx[k]) + Math.abs(newX);
                  const mz = Math.abs(oldDz) + Math.abs(cz[k]) + Math.abs(newZ);
                  if (mx !== 0 || mz !== 0) {
                    transferMagAcc = Math.hypot(transferMagAcc, mx, mz);
                  }
                  ledgerOperations++;
                }
                const transferRoundAdd = mulUpperPositive(8 * EPS_ROUND, transferMagAcc);
                candDRound = roundUpNonNeg(ledger.dRoundAbs + transferRoundAdd);
              }

              candidateEvaluations++;
              const predCand = predictForCandidate(
                down.cxNew,
                down.czNew,
                candM,
                lcCand,
                down.eInSpaceNew,
                down.muInSpaceNew,
                down.eTailNew,
                candDx,
                candDz,
                candDRound,
              );

              if (predCand.intervalMaxBudgetRatio > config.downRatioThreshold) {
                continue;
              }

              if (down.energyIncreased) {
                attemptSwitches.push({
                  attemptId,
                  committed: true,
                  time: tStart,
                  stepIndex: stepIdx,
                  fromM: currentM,
                  toM: candM,
                  status: 'REJECTED_ENERGY_INCREASE',
                  reason: `Downgrade M=${currentM}->${candM} rejected: kinetic energy would increase by +${down.deltaKineticEnergy.toExponential(3)} J/m²`,
                  budgetRatioBefore: predCurr.intervalMaxBudgetRatio,
                  budgetRatioAfter: predCand.intervalMaxBudgetRatio,
                  deltaMomentumX: down.deltaMomentumX,
                  deltaMomentumZ: down.deltaMomentumZ,
                  deltaKineticEnergy: down.deltaKineticEnergy,
                  transferErrorNorm: down.transferErrorNorm,
                });
                continue;
              }

              attemptSwitches.push({
                attemptId,
                committed: true,
                time: tStart,
                stepIndex: stepIdx,
                fromM: currentM,
                toM: candM,
                status: 'ACCEPTED_DOWNGRADE',
                reason: `Interval budgetRatio ${predCand.intervalMaxBudgetRatio.toFixed(3)} <= ${config.downRatioThreshold} & ΔK=${down.deltaKineticEnergy.toExponential(2)} <= 0`,
                budgetRatioBefore: predCurr.intervalMaxBudgetRatio,
                budgetRatioAfter: predCand.intervalMaxBudgetRatio,
                deltaMomentumX: down.deltaMomentumX,
                deltaMomentumZ: down.deltaMomentumZ,
                deltaKineticEnergy: down.deltaKineticEnergy,
                transferErrorNorm: down.transferErrorNorm,
              });
              cx = down.cxNew;
              cz = down.czNew;
              eInSpace = down.eInSpaceNew;
              muInSpace = down.muInSpaceNew;
              eTail = down.eTailNew;
              if (useLedger && candDx !== undefined && candDz !== undefined && candDRound !== undefined) {
                ledger.dx = candDx;
                ledger.dz = candDz;
                ledger.dRoundAbs = candDRound;
              }
              cumTransferMomentumJumpX += down.deltaMomentumX;
              cumTransferMomentumJumpZ += down.deltaMomentumZ;
              cumModelReductionEnergyLoss += Math.max(0, -down.deltaKineticEnergy);
              hadPriorCoarseningOrTruncation = true;
              currentM = candM;
              lc = lcCand;
              lastSwitchTime = tStart;
              stepsSinceSwitch = 0;
              stepIntervalRatio = predCand.intervalMaxBudgetRatio;
              break;
            }
          }
        }
      } else {
        const predFixed = predictForCandidate(cx, cz, currentM, lc, eInSpace, muInSpace, eTail);
        stepIntervalRatio = predFixed.intervalMaxBudgetRatio;
      }

      if (stepIntervalRatio > maxIntervalBudgetRatio) {
        maxIntervalBudgetRatio = stepIntervalRatio;
      }

      // ---- Exact Modal Time Step on Constant-Forcing Segment ----
      const M = currentM;
      const { depth: h, density: rho } = params;
      let stepWallX = 0;
      let stepWallZ = 0;
      let stepWork = 0;
      let stepDiss = 0;

      const stepProp = propCache !== undefined ? getOrBuildPropagator(propCache, lc, dt) : undefined;

      for (let k = 0; k < M; k++) {
        const mu = lc.mu[k];
        const g = lc.gamma[k];
        const dec = stepProp !== undefined ? stepProp.dec[k] : Math.exp(-mu * dt);
        const p1 = stepProp !== undefined ? stepProp.phi1[k] : stablePhi1(mu, dt);
        const p2 = stepProp !== undefined ? stepProp.phi2[k] : stablePhi2(mu, dt);
        const p1Two = stepProp !== undefined ? stepProp.phi1TwoMu[k] : undefined;

        const c0x = cx[k];
        const c0z = cz[k];
        const fx = ax * g;
        const fz = az * g;

        const c1x = c0x * dec + fx * p1;
        const c1z = c0z * dec + fz * p1;

        const intCx = c0x * p1 + fx * p2;
        const intCz = c0z * p1 + fz * p2;

        stepWallX += h * mu * g * intCx;
        stepWallZ += h * mu * g * intCz;
        stepWork += rho * h * (fx * intCx + fz * intCz);
        const intSqX = exactModalSqIntegral(c0x, fx, mu, dt, p1, p1Two);
        const intSqZ = exactModalSqIntegral(c0z, fz, mu, dt, p1, p1Two);
        stepDiss += rho * h * mu * (intSqX + intSqZ);

        cx[k] = c1x;
        cz[k] = c1z;
      }

      cumPhysicalForcingX += h * ax * dt;
      cumPhysicalForcingZ += h * az * dt;
      cumProjectedForcingX += h * lc.gammaSqSum * ax * dt;
      cumProjectedForcingZ += h * lc.gammaSqSum * az * dt;
      cumMissingBasisForcingX += h * (1 - lc.gammaSqSum) * ax * dt;
      cumMissingBasisForcingZ += h * (1 - lc.gammaSqSum) * az * dt;
      cumWallShearX += stepWallX;
      cumWallShearZ += stepWallZ;
      cumForcingWork += stepWork;
      cumViscousDissipation += stepDiss;

      if (boundStatus === 'CERTIFIED') {
        const aNorm = Math.hypot(ax, az);
        const decUnkStep = decayFactorUpper(muUnknownMin, dt);
        if (useLedger && ledger.valid) {
          const stepPropMax =
            propCache !== undefined ? getOrBuildPropagator(propCache, lcMax, dt) : undefined;
          let allFinite = true;
          let stepRoundMagAcc = 0;
          let underflowFloorAcc = 0;
          for (let k = 0; k < M; k++) {
            const dec = stepPropMax !== undefined ? stepPropMax.dec[k] : Math.exp(-lcMax.mu[k] * dt);
            const dx0 = ledger.dx[k];
            const dz0 = ledger.dz[k];
            const dx1 = dx0 * dec;
            const dz1 = dz0 * dec;
            if (dx0 !== 0 || dz0 !== 0) {
              stepRoundMagAcc = Math.hypot(stepRoundMagAcc, dx1, dz1);
              if ((dx0 !== 0 && dx1 === 0) || (dz0 !== 0 && dz1 === 0)) {
                underflowFloorAcc = Math.hypot(underflowFloorAcc, Number.MIN_VALUE);
              }
            }
            ledger.dx[k] = dx1;
            ledger.dz[k] = dz1;
            if (!Number.isFinite(dx1) || !Number.isFinite(dz1)) allFinite = false;
            ledgerOperations++;
          }
          for (let k = M; k < maxActiveM; k++) {
            const dec = stepPropMax !== undefined ? stepPropMax.dec[k] : Math.exp(-lcMax.mu[k] * dt);
            const p1 = stepPropMax !== undefined ? stepPropMax.phi1[k] : stablePhi1(lcMax.mu[k], dt);
            const g = lcMax.gamma[k];
            const dx0 = ledger.dx[k];
            const dz0 = ledger.dz[k];
            const termDecX = dx0 * dec;
            const termDecZ = dz0 * dec;
            const termForcX = ax * g * p1;
            const termForcZ = az * g * p1;
            const dx1 = termDecX + termForcX;
            const dz1 = termDecZ + termForcZ;
            if (termDecX !== 0 || termForcX !== 0 || termDecZ !== 0 || termForcZ !== 0) {
              stepRoundMagAcc = Math.hypot(
                stepRoundMagAcc,
                Math.abs(termDecX) + Math.abs(termForcX),
                Math.abs(termDecZ) + Math.abs(termForcZ),
              );
              if ((dx0 !== 0 && termDecX === 0) || (dz0 !== 0 && termDecZ === 0)) {
                underflowFloorAcc = Math.hypot(underflowFloorAcc, Number.MIN_VALUE);
              }
            }
            ledger.dx[k] = dx1;
            ledger.dz[k] = dz1;
            if (!Number.isFinite(dx1) || !Number.isFinite(dz1)) allFinite = false;
            ledgerOperations++;
          }
          const dec0Step = decayFactorUpper(lcMax.mu0, dt);
          const roundAdd = roundUpNonNeg(mulUpperPositive(16 * EPS_ROUND, stepRoundMagAcc) + underflowFloorAcc);
          ledger.dRoundAbs = roundUpNonNeg(mulUpperPositive(dec0Step, ledger.dRoundAbs) + roundAdd);

          const decB =
            stepPropMax !== undefined
              ? stepPropMax.decMUpper
              : decayFactorUpper(lcMax.muFirstOmitted, dt);
          const intB =
            stepPropMax !== undefined
              ? stepPropMax.intMUpper
              : decayIntegralUpper(lcMax.muFirstOmitted, dt);
          const resB = roundUpNonNeg(lcMax.gammaPerp * aNorm);
          const bDec = mulUpperPositive(decB, ledger.eBeyondMax);
          const bAdd = mulUpperPositive(intB, resB);
          ledger.eBeyondMax = roundUpNonNeg(bDec + bAdd);
          ledger.eUnknownInitial = mulUpperPositive(decUnkStep, ledger.eUnknownInitial);
          eUnknownInitial = ledger.eUnknownInitial;
          ledger.lastTime = seg.tEnd;
          if (
            !allFinite ||
            !Number.isFinite(ledger.dRoundAbs) ||
            !Number.isFinite(ledger.eBeyondMax) ||
            !Number.isFinite(ledger.eUnknownInitial) ||
            ledger.dRoundAbs < 0 ||
            ledger.eBeyondMax < 0 ||
            ledger.eUnknownInitial < 0
          ) {
            ledger.valid = false;
            boundStatus = 'UNKNOWN';
          }
        } else {
          const effMuIn = Number.isFinite(muInSpace) ? muInSpace : lc.mu0;
          const decIn = decayFactorUpper(effMuIn, dt);
          const decM = stepProp !== undefined ? stepProp.decMUpper : decayFactorUpper(lc.muFirstOmitted, dt);
          const intM = stepProp !== undefined ? stepProp.intMUpper : decayIntegralUpper(lc.muFirstOmitted, dt);
          const resM = roundUpNonNeg(lc.gammaPerp * aNorm);
          eInSpace = mulUpperPositive(decIn, eInSpace);
          const tailDec = mulUpperPositive(decM, eTail);
          const tailAdd = mulUpperPositive(intM, resM);
          eTail = roundUpNonNeg(tailDec + tailAdd);
          eUnknownInitial = mulUpperPositive(decUnkStep, eUnknownInitial);
          if (
            !Number.isFinite(eInSpace) ||
            !Number.isFinite(eTail) ||
            !Number.isFinite(eUnknownInitial) ||
            eInSpace < 0 ||
            eTail < 0 ||
            eUnknownInitial < 0
          ) {
            boundStatus = 'UNKNOWN';
          }
        }
      }

      runSteps++;
      runModeSteps += M;
      totalStepsWithReplays++;
      totalModeStepsWithReplays += M;
      stepsSinceSwitch++;

      const obsNow = computeObservablesFromEigenCoeffs(cx, cz, lc, params);
      const profNow = evaluateEigenProfile(cx, cz, lc, ySample, h, sinTable);
      const uNormNow = modalVelocityNorm(cx, cz, M);
      const envNow = useLedger
        ? computeLedgerErrorEnvelope(
            ledger.valid ? scaledPairNorm(ledger.dx, ledger.dz, maxActiveM) : Infinity,
            ledger.valid ? ledger.dRoundAbs : Infinity,
            ledger.eBeyondMax,
            ledger.eUnknownInitial,
            ledger.unknownMinMode,
            ledger.valid ? boundStatus : 'UNKNOWN',
            uNormNow,
            uNormNow,
            lcMax,
            params,
            config.budget,
            stepIntervalRatio,
          )
        : computeErrorEnvelope(
            eInSpace,
            eTail,
            eUnknownInitial,
            boundStatus,
            uNormNow,
            uNormNow,
            params,
            config.budget,
            stepIntervalRatio,
          );

      if (isFixed && (boundStatus !== 'CERTIFIED' || envNow.intervalMaxBudgetRatio > 1.0)) {
        targetStatus = 'UNAUFGELÖST';
        unresolvedReason =
          boundStatus !== 'CERTIFIED'
            ? `Unzertifizierter Zustand (${boundStatus})`
            : `Festes M=${M} überschreitet Intervall-Fehlerbudget (ratio=${envNow.intervalMaxBudgetRatio.toFixed(3)})`;
      }

      samples.push({
        time: seg.tEnd,
        activeM: M,
        coeffsX: Float64Array.from(cx),
        coeffsZ: Float64Array.from(cz),
        observables: obsNow,
        uProfile: profNow.u,
        vProfile: profNow.v,
        envelope: envNow,
      });
    }

    if (triggerReplayNextM !== null) {
      for (const sw of attemptSwitches) {
        sw.committed = false;
      }
      abortedAttempts.push({
        attemptId,
        startM,
        abortTime: triggerReplayUntilTime,
        stepsExecuted: runSteps,
        modeStepsExecuted: runModeSteps,
        switches: attemptSwitches,
      });
      attemptId++;
      replayCount++;
      startM = triggerReplayNextM;
      replayFloorM = Math.max(replayFloorM, triggerReplayNextM);
      replayFloorUntilTime = Math.max(replayFloorUntilTime, triggerReplayUntilTime);
      continue;
    }

    const committedTrajectoryComplete =
      samples.length === schedule.length + 1 &&
      Math.abs(samples[0].time) <= 1e-15 &&
      Math.abs(samples[samples.length - 1].time - expectedTargetTime) <= 1e-12;
    if (!committedTrajectoryComplete) {
      targetStatus = 'UNAUFGELÖST';
      unresolvedReason = 'Unvollständige Zeitreihe oder Zielzeit nicht erreicht';
    }

    const finalObs = samples[samples.length - 1].observables;
    const finalEnv = samples[samples.length - 1].envelope;
    const finalMomX = params.depth * finalObs.uBar;
    const finalMomZ = params.depth * finalObs.vBar;
    const deltaMomentumX = finalMomX - initMomX;
    const deltaMomentumZ = finalMomZ - initMomZ;
    const deltaKineticEnergy = finalObs.kineticTotal - initKinetic;

    const discreteMomentumResidualX =
      deltaMomentumX - (cumProjectedForcingX - cumWallShearX + cumTransferMomentumJumpX);
    const discreteMomentumResidualZ =
      deltaMomentumZ - (cumProjectedForcingZ - cumWallShearZ + cumTransferMomentumJumpZ);
    const discreteEnergyResidual =
      deltaKineticEnergy - (cumForcingWork - cumViscousDissipation - cumModelReductionEnergyLoss);

    let acceptedUpgrades = 0;
    let acceptedDowngrades = 0;
    let rejectedEnergyIncreases = 0;
    let rejectedBudgetDowngrades = 0;
    let rejectedUncertifiedDowngrades = 0;
    for (const sw of attemptSwitches) {
      if (sw.status === 'ACCEPTED_UPGRADE') acceptedUpgrades++;
      else if (sw.status === 'ACCEPTED_DOWNGRADE') acceptedDowngrades++;
      else if (sw.status === 'REJECTED_ENERGY_INCREASE') rejectedEnergyIncreases++;
      else if (sw.status === 'REJECTED_BUDGET_EXCEEDED') rejectedBudgetDowngrades++;
      else if (sw.status === 'REJECTED_UNCERTIFIED_STATE') rejectedUncertifiedDowngrades++;
    }

    return {
      targetStatus,
      unresolvedReason,
      committedAttemptId: attemptId,
      committedTrajectoryComplete,
      isOfflineReplayFromT0: replayCount > 0,
      finalTime: samples[samples.length - 1].time,
      finalM: currentM,
      steps: runSteps,
      totalStepsWithReplays,
      modeSteps: runModeSteps,
      totalModeStepsWithReplays,
      candidateEvaluations,
      transferEvaluations,
      ledgerOperations,
      ledgerMemoryBytes,
      replayCount,
      wallMs: performance.now() - tWallStart,
      optimizationMode,
      errorTrackerMode,
      exactLogicalRest,
      envelopeCaveat: useLedger
        ? 'Kausales signiertes Modal-Fehlergedächtnis (0..Mmax-1) orthogonal kombiniert mit Restschranke (k>=Mmax); relative Toleranz bezogen auf u_M; Float64-Rundung konservativ abgesichert, keine formale Intervallarithmetik-Zertifizierung.'
        : 'Kontinuierliche PDE-Intervallhülle (R0.5a skalar) auf analytischer Eigenbasis (relative Toleranz bezogen auf u_M) mit konservativer Aufwärtsrundung; keine formale Intervallarithmetik-Garantie.',
      ySample: Float64Array.from(ySample),
      switches: attemptSwitches,
      abortedAttempts,
      acceptedUpgrades,
      acceptedDowngrades,
      rejectedEnergyIncreases,
      rejectedBudgetDowngrades,
      rejectedUncertifiedDowngrades,
      balance: {
        deltaMomentumX,
        deltaMomentumZ,
        cumPhysicalForcingX,
        cumPhysicalForcingZ,
        cumProjectedForcingX,
        cumProjectedForcingZ,
        cumMissingBasisForcingX,
        cumMissingBasisForcingZ,
        cumWallShearX,
        cumWallShearZ,
        cumTransferMomentumJumpX,
        cumTransferMomentumJumpZ,
        discreteMomentumResidualX,
        discreteMomentumResidualZ,
        deltaKineticEnergy,
        cumForcingWork,
        cumViscousDissipation,
        cumModelReductionEnergyLoss,
        discreteEnergyResidual,
      },
      finalObservables: finalObs,
      finalEnvelope: finalEnv,
      maxIntervalBudgetRatio,
      samples,
    };
  }
}

// ============================================================================
// 9. INDEPENDENT ANALYTICAL MODAL REFERENCE (NEVER RUNTIME INPUT!)
// ============================================================================

export type AnalyticalReferenceSample = {
  time: number;
  coeffsX: Float64Array;
  coeffsZ: Float64Array;
  observables: ColumnObservables;
  uProfile: Float64Array;
  vProfile: Float64Array;
  /** Per-timestamp conservative upper bound ε_ref(t_n) = refForcedTailBound + refUnknownInitialBound [m/s] */
  refTailBound: number;
  /** Separate homogeneous unknown initial remainder in the reference decaying at μ_{k_min} [m/s] */
  refUnknownInitialBound: number;
};

export type AnalyticalReferenceResult = {
  nRefModes: number;
  wallMs: number;
  ySampleLength: number;
  ySample: Float64Array;
  targetTime: number;
  referenceTruncationBound: number;
  samples: AnalyticalReferenceSample[];
};

export function evaluateIndependentAnalyticalReference(
  params: VerticalColumnParams,
  initial: AnalyticalModalInitialSpec,
  forcingSegments: PiecewiseConstantForcingSegment[],
  dt: number,
  ySample: Float64Array,
  nRefModes = 128,
): AnalyticalReferenceResult {
  const t0 = performance.now();
  validateYSample(ySample, params.depth);
  const initInfo = validateInitialSpec(initial);
  const M = Math.max(nRefModes, initial.coeffsX.length, initial.coeffsZ.length);
  const lc = buildEigenLevelConstants(M, params);
  const schedule = buildStepSchedule(forcingSegments, dt);
  const sinTable = buildBasisSinTable(M, ySample, params.depth);
  const muUnknownMin = eigenDecayRate(initInfo.unknownMinMode, params);

  const cx = new Float64Array(M);
  const cz = new Float64Array(M);
  for (let k = 0; k < M; k++) {
    cx[k] = k < initInfo.knownPrefixX ? initial.coeffsX[k] : 0;
    cz[k] = k < initInfo.knownPrefixZ ? initial.coeffsZ[k] : 0;
  }

  // Strictly separate forced high-mode truncation (k >= M, μ_M) from unknown initial remainder (k >= k_min, μ_{k_min}).
  // An uncertified/unknown initial remainder is NEVER treated as 0.
  let refForcedTailBound = 0;
  let refUnknownInitialBound =
    initInfo.boundStatus === 'CERTIFIED' ? initInfo.tailBound : Infinity;
  let refTailBound = Number.isFinite(refUnknownInitialBound)
    ? roundUpNonNeg(refForcedTailBound + refUnknownInitialBound)
    : Infinity;

  const samples: AnalyticalReferenceSample[] = [];
  const initObs = computeObservablesFromEigenCoeffs(cx, cz, lc, params);
  const initProf = evaluateEigenProfile(cx, cz, lc, ySample, params.depth, sinTable);
  samples.push({
    time: 0,
    coeffsX: Float64Array.from(cx),
    coeffsZ: Float64Array.from(cz),
    observables: initObs,
    uProfile: initProf.u,
    vProfile: initProf.v,
    refTailBound,
    refUnknownInitialBound,
  });

  for (const seg of schedule) {
    const { dt: stepDt, ax, az } = seg;
    for (let k = 0; k < M; k++) {
      const mu = lc.mu[k];
      const g = lc.gamma[k];
      const dec = Math.exp(-mu * stepDt);
      const p1 = stablePhi1(mu, stepDt);
      cx[k] = cx[k] * dec + ax * g * p1;
      cz[k] = cz[k] * dec + az * g * p1;
    }
    const aNorm = Math.hypot(ax, az);
    const forcedDec = mulUpperPositive(decayFactorUpper(lc.muFirstOmitted, stepDt), refForcedTailBound);
    const forcedAdd = mulUpperPositive(
      decayIntegralUpper(lc.muFirstOmitted, stepDt),
      roundUpNonNeg(lc.gammaPerp * aNorm),
    );
    refForcedTailBound = roundUpNonNeg(forcedDec + forcedAdd);
    refUnknownInitialBound = Number.isFinite(refUnknownInitialBound)
      ? mulUpperPositive(decayFactorUpper(muUnknownMin, stepDt), refUnknownInitialBound)
      : Infinity;
    refTailBound = Number.isFinite(refUnknownInitialBound)
      ? roundUpNonNeg(refForcedTailBound + refUnknownInitialBound)
      : Infinity;

    const obs = computeObservablesFromEigenCoeffs(cx, cz, lc, params);
    const prof = evaluateEigenProfile(cx, cz, lc, ySample, params.depth, sinTable);
    samples.push({
      time: seg.tEnd,
      coeffsX: Float64Array.from(cx),
      coeffsZ: Float64Array.from(cz),
      observables: obs,
      uProfile: prof.u,
      vProfile: prof.v,
      refTailBound,
      refUnknownInitialBound,
    });
  }

  return {
    nRefModes: M,
    wallMs: performance.now() - t0,
    ySampleLength: ySample.length,
    ySample: Float64Array.from(ySample),
    targetTime: forcingSegments[forcingSegments.length - 1].tEnd,
    referenceTruncationBound: refTailBound,
    samples,
  };
}

// ============================================================================
// 10. HARDENED FULL-TIME-SERIES REFERENCE COMPARISON (ALL 4 ENVELOPES + ε_ref)
// ============================================================================

export type ComparisonValidityStatus = 'VALID' | 'INVALID';
export type EnvelopeVerificationStatus = 'VERIFIED' | 'UNBESTIMMT' | 'VIOLATED' | 'INVALID';

export type TimeSeriesErrorMetrics = {
  comparisonStatus: ComparisonValidityStatus;
  invalidReason?: string;
  /** Independent verification status of ALL 4 envelopes accounting for reference truncation ε_ref */
  envelopeVerificationStatus: EnvelopeVerificationStatus;
  envelopeVerificationNote: string;
  /** Exact orthonormal modal coefficient L2-RMS error (primary L2 metric) [m/s] */
  maxProfileRmsError: number;
  /** Separate 64-point discrete grid RMS error [m/s] */
  maxGridPointRmsError: number;
  maxMomentumXError: number;
  maxMomentumZError: number;
  maxMomentumError: number;
  maxFluxXXError: number;
  maxFluxZZError: number;
  maxFluxXZError: number;
  maxFluxError: number;
  maxEnergyError: number;
  /** Worst-case upper violation (measured + eps_ref - bound); <= 0 confirms envelope independently */
  maxEnvelopeViolationProfile: number;
  maxEnvelopeViolationMomentum: number;
  maxEnvelopeViolationFlux: number;
  maxEnvelopeViolationEnergy: number;
  /** Definite violation (max(0, measured - eps_ref) - bound); > 0 proves genuine envelope failure */
  definiteEnvelopeViolation: number;
  /** Maximum reference truncation uncertainty propagated to profile [m/s] */
  maxRefProfileUncertainty: number;
  evaluatedTimestamps: number;
  certifiedSampleCount: number;
  uncertifiedSampleCount: number;
  uncertifiedFraction: number;
};

function makeInvalidMetrics(reason: string): TimeSeriesErrorMetrics {
  return {
    comparisonStatus: 'INVALID',
    invalidReason: reason,
    envelopeVerificationStatus: 'INVALID',
    envelopeVerificationNote: reason,
    maxProfileRmsError: NaN,
    maxGridPointRmsError: NaN,
    maxMomentumXError: NaN,
    maxMomentumZError: NaN,
    maxMomentumError: NaN,
    maxFluxXXError: NaN,
    maxFluxZZError: NaN,
    maxFluxXZError: NaN,
    maxFluxError: NaN,
    maxEnergyError: NaN,
    maxEnvelopeViolationProfile: Infinity,
    maxEnvelopeViolationMomentum: Infinity,
    maxEnvelopeViolationFlux: Infinity,
    maxEnvelopeViolationEnergy: Infinity,
    definiteEnvelopeViolation: Infinity,
    maxRefProfileUncertainty: NaN,
    evaluatedTimestamps: 0,
    certifiedSampleCount: 0,
    uncertifiedSampleCount: 0,
    uncertifiedFraction: 1,
  };
}

function exactModalDiffNorm(
  cxA: Float64Array,
  czA: Float64Array,
  cxB: Float64Array,
  czB: Float64Array,
): number {
  const n = Math.max(cxA.length, czA.length, cxB.length, czB.length);
  let maxAbs = 0;
  for (let k = 0; k < n; k++) {
    const dx = Math.abs((k < cxA.length ? cxA[k] : 0) - (k < cxB.length ? cxB[k] : 0));
    const dz = Math.abs((k < czA.length ? czA[k] : 0) - (k < czB.length ? czB[k] : 0));
    if (!Number.isFinite(dx) || !Number.isFinite(dz)) return NaN;
    if (dx > maxAbs) maxAbs = dx;
    if (dz > maxAbs) maxAbs = dz;
  }
  if (maxAbs === 0) return 0;
  const inv = 1 / maxAbs;
  let sumSq = 0;
  for (let k = 0; k < n; k++) {
    const dx = ((k < cxA.length ? cxA[k] : 0) - (k < cxB.length ? cxB[k] : 0)) * inv;
    const dz = ((k < czA.length ? czA[k] : 0) - (k < czB.length ? czB[k] : 0)) * inv;
    sumSq += dx * dx + dz * dz;
  }
  return maxAbs * Math.sqrt(sumSq);
}

/** Overflow/underflow-safe discrete grid-point RMS difference sqrt((1/N) * sum(du^2 + dv^2)). */
function scaledGridDiffRms(
  uA: Float64Array,
  vA: Float64Array,
  uB: Float64Array,
  vB: Float64Array,
): number {
  const n = uA.length;
  let maxAbs = 0;
  for (let j = 0; j < n; j++) {
    const du = Math.abs(uA[j] - uB[j]);
    const dv = Math.abs(vA[j] - vB[j]);
    if (!Number.isFinite(du) || !Number.isFinite(dv)) return NaN;
    if (du > maxAbs) maxAbs = du;
    if (dv > maxAbs) maxAbs = dv;
  }
  if (maxAbs === 0) return 0;
  const inv = 1 / maxAbs;
  let sumSq = 0;
  for (let j = 0; j < n; j++) {
    const du = (uA[j] - uB[j]) * inv;
    const dv = (vA[j] - vB[j]) * inv;
    sumSq += du * du + dv * dv;
  }
  return maxAbs * Math.sqrt(sumSq / n);
}

export function compareTimeSeriesAgainstReference(
  run: AdaptiveColumnRunResult,
  ref: AnalyticalReferenceResult,
  params: VerticalColumnParams,
  timestampTol = 1e-12,
): TimeSeriesErrorMetrics {
  if (!run || !ref || !Array.isArray(run.samples) || !Array.isArray(ref.samples)) {
    return makeInvalidMetrics('Fehlende oder ungültige Zeitreihenobjekte');
  }
  if (run.samples.length === 0 || ref.samples.length === 0) {
    return makeInvalidMetrics('Leere Zeitreihe (0 Samples)');
  }
  if (run.samples.length !== ref.samples.length) {
    return makeInvalidMetrics(
      `Zeitreihenlänge stimmt nicht überein: run=${run.samples.length} vs ref=${ref.samples.length}`,
    );
  }
  if (Math.abs(run.samples[0].time) > timestampTol || Math.abs(ref.samples[0].time) > timestampTol) {
    return makeInvalidMetrics(
      `Zeitreihe beginnt nicht bei t=0: run=${run.samples[0].time}, ref=${ref.samples[0].time}`,
    );
  }
  const n = run.samples.length;
  const lastRunT = run.samples[n - 1].time;
  const lastRefT = ref.samples[n - 1].time;
  if (
    !Number.isFinite(lastRunT) ||
    !Number.isFinite(lastRefT) ||
    Math.abs(lastRunT - ref.targetTime) > timestampTol ||
    Math.abs(lastRefT - ref.targetTime) > timestampTol
  ) {
    return makeInvalidMetrics(
      `Zielzeit nicht erreicht: run=${lastRunT}, ref=${lastRefT}, erwartet=${ref.targetTime}`,
    );
  }

  const expectedNy = ref.ySampleLength;
  if (!Number.isInteger(expectedNy) || expectedNy <= 0) {
    return makeInvalidMetrics(`Ungültige Gittergröße ref.ySampleLength=${expectedNy}`);
  }
  if (
    !run.ySample ||
    !ref.ySample ||
    run.ySample.length !== expectedNy ||
    ref.ySample.length !== expectedNy
  ) {
    return makeInvalidMetrics(
      `Gitterkoordinaten-Länge fehlt oder weicht ab: run=${run.ySample?.length ?? 'none'} vs ref=${ref.ySample?.length ?? 'none'}`,
    );
  }
  const coordTol = 1e-12 * Math.max(1, params.depth);
  for (let j = 0; j < expectedNy; j++) {
    const yr = run.ySample[j];
    const yf = ref.ySample[j];
    if (!Number.isFinite(yr) || !Number.isFinite(yf) || Math.abs(yr - yf) > coordTol) {
      return makeInvalidMetrics(
        `Gitterkoordinaten-Abweichung bei Punkt ${j}: run=${yr}, ref=${yf} (Tol=${coordTol})`,
      );
    }
  }

  let maxProfileRmsError = 0;
  let maxGridPointRmsError = 0;
  let maxMomentumXError = 0;
  let maxMomentumZError = 0;
  let maxMomentumError = 0;
  let maxFluxXXError = 0;
  let maxFluxZZError = 0;
  let maxFluxXZError = 0;
  let maxFluxError = 0;
  let maxEnergyError = 0;
  let maxRefProfileUncertainty = 0;

  let maxEnvViolProf = -Infinity;
  let maxEnvViolMom = -Infinity;
  let maxEnvViolFlux = -Infinity;
  let maxEnvViolEng = -Infinity;
  let definiteEnvViol = -Infinity;

  let certifiedSampleCount = 0;
  let uncertifiedSampleCount = 0;
  let hasOverlapUncertain = false;
  let hasDefiniteViolation = false;

  const { depth: h, density: rho } = params;

  for (let i = 0; i < n; i++) {
    const s = run.samples[i];
    const r = ref.samples[i];

    if (
      !Number.isFinite(s.time) ||
      !Number.isFinite(r.time) ||
      Math.abs(s.time - r.time) > timestampTol
    ) {
      return makeInvalidMetrics(
        `Zeitstempel-Abweichung bei Index ${i}: run=${s.time}, ref=${r.time} (Tol=${timestampTol})`,
      );
    }
    if (i > 0 && s.time <= run.samples[i - 1].time) {
      return makeInvalidMetrics(`Zeitstempel nicht streng monoton bei Index ${i}: ${s.time}`);
    }
    if (
      s.uProfile.length !== expectedNy ||
      s.vProfile.length !== expectedNy ||
      r.uProfile.length !== expectedNy ||
      r.vProfile.length !== expectedNy
    ) {
      return makeInvalidMetrics(`Ungleiche Profilgitterlänge bei Index ${i}`);
    }

    // 1. Exact orthonormal modal coefficient L2-RMS difference
    const modalRms = exactModalDiffNorm(s.coeffsX, s.coeffsZ, r.coeffsX, r.coeffsZ);
    if (!Number.isFinite(modalRms)) {
      return makeInvalidMetrics(`Nicht-finite Modalkoeffizienten bei Index ${i}`);
    }

    // 2. Separate discrete grid-point RMS difference (overflow/underflow-safe, strict finiteness)
    const gridRms = scaledGridDiffRms(s.uProfile, s.vProfile, r.uProfile, r.vProfile);
    if (!Number.isFinite(gridRms)) {
      return makeInvalidMetrics(`Nicht-finite Profilwerte bei Index ${i}`);
    }

    // 3. All observables (finite check)
    const momXErr = h * Math.abs(s.observables.uBar - r.observables.uBar);
    const momZErr = h * Math.abs(s.observables.vBar - r.observables.vBar);
    const momErr = h * Math.hypot(s.observables.uBar - r.observables.uBar, s.observables.vBar - r.observables.vBar);
    const fluxXXErr = Math.abs(s.observables.fluxXX - r.observables.fluxXX);
    const fluxZZErr = Math.abs(s.observables.fluxZZ - r.observables.fluxZZ);
    const fluxXZErr = Math.abs(s.observables.fluxXZ - r.observables.fluxXZ);
    const fluxErr = Math.max(fluxXXErr, fluxZZErr, fluxXZErr);
    const energyErr = Math.abs(s.observables.kineticTotal - r.observables.kineticTotal);

    if (
      !Number.isFinite(momXErr) ||
      !Number.isFinite(momZErr) ||
      !Number.isFinite(momErr) ||
      !Number.isFinite(fluxErr) ||
      !Number.isFinite(energyErr)
    ) {
      return makeInvalidMetrics(`Nicht-finite Observablen bei Index ${i}`);
    }

    if (modalRms > maxProfileRmsError) maxProfileRmsError = modalRms;
    if (gridRms > maxGridPointRmsError) maxGridPointRmsError = gridRms;
    if (momXErr > maxMomentumXError) maxMomentumXError = momXErr;
    if (momZErr > maxMomentumZError) maxMomentumZError = momZErr;
    if (momErr > maxMomentumError) maxMomentumError = momErr;
    if (fluxXXErr > maxFluxXXError) maxFluxXXError = fluxXXErr;
    if (fluxZZErr > maxFluxZZError) maxFluxZZError = fluxZZErr;
    if (fluxXZErr > maxFluxXZError) maxFluxXZError = fluxXZErr;
    if (fluxErr > maxFluxError) maxFluxError = fluxErr;
    if (energyErr > maxEnergyError) maxEnergyError = energyErr;

    const epsRef = r.refTailBound;
    if (!Number.isFinite(epsRef) || epsRef < 0) {
      return makeInvalidMetrics(`Ungültige Referenztrunkierung ε_ref=${epsRef} bei Index ${i}`);
    }
    if (epsRef > maxRefProfileUncertainty) maxRefProfileUncertainty = epsRef;
    if (r.refUnknownInitialBound > 0) {
      hasOverlapUncertain = true;
    }

    if (s.envelope.boundStatus !== 'CERTIFIED') {
      uncertifiedSampleCount++;
      continue;
    }

    // Certified sample: verify finite non-negative bounds and check ALL 4 envelopes with consistent ε_ref
    const { profileErrorBound: bP, momentumErrorBound: bM, fluxErrorBound: bF, energyErrorBound: bE } =
      s.envelope;
    if (
      !Number.isFinite(bP) ||
      !Number.isFinite(bM) ||
      !Number.isFinite(bF) ||
      !Number.isFinite(bE) ||
      bP < 0 ||
      bM < 0 ||
      bF < 0 ||
      bE < 0
    ) {
      return makeInvalidMetrics(`Nicht-finite oder negative zertifizierte Fehlerhülle bei Index ${i}`);
    }
    certifiedSampleCount++;

    const uRefNorm = modalVelocityNorm(r.coeffsX, r.coeffsZ, r.coeffsX.length);
    const epsMom = roundUpNonNeg(h * epsRef);
    const epsFlux = roundUpNonNeg(h * epsRef * (2 * uRefNorm + epsRef));
    const epsEng = roundUpNonNeg(0.5 * rho * h * epsRef * (2 * uRefNorm + epsRef));

    // Tiny Float64 rounding margin (1e-13 * scale) only for exact zero-error comparisons
    const tolP = 1e-13 * (1 + uRefNorm);
    const tolM = 1e-13 * h * (1 + uRefNorm);
    const tolF = 1e-13 * h * (1 + uRefNorm * uRefNorm);
    const tolE = 1e-13 * rho * h * (1 + uRefNorm * uRefNorm);

    const checks4: Array<[number, number, number, number]> = [
      [modalRms, epsRef, bP, tolP],
      [momErr, epsMom, bM, tolM],
      [fluxErr, epsFlux, bF, tolF],
      [energyErr, epsEng, bE, tolE],
    ];

    const uViolP = modalRms + epsRef - bP;
    const uViolM = momErr + epsMom - bM;
    const uViolF = fluxErr + epsFlux - bF;
    const uViolE = energyErr + epsEng - bE;

    if (uViolP > maxEnvViolProf) maxEnvViolProf = uViolP;
    if (uViolM > maxEnvViolMom) maxEnvViolMom = uViolM;
    if (uViolF > maxEnvViolFlux) maxEnvViolFlux = uViolF;
    if (uViolE > maxEnvViolEng) maxEnvViolEng = uViolE;

    for (const [meas, epsQ, boundQ, tolQ] of checks4) {
      const lowerTrue = Math.max(0, meas - epsQ);
      const upperTrue = meas + epsQ;
      const defV = lowerTrue - boundQ;
      if (defV > definiteEnvViol) definiteEnvViol = defV;
      if (lowerTrue > boundQ + tolQ) {
        hasDefiniteViolation = true;
      } else if (upperTrue > boundQ + tolQ) {
        hasOverlapUncertain = true;
      }
    }
  }

  let envelopeVerificationStatus: EnvelopeVerificationStatus;
  let envelopeVerificationNote: string;
  if (hasDefiniteViolation) {
    envelopeVerificationStatus = 'VIOLATED';
    envelopeVerificationNote = 'Nachgewiesene Verletzung mindestens einer der vier Fehlerhüllen (trotz ε_ref)';
  } else if (certifiedSampleCount === 0) {
    envelopeVerificationStatus = 'UNBESTIMMT';
    envelopeVerificationNote = `Keine zertifizierten Samples (0/${n} zertifiziert)`;
  } else if (uncertifiedSampleCount > 0) {
    envelopeVerificationStatus = 'UNBESTIMMT';
    envelopeVerificationNote = `Unvollständige Hüllenabdeckung (${uncertifiedSampleCount}/${n} Samples unzertifiziert)`;
  } else if (hasOverlapUncertain) {
    envelopeVerificationStatus = 'UNBESTIMMT';
    envelopeVerificationNote = 'Referenztrunkierung ε_ref überschneidet sich mit der Fehlerhülle (nicht unabhängig bestätigt)';
  } else {
    envelopeVerificationStatus = 'VERIFIED';
    envelopeVerificationNote = `Alle 4 Hüllen (Profil, Impuls, Fluss, Energie) über ${n}/${n} Samples inkl. ε_ref unabhängig bestätigt`;
  }

  return {
    comparisonStatus: 'VALID',
    envelopeVerificationStatus,
    envelopeVerificationNote,
    maxProfileRmsError,
    maxGridPointRmsError,
    maxMomentumXError,
    maxMomentumZError,
    maxMomentumError,
    maxFluxXXError,
    maxFluxZZError,
    maxFluxXZError,
    maxFluxError,
    maxEnergyError,
    maxEnvelopeViolationProfile: maxEnvViolProf === -Infinity ? NaN : maxEnvViolProf,
    maxEnvelopeViolationMomentum: maxEnvViolMom === -Infinity ? NaN : maxEnvViolMom,
    maxEnvelopeViolationFlux: maxEnvViolFlux === -Infinity ? NaN : maxEnvViolFlux,
    maxEnvelopeViolationEnergy: maxEnvViolEng === -Infinity ? NaN : maxEnvViolEng,
    definiteEnvelopeViolation: definiteEnvViol === -Infinity ? NaN : definiteEnvViol,
    maxRefProfileUncertainty,
    evaluatedTimestamps: n,
    certifiedSampleCount,
    uncertifiedSampleCount,
    uncertifiedFraction: uncertifiedSampleCount / n,
  };
}
