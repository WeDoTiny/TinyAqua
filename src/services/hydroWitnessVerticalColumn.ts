/**
 * HydroWitness R0.4 — Isolated 1D Vertical Water-Column Research Module & Error Witnesses.
 *
 * Physical model (constant depth h, Newtonian kinematic viscosity ν — NO turbulence model):
 *   ∂u/∂t = ν ∂²u/∂y² + a_x(t),   y ∈ [0, h]   [m/s²]
 *   ∂v/∂t = ν ∂²v/∂y² + a_z(t),   y ∈ [0, h]   [m/s²]
 *
 * Boundary conditions:
 *   Bottom (y = 0):       no-slip      u(0, t) = 0,     v(0, t) = 0
 *   Free surface (y = h): stress-free  ∂u/∂y(h, t) = 0, ∂v/∂y(h, t) = 0
 *
 * Exact depth-integrated observables & second moments (SI units):
 *   u_bar = (1/h) ∫_0^h u dy                                         [m/s]
 *   Var(u) = (1/h) ∫_0^h (u - u_bar)² dy                             [m²/s²]
 *   Cov(u,v) = (1/h) ∫_0^h (u - u_bar)(v - v_bar) dy                 [m²/s²]
 *   M_xx = h (u_bar² + Var(u))       (integrated x-momentum flux)    [m³/s²]
 *   M_zz = h (v_bar² + Var(v))       (integrated z-momentum flux)    [m³/s²]
 *   M_xz = h (u_bar*v_bar + Cov(u,v))(integrated cross-momentum flux)[m³/s²]
 *   K_excess = 0.5 * rho * h * (Var(u) + Var(v))                     [J/m²]
 *   K_total  = 0.5 * rho * h * (u_bar² + v_bar²) + K_excess          [J/m²]
 *   τ_bx / ρ = ν ∂u/∂y|_{y=0},   τ_bz / ρ = ν ∂v/∂y|_{y=0}           [m²/s²]
 *   Exact momentum balance: h*u_bar(T) - h*u_bar(0) = ∫ h*a_x dt - ∫ (τ_bx/ρ) dt
 *
 * Note on stationary parabolic Poiseuille flow:
 *   M_xx,exact = 1.2 * h * u_bar² (+20% above depth-averaged h*u_bar², i.e. -16.67% error
 *   of the depth-averaged approximation relative to the exact integrated momentum flux).
 *
 * Models compared (strictly isolated; candidate models NEVER receive reference moments):
 *   1. Fine vertical diffusion reference solver (cell-centered FVM + Crank–Nicolson, N_y cells)
 *   2. Simple depth-averaged model (laminar Poiseuille drag τ_b/ρ = (3ν/h) u_bar, Var = Cov = 0)
 *   3. Small vertical moment basis (M = 3 BC-consistent orthonormal polynomial Galerkin basis
 *      spanning {p_m(ζ) = (m+1)ζ^m - mζ^(m+1)}, exact no-slip & stress-free, exact Poiseuille)
 *
 * Error witnesses:
 *   - Level 0 (depth-average-only): explicitly returns 'UNBESTIMMT' with honest assumption bounds
 *     when vertical profile history is unknown (e.g. identical depth means with different shear).
 *   - Level 1 (reduced moment-basis witness): dimensionless flux-deficit & tail-mode indicators
 *     computed exclusively from the M-mode reduced basis state.
 *
 * References:
 *   - Batchelor (1967), An Introduction to Fluid Dynamics (laminar open-channel Poiseuille flow)
 *   - Kowalski & Torrilhon (2019), Moment Approximations and Model Cascades for Shallow Flow
 *
 * Strictly isolated research module: does NOT touch R0.2b, R0.3, productive WaterEngine, or UI.
 */

export type VerticalColumnParams = {
  depth: number; // h [m]
  viscosity: number; // ν [m²/s] (molecular/constant Newtonian kinematic viscosity)
  density: number; // ρ [kg/m³] (default 1000)
};

export type ForcingFn = (t: number) => { ax: number; az: number }; // [m/s²]
export type InitialProfileFn = (y: number, h: number) => { u: number; v: number }; // [m/s]

export type ColumnObservables = {
  uBar: number; // [m/s]
  vBar: number; // [m/s]
  varU: number; // [m²/s²]
  varV: number; // [m²/s²]
  covUV: number; // [m²/s²]
  fluxXX: number; // h*(uBar² + varU) [m³/s²]
  fluxZZ: number; // h*(vBar² + varV) [m³/s²]
  fluxXZ: number; // h*(uBar*vBar + covUV) [m³/s²]
  kineticMean: number; // 0.5*rho*h*(uBar² + vBar²) [J/m²]
  kineticExcess: number; // 0.5*rho*h*(varU + varV) [J/m²]
  kineticTotal: number; // kineticMean + kineticExcess [J/m²]
  tauBxOverRho: number; // ν ∂u/∂y|_{y=0} [m²/s²]
  tauBzOverRho: number; // ν ∂v/∂y|_{y=0} [m²/s²]
};

export type VerticalBasisKind = 'poly' | 'eigen' | 'poly-bl';

export type BasisDiagnostics = {
  kind: VerticalBasisKind;
  nModes: number;
  maxOrthonormalityError: number;
  maxBottomBcError: number;
  maxTopStressBcError: number;
  stiffnessConditionNumber: number;
  minStiffnessEigenvalue: number;
  maxStiffnessEigenvalue: number;
  forcingOrthogonalNorm: number;
};

export type BoundCertificationStatus = 'CERTIFIED' | 'ESTIMATED' | 'UNKNOWN';

export type ForcingRegularitySpec =
  | { kind: 'CONSTANT' }
  | { kind: 'PIECEWISE_LINEAR_ON_STEPS' }
  | {
      kind: 'BOUNDED_INTERP_DEV';
      /** Proven upper bound on max_{t in [t_n, t_{n+1}]} |a(t) - a_lin(t)| [m/s²] */
      maxInterpDeviation: number;
    };

export type SolverCertificationSpec = {
  /**
   * Analytically justified upper bound on initial error ||u(·,0) - u_M(·,0)||_rms [m/s]
   * for the actually represented initial state (including projection/quadrature error).
   * Without this, quadrature yields only an ESTIMATED residual, never CERTIFIED.
   */
  initialErrorNormUpperBound?: number;
  /** Explicit forcing regularity hypothesis over each time step [t_n, t_{n+1}] */
  forcingRegularity?: ForcingRegularitySpec;
  /** Explicit mathematical justification of the preconditions */
  preconditionNote?: string;
};

export type ColumnSimulationResult = {
  time: number; // [s]
  steps: number;
  wallMs: number;
  observables: ColumnObservables;
  /** Profile sampled on evaluation grid ySample */
  uProfile: Float64Array;
  vProfile: Float64Array;
  /** Exact momentum balance: h*uBar(T) - h*uBar(0) - ∫ h*a_x dt + ∫ (τ_bx/ρ) dt [m²/s] */
  momentumXBalanceResidual: number;
  momentumZBalanceResidual: number;
  cumForcingX: number; // ∫ h*a_x dt [m²/s]
  cumForcingZ: number; // ∫ h*a_z dt [m²/s]
  cumWallShearX: number; // ∫ (τ_bx/ρ) dt [m²/s]
  cumWallShearZ: number; // ∫ (τ_bz/ρ) dt [m²/s]
  /** Optional reduced modal coefficients (only populated for moment-basis solver) */
  modalCoeffsX?: number[];
  modalCoeffsZ?: number[];
  basisKind?: VerticalBasisKind;
  nModes?: number;
  /** Quadrature-estimated L2 squared norm of initial projection residual [m²/s²] (ESTIMATED only) */
  initialProjectionResidualEnergy?: number;
  /** Status of the solver error bound: CERTIFIED (conditional on preconditions), ESTIMATED, or UNKNOWN */
  errorBoundStatus?: BoundCertificationStatus;
  /** Status of the moment norm / mean / variance bounds (CERTIFIED only for exact analytical eigen basis or exact zero state) */
  momentBoundsStatus?: BoundCertificationStatus;
  /** True ONLY when u_0 ≡ 0, a ≡ 0, and u_M ≡ 0 are logically proven (never inferred from underflow) */
  exactZeroStateProven?: boolean;
  /** True if observed callback/initial samples contradicted declared certification preconditions */
  contradictionDetected?: boolean;
  /** Documented preconditions under which CERTIFIED holds (empty if ESTIMATED/UNKNOWN) */
  certifiedPreconditions?: string[];
  /** Estimated L2-RMS error bound (always populated for moment-basis solver, may be uncertified) */
  estimatedErrorNormBound?: number;
  /** Certified a-priori L2-RMS error upper bound ||u(T) - u_M(T)||_rms [m/s] (defined ONLY when errorBoundStatus === 'CERTIFIED') */
  certifiedErrorNormBound?: number;
};

// Conservative IEEE-754 rounding helpers (never turn exact 0 into nonzero; never allow positive values to underflow to 0)
const EPS_ROUND = Number.EPSILON; // 2^-52 ≈ 2.22e-16

function roundUpNonNeg(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? Infinity : NaN;
  if (x <= 0) return 0;
  return Math.max(x * (1 + 8 * EPS_ROUND), x + Number.MIN_VALUE);
}

function roundDownNonNeg(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? Infinity : NaN;
  if (x <= 0) return 0;
  return Math.max(0, x * (1 - 8 * EPS_ROUND) - Number.MIN_VALUE);
}

/**
 * Conservative upper bound on exp(-mu * dt) for mu >= 0, dt >= 0.
 * Never underflows to 0 when finite positive mu*dt > 0, so positive initial errors
 * are never erased by floating-point exponential underflow.
 */
function decayFactorUpper(mu: number, dt: number): number {
  if (!Number.isFinite(mu) || !Number.isFinite(dt) || mu < 0 || dt < 0) return NaN;
  const x = mu * dt;
  if (!Number.isFinite(x)) return NaN;
  if (x === 0) return 1;
  const raw = Math.exp(-x);
  // Even if Math.exp(-x) underflows to 0 for huge x, mathematically exp(-x) > 0:
  return Math.min(1, Math.max(raw * (1 + 8 * EPS_ROUND), Number.MIN_VALUE));
}

/**
 * Numerically stable conservative upper bound on ∫_0^dt exp(-mu * s) ds = -expm1(-mu*dt)/mu.
 * Immune to 1 - exp(-x) catastrophic cancellation for tiny x = mu*dt (e.g. 2.47e-18 -> returns dt),
 * and uses the mathematically valid upper bound ∫_0^dt exp(-mu*s) ds <= dt when x < 1e-7.
 */
function decayIntegralUpper(mu: number, dt: number): number {
  if (!Number.isFinite(mu) || !Number.isFinite(dt) || mu < 0 || dt < 0) return NaN;
  if (dt === 0) return 0;
  if (mu === 0) return roundUpNonNeg(dt);
  const x = mu * dt;
  if (!Number.isFinite(x)) return roundUpNonNeg(1 / mu);
  if (x < 1e-7) {
    // Exact mathematical inequality: ∫_0^dt exp(-mu*s) ds <= dt (tight to O(1e-7), zero cancellation)
    return roundUpNonNeg(dt);
  }
  const stableVal = -Math.expm1(-x) / mu;
  if (!Number.isFinite(stableVal) || stableVal <= 0) {
    return roundUpNonNeg(Math.min(dt, 1 / mu));
  }
  return Math.min(roundUpNonNeg(dt), roundUpNonNeg(stableVal));
}

// ============================================================================
// 1. EXACT ANALYTICAL SOLUTIONS
// ============================================================================

/**
 * Stationary parabolic open-channel Poiseuille flow under constant acceleration (ax, az):
 *   u(y) = (ax * h² / (2ν)) * (2ζ - ζ²),   ζ = y / h
 *   u_bar = ax * h² / (3ν),   Var(u) = (1/5) u_bar²,   M_xx = 1.2 * h * u_bar²,   τ_b/ρ = ax * h
 */
export function analyticalPoiseuilleProfile(
  y: number,
  params: VerticalColumnParams,
  ax: number,
  az: number,
): { u: number; v: number } {
  const { depth: h, viscosity: nu } = params;
  const zeta = y / h;
  const shape = 2 * zeta - zeta * zeta;
  const scale = (h * h) / (2 * nu);
  return { u: ax * scale * shape, v: az * scale * shape };
}

export function analyticalPoiseuilleObservables(
  params: VerticalColumnParams,
  ax: number,
  az: number,
): ColumnObservables {
  const { depth: h, viscosity: nu, density: rho } = params;
  const uBar = (ax * h * h) / (3 * nu);
  const vBar = (az * h * h) / (3 * nu);
  const varU = 0.2 * uBar * uBar;
  const varV = 0.2 * vBar * vBar;
  const covUV = 0.2 * uBar * vBar;
  const kineticMean = 0.5 * rho * h * (uBar * uBar + vBar * vBar);
  const kineticExcess = 0.5 * rho * h * (varU + varV);
  return {
    uBar,
    vBar,
    varU,
    varV,
    covUV,
    fluxXX: h * (uBar * uBar + varU),
    fluxZZ: h * (vBar * vBar + varV),
    fluxXZ: h * (uBar * vBar + covUV),
    kineticMean,
    kineticExcess,
    kineticTotal: kineticMean + kineticExcess,
    tauBxOverRho: ax * h,
    tauBzOverRho: az * h,
  };
}

export type EigenmodeTerm = {
  k: number; // mode index 0, 1, 2, ... => λ_k = (k + 0.5) * π
  ampX: number; // [m/s]
  ampZ: number; // [m/s]
};

/**
 * Exact decaying eigenmode solution for a_x = a_z = 0:
 *   u(y, t) = Σ ampX_k * exp(-ν λ_k² t / h²) * sin(λ_k y / h),   λ_k = (k + 0.5)π
 */
export function analyticalEigenmodeProfile(
  y: number,
  t: number,
  params: VerticalColumnParams,
  modes: EigenmodeTerm[],
): { u: number; v: number } {
  const { depth: h, viscosity: nu } = params;
  const zeta = y / h;
  let u = 0;
  let v = 0;
  for (const m of modes) {
    const lam = (m.k + 0.5) * Math.PI;
    const decay = Math.exp((-nu * lam * lam * t) / (h * h));
    const s = Math.sin(lam * zeta);
    u += m.ampX * decay * s;
    v += m.ampZ * decay * s;
  }
  return { u, v };
}

export function analyticalEigenmodeObservables(
  t: number,
  params: VerticalColumnParams,
  modes: EigenmodeTerm[],
): ColumnObservables {
  const { depth: h, viscosity: nu, density: rho } = params;
  let uBar = 0;
  let vBar = 0;
  let meanU2 = 0;
  let meanV2 = 0;
  let meanUV = 0;
  let tauBx = 0;
  let tauBz = 0;

  for (const m of modes) {
    const lam = (m.k + 0.5) * Math.PI;
    const decay = Math.exp((-nu * lam * lam * t) / (h * h));
    const cx = m.ampX * decay;
    const cz = m.ampZ * decay;
    uBar += cx / lam;
    vBar += cz / lam;
    meanU2 += 0.5 * cx * cx;
    meanV2 += 0.5 * cz * cz;
    meanUV += 0.5 * cx * cz;
    tauBx += (nu / h) * lam * cx;
    tauBz += (nu / h) * lam * cz;
  }

  const varU = Math.max(0, meanU2 - uBar * uBar);
  const varV = Math.max(0, meanV2 - vBar * vBar);
  const covUV = meanUV - uBar * vBar;
  const kineticMean = 0.5 * rho * h * (uBar * uBar + vBar * vBar);
  const kineticExcess = 0.5 * rho * h * (varU + varV);

  return {
    uBar,
    vBar,
    varU,
    varV,
    covUV,
    fluxXX: h * (uBar * uBar + varU),
    fluxZZ: h * (vBar * vBar + varV),
    fluxXZ: h * (uBar * vBar + covUV),
    kineticMean,
    kineticExcess,
    kineticTotal: kineticMean + kineticExcess,
    tauBxOverRho: tauBx,
    tauBzOverRho: tauBz,
  };
}

// ============================================================================
// 2. FINE VERTICAL DIFFUSION REFERENCE SOLVER (FVM + CRANK–NICOLSON)
// ============================================================================

function solveTridiagonal(
  a: Float64Array,
  b: Float64Array,
  c: Float64Array,
  d: Float64Array,
  x: Float64Array,
  cPrime: Float64Array,
  dPrime: Float64Array,
): void {
  const n = x.length;
  cPrime[0] = c[0] / b[0];
  dPrime[0] = d[0] / b[0];
  for (let i = 1; i < n; i++) {
    const denom = b[i] - a[i] * cPrime[i - 1];
    cPrime[i] = i < n - 1 ? c[i] / denom : 0;
    dPrime[i] = (d[i] - a[i] * dPrime[i - 1]) / denom;
  }
  x[n - 1] = dPrime[n - 1];
  for (let i = n - 2; i >= 0; i--) {
    x[i] = dPrime[i] - cPrime[i] * x[i + 1];
  }
}

export function computeGridObservables(
  u: Float64Array,
  v: Float64Array,
  params: VerticalColumnParams,
): ColumnObservables {
  const { depth: h, viscosity: nu, density: rho } = params;
  const n = u.length;
  const dy = h / n;

  let sumU = 0;
  let sumV = 0;
  for (let i = 0; i < n; i++) {
    sumU += u[i];
    sumV += v[i];
  }
  const uBar = sumU / n;
  const vBar = sumV / n;

  let sumDu2 = 0;
  let sumDv2 = 0;
  let sumDuDv = 0;
  for (let i = 0; i < n; i++) {
    const du = u[i] - uBar;
    const dv = v[i] - vBar;
    sumDu2 += du * du;
    sumDv2 += dv * dv;
    sumDuDv += du * dv;
  }
  const varU = sumDu2 / n;
  const varV = sumDv2 / n;
  const covUV = sumDuDv / n;

  const tauBxOverRho = nu * ((2 * u[0]) / dy);
  const tauBzOverRho = nu * ((2 * v[0]) / dy);
  const kineticMean = 0.5 * rho * h * (uBar * uBar + vBar * vBar);
  const kineticExcess = 0.5 * rho * h * (varU + varV);

  return {
    uBar,
    vBar,
    varU,
    varV,
    covUV,
    fluxXX: h * (uBar * uBar + varU),
    fluxZZ: h * (vBar * vBar + varV),
    fluxXZ: h * (uBar * vBar + covUV),
    kineticMean,
    kineticExcess,
    kineticTotal: kineticMean + kineticExcess,
    tauBxOverRho,
    tauBzOverRho,
  };
}

/**
 * Independent fine vertical diffusion reference solver:
 * - Uniform cell-centered FVM grid y_i = (i + 0.5) * dy, i = 0..ny-1.
 * - Exact discrete conservation: Δ(h*u_bar) = ∫ h*a_x dt - ∫ (τ_bx/ρ) dt to machine precision.
 * - 2nd-order Crank–Nicolson in time, unconditionally stable.
 */
export function solveVerticalColumnReference(
  params: VerticalColumnParams,
  initFn: InitialProfileFn,
  forcingFn: ForcingFn,
  targetTime: number,
  ny = 128,
  nSteps = 400,
): ColumnSimulationResult {
  const t0 = performance.now();
  const { depth: h, viscosity: nu } = params;
  const dy = h / ny;
  const dt = targetTime / nSteps;
  const r = (nu * dt) / (dy * dy);

  const u = new Float64Array(ny);
  const v = new Float64Array(ny);
  for (let i = 0; i < ny; i++) {
    const yi = (i + 0.5) * dy;
    const init = initFn(yi, h);
    u[i] = init.u;
    v[i] = init.v;
  }

  const initObs = computeGridObservables(u, v, params);

  const a = new Float64Array(ny);
  const b = new Float64Array(ny);
  const c = new Float64Array(ny);
  for (let i = 0; i < ny; i++) {
    if (i === 0) {
      a[i] = 0;
      b[i] = 1 + 1.5 * r;
      c[i] = -0.5 * r;
    } else if (i === ny - 1) {
      a[i] = -0.5 * r;
      b[i] = 1 + 0.5 * r;
      c[i] = 0;
    } else {
      a[i] = -0.5 * r;
      b[i] = 1 + r;
      c[i] = -0.5 * r;
    }
  }

  const rhsU = new Float64Array(ny);
  const rhsV = new Float64Array(ny);
  const nextU = new Float64Array(ny);
  const nextV = new Float64Array(ny);
  const cPrime = new Float64Array(ny);
  const dPrime = new Float64Array(ny);

  let cumForcingX = 0;
  let cumForcingZ = 0;
  let cumWallShearX = 0;
  let cumWallShearZ = 0;

  for (let step = 0; step < nSteps; step++) {
    const tMid = (step + 0.5) * dt;
    const fMid = forcingFn(tMid);

    for (let i = 0; i < ny; i++) {
      let lu: number;
      let lv: number;
      if (i === 0) {
        lu = -3 * u[0] + u[1];
        lv = -3 * v[0] + v[1];
      } else if (i === ny - 1) {
        lu = u[ny - 2] - u[ny - 1];
        lv = v[ny - 2] - v[ny - 1];
      } else {
        lu = u[i - 1] - 2 * u[i] + u[i + 1];
        lv = v[i - 1] - 2 * v[i] + v[i + 1];
      }
      rhsU[i] = u[i] + 0.5 * r * lu + dt * fMid.ax;
      rhsV[i] = v[i] + 0.5 * r * lv + dt * fMid.az;
    }

    solveTridiagonal(a, b, c, rhsU, nextU, cPrime, dPrime);
    solveTridiagonal(a, b, c, rhsV, nextV, cPrime, dPrime);

    const tauXMid = nu * ((u[0] + nextU[0]) / dy);
    const tauZMid = nu * ((v[0] + nextV[0]) / dy);
    cumWallShearX += dt * tauXMid;
    cumWallShearZ += dt * tauZMid;
    cumForcingX += dt * h * fMid.ax;
    cumForcingZ += dt * h * fMid.az;

    u.set(nextU);
    v.set(nextV);
  }

  const finalObs = computeGridObservables(u, v, params);
  const momentumXBalanceResidual =
    h * finalObs.uBar - h * initObs.uBar - cumForcingX + cumWallShearX;
  const momentumZBalanceResidual =
    h * finalObs.vBar - h * initObs.vBar - cumForcingZ + cumWallShearZ;

  return {
    time: targetTime,
    steps: nSteps,
    wallMs: performance.now() - t0,
    observables: finalObs,
    uProfile: u,
    vProfile: v,
    momentumXBalanceResidual,
    momentumZBalanceResidual,
    cumForcingX,
    cumForcingZ,
    cumWallShearX,
    cumWallShearZ,
  };
}

// ============================================================================
// 3. SIMPLE DEPTH-AVERAGED MODEL (NO VERTICAL MOMENTS)
// ============================================================================

export function solveDepthAveragedColumn(
  params: VerticalColumnParams,
  uBar0: number,
  vBar0: number,
  forcingFn: ForcingFn,
  targetTime: number,
  nySample = 128,
  nSteps = 400,
): ColumnSimulationResult {
  const t0 = performance.now();
  const { depth: h, viscosity: nu, density: rho } = params;
  const dt = targetTime / nSteps;
  const dragRate = (3 * nu) / (h * h);
  const lhs = 1 + 0.5 * dt * dragRate;
  const rhsScale = 1 - 0.5 * dt * dragRate;

  let uBar = uBar0;
  let vBar = vBar0;
  let cumForcingX = 0;
  let cumForcingZ = 0;
  let cumWallShearX = 0;
  let cumWallShearZ = 0;

  for (let step = 0; step < nSteps; step++) {
    const tMid = (step + 0.5) * dt;
    const fMid = forcingFn(tMid);
    const nextU = (rhsScale * uBar + dt * fMid.ax) / lhs;
    const nextV = (rhsScale * vBar + dt * fMid.az) / lhs;

    cumWallShearX += dt * ((3 * nu) / h) * (0.5 * (uBar + nextU));
    cumWallShearZ += dt * ((3 * nu) / h) * (0.5 * (vBar + nextV));
    cumForcingX += dt * h * fMid.ax;
    cumForcingZ += dt * h * fMid.az;

    uBar = nextU;
    vBar = nextV;
  }

  const uProfile = new Float64Array(nySample).fill(uBar);
  const vProfile = new Float64Array(nySample).fill(vBar);
  const kineticMean = 0.5 * rho * h * (uBar * uBar + vBar * vBar);
  const observables: ColumnObservables = {
    uBar,
    vBar,
    varU: 0,
    varV: 0,
    covUV: 0,
    fluxXX: h * uBar * uBar,
    fluxZZ: h * vBar * vBar,
    fluxXZ: h * uBar * vBar,
    kineticMean,
    kineticExcess: 0,
    kineticTotal: kineticMean,
    tauBxOverRho: ((3 * nu) / h) * uBar,
    tauBzOverRho: ((3 * nu) / h) * vBar,
  };

  return {
    time: targetTime,
    steps: nSteps,
    wallMs: performance.now() - t0,
    observables,
    uProfile,
    vProfile,
    momentumXBalanceResidual: h * uBar - h * uBar0 - cumForcingX + cumWallShearX,
    momentumZBalanceResidual: h * vBar - h * vBar0 - cumForcingZ + cumWallShearZ,
    cumForcingX,
    cumForcingZ,
    cumWallShearX,
    cumWallShearZ,
  };
}

// ============================================================================
// 4. SMALL BC-CONSISTENT VERTICAL BASES (POLY, EIGEN, POLY-BL) & DIAGNOSTICS
// ============================================================================

type BasisFnSet = {
  evalVal: (zeta: number) => number;
  evalDeriv: (zeta: number) => number;
  evalDeriv2: (zeta: number) => number;
};

type MomentBasisData = {
  kind: VerticalBasisKind;
  m: number;
  fns: BasisFnSet[];
  gamma: number[];
  gammaPerp: number;
  slope0: number[];
  stiffness: number[][];
  g22: number[][]; // <ψ_i'', ψ_j''> for exact PDE residual norm
  diagnostics: BasisDiagnostics;
};

// 8-point Gauss–Legendre nodes & weights on [-1, 1] (exact for polynomials up to degree 15)
const GL8_X = [
  -0.9602898564975363,
  -0.7966664774136267,
  -0.525532409916329,
  -0.1834346424956498,
  0.1834346424956498,
  0.525532409916329,
  0.7966664774136267,
  0.9602898564975363,
];
const GL8_W = [
  0.1012285362903763,
  0.2223810344533745,
  0.3137066458778873,
  0.362683783378362,
  0.362683783378362,
  0.3137066458778873,
  0.2223810344533745,
  0.1012285362903763,
];

// 4-panel composite 8-point Gauss–Legendre quadrature on [0, 1] (32 nodes, machine-exact for high modes & wall layers)
const QUAD32_ZETA: number[] = [];
const QUAD32_W: number[] = [];
{
  const panels = 4;
  const panelW = 1 / panels;
  for (let p = 0; p < panels; p++) {
    const a = p * panelW;
    for (let q = 0; q < 8; q++) {
      QUAD32_ZETA.push(a + 0.5 * panelW * (GL8_X[q] + 1));
      QUAD32_W.push(0.5 * panelW * GL8_W[q]);
    }
  }
}

export const VERTICAL_PROJECTION_QUAD_NODES: readonly number[] = QUAD32_ZETA;

function quadInner(f: (z: number) => number, g: (z: number) => number): number {
  let s = 0;
  for (let i = 0; i < QUAD32_ZETA.length; i++) {
    const z = QUAD32_ZETA[i];
    s += f(z) * g(z) * QUAD32_W[i];
  }
  return s;
}

function polyEval(coeffs: number[], zeta: number): number {
  let acc = 0;
  for (let d = coeffs.length - 1; d >= 0; d--) {
    acc = acc * zeta + coeffs[d];
  }
  return acc;
}

function polyDeriv(coeffs: number[]): number[] {
  const out = new Array(Math.max(1, coeffs.length - 1)).fill(0);
  for (let d = 1; d < coeffs.length; d++) {
    out[d - 1] = d * coeffs[d];
  }
  return out;
}

function polyInner(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] === 0) continue;
    for (let j = 0; j < b.length; j++) {
      if (b[j] === 0) continue;
      sum += (a[i] * b[j]) / (i + j + 1);
    }
  }
  return sum;
}

/** Exact eigenvalues of a small symmetric matrix via cyclic Jacobi rotations */
function symmetricEigenvalues(A: number[][]): number[] {
  const n = A.length;
  const M = A.map((row) => row.slice());
  for (let iter = 0; iter < 40 * n * n; iter++) {
    let p = 0;
    let q = 1;
    let maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const v = Math.abs(M[i][j]);
        if (v > maxOff) {
          maxOff = v;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-14) break;
    const app = M[p][p];
    const aqq = M[q][q];
    const apq = M[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    for (let k = 0; k < n; k++) {
      if (k === p || k === q) continue;
      const mkp = M[k][p];
      const mkq = M[k][q];
      M[k][p] = c * mkp - s * mkq;
      M[p][k] = M[k][p];
      M[k][q] = s * mkp + c * mkq;
      M[q][k] = M[k][q];
    }
    M[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    M[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    M[p][q] = 0;
    M[q][p] = 0;
  }
  return Array.from({ length: n }, (_, i) => M[i][i]).sort((x, y) => x - y);
}

function finalizeBasis(kind: VerticalBasisKind, fns: BasisFnSet[]): MomentBasisData {
  const m = fns.length;

  let gamma: number[];
  let gammaPerp: number;
  let slope0: number[];
  let stiffness: number[][];
  let g22: number[][];
  let maxOrthonormalityError = 0;

  if (kind === 'eigen') {
    // Exact closed-form inner products for ψ_k(ζ) = √2 sin(λ_k ζ), λ_k = (k + 0.5) π:
    //   <ψ_i, ψ_j> = δ_ij,  <ψ_k, 1> = √2 / λ_k,  ψ_k'(0) = √2 λ_k,
    //   K_ij = λ_i² δ_ij,   <ψ_i'', ψ_j''> = λ_i⁴ δ_ij
    gamma = new Array(m);
    slope0 = new Array(m);
    stiffness = Array.from({ length: m }, () => new Array(m).fill(0));
    g22 = Array.from({ length: m }, () => new Array(m).fill(0));
    let gammaSqSumLower = 0;
    for (let k = 0; k < m; k++) {
      const lam = (k + 0.5) * Math.PI;
      const lam2 = lam * lam;
      gamma[k] = Math.SQRT2 / lam;
      slope0[k] = Math.SQRT2 * lam;
      stiffness[k][k] = lam2;
      g22[k][k] = lam2 * lam2;
      gammaSqSumLower += roundDownNonNeg(2 / lam2);
    }
    gammaPerp = roundUpNonNeg(Math.sqrt(Math.max(0, 1 - gammaSqSumLower)));
    // Keep diagnostic orthonormality check on quadrature grid for reporting only
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        const target = i === j ? 1 : 0;
        const err = Math.abs(quadInner(fns[i].evalVal, fns[j].evalVal) - target);
        if (err > maxOrthonormalityError) maxOrthonormalityError = err;
      }
    }
  } else {
    gamma = fns.map((f) => quadInner(f.evalVal, () => 1));
    const gammaSqSum = gamma.reduce((acc, g) => acc + g * g, 0);
    gammaPerp = Math.sqrt(Math.max(0, 1 - gammaSqSum));
    slope0 = fns.map((f) => f.evalDeriv(0));
    stiffness = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => quadInner(fns[i].evalDeriv, fns[j].evalDeriv)),
    );
    g22 = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => quadInner(fns[i].evalDeriv2, fns[j].evalDeriv2)),
    );
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        const target = i === j ? 1 : 0;
        const err = Math.abs(quadInner(fns[i].evalVal, fns[j].evalVal) - target);
        if (err > maxOrthonormalityError) maxOrthonormalityError = err;
      }
    }
  }

  let maxBottomBcError = 0;
  let maxTopStressBcError = 0;
  for (let i = 0; i < m; i++) {
    maxBottomBcError = Math.max(maxBottomBcError, Math.abs(fns[i].evalVal(0)));
    maxTopStressBcError = Math.max(maxTopStressBcError, Math.abs(fns[i].evalDeriv(1)));
  }

  const eigs = symmetricEigenvalues(stiffness);
  const minEig = eigs[0];
  const maxEig = eigs[eigs.length - 1];
  const stiffnessConditionNumber = minEig > 0 ? maxEig / minEig : Infinity;

  return {
    kind,
    m,
    fns,
    gamma,
    gammaPerp,
    slope0,
    stiffness,
    g22,
    diagnostics: {
      kind,
      nModes: m,
      maxOrthonormalityError,
      maxBottomBcError,
      maxTopStressBcError,
      stiffnessConditionNumber,
      minStiffnessEigenvalue: minEig,
      maxStiffnessEigenvalue: maxEig,
      forcingOrthogonalNorm: gammaPerp,
    },
  };
}

function buildPolyBasisFns(m: number): BasisFnSet[] {
  const degMax = m + 1;
  const poly: number[][] = [];
  for (let k = 0; k < m; k++) {
    const p = new Array(degMax + 1).fill(0);
    const deg = k + 1;
    p[deg] = deg + 1;
    p[deg + 1] = -deg;
    for (let pass = 0; pass < 2; pass++) {
      for (let j = 0; j < k; j++) {
        const proj = polyInner(p, poly[j]);
        for (let d = 0; d <= degMax; d++) p[d] -= proj * poly[j][d];
      }
    }
    const norm = Math.sqrt(polyInner(p, p));
    for (let d = 0; d <= degMax; d++) p[d] /= norm;
    poly.push(p);
  }

  return poly.map((p) => {
    const dp = polyDeriv(p);
    const ddp = polyDeriv(dp);
    return {
      evalVal: (z: number) => polyEval(p, z),
      evalDeriv: (z: number) => polyEval(dp, z),
      evalDeriv2: (z: number) => polyEval(ddp, z),
    };
  });
}

function buildEigenBasisFns(m: number): BasisFnSet[] {
  const sqrt2 = Math.SQRT2;
  const fns: BasisFnSet[] = [];
  for (let k = 0; k < m; k++) {
    const lam = (k + 0.5) * Math.PI;
    const lam2 = lam * lam;
    fns.push({
      evalVal: (z: number) => sqrt2 * Math.sin(lam * z),
      evalDeriv: (z: number) => sqrt2 * lam * Math.cos(lam * z),
      evalDeriv2: (z: number) => -sqrt2 * lam2 * Math.sin(lam * z),
    });
  }
  return fns;
}

/**
 * Hybrid Poiseuille-exact polynomial + wall-near boundary-layer modes:
 * Starts with poly-3 (exact Poiseuille) and appends BC-consistent exponential wall modes
 *   φ_β(ζ) = (1 - exp(-β ζ)) - β exp(-β) ζ,  φ_β(0) = 0, φ_β'(1) = 0
 * orthonormalized via two-pass modified Gram–Schmidt on 32-point composite Gauss–Legendre.
 */
function buildPolyBoundaryLayerBasisFns(m: number): BasisFnSet[] {
  const basePolyCount = Math.min(3, m);
  const fns = buildPolyBasisFns(basePolyCount);
  const extraCount = m - basePolyCount;
  const betas = extraCount === 1 ? [9.0] : [6.0, 15.0, 25.0].slice(0, extraCount);

  for (const beta of betas) {
    const expNegB = Math.exp(-beta);
    const raw: BasisFnSet = {
      evalVal: (z: number) => 1 - Math.exp(-beta * z) - beta * expNegB * z,
      evalDeriv: (z: number) => beta * (Math.exp(-beta * z) - expNegB),
      evalDeriv2: (z: number) => -beta * beta * Math.exp(-beta * z),
    };

    const coeffs = new Array(fns.length).fill(0);
    for (let pass = 0; pass < 2; pass++) {
      const curVal = (z: number) => {
        let v = raw.evalVal(z);
        for (let j = 0; j < fns.length; j++) v -= coeffs[j] * fns[j].evalVal(z);
        return v;
      };
      for (let j = 0; j < fns.length; j++) {
        coeffs[j] += quadInner(curVal, fns[j].evalVal);
      }
    }
    const orthVal = (z: number) => {
      let v = raw.evalVal(z);
      for (let j = 0; j < fns.length; j++) v -= coeffs[j] * fns[j].evalVal(z);
      return v;
    };
    const norm = Math.sqrt(Math.max(1e-30, quadInner(orthVal, orthVal)));
    const prevFns = fns.slice();
    const prevCoeffs = coeffs.slice();
    fns.push({
      evalVal: (z: number) => {
        let v = raw.evalVal(z);
        for (let j = 0; j < prevFns.length; j++) v -= prevCoeffs[j] * prevFns[j].evalVal(z);
        return v / norm;
      },
      evalDeriv: (z: number) => {
        let v = raw.evalDeriv(z);
        for (let j = 0; j < prevFns.length; j++) v -= prevCoeffs[j] * prevFns[j].evalDeriv(z);
        return v / norm;
      },
      evalDeriv2: (z: number) => {
        let v = raw.evalDeriv2(z);
        for (let j = 0; j < prevFns.length; j++) v -= prevCoeffs[j] * prevFns[j].evalDeriv2(z);
        return v / norm;
      },
    });
  }
  return fns;
}

const BASIS_CACHE = new Map<string, MomentBasisData>();
function getVerticalBasis(kind: VerticalBasisKind, m: number): MomentBasisData {
  if (m < 1 || m > 6) {
    throw new Error(`Vertical basis mode count m=${m} out of allowed small-basis range [1, 6].`);
  }
  const key = `${kind}:${m}`;
  let b = BASIS_CACHE.get(key);
  if (!b) {
    const fns =
      kind === 'eigen'
        ? buildEigenBasisFns(m)
        : kind === 'poly-bl'
          ? buildPolyBoundaryLayerBasisFns(m)
          : buildPolyBasisFns(m);
    b = finalizeBasis(kind, fns);
    BASIS_CACHE.set(key, b);
  }
  return b;
}

export function inspectVerticalBasis(kind: VerticalBasisKind, nModes: number): BasisDiagnostics {
  return getVerticalBasis(kind, nModes).diagnostics;
}

function invertSmallMatrix(A: number[][]): number[][] {
  const n = A.length;
  const aug = A.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(aug[row][col]) > Math.abs(aug[pivot][col])) pivot = row;
    }
    if (pivot !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivot];
      aug[pivot] = tmp;
    }
    const diag = aug[col][col];
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= diag;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = 0; j < 2 * n; j++) aug[row][j] -= factor * aug[col][j];
    }
  }
  return aug.map((row) => row.slice(n));
}

function computeMomentObservables(
  cx: Float64Array,
  cz: Float64Array,
  basis: MomentBasisData,
  params: VerticalColumnParams,
): ColumnObservables {
  const { depth: h, viscosity: nu, density: rho } = params;
  const { m, gamma, slope0 } = basis;
  let uBar = 0;
  let vBar = 0;
  let meanU2 = 0;
  let meanV2 = 0;
  let meanUV = 0;
  let duDy0 = 0;
  let dvDy0 = 0;

  for (let k = 0; k < m; k++) {
    uBar += gamma[k] * cx[k];
    vBar += gamma[k] * cz[k];
    meanU2 += cx[k] * cx[k];
    meanV2 += cz[k] * cz[k];
    meanUV += cx[k] * cz[k];
    duDy0 += slope0[k] * cx[k];
    dvDy0 += slope0[k] * cz[k];
  }

  const varU = Math.max(0, meanU2 - uBar * uBar);
  const varV = Math.max(0, meanV2 - vBar * vBar);
  const covUV = meanUV - uBar * vBar;
  const kineticMean = 0.5 * rho * h * (uBar * uBar + vBar * vBar);
  const kineticExcess = 0.5 * rho * h * (varU + varV);

  return {
    uBar,
    vBar,
    varU,
    varV,
    covUV,
    fluxXX: h * (uBar * uBar + varU),
    fluxZZ: h * (vBar * vBar + varV),
    fluxXZ: h * (uBar * vBar + covUV),
    kineticMean,
    kineticExcess,
    kineticTotal: kineticMean + kineticExcess,
    tauBxOverRho: (nu / h) * duDy0,
    tauBzOverRho: (nu / h) * dvDy0,
  };
}

/**
 * Estimated squared L2 residual ||Σ d_i ψ_i - Σ s_i ψ_i'' - a||² for coupled (quadrature) bases.
 * NEVER silently clamps NaN or negative cancellation results to 0 (returns NaN so status becomes UNKNOWN).
 */
function computeAxisPdeResidualSq(
  d: Float64Array,
  s: Float64Array,
  a: number,
  basis: MomentBasisData,
): number {
  if (!Number.isFinite(a)) return NaN;
  const { m, gamma, slope0, stiffness, g22 } = basis;
  let dd = 0;
  let dKs = 0;
  let sG22s = 0;
  let gDotD = 0;
  let slopeDotS = 0;

  for (let i = 0; i < m; i++) {
    const di = d[i];
    const si = s[i];
    if (!Number.isFinite(di) || !Number.isFinite(si)) return NaN;
    dd += di * di;
    gDotD += gamma[i] * di;
    slopeDotS += slope0[i] * si;
    for (let j = 0; j < m; j++) {
      dKs += di * stiffness[i][j] * s[j];
      sG22s += si * g22[i][j] * s[j];
    }
  }
  const resSq = dd + 2 * dKs + sG22s - 2 * a * gDotD - 2 * a * slopeDotS + a * a;
  if (!Number.isFinite(resSq) || resSq < 0) return NaN;
  return resSq;
}

/**
 * Cancellation-free, mathematically proven conservative L2 upper bound on
 *   || Σ (d_k + λ_k² s_k - a γ_k) ψ_k - a · 1_⊥ ||_L2
 * for the exact analytical eigenbasis ψ_k(ζ) = √2 sin(λ_k ζ), λ_k = (k+0.5)π.
 * Uses pairwise orthonormality (exact G=I, K=diag(λ_k²), <ψ_i'',ψ_j''>=diag(λ_k⁴), γ_k=√2/λ_k),
 * scaled Math.hypot (no underflow/overflow), and explicit IEEE-754 ulp rounding radii.
 */
function computeEigenAxisPdeResidualUpper(
  d: Float64Array,
  s: Float64Array,
  a: number,
  basis: MomentBasisData,
): number {
  if (!Number.isFinite(a)) return NaN;
  const { m, gamma, gammaPerp, stiffness } = basis;
  const terms: number[] = new Array(m + 1);
  for (let k = 0; k < m; k++) {
    const dk = d[k];
    const sk = s[k];
    if (!Number.isFinite(dk) || !Number.isFinite(sk)) return NaN;
    const lam2 = stiffness[k][k];
    const gk = gamma[k];
    const raw = dk + lam2 * sk - a * gk;
    const mag = Math.abs(dk) + lam2 * Math.abs(sk) + Math.abs(a) * gk;
    terms[k] = roundUpNonNeg(Math.abs(raw) + 16 * EPS_ROUND * mag);
  }
  terms[m] = roundUpNonNeg(Math.abs(a) * gammaPerp);
  return roundUpNonNeg(Math.hypot(...terms));
}

/**
 * Small BC-consistent vertical basis solver (default: 'poly', M = 3 modes per axis):
 *   dc/dt = -(ν / h²) K c + γ a(t)
 *
 * Error-bound certification (R0.4b, zero reference leakage):
 * - 32-point composite Gauss–Legendre projection yields only an ESTIMATED initial residual
 *   unless certSpec.initialErrorNormUpperBound provides an analytically justified upper bound
 *   for the actually represented initial state (including projection error).
 * - Over each step [t_n, t_{n+1}], piecewise-linear modal coefficients and affine forcing yield
 *   an affine PDE residual R_lin(t); by convexity of ||·||_L2, sup_{t∈[t_n,t_{n+1}]} ||R_lin(t)||
 *   = max(||R(t_n^+)||, ||R(t_{n+1}^-)||), capturing BOTH spatial truncation AND Crank–Nicolson
 *   time-discretization error for ALL basis kinds (including 'eigen').
 * - General forcing adds certSpec.forcingRegularity.maxInterpDeviation; numerical Gram/rounding
 *   errors are bounded conservatively via basis.diagnostics.maxOrthonormalityError.
 * - Global error evolves with Poincaré dissipation rate μ_0 = ν (π / (2h))².
 */
export function solveVerticalMomentBasisColumn(
  params: VerticalColumnParams,
  initFn: InitialProfileFn,
  forcingFn: ForcingFn,
  targetTime: number,
  nModes = 3,
  nySample = 128,
  nSteps = 400,
  basisKind: VerticalBasisKind = 'poly',
  certSpec?: SolverCertificationSpec,
): ColumnSimulationResult {
  const t0 = performance.now();
  const { depth: h, viscosity: nu } = params;
  const basis = getVerticalBasis(basisKind, nModes);
  const { m, fns, gamma, slope0, stiffness } = basis;
  const dt = targetTime / nSteps;
  const invH2 = 1 / (h * h);
  const nuOverH2 = nu * invH2;
  const alpha = nuOverH2 * dt;

  // 32-point composite Gauss–Legendre projection + quadrature-ESTIMATED initial residual
  const cx = new Float64Array(m);
  const cz = new Float64Array(m);
  const initU = new Float64Array(QUAD32_ZETA.length);
  const initV = new Float64Array(QUAD32_ZETA.length);
  const psiAtQuad = new Float64Array(QUAD32_ZETA.length * m);

  for (let q = 0; q < QUAD32_ZETA.length; q++) {
    const zeta = QUAD32_ZETA[q];
    const w = QUAD32_W[q];
    const init = initFn(zeta * h, h);
    initU[q] = init.u;
    initV[q] = init.v;
    const base = q * m;
    for (let k = 0; k < m; k++) {
      const psi = fns[k].evalVal(zeta);
      psiAtQuad[base + k] = psi;
      cx[k] += init.u * psi * w;
      cz[k] += init.v * psi * w;
    }
  }

  let initialProjectionResidualEnergy = 0;
  for (let q = 0; q < QUAD32_ZETA.length; q++) {
    const w = QUAD32_W[q];
    const base = q * m;
    let uProj = 0;
    let vProj = 0;
    for (let k = 0; k < m; k++) {
      const psi = psiAtQuad[base + k];
      uProj += cx[k] * psi;
      vProj += cz[k] * psi;
    }
    const du = initU[q] - uProj;
    const dv = initV[q] - vProj;
    initialProjectionResidualEnergy += (du * du + dv * dv) * w;
  }

  const initObs = computeMomentObservables(cx, cz, basis, params);
  const initModalNorm = Math.hypot(...Array.from(cx), ...Array.from(cz));

  // Check explicit caller-supplied certification preconditions (never certify from quadrature alone!)
  const hasValidInitBound =
    typeof certSpec?.initialErrorNormUpperBound === 'number' &&
    Number.isFinite(certSpec.initialErrorNormUpperBound) &&
    certSpec.initialErrorNormUpperBound >= 0;

  let hasValidForcingReg = false;
  let forcingInterpDevBound = 0;
  let forcingRegKind: ForcingRegularitySpec['kind'] | null = null;
  let forcingRegLabel = '';
  if (certSpec?.forcingRegularity) {
    const reg = certSpec.forcingRegularity;
    if (reg.kind === 'CONSTANT') {
      hasValidForcingReg = true;
      forcingInterpDevBound = 0;
      forcingRegKind = 'CONSTANT';
      forcingRegLabel = 'Voraussetzung (Aufrufer): Anregung konstant auf [0,T]';
    } else if (reg.kind === 'PIECEWISE_LINEAR_ON_STEPS') {
      hasValidForcingReg = true;
      forcingInterpDevBound = 0;
      forcingRegKind = 'PIECEWISE_LINEAR_ON_STEPS';
      forcingRegLabel = 'Voraussetzung (Aufrufer): Anregung stückweise linear auf Zeitschritten';
    } else if (
      reg.kind === 'BOUNDED_INTERP_DEV' &&
      typeof reg.maxInterpDeviation === 'number' &&
      Number.isFinite(reg.maxInterpDeviation) &&
      reg.maxInterpDeviation >= 0
    ) {
      hasValidForcingReg = true;
      forcingInterpDevBound = reg.maxInterpDeviation;
      forcingRegKind = 'BOUNDED_INTERP_DEV';
      forcingRegLabel = `Voraussetzung (Aufrufer): |a−a_lin| ≤ ${reg.maxInterpDeviation.toExponential(2)} m/s²`;
    }
  }

  let nonFiniteInit = false;
  for (let k = 0; k < m; k++) {
    if (!Number.isFinite(cx[k]) || !Number.isFinite(cz[k])) nonFiniteInit = true;
  }

  const paramsValid =
    !nonFiniteInit &&
    Number.isFinite(h) &&
    h > 0 &&
    Number.isFinite(nu) &&
    nu >= 0 &&
    Number.isFinite(targetTime) &&
    targetTime >= 0 &&
    Number.isInteger(nSteps) &&
    nSteps >= 1;

  const eQuadInit = Math.sqrt(Math.max(0, initialProjectionResidualEnergy));
  // Detect immediate contradiction between observed quadrature residual and declared initialErrorNormUpperBound
  let contradictionDetected = false;
  if (
    hasValidInitBound &&
    eQuadInit > certSpec!.initialErrorNormUpperBound! * (1 + 1e-9) + 1e-12 * Math.max(1, initModalNorm)
  ) {
    contradictionDetected = true;
  }

  let eBound = hasValidInitBound
    ? roundUpNonNeg(certSpec!.initialErrorNormUpperBound!)
    : eQuadInit;

  // Global Poincaré dissipation rate μ_0 = ν (π / (2h))² applies to TOTAL error e = u - u_M
  const mu0 = nuOverH2 * Math.pow(0.5 * Math.PI, 2);
  const decayUpper0 = decayFactorUpper(mu0, dt);
  const intDecayUpper0 = decayIntegralUpper(mu0, dt);

  const nextCx = new Float64Array(m);
  const nextCz = new Float64Array(m);
  const dCx = new Float64Array(m);
  const dCz = new Float64Array(m);
  const sCx0 = new Float64Array(m);
  const sCz0 = new Float64Array(m);
  const sCx1 = new Float64Array(m);
  const sCz1 = new Float64Array(m);
  const invDt = dt > 0 ? 1 / dt : 0;

  let cumForcingX = 0;
  let cumForcingZ = 0;
  let cumWallShearX = 0;
  let cumWallShearZ = 0;

  // Precompute time-stepping operators
  let stepDiag: Float64Array | null = null;
  let forceDiag: Float64Array | null = null;
  let stepMat: Float64Array | null = null;
  let forceVec: Float64Array | null = null;

  if (basisKind === 'eigen') {
    stepDiag = new Float64Array(m);
    forceDiag = new Float64Array(m);
    for (let k = 0; k < m; k++) {
      const lam = (k + 0.5) * Math.PI;
      const halfA = 0.5 * alpha * lam * lam;
      stepDiag[k] = (1 - halfA) / (1 + halfA);
      forceDiag[k] = (dt * gamma[k]) / (1 + halfA);
    }
  } else {
    const lhsMat = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => (i === j ? 1 : 0) + 0.5 * alpha * stiffness[i][j]),
    );
    const rhsMat = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => (i === j ? 1 : 0) - 0.5 * alpha * stiffness[i][j]),
    );
    const invLhs = invertSmallMatrix(lhsMat);
    stepMat = new Float64Array(m * m);
    forceVec = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let fSum = 0;
      for (let j = 0; j < m; j++) {
        fSum += invLhs[i][j] * gamma[j];
        let s = 0;
        for (let k = 0; k < m; k++) s += invLhs[i][k] * rhsMat[k][j];
        stepMat[i * m + j] = s;
      }
      forceVec[i] = fSum * dt;
    }
  }

  let refConstAx: number | null = null;
  let refConstAz: number | null = null;
  let allForcingExactZero = true;
  let numericalResidualInvalid = false;

  for (let step = 0; step < nSteps; step++) {
    const t0Step = step * dt;
    const tMid = (step + 0.5) * dt;
    const t1Step = (step + 1) * dt;
    const f0 = forcingFn(t0Step);
    const fMid = forcingFn(tMid);
    const f1 = forcingFn(t1Step);

    if (
      !Number.isFinite(f0.ax) ||
      !Number.isFinite(f0.az) ||
      !Number.isFinite(fMid.ax) ||
      !Number.isFinite(fMid.az) ||
      !Number.isFinite(f1.ax) ||
      !Number.isFinite(f1.az)
    ) {
      numericalResidualInvalid = true;
      contradictionDetected = true;
      allForcingExactZero = false;
    }

    if (
      f0.ax !== 0 ||
      f0.az !== 0 ||
      fMid.ax !== 0 ||
      fMid.az !== 0 ||
      f1.ax !== 0 ||
      f1.az !== 0
    ) {
      allForcingExactZero = false;
    }

    // Immediate contradiction checks against declared forcingRegularity (NEVER paper over with Math.max!)
    const aScale = Math.max(
      Math.hypot(f0.ax, f0.az),
      Math.hypot(fMid.ax, fMid.az),
      Math.hypot(f1.ax, f1.az),
    );
    const obsMidDev = Math.hypot(
      fMid.ax - 0.5 * (f0.ax + f1.ax),
      fMid.az - 0.5 * (f0.az + f1.az),
    );
    if (hasValidForcingReg && !numericalResidualInvalid) {
      if (forcingRegKind === 'CONSTANT') {
        if (refConstAx === null || refConstAz === null) {
          refConstAx = f0.ax;
          refConstAz = f0.az;
        }
        const tolC = 1e-12 * Math.max(1, Math.hypot(refConstAx, refConstAz));
        if (
          Math.hypot(f0.ax - refConstAx, f0.az - refConstAz) > tolC ||
          Math.hypot(fMid.ax - refConstAx, fMid.az - refConstAz) > tolC ||
          Math.hypot(f1.ax - refConstAx, f1.az - refConstAz) > tolC
        ) {
          contradictionDetected = true;
        }
      } else if (forcingRegKind === 'PIECEWISE_LINEAR_ON_STEPS') {
        const tolL = 1e-12 * Math.max(1, aScale);
        if (obsMidDev > tolL) {
          contradictionDetected = true;
        }
      } else if (forcingRegKind === 'BOUNDED_INTERP_DEV') {
        const tolB = forcingInterpDevBound * (1 + 1e-12) + 1e-15 * aScale;
        if (obsMidDev > tolB) {
          contradictionDetected = true;
        }
      }
    }

    if (basisKind === 'eigen' && stepDiag && forceDiag) {
      for (let k = 0; k < m; k++) {
        nextCx[k] = stepDiag[k] * cx[k] + forceDiag[k] * fMid.ax;
        nextCz[k] = stepDiag[k] * cz[k] + forceDiag[k] * fMid.az;
      }
    } else if (stepMat && forceVec) {
      for (let i = 0; i < m; i++) {
        const row = i * m;
        let sx = forceVec[i] * fMid.ax;
        let sz = forceVec[i] * fMid.az;
        for (let j = 0; j < m; j++) {
          const mij = stepMat[row + j];
          sx += mij * cx[j];
          sz += mij * cz[j];
        }
        nextCx[i] = sx;
        nextCz[i] = sz;
      }
    }

    let duDy0Mid = 0;
    let dvDy0Mid = 0;
    for (let k = 0; k < m; k++) {
      const mx = 0.5 * (cx[k] + nextCx[k]);
      const mz = 0.5 * (cz[k] + nextCz[k]);
      dCx[k] = (nextCx[k] - cx[k]) * invDt;
      dCz[k] = (nextCz[k] - cz[k]) * invDt;
      sCx0[k] = nuOverH2 * cx[k];
      sCz0[k] = nuOverH2 * cz[k];
      sCx1[k] = nuOverH2 * nextCx[k];
      sCz1[k] = nuOverH2 * nextCz[k];
      duDy0Mid += slope0[k] * mx;
      dvDy0Mid += slope0[k] * mz;
    }

    let stepResSup: number;
    if (basisKind === 'eigen') {
      // Cancellation-free analytical sum-of-squares upper bound for both endpoints t_n^+ and t_{n+1}^-
      const rx0 = computeEigenAxisPdeResidualUpper(dCx, sCx0, f0.ax, basis);
      const rz0 = computeEigenAxisPdeResidualUpper(dCz, sCz0, f0.az, basis);
      const rx1 = computeEigenAxisPdeResidualUpper(dCx, sCx1, f1.ax, basis);
      const rz1 = computeEigenAxisPdeResidualUpper(dCz, sCz1, f1.az, basis);
      const res0 = roundUpNonNeg(Math.hypot(rx0, rz0));
      const res1 = roundUpNonNeg(Math.hypot(rx1, rz1));
      const devAdd = hasValidForcingReg ? roundUpNonNeg(forcingInterpDevBound) : obsMidDev;
      stepResSup = roundUpNonNeg(Math.max(res0, res1) + devAdd);
    } else {
      // Coupled quadrature basis: estimated residual only (NEVER silently clamp negative/NaN to 0)
      const rSq0X = computeAxisPdeResidualSq(dCx, sCx0, f0.ax, basis);
      const rSq0Z = computeAxisPdeResidualSq(dCz, sCz0, f0.az, basis);
      const rSq1X = computeAxisPdeResidualSq(dCx, sCx1, f1.ax, basis);
      const rSq1Z = computeAxisPdeResidualSq(dCz, sCz1, f1.az, basis);
      if (
        !Number.isFinite(rSq0X) ||
        !Number.isFinite(rSq0Z) ||
        !Number.isFinite(rSq1X) ||
        !Number.isFinite(rSq1Z)
      ) {
        numericalResidualInvalid = true;
        stepResSup = NaN;
      } else {
        const res0 = Math.sqrt(rSq0X + rSq0Z);
        const res1 = Math.sqrt(rSq1X + rSq1Z);
        const devAdd = hasValidForcingReg ? Math.max(forcingInterpDevBound, obsMidDev) : obsMidDev;
        stepResSup = Math.max(res0, res1) + devAdd;
      }
    }

    if (!Number.isFinite(stepResSup)) {
      numericalResidualInvalid = true;
      eBound = NaN;
    } else if (Number.isFinite(eBound)) {
      eBound = roundUpNonNeg(eBound * decayUpper0 + stepResSup * intDecayUpper0);
    }

    cumWallShearX += dt * (nu / h) * duDy0Mid;
    cumWallShearZ += dt * (nu / h) * dvDy0Mid;
    cumForcingX += dt * h * fMid.ax;
    cumForcingZ += dt * h * fMid.az;

    cx.set(nextCx);
    cz.set(nextCz);
  }

  const finalObs = computeMomentObservables(cx, cz, basis, params);
  const uProfile = new Float64Array(nySample);
  const vProfile = new Float64Array(nySample);
  for (let i = 0; i < nySample; i++) {
    const zeta = (i + 0.5) / nySample;
    let ui = 0;
    let vi = 0;
    for (let k = 0; k < m; k++) {
      const psi = fns[k].evalVal(zeta);
      ui += cx[k] * psi;
      vi += cz[k] * psi;
    }
    uProfile[i] = ui;
    vProfile[i] = vi;
  }

  let allFinalCoeffsExactZero = true;
  let allFinalCoeffsFinite = true;
  for (let k = 0; k < m; k++) {
    if (!Number.isFinite(cx[k]) || !Number.isFinite(cz[k])) allFinalCoeffsFinite = false;
    if (cx[k] !== 0 || cz[k] !== 0) allFinalCoeffsExactZero = false;
  }

  // Exact logical zero state: u0 ≡ 0 (declared & consistent), a ≡ 0 (declared CONSTANT & observed 0), u_M ≡ 0
  const exactZeroStateProven =
    paramsValid &&
    !contradictionDetected &&
    !numericalResidualInvalid &&
    hasValidInitBound &&
    certSpec!.initialErrorNormUpperBound === 0 &&
    forcingRegKind === 'CONSTANT' &&
    allForcingExactZero &&
    allFinalCoeffsExactZero &&
    eBound === 0;

  // Certification allowed ONLY for exact analytical 'eigen' basis OR logically proven exact zero state.
  // Coupled quadrature bases ('poly', 'poly-bl') without interval enclosures remain honestly ESTIMATED.
  const basisAnalyticallyCertified = basisKind === 'eigen';
  const canCertifyError =
    paramsValid &&
    allFinalCoeffsFinite &&
    !contradictionDetected &&
    !numericalResidualInvalid &&
    Number.isFinite(eBound) &&
    hasValidInitBound &&
    hasValidForcingReg &&
    (basisAnalyticallyCertified || exactZeroStateProven);

  const errorBoundStatus: BoundCertificationStatus =
    !paramsValid || !allFinalCoeffsFinite || contradictionDetected || numericalResidualInvalid || !Number.isFinite(eBound)
      ? 'UNKNOWN'
      : canCertifyError
        ? 'CERTIFIED'
        : 'ESTIMATED';

  const momentBoundsStatus: BoundCertificationStatus =
    !paramsValid || !allFinalCoeffsFinite || contradictionDetected || numericalResidualInvalid
      ? 'UNKNOWN'
      : basisAnalyticallyCertified || exactZeroStateProven
        ? 'CERTIFIED'
        : 'ESTIMATED';

  const certifiedPreconditions: string[] =
    errorBoundStatus === 'CERTIFIED'
      ? [
          `Voraussetzung (Aufrufer): ||u0−u_M0||_rms ≤ ${certSpec!.initialErrorNormUpperBound!.toExponential(2)} m/s (endliche Stichprobe nur zur Falsifikation)`,
          forcingRegLabel,
          basisAnalyticallyCertified
            ? 'Analytische Eigenbasis (exakt G=I, K=diag(λ²), G22=diag(λ⁴), γ_k=√2/λ_k), auslöschungsfreie Residuum-Obergrenze, konservative Poincaré-Rate μ_0=ν(π/2h)²'
            : 'Logisch nachgewiesener exakter Nullzustand (u_0≡0, a≡0, u_M≡0)',
          ...(certSpec?.preconditionNote ? [certSpec.preconditionNote] : []),
        ]
      : [];

  return {
    time: targetTime,
    steps: nSteps,
    wallMs: performance.now() - t0,
    observables: finalObs,
    uProfile,
    vProfile,
    momentumXBalanceResidual:
      h * finalObs.uBar - h * initObs.uBar - cumForcingX + cumWallShearX,
    momentumZBalanceResidual:
      h * finalObs.vBar - h * initObs.vBar - cumForcingZ + cumWallShearZ,
    cumForcingX,
    cumForcingZ,
    cumWallShearX,
    cumWallShearZ,
    modalCoeffsX: Array.from(cx),
    modalCoeffsZ: Array.from(cz),
    basisKind,
    nModes: m,
    initialProjectionResidualEnergy,
    errorBoundStatus,
    momentBoundsStatus,
    exactZeroStateProven,
    contradictionDetected,
    certifiedPreconditions,
    estimatedErrorNormBound: eBound,
    certifiedErrorNormBound: errorBoundStatus === 'CERTIFIED' ? eBound : undefined,
  };
}

// ============================================================================
// 5. CERTIFIED DIMENSIONLESS ERROR WITNESSES (ZERO REFERENCE LEAKAGE)
// ============================================================================

export type WitnessVerdict = 'SUFFICIENT' | 'INSUFFICIENT' | 'UNBESTIMMT';

export type Level0Hypothesis =
  | 'NONE'
  | 'CERTIFIED_ENERGY_BOUND'
  | 'CERTIFIED_STEADY_POISEUILLE';

/**
 * Explicit mathematical stationarity proof for CERTIFIED_STEADY_POISEUILLE:
 * A 5% forcing-disequilibrium check alone is NOT a proof of stationarity!
 * Instead, ||u(T) - u_pois||_rms <= initialDeviationNormUpperBound * exp(-μ_0 * steadyForcingDuration)
 *   + maxForcingVariation / μ_0.
 */
export type StationaryPoiseuilleProof = {
  /** Duration over which forcing remained within maxForcingVariation of (ax, az) [s] >= 0 */
  steadyForcingDuration: number;
  /** Maximum forcing deviation from (ax, az) over steadyForcingDuration [m/s²] >= 0 */
  maxForcingVariation: number;
  /** Proven upper bound on ||u(0) - u_pois||_rms at start of steady interval [m/s] >= 0 */
  initialDeviationNormUpperBound: number;
};

export type ReducedOnlyWitnessInput = {
  params: VerticalColumnParams;
  uBar: number; // [m/s] (WARNING: uncertified DA uBar is NEVER subtracted from totalEUpper!)
  vBar: number; // [m/s]
  ax: number; // current forcing [m/s²]
  az: number; // current forcing [m/s²]
  /** Explicit certified hypothesis (defaults conservatively to 'NONE') */
  hypothesis?: Level0Hypothesis;
  /** Required for CERTIFIED_ENERGY_BOUND: certified upper bound on (1/h)∫(u0²+v0²)dy [m²/s²] */
  initialEnergyUpperBound?: number;
  /** Required for CERTIFIED_ENERGY_BOUND: certified upper bound on max_{s∈[0,t]} |a(s)| [m/s²] */
  maxForcingAccel?: number;
  /** Required for CERTIFIED_ENERGY_BOUND: elapsed evolution time t [s] >= 0 */
  elapsedTime?: number;
  /**
   * Optional proven lower bound on TRUE depth-mean energy u_bar_true² + v_bar_true² [m²/s²].
   * Only when supplied AND consistent (<= totalEUpper) may it be subtracted from totalEUpper.
   */
  certifiedMeanEnergyLowerBound?: number;
  /** Required for CERTIFIED_STEADY_POISEUILLE: mathematical stationarity decay proof */
  poiseuilleStationarityProof?: StationaryPoiseuilleProof;
  /** Pre-declared dimensionless tolerance on K_excess / K_total (default 0.05 = 5%) */
  relFluxTolerance?: number;
  /** Separate absolute rest velocity scale [m/s] (default 1e-4); NEVER conflated with relative η = 0! */
  restSpeedTol?: number;
};

export type ReducedOnlyWitnessOutput = {
  verdict: WitnessVerdict;
  boundStatus: BoundCertificationStatus;
  hypothesisUsed: Level0Hypothesis;
  forcingDisequilibrium: number;
  /** Applies ONLY under CERTIFIED_STEADY_POISEUILLE with valid stationarity proof */
  poiseuilleRelErrorFloor: number;
  varLowerBound: number;
  varUpperBound: number;
  etaLowerBound: number;
  etaUpperBound: number;
  certifiedTotalEnergyUpperBound: number;
  /** Separate absolute energy-scale flag (totalEUpper <= restSpeedTol²); does NOT imply η = 0 */
  belowAbsoluteRestScale: boolean;
  /** True if supplied bounds violate physical consistency (e.g., meanEnergy > totalEUpper) */
  inconsistentBounds: boolean;
  rationale: string;
};

export function evaluateReducedOnlyWitness(
  input: ReducedOnlyWitnessInput,
): ReducedOnlyWitnessOutput {
  const { params, uBar, vBar, ax, az } = input;
  const hypothesis: Level0Hypothesis = input.hypothesis ?? 'NONE';
  const relTol = input.relFluxTolerance ?? 0.05;
  const restSpeedTol = input.restSpeedTol ?? 1e-4;
  const { depth: h, viscosity: nu } = params;

  const invalidCore =
    !Number.isFinite(h) ||
    h <= 0 ||
    !Number.isFinite(nu) ||
    nu < 0 ||
    !Number.isFinite(uBar) ||
    !Number.isFinite(vBar) ||
    !Number.isFinite(ax) ||
    !Number.isFinite(az) ||
    !Number.isFinite(relTol) ||
    relTol <= 0 ||
    relTol >= 1 ||
    !Number.isFinite(restSpeedTol) ||
    restSpeedTol < 0;

  if (invalidCore) {
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'UNKNOWN',
      hypothesisUsed: hypothesis,
      forcingDisequilibrium: NaN,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: Infinity,
      etaLowerBound: 0,
      etaUpperBound: 1,
      certifiedTotalEnergyUpperBound: Infinity,
      belowAbsoluteRestScale: false,
      inconsistentBounds: true,
      rationale: 'Nicht-finite oder ungültige Eingabeparameter: konservativ UNBESTIMMT.',
    };
  }

  const inputMeanE = uBar * uBar + vBar * vBar;
  const dragRate = (3 * nu) / (h * h);
  const dragX = dragRate * uBar;
  const dragZ = dragRate * vBar;
  const aMag = Math.hypot(ax, az);
  const dragMag = Math.hypot(dragX, dragZ);
  const diffMag = Math.hypot(ax - dragX, az - dragZ);
  const restAccelTol = dragRate * restSpeedTol;
  const forcingDisequilibrium =
    Math.max(aMag, dragMag) > restAccelTol ? diffMag / Math.max(aMag, dragMag) : 0;

  if (hypothesis === 'NONE') {
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'UNKNOWN',
      hypothesisUsed: 'NONE',
      forcingDisequilibrium,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: Infinity,
      etaLowerBound: 0,
      etaUpperBound: 1,
      certifiedTotalEnergyUpperBound: Infinity,
      belowAbsoluteRestScale: false,
      inconsistentBounds: false,
      rationale:
        'Keine zertifizierte Profil- oder Energieschranke: Tiefenmittel allein bestimmt vertikale Scherung nicht (Nullmittel-Schermoden unbeobachtbar); Var ∈ [0, ∞).',
    };
  }

  const mu0 = (nu / (h * h)) * Math.pow(0.5 * Math.PI, 2);

  if (hypothesis === 'CERTIFIED_STEADY_POISEUILLE') {
    const proof = input.poiseuilleStationarityProof;
    const validProof =
      proof !== undefined &&
      Number.isFinite(proof.steadyForcingDuration) &&
      proof.steadyForcingDuration >= 0 &&
      Number.isFinite(proof.maxForcingVariation) &&
      proof.maxForcingVariation >= 0 &&
      Number.isFinite(proof.initialDeviationNormUpperBound) &&
      proof.initialDeviationNormUpperBound >= 0 &&
      nu > 0;

    if (!validProof || aMag <= 0) {
      return {
        verdict: 'UNBESTIMMT',
        boundStatus: 'UNKNOWN',
        hypothesisUsed: 'CERTIFIED_STEADY_POISEUILLE',
        forcingDisequilibrium,
        poiseuilleRelErrorFloor: 0,
        varLowerBound: 0,
        varUpperBound: Infinity,
        etaLowerBound: 0,
        etaUpperBound: 1,
        certifiedTotalEnergyUpperBound: Infinity,
        belowAbsoluteRestScale: false,
        inconsistentBounds: false,
        rationale:
          'Stationäre Poiseuille-Hypothese ohne mathematischen Stationaritätsnachweis (5%-Bilanzrest allein genügt nicht): konservativ UNBESTIMMT.',
      };
    }

    // Exact Poiseuille reference from forcing (ax, az), plus rigorous transient deviation bound ePois
    const uPoisBar = (ax * h * h) / (3 * nu);
    const vPoisBar = (az * h * h) / (3 * nu);
    const sqrtMeanP = Math.hypot(uPoisBar, vPoisBar);
    const sqrtVarP = Math.sqrt(0.2) * sqrtMeanP;
    const sqrtTotP = Math.sqrt(1.2) * sqrtMeanP;
    const ePois = roundUpNonNeg(
      proof.initialDeviationNormUpperBound * decayFactorUpper(mu0, proof.steadyForcingDuration) +
        proof.maxForcingVariation * decayIntegralUpper(mu0, proof.steadyForcingDuration),
    );

    if (!Number.isFinite(ePois) || !Number.isFinite(sqrtMeanP)) {
      return {
        verdict: 'UNBESTIMMT',
        boundStatus: 'UNKNOWN',
        hypothesisUsed: 'CERTIFIED_STEADY_POISEUILLE',
        forcingDisequilibrium,
        poiseuilleRelErrorFloor: 0,
        varLowerBound: 0,
        varUpperBound: Infinity,
        etaLowerBound: 0,
        etaUpperBound: 1,
        certifiedTotalEnergyUpperBound: Infinity,
        belowAbsoluteRestScale: false,
        inconsistentBounds: false,
        rationale: 'Stationaritätsabweichung nicht endlich schrankbar: UNBESTIMMT.',
      };
    }

    const rmsUpperP = roundUpNonNeg(sqrtTotP + ePois);
    const totalEUpper = roundUpNonNeg(rmsUpperP * rmsUpperP);
    const aLowP = roundDownNonNeg(sqrtVarP - ePois);
    const aHighP = roundUpNonNeg(sqrtVarP + ePois);
    const bLowP = roundDownNonNeg(sqrtMeanP - ePois);
    const bHighP = roundUpNonNeg(sqrtMeanP + ePois);
    const varLower = roundDownNonNeg(aLowP * aLowP);
    const varUpper = roundUpNonNeg(aHighP * aHighP);
    const sLP = Math.max(aLowP, bHighP);
    const etaLower =
      sLP > 0
        ? roundDownNonNeg(((aLowP / sLP) ** 2) / ((aLowP / sLP) ** 2 + (bHighP / sLP) ** 2))
        : 0;
    const sUP = Math.max(aHighP, bLowP);
    const etaUpper =
      sUP > 0
        ? Math.min(1, roundUpNonNeg(((aHighP / sUP) ** 2) / ((aHighP / sUP) ** 2 + (bLowP / sUP) ** 2)))
        : 1;
    const belowAbsoluteRestScale = rmsUpperP <= restSpeedTol;

    if (etaLower >= relTol) {
      return {
        verdict: 'INSUFFICIENT',
        boundStatus: 'CERTIFIED',
        hypothesisUsed: 'CERTIFIED_STEADY_POISEUILLE',
        forcingDisequilibrium,
        poiseuilleRelErrorFloor: etaLower,
        varLowerBound: varLower,
        varUpperBound: varUpper,
        etaLowerBound: etaLower,
        etaUpperBound: etaUpper,
        certifiedTotalEnergyUpperBound: totalEUpper,
        belowAbsoluteRestScale,
        inconsistentBounds: false,
        rationale: `Nachgewiesen stationäre Poiseuille-Strömung (e_pois=${ePois.toExponential(2)} m/s): η_min=${(etaLower * 100).toFixed(2)}% ≥ ${(relTol * 100).toFixed(1)}%.`,
      };
    }
    if (etaUpper < relTol) {
      return {
        verdict: 'SUFFICIENT',
        boundStatus: 'CERTIFIED',
        hypothesisUsed: 'CERTIFIED_STEADY_POISEUILLE',
        forcingDisequilibrium,
        poiseuilleRelErrorFloor: etaLower,
        varLowerBound: varLower,
        varUpperBound: varUpper,
        etaLowerBound: etaLower,
        etaUpperBound: etaUpper,
        certifiedTotalEnergyUpperBound: totalEUpper,
        belowAbsoluteRestScale,
        inconsistentBounds: false,
        rationale: `Nachgewiesen stationäre Poiseuille-Strömung: η_max=${(etaUpper * 100).toFixed(2)}% < ${(relTol * 100).toFixed(1)}%.`,
      };
    }
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'CERTIFIED',
      hypothesisUsed: 'CERTIFIED_STEADY_POISEUILLE',
      forcingDisequilibrium,
      poiseuilleRelErrorFloor: etaLower,
      varLowerBound: varLower,
      varUpperBound: varUpper,
      etaLowerBound: etaLower,
      etaUpperBound: etaUpper,
      certifiedTotalEnergyUpperBound: totalEUpper,
      belowAbsoluteRestScale,
      inconsistentBounds: false,
      rationale: `Stationaritätsabweichung e_pois=${ePois.toExponential(2)} m/s überlappt Toleranz (η ∈ [${(etaLower * 100).toFixed(1)}%, ${(etaUpper * 100).toFixed(1)}%]): UNBESTIMMT.`,
    };
  }

  // CERTIFIED_ENERGY_BOUND: rigorous Poincaré inequality on [0, h] with u(0)=0, u'(h)=0
  const e0Max = input.initialEnergyUpperBound;
  const aMax = input.maxForcingAccel;
  const t = input.elapsedTime;
  if (
    typeof e0Max !== 'number' ||
    !Number.isFinite(e0Max) ||
    e0Max < 0 ||
    typeof aMax !== 'number' ||
    !Number.isFinite(aMax) ||
    aMax < 0 ||
    typeof t !== 'number' ||
    !Number.isFinite(t) ||
    t < 0
  ) {
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'UNKNOWN',
      hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
      forcingDisequilibrium,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: Infinity,
      etaLowerBound: 0,
      etaUpperBound: 1,
      certifiedTotalEnergyUpperBound: Infinity,
      belowAbsoluteRestScale: false,
      inconsistentBounds: false,
      rationale:
        'Unvollständige oder nicht-finite Energieschranke (E0_max, a_max oder t): konservativ UNBESTIMMT.',
    };
  }

  // Exact logical rest ONLY when E0_max === 0 AND (a_max === 0 OR t === 0); NEVER from underflow!
  const exactLogicalRest = e0Max === 0 && (aMax === 0 || t === 0);
  const decayUp = decayFactorUpper(mu0, t);
  const intDecayUp = decayIntegralUpper(mu0, t);
  const initRmsTerm =
    e0Max === 0 ? 0 : Math.max(roundUpNonNeg(Math.sqrt(e0Max) * decayUp), Number.MIN_VALUE);
  const forceRmsTerm =
    aMax === 0 || t === 0 ? 0 : Math.max(roundUpNonNeg(aMax * intDecayUp), Number.MIN_VALUE);
  const rmsUpper = exactLogicalRest ? 0 : roundUpNonNeg(initRmsTerm + forceRmsTerm);
  const totalEUpper = exactLogicalRest
    ? 0
    : Math.max(roundUpNonNeg(rmsUpper * rmsUpper), Number.MIN_VALUE);
  const belowAbsoluteRestScale = rmsUpper <= restSpeedTol;

  if (!Number.isFinite(rmsUpper) || !Number.isFinite(totalEUpper)) {
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'UNKNOWN',
      hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
      forcingDisequilibrium,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: Infinity,
      etaLowerBound: 0,
      etaUpperBound: 1,
      certifiedTotalEnergyUpperBound: Infinity,
      belowAbsoluteRestScale: false,
      inconsistentBounds: false,
      rationale: 'Überlauf in der Energieschranke: konservativ UNBESTIMMT.',
    };
  }

  // Detect inconsistent certified mean lower bound or impossibly high DA mean vs totalEUpper (NEVER clamp!)
  const hasCertMeanLower = input.certifiedMeanEnergyLowerBound !== undefined;
  if (hasCertMeanLower) {
    const ml = input.certifiedMeanEnergyLowerBound!;
    if (!Number.isFinite(ml) || ml < 0 || ml > totalEUpper * (1 + 1e-12)) {
      return {
        verdict: 'UNBESTIMMT',
        boundStatus: 'UNKNOWN',
        hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
        forcingDisequilibrium,
        poiseuilleRelErrorFloor: 0,
        varLowerBound: 0,
        varUpperBound: Infinity,
        etaLowerBound: 0,
        etaUpperBound: 1,
        certifiedTotalEnergyUpperBound: totalEUpper,
        belowAbsoluteRestScale,
        inconsistentBounds: true,
        rationale: `Inkonsistente Schranke erkannt: certifiedMeanEnergyLowerBound=${ml} überschreitet Gesamtenergie-Obergrenze ${totalEUpper.toExponential(2)} (kein Clamp) → UNBESTIMMT.`,
      };
    }
  } else if (inputMeanE > totalEUpper * (1 + 1e-9) + 1e-24) {
    // Uncertified DA mean exceeds certified total energy upper bound: flag inconsistency!
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'UNKNOWN',
      hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
      forcingDisequilibrium,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: Infinity,
      etaLowerBound: 0,
      etaUpperBound: 1,
      certifiedTotalEnergyUpperBound: totalEUpper,
      belowAbsoluteRestScale,
      inconsistentBounds: true,
      rationale: `Inkonsistenz erkannt: ungesichertes DA-Mittel (meanE=${inputMeanE.toExponential(2)}) > zertifizierte Gesamtenergie-Obergrenze (${totalEUpper.toExponential(2)}); kein Abzug/Clamp → UNBESTIMMT.`,
    };
  }

  // Exact logical rest ONLY (u0 ≡ 0 and (a ≡ 0 or t === 0)): certified SUFFICIENT
  if (exactLogicalRest) {
    return {
      verdict: 'SUFFICIENT',
      boundStatus: 'CERTIFIED',
      hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
      forcingDisequilibrium: 0,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: 0,
      etaLowerBound: 0,
      etaUpperBound: 0,
      certifiedTotalEnergyUpperBound: 0,
      belowAbsoluteRestScale: true,
      inconsistentBounds: false,
      rationale:
        'Logisch nachgewiesener exakter Nullzustand (E0_max = 0 und a_max = 0 bzw. t = 0): Tiefenmittel exakt ausreichend.',
    };
  }

  // Only subtract a PROVEN lower bound on mean energy; NEVER subtract uncertified DA meanE!
  if (hasCertMeanLower) {
    const meanELower = input.certifiedMeanEnergyLowerBound!;
    const varUpper = roundUpNonNeg(Math.max(0, totalEUpper - meanELower));
    const etaUpper = totalEUpper > 0 ? Math.min(1, roundUpNonNeg(varUpper / totalEUpper)) : 1;
    if (meanELower > 0 && etaUpper < relTol) {
      return {
        verdict: 'SUFFICIENT',
        boundStatus: 'CERTIFIED',
        hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
        forcingDisequilibrium,
        poiseuilleRelErrorFloor: 0,
        varLowerBound: 0,
        varUpperBound: varUpper,
        etaLowerBound: 0,
        etaUpperBound: etaUpper,
        certifiedTotalEnergyUpperBound: totalEUpper,
        belowAbsoluteRestScale,
        inconsistentBounds: false,
        rationale: `Nachgewiesene Mittelwertenergie-Untergrenze ergibt η_max=${(etaUpper * 100).toFixed(2)}% < ${(relTol * 100).toFixed(1)}%.`,
      };
    }
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'CERTIFIED',
      hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
      forcingDisequilibrium,
      poiseuilleRelErrorFloor: 0,
      varLowerBound: 0,
      varUpperBound: varUpper,
      etaLowerBound: 0,
      etaUpperBound: etaUpper,
      certifiedTotalEnergyUpperBound: totalEUpper,
      belowAbsoluteRestScale,
      inconsistentBounds: false,
      rationale: `Zertifizierte Schranke Var ∈ [0, ${varUpper.toExponential(2)}], η_max=${(etaUpper * 100).toFixed(1)}% ≥ ${(relTol * 100).toFixed(1)}% → UNBESTIMMT.`,
    };
  }

  // Without a certified mean-energy lower bound, full totalEUpper could be shear variance (η up to 100%)
  return {
    verdict: 'UNBESTIMMT',
    boundStatus: 'CERTIFIED',
    hypothesisUsed: 'CERTIFIED_ENERGY_BOUND',
    forcingDisequilibrium,
    poiseuilleRelErrorFloor: 0,
    varLowerBound: 0,
    varUpperBound: totalEUpper,
    etaLowerBound: 0,
    etaUpperBound: 1,
    certifiedTotalEnergyUpperBound: totalEUpper,
    belowAbsoluteRestScale,
    inconsistentBounds: false,
    rationale: `Ohne nachgewiesene Mittelwertenergie-Untergrenze (ungesichertes DA-Mittel nicht abgezogen) gilt Var ∈ [0, ${totalEUpper.toExponential(2)}] m²/s² (rms ≤ ${rmsUpper.toExponential(2)} m/s), η ∈ [0, 1]${belowAbsoluteRestScale ? ' (unterhalb absoluter Ruhegrenze, aber nicht η=0)' : ''} → UNBESTIMMT.`,
  };
}

export type MomentBasisWitnessInput = {
  observables: ColumnObservables;
  modalCoeffsX: number[];
  modalCoeffsZ: number[];
  /**
   * Certified a-priori L2-RMS error upper bound ||u(T) - u_M(T)||_rms [m/s].
   * MUST be accompanied by BOTH errorBoundStatus === 'CERTIFIED' AND momentBoundsStatus === 'CERTIFIED'.
   * Missing status NEVER defaults to CERTIFIED (defaults conservatively to 'UNKNOWN' => UNBESTIMMT).
   */
  certifiedErrorNormBound?: number;
  errorBoundStatus?: BoundCertificationStatus;
  /** Explicit certification status of moment norms / mean / variance intervals (required for CERTIFIED verdict) */
  momentBoundsStatus?: BoundCertificationStatus;
  /** True ONLY when solver logically proved u_0 ≡ 0, a ≡ 0, u_M ≡ 0 (never inferred from underflow) */
  exactZeroStateProven?: boolean;
  relFluxTolerance?: number;
  tailModeTolerance?: number;
  restSpeedTol?: number;
};

export type MomentBasisWitnessOutput = {
  verdict: WitnessVerdict;
  boundStatus: BoundCertificationStatus;
  verticalVarianceShare: number;
  etaLowerBound: number;
  etaUpperBound: number;
  tailModeEnergyShare: number;
  basisUnderresolved: boolean;
  coverageCertified: boolean;
  /** Separate absolute energy-scale flag (√E_tot + eB <= restSpeedTol); NEVER implies η = 0 */
  belowAbsoluteRestScale: boolean;
  rationale: string;
};

export function evaluateMomentBasisWitness(
  input: MomentBasisWitnessInput,
): MomentBasisWitnessOutput {
  const { observables, modalCoeffsX, modalCoeffsZ, certifiedErrorNormBound } = input;
  const relTol = input.relFluxTolerance ?? 0.05;
  const tailTol = input.tailModeTolerance ?? 0.1;
  const restSpeedTol = input.restSpeedTol ?? 1e-4;

  let coeffsValid =
    Array.isArray(modalCoeffsX) &&
    Array.isArray(modalCoeffsZ) &&
    modalCoeffsX.length === modalCoeffsZ.length;
  if (coeffsValid) {
    for (let k = 0; k < modalCoeffsX.length; k++) {
      if (!Number.isFinite(modalCoeffsX[k]) || !Number.isFinite(modalCoeffsZ[k])) {
        coeffsValid = false;
        break;
      }
    }
  }

  const invalidObs =
    !coeffsValid ||
    !Number.isFinite(observables.uBar) ||
    !Number.isFinite(observables.vBar) ||
    !Number.isFinite(observables.varU) ||
    !Number.isFinite(observables.varV) ||
    observables.varU < 0 ||
    observables.varV < 0 ||
    !Number.isFinite(relTol) ||
    relTol <= 0 ||
    relTol >= 1 ||
    !Number.isFinite(tailTol) ||
    tailTol <= 0 ||
    tailTol >= 1 ||
    !Number.isFinite(restSpeedTol) ||
    restSpeedTol <= 0;

  if (invalidObs) {
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'UNKNOWN',
      verticalVarianceShare: NaN,
      etaLowerBound: 0,
      etaUpperBound: 1,
      tailModeEnergyShare: NaN,
      basisUnderresolved: false,
      coverageCertified: false,
      belowAbsoluteRestScale: false,
      rationale: 'Nicht-finite oder ungültige Observablen/Modalkoeffizienten: konservativ UNBESTIMMT.',
    };
  }

  // Scaled norms (immune to squaring underflow/overflow at 1e-200 or 1e+200 m/s)
  const sqrtMean = Math.hypot(observables.uBar, observables.vBar);
  const sqrtVarObs = Math.hypot(Math.sqrt(observables.varU), Math.sqrt(observables.varV));
  const modalNorm = Math.hypot(...modalCoeffsX, ...modalCoeffsZ);
  let sqrtVar = sqrtVarObs;
  if (sqrtVar === 0 && modalNorm > 0) {
    // Recover scaled variance norm if observables.varU/varV underflowed in Float64
    const rM = Math.min(1, sqrtMean / modalNorm);
    sqrtVar = modalNorm * Math.sqrt(Math.max(0, 1 - rM * rM));
  }
  const sqrtTot = Math.hypot(sqrtMean, sqrtVar);
  const sShare = Math.max(sqrtMean, sqrtVar);
  const verticalVarianceShare =
    sShare > 0 ? ((sqrtVar / sShare) ** 2) / ((sqrtMean / sShare) ** 2 + (sqrtVar / sShare) ** 2) : 0;

  const lastIdx = modalCoeffsX.length - 1;
  const tailNorm = lastIdx >= 0 ? Math.hypot(modalCoeffsX[lastIdx], modalCoeffsZ[lastIdx]) : 0;
  const tailModeEnergyShare = modalNorm > 0 ? (tailNorm / modalNorm) ** 2 : 0;
  const basisUnderresolved = tailModeEnergyShare >= tailTol;

  // NEVER default missing errorBoundStatus or momentBoundsStatus to CERTIFIED!
  const errStatus: BoundCertificationStatus = input.errorBoundStatus ?? 'UNKNOWN';
  const momStatus: BoundCertificationStatus = input.momentBoundsStatus ?? 'UNKNOWN';

  const coverageCertified =
    errStatus === 'CERTIFIED' &&
    momStatus === 'CERTIFIED' &&
    typeof certifiedErrorNormBound === 'number' &&
    Number.isFinite(certifiedErrorNormBound) &&
    certifiedErrorNormBound >= 0;

  if (!coverageCertified) {
    const reportedStatus: BoundCertificationStatus =
      errStatus === 'UNKNOWN' || momStatus === 'UNKNOWN'
        ? 'UNKNOWN'
        : errStatus === 'ESTIMATED' || momStatus === 'ESTIMATED'
          ? 'ESTIMATED'
          : 'UNKNOWN';
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: reportedStatus,
      verticalVarianceShare,
      etaLowerBound: 0,
      etaUpperBound: 1,
      tailModeEnergyShare,
      basisUnderresolved,
      coverageCertified: false,
      belowAbsoluteRestScale: false,
      rationale: `Fehlergrenze/Momentnorm nicht vollständig zertifiziert (err=${errStatus}, moment=${momStatus}): konservativ UNBESTIMMT.`,
    };
  }

  const eB = certifiedErrorNormBound!;
  // Include explicit summation rounding enclosure on mean/norm reconstruction for exact eigenbasis
  const momRoundMargin = modalNorm > 0 ? roundUpNonNeg((4 * modalCoeffsX.length + 16) * EPS_ROUND * modalNorm) : 0;
  const eEff = roundUpNonNeg(eB + momRoundMargin);

  const rmsUpper = roundUpNonNeg(sqrtTot + eEff);
  const belowAbsoluteRestScale = rmsUpper <= restSpeedTol;

  // Logical exact zero state ONLY (never inferred from squared underflow!)
  const exactZero =
    input.exactZeroStateProven === true &&
    modalNorm === 0 &&
    sqrtMean === 0 &&
    observables.varU === 0 &&
    observables.varV === 0 &&
    eB === 0 &&
    !basisUnderresolved;

  if (exactZero) {
    return {
      verdict: 'SUFFICIENT',
      boundStatus: 'CERTIFIED',
      verticalVarianceShare: 0,
      etaLowerBound: 0,
      etaUpperBound: 0,
      tailModeEnergyShare: 0,
      basisUnderresolved: false,
      coverageCertified: true,
      belowAbsoluteRestScale: true,
      rationale:
        'Logisch nachgewiesener exakter Nullzustand (u_0≡0, a≡0, u_M≡0, e_bound=0): Tiefenmittel exakt ausreichend.',
    };
  }

  // Scaled conservative η interval bounds (immune to underflow/overflow)
  const aLow = roundDownNonNeg(sqrtVar - eEff);
  const bHigh = roundUpNonNeg(sqrtMean + eEff);
  const sL = Math.max(aLow, bHigh);
  const etaLowerBound =
    sL > 0 ? roundDownNonNeg(((aLow / sL) ** 2) / ((aLow / sL) ** 2 + (bHigh / sL) ** 2)) : 0;

  const aHigh = roundUpNonNeg(sqrtVar + eEff);
  const bLow = roundDownNonNeg(sqrtMean - eEff);
  const sU = Math.max(aHigh, bLow);
  const etaUpperBound =
    sU > 0
      ? Math.min(1, roundUpNonNeg(((aHigh / sU) ** 2) / ((aHigh / sU) ** 2 + (bLow / sU) ** 2)))
      : 1;

  // 1. Certified insufficient under relative criterion (even if belowAbsoluteRestScale!)
  if (etaLowerBound >= relTol) {
    return {
      verdict: 'INSUFFICIENT',
      boundStatus: 'CERTIFIED',
      verticalVarianceShare,
      etaLowerBound,
      etaUpperBound,
      tailModeEnergyShare,
      basisUnderresolved,
      coverageCertified: true,
      belowAbsoluteRestScale,
      rationale: `Zertifiziert unzureichend: η_min=${(etaLowerBound * 100).toFixed(1)}% ≥ ${(relTol * 100).toFixed(1)}% (e_bound=${eB.toExponential(2)}, Endmode=${(tailModeEnergyShare * 100).toFixed(1)}%${belowAbsoluteRestScale ? ', absolut klein' : ''}).`,
    };
  }

  // 2. High-tail warning guard: never issue false SUFFICIENT
  if (basisUnderresolved) {
    return {
      verdict: 'UNBESTIMMT',
      boundStatus: 'CERTIFIED',
      verticalVarianceShare,
      etaLowerBound,
      etaUpperBound,
      tailModeEnergyShare,
      basisUnderresolved: true,
      coverageCertified: true,
      belowAbsoluteRestScale,
      rationale: `Hoher Endmodenanteil (${(tailModeEnergyShare * 100).toFixed(1)}% ≥ ${(tailTol * 100).toFixed(1)}%) bei nicht nachgewiesener Unzulänglichkeit: keine Entwarnung → UNBESTIMMT.`,
    };
  }

  // 3. Certified sufficient under relative criterion
  if (etaUpperBound < relTol) {
    return {
      verdict: 'SUFFICIENT',
      boundStatus: 'CERTIFIED',
      verticalVarianceShare,
      etaLowerBound,
      etaUpperBound,
      tailModeEnergyShare,
      basisUnderresolved: false,
      coverageCertified: true,
      belowAbsoluteRestScale,
      rationale: `Zertifiziert ausreichend: η_max=${(etaUpperBound * 100).toFixed(2)}% < ${(relTol * 100).toFixed(1)}% (e_bound=${eB.toExponential(2)}).`,
    };
  }

  return {
    verdict: 'UNBESTIMMT',
    boundStatus: 'CERTIFIED',
    verticalVarianceShare,
    etaLowerBound,
    etaUpperBound,
    tailModeEnergyShare,
    basisUnderresolved: false,
    coverageCertified: true,
    belowAbsoluteRestScale,
    rationale: `Fehlerintervall η ∈ [${(etaLowerBound * 100).toFixed(1)}%, ${(etaUpperBound * 100).toFixed(1)}%] überlappt Schwelle ${(relTol * 100).toFixed(1)}% (e_bound=${eB.toExponential(2)}${belowAbsoluteRestScale ? ', unterhalb absoluter Ruhegrenze' : ''}) → UNBESTIMMT.`,
  };
}
