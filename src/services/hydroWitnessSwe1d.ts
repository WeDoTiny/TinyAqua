/**
 * HydroWitness R0.2a — Isolated 1D Conservative Nonlinear Shallow Water Equations (SWE) Reference Solver.
 *
 * Governing equations (1D Saint-Venant, SI units):
 *   ∂h/∂t + ∂q/∂x = 0                                      [m/s]
 *   ∂q/∂t + ∂(q²/h + ½ g h²)/∂x = -g h ∂z_b/∂x             [m²/s²]
 *
 * State vector: U = (h, q)^T
 *   h(x,t) >= 0  [m]      Water depth
 *   z_b(x)       [m]      Bed elevation
 *   η = h + z_b  [m]      Free-surface elevation
 *   u = q / h    [m/s]    Depth-averaged horizontal velocity
 *   q = h u      [m²/s]   Specific discharge (momentum per unit density & width)
 *   g            [m/s²]   Gravitational acceleration (default 9.81)
 *   c = √(g h)   [m/s]    Gravity wave celerity
 *   E = ½ q²/h + ½ g h² + g h z_b  [m³/s²]  Specific mechanical energy density (× ρ for J/m²)
 *
 * Numerical scheme:
 * - Finite Volume Method on uniform grid x_i = xMin + (i + 0.5) Δx, i = 0..N-1.
 * - Well-balanced hydrostatic reconstruction (Audusse et al. 2004; Bollermann et al. 2013):
 *     z*_{i+1/2} = max(z_L, z_R)
 *     h*_L = max(0, h_L + z_L - z*_{i+1/2}),  h*_R = max(0, h_R + z_R - z*_{i+1/2})
 *   Preserves Lake-at-Rest (η = const, u = 0) to machine precision even over discontinuous
 *   and emergent (partially dry) beds while guaranteeing non-negative depths h >= 0.
 * - HLL Riemann flux with Toro (2001) dry-bed wave speed estimates for crisp wet/dry fronts.
 * - Optional 2nd-order MUSCL reconstruction (minmod limiter on η, h, u) + SSP-RK2 (Heun)
 *   time integration, with positivity-preserving slope clamping and Kurganov–Petrova (2007)
 *   velocity desingularization near dry fronts.
 * - Exact global conservation accounting for boundary mass/momentum fluxes & bed source.
 *
 * Strictly isolated research module: does NOT touch productive WaterEngine or UI.
 */

export type Swe1DBoundaryType = 'wall' | 'open';
export type Swe1DOrder = 1 | 2;
export type Swe1DAbortReason =
  | 'max_steps_exceeded'
  | 'retry_limit_exceeded'
  | 'invalid_dt'
  | 'non_finite'
  | 'negativity_violation'
  | 'cfl_violation'
  | 'dry_momentum_violation';

export type Swe1DConfig = {
  nCells: number;
  xMin: number; // [m]
  xMax: number; // [m]
  gravity: number; // [m/s²]
  cfl: number; // dimensionless, <= 0.45 recommended
  order: Swe1DOrder; // 1 = Godunov + Forward Euler, 2 = MUSCL-Minmod + SSP-RK2
  bcLeft: Swe1DBoundaryType;
  bcRight: Swe1DBoundaryType;
  /** Dry-bed velocity desingularization threshold [m] (default 1e-6) */
  dryTol?: number;
  /**
   * Enable strict interface-wave-speed CFL & stage positivity/finiteness rejection/retry (default true).
   * Set to false ONLY for forced-CFL negative-control tests.
   */
  allowCflRetry?: boolean;
  /** Maximum retries per step when a trial stage is rejected (default 12) */
  maxRetriesPerStep?: number;
  /** Tiny negative floating-point rounding tolerance [m] (default 1e-14); h < -negativityTol rejects */
  negativityTol?: number;
  /** Test-only multiplier for the initial trial dt of each step (default 1.0) to exercise rejection/retry */
  initialTrialDtMultiplier?: number;
  /** Research-only ablation flag for negative controls (default false) */
  ablateWellBalanced?: boolean;
  /** Research-only ablation flag for negative controls (default false) */
  ablateAdvectiveMomentum?: boolean;
};

export type Swe1DState = {
  readonly n: number;
  readonly dx: number;
  readonly xMin: number;
  readonly xMax: number;
  readonly gravity: number;
  time: number; // [s]
  steps: number;
  /** Maximum accepted interface HLL CFL (alias for maxInterfaceCflObserved) */
  maxCflObserved: number;
  /** Maximum accepted cell-center CFL: max(|u|+sqrt(gh)) * dt / dx */
  maxCellCflObserved: number;
  /** Maximum accepted interface HLL wave-bound CFL: max(|sL|,|sR|) * dt / dx */
  maxInterfaceCflObserved: number;
  /** Number of rejected trial steps/stages (never booked into accepted CFL/balances/time) */
  rejectedAttempts: number;
  minDepthObserved: number;
  /** Minimum depth observed across all accepted intermediate RK stages and final states */
  minStageDepthObserved: number;
  hasNonFinite: boolean;
  /** True if any stage (intermediate or final) encountered NaN/Inf on an accepted/forced step */
  stageNonFinite: boolean;
  /** True iff the latest advanceSwe1DTo reached targetTime cleanly without abort or NaN */
  completed: boolean;
  /** Explicit abort reason if advanceSwe1DTo terminated early */
  abortReason: Swe1DAbortReason | null;
  /** Cell center coordinates x_i [m] */
  x: Float64Array;
  /** Bed elevation z_b(x_i) [m] */
  z: Float64Array;
  /** Water depth h_i [m] */
  h: Float64Array;
  /** Specific discharge q_i = h_i u_i [m²/s] */
  q: Float64Array;
  /** Cumulative mass flux entering across domain boundaries ∫(F_h,L - F_h,R) dt [m²] */
  cumBoundaryMassFlux: number;
  /** Cumulative momentum flux entering across boundaries ∫(F_q,L - F_q,R) dt [m³/s] */
  cumBoundaryMomentumFlux: number;
  /** Cumulative bed-topography momentum source ∫ Σ S_bed,i Δx dt [m³/s] */
  cumBedMomentumSource: number;
  /** Cumulative tiny rounding mass clipped when h ∈ [-negativityTol, 0) [m²] */
  cumDryRoundingMassClip: number;
  /** Cumulative tiny rounding momentum clipped when h == 0 and |q| <= 1e-13 [m³/s] */
  cumDryRoundingMomentumClip: number;
  /** Initial integrated mass ∫ h dx [m²] */
  initialMass: number;
  /** Initial integrated momentum ∫ q dx [m³/s] */
  initialMomentum: number;
  /** Initial integrated specific mechanical energy ∫ E dx [m⁴/s²] */
  initialEnergy: number;
  /** Maximum energy increase observed in any single accepted step [m⁴/s²] */
  maxStepEnergyIncrease: number;
};

export type Swe1DDiagnostics = {
  time: number;
  steps: number;
  completed: boolean;
  abortReason: Swe1DAbortReason | null;
  mass: number; // ∫ h dx [m²]
  massBalanceResidual: number; // Raw M(t) - M(0) - cumBoundaryMassFlux [m²]
  massBalanceResidualAdjusted: number; // Raw residual minus booked rounding clip [m²]
  momentum: number; // ∫ q dx [m³/s]
  momentumBalanceResidual: number; // Raw P(t) - P(0) - cumBoundaryMomentumFlux - cumBedMomentumSource [m³/s]
  momentumBalanceResidualAdjusted: number; // Raw residual minus booked rounding clip [m³/s]
  cumDryRoundingMassClip: number;
  cumDryRoundingMomentumClip: number;
  energy: number; // ∫ E dx [m⁴/s²]
  energyChange: number; // E(t) - E(0) [m⁴/s²]
  maxStepEnergyIncrease: number;
  minDepth: number;
  minStageDepth: number;
  maxVelocity: number;
  maxCflObserved: number;
  maxCellCflObserved: number;
  maxInterfaceCflObserved: number;
  rejectedAttempts: number;
  hasNonFinite: boolean;
  stageNonFinite: boolean;
};

function minmod(a: number, b: number): number {
  if (a * b <= 0) return 0;
  return Math.abs(a) < Math.abs(b) ? a : b;
}

/**
 * Kurganov–Petrova (2007) positivity-safe velocity desingularization:
 *   u = sqrt(2) * h * q / sqrt(h^4 + max(h^4, eps^4))
 * Ensures u -> 0 smoothly as h -> 0 without 0/0 division or velocity spikes.
 */
export function safeVelocity(h: number, q: number, dryTol: number): number {
  if (h <= 0) return 0;
  if (h > dryTol * 10) return q / h;
  const h2 = h * h;
  const h4 = h2 * h2;
  const eps4 = dryTol * dryTol * dryTol * dryTol;
  const denom = Math.sqrt(h4 + Math.max(h4, eps4));
  return (Math.SQRT2 * h * q) / denom;
}

export function computeIntegratedQuantities(
  state: Pick<Swe1DState, 'n' | 'dx' | 'gravity' | 'h' | 'q' | 'z'>,
  dryTol = 1e-6,
): { mass: number; momentum: number; energy: number; minDepth: number; maxVelocity: number } {
  const { n, dx, gravity: g, h, q, z } = state;
  let mass = 0;
  let momentum = 0;
  let energy = 0;
  let minDepth = Infinity;
  let maxVelocity = 0;
  for (let i = 0; i < n; i++) {
    const hi = h[i];
    const qi = q[i];
    const zi = z[i];
    if (hi < minDepth) minDepth = hi;
    const ui = safeVelocity(hi, qi, dryTol);
    const au = Math.abs(ui);
    if (au > maxVelocity) maxVelocity = au;
    mass += hi * dx;
    momentum += qi * dx;
    // Specific mechanical energy density E = 0.5*h*u^2 + 0.5*g*h^2 + g*h*z
    const eCell = 0.5 * hi * ui * ui + 0.5 * g * hi * hi + g * hi * zi;
    energy += eCell * dx;
  }
  return { mass, momentum, energy, minDepth, maxVelocity };
}

export function createSwe1DState(
  config: Swe1DConfig,
  initFn: (x: number, i: number) => { z: number; h: number; u?: number; q?: number },
): Swe1DState {
  const n = config.nCells;
  const dx = (config.xMax - config.xMin) / n;
  const x = new Float64Array(n);
  const z = new Float64Array(n);
  const h = new Float64Array(n);
  const q = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const xi = config.xMin + (i + 0.5) * dx;
    x[i] = xi;
    const init = initFn(xi, i);
    z[i] = init.z;
    h[i] = Math.max(0, init.h);
    q[i] = init.q !== undefined ? init.q : h[i] * (init.u ?? 0);
  }

  const dryTol = config.dryTol ?? 1e-6;
  const initQ = computeIntegratedQuantities(
    { n, dx, gravity: config.gravity, h, q, z },
    dryTol,
  );

  return {
    n,
    dx,
    xMin: config.xMin,
    xMax: config.xMax,
    gravity: config.gravity,
    time: 0,
    steps: 0,
    maxCflObserved: 0,
    maxCellCflObserved: 0,
    maxInterfaceCflObserved: 0,
    rejectedAttempts: 0,
    minDepthObserved: initQ.minDepth,
    minStageDepthObserved: initQ.minDepth,
    hasNonFinite: false,
    stageNonFinite: false,
    completed: true,
    abortReason: null,
    x,
    z,
    h,
    q,
    cumBoundaryMassFlux: 0,
    cumBoundaryMomentumFlux: 0,
    cumBedMomentumSource: 0,
    cumDryRoundingMassClip: 0,
    cumDryRoundingMomentumClip: 0,
    initialMass: initQ.mass,
    initialMomentum: initQ.momentum,
    initialEnergy: initQ.energy,
    maxStepEnergyIncrease: 0,
  };
}

/**
 * HLL Riemann flux for 1D SWE with Toro (2001) wet/dry wave speed estimates.
 * Returns [F_h, F_q, maxWaveSpeed].
 */
function hllFlux(
  hL: number,
  uL: number,
  hR: number,
  uR: number,
  g: number,
  ablateAdvectiveMomentum: boolean,
): [number, number, number] {
  if (hL <= 0 && hR <= 0) {
    return [0, 0, 0];
  }

  const cL = Math.sqrt(g * hL);
  const cR = Math.sqrt(g * hR);
  const advScale = ablateAdvectiveMomentum ? 0 : 1;

  // Toro (2001) exact dry-bed & Einfeldt/Davis wet-bed wave speed bounds
  let sL: number;
  let sR: number;
  if (hL <= 0) {
    sL = uR - 2 * cR;
    sR = uR + cR;
  } else if (hR <= 0) {
    sL = uL - cL;
    sR = uL + 2 * cL;
  } else {
    const uStar = 0.5 * (uL + uR) + cL - cR;
    const cStar = 0.5 * (cL + cR) + 0.25 * (uL - uR);
    sL = Math.min(uL - cL, uStar - cStar);
    sR = Math.max(uR + cR, uStar + cStar);
  }

  const qL = hL * uL;
  const qR = hR * uR;
  const fhL = qL;
  const fqL = advScale * hL * uL * uL + 0.5 * g * hL * hL;
  const fhR = qR;
  const fqR = advScale * hR * uR * uR + 0.5 * g * hR * hR;

  const maxSpeed = Math.max(Math.abs(sL), Math.abs(sR));

  if (sL >= 0) {
    return [fhL, fqL, maxSpeed];
  }
  if (sR <= 0) {
    return [fhR, fqR, maxSpeed];
  }

  const invDenom = 1 / (sR - sL);
  const fh = (sR * fhL - sL * fhR + sL * sR * (hR - hL)) * invDenom;
  const fq = (sR * fqL - sL * fqR + sL * sR * (qR - qL)) * invDenom;
  return [fh, fq, maxSpeed];
}

type RhsWorkspace = {
  u: Float64Array;
  eta: Float64Array;
  hL: Float64Array;
  hR: Float64Array;
  uL: Float64Array;
  uR: Float64Array;
  zL: Float64Array;
  zR: Float64Array;
  fh: Float64Array;
  fq: Float64Array;
  dh: Float64Array;
  dq: Float64Array;
  dh1: Float64Array;
  dq1: Float64Array;
  hStage: Float64Array;
  qStage: Float64Array;
  hNext: Float64Array;
  qNext: Float64Array;
};

function createWorkspace(n: number): RhsWorkspace {
  return {
    u: new Float64Array(n),
    eta: new Float64Array(n),
    hL: new Float64Array(n),
    hR: new Float64Array(n),
    uL: new Float64Array(n),
    uR: new Float64Array(n),
    zL: new Float64Array(n),
    zR: new Float64Array(n),
    fh: new Float64Array(n + 1),
    fq: new Float64Array(n + 1),
    dh: new Float64Array(n),
    dq: new Float64Array(n),
    dh1: new Float64Array(n),
    dq1: new Float64Array(n),
    hStage: new Float64Array(n),
    qStage: new Float64Array(n),
    hNext: new Float64Array(n),
    qNext: new Float64Array(n),
  };
}

/**
 * Compute semi-discrete spatial RHS (dh/dt, dq/dt) + exact boundary fluxes & bed source.
 */
function computeSpatialRhs(
  h: Float64Array,
  q: Float64Array,
  z: Float64Array,
  dx: number,
  config: Swe1DConfig,
  ws: RhsWorkspace,
): {
  maxSpeed: number;
  boundaryMassFlux: number;
  boundaryMomentumFlux: number;
  bedMomentumSource: number;
} {
  const n = config.nCells;
  const g = config.gravity;
  const dryTol = config.dryTol ?? 1e-6;
  const useSecondOrder = config.order === 2;
  const ablateWB = Boolean(config.ablateWellBalanced);
  const ablateAdv = Boolean(config.ablateAdvectiveMomentum);

  const { u, eta, hL, hR, uL, uR, zL, zR, fh, fq, dh, dq } = ws;

  for (let i = 0; i < n; i++) {
    u[i] = safeVelocity(h[i], q[i], dryTol);
    eta[i] = h[i] + z[i];
  }

  // 1. Cell-interface reconstruction (1st-order piecewise constant or 2nd-order MUSCL-Minmod)
  // For cell i: (hL[i], uL[i], zL[i]) is the state at the LEFT edge (i - 1/2)+,
  //             (hR[i], uR[i], zR[i]) is the state at the RIGHT edge (i + 1/2)-.
  for (let i = 0; i < n; i++) {
    if (!useSecondOrder || i === 0 || i === n - 1) {
      hL[i] = h[i];
      hR[i] = h[i];
      uL[i] = u[i];
      uR[i] = u[i];
      zL[i] = z[i];
      zR[i] = z[i];
    } else {
      // If any neighbor is nearly dry, drop smoothly to 1st order to preserve strict positivity & C-property
      const nearDry = h[i] <= dryTol * 10 || h[i - 1] <= dryTol * 10 || h[i + 1] <= dryTol * 10;
      if (nearDry) {
        hL[i] = h[i];
        hR[i] = h[i];
        uL[i] = u[i];
        uR[i] = u[i];
        zL[i] = z[i];
        zR[i] = z[i];
      } else {
        const dEta = 0.5 * minmod(eta[i] - eta[i - 1], eta[i + 1] - eta[i]);
        let dH = 0.5 * minmod(h[i] - h[i - 1], h[i + 1] - h[i]);
        const dU = 0.5 * minmod(u[i] - u[i - 1], u[i + 1] - u[i]);

        // Positivity clamp on reconstructed depth
        if (h[i] - Math.abs(dH) < 0) {
          dH = Math.sign(dH) * h[i];
        }

        hL[i] = h[i] - dH;
        hR[i] = h[i] + dH;
        uL[i] = u[i] - dU;
        uR[i] = u[i] + dU;
        // Reconstruct bed consistently from η and h so η_L = h_L + z_L and η_R = h_R + z_R
        // preserves exact Lake-at-Rest (dEta = 0 => η_L = η_R = η_i)!
        const etaL = eta[i] - dEta;
        const etaR = eta[i] + dEta;
        zL[i] = etaL - hL[i];
        zR[i] = etaR - hR[i];
      }
    }
  }

  // 2. Interface Riemann fluxes F_{i+1/2} for interfaces k = 0..N
  // Also accumulate well-balanced hydrostatic source corrections per cell.
  dh.fill(0);
  dq.fill(0);

  let maxSpeed = 0;
  let bedMomentumSource = 0;

  for (let k = 0; k <= n; k++) {
    let leftH: number;
    let leftU: number;
    let leftZ: number;
    let rightH: number;
    let rightU: number;
    let rightZ: number;

    if (k === 0) {
      rightH = hL[0];
      rightU = uL[0];
      rightZ = zL[0];
      leftH = rightH;
      leftZ = rightZ;
      leftU = config.bcLeft === 'wall' ? -rightU : rightU;
    } else if (k === n) {
      leftH = hR[n - 1];
      leftU = uR[n - 1];
      leftZ = zR[n - 1];
      rightH = leftH;
      rightZ = leftZ;
      rightU = config.bcRight === 'wall' ? -leftU : leftU;
    } else {
      leftH = hR[k - 1];
      leftU = uR[k - 1];
      leftZ = zR[k - 1];
      rightH = hL[k];
      rightU = uL[k];
      rightZ = zL[k];
    }

    let hStarL: number;
    let hStarR: number;
    if (ablateWB) {
      // Negative control: NO hydrostatic reconstruction
      hStarL = leftH;
      hStarR = rightH;
    } else {
      const zStar = Math.max(leftZ, rightZ);
      hStarL = Math.max(0, leftH + leftZ - zStar);
      hStarR = Math.max(0, rightH + rightZ - zStar);
    }

    const [fluxH, fluxQ, spd] = hllFlux(hStarL, leftU, hStarR, rightU, g, ablateAdv);
    fh[k] = fluxH;
    fq[k] = fluxQ;
    if (spd > maxSpeed) maxSpeed = spd;

    // Interface hydrostatic source corrections (Audusse et al. 2004):
    // Cell k-1 (left of interface k):  +0.5*g*(hStarL^2 - leftH^2) / dx
    // Cell k   (right of interface k): -0.5*g*(hStarR^2 - rightH^2) / dx
    if (!ablateWB) {
      if (k > 0) {
        const sL = 0.5 * g * (hStarL * hStarL - leftH * leftH);
        dq[k - 1] += sL / dx;
        bedMomentumSource += sL;
      }
      if (k < n) {
        const sR = 0.5 * g * (hStarR * hStarR - rightH * rightH);
        dq[k] -= sR / dx;
        bedMomentumSource -= sR;
      }
    }
  }

  // 3. Flux divergence + centered cell bed-slope term (2nd-order well-balanced / negative control)
  const invDx = 1 / dx;
  for (let i = 0; i < n; i++) {
    dh[i] += -(fh[i + 1] - fh[i]) * invDx;
    dq[i] += -(fq[i + 1] - fq[i]) * invDx;

    if (ablateWB) {
      // Naive centered -g * h_i * (z_{i+1} - z_{i-1}) / (2 dx) — intentionally non-well-balanced
      const zPrev = i > 0 ? z[i - 1] : z[i];
      const zNext = i < n - 1 ? z[i + 1] : z[i];
      const sNaive = -g * h[i] * ((zNext - zPrev) * 0.5);
      dq[i] += sNaive * invDx;
      bedMomentumSource += sNaive;
    } else if (useSecondOrder) {
      // Well-balanced 2nd-order interior bed-slope source: -g * 0.5*(hL + hR) * (zR - zL) / dx
      const sCell = -g * 0.5 * (hL[i] + hR[i]) * (zR[i] - zL[i]);
      dq[i] += sCell * invDx;
      bedMomentumSource += sCell;
    }
  }

  return {
    maxSpeed,
    boundaryMassFlux: fh[0] - fh[n],
    boundaryMomentumFlux: fq[0] - fq[n],
    bedMomentumSource,
  };
}

/**
 * Compute maximum wave speed λ_max = max_i (|u_i| + √(g h_i)) for CFL time-step control.
 */
export function computeMaxWaveSpeed(
  state: Pick<Swe1DState, 'n' | 'gravity' | 'h' | 'q'>,
  dryTol = 1e-6,
): number {
  const { n, gravity: g, h, q } = state;
  let maxSpd = 0;
  for (let i = 0; i < n; i++) {
    const hi = h[i];
    if (hi <= 0) continue;
    const ui = safeVelocity(hi, q[i], dryTol);
    const spd = Math.abs(ui) + Math.sqrt(g * hi);
    if (spd > maxSpd) maxSpd = spd;
  }
  return maxSpd;
}

type CandidateValidation = {
  ok: boolean;
  reason: Swe1DAbortReason | null;
  minDepth: number;
  roundingMassClip: number;
  roundingMomentumClip: number;
};

/**
 * Validate a candidate (h, q) state for finiteness, non-negativity, and dry-cell momentum consistency.
 * Does NOT silently zero momentum when h <= 0 unless |q| <= 1e-13 (pure floating-point rounding),
 * in which case any clipped rounding mass/momentum is explicitly tallied.
 */
function validateAndNormalizeCandidate(
  hArr: Float64Array,
  qArr: Float64Array,
  n: number,
  dx: number,
  negativityTol: number,
  dryMomentumTol = 1e-13,
): CandidateValidation {
  let minDepth = Infinity;
  let roundingMassClip = 0;
  let roundingMomentumClip = 0;

  for (let i = 0; i < n; i++) {
    const hi = hArr[i];
    const qi = qArr[i];
    if (!Number.isFinite(hi) || !Number.isFinite(qi)) {
      return {
        ok: false,
        reason: 'non_finite',
        minDepth: NaN,
        roundingMassClip: 0,
        roundingMomentumClip: 0,
      };
    }
    if (hi < -negativityTol) {
      return {
        ok: false,
        reason: 'negativity_violation',
        minDepth: hi,
        roundingMassClip: 0,
        roundingMomentumClip: 0,
      };
    }
    if (hi <= 0) {
      if (Math.abs(qi) > dryMomentumTol) {
        return {
          ok: false,
          reason: 'dry_momentum_violation',
          minDepth: hi,
          roundingMassClip: 0,
          roundingMomentumClip: 0,
        };
      }
      if (hi < 0) {
        roundingMassClip += -hi * dx;
        hArr[i] = 0;
      }
      if (qi !== 0) {
        roundingMomentumClip += -qi * dx;
        qArr[i] = 0;
      }
      if (0 < minDepth) minDepth = 0;
    } else if (hi < minDepth) {
      minDepth = hi;
    }
  }

  return {
    ok: true,
    reason: null,
    minDepth,
    roundingMassClip,
    roundingMomentumClip,
  };
}

/**
 * Advance the 1D conservative SWE reference solver from current state.time to targetTime.
 *
 * HydroWitness R0.2a numerical hardening:
 * - Chooses dt from the actual HLL interface wave-speed bound (rhs1.maxSpeed) computed once per step
 *   with zero duplicate Stage-1 flux evaluation.
 * - For SSP-RK2, validates BOTH intermediate stage (hStage, qStage) BEFORE RHS2 and final state
 *   (hNext, qNext) for finiteness, positivity (h >= -negativityTol), dry-momentum consistency,
 *   and interface CFL.
 * - Rejects inadmissible trial steps with ZERO mutation to state, balances, time, or accepted CFL;
 *   retries with reduced dt up to maxRetriesPerStep.
 * - Exits cleanly with explicit completed/abortReason on step-budget exhaustion, retry exhaustion,
 *   invalid dt, or non-finite state.
 */
export function advanceSwe1DTo(
  state: Swe1DState,
  config: Swe1DConfig,
  targetTime: number,
  maxSteps = 200000,
): Swe1DDiagnostics {
  const n = state.n;
  const dx = state.dx;
  const dryTol = config.dryTol ?? 1e-6;
  const allowCflRetry = config.allowCflRetry !== false;
  const maxRetries = config.maxRetriesPerStep ?? 12;
  const negativityTol = config.negativityTol ?? 1e-14;
  const trialDtMult = config.initialTrialDtMultiplier ?? 1.0;
  const ws = createWorkspace(n);

  state.abortReason = null;
  state.completed = false;

  if (!Number.isFinite(config.cfl) || config.cfl <= 0 || !Number.isFinite(targetTime)) {
    state.abortReason = 'invalid_dt';
    return getSwe1DDiagnostics(state, dryTol);
  }

  const cflTol = config.cfl + 1e-9;
  let lastAcceptedDt = 0;

  while (state.time < targetTime - 1e-14 && state.steps < maxSteps) {
    const remaining = targetTime - state.time;
    const cellSpd1 = computeMaxWaveSpeed(state, dryTol);
    const rhs1 = computeSpatialRhs(state.h, state.q, state.z, dx, config, ws);
    // Preserve Stage-1 RHS so retries never recompute L(U^n)
    ws.dh1.set(ws.dh);
    ws.dq1.set(ws.dq);

    const ifaceSpd1 = rhs1.maxSpeed;
    if (!Number.isFinite(cellSpd1) || !Number.isFinite(ifaceSpd1)) {
      state.hasNonFinite = true;
      state.stageNonFinite = true;
      state.abortReason = 'non_finite';
      break;
    }

    const baseSpd = allowCflRetry ? Math.max(ifaceSpd1, cellSpd1) : cellSpd1;
    const dtBound = baseSpd > 1e-12 ? Math.min(remaining, (config.cfl * dx) / baseSpd) : remaining;
    let dt = dtBound;
    if (allowCflRetry && config.order === 2 && lastAcceptedDt > 0 && trialDtMult === 1.0) {
      // Conservative dt predictor: bounded growth from last accepted dt, capped by current HLL bound
      dt = Math.min(dtBound, lastAcceptedDt * 1.005);
    }
    if (trialDtMult !== 1.0) {
      dt = Math.min(remaining, dt * trialDtMult);
    }

    if (!Number.isFinite(dt) || dt <= 0) {
      state.abortReason = 'invalid_dt';
      break;
    }

    const eBefore = computeIntegratedQuantities(state, dryTol).energy;

    if (!allowCflRetry) {
      // Forced-step mode (explicitly reserved for negative controls such as CFL=1.35)
      const cellCfl1 = cellSpd1 > 0 ? (cellSpd1 * dt) / dx : 0;
      const ifaceCfl1 = ifaceSpd1 > 0 ? (ifaceSpd1 * dt) / dx : 0;
      let stepMaxCellCfl = cellCfl1;
      let stepMaxIfaceCfl = ifaceCfl1;

      if (config.order === 1) {
        for (let i = 0; i < n; i++) {
          const nextH = state.h[i] + dt * ws.dh1[i];
          const nextQ = state.q[i] + dt * ws.dq1[i];
          if (!Number.isFinite(nextH) || !Number.isFinite(nextQ)) {
            state.hasNonFinite = true;
            state.stageNonFinite = true;
          }
          state.h[i] = nextH;
          state.q[i] = nextQ;
          if (nextH < state.minDepthObserved) state.minDepthObserved = nextH;
          if (nextH < state.minStageDepthObserved) state.minStageDepthObserved = nextH;
        }
        state.cumBoundaryMassFlux += dt * rhs1.boundaryMassFlux;
        state.cumBoundaryMomentumFlux += dt * rhs1.boundaryMomentumFlux;
        state.cumBedMomentumSource += dt * rhs1.bedMomentumSource;
      } else {
        for (let i = 0; i < n; i++) {
          const h1 = state.h[i] + dt * ws.dh1[i];
          const q1 = state.q[i] + dt * ws.dq1[i];
          if (!Number.isFinite(h1) || !Number.isFinite(q1)) {
            state.stageNonFinite = true;
            state.hasNonFinite = true;
          }
          if (h1 < state.minStageDepthObserved) state.minStageDepthObserved = h1;
          ws.hStage[i] = h1;
          ws.qStage[i] = q1;
        }
        if (state.stageNonFinite) {
          state.abortReason = 'non_finite';
          break;
        }
        const cellSpd2 = computeMaxWaveSpeed(
          { n, gravity: state.gravity, h: ws.hStage, q: ws.qStage },
          dryTol,
        );
        const rhs2 = computeSpatialRhs(ws.hStage, ws.qStage, state.z, dx, config, ws);
        if (cellSpd2 > 0) stepMaxCellCfl = Math.max(stepMaxCellCfl, (cellSpd2 * dt) / dx);
        if (rhs2.maxSpeed > 0) stepMaxIfaceCfl = Math.max(stepMaxIfaceCfl, (rhs2.maxSpeed * dt) / dx);

        for (let i = 0; i < n; i++) {
          const nextH = 0.5 * (state.h[i] + ws.hStage[i] + dt * ws.dh[i]);
          const nextQ = 0.5 * (state.q[i] + ws.qStage[i] + dt * ws.dq[i]);
          if (!Number.isFinite(nextH) || !Number.isFinite(nextQ)) {
            state.hasNonFinite = true;
            state.stageNonFinite = true;
          }
          state.h[i] = nextH;
          state.q[i] = nextQ;
          if (nextH < state.minDepthObserved) state.minDepthObserved = nextH;
          if (nextH < state.minStageDepthObserved) state.minStageDepthObserved = nextH;
        }
        state.cumBoundaryMassFlux += 0.5 * dt * (rhs1.boundaryMassFlux + rhs2.boundaryMassFlux);
        state.cumBoundaryMomentumFlux +=
          0.5 * dt * (rhs1.boundaryMomentumFlux + rhs2.boundaryMomentumFlux);
        state.cumBedMomentumSource +=
          0.5 * dt * (rhs1.bedMomentumSource + rhs2.bedMomentumSource);
      }

      if (stepMaxCellCfl > state.maxCellCflObserved) state.maxCellCflObserved = stepMaxCellCfl;
      if (stepMaxIfaceCfl > state.maxInterfaceCflObserved) {
        state.maxInterfaceCflObserved = stepMaxIfaceCfl;
        state.maxCflObserved = stepMaxIfaceCfl;
      }

      state.time += dt;
      state.steps++;

      const eAfter = computeIntegratedQuantities(state, dryTol).energy;
      const dE = eAfter - eBefore;
      if (Number.isFinite(dE) && dE > state.maxStepEnergyIncrease) {
        state.maxStepEnergyIncrease = dE;
      }
      if (state.hasNonFinite) {
        state.abortReason = 'non_finite';
        break;
      }
      continue;
    }

    // Strict CFL & stage-validated adaptive step with clean non-mutating rejection/retry
    let accepted = false;
    let lastFailReason: Swe1DAbortReason = 'retry_limit_exceeded';

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      if (!Number.isFinite(dt) || (dt <= 1e-15 && remaining > 1e-14)) {
        lastFailReason = 'invalid_dt';
        break;
      }

      const cellCfl1 = cellSpd1 > 0 ? (cellSpd1 * dt) / dx : 0;
      const ifaceCfl1 = ifaceSpd1 > 0 ? (ifaceSpd1 * dt) / dx : 0;

      if (ifaceCfl1 > cflTol || cellCfl1 > cflTol) {
        state.rejectedAttempts++;
        lastFailReason = 'cfl_violation';
        const limSpd = Math.max(ifaceSpd1, cellSpd1);
        dt = Math.min(dt * 0.5, (0.95 * config.cfl * dx) / limSpd);
        continue;
      }

      if (config.order === 1) {
        for (let i = 0; i < n; i++) {
          ws.hNext[i] = state.h[i] + dt * ws.dh1[i];
          ws.qNext[i] = state.q[i] + dt * ws.dq1[i];
        }
        const vFinal = validateAndNormalizeCandidate(ws.hNext, ws.qNext, n, dx, negativityTol);
        if (!vFinal.ok) {
          state.rejectedAttempts++;
          lastFailReason = vFinal.reason ?? 'negativity_violation';
          dt *= 0.5;
          continue;
        }

        // Commit accepted 1st-order step
        state.h.set(ws.hNext);
        state.q.set(ws.qNext);
        state.cumBoundaryMassFlux += dt * rhs1.boundaryMassFlux;
        state.cumBoundaryMomentumFlux += dt * rhs1.boundaryMomentumFlux;
        state.cumBedMomentumSource += dt * rhs1.bedMomentumSource;
        state.cumDryRoundingMassClip += vFinal.roundingMassClip;
        state.cumDryRoundingMomentumClip += vFinal.roundingMomentumClip;
        if (cellCfl1 > state.maxCellCflObserved) state.maxCellCflObserved = cellCfl1;
        if (ifaceCfl1 > state.maxInterfaceCflObserved) {
          state.maxInterfaceCflObserved = ifaceCfl1;
          state.maxCflObserved = ifaceCfl1;
        }
        if (vFinal.minDepth < state.minDepthObserved) state.minDepthObserved = vFinal.minDepth;
        if (vFinal.minDepth < state.minStageDepthObserved) {
          state.minStageDepthObserved = vFinal.minDepth;
        }
        accepted = true;
        break;
      } else {
        // SSP-RK2 Stage 1 candidate (no state mutation)
        for (let i = 0; i < n; i++) {
          ws.hStage[i] = state.h[i] + dt * ws.dh1[i];
          ws.qStage[i] = state.q[i] + dt * ws.dq1[i];
        }
        const vStage1 = validateAndNormalizeCandidate(ws.hStage, ws.qStage, n, dx, negativityTol);
        if (!vStage1.ok) {
          state.rejectedAttempts++;
          lastFailReason = vStage1.reason ?? 'negativity_violation';
          dt *= 0.5;
          continue;
        }

        // Stage 2 RHS & wave-speed CFL check
        const cellSpd2 = computeMaxWaveSpeed(
          { n, gravity: state.gravity, h: ws.hStage, q: ws.qStage },
          dryTol,
        );
        const rhs2 = computeSpatialRhs(ws.hStage, ws.qStage, state.z, dx, config, ws);
        if (!Number.isFinite(cellSpd2) || !Number.isFinite(rhs2.maxSpeed)) {
          state.rejectedAttempts++;
          lastFailReason = 'non_finite';
          dt *= 0.5;
          continue;
        }

        const cellCfl2 = cellSpd2 > 0 ? (cellSpd2 * dt) / dx : 0;
        const ifaceCfl2 = rhs2.maxSpeed > 0 ? (rhs2.maxSpeed * dt) / dx : 0;
        if (ifaceCfl2 > cflTol || cellCfl2 > cflTol) {
          state.rejectedAttempts++;
          lastFailReason = 'cfl_violation';
          const limSpd2 = Math.max(rhs2.maxSpeed, cellSpd2);
          dt = Math.min(dt * 0.9, (0.98 * config.cfl * dx) / limSpd2);
          continue;
        }

        // SSP-RK2 Final state candidate (no state mutation)
        for (let i = 0; i < n; i++) {
          ws.hNext[i] = 0.5 * (state.h[i] + ws.hStage[i] + dt * ws.dh[i]);
          ws.qNext[i] = 0.5 * (state.q[i] + ws.qStage[i] + dt * ws.dq[i]);
        }
        const vFinal = validateAndNormalizeCandidate(ws.hNext, ws.qNext, n, dx, negativityTol);
        if (!vFinal.ok) {
          state.rejectedAttempts++;
          lastFailReason = vFinal.reason ?? 'negativity_violation';
          dt *= 0.5;
          continue;
        }

        // Commit accepted SSP-RK2 step
        state.h.set(ws.hNext);
        state.q.set(ws.qNext);
        state.cumBoundaryMassFlux += 0.5 * dt * (rhs1.boundaryMassFlux + rhs2.boundaryMassFlux);
        state.cumBoundaryMomentumFlux +=
          0.5 * dt * (rhs1.boundaryMomentumFlux + rhs2.boundaryMomentumFlux);
        state.cumBedMomentumSource +=
          0.5 * dt * (rhs1.bedMomentumSource + rhs2.bedMomentumSource);
        state.cumDryRoundingMassClip += 0.5 * vStage1.roundingMassClip + vFinal.roundingMassClip;
        state.cumDryRoundingMomentumClip +=
          0.5 * vStage1.roundingMomentumClip + vFinal.roundingMomentumClip;

        const stepCellCfl = Math.max(cellCfl1, cellCfl2);
        const stepIfaceCfl = Math.max(ifaceCfl1, ifaceCfl2);
        if (stepCellCfl > state.maxCellCflObserved) state.maxCellCflObserved = stepCellCfl;
        if (stepIfaceCfl > state.maxInterfaceCflObserved) {
          state.maxInterfaceCflObserved = stepIfaceCfl;
          state.maxCflObserved = stepIfaceCfl;
        }
        if (vFinal.minDepth < state.minDepthObserved) state.minDepthObserved = vFinal.minDepth;
        const stepMinStage = Math.min(vStage1.minDepth, vFinal.minDepth);
        if (stepMinStage < state.minStageDepthObserved) state.minStageDepthObserved = stepMinStage;

        accepted = true;
        break;
      }
    }

    if (!accepted) {
      state.abortReason = lastFailReason === 'invalid_dt' ? 'invalid_dt' : 'retry_limit_exceeded';
      state.completed = false;
      break;
    }

    state.time += dt;
    state.steps++;
    lastAcceptedDt = dt;

    const eAfter = computeIntegratedQuantities(state, dryTol).energy;
    const dE = eAfter - eBefore;
    if (dE > state.maxStepEnergyIncrease) {
      state.maxStepEnergyIncrease = dE;
    }
  }

  if (state.abortReason === null) {
    if (state.time < targetTime - 1e-12) {
      state.abortReason = 'max_steps_exceeded';
      state.completed = false;
    } else if (state.hasNonFinite || state.stageNonFinite) {
      state.abortReason = 'non_finite';
      state.completed = false;
    } else {
      state.completed = true;
    }
  }

  return getSwe1DDiagnostics(state, dryTol);
}

export function getSwe1DDiagnostics(state: Swe1DState, dryTol = 1e-6): Swe1DDiagnostics {
  const q = computeIntegratedQuantities(state, dryTol);
  const massBalanceResidual = q.mass - state.initialMass - state.cumBoundaryMassFlux;
  const momentumBalanceResidual =
    q.momentum -
    state.initialMomentum -
    state.cumBoundaryMomentumFlux -
    state.cumBedMomentumSource;
  const massBalanceResidualAdjusted = massBalanceResidual - state.cumDryRoundingMassClip;
  const momentumBalanceResidualAdjusted =
    momentumBalanceResidual - state.cumDryRoundingMomentumClip;

  return {
    time: state.time,
    steps: state.steps,
    completed: state.completed,
    abortReason: state.abortReason,
    mass: q.mass,
    massBalanceResidual,
    massBalanceResidualAdjusted,
    momentum: q.momentum,
    momentumBalanceResidual,
    momentumBalanceResidualAdjusted,
    cumDryRoundingMassClip: state.cumDryRoundingMassClip,
    cumDryRoundingMomentumClip: state.cumDryRoundingMomentumClip,
    energy: q.energy,
    energyChange: q.energy - state.initialEnergy,
    maxStepEnergyIncrease: state.maxStepEnergyIncrease,
    minDepth: Math.min(state.minDepthObserved, q.minDepth),
    minStageDepth: Math.min(state.minStageDepthObserved, q.minDepth),
    maxVelocity: q.maxVelocity,
    maxCflObserved: state.maxInterfaceCflObserved,
    maxCellCflObserved: state.maxCellCflObserved,
    maxInterfaceCflObserved: state.maxInterfaceCflObserved,
    rejectedAttempts: state.rejectedAttempts,
    hasNonFinite: state.hasNonFinite,
    stageNonFinite: state.stageNonFinite,
  };
}

/**
 * Exact analytical Ritter (1892) dam-break solution on a flat dry bed (z_b = 0):
 *   Initial condition: h(x,0) = h0 for x < xDam, 0 for x > xDam; u(x,0) = 0.
 *   For t > 0:
 *     c0 = sqrt(g * h0)
 *     xTail = xDam - c0 * t
 *     xTip  = xDam + 2 * c0 * t
 *     x <= xTail: h = h0, u = 0
 *     xTail < x < xTip: h = (2*c0 - (x - xDam)/t)^2 / (9*g), u = (2/3)*((x - xDam)/t + c0)
 *     x >= xTip: h = 0, u = 0
 */
export function ritterAnalyticalAt(
  x: number,
  t: number,
  xDam: number,
  h0: number,
  g = 9.81,
): { h: number; u: number; q: number } {
  if (t <= 0) {
    return x < xDam ? { h: h0, u: 0, q: 0 } : { h: 0, u: 0, q: 0 };
  }
  const c0 = Math.sqrt(g * h0);
  const xi = (x - xDam) / t;
  if (xi <= -c0) {
    return { h: h0, u: 0, q: 0 };
  }
  if (xi >= 2 * c0) {
    return { h: 0, u: 0, q: 0 };
  }
  const term = 2 * c0 - xi;
  const h = (term * term) / (9 * g);
  const u = (2 / 3) * (xi + c0);
  return { h, u, q: h * u };
}

/**
 * Exact analytical position of the Ritter front at relative depth threshold alpha = h / h0:
 *   h / h0 = (2 - xi/c0)^2 / 9 = alpha  =>  xi = (2 - 3*sqrt(alpha)) * c0
 *   x_front(alpha, t) = xDam + (2 - 3*sqrt(alpha)) * c0 * t
 */
export function ritterAnalyticalFrontX(
  t: number,
  xDam: number,
  h0: number,
  alpha: number,
  g = 9.81,
): number {
  const c0 = Math.sqrt(g * h0);
  return xDam + (2 - 3 * Math.sqrt(Math.max(0, alpha))) * c0 * t;
}

/**
 * Numerical front position at identical depth threshold h >= alpha * h0
 * (rightmost cell center exceeding threshold, with linear sub-cell interpolation to exact threshold).
 */
export function measureNumericalFrontX(
  state: Swe1DState,
  hThreshold: number,
): number {
  const { n, x, h } = state;
  for (let i = n - 1; i >= 0; i--) {
    if (h[i] >= hThreshold) {
      if (i + 1 < n && h[i + 1] < hThreshold && h[i] > h[i + 1]) {
        const frac = (h[i] - hThreshold) / (h[i] - h[i + 1]);
        return x[i] + frac * (x[i + 1] - x[i]);
      }
      return x[i];
    }
  }
  return state.xMin;
}
