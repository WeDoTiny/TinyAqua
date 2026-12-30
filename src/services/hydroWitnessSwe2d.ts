/**
 * HydroWitness R0.3 — Isolated 2D Conservative Nonlinear Shallow Water Equations (SWE) Solver.
 *
 * Governing equations (2D Saint-Venant on horizontal (x, z) plane, SI units):
 *   ∂h/∂t + ∂(hu)/∂x + ∂(hv)/∂z = 0                                [m/s]
 *   ∂(hu)/∂t + ∂(hu² + ½gh²)/∂x + ∂(huv)/∂z = -g h ∂z_b/∂x        [m²/s²]
 *   ∂(hv)/∂t + ∂(huv)/∂x + ∂(hv² + ½gh²)/∂z = -g h ∂z_b/∂z        [m²/s²]
 *
 * State vector: U = (h, qx, qz)^T with qx = h u, qz = h v.
 *   h(x,z,t) >= 0 [m]      Water depth
 *   z_b(x,z)      [m]      Bed elevation
 *   η = h + z_b   [m]      Free-surface elevation
 *   u = qx / h    [m/s]    Depth-averaged x-velocity
 *   v = qz / h    [m/s]    Depth-averaged z-velocity
 *   g             [m/s²]   Gravitational acceleration (default 9.81)
 *   E = ½ h (u² + v²) + ½ g h² + g h z_b  [m³/s²]  Specific mechanical energy density
 *
 * Numerical scheme:
 * - Unsplit 2D Finite Volume Method on uniform nx × nz grid (dx, dz, dA = dx * dz).
 * - Common conservative HLL flux per X-face and Z-face with Toro (2001) dry-bed wave bounds
 *   and full transverse momentum transport (h u v).
 * - Audusse et al. (2004) well-balanced hydrostatic reconstruction over variable 2D bathymetry
 *   (including emergent dry islands), preserving Lake-at-Rest to machine precision.
 * - Order 1: Godunov + Forward Euler (baseline).
 * - Order 2: 2D MUSCL-Minmod (positivity-clamped, dry-safe fallback) + SSP-RK2 (Heun).
 * - Strict multidimensional CFL: dt * (amax_x/dx + amax_z/dz) <= cfl using actual HLL
 *   interface wave-speed bounds on every stage; atomic non-mutating rejection/retry,
 *   bounded retries, explicit completion/abort status, exact raw & clip-adjusted conservation.
 *
 * Strictly isolated research module: does NOT touch R0.2b, productive WaterEngine, or UI.
 */

export type Swe2DBoundaryType = 'wall' | 'open';
export type Swe2DOrder = 1 | 2;
export type Swe2DAbortReason =
  | 'max_steps_exceeded'
  | 'retry_limit_exceeded'
  | 'invalid_dt'
  | 'non_finite'
  | 'negativity_violation'
  | 'cfl_violation'
  | 'dry_momentum_violation';

export type Swe2DConfig = {
  nx: number;
  nz: number;
  xMin: number; // [m]
  xMax: number; // [m]
  zMin: number; // [m]
  zMax: number; // [m]
  gravity: number; // [m/s²]
  cfl: number; // dimensionless multidimensional CFL target, <= 0.45 recommended
  order: Swe2DOrder; // 1 = unsplit Godunov + Forward Euler, 2 = 2D MUSCL-Minmod + SSP-RK2
  bcXMin: Swe2DBoundaryType;
  bcXMax: Swe2DBoundaryType;
  bcZMin: Swe2DBoundaryType;
  bcZMax: Swe2DBoundaryType;
  /** Dry-bed velocity desingularization threshold [m] (default 1e-6) */
  dryTol?: number;
  /** Enable strict multidimensional interface-CFL & stage rejection/retry (default true) */
  allowCflRetry?: boolean;
  /** Maximum retries per step on rejected stage (default 12) */
  maxRetriesPerStep?: number;
  /** Floating-point negative depth rounding tolerance [m] (default 1e-14) */
  negativityTol?: number;
  /** Test-only multiplier for initial trial dt (default 1.0) */
  initialTrialDtMultiplier?: number;
  /** Research-only negative control: disable hydrostatic reconstruction (default false) */
  ablateWellBalanced?: boolean;
  /** Research-only negative control: zero transverse momentum flux huv (default false) */
  ablateTransverseMomentum?: boolean;
};

export type Swe2DState = {
  readonly nx: number;
  readonly nz: number;
  readonly nTotal: number;
  readonly dx: number;
  readonly dz: number;
  readonly dA: number;
  readonly xMin: number;
  readonly xMax: number;
  readonly zMin: number;
  readonly zMax: number;
  readonly gravity: number;
  time: number; // [s]
  steps: number;
  /** Maximum accepted multidimensional cell-center CFL: dt*(max(|u|+c)/dx + max(|v|+c)/dz) */
  maxCellCflObserved: number;
  /** Maximum accepted multidimensional interface HLL CFL: dt*(amax_x/dx + amax_z/dz) */
  maxInterfaceCflObserved: number;
  rejectedAttempts: number;
  minDepthObserved: number;
  minStageDepthObserved: number;
  hasNonFinite: boolean;
  stageNonFinite: boolean;
  completed: boolean;
  abortReason: Swe2DAbortReason | null;
  /** Cell center X coordinates (length nx) [m] */
  xc: Float64Array;
  /** Cell center Z coordinates (length nz) [m] */
  zc: Float64Array;
  /** Bed elevation z_b(i, j) at idx = j*nx + i [m] */
  z: Float64Array;
  /** Water depth h(i, j) [m] */
  h: Float64Array;
  /** X-discharge qx = h u [m²/s] */
  qx: Float64Array;
  /** Z-discharge qz = h v [m²/s] */
  qz: Float64Array;
  /** Cumulative boundary mass flux entering domain [m³] */
  cumBoundaryMassFlux: number;
  /** Cumulative boundary X-momentum flux entering domain [m⁴/s] */
  cumBoundaryMomentumXFlux: number;
  /** Cumulative boundary Z-momentum flux entering domain [m⁴/s] */
  cumBoundaryMomentumZFlux: number;
  /** Cumulative bed-topography X-momentum source [m⁴/s] */
  cumBedMomentumXSource: number;
  /** Cumulative bed-topography Z-momentum source [m⁴/s] */
  cumBedMomentumZSource: number;
  /** Cumulative booked rounding mass clip [m³] */
  cumDryRoundingMassClip: number;
  /** Cumulative booked rounding X-momentum clip [m⁴/s] */
  cumDryRoundingMomentumXClip: number;
  /** Cumulative booked rounding Z-momentum clip [m⁴/s] */
  cumDryRoundingMomentumZClip: number;
  /** Initial integrated mass ∫∫ h dx dz [m³] */
  initialMass: number;
  /** Initial integrated X-momentum ∫∫ qx dx dz [m⁴/s] */
  initialMomentumX: number;
  /** Initial integrated Z-momentum ∫∫ qz dx dz [m⁴/s] */
  initialMomentumZ: number;
  /** Initial integrated specific mechanical energy ∫∫ E dx dz [m⁵/s²] */
  initialEnergy: number;
  /** Maximum single-step energy increase [m⁵/s²] */
  maxStepEnergyIncrease: number;
};

export type Swe2DDiagnostics = {
  time: number;
  steps: number;
  completed: boolean;
  abortReason: Swe2DAbortReason | null;
  mass: number; // [m³]
  massBalanceResidual: number; // Raw M(t) - M(0) - cumBoundaryMassFlux [m³]
  massBalanceResidualAdjusted: number; // Raw minus booked rounding mass clip [m³]
  momentumX: number; // [m⁴/s]
  momentumXBalanceResidual: number; // Raw Px(t) - Px(0) - cumBndPx - cumBedPx [m⁴/s]
  momentumXBalanceResidualAdjusted: number; // Raw minus booked rounding Px clip [m⁴/s]
  momentumZ: number; // [m⁴/s]
  momentumZBalanceResidual: number; // Raw Pz(t) - Pz(0) - cumBndPz - cumBedPz [m⁴/s]
  momentumZBalanceResidualAdjusted: number; // Raw minus booked rounding Pz clip [m⁴/s]
  cumDryRoundingMassClip: number;
  cumDryRoundingMomentumXClip: number;
  cumDryRoundingMomentumZClip: number;
  energy: number; // [m⁵/s²]
  energyChange: number; // [m⁵/s²]
  maxStepEnergyIncrease: number;
  minDepth: number;
  minStageDepth: number;
  maxSpeed: number; // max sqrt(u² + v²) [m/s]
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
 * Kurganov–Petrova (2007) positivity-safe velocity desingularization.
 */
export function safeVelocity2D(h: number, q: number, dryTol: number): number {
  if (h <= 0) return 0;
  if (h > dryTol * 10) return q / h;
  const h2 = h * h;
  const h4 = h2 * h2;
  const eps4 = dryTol * dryTol * dryTol * dryTol;
  const denom = Math.sqrt(h4 + Math.max(h4, eps4));
  return (Math.SQRT2 * h * q) / denom;
}

export function computeIntegratedQuantities2D(
  state: Pick<Swe2DState, 'nTotal' | 'dA' | 'gravity' | 'h' | 'qx' | 'qz' | 'z'>,
  dryTol = 1e-6,
): {
  mass: number;
  momentumX: number;
  momentumZ: number;
  energy: number;
  minDepth: number;
  maxSpeed: number;
} {
  const { nTotal, dA, gravity: g, h, qx, qz, z } = state;
  let mass = 0;
  let momentumX = 0;
  let momentumZ = 0;
  let energy = 0;
  let minDepth = Infinity;
  let maxSpeed = 0;

  for (let idx = 0; idx < nTotal; idx++) {
    const hi = h[idx];
    const qxi = qx[idx];
    const qzi = qz[idx];
    const zi = z[idx];
    if (hi < minDepth) minDepth = hi;
    const ui = safeVelocity2D(hi, qxi, dryTol);
    const vi = safeVelocity2D(hi, qzi, dryTol);
    const spd = Math.hypot(ui, vi);
    if (spd > maxSpeed) maxSpeed = spd;
    mass += hi * dA;
    momentumX += qxi * dA;
    momentumZ += qzi * dA;
    const eCell = 0.5 * hi * (ui * ui + vi * vi) + 0.5 * g * hi * hi + g * hi * zi;
    energy += eCell * dA;
  }

  return { mass, momentumX, momentumZ, energy, minDepth, maxSpeed };
}

export function createSwe2DState(
  config: Swe2DConfig,
  initFn: (
    x: number,
    z: number,
    i: number,
    j: number,
  ) => { zb: number; h: number; u?: number; v?: number; qx?: number; qz?: number },
): Swe2DState {
  const { nx, nz, xMin, xMax, zMin, zMax, gravity } = config;
  const nTotal = nx * nz;
  const dx = (xMax - xMin) / nx;
  const dz = (zMax - zMin) / nz;
  const dA = dx * dz;
  const xc = new Float64Array(nx);
  const zc = new Float64Array(nz);
  const z = new Float64Array(nTotal);
  const h = new Float64Array(nTotal);
  const qx = new Float64Array(nTotal);
  const qz = new Float64Array(nTotal);

  for (let i = 0; i < nx; i++) xc[i] = xMin + (i + 0.5) * dx;
  for (let j = 0; j < nz; j++) zc[j] = zMin + (j + 0.5) * dz;

  for (let j = 0; j < nz; j++) {
    const zj = zc[j];
    const row = j * nx;
    for (let i = 0; i < nx; i++) {
      const idx = row + i;
      const init = initFn(xc[i], zj, i, j);
      z[idx] = init.zb;
      const hi = Math.max(0, init.h);
      h[idx] = hi;
      qx[idx] = init.qx !== undefined ? init.qx : hi * (init.u ?? 0);
      qz[idx] = init.qz !== undefined ? init.qz : hi * (init.v ?? 0);
    }
  }

  const dryTol = config.dryTol ?? 1e-6;
  const initQ = computeIntegratedQuantities2D(
    { nTotal, dA, gravity, h, qx, qz, z },
    dryTol,
  );

  return {
    nx,
    nz,
    nTotal,
    dx,
    dz,
    dA,
    xMin,
    xMax,
    zMin,
    zMax,
    gravity,
    time: 0,
    steps: 0,
    maxCellCflObserved: 0,
    maxInterfaceCflObserved: 0,
    rejectedAttempts: 0,
    minDepthObserved: initQ.minDepth,
    minStageDepthObserved: initQ.minDepth,
    hasNonFinite: false,
    stageNonFinite: false,
    completed: true,
    abortReason: null,
    xc,
    zc,
    z,
    h,
    qx,
    qz,
    cumBoundaryMassFlux: 0,
    cumBoundaryMomentumXFlux: 0,
    cumBoundaryMomentumZFlux: 0,
    cumBedMomentumXSource: 0,
    cumBedMomentumZSource: 0,
    cumDryRoundingMassClip: 0,
    cumDryRoundingMomentumXClip: 0,
    cumDryRoundingMomentumZClip: 0,
    initialMass: initQ.mass,
    initialMomentumX: initQ.momentumX,
    initialMomentumZ: initQ.momentumZ,
    initialEnergy: initQ.energy,
    maxStepEnergyIncrease: 0,
  };
}

/**
 * 2D directional HLL Riemann flux across a face with normal velocity vn and tangential velocity vt.
 * Uses Toro (2001) exact dry-bed wave speed bounds and Einfeldt/Davis wet-bed bounds.
 * Writes [fluxH, fluxQn, fluxQt, maxNormalWaveSpeed] into out4 (zero per-face allocation).
 */
function hllFlux2DNormal(
  hL: number,
  vnL: number,
  vtL: number,
  hR: number,
  vnR: number,
  vtR: number,
  g: number,
  transverseScale: number,
  out4: Float64Array,
): void {
  if (hL <= 0 && hR <= 0) {
    out4[0] = 0;
    out4[1] = 0;
    out4[2] = 0;
    out4[3] = 0;
    return;
  }

  const cL = Math.sqrt(g * hL);
  const cR = Math.sqrt(g * hR);

  let sL: number;
  let sR: number;
  if (hL <= 0) {
    sL = vnR - 2 * cR;
    sR = vnR + cR;
  } else if (hR <= 0) {
    sL = vnL - cL;
    sR = vnL + 2 * cL;
  } else {
    const uStar = 0.5 * (vnL + vnR) + cL - cR;
    const cStar = 0.5 * (cL + cR) + 0.25 * (vnL - vnR);
    sL = Math.min(vnL - cL, uStar - cStar);
    sR = Math.max(vnR + cR, uStar + cStar);
  }

  const maxSpeed = Math.max(Math.abs(sL), Math.abs(sR));
  const qnL = hL * vnL;
  const qnR = hR * vnR;
  const qtL = hL * vtL;
  const qtR = hR * vtR;

  const fhL = qnL;
  const fqnL = hL * vnL * vnL + 0.5 * g * hL * hL;
  const fqtL = transverseScale * hL * vnL * vtL;

  const fhR = qnR;
  const fqnR = hR * vnR * vnR + 0.5 * g * hR * hR;
  const fqtR = transverseScale * hR * vnR * vtR;

  if (sL >= 0) {
    out4[0] = fhL;
    out4[1] = fqnL;
    out4[2] = fqtL;
    out4[3] = maxSpeed;
    return;
  }
  if (sR <= 0) {
    out4[0] = fhR;
    out4[1] = fqnR;
    out4[2] = fqtR;
    out4[3] = maxSpeed;
    return;
  }

  const invDenom = 1 / (sR - sL);
  out4[0] = (sR * fhL - sL * fhR + sL * sR * (hR - hL)) * invDenom;
  out4[1] = (sR * fqnL - sL * fqnR + sL * sR * (qnR - qnL)) * invDenom;
  out4[2] =
    (sR * fqtL - sL * fqtR + transverseScale * sL * sR * (qtR - qtL)) * invDenom;
  out4[3] = maxSpeed;
}

type RhsWorkspace2D = {
  u: Float64Array;
  v: Float64Array;
  eta: Float64Array;
  // Reconstructed face states per cell (for Order 2; unused in Order 1)
  hW: Float64Array;
  hE: Float64Array;
  uW: Float64Array;
  uE: Float64Array;
  vW: Float64Array;
  vE: Float64Array;
  zW: Float64Array;
  zE: Float64Array;
  hS: Float64Array;
  hN: Float64Array;
  uS: Float64Array;
  uN: Float64Array;
  vS: Float64Array;
  vN: Float64Array;
  zS: Float64Array;
  zN: Float64Array;
  // Semi-discrete RHS
  dh: Float64Array;
  dqx: Float64Array;
  dqz: Float64Array;
  // Preserved Stage-1 RHS (zero duplicate L(U^n) on retry)
  dh1: Float64Array;
  dqx1: Float64Array;
  dqz1: Float64Array;
  // Candidate buffers
  hStage: Float64Array;
  qxStage: Float64Array;
  qzStage: Float64Array;
  hNext: Float64Array;
  qxNext: Float64Array;
  qzNext: Float64Array;
  // Reusable 4-element flux scratch
  flux4: Float64Array;
};

function createWorkspace2D(nTotal: number, order: Swe2DOrder): RhsWorkspace2D {
  const recLen = order === 2 ? nTotal : 0;
  return {
    u: new Float64Array(nTotal),
    v: new Float64Array(nTotal),
    eta: new Float64Array(nTotal),
    hW: new Float64Array(recLen),
    hE: new Float64Array(recLen),
    uW: new Float64Array(recLen),
    uE: new Float64Array(recLen),
    vW: new Float64Array(recLen),
    vE: new Float64Array(recLen),
    zW: new Float64Array(recLen),
    zE: new Float64Array(recLen),
    hS: new Float64Array(recLen),
    hN: new Float64Array(recLen),
    uS: new Float64Array(recLen),
    uN: new Float64Array(recLen),
    vS: new Float64Array(recLen),
    vN: new Float64Array(recLen),
    zS: new Float64Array(recLen),
    zN: new Float64Array(recLen),
    dh: new Float64Array(nTotal),
    dqx: new Float64Array(nTotal),
    dqz: new Float64Array(nTotal),
    dh1: new Float64Array(nTotal),
    dqx1: new Float64Array(nTotal),
    dqz1: new Float64Array(nTotal),
    hStage: new Float64Array(nTotal),
    qxStage: new Float64Array(nTotal),
    qzStage: new Float64Array(nTotal),
    hNext: new Float64Array(nTotal),
    qxNext: new Float64Array(nTotal),
    qzNext: new Float64Array(nTotal),
    flux4: new Float64Array(4),
  };
}

type SpatialRhs2DResult = {
  maxSpeedX: number;
  maxSpeedZ: number;
  boundaryMassFlux: number;
  boundaryMomentumXFlux: number;
  boundaryMomentumZFlux: number;
  bedMomentumXSource: number;
  bedMomentumZSource: number;
};

/**
 * Compute unsplit 2D semi-discrete RHS (dh/dt, dqx/dt, dqz/dt) + exact boundary fluxes & bed sources.
 */
function computeSpatialRhs2D(
  h: Float64Array,
  qx: Float64Array,
  qz: Float64Array,
  z: Float64Array,
  dx: number,
  dz: number,
  config: Swe2DConfig,
  ws: RhsWorkspace2D,
): SpatialRhs2DResult {
  const { nx, nz, gravity: g } = config;
  const nTotal = nx * nz;
  const dryTol = config.dryTol ?? 1e-6;
  const useSecondOrder = config.order === 2;
  const ablateWB = Boolean(config.ablateWellBalanced);
  const transScale = config.ablateTransverseMomentum ? 0 : 1;
  const invDx = 1 / dx;
  const invDz = 1 / dz;

  const { u, v, eta, dh, dqx, dqz, flux4 } = ws;

  for (let idx = 0; idx < nTotal; idx++) {
    const hi = h[idx];
    u[idx] = safeVelocity2D(hi, qx[idx], dryTol);
    v[idx] = safeVelocity2D(hi, qz[idx], dryTol);
    eta[idx] = hi + z[idx];
  }

  dh.fill(0);
  dqx.fill(0);
  dqz.fill(0);

  let maxSpeedX = 0;
  let maxSpeedZ = 0;
  let boundaryMassFlux = 0;
  let boundaryMomentumXFlux = 0;
  let boundaryMomentumZFlux = 0;
  let bedMomentumXSource = 0;
  let bedMomentumZSource = 0;

  // 1. Optional 2D MUSCL-Minmod reconstruction with dry-neighborhood fallback & positivity clamp
  if (useSecondOrder) {
    const { hW, hE, uW, uE, vW, vE, zW, zE, hS, hN, uS, uN, vS, vN, zS, zN } = ws;
    const nearDryCut = dryTol * 10;

    for (let j = 0; j < nz; j++) {
      const row = j * nx;
      for (let i = 0; i < nx; i++) {
        const idx = row + i;
        const hi = h[idx];
        const ui = u[idx];
        const vi = v[idx];
        const zi = z[idx];
        const etai = eta[idx];

        // X-direction slope
        let dEtaX = 0;
        let dHX = 0;
        let dUX = 0;
        let dVX = 0;
        if (i > 0 && i < nx - 1) {
          const iL = idx - 1;
          const iR = idx + 1;
          if (hi > nearDryCut && h[iL] > nearDryCut && h[iR] > nearDryCut) {
            dEtaX = 0.5 * minmod(etai - eta[iL], eta[iR] - etai);
            dHX = 0.5 * minmod(hi - h[iL], h[iR] - hi);
            dUX = 0.5 * minmod(ui - u[iL], u[iR] - ui);
            dVX = 0.5 * minmod(vi - v[iL], v[iR] - vi);
          }
        }

        // Z-direction slope
        let dEtaZ = 0;
        let dHZ = 0;
        let dUZ = 0;
        let dVZ = 0;
        if (j > 0 && j < nz - 1) {
          const iB = idx - nx;
          const iT = idx + nx;
          if (hi > nearDryCut && h[iB] > nearDryCut && h[iT] > nearDryCut) {
            dEtaZ = 0.5 * minmod(etai - eta[iB], eta[iT] - etai);
            dHZ = 0.5 * minmod(hi - h[iB], h[iT] - hi);
            dUZ = 0.5 * minmod(ui - u[iB], u[iT] - ui);
            dVZ = 0.5 * minmod(vi - v[iB], v[iT] - vi);
          }
        }

        // Positivity clamp on reconstructed depths
        if (Math.abs(dHX) > hi) dHX = Math.sign(dHX) * hi;
        if (Math.abs(dHZ) > hi) dHZ = Math.sign(dHZ) * hi;

        hW[idx] = hi - dHX;
        hE[idx] = hi + dHX;
        uW[idx] = ui - dUX;
        uE[idx] = ui + dUX;
        vW[idx] = vi - dVX;
        vE[idx] = vi + dVX;
        zW[idx] = etai - dEtaX - hW[idx];
        zE[idx] = etai + dEtaX - hE[idx];

        hS[idx] = hi - dHZ;
        hN[idx] = hi + dHZ;
        uS[idx] = ui - dUZ;
        uN[idx] = ui + dUZ;
        vS[idx] = vi - dVZ;
        vN[idx] = vi + dVZ;
        zS[idx] = etai - dEtaZ - hS[idx];
        zN[idx] = etai + dEtaZ - hN[idx];

        if (!ablateWB) {
          // 2nd-order interior well-balanced bed-slope terms
          const sCellX = -g * 0.5 * (hW[idx] + hE[idx]) * (zE[idx] - zW[idx]);
          dqx[idx] += sCellX * invDx;
          bedMomentumXSource += sCellX * dz;

          const sCellZ = -g * 0.5 * (hS[idx] + hN[idx]) * (zN[idx] - zS[idx]);
          dqz[idx] += sCellZ * invDz;
          bedMomentumZSource += sCellZ * dx;
        }
      }
    }
  }

  // 2. X-faces: k = 0..nx for each row j = 0..nz-1
  const { hW, hE, uW, uE, vW, vE, zW, zE, hS, hN, uS, uN, vS, vN, zS, zN } = ws;

  for (let j = 0; j < nz; j++) {
    const row = j * nx;
    for (let k = 0; k <= nx; k++) {
      let leftH: number;
      let leftU: number;
      let leftV: number;
      let leftZ: number;
      let rightH: number;
      let rightU: number;
      let rightV: number;
      let rightZ: number;

      if (k === 0) {
        const idxR = row;
        rightH = useSecondOrder ? hW[idxR] : h[idxR];
        rightU = useSecondOrder ? uW[idxR] : u[idxR];
        rightV = useSecondOrder ? vW[idxR] : v[idxR];
        rightZ = useSecondOrder ? zW[idxR] : z[idxR];
        leftH = rightH;
        leftZ = rightZ;
        leftV = rightV;
        leftU = config.bcXMin === 'wall' ? -rightU : rightU;
      } else if (k === nx) {
        const idxL = row + nx - 1;
        leftH = useSecondOrder ? hE[idxL] : h[idxL];
        leftU = useSecondOrder ? uE[idxL] : u[idxL];
        leftV = useSecondOrder ? vE[idxL] : v[idxL];
        leftZ = useSecondOrder ? zE[idxL] : z[idxL];
        rightH = leftH;
        rightZ = leftZ;
        rightV = leftV;
        rightU = config.bcXMax === 'wall' ? -leftU : leftU;
      } else {
        const idxL = row + k - 1;
        const idxR = row + k;
        leftH = useSecondOrder ? hE[idxL] : h[idxL];
        leftU = useSecondOrder ? uE[idxL] : u[idxL];
        leftV = useSecondOrder ? vE[idxL] : v[idxL];
        leftZ = useSecondOrder ? zE[idxL] : z[idxL];
        rightH = useSecondOrder ? hW[idxR] : h[idxR];
        rightU = useSecondOrder ? uW[idxR] : u[idxR];
        rightV = useSecondOrder ? vW[idxR] : v[idxR];
        rightZ = useSecondOrder ? zW[idxR] : z[idxR];
      }

      let hStarL: number;
      let hStarR: number;
      if (ablateWB) {
        hStarL = leftH;
        hStarR = rightH;
      } else {
        const zStar = Math.max(leftZ, rightZ);
        hStarL = Math.max(0, leftH + leftZ - zStar);
        hStarR = Math.max(0, rightH + rightZ - zStar);
      }

      hllFlux2DNormal(hStarL, leftU, leftV, hStarR, rightU, rightV, g, transScale, flux4);
      const fh = flux4[0];
      const fqx = flux4[1];
      const fqz = flux4[2];
      const spd = flux4[3];
      if (spd > maxSpeedX) maxSpeedX = spd;

      if (k > 0) {
        const idxL = row + k - 1;
        dh[idxL] -= fh * invDx;
        dqx[idxL] -= fqx * invDx;
        dqz[idxL] -= fqz * invDx;
        if (!ablateWB) {
          const sL = 0.5 * g * (hStarL * hStarL - leftH * leftH);
          dqx[idxL] += sL * invDx;
          bedMomentumXSource += sL * dz;
        }
      } else {
        boundaryMassFlux += fh * dz;
        boundaryMomentumXFlux += fqx * dz;
        boundaryMomentumZFlux += fqz * dz;
      }

      if (k < nx) {
        const idxR = row + k;
        dh[idxR] += fh * invDx;
        dqx[idxR] += fqx * invDx;
        dqz[idxR] += fqz * invDx;
        if (!ablateWB) {
          const sR = 0.5 * g * (hStarR * hStarR - rightH * rightH);
          dqx[idxR] -= sR * invDx;
          bedMomentumXSource -= sR * dz;
        }
      } else {
        boundaryMassFlux -= fh * dz;
        boundaryMomentumXFlux -= fqx * dz;
        boundaryMomentumZFlux -= fqz * dz;
      }
    }
  }

  // 3. Z-faces: m = 0..nz for each column i = 0..nx-1
  for (let m = 0; m <= nz; m++) {
    for (let i = 0; i < nx; i++) {
      let botH: number;
      let botU: number;
      let botV: number;
      let botZ: number;
      let topH: number;
      let topU: number;
      let topV: number;
      let topZ: number;

      if (m === 0) {
        const idxT = i;
        topH = useSecondOrder ? hS[idxT] : h[idxT];
        topU = useSecondOrder ? uS[idxT] : u[idxT];
        topV = useSecondOrder ? vS[idxT] : v[idxT];
        topZ = useSecondOrder ? zS[idxT] : z[idxT];
        botH = topH;
        botZ = topZ;
        botU = topU;
        botV = config.bcZMin === 'wall' ? -topV : topV;
      } else if (m === nz) {
        const idxB = (nz - 1) * nx + i;
        botH = useSecondOrder ? hN[idxB] : h[idxB];
        botU = useSecondOrder ? uN[idxB] : u[idxB];
        botV = useSecondOrder ? vN[idxB] : v[idxB];
        botZ = useSecondOrder ? zN[idxB] : z[idxB];
        topH = botH;
        topZ = botZ;
        topU = botU;
        topV = config.bcZMax === 'wall' ? -botV : botV;
      } else {
        const idxB = (m - 1) * nx + i;
        const idxT = m * nx + i;
        botH = useSecondOrder ? hN[idxB] : h[idxB];
        botU = useSecondOrder ? uN[idxB] : u[idxB];
        botV = useSecondOrder ? vN[idxB] : v[idxB];
        botZ = useSecondOrder ? zN[idxB] : z[idxB];
        topH = useSecondOrder ? hS[idxT] : h[idxT];
        topU = useSecondOrder ? uS[idxT] : u[idxT];
        topV = useSecondOrder ? vS[idxT] : v[idxT];
        topZ = useSecondOrder ? zS[idxT] : z[idxT];
      }

      let hStarB: number;
      let hStarT: number;
      if (ablateWB) {
        hStarB = botH;
        hStarT = topH;
      } else {
        const zStar = Math.max(botZ, topZ);
        hStarB = Math.max(0, botH + botZ - zStar);
        hStarT = Math.max(0, topH + topZ - zStar);
      }

      // Normal velocity is v, tangential velocity is u
      hllFlux2DNormal(hStarB, botV, botU, hStarT, topV, topU, g, transScale, flux4);
      const gh = flux4[0];
      const gqz = flux4[1]; // normal momentum flux (h v² + ½ g h²)
      const gqx = flux4[2]; // tangential momentum flux (h u v)
      const spd = flux4[3];
      if (spd > maxSpeedZ) maxSpeedZ = spd;

      if (m > 0) {
        const idxB = (m - 1) * nx + i;
        dh[idxB] -= gh * invDz;
        dqx[idxB] -= gqx * invDz;
        dqz[idxB] -= gqz * invDz;
        if (!ablateWB) {
          const sB = 0.5 * g * (hStarB * hStarB - botH * botH);
          dqz[idxB] += sB * invDz;
          bedMomentumZSource += sB * dx;
        }
      } else {
        boundaryMassFlux += gh * dx;
        boundaryMomentumXFlux += gqx * dx;
        boundaryMomentumZFlux += gqz * dx;
      }

      if (m < nz) {
        const idxT = m * nx + i;
        dh[idxT] += gh * invDz;
        dqx[idxT] += gqx * invDz;
        dqz[idxT] += gqz * invDz;
        if (!ablateWB) {
          const sT = 0.5 * g * (hStarT * hStarT - topH * topH);
          dqz[idxT] -= sT * invDz;
          bedMomentumZSource -= sT * dx;
        }
      } else {
        boundaryMassFlux -= gh * dx;
        boundaryMomentumXFlux -= gqx * dx;
        boundaryMomentumZFlux -= gqz * dx;
      }
    }
  }

  // 4. Negative-control naive centered bed-slope term (ONLY when ablateWellBalanced === true)
  if (ablateWB) {
    for (let j = 0; j < nz; j++) {
      const row = j * nx;
      for (let i = 0; i < nx; i++) {
        const idx = row + i;
        const hi = h[idx];
        const zL = i > 0 ? z[idx - 1] : z[idx];
        const zR = i < nx - 1 ? z[idx + 1] : z[idx];
        const sNaiveX = -g * hi * ((zR - zL) * 0.5);
        dqx[idx] += sNaiveX * invDx;
        bedMomentumXSource += sNaiveX * dz;

        const zB = j > 0 ? z[idx - nx] : z[idx];
        const zT = j < nz - 1 ? z[idx + nx] : z[idx];
        const sNaiveZ = -g * hi * ((zT - zB) * 0.5);
        dqz[idx] += sNaiveZ * invDz;
        bedMomentumZSource += sNaiveZ * dx;
      }
    }
  }

  return {
    maxSpeedX,
    maxSpeedZ,
    boundaryMassFlux,
    boundaryMomentumXFlux,
    boundaryMomentumZFlux,
    bedMomentumXSource,
    bedMomentumZSource,
  };
}

/**
 * Compute cell-center directional max wave speeds: max(|u|+c), max(|v|+c).
 */
export function computeMaxWaveSpeeds2D(
  state: Pick<Swe2DState, 'nTotal' | 'gravity' | 'h' | 'qx' | 'qz'>,
  dryTol = 1e-6,
): { maxCellX: number; maxCellZ: number } {
  const { nTotal, gravity: g, h, qx, qz } = state;
  let maxCellX = 0;
  let maxCellZ = 0;
  for (let idx = 0; idx < nTotal; idx++) {
    const hi = h[idx];
    if (hi <= 0) continue;
    const c = Math.sqrt(g * hi);
    const sx = Math.abs(safeVelocity2D(hi, qx[idx], dryTol)) + c;
    const sz = Math.abs(safeVelocity2D(hi, qz[idx], dryTol)) + c;
    if (sx > maxCellX) maxCellX = sx;
    if (sz > maxCellZ) maxCellZ = sz;
  }
  return { maxCellX, maxCellZ };
}

type CandidateValidation2D = {
  ok: boolean;
  reason: Swe2DAbortReason | null;
  minDepth: number;
  roundingMassClip: number;
  roundingMomentumXClip: number;
  roundingMomentumZClip: number;
};

function validateAndNormalizeCandidate2D(
  hArr: Float64Array,
  qxArr: Float64Array,
  qzArr: Float64Array,
  nTotal: number,
  dA: number,
  negativityTol: number,
  dryMomentumTol = 1e-13,
): CandidateValidation2D {
  let minDepth = Infinity;
  let roundingMassClip = 0;
  let roundingMomentumXClip = 0;
  let roundingMomentumZClip = 0;

  for (let idx = 0; idx < nTotal; idx++) {
    const hi = hArr[idx];
    const qxi = qxArr[idx];
    const qzi = qzArr[idx];
    if (!Number.isFinite(hi) || !Number.isFinite(qxi) || !Number.isFinite(qzi)) {
      return {
        ok: false,
        reason: 'non_finite',
        minDepth: NaN,
        roundingMassClip: 0,
        roundingMomentumXClip: 0,
        roundingMomentumZClip: 0,
      };
    }
    if (hi < -negativityTol) {
      return {
        ok: false,
        reason: 'negativity_violation',
        minDepth: hi,
        roundingMassClip: 0,
        roundingMomentumXClip: 0,
        roundingMomentumZClip: 0,
      };
    }
    if (hi <= 0) {
      if (Math.abs(qxi) > dryMomentumTol || Math.abs(qzi) > dryMomentumTol) {
        return {
          ok: false,
          reason: 'dry_momentum_violation',
          minDepth: hi,
          roundingMassClip: 0,
          roundingMomentumXClip: 0,
          roundingMomentumZClip: 0,
        };
      }
      if (hi < 0) {
        roundingMassClip += -hi * dA;
        hArr[idx] = 0;
      }
      if (qxi !== 0) {
        roundingMomentumXClip += -qxi * dA;
        qxArr[idx] = 0;
      }
      if (qzi !== 0) {
        roundingMomentumZClip += -qzi * dA;
        qzArr[idx] = 0;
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
    roundingMomentumXClip,
    roundingMomentumZClip,
  };
}

/**
 * Advance the 2D unsplit conservative SWE solver from state.time to targetTime.
 *
 * Enforces multidimensional CFL:
 *   dt * (maxSpeedX / dx + maxSpeedZ / dz) <= config.cfl
 * using actual HLL interface wave bounds on every stage, with atomic non-mutating
 * rejection/retry, bounded retries, exact raw & clip-adjusted conservation accounting,
 * and explicit completion/abort status.
 */
export function advanceSwe2DTo(
  state: Swe2DState,
  config: Swe2DConfig,
  targetTime: number,
  maxSteps = 200000,
): Swe2DDiagnostics {
  const { nTotal, dx, dz, dA } = state;
  const invDx = 1 / dx;
  const invDz = 1 / dz;
  const dryTol = config.dryTol ?? 1e-6;
  const allowCflRetry = config.allowCflRetry !== false;
  const maxRetries = config.maxRetriesPerStep ?? 12;
  const negativityTol = config.negativityTol ?? 1e-14;
  const trialDtMult = config.initialTrialDtMultiplier ?? 1.0;
  const ws = createWorkspace2D(nTotal, config.order);

  state.abortReason = null;
  state.completed = false;

  if (!Number.isFinite(config.cfl) || config.cfl <= 0 || !Number.isFinite(targetTime)) {
    state.abortReason = 'invalid_dt';
    return getSwe2DDiagnostics(state, dryTol);
  }

  const cflTol = config.cfl + 1e-9;
  let lastAcceptedDt = 0;

  while (state.time < targetTime - 1e-14 && state.steps < maxSteps) {
    const remaining = targetTime - state.time;
    const cell1 = computeMaxWaveSpeeds2D(state, dryTol);
    const rhs1 = computeSpatialRhs2D(state.h, state.qx, state.qz, state.z, dx, dz, config, ws);

    // Preserve Stage-1 RHS so retries never recompute L(U^n)
    ws.dh1.set(ws.dh);
    ws.dqx1.set(ws.dqx);
    ws.dqz1.set(ws.dqz);

    const cellRate1 = cell1.maxCellX * invDx + cell1.maxCellZ * invDz;
    const ifaceRate1 = rhs1.maxSpeedX * invDx + rhs1.maxSpeedZ * invDz;

    if (!Number.isFinite(cellRate1) || !Number.isFinite(ifaceRate1)) {
      state.hasNonFinite = true;
      state.stageNonFinite = true;
      state.abortReason = 'non_finite';
      break;
    }

    const baseRate = allowCflRetry ? Math.max(ifaceRate1, cellRate1) : cellRate1;
    const dtBound = baseRate > 1e-12 ? Math.min(remaining, config.cfl / baseRate) : remaining;
    let dt = dtBound;
    if (allowCflRetry && config.order === 2 && lastAcceptedDt > 0 && trialDtMult === 1.0) {
      dt = Math.min(dtBound, lastAcceptedDt * 1.005);
    }
    if (trialDtMult !== 1.0) {
      dt = Math.min(remaining, dt * trialDtMult);
    }

    if (!Number.isFinite(dt) || dt <= 0) {
      state.abortReason = 'invalid_dt';
      break;
    }

    const eBefore = computeIntegratedQuantities2D(state, dryTol).energy;

    if (!allowCflRetry) {
      // Forced-step mode (explicitly reserved for negative controls such as CFL > 1)
      let stepCellCfl = dt * cellRate1;
      let stepIfaceCfl = dt * ifaceRate1;

      if (config.order === 1) {
        for (let idx = 0; idx < nTotal; idx++) {
          const nextH = state.h[idx] + dt * ws.dh1[idx];
          const nextQx = state.qx[idx] + dt * ws.dqx1[idx];
          const nextQz = state.qz[idx] + dt * ws.dqz1[idx];
          if (!Number.isFinite(nextH) || !Number.isFinite(nextQx) || !Number.isFinite(nextQz)) {
            state.hasNonFinite = true;
            state.stageNonFinite = true;
          }
          state.h[idx] = nextH;
          state.qx[idx] = nextQx;
          state.qz[idx] = nextQz;
          if (nextH < state.minDepthObserved) state.minDepthObserved = nextH;
          if (nextH < state.minStageDepthObserved) state.minStageDepthObserved = nextH;
        }
        state.cumBoundaryMassFlux += dt * rhs1.boundaryMassFlux;
        state.cumBoundaryMomentumXFlux += dt * rhs1.boundaryMomentumXFlux;
        state.cumBoundaryMomentumZFlux += dt * rhs1.boundaryMomentumZFlux;
        state.cumBedMomentumXSource += dt * rhs1.bedMomentumXSource;
        state.cumBedMomentumZSource += dt * rhs1.bedMomentumZSource;
      } else {
        for (let idx = 0; idx < nTotal; idx++) {
          const h1 = state.h[idx] + dt * ws.dh1[idx];
          const qx1 = state.qx[idx] + dt * ws.dqx1[idx];
          const qz1 = state.qz[idx] + dt * ws.dqz1[idx];
          if (!Number.isFinite(h1) || !Number.isFinite(qx1) || !Number.isFinite(qz1)) {
            state.hasNonFinite = true;
            state.stageNonFinite = true;
          }
          if (h1 < state.minStageDepthObserved) state.minStageDepthObserved = h1;
          ws.hStage[idx] = h1;
          ws.qxStage[idx] = qx1;
          ws.qzStage[idx] = qz1;
        }
        if (state.stageNonFinite) {
          state.abortReason = 'non_finite';
          break;
        }
        const cell2 = computeMaxWaveSpeeds2D(
          { nTotal, gravity: state.gravity, h: ws.hStage, qx: ws.qxStage, qz: ws.qzStage },
          dryTol,
        );
        const rhs2 = computeSpatialRhs2D(
          ws.hStage,
          ws.qxStage,
          ws.qzStage,
          state.z,
          dx,
          dz,
          config,
          ws,
        );
        stepCellCfl = Math.max(stepCellCfl, dt * (cell2.maxCellX * invDx + cell2.maxCellZ * invDz));
        stepIfaceCfl = Math.max(
          stepIfaceCfl,
          dt * (rhs2.maxSpeedX * invDx + rhs2.maxSpeedZ * invDz),
        );

        for (let idx = 0; idx < nTotal; idx++) {
          const nextH = 0.5 * (state.h[idx] + ws.hStage[idx] + dt * ws.dh[idx]);
          const nextQx = 0.5 * (state.qx[idx] + ws.qxStage[idx] + dt * ws.dqx[idx]);
          const nextQz = 0.5 * (state.qz[idx] + ws.qzStage[idx] + dt * ws.dqz[idx]);
          if (!Number.isFinite(nextH) || !Number.isFinite(nextQx) || !Number.isFinite(nextQz)) {
            state.hasNonFinite = true;
            state.stageNonFinite = true;
          }
          state.h[idx] = nextH;
          state.qx[idx] = nextQx;
          state.qz[idx] = nextQz;
          if (nextH < state.minDepthObserved) state.minDepthObserved = nextH;
          if (nextH < state.minStageDepthObserved) state.minStageDepthObserved = nextH;
        }
        state.cumBoundaryMassFlux += 0.5 * dt * (rhs1.boundaryMassFlux + rhs2.boundaryMassFlux);
        state.cumBoundaryMomentumXFlux +=
          0.5 * dt * (rhs1.boundaryMomentumXFlux + rhs2.boundaryMomentumXFlux);
        state.cumBoundaryMomentumZFlux +=
          0.5 * dt * (rhs1.boundaryMomentumZFlux + rhs2.boundaryMomentumZFlux);
        state.cumBedMomentumXSource +=
          0.5 * dt * (rhs1.bedMomentumXSource + rhs2.bedMomentumXSource);
        state.cumBedMomentumZSource +=
          0.5 * dt * (rhs1.bedMomentumZSource + rhs2.bedMomentumZSource);
      }

      if (stepCellCfl > state.maxCellCflObserved) state.maxCellCflObserved = stepCellCfl;
      if (stepIfaceCfl > state.maxInterfaceCflObserved) state.maxInterfaceCflObserved = stepIfaceCfl;

      state.time += dt;
      state.steps++;

      const eAfter = computeIntegratedQuantities2D(state, dryTol).energy;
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

    // Strict multidimensional CFL & stage-validated step with atomic non-mutating rejection/retry
    let accepted = false;
    let lastFailReason: Swe2DAbortReason = 'retry_limit_exceeded';

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      if (!Number.isFinite(dt) || (dt <= 1e-15 && remaining > 1e-14)) {
        lastFailReason = 'invalid_dt';
        break;
      }

      const cellCfl1 = dt * cellRate1;
      const ifaceCfl1 = dt * ifaceRate1;
      if (ifaceCfl1 > cflTol || cellCfl1 > cflTol) {
        state.rejectedAttempts++;
        lastFailReason = 'cfl_violation';
        const limRate1 = Math.max(ifaceRate1, cellRate1);
        dt = Math.min(dt * 0.5, (0.95 * config.cfl) / limRate1);
        continue;
      }

      if (config.order === 1) {
        for (let idx = 0; idx < nTotal; idx++) {
          ws.hNext[idx] = state.h[idx] + dt * ws.dh1[idx];
          ws.qxNext[idx] = state.qx[idx] + dt * ws.dqx1[idx];
          ws.qzNext[idx] = state.qz[idx] + dt * ws.dqz1[idx];
        }
        const vFinal = validateAndNormalizeCandidate2D(
          ws.hNext,
          ws.qxNext,
          ws.qzNext,
          nTotal,
          dA,
          negativityTol,
        );
        if (!vFinal.ok) {
          state.rejectedAttempts++;
          lastFailReason = vFinal.reason ?? 'negativity_violation';
          dt *= 0.5;
          continue;
        }

        // Atomic commit (Order 1)
        state.h.set(ws.hNext);
        state.qx.set(ws.qxNext);
        state.qz.set(ws.qzNext);
        state.cumBoundaryMassFlux += dt * rhs1.boundaryMassFlux;
        state.cumBoundaryMomentumXFlux += dt * rhs1.boundaryMomentumXFlux;
        state.cumBoundaryMomentumZFlux += dt * rhs1.boundaryMomentumZFlux;
        state.cumBedMomentumXSource += dt * rhs1.bedMomentumXSource;
        state.cumBedMomentumZSource += dt * rhs1.bedMomentumZSource;
        state.cumDryRoundingMassClip += vFinal.roundingMassClip;
        state.cumDryRoundingMomentumXClip += vFinal.roundingMomentumXClip;
        state.cumDryRoundingMomentumZClip += vFinal.roundingMomentumZClip;
        if (cellCfl1 > state.maxCellCflObserved) state.maxCellCflObserved = cellCfl1;
        if (ifaceCfl1 > state.maxInterfaceCflObserved) state.maxInterfaceCflObserved = ifaceCfl1;
        if (vFinal.minDepth < state.minDepthObserved) state.minDepthObserved = vFinal.minDepth;
        if (vFinal.minDepth < state.minStageDepthObserved) {
          state.minStageDepthObserved = vFinal.minDepth;
        }
        accepted = true;
        break;
      } else {
        // SSP-RK2 Stage 1 candidate (no state mutation)
        for (let idx = 0; idx < nTotal; idx++) {
          ws.hStage[idx] = state.h[idx] + dt * ws.dh1[idx];
          ws.qxStage[idx] = state.qx[idx] + dt * ws.dqx1[idx];
          ws.qzStage[idx] = state.qz[idx] + dt * ws.dqz1[idx];
        }
        const vStage1 = validateAndNormalizeCandidate2D(
          ws.hStage,
          ws.qxStage,
          ws.qzStage,
          nTotal,
          dA,
          negativityTol,
        );
        if (!vStage1.ok) {
          state.rejectedAttempts++;
          lastFailReason = vStage1.reason ?? 'negativity_violation';
          dt *= 0.5;
          continue;
        }

        // Stage 2 RHS & multidimensional interface CFL check
        const cell2 = computeMaxWaveSpeeds2D(
          { nTotal, gravity: state.gravity, h: ws.hStage, qx: ws.qxStage, qz: ws.qzStage },
          dryTol,
        );
        const rhs2 = computeSpatialRhs2D(
          ws.hStage,
          ws.qxStage,
          ws.qzStage,
          state.z,
          dx,
          dz,
          config,
          ws,
        );
        const cellRate2 = cell2.maxCellX * invDx + cell2.maxCellZ * invDz;
        const ifaceRate2 = rhs2.maxSpeedX * invDx + rhs2.maxSpeedZ * invDz;
        if (!Number.isFinite(cellRate2) || !Number.isFinite(ifaceRate2)) {
          state.rejectedAttempts++;
          lastFailReason = 'non_finite';
          dt *= 0.5;
          continue;
        }

        const cellCfl2 = dt * cellRate2;
        const ifaceCfl2 = dt * ifaceRate2;
        if (ifaceCfl2 > cflTol || cellCfl2 > cflTol) {
          state.rejectedAttempts++;
          lastFailReason = 'cfl_violation';
          const limRate2 = Math.max(ifaceRate2, cellRate2);
          dt = Math.min(dt * 0.9, (0.98 * config.cfl) / limRate2);
          continue;
        }

        // SSP-RK2 Final state candidate (no state mutation)
        for (let idx = 0; idx < nTotal; idx++) {
          ws.hNext[idx] = 0.5 * (state.h[idx] + ws.hStage[idx] + dt * ws.dh[idx]);
          ws.qxNext[idx] = 0.5 * (state.qx[idx] + ws.qxStage[idx] + dt * ws.dqx[idx]);
          ws.qzNext[idx] = 0.5 * (state.qz[idx] + ws.qzStage[idx] + dt * ws.dqz[idx]);
        }
        const vFinal = validateAndNormalizeCandidate2D(
          ws.hNext,
          ws.qxNext,
          ws.qzNext,
          nTotal,
          dA,
          negativityTol,
        );
        if (!vFinal.ok) {
          state.rejectedAttempts++;
          lastFailReason = vFinal.reason ?? 'negativity_violation';
          dt *= 0.5;
          continue;
        }

        // Atomic commit (Order 2, exact 0.5*vStage1 + vFinal clip accounting)
        state.h.set(ws.hNext);
        state.qx.set(ws.qxNext);
        state.qz.set(ws.qzNext);
        state.cumBoundaryMassFlux += 0.5 * dt * (rhs1.boundaryMassFlux + rhs2.boundaryMassFlux);
        state.cumBoundaryMomentumXFlux +=
          0.5 * dt * (rhs1.boundaryMomentumXFlux + rhs2.boundaryMomentumXFlux);
        state.cumBoundaryMomentumZFlux +=
          0.5 * dt * (rhs1.boundaryMomentumZFlux + rhs2.boundaryMomentumZFlux);
        state.cumBedMomentumXSource +=
          0.5 * dt * (rhs1.bedMomentumXSource + rhs2.bedMomentumXSource);
        state.cumBedMomentumZSource +=
          0.5 * dt * (rhs1.bedMomentumZSource + rhs2.bedMomentumZSource);
        state.cumDryRoundingMassClip += 0.5 * vStage1.roundingMassClip + vFinal.roundingMassClip;
        state.cumDryRoundingMomentumXClip +=
          0.5 * vStage1.roundingMomentumXClip + vFinal.roundingMomentumXClip;
        state.cumDryRoundingMomentumZClip +=
          0.5 * vStage1.roundingMomentumZClip + vFinal.roundingMomentumZClip;

        const stepCellCfl = Math.max(cellCfl1, cellCfl2);
        const stepIfaceCfl = Math.max(ifaceCfl1, ifaceCfl2);
        if (stepCellCfl > state.maxCellCflObserved) state.maxCellCflObserved = stepCellCfl;
        if (stepIfaceCfl > state.maxInterfaceCflObserved) {
          state.maxInterfaceCflObserved = stepIfaceCfl;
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

    const eAfter = computeIntegratedQuantities2D(state, dryTol).energy;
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

  return getSwe2DDiagnostics(state, dryTol);
}

export function getSwe2DDiagnostics(state: Swe2DState, dryTol = 1e-6): Swe2DDiagnostics {
  const q = computeIntegratedQuantities2D(state, dryTol);
  const massBalanceResidual = q.mass - state.initialMass - state.cumBoundaryMassFlux;
  const momentumXBalanceResidual =
    q.momentumX -
    state.initialMomentumX -
    state.cumBoundaryMomentumXFlux -
    state.cumBedMomentumXSource;
  const momentumZBalanceResidual =
    q.momentumZ -
    state.initialMomentumZ -
    state.cumBoundaryMomentumZFlux -
    state.cumBedMomentumZSource;

  return {
    time: state.time,
    steps: state.steps,
    completed: state.completed,
    abortReason: state.abortReason,
    mass: q.mass,
    massBalanceResidual,
    massBalanceResidualAdjusted: massBalanceResidual - state.cumDryRoundingMassClip,
    momentumX: q.momentumX,
    momentumXBalanceResidual,
    momentumXBalanceResidualAdjusted:
      momentumXBalanceResidual - state.cumDryRoundingMomentumXClip,
    momentumZ: q.momentumZ,
    momentumZBalanceResidual,
    momentumZBalanceResidualAdjusted:
      momentumZBalanceResidual - state.cumDryRoundingMomentumZClip,
    cumDryRoundingMassClip: state.cumDryRoundingMassClip,
    cumDryRoundingMomentumXClip: state.cumDryRoundingMomentumXClip,
    cumDryRoundingMomentumZClip: state.cumDryRoundingMomentumZClip,
    energy: q.energy,
    energyChange: q.energy - state.initialEnergy,
    maxStepEnergyIncrease: state.maxStepEnergyIncrease,
    minDepth: Math.min(state.minDepthObserved, q.minDepth),
    minStageDepth: Math.min(state.minStageDepthObserved, q.minDepth),
    maxSpeed: q.maxSpeed,
    maxCellCflObserved: state.maxCellCflObserved,
    maxInterfaceCflObserved: state.maxInterfaceCflObserved,
    rejectedAttempts: state.rejectedAttempts,
    hasNonFinite: state.hasNonFinite,
    stageNonFinite: state.stageNonFinite,
  };
}

/**
 * Measure 1D-reduced front position along X (averaged over Z-rows) or Z (averaged over X-cols)
 * using identical sub-cell linear threshold interpolation as R0.2b.
 */
export function measureNumericalFront2D(
  state: Swe2DState,
  axis: 'x' | 'z',
  hThreshold: number,
): number {
  const { nx, nz, xc, zc, h } = state;
  if (axis === 'x') {
    const jMid = Math.floor(nz / 2);
    const row = jMid * nx;
    for (let i = nx - 1; i >= 0; i--) {
      if (h[row + i] >= hThreshold) {
        if (i + 1 < nx && h[row + i + 1] < hThreshold && h[row + i] > h[row + i + 1]) {
          const frac = (h[row + i] - hThreshold) / (h[row + i] - h[row + i + 1]);
          return xc[i] + frac * (xc[i + 1] - xc[i]);
        }
        return xc[i];
      }
    }
    return state.xMin;
  } else {
    const iMid = Math.floor(nx / 2);
    for (let j = nz - 1; j >= 0; j--) {
      const hj = h[j * nx + iMid];
      if (hj >= hThreshold) {
        if (j + 1 < nz) {
          const hNext = h[(j + 1) * nx + iMid];
          if (hNext < hThreshold && hj > hNext) {
            const frac = (hj - hThreshold) / (hj - hNext);
            return zc[j] + frac * (zc[j + 1] - zc[j]);
          }
        }
        return zc[j];
      }
    }
    return state.zMin;
  }
}
