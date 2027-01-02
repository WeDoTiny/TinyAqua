import type { CrossSectionPoint } from './crossSectionSampler';

export type FlowRegimeLabel = 'Ruhe' | 'Subkritisch' | 'Transkritisch' | 'Superkritisch';

export type CfdFieldInput = {
  n: number;
  dx: number;
  terrain: Float32Array;
  water: Float32Array;
  velX: Float32Array;
  velZ: Float32Array;
  vorticity: Float32Array;
  obstacle: Uint8Array;
  obstacleTop: Float32Array;
};

export type CfdPhysicsParams = {
  gravity: number;
  waterDensity: number;
  surfaceTension: number;
  temperatureC: number;
};

export type CfdMissionDiagnostics = {
  maxFroude: number;
  meanFroude: number;
  regime: FlowRegimeLabel;
  subcriticalPct: number;
  transcriticalPct: number;
  supercriticalPct: number;
  hydraulicJumpCells: number;
  maxReynolds: number;
  meanReynolds: number;
  maxWeber: number;
  kinematicViscosityM2s: number;
  enstrophy: number;
  kineticEnergyJ: number;
  potentialEnergyJ: number;
  totalEnergyJ: number;
  wetAreaM2: number;
  wetAreaPct: number;
};

export type RitterAnalyticalPoint = {
  coord: number;
  depth: number;
  velocity: number;
};

export type RitterSliceComparison = {
  points: RitterAnalyticalPoint[];
  l1DepthM: number;
  l2DepthM: number;
  linfDepthM: number;
  wavefrontX: number;
  c0: number;
};

/**
 * Physical Vogel-Fulcher-Tammann kinematic viscosity of liquid water nu(T) [m^2/s]
 * calibrated to IAPWS/NIST tables (0°C ≈ 1.79e-6, 20°C ≈ 1.004e-6, 100°C ≈ 2.94e-7).
 */
export function waterKinematicViscosity(tempC: number): number {
  const tClamped = Math.max(0, Math.min(100, tempC));
  const tK = tClamped + 273.15;
  // Dynamic viscosity mu [Pa*s] via Vogel equation: A * 10^(B / (T - C))
  const mu = 2.414e-5 * Math.pow(10, 247.8 / (tK - 140.0));
  // Liquid water density approximation [kg/m^3] capturing 4°C density anomaly
  const rho = 999.97 * (1 - 6.8e-6 * Math.pow(tClamped - 4, 2));
  return mu / Math.max(950, rho);
}

/**
 * Computes real-time aerospace/CFD dimensionless hydrodynamic invariants directly
 * from the active 2D Shallow-Water fields (zero synthetic or mock values).
 */
export function computeCfdMissionDiagnostics(
  fields: CfdFieldInput,
  params: CfdPhysicsParams,
): CfdMissionDiagnostics {
  const { n, dx, terrain, water, velX, velZ, vorticity, obstacle, obstacleTop } = fields;
  const g = Math.max(0.1, params.gravity);
  const rho = Math.max(100, params.waterDensity);
  const sigma = Math.max(1e-4, params.surfaceTension);
  const nu = waterKinematicViscosity(params.temperatureC);
  const area = dx * dx;
  const totalCells = n * n;

  let wetCount = 0;
  let bulkCount = 0;
  let subCount = 0;
  let transCount = 0;
  let superCount = 0;
  let sumFr = 0;
  let maxFr = 0;
  let sumRe = 0;
  let maxRe = 0;
  let maxWe = 0;
  let enstrophy = 0;
  let kineticEnergyJ = 0;
  let potentialEnergyJ = 0;

  for (let i = 0; i < totalCells; i++) {
    const h = water[i];
    if (h <= 0.006) continue;
    wetCount++;

    const vx = velX[i];
    const vz = velZ[i];
    const v2 = vx * vx + vz * vz;
    const speed = Math.sqrt(v2);

    if (h >= 0.03) {
      bulkCount++;
      const c = Math.sqrt(g * h);
      const fr = speed / Math.max(c, 1e-4);

      sumFr += fr;
      if (fr > maxFr) maxFr = fr;

      if (fr > 1.08) superCount++;
      else if (fr >= 0.92) transCount++;
      else subCount++;
    }

    const re = (speed * h) / nu;
    sumRe += re;
    if (re > maxRe) maxRe = re;

    const we = (rho * v2 * h) / sigma;
    if (we > maxWe) maxWe = we;

    const w = vorticity[i];
    enstrophy += 0.5 * w * w * area;

    const mass = rho * h * area;
    kineticEnergyJ += 0.5 * mass * v2;
    const bed = obstacle[i] && obstacleTop[i] > terrain[i] ? obstacleTop[i] : terrain[i];
    potentialEnergyJ += mass * g * (bed + 0.5 * h);
  }

  const invBulk = bulkCount > 0 ? 100 / bulkCount : 0;
  const subcriticalPct = subCount * invBulk;
  const transcriticalPct = transCount * invBulk;
  const supercriticalPct = superCount * invBulk;
  const meanFroude = bulkCount > 0 ? sumFr / bulkCount : 0;
  const meanReynolds = wetCount > 0 ? sumRe / wetCount : 0;

  let regime: FlowRegimeLabel = 'Ruhe';
  if (maxFr >= 1.08) regime = 'Superkritisch';
  else if (maxFr >= 0.92) regime = 'Transkritisch';
  else if (maxFr >= 0.04) regime = 'Subkritisch';

  return {
    maxFroude: maxFr,
    meanFroude,
    regime,
    subcriticalPct,
    transcriticalPct,
    supercriticalPct,
    hydraulicJumpCells: transCount,
    maxReynolds: maxRe,
    meanReynolds,
    maxWeber: maxWe,
    kinematicViscosityM2s: nu,
    enstrophy,
    kineticEnergyJ,
    potentialEnergyJ,
    totalEnergyJ: kineticEnergyJ + potentialEnergyJ,
    wetAreaM2: wetCount * area,
    wetAreaPct: totalCells > 0 ? (wetCount / totalCells) * 100 : 0,
  };
}

/**
 * Exact closed-form Ritter (1892) 1D frictionless dry-bed dam-break profile:
 * Reservoir of depth h0 for x < xDam, dry bed for x >= xDam, released at t = 0.
 */
export function evaluateRitter1892Point(
  x: number,
  h0: number,
  xDam: number,
  t: number,
  g: number,
): { depth: number; velocity: number } {
  const safeH0 = Math.max(0, h0);
  if (safeH0 <= 1e-9) return { depth: 0, velocity: 0 };
  if (t <= 1e-6) {
    return { depth: x < xDam ? safeH0 : 0, velocity: 0 };
  }
  const c0 = Math.sqrt(Math.max(0.1, g) * safeH0);
  const xi = (x - xDam) / t;
  if (xi <= -c0) {
    return { depth: safeH0, velocity: 0 };
  }
  if (xi >= 2 * c0) {
    return { depth: 0, velocity: 0 };
  }
  const term = 2 * c0 - xi;
  const depth = (term * term) / (9 * Math.max(0.1, g));
  const velocity = (2 / 3) * (c0 + xi);
  return { depth, velocity };
}

/**
 * Compares a live simulation cross-section against the exact Ritter (1892) analytical curve
 * and returns L1, L2, and L-infinity depth error norms for quantitative verification.
 */
export function compareSliceToRitter1892(
  slicePoints: CrossSectionPoint[],
  h0: number,
  xDam: number,
  t: number,
  g: number,
): RitterSliceComparison {
  const c0 = Math.sqrt(Math.max(0.1, g) * Math.max(0, h0));
  const points: RitterAnalyticalPoint[] = new Array(slicePoints.length);
  let sumAbs = 0;
  let sumSq = 0;
  let maxAbs = 0;

  for (let i = 0; i < slicePoints.length; i++) {
    const sp = slicePoints[i];
    const ana = evaluateRitter1892Point(sp.coord, h0, xDam, t, g);
    points[i] = {
      coord: sp.coord,
      depth: ana.depth,
      velocity: ana.velocity,
    };
    const err = Math.abs(sp.depth - ana.depth);
    sumAbs += err;
    sumSq += err * err;
    if (err > maxAbs) maxAbs = err;
  }

  const count = Math.max(1, slicePoints.length);
  return {
    points,
    l1DepthM: sumAbs / count,
    l2DepthM: Math.sqrt(sumSq / count),
    linfDepthM: maxAbs,
    wavefrontX: xDam + 2 * c0 * Math.max(0, t),
    c0,
  };
}
