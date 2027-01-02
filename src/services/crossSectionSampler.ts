export type CrossSectionAxis = 'x' | 'z';

export type CrossSectionFieldInput = {
  n: number;
  terrain: Float32Array;
  water: Float32Array;
  groundwater: Float32Array;
  velX: Float32Array;
  velZ: Float32Array;
  ice?: Float32Array;
  obstacle?: Uint8Array;
  obstacleTop?: Float32Array;
};

export type CrossSectionPoint = {
  /** World coordinate along the sliced axis in [-worldSize/2, +worldSize/2] */
  coord: number;
  /** Bed elevation b(x) including obstacle wall crest [m] */
  bed: number;
  /** Water depth h(x) [m] */
  depth: number;
  /** Free-surface elevation b(x) + h(x) [m] */
  surface: number;
  /** Sub-surface groundwater column thickness [m] */
  groundwater: number;
  /** Surface ice thickness [m] */
  ice: number;
  /** Horizontal flow speed |v| [m/s] */
  speed: number;
  /** Local Froude number |v|/sqrt(g*h) */
  froude: number;
};

export type CrossSectionSnapshot = {
  axis: CrossSectionAxis;
  sliceCoord: number;
  sliceIndex: number;
  worldSize: number;
  points: CrossSectionPoint[];
  maxDepth: number;
  maxSpeed: number;
  maxFroude: number;
  wetFraction: number;
  minElev: number;
  maxElev: number;
};

/**
 * Extracts a 1D hydraulic elevation & velocity cross-section along X (at fixed Z)
 * or along Z (at fixed X) from the 2D WaterEngine grid fields.
 */
export function sampleCrossSection(
  fields: CrossSectionFieldInput,
  axis: CrossSectionAxis,
  fixedCoordWorld: number,
  worldSize: number,
  gravity = 9.81,
): CrossSectionSnapshot {
  const n = Math.max(2, fields.n);
  const half = worldSize * 0.5;
  const normFixed = Math.max(0, Math.min(1, (fixedCoordWorld + half) / worldSize));
  const sliceIndex = Math.max(0, Math.min(n - 1, Math.round(normFixed * (n - 1))));
  const sliceCoord = -half + (sliceIndex / (n - 1)) * worldSize;

  const points: CrossSectionPoint[] = new Array(n);
  let maxDepth = 0;
  let maxSpeed = 0;
  let maxFroude = 0;
  let wetCount = 0;
  let minElev = Infinity;
  let maxElev = -Infinity;

  for (let k = 0; k < n; k++) {
    const idx = axis === 'x' ? sliceIndex * n + k : k * n + sliceIndex;
    const coord = -half + (k / (n - 1)) * worldSize;
    const rawBed = fields.terrain[idx] ?? 0;
    const obsTop = fields.obstacle?.[idx] ? (fields.obstacleTop?.[idx] ?? 0) : 0;
    const bed = obsTop > rawBed ? obsTop : rawBed;
    const depth = Math.max(0, fields.water[idx] ?? 0);
    const surface = bed + depth;
    const groundwater = Math.max(0, fields.groundwater[idx] ?? 0);
    const ice = Math.max(0, fields.ice?.[idx] ?? 0);
    const vx = fields.velX[idx] ?? 0;
    const vz = fields.velZ[idx] ?? 0;
    const speed = depth > 0.005 ? Math.hypot(vx, vz) : 0;
    const froude =
      depth > 0.01 && gravity > 0 ? speed / Math.sqrt(gravity * depth) : 0;

    if (depth > 0.01) wetCount++;
    if (depth > maxDepth) maxDepth = depth;
    if (speed > maxSpeed) maxSpeed = speed;
    if (froude > maxFroude) maxFroude = froude;
    if (bed < minElev) minElev = bed;
    if (surface + ice > maxElev) maxElev = surface + ice;

    points[k] = {
      coord,
      bed,
      depth,
      surface,
      groundwater,
      ice,
      speed,
      froude,
    };
  }

  return {
    axis,
    sliceCoord,
    sliceIndex,
    worldSize,
    points,
    maxDepth,
    maxSpeed,
    maxFroude,
    wetFraction: wetCount / n,
    minElev: Number.isFinite(minElev) ? minElev : 0,
    maxElev: Number.isFinite(maxElev) ? Math.max(maxElev, minElev + 0.5) : 1,
  };
}
