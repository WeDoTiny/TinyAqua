import {
  advanceSwe1DTo,
  createSwe1DState,
  measureNumericalFrontX,
  ritterAnalyticalAt,
  ritterAnalyticalFrontX,
  safeVelocity,
  type Swe1DConfig,
  type Swe1DOrder,
} from './hydroWitnessSwe1d';

export type RitterLabParams = {
  nCells: number;
  order: Swe1DOrder;
  targetTime: number;
  h0?: number;
  gravity?: number;
  cfl?: number;
  maxPlotPoints?: number;
};

export type RitterProfilePoint = {
  x: number;
  hNum: number;
  hAna: number;
  uNum: number;
  uAna: number;
};

export type RitterComparisonResult = {
  order: Swe1DOrder;
  nCells: number;
  targetTime: number;
  reachedTime: number;
  h0: number;
  gravity: number;
  xMin: number;
  xMax: number;
  completed: boolean;
  steps: number;
  wallMs: number;
  l1H: number;
  l2H: number;
  l1Q: number;
  front1PctNum: number;
  front1PctAna: number;
  front1PctErr: number;
  dryTipAna: number;
  maxInterfaceCfl: number;
  massBalanceResidual: number;
  minDepth: number;
  points: RitterProfilePoint[];
};

/**
 * Runs the isolated HydroWitness 1D Conservative SWE solver on the Ritter (1892)
 * dry-bed dam-break benchmark and pairs numerical profiles against the exact
 * analytical Ritter solution for interactive inspection in the UI.
 */
export function runRitterComparison(params: RitterLabParams): RitterComparisonResult {
  const nCells = Math.max(40, Math.min(800, Math.round(params.nCells)));
  const order: Swe1DOrder = params.order === 1 ? 1 : 2;
  const targetTime = Math.max(0.1, Math.min(2.0, params.targetTime));
  const h0 = params.h0 ?? 1.4;
  const gravity = params.gravity ?? 9.81;
  const cfl = params.cfl ?? 0.45;
  const xMin = -10;
  const xMax = 10;
  const xDam = 0;

  const cfg: Swe1DConfig = {
    nCells,
    xMin,
    xMax,
    gravity,
    cfl,
    order,
    bcLeft: 'open',
    bcRight: 'open',
    dryTol: 1e-6,
  };

  const t0 = performance.now();
  const state = createSwe1DState(cfg, (x) => ({
    z: 0,
    h: x < xDam ? h0 : 0,
    u: 0,
  }));
  const diag = advanceSwe1DTo(state, cfg, targetTime);
  const wallMs = performance.now() - t0;

  const domainLen = xMax - xMin;
  let sumAbsH = 0;
  let sumSqH = 0;
  let sumAbsQ = 0;

  for (let i = 0; i < state.n; i++) {
    const ana = ritterAnalyticalAt(state.x[i], state.time, xDam, h0, gravity);
    const dh = state.h[i] - ana.h;
    const dq = state.q[i] - ana.q;
    sumAbsH += Math.abs(dh) * state.dx;
    sumSqH += dh * dh * state.dx;
    sumAbsQ += Math.abs(dq) * state.dx;
  }

  const l1H = sumAbsH / domainLen;
  const l2H = Math.sqrt(sumSqH / domainLen);
  const l1Q = sumAbsQ / domainLen;

  const front1PctAna = ritterAnalyticalFrontX(state.time, xDam, h0, 0.01, gravity);
  const front1PctNum = measureNumericalFrontX(state, 0.01 * h0);
  const dryTipAna = ritterAnalyticalFrontX(state.time, xDam, h0, 0, gravity);

  // Downsample for SVG rendering while preserving endpoints
  const maxPlot = Math.max(40, params.maxPlotPoints ?? 160);
  const stride = Math.max(1, Math.floor(state.n / maxPlot));
  const points: RitterProfilePoint[] = [];
  for (let i = 0; i < state.n; i += stride) {
    const ana = ritterAnalyticalAt(state.x[i], state.time, xDam, h0, gravity);
    points.push({
      x: state.x[i],
      hNum: state.h[i],
      hAna: ana.h,
      uNum: safeVelocity(state.h[i], state.q[i], 1e-6),
      uAna: ana.u,
    });
  }
  const lastIdx = state.n - 1;
  if (points.length === 0 || points[points.length - 1].x !== state.x[lastIdx]) {
    const ana = ritterAnalyticalAt(state.x[lastIdx], state.time, xDam, h0, gravity);
    points.push({
      x: state.x[lastIdx],
      hNum: state.h[lastIdx],
      hAna: ana.h,
      uNum: safeVelocity(state.h[lastIdx], state.q[lastIdx], 1e-6),
      uAna: ana.u,
    });
  }

  return {
    order,
    nCells,
    targetTime,
    reachedTime: state.time,
    h0,
    gravity,
    xMin,
    xMax,
    completed: diag.completed,
    steps: diag.steps,
    wallMs,
    l1H,
    l2H,
    l1Q,
    front1PctNum,
    front1PctAna,
    front1PctErr: Math.abs(front1PctNum - front1PctAna),
    dryTipAna,
    maxInterfaceCfl: diag.maxInterfaceCflObserved,
    massBalanceResidual: diag.massBalanceResidual,
    minDepth: diag.minDepth,
    points,
  };
}
