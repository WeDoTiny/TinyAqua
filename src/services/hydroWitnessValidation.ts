/**
 * HydroWitness R0.2a — Executable Verification, Hardening Regression & Negative-Control Suite.
 *
 * Pre-declared tolerances (fixed BEFORE execution; never loosened):
 * 1. Lake-at-Rest (submerged bump + emergent dry island, 1st & 2nd order):
 *      max |η - H0| (wet) < 1e-12 m, max |u| < 1e-12 m/s, min(h) >= 0, minStage(h) >= 0,
 *      |ΔM| < 1e-12 m², completed, maxInterfaceCfl <= 0.45
 * 2. Ritter (1892) Dam-Break (h0=1.4 m, g=9.81 m/s², T=1.0 s) across N = 100, 200, 400, 800:
 *      2nd-order MUSCL-HLL-SSPRK2 at N=800:
 *        L1(h) < 0.008 m, L1(q) < 0.025 m²/s, |x_1%,num - x_1%,ana| < 0.25 m,
 *        strict monotonic L1(h) decrease across all 4 grids, empirical order p(h) >= 0.85,
 *        min(h) >= 0, minStage(h) >= 0, completed, maxInterfaceCfl <= 0.45, no NaN/Inf.
 *      Reports 1%, 5%, and 1e-6*h0 (vs analytical 1e-6*h0) SEPARATELY from theoretical h=0 tip.
 * 3. Wall Reflection over Non-Flat Sloped Bed:
 *      |ΔM_bal| < 1e-12 m², |ΔP_bal| < 1e-11 m³/s, E(T) - E(0) <= 1e-12 m⁴/s²,
 *      min(h) >= 0, minStage(h) >= 0, completed, maxInterfaceCfl <= 0.45.
 * 4. Open Transmissive Outflow:
 *      mass exits (M(T) < 0.90*M(0)), |ΔM_bal| < 1e-12 m², |ΔP_bal| < 1e-11 m³/s,
 *      min(h) >= 0, minStage(h) >= 0, completed, maxInterfaceCfl <= 0.45.
 * 5. Wet-Bed Shock / Bore Energy & Entropy Inequality (hL=1.4 m, hR=0.2 m, closed domain):
 *      max single-step ΔE <= 1e-12 m⁴/s², net ΔE < -0.05 m⁴/s²,
 *      |ΔM_bal| < 1e-12 m², |ΔP_bal| < 1e-11 m³/s, completed, maxInterfaceCfl <= 0.45.
 * 6. Stronger Negative Controls (MUST detect failure):
 *      NC-1: Non-well-balanced naive centered bed-slope on Lake-at-Rest => max|u| > 1e-2 m/s
 *      NC-2: Ablated advective momentum flux (q²/h = 0) on Ritter => L1(q) increases > 2.5×
 *      NC-3: Forced CFL = 1.35 (allowCflRetry: false) => detects instability
 * 7. R0.2a Hardening Regressions (5 checks, 14 checks total):
 *      REG-DRY-HLL-CFL, REG-STEEP-WETDRY-MOMENTUM, REG-REJECT-NO-MUTATION,
 *      REG-STEP-BUDGET-INCOMPLETE, REG-RETRY-RECOVER-SAFE.
 */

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

export type HydroWitnessCheckResult = {
  id: string;
  title: string;
  passed: boolean;
  toleranceSpec: string;
  measuredSummary: string;
  details: Record<string, number | string | boolean>;
};

export type RitterGridPoint = {
  order: Swe1DOrder;
  nCells: number;
  dx: number;
  time: number;
  completed: boolean;
  steps: number;
  rejectedAttempts: number;
  wallMs: number;
  l1H: number;
  l2H: number;
  l1U_wet: number;
  l2U_wet: number;
  l1Q: number;
  l2Q: number;
  front1PctNum: number;
  front1PctAna: number;
  front1PctErr: number;
  front5PctNum: number;
  front5PctAna: number;
  front5PctErr: number;
  front1e6Num: number;
  front1e6Ana: number;
  front1e6Err: number;
  /** Separate theoretical dry tip (h = 0 exact analytical position 2*c0*T) */
  dryTipAna: number;
  minDepth: number;
  minStageDepth: number;
  maxCellCfl: number;
  maxInterfaceCfl: number;
  massResidual: number;
  momentumResidual: number;
  hasNonFinite: boolean;
  stageNonFinite: boolean;
};

export type HydroWitnessR02Report = {
  checks: HydroWitnessCheckResult[];
  ritterConvergence: RitterGridPoint[];
  passedCount: number;
  totalCount: number;
};

function runRitterPoint(nCells: number, order: Swe1DOrder): RitterGridPoint {
  const h0 = 1.4;
  const g = 9.81;
  const xMin = -10;
  const xMax = 10;
  const xDam = 0;
  const T = 1.0;

  const cfg: Swe1DConfig = {
    nCells,
    xMin,
    xMax,
    gravity: g,
    cfl: 0.45,
    order,
    bcLeft: 'wall',
    bcRight: 'wall',
    dryTol: 1e-6,
  };

  const state = createSwe1DState(cfg, (x) => ({
    z: 0,
    h: x < xDam ? h0 : 0,
    u: 0,
  }));

  const t0 = performance.now();
  const diag = advanceSwe1DTo(state, cfg, T);
  const wallMs = performance.now() - t0;

  let sumAbsH = 0;
  let sumSqH = 0;
  let sumAbsQ = 0;
  let sumSqQ = 0;
  let sumAbsU = 0;
  let sumSqU = 0;
  let wetCount = 0;
  const wetThresh = 0.01 * h0;

  for (let i = 0; i < state.n; i++) {
    const ana = ritterAnalyticalAt(state.x[i], T, xDam, h0, g);
    const eH = state.h[i] - ana.h;
    const eQ = state.q[i] - ana.q;
    sumAbsH += Math.abs(eH);
    sumSqH += eH * eH;
    sumAbsQ += Math.abs(eQ);
    sumSqQ += eQ * eQ;

    if (ana.h >= wetThresh) {
      const uNum = safeVelocity(state.h[i], state.q[i], 1e-6);
      const eU = uNum - ana.u;
      sumAbsU += Math.abs(eU);
      sumSqU += eU * eU;
      wetCount++;
    }
  }

  const invN = 1 / state.n;
  const l1H = sumAbsH * invN;
  const l2H = Math.sqrt(sumSqH * invN);
  const l1Q = sumAbsQ * invN;
  const l2Q = Math.sqrt(sumSqQ * invN);
  const l1U_wet = wetCount > 0 ? sumAbsU / wetCount : 0;
  const l2U_wet = wetCount > 0 ? Math.sqrt(sumSqU / wetCount) : 0;

  const front1PctAna = ritterAnalyticalFrontX(T, xDam, h0, 0.01, g);
  const front1PctNum = measureNumericalFrontX(state, 0.01 * h0);
  const front5PctAna = ritterAnalyticalFrontX(T, xDam, h0, 0.05, g);
  const front5PctNum = measureNumericalFrontX(state, 0.05 * h0);
  const front1e6Ana = ritterAnalyticalFrontX(T, xDam, h0, 1e-6, g);
  const front1e6Num = measureNumericalFrontX(state, 1e-6 * h0);
  const dryTipAna = ritterAnalyticalFrontX(T, xDam, h0, 0, g);

  return {
    order,
    nCells,
    dx: state.dx,
    time: diag.time,
    completed: diag.completed,
    steps: diag.steps,
    rejectedAttempts: diag.rejectedAttempts,
    wallMs,
    l1H,
    l2H,
    l1U_wet,
    l2U_wet,
    l1Q,
    l2Q,
    front1PctNum,
    front1PctAna,
    front1PctErr: front1PctNum - front1PctAna,
    front5PctNum,
    front5PctAna,
    front5PctErr: front5PctNum - front5PctAna,
    front1e6Num,
    front1e6Ana,
    front1e6Err: front1e6Num - front1e6Ana,
    dryTipAna,
    minDepth: diag.minDepth,
    minStageDepth: diag.minStageDepth,
    maxCellCfl: diag.maxCellCflObserved,
    maxInterfaceCfl: diag.maxInterfaceCflObserved,
    massResidual: diag.massBalanceResidual,
    momentumResidual: diag.momentumBalanceResidual,
    hasNonFinite: diag.hasNonFinite,
    stageNonFinite: diag.stageNonFinite,
  };
}

export function runHydroWitnessR02Suite(): HydroWitnessR02Report {
  const checks: HydroWitnessCheckResult[] = [];
  const ritterConvergence: RitterGridPoint[] = [];

  // -------------------------------------------------------------------------
  // 1. LAKE AT REST OVER NON-FLAT SUBMERGED + EMERGENT DRY ISLAND (1st & 2nd order)
  // -------------------------------------------------------------------------
  const lakeBed = (x: number) => {
    // Smooth submerged mound at x=-3 + emergent dry island (peak 1.35 m > H0=1.0 m) at x=+2.5
    const submerged = 0.45 * Math.exp(-((x + 3.0) * (x + 3.0)) / 1.5);
    const island = 1.35 * Math.exp(-((x - 2.5) * (x - 2.5)) / 0.9);
    const step = x > -7.5 && x < -5.5 ? 0.28 : 0;
    return submerged + island + step;
  };
  const H0 = 1.0;

  for (const order of [1, 2] as const) {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const st = createSwe1DState(cfg, (x) => {
      const z = lakeBed(x);
      return { z, h: Math.max(0, H0 - z), u: 0 };
    });
    const diag = advanceSwe1DTo(st, cfg, 2.0);
    let maxEtaErr = 0;
    for (let i = 0; i < st.n; i++) {
      if (st.h[i] > 1e-12) {
        const err = Math.abs(st.h[i] + st.z[i] - H0);
        if (err > maxEtaErr) maxEtaErr = err;
      }
    }
    const passed =
      diag.completed &&
      Math.abs(diag.time - 2.0) < 1e-12 &&
      maxEtaErr < 1e-12 &&
      diag.maxVelocity < 1e-12 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: `HW-LAKE-O${order}`,
      title: `See in Ruhe über nichtflachem Grund + trockener Insel (Ordnung ${order})`,
      passed,
      toleranceSpec:
        'max|η−H₀| < 1e-12 m, max|u| < 1e-12 m/s, min(h)/minStage ≥ 0, |ΔM| < 1e-12, CFL_if ≤ 0.45, completed',
      measuredSummary: `max|η−H₀|=${maxEtaErr.toExponential(2)} m | max|u|=${diag.maxVelocity.toExponential(2)} m/s | |ΔM|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)} | steps=${diag.steps}`,
      details: {
        order,
        completed: diag.completed,
        maxEtaErr,
        maxVelocity: diag.maxVelocity,
        minDepth: diag.minDepth,
        minStageDepth: diag.minStageDepth,
        maxCellCfl: diag.maxCellCflObserved,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        rejectedAttempts: diag.rejectedAttempts,
        massResidual: diag.massBalanceResidual,
        steps: diag.steps,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 2. RITTER (1892) DAM-BREAK CONVERGENCE ACROSS 4 GRIDS (100, 200, 400, 800)
  // -------------------------------------------------------------------------
  const grids = [100, 200, 400, 800];
  const o1Points: RitterGridPoint[] = [];
  const o2Points: RitterGridPoint[] = [];
  for (const n of grids) {
    const p1 = runRitterPoint(n, 1);
    const p2 = runRitterPoint(n, 2);
    o1Points.push(p1);
    o2Points.push(p2);
    ritterConvergence.push(p1, p2);
  }

  const monoH =
    o2Points[1].l1H < o2Points[0].l1H &&
    o2Points[2].l1H < o2Points[1].l1H &&
    o2Points[3].l1H < o2Points[2].l1H;
  const pH_400_800 = Math.log2(o2Points[2].l1H / o2Points[3].l1H);
  const pQ_400_800 = Math.log2(o2Points[2].l1Q / o2Points[3].l1Q);
  const best = o2Points[3]; // N=800, 2nd order
  const allGridsValid = ritterConvergence.every(
    (p) =>
      p.completed &&
      Math.abs(p.time - 1.0) < 1e-12 &&
      p.minDepth >= 0 &&
      p.minStageDepth >= 0 &&
      !p.hasNonFinite &&
      !p.stageNonFinite &&
      p.maxInterfaceCfl <= 0.45 + 1e-9,
  );

  const ritterPassed =
    allGridsValid &&
    monoH &&
    pH_400_800 >= 0.85 &&
    best.l1H < 0.008 &&
    best.l1Q < 0.025 &&
    Math.abs(best.front1PctErr) < 0.25;

  checks.push({
    id: 'HW-RITTER-CONV',
    title: 'Ritter (1892) h/u/q-Konvergenz (N=100,200,400,800) & getrennte Frontschwellen',
    passed: ritterPassed,
    toleranceSpec:
      'N=800 (O2): L1(h) < 0.008 m, L1(q) < 0.025 m²/s, |Δx_1%| < 0.25 m, monoton, p(h) ≥ 0.85, CFL_if ≤ 0.45, minStage ≥ 0, completed',
    measuredSummary: `O2@800: L1(h)=${best.l1H.toFixed(5)}m (p=${pH_400_800.toFixed(2)}), L1(q)=${best.l1Q.toFixed(5)}m²/s (p=${pQ_400_800.toFixed(2)}), x_1%=${best.front1PctNum.toFixed(3)} vs ${best.front1PctAna.toFixed(3)}m, x_1e-6=${best.front1e6Num.toFixed(3)} vs ${best.front1e6Ana.toFixed(3)}m (h=0-Tip: ${best.dryTipAna.toFixed(3)}m), CFL_if=${best.maxInterfaceCfl.toFixed(3)}`,
    details: {
      l1H_800: best.l1H,
      l2H_800: best.l2H,
      l1U_wet_800: best.l1U_wet,
      l1Q_800: best.l1Q,
      orderH: pH_400_800,
      orderQ: pQ_400_800,
      front1PctNum: best.front1PctNum,
      front1PctAna: best.front1PctAna,
      front1PctErr: best.front1PctErr,
      front1e6Num: best.front1e6Num,
      front1e6Ana: best.front1e6Ana,
      front1e6Err: best.front1e6Err,
      dryTipAna: best.dryTipAna,
      maxCellCfl_800: best.maxCellCfl,
      maxInterfaceCfl_800: best.maxInterfaceCfl,
      rejectedAttempts_800: best.rejectedAttempts,
    },
  });

  // -------------------------------------------------------------------------
  // 3. WALL REFLECTION OVER SLOPED BED: EXACT MASS + MOMENTUM (PRESSURE + BED FORCE)
  // -------------------------------------------------------------------------
  {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: 0,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const st = createSwe1DState(cfg, (x) => {
      const z = 0.04 * x + 0.12 * Math.sin((Math.PI * x) / 10);
      const h = x < 4.5 ? Math.max(0.05, 1.3 - z) : Math.max(0.05, 0.65 - z);
      return { z, h, u: 0 };
    });
    const diag = advanceSwe1DTo(st, cfg, 2.5);
    const passed =
      diag.completed &&
      Math.abs(diag.time - 2.5) < 1e-12 &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      Math.abs(diag.momentumBalanceResidual) < 1e-11 &&
      diag.energyChange <= 1e-12 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'HW-WALL-BALANCE',
      title: 'Wandreflexion über geneigtem Bett: Masse, Impuls (Druck+Bodenkraft) & Energie',
      passed,
      toleranceSpec:
        '|ΔM_bal| < 1e-12, |ΔP_bal| < 1e-11, ΔE ≤ 1e-12, minStage ≥ 0, CFL_if ≤ 0.45, completed',
      measuredSummary: `|ΔM_bal|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | |ΔP_bal|=${Math.abs(diag.momentumBalanceResidual).toExponential(2)} | ΔE=${diag.energyChange.toFixed(4)} m⁴/s² | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)}`,
      details: {
        completed: diag.completed,
        massResidual: diag.massBalanceResidual,
        momentumResidual: diag.momentumBalanceResidual,
        energyChange: diag.energyChange,
        maxCellCfl: diag.maxCellCflObserved,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        cumWallForce: st.cumBoundaryMomentumFlux,
        cumBedForce: st.cumBedMomentumSource,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 4. OPEN TRANSMISSIVE OUTFLOW BOUNDARIES: EXACT FLUX CONSERVATION
  // -------------------------------------------------------------------------
  {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: -5,
      xMax: 5,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'open',
      bcRight: 'open',
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: 0.5 + 0.55 * Math.exp(-x * x * 1.2),
      u: 0.4,
    }));
    const diag = advanceSwe1DTo(st, cfg, 2.5);
    const massExited = diag.mass < 0.9 * st.initialMass;
    const passed =
      diag.completed &&
      Math.abs(diag.time - 2.5) < 1e-12 &&
      massExited &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      Math.abs(diag.momentumBalanceResidual) < 1e-11 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'HW-OPEN-OUTFLOW',
      title: 'Offene Randflüsse (Transmissiv): Massen- & Impulsflussbilanz',
      passed,
      toleranceSpec:
        'M(T) < 0.90 M(0), |ΔM_bal| < 1e-12, |ΔP_bal| < 1e-11, minStage ≥ 0, CFL_if ≤ 0.45, completed',
      measuredSummary: `M(T)/M(0)=${((diag.mass / st.initialMass) * 100).toFixed(1)}% | |ΔM_bal|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | |ΔP_bal|=${Math.abs(diag.momentumBalanceResidual).toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)}`,
      details: {
        completed: diag.completed,
        massRatio: diag.mass / st.initialMass,
        massResidual: diag.massBalanceResidual,
        momentumResidual: diag.momentumBalanceResidual,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        cumBoundaryMassFlux: st.cumBoundaryMassFlux,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 5. WET-BED HYDRAULIC BORE / SHOCK: ENERGY / ENTROPY DISSIPATION INEQUALITY
  // -------------------------------------------------------------------------
  {
    const cfg: Swe1DConfig = {
      nCells: 400,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0.2,
      u: 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 1.5);
    const passed =
      diag.completed &&
      Math.abs(diag.time - 1.5) < 1e-12 &&
      diag.maxStepEnergyIncrease <= 1e-12 &&
      diag.energyChange < -0.05 &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      Math.abs(diag.momentumBalanceResidual) < 1e-11 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'HW-SHOCK-ENTROPY',
      title: 'Nasser Dammbruch (Stoßwelle hL=1,4m / hR=0,2m): Energie-/Entropie-Ungleichung',
      passed,
      toleranceSpec:
        'max(ΔE_step) ≤ 1e-12, ΔE_ges < -0.05 m⁴/s², |ΔM_bal| < 1e-12, |ΔP_bal| < 1e-11, CFL_if ≤ 0.45, completed',
      measuredSummary: `ΔE_ges=${diag.energyChange.toFixed(4)} m⁴/s² | max(ΔE_step)=${diag.maxStepEnergyIncrease.toExponential(2)} | |ΔM_bal|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)}`,
      details: {
        completed: diag.completed,
        energyChange: diag.energyChange,
        maxStepEnergyIncrease: diag.maxStepEnergyIncrease,
        massResidual: diag.massBalanceResidual,
        momentumResidual: diag.momentumBalanceResidual,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 6. STRONGER NEGATIVE CONTROLS (MUST DETECT VIOLATIONS)
  // -------------------------------------------------------------------------

  // NC-1: Non-well-balanced naive centered bed-slope on Lake-at-Rest
  {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 1,
      bcLeft: 'wall',
      bcRight: 'wall',
      ablateWellBalanced: true,
    };
    const st = createSwe1DState(cfg, (x) => {
      const z = lakeBed(x);
      return { z, h: Math.max(0, H0 - z), u: 0 };
    });
    const diag = advanceSwe1DTo(st, cfg, 0.5);
    const detected = diag.maxVelocity > 1e-2;
    checks.push({
      id: 'NC-NON-WELL-BALANCED',
      title: 'Negativkontrolle 1: Naive zentrale Bettneigung verletzt See in Ruhe',
      passed: detected,
      toleranceSpec: 'MUSS Störgeschwindigkeit max|u| > 1e-2 m/s erzeugen',
      measuredSummary: `max|u|=${diag.maxVelocity.toFixed(4)} m/s (Referenz well-balanced: 0.00e+0 m/s) → Verletzung ${detected ? 'erkannt' : 'NICHT erkannt'}`,
      details: { maxVelocity: diag.maxVelocity, detected },
    });
  }

  // NC-2: Omitted advective momentum flux (q²/h = 0) on Ritter Dam-Break
  {
    const cfg: Swe1DConfig = {
      nCells: 400,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
      ablateAdvectiveMomentum: true,
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0,
      u: 0,
    }));
    advanceSwe1DTo(st, cfg, 1.0);
    let sumAbsQ = 0;
    for (let i = 0; i < st.n; i++) {
      const ana = ritterAnalyticalAt(st.x[i], 1.0, 0, 1.4, 9.81);
      sumAbsQ += Math.abs(st.q[i] - ana.q);
    }
    const l1QAblated = sumAbsQ / st.n;
    const l1QFull = o2Points[2].l1Q; // N=400, O2 full model
    const ratio = l1QAblated / Math.max(1e-12, l1QFull);
    const detected = ratio > 2.5;
    checks.push({
      id: 'NC-ABLATE-ADVECTION',
      title: 'Negativkontrolle 2: Weggelassener advektiver Impulsfluss (q²/h=0) bei Ritter',
      passed: detected,
      toleranceSpec: 'MUSS L1(q) um > 2,5× gegenüber Vollmodell verschlechtern',
      measuredSummary: `L1(q) ohne q²/h=${l1QAblated.toFixed(4)} vs. Vollmodell=${l1QFull.toFixed(4)} m²/s (${ratio.toFixed(1)}×) → Verletzung ${detected ? 'erkannt' : 'NICHT erkannt'}`,
      details: { l1QAblated, l1QFull, ratio, detected },
    });
  }

  // NC-3: Forced CFL = 1.35 violation (allowCflRetry: false) must trigger instability
  {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 1.35,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
      allowCflRetry: false,
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0.2,
      u: 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 1.0, 2000);
    const detected =
      diag.hasNonFinite ||
      diag.stageNonFinite ||
      diag.minDepth < -1e-6 ||
      diag.maxStepEnergyIncrease > 0.05;
    checks.push({
      id: 'NC-CFL-VIOLATION',
      title: 'Negativkontrolle 3: Erzwungene CFL-Verletzung (CFL=1,35, allowCflRetry=false)',
      passed: detected,
      toleranceSpec:
        'MUSS Instabilität erkennen (NaN/Inf oder min(h) < -1e-6 oder ΔE_step > 0.05)',
      measuredSummary: `hasNonFinite=${diag.hasNonFinite} | min(h)=${diag.minDepth.toExponential(2)} | max(ΔE_step)=${diag.maxStepEnergyIncrease.toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(2)} → Verletzung ${detected ? 'erkannt' : 'NICHT erkannt'}`,
      details: {
        hasNonFinite: diag.hasNonFinite,
        stageNonFinite: diag.stageNonFinite,
        minDepth: diag.minDepth,
        maxStepEnergyIncrease: diag.maxStepEnergyIncrease,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        detected,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 7. R0.2a HARDENING REGRESSION TESTS (5 TARGETED CHECKS)
  // -------------------------------------------------------------------------

  // REG-1: First dry Ritter HLL step respects true interface wave speed sR = 2*c0 (CFL_if <= 0.45)
  {
    const cfg: Swe1DConfig = {
      nCells: 800,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0,
      u: 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 1.0, 1); // exactly 1 step
    const c0 = Math.sqrt(9.81 * 1.4);
    const expectedDtMax = (0.45 * st.dx) / (2 * c0);
    const passed =
      diag.steps === 1 &&
      diag.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      diag.maxCellCflObserved <= 0.225 + 1e-6 &&
      diag.time <= expectedDtMax + 1e-12 &&
      diag.minStageDepth >= 0 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'REG-DRY-HLL-CFL',
      title: 'Regression 1: Erster trockener Ritter-HLL-Schritt (sR=2c₀) hält CFL_if ≤ 0,45',
      passed,
      toleranceSpec: 'steps=1, CFL_if ≤ 0.45 (statt 0.90), CFL_cell ≤ 0.225, dt ≤ 0.45·dx/(2c₀)',
      measuredSummary: `dt=${(diag.time * 1000).toFixed(4)}ms (Limit ${(expectedDtMax * 1000).toFixed(4)}ms) | CFL_if=${diag.maxInterfaceCflObserved.toFixed(4)} | CFL_cell=${diag.maxCellCflObserved.toFixed(4)} | rejected=${diag.rejectedAttempts}`,
      details: {
        dt: diag.time,
        expectedDtMax,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        maxCellCfl: diag.maxCellCflObserved,
        rejectedAttempts: diag.rejectedAttempts,
      },
    });
  }

  // REG-2: Steep wet/dry front with high initial momentum (hL=1.8m, uL=+3.5m/s into dry bed)
  {
    const cfg: Swe1DConfig = {
      nCells: 400,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.8 : 0,
      u: x < 0 ? 3.5 : 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 0.5);
    const passed =
      diag.completed &&
      Math.abs(diag.time - 0.5) < 1e-12 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite &&
      diag.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      Math.abs(diag.momentumBalanceResidual) < 1e-11 &&
      Math.abs(diag.cumDryRoundingMomentumClip) < 1e-12;

    checks.push({
      id: 'REG-STEEP-WETDRY-MOMENTUM',
      title: 'Regression 2: Steile Nass/Trocken-Front mit hohem Impuls (hL=1,8m, uL=+3,5m/s)',
      passed,
      toleranceSpec:
        'completed, minStage ≥ 0, CFL_if ≤ 0.45, |ΔM_bal| < 1e-12, |ΔP_bal| < 1e-11, |P_clip| < 1e-12',
      measuredSummary: `steps=${diag.steps} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(4)} | minStage=${diag.minStageDepth.toExponential(2)} | |ΔM_bal|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | |ΔP_bal|=${Math.abs(diag.momentumBalanceResidual).toExponential(2)} | |P_clip|=${Math.abs(diag.cumDryRoundingMomentumClip).toExponential(2)}`,
      details: {
        completed: diag.completed,
        steps: diag.steps,
        rejectedAttempts: diag.rejectedAttempts,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        minStageDepth: diag.minStageDepth,
        massResidual: diag.massBalanceResidual,
        momentumResidual: diag.momentumBalanceResidual,
        dryMomentumClip: diag.cumDryRoundingMomentumClip,
      },
    });
  }

  // REG-3: Inadmissible trial step rejection leaves state, balances, time & accepted CFL untouched
  {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
      allowCflRetry: true,
      maxRetriesPerStep: 0, // reject immediately without retry
      initialTrialDtMultiplier: 3.0, // forces interface CFL = 1.35 > 0.45 on first trial
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0,
      u: 0,
    }));
    const hBefore = new Float64Array(st.h);
    const qBefore = new Float64Array(st.q);

    const diag = advanceSwe1DTo(st, cfg, 0.5);
    let maxStateDiff = 0;
    for (let i = 0; i < st.n; i++) {
      maxStateDiff = Math.max(
        maxStateDiff,
        Math.abs(st.h[i] - hBefore[i]),
        Math.abs(st.q[i] - qBefore[i]),
      );
    }
    const passed =
      !diag.completed &&
      diag.abortReason === 'retry_limit_exceeded' &&
      diag.rejectedAttempts === 1 &&
      diag.steps === 0 &&
      diag.time === 0 &&
      diag.maxInterfaceCflObserved === 0 &&
      diag.maxCellCflObserved === 0 &&
      st.cumBoundaryMassFlux === 0 &&
      st.cumBoundaryMomentumFlux === 0 &&
      st.cumBedMomentumSource === 0 &&
      maxStateDiff === 0;

    checks.push({
      id: 'REG-REJECT-NO-MUTATION',
      title: 'Regression 3: Verworfener Versuch mutiert weder Zustand, Zeit, Bilanzen noch CFL',
      passed,
      toleranceSpec:
        'completed=false, abortReason=retry_limit_exceeded, rejected=1, steps=0, time=0, CFL_if=0, maxDiff(h,q)=0',
      measuredSummary: `completed=${diag.completed} | abort=${diag.abortReason} | rejected=${diag.rejectedAttempts} | steps=${diag.steps} | maxDiff=${maxStateDiff} | CFL_if=${diag.maxInterfaceCflObserved}`,
      details: {
        completed: diag.completed,
        abortReason: diag.abortReason ?? 'none',
        rejectedAttempts: diag.rejectedAttempts,
        steps: diag.steps,
        time: diag.time,
        maxStateDiff,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
      },
    });
  }

  // REG-4: Too-small step budget cleanly reports incomplete state without faking targetTime
  {
    const cfg: Swe1DConfig = {
      nCells: 400,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0,
      u: 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 1.0, 5);
    const passed =
      !diag.completed &&
      diag.abortReason === 'max_steps_exceeded' &&
      diag.steps === 5 &&
      diag.time > 0 &&
      diag.time < 0.99 &&
      diag.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      Math.abs(diag.momentumBalanceResidual) < 1e-11 &&
      diag.minStageDepth >= 0;

    checks.push({
      id: 'REG-STEP-BUDGET-INCOMPLETE',
      title: 'Regression 4: Zu kleines Schrittbudget meldet sauber unvollständigen Lauf',
      passed,
      toleranceSpec:
        'completed=false, abortReason=max_steps_exceeded, steps=5, 0 < time < 0.99, exakte Teilbilanz',
      measuredSummary: `completed=${diag.completed} | abort=${diag.abortReason} | steps=${diag.steps} | t=${diag.time.toFixed(5)}s / 1.0s | |ΔM_bal|=${Math.abs(diag.massBalanceResidual).toExponential(2)}`,
      details: {
        completed: diag.completed,
        abortReason: diag.abortReason ?? 'none',
        steps: diag.steps,
        time: diag.time,
        massResidual: diag.massBalanceResidual,
        momentumResidual: diag.momentumBalanceResidual,
      },
    });
  }

  // REG-5: Safe rejection & dt-reduction recovers cleanly when initial trial dt exceeds CFL
  {
    const cfg: Swe1DConfig = {
      nCells: 200,
      xMin: -10,
      xMax: 10,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
      allowCflRetry: true,
      maxRetriesPerStep: 12,
      initialTrialDtMultiplier: 3.0,
    };
    const st = createSwe1DState(cfg, (x) => ({
      z: 0,
      h: x < 0 ? 1.4 : 0,
      u: 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 0.25);
    const passed =
      diag.completed &&
      Math.abs(diag.time - 0.25) < 1e-12 &&
      diag.rejectedAttempts > 0 &&
      diag.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      Math.abs(diag.momentumBalanceResidual) < 1e-11;

    checks.push({
      id: 'REG-RETRY-RECOVER-SAFE',
      title: 'Regression 5: Verwerfung + dt-Reduktion erreicht Zielzeit sauber bei CFL_if ≤ 0,45',
      passed,
      toleranceSpec:
        'completed=true, rejected > 0, CFL_if ≤ 0.45, minStage ≥ 0, |ΔM_bal| < 1e-12, |ΔP_bal| < 1e-11',
      measuredSummary: `completed=${diag.completed} | steps=${diag.steps} | rejected=${diag.rejectedAttempts} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(4)} | |ΔM_bal|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | |ΔP_bal|=${Math.abs(diag.momentumBalanceResidual).toExponential(2)}`,
      details: {
        completed: diag.completed,
        steps: diag.steps,
        rejectedAttempts: diag.rejectedAttempts,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        minStageDepth: diag.minStageDepth,
        massResidual: diag.massBalanceResidual,
        momentumResidual: diag.momentumBalanceResidual,
      },
    });
  }

  // REG-6 (R0.2b): Deterministic non-zero Stage-1 + Final rounding clip accounting in SSP-RK2
  {
    const cfg: Swe1DConfig = {
      nCells: 4,
      xMin: 0,
      xMax: 4,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcLeft: 'wall',
      bcRight: 'wall',
    };
    const qSeed = 8e-14; // within dryMomentumTol (1e-13): clipped in Stage 1 (weight 0.5) & Final (weight 1.0)
    const st = createSwe1DState(cfg, (_x, i) => ({
      z: 0,
      h: 0,
      q: i === 0 ? qSeed : 0,
    }));
    const diag = advanceSwe1DTo(st, cfg, 0.01, 1);
    const expectedRaw = -qSeed * st.dx;
    const passed =
      diag.completed &&
      diag.steps === 1 &&
      Math.abs(diag.momentumBalanceResidual - expectedRaw) < 1e-26 &&
      Math.abs(diag.cumDryRoundingMomentumClip - expectedRaw) < 1e-26 &&
      Math.abs(diag.momentumBalanceResidualAdjusted) < 1e-26 &&
      Math.abs(diag.massBalanceResidual) < 1e-26 &&
      Math.abs(diag.massBalanceResidualAdjusted) < 1e-26 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'REG-STAGE1-CLIP-ACCOUNTING',
      title: 'Regression 6: Exakte SSP-RK2 Clip-Buchhaltung (0,5·Stufe1 + Endstufe) vs. Rohresiduum',
      passed,
      toleranceSpec:
        'P_raw = -8e-14 (nichtnull), P_clip = -8e-14 (0,5·Stufe1 + Endstufe), |P_adj| < 1e-26',
      measuredSummary: `P_raw=${diag.momentumBalanceResidual.toExponential(2)} | P_clip=${diag.cumDryRoundingMomentumClip.toExponential(2)} | P_adj=${diag.momentumBalanceResidualAdjusted.toExponential(2)} | steps=${diag.steps}`,
      details: {
        completed: diag.completed,
        steps: diag.steps,
        momentumRawResidual: diag.momentumBalanceResidual,
        momentumBookedClip: diag.cumDryRoundingMomentumClip,
        momentumAdjustedResidual: diag.momentumBalanceResidualAdjusted,
      },
    });
  }

  const passedCount = checks.filter((c) => c.passed).length;
  return {
    checks,
    ritterConvergence,
    passedCount,
    totalCount: checks.length,
  };
}
