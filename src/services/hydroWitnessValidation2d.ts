/**
 * HydroWitness R0.3 — Executable 2D SWE Verification, Hardening & Negative-Control Suite.
 *
 * Pre-declared tolerances (fixed BEFORE execution; never loosened):
 * 1. 1D Ritter Reduction along X & Z (O1 baseline & O2 MUSCL-SSPRK2, N=200 along axis):
 *      O1: L1(h) < 0.015 m, L1(q) < 0.045 m²/s, |Δx_1%| < 0.85 m, |L1_X - L1_Z| < 1e-12
 *      O2: L1(h) < 0.006 m, L1(q) < 0.020 m²/s, |Δx_1%| < 0.55 m, L1_O2(h) < 0.6*L1_O1(h),
 *          |L1_X - L1_Z| < 1e-12, transverse momentum max|q_perp| < 1e-14
 * 2. Constant Oblique Flow + Transverse Momentum Advection:
 *      Uniform (h=1, u=1.2, v=0.9): max|Δh|, max|Δu|, max|Δv| < 1e-13, exact M/Px/Pz balance
 *      Oblique shear pulse: Z-momentum pulse advects along +X by > 0.35 m, exact M/Px/Pz balance
 * 3. 2D Lake-at-Rest (submerged mound + emergent dry island + 2D step, O1 & O2):
 *      max|η - H0| (wet) < 1e-12 m, max|u,v| < 1e-12 m/s, minStage >= 0, |ΔM_bal| < 1e-12
 * 4. Radial Dry-Bed Dam-Break (N=32, 64 vs finer N=128 NUMERICAL reference — NOT experimental truth):
 *      Mirror & 90° rotational symmetry < 1e-13, refinement L1(64 vs 128) < 0.70 * L1(32 vs 128),
 *      |ΔM_bal| < 1e-11, |ΔPx_bal|, |ΔPz_bal| < 1e-10, ΔE <= 1e-11, minStage >= 0, CFL_if <= 0.45
 * 5. Closed Wall Box over 2D Sloped/Curved Bed:
 *      |ΔM_bal| < 1e-11, |ΔPx_bal|, |ΔPz_bal| < 1e-10, ΔE <= 1e-11, minStage >= 0, CFL_if <= 0.45
 * 6. Open Transmissive 2D Outflow:
 *      M(T) < 0.90*M(0), |ΔM_bal| < 1e-11, |ΔPx_bal|, |ΔPz_bal| < 1e-10, minStage >= 0
 * 7. Hardening Regressions (3 checks):
 *      REG2D-REJECT-NO-MUTATION, REG2D-STEP-BUDGET, REG2D-STAGE1-CLIP
 * 8. Strong Negative Controls (3 checks, MUST detect failure):
 *      NC2D-MISSING-TRANSVERSE, NC2D-NON-WELL-BALANCED, NC2D-CFL-VIOLATION
 */

import { ritterAnalyticalAt, ritterAnalyticalFrontX } from './hydroWitnessSwe1d';
import {
  advanceSwe2DTo,
  createSwe2DState,
  measureNumericalFront2D,
  safeVelocity2D,
  type Swe2DConfig,
  type Swe2DOrder,
  type Swe2DState,
} from './hydroWitnessSwe2d';

export type HydroWitness2DCheckResult = {
  id: string;
  title: string;
  passed: boolean;
  toleranceSpec: string;
  measuredSummary: string;
  wallMs: number;
  details: Record<string, number | string | boolean>;
};

export type HydroWitnessR03Report = {
  checks: HydroWitness2DCheckResult[];
  passedCount: number;
  totalCount: number;
  totalWallMs: number;
};

type Ritter2DRunMetrics = {
  axis: 'x' | 'z';
  order: Swe2DOrder;
  completed: boolean;
  time: number;
  steps: number;
  rejectedAttempts: number;
  wallMs: number;
  l1H: number;
  l1U_wet: number;
  l1Q: number;
  maxTransverseQ: number;
  front1PctNum: number;
  front1PctAna: number;
  front1PctErr: number;
  front5PctNum: number;
  front5PctAna: number;
  front1e6Num: number;
  front1e6Ana: number;
  dryTipAna: number;
  maxCellCfl: number;
  maxInterfaceCfl: number;
  minStageDepth: number;
  massResidual: number;
  momentumParResidual: number;
  hasNonFinite: boolean;
  stageNonFinite: boolean;
};

function runRitter2DReduction(axis: 'x' | 'z', order: Swe2DOrder): Ritter2DRunMetrics {
  const nAxis = 200;
  const nCross = 4;
  const h0 = 1.4;
  const g = 9.81;
  const T = 1.0;

  const cfg: Swe2DConfig =
    axis === 'x'
      ? {
          nx: nAxis,
          nz: nCross,
          xMin: -10,
          xMax: 10,
          zMin: 0,
          zMax: 0.4,
          gravity: g,
          cfl: 0.45,
          order,
          bcXMin: 'wall',
          bcXMax: 'wall',
          bcZMin: 'wall',
          bcZMax: 'wall',
          dryTol: 1e-6,
        }
      : {
          nx: nCross,
          nz: nAxis,
          xMin: 0,
          xMax: 0.4,
          zMin: -10,
          zMax: 10,
          gravity: g,
          cfl: 0.45,
          order,
          bcXMin: 'wall',
          bcXMax: 'wall',
          bcZMin: 'wall',
          bcZMax: 'wall',
          dryTol: 1e-6,
        };

  const st = createSwe2DState(cfg, (x, z) => ({
    zb: 0,
    h: (axis === 'x' ? x : z) < 0 ? h0 : 0,
    u: 0,
    v: 0,
  }));

  const t0 = performance.now();
  const diag = advanceSwe2DTo(st, cfg, T);
  const wallMs = performance.now() - t0;

  let sumAbsH = 0;
  let sumAbsQ = 0;
  let sumAbsU = 0;
  let wetCount = 0;
  let maxTransverseQ = 0;
  const wetThresh = 0.01 * h0;

  for (let j = 0; j < st.nz; j++) {
    for (let i = 0; i < st.nx; i++) {
      const idx = j * st.nx + i;
      const coord = axis === 'x' ? st.xc[i] : st.zc[j];
      const qPar = axis === 'x' ? st.qx[idx] : st.qz[idx];
      const qPerp = axis === 'x' ? st.qz[idx] : st.qx[idx];
      if (Math.abs(qPerp) > maxTransverseQ) maxTransverseQ = Math.abs(qPerp);

      const ana = ritterAnalyticalAt(coord, T, 0, h0, g);
      sumAbsH += Math.abs(st.h[idx] - ana.h);
      sumAbsQ += Math.abs(qPar - ana.q);
      if (ana.h >= wetThresh) {
        const uNum = safeVelocity2D(st.h[idx], qPar, 1e-6);
        sumAbsU += Math.abs(uNum - ana.u);
        wetCount++;
      }
    }
  }

  const l1H = sumAbsH / st.nTotal;
  const l1Q = sumAbsQ / st.nTotal;
  const l1U_wet = wetCount > 0 ? sumAbsU / wetCount : 0;

  const front1PctAna = ritterAnalyticalFrontX(T, 0, h0, 0.01, g);
  const front1PctNum = measureNumericalFront2D(st, axis, 0.01 * h0);
  const front5PctAna = ritterAnalyticalFrontX(T, 0, h0, 0.05, g);
  const front5PctNum = measureNumericalFront2D(st, axis, 0.05 * h0);
  const front1e6Ana = ritterAnalyticalFrontX(T, 0, h0, 1e-6, g);
  const front1e6Num = measureNumericalFront2D(st, axis, 1e-6 * h0);
  const dryTipAna = ritterAnalyticalFrontX(T, 0, h0, 0, g);

  return {
    axis,
    order,
    completed: diag.completed,
    time: diag.time,
    steps: diag.steps,
    rejectedAttempts: diag.rejectedAttempts,
    wallMs,
    l1H,
    l1U_wet,
    l1Q,
    maxTransverseQ,
    front1PctNum,
    front1PctAna,
    front1PctErr: front1PctNum - front1PctAna,
    front5PctNum,
    front5PctAna,
    front1e6Num,
    front1e6Ana,
    dryTipAna,
    maxCellCfl: diag.maxCellCflObserved,
    maxInterfaceCfl: diag.maxInterfaceCflObserved,
    minStageDepth: diag.minStageDepth,
    massResidual: diag.massBalanceResidual,
    momentumParResidual:
      axis === 'x' ? diag.momentumXBalanceResidual : diag.momentumZBalanceResidual,
    hasNonFinite: diag.hasNonFinite,
    stageNonFinite: diag.stageNonFinite,
  };
}

/**
 * Compute L1(h) difference between a coarse square state (nc × nc) and a finer square
 * numerical reference (nf × nf, nf = k * nc) via exact conservative cell-averaging.
 */
function l1DepthVsFineReference(coarse: Swe2DState, fine: Swe2DState): number {
  const ratio = fine.nx / coarse.nx;
  let sumAbs = 0;
  for (let j = 0; j < coarse.nz; j++) {
    for (let i = 0; i < coarse.nx; i++) {
      let avgFine = 0;
      for (let dj = 0; dj < ratio; dj++) {
        const fj = j * ratio + dj;
        const fRow = fj * fine.nx;
        for (let di = 0; di < ratio; di++) {
          avgFine += fine.h[fRow + i * ratio + di];
        }
      }
      avgFine /= ratio * ratio;
      sumAbs += Math.abs(coarse.h[j * coarse.nx + i] - avgFine);
    }
  }
  return sumAbs / coarse.nTotal;
}

export function runHydroWitnessR03Suite(): HydroWitnessR03Report {
  const suiteT0 = performance.now();
  const checks: HydroWitness2DCheckResult[] = [];

  // -------------------------------------------------------------------------
  // 1. 1D RITTER REDUCTION ALONG X AND Z (O1 BASELINE & O2 MUSCL-SSPRK2)
  // -------------------------------------------------------------------------
  const rX1 = runRitter2DReduction('x', 1);
  const rZ1 = runRitter2DReduction('z', 1);
  {
    const xzDiffL1 = Math.abs(rX1.l1H - rZ1.l1H);
    const xzDiffFront = Math.abs(rX1.front1PctNum - rZ1.front1PctNum);
    const passed =
      rX1.completed &&
      rZ1.completed &&
      Math.abs(rX1.time - 1.0) < 1e-12 &&
      Math.abs(rZ1.time - 1.0) < 1e-12 &&
      rX1.l1H < 0.015 &&
      rX1.l1Q < 0.045 &&
      Math.abs(rX1.front1PctErr) < 0.85 &&
      xzDiffL1 < 1e-12 &&
      xzDiffFront < 1e-12 &&
      rX1.maxTransverseQ < 1e-14 &&
      rZ1.maxTransverseQ < 1e-14 &&
      rX1.maxInterfaceCfl <= 0.45 + 1e-9 &&
      rZ1.maxInterfaceCfl <= 0.45 + 1e-9 &&
      rX1.minStageDepth >= 0 &&
      rZ1.minStageDepth >= 0 &&
      Math.abs(rX1.massResidual) < 1e-11 &&
      Math.abs(rZ1.massResidual) < 1e-11 &&
      !rX1.hasNonFinite &&
      !rZ1.hasNonFinite;

    checks.push({
      id: 'HW2D-RITTER-XZ-O1',
      title: '2D→1D Ritter-Reduktion entlang X & Z (Ordnung 1, N=200)',
      passed,
      toleranceSpec:
        'L1(h)<0.015m, L1(q)<0.045m²/s, |Δx_1%|<0.85m, |X−Z|<1e-12, max|q_⊥|<1e-14, CFL_if≤0.45',
      measuredSummary: `L1(h)=${rX1.l1H.toFixed(5)}m, L1(u)=${rX1.l1U_wet.toFixed(4)}m/s, L1(q)=${rX1.l1Q.toFixed(5)}m²/s | x_1%=${rX1.front1PctNum.toFixed(3)}/${rX1.front1PctAna.toFixed(3)}m, x_1e-6=${rX1.front1e6Num.toFixed(3)}/${rX1.front1e6Ana.toFixed(3)}m (Tip:${rX1.dryTipAna.toFixed(3)}m) | |X−Z|=${xzDiffL1.toExponential(2)} | CFL_if=${rX1.maxInterfaceCfl.toFixed(3)}`,
      wallMs: rX1.wallMs + rZ1.wallMs,
      details: {
        l1H_X: rX1.l1H,
        l1H_Z: rZ1.l1H,
        l1U_wet: rX1.l1U_wet,
        l1Q: rX1.l1Q,
        front1PctNum: rX1.front1PctNum,
        front1PctAna: rX1.front1PctAna,
        front1e6Num: rX1.front1e6Num,
        front1e6Ana: rX1.front1e6Ana,
        xzDiffL1,
        maxInterfaceCfl: rX1.maxInterfaceCfl,
        steps: rX1.steps,
      },
    });
  }

  const rX2 = runRitter2DReduction('x', 2);
  const rZ2 = runRitter2DReduction('z', 2);
  {
    const xzDiffL1 = Math.abs(rX2.l1H - rZ2.l1H);
    const xzDiffFront = Math.abs(rX2.front1PctNum - rZ2.front1PctNum);
    const passed =
      rX2.completed &&
      rZ2.completed &&
      Math.abs(rX2.time - 1.0) < 1e-12 &&
      Math.abs(rZ2.time - 1.0) < 1e-12 &&
      rX2.l1H < 0.006 &&
      rX2.l1Q < 0.020 &&
      rX2.l1H < 0.6 * rX1.l1H &&
      Math.abs(rX2.front1PctErr) < 0.55 &&
      xzDiffL1 < 1e-12 &&
      xzDiffFront < 1e-12 &&
      rX2.maxTransverseQ < 1e-14 &&
      rZ2.maxTransverseQ < 1e-14 &&
      rX2.maxInterfaceCfl <= 0.45 + 1e-9 &&
      rZ2.maxInterfaceCfl <= 0.45 + 1e-9 &&
      rX2.minStageDepth >= 0 &&
      rZ2.minStageDepth >= 0 &&
      Math.abs(rX2.massResidual) < 1e-11 &&
      Math.abs(rZ2.massResidual) < 1e-11 &&
      !rX2.hasNonFinite &&
      !rZ2.hasNonFinite;

    checks.push({
      id: 'HW2D-RITTER-XZ-O2',
      title: '2D→1D Ritter-Reduktion entlang X & Z (Ordnung 2 MUSCL-SSPRK2, N=200)',
      passed,
      toleranceSpec:
        'L1(h)<0.006m (<0.6×O1), L1(q)<0.020m²/s, |Δx_1%|<0.55m, |X−Z|<1e-12, CFL_if≤0.45',
      measuredSummary: `L1(h)=${rX2.l1H.toFixed(5)}m (${(rX2.l1H / rX1.l1H).toFixed(2)}×O1), L1(u)=${rX2.l1U_wet.toFixed(4)}m/s, L1(q)=${rX2.l1Q.toFixed(5)}m²/s | x_1%=${rX2.front1PctNum.toFixed(3)}/${rX2.front1PctAna.toFixed(3)}m, x_1e-6=${rX2.front1e6Num.toFixed(3)}/${rX2.front1e6Ana.toFixed(3)}m | |X−Z|=${xzDiffL1.toExponential(2)} | CFL_if=${rX2.maxInterfaceCfl.toFixed(3)}`,
      wallMs: rX2.wallMs + rZ2.wallMs,
      details: {
        l1H_X: rX2.l1H,
        l1H_Z: rZ2.l1H,
        l1U_wet: rX2.l1U_wet,
        l1Q: rX2.l1Q,
        front1PctNum: rX2.front1PctNum,
        front1PctAna: rX2.front1PctAna,
        front1e6Num: rX2.front1e6Num,
        front1e6Ana: rX2.front1e6Ana,
        xzDiffL1,
        maxInterfaceCfl: rX2.maxInterfaceCfl,
        steps: rX2.steps,
        rejectedAttempts: rX2.rejectedAttempts,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 2. CONSTANT OBLIQUE FLOW & TRANSVERSE MOMENTUM ADVECTION
  // -------------------------------------------------------------------------
  const obliquePulseCfg: Swe2DConfig = {
    nx: 40,
    nz: 40,
    xMin: 0,
    xMax: 6,
    zMin: 0,
    zMax: 6,
    gravity: 9.81,
    cfl: 0.45,
    order: 2,
    bcXMin: 'open',
    bcXMax: 'open',
    bcZMin: 'open',
    bcZMax: 'open',
  };
  let fullObliquePulseState: Swe2DState;
  {
    const t0 = performance.now();
    // Part A: Uniform constant oblique flow (h=1.0, u=1.2, v=0.9)
    const uniCfg: Swe2DConfig = {
      nx: 24,
      nz: 24,
      xMin: 0,
      xMax: 6,
      zMin: 0,
      zMax: 6,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcXMin: 'open',
      bcXMax: 'open',
      bcZMin: 'open',
      bcZMax: 'open',
    };
    const stUni = createSwe2DState(uniCfg, () => ({ zb: 0, h: 1.0, u: 1.2, v: 0.9 }));
    const dUni = advanceSwe2DTo(stUni, uniCfg, 0.5);
    let maxErrH = 0;
    let maxErrU = 0;
    let maxErrV = 0;
    for (let idx = 0; idx < stUni.nTotal; idx++) {
      maxErrH = Math.max(maxErrH, Math.abs(stUni.h[idx] - 1.0));
      maxErrU = Math.max(maxErrU, Math.abs(stUni.qx[idx] / stUni.h[idx] - 1.2));
      maxErrV = Math.max(maxErrV, Math.abs(stUni.qz[idx] / stUni.h[idx] - 0.9));
    }

    // Part B: Oblique shear pulse advected along +X via transverse flux ∂(huv)/∂x
    const stPulse = createSwe2DState(obliquePulseCfg, (x, z) => {
      const dxp = x - 1.8;
      const dzp = z - 3.0;
      const vPulse = 0.8 * Math.exp(-(dxp * dxp + dzp * dzp) / 0.45);
      return { zb: 0, h: 1.0, u: 1.5, v: vPulse };
    });
    const dPulse = advanceSwe2DTo(stPulse, obliquePulseCfg, 0.4);
    fullObliquePulseState = stPulse;

    // Measure X-centroid of positive qz pulse after T=0.4s (expected shift ≈ u*T = 0.6 m)
    let sumXQz = 0;
    let sumQz = 0;
    for (let j = 0; j < stPulse.nz; j++) {
      for (let i = 0; i < stPulse.nx; i++) {
        const qzVal = Math.max(0, stPulse.qz[j * stPulse.nx + i]);
        sumXQz += stPulse.xc[i] * qzVal;
        sumQz += qzVal;
      }
    }
    const xCentroid = sumQz > 0 ? sumXQz / sumQz : 0;
    const xShift = xCentroid - 1.8;
    const wallMs = performance.now() - t0;

    const passed =
      dUni.completed &&
      dPulse.completed &&
      maxErrH < 1e-13 &&
      maxErrU < 1e-13 &&
      maxErrV < 1e-13 &&
      xShift > 0.35 &&
      Math.abs(dPulse.massBalanceResidual) < 1e-11 &&
      Math.abs(dPulse.momentumXBalanceResidual) < 1e-10 &&
      Math.abs(dPulse.momentumZBalanceResidual) < 1e-10 &&
      dPulse.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      dPulse.minStageDepth >= 0;

    checks.push({
      id: 'HW2D-OBLIQUE-TRANSVERSE',
      title: 'Konstante schräge Strömung & Querimpuls-Advektion (huv)',
      passed,
      toleranceSpec:
        'Konstant: max|Δh,Δu,Δv|<1e-13; Scherimpuls: Δx_centroid>0.35m, exakte M/Px/Pz-Bilanz, CFL_if≤0.45',
      measuredSummary: `konst: maxErr=${Math.max(maxErrH, maxErrU, maxErrV).toExponential(2)} | Scherimpuls Δx=${xShift.toFixed(3)}m (erw. ~0.60m) | |ΔPz_bal|=${Math.abs(dPulse.momentumZBalanceResidual).toExponential(2)} | CFL_if=${dPulse.maxInterfaceCflObserved.toFixed(3)}`,
      wallMs,
      details: {
        maxErrH,
        maxErrU,
        maxErrV,
        xShift,
        massResidual: dPulse.massBalanceResidual,
        momentumXResidual: dPulse.momentumXBalanceResidual,
        momentumZResidual: dPulse.momentumZBalanceResidual,
        maxInterfaceCfl: dPulse.maxInterfaceCflObserved,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 3. 2D LAKE-AT-REST OVER NON-TRIVIAL 2D BATHYMETRY + EMERGENT DRY ISLAND
  // -------------------------------------------------------------------------
  const lakeBed2D = (x: number, z: number) => {
    const mound = 0.42 * Math.exp(-((x + 1.8) * (x + 1.8) / 1.4 + (z + 1.2) * (z + 1.2) / 1.8));
    const island = 1.40 * Math.exp(-((x - 1.6) * (x - 1.6) / 0.8 + (z - 1.0) * (z - 1.0) / 1.1));
    const step = x > -4.0 && x < -2.4 && z > 1.0 && z < 3.0 ? 0.25 : 0;
    return mound + island + step;
  };
  const H0 = 1.0;

  for (const order of [1, 2] as const) {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 36,
      nz: 36,
      xMin: -5,
      xMax: 5,
      zMin: -5,
      zMax: 5,
      gravity: 9.81,
      cfl: 0.45,
      order,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
    };
    const st = createSwe2DState(cfg, (x, z) => {
      const zb = lakeBed2D(x, z);
      return { zb, h: Math.max(0, H0 - zb), u: 0, v: 0 };
    });
    const diag = advanceSwe2DTo(st, cfg, 1.0);
    const wallMs = performance.now() - t0;

    let maxEtaErr = 0;
    for (let idx = 0; idx < st.nTotal; idx++) {
      if (st.h[idx] > 1e-12) {
        const err = Math.abs(st.h[idx] + st.z[idx] - H0);
        if (err > maxEtaErr) maxEtaErr = err;
      }
    }

    const passed =
      diag.completed &&
      Math.abs(diag.time - 1.0) < 1e-12 &&
      maxEtaErr < 1e-12 &&
      diag.maxSpeed < 1e-12 &&
      diag.minDepth >= 0 &&
      diag.minStageDepth >= 0 &&
      Math.abs(diag.massBalanceResidual) < 1e-12 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: `HW2D-LAKE-O${order}`,
      title: `2D See in Ruhe über nichttrivialer Sohle + trockener Insel (Ordnung ${order})`,
      passed,
      toleranceSpec:
        'max|η−H₀|<1e-12m, max|u,v|<1e-12m/s, minStage≥0, |ΔM|<1e-12, CFL_if≤0.45, completed',
      measuredSummary: `max|η−H₀|=${maxEtaErr.toExponential(2)}m | max|u,v|=${diag.maxSpeed.toExponential(2)}m/s | |ΔM|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)} | steps=${diag.steps}`,
      wallMs,
      details: {
        order,
        maxEtaErr,
        maxSpeed: diag.maxSpeed,
        massResidual: diag.massBalanceResidual,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        steps: diag.steps,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 4. RADIAL DRY-BED DAM-BREAK: SYMMETRY, 90° ROTATION, REFINEMENT VS 128×128
  //    NUMERICAL REFERENCE (EXPLICITLY NOT EXPERIMENTAL TRUTH), ENERGY & BALANCE
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const runRadial = (n: number) => {
      const cfg: Swe2DConfig = {
        nx: n,
        nz: n,
        xMin: -6,
        xMax: 6,
        zMin: -6,
        zMax: 6,
        gravity: 9.81,
        cfl: 0.45,
        order: 2,
        bcXMin: 'wall',
        bcXMax: 'wall',
        bcZMin: 'wall',
        bcZMax: 'wall',
      };
      const st = createSwe2DState(cfg, (x, z) => {
        const r = Math.hypot(x, z);
        return { zb: 0, h: r < 2.0 ? 1.4 : 0, u: 0, v: 0 };
      });
      const diag = advanceSwe2DTo(st, cfg, 0.45);
      return { st, diag };
    };

    const r32 = runRadial(32);
    const r64 = runRadial(64);
    const r128 = runRadial(128); // Finer NUMERICAL reference only (NOT experimental truth)
    const wallMs = performance.now() - t0;

    // Mirror & 90° rotational symmetry on N=64
    let maxMirrorErr = 0;
    let maxRot90ErrH = 0;
    let maxRot90ErrQ = 0;
    const s64 = r64.st;
    const n64 = s64.nx;
    for (let j = 0; j < n64; j++) {
      for (let i = 0; i < n64; i++) {
        const idx = j * n64 + i;
        const idxMX = j * n64 + (n64 - 1 - i);
        const idxMZ = (n64 - 1 - j) * n64 + i;
        // 90° CCW rotation: (i, j) -> (n-1-j, i), where (u, v) -> (-v, u)
        const idxRot = i * n64 + (n64 - 1 - j);
        maxMirrorErr = Math.max(
          maxMirrorErr,
          Math.abs(s64.h[idx] - s64.h[idxMX]),
          Math.abs(s64.h[idx] - s64.h[idxMZ]),
        );
        maxRot90ErrH = Math.max(maxRot90ErrH, Math.abs(s64.h[idx] - s64.h[idxRot]));
        maxRot90ErrQ = Math.max(
          maxRot90ErrQ,
          Math.abs(s64.qx[idx] - s64.qz[idxRot]),
          Math.abs(s64.qz[idx] + s64.qx[idxRot]),
        );
      }
    }

    const l1_32_vs_numRef128 = l1DepthVsFineReference(r32.st, r128.st);
    const l1_64_vs_numRef128 = l1DepthVsFineReference(r64.st, r128.st);
    const refineRatio = l1_64_vs_numRef128 / Math.max(1e-12, l1_32_vs_numRef128);

    const d64 = r64.diag;
    const d128 = r128.diag;
    const passed =
      r32.diag.completed &&
      d64.completed &&
      d128.completed &&
      Math.abs(d64.time - 0.45) < 1e-12 &&
      maxMirrorErr < 1e-13 &&
      maxRot90ErrH < 1e-13 &&
      maxRot90ErrQ < 1e-13 &&
      refineRatio < 0.70 &&
      Math.abs(d64.massBalanceResidual) < 1e-11 &&
      Math.abs(d64.momentumXBalanceResidual) < 1e-10 &&
      Math.abs(d64.momentumZBalanceResidual) < 1e-10 &&
      d64.energyChange <= 1e-11 &&
      d64.minStageDepth >= 0 &&
      d128.minStageDepth >= 0 &&
      d64.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      d128.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      !d64.hasNonFinite &&
      !d128.hasNonFinite;

    checks.push({
      id: 'HW2D-RADIAL-DAMBREAK',
      title:
        'Radialer 2D-Dammbruch: Symmetrie, 90°-Rotation, Verfeinerung (vs. 128² num. Referenz), Energie',
      passed,
      toleranceSpec:
        'Mirror/Rot90<1e-13, L1(64/128num)<0.70·L1(32/128num), |ΔM|<1e-11, |ΔP|<1e-10, ΔE≤1e-11, CFL_if≤0.45',
      measuredSummary: `Mirror=${maxMirrorErr.toExponential(1)} | Rot90(h/q)=${Math.max(maxRot90ErrH, maxRot90ErrQ).toExponential(1)} | L1(32→128num)=${l1_32_vs_numRef128.toFixed(4)}m → L1(64→128num)=${l1_64_vs_numRef128.toFixed(4)}m (${refineRatio.toFixed(2)}×) | ΔE=${d64.energyChange.toFixed(3)}m⁵/s² | CFL_if=${d64.maxInterfaceCflObserved.toFixed(3)}`,
      wallMs,
      details: {
        maxMirrorErr,
        maxRot90ErrH,
        maxRot90ErrQ,
        l1_32_vs_numRef128,
        l1_64_vs_numRef128,
        refineRatio,
        energyChange_64: d64.energyChange,
        massResidual_64: d64.massBalanceResidual,
        momentumXResidual_64: d64.momentumXBalanceResidual,
        momentumZResidual_64: d64.momentumZBalanceResidual,
        maxInterfaceCfl_64: d64.maxInterfaceCflObserved,
        steps_64: d64.steps,
        steps_128: d128.steps,
        referenceNote: '128x128 is finer numerical reference only, NOT experimental truth',
      },
    });
  }

  // -------------------------------------------------------------------------
  // 5. CLOSED WALLS OVER 2D SLOPED/CURVED BED: MASS, X/Z MOMENTUM & ENERGY
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 32,
      nz: 32,
      xMin: 0,
      xMax: 8,
      zMin: 0,
      zMax: 8,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
    };
    const st = createSwe2DState(cfg, (x, z) => {
      const zb = 0.03 * x + 0.025 * z + 0.08 * Math.sin((Math.PI * x) / 8) * Math.cos((Math.PI * z) / 8);
      const h = x + 0.5 * z < 5.5 ? Math.max(0.05, 1.35 - zb) : Math.max(0.05, 0.65 - zb);
      return { zb, h, u: 0, v: 0 };
    });
    const diag = advanceSwe2DTo(st, cfg, 1.2);
    const wallMs = performance.now() - t0;

    const passed =
      diag.completed &&
      Math.abs(diag.time - 1.2) < 1e-12 &&
      Math.abs(diag.massBalanceResidual) < 1e-11 &&
      Math.abs(diag.momentumXBalanceResidual) < 1e-10 &&
      Math.abs(diag.momentumZBalanceResidual) < 1e-10 &&
      diag.energyChange <= 1e-11 &&
      diag.minStageDepth >= 0 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'HW2D-WALL-SLOPE-BALANCE',
      title: 'Geschlossene 2D-Wände über geneigter Sohle: Masse, Px/Pz (Wand+Boden) & Energie',
      passed,
      toleranceSpec:
        '|ΔM|<1e-11, |ΔPx|<1e-10, |ΔPz|<1e-10, ΔE≤1e-11, minStage≥0, CFL_if≤0.45, completed',
      measuredSummary: `|ΔM|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | |ΔPx|=${Math.abs(diag.momentumXBalanceResidual).toExponential(2)} | |ΔPz|=${Math.abs(diag.momentumZBalanceResidual).toExponential(2)} | ΔE=${diag.energyChange.toFixed(4)}m⁵/s² | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)}`,
      wallMs,
      details: {
        massResidual: diag.massBalanceResidual,
        momentumXResidual: diag.momentumXBalanceResidual,
        momentumZResidual: diag.momentumZBalanceResidual,
        energyChange: diag.energyChange,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
        steps: diag.steps,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 6. OPEN TRANSMISSIVE 2D OUTFLOW: EXACT FLUX CONSERVATION
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 32,
      nz: 32,
      xMin: -4,
      xMax: 4,
      zMin: -4,
      zMax: 4,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcXMin: 'open',
      bcXMax: 'open',
      bcZMin: 'open',
      bcZMax: 'open',
    };
    const st = createSwe2DState(cfg, (x, z) => ({
      zb: 0,
      h: 0.15 + 1.1 * Math.exp(-(x * x + z * z) * 0.35),
      u: 0.9,
      v: 0.8,
    }));
    const diag = advanceSwe2DTo(st, cfg, 1.2);
    const wallMs = performance.now() - t0;
    const massRatio = diag.mass / st.initialMass;

    const passed =
      diag.completed &&
      Math.abs(diag.time - 1.2) < 1e-12 &&
      massRatio < 0.90 &&
      Math.abs(diag.massBalanceResidual) < 1e-11 &&
      Math.abs(diag.momentumXBalanceResidual) < 1e-10 &&
      Math.abs(diag.momentumZBalanceResidual) < 1e-10 &&
      diag.minStageDepth >= 0 &&
      diag.maxInterfaceCflObserved <= cfg.cfl + 1e-9 &&
      !diag.hasNonFinite &&
      !diag.stageNonFinite;

    checks.push({
      id: 'HW2D-OPEN-OUTFLOW',
      title: 'Offene 2D-Randflüsse (Transmissiv): Massen-, Px- & Pz-Flussbilanz',
      passed,
      toleranceSpec:
        'M(T)<0.90·M(0), |ΔM|<1e-11, |ΔPx|<1e-10, |ΔPz|<1e-10, minStage≥0, CFL_if≤0.45',
      measuredSummary: `M(T)/M(0)=${(massRatio * 100).toFixed(1)}% | |ΔM|=${Math.abs(diag.massBalanceResidual).toExponential(2)} | |ΔPx|=${Math.abs(diag.momentumXBalanceResidual).toExponential(2)} | |ΔPz|=${Math.abs(diag.momentumZBalanceResidual).toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(3)}`,
      wallMs,
      details: {
        massRatio,
        massResidual: diag.massBalanceResidual,
        momentumXResidual: diag.momentumXBalanceResidual,
        momentumZResidual: diag.momentumZBalanceResidual,
        maxInterfaceCfl: diag.maxInterfaceCflObserved,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 7. 2D HARDENING REGRESSIONS (ATOMIC REJECTION, STEP BUDGET, STAGE-1 CLIP)
  // -------------------------------------------------------------------------

  // REG2D-1: Atomic rejection without mutation
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 16,
      nz: 16,
      xMin: -4,
      xMax: 4,
      zMin: -4,
      zMax: 4,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
      allowCflRetry: true,
      maxRetriesPerStep: 0,
      initialTrialDtMultiplier: 3.0,
    };
    const st = createSwe2DState(cfg, (x, z) => ({
      zb: 0,
      h: Math.hypot(x, z) < 1.5 ? 1.4 : 0,
      u: 0,
      v: 0,
    }));
    const h0 = new Float64Array(st.h);
    const qx0 = new Float64Array(st.qx);
    const qz0 = new Float64Array(st.qz);
    const diag = advanceSwe2DTo(st, cfg, 0.5);
    const wallMs = performance.now() - t0;

    let maxDiff = 0;
    for (let idx = 0; idx < st.nTotal; idx++) {
      maxDiff = Math.max(
        maxDiff,
        Math.abs(st.h[idx] - h0[idx]),
        Math.abs(st.qx[idx] - qx0[idx]),
        Math.abs(st.qz[idx] - qz0[idx]),
      );
    }

    const passed =
      !diag.completed &&
      diag.abortReason === 'retry_limit_exceeded' &&
      diag.rejectedAttempts === 1 &&
      diag.steps === 0 &&
      diag.time === 0 &&
      diag.maxInterfaceCflObserved === 0 &&
      st.cumBoundaryMassFlux === 0 &&
      st.cumBoundaryMomentumXFlux === 0 &&
      st.cumBoundaryMomentumZFlux === 0 &&
      maxDiff === 0;

    checks.push({
      id: 'REG2D-REJECT-NO-MUTATION',
      title: '2D-Regression 1: Atomare Verwerfung ohne Zustands-, Zeit-, Bilanz- oder CFL-Mutation',
      passed,
      toleranceSpec:
        'completed=false, abort=retry_limit_exceeded, rejected=1, steps=0, time=0, maxDiff=0',
      measuredSummary: `completed=${diag.completed} | abort=${diag.abortReason} | rejected=${diag.rejectedAttempts} | steps=${diag.steps} | maxDiff=${maxDiff} | CFL_if=${diag.maxInterfaceCflObserved}`,
      wallMs,
      details: {
        completed: diag.completed,
        abortReason: diag.abortReason ?? 'none',
        rejectedAttempts: diag.rejectedAttempts,
        steps: diag.steps,
        maxDiff,
      },
    });
  }

  // REG2D-2: Incomplete step budget
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 24,
      nz: 24,
      xMin: -4,
      xMax: 4,
      zMin: -4,
      zMax: 4,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
    };
    const st = createSwe2DState(cfg, (x, z) => ({
      zb: 0,
      h: Math.hypot(x, z) < 1.5 ? 1.4 : 0,
      u: 0,
      v: 0,
    }));
    const diag = advanceSwe2DTo(st, cfg, 1.0, 4);
    const wallMs = performance.now() - t0;

    const passed =
      !diag.completed &&
      diag.abortReason === 'max_steps_exceeded' &&
      diag.steps === 4 &&
      diag.time > 0 &&
      diag.time < 0.99 &&
      diag.maxInterfaceCflObserved <= 0.45 + 1e-9 &&
      Math.abs(diag.massBalanceResidual) < 1e-11 &&
      Math.abs(diag.momentumXBalanceResidual) < 1e-10 &&
      Math.abs(diag.momentumZBalanceResidual) < 1e-10;

    checks.push({
      id: 'REG2D-STEP-BUDGET',
      title: '2D-Regression 2: Unvollständiges Schrittbudget meldet sauber max_steps_exceeded',
      passed,
      toleranceSpec:
        'completed=false, abort=max_steps_exceeded, steps=4, 0<t<0.99, exakte Teilbilanz',
      measuredSummary: `completed=${diag.completed} | abort=${diag.abortReason} | steps=${diag.steps} | t=${diag.time.toFixed(5)}s / 1.0s | |ΔM|=${Math.abs(diag.massBalanceResidual).toExponential(2)}`,
      wallMs,
      details: {
        completed: diag.completed,
        abortReason: diag.abortReason ?? 'none',
        steps: diag.steps,
        time: diag.time,
        massResidual: diag.massBalanceResidual,
      },
    });
  }

  // REG2D-3: Deterministic non-zero Stage-1 + Final rounding clip accounting in 2D SSP-RK2
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 4,
      nz: 4,
      xMin: 0,
      xMax: 4,
      zMin: 0,
      zMax: 4,
      gravity: 9.81,
      cfl: 0.45,
      order: 2,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
    };
    const qxSeed = 8e-14;
    const qzSeed = -6e-14;
    const st = createSwe2DState(cfg, (_x, _z, i, j) => ({
      zb: 0,
      h: 0,
      qx: i === 0 && j === 0 ? qxSeed : 0,
      qz: i === 0 && j === 0 ? qzSeed : 0,
    }));
    const diag = advanceSwe2DTo(st, cfg, 0.01, 1);
    const wallMs = performance.now() - t0;
    const expPx = -qxSeed * st.dA;
    const expPz = -qzSeed * st.dA;

    const passed =
      diag.completed &&
      diag.steps === 1 &&
      Math.abs(diag.momentumXBalanceResidual - expPx) < 1e-26 &&
      Math.abs(diag.cumDryRoundingMomentumXClip - expPx) < 1e-26 &&
      Math.abs(diag.momentumXBalanceResidualAdjusted) < 1e-26 &&
      Math.abs(diag.momentumZBalanceResidual - expPz) < 1e-26 &&
      Math.abs(diag.cumDryRoundingMomentumZClip - expPz) < 1e-26 &&
      Math.abs(diag.momentumZBalanceResidualAdjusted) < 1e-26;

    checks.push({
      id: 'REG2D-STAGE1-CLIP',
      title: '2D-Regression 3: Exakte SSP-RK2 Clip-Buchhaltung (0,5·Stufe1 + Endstufe) für Px & Pz',
      passed,
      toleranceSpec:
        'Px_raw=Px_clip=-8e-14, Pz_raw=Pz_clip=+6e-14 (nichtnull), |Px_adj|,|Pz_adj|<1e-26',
      measuredSummary: `Px_raw=${diag.momentumXBalanceResidual.toExponential(2)} / adj=${diag.momentumXBalanceResidualAdjusted.toExponential(2)} | Pz_raw=${diag.momentumZBalanceResidual.toExponential(2)} / adj=${diag.momentumZBalanceResidualAdjusted.toExponential(2)}`,
      wallMs,
      details: {
        pxRaw: diag.momentumXBalanceResidual,
        pxClip: diag.cumDryRoundingMomentumXClip,
        pxAdj: diag.momentumXBalanceResidualAdjusted,
        pzRaw: diag.momentumZBalanceResidual,
        pzClip: diag.cumDryRoundingMomentumZClip,
        pzAdj: diag.momentumZBalanceResidualAdjusted,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 8. STRONG NEGATIVE CONTROLS (MUST DETECT VIOLATIONS)
  // -------------------------------------------------------------------------

  // NC2D-1: Missing transverse momentum flux (huv = 0) on oblique shear pulse
  {
    const t0 = performance.now();
    const cfgAbl: Swe2DConfig = { ...obliquePulseCfg, ablateTransverseMomentum: true };
    const stAbl = createSwe2DState(cfgAbl, (x, z) => {
      const dxp = x - 1.8;
      const dzp = z - 3.0;
      const vPulse = 0.8 * Math.exp(-(dxp * dxp + dzp * dzp) / 0.45);
      return { zb: 0, h: 1.0, u: 1.5, v: vPulse };
    });
    advanceSwe2DTo(stAbl, cfgAbl, 0.4);
    const wallMs = performance.now() - t0;

    let sumDiffQz = 0;
    let sumXQz = 0;
    let sumQz = 0;
    for (let j = 0; j < stAbl.nz; j++) {
      for (let i = 0; i < stAbl.nx; i++) {
        const idx = j * stAbl.nx + i;
        sumDiffQz += Math.abs(stAbl.qz[idx] - fullObliquePulseState.qz[idx]);
        const qzPos = Math.max(0, stAbl.qz[idx]);
        sumXQz += stAbl.xc[i] * qzPos;
        sumQz += qzPos;
      }
    }
    const l1DiffQz = sumDiffQz / stAbl.nTotal;
    const xShiftAbl = (sumQz > 0 ? sumXQz / sumQz : 0) - 1.8;
    const detected = l1DiffQz > 0.03 && xShiftAbl < 0.10;

    checks.push({
      id: 'NC2D-MISSING-TRANSVERSE',
      title: '2D-Negativkontrolle 1: Fehlender Querimpulsfluss (huv=0) bei schrägem Scherimpuls',
      passed: detected,
      toleranceSpec: 'MUSS L1(Δqz) > 0.03 m²/s und ausbleibende X-Advektion (Δx < 0.10 m) zeigen',
      measuredSummary: `L1(Δqz)=${l1DiffQz.toFixed(4)}m²/s | Δx_centroid ohne huv=${xShiftAbl.toFixed(3)}m → Verletzung ${detected ? 'erkannt' : 'NICHT erkannt'}`,
      wallMs,
      details: { l1DiffQz, xShiftAbl, detected },
    });
  }

  // NC2D-2: Non-well-balanced naive centered 2D bed-slope on 2D Lake-at-Rest
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 36,
      nz: 36,
      xMin: -5,
      xMax: 5,
      zMin: -5,
      zMax: 5,
      gravity: 9.81,
      cfl: 0.45,
      order: 1,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
      ablateWellBalanced: true,
    };
    const st = createSwe2DState(cfg, (x, z) => {
      const zb = lakeBed2D(x, z);
      return { zb, h: Math.max(0, H0 - zb), u: 0, v: 0 };
    });
    const diag = advanceSwe2DTo(st, cfg, 0.5);
    const wallMs = performance.now() - t0;
    const detected = diag.maxSpeed > 1e-2;

    checks.push({
      id: 'NC2D-NON-WELL-BALANCED',
      title: '2D-Negativkontrolle 2: Fehlerhafter 2D-Sohlquellterm verletzt See in Ruhe',
      passed: detected,
      toleranceSpec: 'MUSS Störgeschwindigkeit max|u,v| > 1e-2 m/s erzeugen',
      measuredSummary: `max|u,v|=${diag.maxSpeed.toFixed(4)}m/s (Referenz well-balanced: 0.00e+0) → Verletzung ${detected ? 'erkannt' : 'NICHT erkannt'}`,
      wallMs,
      details: { maxSpeed: diag.maxSpeed, detected },
    });
  }

  // NC2D-3: Forced 2D multidimensional CFL violation (cfl=2.60 => 1.30 per axis > 1.0, allowCflRetry=false)
  {
    const t0 = performance.now();
    const cfg: Swe2DConfig = {
      nx: 24,
      nz: 24,
      xMin: -4,
      xMax: 4,
      zMin: -4,
      zMax: 4,
      gravity: 9.81,
      cfl: 2.6,
      order: 2,
      bcXMin: 'wall',
      bcXMax: 'wall',
      bcZMin: 'wall',
      bcZMax: 'wall',
      allowCflRetry: false,
    };
    const st = createSwe2DState(cfg, (x, z) => ({
      zb: 0,
      h: Math.hypot(x, z) < 1.5 ? 1.4 : 0.2,
      u: 0,
      v: 0,
    }));
    const diag = advanceSwe2DTo(st, cfg, 0.6, 500);
    const wallMs = performance.now() - t0;
    const detected =
      diag.hasNonFinite ||
      diag.stageNonFinite ||
      diag.minDepth < -1e-6 ||
      diag.maxStepEnergyIncrease > 0.05;

    checks.push({
      id: 'NC2D-CFL-VIOLATION',
      title: '2D-Negativkontrolle 3: Erzwungene 2D-CFL-Verletzung (CFL=2,60, allowCflRetry=false)',
      passed: detected,
      toleranceSpec: 'MUSS Instabilität erkennen (NaN/Inf oder min(h)<-1e-6 oder ΔE_step>0.05)',
      measuredSummary: `hasNonFinite=${diag.hasNonFinite} | min(h)=${diag.minDepth.toExponential(2)} | max(ΔE_step)=${diag.maxStepEnergyIncrease.toExponential(2)} | CFL_if=${diag.maxInterfaceCflObserved.toFixed(2)} → Verletzung ${detected ? 'erkannt' : 'NICHT erkannt'}`,
      wallMs,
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

  const passedCount = checks.filter((c) => c.passed).length;
  return {
    checks,
    passedCount,
    totalCount: checks.length,
    totalWallMs: performance.now() - suiteT0,
  };
}
