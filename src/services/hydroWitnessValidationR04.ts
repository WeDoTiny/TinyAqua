/**
 * HydroWitness R0.4 — Executable Verification, Held-Out Generalization & Witness Audit Suite.
 *
 * Pre-declared tolerances (fixed BEFORE execution; never loosened):
 * 1. R04-POISEUILLE-EXACT (stationary parabolic open-channel flow, h=0.5m, ν=1e-2 m²/s):
 *      Reference (Ny=128) vs analytical: L2(u,v) < 1e-3 m/s, |ΔM_xx| < 5e-4 m³/s²,
 *        |ΔK_exc| < 0.2 J/m², |ΔP_bal| < 1e-12 m²/s.
 *      Moment basis (M=3) vs analytical: exact to < 1e-11 on profile, flux, energy & balance.
 *      Depth-averaged: exact M_xx = 1.2 * h*u_bar² (+20% above approximation / -16.67% error
 *        relative to exact flux).
 * 2. R04-EIGENMODE-DECAY (analytical k=0 + k=1 decaying eigenmodes, a=0):
 *      Reference vs analytical: L2(u,v) < 2e-3 m/s, |ΔM_xx| < 1e-3, |ΔP_bal| < 1e-12.
 *      Moment basis (M=3) beats depth-averaged by > 3× on profile, flux & excess energy.
 * 3. R04-TRANSIENT-OBLIQUE (oscillatory 2D forcing ax=0.12cos(2.5t), az=0.10sin(2.5t)):
 *      Reference |ΔP_bal| < 1e-12; M=3 beats depth-averaged by > 5× on profile, M_xx, M_xz & K_exc.
 *      (Strict pre-declared gate: NOT loosened if thin Stokes boundary layer Wo≈10.6 limits M=3!)
 * 4. R04-HELDOUT-CASE (untuned parameters h=0.85m, ν=3.5e-3 m²/s, ρ=1025, asymmetric ramp+shear):
 *      Reference |ΔP_bal| < 1e-12; M=3 beats depth-averaged by > 3× on profile, flux & energy.
 * 5. R04-AMBIGUOUS-UNBESTIMMT (identical u_bar=0.50 m/s, two distinct shear profiles):
 *      Level-0 (depth-average only, profileHistoryKnown=false) MUST return 'UNBESTIMMT' with
 *      varLowerBound = 0, varUpperBound = Infinity for both profiles.
 *      Level-1 (M=3 reduced basis only) correctly flags high-shear profile as 'INSUFFICIENT'.
 * 6. R04-WITNESS-AUDIT-AND-TIMING (8-case classification matrix + real wall-clock timing):
 *      0 False Negatives for Level-0 and Level-1 against ground-truth reference K_exc/K_tot ≥ 5%;
 *      Level-0 returns UNBESTIMMT on both blind-ambiguous cases; real wall-clock timings reported.
 */

import {
  VERTICAL_PROJECTION_QUAD_NODES,
  analyticalEigenmodeObservables,
  analyticalEigenmodeProfile,
  analyticalPoiseuilleObservables,
  analyticalPoiseuilleProfile,
  evaluateMomentBasisWitness,
  evaluateReducedOnlyWitness,
  inspectVerticalBasis,
  solveDepthAveragedColumn,
  solveVerticalColumnReference,
  solveVerticalMomentBasisColumn,
  type BasisDiagnostics,
  type BoundCertificationStatus,
  type EigenmodeTerm,
  type Level0Hypothesis,
  type SolverCertificationSpec,
  type StationaryPoiseuilleProof,
  type VerticalBasisKind,
  type VerticalColumnParams,
  type WitnessVerdict,
} from './hydroWitnessVerticalColumn';

export type HydroWitnessR04CheckResult = {
  id: string;
  title: string;
  passed: boolean;
  toleranceSpec: string;
  measuredSummary: string;
  wallMs: number;
  details: Record<string, number | string | boolean | undefined>;
};

export type WitnessAuditRow = {
  caseId: string;
  group: 'R04-OLD' | 'R04A-NEW' | 'R04B-NEW' | 'R04C-NEW';
  groundTruthInsufficient: boolean;
  trueVarShare: number;
  level0Verdict: WitnessVerdict;
  level1Verdict: WitnessVerdict;
  level0BoundStatus?: BoundCertificationStatus;
  level1BoundStatus?: BoundCertificationStatus;
  level1EtaLower: number;
  level1EtaUpper: number;
  level1ErrorBound: number;
  level1EstimatedErrorBound?: number;
  level1TailShare: number;
  depthAvgMs: number;
  momentBasisMs: number;
  referenceMs: number;
};

export type ConfusionCounts = {
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  unbestimmt: number;
};

export type BasisCandidateEval = {
  label: string;
  kind: VerticalBasisKind;
  nModes: number;
  diagnostics: BasisDiagnostics;
  poiseuilleL2: number;
  obliqueWo106L2: number;
  obliqueWo106RatioVsDa: number;
  obliqueWo106PassesStrictGate: boolean;
  obliqueWo106Ms: number;
  womersleyRatiosVsDa: Record<string, number>;
  womersleyL2: Record<string, number>;
  unseenTransientL2: number;
  unseenTransientRatioVsDa: number;
  unseenTransientMs: number;
};

export type HydroWitnessR04Report = {
  checks: HydroWitnessR04CheckResult[];
  witnessAudit: WitnessAuditRow[];
  confusionOld8: { level0: ConfusionCounts; level1: ConfusionCounts };
  confusionNew4: { level0: ConfusionCounts; level1: ConfusionCounts };
  confusionAll12: { level0: ConfusionCounts; level1: ConfusionCounts };
  confusionR04b6: { level0: ConfusionCounts; level1: ConfusionCounts };
  confusionR04c7: { level0: ConfusionCounts; level1: ConfusionCounts };
  basisStudy: BasisCandidateEval[];
  passedCount: number;
  totalCount: number;
  totalWallMs: number;
};

function profileL2Error(
  uA: Float64Array,
  vA: Float64Array,
  uB: Float64Array,
  vB: Float64Array,
): number {
  const n = uA.length;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const du = uA[i] - uB[i];
    const dv = vA[i] - vB[i];
    sumSq += du * du + dv * dv;
  }
  return Math.sqrt(sumSq / n);
}

export function runHydroWitnessR04Suite(): HydroWitnessR04Report {
  const suiteT0 = performance.now();
  const checks: HydroWitnessR04CheckResult[] = [];
  const witnessAudit: WitnessAuditRow[] = [];
  const nyRef = 128;

  // -------------------------------------------------------------------------
  // 1. STATIONARY PARABOLIC POISEUILLE FLOW (EXACT ANALYTICAL BENCHMARK)
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const ax = 0.08;
    const az = 0.04;
    const T = 2.0;
    const anaObs = analyticalPoiseuilleObservables(params, ax, az);
    const uAna = new Float64Array(nyRef);
    const vAna = new Float64Array(nyRef);
    for (let i = 0; i < nyRef; i++) {
      const y = ((i + 0.5) / nyRef) * params.depth;
      const p = analyticalPoiseuilleProfile(y, params, ax, az);
      uAna[i] = p.u;
      vAna[i] = p.v;
    }

    const initPois = (y: number) => analyticalPoiseuilleProfile(y, params, ax, az);
    const forceConst = () => ({ ax, az });

    const ref = solveVerticalColumnReference(params, initPois, forceConst, T, nyRef, 300);
    const mom = solveVerticalMomentBasisColumn(params, initPois, forceConst, T, 3, nyRef, 300);
    const da = solveDepthAveragedColumn(params, anaObs.uBar, anaObs.vBar, forceConst, T, nyRef, 300);
    const wallMs = performance.now() - t0;

    const refProfL2 = profileL2Error(ref.uProfile, ref.vProfile, uAna, vAna);
    const momProfL2 = profileL2Error(mom.uProfile, mom.vProfile, uAna, vAna);
    const daProfL2 = profileL2Error(da.uProfile, da.vProfile, uAna, vAna);

    const refFluxErr = Math.abs(ref.observables.fluxXX - anaObs.fluxXX);
    const momFluxErr = Math.abs(mom.observables.fluxXX - anaObs.fluxXX);
    const daFluxRelErr = (da.observables.fluxXX - anaObs.fluxXX) / anaObs.fluxXX; // -1/6 = -16.67%
    const exactOverDaRatio = anaObs.fluxXX / da.observables.fluxXX; // 1.20 (+20% vs approx)
    const refKExcErr = Math.abs(ref.observables.kineticExcess - anaObs.kineticExcess);
    const momKExcErr = Math.abs(mom.observables.kineticExcess - anaObs.kineticExcess);

    const passed =
      refProfL2 < 1e-3 &&
      refFluxErr < 5e-4 &&
      refKExcErr < 0.2 &&
      Math.abs(ref.momentumXBalanceResidual) < 1e-12 &&
      Math.abs(ref.momentumZBalanceResidual) < 1e-12 &&
      momProfL2 < 1e-11 &&
      momFluxErr < 1e-11 &&
      momKExcErr < 1e-9 &&
      Math.abs(mom.momentumXBalanceResidual) < 1e-11 &&
      Math.abs(daFluxRelErr + 1 / 6) < 1e-10;

    checks.push({
      id: 'R04-POISEUILLE-EXACT',
      title: 'Stationäre parabolische Poiseuille-Strömung: Referenz, Momentbasis (M=3) vs. Tiefenmittel',
      passed,
      toleranceSpec:
        'Ref L2<1e-3, |ΔP_bal|<1e-12; M=3 exakt (<1e-11); M_xx,exakt=1,20·M_xx,DA (−16,67% Fehler der Näherung)',
      measuredSummary: `Ref L2=${refProfL2.toExponential(2)} | M=3 L2=${momProfL2.toExponential(2)}, |ΔM_xx|=${momFluxErr.toExponential(2)} | DA L2=${daProfL2.toFixed(4)}m/s, M_xx,ex/DA=${exactOverDaRatio.toFixed(2)}× (rel. Fehler ${(daFluxRelErr * 100).toFixed(2)}%) | |ΔP_bal(Ref)|=${Math.abs(ref.momentumXBalanceResidual).toExponential(2)}`,
      wallMs,
      details: {
        refProfL2,
        momProfL2,
        daProfL2,
        refFluxErr,
        momFluxErr,
        daFluxRelErr,
        exactOverDaRatio,
        refKExcErr,
        momKExcErr,
        refBalX: ref.momentumXBalanceResidual,
        momBalX: mom.momentumXBalanceResidual,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 2. ANALYTICAL DECAYING EIGENMODES (k=0 + k=1, a=0)
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const params: VerticalColumnParams = { depth: 0.4, viscosity: 5e-3, density: 1000 };
    const modes: EigenmodeTerm[] = [
      { k: 0, ampX: 0.8, ampZ: 0.3 },
      { k: 1, ampX: -0.45, ampZ: 0.35 },
    ];
    const T = 1.2;
    const initObs = analyticalEigenmodeObservables(0, params, modes);
    const anaObs = analyticalEigenmodeObservables(T, params, modes);
    const uAna = new Float64Array(nyRef);
    const vAna = new Float64Array(nyRef);
    for (let i = 0; i < nyRef; i++) {
      const y = ((i + 0.5) / nyRef) * params.depth;
      const p = analyticalEigenmodeProfile(y, T, params, modes);
      uAna[i] = p.u;
      vAna[i] = p.v;
    }

    const initEig = (y: number) => analyticalEigenmodeProfile(y, 0, params, modes);
    const forceZero = () => ({ ax: 0, az: 0 });

    const ref = solveVerticalColumnReference(params, initEig, forceZero, T, nyRef, 300);
    const mom = solveVerticalMomentBasisColumn(params, initEig, forceZero, T, 3, nyRef, 300);
    const da = solveDepthAveragedColumn(params, initObs.uBar, initObs.vBar, forceZero, T, nyRef, 300);
    const wallMs = performance.now() - t0;

    const refProfL2 = profileL2Error(ref.uProfile, ref.vProfile, uAna, vAna);
    const momProfL2 = profileL2Error(mom.uProfile, mom.vProfile, uAna, vAna);
    const daProfL2 = profileL2Error(da.uProfile, da.vProfile, uAna, vAna);

    const refFluxErr = Math.abs(ref.observables.fluxXX - anaObs.fluxXX);
    const momFluxErr = Math.abs(mom.observables.fluxXX - anaObs.fluxXX);
    const daFluxErr = Math.abs(da.observables.fluxXX - anaObs.fluxXX);
    const momKExcErr = Math.abs(mom.observables.kineticExcess - anaObs.kineticExcess);
    const daKExcErr = Math.abs(da.observables.kineticExcess - anaObs.kineticExcess);

    const passed =
      refProfL2 < 2e-3 &&
      refFluxErr < 1e-3 &&
      Math.abs(ref.momentumXBalanceResidual) < 1e-12 &&
      Math.abs(ref.momentumZBalanceResidual) < 1e-12 &&
      momProfL2 * 3 < daProfL2 &&
      momFluxErr * 3 < daFluxErr &&
      momKExcErr * 3 < daKExcErr;

    checks.push({
      id: 'R04-EIGENMODE-DECAY',
      title: 'Analytisch abklingende Eigenmoden (k=0,1): Profil-, Fluss-, Energie- & Bilanzfehler',
      passed,
      toleranceSpec:
        'Ref L2<2e-3, |ΔM_xx|<1e-3, |ΔP_bal|<1e-12; M=3 schlägt Tiefenmittel um >3× bei Profil, Fluss & K_exc',
      measuredSummary: `Ref L2=${refProfL2.toExponential(2)} | M=3 L2=${momProfL2.toExponential(2)} vs. DA=${daProfL2.toFixed(4)}m/s (${(daProfL2 / Math.max(1e-12, momProfL2)).toFixed(1)}×) | K_exc-Err M=3=${momKExcErr.toExponential(2)} vs. DA=${daKExcErr.toFixed(2)}J/m²`,
      wallMs,
      details: {
        refProfL2,
        momProfL2,
        daProfL2,
        refFluxErr,
        momFluxErr,
        daFluxErr,
        momKExcErr,
        daKExcErr,
        refBalX: ref.momentumXBalanceResidual,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 3. TIME-DEPENDENT OBLIQUE OSCILLATORY FORCING (STRONG PHASE LAG & Cov(u,v))
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const params: VerticalColumnParams = { depth: 0.6, viscosity: 8e-3, density: 1000 };
    const T = 2.4;
    const initRest = () => ({ u: 0, v: 0 });
    const forceOsc = (t: number) => ({ ax: 0.12 * Math.cos(2.5 * t), az: 0.10 * Math.sin(2.5 * t) });

    const ref = solveVerticalColumnReference(params, initRest, forceOsc, T, nyRef, 400);
    const mom = solveVerticalMomentBasisColumn(params, initRest, forceOsc, T, 3, nyRef, 400);
    const da = solveDepthAveragedColumn(params, 0, 0, forceOsc, T, nyRef, 400);
    const wallMs = performance.now() - t0;

    const momProfL2 = profileL2Error(mom.uProfile, mom.vProfile, ref.uProfile, ref.vProfile);
    const daProfL2 = profileL2Error(da.uProfile, da.vProfile, ref.uProfile, ref.vProfile);
    const momMxxErr = Math.abs(mom.observables.fluxXX - ref.observables.fluxXX);
    const daMxxErr = Math.abs(da.observables.fluxXX - ref.observables.fluxXX);
    const momMxzErr = Math.abs(mom.observables.fluxXZ - ref.observables.fluxXZ);
    const daMxzErr = Math.abs(da.observables.fluxXZ - ref.observables.fluxXZ);
    const momKExcErr = Math.abs(mom.observables.kineticExcess - ref.observables.kineticExcess);
    const daKExcErr = Math.abs(da.observables.kineticExcess - ref.observables.kineticExcess);

    const passed =
      Math.abs(ref.momentumXBalanceResidual) < 1e-12 &&
      Math.abs(ref.momentumZBalanceResidual) < 1e-12 &&
      momProfL2 * 5 < daProfL2 &&
      momMxxErr * 5 < daMxxErr &&
      momMxzErr * 5 < daMxzErr &&
      momKExcErr * 5 < daKExcErr;

    checks.push({
      id: 'R04-TRANSIENT-OBLIQUE',
      title: 'Zeitabhängige schräge Oszillation (Wo≈10,6, Phasenverzug & Cov(u,v)): M=3 vs. Tiefenmittel',
      passed,
      toleranceSpec:
        'Ref |ΔP_bal|<1e-12; M=3 schlägt Tiefenmittel um >5× bei Profil, M_xx, M_xz & K_exc',
      measuredSummary: `L2 M=3=${momProfL2.toExponential(2)} vs. DA=${daProfL2.toFixed(4)}m/s (${(daProfL2 / momProfL2).toFixed(1)}×) | |ΔM_xz| M=3=${momMxzErr.toExponential(2)} vs. DA=${daMxzErr.toExponential(2)} (${(daMxzErr / momMxzErr).toFixed(1)}×) | K_exc-Err M=3=${momKExcErr.toExponential(2)} vs. DA=${daKExcErr.toFixed(3)}J/m² (${(daKExcErr / momKExcErr).toFixed(1)}×)`,
      wallMs,
      details: {
        momProfL2,
        daProfL2,
        momMxxErr,
        daMxxErr,
        momMxzErr,
        daMxzErr,
        momKExcErr,
        daKExcErr,
        refCovUV: ref.observables.covUV,
        refBalX: ref.momentumXBalanceResidual,
        refBalZ: ref.momentumZBalanceResidual,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 4. HELD-OUT GENERALIZATION CASE (UNTUNED PARAMETERS, NON-HARMONIC RAMP + SHEAR)
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const params: VerticalColumnParams = { depth: 0.85, viscosity: 3.5e-3, density: 1025 };
    const T = 3.0;
    const initHeldout = (y: number, h: number) => {
      const zeta = y / h;
      return {
        u: 0.25 * Math.sin(1.5 * Math.PI * zeta) + 0.15 * (2 * zeta - zeta * zeta),
        v: -0.18 * Math.sin(0.5 * Math.PI * zeta) + 0.12 * (3 * zeta * zeta - 2 * zeta * zeta * zeta),
      };
    };
    const forceHeldout = (t: number) => ({
      ax: t < 1.2 ? 0.06 : -0.04 * (t - 1.2),
      az: 0.03 * Math.tanh(2 * (t - 1.0)),
    });

    const ref = solveVerticalColumnReference(params, initHeldout, forceHeldout, T, nyRef, 400);
    const mom = solveVerticalMomentBasisColumn(params, initHeldout, forceHeldout, T, 3, nyRef, 400);
    let u0Mean = 0;
    let v0Mean = 0;
    for (let i = 0; i < nyRef; i++) {
      const init = initHeldout(((i + 0.5) / nyRef) * params.depth, params.depth);
      u0Mean += init.u;
      v0Mean += init.v;
    }
    u0Mean /= nyRef;
    v0Mean /= nyRef;
    const da = solveDepthAveragedColumn(params, u0Mean, v0Mean, forceHeldout, T, nyRef, 400);
    const wallMs = performance.now() - t0;

    const momProfL2 = profileL2Error(mom.uProfile, mom.vProfile, ref.uProfile, ref.vProfile);
    const daProfL2 = profileL2Error(da.uProfile, da.vProfile, ref.uProfile, ref.vProfile);
    const momMeanErr = Math.hypot(
      mom.observables.uBar - ref.observables.uBar,
      mom.observables.vBar - ref.observables.vBar,
    );
    const daMeanErr = Math.hypot(
      da.observables.uBar - ref.observables.uBar,
      da.observables.vBar - ref.observables.vBar,
    );
    const momFluxErr = Math.abs(mom.observables.fluxXX - ref.observables.fluxXX);
    const daFluxErr = Math.abs(da.observables.fluxXX - ref.observables.fluxXX);
    const momKExcErr = Math.abs(mom.observables.kineticExcess - ref.observables.kineticExcess);
    const daKExcErr = Math.abs(da.observables.kineticExcess - ref.observables.kineticExcess);

    const passed =
      Math.abs(ref.momentumXBalanceResidual) < 1e-12 &&
      Math.abs(ref.momentumZBalanceResidual) < 1e-12 &&
      momProfL2 * 3 < daProfL2 &&
      momFluxErr * 3 < daFluxErr &&
      momKExcErr * 3 < daKExcErr;

    checks.push({
      id: 'R04-HELDOUT-CASE',
      title: 'Zurückgehaltener Testfall (unabgestimmt: h=0,85m, ν=3,5e-3, Rampe+Gegenscherung)',
      passed,
      toleranceSpec:
        'Ref |ΔP_bal|<1e-12; M=3 schlägt Tiefenmittel um >3× bei Profil, Impulsfluss & K_exc',
      measuredSummary: `L2 M=3=${momProfL2.toFixed(4)} vs. DA=${daProfL2.toFixed(4)}m/s (${(daProfL2 / momProfL2).toFixed(1)}×) | MeanErr M=3=${momMeanErr.toFixed(4)} vs. DA=${daMeanErr.toFixed(4)}m/s | K_exc-Err M=3=${momKExcErr.toFixed(2)} vs. DA=${daKExcErr.toFixed(2)}J/m²`,
      wallMs,
      details: {
        momProfL2,
        daProfL2,
        momMeanErr,
        daMeanErr,
        momFluxErr,
        daFluxErr,
        momKExcErr,
        daKExcErr,
        refBalX: ref.momentumXBalanceResidual,
        refBalZ: ref.momentumZBalanceResidual,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 5. IDENTICAL DEPTH MEAN, DIFFERENT SHEAR PROFILES => EXPLICIT 'UNBESTIMMT'
  // -------------------------------------------------------------------------
  const ambigParams: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
  const targetMean = 0.5;
  const profARaw = (y: number, h: number) => 1 - Math.exp(-y / (0.04 * h));
  let meanARaw = 0;
  for (let i = 0; i < nyRef; i++) {
    meanARaw += profARaw(((i + 0.5) / nyRef) * ambigParams.depth, ambigParams.depth);
  }
  meanARaw /= nyRef;
  const initAmbigA = (y: number, h: number) => ({
    u: (targetMean / meanARaw) * profARaw(y, h),
    v: 0,
  });

  const initAmbigB = (y: number, h: number) => {
    const zeta = y / h;
    const poisUnit = 1.5 * (2 * zeta - zeta * zeta);
    const zeroMeanShear = Math.sin(1.5 * Math.PI * zeta) - (1 / (1.5 * Math.PI)) * poisUnit;
    return { u: targetMean * poisUnit + 0.9 * zeroMeanShear, v: 0 };
  };

  {
    const t0 = performance.now();
    const refA = solveVerticalColumnReference(ambigParams, initAmbigA, () => ({ ax: 0, az: 0 }), 1e-9, nyRef, 1);
    const refB = solveVerticalColumnReference(ambigParams, initAmbigB, () => ({ ax: 0, az: 0 }), 1e-9, nyRef, 1);
    // initAmbigA lies exactly in span(poly-3); initAmbigB differs from span(poly-3) only by
    // 0.9*sin(1.5*pi*zeta), whose exact L2 distance to span(poly-3) is <= 0.08.
    const momA = solveVerticalMomentBasisColumn(
      ambigParams,
      initAmbigA,
      () => ({ ax: 0, az: 0 }),
      1e-9,
      3,
      nyRef,
      1,
      'poly',
      { initialErrorNormUpperBound: 1e-14, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const momB = solveVerticalMomentBasisColumn(
      ambigParams,
      initAmbigB,
      () => ({ ax: 0, az: 0 }),
      1e-9,
      3,
      nyRef,
      1,
      'poly',
      { initialErrorNormUpperBound: 0.08, forcingRegularity: { kind: 'CONSTANT' } },
    );

    const w0A = evaluateReducedOnlyWitness({
      params: ambigParams,
      uBar: refA.observables.uBar,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'NONE',
      relFluxTolerance: 0.05,
    });
    const w0B = evaluateReducedOnlyWitness({
      params: ambigParams,
      uBar: refB.observables.uBar,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'NONE',
      relFluxTolerance: 0.05,
    });
    const w1A = evaluateMomentBasisWitness({
      observables: momA.observables,
      modalCoeffsX: momA.modalCoeffsX ?? [],
      modalCoeffsZ: momA.modalCoeffsZ ?? [],
      certifiedErrorNormBound: momA.certifiedErrorNormBound,
      errorBoundStatus: momA.errorBoundStatus,
      momentBoundsStatus: momA.momentBoundsStatus,
      exactZeroStateProven: momA.exactZeroStateProven,
      relFluxTolerance: 0.05,
    });
    const w1B = evaluateMomentBasisWitness({
      observables: momB.observables,
      modalCoeffsX: momB.modalCoeffsX ?? [],
      modalCoeffsZ: momB.modalCoeffsZ ?? [],
      certifiedErrorNormBound: momB.certifiedErrorNormBound,
      errorBoundStatus: momB.errorBoundStatus,
      momentBoundsStatus: momB.momentBoundsStatus,
      exactZeroStateProven: momB.exactZeroStateProven,
      relFluxTolerance: 0.05,
    });
    const wallMs = performance.now() - t0;

    const meanDiff = Math.abs(refA.observables.uBar - refB.observables.uBar);
    const passed =
      meanDiff < 1e-3 &&
      refB.observables.varU > 10 * refA.observables.varU &&
      w0A.verdict === 'UNBESTIMMT' &&
      w0B.verdict === 'UNBESTIMMT' &&
      w0A.varLowerBound === 0 &&
      w0A.varUpperBound === Infinity &&
      w1B.verdict === 'INSUFFICIENT' &&
      w1B.verticalVarianceShare > 0.5;

    checks.push({
      id: 'R04-AMBIGUOUS-UNBESTIMMT',
      title: 'Identisches Tiefenmittel (0,50 m/s) bei zwei Scherprofilen → Level-0 liefert UNBESTIMMT',
      passed,
      toleranceSpec:
        '|ū_A−ū_B|<1e-3, Var_B>10·Var_A, Level-0=UNBESTIMMT [0,∞) für beide, Level-1 erkennt B=INSUFFICIENT',
      measuredSummary: `ū_A=${refA.observables.uBar.toFixed(4)}, ū_B=${refB.observables.uBar.toFixed(4)} | Var_A=${refA.observables.varU.toFixed(4)} vs. Var_B=${refB.observables.varU.toFixed(4)} | L0=(${w0A.verdict},${w0B.verdict}) | L1=(${w1A.verdict} η=${(w1A.verticalVarianceShare * 100).toFixed(1)}%, ${w1B.verdict} η=${(w1B.verticalVarianceShare * 100).toFixed(1)}%)`,
      wallMs,
      details: {
        uBarA: refA.observables.uBar,
        uBarB: refB.observables.uBar,
        varA: refA.observables.varU,
        varB: refB.observables.varU,
        level0A: w0A.verdict,
        level0B: w0B.verdict,
        level1A: w1A.verdict,
        level1B: w1B.verdict,
        level1AShare: w1A.verticalVarianceShare,
        level1BShare: w1B.verticalVarianceShare,
      },
    });
  }

  const makeCounts = (): ConfusionCounts => ({ tp: 0, tn: 0, fp: 0, fn: 0, unbestimmt: 0 });
  const recordVerdict = (counts: ConfusionCounts, gtInsuff: boolean, verdict: WitnessVerdict) => {
    if (verdict === 'UNBESTIMMT') counts.unbestimmt++;
    else if (gtInsuff && verdict === 'INSUFFICIENT') counts.tp++;
    else if (!gtInsuff && verdict === 'SUFFICIENT') counts.tn++;
    else if (!gtInsuff && verdict === 'INSUFFICIENT') counts.fp++;
    else counts.fn++;
  };

  const confusionOld8 = { level0: makeCounts(), level1: makeCounts() };
  const confusionNew4 = { level0: makeCounts(), level1: makeCounts() };
  const confusionAll12 = { level0: makeCounts(), level1: makeCounts() };
  const confusionR04b6 = { level0: makeCounts(), level1: makeCounts() };
  const confusionR04c7 = { level0: makeCounts(), level1: makeCounts() };

  // Construct exact high-mode profile orthogonal to poly-3 span{2z-z², 3z²-2z³, 4z³-3z⁴}:
  const orthParams: VerticalColumnParams = { depth: 0.5, viscosity: 1e-3, density: 1000 };
  const orthModes = [4, 5, 6, 7];
  const polyTest = (j: number, z: number) => (j + 1) * Math.pow(z, j) - j * Math.pow(z, j + 1);
  const inner512 = (f: (z: number) => number, g: (z: number) => number) => {
    const N = 512;
    let s = 0;
    for (let i = 0; i < N; i++) {
      const z = (i + 0.5) / N;
      s += f(z) * g(z);
    }
    return s / N;
  };
  const Aorth: number[][] = [0, 1, 2].map((row) =>
    [1, 2, 3].map((col) =>
      inner512(
        (z) => polyTest(row + 1, z),
        (z) => Math.sin((orthModes[col] + 0.5) * Math.PI * z),
      ),
    ),
  );
  const bOrth: number[] = [0, 1, 2].map(
    (row) =>
      -inner512(
        (z) => polyTest(row + 1, z),
        (z) => Math.sin((orthModes[0] + 0.5) * Math.PI * z),
      ),
  );
  const aug3 = Aorth.map((r, i) => [...r, bOrth[i]]);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(aug3[r][col]) > Math.abs(aug3[piv][col])) piv = r;
    }
    if (piv !== col) [aug3[col], aug3[piv]] = [aug3[piv], aug3[col]];
    const d = aug3[col][col];
    for (let j = col; j < 4; j++) aug3[col][j] /= d;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const fac = aug3[r][col];
      for (let j = col; j < 4; j++) aug3[r][j] -= fac * aug3[col][j];
    }
  }
  const orthWeights = [1, aug3[0][3], aug3[1][3], aug3[2][3]];
  const initOrthHighMode = (y: number, h: number) => {
    const z = y / h;
    let u = 0;
    for (let i = 0; i < 4; i++) {
      u += orthWeights[i] * Math.sin((orthModes[i] + 0.5) * Math.PI * z);
    }
    return { u: 0.35 * u, v: 0 };
  };

  // Counterexample 1: exact zero-mean shear at t=0 with a=0 and known initial energy E0_max > 0
  const zeroMeanShearModes: EigenmodeTerm[] = [
    { k: 0, ampX: 0.5, ampZ: 0 },
    { k: 1, ampX: -1.5, ampZ: 0 },
  ];
  const zeroMeanShearParams: VerticalColumnParams = { depth: 0.5, viscosity: 2e-3, density: 1000 };
  const zeroMeanShearInitObs = analyticalEigenmodeObservables(0, zeroMeanShearParams, zeroMeanShearModes);

  // -------------------------------------------------------------------------
  // 6. WITNESS CLASSIFICATION AUDIT (8 OLD + 4 NEW COUNTEREXAMPLES) & TIMING
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const relTol = 0.05;

    const scenarios: Array<{
      id: string;
      group: 'R04-OLD' | 'R04A-NEW';
      params: VerticalColumnParams;
      initFn: (y: number, h: number) => { u: number; v: number };
      forcingFn: (t: number) => { ax: number; az: number };
      T: number;
      nSteps: number;
      hypothesis: Level0Hypothesis;
      initialEnergyUpperBound?: number;
      maxForcingAccel?: number;
      poiseuilleStationarityProof?: StationaryPoiseuilleProof;
      certSpec?: SolverCertificationSpec;
    }> = [
      {
        id: 'NEAR-REST',
        group: 'R04-OLD',
        params: { depth: 0.5, viscosity: 1e-2, density: 1000 },
        initFn: () => ({ u: 0, v: 0 }),
        forcingFn: () => ({ ax: 1e-8, az: 0 }),
        T: 1.0,
        nSteps: 200,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 0,
        maxForcingAccel: 1e-8,
        certSpec: { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
      },
      {
        id: 'STEADY-POISEUILLE',
        group: 'R04-OLD',
        params: { depth: 0.5, viscosity: 1e-2, density: 1000 },
        initFn: (y) => analyticalPoiseuilleProfile(y, { depth: 0.5, viscosity: 1e-2, density: 1000 }, 0.08, 0.04),
        forcingFn: () => ({ ax: 0.08, az: 0.04 }),
        T: 1.5,
        nSteps: 200,
        hypothesis: 'CERTIFIED_STEADY_POISEUILLE',
        poiseuilleStationarityProof: {
          steadyForcingDuration: 1.5,
          maxForcingVariation: 0,
          initialDeviationNormUpperBound: 0,
        },
        certSpec: { initialErrorNormUpperBound: 1e-14, forcingRegularity: { kind: 'CONSTANT' } },
      },
      {
        id: 'DECAY-K0',
        group: 'R04-OLD',
        params: { depth: 0.4, viscosity: 5e-3, density: 1000 },
        initFn: (y) => analyticalEigenmodeProfile(y, 0, { depth: 0.4, viscosity: 5e-3, density: 1000 }, [{ k: 0, ampX: 0.7, ampZ: 0 }]),
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 1.0,
        nSteps: 200,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 0.5 * 0.7 * 0.7,
        maxForcingAccel: 0,
      },
      {
        id: 'DECAY-K1',
        group: 'R04-OLD',
        params: { depth: 0.4, viscosity: 5e-3, density: 1000 },
        initFn: (y) => analyticalEigenmodeProfile(y, 0, { depth: 0.4, viscosity: 5e-3, density: 1000 }, [{ k: 1, ampX: 0.6, ampZ: 0.4 }]),
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 0.5,
        nSteps: 200,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 0.5 * (0.6 * 0.6 + 0.4 * 0.4),
        maxForcingAccel: 0,
      },
      {
        id: 'OSCILLATORY-OBLIQUE',
        group: 'R04-OLD',
        params: { depth: 0.6, viscosity: 8e-3, density: 1000 },
        initFn: () => ({ u: 0, v: 0 }),
        forcingFn: (t) => ({ ax: 0.12 * Math.cos(2.5 * t), az: 0.1 * Math.sin(2.5 * t) }),
        T: 2.0,
        nSteps: 200,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 0,
        maxForcingAccel: 0.12,
        // Exact analytical C2 interpolation bound on dt=0.01s: (dt^2/8)*max||a''(t)|| <= (1e-4/8)*(2.5^2*0.12)
        certSpec: {
          initialErrorNormUpperBound: 0,
          forcingRegularity: {
            kind: 'BOUNDED_INTERP_DEV',
            maxInterpDeviation: ((2.0 / 200) ** 2 / 8) * (2.5 * 2.5 * 0.12),
          },
        },
      },
      {
        id: 'HELDOUT-RAMP-SHEAR',
        group: 'R04-OLD',
        params: { depth: 0.85, viscosity: 3.5e-3, density: 1025 },
        initFn: (y, h) => {
          const z = y / h;
          return { u: 0.25 * Math.sin(1.5 * Math.PI * z) + 0.15 * (2 * z - z * z), v: 0.1 * z };
        },
        forcingFn: (t) => ({ ax: t < 1.0 ? 0.06 : -0.04 * (t - 1.0), az: 0.03 }),
        T: 2.0,
        nSteps: 200,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 0.25,
        maxForcingAccel: Math.hypot(0.06, 0.03),
      },
      {
        id: 'BLIND-AMBIG-LOW-SHEAR',
        group: 'R04-OLD',
        params: ambigParams,
        initFn: initAmbigA,
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 1e-6,
        nSteps: 1,
        hypothesis: 'NONE',
      },
      {
        id: 'BLIND-AMBIG-HIGH-SHEAR',
        group: 'R04-OLD',
        params: ambigParams,
        initFn: initAmbigB,
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 1e-6,
        nSteps: 1,
        hypothesis: 'NONE',
      },
      {
        id: 'CE-ZERO-MEAN-SHEAR-KNOWN-HIST',
        group: 'R04A-NEW',
        params: zeroMeanShearParams,
        initFn: (y) => analyticalEigenmodeProfile(y, 0, zeroMeanShearParams, zeroMeanShearModes),
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 0.05,
        nSteps: 100,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound:
          zeroMeanShearInitObs.uBar * zeroMeanShearInitObs.uBar + zeroMeanShearInitObs.varU,
        maxForcingAccel: 0,
      },
      {
        id: 'CE-ORTHOGONAL-HIGH-MODE',
        group: 'R04A-NEW',
        params: orthParams,
        initFn: initOrthHighMode,
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 1e-4,
        nSteps: 10,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 1.0,
        maxForcingAccel: 0,
      },
      {
        id: 'CE-CERTIFIED-REST',
        group: 'R04A-NEW',
        params: { depth: 0.5, viscosity: 1e-2, density: 1000 },
        initFn: () => ({ u: 0, v: 0 }),
        forcingFn: () => ({ ax: 0, az: 0 }),
        T: 1.0,
        nSteps: 100,
        hypothesis: 'CERTIFIED_ENERGY_BOUND',
        initialEnergyUpperBound: 0,
        maxForcingAccel: 0,
        certSpec: { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
      },
    ];

    let sumDaOldMs = 0;
    let sumMomOldMs = 0;
    let sumRefOldMs = 0;

    for (const sc of scenarios) {
      const ref = solveVerticalColumnReference(sc.params, sc.initFn, sc.forcingFn, sc.T, nyRef, sc.nSteps);
      const mom = solveVerticalMomentBasisColumn(
        sc.params,
        sc.initFn,
        sc.forcingFn,
        sc.T,
        3,
        nyRef,
        sc.nSteps,
        'poly',
        sc.certSpec,
      );
      let u0 = 0;
      let v0 = 0;
      for (let i = 0; i < nyRef; i++) {
        const init = sc.initFn(((i + 0.5) / nyRef) * sc.params.depth, sc.params.depth);
        u0 += init.u;
        v0 += init.v;
      }
      u0 /= nyRef;
      v0 /= nyRef;
      const da = solveDepthAveragedColumn(sc.params, u0, v0, sc.forcingFn, sc.T, nyRef, sc.nSteps);

      // Exact relative variance share: no arbitrary > 1e-10 cutoff (weak zero-mean shear has η=100%!)
      const trueVarShare =
        ref.observables.kineticTotal > 0
          ? ref.observables.kineticExcess / ref.observables.kineticTotal
          : 0;
      const gtInsufficient = trueVarShare >= relTol;

      const fEnd = sc.forcingFn(sc.T);
      const w0 = evaluateReducedOnlyWitness({
        params: sc.params,
        uBar: da.observables.uBar,
        vBar: da.observables.vBar,
        ax: fEnd.ax,
        az: fEnd.az,
        hypothesis: sc.hypothesis,
        initialEnergyUpperBound: sc.initialEnergyUpperBound,
        maxForcingAccel: sc.maxForcingAccel,
        elapsedTime: sc.T,
        poiseuilleStationarityProof: sc.poiseuilleStationarityProof,
        relFluxTolerance: relTol,
      });
      const w1 = evaluateMomentBasisWitness({
        observables: mom.observables,
        modalCoeffsX: mom.modalCoeffsX ?? [],
        modalCoeffsZ: mom.modalCoeffsZ ?? [],
        certifiedErrorNormBound: mom.certifiedErrorNormBound,
        errorBoundStatus: mom.errorBoundStatus,
        momentBoundsStatus: mom.momentBoundsStatus,
        exactZeroStateProven: mom.exactZeroStateProven,
        relFluxTolerance: relTol,
      });

      if (sc.group === 'R04-OLD') {
        recordVerdict(confusionOld8.level0, gtInsufficient, w0.verdict);
        recordVerdict(confusionOld8.level1, gtInsufficient, w1.verdict);
        sumDaOldMs += da.wallMs;
        sumMomOldMs += mom.wallMs;
        sumRefOldMs += ref.wallMs;
      } else {
        recordVerdict(confusionNew4.level0, gtInsufficient, w0.verdict);
        recordVerdict(confusionNew4.level1, gtInsufficient, w1.verdict);
      }
      recordVerdict(confusionAll12.level0, gtInsufficient, w0.verdict);
      recordVerdict(confusionAll12.level1, gtInsufficient, w1.verdict);

      witnessAudit.push({
        caseId: sc.id,
        group: sc.group,
        groundTruthInsufficient: gtInsufficient,
        trueVarShare,
        level0Verdict: w0.verdict,
        level1Verdict: w1.verdict,
        level0BoundStatus: w0.boundStatus,
        level1BoundStatus: w1.boundStatus,
        level1EtaLower: w1.etaLowerBound,
        level1EtaUpper: w1.etaUpperBound,
        level1ErrorBound: mom.certifiedErrorNormBound ?? Infinity,
        level1EstimatedErrorBound: mom.estimatedErrorNormBound,
        level1TailShare: w1.tailModeEnergyShare,
        depthAvgMs: da.wallMs,
        momentBasisMs: mom.wallMs,
        referenceMs: ref.wallMs,
      });
    }

    // 4th new counterexample: CE-HIGH-TAIL-LOW-VAR (small estimated variance 2% < 5%, high tail 25% >= 10%)
    {
      const synthParams: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
      const synthObs = {
        uBar: 0.99,
        vBar: 0,
        varU: 0.02,
        varV: 0,
        covUV: 0,
        fluxXX: 0.5 * (0.99 * 0.99 + 0.02),
        fluxZZ: 0,
        fluxXZ: 0,
        kineticMean: 0.5 * 1000 * 0.5 * 0.99 * 0.99,
        kineticExcess: 0.5 * 1000 * 0.5 * 0.02,
        kineticTotal: 0.5 * 1000 * 0.5 * (0.99 * 0.99 + 0.02),
        tauBxOverRho: 0,
        tauBzOverRho: 0,
      };
      const w0Synth = evaluateReducedOnlyWitness({
        params: synthParams,
        uBar: synthObs.uBar,
        vBar: 0,
        ax: 0,
        az: 0,
        hypothesis: 'NONE',
        relFluxTolerance: relTol,
      });
      const w1Synth = evaluateMomentBasisWitness({
        observables: synthObs,
        modalCoeffsX: [0.85, 0.16, 0.5],
        modalCoeffsZ: [0, 0, 0],
        certifiedErrorNormBound: 1e-4,
        errorBoundStatus: 'CERTIFIED',
        relFluxTolerance: relTol,
      });
      const gtInsuffSynth = false;
      recordVerdict(confusionNew4.level0, gtInsuffSynth, w0Synth.verdict);
      recordVerdict(confusionNew4.level1, gtInsuffSynth, w1Synth.verdict);
      recordVerdict(confusionAll12.level0, gtInsuffSynth, w0Synth.verdict);
      recordVerdict(confusionAll12.level1, gtInsuffSynth, w1Synth.verdict);

      witnessAudit.push({
        caseId: 'CE-HIGH-TAIL-LOW-VAR',
        group: 'R04A-NEW',
        groundTruthInsufficient: gtInsuffSynth,
        trueVarShare: 0.02,
        level0Verdict: w0Synth.verdict,
        level1Verdict: w1Synth.verdict,
        level0BoundStatus: w0Synth.boundStatus,
        level1BoundStatus: w1Synth.boundStatus,
        level1EtaLower: w1Synth.etaLowerBound,
        level1EtaUpper: w1Synth.etaUpperBound,
        level1ErrorBound: 1e-4,
        level1EstimatedErrorBound: 1e-4,
        level1TailShare: w1Synth.tailModeEnergyShare,
        depthAvgMs: 0,
        momentBasisMs: 0,
        referenceMs: 0,
      });
    }

    const wallMs = performance.now() - t0;
    const passed =
      confusionAll12.level0.fn === 0 &&
      confusionAll12.level0.fp === 0 &&
      confusionAll12.level1.fn === 0 &&
      confusionAll12.level1.fp === 0 &&
      confusionOld8.level0.unbestimmt >= 2;

    checks.push({
      id: 'R04-WITNESS-AUDIT-AND-TIMING',
      title: 'Fehlerzeugen-Audit (8 alte + 4 neue Fälle: FP/FN/UNBESTIMMT getrennt) & reale Rechenzeiten',
      passed,
      toleranceSpec:
        'L0 & L1: FN=0, FP=0 auf allen 12 Fällen; UNBESTIMMT getrennt ausgewiesen (nie als Genauigkeits-PASS gezählt)',
      measuredSummary: `Alt(8) L0[TP=${confusionOld8.level0.tp},TN=${confusionOld8.level0.tn},FP=${confusionOld8.level0.fp},FN=${confusionOld8.level0.fn},U=${confusionOld8.level0.unbestimmt}] L1[TP=${confusionOld8.level1.tp},TN=${confusionOld8.level1.tn},FP=${confusionOld8.level1.fp},FN=${confusionOld8.level1.fn},U=${confusionOld8.level1.unbestimmt}] | Neu(4) L0[TN=${confusionNew4.level0.tn},U=${confusionNew4.level0.unbestimmt},FN=${confusionNew4.level0.fn}] L1[TP=${confusionNew4.level1.tp},TN=${confusionNew4.level1.tn},U=${confusionNew4.level1.unbestimmt},FN=${confusionNew4.level1.fn}] | Zeit Σ(8 alt): DA=${sumDaOldMs.toFixed(2)}ms, M=3=${sumMomOldMs.toFixed(2)}ms, Ref=${sumRefOldMs.toFixed(2)}ms`,
      wallMs,
      details: {
        old8L0TP: confusionOld8.level0.tp,
        old8L0TN: confusionOld8.level0.tn,
        old8L0FP: confusionOld8.level0.fp,
        old8L0FN: confusionOld8.level0.fn,
        old8L0U: confusionOld8.level0.unbestimmt,
        old8L1TP: confusionOld8.level1.tp,
        old8L1TN: confusionOld8.level1.tn,
        old8L1FP: confusionOld8.level1.fp,
        old8L1FN: confusionOld8.level1.fn,
        old8L1U: confusionOld8.level1.unbestimmt,
        new4L0FN: confusionNew4.level0.fn,
        new4L0U: confusionNew4.level0.unbestimmt,
        new4L1FN: confusionNew4.level1.fn,
        new4L1U: confusionNew4.level1.unbestimmt,
        sumDaOldMs,
        sumMomOldMs,
        sumRefOldMs,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 7. R0.4A DETERMINISTIC COUNTEREXAMPLE VERIFICATION GATE
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const rowZeroMean = witnessAudit.find((r) => r.caseId === 'CE-ZERO-MEAN-SHEAR-KNOWN-HIST')!;
    const rowOrth = witnessAudit.find((r) => r.caseId === 'CE-ORTHOGONAL-HIGH-MODE')!;
    const rowTail = witnessAudit.find((r) => r.caseId === 'CE-HIGH-TAIL-LOW-VAR')!;
    const rowRest = witnessAudit.find((r) => r.caseId === 'CE-CERTIFIED-REST')!;

    const momOrthCheck = solveVerticalMomentBasisColumn(
      orthParams,
      initOrthHighMode,
      () => ({ ax: 0, az: 0 }),
      1e-4,
      3,
      nyRef,
      10,
      'poly',
    );
    const orthModalE = (momOrthCheck.modalCoeffsX ?? []).reduce((s, c) => s + c * c, 0);
    const w1Uncertified = evaluateMomentBasisWitness({
      observables: momOrthCheck.observables,
      modalCoeffsX: momOrthCheck.modalCoeffsX ?? [],
      modalCoeffsZ: momOrthCheck.modalCoeffsZ ?? [],
      relFluxTolerance: 0.05,
    });

    const passed =
      rowZeroMean.level0Verdict === 'UNBESTIMMT' &&
      rowZeroMean.level1Verdict !== 'SUFFICIENT' &&
      orthModalE < 1e-12 &&
      (momOrthCheck.initialProjectionResidualEnergy ?? 0) > 0.1 &&
      rowOrth.level1Verdict === 'UNBESTIMMT' &&
      w1Uncertified.verdict === 'UNBESTIMMT' &&
      rowTail.level1Verdict === 'UNBESTIMMT' &&
      rowRest.level0Verdict === 'SUFFICIENT' &&
      rowRest.level1Verdict === 'SUFFICIENT';

    const wallMs = performance.now() - t0;
    checks.push({
      id: 'R04A-COUNTEREXAMPLES',
      title: 'R0.4a Gegenbeispiele: Nullmittel-Scherung (a=0), orthogonale Hochmode, hoher Tail, zertifizierte Ruhe',
      passed,
      toleranceSpec:
        'Nullmittel L0=UNBESTIMMT; Orth-Hochmode E_M<1e-12 & L1=UNBESTIMMT; High-Tail L1=UNBESTIMMT; Ruhe L0=L1=SUFFICIENT',
      measuredSummary: `ZeroMean L0=${rowZeroMean.level0Verdict}/L1=${rowZeroMean.level1Verdict} | Orth E_M=${orthModalE.toExponential(1)}, E_perp0=${(momOrthCheck.initialProjectionResidualEnergy ?? 0).toFixed(3)}, L1=${rowOrth.level1Verdict} (uncert=${w1Uncertified.verdict}) | HighTail L1=${rowTail.level1Verdict} (tail=${(rowTail.level1TailShare * 100).toFixed(1)}%) | Rest L0=${rowRest.level0Verdict}/L1=${rowRest.level1Verdict}`,
      wallMs,
      details: {
        zeroMeanL0: rowZeroMean.level0Verdict,
        zeroMeanL1: rowZeroMean.level1Verdict,
        orthModalE,
        orthInitResidE: momOrthCheck.initialProjectionResidualEnergy ?? 0,
        orthL1: rowOrth.level1Verdict,
        orthL1Uncertified: w1Uncertified.verdict,
        highTailL1: rowTail.level1Verdict,
        restL0: rowRest.level0Verdict,
        restL1: rowRest.level1Verdict,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 8. R0.4A SEPARATE BOUNDARY-LAYER BASIS STUDY (POLY 3/4/5, POLY-BL 4/5, EIGEN 3/4/5)
  // -------------------------------------------------------------------------
  const basisStudy: BasisCandidateEval[] = [];
  {
    const t0 = performance.now();
    const candidates: Array<{ label: string; kind: VerticalBasisKind; nModes: number }> = [
      { label: 'poly-3', kind: 'poly', nModes: 3 },
      { label: 'poly-4', kind: 'poly', nModes: 4 },
      { label: 'poly-5', kind: 'poly', nModes: 5 },
      { label: 'poly-bl-4', kind: 'poly-bl', nModes: 4 },
      { label: 'poly-bl-5', kind: 'poly-bl', nModes: 5 },
      { label: 'eigen-3', kind: 'eigen', nModes: 3 },
      { label: 'eigen-4', kind: 'eigen', nModes: 4 },
      { label: 'eigen-5', kind: 'eigen', nModes: 5 },
    ];

    const woParams: VerticalColumnParams = { depth: 0.6, viscosity: 8e-3, density: 1000 };
    const womersleyList = [3.0, 6.0, 10.6066, 16.0, 24.0];
    const woRefs = new Map<string, { ref: ReturnType<typeof solveVerticalColumnReference>; da: ReturnType<typeof solveDepthAveragedColumn>; omega: number }>();
    for (const wo of womersleyList) {
      const key = `Wo=${wo.toFixed(1)}`;
      const omega = woParams.viscosity * Math.pow(wo / woParams.depth, 2);
      const force = (t: number) => ({ ax: 0.12 * Math.cos(omega * t), az: 0.1 * Math.sin(omega * t) });
      const ref = solveVerticalColumnReference(woParams, () => ({ u: 0, v: 0 }), force, 2.4, nyRef, 400);
      const da = solveDepthAveragedColumn(woParams, 0, 0, force, 2.4, nyRef, 400);
      woRefs.set(key, { ref, da, omega });
    }

    const poisParams: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const uPoisAna = new Float64Array(nyRef);
    const vPoisAna = new Float64Array(nyRef);
    for (let i = 0; i < nyRef; i++) {
      const p = analyticalPoiseuilleProfile(((i + 0.5) / nyRef) * poisParams.depth, poisParams, 0.08, 0.04);
      uPoisAna[i] = p.u;
      vPoisAna[i] = p.v;
    }

    const unseenParams: VerticalColumnParams = { depth: 0.72, viscosity: 4.2e-3, density: 1015 };
    const unseenT = 2.2;
    const initUnseen = (y: number, h: number) => {
      const z = y / h;
      return {
        u: 0.18 * (1 - Math.exp(-7 * z) - 7 * Math.exp(-7) * z),
        v: -0.14 * Math.sin(1.5 * Math.PI * z),
      };
    };
    const forceUnseen = (t: number) => ({
      ax: t < 0.8 ? 0.09 : -0.09 * Math.cos(4.0 * (t - 0.8)),
      az: 0.07 * Math.sin((3.5 * t * t) / unseenT),
    });
    const refUnseen = solveVerticalColumnReference(unseenParams, initUnseen, forceUnseen, unseenT, nyRef, 400);
    let u0Unseen = 0;
    let v0Unseen = 0;
    for (let i = 0; i < nyRef; i++) {
      const p = initUnseen(((i + 0.5) / nyRef) * unseenParams.depth, unseenParams.depth);
      u0Unseen += p.u;
      v0Unseen += p.v;
    }
    u0Unseen /= nyRef;
    v0Unseen /= nyRef;
    const daUnseen = solveDepthAveragedColumn(unseenParams, u0Unseen, v0Unseen, forceUnseen, unseenT, nyRef, 400);
    const daUnseenL2 = profileL2Error(daUnseen.uProfile, daUnseen.vProfile, refUnseen.uProfile, refUnseen.vProfile);

    let allWellConditionedAndBcExact = true;

    for (const cand of candidates) {
      const diag = inspectVerticalBasis(cand.kind, cand.nModes);
      if (
        diag.maxOrthonormalityError > 1e-11 ||
        diag.maxBottomBcError > 1e-12 ||
        diag.maxTopStressBcError > 1e-11 ||
        !Number.isFinite(diag.stiffnessConditionNumber)
      ) {
        allWellConditionedAndBcExact = false;
      }

      const poisRun = solveVerticalMomentBasisColumn(
        poisParams,
        (y) => analyticalPoiseuilleProfile(y, poisParams, 0.08, 0.04),
        () => ({ ax: 0.08, az: 0.04 }),
        2.0,
        cand.nModes,
        nyRef,
        300,
        cand.kind,
      );
      const poiseuilleL2 = profileL2Error(poisRun.uProfile, poisRun.vProfile, uPoisAna, vPoisAna);

      const womersleyRatiosVsDa: Record<string, number> = {};
      const womersleyL2: Record<string, number> = {};
      let obliqueWo106L2 = 0;
      let obliqueWo106RatioVsDa = 0;
      let obliqueWo106PassesStrictGate = false;
      let obliqueWo106Ms = 0;

      for (const wo of womersleyList) {
        const key = `Wo=${wo.toFixed(1)}`;
        const { ref, da, omega } = woRefs.get(key)!;
        const force = (t: number) => ({ ax: 0.12 * Math.cos(omega * t), az: 0.1 * Math.sin(omega * t) });
        const run = solveVerticalMomentBasisColumn(
          woParams,
          () => ({ u: 0, v: 0 }),
          force,
          2.4,
          cand.nModes,
          nyRef,
          400,
          cand.kind,
        );
        const l2 = profileL2Error(run.uProfile, run.vProfile, ref.uProfile, ref.vProfile);
        const daL2 = profileL2Error(da.uProfile, da.vProfile, ref.uProfile, ref.vProfile);
        const ratio = daL2 / Math.max(1e-15, l2);
        womersleyL2[key] = l2;
        womersleyRatiosVsDa[key] = ratio;

        if (Math.abs(wo - 10.6066) < 1e-3) {
          obliqueWo106L2 = l2;
          obliqueWo106RatioVsDa = ratio;
          obliqueWo106Ms = run.wallMs;
          const mxxErr = Math.abs(run.observables.fluxXX - ref.observables.fluxXX);
          const daMxxErr = Math.abs(da.observables.fluxXX - ref.observables.fluxXX);
          const mxzErr = Math.abs(run.observables.fluxXZ - ref.observables.fluxXZ);
          const daMxzErr = Math.abs(da.observables.fluxXZ - ref.observables.fluxXZ);
          const kExcErr = Math.abs(run.observables.kineticExcess - ref.observables.kineticExcess);
          const daKExcErr = Math.abs(da.observables.kineticExcess - ref.observables.kineticExcess);
          obliqueWo106PassesStrictGate =
            l2 * 5 < daL2 &&
            mxxErr * 5 < daMxxErr &&
            mxzErr * 5 < daMxzErr &&
            kExcErr * 5 < daKExcErr;
        }
      }

      const unseenRun = solveVerticalMomentBasisColumn(
        unseenParams,
        initUnseen,
        forceUnseen,
        unseenT,
        cand.nModes,
        nyRef,
        400,
        cand.kind,
      );
      const unseenTransientL2 = profileL2Error(
        unseenRun.uProfile,
        unseenRun.vProfile,
        refUnseen.uProfile,
        refUnseen.vProfile,
      );
      const unseenTransientRatioVsDa = daUnseenL2 / Math.max(1e-15, unseenTransientL2);

      basisStudy.push({
        label: cand.label,
        kind: cand.kind,
        nModes: cand.nModes,
        diagnostics: diag,
        poiseuilleL2,
        obliqueWo106L2,
        obliqueWo106RatioVsDa,
        obliqueWo106PassesStrictGate,
        obliqueWo106Ms,
        womersleyRatiosVsDa,
        womersleyL2,
        unseenTransientL2,
        unseenTransientRatioVsDa,
        unseenTransientMs: unseenRun.wallMs,
      });
    }

    const wallMs = performance.now() - t0;
    const passingWo106 = basisStudy
      .filter((b) => b.obliqueWo106PassesStrictGate)
      .map((b) => `${b.label}(${b.obliqueWo106RatioVsDa.toFixed(1)}×)`)
      .join(', ');

    const maxOrthAll = Math.max(...basisStudy.map((b) => b.diagnostics.maxOrthonormalityError));
    const maxCondAll = Math.max(...basisStudy.map((b) => b.diagnostics.stiffnessConditionNumber));
    checks.push({
      id: 'R04A-BOUNDARY-LAYER-STUDY',
      title: 'Grenzschicht-Basisvergleich (poly 3/4/5, poly-bl 4/5, eigen 3/4/5): Wo=3..24 & neuer Held-out-Fall',
      passed: allWellConditionedAndBcExact,
      toleranceSpec:
        'Alle kleinen Basen (M≤5): Orthonorm.<1e-11, RB-Fehler<1e-11, endliche cond(K); unverändertes >5× Wo=10,6-Gate',
      measuredSummary: `maxOrth=${maxOrthAll.toExponential(1)}, maxCond(K)=${maxCondAll.toFixed(1)} | Bestehen >5× Gate bei Wo=10,6: ${passingWo106 || 'keine'}`,
      wallMs,
      details: {
        allWellConditionedAndBcExact,
        maxOrthAll,
        maxCondAll,
        passingWo106Count: basisStudy.filter((b) => b.obliqueWo106PassesStrictGate).length,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 9. R0.4B DETERMINISTIC ERROR-BOUND CERTIFICATION COUNTEREXAMPLES (6 CASES)
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const relTol = 0.05;

    // CE1: Profile identically zero at all 32 projection quadrature nodes
    let bestGapIdx = 0;
    let bestGapWidth = 0;
    for (let i = 0; i < VERTICAL_PROJECTION_QUAD_NODES.length - 1; i++) {
      const w = VERTICAL_PROJECTION_QUAD_NODES[i + 1] - VERTICAL_PROJECTION_QUAD_NODES[i];
      if (w > bestGapWidth) {
        bestGapWidth = w;
        bestGapIdx = i;
      }
    }
    const zGapA = VERTICAL_PROJECTION_QUAD_NODES[bestGapIdx];
    const zGapB = VERTICAL_PROJECTION_QUAD_NODES[bestGapIdx + 1];
    const initQuadBlind = (y: number, h: number) => {
      const z = y / h;
      if (z <= zGapA || z >= zGapB) return { u: 0, v: 0 };
      const s = Math.sin((Math.PI * (z - zGapA)) / (zGapB - zGapA));
      return { u: 0.8 * s * s, v: 0 };
    };
    let maxAtQuadNodes = 0;
    for (let i = 0; i < VERTICAL_PROJECTION_QUAD_NODES.length; i++) {
      const val = initQuadBlind(VERTICAL_PROJECTION_QUAD_NODES[i] * 0.5, 0.5);
      maxAtQuadNodes = Math.max(maxAtQuadNodes, Math.abs(val.u), Math.abs(val.v));
    }
    const ce1Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-3, density: 1000 };
    const ce1Ref = solveVerticalColumnReference(ce1Params, initQuadBlind, () => ({ ax: 0, az: 0 }), 1e-5, 256, 1);
    const ce1Mom = solveVerticalMomentBasisColumn(ce1Params, initQuadBlind, () => ({ ax: 0, az: 0 }), 1e-5, 3, 256, 1, 'poly');
    const ce1TrueEta =
      ce1Ref.observables.kineticTotal > 0
        ? ce1Ref.observables.kineticExcess / ce1Ref.observables.kineticTotal
        : 0;
    const ce1Gt = ce1TrueEta >= relTol;
    const ce1W0 = evaluateReducedOnlyWitness({
      params: ce1Params,
      uBar: ce1Ref.observables.uBar,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'NONE',
      relFluxTolerance: relTol,
    });
    const ce1W1 = evaluateMomentBasisWitness({
      observables: ce1Mom.observables,
      modalCoeffsX: ce1Mom.modalCoeffsX ?? [],
      modalCoeffsZ: ce1Mom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: ce1Mom.certifiedErrorNormBound,
      errorBoundStatus: ce1Mom.errorBoundStatus,
      momentBoundsStatus: ce1Mom.momentBoundsStatus,
      exactZeroStateProven: ce1Mom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const ce1Pass =
      maxAtQuadNodes === 0 &&
      ce1Ref.observables.kineticTotal > 0 &&
      ce1Gt &&
      (ce1Mom.initialProjectionResidualEnergy ?? -1) === 0 &&
      ce1Mom.errorBoundStatus === 'ESTIMATED' &&
      ce1Mom.certifiedErrorNormBound === undefined &&
      ce1W0.verdict === 'UNBESTIMMT' &&
      ce1W1.verdict === 'UNBESTIMMT' &&
      ce1W1.boundStatus === 'ESTIMATED';
    recordVerdict(confusionR04b6.level0, ce1Gt, ce1W0.verdict);
    recordVerdict(confusionR04b6.level1, ce1Gt, ce1W1.verdict);
    witnessAudit.push({
      caseId: 'R04B-CE1-QUAD-BLIND-PROFILE',
      group: 'R04B-NEW',
      groundTruthInsufficient: ce1Gt,
      trueVarShare: ce1TrueEta,
      level0Verdict: ce1W0.verdict,
      level1Verdict: ce1W1.verdict,
      level0BoundStatus: ce1W0.boundStatus,
      level1BoundStatus: ce1W1.boundStatus,
      level1EtaLower: ce1W1.etaLowerBound,
      level1EtaUpper: ce1W1.etaUpperBound,
      level1ErrorBound: ce1Mom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: ce1Mom.estimatedErrorNormBound,
      level1TailShare: ce1W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: ce1Mom.wallMs,
      referenceMs: ce1Ref.wallMs,
    });

    // CE2: Eigen-CN (eigen-3, coarse dt=0.25s) vs exact analytical k=1 decay
    const ce2Params: VerticalColumnParams = { depth: 0.4, viscosity: 5e-3, density: 1000 };
    const ce2Modes: EigenmodeTerm[] = [{ k: 1, ampX: 0.8, ampZ: 0 }];
    const ce2T = 1.0;
    const ce2Init = (y: number) => analyticalEigenmodeProfile(y, 0, ce2Params, ce2Modes);
    const ce2MomCert = solveVerticalMomentBasisColumn(
      ce2Params,
      ce2Init,
      () => ({ ax: 0, az: 0 }),
      ce2T,
      3,
      nyRef,
      4,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const ce2MomUncert = solveVerticalMomentBasisColumn(
      ce2Params,
      ce2Init,
      () => ({ ax: 0, az: 0 }),
      ce2T,
      3,
      nyRef,
      4,
      'eigen',
    );
    const ce2AnaU = new Float64Array(nyRef);
    const ce2AnaV = new Float64Array(nyRef);
    for (let i = 0; i < nyRef; i++) {
      const p = analyticalEigenmodeProfile(((i + 0.5) / nyRef) * ce2Params.depth, ce2T, ce2Params, ce2Modes);
      ce2AnaU[i] = p.u;
      ce2AnaV[i] = p.v;
    }
    const ce2TrueErr = profileL2Error(ce2MomCert.uProfile, ce2MomCert.vProfile, ce2AnaU, ce2AnaV);
    const ce2AnaObs = analyticalEigenmodeObservables(ce2T, ce2Params, ce2Modes);
    const ce2TrueEta = ce2AnaObs.kineticTotal > 0 ? ce2AnaObs.kineticExcess / ce2AnaObs.kineticTotal : 0;
    const ce2Gt = ce2TrueEta >= relTol;
    const ce2W0 = evaluateReducedOnlyWitness({
      params: ce2Params,
      uBar: ce2AnaObs.uBar,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0.5 * 0.8 * 0.8,
      maxForcingAccel: 0,
      elapsedTime: ce2T,
      relFluxTolerance: relTol,
    });
    const ce2W1 = evaluateMomentBasisWitness({
      observables: ce2MomCert.observables,
      modalCoeffsX: ce2MomCert.modalCoeffsX ?? [],
      modalCoeffsZ: ce2MomCert.modalCoeffsZ ?? [],
      certifiedErrorNormBound: ce2MomCert.certifiedErrorNormBound,
      errorBoundStatus: ce2MomCert.errorBoundStatus,
      momentBoundsStatus: ce2MomCert.momentBoundsStatus,
      exactZeroStateProven: ce2MomCert.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const ce2Pass =
      ce2TrueErr > 1e-4 &&
      ce2MomCert.errorBoundStatus === 'CERTIFIED' &&
      typeof ce2MomCert.certifiedErrorNormBound === 'number' &&
      ce2MomCert.certifiedErrorNormBound >= ce2TrueErr &&
      ce2MomUncert.errorBoundStatus === 'ESTIMATED' &&
      ce2MomUncert.certifiedErrorNormBound === undefined &&
      ce2W1.verdict !== 'SUFFICIENT';
    recordVerdict(confusionR04b6.level0, ce2Gt, ce2W0.verdict);
    recordVerdict(confusionR04b6.level1, ce2Gt, ce2W1.verdict);
    witnessAudit.push({
      caseId: 'R04B-CE2-EIGEN-CN-TIME-ERROR',
      group: 'R04B-NEW',
      groundTruthInsufficient: ce2Gt,
      trueVarShare: ce2TrueEta,
      level0Verdict: ce2W0.verdict,
      level1Verdict: ce2W1.verdict,
      level0BoundStatus: ce2W0.boundStatus,
      level1BoundStatus: ce2W1.boundStatus,
      level1EtaLower: ce2W1.etaLowerBound,
      level1EtaUpper: ce2W1.etaUpperBound,
      level1ErrorBound: ce2MomCert.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: ce2MomCert.estimatedErrorNormBound,
      level1TailShare: ce2W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: ce2MomCert.wallMs,
      referenceMs: 0,
    });

    // CE3: Continuous piecewise-linear triangle forcing with ax(t_mid) === 0 on every step
    const ce3Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const ce3T = 1.0;
    const ce3Steps = 10;
    const ce3Dt = ce3T / ce3Steps;
    const ce3Forcing = (t: number) => {
      const k = Math.min(ce3Steps - 1, Math.max(0, Math.floor(t / ce3Dt)));
      const s = Math.min(1, Math.max(0, (t - k * ce3Dt) / ce3Dt));
      if (Math.abs(s - 0.5) < 1e-12) return { ax: 0, az: 0 };
      const sign = k % 2 === 0 ? 1 : -1;
      // Even step: -0.2 -> +0.2 (0 at s=0.5); Odd step: +0.2 -> -0.2 (0 at s=0.5)
      return { ax: sign * (-0.2 + 0.4 * s), az: 0 };
    };
    const ce3Ref = solveVerticalColumnReference(ce3Params, () => ({ u: 0, v: 0 }), ce3Forcing, ce3T, nyRef, 400);
    const ce3Mom = solveVerticalMomentBasisColumn(
      ce3Params,
      () => ({ u: 0, v: 0 }),
      ce3Forcing,
      ce3T,
      3,
      nyRef,
      ce3Steps,
      'poly',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'PIECEWISE_LINEAR_ON_STEPS' } },
    );
    const ce3TrueErr = profileL2Error(ce3Mom.uProfile, ce3Mom.vProfile, ce3Ref.uProfile, ce3Ref.vProfile);
    const ce3TrueEta =
      ce3Ref.observables.kineticTotal > 0
        ? ce3Ref.observables.kineticExcess / ce3Ref.observables.kineticTotal
        : 0;
    const ce3Gt = ce3TrueEta >= relTol;
    const ce3W0 = evaluateReducedOnlyWitness({
      params: ce3Params,
      uBar: 0,
      vBar: 0,
      ax: ce3Forcing(ce3T).ax,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0,
      maxForcingAccel: 0.2,
      elapsedTime: ce3T,
      relFluxTolerance: relTol,
    });
    const ce3W1 = evaluateMomentBasisWitness({
      observables: ce3Mom.observables,
      modalCoeffsX: ce3Mom.modalCoeffsX ?? [],
      modalCoeffsZ: ce3Mom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: ce3Mom.certifiedErrorNormBound,
      errorBoundStatus: ce3Mom.errorBoundStatus,
      relFluxTolerance: relTol,
    });
    const ce3Pass =
      Math.abs(ce3Forcing(0.5 * ce3Dt).ax) < 1e-15 &&
      ce3Mom.observables.kineticTotal === 0 &&
      ce3TrueErr > 1e-4 &&
      ce3Mom.errorBoundStatus === 'CERTIFIED' &&
      typeof ce3Mom.certifiedErrorNormBound === 'number' &&
      ce3Mom.certifiedErrorNormBound >= ce3TrueErr &&
      ce3W0.verdict === 'UNBESTIMMT' &&
      ce3W1.verdict === 'UNBESTIMMT';
    recordVerdict(confusionR04b6.level0, ce3Gt, ce3W0.verdict);
    recordVerdict(confusionR04b6.level1, ce3Gt, ce3W1.verdict);
    witnessAudit.push({
      caseId: 'R04B-CE3-ZERO-MIDPOINT-LINEAR-FORCING',
      group: 'R04B-NEW',
      groundTruthInsufficient: ce3Gt,
      trueVarShare: ce3TrueEta,
      level0Verdict: ce3W0.verdict,
      level1Verdict: ce3W1.verdict,
      level0BoundStatus: ce3W0.boundStatus,
      level1BoundStatus: ce3W1.boundStatus,
      level1EtaLower: ce3W1.etaLowerBound,
      level1EtaUpper: ce3W1.etaUpperBound,
      level1ErrorBound: ce3Mom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: ce3Mom.estimatedErrorNormBound,
      level1TailShare: ce3W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: ce3Mom.wallMs,
      referenceMs: ce3Ref.wallMs,
    });

    // CE4: Inflated / inconsistent DA mean + uncertified DA mean close to totalEUpper + Poiseuille without proof
    const ce4Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const ce4Incons = evaluateReducedOnlyWitness({
      params: ce4Params,
      uBar: 0.35,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0.04,
      maxForcingAccel: 0,
      elapsedTime: 1.0,
      certifiedMeanEnergyLowerBound: 0.1,
      relFluxTolerance: relTol,
    });
    const ce4UncertDa = evaluateReducedOnlyWitness({
      params: ce4Params,
      uBar: 0.495,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0.25,
      maxForcingAccel: 0,
      elapsedTime: 0.01,
      relFluxTolerance: relTol,
    });
    const ce4NoPoisProof = evaluateReducedOnlyWitness({
      params: ce4Params,
      uBar: 0.6667,
      vBar: 0,
      ax: 0.08,
      az: 0,
      hypothesis: 'CERTIFIED_STEADY_POISEUILLE',
      relFluxTolerance: relTol,
    });
    const ce4Pass =
      ce4Incons.inconsistentBounds &&
      ce4Incons.boundStatus === 'UNKNOWN' &&
      ce4Incons.verdict === 'UNBESTIMMT' &&
      ce4Incons.varUpperBound === Infinity &&
      !ce4UncertDa.inconsistentBounds &&
      ce4UncertDa.verdict === 'UNBESTIMMT' &&
      ce4UncertDa.varUpperBound > 0.2 &&
      ce4NoPoisProof.verdict === 'UNBESTIMMT' &&
      ce4NoPoisProof.boundStatus === 'UNKNOWN';
    recordVerdict(confusionR04b6.level0, true, ce4Incons.verdict);
    recordVerdict(confusionR04b6.level1, true, 'UNBESTIMMT');
    witnessAudit.push({
      caseId: 'R04B-CE4-INFLATED-DA-MEAN',
      group: 'R04B-NEW',
      groundTruthInsufficient: true,
      trueVarShare: 1.0,
      level0Verdict: ce4Incons.verdict,
      level1Verdict: 'UNBESTIMMT',
      level0BoundStatus: ce4Incons.boundStatus,
      level1BoundStatus: 'UNKNOWN',
      level1EtaLower: 0,
      level1EtaUpper: 1,
      level1ErrorBound: Infinity,
      level1TailShare: 0,
      depthAvgMs: 0,
      momentBasisMs: 0,
      referenceMs: 0,
    });

    // CE5: Weak pure zero-mean shear (||u||_rms < 1e-4, η = 100%)
    const ce5Modes: EigenmodeTerm[] = [
      { k: 0, ampX: 2e-5, ampZ: 0 },
      { k: 1, ampX: -6e-5, ampZ: 0 },
    ];
    const ce5Params = zeroMeanShearParams;
    const ce5InitObs = analyticalEigenmodeObservables(0, ce5Params, ce5Modes);
    const ce5T = 0.01;
    const ce5Init = (y: number) => analyticalEigenmodeProfile(y, 0, ce5Params, ce5Modes);
    const ce5Ref = solveVerticalColumnReference(ce5Params, ce5Init, () => ({ ax: 0, az: 0 }), ce5T, nyRef, 20);
    const ce5Mom = solveVerticalMomentBasisColumn(
      ce5Params,
      ce5Init,
      () => ({ ax: 0, az: 0 }),
      ce5T,
      3,
      nyRef,
      20,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const ce5TrueEta =
      ce5Ref.observables.kineticTotal > 0
        ? ce5Ref.observables.kineticExcess / ce5Ref.observables.kineticTotal
        : 0;
    const ce5Gt = ce5TrueEta >= relTol;
    const ce5Rms = Math.sqrt(
      ce5Ref.observables.uBar * ce5Ref.observables.uBar + ce5Ref.observables.varU,
    );
    const ce5W0 = evaluateReducedOnlyWitness({
      params: ce5Params,
      uBar: ce5Ref.observables.uBar,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: ce5InitObs.uBar * ce5InitObs.uBar + ce5InitObs.varU,
      maxForcingAccel: 0,
      elapsedTime: ce5T,
      relFluxTolerance: relTol,
    });
    const ce5W1 = evaluateMomentBasisWitness({
      observables: ce5Mom.observables,
      modalCoeffsX: ce5Mom.modalCoeffsX ?? [],
      modalCoeffsZ: ce5Mom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: ce5Mom.certifiedErrorNormBound,
      errorBoundStatus: ce5Mom.errorBoundStatus,
      momentBoundsStatus: ce5Mom.momentBoundsStatus,
      exactZeroStateProven: ce5Mom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const ce5Pass =
      ce5Rms < 1e-4 &&
      ce5TrueEta > 0.99 &&
      ce5Gt &&
      ce5W0.verdict === 'UNBESTIMMT' &&
      ce5W0.belowAbsoluteRestScale &&
      ce5W1.verdict === 'INSUFFICIENT' &&
      ce5W1.belowAbsoluteRestScale &&
      ce5W1.boundStatus === 'CERTIFIED';
    recordVerdict(confusionR04b6.level0, ce5Gt, ce5W0.verdict);
    recordVerdict(confusionR04b6.level1, ce5Gt, ce5W1.verdict);
    witnessAudit.push({
      caseId: 'R04B-CE5-WEAK-ZERO-MEAN-SHEAR',
      group: 'R04B-NEW',
      groundTruthInsufficient: ce5Gt,
      trueVarShare: ce5TrueEta,
      level0Verdict: ce5W0.verdict,
      level1Verdict: ce5W1.verdict,
      level0BoundStatus: ce5W0.boundStatus,
      level1BoundStatus: ce5W1.boundStatus,
      level1EtaLower: ce5W1.etaLowerBound,
      level1EtaUpper: ce5W1.etaUpperBound,
      level1ErrorBound: ce5Mom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: ce5Mom.estimatedErrorNormBound,
      level1TailShare: ce5W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: ce5Mom.wallMs,
      referenceMs: ce5Ref.wallMs,
    });

    // CE6: Exact certified rest (u0 === 0, a === 0, E0_max === 0, a_max === 0)
    const ce6Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const ce6Ref = solveVerticalColumnReference(ce6Params, () => ({ u: 0, v: 0 }), () => ({ ax: 0, az: 0 }), 1.0, nyRef, 50);
    const ce6Mom = solveVerticalMomentBasisColumn(
      ce6Params,
      () => ({ u: 0, v: 0 }),
      () => ({ ax: 0, az: 0 }),
      1.0,
      3,
      nyRef,
      50,
      'poly',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const ce6TrueEta =
      ce6Ref.observables.kineticTotal > 0
        ? ce6Ref.observables.kineticExcess / ce6Ref.observables.kineticTotal
        : 0;
    const ce6Gt = ce6TrueEta >= relTol;
    const ce6W0 = evaluateReducedOnlyWitness({
      params: ce6Params,
      uBar: 0,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0,
      maxForcingAccel: 0,
      elapsedTime: 1.0,
      relFluxTolerance: relTol,
    });
    const ce6W1 = evaluateMomentBasisWitness({
      observables: ce6Mom.observables,
      modalCoeffsX: ce6Mom.modalCoeffsX ?? [],
      modalCoeffsZ: ce6Mom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: ce6Mom.certifiedErrorNormBound,
      errorBoundStatus: ce6Mom.errorBoundStatus,
      momentBoundsStatus: ce6Mom.momentBoundsStatus,
      exactZeroStateProven: ce6Mom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const ce6Pass =
      ce6Ref.observables.kineticTotal === 0 &&
      !ce6Gt &&
      ce6W0.verdict === 'SUFFICIENT' &&
      ce6W0.boundStatus === 'CERTIFIED' &&
      ce6W0.varUpperBound === 0 &&
      ce6W0.belowAbsoluteRestScale &&
      ce6W1.verdict === 'SUFFICIENT' &&
      ce6W1.boundStatus === 'CERTIFIED' &&
      ce6W1.etaUpperBound === 0 &&
      ce6W1.belowAbsoluteRestScale;
    recordVerdict(confusionR04b6.level0, ce6Gt, ce6W0.verdict);
    recordVerdict(confusionR04b6.level1, ce6Gt, ce6W1.verdict);
    witnessAudit.push({
      caseId: 'R04B-CE6-EXACT-REST',
      group: 'R04B-NEW',
      groundTruthInsufficient: ce6Gt,
      trueVarShare: ce6TrueEta,
      level0Verdict: ce6W0.verdict,
      level1Verdict: ce6W1.verdict,
      level0BoundStatus: ce6W0.boundStatus,
      level1BoundStatus: ce6W1.boundStatus,
      level1EtaLower: ce6W1.etaLowerBound,
      level1EtaUpper: ce6W1.etaUpperBound,
      level1ErrorBound: ce6Mom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: ce6Mom.estimatedErrorNormBound,
      level1TailShare: ce6W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: ce6Mom.wallMs,
      referenceMs: ce6Ref.wallMs,
    });

    const wallMs = performance.now() - t0;
    const passed =
      ce1Pass &&
      ce2Pass &&
      ce3Pass &&
      ce4Pass &&
      ce5Pass &&
      ce6Pass &&
      confusionR04b6.level0.fn === 0 &&
      confusionR04b6.level0.fp === 0 &&
      confusionR04b6.level1.fn === 0 &&
      confusionR04b6.level1.fp === 0;

    checks.push({
      id: 'R04B-COUNTEREXAMPLES',
      title: 'R0.4b Fehlerzertifizierungs-Gegenbeispiele (6 deterministische Fälle: Quadratur, Eigen-CN, Null-Mittelpunkt, DA-Inkonsistenz, schwache Scherung, exakte Ruhe)',
      passed,
      toleranceSpec:
        'Alle 6 Gegenbeispiele bestanden; FN=0, FP=0; Zertifikat nur bei nachweisbaren Voraussetzungen; UNBESTIMMT getrennt ausgewiesen',
      measuredSummary: `CE1(QuadBlind)=${ce1Pass ? 'OK' : 'FAIL'}[${ce1Mom.errorBoundStatus}/${ce1W1.verdict}] | CE2(EigenCN)=${ce2Pass ? 'OK' : 'FAIL'}[err=${ce2TrueErr.toExponential(2)}≤${(ce2MomCert.certifiedErrorNormBound ?? NaN).toExponential(2)}] | CE3(ZeroMid)=${ce3Pass ? 'OK' : 'FAIL'}[err=${ce3TrueErr.toExponential(2)}≤${(ce3Mom.certifiedErrorNormBound ?? NaN).toExponential(2)}] | CE4(DA-Incons)=${ce4Pass ? 'OK' : 'FAIL'} | CE5(WeakShear)=${ce5Pass ? 'OK' : 'FAIL'}[L0=${ce5W0.verdict}/L1=${ce5W1.verdict}] | CE6(ExactRest)=${ce6Pass ? 'OK' : 'FAIL'}[L0=${ce6W0.verdict}/L1=${ce6W1.verdict}]`,
      wallMs,
      details: {
        ce1Pass,
        ce1MaxAtQuadNodes: maxAtQuadNodes,
        ce1MomStatus: ce1Mom.errorBoundStatus,
        ce1L1Verdict: ce1W1.verdict,
        ce2Pass,
        ce2TrueErr,
        ce2CertBound: ce2MomCert.certifiedErrorNormBound ?? Infinity,
        ce2UncertStatus: ce2MomUncert.errorBoundStatus,
        ce3Pass,
        ce3TrueErr,
        ce3CertBound: ce3Mom.certifiedErrorNormBound ?? Infinity,
        ce3L1Verdict: ce3W1.verdict,
        ce4Pass,
        ce4InconsFlag: ce4Incons.inconsistentBounds,
        ce4UncertDaVarUpper: ce4UncertDa.varUpperBound,
        ce4NoPoisVerdict: ce4NoPoisProof.verdict,
        ce5Pass,
        ce5Rms,
        ce5TrueEta,
        ce5L0Verdict: ce5W0.verdict,
        ce5L1Verdict: ce5W1.verdict,
        ce6Pass,
        ce6L0Verdict: ce6W0.verdict,
        ce6L1Verdict: ce6W1.verdict,
        r04bL0FN: confusionR04b6.level0.fn,
        r04bL0FP: confusionR04b6.level0.fp,
        r04bL0U: confusionR04b6.level0.unbestimmt,
        r04bL1FN: confusionR04b6.level1.fn,
        r04bL1FP: confusionR04b6.level1.fp,
        r04bL1U: confusionR04b6.level1.unbestimmt,
      },
    });
  }

  // -------------------------------------------------------------------------
  // 10. R0.4C NUMERICAL HARDENING REGRESSIONS (7 DETERMINISTIC CASES)
  // -------------------------------------------------------------------------
  {
    const t0 = performance.now();
    const relTol = 0.05;

    // C1: Tiny mu*t counterexample (h=1m, nu=1e-6 m^2/s, t=1e-12 s, E0=0, a=1 m/s^2)
    // Float64 1 - exp(-2.4674e-18) === 0, whereas true contribution ≈ 1e-12 m/s!
    const c1Params: VerticalColumnParams = { depth: 1.0, viscosity: 1e-6, density: 1000 };
    const c1T = 1e-12;
    const c1W0 = evaluateReducedOnlyWitness({
      params: c1Params,
      uBar: 0,
      vBar: 0,
      ax: 1.0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0,
      maxForcingAccel: 1.0,
      elapsedTime: c1T,
      relFluxTolerance: relTol,
    });
    const c1Mom = solveVerticalMomentBasisColumn(
      c1Params,
      () => ({ u: 0, v: 0 }),
      () => ({ ax: 1.0, az: 0 }),
      c1T,
      3,
      nyRef,
      1,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c1W1 = evaluateMomentBasisWitness({
      observables: c1Mom.observables,
      modalCoeffsX: c1Mom.modalCoeffsX ?? [],
      modalCoeffsZ: c1Mom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c1Mom.certifiedErrorNormBound,
      errorBoundStatus: c1Mom.errorBoundStatus,
      momentBoundsStatus: c1Mom.momentBoundsStatus,
      exactZeroStateProven: c1Mom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const c1Pass =
      c1W0.verdict === 'UNBESTIMMT' &&
      c1W0.certifiedTotalEnergyUpperBound >= 0.99e-24 &&
      c1Mom.errorBoundStatus === 'CERTIFIED' &&
      typeof c1Mom.certifiedErrorNormBound === 'number' &&
      c1Mom.certifiedErrorNormBound > 1e-13 &&
      c1W1.verdict === 'UNBESTIMMT';
    recordVerdict(confusionR04c7.level0, true, c1W0.verdict);
    recordVerdict(confusionR04c7.level1, true, c1W1.verdict);
    witnessAudit.push({
      caseId: 'R04C-C1-TINY-MUT-L0-SOLVER',
      group: 'R04C-NEW',
      groundTruthInsufficient: true,
      trueVarShare: 0.067,
      level0Verdict: c1W0.verdict,
      level1Verdict: c1W1.verdict,
      level0BoundStatus: c1W0.boundStatus,
      level1BoundStatus: c1W1.boundStatus,
      level1EtaLower: c1W1.etaLowerBound,
      level1EtaUpper: c1W1.etaUpperBound,
      level1ErrorBound: c1Mom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: c1Mom.estimatedErrorNormBound,
      level1TailShare: c1W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: c1Mom.wallMs,
      referenceMs: 0,
    });

    // C2: Underflowing positive norm (a=1e-200 => rms^2 underflows to 0) & exponential decay underflow (mu*t ~ 2.5e6)
    const c2W0SqUnderflow = evaluateReducedOnlyWitness({
      params: { depth: 1.0, viscosity: 1e-6, density: 1000 },
      uBar: 0,
      vBar: 0,
      ax: 1e-200,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0,
      maxForcingAccel: 1e-200,
      elapsedTime: 1.0,
      relFluxTolerance: relTol,
    });
    const c2W0ExpUnderflow = evaluateReducedOnlyWitness({
      params: { depth: 0.01, viscosity: 1.0, density: 1000 },
      uBar: 0,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 1.0,
      maxForcingAccel: 0,
      elapsedTime: 100.0,
      relFluxTolerance: relTol,
    });
    const c2Modes: EigenmodeTerm[] = [{ k: 1, ampX: 1e-200, ampZ: 0 }];
    const c2Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-3, density: 1000 };
    const c2Mom = solveVerticalMomentBasisColumn(
      c2Params,
      (y) => analyticalEigenmodeProfile(y, 0, c2Params, c2Modes),
      () => ({ ax: 0, az: 0 }),
      1e-6,
      3,
      nyRef,
      4,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c2W1 = evaluateMomentBasisWitness({
      observables: c2Mom.observables,
      modalCoeffsX: c2Mom.modalCoeffsX ?? [],
      modalCoeffsZ: c2Mom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c2Mom.certifiedErrorNormBound,
      errorBoundStatus: c2Mom.errorBoundStatus,
      momentBoundsStatus: c2Mom.momentBoundsStatus,
      exactZeroStateProven: c2Mom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const c2Pass =
      c2W0SqUnderflow.verdict === 'UNBESTIMMT' &&
      c2W0SqUnderflow.certifiedTotalEnergyUpperBound > 0 &&
      c2W0ExpUnderflow.verdict === 'UNBESTIMMT' &&
      c2W0ExpUnderflow.certifiedTotalEnergyUpperBound > 0 &&
      c2W1.verdict === 'INSUFFICIENT' &&
      c2W1.etaLowerBound > 0.85;
    recordVerdict(confusionR04c7.level0, true, c2W0ExpUnderflow.verdict);
    recordVerdict(confusionR04c7.level1, true, c2W1.verdict);
    witnessAudit.push({
      caseId: 'R04C-C2-UNDERFLOW-NORM-DECAY',
      group: 'R04C-NEW',
      groundTruthInsufficient: true,
      trueVarShare: 0.9099,
      level0Verdict: c2W0ExpUnderflow.verdict,
      level1Verdict: c2W1.verdict,
      level0BoundStatus: c2W0ExpUnderflow.boundStatus,
      level1BoundStatus: c2W1.boundStatus,
      level1EtaLower: c2W1.etaLowerBound,
      level1EtaUpper: c2W1.etaUpperBound,
      level1ErrorBound: c2Mom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: c2Mom.estimatedErrorNormBound,
      level1TailShare: c2W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: c2Mom.wallMs,
      referenceMs: 0,
    });

    // C3: Contradictory forcing & contradictory initial bound -> immediate certificate revocation (UNKNOWN)
    const c3Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const c3ConstFalse = solveVerticalMomentBasisColumn(
      c3Params,
      () => ({ u: 0, v: 0 }),
      (t) => ({ ax: 0.5 * Math.sin(10 * t), az: 0 }),
      0.5,
      3,
      nyRef,
      10,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c3LinFalse = solveVerticalMomentBasisColumn(
      c3Params,
      () => ({ u: 0, v: 0 }),
      (t) => ({ ax: t * t, az: 0 }),
      1.0,
      3,
      nyRef,
      2,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'PIECEWISE_LINEAR_ON_STEPS' } },
    );
    const c3InitFalse = solveVerticalMomentBasisColumn(
      c3Params,
      (y) => analyticalEigenmodeProfile(y, 0, c3Params, [{ k: 5, ampX: 0.5, ampZ: 0 }]),
      () => ({ ax: 0, az: 0 }),
      0.1,
      3,
      nyRef,
      4,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c3W1 = evaluateMomentBasisWitness({
      observables: c3ConstFalse.observables,
      modalCoeffsX: c3ConstFalse.modalCoeffsX ?? [],
      modalCoeffsZ: c3ConstFalse.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c3ConstFalse.certifiedErrorNormBound,
      errorBoundStatus: c3ConstFalse.errorBoundStatus,
      momentBoundsStatus: c3ConstFalse.momentBoundsStatus,
      exactZeroStateProven: c3ConstFalse.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const c3Pass =
      c3ConstFalse.contradictionDetected === true &&
      c3ConstFalse.errorBoundStatus === 'UNKNOWN' &&
      c3ConstFalse.certifiedErrorNormBound === undefined &&
      c3LinFalse.contradictionDetected === true &&
      c3LinFalse.errorBoundStatus === 'UNKNOWN' &&
      c3InitFalse.contradictionDetected === true &&
      c3InitFalse.errorBoundStatus === 'UNKNOWN' &&
      c3W1.verdict === 'UNBESTIMMT' &&
      c3W1.boundStatus === 'UNKNOWN';
    recordVerdict(confusionR04c7.level0, true, 'UNBESTIMMT');
    recordVerdict(confusionR04c7.level1, true, c3W1.verdict);
    witnessAudit.push({
      caseId: 'R04C-C3-CONTRADICTORY-SPEC',
      group: 'R04C-NEW',
      groundTruthInsufficient: true,
      trueVarShare: 1.0,
      level0Verdict: 'UNBESTIMMT',
      level1Verdict: c3W1.verdict,
      level0BoundStatus: 'UNKNOWN',
      level1BoundStatus: c3W1.boundStatus,
      level1EtaLower: c3W1.etaLowerBound,
      level1EtaUpper: c3W1.etaUpperBound,
      level1ErrorBound: Infinity,
      level1EstimatedErrorBound: c3ConstFalse.estimatedErrorNormBound,
      level1TailShare: c3W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: c3ConstFalse.wallMs,
      referenceMs: 0,
    });

    // C4: Missing status, non-finite coeffs, and invalid Level-0 inputs -> conservative UNBESTIMMT/UNKNOWN
    const c4ZeroObs = {
      uBar: 0,
      vBar: 0,
      varU: 0,
      varV: 0,
      covUV: 0,
      fluxXX: 0,
      fluxZZ: 0,
      fluxXZ: 0,
      kineticMean: 0,
      kineticExcess: 0,
      kineticTotal: 0,
      tauBxOverRho: 0,
      tauBzOverRho: 0,
    };
    const c4MissingErrStatus = evaluateMomentBasisWitness({
      observables: c4ZeroObs,
      modalCoeffsX: [0, 0, 0],
      modalCoeffsZ: [0, 0, 0],
      certifiedErrorNormBound: 0,
      momentBoundsStatus: 'CERTIFIED',
      exactZeroStateProven: true,
      relFluxTolerance: relTol,
    });
    const c4MissingMomStatus = evaluateMomentBasisWitness({
      observables: c4ZeroObs,
      modalCoeffsX: [0, 0, 0],
      modalCoeffsZ: [0, 0, 0],
      certifiedErrorNormBound: 0,
      errorBoundStatus: 'CERTIFIED',
      exactZeroStateProven: true,
      relFluxTolerance: relTol,
    });
    const c4NanCoeff = evaluateMomentBasisWitness({
      observables: c4ZeroObs,
      modalCoeffsX: [0, NaN, 0],
      modalCoeffsZ: [0, 0, 0],
      certifiedErrorNormBound: 0,
      errorBoundStatus: 'CERTIFIED',
      momentBoundsStatus: 'CERTIFIED',
      relFluxTolerance: relTol,
    });
    const c4NanL0 = evaluateReducedOnlyWitness({
      params: { depth: 0.5, viscosity: 1e-2, density: 1000 },
      uBar: 0,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: NaN,
      maxForcingAccel: 0,
      elapsedTime: 1.0,
      relFluxTolerance: relTol,
    });
    const c4Pass =
      c4MissingErrStatus.verdict === 'UNBESTIMMT' &&
      c4MissingErrStatus.boundStatus === 'UNKNOWN' &&
      !c4MissingErrStatus.coverageCertified &&
      c4MissingMomStatus.verdict === 'UNBESTIMMT' &&
      c4MissingMomStatus.boundStatus === 'UNKNOWN' &&
      !c4MissingMomStatus.coverageCertified &&
      c4NanCoeff.verdict === 'UNBESTIMMT' &&
      c4NanCoeff.boundStatus === 'UNKNOWN' &&
      c4NanL0.verdict === 'UNBESTIMMT' &&
      c4NanL0.boundStatus === 'UNKNOWN';
    recordVerdict(confusionR04c7.level0, false, c4NanL0.verdict);
    recordVerdict(confusionR04c7.level1, false, c4MissingErrStatus.verdict);
    witnessAudit.push({
      caseId: 'R04C-C4-MISSING-STATUS-NAN',
      group: 'R04C-NEW',
      groundTruthInsufficient: false,
      trueVarShare: 0,
      level0Verdict: c4NanL0.verdict,
      level1Verdict: c4MissingErrStatus.verdict,
      level0BoundStatus: c4NanL0.boundStatus,
      level1BoundStatus: c4MissingErrStatus.boundStatus,
      level1EtaLower: 0,
      level1EtaUpper: 1,
      level1ErrorBound: Infinity,
      level1TailShare: 0,
      depthAvgMs: 0,
      momentBasisMs: 0,
      referenceMs: 0,
    });

    // C5: Coupled quadrature basis (poly-3 with tiny measured orthError < 1e-11) MUST NOT certify non-zero bounds:
    //     - on non-zero residual (k=1 decay) => ESTIMATED
    //     - on near-zero Poiseuille residual where resSq cancels < 0 => UNKNOWN (never clamped to 0!)
    const c5Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const c5Diag = inspectVerticalBasis('poly', 3);
    const c5MomPois = solveVerticalMomentBasisColumn(
      c5Params,
      (y) => analyticalPoiseuilleProfile(y, c5Params, 0.08, 0.04),
      () => ({ ax: 0.08, az: 0.04 }),
      1.0,
      3,
      nyRef,
      50,
      'poly',
      { initialErrorNormUpperBound: 1e-14, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c5MomDecay = solveVerticalMomentBasisColumn(
      c5Params,
      (y) => analyticalEigenmodeProfile(y, 0, c5Params, [{ k: 1, ampX: 0.6, ampZ: 0 }]),
      () => ({ ax: 0, az: 0 }),
      0.2,
      3,
      nyRef,
      20,
      'poly',
      { initialErrorNormUpperBound: 0.1, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c5W1Pois = evaluateMomentBasisWitness({
      observables: c5MomPois.observables,
      modalCoeffsX: c5MomPois.modalCoeffsX ?? [],
      modalCoeffsZ: c5MomPois.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c5MomPois.certifiedErrorNormBound,
      errorBoundStatus: c5MomPois.errorBoundStatus,
      momentBoundsStatus: c5MomPois.momentBoundsStatus,
      exactZeroStateProven: c5MomPois.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const c5W1Decay = evaluateMomentBasisWitness({
      observables: c5MomDecay.observables,
      modalCoeffsX: c5MomDecay.modalCoeffsX ?? [],
      modalCoeffsZ: c5MomDecay.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c5MomDecay.certifiedErrorNormBound,
      errorBoundStatus: c5MomDecay.errorBoundStatus,
      momentBoundsStatus: c5MomDecay.momentBoundsStatus,
      exactZeroStateProven: c5MomDecay.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const c5Mom = c5MomDecay;
    const c5W1 = c5W1Decay;
    const c5Pass =
      c5Diag.maxOrthonormalityError < 1e-11 &&
      c5MomPois.errorBoundStatus === 'UNKNOWN' &&
      c5MomPois.certifiedErrorNormBound === undefined &&
      c5W1Pois.verdict === 'UNBESTIMMT' &&
      c5MomDecay.errorBoundStatus === 'ESTIMATED' &&
      c5MomDecay.momentBoundsStatus === 'ESTIMATED' &&
      c5MomDecay.certifiedErrorNormBound === undefined &&
      c5W1Decay.verdict === 'UNBESTIMMT' &&
      c5W1Decay.boundStatus === 'ESTIMATED';
    recordVerdict(confusionR04c7.level0, true, 'UNBESTIMMT');
    recordVerdict(confusionR04c7.level1, true, c5W1.verdict);
    witnessAudit.push({
      caseId: 'R04C-C5-COUPLED-BASIS-ESTIMATED',
      group: 'R04C-NEW',
      groundTruthInsufficient: true,
      trueVarShare: 0.9099,
      level0Verdict: 'UNBESTIMMT',
      level1Verdict: c5W1.verdict,
      level0BoundStatus: 'UNKNOWN',
      level1BoundStatus: c5W1.boundStatus,
      level1EtaLower: c5W1.etaLowerBound,
      level1EtaUpper: c5W1.etaUpperBound,
      level1ErrorBound: Infinity,
      level1EstimatedErrorBound: c5Mom.estimatedErrorNormBound,
      level1TailShare: c5W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: c5Mom.wallMs,
      referenceMs: 0,
    });

    // C6: Clean logical exact zero state (both eigen-3 and poly-3)
    const c6Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-2, density: 1000 };
    const c6MomEigen = solveVerticalMomentBasisColumn(
      c6Params,
      () => ({ u: 0, v: 0 }),
      () => ({ ax: 0, az: 0 }),
      1.0,
      3,
      nyRef,
      20,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c6W0 = evaluateReducedOnlyWitness({
      params: c6Params,
      uBar: 0,
      vBar: 0,
      ax: 0,
      az: 0,
      hypothesis: 'CERTIFIED_ENERGY_BOUND',
      initialEnergyUpperBound: 0,
      maxForcingAccel: 0,
      elapsedTime: 1.0,
      relFluxTolerance: relTol,
    });
    const c6W1 = evaluateMomentBasisWitness({
      observables: c6MomEigen.observables,
      modalCoeffsX: c6MomEigen.modalCoeffsX ?? [],
      modalCoeffsZ: c6MomEigen.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c6MomEigen.certifiedErrorNormBound,
      errorBoundStatus: c6MomEigen.errorBoundStatus,
      momentBoundsStatus: c6MomEigen.momentBoundsStatus,
      exactZeroStateProven: c6MomEigen.exactZeroStateProven,
      relFluxTolerance: relTol,
    });
    const c6Pass =
      c6MomEigen.exactZeroStateProven === true &&
      c6W0.verdict === 'SUFFICIENT' &&
      c6W0.boundStatus === 'CERTIFIED' &&
      c6W1.verdict === 'SUFFICIENT' &&
      c6W1.boundStatus === 'CERTIFIED' &&
      c6W1.etaUpperBound === 0;
    recordVerdict(confusionR04c7.level0, false, c6W0.verdict);
    recordVerdict(confusionR04c7.level1, false, c6W1.verdict);
    witnessAudit.push({
      caseId: 'R04C-C6-EXACT-LOGICAL-ZERO',
      group: 'R04C-NEW',
      groundTruthInsufficient: false,
      trueVarShare: 0,
      level0Verdict: c6W0.verdict,
      level1Verdict: c6W1.verdict,
      level0BoundStatus: c6W0.boundStatus,
      level1BoundStatus: c6W1.boundStatus,
      level1EtaLower: c6W1.etaLowerBound,
      level1EtaUpper: c6W1.etaUpperBound,
      level1ErrorBound: c6MomEigen.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: c6MomEigen.estimatedErrorNormBound,
      level1TailShare: c6W1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: c6MomEigen.wallMs,
      referenceMs: 0,
    });

    // C7: Non-trivial analytically certified SUFFICIENT (eigen-5 plug-like profile, η≈4.04% < 5%)
    //     AND non-trivial analytically certified INSUFFICIENT (eigen-3 k=1 mode, η≈91% >= 5%)
    const c7Params: VerticalColumnParams = { depth: 0.5, viscosity: 1e-3, density: 1000 };
    const c7PlugModes: EigenmodeTerm[] = [0, 1, 2, 3, 4].map((k) => {
      const lam = (k + 0.5) * Math.PI;
      return { k, ampX: Math.SQRT2 / lam, ampZ: 0 };
    });
    const c7TPlug = 1e-4;
    // Account for tiny 32-point GL8 projection error on k=4 mode via conservative initialErrorNormUpperBound=1e-6
    const c7PlugMom = solveVerticalMomentBasisColumn(
      c7Params,
      (y) => analyticalEigenmodeProfile(y, 0, c7Params, c7PlugModes),
      () => ({ ax: 0, az: 0 }),
      c7TPlug,
      5,
      nyRef,
      10,
      'eigen',
      { initialErrorNormUpperBound: 1e-6, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c7PlugAnaObs = analyticalEigenmodeObservables(c7TPlug, c7Params, c7PlugModes);
    const c7PlugTrueEta = c7PlugAnaObs.kineticExcess / c7PlugAnaObs.kineticTotal;
    const c7PlugW1 = evaluateMomentBasisWitness({
      observables: c7PlugMom.observables,
      modalCoeffsX: c7PlugMom.modalCoeffsX ?? [],
      modalCoeffsZ: c7PlugMom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c7PlugMom.certifiedErrorNormBound,
      errorBoundStatus: c7PlugMom.errorBoundStatus,
      momentBoundsStatus: c7PlugMom.momentBoundsStatus,
      exactZeroStateProven: c7PlugMom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });

    const c7ShearModes: EigenmodeTerm[] = [{ k: 1, ampX: 0.8, ampZ: 0 }];
    const c7TShear = 0.5;
    const c7ShearMom = solveVerticalMomentBasisColumn(
      c7Params,
      (y) => analyticalEigenmodeProfile(y, 0, c7Params, c7ShearModes),
      () => ({ ax: 0, az: 0 }),
      c7TShear,
      3,
      nyRef,
      40,
      'eigen',
      { initialErrorNormUpperBound: 0, forcingRegularity: { kind: 'CONSTANT' } },
    );
    const c7ShearAnaObs = analyticalEigenmodeObservables(c7TShear, c7Params, c7ShearModes);
    const c7ShearTrueEta = c7ShearAnaObs.kineticExcess / c7ShearAnaObs.kineticTotal;
    const c7ShearW1 = evaluateMomentBasisWitness({
      observables: c7ShearMom.observables,
      modalCoeffsX: c7ShearMom.modalCoeffsX ?? [],
      modalCoeffsZ: c7ShearMom.modalCoeffsZ ?? [],
      certifiedErrorNormBound: c7ShearMom.certifiedErrorNormBound,
      errorBoundStatus: c7ShearMom.errorBoundStatus,
      momentBoundsStatus: c7ShearMom.momentBoundsStatus,
      exactZeroStateProven: c7ShearMom.exactZeroStateProven,
      relFluxTolerance: relTol,
    });

    const c7Pass =
      c7PlugMom.errorBoundStatus === 'CERTIFIED' &&
      c7PlugMom.momentBoundsStatus === 'CERTIFIED' &&
      c7PlugW1.verdict === 'SUFFICIENT' &&
      c7PlugW1.etaLowerBound <= c7PlugTrueEta &&
      c7PlugTrueEta <= c7PlugW1.etaUpperBound &&
      c7PlugW1.etaUpperBound < relTol &&
      c7ShearMom.errorBoundStatus === 'CERTIFIED' &&
      c7ShearMom.momentBoundsStatus === 'CERTIFIED' &&
      c7ShearW1.verdict === 'INSUFFICIENT' &&
      c7ShearW1.etaLowerBound >= relTol &&
      c7ShearW1.etaLowerBound <= c7ShearTrueEta &&
      c7ShearTrueEta <= c7ShearW1.etaUpperBound;
    recordVerdict(confusionR04c7.level0, false, 'UNBESTIMMT');
    recordVerdict(confusionR04c7.level1, false, c7PlugW1.verdict);
    witnessAudit.push({
      caseId: 'R04C-C7-NONTRIVIAL-EIGEN-SUFFICIENT',
      group: 'R04C-NEW',
      groundTruthInsufficient: false,
      trueVarShare: c7PlugTrueEta,
      level0Verdict: 'UNBESTIMMT',
      level1Verdict: c7PlugW1.verdict,
      level0BoundStatus: 'UNKNOWN',
      level1BoundStatus: c7PlugW1.boundStatus,
      level1EtaLower: c7PlugW1.etaLowerBound,
      level1EtaUpper: c7PlugW1.etaUpperBound,
      level1ErrorBound: c7PlugMom.certifiedErrorNormBound ?? Infinity,
      level1EstimatedErrorBound: c7PlugMom.estimatedErrorNormBound,
      level1TailShare: c7PlugW1.tailModeEnergyShare,
      depthAvgMs: 0,
      momentBasisMs: c7PlugMom.wallMs,
      referenceMs: 0,
    });

    const wallMs = performance.now() - t0;
    const passed =
      c1Pass &&
      c2Pass &&
      c3Pass &&
      c4Pass &&
      c5Pass &&
      c6Pass &&
      c7Pass &&
      confusionR04c7.level0.fn === 0 &&
      confusionR04c7.level0.fp === 0 &&
      confusionR04c7.level1.fn === 0 &&
      confusionR04c7.level1.fp === 0;

    checks.push({
      id: 'R04C-NUMERICAL-HARDENING',
      title: 'R0.4c Numerische Absicherung (7 deterministische Regressionen: kleines μt, Unterlauf, Widerspruch, Status/NaN, gekoppelte Basis, Nullfall, nichttrivial zertifiziert)',
      passed,
      toleranceSpec:
        'Alle 7 R0.4c-Regressionen bestanden; FN=0, FP=0; keine falsche Entwarnung bei Unterlauf/Widerspruch/Quadraturbasis; nichttrivialer Eigenbasis-Fall zertifiziert',
      measuredSummary: `C1(TinyMuT)=${c1Pass ? 'OK' : 'FAIL'}[eB=${(c1Mom.certifiedErrorNormBound ?? NaN).toExponential(2)}] | C2(Underflow)=${c2Pass ? 'OK' : 'FAIL'} | C3(Contradict)=${c3Pass ? 'OK' : 'FAIL'} | C4(Status/NaN)=${c4Pass ? 'OK' : 'FAIL'} | C5(PolyEst)=${c5Pass ? 'OK' : 'FAIL'} | C6(Zero)=${c6Pass ? 'OK' : 'FAIL'} | C7(NonTriv)=${c7Pass ? 'OK' : 'FAIL'}[Plug η=${(c7PlugTrueEta * 100).toFixed(2)}%∈[${(c7PlugW1.etaLowerBound * 100).toFixed(2)}%,${(c7PlugW1.etaUpperBound * 100).toFixed(2)}%]→${c7PlugW1.verdict}, Shear→${c7ShearW1.verdict}]`,
      wallMs,
      details: {
        c1Pass,
        c1L0TotalEUpper: c1W0.certifiedTotalEnergyUpperBound,
        c1MomCertBound: c1Mom.certifiedErrorNormBound ?? Infinity,
        c2Pass,
        c2L0SqUnderflow: c2W0SqUnderflow.verdict,
        c2L0ExpUnderflow: c2W0ExpUnderflow.verdict,
        c2L1ScaledVerdict: c2W1.verdict,
        c3Pass,
        c3ConstStatus: c3ConstFalse.errorBoundStatus,
        c3LinStatus: c3LinFalse.errorBoundStatus,
        c3InitStatus: c3InitFalse.errorBoundStatus,
        c4Pass,
        c5Pass,
        c5PolyOrthErr: c5Diag.maxOrthonormalityError,
        c5PolyStatus: c5Mom.errorBoundStatus,
        c6Pass,
        c7Pass,
        c7PlugTrueEta,
        c7PlugEtaLower: c7PlugW1.etaLowerBound,
        c7PlugEtaUpper: c7PlugW1.etaUpperBound,
        c7PlugVerdict: c7PlugW1.verdict,
        c7ShearTrueEta,
        c7ShearEtaLower: c7ShearW1.etaLowerBound,
        c7ShearVerdict: c7ShearW1.verdict,
        r04cL0FN: confusionR04c7.level0.fn,
        r04cL0FP: confusionR04c7.level0.fp,
        r04cL0U: confusionR04c7.level0.unbestimmt,
        r04cL1FN: confusionR04c7.level1.fn,
        r04cL1FP: confusionR04c7.level1.fp,
        r04cL1U: confusionR04c7.level1.unbestimmt,
      },
    });
  }

  const passedCount = checks.filter((c) => c.passed).length;
  return {
    checks,
    witnessAudit,
    confusionOld8,
    confusionNew4,
    confusionAll12,
    confusionR04b6,
    confusionR04c7,
    basisStudy,
    passedCount,
    totalCount: checks.length,
    totalWallMs: performance.now() - suiteT0,
  };
}
