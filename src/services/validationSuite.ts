import { DEFAULT_CONFIG } from '../constants';
import { WaterEngine, WORLD_SIZE } from './waterEngine';
import { verifyBSplineStencilAt } from './particleSolvers';
import {
  benchmarkLosslessCompression,
  runConservativeAmrBoundaryTest,
  runPersistentOffscreenWorldBench,
  runSolverBoundaryCouplingTest,
} from './voxelScaleLab';
import {
  runFeschFragmentationBenchmark,
  runFeschLongTermValidation,
  runFeschPhysicsMechanicsTest,
} from './feschResearchLab';
import type { SimulationConfig, SolverMode, ValidationTestResult } from '../types';

export const VALIDATION_SUITE_TEST_COUNT = 15;

function sampleBilinear(field: Float32Array, n: number, u: number, v: number): number {
  const gx = Math.max(0, Math.min(n - 1, u * (n - 1)));
  const gz = Math.max(0, Math.min(n - 1, v * (n - 1)));
  const x0 = Math.floor(gx);
  const z0 = Math.floor(gz);
  const x1 = Math.min(n - 1, x0 + 1);
  const z1 = Math.min(n - 1, z0 + 1);
  const tx = gx - x0;
  const tz = gz - z0;
  const v00 = field[z0 * n + x0];
  const v10 = field[z0 * n + x1];
  const v01 = field[z1 * n + x0];
  const v11 = field[z1 * n + x1];
  return (1 - tx) * (1 - tz) * v00 + tx * (1 - tz) * v10 + (1 - tx) * tz * v01 + tx * tz * v11;
}

function computeErrorNormsAgainstReference(
  coarse: Float32Array,
  nCoarse: number,
  ref: Float32Array,
  nRef: number,
): { l1: number; l2: number; linf: number } {
  let sumAbs = 0;
  let sumSq = 0;
  let maxAbs = 0;
  const count = nRef * nRef;
  for (let z = 0; z < nRef; z++) {
    const v = z / (nRef - 1);
    for (let x = 0; x < nRef; x++) {
      const u = x / (nRef - 1);
      const valC = sampleBilinear(coarse, nCoarse, u, v);
      const err = Math.abs(valC - ref[z * nRef + x]);
      sumAbs += err;
      sumSq += err * err;
      if (err > maxAbs) maxAbs = err;
    }
  }
  return {
    l1: sumAbs / count,
    l2: Math.sqrt(sumSq / count),
    linf: maxAbs,
  };
}

export async function runScientificValidationSuite(
  seed: number,
  onProgress?: (label: string) => void,
): Promise<ValidationTestResult[]> {
  const results: ValidationTestResult[] = [];
  const dt = 1 / 60;

  // TEST 1: Hydrostatic Equilibrium (Pressure + Quiescence), Mass Conservation (all 6 solvers) & Darcy Flow
  onProgress?.('Test 1/15: Hydrostatik (Druck/Ruhe), Masse & Darcy-Fluss…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const solvers: SolverMode[] = ['swe', 'sph', 'pbf', 'flip', 'apic', 'mpm'];
    const summaries: string[] = [];
    let allPassed = true;
    let hydroPressureErrPct = 0;
    let hydroMaxVel = 0;
    let hydroProbeKpa = 0;
    let hydroRefKpa = 0;
    let darcyMassErrPct = 0;

    // 1a) Exact hydrostatic pressure & quiescence check on flat SWE (K_s = 0)
    {
      const cfgHydro: SimulationConfig = {
        ...DEFAULT_CONFIG,
        presetId: 'hydrostatic_ref',
        solverMode: 'swe',
        gridSize: 32,
        particleCount: 256,
        adaptiveCfl: true,
        inflowRate: 0,
        permeabilityKs: 0,
        erosionRate: 0,
        windSpeed: 0,
        buoyancyEnabled: false,
        obstacleLayout: 'none',
        seed,
      };
      const engH = new WaterEngine(cfgHydro);
      const h0 = engH.water[engH.worldToIndex(0, 0)];
      hydroRefKpa = (cfgHydro.waterDensity * cfgHydro.gravity * h0) / 1000;
      for (let i = 0; i < 45; i++) engH.step(dt, cfgHydro, { enforceRealtimeBudget: false });
      const probe = engH.sampleProbe(0, 0, cfgHydro);
      const telH = engH.collectTelemetry(60, 0, cfgHydro, { x: 0, z: 0 });
      hydroProbeKpa = probe.pressureKpa;
      hydroPressureErrPct =
        (Math.abs(hydroProbeKpa - hydroRefKpa) / Math.max(1e-6, hydroRefKpa)) * 100;
      hydroMaxVel = telH.conservation.maxVelocityMs;
      if (
        hydroPressureErrPct > 1.0 ||
        hydroMaxVel > 0.02 ||
        telH.conservation.hasNaN ||
        Math.abs(telH.conservation.massErrorPct) > 0.05
      ) {
        allPassed = false;
      }
    }

    // 1b) Mass conservation & zero non-finite across all 6 solvers + Darcy (SWE K_s = 0.04)
    for (const s of solvers) {
      const cfg: SimulationConfig = {
        ...DEFAULT_CONFIG,
        presetId: 'hydrostatic_ref',
        solverMode: s,
        gridSize: 32,
        particleCount: 256,
        adaptiveCfl: true,
        inflowRate: 0,
        permeabilityKs: s === 'swe' ? 0.04 : 0,
        erosionRate: 0,
        windSpeed: 0,
        buoyancyEnabled: false,
        obstacleLayout: 'none',
        seed,
      };
      const eng = new WaterEngine(cfg);
      for (let i = 0; i < 45; i++) eng.step(dt, cfg, { enforceRealtimeBudget: false });
      const tel = eng.collectTelemetry(60, 0, cfg, { x: 0, z: 0 });
      const err = Math.abs(tel.conservation.massErrorPct);
      const nf = tel.conservation.firstNonFinite;
      if (s === 'swe') darcyMassErrPct = err;
      if (err > 0.1 || tel.conservation.hasNaN || nf) {
        allPassed = false;
      }
      summaries.push(
        nf
          ? `${s.toUpperCase()}: FAIL(step ${nf.step} ${nf.field}[${nf.index}])`
          : `${s.toUpperCase()}: ${err.toFixed(3)}%`,
      );
    }

    results.push({
      id: 'VAL-HYDRO-MASS',
      title: 'Hydrostatik (Druck/Ruhe), Masse & Darcy-Fluss (6 Solver)',
      category: 'Erhaltung',
      passed: allPassed,
      measuredSummary: `P=${hydroProbeKpa.toFixed(2)} kPa (ΔP=${hydroPressureErrPct.toFixed(2)}%, v_max=${hydroMaxVel.toFixed(4)} m/s) | Darcy ΔM=${darcyMassErrPct.toFixed(3)}% | ${summaries.join(' | ')}`,
      referenceSummary: `Analytisch: P = ρ·g·h = ${hydroRefKpa.toFixed(2)} kPa (ΔP < 1%), v_max < 0.02 m/s, ΔM < 0.1%, 0 NaN`,
      details:
        'Prüft hydrostatischen Druck P=ρ·g·h und Ruhezustand (v≈0) im geschlossenen Becken, paarweisen Darcy-Grundwasserfluss (K_s=0.04) sowie Massenerhaltung und vollständige Finitheitsprüfung aller Zustandsfelder über alle 6 Solver.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 2: Ritter (1892) Analytical Dry-Bed Dam-Break Wavefront Velocity Comparison (SWE)
  onProgress?.('Test 2/15: Ritter-Dammbruch (1892) Wellenfront vs. SWE…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const h0 = 1.4;
    const cfg: SimulationConfig = {
      ...DEFAULT_CONFIG,
      presetId: 'hydrostatic_ref',
      solverMode: 'swe',
      gridSize: 48,
      adaptiveCfl: true,
      obstacleLayout: 'none',
      erosionRate: 0,
      permeabilityKs: 0,
      viscosity: 0.0005,
      windSpeed: 0,
      buoyancyEnabled: false,
      seed,
    };
    const eng = new WaterEngine(cfg);
    // Construct clean flat-bed dry-downstream dam break: x < 0 has h = h0, x >= 0 is dry
    const n = eng.n;
    const mid = Math.floor(n / 2);
    eng.terrain.fill(0);
    eng.initialTerrain.fill(0);
    eng.water.fill(0);
    eng.velX.fill(0);
    eng.velZ.fill(0);
    eng.fluxL.fill(0);
    eng.fluxR.fill(0);
    eng.fluxT.fill(0);
    eng.fluxB.fill(0);
    for (let z = 0; z < n; z++) {
      for (let x = 0; x < mid; x++) {
        eng.water[z * n + x] = h0;
      }
    }
    eng.setReferenceState(cfg, h0);

    const zMid = Math.floor(n / 2);
    const xDamStart = ((mid - 1) / (n - 1) - 0.5) * WORLD_SIZE;
    let frontX = xDamStart;
    let measuredFrontSpeed = 0;
    let frontSampleTime = 0;
    let peakVel = 0;
    let peakCfl = 0;
    let hasNaN = false;

    for (let i = 0; i < 60; i++) {
      eng.step(dt, cfg, { enforceRealtimeBudget: false });
      const tel = eng.collectTelemetry(60, 0, cfg, { x: 0, z: 0 });
      if (tel.conservation.maxVelocityMs > peakVel) peakVel = tel.conservation.maxVelocityMs;
      if (tel.conservation.cflNumber > peakCfl) peakCfl = tel.conservation.cflNumber;
      if (tel.conservation.hasNaN) hasNaN = true;

      // Track dry-bed wavefront along centerline zMid before it hits the right wall
      let maxWetX = mid - 1;
      for (let x = mid; x < n - 1; x++) {
        if (eng.water[zMid * n + x] > 0.015) maxWetX = x;
      }
      const curX = (maxWetX / (n - 1) - 0.5) * WORLD_SIZE;
      if (curX > frontX && curX < 4.1 && eng.time > 0.15) {
        frontX = curX;
        frontSampleTime = eng.time;
        measuredFrontSpeed = (frontX - xDamStart) / frontSampleTime;
      }
    }

    const ritterRef = 2 * Math.sqrt(cfg.gravity * h0);
    const frontRatio = measuredFrontSpeed / ritterRef;
    const passed =
      !hasNaN &&
      peakCfl <= 0.5 &&
      measuredFrontSpeed >= ritterRef * 0.4 &&
      measuredFrontSpeed <= ritterRef * 1.15;

    results.push({
      id: 'VAL-RITTER-DAM',
      title: 'Dammbruch-Wellenfront vs. Ritter-Lösung (1892)',
      category: 'Analytisch',
      passed,
      measuredSummary: `Wellenfront u_front=${measuredFrontSpeed.toFixed(2)} m/s (${(frontRatio * 100).toFixed(0)}% Ritter, t=${frontSampleTime.toFixed(2)}s) | v_max=${peakVel.toFixed(2)} m/s | CFL_max=${peakCfl.toFixed(3)}`,
      referenceSummary: `Analytisch (reibungsfrei, trockenes Bett): u_Ritter = 2√(g·h₀) = ${ritterRef.toFixed(2)} m/s (Gate: 40–115 %, CFL ≤ 0.50)`,
      details:
        'Misst die reale Ausbreitungsgeschwindigkeit u_front = Δx_front/Δt der trockenen Dammbruch-Wellenfront auf ebenem Bett (h₀=1,40 m) und vergleicht sie ehrlich mit Ritter (1892). Pipe-Flux + Manning-Reibung/Lax-Friedrichs liegt erwartungsgemäß unter der reibungsfreien Obergrenze.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 3: Spatial Convergence Order (L1, L2, L_inf & empirical order p) across 32² -> 64² vs 80² ref
  onProgress?.('Test 3/15: L1/L2/L∞-Fehlernormen & Konvergenzordnung p…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const runGrid = (sz: 32 | 64 | 80) => {
      const cfg: SimulationConfig = {
        ...DEFAULT_CONFIG,
        presetId: 'dam_flood',
        solverMode: 'swe',
        gridSize: sz,
        adaptiveCfl: true,
        erosionRate: 0,
        permeabilityKs: 0,
        windSpeed: 0,
        obstacleLayout: 'none',
        seed,
      };
      const eng = new WaterEngine(cfg);
      for (let i = 0; i < 35; i++) eng.step(dt, cfg, { enforceRealtimeBudget: false });
      return eng;
    };

    const eng32 = runGrid(32);
    const eng64 = runGrid(64);
    const eng80 = runGrid(80);

    const norms32 = computeErrorNormsAgainstReference(eng32.water, 32, eng80.water, 80);
    const norms64 = computeErrorNormsAgainstReference(eng64.water, 64, eng80.water, 80);
    const empiricalOrderP =
      norms64.l2 > 1e-7 && norms32.l2 > norms64.l2
        ? Math.log(norms32.l2 / norms64.l2) / Math.log(2)
        : 0;
    const passed = norms64.l2 < norms32.l2 && empiricalOrderP > 0.3;

    results.push({
      id: 'VAL-GRID-CONV',
      title: 'Fehlernormen (L₁, L₂, L∞) & Konvergenzordnung p (SWE)',
      category: 'Konvergenz',
      passed,
      measuredSummary: `L₂(32²)=${norms32.l2.toFixed(4)}m → L₂(64²)=${norms64.l2.toFixed(4)}m | L₁=${norms64.l1.toFixed(4)}m | L∞=${norms64.linf.toFixed(3)}m | p=${empiricalOrderP.toFixed(2)}`,
      referenceSummary: 'Referenzgitter: 80×80 SWE · Erwartet: monotone Fehlerabnahme (p ≈ 1–2)',
      details:
        'Vergleicht das Wasserhöhenfeld h(x,z) der Gitter 32² und 64² bei exakt identischer integrierter Zeit gegen das 80²-Referenzgitter.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 4: Long-Term Stability & Substep-Invariant Damping Stress Test (300 steps = 5.000 s exact)
  onProgress?.('Test 4/15: Langzeitstabilität (300 Schritte @ 64×64, g=16)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const cfg: SimulationConfig = {
      ...DEFAULT_CONFIG,
      presetId: 'tsunami_coast',
      solverMode: 'swe',
      gridSize: 64,
      gravity: 16.0,
      adaptiveCfl: true,
      seed,
    };
    const eng = new WaterEngine(cfg);
    let maxSubsteps = 1;
    let hasNaN = false;
    let finalMassErr = 0;
    for (let i = 0; i < 300; i++) {
      eng.step(dt, cfg, { enforceRealtimeBudget: false });
      if (eng.lastSubstepsUsed > maxSubsteps) maxSubsteps = eng.lastSubstepsUsed;
      if (eng.firstNonFinite) hasNaN = true;
    }
    const telFinal = eng.collectTelemetry(60, 0, cfg, { x: 0, z: 0 });
    if (telFinal.conservation.hasNaN) hasNaN = true;
    finalMassErr = telFinal.conservation.massErrorPct;
    const peakCfl = eng.maxCflObserved;
    const timeDebt = eng.timeDebtSec;

    const passed = !hasNaN && peakCfl <= 0.5 && timeDebt < 1e-6 && Math.abs(finalMassErr) < 0.1;
    results.push({
      id: 'VAL-CFL-LONGTERM',
      title: 'Langzeitstabilität (300 Schritte, Tsunami @ 64×64, g=16)',
      category: 'Stabilität',
      passed,
      measuredSummary: `Max. CFL: ${peakCfl.toFixed(3)} (max. ${maxSubsteps}× Substeps) | t_int=${eng.time.toFixed(3)}s (Schuld=${timeDebt.toFixed(4)}s) | ΔM=${finalMassErr.toFixed(3)}% | NaN: ${hasNaN ? 'JA' : 'Nein'}`,
      referenceSummary: 'CFL_max ≤ 0.50, Zeitschuld = 0.000 s, ΔM < 0.1 % über 5,000 s',
      details:
        '300-Schritte-Langzeittest unter extremer Gravitation (g=16 m/s²) und Küsten-Tsunami mit konsistentem CFL-Gate ≤ 0.50 ohne verworfene Substeps.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 5: Conservative Coarse/Fine Resolution Boundary Transition (Berger & Colella 1989 Refluxing)
  onProgress?.('Test 5/10: Auflösungs-Grenze (Berger-Colella Refluxing)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const amr = runConservativeAmrBoundaryTest();
    results.push({
      id: 'VAL-AMR-REFLUX',
      title: 'Auflösungs-Grenze: Berger-Colella Refluxing (1,0m ↔ 0,5m)',
      category: 'Grenzen',
      passed: amr.passed,
      measuredSummary: `ΔM über Grenze: ${amr.massErrorPct.toFixed(6)}% | Fluss-Residuum: ${amr.momentumBalanceResidual.toFixed(6)} (${amr.steps} Schritte)`,
      referenceSummary: 'Berger & Colella (1989) Refluxing: ΔM = 0.000 %, F_grob = F_fein',
      details:
        'Koppelt ein grobes Gitter (dx=1,0 m) und ein doppelt so feines Gitter (dx=0,5 m) über identische Grenzflächen-Flüsse ohne Massen- oder Impulsverlust.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 6: Conservative Solver-to-Solver Boundary Coupling (Eulerian SWE <-> Lagrangian 3D Particles)
  onProgress?.('Test 6/10: Solver-Grenze (SWE ↔ 3D-Partikel Masse & Impuls)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const cpl = runSolverBoundaryCouplingTest();
    results.push({
      id: 'VAL-SOLVER-BOUNDARY',
      title: 'Solver-Grenze: SWE ↔ 3D-Partikel (Masse & Impuls)',
      category: 'Grenzen',
      passed: cpl.passed,
      measuredSummary: `ΔM: ${cpl.massErrorPct.toFixed(6)}% | ΔP_x: ${cpl.momentumErrorPct.toFixed(6)}% (${cpl.particlesSpawned}→${cpl.particlesReabsorbed} Partikel)`,
      referenceSummary: 'Konservative Euler↔Lagrange-Übergabe: ΔM = 0.000 %, ΔP = 0.000 %',
      details:
        'Extrahiert Gischt-Partikel konservativ aus einem SWE-Wellenkamm und integriert sie nach ballistischem Flug wieder in das SWE-Feld zurück.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 7: Solver-Specific APIC vs. FLIP Angular Momentum / Vortex Preservation (with affine L_y)
  onProgress?.('Test 7/15: Solverspezifisch: APIC vs. FLIP Drehimpuls-Wirbel…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const omega = 1.4;
    const runVortex = (mode: 'apic' | 'flip') => {
      const cfg: SimulationConfig = {
        ...DEFAULT_CONFIG,
        presetId: 'hydrostatic_ref',
        solverMode: mode,
        gridSize: 32,
        particleCount: 256,
        gravity: 0,
        viscosity: 0,
        windSpeed: 0,
        obstacleLayout: 'none',
        seed,
      };
      const eng = new WaterEngine(cfg);
      const ps = eng.particleSolver;
      ps.affineC.fill(0);
      // Place particles in a clean interior rotating disc (away from walls/floor)
      const rings = 8;
      const perRing = Math.ceil(ps.count / rings);
      let idx = 0;
      for (let r = 0; r < rings && idx < ps.count; r++) {
        const radius = 0.4 + (r / (rings - 1)) * 2.0;
        const yLayer = 1.8 + ((r % 3) * 0.35);
        for (let k = 0; k < perRing && idx < ps.count; k++) {
          const theta = (k / perRing) * Math.PI * 2 + r * 0.27;
          const rx = Math.cos(theta) * radius;
          const rz = Math.sin(theta) * radius;
          const i3 = idx * 3;
          const i9 = idx * 9;
          ps.pos[i3] = rx;
          ps.pos[i3 + 1] = yLayer;
          ps.pos[i3 + 2] = rz;
          // Rigid-body rotation around Y-axis: v = (-omega*z, 0, omega*x)
          ps.vel[i3] = -omega * rz;
          ps.vel[i3 + 1] = 0;
          ps.vel[i3 + 2] = omega * rx;
          if (mode === 'apic') {
            // Matching velocity gradient C = dv/dx: C_xz = -omega, C_zx = +omega
            ps.affineC[i9 + 2] = -omega;
            ps.affineC[i9 + 6] = omega;
          }
          idx++;
        }
      }
      const l0 = ps.computeTotalAngularMomentumY();
      for (let s = 0; s < 25; s++) eng.step(dt, cfg, { enforceRealtimeBudget: false });
      const lEnd = ps.computeTotalAngularMomentumY();
      const nf = eng.firstNonFinite ?? ps.firstNonFinite;
      const retentionPct =
        Number.isFinite(lEnd.total) && Math.abs(l0.total) > 1e-6
          ? (Math.abs(lEnd.total) / Math.abs(l0.total)) * 100
          : Number.NaN;
      return {
        retentionPct,
        affineSharePct:
          Math.abs(lEnd.total) > 1e-6 ? (Math.abs(lEnd.affine) / Math.abs(lEnd.total)) * 100 : 0,
        hasNaN: Boolean(nf) || !Number.isFinite(retentionPct),
      };
    };

    const apicRes = runVortex('apic');
    const flipRes = runVortex('flip');
    const passed =
      !apicRes.hasNaN &&
      !flipRes.hasNaN &&
      apicRes.retentionPct > 50 &&
      flipRes.retentionPct > 20;

    results.push({
      id: 'VAL-APIC-VORTEX',
      title: 'Solver-Test: APIC vs. FLIP Drehimpulserhaltung (L_y inkl. affin)',
      category: 'Solver-Test',
      passed,
      measuredSummary: `APIC L_y: ${apicRes.retentionPct.toFixed(1)}% (affin ${apicRes.affineSharePct.toFixed(1)}%) | FLIP L_y: ${flipRes.retentionPct.toFixed(1)}% (25 Schr., 0 NaN)`,
      referenceSummary: 'Jiang et al. (2015) APIC: L_y = L_orbital + m·D_p·(C_zx − C_xz), 0 NaN',
      details:
        'Echte 3D-Innenraum-Rotation (r ≤ 2,4 m, g=0, ν=0) ohne Wandreibung. Misst den vollständigen Drehimpuls inkl. affinem Drehimpulsanteil (Transfererhaltung ohne Druckprojektion getrennt in REG-APIC-TRANSFER).',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 8: Solver-Specific MLS-MPM Phase Transition (Neo-Hookean Ice -12°C vs Newtonian Water +20°C)
  onProgress?.('Test 8/15: Solverspezifisch: MLS-MPM Eis (−12°C) vs. Wasser (+20°C)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const runMpmTemp = (tempC: number) => {
      const cfg: SimulationConfig = {
        ...DEFAULT_CONFIG,
        presetId: 'dam_flood',
        solverMode: 'mpm',
        gridSize: 32,
        particleCount: 256,
        temperatureC: tempC,
        obstacleLayout: 'none',
        seed,
      };
      const eng = new WaterEngine(cfg);
      const tel0 = eng.collectTelemetry(60, 0, cfg, { x: 0, z: 0 });
      const eTotal0 = tel0.conservation.totalEnergyJ;
      for (let s = 0; s < 25; s++) eng.step(dt, cfg, { enforceRealtimeBudget: false });
      const tel = eng.collectTelemetry(60, 0, cfg, { x: 0, z: 0 });
      return {
        ek: tel.conservation.kineticEnergyJ,
        ep: tel.conservation.potentialEnergyJ,
        eEl: tel.conservation.elasticEnergyJ ?? 0,
        eTotal: tel.conservation.totalEnergyJ,
        eTotal0,
        maxV: tel.conservation.maxVelocityMs,
        hasNaN: tel.conservation.hasNaN,
      };
    };

    const ice = runMpmTemp(-12);
    const liquid = runMpmTemp(20);
    const energyBounded =
      ice.eTotal <= ice.eTotal0 * 1.15 && liquid.eTotal <= liquid.eTotal0 * 1.15;
    const passed =
      !ice.hasNaN &&
      !liquid.hasNaN &&
      energyBounded &&
      ice.eEl > 1.0 &&
      ice.ek < liquid.ek;

    results.push({
      id: 'VAL-MPM-PHASE',
      title: 'Solver-Test: MLS-MPM Materialgesetz (Neo-Hooke-Eis vs. Wasser)',
      category: 'Solver-Test',
      passed,
      measuredSummary: `Eis (−12°C): E_kin=${ice.ek.toFixed(0)} J, E_el=${ice.eEl.toFixed(0)} J (E_ges=${ice.eTotal.toFixed(0)}/${ice.eTotal0.toFixed(0)} J) | Wasser (+20°C): E_kin=${liquid.ek.toFixed(0)} J (E_ges=${liquid.eTotal.toFixed(0)} J)`,
      referenceSummary: 'Neo-Hooke-Deformationsgradient F_p: E_el > 0, E_kin(Eis) < E_kin(Wasser), Energie beschränkt',
      details:
        'Speichert den elastischen Deformationsgradienten F_p pro Partikel und berechnet Neo-Hooke-Kirchhoff-Spannung τ = μ(F·Fᵀ−I)+λ·ln(J)·I (Hinweis: numerisch skalierte Steifigkeit für explizite Stabilität bei dt=1/60s).',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 9: Lossless Voxel State Compression Round-Trip Verification
  onProgress?.('Test 9/15: Verlustfreie Kompression (RLE / 3-Bit / Delta-XOR)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const cfg: SimulationConfig = { ...DEFAULT_CONFIG, voxelMode: true, seed };
    const eng = new WaterEngine(cfg);
    eng.step(dt, cfg, { enforceRealtimeBudget: false });
    const prev = new Uint8Array(eng.voxels);
    for (let i = 0; i < prev.length; i += 97) prev[i] = prev[i] === 4 ? 0 : 4;
    const comp = benchmarkLosslessCompression(eng.voxels, prev);
    const allLossless = comp.every((c) => c.verifiedLossless);
    const rle = comp.find((c) => c.method === 'RLE');
    const bit3 = comp.find((c) => c.method === '3-Bit-Palette');
    const delta = comp.find((c) => c.method === 'Delta-XOR + RLE');

    results.push({
      id: 'VAL-LOSSLESS-COMP',
      title: 'Verlustfreie Voxel-Zustandskompression (Bit-Exakt)',
      category: 'Kompression',
      passed: allLossless,
      measuredSummary: `RLE: ${rle?.ratio.toFixed(2)}× | 3-Bit: ${bit3?.ratio.toFixed(2)}× | Delta-XOR+RLE: ${delta?.ratio.toFixed(2)}× | Bit-exakt: ${allLossless ? 'JA' : 'FEHLER'}`,
      referenceSummary: 'Anforderung: 100 % verlustfreier Encode→Decode-Vergleich aller Bytes',
      details:
        'Kodiert und dekodiert den realen Voxel-Zustandspuffer mit RLE, 3-Bit-Palette und Delta-XOR+RLE und vergleicht jedes einzelne Byte auf Verlustfreiheit.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 10: Persistent Off-Screen World Scaling (4,096 Chunks = 4.1 x 4.1 km HydroGraph)
  onProgress?.('Test 10/15: Persistente 4.096-Chunk Off-Screen-Welt…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const world = runPersistentOffscreenWorldBench();
    const passed = Math.abs(world.massErrorPct) < 1e-4 && world.stepMs < 16.6;
    results.push({
      id: 'VAL-OFFSCREEN-WORLD',
      title: `Persistente Off-Screen-Welt (${world.totalChunks.toLocaleString('de-DE')} Chunks / ${world.worldAreaKm2.toFixed(1)} km²)`,
      category: 'Skalierung',
      passed,
      measuredSummary: `Schritt: ${world.stepMs.toFixed(3)} ms | Aktiv: ${world.activeWetChunks}/${world.totalChunks} Chunks | RAM: ${(world.memoryBytes / 1024).toFixed(1)} KB | ΔM: ${world.massErrorPct.toFixed(5)}%`,
      referenceSummary: 'Ereignisgesteuerte Sparse-Queue (Wake-on-Flux): < 16,6 ms (60 Hz) & ΔM = 0 %',
      details:
        'Simuliert eine 4,1 × 4,1 km große Welt (64×64 Makro-Chunks) mit Ozeanküste und Gebirgsfluss außerhalb des Sichtfelds. Ruhende Chunks verbrauchen 0 CPU-Zeit.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 11: FESCH Dynamic Interval Split/Merge, 3D Confined Pressure (U-Tube), Trapped Air & Lossless Round-Trip
  onProgress?.('Test 11/15: FESCH Split/Merge, 3D-Höhlen-Druck & Luftpolster…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const mech = runFeschPhysicsMechanicsTest();
    results.push({
      id: 'VAL-FESCH-MECH',
      title: 'FESCH: Intervall-Split/Merge, Höhlen-Druck & eingeschlossene Luft',
      category: 'Solver-Test',
      passed: mech.passed,
      measuredSummary: `Split/Merge ΔM: ${mech.splitMergeMassErrPct.toFixed(6)}% | U-Rohr-Druck: ${mech.confinedPressurePassed ? 'JA' : 'NEIN'} | Luftpolster-Bremse: ${(mech.trappedAirResistanceRatio * 100).toFixed(0)}% | Bit-exakt: ${mech.losslessRoundTripExact ? 'JA' : 'NEIN'}`,
      referenceSummary: 'Boyle-Mariotte (P·V=konst.) & piezometrischer Druckausgleich bei ΔM = 0 %',
      details:
        'Prüft dynamische Intervallteilung durch Festkörperblock, konservative Verschmelzung, 3D-Druckübertragung durch einen überdachten Höhlentunnel, Gegendruck eingeschlossener Luft sowie verlustfreie Binärserialisierung.',
      durationMs: performance.now() - t0,
    });
  }

  // TEST 12: FESCH Long-Term (10 Min / 6 Std / 7 Tage) & Worst-Case Fragmentation Discard Criterion
  onProgress?.('Test 12/15: Langzeit (10 Min / 6 Std / 7 Tage) & Worst-Case-Verwerfung…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const horizons = runFeschLongTermValidation();
    const frag = runFeschFragmentationBenchmark();
    const worst = frag.find((f) => f.regime.startsWith('Worst-Case'));
    const allLongTermOk = horizons.every((h) => h.passed);
    const worstCorrectlyRejected = Boolean(worst && !worst.feschWinsMemory);
    const day7 = horizons.find((h) => h.horizonLabel === '7 Tage');

    results.push({
      id: 'VAL-FESCH-LONGTERM',
      title: 'Langzeitstabilität (10m / 6h / 7d) & Worst-Case-Verwerfung',
      category: 'Stabilität',
      passed: allLongTermOk && worstCorrectlyRejected,
      measuredSummary: `7 Tage (${day7?.stepsExecuted ?? 0} Schr.): ΔM=${(day7?.massErrorPct ?? 0).toFixed(5)}% (${(day7?.wallClockMs ?? 0).toFixed(1)} ms) | Worst-Case 3D-Gischt: FESCH ${(worst ? worst.feschBytes / worst.denseBytes : 0).toFixed(2)}× größer → verworfen`,
      referenceSummary: 'Langzeit ΔM < 0.001 % über 7 simulierte Tage & ehrliche Verwerfung im Worst-Case',
      details:
        'Validiert Massenerhaltung über 10 Minuten, 6 Stunden und 7 simulierte Tage und weist empirisch nach, dass FESCH bei stark fragmentierter 3D-Gischt mehr Speicher benötigt als ein dichtes 3D-Array und dort verworfen werden muss.',
      durationMs: performance.now() - t0,
    });
  }

  // REGRESSION 13: B-Spline Stencil Partition of Unity, Linear Reproduction & Affine Moment Tensor (Boundary x=4.78m & Interior)
  onProgress?.('Regression 13/15: B-Spline Rand-/Innenraum-Stencils (x=4,78 m)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const samplePts: Array<[number, number, number]> = [
      [4.78, 0.12, 4.78],
      [-4.78, 0.12, -4.78],
      [4.78, 4.88, -4.78],
      [0.0, 1.5, 0.0],
      [2.37, 2.13, -3.41],
    ];
    let worstPartitionErr = 0;
    let worstLinearErr = 0;
    let worstMomentErr = 0;
    let minWeight = Infinity;

    for (const [wx, wy, wz] of samplePts) {
      const st = verifyBSplineStencilAt(wx, wy, wz);
      worstPartitionErr = Math.max(worstPartitionErr, Math.abs(st.sumW - 1));
      worstLinearErr = Math.max(worstLinearErr, st.linearReproMaxErr);
      worstMomentErr = Math.max(worstMomentErr, st.momentTensorMaxErr);
      if (st.minW < minWeight) minWeight = st.minW;
    }

    const passed =
      minWeight >= 0 &&
      worstPartitionErr < 1e-12 &&
      worstLinearErr < 1e-12 &&
      worstMomentErr < 1e-12;

    results.push({
      id: 'REG-BSPLINE-STENCIL',
      title: 'Regression: B-Spline-Partition, lineare Reproduktion & Momententensor',
      category: 'Erhaltung',
      passed,
      measuredSummary: `min(w)=${minWeight.toFixed(4)} | |Σw−1|=${worstPartitionErr.toExponential(1)} | lin=${worstLinearErr.toExponential(1)} | D_p=${worstMomentErr.toExponential(1)}`,
      referenceSummary: 'Geisterzellen-Domain (x=±4,78 m & Innenraum): w≥0, Σw=1, Σw·dp=0, Σw·dp·dpᵀ=(dx²/4)I',
      details:
        'Unabhängige Regression für quadratische B-Spline-Gewichte am kritischen Rand x=±4,78 m, in Ecken und im Innenraum für alle FLIP/APIC/MPM-Transfers.',
      durationMs: performance.now() - t0,
    });
  }

  // REGRESSION 14: Isolated Pure APIC P2G->G2P Transfer Conservation (Zero Gravity, Zero Walls, Zero Pressure)
  onProgress?.('Regression 14/15: Isolierte APIC P2G→G2P Impuls- & Drehimpulserhaltung…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const cfg: SimulationConfig = {
      ...DEFAULT_CONFIG,
      presetId: 'hydrostatic_ref',
      solverMode: 'apic',
      gridSize: 32,
      particleCount: 256,
      gravity: 0,
      viscosity: 0,
      obstacleLayout: 'none',
      seed,
    };
    const eng = new WaterEngine(cfg);
    const ps = eng.particleSolver;
    ps.affineC.fill(0);
    const omega = 1.25;
    for (let i = 0; i < ps.count; i++) {
      const i3 = i * 3;
      const i9 = i * 9;
      const a = (i / ps.count) * Math.PI * 2;
      const r = 0.5 + (i % 8) * 0.25;
      const rx = Math.cos(a) * r;
      const rz = Math.sin(a) * r;
      ps.pos[i3] = rx;
      ps.pos[i3 + 1] = 2.0 + ((i % 4) * 0.25);
      ps.pos[i3 + 2] = rz;
      // Translation + rigid rotation
      ps.vel[i3] = 0.6 - omega * rz;
      ps.vel[i3 + 1] = -0.2;
      ps.vel[i3 + 2] = -0.3 + omega * rx;
      ps.affineC[i9 + 2] = -omega;
      ps.affineC[i9 + 6] = omega;
    }

    const xfer = ps.runPureTransferStep('apic');
    const angErrPct = xfer.angularMomRelErr * 100;
    const passed =
      !xfer.hasNonFinite &&
      xfer.linearMomRelErr < 1e-4 &&
      angErrPct < 1e-2;

    results.push({
      id: 'REG-APIC-TRANSFER',
      title: 'Regression: Isolierte APIC P2G→G2P-Transfererhaltung (ohne Kräfte/Wände)',
      category: 'Erhaltung',
      passed,
      measuredSummary: `ΔP_lin=${xfer.linearMomRelErr.toExponential(2)} | ΔL_y(orb+aff)=${angErrPct.toFixed(5)}% | NaN: ${xfer.hasNonFinite ? 'JA' : 'Nein'}`,
      referenceSummary: 'Reiner P2G→G2P-Transfer ohne äußere Kräfte: ΔP < 1e−4, ΔL_y < 0.01 %',
      details:
        'Trennt die reine APIC-Transfererhaltung (Linearimpuls & gesamter orbital+affiner Drehimpuls) sauber vom vollständigen Wirbeltest mit Druckprojektion.',
      durationMs: performance.now() - t0,
    });
  }

  // REGRESSION 15: FLIP/APIC Pressure Projection Divergence Residual Reduction
  onProgress?.('Regression 15/15: Druckprojektion & Divergenzresiduum (FLIP/APIC)…');
  await new Promise((r) => setTimeout(r, 8));
  {
    const t0 = performance.now();
    const cfg: SimulationConfig = {
      ...DEFAULT_CONFIG,
      presetId: 'dam_flood',
      solverMode: 'apic',
      gridSize: 32,
      particleCount: 256,
      obstacleLayout: 'none',
      seed,
    };
    const eng = new WaterEngine(cfg);
    for (let s = 0; s < 5; s++) eng.step(dt, cfg, { enforceRealtimeBudget: false });
    const ps = eng.particleSolver;
    const divBefore = ps.lastDivergenceBeforeL2;
    const divAfter = ps.lastDivergenceAfterL2;
    const nf = eng.firstNonFinite ?? ps.firstNonFinite;
    const reductionPct =
      divBefore > 1e-9 ? ((divBefore - divAfter) / divBefore) * 100 : 0;
    const passed =
      !nf &&
      Number.isFinite(divBefore) &&
      Number.isFinite(divAfter) &&
      divBefore > 0 &&
      divAfter < divBefore;

    results.push({
      id: 'REG-PRESSURE-DIV',
      title: 'Regression: Druckprojektion & Divergenzresiduum (FLIP/APIC)',
      category: 'Stabilität',
      passed,
      measuredSummary: `||∇·u||₂ vorher=${divBefore.toFixed(3)} → nachher=${divAfter.toFixed(3)} (−${reductionPct.toFixed(1)}%) | NaN: ${nf ? 'JA' : 'Nein'}`,
      referenceSummary: 'Neumann-Wand-RB + Dirichlet p=0 (Luft): ||∇·u||₂ muss durch Projektion strikt sinken',
      details:
        'Prüft im Dammbruch-Lauf, dass die SOR-Druckprojektion mit soliden Wand-Randbedingungen das L₂-Divergenzresiduum reproduzierbar reduziert.',
      durationMs: performance.now() - t0,
    });
  }

  return results;
}
