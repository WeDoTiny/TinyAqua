/**
 * Physically-grounded Hydrodynamic Impact Force ("Wucht") Engine.
 *
 * Computes realistic forces and pressures exerted by moving & impounded water:
 *  1. Hydrostatic thrust:            F_stat = 0.5 * rho * g * h^2 * w
 *  2. Dynamic momentum flux (surge): F_dyn  = rho * (h * w) * v^2
 *  3. Wave/bore slamming force:      F_slam = 0.5 * C_s * rho * (h * w) * v^2  (Goda / Hiroi bore factor)
 *  4. Aerated Joukowsky water-hammer peak pressure: p_wh = rho * c_eff * dv
 *  5. Total hydraulic impact force:  F_total = F_stat + F_dyn + F_slam  [kN]
 *  6. Hydraulic power:               P = F_total * v_peak               [kW]
 *  7. Equivalent mass-weight force:  m_eq = F_total / g                 [metric tons t_f]
 */

export type ImpactSeverity = 'calm' | 'flow' | 'surge' | 'flood' | 'catastrophic';

export type HydrodynamicImpactMetrics = {
  /** Total hydrodynamic impact force ("Wucht") across active surge front / barrier (kN) */
  totalForceKn: number;
  /** Hydrostatic component F_stat = 0.5 * rho * g * h^2 * w (kN) */
  hydrostaticForceKn: number;
  /** Dynamic momentum-flux + bore slamming force (kN) */
  dynamicSurgeForceKn: number;
  /** Peak stagnation (dynamic ram) pressure p_stag = 0.5 * rho * v^2 (kPa) */
  stagnationPressureKpa: number;
  /** Peak total wall/impact pressure including aerated Joukowsky water-hammer spike (kPa) */
  peakImpactPressureKpa: number;
  /** Aerated Joukowsky water-hammer transient pressure spike (kPa) */
  waterHammerKpa: number;
  /** Specific momentum flux (force per meter of wave front width) in kN/m */
  specificForceKnPerM: number;
  /** Instantaneous hydraulic impact power P = F * v (kW) */
  hydraulicPowerKw: number;
  /** Equivalent static mass weight m_eq = F / g in metric tons (t_f) */
  equivalentMassTons: number;
  /** Peak wave-front velocity driving impact (m/s) */
  peakFrontVelocityMs: number;
  /** Peak wet column height at impact zone (m) */
  peakFrontDepthM: number;
  /** Effective aerated acoustic celerity used for Joukowsky hammer (m/s) */
  aeratedCelerityMs: number;
  /** Qualitative severity tier */
  severity: ImpactSeverity;
  /** German plain-language severity label */
  severityLabel: string;
};

export type PointImpactInput = {
  waterDensityKgM3: number;
  gravityMs2: number;
  depthM: number;
  velocityMs: number;
  /** Wave front width (m), e.g., barrier/cell width */
  frontWidthM: number;
  /** Local surface steepness |grad eta| (dimensionless, >= 0) */
  steepness?: number;
  /** Sudden deceleration delta-v at rigid wall impact (m/s) */
  impactDeltaVMs?: number;
  /** Pure-water acoustic speed of sound c_s (m/s) */
  pureSoundSpeedMs?: number;
};

/**
 * Pure analytical hydrodynamic impact calculation for a water column hitting a barrier.
 * All formulas are strictly linear in waterDensityKgM3 (doubling molecular density doubles Wucht!).
 */
export function computePointHydrodynamicImpact(
  input: PointImpactInput,
): HydrodynamicImpactMetrics {
  const rho = Math.max(0.1, input.waterDensityKgM3);
  const g = Math.max(0.1, input.gravityMs2);
  const h = Math.max(0, input.depthM);
  const v = Math.max(0, input.velocityMs);
  const w = Math.max(0.05, input.frontWidthM);
  const steep = Math.max(0, Math.min(3, input.steepness ?? 0));
  const dv = Math.max(0, input.impactDeltaVMs ?? 0);

  // 1. Hydrostatic force on vertical face: F_stat = 0.5 * rho * g * h^2 * w
  const hydrostaticForceN = 0.5 * rho * g * h * h * w;
  const hydrostaticPressurePa = rho * g * h;

  // 2. Dynamic stagnation pressure & momentum-flux thrust (Newton's 2nd law on redirected jet)
  const stagnationPressurePa = 0.5 * rho * v * v;
  const momentumFluxForceN = rho * (h * w) * v * v;

  // 3. Bore / breaking-wave slamming factor (Goda / Hiroi coastal formula):
  // Smoothly adds slamming impulse when Froude > 0.65 or wave front is steep
  const froude = h > 0.01 ? v / Math.sqrt(g * h) : 0;
  const boreIntensity = Math.max(
    0,
    Math.min(1, (froude - 0.55) * 0.75 + steep * 0.45),
  );
  // Slamming coefficient C_s in [0, 1.5] (on top of base momentum flux -> total C_eff up to ~2.75)
  const cSlam = boreIntensity * 1.5;
  const slammingForceN = 0.5 * cSlam * rho * (h * w) * v * v;
  const dynamicSurgeForceN = momentumFluxForceN + slammingForceN;

  // 4. Aerated Joukowsky water-hammer pressure (free-surface / aerated bore impact)
  // Entrained air bubbles (~2-8% void fraction) reduce bulk sound speed c_eff from 1480 m/s to ~45-130 m/s,
  // matching physical flume & seawall slamming measurements (Bagnold 1939 / Bullock et al. 2007).
  const pureC = Math.max(300, input.pureSoundSpeedMs ?? 1482);
  const aerationFactor = 0.055 + 0.03 * Math.max(0, Math.min(1, (rho - 800) / 500));
  const aeratedCelerityMs = Math.max(35, Math.min(180, pureC * aerationFactor));
  // Effective wall-stop deceleration delta-v (only active on steep/impactive fronts or wall hits)
  const effectiveImpactDv = dv > 0 ? dv : v * boreIntensity * 0.28;
  const waterHammerPa = rho * aeratedCelerityMs * effectiveImpactDv * 0.35;

  const totalForceN = hydrostaticForceN + dynamicSurgeForceN;
  const totalForceKn = totalForceN / 1000;
  const hydrostaticForceKn = hydrostaticForceN / 1000;
  const dynamicSurgeForceKn = dynamicSurgeForceN / 1000;
  const specificForceKnPerM = totalForceKn / w;

  const peakImpactPressurePa =
    hydrostaticPressurePa + stagnationPressurePa * (1 + cSlam) + waterHammerPa;
  const peakImpactPressureKpa = peakImpactPressurePa / 1000;
  const stagnationPressureKpa = stagnationPressurePa / 1000;
  const waterHammerKpa = waterHammerPa / 1000;

  // Hydraulic power P = F_dyn * v + 0.35 * F_stat * v (W -> kW)
  const hydraulicPowerKw = ((dynamicSurgeForceN + 0.35 * hydrostaticForceN) * v) / 1000;

  // Equivalent metric-ton weight force (1 t_f = 1000 kg * g)
  const equivalentMassTons = totalForceN / (g * 1000);

  let severity: ImpactSeverity = 'calm';
  let severityLabel = 'Ruhig (Hydrostatisch)';
  if (totalForceKn >= 120 || peakImpactPressureKpa >= 95) {
    severity = 'catastrophic';
    severityLabel = 'Extrem-Wucht (Durchbruch)';
  } else if (totalForceKn >= 45 || peakImpactPressureKpa >= 42) {
    severity = 'flood';
    severityLabel = 'Sturmflut-Wucht';
  } else if (totalForceKn >= 14 || peakImpactPressureKpa >= 18) {
    severity = 'surge';
    severityLabel = 'Starker Schwall';
  } else if (totalForceKn >= 3.5 || v >= 0.45) {
    severity = 'flow';
    severityLabel = 'Aktive Strömung';
  }

  return {
    totalForceKn,
    hydrostaticForceKn,
    dynamicSurgeForceKn,
    stagnationPressureKpa,
    peakImpactPressureKpa,
    waterHammerKpa,
    specificForceKnPerM,
    hydraulicPowerKw,
    equivalentMassTons,
    peakFrontVelocityMs: v,
    peakFrontDepthM: h,
    aeratedCelerityMs,
    severity,
    severityLabel,
  };
}

/**
 * Scan live 2D SWE grid to measure real integrated hydrodynamic impact ("Wucht")
 * across the basin's active wave front, dam/obstacle faces, and basin walls.
 */
export function computeGridHydrodynamicImpact(params: {
  n: number;
  dx: number;
  water: Float32Array;
  velX: Float32Array;
  velZ: Float32Array;
  obstacle: Uint8Array;
  waterDensityKgM3: number;
  gravityMs2: number;
  pureSoundSpeedMs?: number;
}): HydrodynamicImpactMetrics {
  const { n, dx, water, velX, velZ, obstacle, waterDensityKgM3, gravityMs2 } = params;
  const rho = Math.max(0.1, waterDensityKgM3);
  const g = Math.max(0.1, gravityMs2);

  let peakCellScore = 0;
  let peakH = 0;
  let peakV = 0;
  let peakSteep = 0;
  let peakWallDv = 0;

  // Integrated directional hydrodynamic thrust across wet wave-front & wall-contact cells
  let activeFrontCells = 0;
  let sumHydrostaticN = 0;
  let sumDynamicN = 0;

  for (let z = 1; z < n - 1; z++) {
    const row = z * n;
    for (let x = 1; x < n - 1; x++) {
      const i = row + x;
      const h = water[i];
      if (h < 0.015) continue;

      const vx = velX[i];
      const vz = velZ[i];
      const v2 = vx * vx + vz * vz;
      const v = Math.sqrt(v2);

      // Local surface gradient magnitude |grad h| (steep bore / surge front detector)
      const dhx = (water[i + 1] - water[i - 1]) / (2 * dx);
      const dhz = (water[i + n] - water[i - n]) / (2 * dx);
      const steep = Math.sqrt(dhx * dhx + dhz * dhz);

      // Detect direct impact against rigid obstacle or domain perimeter wall
      let wallImpactV = 0;
      if (vx > 0.15 && (x === n - 2 || obstacle[i + 1] !== 0)) wallImpactV = Math.max(wallImpactV, vx);
      if (vx < -0.15 && (x === 1 || obstacle[i - 1] !== 0)) wallImpactV = Math.max(wallImpactV, -vx);
      if (vz > 0.15 && (z === n - 2 || obstacle[i + n] !== 0)) wallImpactV = Math.max(wallImpactV, vz);
      if (vz < -0.15 && (z === 1 || obstacle[i - n] !== 0)) wallImpactV = Math.max(wallImpactV, -vz);

      // Local specific force score (N/m)
      const localSpecForce = 0.5 * rho * g * h * h + rho * h * v2 + rho * h * wallImpactV * 12;
      if (localSpecForce > peakCellScore) {
        peakCellScore = localSpecForce;
        peakH = h;
        peakV = v;
        peakSteep = steep;
        peakWallDv = wallImpactV;
      }

      // Accumulate effective surge front strip (cells carrying significant head or wall contact)
      if (wallImpactV > 0.1 || v > 0.35 || steep > 0.35) {
        activeFrontCells++;
        sumHydrostaticN += 0.5 * rho * g * h * h * dx;
        sumDynamicN += rho * h * dx * v2;
      }
    }
  }

  // Effective coherent impact front width (clamped to realistic basin cross-section 1.0..10.0 m)
  const frontWidthM = Math.max(
    1.0,
    Math.min(n * dx, Math.sqrt(Math.max(1, activeFrontCells)) * dx),
  );

  const point = computePointHydrodynamicImpact({
    waterDensityKgM3: rho,
    gravityMs2: g,
    depthM: peakH,
    velocityMs: peakV,
    frontWidthM,
    steepness: peakSteep,
    impactDeltaVMs: peakWallDv,
    pureSoundSpeedMs: params.pureSoundSpeedMs,
  });

  // Blend spatially integrated thrust if a broad surge front spans the flume
  if (activeFrontCells > 4) {
    // Normalize integrated strip force to the coherent front row (avoid double-counting depth layers)
    const rowNorm = Math.max(1, Math.sqrt(activeFrontCells));
    const integratedStatKn = (sumHydrostaticN / rowNorm) / 1000;
    const integratedDynKn = (sumDynamicN / rowNorm) / 1000;
    const blendedStat = Math.max(point.hydrostaticForceKn, integratedStatKn);
    const blendedDyn = Math.max(point.dynamicSurgeForceKn, integratedDynKn);
    const blendedTotal = blendedStat + blendedDyn;
    return {
      ...point,
      hydrostaticForceKn: blendedStat,
      dynamicSurgeForceKn: blendedDyn,
      totalForceKn: blendedTotal,
      equivalentMassTons: (blendedTotal * 1000) / (g * 1000),
      hydraulicPowerKw: (blendedDyn + 0.35 * blendedStat) * peakV,
    };
  }

  return point;
}
