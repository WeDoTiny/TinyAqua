import type {
  SimulationConfig,
  TelemetrySample,
  WaterSystemParams,
} from '../types';

export const DEFAULT_WATER_SYSTEM_PARAMS: WaterSystemParams = {
  salinityPsu: 0.4,
  co2Ppm: 422,
  nutrientLoadMgL: 3.2,
  urbanSealingPct: 24,
  humanWithdrawalMmYr: 210,
  globalWarmingDeltaC: 1.2,
};

export type InterdisciplinaryScenario = {
  id: string;
  title: string;
  scaleTag: string;
  summary: string;
  systemPatch: Partial<WaterSystemParams>;
  configPatch: Partial<SimulationConfig>;
};

export const INTERDISCIPLINARY_SCENARIOS: InterdisciplinaryScenario[] = [
  {
    id: 'density-anomaly',
    title: 'Dichteanomalie & Eisbildung (4 °C → −4 °C)',
    scaleTag: 'Molekular (0.3 nm)',
    summary:
      'Hexagonale H-Brücken-Gitterbildung bei Abkühlung: Maximale Dichte bei 3.98 °C, Eis schwimmt oben und isoliert das aquatische Ökosystem.',
    systemPatch: {
      salinityPsu: 0.2,
      co2Ppm: 420,
      nutrientLoadMgL: 1.8,
      urbanSealingPct: 10,
      humanWithdrawalMmYr: 120,
      globalWarmingDeltaC: 1.1,
    },
    configPatch: {
      temperatureC: -3,
      waterDensity: 999.8,
      windSpeed: 2.2,
      inflowRate: 0.08,
      erosionRate: 0.01,
    },
  },
  {
    id: 'ocean-acidification',
    title: 'Ozeanversauerung & Korallen-Habitat',
    scaleTag: 'Chemisch (µm – km)',
    summary:
      'Erhöhtes atmosphärisches CO₂ (580 ppm) senkt den Meerwasser-pH und drückt die Aragonit-Sättigung unter die kritische Verkalkungsgrenze.',
    systemPatch: {
      salinityPsu: 35.0,
      co2Ppm: 580,
      nutrientLoadMgL: 2.4,
      urbanSealingPct: 18,
      humanWithdrawalMmYr: 180,
      globalWarmingDeltaC: 2.3,
    },
    configPatch: {
      temperatureC: 27,
      waterDensity: 1025,
      windSpeed: 6.2,
      inflowRate: 0.14,
      erosionRate: 0.02,
    },
  },
  {
    id: 'eutrophication-hypoxia',
    title: 'Hitzewelle, Algenblüte & Sauerstoffmangel',
    scaleTag: 'Ökologisch (m – km)',
    summary:
      'Hohe Wassertemperatur (31 °C) reduziert O₂-Löslichkeit (Henry-Gesetz) bei starkem Nährstoffeintrag → Eutrophierung und Hypoxie-Risiko.',
    systemPatch: {
      salinityPsu: 0.8,
      co2Ppm: 460,
      nutrientLoadMgL: 18.5,
      urbanSealingPct: 35,
      humanWithdrawalMmYr: 340,
      globalWarmingDeltaC: 2.8,
    },
    configPatch: {
      temperatureC: 31,
      waterDensity: 995,
      windSpeed: 1.1,
      inflowRate: 0.05,
      erosionRate: 0.06,
    },
  },
  {
    id: 'urban-water-stress',
    title: 'Megastadt: Versiegelung, Wasserstress & Sturzflut',
    scaleTag: 'Gesellschaft & Global',
    summary:
      '82 % Bodenversiegelung und hohe Entnahme verstärken Oberflächenabfluss, Sturzflutspitzen und Grundwasserdefizit im Klimawandel (+2.5 °C).',
    systemPatch: {
      salinityPsu: 0.5,
      co2Ppm: 520,
      nutrientLoadMgL: 11.0,
      urbanSealingPct: 82,
      humanWithdrawalMmYr: 640,
      globalWarmingDeltaC: 2.5,
    },
    configPatch: {
      temperatureC: 24,
      waterDensity: 998,
      permeabilityKs: 0.015,
      inflowRate: 0.34,
      erosionRate: 0.14,
      windSpeed: 5.5,
    },
  },
];

export type WaterSystemsAnalysis = {
  // 1. Molekular & Physikalisch
  densityKgM3: number;
  densityMaxTempC: number;
  freezingPointC: number;
  hydrogenBondsPerMolecule: number;
  dipoleDebye: number;
  surfaceTensionMNm: number;
  dynamicViscosityMPas: number;
  phaseLabel: 'Eis (Ih-Gitter)' | 'Flüssig (H-Brücken-Netz)' | 'Dampf (Gasphase)';

  // 2. Chemisch
  dissolvedOxygenSatMgL: number;
  dissolvedOxygenActualMgL: number;
  oxygenSaturationPct: number;
  phValue: number;
  aragoniteOmega: number;
  turbidityNtu: number;
  chemicalStatus: 'Optimal' | 'Belastet' | 'Kritisch';

  // 3. Ökologisch
  biodiversityIndex: number; // 0..100
  eutrophicationRiskPct: number; // 0..100
  hypoxiaRisk: 'Gering' | 'Mäßig' | 'Hoch (Hypoxie)';
  wetlandBufferPct: number;
  ecologicalStatus: 'Stabil' | 'Gefährdet' | 'Kollapsgefahr';

  // 4. Gesellschaftlich & Globaler Wasserkreislauf
  precipMmYr: number;
  evapotranspirationMmYr: number;
  surfaceRunoffMmYr: number;
  groundwaterRechargeMmYr: number;
  renewableWaterMmYr: number;
  waterStressPct: number;
  waterStressClass: 'Kein Stress' | 'Mäßig' | 'Hoch' | 'Extrem';
  floodRiskPct: number;
  clausiusClapeyronBoostPct: number;
  globalCycleFlux1000Km3Yr: {
    oceanEvap: number;
    landEvap: number;
    oceanPrecip: number;
    landPrecip: number;
    riverRunoff: number;
  };
};

/**
 * Compute pure-water + salinity density using Kell (1975) / UNESCO EOS-80 approximation.
 * Reproduces the exact 3.98 °C freshwater density maximum (999.975 kg/m³).
 */
export function computeWaterDensity(tempC: number, salinityPsu: number): number {
  const t = Math.max(-10, Math.min(100, tempC));
  const freezingC = -0.054 * salinityPsu;
  if (t <= freezingC) {
    // Hexagonal Ice Ih density (~916.7 kg/m³ at 0°C, slight thermal contraction when colder)
    return 916.7 - (t - freezingC) * 0.14;
  }
  const rhoPure =
    999.83952 +
    16.945176 * t -
    7.9870401e-3 * t * t -
    46.170461e-6 * t * t * t +
    105.56302e-9 * t * t * t * t -
    280.54253e-12 * t * t * t * t * t;
  const denom = 1 + 16.87985e-3 * t;
  const freshwater = rhoPure / denom;
  // Haline contraction term (UNESCO approximation)
  const haline =
    salinityPsu * (0.824493 - 4.0899e-3 * t + 7.6438e-5 * t * t) -
    Math.pow(salinityPsu, 1.5) * 0.00572466;
  return freshwater + haline;
}

/**
 * Evaluate coupled molecular, chemical, ecological, and societal/global water metrics
 * from the live 3D simulation state + multidisciplinary parameters.
 */
export function evaluateWaterSystems(
  config: SimulationConfig,
  params: WaterSystemParams,
  telemetry: TelemetrySample | null,
): WaterSystemsAnalysis {
  const t = config.temperatureC;
  const sal = Math.max(0, Math.min(45, params.salinityPsu));
  const freezingPointC = -0.054 * sal;
  const densityMaxTempC = Math.max(freezingPointC, 3.98 - 0.215 * sal);
  const densityKgM3 = computeWaterDensity(t, sal);

  // 1. Molecular & Physical
  const phaseLabel: WaterSystemsAnalysis['phaseLabel'] =
    t <= freezingPointC
      ? 'Eis (Ih-Gitter)'
      : t >= 99.5
        ? 'Dampf (Gasphase)'
        : 'Flüssig (H-Brücken-Netz)';

  const hydrogenBondsPerMolecule =
    t <= freezingPointC
      ? 3.98
      : t >= 100
        ? 0.08
        : Math.max(0.25, 3.72 - 0.0145 * Math.max(0, t));

  const surfaceTensionMNm =
    t >= 100
      ? 0
      : Math.max(
          0,
          75.64 - 0.142 * Math.max(0, t) - 0.00024 * t * t + 0.022 * sal,
        );

  // Vogel-Fulcher-Tammann approximation for liquid water dynamic viscosity (mPa·s)
  const tClamp = Math.max(0, Math.min(99, t));
  const dynamicViscosityMPas =
    t <= freezingPointC
      ? 1.79
      : 0.02414 * Math.pow(10, 247.8 / (tClamp + 133.15)) * (1 + 0.002 * sal);

  // 2. Chemical (Benson & Krause 1984 DO saturation + Carbonate system)
  const tk = Math.max(273.15, Math.min(372, t + 273.15));
  const lnDo =
    -139.34411 +
    1.575701e5 / tk -
    6.642308e7 / (tk * tk) +
    1.2438e10 / (tk * tk * tk) -
    8.621949e11 / (tk * tk * tk * tk) -
    sal * (0.017674 - 10.754 / tk + 2140.7 / (tk * tk));
  const dissolvedOxygenSatMgL =
    t >= 100 ? 0.1 : Math.max(0.5, Math.min(16, Math.exp(lnDo)));

  const turbIdx = telemetry ? telemetry.turbulenceIndex : 0.25;
  const avgVel = telemetry ? telemetry.avgVelocity : 0.35;
  const reaerationFactor = Math.min(
    1.04,
    0.76 + config.windSpeed * 0.024 + turbIdx * 0.12 + avgVel * 0.05,
  );
  // Biochemical oxygen demand (BOD) increases with nutrient load & warm water
  const bodDemandMgL =
    params.nutrientLoadMgL * 0.16 * Math.exp(Math.max(0, t - 15) * 0.045);
  const dissolvedOxygenActualMgL =
    t <= freezingPointC
      ? dissolvedOxygenSatMgL * 0.82
      : Math.max(0.2, Math.min(15.5, dissolvedOxygenSatMgL * reaerationFactor - bodDemandMgL));
  const oxygenSaturationPct = Math.min(
    120,
    (dissolvedOxygenActualMgL / Math.max(0.1, dissolvedOxygenSatMgL)) * 100,
  );

  // Carbonate equilibrium pH shift from atmospheric CO2 (Revelle buffer sensitivity)
  const basePh = sal > 15 ? 8.18 : 7.45;
  const co2Shift = -0.34 * Math.log2(Math.max(200, params.co2Ppm) / 280);
  const phValue = Math.max(5.6, Math.min(8.8, basePh + co2Shift - params.nutrientLoadMgL * 0.012));

  // Aragonite saturation state Omega_Ar (critical calcification threshold < 1.0, reef stress < 2.5)
  const aragoniteOmega = Math.max(
    0.35,
    (sal > 15 ? 4.4 : 2.2) * Math.pow(280 / Math.max(200, params.co2Ppm), 0.72) * (1 + (t - 20) * 0.008),
  );

  const sedKg = telemetry ? telemetry.sedimentMassKg : 12;
  const turbidityNtu = Math.min(
    450,
    2.5 + sedKg * 0.55 + params.nutrientLoadMgL * 2.1 + config.erosionRate * 65,
  );

  const chemicalStatus: WaterSystemsAnalysis['chemicalStatus'] =
    dissolvedOxygenActualMgL < 4.0 || phValue < 6.4 || phValue > 8.6 || aragoniteOmega < 1.2
      ? 'Kritisch'
      : dissolvedOxygenActualMgL < 6.5 || phValue < 7.0 || turbidityNtu > 50
        ? 'Belastet'
        : 'Optimal';

  // 3. Ecological
  const tempScore = Math.max(0, 1 - Math.abs(t - 16) / 26);
  const doScore = Math.max(0, Math.min(1, (dissolvedOxygenActualMgL - 2.0) / 6.5));
  const phScore = Math.max(0, 1 - Math.abs(phValue - 7.7) / 1.8);
  const clarityScore = Math.max(0, 1 - turbidityNtu / 180);
  const reefScore = sal > 15 ? Math.max(0, Math.min(1, (aragoniteOmega - 1.0) / 2.2)) : 1.0;

  const biodiversityIndex = Math.round(
    Math.max(
      0,
      Math.min(
        100,
        (tempScore * 0.22 + doScore * 0.34 + phScore * 0.18 + clarityScore * 0.14 + reefScore * 0.12) *
          100,
      ),
    ),
  );

  const stagnationBoost = Math.max(0.5, 1.35 - avgVel * 0.35 - config.windSpeed * 0.04);
  const eutrophicationRiskPct = Math.round(
    Math.max(
      0,
      Math.min(
        100,
        (params.nutrientLoadMgL / 22) *
          68 *
          Math.max(0.2, (t - 4) / 22) *
          stagnationBoost,
      ),
    ),
  );

  const hypoxiaRisk: WaterSystemsAnalysis['hypoxiaRisk'] =
    dissolvedOxygenActualMgL < 4.0
      ? 'Hoch (Hypoxie)'
      : dissolvedOxygenActualMgL < 6.5
        ? 'Mäßig'
        : 'Gering';

  const gwMass = telemetry ? telemetry.conservation.groundwaterMassKg : 3500;
  const surfMass = telemetry ? telemetry.conservation.surfaceWaterMassKg : 12000;
  const wetlandBufferPct = Math.round(
    Math.max(5, Math.min(100, (gwMass / Math.max(1, gwMass + surfMass)) * 180 + (100 - params.urbanSealingPct) * 0.35)),
  );

  const ecologicalStatus: WaterSystemsAnalysis['ecologicalStatus'] =
    biodiversityIndex < 42 || eutrophicationRiskPct > 72
      ? 'Kollapsgefahr'
      : biodiversityIndex < 70 || eutrophicationRiskPct > 42
        ? 'Gefährdet'
        : 'Stabil';

  // 4. Societal & Global Hydrological Cycle
  // Clausius-Clapeyron moisture scaling: ~7% increase in extreme moisture capacity per °C
  const clausiusClapeyronBoostPct = Math.round((Math.pow(1.07, params.globalWarmingDeltaC) - 1) * 100);
  const precipMmYr = Math.round(
    (780 + config.inflowRate * 950) * (1 + params.globalWarmingDeltaC * 0.025),
  );
  const evapBoost = telemetry ? Math.min(180, telemetry.evaporationRateLs * 12) : 0;
  const evapotranspirationMmYr = Math.round(
    Math.min(
      precipMmYr * 0.88,
      360 +
        Math.max(0, t) * 9.5 +
        params.globalWarmingDeltaC * 38 +
        config.windSpeed * 12 +
        evapBoost,
    ),
  );
  const netAvailableMmYr = Math.max(40, precipMmYr - evapotranspirationMmYr);
  const sealFrac = params.urbanSealingPct / 100;
  const permFactor = Math.max(0.08, Math.min(0.85, config.permeabilityKs * 4.5));
  const infilFrac = Math.max(0.05, (1 - sealFrac) * permFactor);
  const groundwaterRechargeMmYr = Math.round(netAvailableMmYr * infilFrac);
  const surfaceRunoffMmYr = Math.max(10, netAvailableMmYr - groundwaterRechargeMmYr);
  const renewableWaterMmYr = surfaceRunoffMmYr + groundwaterRechargeMmYr;

  const waterStressPct = Math.round(
    Math.min(180, (params.humanWithdrawalMmYr / Math.max(1, renewableWaterMmYr)) * 100),
  );
  const waterStressClass: WaterSystemsAnalysis['waterStressClass'] =
    waterStressPct >= 80
      ? 'Extrem'
      : waterStressPct >= 40
        ? 'Hoch'
        : waterStressPct >= 20
          ? 'Mäßig'
          : 'Kein Stress';

  const wavePeak = telemetry ? telemetry.maxWaveHeight : 0.4;
  const floodRiskPct = Math.round(
    Math.max(
      5,
      Math.min(
        100,
        sealFrac * 48 +
          (surfaceRunoffMmYr / Math.max(1, precipMmYr)) * 32 +
          clausiusClapeyronBoostPct * 0.7 +
          Math.min(20, wavePeak * 10),
      ),
    ),
  );

  // Global hydrological fluxes (10³ km³/yr, scaled by Clausius-Clapeyron warming from Trenberth et al. 2007 baseline)
  const ccScale = 1 + params.globalWarmingDeltaC * 0.028;
  const oceanEvap = Math.round(413 * ccScale);
  const landEvap = Math.round(73 * ccScale);
  const oceanPrecip = Math.round(373 * ccScale);
  const landPrecip = Math.round(113 * ccScale);
  const riverRunoff = Math.max(20, landPrecip - landEvap);

  return {
    densityKgM3,
    densityMaxTempC,
    freezingPointC,
    hydrogenBondsPerMolecule,
    dipoleDebye: 1.8546,
    surfaceTensionMNm,
    dynamicViscosityMPas,
    phaseLabel,
    dissolvedOxygenSatMgL,
    dissolvedOxygenActualMgL,
    oxygenSaturationPct,
    phValue,
    aragoniteOmega,
    turbidityNtu,
    chemicalStatus,
    biodiversityIndex,
    eutrophicationRiskPct,
    hypoxiaRisk,
    wetlandBufferPct,
    ecologicalStatus,
    precipMmYr,
    evapotranspirationMmYr,
    surfaceRunoffMmYr,
    groundwaterRechargeMmYr,
    renewableWaterMmYr,
    waterStressPct,
    waterStressClass,
    floodRiskPct,
    clausiusClapeyronBoostPct,
    globalCycleFlux1000Km3Yr: {
      oceanEvap,
      landEvap,
      oceanPrecip,
      landPrecip,
      riverRunoff,
    },
  };
}
