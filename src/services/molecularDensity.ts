import { computeWaterDensity } from './waterSystemsModel';

// Exact 2019 SI physical constants for H2O
export const AVOGADRO = 6.02214076e23; // mol^-1
export const H2O_MOLAR_MASS_KG = 0.01801528; // kg / mol (18.01528 g/mol)
export const H2O_MOLECULE_MASS_KG = H2O_MOLAR_MASS_KG / AVOGADRO; // 2.991507e-26 kg
export const GAS_CONSTANT_R = 8.314462618; // J / (mol * K)
export const BOLTZMANN_KB = 1.380649e-23; // J / K
export const EV_TO_J = 1.602176634e-19; // J / eV
export const STD_ATM_PA = 101325; // Pa (1 atm)
export const H2O_VDW_VOLUME_M3 = 1.277e-29; // van der Waals molecular volume (r ~ 0.145 nm)
export const ISOTHERMAL_COMPRESSIBILITY_PA = 4.59e-10; // Pa^-1 at ~20 °C
// Lorentz-Lorenz molar refractivity of H2O at 589 nm (Sodium D-line): 3.711 cm³/mol
export const H2O_MOLAR_REFRACTIVITY_M3_MOL = 3.711e-6;

/** Fundamental quantum & structural constants of an individual H2O molecule */
export const H2O_MOLECULE_SPECS = {
  formula: 'H₂O',
  iupacName: 'Oxidane (Wasser)',
  molarMassGmol: 18.01528,
  ohBondLengthNm: 0.09584,
  hohAngleDeg: 104.45,
  vdwRadiusNm: 0.152,
  oxygenPartialChargeE: -0.834,
  hydrogenPartialChargeE: 0.417,
  dipoleGasDebye: 1.8546,
  dipoleLiquidDebye: 2.95,
  dipoleIceDebye: 3.09,
  hBondEnergyKjMol: 23.3,
  hBondEnergyEv: 0.241,
  polarizabilityA3: 1.47,
} as const;

export type MolecularPhase = 'ice' | 'liquid' | 'vapor';

export type MolecularDensityInput = {
  /** User/solver configured fluid density in kg/m³ (e.g. 700..1400) */
  waterDensityKgM3: number;
  /** Temperature in °C (-20..120) */
  temperatureC: number;
  /** Salinity in PSU (0..40) */
  salinityPsu?: number;
  /** Local hydrostatic gauge pressure in kPa (e.g. at probe) */
  pressureKpa?: number;
  /** Total liquid/ice water volume in the 3D basin (m³) */
  waterVolumeM3?: number;
};

export type MolecularDensityState = {
  phase: MolecularPhase;
  phaseLabel: string;
  /** Effective mass density ρ in kg/m³ (accounts for ice/vapor phase and hydrostatic compression) */
  effectiveMassDensityKgM3: number;
  /** Molecular number density n in molecules / nm³ (liquid ~33.4, ice ~30.7, steam ~0.019) */
  moleculesPerNm3: number;
  /** Molecular number density n in molecules / m³ */
  moleculesPerM3: number;
  /** Molar concentration c in mol/L (= kmol/m³) */
  molarityMolPerL: number;
  /** Molar volume V_m = M / ρ in cm³/mol (~18.05 for liquid water) */
  molarVolumeCm3Mol: number;
  /** Mean center-to-center spacing d = n^(-1/3) in nm */
  meanSpacingNm: number;
  /** First-shell O-O radial peak distance in nm */
  ooBondPeakNm: number;
  /** Average hydrogen bonds per H2O molecule (0..4) */
  hydrogenBondsPerMolecule: number;
  /** Van-der-Waals packing fraction η in % */
  packingFractionPct: number;
  /** Relative density delta compared to pure water maximum at 3.98 °C (%) */
  deltaVsMaxPct: number;
  /** Hydrostatic compression density increase at probe depth (ppm) */
  hydrostaticCompressionPpm: number;
  /** Dissolved Na+/Cl- ion pairs per nm³ (electrostriction indicator) */
  saltIonsPerNm3: number;
  /** Total H2O molecules currently inside the 3D basin */
  totalBasinMolecules: number;
  /** RMS thermal velocity of H2O molecules in m/s (sqrt(3RT/M)) */
  thermalSpeedMs: number;
  /** Mean translational kinetic energy per molecule (3/2 k_B T) in meV */
  meanKineticEnergyMeV: number;
  /** Lorentz-Lorenz optical refractive index n(ρ) at 589 nm */
  refractiveIndexN: number;
  /** Schlick normal-incidence Fresnel reflectance F0 = ((n-1)/(n+1))² */
  fresnelF0: number;
  /** Beer-Lambert optical absorption & scattering scale relative to pure 20°C water */
  opticalAbsorptionScale: number;
  /** Cohesive capillary tension scale relative to standard water */
  capillaryTensionScale: number;
  /** Effective electric dipole moment in Debye (phase- & density-dependent) */
  dipoleMomentDebye: number;
  /** Acoustic speed of sound c_s in m/s */
  speedOfSoundMs: number;
  /** Isothermal bulk modulus K_T in GPa */
  bulkModulusGpa: number;
  /** Dynamic viscosity μ in mPa·s (cP) */
  dynamicViscosityMpaS: number;
  /** Kinematic viscosity ν = μ/ρ in mm²/s (cSt) */
  kinematicViscosityMm2S: number;
  /** Buoyancy lift ratio vs pure water (ρ_eff / 1000) */
  buoyancyLiftRatio: number;
};

export type SingleMoleculeSnapshot = {
  index: number;
  label: string;
  speedMs: number;
  kineticEnergyMeV: number;
  activeHBonds: number;
  hBondEnergyKjMol: number;
  dipoleDebye: number;
  ohBondNm: number;
  hohAngleDeg: number;
  coordinationState: string;
};

export type MolecularDensityPreset = {
  id: string;
  label: string;
  shortLabel: string;
  description: string;
  temperatureC: number;
  waterDensity: number;
  salinityPsu: number;
};

export const MOLECULAR_DENSITY_PRESETS: MolecularDensityPreset[] = [
  {
    id: 'aerated-light',
    label: 'Belüftet (780 kg/m³)',
    shortLabel: 'Leicht',
    description: 'Aufgelockertes, gasdurchsetztes Wasser (~26.1 H₂O/nm³) — weniger Auftrieb & geringere Brechung.',
    temperatureC: 24,
    waterDensity: 780,
    salinityPsu: 0,
  },
  {
    id: 'ice-ih',
    label: 'Eis Ih (−8 °C)',
    shortLabel: 'Eis Ih',
    description: 'Offenes hexagonales H-Brücken-Gitter (~30.7 H₂O/nm³) — geringere Dichte als Wasser.',
    temperatureC: -8,
    waterDensity: 917,
    salinityPsu: 0,
  },
  {
    id: 'anomaly-4c',
    label: 'Anomalie (4 °C)',
    shortLabel: '4 °C Max',
    description: 'Maximale Moleküldichte von reinem Wasser bei 3.98 °C (33.43 H₂O/nm³).',
    temperatureC: 4,
    waterDensity: 1000,
    salinityPsu: 0,
  },
  {
    id: 'ocean-35psu',
    label: 'Ozean (35 PSU)',
    shortLabel: 'Ozean',
    description: 'Meerwasser mit Na⁺/Cl⁻-Hydrathüllen und höherer Packungsdichte (~34.3/nm³).',
    temperatureC: 16,
    waterDensity: 1025,
    salinityPsu: 35,
  },
  {
    id: 'dead-sea-brine',
    label: 'Sole (1280 kg/m³)',
    shortLabel: 'Sole',
    description: 'Hochkonzentrierte Salzlake (~42.8/nm³) — starker Auftrieb, tiefe Lichtbrechung & hohe Wucht.',
    temperatureC: 22,
    waterDensity: 1280,
    salinityPsu: 40,
  },
  {
    id: 'steam-108c',
    label: 'Dampf (108 °C)',
    shortLabel: 'Dampf',
    description: 'Gasphase bei 1 atm: ~1700× geringere Moleküldichte (~0.019 H₂O/nm³).',
    temperatureC: 108,
    waterDensity: 1000,
    salinityPsu: 0,
  },
];

/**
 * Convert mass density ρ (kg/m³) into H2O molecular number density (molecules / nm³).
 */
export function massDensityToNumberDensityNm3(rhoKgM3: number): number {
  const safeRho = Math.max(0.01, rhoKgM3);
  const perM3 = (safeRho / H2O_MOLAR_MASS_KG) * AVOGADRO;
  return perM3 * 1e-27;
}

/**
 * Convert H2O molecular number density (molecules / nm³) back to mass density ρ (kg/m³).
 */
export function numberDensityToMassDensityKgM3(moleculesPerNm3: number): number {
  const safeN = Math.max(0.001, moleculesPerNm3);
  const perM3 = safeN * 1e27;
  return (perM3 / AVOGADRO) * H2O_MOLAR_MASS_KG;
}

/**
 * Lorentz-Lorenz optical refractive index n(ρ) from mass density ρ (kg/m³).
 * Exact physical relation: (n² - 1) / (n² + 2) = R_M * (ρ / M_H2O).
 */
export function computeLorentzLorenzIor(
  effectiveMassDensityKgM3: number,
  phase: MolecularPhase,
  salinityPsu = 0,
): number {
  if (phase === 'vapor') {
    // Clausius-Mossotti gas limit: n - 1 ≈ 1.5 * R_M * (ρ / M)
    const molarDensity = Math.max(0, effectiveMassDensityKgM3) / H2O_MOLAR_MASS_KG;
    return 1 + 1.5 * H2O_MOLAR_REFRACTIVITY_M3_MOL * molarDensity;
  }
  // Slight ionic polarizability boost from dissolved NaCl (~+0.00018 per PSU)
  const effectiveRm = H2O_MOLAR_REFRACTIVITY_M3_MOL * (1 + salinityPsu * 0.00014);
  const molarDensity = Math.max(1, effectiveMassDensityKgM3) / H2O_MOLAR_MASS_KG;
  // Clamp Lorentz-Lorenz factor safely below 0.65 so n stays finite and physical
  const ll = Math.min(0.62, effectiveRm * molarDensity);
  const nSq = (1 + 2 * ll) / Math.max(0.08, 1 - ll);
  return Math.sqrt(Math.max(1.0, nSq));
}

/**
 * Compute Schlick F0 reflectance from refractive index n (air -> medium).
 */
export function computeFresnelF0(ior: number): number {
  const num = ior - 1;
  const den = ior + 1;
  return (num * num) / Math.max(1e-6, den * den);
}

/**
 * Format very large molecule counts cleanly in scientific notation (e.g. "3.34 × 10²⁹").
 */
export function formatScientificMolecules(count: number): string {
  if (!Number.isFinite(count) || count <= 0) return '0';
  const exp = Math.floor(Math.log10(count));
  const mantissa = count / Math.pow(10, exp);
  const supMap: Record<string, string> = {
    '0': '⁰',
    '1': '¹',
    '2': '²',
    '3': '³',
    '4': '⁴',
    '5': '⁵',
    '6': '⁶',
    '7': '⁷',
    '8': '⁸',
    '9': '⁹',
    '-': '⁻',
  };
  const supExp = String(exp)
    .split('')
    .map((ch) => supMap[ch] ?? ch)
    .join('');
  return `${mantissa.toFixed(2)} × 10${supExp}`;
}

/**
 * Compute live physical telemetry for a single selected H2O molecule in the microscope.
 */
export function computeSingleMoleculeDetails(
  index: number,
  state: MolecularDensityState,
  relativeSpeedFactor: number,
  activeHBonds: number,
): SingleMoleculeSnapshot {
  const clampedFactor = Math.max(0.25, Math.min(2.4, relativeSpeedFactor));
  const speedMs = state.thermalSpeedMs * clampedFactor;
  const kineticEnergyJ = 0.5 * H2O_MOLECULE_MASS_KG * speedMs * speedMs;
  const kineticEnergyMeV = (kineticEnergyJ / EV_TO_J) * 1000;
  const clampedBonds = Math.max(0, Math.min(4, Math.round(activeHBonds)));
  const hBondEnergyKjMol = clampedBonds * H2O_MOLECULE_SPECS.hBondEnergyKjMol;

  let coordinationState = 'Tetraedrisch vernetzt';
  if (state.phase === 'vapor') {
    coordinationState = 'Freies Gas-Monomer';
  } else if (state.phase === 'ice') {
    coordinationState = 'Hexagonales Eis-Ih-Gitter';
  } else if (clampedBonds >= 4) {
    coordinationState = 'Vollständig 4-fach koordiniert';
  } else if (clampedBonds === 3) {
    coordinationState = 'Dynamischer H-Brücken-Cluster';
  } else if (clampedBonds === 2) {
    coordinationState = 'Kettensegment / Übergang';
  } else {
    coordinationState = 'Thermisch angeregt / frei';
  }

  return {
    index,
    label: `H₂O #${index + 1}`,
    speedMs,
    kineticEnergyMeV,
    activeHBonds: clampedBonds,
    hBondEnergyKjMol,
    dipoleDebye: state.dipoleMomentDebye,
    ohBondNm:
      state.phase === 'ice'
        ? 0.0985
        : state.phase === 'vapor'
          ? 0.09584
          : 0.0972,
    hohAngleDeg:
      state.phase === 'ice'
        ? 109.47
        : state.phase === 'vapor'
          ? 104.45
          : 105.5,
    coordinationState,
  };
}

/**
 * Compute full molecular density, optical, acoustic & transport telemetry for H2O from live simulation parameters.
 */
export function computeMolecularDensityState(
  input: MolecularDensityInput,
): MolecularDensityState {
  const tempC = Number.isFinite(input.temperatureC) ? input.temperatureC : 20;
  const salinityPsu = Math.max(0, Math.min(45, input.salinityPsu ?? 0));
  const pressurePa = Math.max(0, (input.pressureKpa ?? 0) * 1000);
  const tempK = Math.max(173.15, tempC + 273.15);
  const freezingPointC = -0.054 * salinityPsu;
  const boilingPointC = 100 + 0.015 * salinityPsu;

  let phase: MolecularPhase = 'liquid';
  let phaseLabel = 'Flüssig (H-Brücken-Netz)';
  let baseRhoKgM3: number;

  if (tempC <= freezingPointC) {
    phase = 'ice';
    phaseLabel = 'Eis Ih (Hexagonal-Gitter)';
    const eosIce = computeWaterDensity(tempC, salinityPsu);
    const customRatio = Math.max(0.7, Math.min(1.4, input.waterDensityKgM3 / 1000));
    baseRhoKgM3 =
      input.waterDensityKgM3 < 950
        ? input.waterDensityKgM3
        : eosIce * Math.min(1.12, customRatio);
  } else if (tempC >= boilingPointC) {
    phase = 'vapor';
    phaseLabel = 'Wasserdampf (Gasphase)';
    baseRhoKgM3 = ((STD_ATM_PA + pressurePa) * H2O_MOLAR_MASS_KG) / (GAS_CONSTANT_R * tempK);
  } else {
    phase = 'liquid';
    phaseLabel =
      input.waterDensityKgM3 >= 1150
        ? 'Hochdichte Sole (Kompakt)'
        : input.waterDensityKgM3 <= 860
          ? 'Aufgelockertes Fluid'
          : 'Flüssig (H-Brücken-Netz)';
    const eosLiquid = computeWaterDensity(tempC, salinityPsu);
    const eosRef20 = computeWaterDensity(20, salinityPsu);
    const thermalDelta = eosLiquid - eosRef20;
    baseRhoKgM3 = Math.max(650, Math.min(1480, input.waterDensityKgM3 + thermalDelta));
  }

  // Hydrostatic compression Δρ / ρ0 = κ_T * P (for liquid/ice)
  const compressibility =
    phase === 'ice'
      ? 1.2e-10
      : phase === 'vapor'
        ? 1 / STD_ATM_PA
        : ISOTHERMAL_COMPRESSIBILITY_PA * Math.pow(1000 / Math.max(650, baseRhoKgM3), 1.4);
  const compressionRatio = phase === 'vapor' ? 0 : compressibility * pressurePa;
  const effectiveMassDensityKgM3 = baseRhoKgM3 * (1 + compressionRatio);

  const moleculesPerM3 = (effectiveMassDensityKgM3 / H2O_MOLAR_MASS_KG) * AVOGADRO;
  const moleculesPerNm3 = moleculesPerM3 * 1e-27;
  const molarityMolPerL = effectiveMassDensityKgM3 / (H2O_MOLAR_MASS_KG * 1000);
  const molarVolumeCm3Mol = (H2O_MOLAR_MASS_KG / Math.max(0.01, effectiveMassDensityKgM3)) * 1e6;
  const meanSpacingNm = Math.pow(1 / Math.max(1e-9, moleculesPerNm3), 1 / 3);

  const densityRatio = effectiveMassDensityKgM3 / 1000;
  const ooBondPeakNm =
    phase === 'ice'
      ? 0.275
      : phase === 'vapor'
        ? meanSpacingNm
        : Math.max(0.255, Math.min(0.32, (0.278 + Math.max(0, tempC - 4) * 0.00018) / Math.cbrt(Math.max(0.65, densityRatio))));

  const hydrogenBondsPerMolecule =
    phase === 'ice'
      ? 3.98
      : phase === 'vapor'
        ? 0.04
        : Math.max(
            0.3,
            Math.min(3.96, (3.74 - 0.0145 * Math.max(0, tempC)) * Math.pow(Math.max(0.65, densityRatio), 0.35)),
          );

  const packingFractionPct = Math.min(74, moleculesPerM3 * H2O_VDW_VOLUME_M3 * 100);

  // Reference pure water density maximum at 3.98 °C (~33.427 H2O/nm³)
  const maxPureNm3 = massDensityToNumberDensityNm3(999.975);
  const deltaVsMaxPct = ((moleculesPerNm3 - maxPureNm3) / maxPureNm3) * 100;

  // Dissolved Na+ and Cl- ion density (NaCl molar mass = 58.44 g/mol, 2 ions per formula unit)
  const saltKgPerM3 = (salinityPsu / 1000) * effectiveMassDensityKgM3;
  const saltIonsPerNm3 =
    phase === 'vapor' ? 0 : ((saltKgPerM3 / 0.05844) * 2 * AVOGADRO) * 1e-27;

  const waterVolumeM3 = Math.max(0, input.waterVolumeM3 ?? 0);
  const totalBasinMolecules = waterVolumeM3 * moleculesPerM3;

  // RMS thermal velocity v_rms = sqrt(3 R T / M) and mean kinetic energy 3/2 k_B T (meV)
  const thermalSpeedMs = Math.sqrt((3 * GAS_CONSTANT_R * tempK) / H2O_MOLAR_MASS_KG);
  const meanKineticEnergyMeV = ((1.5 * BOLTZMANN_KB * tempK) / EV_TO_J) * 1000;

  // Lorentz-Lorenz refractive index n(ρ) & Fresnel F0
  const refractiveIndexN = computeLorentzLorenzIor(effectiveMassDensityKgM3, phase, salinityPsu);
  const fresnelF0 = computeFresnelF0(refractiveIndexN);

  // Optical Beer-Lambert absorption scales linearly with molecular number density + ionic turbidity
  const opticalAbsorptionScale =
    phase === 'vapor'
      ? 0.08
      : Math.max(0.45, Math.min(2.15, densityRatio * (1 + salinityPsu * 0.004)));

  // Cohesive capillary tension scales with H-bond network strength & density
  const capillaryTensionScale =
    phase === 'vapor'
      ? 0.05
      : Math.max(0.55, Math.min(1.65, (hydrogenBondsPerMolecule / 3.45) * Math.pow(Math.max(0.65, densityRatio), 0.65)));

  // Condensed-phase induced dipole polarization (liquid ~2.95 D vs gas 1.855 D)
  const dipoleMomentDebye =
    phase === 'vapor'
      ? H2O_MOLECULE_SPECS.dipoleGasDebye
      : phase === 'ice'
        ? H2O_MOLECULE_SPECS.dipoleIceDebye
        : Math.max(2.3, Math.min(3.35, 1.855 + 1.095 * Math.pow(Math.max(0.6, densityRatio), 0.7)));

  // Acoustic speed of sound c_s (m/s): Mackenzie / Bilaniuk-Wong liquid fit + density stiffness scaling
  let speedOfSoundMs: number;
  if (phase === 'ice') {
    speedOfSoundMs = 3820 * Math.sqrt(Math.max(0.8, densityRatio / 0.917));
  } else if (phase === 'vapor') {
    // Ideal polyatomic steam (gamma ≈ 1.33): c = sqrt(gamma * R * T / M)
    speedOfSoundMs = Math.sqrt((1.33 * GAS_CONSTANT_R * tempK) / H2O_MOLAR_MASS_KG);
  } else {
    const tClamped = Math.max(0, Math.min(100, tempC));
    const cPure =
      1402.385 +
      5.038813 * tClamped -
      0.05799136 * tClamped * tClamped +
      3.287156e-4 * tClamped * tClamped * tClamped;
    const cSal = 1.34 * salinityPsu;
    // Higher molecular packing increases bulk stiffness -> faster acoustic wave speed
    speedOfSoundMs = Math.max(950, (cPure + cSal) * Math.pow(Math.max(0.65, densityRatio), 0.85));
  }

  // Isothermal/adiabatic bulk modulus K = ρ * c_s² (GPa)
  const bulkModulusGpa = (effectiveMassDensityKgM3 * speedOfSoundMs * speedOfSoundMs) / 1e9;

  // Dynamic viscosity μ (mPa·s): VFT equation for water + density packing amplification
  let dynamicViscosityMpaS: number;
  if (phase === 'vapor') {
    dynamicViscosityMpaS = 0.0125 + Math.max(0, tempC - 100) * 0.000038;
  } else if (phase === 'ice') {
    dynamicViscosityMpaS = 1e6; // crystalline solid creep limit
  } else {
    const vft = 0.02414 * Math.pow(10, 247.8 / Math.max(60, tempK - 140));
    // Free-volume Doolittle-like packing increase for dense brines
    const packBoost = Math.exp((densityRatio - 1.0) * 2.2) * (1 + salinityPsu * 0.0022);
    dynamicViscosityMpaS = Math.max(0.18, vft * packBoost);
  }
  const kinematicViscosityMm2S = (dynamicViscosityMpaS / Math.max(0.1, effectiveMassDensityKgM3)) * 1000;

  return {
    phase,
    phaseLabel,
    effectiveMassDensityKgM3,
    moleculesPerNm3,
    moleculesPerM3,
    molarityMolPerL,
    molarVolumeCm3Mol,
    meanSpacingNm,
    ooBondPeakNm,
    hydrogenBondsPerMolecule,
    packingFractionPct,
    deltaVsMaxPct,
    hydrostaticCompressionPpm: compressionRatio * 1e6,
    saltIonsPerNm3,
    totalBasinMolecules,
    thermalSpeedMs,
    meanKineticEnergyMeV,
    refractiveIndexN,
    fresnelF0,
    opticalAbsorptionScale,
    capillaryTensionScale,
    dipoleMomentDebye,
    speedOfSoundMs,
    bulkModulusGpa,
    dynamicViscosityMpaS,
    kinematicViscosityMm2S,
    buoyancyLiftRatio: effectiveMassDensityKgM3 / 1000,
  };
}
