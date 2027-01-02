import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeFresnelF0,
  computeLorentzLorenzIor,
  computeMolecularDensityState,
  computeSingleMoleculeDetails,
  formatScientificMolecules,
  massDensityToNumberDensityNm3,
  numberDensityToMassDensityKgM3,
} from './molecularDensity';

test('pure liquid water at 4 °C hits ~33.43 H2O/nm³, ~55.5 mol/L, and ~0.310 nm spacing', () => {
  const st = computeMolecularDensityState({
    waterDensityKgM3: 1000,
    temperatureC: 4,
    salinityPsu: 0,
    pressureKpa: 0,
    waterVolumeM3: 12,
  });

  assert.equal(st.phase, 'liquid');
  assert.ok(st.moleculesPerNm3 > 33.2 && st.moleculesPerNm3 < 33.7, `got ${st.moleculesPerNm3}`);
  assert.ok(st.molarityMolPerL > 55.2 && st.molarityMolPerL < 55.8, `got ${st.molarityMolPerL}`);
  assert.ok(st.meanSpacingNm > 0.305 && st.meanSpacingNm < 0.315, `got ${st.meanSpacingNm}`);
  assert.ok(st.totalBasinMolecules > 3.9e29 && st.totalBasinMolecules < 4.1e29);
});

test('hexagonal ice Ih at -8 °C exhibits ~8% lower molecular density than liquid water', () => {
  const liquid = computeMolecularDensityState({
    waterDensityKgM3: 1000,
    temperatureC: 4,
    salinityPsu: 0,
  });
  const ice = computeMolecularDensityState({
    waterDensityKgM3: 917,
    temperatureC: -8,
    salinityPsu: 0,
  });

  assert.equal(ice.phase, 'ice');
  assert.ok(ice.moleculesPerNm3 < liquid.moleculesPerNm3 - 2.2);
  assert.ok(ice.moleculesPerNm3 > 30.2 && ice.moleculesPerNm3 < 31.2, `got ${ice.moleculesPerNm3}`);
  assert.ok(ice.hydrogenBondsPerMolecule > 3.9);
  assert.ok(ice.meanSpacingNm > liquid.meanSpacingNm);
});

test('steam at 108 °C drops molecular number density by >1000x into gas phase', () => {
  const vapor = computeMolecularDensityState({
    waterDensityKgM3: 1000,
    temperatureC: 108,
    salinityPsu: 0,
  });

  assert.equal(vapor.phase, 'vapor');
  assert.ok(vapor.moleculesPerNm3 > 0.015 && vapor.moleculesPerNm3 < 0.025, `got ${vapor.moleculesPerNm3}`);
  assert.ok(vapor.meanSpacingNm > 3.4, `expected wide gas spacing, got ${vapor.meanSpacingNm}`);
  assert.ok(vapor.hydrogenBondsPerMolecule < 0.1);
});

test('bidirectional number-density <-> mass-density conversion round-trips accurately', () => {
  for (const rho of [740, 820, 917, 1000, 1025, 1280, 1380]) {
    const n = massDensityToNumberDensityNm3(rho);
    const back = numberDensityToMassDensityKgM3(n);
    assert.ok(Math.abs(back - rho) < 1e-6, `round-trip mismatch for ${rho}: ${back}`);
  }
});

test('hydrostatic compression and salinity electrostriction reflect physical direction', () => {
  const surface = computeMolecularDensityState({
    waterDensityKgM3: 1000,
    temperatureC: 20,
    salinityPsu: 0,
    pressureKpa: 0,
  });
  const deepBrine = computeMolecularDensityState({
    waterDensityKgM3: 1025,
    temperatureC: 20,
    salinityPsu: 35,
    pressureKpa: 15,
  });

  assert.ok(deepBrine.moleculesPerNm3 > surface.moleculesPerNm3);
  assert.ok(deepBrine.hydrostaticCompressionPpm > 5);
  assert.ok(deepBrine.saltIonsPerNm3 > 0.6);
  assert.match(formatScientificMolecules(4.12e29), /4\.12 × 10²⁹/);
});

test('Lorentz-Lorenz optical IOR, Fresnel F0, acoustics & viscosity scale monotonically with molecular density', () => {
  const light = computeMolecularDensityState({ waterDensityKgM3: 780, temperatureC: 20, salinityPsu: 0 });
  const pure = computeMolecularDensityState({ waterDensityKgM3: 998, temperatureC: 20, salinityPsu: 0 });
  const brine = computeMolecularDensityState({ waterDensityKgM3: 1280, temperatureC: 20, salinityPsu: 40 });
  const iceIor = computeLorentzLorenzIor(917, 'ice', 0);

  // Pure water at 20 °C: n ≈ 1.333, F0 ≈ 0.0204, c_s ≈ 1482 m/s
  assert.ok(Math.abs(pure.refractiveIndexN - 1.333) < 0.004, `expected ~1.333, got ${pure.refractiveIndexN}`);
  assert.ok(Math.abs(computeFresnelF0(1.333) - 0.02037) < 0.0005);
  assert.ok(iceIor > 1.30 && iceIor < 1.315, `expected ice IOR ~1.305, got ${iceIor}`);
  assert.ok(pure.speedOfSoundMs > 1440 && pure.speedOfSoundMs < 1520, `got ${pure.speedOfSoundMs}`);

  // Monotonic progression: light < pure < brine
  assert.ok(light.refractiveIndexN < pure.refractiveIndexN && pure.refractiveIndexN < brine.refractiveIndexN);
  assert.ok(light.fresnelF0 < pure.fresnelF0 && pure.fresnelF0 < brine.fresnelF0);
  assert.ok(light.opticalAbsorptionScale < pure.opticalAbsorptionScale && pure.opticalAbsorptionScale < brine.opticalAbsorptionScale);
  assert.ok(light.speedOfSoundMs < pure.speedOfSoundMs && pure.speedOfSoundMs < brine.speedOfSoundMs);
  assert.ok(light.bulkModulusGpa < pure.bulkModulusGpa && pure.bulkModulusGpa < brine.bulkModulusGpa);
  assert.ok(light.dynamicViscosityMpaS < pure.dynamicViscosityMpaS && pure.dynamicViscosityMpaS < brine.dynamicViscosityMpaS);
  assert.ok(light.buoyancyLiftRatio < pure.buoyancyLiftRatio && pure.buoyancyLiftRatio < brine.buoyancyLiftRatio);
});

test('computeSingleMoleculeDetails produces physically consistent kinetic energy, H-bonds & dipole info', () => {
  const liquid = computeMolecularDensityState({ waterDensityKgM3: 1000, temperatureC: 20 });
  const snap = computeSingleMoleculeDetails(4, liquid, 1.0, 3);
  assert.equal(snap.label, 'H₂O #5');
  assert.equal(snap.activeHBonds, 3);
  assert.ok(snap.speedMs > 600 && snap.speedMs < 680, `got ${snap.speedMs}`);
  assert.ok(snap.kineticEnergyMeV > 30 && snap.kineticEnergyMeV < 45, `got ${snap.kineticEnergyMeV}`);
  assert.ok(snap.hBondEnergyKjMol > 65 && snap.hBondEnergyKjMol < 75);
  assert.ok(snap.dipoleDebye > 2.8 && snap.dipoleDebye < 3.1);
});

