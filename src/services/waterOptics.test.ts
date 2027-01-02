import test from 'node:test';
import assert from 'node:assert/strict';
import {
  WATER_F0,
  WATER_IOR_20C,
  computeWaterTransmittance,
  schlickFresnelWater,
  snellRefractCosTheta,
} from './waterOptics';

test('WATER_F0 matches exact physical air-water Fresnel reflectance (~2.04%)', () => {
  assert.ok(Math.abs(WATER_F0 - 0.02037) < 0.0002, `expected ~0.02037, got ${WATER_F0}`);
  assert.ok(Math.abs(schlickFresnelWater(1.0) - WATER_F0) < 1e-6);
  assert.ok(Math.abs(schlickFresnelWater(0.0) - 1.0) < 1e-6);
  // Grazing angle reflects far more sky than steep nadir view
  assert.ok(schlickFresnelWater(0.15) > 0.45);
  assert.ok(schlickFresnelWater(0.85) < 0.03);
});

test('snellRefractCosTheta bends grazing air rays steeper into liquid water (n=1.333)', () => {
  const cosNadir = snellRefractCosTheta(1.0);
  assert.ok(Math.abs(cosNadir - 1.0) < 1e-6);

  // At grazing incidence (theta_i = 90 deg, cos=0), critical angle inside water is arcsin(1/1.333) ≈ 48.6°
  const cosGrazing = snellRefractCosTheta(0.0);
  const expectedCriticalCos = Math.sqrt(1 - (1 / WATER_IOR_20C) ** 2);
  assert.ok(Math.abs(cosGrazing - expectedCriticalCos) < 1e-6);
  assert.ok(cosGrazing > 0.65);
});

test('computeWaterTransmittance follows Pope & Fry spectral ordering (Blue > Green > Red) and crystal clarity at shallow depths', () => {
  // Shallow 0.15m water must remain crystal clear (> 90% transmittance across RGB)
  const [rShallow, gShallow, bShallow] = computeWaterTransmittance(0.15, 0.85, 0);
  assert.ok(rShallow > 0.90 && gShallow > 0.97 && bShallow > 0.98);

  // Deeper 1.5m water attenuates red strongly while transmitting cool blue-green
  const [rDeep, gDeep, bDeep] = computeWaterTransmittance(1.5, 0.85, 0);
  assert.ok(bDeep > gDeep && gDeep > rDeep);
  assert.ok(rDeep < 0.56 && bDeep > 0.90);

  // Suspended sediment increases turbidity and lowers transmission
  const [rSilt, gSilt, bSilt] = computeWaterTransmittance(1.0, 0.85, 1.5);
  const [rClear, gClear, bClear] = computeWaterTransmittance(1.0, 0.85, 0);
  assert.ok(rSilt < rClear && gSilt < gClear && bSilt < bClear);
});
