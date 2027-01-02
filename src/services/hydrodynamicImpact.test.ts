import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeGridHydrodynamicImpact,
  computePointHydrodynamicImpact,
} from './hydrodynamicImpact';

test('hydrostatic-only standing water matches exact F = 0.5 * rho * g * h^2 * w', () => {
  const rho = 1000;
  const g = 9.81;
  const h = 1.2;
  const w = 1.0;
  const res = computePointHydrodynamicImpact({
    waterDensityKgM3: rho,
    gravityMs2: g,
    depthM: h,
    velocityMs: 0,
    frontWidthM: w,
  });

  const expectedKn = (0.5 * rho * g * h * h * w) / 1000;
  assert.ok(Math.abs(res.hydrostaticForceKn - expectedKn) < 1e-6);
  assert.equal(res.dynamicSurgeForceKn, 0);
  assert.equal(res.waterHammerKpa, 0);
  assert.ok(Math.abs(res.totalForceKn - expectedKn) < 1e-6);
  assert.ok(Math.abs(res.equivalentMassTons - (expectedKn * 1000) / (g * 1000)) < 1e-6);
});

test('surge momentum flux + bore slamming + Joukowsky water-hammer activate on steep supercritical bores', () => {
  const rho = 1000;
  const g = 9.81;
  const h = 1.0;
  const v = 4.0;
  const w = 1.0;

  const res = computePointHydrodynamicImpact({
    waterDensityKgM3: rho,
    gravityMs2: g,
    depthM: h,
    velocityMs: v,
    frontWidthM: w,
    steepness: 0.9,
    impactDeltaVMs: 3.5,
    pureSoundSpeedMs: 1480,
  });

  // Base momentum flux = rho * h * w * v^2 = 16 kN; with bore slamming strictly greater than 16 kN
  assert.ok(res.dynamicSurgeForceKn > 20.0, `expected surge + slam > 20 kN, got ${res.dynamicSurgeForceKn}`);
  // Aerated Joukowsky water-hammer peak pressure > 50 kPa
  assert.ok(res.waterHammerKpa > 50, `expected water-hammer pressure > 50 kPa, got ${res.waterHammerKpa}`);
  // Hydraulic power > 80 kW
  assert.ok(res.hydraulicPowerKw > 80, `got ${res.hydraulicPowerKw}`);
  assert.ok(res.peakImpactPressureKpa > res.stagnationPressureKpa + res.waterHammerKpa);
});

test('hydrodynamic impact force scales linearly with fluid density (molecular density coupling)', () => {
  const light = computePointHydrodynamicImpact({
    waterDensityKgM3: 750,
    gravityMs2: 9.81,
    depthM: 0.9,
    velocityMs: 3.2,
    frontWidthM: 1.0,
    pureSoundSpeedMs: 1200,
  });
  const heavy = computePointHydrodynamicImpact({
    waterDensityKgM3: 1500,
    gravityMs2: 9.81,
    depthM: 0.9,
    velocityMs: 3.2,
    frontWidthM: 1.0,
    pureSoundSpeedMs: 1200,
  });

  assert.ok(Math.abs(heavy.hydrostaticForceKn / light.hydrostaticForceKn - 2.0) < 1e-6);
  assert.ok(Math.abs(heavy.dynamicSurgeForceKn / light.dynamicSurgeForceKn - 2.0) < 1e-6);
  assert.ok(Math.abs(heavy.totalForceKn / light.totalForceKn - 2.0) < 1e-6);
  assert.ok(Math.abs(heavy.hydraulicPowerKw / light.hydraulicPowerKw - 2.0) < 1e-6);
});

test('computeGridHydrodynamicImpact integrates real grid surge & wall-front impact accurately', () => {
  const n = 32;
  const len = n * n;
  const water = new Float32Array(len).fill(0.8);
  const velX = new Float32Array(len).fill(2.8);
  const velZ = new Float32Array(len).fill(0);
  const obstacle = new Uint8Array(len);
  // Put a vertical wall along x = 20
  for (let z = 8; z < 24; z++) {
    obstacle[z * n + 20] = 1;
    water[z * n + 20] = 0;
    velX[z * n + 20] = 0;
  }

  const res = computeGridHydrodynamicImpact({
    n,
    dx: 10 / (n - 1),
    water,
    velX,
    velZ,
    obstacle,
    waterDensityKgM3: 1000,
    gravityMs2: 9.81,
    pureSoundSpeedMs: 1480,
  });

  assert.ok(res.totalForceKn > 10, `expected strong wall surge impact > 10 kN, got ${res.totalForceKn}`);
  assert.ok(res.peakImpactPressureKpa > 20, `got ${res.peakImpactPressureKpa}`);
  assert.ok(res.waterHammerKpa > 20, `got ${res.waterHammerKpa}`);
  assert.ok(res.hydraulicPowerKw > 25, `got ${res.hydraulicPowerKw}`);
  assert.ok(res.equivalentMassTons > 1.0, `got ${res.equivalentMassTons}`);
});
