import test from 'node:test';
import assert from 'node:assert/strict';
import {
  compareSliceToRitter1892,
  computeCfdMissionDiagnostics,
  evaluateRitter1892Point,
  waterKinematicViscosity,
} from './cfdDiagnostics';

test('waterKinematicViscosity matches NIST/IAPWS liquid water curve across 0..100°C', () => {
  const nu0 = waterKinematicViscosity(0);
  const nu20 = waterKinematicViscosity(20);
  const nu100 = waterKinematicViscosity(100);

  assert.ok(Math.abs(nu0 - 1.79e-6) / 1.79e-6 < 0.04, `expected ~1.79e-6 at 0C, got ${nu0}`);
  assert.ok(Math.abs(nu20 - 1.004e-6) / 1.004e-6 < 0.03, `expected ~1.004e-6 at 20C, got ${nu20}`);
  assert.ok(Math.abs(nu100 - 2.94e-7) / 2.94e-7 < 0.05, `expected ~2.94e-7 at 100C, got ${nu100}`);
  assert.ok(nu0 > nu20 && nu20 > nu100, 'viscosity must strictly decrease with temperature');
});

test('computeCfdMissionDiagnostics accurately classifies subcritical, transcritical, and supercritical flow regimes', () => {
  const n = 4;
  const total = n * n;
  const terrain = new Float32Array(total);
  const water = new Float32Array(total);
  const velX = new Float32Array(total);
  const velZ = new Float32Array(total);
  const vorticity = new Float32Array(total);
  const obstacle = new Uint8Array(total);
  const obstacleTop = new Float32Array(total);

  // h = 1.0m, g = 9.81 => c = sqrt(9.81) ≈ 3.132 m/s
  // 8 subcritical cells (v=1.0 => Fr≈0.32), 4 transcritical (v=3.13 => Fr≈1.00), 4 supercritical (v=5.0 => Fr≈1.60)
  for (let i = 0; i < total; i++) {
    water[i] = 1.0;
    if (i < 8) velX[i] = 1.0;
    else if (i < 12) velX[i] = 3.132;
    else velX[i] = 5.0;
    vorticity[i] = 0.5;
  }

  const diag = computeCfdMissionDiagnostics(
    { n, dx: 0.5, terrain, water, velX, velZ, vorticity, obstacle, obstacleTop },
    { gravity: 9.81, waterDensity: 998, surfaceTension: 0.0728, temperatureC: 20 },
  );

  assert.equal(diag.regime, 'Superkritisch');
  assert.ok(Math.abs(diag.subcriticalPct - 50) < 0.01);
  assert.ok(Math.abs(diag.transcriticalPct - 25) < 0.01);
  assert.ok(Math.abs(diag.supercriticalPct - 25) < 0.01);
  assert.equal(diag.hydraulicJumpCells, 4);
  assert.ok(Math.abs(diag.maxFroude - 5.0 / Math.sqrt(9.81)) < 0.01);
  assert.ok(diag.maxReynolds > 4e6, 'high-speed 1m flow must be fully turbulent Re > 4e6');
  assert.ok(diag.maxWeber > 3e5, 'inertia-dominated flow must have high Weber number');
  assert.ok(diag.kineticEnergyJ > 0 && diag.potentialEnergyJ > 0);
  assert.ok(Math.abs(diag.enstrophy - 0.5 * 0.25 * 16 * 0.25) < 1e-6);
});

test('evaluateRitter1892Point and compareSliceToRitter1892 match exact analytical dam-break boundary values', () => {
  const h0 = 1.4;
  const g = 9.81;
  const t = 0.5;
  const c0 = Math.sqrt(g * h0);

  // Far upstream undisturbed reservoir
  const up = evaluateRitter1892Point(-4.0, h0, 0, t, g);
  assert.equal(up.depth, h0);
  assert.equal(up.velocity, 0);

  // At dam position x = 0: exact Ritter depth is (4/9)*h0, velocity is (2/3)*c0
  const dam = evaluateRitter1892Point(0, h0, 0, t, g);
  assert.ok(Math.abs(dam.depth - (4 / 9) * h0) < 1e-10);
  assert.ok(Math.abs(dam.velocity - (2 / 3) * c0) < 1e-10);

  // Downstream beyond wavefront x >= 2*c0*t is dry
  const dry = evaluateRitter1892Point(2 * c0 * t + 0.1, h0, 0, t, g);
  assert.equal(dry.depth, 0);
  assert.equal(dry.velocity, 0);

  // Exact match slice yields 0 error norms
  const coords = [-3, -1, 0, 1, 2, 4];
  const exactSlice = coords.map((coord) => {
    const r = evaluateRitter1892Point(coord, h0, 0, t, g);
    return {
      coord,
      bed: 0,
      surface: r.depth,
      depth: r.depth,
      groundwater: 0,
      speed: r.velocity,
      froude: r.depth > 1e-6 ? r.velocity / Math.sqrt(g * r.depth) : 0,
      ice: 0,
    };
  });
  const cmp = compareSliceToRitter1892(exactSlice, h0, 0, t, g);
  assert.equal(cmp.l1DepthM, 0);
  assert.equal(cmp.l2DepthM, 0);
  assert.equal(cmp.linfDepthM, 0);
});
