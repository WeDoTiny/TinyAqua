import test from 'node:test';
import assert from 'node:assert/strict';
import { WasmSweSlab } from './wasmSweKernel';
import { WaterEngine } from './waterEngine';
import { DEFAULT_CONFIG } from '../constants';
import type { SimulationConfig } from '../types';

function makeSweConfig(overrides: Partial<SimulationConfig> = {}): SimulationConfig {
  return {
    ...DEFAULT_CONFIG,
    solverMode: 'swe',
    gridSize: 64,
    presetId: 'dam_flood',
    obstacleLayout: 'none',
    windSpeed: 0,
    waveAmplitude: 0,
    inflowRate: 0,
    erosionRate: 0,
    permeabilityKs: 0,
    destructionEnabled: false,
    buoyancyEnabled: false,
    temperatureC: 18,
    ...overrides,
  };
}

test('WasmSweSlab compiles and activates native WebAssembly binary', () => {
  const slab = new WasmSweSlab(64);
  assert.equal(slab.isWasmActive, true, 'Expected native WebAssembly SWE module to compile cleanly');
  assert.equal(slab.water.length, 64 * 64);
  assert.equal(slab.qx.length, 64 * 64);
  assert.equal(slab.qz.length, 64 * 64);
});

test('WASM SWE kernel preserves mass to floating-point precision during dam break', () => {
  const cfg = makeSweConfig({ gridSize: 64, presetId: 'dam_flood' });
  const engine = new WaterEngine(cfg);

  const sumWater = () => {
    let s = 0;
    for (let i = 0; i < engine.water.length; i++) s += engine.water[i];
    return s;
  };
  const m0 = sumWater();
  assert.ok(m0 > 10, 'Expected substantial initial dam-break water volume');

  for (let i = 0; i < 120; i++) {
    engine.step(1 / 60, cfg);
  }
  const m1 = sumWater();
  const relErrPct = (Math.abs(m1 - m0) / m0) * 100;
  assert.ok(relErrPct < 0.01, `Expected relative mass drift < 0.01%, got ${relErrPct.toFixed(6)}%`);
});

test('WASM SWE kernel blocks water below obstacle wall crest and overtops cleanly above crest', () => {
  const cfg = makeSweConfig({ gridSize: 48, presetId: 'hydrostatic_ref' });
  const engine = new WaterEngine(cfg);
  const n = engine.n;

  engine.terrain.fill(0);
  engine.water.fill(0);
  engine.obstacle.fill(0);
  engine.obstacleTop.fill(0);

  const wallX = 24;
  for (let z = 0; z < n; z++) {
    const idx = z * n + wallX;
    engine.obstacle[idx] = 1;
    engine.obstacleTop[idx] = 1.5;
  }

  // Case 1: Water depth 1.0 (< 1.5 crest) on left side -> zero leakage to right side
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < wallX; x++) {
      engine.water[z * n + x] = 1.0;
    }
  }
  for (let i = 0; i < 60; i++) engine.step(1 / 60, cfg);
  let rightWater = 0;
  for (let z = 0; z < n; z++) {
    for (let x = wallX + 1; x < n; x++) {
      rightWater += engine.water[z * n + x];
    }
  }
  assert.equal(rightWater, 0, `Expected zero leakage below crest, got ${rightWater}`);

  // Case 2: Raise water depth to 2.2 (> 1.5 crest) -> water must overtop to right side
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < wallX; x++) {
      engine.water[z * n + x] = 2.2;
    }
  }
  for (let i = 0; i < 60; i++) engine.step(1 / 60, cfg);
  let overtopWater = 0;
  for (let z = 0; z < n; z++) {
    for (let x = wallX + 1; x < n; x++) {
      overtopWater += engine.water[z * n + x];
    }
  }
  assert.ok(overtopWater > 10, `Expected substantial overtopping volume > 10, got ${overtopWater}`);
});

test('WASM SWE kernel runs strictly below 1.0 ms per step on 64x64 and Ultra 96x96 dam break with full physics', () => {
  for (const gridSize of [64, 96] as const) {
    const cfg = makeSweConfig({
      gridSize,
      presetId: 'dam_flood',
      obstacleLayout: 'dam',
      erosionRate: 0.25,
      permeabilityKs: 0.04,
      windSpeed: 3.5,
      buoyancyEnabled: true,
      destructionEnabled: true,
      showParticles: true,
    });
    const engine = new WaterEngine(cfg);

    // Warmup JIT & caches
    for (let i = 0; i < 30; i++) engine.step(1 / 60, cfg);

    let sumMs = 0;
    const runs = 120;
    for (let i = 0; i < runs; i++) {
      const t0 = performance.now();
      engine.step(1 / 60, cfg);
      sumMs += performance.now() - t0;
    }
    const avgMs = sumMs / runs;
    assert.ok(
      avgMs < 1.0,
      `Expected ${gridSize}x${gridSize} SWE average step time < 1.0 ms, got ${avgMs.toFixed(3)} ms`,
    );
  }
});

test('WASM Gerstner complex-phasor kernel matches analytical trig waves and runs < 1.0 ms on 96x96', () => {
  const cfg = makeSweConfig({
    solverMode: 'gerstner',
    gridSize: 64,
    presetId: 'hydrostatic_ref',
    windSpeed: 10,
    windAngle: 35,
    waveAmplitude: 0.45,
    turbulenceStrength: 0.6,
  });
  const engine = new WaterEngine(cfg);
  engine.terrain.fill(0.05);
  engine.obstacle.fill(0);
  engine.step(1 / 60, cfg);

  const n = engine.n;
  const windRad = (cfg.windAngle * Math.PI) / 180;
  const wxDir = Math.cos(windRad);
  const wzDir = Math.sin(windRad);
  const amp = Math.max(0.05, cfg.waveAmplitude) * (0.35 + cfg.windSpeed * 0.045);
  const g = cfg.gravity;
  const t = engine.time;
  const waves = [
    { dx: wxDir, dz: wzDir, k: 1.15, a: amp * 0.45 },
    { dx: wxDir * 0.8 - wzDir * 0.6, dz: wzDir * 0.8 + wxDir * 0.6, k: 2.05, a: amp * 0.25 },
    { dx: wxDir * 0.8 + wzDir * 0.6, dz: wzDir * 0.8 - wxDir * 0.6, k: 3.3, a: amp * 0.14 },
    { dx: -wzDir, dz: wxDir, k: 4.9, a: amp * 0.08 * cfg.turbulenceStrength },
  ];
  let maxErr = 0;
  for (let z = 0; z < n; z += 7) {
    const wz = (z / (n - 1) - 0.5) * 10;
    for (let x = 0; x < n; x += 7) {
      const wx = (x / (n - 1) - 0.5) * 10;
      let eta = 0;
      for (const wv of waves) {
        const omega = Math.sqrt(g * wv.k);
        eta += wv.a * Math.sin(wv.k * (wv.dx * wx + wv.dz * wz) - omega * t);
      }
      const expectedH = Math.max(0, 1.1 + eta - 0.05);
      const err = Math.abs(engine.water[z * n + x] - expectedH);
      if (err > maxErr) maxErr = err;
    }
  }
  assert.ok(maxErr < 1e-3, `Expected Gerstner phasor max error < 1e-3, got ${maxErr}`);

  const cfg96 = makeSweConfig({ solverMode: 'gerstner', gridSize: 96, windSpeed: 12, waveAmplitude: 0.5 });
  const eng96 = new WaterEngine(cfg96);
  for (let i = 0; i < 20; i++) eng96.step(1 / 60, cfg96);
  let sumMs = 0;
  for (let i = 0; i < 100; i++) sumMs += eng96.step(1 / 60, cfg96);
  const avgMs = sumMs / 100;
  assert.ok(avgMs < 1.0, `Expected 96x96 Gerstner avg < 1.0 ms, got ${avgMs.toFixed(3)} ms`);
});

test('WASM particle kernel activates natively and runs SPH, PBF, FLIP, APIC, and MPM strictly below 1.0 ms (512p)', () => {
  const cases: Array<{ label: string; overrides: Partial<SimulationConfig> }> = [
    { label: 'SPH', overrides: { solverMode: 'sph' } },
    { label: 'PBF', overrides: { solverMode: 'pbf' } },
    { label: 'FLIP', overrides: { solverMode: 'flip' } },
    { label: 'APIC', overrides: { solverMode: 'apic' } },
    { label: 'MPM-liquid', overrides: { solverMode: 'mpm', temperatureC: 18 } },
    { label: 'MPM-frozen', overrides: { solverMode: 'mpm', temperatureC: -8, voxelMode: true } },
  ];

  for (const tc of cases) {
    const cfg = makeSweConfig({
      gridSize: 64,
      presetId: 'dam_flood',
      particleCount: 512,
      ...tc.overrides,
    });
    const engine = new WaterEngine(cfg);
    assert.equal(
      engine.particleSolver.isWasmActive,
      true,
      `Expected native WebAssembly particle kernel to be active for ${tc.label}`,
    );

    for (let i = 0; i < 25; i++) engine.step(1 / 60, cfg);

    let sumMs = 0;
    const runs = 80;
    for (let i = 0; i < runs; i++) {
      const t0 = performance.now();
      engine.step(1 / 60, cfg);
      sumMs += performance.now() - t0;
    }
    const avgMs = sumMs / runs;
    assert.equal(engine.firstNonFinite, null, `Expected zero non-finite values in ${tc.label}`);
    assert.ok(
      avgMs < 1.0,
      `Expected ${tc.label} (512p) average step time < 1.0 ms, got ${avgMs.toFixed(3)} ms`,
    );
  }
});


