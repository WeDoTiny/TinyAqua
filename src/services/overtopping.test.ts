import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CONFIG } from '../constants';
import { WaterEngine, WORLD_SIZE } from './waterEngine';
import { sampleCrossSection } from './crossSectionSampler';
import type { SimulationConfig } from '../types';

function makeFlatTestConfig(overrides: Partial<SimulationConfig> = {}): SimulationConfig {
  return {
    ...DEFAULT_CONFIG,
    presetId: 'hydrostatic_ref',
    solverMode: 'swe',
    gridSize: 32,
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

/** Places a full-width transverse concrete barrier across x = 0 with given crest height. */
function buildTransverseWall(engine: WaterEngine, crestY: number): void {
  const n = engine.n;
  engine.obstacle.fill(0);
  engine.obstacleTop.fill(0);
  engine.obstacleBoxes = [
    {
      x: 0,
      z: 0,
      width: 0.7,
      depth: WORLD_SIZE,
      yBase: 0,
      height: crestY,
      kind: 'concrete',
      blocksFlow: true,
    },
  ];
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
      if (Math.abs(wx) <= 0.35) {
        const idx = z * n + x;
        engine.obstacle[idx] = 1;
        engine.obstacleTop[idx] = crestY;
        engine.water[idx] = 0;
      }
    }
  }
}

function measureDownstreamVolume(engine: WaterEngine): number {
  const n = engine.n;
  let vol = 0;
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
      if (wx > 0.6) {
        vol += engine.water[z * n + x] * engine.dx * engine.dx;
      }
    }
  }
  return vol;
}

test('water strictly below obstacle wall crest does NOT leak through wall', () => {
  const cfg = makeFlatTestConfig();
  const engine = new WaterEngine(cfg);
  const n = engine.n;

  engine.terrain.fill(0.1);
  engine.initialTerrain.fill(0.1);
  engine.water.fill(0);
  buildTransverseWall(engine, 1.4);

  // Fill upstream (x < -0.5) to surface elevation 1.0 m (0.4 m BELOW the 1.4 m wall crest)
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
      if (wx < -0.4) {
        engine.water[z * n + x] = 0.9; // eta = 0.1 + 0.9 = 1.0 < 1.4
      }
    }
  }
  engine.setReferenceState(cfg, 1.0);

  for (let i = 0; i < 90; i++) {
    engine.step(1 / 60, cfg, { enforceRealtimeBudget: false });
  }

  const downstreamVol = measureDownstreamVolume(engine);
  assert.equal(downstreamVol, 0, `Expected zero leakage below crest, got ${downstreamVol}`);
  assert.equal(engine.firstNonFinite, null, 'No non-finite values allowed');
});

test('water above obstacle wall crest physically overtops wall and conserves mass', () => {
  const cfg = makeFlatTestConfig();
  const engine = new WaterEngine(cfg);
  const n = engine.n;

  engine.terrain.fill(0.1);
  engine.initialTerrain.fill(0.1);
  engine.water.fill(0);
  buildTransverseWall(engine, 1.1);

  // Fill upstream (x < -0.4) to surface elevation 1.85 m (0.75 m ABOVE the 1.1 m wall crest)
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
      if (wx < -0.4) {
        engine.water[z * n + x] = 1.75; // eta = 1.85 > 1.1
      }
    }
  }
  const initialMass = engine.computeTotalMassKg(cfg);
  engine.setReferenceState(cfg, 1.85);

  let maxWallCrestDepth = 0;
  for (let i = 0; i < 140; i++) {
    engine.step(1 / 60, cfg, { enforceRealtimeBudget: false });
    for (let j = 0; j < n * n; j++) {
      if (engine.obstacle[j] && engine.water[j] > maxWallCrestDepth) {
        maxWallCrestDepth = engine.water[j];
      }
    }
  }

  const downstreamVol = measureDownstreamVolume(engine);
  const finalMass = engine.computeTotalMassKg(cfg);
  const massErrorPct = Math.abs(finalMass - initialMass) / Math.max(1e-6, initialMass) * 100;

  assert.ok(maxWallCrestDepth > 0.12, `Expected substantial water sheet overtopping wall crest, got ${maxWallCrestDepth}`);
  assert.ok(downstreamVol > 3.0, `Expected significant overtopped volume downstream, got ${downstreamVol}`);
  assert.ok(massErrorPct < 0.5, `Expected strict mass conservation (<0.5%), got ${massErrorPct.toFixed(4)}%`);
  assert.equal(engine.firstNonFinite, null, 'No non-finite values allowed');

  // Verify crossSectionSampler exposes the obstacle wall crest and overtopping surface accurately
  const cs = sampleCrossSection(
    {
      n: engine.n,
      terrain: engine.terrain,
      water: engine.water,
      groundwater: engine.groundwater,
      velX: engine.velX,
      velZ: engine.velZ,
      obstacle: engine.obstacle,
      obstacleTop: engine.obstacleTop,
    },
    'x',
    0,
    WORLD_SIZE,
    cfg.gravity,
  );
  const wallPt = cs.points.find((p) => Math.abs(p.coord) <= 0.35);
  assert.ok(wallPt && wallPt.bed >= 1.09, `Expected cross-section bed to reflect wall crest >= 1.1m, got ${wallPt?.bed}`);
});

test('flood wave sloshes over harbor breakwater wall in standard layout', () => {
  const cfg = makeFlatTestConfig({
    presetId: 'hydrostatic_ref',
    obstacleLayout: 'harbor',
  });
  const engine = new WaterEngine(cfg);

  // Raise baseline slightly and launch a flood surge toward the harbor breakwater
  engine.adjustGlobalWaterLevel(0.25, cfg);
  engine.triggerFloodWave('swe');

  let maxCrestWater = 0;
  for (let i = 0; i < 150; i++) {
    engine.step(1 / 60, cfg, { enforceRealtimeBudget: false });
    for (let j = 0; j < engine.n * engine.n; j++) {
      if (engine.obstacle[j] && engine.water[j] > maxCrestWater) {
        maxCrestWater = engine.water[j];
      }
    }
  }

  assert.ok(maxCrestWater > 0.05, `Expected flood surge to crest over harbor breakwater, got max ${maxCrestWater}`);
  assert.equal(engine.firstNonFinite, null);
});

test('breaching an obstacle wall clears obstacleTop and enables low-water passage', () => {
  const cfg = makeFlatTestConfig();
  const engine = new WaterEngine(cfg);
  const n = engine.n;

  engine.terrain.fill(0.1);
  engine.initialTerrain.fill(0.1);
  engine.water.fill(0);
  buildTransverseWall(engine, 1.5);

  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
      if (wx < -0.4) {
        engine.water[z * n + x] = 0.7; // well below 1.5m wall
      }
    }
  }

  const breached = engine.breachObstacleAt(0, 0, 1.4);
  assert.equal(breached, true);
  const centerIdx = engine.worldToIndex(0, 0);
  assert.equal(engine.obstacle[centerIdx], 0);
  assert.equal(engine.obstacleTop[centerIdx], 0);

  for (let i = 0; i < 100; i++) {
    engine.step(1 / 60, cfg, { enforceRealtimeBudget: false });
  }
  const downstreamVol = measureDownstreamVolume(engine);
  assert.ok(downstreamVol > 1.0, `Expected water to rush through breached wall, got ${downstreamVol}`);
});
