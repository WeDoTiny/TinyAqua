import test from 'node:test';
import assert from 'node:assert/strict';
import {
  deriveSeedFromPrompt,
  generateProceduralHeightmap,
  parseLocalScenarioPrompt,
} from './localScenarioParser';

test('parseLocalScenarioPrompt extracts alpine dam break + heavy rain accurately', () => {
  const spec = parseLocalScenarioPrompt(
    'Alpenstausee mit Staumauer, Starkregen & Dammbruch',
  );
  assert.equal(spec.terrainType, 'dam_valley');
  assert.equal(spec.obstacleLayout, 'dam');
  assert.equal(spec.damBreak, true);
  assert.equal(spec.destructionEnabled, true);
  assert.ok(spec.rainRate >= 0.5, `expected heavy rainRate, got ${spec.rainRate}`);
  assert.ok(spec.name.length > 0 && spec.name.length <= 36);
});

test('parseLocalScenarioPrompt parses explicit negative temperatures and bridge layout', () => {
  const spec = parseLocalScenarioPrompt(
    'Gefrorener Gebirgsfluss bei -10 °C mit Brücke',
  );
  assert.equal(spec.temperatureC, -10);
  assert.equal(spec.terrainType, 'river');
  assert.equal(spec.obstacleLayout, 'bridge');
  assert.equal(spec.damBreak, false);
});

test('parseLocalScenarioPrompt parses harbor tsunami prompt', () => {
  const spec = parseLocalScenarioPrompt(
    'Hafenbecken mit Wellenbrechern & starkem Tsunami',
  );
  assert.equal(spec.terrainType, 'tsunami_coast');
  assert.equal(spec.obstacleLayout, 'harbor');
  assert.equal(spec.tsunamiPulse, true);
});

test('generateProceduralHeightmap is deterministic, finite, and respects gridSize', () => {
  const seed = deriveSeedFromPrompt('Alpenstausee');
  const a = generateProceduralHeightmap({
    terrainType: 'dam_valley',
    gridSize: 48,
    seed,
    heightScale: 1.2,
  });
  const b = generateProceduralHeightmap({
    terrainType: 'dam_valley',
    gridSize: 48,
    seed,
    heightScale: 1.2,
  });
  assert.equal(a.heightmap.length, 48 * 48);
  assert.deepEqual(a.heightmap, b.heightmap);
  assert.ok(a.minHeight >= 0);
  assert.ok(a.maxHeight > a.minHeight);
  for (let i = 0; i < a.heightmap.length; i++) {
    assert.ok(Number.isFinite(a.heightmap[i]));
  }
});
