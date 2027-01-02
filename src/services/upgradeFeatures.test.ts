import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildTerrainExportAssets,
  decodeRawOrPgmHeightmap,
  encodeGrayscalePng,
  generateTopographicTemplate,
} from './heightmapCodec';
import { computeWaterAudioParams } from './waterAudioEngine';
import { SKY_PRESET_LIST, getSkyPreset } from './skyAtmosphere';
import { buildZipArchive, generateEnginePackage } from './gameEngineExporter';
import { DEFAULT_CONFIG } from '../constants';

test('encodeGrayscalePng produces a valid RFC 2083 PNG with IHDR, IDAT, and IEND', () => {
  const pixels = new Uint8Array([0, 64, 128, 255]);
  const png = encodeGrayscalePng(2, 2, pixels);
  // PNG magic signature
  assert.deepEqual(Array.from(png.subarray(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);
  const ascii = new TextDecoder('latin1').decode(png);
  assert.ok(ascii.includes('IHDR'), 'PNG must contain IHDR chunk');
  assert.ok(ascii.includes('IDAT'), 'PNG must contain IDAT chunk');
  assert.ok(ascii.includes('IEND'), 'PNG must contain IEND chunk');
});

test('buildTerrainExportAssets + decodeRawOrPgmHeightmap round-trip 16-bit RAW heightmap accurately', () => {
  const terrain = generateTopographicTemplate('alpine_canyon', 32);
  const obstacles = new Float32Array(32 * 32);
  obstacles[16 * 32 + 16] = 2.2; // Dam crest spike above canyon walls

  const assets = buildTerrainExportAssets(
    { gridSize: 32, worldSizeM: 10, terrain, obstacleTop: obstacles },
    100,
  );
  assert.equal(assets.raw16Bytes.length, 32 * 32 * 2);
  assert.ok(assets.previewDataUrl.startsWith('data:image/png;base64,'));
  assert.ok(assets.maxHeightM >= 2.2 - 1e-4);

  const decoded = decodeRawOrPgmHeightmap(assets.raw16Bytes, 'heightmap_terrain_16bit.raw', 1.5);
  assert.ok(decoded !== null);
  assert.equal(decoded.gridSize, 32);
  assert.equal(decoded.heightmap.length, 1024);
  assert.ok(decoded.heightmap[16 * 32 + 16] > 1.5, 'Dam spike must survive 16-bit RAW round-trip');
});

test('generateEnginePackage embeds live terrain PNG & 16-bit RAW inside binary ZIP', () => {
  const terrain = generateTopographicTemplate('fjord_coast', 16);
  const pkg = generateEnginePackage(
    'unreal5',
    DEFAULT_CONFIG,
    { includePhysics: true, includeShader: true, autoConvertCoords: true, includeHeightmap: true },
    '2027-01-01T00:00:00Z',
    { gridSize: 16, worldSizeM: 10, terrain },
  );
  assert.equal(pkg.binaryFiles.length, 2);
  assert.ok(pkg.binaryFiles.some((f) => f.filename === 'heightmap_terrain.png'));
  assert.ok(pkg.binaryFiles.some((f) => f.filename === 'heightmap_terrain_16bit.raw'));
  assert.ok(pkg.files.some((f) => f.filename === 'heightmap_meta.json'));

  const zip = buildZipArchive([
    ...pkg.files.map((f) => ({ filename: f.filename, content: f.content })),
    ...pkg.binaryFiles.map((b) => ({ filename: b.filename, content: b.bytes })),
  ]);
  const view = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  assert.equal(view.getUint32(0, true), 0x04034b50, 'Valid PKZIP header');
  const text = new TextDecoder('latin1').decode(zip);
  assert.ok(text.includes('heightmap_terrain.png'));
  assert.ok(text.includes('heightmap_terrain_16bit.raw'));
});

test('computeWaterAudioParams scales acoustics with flow energy, Froude, and phase', () => {
  const paused = computeWaterAudioParams({
    avgVelocityMs: 2,
    maxVelocityMs: 4,
    kineticEnergyJ: 5000,
    maxFroude: 2,
    turbulenceIndex: 1,
    temperatureC: 20,
    isPlaying: false,
  });
  assert.equal(paused.masterGain, 0);

  const calm = computeWaterAudioParams({
    avgVelocityMs: 0.05,
    maxVelocityMs: 0.1,
    kineticEnergyJ: 5,
    maxFroude: 0.1,
    turbulenceIndex: 0.05,
    temperatureC: 20,
    isPlaying: true,
  });
  const flood = computeWaterAudioParams({
    avgVelocityMs: 2.0,
    maxVelocityMs: 4.5,
    kineticEnergyJ: 8000,
    maxFroude: 2.4,
    turbulenceIndex: 1.2,
    temperatureC: 20,
    isPlaying: true,
  });
  assert.ok(flood.rumbleGain > calm.rumbleGain * 2, 'Dam break must increase low-frequency rumble');
  assert.ok(flood.sprayGain > calm.sprayGain + 0.2, 'Supercritical flow must add breaking-wave spray hiss');

  const steam = computeWaterAudioParams({
    avgVelocityMs: 0.3,
    maxVelocityMs: 0.5,
    kineticEnergyJ: 200,
    maxFroude: 0.4,
    turbulenceIndex: 0.3,
    temperatureC: 108,
    isPlaying: true,
  });
  assert.ok(steam.phaseWindGain > 0.2 && steam.phaseWindFreqHz > 3000, 'Boiling phase must emit high-frequency steam hiss');
});

test('SKY_PRESET_LIST provides unit-normalized sun directions and valid fallback', () => {
  assert.equal(SKY_PRESET_LIST.length, 4);
  for (const preset of SKY_PRESET_LIST) {
    const len = Math.hypot(preset.sunDir[0], preset.sunDir[1], preset.sunDir[2]);
    assert.ok(Math.abs(len - 1) < 1e-5, `${preset.id} sunDir must be unit length`);
  }
  assert.equal(getSkyPreset(undefined).id, 'noon');
});
