import test from 'node:test';
import assert from 'node:assert/strict';
import { computePackedNormalRoughness } from './proceduralTextures';
import { SOLID_INSTANCED_WGSL, TERRAIN_WGSL } from './webgpuShaders';

test('computePackedNormalRoughness outputs flat normal (128,128,255) and calibrated roughness on uniform albedo', () => {
  const size = 16;
  const rgba = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const p = i * 4;
    rgba[p] = 128;
    rgba[p + 1] = 128;
    rgba[p + 2] = 128;
    rgba[p + 3] = 255;
  }

  const packed = computePackedNormalRoughness(rgba, size, 3.6, 0.3, 0.9);
  assert.equal(packed.length, size * size * 4);

  // Flat surface must produce neutral tangent normal (128, 128, 255)
  for (let i = 0; i < size * size; i++) {
    const p = i * 4;
    assert.equal(packed[p], 128);
    assert.equal(packed[p + 1], 128);
    assert.equal(packed[p + 2], 255);
    // Mid-gray luminance (~0.502) maps halfway between 0.9 and 0.3 (~0.60 => ~153)
    assert.ok(packed[p + 3] >= 148 && packed[p + 3] <= 158, `unexpected roughness byte ${packed[p + 3]}`);
  }
});

test('computePackedNormalRoughness extracts tangent slope from luminance steps and stays within byte range', () => {
  const size = 16;
  const rgba = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = (y * size + x) * 4;
      const v = x < 8 ? 40 : 220;
      rgba[p] = v;
      rgba[p + 1] = v;
      rgba[p + 2] = v;
      rgba[p + 3] = 255;
    }
  }

  const packed = computePackedNormalRoughness(rgba, size, 3.8, 0.25, 0.92);
  // At x=8 (step rising from dark to bright), dX > 0 => -dX < 0 => R < 128
  const edgeIdx = (4 * size + 8) * 4;
  assert.ok(packed[edgeIdx] < 110, `expected negative X normal tilt at step edge, got ${packed[edgeIdx]}`);
  assert.ok(packed[edgeIdx + 2] > 128, 'Z component must remain positive hemisphere');
  // Bright half has lower roughness than dark half
  const darkRough = packed[(4 * size + 2) * 4 + 3];
  const brightRough = packed[(4 * size + 12) * 4 + 3];
  assert.ok(brightRough < darkRough, `expected brightRough (${brightRough}) < darkRough (${darkRough})`);
});

test('WebGPU terrain and solid shaders bind photorealistic PBR texture arrays with uniform-safe textureSampleLevel', () => {
  for (const [name, wgsl] of [
    ['TERRAIN_WGSL', TERRAIN_WGSL],
    ['SOLID_INSTANCED_WGSL', SOLID_INSTANCED_WGSL],
  ] as const) {
    assert.ok(wgsl.includes('pbrAlbedoArray: texture_2d_array<f32>'), `${name} missing pbrAlbedoArray`);
    assert.ok(wgsl.includes('pbrNormalRoughArray: texture_2d_array<f32>'), `${name} missing pbrNormalRoughArray`);
    assert.ok(wgsl.includes('pbrSampler: sampler'), `${name} missing pbrSampler`);
    assert.ok(wgsl.includes('textureSampleLevel(pbrAlbedoArray'), `${name} must use textureSampleLevel for uniform-safe WGSL sampling`);
    assert.ok(!wgsl.includes('textureSample(pbrAlbedoArray'), `${name} must not call textureSample on PBR arrays inside non-uniform branches`);
  }
});
