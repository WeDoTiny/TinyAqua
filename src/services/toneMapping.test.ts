import test from 'node:test';
import assert from 'node:assert/strict';
import { POST_PROCESS_WGSL, TERRAIN_WGSL, WATER_SURFACE_WGSL } from './webgpuShaders';

// Reference CPU mirror of Khronos / Three.js r188 Rec.2020 AgX (exact math used in POST_PROCESS_WGSL)
function mulMat3ColMajor(
  c0: [number, number, number],
  c1: [number, number, number],
  c2: [number, number, number],
  v: [number, number, number],
): [number, number, number] {
  return [
    c0[0] * v[0] + c1[0] * v[1] + c2[0] * v[2],
    c0[1] * v[0] + c1[1] * v[1] + c2[1] * v[2],
    c0[2] * v[0] + c1[2] * v[1] + c2[2] * v[2],
  ];
}

function agxContrast(x: number): number {
  const x2 = x * x;
  const x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

function linearToSrgbChannel(c: number): number {
  const lin = Math.max(0, Math.min(1, c));
  return lin <= 0.0031308 ? lin * 12.92 : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;
}

function evalAgxLinear(rgb: [number, number, number]): [number, number, number] {
  const clamped: [number, number, number] = [
    Math.max(0, rgb[0]),
    Math.max(0, rgb[1]),
    Math.max(0, rgb[2]),
  ];
  let v = mulMat3ColMajor(
    [0.6274, 0.0691, 0.0164],
    [0.3293, 0.9195, 0.0880],
    [0.0433, 0.0113, 0.8956],
    clamped,
  );
  v = mulMat3ColMajor(
    [0.856627153315983, 0.137318972929847, 0.11189821299995],
    [0.0951212405381588, 0.761241990602591, 0.0767994186031903],
    [0.0482516061458583, 0.101439036467562, 0.811302368396859],
    v,
  );
  const minEv = -12.47393;
  const maxEv = 4.026069;
  v = v.map((ch) => {
    const safe = Math.max(ch, 1e-10);
    const norm = Math.max(0, Math.min(1, (Math.log2(safe) - minEv) / (maxEv - minEv)));
    return agxContrast(norm);
  }) as [number, number, number];
  v = mulMat3ColMajor(
    [1.1271005818144368, -0.1413297634984383, -0.14132976349843826],
    [-0.11060664309660323, 1.157823702216272, -0.11060664309660294],
    [-0.016493938717834573, -0.016493938717834257, 1.2519364065950405],
    v,
  );
  // Mandatory AgX EOTF linearization
  v = v.map((ch) => Math.pow(Math.max(0, ch), 2.2)) as [number, number, number];
  v = mulMat3ColMajor(
    [1.6605, -0.1246, -0.0182],
    [-0.5876, 1.1329, -0.1006],
    [-0.0728, -0.0083, 1.1187],
    v,
  );
  return [
    Math.max(0, Math.min(1, v[0])),
    Math.max(0, Math.min(1, v[1])),
    Math.max(0, Math.min(1, v[2])),
  ];
}

test('WebGPU POST_PROCESS_WGSL implements Rec.2020 AgX with mandatory EOTF linearization (no double-gamma washout)', () => {
  assert.ok(POST_PROCESS_WGSL.includes('srgbToRec2020'), 'missing Rec.2020 input matrix');
  assert.ok(POST_PROCESS_WGSL.includes('rec2020ToSrgb'), 'missing Rec.2020 output matrix');
  assert.ok(
    POST_PROCESS_WGSL.includes('pow(max(val, vec3<f32>(0.0)), vec3<f32>(2.2))'),
    'missing AgX EOTF linearization pow(2.2) — would cause double-gamma washout',
  );
  assert.ok(POST_PROCESS_WGSL.includes('fn linearToSrgb('), 'missing exact IEC 61966-2-1 sRGB OETF');
});

test('AgX reference curve maps black->0, 18% gray->~50% sRGB (not washed-out 73%), and smoothly desaturates HDR highlights', () => {
  const black = evalAgxLinear([0, 0, 0]);
  assert.ok(black[0] < 1e-4 && black[1] < 1e-4 && black[2] < 1e-4);

  // 18% middle gray should map to ~0.215 linear (~0.50 sRGB), never double-gamma 0.73 sRGB
  const grayLin = evalAgxLinear([0.18, 0.18, 0.18]);
  const graySrgb = linearToSrgbChannel(grayLin[0]);
  assert.ok(grayLin[0] > 0.18 && grayLin[0] < 0.25, `linear mid-gray out of range: ${grayLin[0]}`);
  assert.ok(graySrgb > 0.46 && graySrgb < 0.54, `sRGB mid-gray out of range: ${graySrgb}`);

  // Neutrality check: R == G == B for achromatic input
  assert.ok(Math.abs(grayLin[0] - grayLin[1]) < 0.003);
  assert.ok(Math.abs(grayLin[1] - grayLin[2]) < 0.003);

  // Intense HDR cyan water highlight should desaturate cleanly toward white without clipping negative
  const hdrWater = evalAgxLinear([0.5, 4.0, 8.0]);
  assert.ok(hdrWater[0] > 0.55 && hdrWater[2] > hdrWater[0] && hdrWater[2] <= 1.0);
});

test('WebGPU WGSL fragment shaders compute all fwidth/dpdx/dpdy derivatives strictly before any discard (WGSL uniformity compliance)', () => {
  const shaders: Array<[string, string]> = [
    ['WATER_SURFACE_WGSL', WATER_SURFACE_WGSL],
    ['TERRAIN_WGSL', TERRAIN_WGSL],
    ['POST_PROCESS_WGSL', POST_PROCESS_WGSL],
  ];
  for (const [name, src] of shaders) {
    const discardIdx = src.indexOf('discard;');
    if (discardIdx === -1) continue;
    const afterDiscard = src.slice(discardIdx);
    const forbidden = afterDiscard.match(/\b(fwidth|dpdx|dpdy|textureSample)\s*\(/g);
    assert.equal(
      forbidden,
      null,
      `${name} calls non-uniform derivative/implicit-LOD builtin(s) after discard: ${forbidden?.join(', ')}`,
    );
  }
});

