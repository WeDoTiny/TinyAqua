import test from 'node:test';
import assert from 'node:assert/strict';
import { sampleCrossSection } from './crossSectionSampler';

test('sampleCrossSection extracts accurate X and Z slices with Froude & elevation bounds', () => {
  const n = 5;
  const total = n * n;
  const terrain = new Float32Array(total);
  const water = new Float32Array(total);
  const groundwater = new Float32Array(total);
  const velX = new Float32Array(total);
  const velZ = new Float32Array(total);

  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const idx = z * n + x;
      terrain[idx] = 0.2 * x + 0.1 * z;
      water[idx] = z === 2 ? 0.5 : 0.0;
      groundwater[idx] = 0.15;
      velX[idx] = z === 2 ? 2.0 : 0.0;
      velZ[idx] = 0.0;
    }
  }

  // Slice along X at center Z = 0 -> row index 2 (wet row)
  const sliceX = sampleCrossSection(
    { n, terrain, water, groundwater, velX, velZ },
    'x',
    0,
    16,
    9.81,
  );
  assert.equal(sliceX.axis, 'x');
  assert.equal(sliceX.sliceIndex, 2);
  assert.equal(sliceX.points.length, n);
  assert.equal(sliceX.wetFraction, 1);
  assert.ok(Math.abs(sliceX.maxDepth - 0.5) < 1e-6);
  assert.ok(Math.abs(sliceX.maxSpeed - 2.0) < 1e-6);
  const expectedFr = 2.0 / Math.sqrt(9.81 * 0.5);
  assert.ok(Math.abs(sliceX.maxFroude - expectedFr) < 1e-5);
  assert.ok(Math.abs(sliceX.points[0].coord - -8) < 1e-6);
  assert.ok(Math.abs(sliceX.points[n - 1].coord - 8) < 1e-6);

  // Slice along Z at X = 0 -> col index 2 (only row 2 is wet -> wetFraction = 1/5)
  const sliceZ = sampleCrossSection(
    { n, terrain, water, groundwater, velX, velZ },
    'z',
    0,
    16,
    9.81,
  );
  assert.equal(sliceZ.axis, 'z');
  assert.equal(sliceZ.sliceIndex, 2);
  assert.ok(Math.abs(sliceZ.wetFraction - 0.2) < 1e-6);
});
