import test from 'node:test';
import assert from 'node:assert/strict';
import { runRitterComparison } from './ritterLabHelper';

test('runRitterComparison converges with 2nd-order MUSCL outperforming 1st-order Godunov', () => {
  const o1 = runRitterComparison({ nCells: 100, order: 1, targetTime: 1.0 });
  const o2 = runRitterComparison({ nCells: 200, order: 2, targetTime: 1.0 });

  assert.equal(o1.completed, true);
  assert.equal(o2.completed, true);
  assert.ok(o1.minDepth >= 0 && o2.minDepth >= 0);
  assert.ok(o2.maxInterfaceCfl <= 0.4501);
  assert.ok(
    o2.l1H < o1.l1H * 0.65,
    `Expected 2nd-order N=200 L1(h)=${o2.l1H} to significantly beat 1st-order N=100 L1(h)=${o1.l1H}`,
  );
  assert.ok(o2.points.length >= 40);
  assert.ok(Math.abs(o2.points[0].x - o2.xMin) < 0.2);
  assert.ok(Math.abs(o2.points[o2.points.length - 1].x - o2.xMax) < 0.2);
});
