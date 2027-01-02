/**
 * Zero-Dependency Compiled WebAssembly Particle Solver Kernel
 * (SPH, PBF, FLIP, APIC, MLS-MPM + Boundaries + Solid Grid + NaN/CFL Scan)
 *
 * Uses a single zero-copy WebAssembly.Memory linear slab so ParticleFluidSolver,
 * Three.js InstancedMesh rendering, and NASA Scientific Validation read/write
 * pos/vel/density/pressure/affineC/volRatioJ/deformationF/grid* directly with
 * zero buffer copies while compiled native WASM executes 100% of every hot loop:
 *   1. buildNeighborArena: O(N) direct 3D cell grid + 14-cell half-stencil unique pairs
 *   2. pbfSolveIteration:  Macklin & Müller (2013) Poly6/Spiky constraint + tensile sCorr
 *   3. pbfApplyXsph:       Zero-pos-load XSPH viscosity reusing cached pairW
 *   4. stepSphPairs:       WCSPH Poly6 density + Tait EOS + symmetric pressure/viscosity/cohesion
 *   5. pbfPredict / pbfUpdateVel / sphIntegrate: Zero-cold-start particle kinematics
 *   6. markSolidGridCells: Column-first Eulerian solid obstacle & terrain voxelization
 *   7. stepGridHybrid:     FLIP & APIC (27-tap Quadratic B-Spline P2G/G2P + compacted SOR)
 *   8. stepMpm:            MLS-MPM (liquid bulk+viscous & frozen Neo-Hookean F_p elastoplasticity)
 *   9. enforceBoundaries:  Terrain + AABB obstacle + capillary wall collision enforcement
 *  10. scanMaxV2:          Zero-allocation inline CFL max-speed & NaN/Inf sentinel
 */

import {
  FuncBuilder,
  I32,
  F32,
  OP,
  uleb,
  encodeSection,
  encodeStr,
} from './wasmSweKernel';

const OP_I32_STORE = 0x36;
const OP_I32_STORE8 = 0x3a;
const OP_I32_DIV_S = 0x6d;
const OP_F32_FLOOR = 0x8e;

// Eulerian 3D background grid dimensions (must match particleSolvers.ts)
export const PARTICLE_GRID_PAD = 2;
export const PARTICLE_GRID_X = 24;
export const PARTICLE_GRID_Y = 14;
export const PARTICLE_GRID_Z = 24;
export const PARTICLE_GRID_SLICE = PARTICLE_GRID_X * PARTICLE_GRID_Z; // 576
export const PARTICLE_GRID_CELLS = PARTICLE_GRID_X * PARTICLE_GRID_Y * PARTICLE_GRID_Z; // 8064
export const MAX_TERRAIN_DIM = 128;
export const MAX_TERRAIN_CELLS = MAX_TERRAIN_DIM * MAX_TERRAIN_DIM;
export const MAX_OBS_BOXES = 64;

function loadI32Idx(f: FuncBuilder, base: number, idx: number, byteOffset = 0): void {
  f.get(base).get(idx).i32(2).op(OP.i32_shl).op(OP.i32_add);
  f.code.push(OP.i32_load, 0x02, ...uleb(byteOffset));
}

function storeI32Idx(
  f: FuncBuilder,
  base: number,
  idx: number,
  emitVal: () => void,
  byteOffset = 0,
): void {
  f.get(base).get(idx).i32(2).op(OP.i32_shl).op(OP.i32_add);
  emitVal();
  f.code.push(OP_I32_STORE, 0x02, ...uleb(byteOffset));
}

function storeU8Idx(
  f: FuncBuilder,
  base: number,
  idx: number,
  emitVal: () => void,
  byteOffset = 0,
): void {
  f.get(base).get(idx).op(OP.i32_add);
  emitVal();
  f.code.push(OP_I32_STORE8, 0x00, ...uleb(byteOffset));
}

function storeOutI32(f: FuncBuilder, slot: number, emitVal: () => void): void {
  f.i32(slot * 4);
  emitVal();
  f.code.push(OP_I32_STORE, 0x02, 0x00);
}

function storeOutF32(f: FuncBuilder, slot: number, emitVal: () => void): void {
  f.i32(32 + slot * 4);
  emitVal();
  f.code.push(OP.f32_store, 0x02, 0x00);
}

interface WasmParticleExports {
  buildNeighborArena(
    n: number,
    h: number,
    halfWorld: number,
    nCellX: number,
    nCellY: number,
    nCellZ: number,
    maxCap: number,
    prevDirty: number,
    offPos: number,
    offCellHead: number,
    offCellNext: number,
    offDirtyCells: number,
    offPCellX: number,
    offPCellY: number,
    offPCellZ: number,
    offPairA: number,
    offPairB: number,
  ): void;

  pbfSolveIteration(
    n: number,
    pCount: number,
    h: number,
    h2: number,
    selfRho: number,
    massPoly6: number,
    gradScale: number,
    poly6OverWDq: number,
    kCorr: number,
    rho0: number,
    invRho0: number,
    minRho: number,
    epsRelax: number,
    halfBound: number,
    offPos: number,
    offDensity: number,
    offPressure: number,
    offLambda: number,
    offDeltaPos: number,
    offGradX: number,
    offGradY: number,
    offGradZ: number,
    offSumGradSq: number,
    offPairA: number,
    offPairB: number,
    offActA: number,
    offActB: number,
    offPairGx: number,
    offPairGy: number,
    offPairGz: number,
    offPairSCorr: number,
    offPairW: number,
  ): void;

  pbfApplyXsph(
    n: number,
    actCount: number,
    cMassPoly6: number,
    offVel: number,
    offVelTmp: number,
    offDensity: number,
    offSphInvRho: number,
    offActA: number,
    offActB: number,
    offPairW: number,
  ): void;

  stepSphPairs(
    n: number,
    pCount: number,
    h: number,
    h2: number,
    selfRho: number,
    massPoly6: number,
    invRho0: number,
    minRho: number,
    taitB: number,
    windAx: number,
    baseAy: number,
    windAz: number,
    negMassSpiky: number,
    muMassVisc: number,
    cohActive: number,
    cohFactor: number,
    offPos: number,
    offVel: number,
    offAcc: number,
    offDensity: number,
    offPressure: number,
    offSphInvRho: number,
    offSphPOverRho2: number,
    offPairA: number,
    offPairB: number,
  ): void;

  pbfPredict(
    n: number,
    dt: number,
    ayExt: number,
    offPos: number,
    offPrevPos: number,
    offVel: number,
  ): void;

  pbfUpdateVel(
    n: number,
    invDt: number,
    offPos: number,
    offPrevPos: number,
    offVel: number,
  ): void;

  sphIntegrate(
    n: number,
    dt: number,
    iceDamp: number,
    offPos: number,
    offVel: number,
    offAcc: number,
  ): void;

  markSolidGridCells(
    terrainN: number,
    obsCount: number,
    offGridSolid: number,
    offTerrain: number,
    offObsBoxes: number,
  ): void;

  stepGridHybrid(
    n: number,
    isApic: number,
    dt: number,
    pMass: number,
    waterDensity: number,
    windDx: number,
    gravDy: number,
    windDz: number,
    damp: number,
    offPos: number,
    offVel: number,
    offAffineC: number,
    offPressure: number,
    offGridMass: number,
    offGridVx: number,
    offGridVy: number,
    offGridVz: number,
    offGridOldVx: number,
    offGridOldVy: number,
    offGridOldVz: number,
    offGridDiv: number,
    offGridP: number,
    offGridSolid: number,
    offActiveNodes: number,
    offActiveRhs: number,
    offActiveInvDiag: number,
  ): void;

  stepMpm(
    n: number,
    isFrozen: number,
    dt: number,
    pMass: number,
    pVol: number,
    bulkK: number,
    muIce: number,
    lambdaIce: number,
    muViscLiquid: number,
    gravDy: number,
    damp: number,
    offPos: number,
    offVel: number,
    offAffineC: number,
    offVolRatioJ: number,
    offDeformF: number,
    offPressure: number,
    offGridMass: number,
    offGridVx: number,
    offGridVy: number,
    offGridVz: number,
    offGridSolid: number,
  ): void;

  enforceBoundaries(
    n: number,
    bound: number,
    bounce: number,
    capPull: number,
    terrainN: number,
    obsCount: number,
    offPos: number,
    offVel: number,
    offTerrain: number,
    offObsBoxes: number,
  ): void;

  scanMaxV2(
    n: number,
    checkAll: number,
    offPos: number,
    offVel: number,
    offPressure: number,
  ): void;
}

// ---------------------------------------------------------------------------
// Kernel 1: buildNeighborArena (O(N) 3D Cell Grid + 14-Cell Half-Stencil)
// Writes outI32[0] = dirtyCount, outI32[1] = pairCount
// ---------------------------------------------------------------------------
function buildNeighborArenaWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const h = f.param(F32);
  const halfWorld = f.param(F32);
  const nCellX = f.param(I32);
  const nCellY = f.param(I32);
  const nCellZ = f.param(I32);
  const maxCap = f.param(I32);
  const prevDirty = f.param(I32);
  const offPos = f.param(I32);
  const offCellHead = f.param(I32);
  const offCellNext = f.param(I32);
  const offDirtyCells = f.param(I32);
  const offPCellX = f.param(I32);
  const offPCellY = f.param(I32);
  const offPCellZ = f.param(I32);
  const offPairA = f.param(I32);
  const offPairB = f.param(I32);

  const d = f.local(I32);
  const i = f.local(I32);
  const j = f.local(I32);
  const i3 = f.local(I32);
  const j3 = f.local(I32);
  const cx = f.local(I32);
  const cy = f.local(I32);
  const cz = f.local(I32);
  const cIdx = f.local(I32);
  const head = f.local(I32);
  const headI = f.local(I32);
  const headJ = f.local(I32);
  const dirtyCount = f.local(I32);
  const cursor = f.local(I32);
  const sliceNbr = f.local(I32);
  const xMin = f.local(I32);
  const xMax = f.local(I32);
  const zMin = f.local(I32);
  const zMax = f.local(I32);
  const dx = f.local(I32);
  const dz = f.local(I32);
  const baseZ = f.local(I32);
  const baseY = f.local(I32);
  const baseYZ = f.local(I32);
  const cellTmp = f.local(I32);

  const h2 = f.local(F32);
  const invH = f.local(F32);
  const px = f.local(F32);
  const py = f.local(F32);
  const pz = f.local(F32);
  const rx = f.local(F32);
  const ry = f.local(F32);
  const rz = f.local(F32);
  const r2 = f.local(F32);

  f.get(h).get(h).op(OP.f32_mul).set(h2);
  f.f32(1).get(h).op(OP.f32_div).set(invH);
  f.get(nCellZ).get(nCellX).op(OP.i32_mul).set(sliceNbr);

  // Clear previously occupied cell heads
  f.i32(0).set(d);
  f.block(() => {
    f.loop(() => {
      f.get(d).get(prevDirty).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offDirtyCells, d);
      f.set(cIdx);
      storeI32Idx(f, offCellHead, cIdx, () => f.i32(-1));
      f.get(d).i32(1).op(OP.i32_add).set(d);
      f.br(0);
    });
  });

  // Insert particles into 3D cell grid
  f.i32(0).set(dirtyCount);
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);

      f.loadF32(offPos, i3, 0).get(halfWorld).op(OP.f32_add).get(invH).op(OP.f32_mul)
        .op(OP_F32_FLOOR).op(OP.i32_trunc_f32_s).i32(1).op(OP.i32_add).set(cx);
      f.loadF32(offPos, i3, 4).get(invH).op(OP.f32_mul)
        .op(OP_F32_FLOOR).op(OP.i32_trunc_f32_s).i32(1).op(OP.i32_add).set(cy);
      f.loadF32(offPos, i3, 8).get(halfWorld).op(OP.f32_add).get(invH).op(OP.f32_mul)
        .op(OP_F32_FLOOR).op(OP.i32_trunc_f32_s).i32(1).op(OP.i32_add).set(cz);

      f.get(cx).i32(0).op(OP.i32_lt_s).if_(() => f.i32(0).set(cx), () => {
        f.get(cx).get(nCellX).op(OP.i32_ge_s).if_(() => f.get(nCellX).i32(1).op(OP.i32_sub).set(cx));
      });
      f.get(cy).i32(0).op(OP.i32_lt_s).if_(() => f.i32(0).set(cy), () => {
        f.get(cy).get(nCellY).op(OP.i32_ge_s).if_(() => f.get(nCellY).i32(1).op(OP.i32_sub).set(cy));
      });
      f.get(cz).i32(0).op(OP.i32_lt_s).if_(() => f.i32(0).set(cz), () => {
        f.get(cz).get(nCellZ).op(OP.i32_ge_s).if_(() => f.get(nCellZ).i32(1).op(OP.i32_sub).set(cz));
      });

      storeI32Idx(f, offPCellX, i, () => f.get(cx));
      storeI32Idx(f, offPCellY, i, () => f.get(cy));
      storeI32Idx(f, offPCellZ, i, () => f.get(cz));

      f.get(cy).get(nCellZ).op(OP.i32_mul).get(cz).op(OP.i32_add).get(nCellX).op(OP.i32_mul).get(cx).op(OP.i32_add).set(cIdx);
      loadI32Idx(f, offCellHead, cIdx);
      f.set(head);
      f.get(head).i32(-1).op(OP.i32_eq).if_(() => {
        storeI32Idx(f, offDirtyCells, dirtyCount, () => f.get(cIdx));
        f.get(dirtyCount).i32(1).op(OP.i32_add).set(dirtyCount);
      });
      storeI32Idx(f, offCellNext, i, () => f.get(head));
      storeI32Idx(f, offCellHead, cIdx, () => f.get(i));

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  const emitCrossCellPairs = () => {
    f.get(headI).set(i);
    f.block(() => {
      f.loop(() => {
        f.get(i).i32(-1).op(OP.i32_eq).brIf(1);
        f.get(i).i32(3).op(OP.i32_mul).set(i3);
        f.loadF32(offPos, i3, 0).set(px);
        f.loadF32(offPos, i3, 4).set(py);
        f.loadF32(offPos, i3, 8).set(pz);
        f.get(headJ).set(j);
        f.block(() => {
          f.loop(() => {
            f.get(j).i32(-1).op(OP.i32_eq).brIf(1);
            f.get(j).i32(3).op(OP.i32_mul).set(j3);
            f.get(px).loadF32(offPos, j3, 0).op(OP.f32_sub).set(rx);
            f.get(py).loadF32(offPos, j3, 4).op(OP.f32_sub).set(ry);
            f.get(pz).loadF32(offPos, j3, 8).op(OP.f32_sub).set(rz);
            f.get(rx).get(rx).op(OP.f32_mul)
              .get(ry).get(ry).op(OP.f32_mul).op(OP.f32_add)
              .get(rz).get(rz).op(OP.f32_mul).op(OP.f32_add).set(r2);
            f.get(r2).f32(1e-8).op(OP.f32_gt)
              .get(r2).get(h2).op(OP.f32_lt).op(OP.i32_and)
              .get(cursor).get(maxCap).op(OP.i32_lt_s).op(OP.i32_and)
              .if_(() => {
                storeI32Idx(f, offPairA, cursor, () => f.get(i));
                storeI32Idx(f, offPairB, cursor, () => f.get(j));
                f.get(cursor).i32(1).op(OP.i32_add).set(cursor);
              });
            loadI32Idx(f, offCellNext, j);
            f.set(j);
            f.br(0);
          });
        });
        loadI32Idx(f, offCellNext, i);
        f.set(i);
        f.br(0);
      });
    });
  };

  // Walk occupied cells with 14-cell half-stencil
  f.i32(0).set(cursor);
  f.i32(0).set(d);
  f.block(() => {
    f.loop(() => {
      f.get(d).get(dirtyCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offDirtyCells, d);
      f.set(cIdx);
      loadI32Idx(f, offCellHead, cIdx);
      f.set(headI);
      loadI32Idx(f, offPCellX, headI);
      f.set(cx);
      loadI32Idx(f, offPCellY, headI);
      f.set(cy);
      loadI32Idx(f, offPCellZ, headI);
      f.set(cz);

      // 1. Self-cell pairs
      f.get(headI).set(i);
      f.block(() => {
        f.loop(() => {
          f.get(i).i32(-1).op(OP.i32_eq).brIf(1);
          f.get(i).i32(3).op(OP.i32_mul).set(i3);
          f.loadF32(offPos, i3, 0).set(px);
          f.loadF32(offPos, i3, 4).set(py);
          f.loadF32(offPos, i3, 8).set(pz);
          loadI32Idx(f, offCellNext, i);
          f.set(j);
          f.block(() => {
            f.loop(() => {
              f.get(j).i32(-1).op(OP.i32_eq).brIf(1);
              f.get(j).i32(3).op(OP.i32_mul).set(j3);
              f.get(px).loadF32(offPos, j3, 0).op(OP.f32_sub).set(rx);
              f.get(py).loadF32(offPos, j3, 4).op(OP.f32_sub).set(ry);
              f.get(pz).loadF32(offPos, j3, 8).op(OP.f32_sub).set(rz);
              f.get(rx).get(rx).op(OP.f32_mul)
                .get(ry).get(ry).op(OP.f32_mul).op(OP.f32_add)
                .get(rz).get(rz).op(OP.f32_mul).op(OP.f32_add).set(r2);
              f.get(r2).f32(1e-8).op(OP.f32_gt)
                .get(r2).get(h2).op(OP.f32_lt).op(OP.i32_and)
                .get(cursor).get(maxCap).op(OP.i32_lt_s).op(OP.i32_and)
                .if_(() => {
                  storeI32Idx(f, offPairA, cursor, () => f.get(i));
                  storeI32Idx(f, offPairB, cursor, () => f.get(j));
                  f.get(cursor).i32(1).op(OP.i32_add).set(cursor);
                });
              loadI32Idx(f, offCellNext, j);
              f.set(j);
              f.br(0);
            });
          });
          loadI32Idx(f, offCellNext, i);
          f.set(i);
          f.br(0);
        });
      });

      // Bounds for 13 forward cells
      f.i32(0).set(xMin);
      f.get(cx).i32(0).op(OP.i32_gt_s).if_(() => f.i32(-1).set(xMin));
      f.i32(0).set(xMax);
      f.get(cx).i32(1).op(OP.i32_add).get(nCellX).op(OP.i32_lt_s).if_(() => f.i32(1).set(xMax));
      f.i32(0).set(zMin);
      f.get(cz).i32(0).op(OP.i32_gt_s).if_(() => f.i32(-1).set(zMin));
      f.i32(0).set(zMax);
      f.get(cz).i32(1).op(OP.i32_add).get(nCellZ).op(OP.i32_lt_s).if_(() => f.i32(1).set(zMax));

      // (a) (+1, 0, 0)
      f.get(xMax).i32(1).op(OP.i32_eq).if_(() => {
        f.get(cIdx).i32(1).op(OP.i32_add).set(cellTmp);
        loadI32Idx(f, offCellHead, cellTmp);
        f.set(headJ);
        f.get(headJ).i32(-1).op(OP.i32_ne).if_(() => emitCrossCellPairs());
      });

      // (b) (-1..+1, 0, +1)
      f.get(zMax).i32(1).op(OP.i32_eq).if_(() => {
        f.get(cIdx).get(nCellX).op(OP.i32_add).set(baseZ);
        f.get(xMin).set(dx);
        f.block(() => {
          f.loop(() => {
            f.get(dx).get(xMax).op(OP.i32_gt_s).brIf(1);
            f.get(baseZ).get(dx).op(OP.i32_add).set(cellTmp);
            loadI32Idx(f, offCellHead, cellTmp);
            f.set(headJ);
            f.get(headJ).i32(-1).op(OP.i32_ne).if_(() => emitCrossCellPairs());
            f.get(dx).i32(1).op(OP.i32_add).set(dx);
            f.br(0);
          });
        });
      });

      // (c) (-1..+1, +1, -1..+1)
      f.get(cy).i32(1).op(OP.i32_add).get(nCellY).op(OP.i32_lt_s).if_(() => {
        f.get(cIdx).get(sliceNbr).op(OP.i32_add).set(baseY);
        f.get(zMin).set(dz);
        f.block(() => {
          f.loop(() => {
            f.get(dz).get(zMax).op(OP.i32_gt_s).brIf(1);
            f.get(baseY).get(dz).get(nCellX).op(OP.i32_mul).op(OP.i32_add).set(baseYZ);
            f.get(xMin).set(dx);
            f.block(() => {
              f.loop(() => {
                f.get(dx).get(xMax).op(OP.i32_gt_s).brIf(1);
                f.get(baseYZ).get(dx).op(OP.i32_add).set(cellTmp);
                loadI32Idx(f, offCellHead, cellTmp);
                f.set(headJ);
                f.get(headJ).i32(-1).op(OP.i32_ne).if_(() => emitCrossCellPairs());
                f.get(dx).i32(1).op(OP.i32_add).set(dx);
                f.br(0);
              });
            });
            f.get(dz).i32(1).op(OP.i32_add).set(dz);
            f.br(0);
          });
        });
      });

      f.get(d).i32(1).op(OP.i32_add).set(d);
      f.br(0);
    });
  });

  storeOutI32(f, 0, () => f.get(dirtyCount));
  storeOutI32(f, 1, () => f.get(cursor));
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 2: pbfSolveIteration (Macklin & Müller 2013 in Native WASM)
// Writes outI32[2] = actCount
// ---------------------------------------------------------------------------
function buildPbfSolveIterationWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const pCount = f.param(I32);
  const h = f.param(F32);
  const h2 = f.param(F32);
  const selfRho = f.param(F32);
  const massPoly6 = f.param(F32);
  const gradScale = f.param(F32);
  const poly6OverWDq = f.param(F32);
  const kCorr = f.param(F32);
  const rho0 = f.param(F32);
  const invRho0 = f.param(F32);
  const minRho = f.param(F32);
  const epsRelax = f.param(F32);
  const halfBound = f.param(F32);
  const offPos = f.param(I32);
  const offDensity = f.param(I32);
  const offPressure = f.param(I32);
  const offLambda = f.param(I32);
  const offDeltaPos = f.param(I32);
  const offGradX = f.param(I32);
  const offGradY = f.param(I32);
  const offGradZ = f.param(I32);
  const offSumGradSq = f.param(I32);
  const offPairA = f.param(I32);
  const offPairB = f.param(I32);
  const offActA = f.param(I32);
  const offActB = f.param(I32);
  const offPairGx = f.param(I32);
  const offPairGy = f.param(I32);
  const offPairGz = f.param(I32);
  const offPairSCorr = f.param(I32);
  const offPairW = f.param(I32);

  const i = f.local(I32);
  const j = f.local(I32);
  const i3 = f.local(I32);
  const j3 = f.local(I32);
  const k = f.local(I32);
  const actCount = f.local(I32);

  const rx = f.local(F32);
  const ry = f.local(F32);
  const rz = f.local(F32);
  const r2 = f.local(F32);
  const diff = f.local(F32);
  const d3 = f.local(F32);
  const w = f.local(F32);
  const r = f.local(F32);
  const hMinusR = f.local(F32);
  const gNorm = f.local(F32);
  const gMag = f.local(F32);
  const gx = f.local(F32);
  const gy = f.local(F32);
  const gz = f.local(F32);
  const g2 = f.local(F32);
  const ratio = f.local(F32);
  const r2c = f.local(F32);
  const sCorr = f.local(F32);
  const rho = f.local(F32);
  const C = f.local(F32);
  const fVal = f.local(F32);
  const dpx = f.local(F32);
  const dpy = f.local(F32);
  const dpz = f.local(F32);
  const negHalf = f.local(F32);

  f.get(halfBound).op(OP.f32_neg).set(negHalf);

  // 1. Reset per-particle accumulators
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.storeF32(offDensity, i, () => f.get(selfRho));
      f.storeF32(offGradX, i, () => f.f32(0));
      f.storeF32(offGradY, i, () => f.f32(0));
      f.storeF32(offGradZ, i, () => f.f32(0));
      f.storeF32(offSumGradSq, i, () => f.f32(0));
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.storeF32(offDeltaPos, i3, () => f.f32(0), 0);
      f.storeF32(offDeltaPos, i3, () => f.f32(0), 4);
      f.storeF32(offDeltaPos, i3, () => f.f32(0), 8);
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  // 2. Pair density + Spiky gradients + sCorr compaction
  f.i32(0).set(actCount);
  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(pCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offPairA, k);
      f.set(i);
      loadI32Idx(f, offPairB, k);
      f.set(j);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(j).i32(3).op(OP.i32_mul).set(j3);

      f.loadF32(offPos, i3, 0).loadF32(offPos, j3, 0).op(OP.f32_sub).set(rx);
      f.loadF32(offPos, i3, 4).loadF32(offPos, j3, 4).op(OP.f32_sub).set(ry);
      f.loadF32(offPos, i3, 8).loadF32(offPos, j3, 8).op(OP.f32_sub).set(rz);
      f.get(rx).get(rx).op(OP.f32_mul)
        .get(ry).get(ry).op(OP.f32_mul).op(OP.f32_add)
        .get(rz).get(rz).op(OP.f32_mul).op(OP.f32_add).set(r2);

      f.get(r2).f32(1e-8).op(OP.f32_gt).get(r2).get(h2).op(OP.f32_lt).op(OP.i32_and).if_(() => {
        f.get(h2).get(r2).op(OP.f32_sub).set(diff);
        f.get(diff).f32(1e-4).op(OP.f32_ge).if_(() => {
          f.get(diff).get(diff).op(OP.f32_mul).get(diff).op(OP.f32_mul).set(d3);
          f.get(massPoly6).get(d3).op(OP.f32_mul).set(w);
          f.storeF32(offDensity, i, () => f.loadF32(offDensity, i).get(w).op(OP.f32_add));
          f.storeF32(offDensity, j, () => f.loadF32(offDensity, j).get(w).op(OP.f32_add));

          f.get(r2).op(OP.f32_sqrt).set(r);
          f.get(h).get(r).op(OP.f32_sub).set(hMinusR);
          f.get(gradScale).get(hMinusR).op(OP.f32_mul).get(hMinusR).op(OP.f32_mul).set(gNorm);
          f.get(gNorm).get(r).op(OP.f32_div).set(gMag);
          f.get(gMag).get(rx).op(OP.f32_mul).set(gx);
          f.get(gMag).get(ry).op(OP.f32_mul).set(gy);
          f.get(gMag).get(rz).op(OP.f32_mul).set(gz);

          f.storeF32(offGradX, i, () => f.loadF32(offGradX, i).get(gx).op(OP.f32_add));
          f.storeF32(offGradY, i, () => f.loadF32(offGradY, i).get(gy).op(OP.f32_add));
          f.storeF32(offGradZ, i, () => f.loadF32(offGradZ, i).get(gz).op(OP.f32_add));
          f.storeF32(offGradX, j, () => f.loadF32(offGradX, j).get(gx).op(OP.f32_sub));
          f.storeF32(offGradY, j, () => f.loadF32(offGradY, j).get(gy).op(OP.f32_sub));
          f.storeF32(offGradZ, j, () => f.loadF32(offGradZ, j).get(gz).op(OP.f32_sub));

          f.get(gNorm).get(gNorm).op(OP.f32_mul).set(g2);
          f.storeF32(offSumGradSq, i, () => f.loadF32(offSumGradSq, i).get(g2).op(OP.f32_add));
          f.storeF32(offSumGradSq, j, () => f.loadF32(offSumGradSq, j).get(g2).op(OP.f32_add));

          f.get(poly6OverWDq).get(d3).op(OP.f32_mul).set(ratio);
          f.f32(0).set(sCorr);
          f.get(ratio).f32(0.02).op(OP.f32_gt).if_(() => {
            f.get(ratio).get(ratio).op(OP.f32_mul).set(r2c);
            f.get(kCorr).op(OP.f32_neg).get(r2c).op(OP.f32_mul).get(r2c).op(OP.f32_mul).set(sCorr);
          });

          storeI32Idx(f, offActA, actCount, () => f.get(i));
          storeI32Idx(f, offActB, actCount, () => f.get(j));
          f.storeF32(offPairGx, actCount, () => f.get(gx));
          f.storeF32(offPairGy, actCount, () => f.get(gy));
          f.storeF32(offPairGz, actCount, () => f.get(gz));
          f.storeF32(offPairSCorr, actCount, () => f.get(sCorr));
          f.storeF32(offPairW, actCount, () => f.get(d3));
          f.get(actCount).i32(1).op(OP.i32_add).set(actCount);
        });
      });

      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  // 3. Lagrange multiplier lambda[i]
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.loadF32(offDensity, i).set(rho);
      f.storeF32(offDensity, i, () => f.get(rho).get(minRho).op(OP.f32_max));
      f.get(rho).get(invRho0).op(OP.f32_mul).f32(1).op(OP.f32_sub).set(C);
      f.get(C).f32(0).op(OP.f32_gt).if_(
        () => {
          f.loadF32(offGradX, i).set(gx);
          f.loadF32(offGradY, i).set(gy);
          f.loadF32(offGradZ, i).set(gz);
          f.storeF32(offLambda, i, () =>
            f.get(C).op(OP.f32_neg)
              .loadF32(offSumGradSq, i)
              .get(gx).get(gx).op(OP.f32_mul).op(OP.f32_add)
              .get(gy).get(gy).op(OP.f32_mul).op(OP.f32_add)
              .get(gz).get(gz).op(OP.f32_mul).op(OP.f32_add)
              .get(epsRelax).op(OP.f32_add)
              .op(OP.f32_div),
          );
        },
        () => f.storeF32(offLambda, i, () => f.f32(0)),
      );
      f.storeF32(offPressure, i, () =>
        f.get(rho).get(rho0).op(OP.f32_sub).f32(14).op(OP.f32_mul).f32(0).op(OP.f32_max),
      );
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  // 4. Symmetric position correction accumulation
  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(actCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offActA, k);
      f.set(i);
      loadI32Idx(f, offActB, k);
      f.set(j);
      f.loadF32(offLambda, i).loadF32(offLambda, j).op(OP.f32_add)
        .loadF32(offPairSCorr, k).op(OP.f32_add).set(fVal);
      f.get(fVal).loadF32(offPairGx, k).op(OP.f32_mul).set(dpx);
      f.get(fVal).loadF32(offPairGy, k).op(OP.f32_mul).set(dpy);
      f.get(fVal).loadF32(offPairGz, k).op(OP.f32_mul).set(dpz);

      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(j).i32(3).op(OP.i32_mul).set(j3);
      f.storeF32(offDeltaPos, i3, () => f.loadF32(offDeltaPos, i3, 0).get(dpx).op(OP.f32_add), 0);
      f.storeF32(offDeltaPos, i3, () => f.loadF32(offDeltaPos, i3, 4).get(dpy).op(OP.f32_add), 4);
      f.storeF32(offDeltaPos, i3, () => f.loadF32(offDeltaPos, i3, 8).get(dpz).op(OP.f32_add), 8);
      f.storeF32(offDeltaPos, j3, () => f.loadF32(offDeltaPos, j3, 0).get(dpx).op(OP.f32_sub), 0);
      f.storeF32(offDeltaPos, j3, () => f.loadF32(offDeltaPos, j3, 4).get(dpy).op(OP.f32_sub), 4);
      f.storeF32(offDeltaPos, j3, () => f.loadF32(offDeltaPos, j3, 8).get(dpz).op(OP.f32_sub), 8);

      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  // 5. Apply clamped deltaPos & domain clamp
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.loadF32(offDeltaPos, i3, 0).f32(-0.1).op(OP.f32_max).f32(0.1).op(OP.f32_min).set(dpx);
      f.loadF32(offDeltaPos, i3, 4).f32(-0.1).op(OP.f32_max).f32(0.1).op(OP.f32_min).set(dpy);
      f.loadF32(offDeltaPos, i3, 8).f32(-0.1).op(OP.f32_max).f32(0.1).op(OP.f32_min).set(dpz);
      f.storeF32(offDeltaPos, i3, () => f.get(dpx), 0);
      f.storeF32(offDeltaPos, i3, () => f.get(dpy), 4);
      f.storeF32(offDeltaPos, i3, () => f.get(dpz), 8);

      f.storeF32(offPos, i3, () =>
        f.loadF32(offPos, i3, 0).get(dpx).op(OP.f32_add).get(negHalf).op(OP.f32_max).get(halfBound).op(OP.f32_min),
        0,
      );
      f.storeF32(offPos, i3, () =>
        f.loadF32(offPos, i3, 4).get(dpy).op(OP.f32_add).f32(0.04).op(OP.f32_max).f32(5.8).op(OP.f32_min),
        4,
      );
      f.storeF32(offPos, i3, () =>
        f.loadF32(offPos, i3, 8).get(dpz).op(OP.f32_add).get(negHalf).op(OP.f32_max).get(halfBound).op(OP.f32_min),
        8,
      );

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  storeOutI32(f, 2, () => f.get(actCount));
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 3: pbfApplyXsph (Zero-pos-load XSPH Viscosity in Native WASM)
// ---------------------------------------------------------------------------
function buildPbfApplyXsphWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const actCount = f.param(I32);
  const cMassPoly6 = f.param(F32);
  const offVel = f.param(I32);
  const offVelTmp = f.param(I32);
  const offDensity = f.param(I32);
  const offSphInvRho = f.param(I32);
  const offActA = f.param(I32);
  const offActB = f.param(I32);
  const offPairW = f.param(I32);

  const i = f.local(I32);
  const j = f.local(I32);
  const i3 = f.local(I32);
  const j3 = f.local(I32);
  const m = f.local(I32);
  const d3 = f.local(F32);
  const dvx = f.local(F32);
  const dvy = f.local(F32);
  const dvz = f.local(F32);
  const wi = f.local(F32);
  const wj = f.local(F32);

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.storeF32(offSphInvRho, i, () => f.get(cMassPoly6).loadF32(offDensity, i).op(OP.f32_div));
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.storeF32(offVelTmp, i3, () => f.loadF32(offVel, i3, 0), 0);
      f.storeF32(offVelTmp, i3, () => f.loadF32(offVel, i3, 4), 4);
      f.storeF32(offVelTmp, i3, () => f.loadF32(offVel, i3, 8), 8);
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  f.i32(0).set(m);
  f.block(() => {
    f.loop(() => {
      f.get(m).get(actCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offActA, m);
      f.set(i);
      loadI32Idx(f, offActB, m);
      f.set(j);
      f.loadF32(offPairW, m).set(d3);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(j).i32(3).op(OP.i32_mul).set(j3);
      f.loadF32(offVel, j3, 0).loadF32(offVel, i3, 0).op(OP.f32_sub).set(dvx);
      f.loadF32(offVel, j3, 4).loadF32(offVel, i3, 4).op(OP.f32_sub).set(dvy);
      f.loadF32(offVel, j3, 8).loadF32(offVel, i3, 8).op(OP.f32_sub).set(dvz);
      f.loadF32(offSphInvRho, j).get(d3).op(OP.f32_mul).set(wi);
      f.loadF32(offSphInvRho, i).get(d3).op(OP.f32_mul).set(wj);

      f.storeF32(offVelTmp, i3, () => f.loadF32(offVelTmp, i3, 0).get(wi).get(dvx).op(OP.f32_mul).op(OP.f32_add), 0);
      f.storeF32(offVelTmp, i3, () => f.loadF32(offVelTmp, i3, 4).get(wi).get(dvy).op(OP.f32_mul).op(OP.f32_add), 4);
      f.storeF32(offVelTmp, i3, () => f.loadF32(offVelTmp, i3, 8).get(wi).get(dvz).op(OP.f32_mul).op(OP.f32_add), 8);
      f.storeF32(offVelTmp, j3, () => f.loadF32(offVelTmp, j3, 0).get(wj).get(dvx).op(OP.f32_mul).op(OP.f32_sub), 0);
      f.storeF32(offVelTmp, j3, () => f.loadF32(offVelTmp, j3, 4).get(wj).get(dvy).op(OP.f32_mul).op(OP.f32_sub), 4);
      f.storeF32(offVelTmp, j3, () => f.loadF32(offVelTmp, j3, 8).get(wj).get(dvz).op(OP.f32_mul).op(OP.f32_sub), 8);

      f.get(m).i32(1).op(OP.i32_add).set(m);
      f.br(0);
    });
  });

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.storeF32(offVel, i3, () => f.loadF32(offVelTmp, i3, 0), 0);
      f.storeF32(offVel, i3, () => f.loadF32(offVelTmp, i3, 4), 4);
      f.storeF32(offVel, i3, () => f.loadF32(offVelTmp, i3, 8), 8);
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 4: stepSphPairs (WCSPH Density + Tait EOS + Symmetric Forces)
// ---------------------------------------------------------------------------
function buildStepSphPairsWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const pCount = f.param(I32);
  const h = f.param(F32);
  const h2 = f.param(F32);
  const selfRho = f.param(F32);
  const massPoly6 = f.param(F32);
  const invRho0 = f.param(F32);
  const minRho = f.param(F32);
  const taitB = f.param(F32);
  const windAx = f.param(F32);
  const baseAy = f.param(F32);
  const windAz = f.param(F32);
  const negMassSpiky = f.param(F32);
  const muMassVisc = f.param(F32);
  const cohActive = f.param(I32);
  const cohFactor = f.param(F32);
  const offPos = f.param(I32);
  const offVel = f.param(I32);
  const offAcc = f.param(I32);
  const offDensity = f.param(I32);
  const offPressure = f.param(I32);
  const offSphInvRho = f.param(I32);
  const offSphPOverRho2 = f.param(I32);
  const offPairA = f.param(I32);
  const offPairB = f.param(I32);

  const i = f.local(I32);
  const j = f.local(I32);
  const i3 = f.local(I32);
  const j3 = f.local(I32);
  const k = f.local(I32);

  const rx = f.local(F32);
  const ry = f.local(F32);
  const rz = f.local(F32);
  const r2 = f.local(F32);
  const diff = f.local(F32);
  const w = f.local(F32);
  const rho = f.local(F32);
  const invRho = f.local(F32);
  const ratio = f.local(F32);
  const r2p = f.local(F32);
  const pVal = f.local(F32);
  const r = f.local(F32);
  const hMinusR = f.local(F32);
  const invR = f.local(F32);
  const radial = f.local(F32);
  const aVisc = f.local(F32);
  const fx = f.local(F32);
  const fy = f.local(F32);
  const fz = f.local(F32);

  // 1. Initialize density + base accelerations
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.storeF32(offDensity, i, () => f.get(selfRho));
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.storeF32(offAcc, i3, () => f.get(windAx), 0);
      f.storeF32(offAcc, i3, () => f.get(baseAy), 4);
      f.storeF32(offAcc, i3, () => f.get(windAz), 8);
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  // 2. Symmetric pair density
  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(pCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offPairA, k);
      f.set(i);
      loadI32Idx(f, offPairB, k);
      f.set(j);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(j).i32(3).op(OP.i32_mul).set(j3);
      f.loadF32(offPos, i3, 0).loadF32(offPos, j3, 0).op(OP.f32_sub).set(rx);
      f.loadF32(offPos, i3, 4).loadF32(offPos, j3, 4).op(OP.f32_sub).set(ry);
      f.loadF32(offPos, i3, 8).loadF32(offPos, j3, 8).op(OP.f32_sub).set(rz);
      f.get(rx).get(rx).op(OP.f32_mul)
        .get(ry).get(ry).op(OP.f32_mul).op(OP.f32_add)
        .get(rz).get(rz).op(OP.f32_mul).op(OP.f32_add).set(r2);
      f.get(r2).get(h2).op(OP.f32_lt).if_(() => {
        f.get(h2).get(r2).op(OP.f32_sub).set(diff);
        f.get(massPoly6).get(diff).op(OP.f32_mul).get(diff).op(OP.f32_mul).get(diff).op(OP.f32_mul).set(w);
        f.storeF32(offDensity, i, () => f.loadF32(offDensity, i).get(w).op(OP.f32_add));
        f.storeF32(offDensity, j, () => f.loadF32(offDensity, j).get(w).op(OP.f32_add));
      });
      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  // 3. Tait EOS pressure & invRho
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.loadF32(offDensity, i).get(minRho).op(OP.f32_max).set(rho);
      f.storeF32(offDensity, i, () => f.get(rho));
      f.f32(1).get(rho).op(OP.f32_div).set(invRho);
      f.storeF32(offSphInvRho, i, () => f.get(invRho));
      f.get(rho).get(invRho0).op(OP.f32_mul).f32(1.18).op(OP.f32_min).set(ratio);
      f.get(ratio).get(ratio).op(OP.f32_mul).set(r2p);
      f.get(taitB).get(r2p).get(r2p).op(OP.f32_mul).get(r2p).op(OP.f32_mul).get(ratio).op(OP.f32_mul)
        .f32(1).op(OP.f32_sub).op(OP.f32_mul).f32(0).op(OP.f32_max).set(pVal);
      f.storeF32(offPressure, i, () => f.get(pVal));
      f.storeF32(offSphPOverRho2, i, () => f.get(pVal).get(invRho).op(OP.f32_mul).get(invRho).op(OP.f32_mul));
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  // 4. Symmetric pair pressure + viscosity + cohesion forces
  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(pCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offPairA, k);
      f.set(i);
      loadI32Idx(f, offPairB, k);
      f.set(j);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(j).i32(3).op(OP.i32_mul).set(j3);
      f.loadF32(offPos, i3, 0).loadF32(offPos, j3, 0).op(OP.f32_sub).set(rx);
      f.loadF32(offPos, i3, 4).loadF32(offPos, j3, 4).op(OP.f32_sub).set(ry);
      f.loadF32(offPos, i3, 8).loadF32(offPos, j3, 8).op(OP.f32_sub).set(rz);
      f.get(rx).get(rx).op(OP.f32_mul)
        .get(ry).get(ry).op(OP.f32_mul).op(OP.f32_add)
        .get(rz).get(rz).op(OP.f32_mul).op(OP.f32_add).set(r2);
      f.get(r2).f32(1e-8).op(OP.f32_gt).get(r2).get(h2).op(OP.f32_lt).op(OP.i32_and).if_(() => {
        f.get(r2).op(OP.f32_sqrt).set(r);
        f.get(h).get(r).op(OP.f32_sub).set(hMinusR);
        f.f32(1).get(r).op(OP.f32_div).set(invR);

        f.get(negMassSpiky)
          .loadF32(offSphPOverRho2, i).loadF32(offSphPOverRho2, j).op(OP.f32_add).op(OP.f32_mul)
          .get(hMinusR).op(OP.f32_mul).get(hMinusR).op(OP.f32_mul).get(invR).op(OP.f32_mul)
          .set(radial);
        f.get(cohActive).if_(() => {
          f.get(radial).get(cohFactor).get(hMinusR).op(OP.f32_mul).get(invR).op(OP.f32_mul)
            .op(OP.f32_add).set(radial);
        });

        f.get(muMassVisc).loadF32(offSphInvRho, i).op(OP.f32_mul)
          .loadF32(offSphInvRho, j).op(OP.f32_mul).get(hMinusR).op(OP.f32_mul).set(aVisc);

        f.get(radial).get(rx).op(OP.f32_mul)
          .get(aVisc).loadF32(offVel, j3, 0).loadF32(offVel, i3, 0).op(OP.f32_sub).op(OP.f32_mul)
          .op(OP.f32_add).set(fx);
        f.get(radial).get(ry).op(OP.f32_mul)
          .get(aVisc).loadF32(offVel, j3, 4).loadF32(offVel, i3, 4).op(OP.f32_sub).op(OP.f32_mul)
          .op(OP.f32_add).set(fy);
        f.get(radial).get(rz).op(OP.f32_mul)
          .get(aVisc).loadF32(offVel, j3, 8).loadF32(offVel, i3, 8).op(OP.f32_sub).op(OP.f32_mul)
          .op(OP.f32_add).set(fz);

        f.storeF32(offAcc, i3, () => f.loadF32(offAcc, i3, 0).get(fx).op(OP.f32_add), 0);
        f.storeF32(offAcc, i3, () => f.loadF32(offAcc, i3, 4).get(fy).op(OP.f32_add), 4);
        f.storeF32(offAcc, i3, () => f.loadF32(offAcc, i3, 8).get(fz).op(OP.f32_add), 8);
        f.storeF32(offAcc, j3, () => f.loadF32(offAcc, j3, 0).get(fx).op(OP.f32_sub), 0);
        f.storeF32(offAcc, j3, () => f.loadF32(offAcc, j3, 4).get(fy).op(OP.f32_sub), 4);
        f.storeF32(offAcc, j3, () => f.loadF32(offAcc, j3, 8).get(fz).op(OP.f32_sub), 8);
      });
      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 5: pbfPredict (Save prevPos, apply external gravity, predict pos)
// ---------------------------------------------------------------------------
function buildPbfPredictWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dt = f.param(F32);
  const ayExt = f.param(F32);
  const offPos = f.param(I32);
  const offPrevPos = f.param(I32);
  const offVel = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);
  const px = f.local(F32);
  const py = f.local(F32);
  const pz = f.local(F32);
  const vy = f.local(F32);
  const ayDt = f.local(F32);

  f.get(ayExt).get(dt).op(OP.f32_mul).set(ayDt);
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.loadF32(offPos, i3, 0).set(px);
      f.loadF32(offPos, i3, 4).set(py);
      f.loadF32(offPos, i3, 8).set(pz);
      f.storeF32(offPrevPos, i3, () => f.get(px), 0);
      f.storeF32(offPrevPos, i3, () => f.get(py), 4);
      f.storeF32(offPrevPos, i3, () => f.get(pz), 8);

      f.loadF32(offVel, i3, 4).get(ayDt).op(OP.f32_add).set(vy);
      f.storeF32(offVel, i3, () => f.get(vy), 4);

      f.storeF32(offPos, i3, () => f.get(px).loadF32(offVel, i3, 0).get(dt).op(OP.f32_mul).op(OP.f32_add), 0);
      f.storeF32(offPos, i3, () => f.get(py).get(vy).get(dt).op(OP.f32_mul).op(OP.f32_add), 4);
      f.storeF32(offPos, i3, () => f.get(pz).loadF32(offVel, i3, 8).get(dt).op(OP.f32_mul).op(OP.f32_add), 8);

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 6: pbfUpdateVel (vel = (pos - prevPos) * invDt)
// ---------------------------------------------------------------------------
function buildPbfUpdateVelWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const invDt = f.param(F32);
  const offPos = f.param(I32);
  const offPrevPos = f.param(I32);
  const offVel = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.storeF32(offVel, i3, () => f.loadF32(offPos, i3, 0).loadF32(offPrevPos, i3, 0).op(OP.f32_sub).get(invDt).op(OP.f32_mul), 0);
      f.storeF32(offVel, i3, () => f.loadF32(offPos, i3, 4).loadF32(offPrevPos, i3, 4).op(OP.f32_sub).get(invDt).op(OP.f32_mul), 4);
      f.storeF32(offVel, i3, () => f.loadF32(offPos, i3, 8).loadF32(offPrevPos, i3, 8).op(OP.f32_sub).get(invDt).op(OP.f32_mul), 8);
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 7: sphIntegrate (Clamp acc, semi-implicit Euler vel & pos)
// ---------------------------------------------------------------------------
function buildSphIntegrateWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dt = f.param(F32);
  const iceDamp = f.param(F32);
  const offPos = f.param(I32);
  const offVel = f.param(I32);
  const offAcc = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);
  const ax = f.local(F32);
  const ay = f.local(F32);
  const az = f.local(F32);
  const vx = f.local(F32);
  const vy = f.local(F32);
  const vz = f.local(F32);

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);

      f.loadF32(offAcc, i3, 0).f32(-50).op(OP.f32_max).f32(50).op(OP.f32_min).set(ax);
      f.loadF32(offAcc, i3, 4).f32(-50).op(OP.f32_max).f32(50).op(OP.f32_min).set(ay);
      f.loadF32(offAcc, i3, 8).f32(-50).op(OP.f32_max).f32(50).op(OP.f32_min).set(az);
      f.storeF32(offAcc, i3, () => f.get(ax), 0);
      f.storeF32(offAcc, i3, () => f.get(ay), 4);
      f.storeF32(offAcc, i3, () => f.get(az), 8);

      f.loadF32(offVel, i3, 0).get(ax).get(dt).op(OP.f32_mul).op(OP.f32_add).get(iceDamp).op(OP.f32_mul).set(vx);
      f.loadF32(offVel, i3, 4).get(ay).get(dt).op(OP.f32_mul).op(OP.f32_add).get(iceDamp).op(OP.f32_mul).set(vy);
      f.loadF32(offVel, i3, 8).get(az).get(dt).op(OP.f32_mul).op(OP.f32_add).get(iceDamp).op(OP.f32_mul).set(vz);
      f.storeF32(offVel, i3, () => f.get(vx), 0);
      f.storeF32(offVel, i3, () => f.get(vy), 4);
      f.storeF32(offVel, i3, () => f.get(vz), 8);

      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 0).get(vx).get(dt).op(OP.f32_mul).op(OP.f32_add), 0);
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 4).get(vy).get(dt).op(OP.f32_mul).op(OP.f32_add), 4);
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 8).get(vz).get(dt).op(OP.f32_mul).op(OP.f32_add), 8);

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });
  return f;
}

// Helper to emit terrain lookup into `bedYLocal` using cached 2D terrain heightmap
function emitSampleTerrainCache(
  f: FuncBuilder,
  wxLocal: number,
  wzLocal: number,
  terrainN: number,
  nM1F: number,
  offTerrain: number,
  gxLocal: number,
  gzLocal: number,
  idxLocal: number,
  outBedLocal: number,
): void {
  f.get(wxLocal).f32(0.1).op(OP.f32_mul).f32(0.5).op(OP.f32_add)
    .get(nM1F).op(OP.f32_mul).f32(0.5).op(OP.f32_add)
    .op(OP_F32_FLOOR).f32(0).op(OP.f32_max).get(nM1F).op(OP.f32_min)
    .op(OP.i32_trunc_f32_s).set(gxLocal);
  f.get(wzLocal).f32(0.1).op(OP.f32_mul).f32(0.5).op(OP.f32_add)
    .get(nM1F).op(OP.f32_mul).f32(0.5).op(OP.f32_add)
    .op(OP_F32_FLOOR).f32(0).op(OP.f32_max).get(nM1F).op(OP.f32_min)
    .op(OP.i32_trunc_f32_s).set(gzLocal);
  f.get(gzLocal).get(terrainN).op(OP.i32_mul).get(gxLocal).op(OP.i32_add).set(idxLocal);
  f.loadF32(offTerrain, idxLocal).set(outBedLocal);
}

// ---------------------------------------------------------------------------
// Kernel 8: markSolidGridCells (Column-first Eulerian solid voxelization)
// ---------------------------------------------------------------------------
function buildMarkSolidGridCellsWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const terrainN = f.param(I32);
  const obsCount = f.param(I32);
  const offGridSolid = f.param(I32);
  const offTerrain = f.param(I32);
  const offObsBoxes = f.param(I32);

  const z = f.local(I32);
  const x = f.local(I32);
  const y = f.local(I32);
  const b = f.local(I32);
  const b6 = f.local(I32);
  const zOff = f.local(I32);
  const colIdx = f.local(I32);
  const gi = f.local(I32);
  const zOut = f.local(I32);
  const gx = f.local(I32);
  const gz = f.local(I32);
  const tIdx = f.local(I32);

  const nM1F = f.local(F32);
  const wz = f.local(F32);
  const wx = f.local(F32);
  const solidTop = f.local(F32);
  const crestY = f.local(F32);

  const GRID_PAD = PARTICLE_GRID_PAD;
  const GRID_X = PARTICLE_GRID_X;
  const GRID_Y = PARTICLE_GRID_Y;
  const GRID_Z = PARTICLE_GRID_Z;
  const SLICE = PARTICLE_GRID_SLICE;
  const xHi = GRID_X - 1 - GRID_PAD;
  const zHi = GRID_Z - 1 - GRID_PAD;

  f.get(terrainN).i32(1).op(OP.i32_sub).op(OP.f32_convert_i32_s).set(nM1F);

  f.i32(0).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).i32(GRID_Z).op(OP.i32_ge_s).brIf(1);
      f.get(z).i32(GRID_PAD).op(OP.i32_sub).op(OP.f32_convert_i32_s).f32(0.5).op(OP.f32_mul).f32(5.0).op(OP.f32_sub).set(wz);
      f.get(z).i32(GRID_PAD).op(OP.i32_lt_s).get(z).i32(zHi).op(OP.i32_gt_s).op(OP.i32_or).set(zOut);
      f.get(z).i32(GRID_X).op(OP.i32_mul).set(zOff);

      f.i32(0).set(x);
      f.block(() => {
        f.loop(() => {
          f.get(x).i32(GRID_X).op(OP.i32_ge_s).brIf(1);
          f.get(zOff).get(x).op(OP.i32_add).set(colIdx);

          f.get(zOut)
            .get(x).i32(GRID_PAD).op(OP.i32_lt_s).op(OP.i32_or)
            .get(x).i32(xHi).op(OP.i32_gt_s).op(OP.i32_or)
            .if_(
              () => {
                f.i32(0).set(y);
                f.block(() => {
                  f.loop(() => {
                    f.get(y).i32(GRID_Y).op(OP.i32_ge_s).brIf(1);
                    f.get(y).i32(SLICE).op(OP.i32_mul).get(colIdx).op(OP.i32_add).set(gi);
                    storeU8Idx(f, offGridSolid, gi, () => f.i32(1));
                    f.get(y).i32(1).op(OP.i32_add).set(y);
                    f.br(0);
                  });
                });
              },
              () => {
                f.get(x).i32(GRID_PAD).op(OP.i32_sub).op(OP.f32_convert_i32_s).f32(0.5).op(OP.f32_mul).f32(5.0).op(OP.f32_sub).set(wx);
                emitSampleTerrainCache(f, wx, wz, terrainN, nM1F, offTerrain, gx, gz, tIdx, solidTop);

                f.i32(0).set(b);
                f.block(() => {
                  f.loop(() => {
                    f.get(b).get(obsCount).op(OP.i32_ge_s).brIf(1);
                    f.get(b).i32(6).op(OP.i32_mul).set(b6);
                    f.get(wx).loadF32(offObsBoxes, b6, 0).op(OP.f32_sub).op(OP.f32_abs).loadF32(offObsBoxes, b6, 4).op(OP.f32_lt)
                      .get(wz).loadF32(offObsBoxes, b6, 8).op(OP.f32_sub).op(OP.f32_abs).loadF32(offObsBoxes, b6, 12).op(OP.f32_lt)
                      .op(OP.i32_and)
                      .if_(() => {
                        f.loadF32(offObsBoxes, b6, 16).set(crestY);
                        f.get(crestY).get(solidTop).op(OP.f32_gt).if_(() => f.get(crestY).set(solidTop));
                      });
                    f.get(b).i32(1).op(OP.i32_add).set(b);
                    f.br(0);
                  });
                });

                f.i32(0).set(y);
                f.block(() => {
                  f.loop(() => {
                    f.get(y).i32(GRID_Y).op(OP.i32_ge_s).brIf(1);
                    f.get(y).i32(SLICE).op(OP.i32_mul).get(colIdx).op(OP.i32_add).set(gi);
                    f.get(y).i32(GRID_PAD).op(OP.i32_lt_s)
                      .get(y).i32(GRID_PAD).op(OP.i32_sub).op(OP.f32_convert_i32_s).f32(0.5).op(OP.f32_mul).get(solidTop).op(OP.f32_lt)
                      .op(OP.i32_or)
                      .if_(
                        () => storeU8Idx(f, offGridSolid, gi, () => f.i32(1)),
                        () => storeU8Idx(f, offGridSolid, gi, () => f.i32(0)),
                      );
                    f.get(y).i32(1).op(OP.i32_add).set(y);
                    f.br(0);
                  });
                });
              },
            );

          f.get(x).i32(1).op(OP.i32_add).set(x);
          f.br(0);
        });
      });

      f.get(z).i32(1).op(OP.i32_add).set(z);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 9: stepGridHybrid (Compiled Native WASM FLIP & APIC Solver)
// Writes outF32[0] = divBeforeSq, outF32[1] = divAfterSq, outI32[3] = activeCount
// ---------------------------------------------------------------------------
function buildStepGridHybridWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const isApic = f.param(I32);
  const dt = f.param(F32);
  const pMass = f.param(F32);
  const waterDensity = f.param(F32);
  const windDx = f.param(F32);
  const gravDy = f.param(F32);
  const windDz = f.param(F32);
  const damp = f.param(F32);
  const offPos = f.param(I32);
  const offVel = f.param(I32);
  const offAffineC = f.param(I32);
  const offPressure = f.param(I32);
  const offGridMass = f.param(I32);
  const offGridVx = f.param(I32);
  const offGridVy = f.param(I32);
  const offGridVz = f.param(I32);
  const offGridOldVx = f.param(I32);
  const offGridOldVy = f.param(I32);
  const offGridOldVz = f.param(I32);
  const offGridDiv = f.param(I32);
  const offGridP = f.param(I32);
  const offGridSolid = f.param(I32);
  const offActiveNodes = f.param(I32);
  const offActiveRhs = f.param(I32);
  const offActiveInvDiag = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);
  const i9 = f.local(I32);
  const gi = f.local(I32);
  const bx = f.local(I32);
  const by = f.local(I32);
  const bz = f.local(I32);
  const dy = f.local(I32);
  const dz = f.local(I32);
  const yBase = f.local(I32);
  const yzBase = f.local(I32);
  const y = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const yOff = f.local(I32);
  const yzOff = f.local(I32);
  const yInt = f.local(I32);
  const yzInt = f.local(I32);
  const activeCount = f.local(I32);
  const k = f.local(I32);
  const iter = f.local(I32);
  const nb = f.local(I32);
  const rem = f.local(I32);
  const diag = f.local(I32);
  const sR = f.local(I32);
  const sL = f.local(I32);
  const sU = f.local(I32);
  const sD = f.local(I32);
  const sF = f.local(I32);
  const sB = f.local(I32);

  const gxF = f.local(F32);
  const gyF = f.local(F32);
  const gzF = f.local(F32);
  const fx = f.local(F32);
  const fy = f.local(F32);
  const fz = f.local(F32);
  const tmp = f.local(F32);
  const wx0 = f.local(F32); const wx1 = f.local(F32); const wx2 = f.local(F32);
  const wy0 = f.local(F32); const wy1 = f.local(F32); const wy2 = f.local(F32);
  const wz0 = f.local(F32); const wz1 = f.local(F32); const wz2 = f.local(F32);
  const wy = f.local(F32);
  const wyz = f.local(F32);
  const dpx0 = f.local(F32); const dpx1 = f.local(F32); const dpx2 = f.local(F32);
  const dpy = f.local(F32);
  const dpz = f.local(F32);
  const v0x = f.local(F32); const v0y = f.local(F32); const v0z = f.local(F32);
  const c00 = f.local(F32); const c01 = f.local(F32); const c02 = f.local(F32);
  const c10 = f.local(F32); const c11 = f.local(F32); const c12 = f.local(F32);
  const c20 = f.local(F32); const c21 = f.local(F32); const c22 = f.local(F32);
  const vyBaseX = f.local(F32); const vyBaseY = f.local(F32); const vyBaseZ = f.local(F32);
  const vyzX = f.local(F32); const vyzY = f.local(F32); const vyzZ = f.local(F32);
  const mTap = f.local(F32);
  const mVal = f.local(F32);
  const invM = f.local(F32);
  const vx = f.local(F32); const vy = f.local(F32); const vz = f.local(F32);
  const scaleP = f.local(F32);
  const gradCoeff = f.local(F32);
  const divBeforeSq = f.local(F32);
  const divAfterSq = f.local(F32);
  const div = f.local(F32);
  const vR = f.local(F32); const vL = f.local(F32);
  const vU = f.local(F32); const vD = f.local(F32);
  const vF = f.local(F32); const vB = f.local(F32);
  const invDiag = f.local(F32);
  const sumP = f.local(F32);
  const pOld = f.local(F32);
  const pC = f.local(F32);
  const pR = f.local(F32); const pL = f.local(F32);
  const pU = f.local(F32); const pD = f.local(F32);
  const pF = f.local(F32); const pB = f.local(F32);
  const picX = f.local(F32); const picY = f.local(F32); const picZ = f.local(F32);
  const dVx = f.local(F32); const dVy = f.local(F32); const dVz = f.local(F32);
  const pSample = f.local(F32);
  const wTap = f.local(F32);
  const gvx = f.local(F32); const gvy = f.local(F32); const gvz = f.local(F32);
  const wi = f.local(F32);
  const wix = f.local(F32); const wiy = f.local(F32); const wiz = f.local(F32);

  const GRID_PAD = PARTICLE_GRID_PAD;
  const GRID_X = PARTICLE_GRID_X;
  const GRID_Y = PARTICLE_GRID_Y;
  const GRID_Z = PARTICLE_GRID_Z;
  const SLICE = PARTICLE_GRID_SLICE;
  const GRID_CELLS = PARTICLE_GRID_CELLS;
  const xLo = GRID_PAD;
  const xHi = GRID_X - 1 - GRID_PAD; // 21
  const zLo = GRID_PAD;
  const zHi = GRID_Z - 1 - GRID_PAD; // 21
  const yLo = GRID_PAD;
  const yHi = GRID_Y - 1 - GRID_PAD; // 11
  const xMaxG = GRID_X - 2.5; // 21.5
  const yMaxG = GRID_Y - 2.5; // 11.5
  const zMaxG = GRID_Z - 2.5; // 21.5

  const emitBSplineCoord = () => {
    f.loadF32(offPos, i3, 0).f32(5.0).op(OP.f32_add).f32(2.0).op(OP.f32_mul).f32(2.0).op(OP.f32_add)
      .f32(1.5).op(OP.f32_max).f32(xMaxG).op(OP.f32_min).set(gxF);
    f.loadF32(offPos, i3, 4).f32(2.0).op(OP.f32_mul).f32(2.0).op(OP.f32_add)
      .f32(1.5).op(OP.f32_max).f32(yMaxG).op(OP.f32_min).set(gyF);
    f.loadF32(offPos, i3, 8).f32(5.0).op(OP.f32_add).f32(2.0).op(OP.f32_mul).f32(2.0).op(OP.f32_add)
      .f32(1.5).op(OP.f32_max).f32(zMaxG).op(OP.f32_min).set(gzF);

    f.get(gxF).f32(0.5).op(OP.f32_sub).op(OP.i32_trunc_f32_s).set(bx);
    f.get(gyF).f32(0.5).op(OP.f32_sub).op(OP.i32_trunc_f32_s).set(by);
    f.get(gzF).f32(0.5).op(OP.f32_sub).op(OP.i32_trunc_f32_s).set(bz);

    f.get(gxF).get(bx).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fx);
    f.get(gyF).get(by).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fy);
    f.get(gzF).get(bz).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fz);

    f.f32(1.5).get(fx).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wx0);
    f.get(fx).f32(1.0).op(OP.f32_sub).set(tmp); f.f32(0.75).get(tmp).get(tmp).op(OP.f32_mul).op(OP.f32_sub).set(wx1);
    f.get(fx).f32(0.5).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wx2);

    f.f32(1.5).get(fy).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wy0);
    f.get(fy).f32(1.0).op(OP.f32_sub).set(tmp); f.f32(0.75).get(tmp).get(tmp).op(OP.f32_mul).op(OP.f32_sub).set(wy1);
    f.get(fy).f32(0.5).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wy2);

    f.f32(1.5).get(fz).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wz0);
    f.get(fz).f32(1.0).op(OP.f32_sub).set(tmp); f.f32(0.75).get(tmp).get(tmp).op(OP.f32_mul).op(OP.f32_sub).set(wz1);
    f.get(fz).f32(0.5).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wz2);
  };

  // 0. Clear Eulerian grid arrays in one fused pass
  f.i32(0).set(gi);
  f.block(() => {
    f.loop(() => {
      f.get(gi).i32(GRID_CELLS).op(OP.i32_ge_s).brIf(1);
      f.storeF32(offGridMass, gi, () => f.f32(0));
      f.storeF32(offGridVx, gi, () => f.f32(0));
      f.storeF32(offGridVy, gi, () => f.f32(0));
      f.storeF32(offGridVz, gi, () => f.f32(0));
      f.storeF32(offGridOldVx, gi, () => f.f32(0));
      f.storeF32(offGridOldVy, gi, () => f.f32(0));
      f.storeF32(offGridOldVz, gi, () => f.f32(0));
      f.storeF32(offGridP, gi, () => f.f32(0));
      f.get(gi).i32(1).op(OP.i32_add).set(gi);
      f.br(0);
    });
  });

  // 1. P2G (27-tap Quadratic B-Spline)
  const emitP2gApicTap = (wxL: number, dpxL: number, byteOff: number) => {
    f.get(pMass).get(wxL).op(OP.f32_mul).get(wyz).op(OP.f32_mul).set(mTap);
    f.storeF32(offGridMass, yzBase, () => f.loadF32(offGridMass, yzBase, byteOff).get(mTap).op(OP.f32_add), byteOff);
    f.storeF32(offGridVx, yzBase, () => f.loadF32(offGridVx, yzBase, byteOff).get(mTap).get(vyzX).get(c00).get(dpxL).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVy, yzBase, () => f.loadF32(offGridVy, yzBase, byteOff).get(mTap).get(vyzY).get(c10).get(dpxL).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVz, yzBase, () => f.loadF32(offGridVz, yzBase, byteOff).get(mTap).get(vyzZ).get(c20).get(dpxL).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add), byteOff);
  };
  const emitP2gFlipTap = (wxL: number, byteOff: number) => {
    f.get(pMass).get(wxL).op(OP.f32_mul).get(wyz).op(OP.f32_mul).set(mTap);
    f.storeF32(offGridMass, yzBase, () => f.loadF32(offGridMass, yzBase, byteOff).get(mTap).op(OP.f32_add), byteOff);
    f.storeF32(offGridVx, yzBase, () => f.loadF32(offGridVx, yzBase, byteOff).get(mTap).get(v0x).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVy, yzBase, () => f.loadF32(offGridVy, yzBase, byteOff).get(mTap).get(v0y).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVz, yzBase, () => f.loadF32(offGridVz, yzBase, byteOff).get(mTap).get(v0z).op(OP.f32_mul).op(OP.f32_add), byteOff);
  };

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      emitBSplineCoord();
      f.loadF32(offVel, i3, 0).set(v0x);
      f.loadF32(offVel, i3, 4).set(v0y);
      f.loadF32(offVel, i3, 8).set(v0z);

      f.get(isApic).if_(
        () => {
          f.get(i).i32(9).op(OP.i32_mul).set(i9);
          f.loadF32(offAffineC, i9, 0).set(c00); f.loadF32(offAffineC, i9, 4).set(c01); f.loadF32(offAffineC, i9, 8).set(c02);
          f.loadF32(offAffineC, i9, 12).set(c10); f.loadF32(offAffineC, i9, 16).set(c11); f.loadF32(offAffineC, i9, 20).set(c12);
          f.loadF32(offAffineC, i9, 24).set(c20); f.loadF32(offAffineC, i9, 28).set(c21); f.loadF32(offAffineC, i9, 32).set(c22);
          f.get(bx).op(OP.f32_convert_i32_s).get(gxF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpx0);
          f.get(dpx0).f32(0.5).op(OP.f32_add).set(dpx1);
          f.get(dpx1).f32(0.5).op(OP.f32_add).set(dpx2);

          f.i32(0).set(dy);
          f.block(() => {
            f.loop(() => {
              f.get(dy).i32(3).op(OP.i32_ge_s).brIf(1);
              f.get(dy).op(OP.i32_eqz).if_(
                () => f.get(wy0).set(wy),
                () => f.get(dy).i32(1).op(OP.i32_eq).if_(() => f.get(wy1).set(wy), () => f.get(wy2).set(wy)),
              );
              f.get(by).get(dy).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gyF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpy);
              f.get(by).get(dy).op(OP.i32_add).i32(SLICE).op(OP.i32_mul).set(yBase);
              f.get(v0x).get(c01).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(vyBaseX);
              f.get(v0y).get(c11).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(vyBaseY);
              f.get(v0z).get(c21).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(vyBaseZ);

              f.i32(0).set(dz);
              f.block(() => {
                f.loop(() => {
                  f.get(dz).i32(3).op(OP.i32_ge_s).brIf(1);
                  f.get(dz).op(OP.i32_eqz).if_(
                    () => f.get(wy).get(wz0).op(OP.f32_mul).set(wyz),
                    () => f.get(dz).i32(1).op(OP.i32_eq).if_(
                      () => f.get(wy).get(wz1).op(OP.f32_mul).set(wyz),
                      () => f.get(wy).get(wz2).op(OP.f32_mul).set(wyz),
                    ),
                  );
                  f.get(bz).get(dz).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gzF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpz);
                  f.get(yBase).get(bz).get(dz).op(OP.i32_add).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).get(bx).op(OP.i32_add).set(yzBase);
                  f.get(vyBaseX).get(c02).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(vyzX);
                  f.get(vyBaseY).get(c12).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(vyzY);
                  f.get(vyBaseZ).get(c22).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(vyzZ);

                  emitP2gApicTap(wx0, dpx0, 0);
                  emitP2gApicTap(wx1, dpx1, 4);
                  emitP2gApicTap(wx2, dpx2, 8);

                  f.get(dz).i32(1).op(OP.i32_add).set(dz);
                  f.br(0);
                });
              });

              f.get(dy).i32(1).op(OP.i32_add).set(dy);
              f.br(0);
            });
          });
        },
        () => {
          f.i32(0).set(dy);
          f.block(() => {
            f.loop(() => {
              f.get(dy).i32(3).op(OP.i32_ge_s).brIf(1);
              f.get(dy).op(OP.i32_eqz).if_(
                () => f.get(wy0).set(wy),
                () => f.get(dy).i32(1).op(OP.i32_eq).if_(() => f.get(wy1).set(wy), () => f.get(wy2).set(wy)),
              );
              f.get(by).get(dy).op(OP.i32_add).i32(SLICE).op(OP.i32_mul).set(yBase);

              f.i32(0).set(dz);
              f.block(() => {
                f.loop(() => {
                  f.get(dz).i32(3).op(OP.i32_ge_s).brIf(1);
                  f.get(dz).op(OP.i32_eqz).if_(
                    () => f.get(wy).get(wz0).op(OP.f32_mul).set(wyz),
                    () => f.get(dz).i32(1).op(OP.i32_eq).if_(
                      () => f.get(wy).get(wz1).op(OP.f32_mul).set(wyz),
                      () => f.get(wy).get(wz2).op(OP.f32_mul).set(wyz),
                    ),
                  );
                  f.get(yBase).get(bz).get(dz).op(OP.i32_add).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).get(bx).op(OP.i32_add).set(yzBase);

                  emitP2gFlipTap(wx0, 0);
                  emitP2gFlipTap(wx1, 4);
                  emitP2gFlipTap(wx2, 8);

                  f.get(dz).i32(1).op(OP.i32_add).set(dz);
                  f.br(0);
                });
              });

              f.get(dy).i32(1).op(OP.i32_add).set(dy);
              f.br(0);
            });
          });
        },
      );

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  // 2. Normalize + external forces + free-slip wall BC + compact activeNodes
  f.i32(0).set(activeCount);
  f.i32(0).set(y);
  f.block(() => {
    f.loop(() => {
      f.get(y).i32(GRID_Y).op(OP.i32_ge_s).brIf(1);
      f.get(y).i32(SLICE).op(OP.i32_mul).set(yOff);
      f.get(y).i32(yLo).op(OP.i32_ge_s).get(y).i32(yHi).op(OP.i32_le_s).op(OP.i32_and).set(yInt);

      f.i32(0).set(z);
      f.block(() => {
        f.loop(() => {
          f.get(z).i32(GRID_Z).op(OP.i32_ge_s).brIf(1);
          f.get(yOff).get(z).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).set(yzOff);
          f.get(yInt).get(z).i32(zLo).op(OP.i32_ge_s).op(OP.i32_and).get(z).i32(zHi).op(OP.i32_le_s).op(OP.i32_and).set(yzInt);

          f.i32(0).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).i32(GRID_X).op(OP.i32_ge_s).brIf(1);
              f.get(yzOff).get(x).op(OP.i32_add).set(gi);
              f.loadF32(offGridMass, gi).set(mVal);
              f.loadU8(offGridSolid, gi).get(mVal).f32(1e-6).op(OP.f32_le).op(OP.i32_or).if_(
                () => {
                  f.storeF32(offGridVx, gi, () => f.f32(0));
                  f.storeF32(offGridVy, gi, () => f.f32(0));
                  f.storeF32(offGridVz, gi, () => f.f32(0));
                },
                () => {
                  f.f32(1.0).get(mVal).op(OP.f32_div).set(invM);
                  f.loadF32(offGridVx, gi).get(invM).op(OP.f32_mul).set(vx);
                  f.loadF32(offGridVy, gi).get(invM).op(OP.f32_mul).set(vy);
                  f.loadF32(offGridVz, gi).get(invM).op(OP.f32_mul).set(vz);
                  f.storeF32(offGridOldVx, gi, () => f.get(vx));
                  f.storeF32(offGridOldVy, gi, () => f.get(vy));
                  f.storeF32(offGridOldVz, gi, () => f.get(vz));

                  f.get(vx).get(windDx).op(OP.f32_add).set(vx);
                  f.get(vy).get(gravDy).op(OP.f32_add).set(vy);
                  f.get(vz).get(windDz).op(OP.f32_add).set(vz);

                  f.get(x).i32(xLo).op(OP.i32_le_s).get(vx).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
                    () => f.f32(0).set(vx),
                    () => f.get(x).i32(xHi).op(OP.i32_ge_s).get(vx).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vx)),
                  );
                  f.get(z).i32(zLo).op(OP.i32_le_s).get(vz).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
                    () => f.f32(0).set(vz),
                    () => f.get(z).i32(zHi).op(OP.i32_ge_s).get(vz).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vz)),
                  );
                  f.get(y).i32(yLo).op(OP.i32_le_s).get(vy).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
                    () => f.f32(0).set(vy),
                    () => f.get(y).i32(yHi).op(OP.i32_ge_s).get(vy).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vy)),
                  );

                  f.storeF32(offGridVx, gi, () => f.get(vx));
                  f.storeF32(offGridVy, gi, () => f.get(vy));
                  f.storeF32(offGridVz, gi, () => f.get(vz));

                  f.get(yzInt).get(x).i32(xLo).op(OP.i32_ge_s).op(OP.i32_and).get(x).i32(xHi).op(OP.i32_le_s).op(OP.i32_and).if_(() => {
                    storeI32Idx(f, offActiveNodes, activeCount, () => f.get(gi));
                    f.get(activeCount).i32(1).op(OP.i32_add).set(activeCount);
                  });
                },
              );

              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });

          f.get(z).i32(1).op(OP.i32_add).set(z);
          f.br(0);
        });
      });

      f.get(y).i32(1).op(OP.i32_add).set(y);
      f.br(0);
    });
  });

  // 3A. Divergence + RHS + InvDiag over activeNodes
  f.get(waterDensity).f32(0.25).op(OP.f32_mul).get(dt).f32(1e-4).op(OP.f32_max).op(OP.f32_div).set(scaleP);
  f.f32(0).set(divBeforeSq);

  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(activeCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offActiveNodes, k);
      f.set(gi);

      f.get(gi).i32(1).op(OP.i32_add).set(nb); f.loadU8(offGridSolid, nb).set(sR);
      f.get(sR).if_(() => f.f32(0).set(vR), () => f.loadF32(offGridVx, nb).set(vR));

      f.get(gi).i32(1).op(OP.i32_sub).set(nb); f.loadU8(offGridSolid, nb).set(sL);
      f.get(sL).if_(() => f.f32(0).set(vL), () => f.loadF32(offGridVx, nb).set(vL));

      f.get(gi).i32(SLICE).op(OP.i32_add).set(nb); f.loadU8(offGridSolid, nb).set(sU);
      f.get(sU).if_(() => f.f32(0).set(vU), () => f.loadF32(offGridVy, nb).set(vU));

      f.get(gi).i32(SLICE).op(OP.i32_sub).set(nb); f.loadU8(offGridSolid, nb).set(sD);
      f.get(sD).if_(() => f.f32(0).set(vD), () => f.loadF32(offGridVy, nb).set(vD));

      f.get(gi).i32(GRID_X).op(OP.i32_add).set(nb); f.loadU8(offGridSolid, nb).set(sF);
      f.get(sF).if_(() => f.f32(0).set(vF), () => f.loadF32(offGridVz, nb).set(vF));

      f.get(gi).i32(GRID_X).op(OP.i32_sub).set(nb); f.loadU8(offGridSolid, nb).set(sB);
      f.get(sB).if_(() => f.f32(0).set(vB), () => f.loadF32(offGridVz, nb).set(vB));

      // invTwoCell = 0.5 / 0.5 = 1.0
      f.get(vR).get(vL).op(OP.f32_sub)
        .get(vU).get(vD).op(OP.f32_sub).op(OP.f32_add)
        .get(vF).get(vB).op(OP.f32_sub).op(OP.f32_add).set(div);
      f.storeF32(offGridDiv, gi, () => f.get(div));
      f.storeF32(offActiveRhs, k, () => f.get(div).get(scaleP).op(OP.f32_mul));

      f.i32(6)
        .get(sR).op(OP.i32_sub)
        .get(sL).op(OP.i32_sub)
        .get(sU).op(OP.i32_sub)
        .get(sD).op(OP.i32_sub)
        .get(sF).op(OP.i32_sub)
        .get(sB).op(OP.i32_sub).set(diag);
      f.get(diag).i32(0).op(OP.i32_gt_s).if_(
        () => f.storeF32(offActiveInvDiag, k, () => f.f32(1.0).get(diag).op(OP.f32_convert_i32_s).op(OP.f32_div)),
        () => f.storeF32(offActiveInvDiag, k, () => f.f32(0)),
      );

      f.get(divBeforeSq).get(div).get(div).op(OP.f32_mul).op(OP.f32_add).set(divBeforeSq);
      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  // 3B. 10-iteration SOR (omega = 1.35) over compacted activeNodes
  f.i32(0).set(iter);
  f.block(() => {
    f.loop(() => {
      f.get(iter).i32(10).op(OP.i32_ge_s).brIf(1);
      f.i32(0).set(k);
      f.block(() => {
        f.loop(() => {
          f.get(k).get(activeCount).op(OP.i32_ge_s).brIf(1);
          f.loadF32(offActiveInvDiag, k).set(invDiag);
          f.get(invDiag).f32(0).op(OP.f32_gt).if_(() => {
            loadI32Idx(f, offActiveNodes, k);
            f.set(gi);
            f.f32(0).set(sumP);

            f.get(gi).i32(1).op(OP.i32_add).set(nb);
            f.loadU8(offGridSolid, nb).op(OP.i32_eqz).if_(() => f.get(sumP).loadF32(offGridP, nb).op(OP.f32_add).set(sumP));
            f.get(gi).i32(1).op(OP.i32_sub).set(nb);
            f.loadU8(offGridSolid, nb).op(OP.i32_eqz).if_(() => f.get(sumP).loadF32(offGridP, nb).op(OP.f32_add).set(sumP));
            f.get(gi).i32(SLICE).op(OP.i32_add).set(nb);
            f.loadU8(offGridSolid, nb).op(OP.i32_eqz).if_(() => f.get(sumP).loadF32(offGridP, nb).op(OP.f32_add).set(sumP));
            f.get(gi).i32(SLICE).op(OP.i32_sub).set(nb);
            f.loadU8(offGridSolid, nb).op(OP.i32_eqz).if_(() => f.get(sumP).loadF32(offGridP, nb).op(OP.f32_add).set(sumP));
            f.get(gi).i32(GRID_X).op(OP.i32_add).set(nb);
            f.loadU8(offGridSolid, nb).op(OP.i32_eqz).if_(() => f.get(sumP).loadF32(offGridP, nb).op(OP.f32_add).set(sumP));
            f.get(gi).i32(GRID_X).op(OP.i32_sub).set(nb);
            f.loadU8(offGridSolid, nb).op(OP.i32_eqz).if_(() => f.get(sumP).loadF32(offGridP, nb).op(OP.f32_add).set(sumP));

            f.loadF32(offGridP, gi).set(pOld);
            f.storeF32(offGridP, gi, () =>
              f.get(pOld)
                .f32(1.35)
                .get(sumP).loadF32(offActiveRhs, k).op(OP.f32_sub).get(invDiag).op(OP.f32_mul).get(pOld).op(OP.f32_sub)
                .op(OP.f32_mul).op(OP.f32_add),
            );
          });
          f.get(k).i32(1).op(OP.i32_add).set(k);
          f.br(0);
        });
      });
      f.get(iter).i32(1).op(OP.i32_add).set(iter);
      f.br(0);
    });
  });

  // 3C. Pressure gradient subtraction + free-slip wall BC
  // gradCoeff = dt / (2 * CELL_SIZE * waterDensity) = dt / waterDensity
  f.get(dt).get(waterDensity).op(OP.f32_div).set(gradCoeff);
  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(activeCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offActiveNodes, k);
      f.set(gi);
      f.loadF32(offGridP, gi).set(pC);

      f.get(gi).i32(1).op(OP.i32_add).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.get(pC).set(pR), () => f.loadF32(offGridP, nb).set(pR));
      f.get(gi).i32(1).op(OP.i32_sub).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.get(pC).set(pL), () => f.loadF32(offGridP, nb).set(pL));
      f.get(gi).i32(SLICE).op(OP.i32_add).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.get(pC).set(pU), () => f.loadF32(offGridP, nb).set(pU));
      f.get(gi).i32(SLICE).op(OP.i32_sub).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.get(pC).set(pD), () => f.loadF32(offGridP, nb).set(pD));
      f.get(gi).i32(GRID_X).op(OP.i32_add).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.get(pC).set(pF), () => f.loadF32(offGridP, nb).set(pF));
      f.get(gi).i32(GRID_X).op(OP.i32_sub).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.get(pC).set(pB), () => f.loadF32(offGridP, nb).set(pB));

      f.loadF32(offGridVx, gi).get(gradCoeff).get(pR).get(pL).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_sub).set(vx);
      f.loadF32(offGridVy, gi).get(gradCoeff).get(pU).get(pD).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_sub).set(vy);
      f.loadF32(offGridVz, gi).get(gradCoeff).get(pF).get(pB).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_sub).set(vz);

      f.get(gi).i32(SLICE).op(OP_I32_DIV_S).set(y);
      f.get(gi).get(y).i32(SLICE).op(OP.i32_mul).op(OP.i32_sub).set(rem);
      f.get(rem).i32(GRID_X).op(OP_I32_DIV_S).set(z);
      f.get(rem).get(z).i32(GRID_X).op(OP.i32_mul).op(OP.i32_sub).set(x);

      f.get(x).i32(xLo).op(OP.i32_le_s).get(vx).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
        () => f.f32(0).set(vx),
        () => f.get(x).i32(xHi).op(OP.i32_ge_s).get(vx).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vx)),
      );
      f.get(z).i32(zLo).op(OP.i32_le_s).get(vz).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
        () => f.f32(0).set(vz),
        () => f.get(z).i32(zHi).op(OP.i32_ge_s).get(vz).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vz)),
      );
      f.get(y).i32(yLo).op(OP.i32_le_s).get(vy).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
        () => f.f32(0).set(vy),
        () => f.get(y).i32(yHi).op(OP.i32_ge_s).get(vy).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vy)),
      );

      f.storeF32(offGridVx, gi, () => f.get(vx));
      f.storeF32(offGridVy, gi, () => f.get(vy));
      f.storeF32(offGridVz, gi, () => f.get(vz));
      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  // 3D. Post-projection divergence L2 residual
  f.f32(0).set(divAfterSq);
  f.i32(0).set(k);
  f.block(() => {
    f.loop(() => {
      f.get(k).get(activeCount).op(OP.i32_ge_s).brIf(1);
      loadI32Idx(f, offActiveNodes, k);
      f.set(gi);

      f.get(gi).i32(1).op(OP.i32_add).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.f32(0).set(vR), () => f.loadF32(offGridVx, nb).set(vR));
      f.get(gi).i32(1).op(OP.i32_sub).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.f32(0).set(vL), () => f.loadF32(offGridVx, nb).set(vL));
      f.get(gi).i32(SLICE).op(OP.i32_add).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.f32(0).set(vU), () => f.loadF32(offGridVy, nb).set(vU));
      f.get(gi).i32(SLICE).op(OP.i32_sub).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.f32(0).set(vD), () => f.loadF32(offGridVy, nb).set(vD));
      f.get(gi).i32(GRID_X).op(OP.i32_add).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.f32(0).set(vF), () => f.loadF32(offGridVz, nb).set(vF));
      f.get(gi).i32(GRID_X).op(OP.i32_sub).set(nb);
      f.loadU8(offGridSolid, nb).if_(() => f.f32(0).set(vB), () => f.loadF32(offGridVz, nb).set(vB));

      f.get(vR).get(vL).op(OP.f32_sub)
        .get(vU).get(vD).op(OP.f32_sub).op(OP.f32_add)
        .get(vF).get(vB).op(OP.f32_sub).op(OP.f32_add).set(div);
      f.get(divAfterSq).get(div).get(div).op(OP.f32_mul).op(OP.f32_add).set(divAfterSq);
      f.get(k).i32(1).op(OP.i32_add).set(k);
      f.br(0);
    });
  });

  storeOutF32(f, 0, () => f.get(divBeforeSq));
  storeOutF32(f, 1, () => f.get(divAfterSq));
  storeOutI32(f, 3, () => f.get(activeCount));

  // 4. G2P + advection (invD = 4 / 0.25 = 16.0)
  const emitG2pApicTap = (wxL: number, dpxL: number, byteOff: number) => {
    f.get(wxL).get(wyz).op(OP.f32_mul).set(wTap);
    f.loadF32(offGridVx, yzBase, byteOff).set(gvx);
    f.loadF32(offGridVy, yzBase, byteOff).set(gvy);
    f.loadF32(offGridVz, yzBase, byteOff).set(gvz);
    f.get(picX).get(wTap).get(gvx).op(OP.f32_mul).op(OP.f32_add).set(picX);
    f.get(picY).get(wTap).get(gvy).op(OP.f32_mul).op(OP.f32_add).set(picY);
    f.get(picZ).get(wTap).get(gvz).op(OP.f32_mul).op(OP.f32_add).set(picZ);
    f.get(pSample).get(wTap).loadF32(offGridP, yzBase, byteOff).op(OP.f32_abs).op(OP.f32_mul).op(OP.f32_add).set(pSample);
    f.get(wTap).f32(16.0).op(OP.f32_mul).set(wi);
    f.get(wi).get(gvx).op(OP.f32_mul).set(wix);
    f.get(wi).get(gvy).op(OP.f32_mul).set(wiy);
    f.get(wi).get(gvz).op(OP.f32_mul).set(wiz);
    f.get(c00).get(wix).get(dpxL).op(OP.f32_mul).op(OP.f32_add).set(c00);
    f.get(c01).get(wix).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(c01);
    f.get(c02).get(wix).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(c02);
    f.get(c10).get(wiy).get(dpxL).op(OP.f32_mul).op(OP.f32_add).set(c10);
    f.get(c11).get(wiy).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(c11);
    f.get(c12).get(wiy).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(c12);
    f.get(c20).get(wiz).get(dpxL).op(OP.f32_mul).op(OP.f32_add).set(c20);
    f.get(c21).get(wiz).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(c21);
    f.get(c22).get(wiz).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(c22);
  };

  const emitG2pFlipTap = (wxL: number, byteOff: number) => {
    f.get(wxL).get(wyz).op(OP.f32_mul).set(wTap);
    f.loadF32(offGridVx, yzBase, byteOff).set(gvx);
    f.loadF32(offGridVy, yzBase, byteOff).set(gvy);
    f.loadF32(offGridVz, yzBase, byteOff).set(gvz);
    f.get(picX).get(wTap).get(gvx).op(OP.f32_mul).op(OP.f32_add).set(picX);
    f.get(picY).get(wTap).get(gvy).op(OP.f32_mul).op(OP.f32_add).set(picY);
    f.get(picZ).get(wTap).get(gvz).op(OP.f32_mul).op(OP.f32_add).set(picZ);
    f.get(dVx).get(wTap).get(gvx).loadF32(offGridOldVx, yzBase, byteOff).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add).set(dVx);
    f.get(dVy).get(wTap).get(gvy).loadF32(offGridOldVy, yzBase, byteOff).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add).set(dVy);
    f.get(dVz).get(wTap).get(gvz).loadF32(offGridOldVz, yzBase, byteOff).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add).set(dVz);
    f.get(pSample).get(wTap).loadF32(offGridP, yzBase, byteOff).op(OP.f32_abs).op(OP.f32_mul).op(OP.f32_add).set(pSample);
  };

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      emitBSplineCoord();

      f.f32(0).set(picX); f.f32(0).set(picY); f.f32(0).set(picZ);
      f.f32(0).set(pSample);

      f.get(isApic).if_(
        () => {
          f.f32(0).set(c00); f.f32(0).set(c01); f.f32(0).set(c02);
          f.f32(0).set(c10); f.f32(0).set(c11); f.f32(0).set(c12);
          f.f32(0).set(c20); f.f32(0).set(c21); f.f32(0).set(c22);
          f.get(bx).op(OP.f32_convert_i32_s).get(gxF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpx0);
          f.get(dpx0).f32(0.5).op(OP.f32_add).set(dpx1);
          f.get(dpx1).f32(0.5).op(OP.f32_add).set(dpx2);

          f.i32(0).set(dy);
          f.block(() => {
            f.loop(() => {
              f.get(dy).i32(3).op(OP.i32_ge_s).brIf(1);
              f.get(dy).op(OP.i32_eqz).if_(
                () => f.get(wy0).set(wy),
                () => f.get(dy).i32(1).op(OP.i32_eq).if_(() => f.get(wy1).set(wy), () => f.get(wy2).set(wy)),
              );
              f.get(by).get(dy).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gyF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpy);
              f.get(by).get(dy).op(OP.i32_add).i32(SLICE).op(OP.i32_mul).set(yBase);

              f.i32(0).set(dz);
              f.block(() => {
                f.loop(() => {
                  f.get(dz).i32(3).op(OP.i32_ge_s).brIf(1);
                  f.get(dz).op(OP.i32_eqz).if_(
                    () => f.get(wy).get(wz0).op(OP.f32_mul).set(wyz),
                    () => f.get(dz).i32(1).op(OP.i32_eq).if_(
                      () => f.get(wy).get(wz1).op(OP.f32_mul).set(wyz),
                      () => f.get(wy).get(wz2).op(OP.f32_mul).set(wyz),
                    ),
                  );
                  f.get(bz).get(dz).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gzF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpz);
                  f.get(yBase).get(bz).get(dz).op(OP.i32_add).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).get(bx).op(OP.i32_add).set(yzBase);

                  emitG2pApicTap(wx0, dpx0, 0);
                  emitG2pApicTap(wx1, dpx1, 4);
                  emitG2pApicTap(wx2, dpx2, 8);

                  f.get(dz).i32(1).op(OP.i32_add).set(dz);
                  f.br(0);
                });
              });

              f.get(dy).i32(1).op(OP.i32_add).set(dy);
              f.br(0);
            });
          });

          f.get(i).i32(9).op(OP.i32_mul).set(i9);
          f.storeF32(offAffineC, i9, () => f.get(c00), 0); f.storeF32(offAffineC, i9, () => f.get(c01), 4); f.storeF32(offAffineC, i9, () => f.get(c02), 8);
          f.storeF32(offAffineC, i9, () => f.get(c10), 12); f.storeF32(offAffineC, i9, () => f.get(c11), 16); f.storeF32(offAffineC, i9, () => f.get(c12), 20);
          f.storeF32(offAffineC, i9, () => f.get(c20), 24); f.storeF32(offAffineC, i9, () => f.get(c21), 28); f.storeF32(offAffineC, i9, () => f.get(c22), 32);

          f.get(picX).get(damp).op(OP.f32_mul).set(vx);
          f.get(picY).get(damp).op(OP.f32_mul).set(vy);
          f.get(picZ).get(damp).op(OP.f32_mul).set(vz);
        },
        () => {
          f.f32(0).set(dVx); f.f32(0).set(dVy); f.f32(0).set(dVz);
          f.i32(0).set(dy);
          f.block(() => {
            f.loop(() => {
              f.get(dy).i32(3).op(OP.i32_ge_s).brIf(1);
              f.get(dy).op(OP.i32_eqz).if_(
                () => f.get(wy0).set(wy),
                () => f.get(dy).i32(1).op(OP.i32_eq).if_(() => f.get(wy1).set(wy), () => f.get(wy2).set(wy)),
              );
              f.get(by).get(dy).op(OP.i32_add).i32(SLICE).op(OP.i32_mul).set(yBase);

              f.i32(0).set(dz);
              f.block(() => {
                f.loop(() => {
                  f.get(dz).i32(3).op(OP.i32_ge_s).brIf(1);
                  f.get(dz).op(OP.i32_eqz).if_(
                    () => f.get(wy).get(wz0).op(OP.f32_mul).set(wyz),
                    () => f.get(dz).i32(1).op(OP.i32_eq).if_(
                      () => f.get(wy).get(wz1).op(OP.f32_mul).set(wyz),
                      () => f.get(wy).get(wz2).op(OP.f32_mul).set(wyz),
                    ),
                  );
                  f.get(yBase).get(bz).get(dz).op(OP.i32_add).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).get(bx).op(OP.i32_add).set(yzBase);

                  emitG2pFlipTap(wx0, 0);
                  emitG2pFlipTap(wx1, 4);
                  emitG2pFlipTap(wx2, 8);

                  f.get(dz).i32(1).op(OP.i32_add).set(dz);
                  f.br(0);
                });
              });

              f.get(dy).i32(1).op(OP.i32_add).set(dy);
              f.br(0);
            });
          });

          f.f32(0.05).get(picX).op(OP.f32_mul).f32(0.95).loadF32(offVel, i3, 0).get(dVx).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add).get(damp).op(OP.f32_mul).set(vx);
          f.f32(0.05).get(picY).op(OP.f32_mul).f32(0.95).loadF32(offVel, i3, 4).get(dVy).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add).get(damp).op(OP.f32_mul).set(vy);
          f.f32(0.05).get(picZ).op(OP.f32_mul).f32(0.95).loadF32(offVel, i3, 8).get(dVz).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add).get(damp).op(OP.f32_mul).set(vz);
        },
      );

      f.storeF32(offVel, i3, () => f.get(vx), 0);
      f.storeF32(offVel, i3, () => f.get(vy), 4);
      f.storeF32(offVel, i3, () => f.get(vz), 8);
      f.storeF32(offPressure, i, () => f.get(pSample));
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 0).get(vx).get(dt).op(OP.f32_mul).op(OP.f32_add), 0);
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 4).get(vy).get(dt).op(OP.f32_mul).op(OP.f32_add), 4);
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 8).get(vz).get(dt).op(OP.f32_mul).op(OP.f32_add), 8);

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 10: stepMpm (Compiled Native WASM MLS-MPM Liquid & Frozen Neo-Hookean)
// Writes outF32[2] = totalElasticEnergy
// ---------------------------------------------------------------------------
function buildStepMpmWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const isFrozen = f.param(I32);
  const dt = f.param(F32);
  const pMass = f.param(F32);
  const pVol = f.param(F32);
  const bulkK = f.param(F32);
  const muIce = f.param(F32);
  const lambdaIce = f.param(F32);
  const muViscLiquid = f.param(F32);
  const gravDy = f.param(F32);
  const damp = f.param(F32);
  const offPos = f.param(I32);
  const offVel = f.param(I32);
  const offAffineC = f.param(I32);
  const offVolRatioJ = f.param(I32);
  const offDeformF = f.param(I32);
  const offPressure = f.param(I32);
  const offGridMass = f.param(I32);
  const offGridVx = f.param(I32);
  const offGridVy = f.param(I32);
  const offGridVz = f.param(I32);
  const offGridSolid = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);
  const i9 = f.local(I32);
  const gi = f.local(I32);
  const bx = f.local(I32);
  const by = f.local(I32);
  const bz = f.local(I32);
  const dy = f.local(I32);
  const dz = f.local(I32);
  const yBase = f.local(I32);
  const yzBase = f.local(I32);
  const y = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const yOff = f.local(I32);
  const yzOff = f.local(I32);

  const stressScale = f.local(F32);
  const totalElasticEnergy = f.local(F32);
  const gxF = f.local(F32); const gyF = f.local(F32); const gzF = f.local(F32);
  const fx = f.local(F32); const fy = f.local(F32); const fz = f.local(F32);
  const tmp = f.local(F32);
  const wx0 = f.local(F32); const wx1 = f.local(F32); const wx2 = f.local(F32);
  const wy0 = f.local(F32); const wy1 = f.local(F32); const wy2 = f.local(F32);
  const wz0 = f.local(F32); const wz1 = f.local(F32); const wz2 = f.local(F32);
  const wy = f.local(F32); const wyz = f.local(F32);
  const dpx0 = f.local(F32); const dpx1 = f.local(F32); const dpx2 = f.local(F32);
  const dpy = f.local(F32); const dpz = f.local(F32);

  const c00 = f.local(F32); const c01 = f.local(F32); const c02 = f.local(F32);
  const c10 = f.local(F32); const c11 = f.local(F32); const c12 = f.local(F32);
  const c20 = f.local(F32); const c21 = f.local(F32); const c22 = f.local(F32);

  const f00 = f.local(F32); const f01 = f.local(F32); const f02 = f.local(F32);
  const f10 = f.local(F32); const f11 = f.local(F32); const f12 = f.local(F32);
  const f20 = f.local(F32); const f21 = f.local(F32); const f22 = f.local(F32);

  const s00 = f.local(F32); const s11 = f.local(F32); const s22 = f.local(F32);
  const s01 = f.local(F32); const s02 = f.local(F32); const s12 = f.local(F32);

  const m00 = f.local(F32); const m01 = f.local(F32); const m02 = f.local(F32);
  const m10 = f.local(F32); const m11 = f.local(F32); const m12 = f.local(F32);
  const m20 = f.local(F32); const m21 = f.local(F32); const m22 = f.local(F32);

  const mvx = f.local(F32); const mvy = f.local(F32); const mvz = f.local(F32);
  const byX = f.local(F32); const byY = f.local(F32); const byZ = f.local(F32);
  const byzX = f.local(F32); const byzY = f.local(F32); const byzZ = f.local(F32);

  const detF = f.local(F32);
  const jClamped = f.local(F32);
  const uLog = f.local(F32);
  const u2 = f.local(F32);
  const lnJ = f.local(F32);
  const b00 = f.local(F32); const b11 = f.local(F32); const b22 = f.local(F32);
  const b01 = f.local(F32); const b02 = f.local(F32); const b12 = f.local(F32);
  const iso = f.local(F32);
  const psi = f.local(F32);
  const pVal = f.local(F32);
  const tr3 = f.local(F32);
  const twoMu = f.local(F32);

  const mVal = f.local(F32);
  const invM = f.local(F32);
  const vx = f.local(F32); const vy = f.local(F32); const vz = f.local(F32);
  const nvx = f.local(F32); const nvy = f.local(F32); const nvz = f.local(F32);
  const wTap = f.local(F32);
  const gvx = f.local(F32); const gvy = f.local(F32); const gvz = f.local(F32);
  const wi = f.local(F32);
  const wix = f.local(F32); const wiy = f.local(F32); const wiz = f.local(F32);

  const a00 = f.local(F32); const a01 = f.local(F32); const a02 = f.local(F32);
  const a10 = f.local(F32); const a11 = f.local(F32); const a12 = f.local(F32);
  const a20 = f.local(F32); const a21 = f.local(F32); const a22 = f.local(F32);
  const n00 = f.local(F32); const n01 = f.local(F32); const n02 = f.local(F32);
  const n10 = f.local(F32); const n11 = f.local(F32); const n12 = f.local(F32);
  const n20 = f.local(F32); const n21 = f.local(F32); const n22 = f.local(F32);
  const d00 = f.local(F32); const d11 = f.local(F32); const d22 = f.local(F32);
  const frob = f.local(F32);
  const yScale = f.local(F32);

  const GRID_PAD = PARTICLE_GRID_PAD;
  const GRID_X = PARTICLE_GRID_X;
  const GRID_Y = PARTICLE_GRID_Y;
  const GRID_Z = PARTICLE_GRID_Z;
  const SLICE = PARTICLE_GRID_SLICE;
  const GRID_CELLS = PARTICLE_GRID_CELLS;
  const xLo = GRID_PAD;
  const xHi = GRID_X - 1 - GRID_PAD;
  const zLo = GRID_PAD;
  const zHi = GRID_Z - 1 - GRID_PAD;
  const yLo = GRID_PAD;
  const yHi = GRID_Y - 1 - GRID_PAD;
  const xMaxG = GRID_X - 2.5;
  const yMaxG = GRID_Y - 2.5;
  const zMaxG = GRID_Z - 2.5;

  const emitBSplineCoord = () => {
    f.loadF32(offPos, i3, 0).f32(5.0).op(OP.f32_add).f32(2.0).op(OP.f32_mul).f32(2.0).op(OP.f32_add)
      .f32(1.5).op(OP.f32_max).f32(xMaxG).op(OP.f32_min).set(gxF);
    f.loadF32(offPos, i3, 4).f32(2.0).op(OP.f32_mul).f32(2.0).op(OP.f32_add)
      .f32(1.5).op(OP.f32_max).f32(yMaxG).op(OP.f32_min).set(gyF);
    f.loadF32(offPos, i3, 8).f32(5.0).op(OP.f32_add).f32(2.0).op(OP.f32_mul).f32(2.0).op(OP.f32_add)
      .f32(1.5).op(OP.f32_max).f32(zMaxG).op(OP.f32_min).set(gzF);

    f.get(gxF).f32(0.5).op(OP.f32_sub).op(OP.i32_trunc_f32_s).set(bx);
    f.get(gyF).f32(0.5).op(OP.f32_sub).op(OP.i32_trunc_f32_s).set(by);
    f.get(gzF).f32(0.5).op(OP.f32_sub).op(OP.i32_trunc_f32_s).set(bz);

    f.get(gxF).get(bx).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fx);
    f.get(gyF).get(by).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fy);
    f.get(gzF).get(bz).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fz);

    f.f32(1.5).get(fx).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wx0);
    f.get(fx).f32(1.0).op(OP.f32_sub).set(tmp); f.f32(0.75).get(tmp).get(tmp).op(OP.f32_mul).op(OP.f32_sub).set(wx1);
    f.get(fx).f32(0.5).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wx2);

    f.f32(1.5).get(fy).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wy0);
    f.get(fy).f32(1.0).op(OP.f32_sub).set(tmp); f.f32(0.75).get(tmp).get(tmp).op(OP.f32_mul).op(OP.f32_sub).set(wy1);
    f.get(fy).f32(0.5).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wy2);

    f.f32(1.5).get(fz).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wz0);
    f.get(fz).f32(1.0).op(OP.f32_sub).set(tmp); f.f32(0.75).get(tmp).get(tmp).op(OP.f32_mul).op(OP.f32_sub).set(wz1);
    f.get(fz).f32(0.5).op(OP.f32_sub).set(tmp); f.f32(0.5).get(tmp).op(OP.f32_mul).get(tmp).op(OP.f32_mul).set(wz2);
  };

  // 0. Clear gridMass, gridVx, gridVy, gridVz
  f.i32(0).set(gi);
  f.block(() => {
    f.loop(() => {
      f.get(gi).i32(GRID_CELLS).op(OP.i32_ge_s).brIf(1);
      f.storeF32(offGridMass, gi, () => f.f32(0));
      f.storeF32(offGridVx, gi, () => f.f32(0));
      f.storeF32(offGridVy, gi, () => f.f32(0));
      f.storeF32(offGridVz, gi, () => f.f32(0));
      f.get(gi).i32(1).op(OP.i32_add).set(gi);
      f.br(0);
    });
  });

  // stressScale = -dt * pVol * invD (invD = 16.0)
  f.get(dt).op(OP.f32_neg).get(pVol).op(OP.f32_mul).f32(16.0).op(OP.f32_mul).set(stressScale);
  f.f32(2.0).get(muViscLiquid).op(OP.f32_mul).set(twoMu);
  f.f32(0).set(totalElasticEnergy);

  const emitMpmP2gTap = (wxL: number, dpxL: number, byteOff: number) => {
    f.get(wxL).get(wyz).op(OP.f32_mul).set(wTap);
    f.storeF32(offGridMass, yzBase, () => f.loadF32(offGridMass, yzBase, byteOff).get(pMass).get(wTap).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVx, yzBase, () => f.loadF32(offGridVx, yzBase, byteOff).get(wTap).get(byzX).get(m00).get(dpxL).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVy, yzBase, () => f.loadF32(offGridVy, yzBase, byteOff).get(wTap).get(byzY).get(m10).get(dpxL).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add), byteOff);
    f.storeF32(offGridVz, yzBase, () => f.loadF32(offGridVz, yzBase, byteOff).get(wTap).get(byzZ).get(m20).get(dpxL).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add), byteOff);
  };

  // 1. MLS-MPM P2G
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(i).i32(9).op(OP.i32_mul).set(i9);
      emitBSplineCoord();

      f.loadF32(offAffineC, i9, 0).set(c00); f.loadF32(offAffineC, i9, 4).set(c01); f.loadF32(offAffineC, i9, 8).set(c02);
      f.loadF32(offAffineC, i9, 12).set(c10); f.loadF32(offAffineC, i9, 16).set(c11); f.loadF32(offAffineC, i9, 20).set(c12);
      f.loadF32(offAffineC, i9, 24).set(c20); f.loadF32(offAffineC, i9, 28).set(c21); f.loadF32(offAffineC, i9, 32).set(c22);

      f.get(isFrozen).if_(
        () => {
          f.loadF32(offDeformF, i9, 0).set(f00); f.loadF32(offDeformF, i9, 4).set(f01); f.loadF32(offDeformF, i9, 8).set(f02);
          f.loadF32(offDeformF, i9, 12).set(f10); f.loadF32(offDeformF, i9, 16).set(f11); f.loadF32(offDeformF, i9, 20).set(f12);
          f.loadF32(offDeformF, i9, 24).set(f20); f.loadF32(offDeformF, i9, 28).set(f21); f.loadF32(offDeformF, i9, 32).set(f22);

          f.get(f00).get(f11).get(f22).op(OP.f32_mul).get(f12).get(f21).op(OP.f32_mul).op(OP.f32_sub).op(OP.f32_mul)
            .get(f01).get(f10).get(f22).op(OP.f32_mul).get(f12).get(f20).op(OP.f32_mul).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_sub)
            .get(f02).get(f10).get(f21).op(OP.f32_mul).get(f11).get(f20).op(OP.f32_mul).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add)
            .set(detF);
          f.get(detF).f32(0.65).op(OP.f32_max).f32(1.45).op(OP.f32_min).set(jClamped);

          // Exact f32 ln(jClamped) for [0.65, 1.45] via atanh Horner series (< 1e-8 error)
          f.get(jClamped).f32(1.0).op(OP.f32_sub).get(jClamped).f32(1.0).op(OP.f32_add).op(OP.f32_div).set(uLog);
          f.get(uLog).get(uLog).op(OP.f32_mul).set(u2);
          f.f32(2.0).get(uLog).op(OP.f32_mul)
            .f32(1.0).get(u2).f32(0.33333334).get(u2).f32(0.2).get(u2).f32(0.14285715).get(u2).f32(0.11111111)
            .op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add)
            .op(OP.f32_mul).set(lnJ);

          f.get(f00).get(f00).op(OP.f32_mul).get(f01).get(f01).op(OP.f32_mul).op(OP.f32_add).get(f02).get(f02).op(OP.f32_mul).op(OP.f32_add).set(b00);
          f.get(f10).get(f10).op(OP.f32_mul).get(f11).get(f11).op(OP.f32_mul).op(OP.f32_add).get(f12).get(f12).op(OP.f32_mul).op(OP.f32_add).set(b11);
          f.get(f20).get(f20).op(OP.f32_mul).get(f21).get(f21).op(OP.f32_mul).op(OP.f32_add).get(f22).get(f22).op(OP.f32_mul).op(OP.f32_add).set(b22);
          f.get(f00).get(f10).op(OP.f32_mul).get(f01).get(f11).op(OP.f32_mul).op(OP.f32_add).get(f02).get(f12).op(OP.f32_mul).op(OP.f32_add).set(b01);
          f.get(f00).get(f20).op(OP.f32_mul).get(f01).get(f21).op(OP.f32_mul).op(OP.f32_add).get(f02).get(f22).op(OP.f32_mul).op(OP.f32_add).set(b02);
          f.get(f10).get(f20).op(OP.f32_mul).get(f11).get(f21).op(OP.f32_mul).op(OP.f32_add).get(f12).get(f22).op(OP.f32_mul).op(OP.f32_add).set(b12);

          f.get(lambdaIce).get(lnJ).op(OP.f32_mul).set(iso);
          f.get(muIce).get(b00).f32(1.0).op(OP.f32_sub).op(OP.f32_mul).get(iso).op(OP.f32_add).set(s00);
          f.get(muIce).get(b11).f32(1.0).op(OP.f32_sub).op(OP.f32_mul).get(iso).op(OP.f32_add).set(s11);
          f.get(muIce).get(b22).f32(1.0).op(OP.f32_sub).op(OP.f32_mul).get(iso).op(OP.f32_add).set(s22);
          f.get(muIce).get(b01).op(OP.f32_mul).set(s01);
          f.get(muIce).get(b02).op(OP.f32_mul).set(s02);
          f.get(muIce).get(b12).op(OP.f32_mul).set(s12);

          f.f32(0.5).get(muIce).op(OP.f32_mul)
            .get(b00).get(b11).op(OP.f32_add).get(b22).op(OP.f32_add).f32(3.0).op(OP.f32_sub).op(OP.f32_mul)
            .get(muIce).get(lnJ).op(OP.f32_mul).op(OP.f32_sub)
            .f32(0.5).get(lambdaIce).op(OP.f32_mul).get(lnJ).op(OP.f32_mul).get(lnJ).op(OP.f32_mul).op(OP.f32_add)
            .set(psi);
          f.get(psi).f32(0).op(OP.f32_gt).if_(() => {
            f.get(totalElasticEnergy).get(pVol).get(psi).op(OP.f32_mul).op(OP.f32_add).set(totalElasticEnergy);
          });
          f.get(s00).get(s11).op(OP.f32_add).get(s22).op(OP.f32_add).op(OP.f32_neg).f32(0.33333334).op(OP.f32_mul).f32(0).op(OP.f32_max).set(pVal);
          f.storeF32(offPressure, i, () => f.get(pVal));
        },
        () => {
          f.loadF32(offVolRatioJ, i).f32(0.55).op(OP.f32_max).f32(1.45).op(OP.f32_min).set(jClamped);
          f.get(bulkK).op(OP.f32_neg).get(jClamped).f32(1.0).op(OP.f32_sub).op(OP.f32_mul).set(pVal);
          f.storeF32(offPressure, i, () => f.get(pVal).f32(0).op(OP.f32_max));

          f.get(c00).get(c11).op(OP.f32_add).get(c22).op(OP.f32_add).f32(0.33333334).op(OP.f32_mul).set(tr3);
          f.get(pVal).op(OP.f32_neg).get(twoMu).get(c00).get(tr3).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add).set(s00);
          f.get(pVal).op(OP.f32_neg).get(twoMu).get(c11).get(tr3).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add).set(s11);
          f.get(pVal).op(OP.f32_neg).get(twoMu).get(c22).get(tr3).op(OP.f32_sub).op(OP.f32_mul).op(OP.f32_add).set(s22);
          f.get(muViscLiquid).get(c01).get(c10).op(OP.f32_add).op(OP.f32_mul).set(s01);
          f.get(muViscLiquid).get(c02).get(c20).op(OP.f32_add).op(OP.f32_mul).set(s02);
          f.get(muViscLiquid).get(c12).get(c21).op(OP.f32_add).op(OP.f32_mul).set(s12);
        },
      );

      // Fuse M = pMass * C + stressScale * S
      f.get(pMass).get(c00).op(OP.f32_mul).get(stressScale).get(s00).op(OP.f32_mul).op(OP.f32_add).set(m00);
      f.get(pMass).get(c01).op(OP.f32_mul).get(stressScale).get(s01).op(OP.f32_mul).op(OP.f32_add).set(m01);
      f.get(pMass).get(c02).op(OP.f32_mul).get(stressScale).get(s02).op(OP.f32_mul).op(OP.f32_add).set(m02);
      f.get(pMass).get(c10).op(OP.f32_mul).get(stressScale).get(s01).op(OP.f32_mul).op(OP.f32_add).set(m10);
      f.get(pMass).get(c11).op(OP.f32_mul).get(stressScale).get(s11).op(OP.f32_mul).op(OP.f32_add).set(m11);
      f.get(pMass).get(c12).op(OP.f32_mul).get(stressScale).get(s12).op(OP.f32_mul).op(OP.f32_add).set(m12);
      f.get(pMass).get(c20).op(OP.f32_mul).get(stressScale).get(s02).op(OP.f32_mul).op(OP.f32_add).set(m20);
      f.get(pMass).get(c21).op(OP.f32_mul).get(stressScale).get(s12).op(OP.f32_mul).op(OP.f32_add).set(m21);
      f.get(pMass).get(c22).op(OP.f32_mul).get(stressScale).get(s22).op(OP.f32_mul).op(OP.f32_add).set(m22);

      f.get(pMass).loadF32(offVel, i3, 0).op(OP.f32_mul).set(mvx);
      f.get(pMass).loadF32(offVel, i3, 4).op(OP.f32_mul).set(mvy);
      f.get(pMass).loadF32(offVel, i3, 8).op(OP.f32_mul).set(mvz);

      f.get(bx).op(OP.f32_convert_i32_s).get(gxF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpx0);
      f.get(dpx0).f32(0.5).op(OP.f32_add).set(dpx1);
      f.get(dpx1).f32(0.5).op(OP.f32_add).set(dpx2);

      f.i32(0).set(dy);
      f.block(() => {
        f.loop(() => {
          f.get(dy).i32(3).op(OP.i32_ge_s).brIf(1);
          f.get(dy).op(OP.i32_eqz).if_(
            () => f.get(wy0).set(wy),
            () => f.get(dy).i32(1).op(OP.i32_eq).if_(() => f.get(wy1).set(wy), () => f.get(wy2).set(wy)),
          );
          f.get(by).get(dy).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gyF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpy);
          f.get(by).get(dy).op(OP.i32_add).i32(SLICE).op(OP.i32_mul).set(yBase);
          f.get(mvx).get(m01).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(byX);
          f.get(mvy).get(m11).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(byY);
          f.get(mvz).get(m21).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(byZ);

          f.i32(0).set(dz);
          f.block(() => {
            f.loop(() => {
              f.get(dz).i32(3).op(OP.i32_ge_s).brIf(1);
              f.get(dz).op(OP.i32_eqz).if_(
                () => f.get(wy).get(wz0).op(OP.f32_mul).set(wyz),
                () => f.get(dz).i32(1).op(OP.i32_eq).if_(
                  () => f.get(wy).get(wz1).op(OP.f32_mul).set(wyz),
                  () => f.get(wy).get(wz2).op(OP.f32_mul).set(wyz),
                ),
              );
              f.get(bz).get(dz).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gzF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpz);
              f.get(yBase).get(bz).get(dz).op(OP.i32_add).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).get(bx).op(OP.i32_add).set(yzBase);
              f.get(byX).get(m02).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(byzX);
              f.get(byY).get(m12).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(byzY);
              f.get(byZ).get(m22).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(byzZ);

              emitMpmP2gTap(wx0, dpx0, 0);
              emitMpmP2gTap(wx1, dpx1, 4);
              emitMpmP2gTap(wx2, dpx2, 8);

              f.get(dz).i32(1).op(OP.i32_add).set(dz);
              f.br(0);
            });
          });

          f.get(dy).i32(1).op(OP.i32_add).set(dy);
          f.br(0);
        });
      });

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  storeOutF32(f, 2, () => f.get(totalElasticEnergy));

  // 2. Fused grid normalize + gravity + free-slip wall BC
  f.i32(0).set(y);
  f.block(() => {
    f.loop(() => {
      f.get(y).i32(GRID_Y).op(OP.i32_ge_s).brIf(1);
      f.get(y).i32(SLICE).op(OP.i32_mul).set(yOff);
      f.i32(0).set(z);
      f.block(() => {
        f.loop(() => {
          f.get(z).i32(GRID_Z).op(OP.i32_ge_s).brIf(1);
          f.get(yOff).get(z).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).set(yzOff);
          f.i32(0).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).i32(GRID_X).op(OP.i32_ge_s).brIf(1);
              f.get(yzOff).get(x).op(OP.i32_add).set(gi);
              f.loadF32(offGridMass, gi).set(mVal);
              f.loadU8(offGridSolid, gi).get(mVal).f32(1e-6).op(OP.f32_le).op(OP.i32_or).if_(
                () => {
                  f.storeF32(offGridVx, gi, () => f.f32(0));
                  f.storeF32(offGridVy, gi, () => f.f32(0));
                  f.storeF32(offGridVz, gi, () => f.f32(0));
                },
                () => {
                  f.f32(1.0).get(mVal).op(OP.f32_div).set(invM);
                  f.loadF32(offGridVx, gi).get(invM).op(OP.f32_mul).set(vx);
                  f.loadF32(offGridVy, gi).get(invM).op(OP.f32_mul).get(gravDy).op(OP.f32_add).set(vy);
                  f.loadF32(offGridVz, gi).get(invM).op(OP.f32_mul).set(vz);

                  f.get(x).i32(xLo).op(OP.i32_le_s).get(vx).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
                    () => f.f32(0).set(vx),
                    () => f.get(x).i32(xHi).op(OP.i32_ge_s).get(vx).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vx)),
                  );
                  f.get(z).i32(zLo).op(OP.i32_le_s).get(vz).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
                    () => f.f32(0).set(vz),
                    () => f.get(z).i32(zHi).op(OP.i32_ge_s).get(vz).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vz)),
                  );
                  f.get(y).i32(yLo).op(OP.i32_le_s).get(vy).f32(0).op(OP.f32_lt).op(OP.i32_and).if_(
                    () => f.f32(0).set(vy),
                    () => f.get(y).i32(yHi).op(OP.i32_ge_s).get(vy).f32(0).op(OP.f32_gt).op(OP.i32_and).if_(() => f.f32(0).set(vy)),
                  );

                  f.storeF32(offGridVx, gi, () => f.get(vx));
                  f.storeF32(offGridVy, gi, () => f.get(vy));
                  f.storeF32(offGridVz, gi, () => f.get(vz));
                },
              );
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
          f.get(z).i32(1).op(OP.i32_add).set(z);
          f.br(0);
        });
      });
      f.get(y).i32(1).op(OP.i32_add).set(y);
      f.br(0);
    });
  });

  // 3. G2P Transfer + F_p / J_p update + advection
  const emitMpmG2pTap = (wxL: number, dpxL: number, byteOff: number) => {
    f.get(wxL).get(wyz).op(OP.f32_mul).set(wTap);
    f.loadF32(offGridVx, yzBase, byteOff).set(gvx);
    f.loadF32(offGridVy, yzBase, byteOff).set(gvy);
    f.loadF32(offGridVz, yzBase, byteOff).set(gvz);
    f.get(nvx).get(wTap).get(gvx).op(OP.f32_mul).op(OP.f32_add).set(nvx);
    f.get(nvy).get(wTap).get(gvy).op(OP.f32_mul).op(OP.f32_add).set(nvy);
    f.get(nvz).get(wTap).get(gvz).op(OP.f32_mul).op(OP.f32_add).set(nvz);
    f.get(wTap).f32(16.0).op(OP.f32_mul).set(wi);
    f.get(wi).get(gvx).op(OP.f32_mul).set(wix);
    f.get(wi).get(gvy).op(OP.f32_mul).set(wiy);
    f.get(wi).get(gvz).op(OP.f32_mul).set(wiz);
    f.get(c00).get(wix).get(dpxL).op(OP.f32_mul).op(OP.f32_add).set(c00);
    f.get(c01).get(wix).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(c01);
    f.get(c02).get(wix).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(c02);
    f.get(c10).get(wiy).get(dpxL).op(OP.f32_mul).op(OP.f32_add).set(c10);
    f.get(c11).get(wiy).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(c11);
    f.get(c12).get(wiy).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(c12);
    f.get(c20).get(wiz).get(dpxL).op(OP.f32_mul).op(OP.f32_add).set(c20);
    f.get(c21).get(wiz).get(dpy).op(OP.f32_mul).op(OP.f32_add).set(c21);
    f.get(c22).get(wiz).get(dpz).op(OP.f32_mul).op(OP.f32_add).set(c22);
  };

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.get(i).i32(9).op(OP.i32_mul).set(i9);
      emitBSplineCoord();

      f.f32(0).set(nvx); f.f32(0).set(nvy); f.f32(0).set(nvz);
      f.f32(0).set(c00); f.f32(0).set(c01); f.f32(0).set(c02);
      f.f32(0).set(c10); f.f32(0).set(c11); f.f32(0).set(c12);
      f.f32(0).set(c20); f.f32(0).set(c21); f.f32(0).set(c22);

      f.get(bx).op(OP.f32_convert_i32_s).get(gxF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpx0);
      f.get(dpx0).f32(0.5).op(OP.f32_add).set(dpx1);
      f.get(dpx1).f32(0.5).op(OP.f32_add).set(dpx2);

      f.i32(0).set(dy);
      f.block(() => {
        f.loop(() => {
          f.get(dy).i32(3).op(OP.i32_ge_s).brIf(1);
          f.get(dy).op(OP.i32_eqz).if_(
            () => f.get(wy0).set(wy),
            () => f.get(dy).i32(1).op(OP.i32_eq).if_(() => f.get(wy1).set(wy), () => f.get(wy2).set(wy)),
          );
          f.get(by).get(dy).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gyF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpy);
          f.get(by).get(dy).op(OP.i32_add).i32(SLICE).op(OP.i32_mul).set(yBase);

          f.i32(0).set(dz);
          f.block(() => {
            f.loop(() => {
              f.get(dz).i32(3).op(OP.i32_ge_s).brIf(1);
              f.get(dz).op(OP.i32_eqz).if_(
                () => f.get(wy).get(wz0).op(OP.f32_mul).set(wyz),
                () => f.get(dz).i32(1).op(OP.i32_eq).if_(
                  () => f.get(wy).get(wz1).op(OP.f32_mul).set(wyz),
                  () => f.get(wy).get(wz2).op(OP.f32_mul).set(wyz),
                ),
              );
              f.get(bz).get(dz).op(OP.i32_add).op(OP.f32_convert_i32_s).get(gzF).op(OP.f32_sub).f32(0.5).op(OP.f32_mul).set(dpz);
              f.get(yBase).get(bz).get(dz).op(OP.i32_add).i32(GRID_X).op(OP.i32_mul).op(OP.i32_add).get(bx).op(OP.i32_add).set(yzBase);

              emitMpmG2pTap(wx0, dpx0, 0);
              emitMpmG2pTap(wx1, dpx1, 4);
              emitMpmG2pTap(wx2, dpx2, 8);

              f.get(dz).i32(1).op(OP.i32_add).set(dz);
              f.br(0);
            });
          });

          f.get(dy).i32(1).op(OP.i32_add).set(dy);
          f.br(0);
        });
      });

      f.storeF32(offAffineC, i9, () => f.get(c00), 0); f.storeF32(offAffineC, i9, () => f.get(c01), 4); f.storeF32(offAffineC, i9, () => f.get(c02), 8);
      f.storeF32(offAffineC, i9, () => f.get(c10), 12); f.storeF32(offAffineC, i9, () => f.get(c11), 16); f.storeF32(offAffineC, i9, () => f.get(c12), 20);
      f.storeF32(offAffineC, i9, () => f.get(c20), 24); f.storeF32(offAffineC, i9, () => f.get(c21), 28); f.storeF32(offAffineC, i9, () => f.get(c22), 32);

      f.get(nvx).get(damp).op(OP.f32_mul).set(nvx);
      f.get(nvy).get(damp).op(OP.f32_mul).set(nvy);
      f.get(nvz).get(damp).op(OP.f32_mul).set(nvz);
      f.storeF32(offVel, i3, () => f.get(nvx), 0);
      f.storeF32(offVel, i3, () => f.get(nvy), 4);
      f.storeF32(offVel, i3, () => f.get(nvz), 8);

      f.get(isFrozen).if_(
        () => {
          f.f32(1.0).get(dt).get(c00).op(OP.f32_mul).op(OP.f32_add).set(a00);
          f.get(dt).get(c01).op(OP.f32_mul).set(a01);
          f.get(dt).get(c02).op(OP.f32_mul).set(a02);
          f.get(dt).get(c10).op(OP.f32_mul).set(a10);
          f.f32(1.0).get(dt).get(c11).op(OP.f32_mul).op(OP.f32_add).set(a11);
          f.get(dt).get(c12).op(OP.f32_mul).set(a12);
          f.get(dt).get(c20).op(OP.f32_mul).set(a20);
          f.get(dt).get(c21).op(OP.f32_mul).set(a21);
          f.f32(1.0).get(dt).get(c22).op(OP.f32_mul).op(OP.f32_add).set(a22);

          f.loadF32(offDeformF, i9, 0).set(f00); f.loadF32(offDeformF, i9, 4).set(f01); f.loadF32(offDeformF, i9, 8).set(f02);
          f.loadF32(offDeformF, i9, 12).set(f10); f.loadF32(offDeformF, i9, 16).set(f11); f.loadF32(offDeformF, i9, 20).set(f12);
          f.loadF32(offDeformF, i9, 24).set(f20); f.loadF32(offDeformF, i9, 28).set(f21); f.loadF32(offDeformF, i9, 32).set(f22);

          f.get(a00).get(f00).op(OP.f32_mul).get(a01).get(f10).op(OP.f32_mul).op(OP.f32_add).get(a02).get(f20).op(OP.f32_mul).op(OP.f32_add).set(n00);
          f.get(a00).get(f01).op(OP.f32_mul).get(a01).get(f11).op(OP.f32_mul).op(OP.f32_add).get(a02).get(f21).op(OP.f32_mul).op(OP.f32_add).set(n01);
          f.get(a00).get(f02).op(OP.f32_mul).get(a01).get(f12).op(OP.f32_mul).op(OP.f32_add).get(a02).get(f22).op(OP.f32_mul).op(OP.f32_add).set(n02);
          f.get(a10).get(f00).op(OP.f32_mul).get(a11).get(f10).op(OP.f32_mul).op(OP.f32_add).get(a12).get(f20).op(OP.f32_mul).op(OP.f32_add).set(n10);
          f.get(a10).get(f01).op(OP.f32_mul).get(a11).get(f11).op(OP.f32_mul).op(OP.f32_add).get(a12).get(f21).op(OP.f32_mul).op(OP.f32_add).set(n11);
          f.get(a10).get(f02).op(OP.f32_mul).get(a11).get(f12).op(OP.f32_mul).op(OP.f32_add).get(a12).get(f22).op(OP.f32_mul).op(OP.f32_add).set(n12);
          f.get(a20).get(f00).op(OP.f32_mul).get(a21).get(f10).op(OP.f32_mul).op(OP.f32_add).get(a22).get(f20).op(OP.f32_mul).op(OP.f32_add).set(n20);
          f.get(a20).get(f01).op(OP.f32_mul).get(a21).get(f11).op(OP.f32_mul).op(OP.f32_add).get(a22).get(f21).op(OP.f32_mul).op(OP.f32_add).set(n21);
          f.get(a20).get(f02).op(OP.f32_mul).get(a21).get(f12).op(OP.f32_mul).op(OP.f32_add).get(a22).get(f22).op(OP.f32_mul).op(OP.f32_add).set(n22);

          f.get(n00).f32(1.0).op(OP.f32_sub).set(d00);
          f.get(n11).f32(1.0).op(OP.f32_sub).set(d11);
          f.get(n22).f32(1.0).op(OP.f32_sub).set(d22);

          f.get(d00).get(d00).op(OP.f32_mul)
            .get(n01).get(n01).op(OP.f32_mul).op(OP.f32_add)
            .get(n02).get(n02).op(OP.f32_mul).op(OP.f32_add)
            .get(n10).get(n10).op(OP.f32_mul).op(OP.f32_add)
            .get(d11).get(d11).op(OP.f32_mul).op(OP.f32_add)
            .get(n12).get(n12).op(OP.f32_mul).op(OP.f32_add)
            .get(n20).get(n20).op(OP.f32_mul).op(OP.f32_add)
            .get(n21).get(n21).op(OP.f32_mul).op(OP.f32_add)
            .get(d22).get(d22).op(OP.f32_mul).op(OP.f32_add)
            .op(OP.f32_sqrt).set(frob);

          f.get(frob).f32(0.65).op(OP.f32_gt).if_(() => {
            f.f32(0.65).get(frob).op(OP.f32_div).set(yScale);
            f.f32(1.0).get(d00).get(yScale).op(OP.f32_mul).op(OP.f32_add).set(n00);
            f.get(n01).get(yScale).op(OP.f32_mul).set(n01);
            f.get(n02).get(yScale).op(OP.f32_mul).set(n02);
            f.get(n10).get(yScale).op(OP.f32_mul).set(n10);
            f.f32(1.0).get(d11).get(yScale).op(OP.f32_mul).op(OP.f32_add).set(n11);
            f.get(n12).get(yScale).op(OP.f32_mul).set(n12);
            f.get(n20).get(yScale).op(OP.f32_mul).set(n20);
            f.get(n21).get(yScale).op(OP.f32_mul).set(n21);
            f.f32(1.0).get(d22).get(yScale).op(OP.f32_mul).op(OP.f32_add).set(n22);
          });

          f.storeF32(offDeformF, i9, () => f.get(n00), 0); f.storeF32(offDeformF, i9, () => f.get(n01), 4); f.storeF32(offDeformF, i9, () => f.get(n02), 8);
          f.storeF32(offDeformF, i9, () => f.get(n10), 12); f.storeF32(offDeformF, i9, () => f.get(n11), 16); f.storeF32(offDeformF, i9, () => f.get(n12), 20);
          f.storeF32(offDeformF, i9, () => f.get(n20), 24); f.storeF32(offDeformF, i9, () => f.get(n21), 28); f.storeF32(offDeformF, i9, () => f.get(n22), 32);
        },
        () => {
          f.storeF32(offVolRatioJ, i, () =>
            f.loadF32(offVolRatioJ, i)
              .f32(1.0).get(dt).get(c00).get(c11).op(OP.f32_add).get(c22).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_add)
              .op(OP.f32_mul).f32(0.55).op(OP.f32_max).f32(1.45).op(OP.f32_min),
          );
        },
      );

      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 0).get(nvx).get(dt).op(OP.f32_mul).op(OP.f32_add), 0);
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 4).get(nvy).get(dt).op(OP.f32_mul).op(OP.f32_add), 4);
      f.storeF32(offPos, i3, () => f.loadF32(offPos, i3, 8).get(nvz).get(dt).op(OP.f32_mul).op(OP.f32_add), 8);

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 11: enforceBoundaries (Domain walls + Terrain + AABB Obstacles)
// ---------------------------------------------------------------------------
function buildEnforceBoundariesWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const bound = f.param(F32);
  const bounce = f.param(F32);
  const capPull = f.param(F32);
  const terrainN = f.param(I32);
  const obsCount = f.param(I32);
  const offPos = f.param(I32);
  const offVel = f.param(I32);
  const offTerrain = f.param(I32);
  const offObsBoxes = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);
  const b = f.local(I32);
  const b6 = f.local(I32);
  const gx = f.local(I32);
  const gz = f.local(I32);
  const tIdx = f.local(I32);

  const negBound = f.local(F32);
  const nM1F = f.local(F32);
  const x = f.local(F32);
  const y = f.local(F32);
  const z = f.local(F32);
  const vx = f.local(F32);
  const vy = f.local(F32);
  const vz = f.local(F32);
  const bedY = f.local(F32);
  const bx = f.local(F32);
  const hx = f.local(F32);
  const bz = f.local(F32);
  const hz = f.local(F32);
  const crestY = f.local(F32);
  const dx = f.local(F32);
  const dz = f.local(F32);
  const adx = f.local(F32);
  const adz = f.local(F32);
  const penX = f.local(F32);
  const penZ = f.local(F32);
  const penY = f.local(F32);

  f.get(bound).op(OP.f32_neg).set(negBound);
  f.get(terrainN).i32(1).op(OP.i32_sub).op(OP.f32_convert_i32_s).set(nM1F);

  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.loadF32(offPos, i3, 0).set(x);
      f.loadF32(offPos, i3, 4).set(y);
      f.loadF32(offPos, i3, 8).set(z);
      f.loadF32(offVel, i3, 0).set(vx);
      f.loadF32(offVel, i3, 4).set(vy);
      f.loadF32(offVel, i3, 8).set(vz);

      f.get(x).get(negBound).op(OP.f32_lt).if_(
        () => {
          f.get(negBound).set(x);
          f.get(vx).get(bounce).op(OP.f32_mul).set(vx);
          f.get(capPull).f32(0).op(OP.f32_gt).if_(() => f.get(vy).get(capPull).op(OP.f32_add).set(vy));
        },
        () => {
          f.get(x).get(bound).op(OP.f32_gt).if_(() => {
            f.get(bound).set(x);
            f.get(vx).get(bounce).op(OP.f32_mul).set(vx);
            f.get(capPull).f32(0).op(OP.f32_gt).if_(() => f.get(vy).get(capPull).op(OP.f32_add).set(vy));
          });
        },
      );

      f.get(z).get(negBound).op(OP.f32_lt).if_(
        () => {
          f.get(negBound).set(z);
          f.get(vz).get(bounce).op(OP.f32_mul).set(vz);
        },
        () => {
          f.get(z).get(bound).op(OP.f32_gt).if_(() => {
            f.get(bound).set(z);
            f.get(vz).get(bounce).op(OP.f32_mul).set(vz);
          });
        },
      );

      emitSampleTerrainCache(f, x, z, terrainN, nM1F, offTerrain, gx, gz, tIdx, bedY);
      f.get(bedY).f32(0.12).op(OP.f32_add).set(bedY);
      f.get(y).get(bedY).op(OP.f32_lt).if_(
        () => {
          f.get(bedY).set(y);
          f.get(vy).f32(0).op(OP.f32_lt).if_(() => f.get(vy).get(bounce).op(OP.f32_mul).set(vy));
          f.get(vx).f32(0.96).op(OP.f32_mul).set(vx);
          f.get(vz).f32(0.96).op(OP.f32_mul).set(vz);
        },
        () => {
          f.get(y).f32(4.2).op(OP.f32_gt).if_(() => {
            f.f32(4.2).set(y);
            f.get(vy).get(bounce).op(OP.f32_mul).set(vy);
          });
        },
      );

      f.i32(0).set(b);
      f.block(() => {
        f.loop(() => {
          f.get(b).get(obsCount).op(OP.i32_ge_s).brIf(1);
          f.get(b).i32(6).op(OP.i32_mul).set(b6);
          f.loadF32(offObsBoxes, b6, 0).set(bx);
          f.loadF32(offObsBoxes, b6, 4).f32(0.14).op(OP.f32_add).set(hx);
          f.loadF32(offObsBoxes, b6, 8).set(bz);
          f.loadF32(offObsBoxes, b6, 12).f32(0.14).op(OP.f32_add).set(hz);
          f.loadF32(offObsBoxes, b6, 16).f32(0.08).op(OP.f32_add).set(crestY);

          f.get(x).get(bx).op(OP.f32_sub).set(dx);
          f.get(z).get(bz).op(OP.f32_sub).set(dz);
          f.get(dx).op(OP.f32_abs).set(adx);
          f.get(dz).op(OP.f32_abs).set(adz);

          f.get(adx).get(hx).op(OP.f32_lt)
            .get(adz).get(hz).op(OP.f32_lt).op(OP.i32_and)
            .get(y).get(crestY).op(OP.f32_lt).op(OP.i32_and)
            .if_(() => {
              f.get(hx).get(adx).op(OP.f32_sub).set(penX);
              f.get(hz).get(adz).op(OP.f32_sub).set(penZ);
              f.get(crestY).get(y).op(OP.f32_sub).set(penY);
              f.get(penY).get(penX).op(OP.f32_le).get(penY).get(penZ).op(OP.f32_le).op(OP.i32_and).if_(
                () => {
                  f.get(crestY).set(y);
                  f.get(vy).f32(0).op(OP.f32_lt).if_(() => f.get(vy).get(bounce).op(OP.f32_mul).set(vy));
                  f.get(vx).f32(0.96).op(OP.f32_mul).set(vx);
                  f.get(vz).f32(0.96).op(OP.f32_mul).set(vz);
                },
                () => {
                  f.get(penX).get(penZ).op(OP.f32_lt).if_(
                    () => {
                      f.get(dx).f32(0).op(OP.f32_ge).if_(
                        () => f.get(bx).get(hx).op(OP.f32_add).set(x),
                        () => f.get(bx).get(hx).op(OP.f32_sub).set(x),
                      );
                      f.get(vx).get(bounce).op(OP.f32_mul).set(vx);
                    },
                    () => {
                      f.get(dz).f32(0).op(OP.f32_ge).if_(
                        () => f.get(bz).get(hz).op(OP.f32_add).set(z),
                        () => f.get(bz).get(hz).op(OP.f32_sub).set(z),
                      );
                      f.get(vz).get(bounce).op(OP.f32_mul).set(vz);
                    },
                  );
                },
              );
            });

          f.get(b).i32(1).op(OP.i32_add).set(b);
          f.br(0);
        });
      });

      f.storeF32(offPos, i3, () => f.get(x), 0);
      f.storeF32(offPos, i3, () => f.get(y), 4);
      f.storeF32(offPos, i3, () => f.get(z), 8);
      f.storeF32(offVel, i3, () => f.get(vx), 0);
      f.storeF32(offVel, i3, () => f.get(vy), 4);
      f.storeF32(offVel, i3, () => f.get(vz), 8);

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 12: scanMaxV2 (Zero-allocation inline CFL maxV2 + NaN/Inf sentinel)
// Writes outF32[3] = maxV2, outI32[4] = nonFiniteHit
// ---------------------------------------------------------------------------
function buildScanMaxV2Wasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const checkAll = f.param(I32);
  const offPos = f.param(I32);
  const offVel = f.param(I32);
  const offPressure = f.param(I32);

  const i = f.local(I32);
  const i3 = f.local(I32);
  const nonFinite = f.local(I32);
  const maxV2 = f.local(F32);
  const vx = f.local(F32); const vy = f.local(F32); const vz = f.local(F32);
  const px = f.local(F32); const py = f.local(F32); const pz = f.local(F32);
  const v2 = f.local(F32);
  const p2 = f.local(F32);
  const pr = f.local(F32);

  f.f32(0).set(maxV2);
  f.i32(0).set(nonFinite);
  f.i32(0).set(i);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(3).op(OP.i32_mul).set(i3);
      f.loadF32(offVel, i3, 0).set(vx);
      f.loadF32(offVel, i3, 4).set(vy);
      f.loadF32(offVel, i3, 8).set(vz);
      f.get(vx).get(vx).op(OP.f32_mul)
        .get(vy).get(vy).op(OP.f32_mul).op(OP.f32_add)
        .get(vz).get(vz).op(OP.f32_mul).op(OP.f32_add).set(v2);

      f.get(checkAll).if_(
        () => {
          f.loadF32(offPos, i3, 0).set(px);
          f.loadF32(offPos, i3, 4).set(py);
          f.loadF32(offPos, i3, 8).set(pz);
          f.get(px).get(px).op(OP.f32_mul)
            .get(py).get(py).op(OP.f32_mul).op(OP.f32_add)
            .get(pz).get(pz).op(OP.f32_mul).op(OP.f32_add).set(p2);
          f.loadF32(offPressure, i).set(pr);

          f.get(v2).get(v2).op(OP.f32_eq)
            .get(p2).get(p2).op(OP.f32_eq).op(OP.i32_and)
            .get(pr).get(pr).op(OP.f32_eq).op(OP.i32_and)
            .get(v2).f32(1e9).op(OP.f32_lt).op(OP.i32_and)
            .get(p2).f32(1e9).op(OP.f32_lt).op(OP.i32_and)
            .get(pr).f32(1e12).op(OP.f32_lt).op(OP.i32_and)
            .if_(
              () => {
                f.get(v2).get(maxV2).op(OP.f32_gt).if_(() => f.get(v2).set(maxV2));
              },
              () => {
                f.i32(1).set(nonFinite);
              },
            );
        },
        () => {
          f.get(v2).get(v2).op(OP.f32_eq).get(v2).f32(1e9).op(OP.f32_lt).op(OP.i32_and).if_(() => {
            f.get(v2).get(maxV2).op(OP.f32_gt).if_(() => f.get(v2).set(maxV2));
          });
        },
      );

      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  storeOutF32(f, 3, () => f.get(maxV2));
  storeOutI32(f, 4, () => f.get(nonFinite));
  return f;
}

let cachedParticleModule: WebAssembly.Module | null = null;
let particleWasmFailed = false;

function compileParticleWasmModule(): WebAssembly.Module | null {
  if (cachedParticleModule) return cachedParticleModule;
  if (particleWasmFailed || typeof WebAssembly === 'undefined') return null;
  try {
    const funcs: Array<{ name: string; builder: FuncBuilder }> = [
      { name: 'buildNeighborArena', builder: buildNeighborArenaWasm() },
      { name: 'pbfSolveIteration', builder: buildPbfSolveIterationWasm() },
      { name: 'pbfApplyXsph', builder: buildPbfApplyXsphWasm() },
      { name: 'stepSphPairs', builder: buildStepSphPairsWasm() },
      { name: 'pbfPredict', builder: buildPbfPredictWasm() },
      { name: 'pbfUpdateVel', builder: buildPbfUpdateVelWasm() },
      { name: 'sphIntegrate', builder: buildSphIntegrateWasm() },
      { name: 'markSolidGridCells', builder: buildMarkSolidGridCellsWasm() },
      { name: 'stepGridHybrid', builder: buildStepGridHybridWasm() },
      { name: 'stepMpm', builder: buildStepMpmWasm() },
      { name: 'enforceBoundaries', builder: buildEnforceBoundariesWasm() },
      { name: 'scanMaxV2', builder: buildScanMaxV2Wasm() },
    ];

    const typePayload: number[] = [...uleb(funcs.length)];
    for (const fn of funcs) {
      typePayload.push(0x60, ...uleb(fn.builder.params.length), ...fn.builder.params, 0x00);
    }
    const importPayload: number[] = [
      0x01,
      ...encodeStr('env'),
      ...encodeStr('mem'),
      0x02,
      0x00,
      0x01,
    ];
    const funcPayload: number[] = [...uleb(funcs.length)];
    for (let i = 0; i < funcs.length; i++) funcPayload.push(...uleb(i));
    const exportPayload: number[] = [...uleb(funcs.length)];
    for (let i = 0; i < funcs.length; i++) {
      exportPayload.push(...encodeStr(funcs[i].name), 0x00, ...uleb(i));
    }
    const codePayload: number[] = [...uleb(funcs.length)];
    for (const fn of funcs) codePayload.push(...fn.builder.encodeBody());

    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ...encodeSection(1, typePayload),
      ...encodeSection(2, importPayload),
      ...encodeSection(3, funcPayload),
      ...encodeSection(7, exportPayload),
      ...encodeSection(10, codePayload),
    ]);

    cachedParticleModule = new WebAssembly.Module(bytes);
    return cachedParticleModule;
  } catch {
    particleWasmFailed = true;
    return null;
  }
}

function align64(bytes: number): number {
  return (bytes + 63) & ~63;
}

export class WasmParticleSlab {
  public readonly isWasmActive: boolean;
  public readonly outI32: Int32Array;
  public readonly outF32: Float32Array;

  public readonly pos: Float32Array;
  public readonly prevPos: Float32Array;
  public readonly vel: Float32Array;
  public readonly velTmp: Float32Array;
  public readonly acc: Float32Array;
  public readonly density: Float32Array;
  public readonly pressure: Float32Array;
  public readonly lambda: Float32Array;
  public readonly deltaPos: Float32Array;
  public readonly affineC: Float32Array;
  public readonly volRatioJ: Float32Array;
  public readonly deformationF: Float32Array;
  public readonly sphInvRho: Float32Array;
  public readonly sphPOverRho2: Float32Array;
  public readonly pbfGradX: Float32Array;
  public readonly pbfGradY: Float32Array;
  public readonly pbfGradZ: Float32Array;
  public readonly pbfSumGradSq: Float32Array;

  public readonly gridMass: Float32Array;
  public readonly gridVx: Float32Array;
  public readonly gridVy: Float32Array;
  public readonly gridVz: Float32Array;
  public readonly gridOldVx: Float32Array;
  public readonly gridOldVy: Float32Array;
  public readonly gridOldVz: Float32Array;
  public readonly gridDiv: Float32Array;
  public readonly gridP: Float32Array;
  public readonly gridSolid: Uint8Array;
  public readonly activeNodes: Int32Array;
  public readonly activeNodeRhs: Float32Array;
  public readonly activeNodeInvDiag: Float32Array;

  public readonly terrainCache: Float32Array;
  public readonly obsBoxes: Float32Array;

  public readonly cellHead: Int32Array;
  public readonly cellNext: Int32Array;
  public readonly dirtyCells: Int32Array;
  public readonly pCellX: Int32Array;
  public readonly pCellY: Int32Array;
  public readonly pCellZ: Int32Array;
  public readonly pairA: Int32Array;
  public readonly pairB: Int32Array;
  public readonly pbfActA: Int32Array;
  public readonly pbfActB: Int32Array;
  public readonly pbfPairGx: Float32Array;
  public readonly pbfPairGy: Float32Array;
  public readonly pbfPairGz: Float32Array;
  public readonly pbfPairSCorr: Float32Array;
  public readonly pbfPairW: Float32Array;

  private readonly offPos: number;
  private readonly offPrevPos: number;
  private readonly offVel: number;
  private readonly offVelTmp: number;
  private readonly offAcc: number;
  private readonly offDensity: number;
  private readonly offPressure: number;
  private readonly offLambda: number;
  private readonly offDeltaPos: number;
  private readonly offAffineC: number;
  private readonly offVolRatioJ: number;
  private readonly offDeformF: number;
  private readonly offSphInvRho: number;
  private readonly offSphPOverRho2: number;
  private readonly offGradX: number;
  private readonly offGradY: number;
  private readonly offGradZ: number;
  private readonly offSumGradSq: number;
  private readonly offGridMass: number;
  private readonly offGridVx: number;
  private readonly offGridVy: number;
  private readonly offGridVz: number;
  private readonly offGridOldVx: number;
  private readonly offGridOldVy: number;
  private readonly offGridOldVz: number;
  private readonly offGridDiv: number;
  private readonly offGridP: number;
  private readonly offGridSolid: number;
  private readonly offActiveNodes: number;
  private readonly offActiveRhs: number;
  private readonly offActiveInvDiag: number;
  private readonly offTerrain: number;
  private readonly offObsBoxes: number;
  private readonly offCellHead: number;
  private readonly offCellNext: number;
  private readonly offDirtyCells: number;
  private readonly offPCellX: number;
  private readonly offPCellY: number;
  private readonly offPCellZ: number;
  private readonly offPairA: number;
  private readonly offPairB: number;
  private readonly offActA: number;
  private readonly offActB: number;
  private readonly offPairGx: number;
  private readonly offPairGy: number;
  private readonly offPairGz: number;
  private readonly offPairSCorr: number;
  private readonly offPairW: number;

  private readonly wasmExports: WasmParticleExports | null;

  constructor(count: number, nbrGridCells: number, maxPairs: number) {
    const f3 = align64(count * 3 * 4 + 16);
    const f9 = align64(count * 9 * 4 + 16);
    const f1 = align64(count * 4 + 16);
    const i1 = align64(count * 4 + 16);
    const gF = align64(PARTICLE_GRID_CELLS * 4 + 16);
    const gU8 = align64(PARTICLE_GRID_CELLS + 16);
    const tF = align64(MAX_TERRAIN_CELLS * 4 + 16);
    const oF = align64(MAX_OBS_BOXES * 6 * 4 + 16);
    const iCells = align64(nbrGridCells * 4 + 16);
    const iPairs = align64(maxPairs * 4 + 16);

    let cursor = 64; // 0..31: outI32[0..7], 32..63: outF32[0..7]
    this.offPos = cursor; cursor += f3;
    this.offPrevPos = cursor; cursor += f3;
    this.offVel = cursor; cursor += f3;
    this.offVelTmp = cursor; cursor += f3;
    this.offAcc = cursor; cursor += f3;
    this.offDensity = cursor; cursor += f1;
    this.offPressure = cursor; cursor += f1;
    this.offLambda = cursor; cursor += f1;
    this.offDeltaPos = cursor; cursor += f3;
    this.offAffineC = cursor; cursor += f9;
    this.offVolRatioJ = cursor; cursor += f1;
    this.offDeformF = cursor; cursor += f9;
    this.offSphInvRho = cursor; cursor += f1;
    this.offSphPOverRho2 = cursor; cursor += f1;
    this.offGradX = cursor; cursor += f1;
    this.offGradY = cursor; cursor += f1;
    this.offGradZ = cursor; cursor += f1;
    this.offSumGradSq = cursor; cursor += f1;

    this.offGridMass = cursor; cursor += gF;
    this.offGridVx = cursor; cursor += gF;
    this.offGridVy = cursor; cursor += gF;
    this.offGridVz = cursor; cursor += gF;
    this.offGridOldVx = cursor; cursor += gF;
    this.offGridOldVy = cursor; cursor += gF;
    this.offGridOldVz = cursor; cursor += gF;
    this.offGridDiv = cursor; cursor += gF;
    this.offGridP = cursor; cursor += gF;
    this.offGridSolid = cursor; cursor += gU8;
    this.offActiveNodes = cursor; cursor += gF;
    this.offActiveRhs = cursor; cursor += gF;
    this.offActiveInvDiag = cursor; cursor += gF;
    this.offTerrain = cursor; cursor += tF;
    this.offObsBoxes = cursor; cursor += oF;

    this.offCellHead = cursor; cursor += iCells;
    this.offCellNext = cursor; cursor += i1;
    this.offDirtyCells = cursor; cursor += i1;
    this.offPCellX = cursor; cursor += i1;
    this.offPCellY = cursor; cursor += i1;
    this.offPCellZ = cursor; cursor += i1;
    this.offPairA = cursor; cursor += iPairs;
    this.offPairB = cursor; cursor += iPairs;
    this.offActA = cursor; cursor += iPairs;
    this.offActB = cursor; cursor += iPairs;
    this.offPairGx = cursor; cursor += iPairs;
    this.offPairGy = cursor; cursor += iPairs;
    this.offPairGz = cursor; cursor += iPairs;
    this.offPairSCorr = cursor; cursor += iPairs;
    this.offPairW = cursor; cursor += iPairs;

    const pages = Math.max(1, Math.ceil(cursor / 65536));
    const mod = compileParticleWasmModule();
    let buffer: ArrayBuffer;

    if (mod) {
      const memory = new WebAssembly.Memory({ initial: pages });
      const instance = new WebAssembly.Instance(mod, { env: { mem: memory } });
      this.wasmExports = instance.exports as unknown as WasmParticleExports;
      this.isWasmActive = true;
      buffer = memory.buffer;
    } else {
      this.wasmExports = null;
      this.isWasmActive = false;
      buffer = new ArrayBuffer(cursor);
    }

    this.outI32 = new Int32Array(buffer, 0, 8);
    this.outF32 = new Float32Array(buffer, 32, 8);
    this.pos = new Float32Array(buffer, this.offPos, count * 3);
    this.prevPos = new Float32Array(buffer, this.offPrevPos, count * 3);
    this.vel = new Float32Array(buffer, this.offVel, count * 3);
    this.velTmp = new Float32Array(buffer, this.offVelTmp, count * 3);
    this.acc = new Float32Array(buffer, this.offAcc, count * 3);
    this.density = new Float32Array(buffer, this.offDensity, count);
    this.pressure = new Float32Array(buffer, this.offPressure, count);
    this.lambda = new Float32Array(buffer, this.offLambda, count);
    this.deltaPos = new Float32Array(buffer, this.offDeltaPos, count * 3);
    this.affineC = new Float32Array(buffer, this.offAffineC, count * 9);
    this.volRatioJ = new Float32Array(buffer, this.offVolRatioJ, count);
    this.deformationF = new Float32Array(buffer, this.offDeformF, count * 9);
    this.sphInvRho = new Float32Array(buffer, this.offSphInvRho, count);
    this.sphPOverRho2 = new Float32Array(buffer, this.offSphPOverRho2, count);
    this.pbfGradX = new Float32Array(buffer, this.offGradX, count);
    this.pbfGradY = new Float32Array(buffer, this.offGradY, count);
    this.pbfGradZ = new Float32Array(buffer, this.offGradZ, count);
    this.pbfSumGradSq = new Float32Array(buffer, this.offSumGradSq, count);

    this.gridMass = new Float32Array(buffer, this.offGridMass, PARTICLE_GRID_CELLS);
    this.gridVx = new Float32Array(buffer, this.offGridVx, PARTICLE_GRID_CELLS);
    this.gridVy = new Float32Array(buffer, this.offGridVy, PARTICLE_GRID_CELLS);
    this.gridVz = new Float32Array(buffer, this.offGridVz, PARTICLE_GRID_CELLS);
    this.gridOldVx = new Float32Array(buffer, this.offGridOldVx, PARTICLE_GRID_CELLS);
    this.gridOldVy = new Float32Array(buffer, this.offGridOldVy, PARTICLE_GRID_CELLS);
    this.gridOldVz = new Float32Array(buffer, this.offGridOldVz, PARTICLE_GRID_CELLS);
    this.gridDiv = new Float32Array(buffer, this.offGridDiv, PARTICLE_GRID_CELLS);
    this.gridP = new Float32Array(buffer, this.offGridP, PARTICLE_GRID_CELLS);
    this.gridSolid = new Uint8Array(buffer, this.offGridSolid, PARTICLE_GRID_CELLS);
    this.activeNodes = new Int32Array(buffer, this.offActiveNodes, PARTICLE_GRID_CELLS);
    this.activeNodeRhs = new Float32Array(buffer, this.offActiveRhs, PARTICLE_GRID_CELLS);
    this.activeNodeInvDiag = new Float32Array(buffer, this.offActiveInvDiag, PARTICLE_GRID_CELLS);
    this.terrainCache = new Float32Array(buffer, this.offTerrain, MAX_TERRAIN_CELLS);
    this.obsBoxes = new Float32Array(buffer, this.offObsBoxes, MAX_OBS_BOXES * 6);

    this.cellHead = new Int32Array(buffer, this.offCellHead, nbrGridCells);
    this.cellHead.fill(-1);
    this.cellNext = new Int32Array(buffer, this.offCellNext, count);
    this.dirtyCells = new Int32Array(buffer, this.offDirtyCells, count);
    this.pCellX = new Int32Array(buffer, this.offPCellX, count);
    this.pCellY = new Int32Array(buffer, this.offPCellY, count);
    this.pCellZ = new Int32Array(buffer, this.offPCellZ, count);
    this.pairA = new Int32Array(buffer, this.offPairA, maxPairs);
    this.pairB = new Int32Array(buffer, this.offPairB, maxPairs);
    this.pbfActA = new Int32Array(buffer, this.offActA, maxPairs);
    this.pbfActB = new Int32Array(buffer, this.offActB, maxPairs);
    this.pbfPairGx = new Float32Array(buffer, this.offPairGx, maxPairs);
    this.pbfPairGy = new Float32Array(buffer, this.offPairGy, maxPairs);
    this.pbfPairGz = new Float32Array(buffer, this.offPairGz, maxPairs);
    this.pbfPairSCorr = new Float32Array(buffer, this.offPairSCorr, maxPairs);
    this.pbfPairW = new Float32Array(buffer, this.offPairW, maxPairs);
  }

  public buildNeighborArena(
    n: number,
    h: number,
    halfWorld: number,
    nCellX: number,
    nCellY: number,
    nCellZ: number,
    maxCap: number,
    prevDirty: number,
  ): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.buildNeighborArena(
      n, h, halfWorld, nCellX, nCellY, nCellZ, maxCap, prevDirty,
      this.offPos, this.offCellHead, this.offCellNext, this.offDirtyCells,
      this.offPCellX, this.offPCellY, this.offPCellZ, this.offPairA, this.offPairB,
    );
    return true;
  }

  public pbfSolveIteration(
    n: number,
    pCount: number,
    h: number,
    h2: number,
    selfRho: number,
    massPoly6: number,
    gradScale: number,
    poly6OverWDq: number,
    kCorr: number,
    rho0: number,
    invRho0: number,
    minRho: number,
    epsRelax: number,
    halfBound: number,
  ): number {
    if (!this.wasmExports) return -1;
    this.wasmExports.pbfSolveIteration(
      n, pCount, h, h2, selfRho, massPoly6, gradScale, poly6OverWDq, kCorr,
      rho0, invRho0, minRho, epsRelax, halfBound,
      this.offPos, this.offDensity, this.offPressure, this.offLambda, this.offDeltaPos,
      this.offGradX, this.offGradY, this.offGradZ, this.offSumGradSq,
      this.offPairA, this.offPairB, this.offActA, this.offActB,
      this.offPairGx, this.offPairGy, this.offPairGz, this.offPairSCorr, this.offPairW,
    );
    return this.outI32[2];
  }

  public pbfApplyXsph(n: number, actCount: number, cMassPoly6: number): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.pbfApplyXsph(
      n, actCount, cMassPoly6,
      this.offVel, this.offVelTmp, this.offDensity, this.offSphInvRho,
      this.offActA, this.offActB, this.offPairW,
    );
    return true;
  }

  public stepSphPairs(
    n: number,
    pCount: number,
    h: number,
    h2: number,
    selfRho: number,
    massPoly6: number,
    invRho0: number,
    minRho: number,
    taitB: number,
    windAx: number,
    baseAy: number,
    windAz: number,
    negMassSpiky: number,
    muMassVisc: number,
    cohActive: boolean,
    cohFactor: number,
  ): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.stepSphPairs(
      n, pCount, h, h2, selfRho, massPoly6, invRho0, minRho, taitB,
      windAx, baseAy, windAz, negMassSpiky, muMassVisc, cohActive ? 1 : 0, cohFactor,
      this.offPos, this.offVel, this.offAcc, this.offDensity, this.offPressure,
      this.offSphInvRho, this.offSphPOverRho2, this.offPairA, this.offPairB,
    );
    return true;
  }

  public pbfPredict(n: number, dt: number, ayExt: number): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.pbfPredict(n, dt, ayExt, this.offPos, this.offPrevPos, this.offVel);
    return true;
  }

  public pbfUpdateVel(n: number, invDt: number): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.pbfUpdateVel(n, invDt, this.offPos, this.offPrevPos, this.offVel);
    return true;
  }

  public sphIntegrate(n: number, dt: number, iceDamp: number): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.sphIntegrate(n, dt, iceDamp, this.offPos, this.offVel, this.offAcc);
    return true;
  }

  public markSolidGridCells(terrainN: number, obsCount: number): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.markSolidGridCells(
      terrainN, obsCount, this.offGridSolid, this.offTerrain, this.offObsBoxes,
    );
    return true;
  }

  public stepGridHybrid(
    n: number,
    isApic: boolean,
    dt: number,
    pMass: number,
    waterDensity: number,
    windDx: number,
    gravDy: number,
    windDz: number,
    damp: number,
  ): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.stepGridHybrid(
      n, isApic ? 1 : 0, dt, pMass, waterDensity, windDx, gravDy, windDz, damp,
      this.offPos, this.offVel, this.offAffineC, this.offPressure,
      this.offGridMass, this.offGridVx, this.offGridVy, this.offGridVz,
      this.offGridOldVx, this.offGridOldVy, this.offGridOldVz,
      this.offGridDiv, this.offGridP, this.offGridSolid,
      this.offActiveNodes, this.offActiveRhs, this.offActiveInvDiag,
    );
    return true;
  }

  public stepMpm(
    n: number,
    isFrozen: boolean,
    dt: number,
    pMass: number,
    pVol: number,
    bulkK: number,
    muIce: number,
    lambdaIce: number,
    muViscLiquid: number,
    gravDy: number,
    damp: number,
  ): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.stepMpm(
      n, isFrozen ? 1 : 0, dt, pMass, pVol, bulkK, muIce, lambdaIce, muViscLiquid, gravDy, damp,
      this.offPos, this.offVel, this.offAffineC, this.offVolRatioJ, this.offDeformF, this.offPressure,
      this.offGridMass, this.offGridVx, this.offGridVy, this.offGridVz, this.offGridSolid,
    );
    return true;
  }

  public enforceBoundaries(
    n: number,
    bound: number,
    bounce: number,
    capPull: number,
    terrainN: number,
    obsCount: number,
  ): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.enforceBoundaries(
      n, bound, bounce, capPull, terrainN, obsCount,
      this.offPos, this.offVel, this.offTerrain, this.offObsBoxes,
    );
    return true;
  }

  public scanMaxV2(n: number, checkAll: boolean): boolean {
    if (!this.wasmExports) return false;
    this.wasmExports.scanMaxV2(
      n, checkAll ? 1 : 0, this.offPos, this.offVel, this.offPressure,
    );
    return true;
  }
}
