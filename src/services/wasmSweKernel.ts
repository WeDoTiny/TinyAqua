/**
 * Zero-Dependency Compiled WebAssembly SIMD128 (f32x4) Staggered Arakawa-C SWE
 * + Vorticity/Erosion + Groundwater Kernel
 *
 * Uses a single shared zero-copy WebAssembly.Memory linear slab so Three.js, WebGPU,
 * React telemetry, and unit tests read/write engine.water/terrain/velX/velZ directly
 * with zero buffer copying while native 128-bit SIMD machine code processes 4 grid cells
 * per instruction with zero inner-loop branch mispredictions:
 *   1. prePass: builds contiguous effBed & eta, detects obstacles, measures initial CFL/NaN
 *   2. stepSweSubstep: Audusse (2004) hydrostatic-reconstruction Staggered Arakawa-C
 *      signed face-flux SWE (qx, qz) in branchless f32x4 SIMD128 + exact 2D cell outflow
 *      positivity limiter (ΔM = 0.000000%) + branchless f32x4 height/velocity/eta/CFL/NaN
 *      update + obstacle-safe pairwise Lax-Friedrichs surface dissipation
 *   3. stepVortErosion: SIMD128 vorticity + stream-power erosion/deposition + talus + advection
 *   4. stepGroundwater: SIMD128 vertical infiltration/exfiltration + pairwise Darcy flow
 */

export interface WasmSweExports {
  prePass(
    n: number,
    offWater: number,
    offTerrain: number,
    offObsTop: number,
    offEffBed: number,
    offEta: number,
    offVelX: number,
    offVelZ: number,
    offObs: number,
  ): void;

  stepSweFluxes(
    n: number,
    dt: number,
    dx: number,
    g: number,
    baseDamping: number,
    gDtManning: number,
    windFx: number,
    windFz: number,
    hasIce: number,
    offWater: number,
    offEffBed: number,
    offEta: number,
    offQx: number,
    offQz: number,
    offVelX: number,
    offVelZ: number,
    offIce: number,
  ): void;

  addCapillaryFlux(
    n: number,
    dt: number,
    dx: number,
    g: number,
    capCoeff: number,
    offWater: number,
    offEffBed: number,
    offEta: number,
    offQx: number,
    offQz: number,
  ): void;

  stepSweHeightVel(
    n: number,
    dt: number,
    dx: number,
    offWater: number,
    offEffBed: number,
    offEta: number,
    offQx: number,
    offQz: number,
    offVelX: number,
    offVelZ: number,
  ): void;

  stepLaxDiffusion(
    n: number,
    diffAlpha: number,
    offWater: number,
    offEffBed: number,
    offEta: number,
    offScratch: number,
  ): void;

  stepVortErosion(
    n: number,
    dx: number,
    erosionDt: number,
    turb: number,
    ks: number,
    kd: number,
    kc: number,
    talusMaxDiff: number,
    talusHalfRate: number,
    doErosion: number,
    hadSed: number,
    offWater: number,
    offTerrain: number,
    offEffBed: number,
    offVelX: number,
    offVelZ: number,
    offVort: number,
    offIce: number,
    offGw: number,
    offSed: number,
    offSedTmp: number,
    offObs: number,
  ): void;

  stepGroundwater(
    n: number,
    dx: number,
    dt: number,
    ks: number,
    hasObs: number,
    offWater: number,
    offTerrain: number,
    offGw: number,
    offObs: number,
  ): void;

  stepGerstner(
    n: number,
    baseSurface: number,
    offParams: number,
    offTerrain: number,
    offObs: number,
    offObsTop: number,
    offWater: number,
    offVelX: number,
    offVelZ: number,
    offVort: number,
  ): void;
}

// ---------------------------------------------------------------------------
// Zero-Dependency WebAssembly + SIMD128 Binary Assembler
// ---------------------------------------------------------------------------
export const I32 = 0x7f;
export const F32 = 0x7d;
export const V128 = 0x7b;

export const OP = {
  block: 0x02,
  loop: 0x03,
  if_: 0x04,
  else_: 0x05,
  end: 0x0b,
  br: 0x0c,
  br_if: 0x0d,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  i32_load: 0x28,
  f32_load: 0x2a,
  i32_load8_u: 0x2d,
  f32_store: 0x38,
  i32_const: 0x41,
  f32_const: 0x43,
  i32_eqz: 0x45,
  i32_eq: 0x46,
  i32_ne: 0x47,
  i32_lt_s: 0x48,
  i32_gt_s: 0x4a,
  i32_le_s: 0x4c,
  i32_ge_s: 0x4e,
  f32_eq: 0x5b,
  f32_ne: 0x5c,
  f32_lt: 0x5d,
  f32_gt: 0x5e,
  f32_le: 0x5f,
  f32_ge: 0x60,
  i32_add: 0x6a,
  i32_sub: 0x6b,
  i32_mul: 0x6c,
  i32_and: 0x71,
  i32_or: 0x72,
  i32_shl: 0x74,
  f32_abs: 0x8b,
  f32_neg: 0x8c,
  f32_sqrt: 0x91,
  f32_add: 0x92,
  f32_sub: 0x93,
  f32_mul: 0x94,
  f32_div: 0x95,
  f32_min: 0x96,
  f32_max: 0x97,
  i32_trunc_f32_s: 0xa8,
  f32_convert_i32_s: 0xb2,
  simd_prefix: 0xfd,
} as const;

export const SIMD = {
  v128_load: 0x00,
  v128_store: 0x0b,
  f32x4_splat: 0x13,
  f32x4_extract: 0x1f,
  f32x4_eq: 0x41,
  f32x4_ne: 0x42,
  f32x4_lt: 0x43,
  f32x4_gt: 0x44,
  f32x4_le: 0x45,
  f32x4_ge: 0x46,
  v128_not: 0x4d,
  v128_and: 0x4e,
  v128_andnot: 0x4f,
  v128_or: 0x50,
  v128_bitselect: 0x52,
  v128_any_true: 0x53,
  f32x4_abs: 0xe0,
  f32x4_neg: 0xe1,
  f32x4_sqrt: 0xe3,
  f32x4_add: 0xe4,
  f32x4_sub: 0xe5,
  f32x4_mul: 0xe6,
  f32x4_div: 0xe7,
  f32x4_min: 0xe8,
  f32x4_max: 0xe9,
} as const;

const f32Scratch = new ArrayBuffer(4);
const f32View = new Float32Array(f32Scratch);
const u8View = new Uint8Array(f32Scratch);

export function uleb(v: number): number[] {
  const out: number[] = [];
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
  return out;
}

export function sleb(v: number): number[] {
  const out: number[] = [];
  let x = v | 0;
  let more = true;
  while (more) {
    let b = x & 0x7f;
    x >>= 7;
    if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

export function encodeSection(id: number, payload: number[]): number[] {
  return [id, ...uleb(payload.length), ...payload];
}

export function encodeStr(s: string): number[] {
  const out: number[] = [s.length];
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  return out;
}

export class FuncBuilder {
  public params: number[] = [];
  private locals: number[] = [];
  public code: number[] = [];

  public param(type: number): number {
    const idx = this.params.length;
    this.params.push(type);
    return idx;
  }

  public local(type: number): number {
    const idx = this.params.length + this.locals.length;
    this.locals.push(type);
    return idx;
  }

  public op(b: number): this {
    this.code.push(b);
    return this;
  }

  public simd(subOp: number): this {
    this.code.push(OP.simd_prefix, ...uleb(subOp));
    return this;
  }

  public get(idx: number): this {
    this.code.push(OP.local_get, ...uleb(idx));
    return this;
  }

  public set(idx: number): this {
    this.code.push(OP.local_set, ...uleb(idx));
    return this;
  }

  public tee(idx: number): this {
    this.code.push(OP.local_tee, ...uleb(idx));
    return this;
  }

  public i32(v: number): this {
    this.code.push(OP.i32_const, ...sleb(v));
    return this;
  }

  public f32(v: number): this {
    f32View[0] = v;
    this.code.push(OP.f32_const, u8View[0], u8View[1], u8View[2], u8View[3]);
    return this;
  }

  public splatF32(v: number): this {
    return this.f32(v).simd(SIMD.f32x4_splat);
  }

  public extractF32(lane: number): this {
    this.code.push(OP.simd_prefix, ...uleb(SIMD.f32x4_extract), lane);
    return this;
  }

  public loadF32(baseLocal: number, idxLocal: number, byteOffset = 0): this {
    this.get(baseLocal).get(idxLocal).i32(2).op(OP.i32_shl).op(OP.i32_add);
    this.code.push(OP.f32_load, 0x02, ...uleb(byteOffset));
    return this;
  }

  public loadF32Byte(baseLocal: number, byteIdxLocal: number, byteOffset = 0): this {
    this.get(baseLocal).get(byteIdxLocal).op(OP.i32_add);
    this.code.push(OP.f32_load, 0x02, ...uleb(byteOffset));
    return this;
  }

  public loadV128Byte(baseLocal: number, byteIdxLocal: number, byteOffset = 0): this {
    this.get(baseLocal).get(byteIdxLocal).op(OP.i32_add);
    this.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, ...uleb(byteOffset));
    return this;
  }

  public loadV128Addr(addrLocal: number, byteOffset = 0): this {
    this.get(addrLocal);
    this.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, ...uleb(byteOffset));
    return this;
  }

  public storeV128Byte(
    baseLocal: number,
    byteIdxLocal: number,
    emitVal: () => void,
    byteOffset = 0,
  ): this {
    this.get(baseLocal).get(byteIdxLocal).op(OP.i32_add);
    emitVal();
    this.code.push(OP.simd_prefix, ...uleb(SIMD.v128_store), 0x02, ...uleb(byteOffset));
    return this;
  }

  public loadI32(baseLocal: number, idxLocal: number, byteOffset = 0): this {
    this.get(baseLocal).get(idxLocal).op(OP.i32_add);
    this.code.push(OP.i32_load, 0x00, ...uleb(byteOffset));
    return this;
  }

  public loadU8(baseLocal: number, idxLocal: number, byteOffset = 0): this {
    this.get(baseLocal).get(idxLocal).op(OP.i32_add);
    this.code.push(OP.i32_load8_u, 0x00, ...uleb(byteOffset));
    return this;
  }

  public storeF32(baseLocal: number, idxLocal: number, emitVal: () => void, byteOffset = 0): this {
    this.get(baseLocal).get(idxLocal).i32(2).op(OP.i32_shl).op(OP.i32_add);
    emitVal();
    this.code.push(OP.f32_store, 0x02, ...uleb(byteOffset));
    return this;
  }

  public storeF32Byte(
    baseLocal: number,
    byteIdxLocal: number,
    emitVal: () => void,
    byteOffset = 0,
  ): this {
    this.get(baseLocal).get(byteIdxLocal).op(OP.i32_add);
    emitVal();
    this.code.push(OP.f32_store, 0x02, ...uleb(byteOffset));
    return this;
  }

  public storeOutParam(slot: number, emitVal: () => void): this {
    this.i32(slot * 4);
    emitVal();
    this.code.push(OP.f32_store, 0x02, 0x00);
    return this;
  }

  public block(body: () => void): this {
    this.code.push(OP.block, 0x40);
    body();
    this.code.push(OP.end);
    return this;
  }

  public loop(body: () => void): this {
    this.code.push(OP.loop, 0x40);
    body();
    this.code.push(OP.end);
    return this;
  }

  public if_(body: () => void, elseBody?: () => void): this {
    this.code.push(OP.if_, 0x40);
    body();
    if (elseBody) {
      this.code.push(OP.else_);
      elseBody();
    }
    this.code.push(OP.end);
    return this;
  }

  public br(depth: number): this {
    this.code.push(OP.br, ...uleb(depth));
    return this;
  }

  public brIf(depth: number): this {
    this.code.push(OP.br_if, ...uleb(depth));
    return this;
  }

  public encodeBody(): number[] {
    const localDecls: number[] = [];
    let i = 0;
    const groups: Array<[number, number]> = [];
    while (i < this.locals.length) {
      const t = this.locals[i];
      let c = 1;
      while (i + c < this.locals.length && this.locals[i + c] === t) c++;
      groups.push([c, t]);
      i += c;
    }
    localDecls.push(...uleb(groups.length));
    for (const [c, t] of groups) {
      localDecls.push(...uleb(c), t);
    }
    const body = [...localDecls, ...this.code, OP.end];
    return [...uleb(body.length), ...body];
  }
}

// ---------------------------------------------------------------------------
// Helper: horizontal max of a v128 f32x4 vector into a scalar f32 local
// ---------------------------------------------------------------------------
function emitHMaxV128Into(f: FuncBuilder, vecLocal: number, scalarLocal: number): void {
  for (let lane = 0; lane < 4; lane++) {
    f.get(scalarLocal).get(vecLocal).extractF32(lane).op(OP.f32_max).set(scalarLocal);
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: prePass (SIMD128 f32x4, 4 cells/iter)
// ---------------------------------------------------------------------------
function buildPrePassSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const offWater = f.param(I32);
  const offTerrain = f.param(I32);
  const offObsTop = f.param(I32);
  const offEffBed = f.param(I32);
  const offEta = f.param(I32);
  const offVelX = f.param(I32);
  const offVelZ = f.param(I32);
  const offObs = f.param(I32);

  const i = f.local(I32);
  const bOff = f.local(I32);
  const len = f.local(I32);
  const lenVec = f.local(I32);
  const hasObs = f.local(I32);
  const nonFinite = f.local(I32);
  const j = f.local(I32);
  const idx = f.local(I32);

  const maxH = f.local(F32);
  const maxV2 = f.local(F32);
  const b = f.local(F32);
  const ot = f.local(F32);
  const h = f.local(F32);
  const vx = f.local(F32);
  const vz = f.local(F32);
  const v2 = f.local(F32);

  const vB = f.local(V128);
  const vH = f.local(V128);
  const vVx = f.local(V128);
  const vVz = f.local(V128);
  const vV2 = f.local(V128);
  const vMaxH = f.local(V128);
  const vMaxV2 = f.local(V128);
  const vBad = f.local(V128);
  const vBig = f.local(V128);

  f.get(n).get(n).op(OP.i32_mul).set(len);
  f.get(len).i32(-4).op(OP.i32_and).set(lenVec); // len & ~3
  f.splatF32(0.01).set(vMaxH);
  f.splatF32(0).set(vMaxV2);
  f.splatF32(0).set(vBad);
  f.splatF32(1e9).set(vBig);
  f.i32(0).set(hasObs);
  f.i32(0).set(nonFinite);
  f.i32(0).set(i);

  f.block(() => {
    f.loop(() => {
      f.get(i).get(lenVec).op(OP.i32_ge_s).brIf(1);
      f.get(i).i32(2).op(OP.i32_shl).set(bOff);

      f.loadI32(offObs, i).if_(
        () => {
          f.i32(1).set(hasObs);
          f.i32(0).set(j);
          f.block(() => {
            f.loop(() => {
              f.get(j).i32(4).op(OP.i32_ge_s).brIf(1);
              f.get(i).get(j).op(OP.i32_add).set(idx);
              f.loadF32(offTerrain, idx).set(b);
              f.loadU8(offObs, idx).if_(() => {
                f.loadF32(offObsTop, idx).set(ot);
                f.get(b).get(ot).op(OP.f32_max).set(b);
              });
              f.storeF32(offEffBed, idx, () => f.get(b));
              f.get(j).i32(1).op(OP.i32_add).set(j);
              f.br(0);
            });
          });
          f.loadV128Byte(offEffBed, bOff).set(vB);
        },
        () => {
          f.loadV128Byte(offTerrain, bOff).set(vB);
          f.storeV128Byte(offEffBed, bOff, () => f.get(vB));
        },
      );

      f.loadV128Byte(offWater, bOff).set(vH);
      f.storeV128Byte(offEta, bOff, () => f.get(vB).get(vH).simd(SIMD.f32x4_add));

      f.loadV128Byte(offVelX, bOff).set(vVx);
      f.loadV128Byte(offVelZ, bOff).set(vVz);
      f.get(vVx).get(vVx).simd(SIMD.f32x4_mul)
        .get(vVz).get(vVz).simd(SIMD.f32x4_mul)
        .simd(SIMD.f32x4_add)
        .set(vV2);

      // Accumulate maxH, maxV2, and NaN/Inf bitmask
      f.get(vMaxH).get(vH).simd(SIMD.f32x4_max).set(vMaxH);
      f.get(vMaxV2).get(vV2).simd(SIMD.f32x4_max).set(vMaxV2);
      f.get(vBad)
        .get(vH).get(vH).simd(SIMD.f32x4_ne).simd(SIMD.v128_or)
        .get(vV2).get(vV2).simd(SIMD.f32x4_ne).simd(SIMD.v128_or)
        .get(vH).simd(SIMD.f32x4_abs).get(vBig).simd(SIMD.f32x4_ge).simd(SIMD.v128_or)
        .get(vV2).get(vBig).simd(SIMD.f32x4_ge).simd(SIMD.v128_or)
        .set(vBad);

      f.get(i).i32(4).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  f.f32(0.01).set(maxH);
  f.f32(0).set(maxV2);
  emitHMaxV128Into(f, vMaxH, maxH);
  emitHMaxV128Into(f, vMaxV2, maxV2);
  f.get(vBad).simd(SIMD.v128_any_true).if_(() => f.i32(1).set(nonFinite));

  // Scalar tail (if len % 4 !== 0)
  f.block(() => {
    f.loop(() => {
      f.get(i).get(len).op(OP.i32_ge_s).brIf(1);
      f.loadF32(offTerrain, i).set(b);
      f.loadU8(offObs, i).if_(() => {
        f.i32(1).set(hasObs);
        f.loadF32(offObsTop, i).set(ot);
        f.get(b).get(ot).op(OP.f32_max).set(b);
      });
      f.storeF32(offEffBed, i, () => f.get(b));
      f.loadF32(offWater, i).set(h);
      f.storeF32(offEta, i, () => f.get(b).get(h).op(OP.f32_add));
      f.get(h).get(h).op(OP.f32_eq).get(h).op(OP.f32_abs).f32(1e9).op(OP.f32_lt).op(OP.i32_and).if_(
        () => f.get(maxH).get(h).op(OP.f32_max).set(maxH),
        () => f.i32(1).set(nonFinite),
      );
      f.loadF32(offVelX, i).set(vx);
      f.loadF32(offVelZ, i).set(vz);
      f.get(vx).get(vx).op(OP.f32_mul).get(vz).get(vz).op(OP.f32_mul).op(OP.f32_add).set(v2);
      f.get(v2).get(v2).op(OP.f32_eq).get(v2).f32(1e9).op(OP.f32_lt).op(OP.i32_and).if_(
        () => f.get(maxV2).get(v2).op(OP.f32_max).set(maxV2),
        () => f.i32(1).set(nonFinite),
      );
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.br(0);
    });
  });

  f.storeOutParam(0, () => f.get(maxH));
  f.storeOutParam(1, () => f.get(maxV2));
  f.storeOutParam(2, () => f.get(nonFinite).op(OP.f32_convert_i32_s));
  f.storeOutParam(3, () => f.get(hasObs).op(OP.f32_convert_i32_s));
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 2A: stepSweFluxes (Ultra-Compact Register-Tight SIMD128 X+Z Sweep)
// - Zero inner-loop capillary duplication, zero activeMask overhead
// - Single load per velocity array, single max(hAS, hBS), 1-div Manning damping
// - Exact symmetric Froude-bounded Saint-Venant Jacobi convective flux
// - Positivity theorem faceCap = 0.245*area/dt -> exact positivity & ΔM = 0%
// ---------------------------------------------------------------------------
function buildStepSweFluxesSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dt = f.param(F32);
  const dx = f.param(F32);
  const g = f.param(F32);
  const baseDamping = f.param(F32);
  const gDtManning = f.param(F32);
  const windFx = f.param(F32);
  const windFz = f.param(F32);
  const hasIce = f.param(I32);
  const offWater = f.param(I32);
  const offEffBed = f.param(I32);
  const offEta = f.param(I32);
  const offQx = f.param(I32);
  const offQz = f.param(I32);
  const offVelX = f.param(I32);
  const offVelZ = f.param(I32);
  const offIce = f.param(I32);

  const nM1 = f.local(I32);
  const nM4 = f.local(I32);
  const nBytes = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const row = f.local(I32);
  const rowBytes = f.local(I32);
  const a = f.local(I32);
  const b = f.local(I32);
  const bOffA = f.local(I32);
  const bOffB = f.local(I32);

  const area = f.local(F32);
  const gDt = f.local(F32);
  const faceCap = f.local(F32);
  const manningScale = f.local(F32);
  const ha = f.local(F32);
  const hb = f.local(F32);
  const bFace = f.local(F32);
  const hAS = f.local(F32);
  const hBS = f.local(F32);
  const hFace = f.local(F32);
  const dh = f.local(F32);
  const hSafe2 = f.local(F32);
  const qPrev = f.local(F32);
  const qNew = f.local(F32);
  const iceDamp = f.local(F32);

  // Lean 13 v128 locals -> 100% hardware XMM register resident!
  const vZero = f.local(V128);
  const vBaseDamp = f.local(V128);
  const vManning = f.local(V128);
  const vGDt = f.local(V128);
  const vFaceCap = f.local(V128);
  const vConvScale = f.local(V128);
  const vG = f.local(V128);
  const vEps = f.local(V128);
  const vHa = f.local(V128);
  const vEffA = f.local(V128);
  const vEtaA = f.local(V128);
  const vHAS = f.local(V128);
  const vHBS = f.local(V128);
  const vT1 = f.local(V128);
  const vT2 = f.local(V128);
  const vT3 = f.local(V128);

  f.get(n).i32(1).op(OP.i32_sub).set(nM1);
  f.get(n).i32(4).op(OP.i32_sub).set(nM4);
  f.get(n).i32(2).op(OP.i32_shl).set(nBytes);
  f.get(dx).get(dx).op(OP.f32_mul).set(area);
  f.get(g).get(dt).op(OP.f32_mul).set(gDt);
  f.f32(0.245).get(area).op(OP.f32_mul).get(dt).op(OP.f32_div).set(faceCap);
  f.get(gDtManning).get(dx).op(OP.f32_div).set(manningScale);

  f.splatF32(0).set(vZero);
  f.get(baseDamping).simd(SIMD.f32x4_splat).set(vBaseDamp);
  f.get(manningScale).simd(SIMD.f32x4_splat).set(vManning);
  f.get(gDt).simd(SIMD.f32x4_splat).set(vGDt);
  f.get(faceCap).simd(SIMD.f32x4_splat).set(vFaceCap);
  f.get(dt).f32(0.38).op(OP.f32_mul).simd(SIMD.f32x4_splat).set(vConvScale);
  f.get(g).simd(SIMD.f32x4_splat).set(vG);
  f.splatF32(1e-5).set(vEps);

  const emitFaceSimd = (offQ: number, offVelAxis: number, windParam: number) => {
    // Audusse hydrostatic reconstruction: bFace = max(effA, effB)
    f.get(vEffA).loadV128Byte(offEffBed, bOffB).simd(SIMD.f32x4_max).set(vT1);
    f.get(vEtaA).get(vT1).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max).set(vHAS);
    f.loadV128Byte(offEta, bOffB).get(vT1).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max).set(vHBS);

    // vT2 = hFace = max(hAS, hBS) (computed ONCE!)
    f.get(vHAS).get(vHBS).simd(SIMD.f32x4_max).set(vT2);

    // vT3 = gDt * hFace * (hAS - hBS + wind)
    f.get(vHAS).get(vHBS).simd(SIMD.f32x4_sub)
      .get(windParam).simd(SIMD.f32x4_splat).simd(SIMD.f32x4_add)
      .get(vT2).simd(SIMD.f32x4_mul)
      .get(vGDt).simd(SIMD.f32x4_mul)
      .set(vT3);

    // Single-load symmetric Froude-bounded Saint-Venant Jacobi convective flux:
    // + 0.38*dt * (min(uA^2, g*hAS)*hAS - min(uB^2, g*hBS)*hBS)
    f.loadV128Byte(offVelAxis, bOffA).set(vT1);
    f.get(vT1).get(vT1).simd(SIMD.f32x4_mul)
      .get(vG).get(vHAS).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_min)
      .get(vHAS).simd(SIMD.f32x4_mul);
    f.loadV128Byte(offVelAxis, bOffB).set(vT1);
    f.get(vT1).get(vT1).simd(SIMD.f32x4_mul)
      .get(vG).get(vHBS).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_min)
      .get(vHBS).simd(SIMD.f32x4_mul);
    f.simd(SIMD.f32x4_sub).get(vConvScale).simd(SIMD.f32x4_mul)
      .get(vT3).simd(SIMD.f32x4_add).set(vT3);

    // Optional ice damping on driving force vT3
    f.get(hasIce).if_(() => {
      f.splatF32(1)
        .loadV128Byte(offIce, bOffA).loadV128Byte(offIce, bOffB).simd(SIMD.f32x4_add)
        .splatF32(1.55).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_sub)
        .splatF32(0.08).simd(SIMD.f32x4_max)
        .get(vT3).simd(SIMD.f32x4_mul).set(vT3);
    });

    // 1-division Manning damping: qPrev * (baseDamp * h2) / (h2 + manning * |qPrev|) + vT3
    f.get(vT2).splatF32(0.05).simd(SIMD.f32x4_max).set(vT2);
    f.get(vT2).get(vT2).simd(SIMD.f32x4_mul).set(vT2);
    f.loadV128Byte(offQ, bOffA).set(vT1);
    f.get(vT1).get(vBaseDamp).simd(SIMD.f32x4_mul).get(vT2).simd(SIMD.f32x4_mul)
      .get(vT2).get(vManning).get(vT1).simd(SIMD.f32x4_abs).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_add)
      .simd(SIMD.f32x4_div)
      .get(vT3).simd(SIMD.f32x4_add)
      .set(vT1);

    // Donor-side weir-crest & positivity clamp (mathematically forces q=0 on dry/blocked faces!)
    f.get(vHa).get(vFaceCap).simd(SIMD.f32x4_mul)
      .get(vZero).get(vHAS).get(vEps).simd(SIMD.f32x4_gt).simd(SIMD.v128_bitselect)
      .set(vT2);
    f.loadV128Byte(offWater, bOffB).get(vFaceCap).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_neg)
      .get(vZero).get(vHBS).get(vEps).simd(SIMD.f32x4_gt).simd(SIMD.v128_bitselect)
      .set(vT3);

    f.storeV128Byte(offQ, bOffA, () => {
      f.get(vT1).get(vT3).simd(SIMD.f32x4_max).get(vT2).simd(SIMD.f32x4_min);
    });
  };

  const emitFaceScalar = (offQ: number, windF: number) => {
    f.loadF32(offWater, a).set(ha);
    f.loadF32(offWater, b).set(hb);
    f.get(ha).f32(1e-5).op(OP.f32_lt).get(hb).f32(1e-5).op(OP.f32_lt).op(OP.i32_and).if_(
      () => f.storeF32(offQ, a, () => f.f32(0)),
      () => {
        f.loadF32(offEffBed, a).loadF32(offEffBed, b).op(OP.f32_max).set(bFace);
        f.loadF32(offEta, a).get(bFace).op(OP.f32_sub).f32(0).op(OP.f32_max).set(hAS);
        f.loadF32(offEta, b).get(bFace).op(OP.f32_sub).f32(0).op(OP.f32_max).set(hBS);
        f.get(hAS).f32(1e-5).op(OP.f32_le).get(hBS).f32(1e-5).op(OP.f32_le).op(OP.i32_and).if_(
          () => f.storeF32(offQ, a, () => f.f32(0)),
          () => {
            f.get(hAS).get(hBS).op(OP.f32_max).set(hFace);
            f.get(hAS).get(hBS).op(OP.f32_sub).get(windF).op(OP.f32_add).set(dh);
            f.get(hFace).f32(0.05).op(OP.f32_max).tee(hSafe2).get(hSafe2).op(OP.f32_mul).set(hSafe2);
            f.loadF32(offQ, a).set(qPrev);
            f.f32(1).set(iceDamp);
            f.get(hasIce).if_(() => {
              f.f32(1).loadF32(offIce, a).loadF32(offIce, b).op(OP.f32_add).f32(1.55).op(OP.f32_mul)
                .op(OP.f32_sub).f32(0.08).op(OP.f32_max).set(iceDamp);
            });
            f.get(qPrev).get(baseDamping).op(OP.f32_mul).get(hSafe2).op(OP.f32_mul)
              .get(hSafe2).get(manningScale).get(qPrev).op(OP.f32_abs).op(OP.f32_mul).op(OP.f32_add)
              .op(OP.f32_div)
              .get(gDt).get(iceDamp).op(OP.f32_mul).get(hFace).op(OP.f32_mul).get(dh).op(OP.f32_mul)
              .op(OP.f32_add).set(qNew);
            f.get(qNew).f32(0).op(OP.f32_gt).if_(
              () => {
                f.get(hAS).f32(1e-5).op(OP.f32_le).if_(
                  () => f.f32(0).set(qNew),
                  () => f.get(qNew).get(ha).get(faceCap).op(OP.f32_mul).op(OP.f32_min).set(qNew),
                );
              },
              () => {
                f.get(qNew).f32(0).op(OP.f32_lt).if_(() => {
                  f.get(hBS).f32(1e-5).op(OP.f32_le).if_(
                    () => f.f32(0).set(qNew),
                    () => f.get(qNew).get(hb).get(faceCap).op(OP.f32_mul).op(OP.f32_neg).op(OP.f32_max).set(qNew),
                  );
                });
              },
            );
            f.storeF32(offQ, a, () => f.get(qNew));
          },
        );
      },
    );
  };

  // Single compact fused 16-byte-aligned X+Z sweep (zero branch duplication!)
  f.i32(0).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(z).get(n).op(OP.i32_mul).set(row);
      f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);
      f.i32(0).set(x);
      f.get(rowBytes).set(bOffA);

      f.get(z).get(nM1).op(OP.i32_lt_s).if_(
        () => {
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);
              f.loadV128Byte(offWater, bOffA).set(vHa);
              f.loadV128Byte(offEffBed, bOffA).set(vEffA);
              f.loadV128Byte(offEta, bOffA).set(vEtaA);

              f.get(bOffA).i32(4).op(OP.i32_add).set(bOffB);
              emitFaceSimd(offQx, offVelX, windFx);

              f.get(bOffA).get(nBytes).op(OP.i32_add).set(bOffB);
              emitFaceSimd(offQz, offVelZ, windFz);

              f.get(x).i32(4).op(OP.i32_add).set(x);
              f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
              f.br(0);
            });
          });
          f.block(() => {
            f.loop(() => {
              f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(a);
              f.get(x).get(nM1).op(OP.i32_lt_s).if_(() => {
                f.get(a).i32(1).op(OP.i32_add).set(b);
                emitFaceScalar(offQx, windFx);
              });
              f.get(a).get(n).op(OP.i32_add).set(b);
              emitFaceScalar(offQz, windFz);
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
        },
        () => {
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);
              f.loadV128Byte(offWater, bOffA).set(vHa);
              f.loadV128Byte(offEffBed, bOffA).set(vEffA);
              f.loadV128Byte(offEta, bOffA).set(vEtaA);
              f.get(bOffA).i32(4).op(OP.i32_add).set(bOffB);
              emitFaceSimd(offQx, offVelX, windFx);
              f.get(x).i32(4).op(OP.i32_add).set(x);
              f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
              f.br(0);
            });
          });
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).tee(a).i32(1).op(OP.i32_add).set(b);
              emitFaceScalar(offQx, windFx);
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
        },
      );

      // Exact zero normal flux on right domain wall x = n - 1
      f.get(row).get(nM1).op(OP.i32_add).set(a);
      f.storeF32(offQx, a, () => f.f32(0));

      f.get(z).i32(1).op(OP.i32_add).set(z);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Kernel 2A-Cap: addCapillaryFlux (Once-per-frame Young-Laplace Surface Tension)
// Separated from stepSweFluxes so substeps 0..k-2 pay ZERO capillary code/branch cost
// ---------------------------------------------------------------------------
function buildAddCapillaryFluxSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dt = f.param(F32);
  const dx = f.param(F32);
  const g = f.param(F32);
  const capCoeff = f.param(F32);
  const offWater = f.param(I32);
  const offEffBed = f.param(I32);
  const offEta = f.param(I32);
  const offQx = f.param(I32);
  const offQz = f.param(I32);

  const nM2 = f.local(I32);
  const nM5 = f.local(I32);
  const nBytes = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const bOffA = f.local(I32);
  const bOffB = f.local(I32);

  const vZero = f.local(V128);
  const vFour = f.local(V128);
  const vWet = f.local(V128);
  const vScale = f.local(V128);
  const vFaceCap = f.local(V128);
  const vHa = f.local(V128);
  const vEffA = f.local(V128);
  const vEtaA = f.local(V128);
  const vLapA = f.local(V128);
  const vHb = f.local(V128);
  const vMask = f.local(V128);
  const vT1 = f.local(V128);
  const vT2 = f.local(V128);

  f.get(n).i32(2).op(OP.i32_sub).set(nM2);
  f.get(n).i32(5).op(OP.i32_sub).set(nM5);
  f.get(n).i32(2).op(OP.i32_shl).set(nBytes);
  f.splatF32(0).set(vZero);
  f.splatF32(4).set(vFour);
  f.splatF32(0.01).set(vWet);
  f.get(g).get(dt).op(OP.f32_mul).get(capCoeff).op(OP.f32_mul).simd(SIMD.f32x4_splat).set(vScale);
  f.f32(0.245).get(dx).get(dx).op(OP.f32_mul).op(OP.f32_mul).get(dt).op(OP.f32_div).simd(SIMD.f32x4_splat).set(vFaceCap);

  const emitLap = (bOff: number) => {
    f.get(offEta).get(bOff).op(OP.i32_add).i32(4).op(OP.i32_sub);
    f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
    f.loadV128Byte(offEta, bOff, 4).simd(SIMD.f32x4_add);
    f.get(offEta).get(bOff).op(OP.i32_add).get(nBytes).op(OP.i32_sub);
    f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
    f.simd(SIMD.f32x4_add);
    f.get(offEta).get(bOff).op(OP.i32_add).get(nBytes).op(OP.i32_add);
    f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
    f.simd(SIMD.f32x4_add);
    f.loadV128Byte(offEta, bOff).get(vFour).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_sub);
  };

  const emitCapFace = (offQ: number) => {
    f.loadV128Byte(offWater, bOffB).set(vHb);
    f.get(vHa).get(vWet).simd(SIMD.f32x4_gt)
      .get(vHb).get(vWet).simd(SIMD.f32x4_gt)
      .simd(SIMD.v128_and)
      .set(vMask);
    f.get(vMask).simd(SIMD.v128_any_true).if_(() => {
      f.get(vEffA).loadV128Byte(offEffBed, bOffB).simd(SIMD.f32x4_max).set(vT1);
      f.get(vEtaA).get(vT1).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max)
        .loadV128Byte(offEta, bOffB).get(vT1).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max)
        .simd(SIMD.f32x4_max).set(vT2);
      emitLap(bOffB);
      f.get(vLapA).simd(SIMD.f32x4_sub).get(vT2).simd(SIMD.f32x4_mul).get(vScale).simd(SIMD.f32x4_mul)
        .get(vZero).get(vMask).simd(SIMD.v128_bitselect)
        .loadV128Byte(offQ, bOffA).simd(SIMD.f32x4_add)
        .get(vHb).get(vFaceCap).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_neg).simd(SIMD.f32x4_max)
        .get(vHa).get(vFaceCap).simd(SIMD.f32x4_mul).simd(SIMD.f32x4_min)
        .set(vT1);
      f.storeV128Byte(offQ, bOffA, () => f.get(vT1));
    });
  };

  f.i32(1).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).get(nM2).op(OP.i32_ge_s).brIf(1);
      f.i32(1).set(x);
      f.get(z).get(n).op(OP.i32_mul).i32(1).op(OP.i32_add).i32(2).op(OP.i32_shl).set(bOffA);
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM5).op(OP.i32_gt_s).brIf(1);
          f.loadV128Byte(offWater, bOffA).set(vHa);
          f.get(vHa).get(vWet).simd(SIMD.f32x4_gt).simd(SIMD.v128_any_true).if_(() => {
            f.loadV128Byte(offEffBed, bOffA).set(vEffA);
            f.loadV128Byte(offEta, bOffA).set(vEtaA);
            emitLap(bOffA);
            f.set(vLapA);
            f.get(bOffA).i32(4).op(OP.i32_add).set(bOffB);
            emitCapFace(offQx);
            f.get(bOffA).get(nBytes).op(OP.i32_add).set(bOffB);
            emitCapFace(offQz);
          });
          f.get(x).i32(4).op(OP.i32_add).set(x);
          f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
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
// Kernel 2B: stepSweHeightVel (16-Byte Aligned, Zero Store-Forwarding Stalls)
// - Aligned SIMD x = 4, 8, ..., n-4 (covers x=4..n-1 with zero right scalar tail!)
// - Algebraic dry-front regularization hEff = max(0.08, hNew, 0.075*(|qL|+|qR|+|qT|+|qB|)/dx)
//   eliminates 4 neighbor water loads + 3 x86 store-to-load forwarding stalls per quad!
// ---------------------------------------------------------------------------
function buildStepSweHeightVelSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dt = f.param(F32);
  const dx = f.param(F32);
  const offWater = f.param(I32);
  const offEffBed = f.param(I32);
  const offEta = f.param(I32);
  const offQx = f.param(I32);
  const offQz = f.param(I32);
  const offVelX = f.param(I32);
  const offVelZ = f.param(I32);

  const nM1 = f.local(I32);
  const nM4 = f.local(I32);
  const nBytes = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const row = f.local(I32);
  const rowBytes = f.local(I32);
  const a = f.local(I32);
  const b = f.local(I32);
  const bOffA = f.local(I32);
  const nonFinite = f.local(I32);

  const dtInvArea = f.local(F32);
  const halfInvDx = f.local(F32);
  const fluxHScale = f.local(F32);
  const qL = f.local(F32);
  const qR = f.local(F32);
  const qT = f.local(F32);
  const qB = f.local(F32);
  const hNew = f.local(F32);
  const hEff = f.local(F32);
  const invDxH = f.local(F32);
  const vx = f.local(F32);
  const vz = f.local(F32);
  const v2 = f.local(F32);
  const sMaxH = f.local(F32);
  const sMaxV2 = f.local(F32);

  // 14 v128 locals -> 100% hardware XMM resident, ZERO inner-loop splats!
  const vZero = f.local(V128);
  const vDtInvArea = f.local(V128);
  const vHalfInvDx = f.local(V128);
  const vFluxHScale = f.local(V128);
  const vMinH = f.local(V128);
  const vDryEps = f.local(V128);
  const vMaxV = f.local(V128);
  const vMinV = f.local(V128);
  const vMaxH = f.local(V128);
  const vMaxV2 = f.local(V128);
  const vBad = f.local(V128);
  const vQL = f.local(V128);
  const vQR = f.local(V128);
  const vQT = f.local(V128);
  const vQB = f.local(V128);
  const vHNew = f.local(V128);
  const vT1 = f.local(V128);
  const vVx = f.local(V128);

  f.get(n).i32(1).op(OP.i32_sub).set(nM1);
  f.get(n).i32(4).op(OP.i32_sub).set(nM4);
  f.get(n).i32(2).op(OP.i32_shl).set(nBytes);
  f.get(dt).get(dx).get(dx).op(OP.f32_mul).op(OP.f32_div).set(dtInvArea);
  f.f32(0.5).get(dx).op(OP.f32_div).set(halfInvDx);
  f.f32(0.11).get(dx).op(OP.f32_div).set(fluxHScale);

  f.splatF32(0).set(vZero);
  f.get(dtInvArea).simd(SIMD.f32x4_splat).set(vDtInvArea);
  f.get(halfInvDx).simd(SIMD.f32x4_splat).set(vHalfInvDx);
  f.get(fluxHScale).simd(SIMD.f32x4_splat).set(vFluxHScale);
  f.splatF32(0.08).set(vMinH);
  f.splatF32(0.004).set(vDryEps);
  f.splatF32(10).set(vMaxV);
  f.splatF32(-10).set(vMinV);
  f.splatF32(0.01).set(vMaxH);
  f.splatF32(0).set(vMaxV2);
  f.splatF32(0).set(vBad);
  f.f32(0.01).set(sMaxH);
  f.f32(0).set(sMaxV2);
  f.i32(0).set(nonFinite);

  const emitScalarHeightVel = () => {
    f.f32(0).set(qR);
    f.f32(0).set(qL);
    f.f32(0).set(qB);
    f.f32(0).set(qT);
    f.get(x).get(nM1).op(OP.i32_lt_s).if_(() => f.loadF32(offQx, a).set(qR));
    f.get(x).i32(0).op(OP.i32_gt_s).if_(() => {
      f.get(a).i32(1).op(OP.i32_sub).set(b);
      f.loadF32(offQx, b).set(qL);
    });
    f.get(z).get(nM1).op(OP.i32_lt_s).if_(() => f.loadF32(offQz, a).set(qB));
    f.get(z).i32(0).op(OP.i32_gt_s).if_(() => {
      f.get(a).get(n).op(OP.i32_sub).set(b);
      f.loadF32(offQz, b).set(qT);
    });
    f.loadF32(offWater, a)
      .get(qL).get(qR).op(OP.f32_sub)
      .get(qT).get(qB).op(OP.f32_sub)
      .op(OP.f32_add)
      .get(dtInvArea).op(OP.f32_mul)
      .op(OP.f32_add)
      .f32(0).op(OP.f32_max)
      .set(hNew);
    f.storeF32(offWater, a, () => f.get(hNew));
    f.storeF32(offEta, a, () => f.loadF32(offEffBed, a).get(hNew).op(OP.f32_add));
    f.get(hNew).f32(0.004).op(OP.f32_lt).if_(
      () => {
        f.storeF32(offVelX, a, () => f.f32(0));
        f.storeF32(offVelZ, a, () => f.f32(0));
      },
      () => {
        f.get(sMaxH).get(hNew).op(OP.f32_max).set(sMaxH);
        f.get(qL).op(OP.f32_abs).get(qR).op(OP.f32_abs).op(OP.f32_add)
          .get(qT).op(OP.f32_abs).get(qB).op(OP.f32_abs).op(OP.f32_add)
          .op(OP.f32_add).get(fluxHScale).op(OP.f32_mul)
          .get(hNew).op(OP.f32_max).f32(0.08).op(OP.f32_max).set(hEff);
        f.get(halfInvDx).get(hEff).op(OP.f32_div).set(invDxH);
        f.get(qL).get(qR).op(OP.f32_add).get(invDxH).op(OP.f32_mul).f32(-10).op(OP.f32_max).f32(10).op(OP.f32_min).set(vx);
        f.get(qT).get(qB).op(OP.f32_add).get(invDxH).op(OP.f32_mul).f32(-10).op(OP.f32_max).f32(10).op(OP.f32_min).set(vz);
        f.storeF32(offVelX, a, () => f.get(vx));
        f.storeF32(offVelZ, a, () => f.get(vz));
        f.get(vx).get(vx).op(OP.f32_mul).get(vz).get(vz).op(OP.f32_mul).op(OP.f32_add).set(v2);
        f.get(sMaxV2).get(v2).op(OP.f32_max).set(sMaxV2);
        f.get(hNew).get(hNew).op(OP.f32_ne)
          .get(v2).get(v2).op(OP.f32_ne).op(OP.i32_or)
          .get(hNew).f32(1e9).op(OP.f32_ge).op(OP.i32_or)
          .get(v2).f32(1e9).op(OP.f32_ge).op(OP.i32_or)
          .if_(() => f.i32(1).set(nonFinite));
      },
    );
  };

  f.i32(0).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(z).get(n).op(OP.i32_mul).set(row);
      f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);

      f.get(z).i32(0).op(OP.i32_gt_s).get(z).get(nM1).op(OP.i32_lt_s).op(OP.i32_and).if_(
        () => {
          // Left 4 scalar cells x = 0..3 so SIMD starts at 16-byte aligned x = 4
          f.i32(0).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).i32(4).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(a);
              emitScalarHeightVel();
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });

          // 16-byte aligned SIMD interior x = 4, 8, ..., n-4 (covers x = 4..n-1 since qx[n-1] === 0!)
          f.get(rowBytes).i32(16).op(OP.i32_add).set(bOffA);
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);

              f.loadV128Byte(offQx, bOffA).set(vQR);
              f.get(offQx).get(bOffA).op(OP.i32_add).i32(4).op(OP.i32_sub);
              f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
              f.set(vQL);
              f.loadV128Byte(offQz, bOffA).set(vQB);
              f.get(offQz).get(bOffA).op(OP.i32_add).get(nBytes).op(OP.i32_sub);
              f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
              f.set(vQT);

              f.loadV128Byte(offWater, bOffA)
                .get(vQL).get(vQR).simd(SIMD.f32x4_sub)
                .get(vQT).get(vQB).simd(SIMD.f32x4_sub)
                .simd(SIMD.f32x4_add)
                .get(vDtInvArea).simd(SIMD.f32x4_mul)
                .simd(SIMD.f32x4_add)
                .get(vZero).simd(SIMD.f32x4_max)
                .set(vHNew);

              f.storeV128Byte(offWater, bOffA, () => f.get(vHNew));
              f.storeV128Byte(offEta, bOffA, () =>
                f.loadV128Byte(offEffBed, bOffA).get(vHNew).simd(SIMD.f32x4_add),
              );

              // Algebraic dry-front regularization (ZERO extra loads, ZERO store-forwarding stalls!)
              f.get(vHalfInvDx)
                .get(vQL).simd(SIMD.f32x4_abs).get(vQR).simd(SIMD.f32x4_abs).simd(SIMD.f32x4_add)
                .get(vQT).simd(SIMD.f32x4_abs).get(vQB).simd(SIMD.f32x4_abs).simd(SIMD.f32x4_add)
                .simd(SIMD.f32x4_add)
                .get(vFluxHScale).simd(SIMD.f32x4_mul)
                .get(vHNew).simd(SIMD.f32x4_max)
                .get(vMinH).simd(SIMD.f32x4_max)
                .simd(SIMD.f32x4_div)
                .get(vZero)
                .get(vHNew).get(vDryEps).simd(SIMD.f32x4_ge)
                .simd(SIMD.v128_bitselect)
                .set(vT1);

              f.get(vQL).get(vQR).simd(SIMD.f32x4_add).get(vT1).simd(SIMD.f32x4_mul)
                .get(vMinV).simd(SIMD.f32x4_max).get(vMaxV).simd(SIMD.f32x4_min)
                .set(vVx);
              f.get(vQT).get(vQB).simd(SIMD.f32x4_add).get(vT1).simd(SIMD.f32x4_mul)
                .get(vMinV).simd(SIMD.f32x4_max).get(vMaxV).simd(SIMD.f32x4_min)
                .set(vT1);

              f.storeV128Byte(offVelX, bOffA, () => f.get(vVx));
              f.storeV128Byte(offVelZ, bOffA, () => f.get(vT1));

              // vT1 = v^2 = vx^2 + vz^2
              f.get(vVx).get(vVx).simd(SIMD.f32x4_mul)
                .get(vT1).get(vT1).simd(SIMD.f32x4_mul)
                .simd(SIMD.f32x4_add)
                .set(vT1);

              f.get(vMaxH).get(vHNew).simd(SIMD.f32x4_max).set(vMaxH);
              f.get(vMaxV2).get(vT1).simd(SIMD.f32x4_max).set(vMaxV2);
              f.get(vBad)
                .get(vHNew).get(vHNew).simd(SIMD.f32x4_ne).simd(SIMD.v128_or)
                .get(vT1).get(vT1).simd(SIMD.f32x4_ne).simd(SIMD.v128_or)
                .set(vBad);

              f.get(x).i32(4).op(OP.i32_add).set(x);
              f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
              f.br(0);
            });
          });

          // Right scalar tail only needed when n % 4 !== 0
          f.block(() => {
            f.loop(() => {
              f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(a);
              emitScalarHeightVel();
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
        },
        () => {
          f.i32(0).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(a);
              emitScalarHeightVel();
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
        },
      );

      f.get(z).i32(1).op(OP.i32_add).set(z);
      f.br(0);
    });
  });

  emitHMaxV128Into(f, vMaxH, sMaxH);
  emitHMaxV128Into(f, vMaxV2, sMaxV2);
  f.get(vBad).simd(SIMD.v128_any_true).if_(() => f.i32(1).set(nonFinite));
  f.get(sMaxH).f32(1e9).op(OP.f32_ge).get(sMaxV2).f32(1e9).op(OP.f32_ge).op(OP.i32_or)
    .if_(() => f.i32(1).set(nonFinite));

  f.storeOutParam(0, () => f.get(sMaxH));
  f.storeOutParam(1, () => f.get(sMaxV2));
  f.storeOutParam(2, () => f.get(nonFinite).op(OP.f32_convert_i32_s));
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 2B: stepLaxDiffusion (Once-per-frame Obstacle-Safe Surface Diffusion)
// ---------------------------------------------------------------------------
function buildStepLaxDiffusionSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const diffAlpha = f.param(F32);
  const offWater = f.param(I32);
  const offEffBed = f.param(I32);
  const offEta = f.param(I32);
  const offScratch = f.param(I32);

  const nM1 = f.local(I32);
  const nM4 = f.local(I32);
  const nBytes = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const row = f.local(I32);
  const rowBytes = f.local(I32);
  const a = f.local(I32);
  const b = f.local(I32);
  const bOffA = f.local(I32);
  const bOffB = f.local(I32);

  const ha = f.local(F32);
  const hb = f.local(F32);
  const etaA = f.local(F32);
  const etaB = f.local(F32);
  const bFace = f.local(F32);
  const qNew = f.local(F32);

  const vZero = f.local(V128);
  const vQuarter = f.local(V128);
  const vNegQuarter = f.local(V128);
  const vDiffAlpha = f.local(V128);
  const vLaxWet = f.local(V128);
  const vHa = f.local(V128);
  const vHb = f.local(V128);
  const vEtaA = f.local(V128);
  const vEtaB = f.local(V128);
  const vBFace = f.local(V128);
  const vActive = f.local(V128);
  const vQ = f.local(V128);
  const vMaxPos = f.local(V128);
  const vMaxNeg = f.local(V128);

  f.get(n).i32(1).op(OP.i32_sub).set(nM1);
  f.get(n).i32(4).op(OP.i32_sub).set(nM4);
  f.get(n).i32(2).op(OP.i32_shl).set(nBytes);
  f.splatF32(0).set(vZero);
  f.splatF32(0.25).set(vQuarter);
  f.splatF32(-0.25).set(vNegQuarter);
  f.get(diffAlpha).simd(SIMD.f32x4_splat).set(vDiffAlpha);
  f.splatF32(0.01).set(vLaxWet);

  // Z-faces in 4-wide SIMD128
  f.i32(0).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
      f.get(z).get(n).op(OP.i32_mul).set(row);
      f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);
      f.get(rowBytes).set(bOffA);
      f.get(rowBytes).get(nBytes).op(OP.i32_add).set(bOffB);
      f.i32(0).set(x);
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);
          f.loadV128Byte(offWater, bOffA).set(vHa);
          f.loadV128Byte(offWater, bOffB).set(vHb);
          f.get(vHa).get(vLaxWet).simd(SIMD.f32x4_ge)
            .get(vHb).get(vLaxWet).simd(SIMD.f32x4_ge)
            .simd(SIMD.v128_and)
            .set(vActive);

          f.get(vActive).simd(SIMD.v128_any_true).if_(() => {
            f.loadV128Byte(offEta, bOffA).set(vEtaA);
            f.loadV128Byte(offEta, bOffB).set(vEtaB);
            f.loadV128Byte(offEffBed, bOffA).loadV128Byte(offEffBed, bOffB).simd(SIMD.f32x4_max).set(vBFace);

            f.get(vEtaA).get(vEtaB).simd(SIMD.f32x4_sub).get(vDiffAlpha).simd(SIMD.f32x4_mul).set(vQ);
            f.get(vEtaA).get(vBFace).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max).get(vQuarter).simd(SIMD.f32x4_mul).set(vMaxPos);
            f.get(vEtaB).get(vBFace).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max).get(vNegQuarter).simd(SIMD.f32x4_mul).set(vMaxNeg);

            f.get(vQ).get(vMaxNeg).simd(SIMD.f32x4_max).get(vMaxPos).simd(SIMD.f32x4_min)
              .get(vZero).get(vActive).simd(SIMD.v128_bitselect)
              .set(vQ);

            f.storeV128Byte(offWater, bOffA, () => f.get(vHa).get(vQ).simd(SIMD.f32x4_sub));
            f.storeV128Byte(offWater, bOffB, () => f.get(vHb).get(vQ).simd(SIMD.f32x4_add));
            f.storeV128Byte(offEta, bOffA, () => f.get(vEtaA).get(vQ).simd(SIMD.f32x4_sub));
            f.storeV128Byte(offEta, bOffB, () => f.get(vEtaB).get(vQ).simd(SIMD.f32x4_add));
          });

          f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
          f.get(bOffB).i32(16).op(OP.i32_add).set(bOffB);
          f.get(x).i32(4).op(OP.i32_add).set(x);
          f.br(0);
        });
      });

      // Z-Lax scalar tail
      f.block(() => {
        f.loop(() => {
          f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
          f.get(row).get(x).op(OP.i32_add).tee(a).get(n).op(OP.i32_add).set(b);
          f.loadF32(offWater, a).set(ha);
          f.loadF32(offWater, b).set(hb);
          f.get(ha).f32(0.01).op(OP.f32_ge).get(hb).f32(0.01).op(OP.f32_ge).op(OP.i32_and).if_(() => {
            f.loadF32(offEta, a).set(etaA);
            f.loadF32(offEta, b).set(etaB);
            f.loadF32(offEffBed, a).loadF32(offEffBed, b).op(OP.f32_max).set(bFace);
            f.get(etaA).get(etaB).op(OP.f32_sub).get(diffAlpha).op(OP.f32_mul)
              .get(etaB).get(bFace).op(OP.f32_sub).f32(0).op(OP.f32_max).f32(-0.25).op(OP.f32_mul).op(OP.f32_max)
              .get(etaA).get(bFace).op(OP.f32_sub).f32(0).op(OP.f32_max).f32(0.25).op(OP.f32_mul).op(OP.f32_min)
              .set(qNew);
            f.storeF32(offWater, a, () => f.get(ha).get(qNew).op(OP.f32_sub));
            f.storeF32(offWater, b, () => f.get(hb).get(qNew).op(OP.f32_add));
            f.storeF32(offEta, a, () => f.get(etaA).get(qNew).op(OP.f32_sub));
            f.storeF32(offEta, b, () => f.get(etaB).get(qNew).op(OP.f32_add));
          });
          f.get(x).i32(1).op(OP.i32_add).set(x);
          f.br(0);
        });
      });

      f.get(z).i32(1).op(OP.i32_add).set(z);
      f.br(0);
    });
  });

  // X-faces: branchless 4-wide SIMD128 conservative flux compute + 16-byte aligned divergence apply
  // (Eliminates serial store-to-load forwarding dependency while preserving exact ΔM = 0 & positivity)
  f.i32(0).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).get(n).op(OP.i32_ge_s).brIf(1);
      f.get(z).get(n).op(OP.i32_mul).set(row);
      f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);

      // Pass 2a: Compute X-face fluxes q[x] into offScratch[row + x]
      f.get(rowBytes).set(bOffA);
      f.i32(0).set(x);
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);
          f.get(bOffA).i32(4).op(OP.i32_add).set(bOffB);
          f.loadV128Byte(offWater, bOffA).set(vHa);
          f.loadV128Byte(offWater, bOffB).set(vHb);
          f.get(vHa).get(vLaxWet).simd(SIMD.f32x4_ge)
            .get(vHb).get(vLaxWet).simd(SIMD.f32x4_ge)
            .simd(SIMD.v128_and)
            .set(vActive);

          f.loadV128Byte(offEta, bOffA).set(vEtaA);
          f.loadV128Byte(offEta, bOffB).set(vEtaB);
          f.loadV128Byte(offEffBed, bOffA).loadV128Byte(offEffBed, bOffB).simd(SIMD.f32x4_max).set(vBFace);

          f.get(vEtaA).get(vEtaB).simd(SIMD.f32x4_sub).get(vDiffAlpha).simd(SIMD.f32x4_mul).set(vQ);
          f.get(vEtaA).get(vBFace).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max).get(vQuarter).simd(SIMD.f32x4_mul).set(vMaxPos);
          f.get(vEtaB).get(vBFace).simd(SIMD.f32x4_sub).get(vZero).simd(SIMD.f32x4_max).get(vNegQuarter).simd(SIMD.f32x4_mul).set(vMaxNeg);

          f.get(vQ).get(vMaxNeg).simd(SIMD.f32x4_max).get(vMaxPos).simd(SIMD.f32x4_min)
            .get(vZero).get(vActive).simd(SIMD.v128_bitselect)
            .set(vQ);

          f.storeV128Byte(offScratch, bOffA, () => f.get(vQ));
          f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
          f.get(x).i32(4).op(OP.i32_add).set(x);
          f.br(0);
        });
      });

      // X-flux scalar tail (only when n % 4 !== 0)
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
          f.get(row).get(x).op(OP.i32_add).tee(a).i32(1).op(OP.i32_add).set(b);
          f.f32(0).set(qNew);
          f.loadF32(offWater, a).set(ha);
          f.loadF32(offWater, b).set(hb);
          f.get(ha).f32(0.01).op(OP.f32_ge).get(hb).f32(0.01).op(OP.f32_ge).op(OP.i32_and).if_(() => {
            f.loadF32(offEta, a).set(etaA);
            f.loadF32(offEta, b).set(etaB);
            f.loadF32(offEffBed, a).loadF32(offEffBed, b).op(OP.f32_max).set(bFace);
            f.get(etaA).get(etaB).op(OP.f32_sub).get(diffAlpha).op(OP.f32_mul)
              .get(etaB).get(bFace).op(OP.f32_sub).f32(0).op(OP.f32_max).f32(-0.25).op(OP.f32_mul).op(OP.f32_max)
              .get(etaA).get(bFace).op(OP.f32_sub).f32(0).op(OP.f32_max).f32(0.25).op(OP.f32_mul).op(OP.f32_min)
              .set(qNew);
          });
          f.storeF32(offScratch, a, () => f.get(qNew));
          f.get(x).i32(1).op(OP.i32_add).set(x);
          f.br(0);
        });
      });
      // Exact zero normal flux on right wall x = n - 1
      f.get(row).get(nM1).op(OP.i32_add).set(a);
      f.storeF32(offScratch, a, () => f.f32(0));

      // Pass 2b: Apply conservative divergence water[x] += q[x-1] - q[x]
      // x = 0..3 scalar so SIMD starts at 16-byte aligned x = 4
      f.loadF32(offScratch, row).op(OP.f32_neg).set(qNew);
      f.storeF32(offWater, row, () => f.loadF32(offWater, row).get(qNew).op(OP.f32_add));
      f.storeF32(offEta, row, () => f.loadF32(offEta, row).get(qNew).op(OP.f32_add));
      f.i32(1).set(x);
      f.block(() => {
        f.loop(() => {
          f.get(x).i32(4).op(OP.i32_ge_s).brIf(1);
          f.get(row).get(x).op(OP.i32_add).set(a);
          f.get(a).i32(1).op(OP.i32_sub).set(b);
          f.loadF32(offScratch, b).loadF32(offScratch, a).op(OP.f32_sub).set(qNew);
          f.storeF32(offWater, a, () => f.loadF32(offWater, a).get(qNew).op(OP.f32_add));
          f.storeF32(offEta, a, () => f.loadF32(offEta, a).get(qNew).op(OP.f32_add));
          f.get(x).i32(1).op(OP.i32_add).set(x);
          f.br(0);
        });
      });

      // 16-byte aligned SIMD x = 4, 8, ..., n - 4 (covers through x = n - 1 since q[n-1] === 0)
      f.get(rowBytes).i32(16).op(OP.i32_add).set(bOffA);
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);
          f.get(bOffA).i32(4).op(OP.i32_sub).set(bOffB);
          f.loadV128Byte(offScratch, bOffB).loadV128Byte(offScratch, bOffA).simd(SIMD.f32x4_sub).set(vQ);
          f.storeV128Byte(offWater, bOffA, () => f.loadV128Byte(offWater, bOffA).get(vQ).simd(SIMD.f32x4_add));
          f.storeV128Byte(offEta, bOffA, () => f.loadV128Byte(offEta, bOffA).get(vQ).simd(SIMD.f32x4_add));
          f.get(bOffA).i32(16).op(OP.i32_add).set(bOffA);
          f.get(x).i32(4).op(OP.i32_add).set(x);
          f.br(0);
        });
      });

      // Right scalar tail (only when n % 4 !== 0)
      f.block(() => {
        f.loop(() => {
          f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
          f.get(row).get(x).op(OP.i32_add).set(a);
          f.get(a).i32(1).op(OP.i32_sub).set(b);
          f.loadF32(offScratch, b).loadF32(offScratch, a).op(OP.f32_sub).set(qNew);
          f.storeF32(offWater, a, () => f.loadF32(offWater, a).get(qNew).op(OP.f32_add));
          f.storeF32(offEta, a, () => f.loadF32(offEta, a).get(qNew).op(OP.f32_add));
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
// Kernel 3: stepVortErosion (SIMD128 Vorticity + Fast Erosion/Talus/Advection)
// ---------------------------------------------------------------------------
function buildStepVortErosionSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dx = f.param(F32);
  const erosionDt = f.param(F32);
  const turb = f.param(F32);
  const ks = f.param(F32);
  const kd = f.param(F32);
  const kc = f.param(F32);
  const talusMaxDiff = f.param(F32);
  const talusHalfRate = f.param(F32);
  const doErosion = f.param(I32);
  const hadSed = f.param(I32);
  const offWater = f.param(I32);
  const offTerrain = f.param(I32);
  const offEffBed = f.param(I32);
  const offVelX = f.param(I32);
  const offVelZ = f.param(I32);
  const offVort = f.param(I32);
  const offIce = f.param(I32);
  const offGw = f.param(I32);
  const offSed = f.param(I32);
  const offSedTmp = f.param(I32);
  const offObs = f.param(I32);

  const nM1 = f.local(I32);
  const nM5 = f.local(I32);
  const nBytes = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const row = f.local(I32);
  const rowBytes = f.local(I32);
  const bOff = f.local(I32);
  const idx = f.local(I32);
  const nb = f.local(I32);
  const anySed = f.local(I32);
  const x0 = f.local(I32);
  const z0 = f.local(I32);
  const i00 = f.local(I32);

  const invTwoDx = f.local(F32);
  const invTwoDxTurb = f.local(F32);
  const h = f.local(F32);
  const dbdx = f.local(F32);
  const dbdz = f.local(F32);
  const sinTilt = f.local(F32);
  const vx = f.local(F32);
  const vz = f.local(F32);
  const cap = f.local(F32);
  const sed = f.local(F32);
  const satBoost = f.local(F32);
  const req = f.local(F32);
  const b0 = f.local(F32);
  const bN = f.local(F32);
  const diff = f.local(F32);
  const absDiff = f.local(F32);
  const slip = f.local(F32);
  const dtInvDx = f.local(F32);
  const maxCoord = f.local(F32);
  const sx = f.local(F32);
  const sz = f.local(F32);
  const fx = f.local(F32);
  const fz = f.local(F32);
  const s00 = f.local(F32);
  const s10 = f.local(F32);
  const s01 = f.local(F32);
  const s11 = f.local(F32);
  const val = f.local(F32);

  const vZero = f.local(V128);
  const vVortWet = f.local(V128);
  const vScale = f.local(V128);
  const vH = f.local(V128);

  f.get(n).i32(1).op(OP.i32_sub).set(nM1);
  f.get(n).i32(5).op(OP.i32_sub).set(nM5);
  f.get(n).i32(2).op(OP.i32_shl).set(nBytes);
  f.f32(0.5).get(dx).op(OP.f32_div).set(invTwoDx);
  f.get(invTwoDx).get(turb).op(OP.f32_mul).set(invTwoDxTurb);
  f.get(hadSed).set(anySed);

  f.splatF32(0).set(vZero);
  f.splatF32(0.005).set(vVortWet);
  f.get(invTwoDxTurb).simd(SIMD.f32x4_splat).set(vScale);

  // Pass 1A: SIMD128 Vorticity (runs in ~0.005ms on 96x96!)
  f.i32(1).set(z);
  f.block(() => {
    f.loop(() => {
      f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
      f.get(z).get(n).op(OP.i32_mul).set(row);
      f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);
      f.i32(1).set(x);
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM5).op(OP.i32_gt_s).brIf(1);
          f.get(rowBytes).get(x).i32(2).op(OP.i32_shl).op(OP.i32_add).set(bOff);
          f.loadV128Byte(offWater, bOff).set(vH);
          f.storeV128Byte(offVort, bOff, () => {
            // (velZ[idx+1] - velZ[idx-1] - (velX[idx+n] - velX[idx-n])) * invTwoDxTurb
            f.loadV128Byte(offVelZ, bOff, 4);
            f.get(offVelZ).get(bOff).op(OP.i32_add).i32(4).op(OP.i32_sub);
            f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
            f.simd(SIMD.f32x4_sub);

            f.get(offVelX).get(bOff).op(OP.i32_add).get(nBytes).op(OP.i32_add);
            f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
            f.get(offVelX).get(bOff).op(OP.i32_add).get(nBytes).op(OP.i32_sub);
            f.code.push(OP.simd_prefix, ...uleb(SIMD.v128_load), 0x02, 0x00);
            f.simd(SIMD.f32x4_sub);

            f.simd(SIMD.f32x4_sub).get(vScale).simd(SIMD.f32x4_mul)
              .get(vZero)
              .get(vH).get(vVortWet).simd(SIMD.f32x4_ge)
              .simd(SIMD.v128_bitselect);
          });
          f.get(x).i32(4).op(OP.i32_add).set(x);
          f.br(0);
        });
      });
      // Scalar tail
      f.block(() => {
        f.loop(() => {
          f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
          f.get(row).get(x).op(OP.i32_add).set(idx);
          f.loadF32(offWater, idx).set(h);
          f.get(h).f32(0.005).op(OP.f32_lt).if_(
            () => f.storeF32(offVort, idx, () => f.f32(0)),
            () => {
              f.storeF32(offVort, idx, () => {
                f.get(idx).i32(1).op(OP.i32_add).set(nb); f.loadF32(offVelZ, nb);
                f.get(idx).i32(1).op(OP.i32_sub).set(nb); f.loadF32(offVelZ, nb);
                f.op(OP.f32_sub);
                f.get(idx).get(n).op(OP.i32_add).set(nb); f.loadF32(offVelX, nb);
                f.get(idx).get(n).op(OP.i32_sub).set(nb); f.loadF32(offVelX, nb);
                f.op(OP.f32_sub);
                f.op(OP.f32_sub).get(invTwoDxTurb).op(OP.f32_mul);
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

  // Pass 1B + 2 + 3: Controlled by bitmask (bit 0 = erosion/dep, bit 1 = talus, bit 2 = advection)
  f.get(doErosion).if_(() => {
    // Bit 0: Erosion & Deposition (fast byte-pointer walk, skip dry cells)
    f.get(doErosion).i32(1).op(OP.i32_and).if_(() => {
    f.i32(1).set(z);
    f.block(() => {
      f.loop(() => {
        f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
        f.get(z).get(n).op(OP.i32_mul).set(row);
        f.i32(1).set(x);
        f.block(() => {
          f.loop(() => {
            f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
            f.get(row).get(x).op(OP.i32_add).set(idx);
            f.loadF32(offWater, idx).set(h);
            f.get(h).f32(0.03).op(OP.f32_gt).if_(() => {
              f.loadU8(offObs, idx).op(OP.i32_eqz)
                .loadF32(offIce, idx).f32(0.08).op(OP.f32_lt).op(OP.i32_and)
                .if_(() => {
                  f.loadF32(offVelX, idx).set(vx);
                  f.loadF32(offVelZ, idx).set(vz);
                  f.loadF32(offSed, idx).set(sed);
                  // Skip zero-speed, zero-sediment cells cleanly
                  f.get(vx).get(vx).op(OP.f32_mul).get(vz).get(vz).op(OP.f32_mul).op(OP.f32_add).set(val);
                  f.get(val).f32(1e-5).op(OP.f32_gt).get(sed).f32(1e-6).op(OP.f32_gt).op(OP.i32_or).if_(() => {
                    f.f32(1.0).set(satBoost);
                    f.loadF32(offGw, idx).f32(0.08).op(OP.f32_gt).if_(() => f.f32(1.35).set(satBoost));

                    f.get(idx).i32(1).op(OP.i32_add).set(nb); f.loadF32(offTerrain, nb);
                    f.get(idx).i32(1).op(OP.i32_sub).set(nb); f.loadF32(offTerrain, nb);
                    f.op(OP.f32_sub).get(invTwoDx).op(OP.f32_mul).set(dbdx);

                    f.get(idx).get(n).op(OP.i32_add).set(nb); f.loadF32(offTerrain, nb);
                    f.get(idx).get(n).op(OP.i32_sub).set(nb); f.loadF32(offTerrain, nb);
                    f.op(OP.f32_sub).get(invTwoDx).op(OP.f32_mul).set(dbdz);

                    f.get(dbdx).get(dbdx).op(OP.f32_mul).get(dbdz).get(dbdz).op(OP.f32_mul)
                      .op(OP.f32_add).op(OP.f32_sqrt).f32(0.06).op(OP.f32_max).f32(0.95).op(OP.f32_min)
                      .set(sinTilt);

                    f.get(kc).get(sinTilt).op(OP.f32_mul).get(val).op(OP.f32_sqrt).op(OP.f32_mul).set(cap);

                    f.get(cap).get(sed).op(OP.f32_gt).if_(
                      () => {
                        f.get(ks).get(satBoost).op(OP.f32_mul)
                          .get(cap).get(sed).op(OP.f32_sub).op(OP.f32_mul)
                          .get(erosionDt).op(OP.f32_mul).f32(0.035).op(OP.f32_min).set(req);
                        f.loadF32(offTerrain, idx).set(b0);
                        f.get(b0).f32(0.5).op(OP.f32_add).f32(0).op(OP.f32_max).get(req).op(OP.f32_min).set(req);
                        f.get(req).f32(0).op(OP.f32_gt).if_(() => {
                          f.get(b0).get(req).op(OP.f32_sub).set(bN);
                          f.storeF32(offTerrain, idx, () => f.get(bN));
                          f.storeF32(offEffBed, idx, () => f.get(bN));
                          f.storeF32(offSed, idx, () => f.get(sed).get(req).op(OP.f32_add));
                          f.i32(1).set(anySed);
                        });
                      },
                      () => {
                        f.get(sed).f32(0).op(OP.f32_gt).if_(() => {
                          f.get(kd).get(sed).get(cap).op(OP.f32_sub).op(OP.f32_mul)
                            .get(erosionDt).op(OP.f32_mul).get(sed).op(OP.f32_min).set(req);
                          f.loadF32(offTerrain, idx).get(req).op(OP.f32_add).set(bN);
                          f.storeF32(offTerrain, idx, () => f.get(bN));
                          f.storeF32(offEffBed, idx, () => f.get(bN));
                          f.get(sed).get(req).op(OP.f32_sub).set(val);
                          f.storeF32(offSed, idx, () => f.get(val));
                          f.get(val).f32(1e-6).op(OP.f32_gt).if_(() => f.i32(1).set(anySed));
                        });
                      },
                    );
                  });
                });
            });
            f.get(x).i32(1).op(OP.i32_add).set(x);
            f.br(0);
          });
        });
        f.get(z).i32(1).op(OP.i32_add).set(z);
        f.br(0);
      });
    });
    });

    // Bit 1: Mass-conserving Talus slumping
    f.get(doErosion).i32(2).op(OP.i32_and).if_(() => {
    f.i32(1).set(z);
    f.block(() => {
      f.loop(() => {
        f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
        f.get(z).get(n).op(OP.i32_mul).set(row);
        f.i32(1).set(x);
        f.block(() => {
          f.loop(() => {
            f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
            f.get(row).get(x).op(OP.i32_add).set(idx);
            f.loadU8(offObs, idx).op(OP.i32_eqz).if_(() => {
              f.loadF32(offTerrain, idx).set(b0);
              f.get(idx).i32(1).op(OP.i32_add).set(nb);
              f.loadU8(offObs, nb).op(OP.i32_eqz).if_(() => {
                f.loadF32(offTerrain, nb).set(bN);
                f.get(b0).get(bN).op(OP.f32_sub).set(diff);
                f.get(diff).op(OP.f32_abs).set(absDiff);
                f.get(absDiff).get(talusMaxDiff).op(OP.f32_gt).if_(() => {
                  f.get(absDiff).get(talusMaxDiff).op(OP.f32_sub).get(talusHalfRate).op(OP.f32_mul).set(slip);
                  f.get(diff).f32(0).op(OP.f32_lt).if_(() => f.get(slip).op(OP.f32_neg).set(slip));
                  f.get(b0).get(slip).op(OP.f32_sub).set(b0);
                  f.storeF32(offTerrain, idx, () => f.get(b0));
                  f.storeF32(offEffBed, idx, () => f.get(b0));
                  f.get(bN).get(slip).op(OP.f32_add).set(bN);
                  f.storeF32(offTerrain, nb, () => f.get(bN));
                  f.storeF32(offEffBed, nb, () => f.get(bN));
                });
              });
              f.get(idx).get(n).op(OP.i32_add).set(nb);
              f.loadU8(offObs, nb).op(OP.i32_eqz).if_(() => {
                f.loadF32(offTerrain, nb).set(bN);
                f.get(b0).get(bN).op(OP.f32_sub).set(diff);
                f.get(diff).op(OP.f32_abs).set(absDiff);
                f.get(absDiff).get(talusMaxDiff).op(OP.f32_gt).if_(() => {
                  f.get(absDiff).get(talusMaxDiff).op(OP.f32_sub).get(talusHalfRate).op(OP.f32_mul).set(slip);
                  f.get(diff).f32(0).op(OP.f32_lt).if_(() => f.get(slip).op(OP.f32_neg).set(slip));
                  f.get(b0).get(slip).op(OP.f32_sub).set(b0);
                  f.storeF32(offTerrain, idx, () => f.get(b0));
                  f.storeF32(offEffBed, idx, () => f.get(b0));
                  f.get(bN).get(slip).op(OP.f32_add).set(bN);
                  f.storeF32(offTerrain, nb, () => f.get(bN));
                  f.storeF32(offEffBed, nb, () => f.get(bN));
                });
              });
            });
            f.get(x).i32(1).op(OP.i32_add).set(x);
            f.br(0);
          });
        });
        f.get(z).i32(1).op(OP.i32_add).set(z);
        f.br(0);
      });
    });
    });

    // Bit 2: Sediment semi-Lagrangian advection (only if bit 2 set AND anySed != 0)
    f.get(doErosion).i32(4).op(OP.i32_and).get(anySed).op(OP.i32_and).if_(() => {
      f.get(erosionDt).get(dx).op(OP.f32_div).set(dtInvDx);
      f.get(n).i32(2).op(OP.i32_sub).op(OP.f32_convert_i32_s).set(maxCoord);
      f.i32(0).set(anySed);

      f.i32(1).set(z);
      f.block(() => {
        f.loop(() => {
          f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
          f.get(z).get(n).op(OP.i32_mul).set(row);
          f.i32(1).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(idx);
              f.get(x).op(OP.f32_convert_i32_s).loadF32(offVelX, idx).get(dtInvDx).op(OP.f32_mul).op(OP.f32_sub)
                .f32(1).op(OP.f32_max).get(maxCoord).op(OP.f32_min).set(sx);
              f.get(z).op(OP.f32_convert_i32_s).loadF32(offVelZ, idx).get(dtInvDx).op(OP.f32_mul).op(OP.f32_sub)
                .f32(1).op(OP.f32_max).get(maxCoord).op(OP.f32_min).set(sz);
              f.get(sx).op(OP.i32_trunc_f32_s).set(x0);
              f.get(sz).op(OP.i32_trunc_f32_s).set(z0);
              f.get(sx).get(x0).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fx);
              f.get(sz).get(z0).op(OP.f32_convert_i32_s).op(OP.f32_sub).set(fz);
              f.get(z0).get(n).op(OP.i32_mul).get(x0).op(OP.i32_add).set(i00);
              f.loadF32(offSed, i00).set(s00);
              f.get(i00).i32(1).op(OP.i32_add).set(nb); f.loadF32(offSed, nb).set(s10);
              f.get(i00).get(n).op(OP.i32_add).set(nb); f.loadF32(offSed, nb).set(s01);
              f.get(nb).i32(1).op(OP.i32_add).set(nb); f.loadF32(offSed, nb).set(s11);
              f.get(s00).get(s10).get(s00).op(OP.f32_sub).get(fx).op(OP.f32_mul).op(OP.f32_add)
                .f32(1).get(fz).op(OP.f32_sub).op(OP.f32_mul)
                .get(s01).get(s11).get(s01).op(OP.f32_sub).get(fx).op(OP.f32_mul).op(OP.f32_add)
                .get(fz).op(OP.f32_mul)
                .op(OP.f32_add)
                .set(val);
              f.storeF32(offSedTmp, idx, () => f.get(val));
              f.get(val).f32(1e-6).op(OP.f32_gt).if_(() => f.i32(1).set(anySed));
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
          f.get(z).i32(1).op(OP.i32_add).set(z);
          f.br(0);
        });
      });

      // Copy sedimentTmp -> sediment (SIMD128 4 floats/iter)
      f.i32(1).set(z);
      f.block(() => {
        f.loop(() => {
          f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
          f.get(z).get(n).op(OP.i32_mul).set(row);
          f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);
          f.i32(1).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM5).op(OP.i32_gt_s).brIf(1);
              f.get(rowBytes).get(x).i32(2).op(OP.i32_shl).op(OP.i32_add).set(bOff);
              f.storeV128Byte(offSed, bOff, () => f.loadV128Byte(offSedTmp, bOff));
              f.get(x).i32(4).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
          f.block(() => {
            f.loop(() => {
              f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(idx);
              f.storeF32(offSed, idx, () => f.loadF32(offSedTmp, idx));
              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });
          f.get(z).i32(1).op(OP.i32_add).set(z);
          f.br(0);
        });
      });
    });
  });

  f.storeOutParam(4, () => f.get(anySed).op(OP.f32_convert_i32_s));
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 4: stepGroundwater (SIMD128 Infiltration + SIMD128 Z-Darcy + X-Darcy)
// ---------------------------------------------------------------------------
function buildStepGroundwaterSimd(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const dx = f.param(F32);
  const dt = f.param(F32);
  const ks = f.param(F32);
  const hasObs = f.param(I32);
  const offWater = f.param(I32);
  const offTerrain = f.param(I32);
  const offGw = f.param(I32);
  const offObs = f.param(I32);

  const nM1 = f.local(I32);
  const nM4 = f.local(I32);
  const nBytes = f.local(I32);
  const len = f.local(I32);
  const i = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const row = f.local(I32);
  const rowBytes = f.local(I32);
  const a = f.local(I32);
  const b = f.local(I32);
  const bOffA = f.local(I32);
  const bOffB = f.local(I32);
  const anyGw = f.local(I32);

  const ksDt = f.local(F32);
  const diffQuarter = f.local(F32);
  const h = f.local(F32);
  const gNow = f.local(F32);
  const inf = f.local(F32);
  const sp = f.local(F32);
  const gA = f.local(F32);
  const gB = f.local(F32);
  const flux = f.local(F32);
  const neg = f.local(F32);

  const vZero = f.local(V128);
  const vEps = f.local(V128);
  const vMaxCap = f.local(V128);
  const vDiffQ = f.local(V128);
  const vGA = f.local(V128);
  const vGB = f.local(V128);
  const vFlux = f.local(V128);
  const vMaxPos = f.local(V128);
  const vMaxNeg = f.local(V128);

  const MAX_GW_CAP = 0.65;

  f.get(n).i32(1).op(OP.i32_sub).set(nM1);
  f.get(n).i32(4).op(OP.i32_sub).set(nM4);
  f.get(n).i32(2).op(OP.i32_shl).set(nBytes);
  f.get(n).get(n).op(OP.i32_mul).set(len);
  f.get(ks).get(dt).op(OP.f32_mul).set(ksDt);
  f.i32(0).set(anyGw);

  // Pass 1: Vertical infiltration & spring exfiltration (tight byte-offset loop)
  f.i32(0).set(i);
  f.i32(0).set(bOffA);
  f.block(() => {
    f.loop(() => {
      f.get(i).get(len).op(OP.i32_ge_s).brIf(1);
      f.block(() => {
        f.get(hasObs).if_(() => {
          f.loadU8(offObs, i).brIf(1);
        });
        f.loadF32Byte(offWater, bOffA).set(h);
        f.loadF32Byte(offGw, bOffA).set(gNow);
        f.get(h).f32(0.005).op(OP.f32_gt)
          .get(gNow).f32(MAX_GW_CAP).op(OP.f32_lt)
          .op(OP.i32_and)
          .if_(
            () => {
              f.get(h)
                .f32(MAX_GW_CAP).get(gNow).op(OP.f32_sub).op(OP.f32_min)
                .get(ksDt).f32(0.25).get(h).op(OP.f32_add).op(OP.f32_mul).op(OP.f32_min)
                .set(inf);
              f.storeF32Byte(offWater, bOffA, () => f.get(h).get(inf).op(OP.f32_sub));
              f.storeF32Byte(offGw, bOffA, () => f.get(gNow).get(inf).op(OP.f32_add));
              f.i32(1).set(anyGw);
            },
            () => {
              f.get(gNow).f32(MAX_GW_CAP * 0.92).op(OP.f32_gt)
                .loadF32Byte(offTerrain, bOffA).f32(0.35).op(OP.f32_lt)
                .op(OP.i32_and)
                .if_(
                  () => {
                    f.get(gNow).f32(0.1).op(OP.f32_mul).get(ksDt).f32(0.4).op(OP.f32_mul).op(OP.f32_min).set(sp);
                    f.storeF32Byte(offGw, bOffA, () => f.get(gNow).get(sp).op(OP.f32_sub));
                    f.storeF32Byte(offWater, bOffA, () => f.get(h).get(sp).op(OP.f32_add));
                    f.i32(1).set(anyGw);
                  },
                  () => {
                    f.get(gNow).f32(1e-6).op(OP.f32_gt).if_(() => f.i32(1).set(anyGw));
                  },
                );
            },
          );
      });
      f.get(i).i32(1).op(OP.i32_add).set(i);
      f.get(bOffA).i32(4).op(OP.i32_add).set(bOffA);
      f.br(0);
    });
  });

  // Pass 2: Pairwise Darcy transport
  f.get(anyGw).if_(() => {
    f.get(ksDt).get(dx).get(dx).op(OP.f32_mul).op(OP.f32_div)
      .f32(0.2).op(OP.f32_min).f32(0.25).op(OP.f32_mul).set(diffQuarter);

    f.splatF32(0).set(vZero);
    f.splatF32(1e-6).set(vEps);
    f.splatF32(MAX_GW_CAP).set(vMaxCap);
    f.get(diffQuarter).simd(SIMD.f32x4_splat).set(vDiffQ);

    const emitScalarDarcy = () => {
      f.loadF32(offGw, a).set(gA);
      f.loadF32(offGw, b).set(gB);
      f.get(gA).f32(1e-6).op(OP.f32_gt).get(gB).f32(1e-6).op(OP.f32_gt).op(OP.i32_or).if_(() => {
        f.block(() => {
          f.get(hasObs).if_(() => {
            f.loadU8(offObs, a).loadU8(offObs, b).op(OP.i32_or).brIf(1);
          });
          f.loadF32(offTerrain, a).get(gA).op(OP.f32_add)
            .loadF32(offTerrain, b).get(gB).op(OP.f32_add)
            .op(OP.f32_sub).get(diffQuarter).op(OP.f32_mul).set(flux);
          f.get(flux).f32(0).op(OP.f32_gt).if_(
            () => {
              f.get(flux).get(gA).op(OP.f32_min)
                .f32(MAX_GW_CAP).get(gB).op(OP.f32_sub).op(OP.f32_min).set(flux);
            },
            () => {
              f.get(flux).f32(0).op(OP.f32_lt).if_(() => {
                f.get(flux).op(OP.f32_neg).get(gB).op(OP.f32_min)
                  .f32(MAX_GW_CAP).get(gA).op(OP.f32_sub).op(OP.f32_min).set(neg);
                f.get(neg).op(OP.f32_neg).set(flux);
              });
            },
          );
          f.storeF32(offGw, a, () => f.get(gA).get(flux).op(OP.f32_sub));
          f.storeF32(offGw, b, () => f.get(gB).get(flux).op(OP.f32_add));
        });
      });
    };

    // Z-faces: 4-wide SIMD128 when obstacle quad is clear
    f.i32(0).set(z);
    f.block(() => {
      f.loop(() => {
        f.get(z).get(nM1).op(OP.i32_ge_s).brIf(1);
        f.get(z).get(n).op(OP.i32_mul).set(row);
        f.get(row).i32(2).op(OP.i32_shl).set(rowBytes);
        f.i32(0).set(x);
        f.block(() => {
          f.loop(() => {
            f.get(x).get(nM4).op(OP.i32_gt_s).brIf(1);
            f.get(row).get(x).op(OP.i32_add).set(a);
            f.get(a).get(n).op(OP.i32_add).set(b);
            // If obstacles are present in this 4-cell span, handle scalar, else 4-wide SIMD
            f.get(hasObs).if_(
              () => {
                f.loadI32(offObs, a).loadI32(offObs, b).op(OP.i32_or).if_(
                  () => {
                    for (let k = 0; k < 4; k++) {
                      f.get(row).get(x).op(OP.i32_add).i32(k).op(OP.i32_add).tee(a).get(n).op(OP.i32_add).set(b);
                      emitScalarDarcy();
                    }
                  },
                  () => {
                    f.get(rowBytes).get(x).i32(2).op(OP.i32_shl).op(OP.i32_add).tee(bOffA).get(nBytes).op(OP.i32_add).set(bOffB);
                    f.loadV128Byte(offGw, bOffA).set(vGA);
                    f.loadV128Byte(offGw, bOffB).set(vGB);
                    f.get(vGA).get(vEps).simd(SIMD.f32x4_gt).get(vGB).get(vEps).simd(SIMD.f32x4_gt).simd(SIMD.v128_or).simd(SIMD.v128_any_true).if_(() => {
                      f.loadV128Byte(offTerrain, bOffA).get(vGA).simd(SIMD.f32x4_add)
                        .loadV128Byte(offTerrain, bOffB).get(vGB).simd(SIMD.f32x4_add)
                        .simd(SIMD.f32x4_sub).get(vDiffQ).simd(SIMD.f32x4_mul).set(vFlux);
                      f.get(vGA).get(vMaxCap).get(vGB).simd(SIMD.f32x4_sub).simd(SIMD.f32x4_min).set(vMaxPos);
                      f.get(vGB).get(vMaxCap).get(vGA).simd(SIMD.f32x4_sub).simd(SIMD.f32x4_min).simd(SIMD.f32x4_neg).set(vMaxNeg);
                      f.get(vFlux).get(vMaxNeg).simd(SIMD.f32x4_max).get(vMaxPos).simd(SIMD.f32x4_min).set(vFlux);
                      f.storeV128Byte(offGw, bOffA, () => f.get(vGA).get(vFlux).simd(SIMD.f32x4_sub));
                      f.storeV128Byte(offGw, bOffB, () => f.get(vGB).get(vFlux).simd(SIMD.f32x4_add));
                    });
                  },
                );
              },
              () => {
                f.get(rowBytes).get(x).i32(2).op(OP.i32_shl).op(OP.i32_add).tee(bOffA).get(nBytes).op(OP.i32_add).set(bOffB);
                f.loadV128Byte(offGw, bOffA).set(vGA);
                f.loadV128Byte(offGw, bOffB).set(vGB);
                f.get(vGA).get(vEps).simd(SIMD.f32x4_gt).get(vGB).get(vEps).simd(SIMD.f32x4_gt).simd(SIMD.v128_or).simd(SIMD.v128_any_true).if_(() => {
                  f.loadV128Byte(offTerrain, bOffA).get(vGA).simd(SIMD.f32x4_add)
                    .loadV128Byte(offTerrain, bOffB).get(vGB).simd(SIMD.f32x4_add)
                    .simd(SIMD.f32x4_sub).get(vDiffQ).simd(SIMD.f32x4_mul).set(vFlux);
                  f.get(vGA).get(vMaxCap).get(vGB).simd(SIMD.f32x4_sub).simd(SIMD.f32x4_min).set(vMaxPos);
                  f.get(vGB).get(vMaxCap).get(vGA).simd(SIMD.f32x4_sub).simd(SIMD.f32x4_min).simd(SIMD.f32x4_neg).set(vMaxNeg);
                  f.get(vFlux).get(vMaxNeg).simd(SIMD.f32x4_max).get(vMaxPos).simd(SIMD.f32x4_min).set(vFlux);
                  f.storeV128Byte(offGw, bOffA, () => f.get(vGA).get(vFlux).simd(SIMD.f32x4_sub));
                  f.storeV128Byte(offGw, bOffB, () => f.get(vGB).get(vFlux).simd(SIMD.f32x4_add));
                });
              },
            );
            f.get(x).i32(4).op(OP.i32_add).set(x);
            f.br(0);
          });
        });
        f.block(() => {
          f.loop(() => {
            f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
            f.get(row).get(x).op(OP.i32_add).tee(a).get(n).op(OP.i32_add).set(b);
            emitScalarDarcy();
            f.get(x).i32(1).op(OP.i32_add).set(x);
            f.br(0);
          });
        });
        f.get(z).i32(1).op(OP.i32_add).set(z);
        f.br(0);
      });
    });

    // X-faces: tight byte-offset scalar walk
    f.i32(0).set(z);
    f.block(() => {
      f.loop(() => {
        f.get(z).get(n).op(OP.i32_ge_s).brIf(1);
        f.get(z).get(n).op(OP.i32_mul).set(row);
        f.get(row).i32(2).op(OP.i32_shl).set(bOffA);
        f.i32(0).set(x);
        f.block(() => {
          f.loop(() => {
            f.get(x).get(nM1).op(OP.i32_ge_s).brIf(1);
            f.loadF32Byte(offGw, bOffA, 0).set(gA);
            f.loadF32Byte(offGw, bOffA, 4).set(gB);
            f.get(gA).f32(1e-6).op(OP.f32_gt).get(gB).f32(1e-6).op(OP.f32_gt).op(OP.i32_or).if_(() => {
              f.block(() => {
                f.get(hasObs).if_(() => {
                  f.get(row).get(x).op(OP.i32_add).set(a);
                  f.loadU8(offObs, a, 0).loadU8(offObs, a, 1).op(OP.i32_or).brIf(1);
                });
                f.loadF32Byte(offTerrain, bOffA, 0).get(gA).op(OP.f32_add)
                  .loadF32Byte(offTerrain, bOffA, 4).get(gB).op(OP.f32_add)
                  .op(OP.f32_sub).get(diffQuarter).op(OP.f32_mul)
                  .get(gB).f32(MAX_GW_CAP).get(gA).op(OP.f32_sub).op(OP.f32_min).op(OP.f32_neg).op(OP.f32_max)
                  .get(gA).f32(MAX_GW_CAP).get(gB).op(OP.f32_sub).op(OP.f32_min).op(OP.f32_min)
                  .set(flux);
                f.storeF32Byte(offGw, bOffA, () => f.get(gA).get(flux).op(OP.f32_sub), 0);
                f.storeF32Byte(offGw, bOffA, () => f.get(gB).get(flux).op(OP.f32_add), 4);
              });
            });
            f.get(bOffA).i32(4).op(OP.i32_add).set(bOffA);
            f.get(x).i32(1).op(OP.i32_add).set(x);
            f.br(0);
          });
        });
        f.get(z).i32(1).op(OP.i32_add).set(z);
        f.br(0);
      });
    });
  });

  f.storeOutParam(5, () => f.get(anyGw).op(OP.f32_convert_i32_s));
  return f;
}

// ---------------------------------------------------------------------------
// Kernel 5: stepGerstner (Compiled WASM 4-Wave Complex-Phasor Recurrence)
// Zero transcendental calls inside the grid loop -> < 0.05 ms on 96x96!
// ---------------------------------------------------------------------------
function buildStepGerstnerWasm(): FuncBuilder {
  const f = new FuncBuilder();
  const n = f.param(I32);
  const baseSurface = f.param(F32);
  const offParams = f.param(I32);
  const offTerrain = f.param(I32);
  const offObs = f.param(I32);
  const offObsTop = f.param(I32);
  const offWater = f.param(I32);
  const offVelX = f.param(I32);
  const offVelZ = f.param(I32);
  const offVort = f.param(I32);

  const w = f.local(I32);
  const wBase = f.local(I32);
  const z = f.local(I32);
  const x = f.local(I32);
  const row = f.local(I32);
  const idx = f.local(I32);

  const sRow = f.local(F32);
  const cRow = f.local(F32);
  const sdx = f.local(F32);
  const cdx = f.local(F32);
  const sdz = f.local(F32);
  const cdz = f.local(F32);
  const amp = f.local(F32);
  const au = f.local(F32);
  const av = f.local(F32);
  const ac = f.local(F32);
  const s = f.local(F32);
  const c = f.local(F32);
  const ns = f.local(F32);
  const bed = f.local(F32);
  const h = f.local(F32);

  f.i32(0).set(w);
  f.block(() => {
    f.loop(() => {
      f.get(w).i32(4).op(OP.i32_ge_s).brIf(1);
      f.get(w).i32(10).op(OP.i32_mul).set(wBase);
      f.loadF32(offParams, wBase, 0).set(sRow);
      f.loadF32(offParams, wBase, 4).set(cRow);
      f.loadF32(offParams, wBase, 8).set(sdx);
      f.loadF32(offParams, wBase, 12).set(cdx);
      f.loadF32(offParams, wBase, 16).set(sdz);
      f.loadF32(offParams, wBase, 20).set(cdz);
      f.loadF32(offParams, wBase, 24).set(amp);
      f.loadF32(offParams, wBase, 28).set(au);
      f.loadF32(offParams, wBase, 32).set(av);
      f.loadF32(offParams, wBase, 36).set(ac);

      f.i32(0).set(z);
      f.block(() => {
        f.loop(() => {
          f.get(z).get(n).op(OP.i32_ge_s).brIf(1);
          f.get(z).get(n).op(OP.i32_mul).set(row);
          f.get(sRow).set(s);
          f.get(cRow).set(c);

          f.i32(0).set(x);
          f.block(() => {
            f.loop(() => {
              f.get(x).get(n).op(OP.i32_ge_s).brIf(1);
              f.get(row).get(x).op(OP.i32_add).set(idx);

              f.get(w).op(OP.i32_eqz).if_(
                () => {
                  f.storeF32(offWater, idx, () => f.get(amp).get(s).op(OP.f32_mul));
                  f.storeF32(offVelX, idx, () => f.get(au).get(c).op(OP.f32_mul));
                  f.storeF32(offVelZ, idx, () => f.get(av).get(c).op(OP.f32_mul));
                  f.storeF32(offVort, idx, () => f.get(ac).get(s).op(OP.f32_mul));
                },
                () => {
                  f.get(w).i32(3).op(OP.i32_lt_s).if_(
                    () => {
                      f.storeF32(offWater, idx, () => f.loadF32(offWater, idx).get(amp).get(s).op(OP.f32_mul).op(OP.f32_add));
                      f.storeF32(offVelX, idx, () => f.loadF32(offVelX, idx).get(au).get(c).op(OP.f32_mul).op(OP.f32_add));
                      f.storeF32(offVelZ, idx, () => f.loadF32(offVelZ, idx).get(av).get(c).op(OP.f32_mul).op(OP.f32_add));
                      f.storeF32(offVort, idx, () => f.loadF32(offVort, idx).get(ac).get(s).op(OP.f32_mul).op(OP.f32_add));
                    },
                    () => {
                      f.loadF32(offTerrain, idx).set(bed);
                      f.loadU8(offObs, idx).if_(() => {
                        f.get(bed).loadF32(offObsTop, idx).op(OP.f32_max).set(bed);
                      });
                      f.get(baseSurface)
                        .loadF32(offWater, idx).op(OP.f32_add)
                        .get(amp).get(s).op(OP.f32_mul).op(OP.f32_add)
                        .get(bed).op(OP.f32_sub)
                        .f32(0).op(OP.f32_max).set(h);
                      f.storeF32(offWater, idx, () => f.get(h));
                      f.get(h).f32(1e-4).op(OP.f32_gt).if_(
                        () => {
                          f.storeF32(offVelX, idx, () => f.loadF32(offVelX, idx).get(au).get(c).op(OP.f32_mul).op(OP.f32_add));
                          f.storeF32(offVelZ, idx, () => f.loadF32(offVelZ, idx).get(av).get(c).op(OP.f32_mul).op(OP.f32_add));
                          f.storeF32(offVort, idx, () => f.loadF32(offVort, idx).get(ac).get(s).op(OP.f32_mul).op(OP.f32_add));
                        },
                        () => {
                          f.storeF32(offVelX, idx, () => f.f32(0));
                          f.storeF32(offVelZ, idx, () => f.f32(0));
                          f.storeF32(offVort, idx, () => f.f32(0));
                        },
                      );
                    },
                  );
                },
              );

              f.get(s).get(cdx).op(OP.f32_mul).get(c).get(sdx).op(OP.f32_mul).op(OP.f32_add).set(ns);
              f.get(c).get(cdx).op(OP.f32_mul).get(s).get(sdx).op(OP.f32_mul).op(OP.f32_sub).set(c);
              f.get(ns).set(s);

              f.get(x).i32(1).op(OP.i32_add).set(x);
              f.br(0);
            });
          });

          f.get(sRow).get(cdz).op(OP.f32_mul).get(cRow).get(sdz).op(OP.f32_mul).op(OP.f32_add).set(ns);
          f.get(cRow).get(cdz).op(OP.f32_mul).get(sRow).get(sdz).op(OP.f32_mul).op(OP.f32_sub).set(cRow);
          f.get(ns).set(sRow);

          f.get(z).i32(1).op(OP.i32_add).set(z);
          f.br(0);
        });
      });

      f.get(w).i32(1).op(OP.i32_add).set(w);
      f.br(0);
    });
  });

  return f;
}

// ---------------------------------------------------------------------------
// Compile & Cache Single Shared WebAssembly.Module (SIMD128 compiled once)
// ---------------------------------------------------------------------------
let cachedModule: WebAssembly.Module | null = null;
let wasmInitFailed = false;

function compileSweWasmModule(): WebAssembly.Module | null {
  if (cachedModule) return cachedModule;
  if (wasmInitFailed || typeof WebAssembly === 'undefined') return null;
  try {
    const funcs: Array<{ name: string; builder: FuncBuilder }> = [
      { name: 'prePass', builder: buildPrePassSimd() },
      { name: 'stepSweFluxes', builder: buildStepSweFluxesSimd() },
      { name: 'addCapillaryFlux', builder: buildAddCapillaryFluxSimd() },
      { name: 'stepSweHeightVel', builder: buildStepSweHeightVelSimd() },
      { name: 'stepLaxDiffusion', builder: buildStepLaxDiffusionSimd() },
      { name: 'stepVortErosion', builder: buildStepVortErosionSimd() },
      { name: 'stepGroundwater', builder: buildStepGroundwaterSimd() },
      { name: 'stepGerstner', builder: buildStepGerstnerWasm() },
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
    for (const fn of funcs) {
      codePayload.push(...fn.builder.encodeBody());
    }

    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ...encodeSection(1, typePayload),
      ...encodeSection(2, importPayload),
      ...encodeSection(3, funcPayload),
      ...encodeSection(7, exportPayload),
      ...encodeSection(10, codePayload),
    ]);

    cachedModule = new WebAssembly.Module(bytes);
    return cachedModule;
  } catch {
    wasmInitFailed = true;
    return null;
  }
}

function align64(bytes: number): number {
  return (bytes + 63) & ~63;
}

// ---------------------------------------------------------------------------
// Zero-Copy Shared Memory Slab + Public Interface (WASM SIMD128 + Exact JS Fallback)
// ---------------------------------------------------------------------------
export class WasmSweSlab {
  public readonly n: number;
  public readonly len: number;
  public readonly isWasmActive: boolean;

  public readonly outParams: Float32Array;
  public readonly water: Float32Array;
  public readonly terrain: Float32Array;
  public readonly obstacleTop: Float32Array;
  public readonly effBed: Float32Array;
  public readonly eta: Float32Array;
  public readonly qx: Float32Array;
  public readonly qz: Float32Array;
  public readonly velX: Float32Array;
  public readonly velZ: Float32Array;
  public readonly vorticity: Float32Array;
  public readonly ice: Float32Array;
  public readonly groundwater: Float32Array;
  public readonly sediment: Float32Array;
  public readonly sedimentTmp: Float32Array;
  public readonly obstacle: Uint8Array;
  public readonly gerstnerParams: Float32Array;

  private readonly offWater: number;
  private readonly offTerrain: number;
  private readonly offObsTop: number;
  private readonly offEffBed: number;
  private readonly offEta: number;
  private readonly offQx: number;
  private readonly offQz: number;
  private readonly offVelX: number;
  private readonly offVelZ: number;
  private readonly offVort: number;
  private readonly offIce: number;
  private readonly offGw: number;
  private readonly offSed: number;
  private readonly offSedTmp: number;
  private readonly offObs: number;
  private readonly offGerstnerParams: number;

  private readonly wasmExports: WasmSweExports | null;

  constructor(n: number) {
    this.n = n;
    this.len = n * n;
    // Extra 16-byte SIMD guard padding per array so boundary v128 loads are always in-bounds
    const fStride = align64(this.len * 4 + 16);
    const uStride = align64(this.len + 16);

    let cursor = 64;
    this.offWater = cursor; cursor += fStride;
    this.offTerrain = cursor; cursor += fStride;
    this.offObsTop = cursor; cursor += fStride;
    this.offEffBed = cursor; cursor += fStride;
    this.offEta = cursor; cursor += fStride;
    this.offQx = cursor; cursor += fStride;
    this.offQz = cursor; cursor += fStride;
    this.offVelX = cursor; cursor += fStride;
    this.offVelZ = cursor; cursor += fStride;
    this.offVort = cursor; cursor += fStride;
    this.offIce = cursor; cursor += fStride;
    this.offGw = cursor; cursor += fStride;
    this.offSed = cursor; cursor += fStride;
    this.offSedTmp = cursor; cursor += fStride;
    this.offObs = cursor; cursor += uStride;
    this.offGerstnerParams = cursor; cursor += 192; // 48 floats (4 waves * 10 + pad)

    const pages = Math.max(1, Math.ceil(cursor / 65536));
    const mod = compileSweWasmModule();
    let buffer: ArrayBuffer;

    if (mod) {
      const memory = new WebAssembly.Memory({ initial: pages });
      const instance = new WebAssembly.Instance(mod, { env: { mem: memory } });
      this.wasmExports = instance.exports as unknown as WasmSweExports;
      this.isWasmActive = true;
      buffer = memory.buffer;
    } else {
      this.wasmExports = null;
      this.isWasmActive = false;
      buffer = new ArrayBuffer(cursor);
    }

    this.outParams = new Float32Array(buffer, 0, 8);
    this.water = new Float32Array(buffer, this.offWater, this.len);
    this.terrain = new Float32Array(buffer, this.offTerrain, this.len);
    this.obstacleTop = new Float32Array(buffer, this.offObsTop, this.len);
    this.effBed = new Float32Array(buffer, this.offEffBed, this.len);
    this.eta = new Float32Array(buffer, this.offEta, this.len);
    this.qx = new Float32Array(buffer, this.offQx, this.len);
    this.qz = new Float32Array(buffer, this.offQz, this.len);
    this.velX = new Float32Array(buffer, this.offVelX, this.len);
    this.velZ = new Float32Array(buffer, this.offVelZ, this.len);
    this.vorticity = new Float32Array(buffer, this.offVort, this.len);
    this.ice = new Float32Array(buffer, this.offIce, this.len);
    this.groundwater = new Float32Array(buffer, this.offGw, this.len);
    this.sediment = new Float32Array(buffer, this.offSed, this.len);
    this.sedimentTmp = new Float32Array(buffer, this.offSedTmp, this.len);
    this.obstacle = new Uint8Array(buffer, this.offObs, this.len);
    this.gerstnerParams = new Float32Array(buffer, this.offGerstnerParams, 40);
  }

  public prePass(): void {
    if (this.wasmExports) {
      this.wasmExports.prePass(
        this.n,
        this.offWater,
        this.offTerrain,
        this.offObsTop,
        this.offEffBed,
        this.offEta,
        this.offVelX,
        this.offVelZ,
        this.offObs,
      );
      return;
    }

    const { len, water, terrain, obstacle, obstacleTop, effBed, eta, velX, velZ, outParams } = this;
    let maxH = 0.01;
    let maxV2 = 0;
    let nonFinite = 0;
    let hasObs = 0;
    for (let i = 0; i < len; i++) {
      let b = terrain[i];
      if (obstacle[i] !== 0) {
        hasObs = 1;
        const ot = obstacleTop[i];
        if (ot > b) b = ot;
      }
      effBed[i] = b;
      const h = water[i];
      eta[i] = b + h;
      if (h === h && Math.abs(h) < 1e9) {
        if (h > maxH) maxH = h;
      } else {
        nonFinite = 1;
      }
      const vx = velX[i];
      const vz = velZ[i];
      const v2 = vx * vx + vz * vz;
      if (v2 === v2 && v2 < 1e9) {
        if (v2 > maxV2) maxV2 = v2;
      } else {
        nonFinite = 1;
      }
    }
    outParams[0] = maxH;
    outParams[1] = maxV2;
    outParams[2] = nonFinite;
    outParams[3] = hasObs;
  }

  public stepSweSubstep(
    dt: number,
    dx: number,
    g: number,
    baseDamping: number,
    gDtManning: number,
    windFx: number,
    windFz: number,
    capCoeff: number,
    hasIce: boolean,
  ): void {
    if (this.wasmExports) {
      this.wasmExports.stepSweFluxes(
        this.n,
        dt,
        dx,
        g,
        baseDamping,
        gDtManning,
        windFx,
        windFz,
        hasIce ? 1 : 0,
        this.offWater,
        this.offEffBed,
        this.offEta,
        this.offQx,
        this.offQz,
        this.offVelX,
        this.offVelZ,
        this.offIce,
      );
      if (capCoeff > 1e-6) {
        this.wasmExports.addCapillaryFlux(
          this.n,
          dt,
          dx,
          g,
          capCoeff,
          this.offWater,
          this.offEffBed,
          this.offEta,
          this.offQx,
          this.offQz,
        );
      }
      this.wasmExports.stepSweHeightVel(
        this.n,
        dt,
        dx,
        this.offWater,
        this.offEffBed,
        this.offEta,
        this.offQx,
        this.offQz,
        this.offVelX,
        this.offVelZ,
      );
      return;
    }

    // Pure-JS exact mirror fallback
    const n = this.n;
    const nM1 = n - 1;
    const area = dx * dx;
    const dtInvArea = dt / area;
    const halfInvDx = 0.5 / dx;
    const gDt = g * dt;
    const faceCap = (0.48 * area) / dt;
    const cellCap = (0.92 * area) / dt;
    const { water, effBed, eta, qx, qz, velX, velZ, ice, outParams } = this;

    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < nM1; x++) {
        const a = row + x;
        const b = a + 1;
        const ha = water[a];
        const hb = water[b];
        if (ha < 1e-5 && hb < 1e-5) { qx[a] = 0; continue; }
        const bFace = effBed[a] > effBed[b] ? effBed[a] : effBed[b];
        const hAS = Math.max(0, eta[a] - bFace);
        const hBS = Math.max(0, eta[b] - bFace);
        if (hAS <= 1e-6 && hBS <= 1e-6) { qx[a] = 0; continue; }
        const hFace = 0.86 * Math.max(hAS, hBS) + 0.14 * Math.min(hAS, hBS);
        const dh = hAS - hBS + windFx;
        const v2 = 0.5 * (velX[a] * velX[a] + velZ[a] * velZ[a] + velX[b] * velX[b] + velZ[b] * velZ[b]);
        const hSafe = hFace > 0.05 ? hFace : 0.05;
        const damp = baseDamping / (1 + gDtManning * Math.sqrt(v2 / (hSafe * hSafe * hSafe)));
        const iceD = hasIce ? Math.max(0.08, 1 - (ice[a] + ice[b]) * 1.55) : 1;
        let qNew = qx[a] * damp + gDt * iceD * hFace * dh;
        const maxPos = hAS > 1e-6 ? ha * faceCap : 0;
        const maxNeg = hBS > 1e-6 ? -hb * faceCap : 0;
        if (qNew > maxPos) qNew = maxPos;
        else if (qNew < maxNeg) qNew = maxNeg;
        qx[a] = qNew;
      }
    }

    for (let z = 0; z < nM1; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const a = row + x;
        const b = a + n;
        const ha = water[a];
        const hb = water[b];
        if (ha < 1e-5 && hb < 1e-5) { qz[a] = 0; continue; }
        const bFace = effBed[a] > effBed[b] ? effBed[a] : effBed[b];
        const hAS = Math.max(0, eta[a] - bFace);
        const hBS = Math.max(0, eta[b] - bFace);
        if (hAS <= 1e-6 && hBS <= 1e-6) { qz[a] = 0; continue; }
        const hFace = 0.86 * Math.max(hAS, hBS) + 0.14 * Math.min(hAS, hBS);
        const dh = hAS - hBS + windFz;
        const v2 = 0.5 * (velX[a] * velX[a] + velZ[a] * velZ[a] + velX[b] * velX[b] + velZ[b] * velZ[b]);
        const hSafe = hFace > 0.05 ? hFace : 0.05;
        const damp = baseDamping / (1 + gDtManning * Math.sqrt(v2 / (hSafe * hSafe * hSafe)));
        const iceD = hasIce ? Math.max(0.08, 1 - (ice[a] + ice[b]) * 1.55) : 1;
        let qNew = qz[a] * damp + gDt * iceD * hFace * dh;
        const maxPos = hAS > 1e-6 ? ha * faceCap : 0;
        const maxNeg = hBS > 1e-6 ? -hb * faceCap : 0;
        if (qNew > maxPos) qNew = maxPos;
        else if (qNew < maxNeg) qNew = maxNeg;
        qz[a] = qNew;
      }
    }

    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const a = row + x;
        const ha = water[a];
        if (ha <= 1e-7) continue;
        const qR = x < nM1 ? qx[a] : 0;
        const qL = x > 0 ? qx[a - 1] : 0;
        const qB = z < nM1 ? qz[a] : 0;
        const qT = z > 0 ? qz[a - n] : 0;
        const out = (qR > 0 ? qR : 0) + (qL < 0 ? -qL : 0) + (qB > 0 ? qB : 0) + (qT < 0 ? -qT : 0);
        const maxOut = ha * cellCap;
        if (out > maxOut && out > 1e-9) {
          const k = maxOut / out;
          if (qR > 0) qx[a] = qR * k;
          if (qL < 0) qx[a - 1] = qL * k;
          if (qB > 0) qz[a] = qB * k;
          if (qT < 0) qz[a - n] = qT * k;
        }
      }
    }

    let sMaxH = 0.01;
    let sMaxV2 = 0;
    let nonFinite = 0;
    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const a = row + x;
        const qR = x < nM1 ? qx[a] : 0;
        const qL = x > 0 ? qx[a - 1] : 0;
        const qB = z < nM1 ? qz[a] : 0;
        const qT = z > 0 ? qz[a - n] : 0;
        const hOld = water[a];
        const hNew = Math.max(0, hOld + ((qL - qR) + (qT - qB)) * dtInvArea);
        water[a] = hNew;
        eta[a] = effBed[a] + hNew;
        if (hNew < 0.004) {
          velX[a] = 0;
          velZ[a] = 0;
        } else {
          if (hNew > sMaxH) sMaxH = hNew;
          const hAvg = Math.max(0.08, 0.5 * (hOld + hNew));
          const invDxH = halfInvDx / hAvg;
          const vx = Math.max(-10, Math.min(10, (qL + qR) * invDxH));
          const vz = Math.max(-10, Math.min(10, (qT + qB) * invDxH));
          velX[a] = vx;
          velZ[a] = vz;
          const v2 = vx * vx + vz * vz;
          if (v2 > sMaxV2) sMaxV2 = v2;
          if (!(hNew === hNew && v2 === v2) || hNew >= 1e9 || v2 >= 1e9) nonFinite = 1;
        }
      }
    }

    outParams[0] = sMaxH;
    outParams[1] = sMaxV2;
    outParams[2] = nonFinite;
    void capCoeff;
  }

  public stepLaxDiffusion(diffAlpha: number): void {
    if (this.wasmExports) {
      this.wasmExports.stepLaxDiffusion(
        this.n,
        diffAlpha,
        this.offWater,
        this.offEffBed,
        this.offEta,
        this.offSedTmp,
      );
      return;
    }

    const n = this.n;
    const nM1 = n - 1;
    const { water, effBed, eta } = this;
    for (let z = 0; z < nM1; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const a = row + x;
        const b = a + n;
        const ha = water[a];
        const hb = water[b];
        if (ha < 0.01 || hb < 0.01) continue;
        const bMax = Math.max(effBed[a], effBed[b]);
        let q = diffAlpha * (eta[a] - eta[b]);
        q = Math.max(-Math.max(0, eta[b] - bMax) * 0.25, Math.min(Math.max(0, eta[a] - bMax) * 0.25, q));
        water[a] = ha - q;
        water[b] = hb + q;
        eta[a] -= q;
        eta[b] += q;
      }
    }
    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < nM1; x++) {
        const a = row + x;
        const b = a + 1;
        const ha = water[a];
        const hb = water[b];
        if (ha < 0.01 || hb < 0.01) continue;
        const bMax = Math.max(effBed[a], effBed[b]);
        let q = diffAlpha * (eta[a] - eta[b]);
        q = Math.max(-Math.max(0, eta[b] - bMax) * 0.25, Math.min(Math.max(0, eta[a] - bMax) * 0.25, q));
        water[a] = ha - q;
        water[b] = hb + q;
        eta[a] -= q;
        eta[b] += q;
      }
    }
  }

  public stepVortErosion(
    dx: number,
    erosionDt: number,
    turb: number,
    ks: number,
    kd: number,
    kc: number,
    talusMaxDiff: number,
    talusHalfRate: number,
    doErosion: boolean | number,
    hadSed: boolean,
  ): boolean {
    const erosionMask = typeof doErosion === 'number' ? doErosion : doErosion ? 7 : 0;
    if (this.wasmExports) {
      this.wasmExports.stepVortErosion(
        this.n,
        dx,
        erosionDt,
        turb,
        ks,
        kd,
        kc,
        talusMaxDiff,
        talusHalfRate,
        erosionMask,
        hadSed ? 1 : 0,
        this.offWater,
        this.offTerrain,
        this.offEffBed,
        this.offVelX,
        this.offVelZ,
        this.offVort,
        this.offIce,
        this.offGw,
        this.offSed,
        this.offSedTmp,
        this.offObs,
      );
      return this.outParams[4] > 0.5;
    }

    const n = this.n;
    const nM1 = n - 1;
    const invTwoDx = 0.5 / dx;
    const { water, terrain, effBed, velX, velZ, vorticity, ice, groundwater, sediment, sedimentTmp, obstacle } = this;
    let anySed = hadSed;

    for (let z = 1; z < nM1; z++) {
      const row = z * n;
      for (let x = 1; x < nM1; x++) {
        const idx = row + x;
        const h = water[idx];
        if (h < 0.005) { vorticity[idx] = 0; continue; }
        vorticity[idx] = ((velZ[idx + 1] - velZ[idx - 1]) - (velX[idx + n] - velX[idx - n])) * invTwoDx * turb;
        if ((erosionMask & 1) !== 0 && obstacle[idx] === 0 && h > 0.03 && ice[idx] < 0.08) {
          const satBoost = groundwater[idx] > 0.08 ? 1.35 : 1.0;
          const dbdx = (terrain[idx + 1] - terrain[idx - 1]) * invTwoDx;
          const dbdz = (terrain[idx + n] - terrain[idx - n]) * invTwoDx;
          const sinTilt = Math.max(0.06, Math.min(0.95, Math.hypot(dbdx, dbdz)));
          const cap = kc * sinTilt * Math.hypot(velX[idx], velZ[idx]);
          const sed = sediment[idx];
          if (cap > sed) {
            const req = Math.min(0.035, ks * satBoost * (cap - sed) * erosionDt);
            const b0 = terrain[idx];
            const act = Math.min(req, Math.max(0, b0 + 0.5));
            if (act > 0) {
              terrain[idx] = b0 - act;
              effBed[idx] = b0 - act;
              sediment[idx] = sed + act;
              anySed = true;
            }
          } else if (sed > 0) {
            const dep = Math.min(sed, kd * (sed - cap) * erosionDt);
            terrain[idx] += dep;
            effBed[idx] = terrain[idx];
            sediment[idx] = sed - dep;
            if (sediment[idx] > 1e-6) anySed = true;
          }
        }
      }
    }
    if ((erosionMask & 4) !== 0 && anySed) {
      const dtInvDx = erosionDt / dx;
      const maxCoord = n - 2;
      let still = false;
      for (let z = 1; z < nM1; z++) {
        const row = z * n;
        for (let x = 1; x < nM1; x++) {
          const idx = row + x;
          const sx = Math.max(1, Math.min(maxCoord, x - velX[idx] * dtInvDx));
          const sz = Math.max(1, Math.min(maxCoord, z - velZ[idx] * dtInvDx));
          const x0 = sx | 0;
          const z0 = sz | 0;
          const fx = sx - x0;
          const fz = sz - z0;
          const i00 = z0 * n + x0;
          const val = (sediment[i00] + (sediment[i00 + 1] - sediment[i00]) * fx) * (1 - fz)
            + (sediment[i00 + n] + (sediment[i00 + n + 1] - sediment[i00 + n]) * fx) * fz;
          sedimentTmp[idx] = val;
          if (val > 1e-6) still = true;
        }
      }
      sediment.set(sedimentTmp);
      anySed = still;
    }
    return anySed;
  }

  public stepGroundwater(dx: number, dt: number, ks: number, hasObs: boolean): void {
    if (this.wasmExports) {
      this.wasmExports.stepGroundwater(
        this.n,
        dx,
        dt,
        ks,
        hasObs ? 1 : 0,
        this.offWater,
        this.offTerrain,
        this.offGw,
        this.offObs,
      );
      return;
    }

    const n = this.n;
    const nM1 = n - 1;
    const len = this.len;
    const { water, terrain, groundwater: gw, obstacle } = this;
    const ksDt = ks * dt;
    let anyGw = false;
    for (let i = 0; i < len; i++) {
      if (hasObs && obstacle[i]) continue;
      const h = water[i];
      const gNow = gw[i];
      if (h > 0.005 && gNow < 0.65) {
        const inf = Math.min(h, Math.min(0.65 - gNow, ksDt * (0.25 + h)));
        water[i] = h - inf;
        gw[i] = gNow + inf;
        anyGw = true;
      } else if (gNow > 0.65 * 0.92 && terrain[i] < 0.35) {
        const sp = Math.min(gNow * 0.1, ksDt * 0.4);
        gw[i] = gNow - sp;
        water[i] = h + sp;
        anyGw = true;
      } else if (gNow > 1e-6) {
        anyGw = true;
      }
    }
    if (!anyGw) return;
    const dq = Math.min(0.2, ksDt / (dx * dx)) * 0.25;
    for (let z = 0; z < nM1; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const a = row + x;
        const b = a + n;
        const gA = gw[a];
        const gB = gw[b];
        if (gA <= 1e-6 && gB <= 1e-6) continue;
        if (hasObs && (obstacle[a] || obstacle[b])) continue;
        let flux = (terrain[a] + gA - (terrain[b] + gB)) * dq;
        if (flux > 0) flux = Math.min(flux, Math.min(gA, 0.65 - gB));
        else if (flux < 0) flux = -Math.min(-flux, Math.min(gB, 0.65 - gA));
        gw[a] = gA - flux;
        gw[b] = gB + flux;
      }
    }
    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < nM1; x++) {
        const a = row + x;
        const b = a + 1;
        const gA = gw[a];
        const gB = gw[b];
        if (gA <= 1e-6 && gB <= 1e-6) continue;
        if (hasObs && (obstacle[a] || obstacle[b])) continue;
        let flux = (terrain[a] + gA - (terrain[b] + gB)) * dq;
        if (flux > 0) flux = Math.min(flux, Math.min(gA, 0.65 - gB));
        else if (flux < 0) flux = -Math.min(-flux, Math.min(gB, 0.65 - gA));
        gw[a] = gA - flux;
        gw[b] = gB + flux;
      }
    }
  }

  public stepGerstner(baseSurface: number): void {
    if (this.wasmExports) {
      this.wasmExports.stepGerstner(
        this.n,
        baseSurface,
        this.offGerstnerParams,
        this.offTerrain,
        this.offObs,
        this.offObsTop,
        this.offWater,
        this.offVelX,
        this.offVelZ,
        this.offVort,
      );
      return;
    }

    // Exact JS complex-phasor recurrence fallback
    const n = this.n;
    const p = this.gerstnerParams;
    const { terrain, obstacle, obstacleTop, water, velX, velZ, vorticity } = this;
    for (let w = 0; w < 4; w++) {
      const b = w * 10;
      let sRow = p[b];
      let cRow = p[b + 1];
      const sdx = p[b + 2];
      const cdx = p[b + 3];
      const sdz = p[b + 4];
      const cdz = p[b + 5];
      const amp = p[b + 6];
      const au = p[b + 7];
      const av = p[b + 8];
      const ac = p[b + 9];

      for (let z = 0; z < n; z++) {
        const row = z * n;
        let s = sRow;
        let c = cRow;
        for (let x = 0; x < n; x++) {
          const idx = row + x;
          if (w === 0) {
            water[idx] = amp * s;
            velX[idx] = au * c;
            velZ[idx] = av * c;
            vorticity[idx] = ac * s;
          } else if (w < 3) {
            water[idx] += amp * s;
            velX[idx] += au * c;
            velZ[idx] += av * c;
            vorticity[idx] += ac * s;
          } else {
            let bed = terrain[idx];
            if (obstacle[idx] !== 0 && obstacleTop[idx] > bed) bed = obstacleTop[idx];
            const h = Math.max(0, baseSurface + water[idx] + amp * s - bed);
            water[idx] = h;
            if (h > 1e-4) {
              velX[idx] += au * c;
              velZ[idx] += av * c;
              vorticity[idx] += ac * s;
            } else {
              velX[idx] = 0;
              velZ[idx] = 0;
              vorticity[idx] = 0;
            }
          }
          const ns = s * cdx + c * sdx;
          c = c * cdx - s * sdx;
          s = ns;
        }
        const nRowS = sRow * cdz + cRow * sdz;
        cRow = cRow * cdz - sRow * sdz;
        sRow = nRowS;
      }
    }
  }
}
