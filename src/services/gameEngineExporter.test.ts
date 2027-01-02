import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CONFIG } from '../constants';
import {
  DEFAULT_TRANSLATOR_SNIPPET,
  ENGINE_TARGETS,
  buildWaterIR,
  buildZipArchive,
  crc32Bytes,
  generateEnginePackage,
  translateWaterShaderCode,
  type TargetGameEngine,
} from './gameEngineExporter';
import type { SolverMode } from '../types';

test('buildWaterIR extracts exact live physics and calibrated Pope & Fry optics', () => {
  const ir = buildWaterIR({ ...DEFAULT_CONFIG, gravity: 9.81, temperatureC: 20, gridSize: 64 }, '2027-01-01T00:00:00.000Z');
  assert.equal(ir.schema, 'tinyaqua.water-ir.v1');
  assert.equal(ir.solver.gridSize, 64);
  assert.equal(ir.physics.gravityMs2, 9.81);
  assert.equal(ir.physics.phase, 'liquid');
  assert.ok(Math.abs(ir.optics.ior - 1.333) < 1e-4);
  assert.ok(Math.abs(ir.optics.f0 - 0.02037) < 1e-4);

  const iceIr = buildWaterIR({ ...DEFAULT_CONFIG, temperatureC: -12 });
  assert.equal(iceIr.physics.phase, 'ice');
  assert.ok(Math.abs(iceIr.optics.ior - 1.309) < 1e-4);
});

test('generateEnginePackage generates complete multi-file packages for all 5 engines and all 7 solvers', () => {
  const engines: TargetGameEngine[] = ENGINE_TARGETS.map((e) => e.id);
  const solvers: SolverMode[] = ['swe', 'sph', 'pbf', 'flip', 'apic', 'mpm', 'gerstner'];

  for (const engine of engines) {
    for (const solverMode of solvers) {
      const pkg = generateEnginePackage(engine, {
        ...DEFAULT_CONFIG,
        solverMode,
        gridSize: 64,
        gravity: 9.81,
      });
      assert.equal(pkg.engine, engine);
      assert.ok(pkg.files.length >= 3, `${engine}/${solverMode} should include script, shader/readme, and IR JSON`);
      assert.ok(pkg.translations.length >= 3, `${engine} should document translation steps`);
      for (const file of pkg.files) {
        assert.ok(!/\bNaN\b/.test(file.content), `${engine}/${solverMode}/${file.filename} must not contain NaN`);
        assert.ok(!/\bundefined\b/.test(file.content), `${engine}/${solverMode}/${file.filename} must not contain undefined`);
      }
      const irFile = pkg.files.find((f) => f.filename === 'tinyaqua_water_ir.json');
      assert.ok(irFile, `${engine} package must include tinyaqua_water_ir.json`);
      const parsed = JSON.parse(irFile.content);
      assert.equal(parsed.solver.mode, solverMode);
      assert.equal(parsed.solver.gridSize, 64);
    }
  }
});

test('Unreal Engine 5 transpiler automatically converts Y-Up meters to Z-Up centimeters (x100)', () => {
  const pkgAuto = generateEnginePackage(
    'unreal5',
    { ...DEFAULT_CONFIG, gravity: 9.81 },
    { includePhysics: true, includeShader: true, autoConvertCoords: true },
  );
  const header = pkgAuto.files.find((f) => f.filename === 'TinyAquaWaterActor.h')!;
  assert.ok(header.content.includes('Gravity = 981.0f'), 'UE5 gravity must be 981.0f cm/s^2');
  assert.ok(header.content.includes('WorldSizeUnits = 1000.0f'), 'UE5 world size must be 1000.0f cm');

  const pkgRaw = generateEnginePackage(
    'unreal5',
    { ...DEFAULT_CONFIG, gravity: 9.81 },
    { includePhysics: true, includeShader: true, autoConvertCoords: false },
  );
  const rawHeader = pkgRaw.files.find((f) => f.filename === 'TinyAquaWaterActor.h')!;
  assert.ok(rawHeader.content.includes('Gravity = 9.81f'), 'Unconverted gravity should stay 9.81f');
});

test('translateWaterShaderCode accurately converts GLSL to HLSL, Godot 4, and WGSL', () => {
  const hlsl = translateWaterShaderCode(DEFAULT_TRANSLATOR_SNIPPET, 'hlsl');
  assert.ok(hlsl.code.includes('float3 evalWaterOptics(float3 normal, float3 viewDir'));
  assert.ok(hlsl.code.includes('lerp('));
  assert.ok(hlsl.code.includes('frac('));
  assert.ok(!/\bvec3\b/.test(hlsl.code), 'HLSL output must not contain vec3');
  assert.ok(!/\bmix\s*\(/.test(hlsl.code), 'HLSL output must not contain mix(');

  const godot = translateWaterShaderCode(DEFAULT_TRANSLATOR_SNIPPET, 'godot');
  assert.ok(godot.code.includes('shader_type spatial;'));

  const wgsl = translateWaterShaderCode(DEFAULT_TRANSLATOR_SNIPPET, 'wgsl');
  assert.ok(wgsl.code.includes('fn evalWaterOptics(normal: vec3<f32>, viewDir: vec3<f32>, depthM: f32, foam: f32) -> vec3<f32>'));
  assert.ok(wgsl.code.includes('var ndotv: f32 ='));
  assert.ok(wgsl.code.includes('vec3<f32>(0.44, 0.088, 0.036)'));
});

test('buildZipArchive produces a valid PKZIP binary with exact CRC32 and headers', () => {
  // Standard CRC32 check vector: "123456789" -> 0xCBF43926
  const check = crc32Bytes(new TextEncoder().encode('123456789'));
  assert.equal(check, 0xcbf43926);

  const pkg = generateEnginePackage('unity', DEFAULT_CONFIG);
  const zip = buildZipArchive(pkg.files.map((f) => ({ filename: f.filename, content: f.content })));
  const view = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);

  // Local header signature PK\x03\x04
  assert.equal(view.getUint32(0, true), 0x04034b50);
  // End of Central Directory signature PK\x05\x06 at tail (length - 22)
  assert.equal(view.getUint32(zip.length - 22, true), 0x06054b50);
  // Entry count matches file count
  assert.equal(view.getUint16(zip.length - 12, true), pkg.files.length);
  // Central directory starts with PK\x01\x02
  const cdOffset = view.getUint32(zip.length - 6, true);
  assert.equal(view.getUint32(cdOffset, true), 0x02014b50);
});
