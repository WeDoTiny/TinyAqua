import {
  ICE_IOR,
  SEDIMENT_EXTINCTION_RGB,
  WATER_ABSORPTION_RGB,
  WATER_F0,
  WATER_IOR_20C,
} from './waterOptics';
import {
  buildTerrainExportAssets,
  type EncodedTerrainAssets,
  type TerrainExportSnapshot,
} from './heightmapCodec';
import type { SimulationConfig, SolverMode } from '../types';

export type TargetGameEngine =
  | 'unity'
  | 'unreal5'
  | 'godot4'
  | 'threejs'
  | 'webgpu';

export type ShaderDialect = 'glsl' | 'hlsl' | 'godot' | 'wgsl';

export interface EngineExportOptions {
  includePhysics: boolean;
  includeShader: boolean;
  autoConvertCoords: boolean;
  includeHeightmap?: boolean;
}

export interface WaterSimulationIR {
  schema: 'tinyaqua.water-ir.v1';
  exportedAt: string;
  sourcePreset: string;
  solver: {
    mode: SolverMode;
    gridSize: number;
    particleCount: number;
    worldSizeMeters: number;
    adaptiveCfl: boolean;
    fixedDtSec: number;
  };
  physics: {
    gravityMs2: number;
    waterDensityKgM3: number;
    viscosity: number;
    surfaceTensionNm: number;
    contactAngleDeg: number;
    permeabilityKs: number;
    windSpeedMs: number;
    windAngleDeg: number;
    windDirX: number;
    windDirZ: number;
    waveAmplitudeM: number;
    turbulenceStrength: number;
    inflowRate: number;
    erosionRate: number;
    temperatureC: number;
    phase: 'ice' | 'liquid' | 'steam';
  };
  optics: {
    ior: number;
    f0: number;
    absorptionRgbPerMeter: [number, number, number];
    sedimentExtinctionRgb: [number, number, number];
    shallowColorRgb: [number, number, number];
    deepColorRgb: [number, number, number];
  };
  coordinateSpace: {
    handedness: 'right-handed';
    upAxis: 'Y';
    unit: 'meters';
  };
}

export interface TranslationStep {
  category: string;
  source: string;
  target: string;
}

export interface GeneratedEngineFile {
  id: string;
  filename: string;
  label: string;
  language: string;
  mimeType: string;
  content: string;
}

export interface GeneratedBinaryFile {
  filename: string;
  mimeType: string;
  bytes: Uint8Array;
}

export interface GeneratedEnginePackage {
  engine: TargetGameEngine;
  engineName: string;
  subtitle: string;
  languages: string;
  zipFilename: string;
  ir: WaterSimulationIR;
  translations: TranslationStep[];
  files: GeneratedEngineFile[];
  binaryFiles: GeneratedBinaryFile[];
  terrainPreview: EncodedTerrainAssets | null;
}

export interface EngineTargetMeta {
  id: TargetGameEngine;
  name: string;
  shortName: string;
  languages: string;
  pipeline: string;
  coordsSummary: string;
  shaderDialect: ShaderDialect;
}

export const ENGINE_TARGETS: readonly EngineTargetMeta[] = [
  {
    id: 'unity',
    name: 'Unity (URP / HDRP)',
    shortName: 'Unity',
    languages: 'C# · HLSL · Compute',
    pipeline: 'Universal Render Pipeline / Compute Shader',
    coordsSummary: 'Left-Handed · Y-Up · Meter',
    shaderDialect: 'hlsl',
  },
  {
    id: 'unreal5',
    name: 'Unreal Engine 5',
    shortName: 'Unreal 5',
    languages: 'C++ · HLSL Material',
    pipeline: 'AActor + ProceduralMesh + Material HLSL',
    coordsSummary: 'Left-Handed · Z-Up · Zentimeter (×100)',
    shaderDialect: 'hlsl',
  },
  {
    id: 'godot4',
    name: 'Godot 4',
    shortName: 'Godot 4',
    languages: 'GDScript · Spatial Shader',
    pipeline: 'MeshInstance3D + Godot Shading Language',
    coordsSummary: 'Right-Handed · Y-Up · Meter',
    shaderDialect: 'godot',
  },
  {
    id: 'threejs',
    name: 'Three.js / WebGL2',
    shortName: 'Three.js',
    languages: 'TypeScript · GLSL ES 3.00',
    pipeline: 'Eigenständige Mesh-Klasse + ShaderMaterial',
    coordsSummary: 'Right-Handed · Y-Up · Meter',
    shaderDialect: 'glsl',
  },
  {
    id: 'webgpu',
    name: 'WebGPU / WGSL',
    shortName: 'WebGPU',
    languages: 'WGSL Compute + Render · TS',
    pipeline: 'GPU Compute Pipeline + PBR Render Pass',
    coordsSummary: 'Right-Handed · Y-Up · Meter',
    shaderDialect: 'wgsl',
  },
];

function fmt(n: number, digits = 4): string {
  const clean = Number.isFinite(n) ? n : 0;
  return Number(clean.toFixed(digits)).toString();
}

function fmtF(n: number, digits = 4): string {
  const s = fmt(n, digits);
  return s.includes('.') ? `${s}f` : `${s}.0f`;
}

function fmtFloat(n: number, digits = 4): string {
  const s = fmt(n, digits);
  return s.includes('.') ? s : `${s}.0`;
}

export function buildWaterIR(config: SimulationConfig, nowIso?: string): WaterSimulationIR {
  const windRad = (config.windAngle * Math.PI) / 180;
  const phase: 'ice' | 'liquid' | 'steam' =
    config.temperatureC <= 0 ? 'ice' : config.temperatureC >= 98 ? 'steam' : 'liquid';
  const ior = phase === 'ice' ? ICE_IOR : WATER_IOR_20C;
  const f0 = phase === 'ice' ? ((ICE_IOR - 1) / (ICE_IOR + 1)) ** 2 : WATER_F0;

  return {
    schema: 'tinyaqua.water-ir.v1',
    exportedAt: nowIso ?? new Date().toISOString(),
    sourcePreset: config.presetId,
    solver: {
      mode: config.solverMode,
      gridSize: config.gridSize,
      particleCount: config.particleCount,
      worldSizeMeters: 10.0,
      adaptiveCfl: config.adaptiveCfl,
      fixedDtSec: 1 / 60,
    },
    physics: {
      gravityMs2: config.gravity,
      waterDensityKgM3: config.waterDensity,
      viscosity: config.viscosity,
      surfaceTensionNm: config.surfaceTension,
      contactAngleDeg: config.contactAngleDeg,
      permeabilityKs: config.permeabilityKs,
      windSpeedMs: config.windSpeed,
      windAngleDeg: config.windAngle,
      windDirX: Number(Math.cos(windRad).toFixed(5)),
      windDirZ: Number(Math.sin(windRad).toFixed(5)),
      waveAmplitudeM: config.waveAmplitude,
      turbulenceStrength: config.turbulenceStrength,
      inflowRate: config.inflowRate,
      erosionRate: config.erosionRate,
      temperatureC: config.temperatureC,
      phase,
    },
    optics: {
      ior,
      f0,
      absorptionRgbPerMeter: [
        WATER_ABSORPTION_RGB[0],
        WATER_ABSORPTION_RGB[1],
        WATER_ABSORPTION_RGB[2],
      ],
      sedimentExtinctionRgb: [
        SEDIMENT_EXTINCTION_RGB[0],
        SEDIMENT_EXTINCTION_RGB[1],
        SEDIMENT_EXTINCTION_RGB[2],
      ],
      shallowColorRgb: phase === 'ice' ? [0.76, 0.9, 0.97] : [0.09, 0.42, 0.49],
      deepColorRgb: phase === 'ice' ? [0.38, 0.62, 0.78] : [0.015, 0.11, 0.2],
    },
    coordinateSpace: {
      handedness: 'right-handed',
      upAxis: 'Y',
      unit: 'meters',
    },
  };
}

function solverLabel(mode: SolverMode): string {
  switch (mode) {
    case 'swe':
      return 'Audusse Arakawa-C Shallow Water (SWE)';
    case 'sph':
      return 'Weakly Compressible SPH (Tait EOS)';
    case 'pbf':
      return 'Position Based Fluids (Macklin & Müller 2013)';
    case 'flip':
      return 'FLIP Hybrid Grid-Particle';
    case 'apic':
      return 'APIC Affine Particle-In-Cell';
    case 'mpm':
      return 'MLS-MPM Mehrphasen-Kontinuum';
    case 'gerstner':
      return '4-Oktaven Analytisches Gerstner-Spektrum';
  }
}

// ============================================================================
// 1. UNITY (URP / HDRP) — C# MonoBehaviour + HLSL URP Shader + Compute Shader
// ============================================================================
function generateUnityFiles(
  ir: WaterSimulationIR,
  opts: EngineExportOptions,
): { files: GeneratedEngineFile[]; translations: TranslationStep[] } {
  const { solver, physics, optics } = ir;
  const n = solver.gridSize;
  const isGerstner = solver.mode === 'gerstner';
  const isParticle = ['sph', 'pbf', 'flip', 'apic', 'mpm'].includes(solver.mode);
  const zSign = opts.autoConvertCoords ? -1 : 1;
  const windZUnity = physics.windDirZ * zSign;

  const translations: TranslationStep[] = [
    {
      category: 'Koordinaten',
      source: 'Right-Handed Y-Up (m)',
      target: opts.autoConvertCoords
        ? 'Unity Left-Handed Y-Up (m · Z-Achse gespiegelt)'
        : 'Unverändert Y-Up (m)',
    },
    {
      category: 'Physik-Kernel',
      source: `TypeScript / WASM (${solver.mode.toUpperCase()})`,
      target: 'Unity C# MonoBehaviour + FixedUpdate() CFL-Loop',
    },
    {
      category: 'Optik-Shader',
      source: 'GLSL (mix, fract, vec3)',
      target: 'Unity URP HLSL (lerp, frac, float3, ShaderLab)',
    },
    {
      category: 'GPU-Compute',
      source: 'SIMD128 Grid-Pass',
      target: 'HLSL ComputeShader [numthreads(8,8,1)]',
    },
  ];

  const csharpPhysicsStep = isGerstner
    ? `    private void StepSimulation(float dt)
    {
        _simTime += dt;
        float amp = Mathf.Max(0.05f, waveAmplitude) * (0.35f + windSpeed * 0.045f);
        float dx = worldSize / (gridSize - 1);
        float halfW = worldSize * 0.5f;
        Vector2 d0 = new Vector2(${fmtF(physics.windDirX)}, ${fmtF(windZUnity)}).normalized;
        Vector2 d1 = new Vector2(d0.x * 0.8f - d0.y * 0.6f, d0.y * 0.8f + d0.x * 0.6f);
        Vector2 d2 = new Vector2(d0.x * 0.8f + d0.y * 0.6f, d0.y * 0.8f - d0.x * 0.6f);
        Vector2 d3 = new Vector2(-d0.y, d0.x);

        for (int z = 0; z < gridSize; z++)
        {
            float wz = z * dx - halfW;
            for (int x = 0; x < gridSize; x++)
            {
                float wx = x * dx - halfW;
                int i = z * gridSize + x;
                float h = 0.85f;
                h += EvalWave(wx, wz, d0, 1.15f, amp * 0.45f);
                h += EvalWave(wx, wz, d1, 2.05f, amp * 0.25f);
                h += EvalWave(wx, wz, d2, 3.30f, amp * 0.14f);
                h += EvalWave(wx, wz, d3, 4.90f, amp * 0.08f * turbulence);
                _water[i] = Mathf.Max(0f, h - _terrain[i]);
            }
        }
    }

    private float EvalWave(float x, float z, Vector2 dir, float k, float a)
    {
        float omega = Mathf.Sqrt(gravity * k);
        return a * Mathf.Sin(k * (dir.x * x + dir.y * z) - omega * _simTime);
    }`
    : isParticle
      ? `    // Hybrid Heightfield-Proxy + ${solver.mode.toUpperCase()} Partikel-Kern (${solver.particleCount} Partikel)
    private void StepSimulation(float dt)
    {
        float h = 0.62f;
        float h2 = h * h;
        float halfBound = worldSize * 0.48f;
        float windAx = ${fmtF(physics.windDirX)} * windSpeed * 0.08f;
        float windAz = ${fmtF(windZUnity)} * windSpeed * 0.08f;
        float damping = Mathf.Exp(-viscosity * 18.0f * dt);

        // 1) Externe Kräfte + Symplektische Integration (${solver.mode.toUpperCase()})
        for (int i = 0; i < _pPos.Length; i++)
        {
            Vector3 v = _pVel[i];
            v.x = (v.x + windAx * dt) * damping;
            v.y = (v.y - gravity * dt) * damping;
            v.z = (v.z + windAz * dt) * damping;

            // Paarweise Druck-Repulsion (Tait-EOS / PBF-Näherung)
            Vector3 pi = _pPos[i];
            for (int j = i + 1; j < _pPos.Length; j++)
            {
                Vector3 d = pi - _pPos[j];
                float r2 = d.sqrMagnitude;
                if (r2 > 1e-6f && r2 < h2)
                {
                    float r = Mathf.Sqrt(r2);
                    float push = (1.0f - r / h) * 14.0f * dt / r;
                    Vector3 f = d * push;
                    v += f;
                    _pVel[j] -= f;
                }
            }

            pi += v * dt;
            if (pi.x < -halfBound) { pi.x = -halfBound; v.x *= -0.35f; }
            if (pi.x >  halfBound) { pi.x =  halfBound; v.x *= -0.35f; }
            if (pi.z < -halfBound) { pi.z = -halfBound; v.z *= -0.35f; }
            if (pi.z >  halfBound) { pi.z =  halfBound; v.z *= -0.35f; }
            if (pi.y < 0.05f)      { pi.y = 0.05f;      v.y *= -0.25f; }

            _pPos[i] = pi;
            _pVel[i] = v;
        }

        // 2) Partikel auf Rendering-Oberfläche projizieren
        System.Array.Clear(_water, 0, _water.Length);
        float invWorld = (gridSize - 1) / worldSize;
        for (int i = 0; i < _pPos.Length; i++)
        {
            int gx = Mathf.Clamp(Mathf.RoundToInt((_pPos[i].x + worldSize * 0.5f) * invWorld), 0, gridSize - 1);
            int gz = Mathf.Clamp(Mathf.RoundToInt((_pPos[i].z + worldSize * 0.5f) * invWorld), 0, gridSize - 1);
            int idx = gz * gridSize + gx;
            _water[idx] = Mathf.Min(2.4f, _water[idx] + 0.16f);
        }
    }`
      : `    // Audusse (2004) Hydrostatische Rekonstruktion auf gestaffeltem Arakawa-C-Gitter (ΔM = 0)
    private void StepSimulation(float dt)
    {
        float dx = worldSize / (gridSize - 1);
        float area = dx * dx;
        float maxH = 0.01f;
        for (int i = 0; i < _water.Length; i++)
            if (_water[i] > maxH) maxH = _water[i];

        int substeps = adaptiveCfl
            ? Mathf.Clamp(Mathf.CeilToInt((1.6f * Mathf.Sqrt(gravity * maxH) * dt) / (0.44f * dx)), 1, 8)
            : 1;
        float subDt = dt / substeps;
        float gDt = gravity * subDt;
        float faceCap = 0.245f * area / subDt;
        float baseDamp = Mathf.Exp(-viscosity * 5.0f * subDt);
        float windFx = ${fmtF(physics.windDirX)} * windSpeed * 0.0009f * dx;
        float windFz = ${fmtF(windZUnity)} * windSpeed * 0.0009f * dx;

        for (int s = 0; s < substeps; s++)
        {
            // 1) Gestaffelte Flächenflüsse qx, qz
            for (int z = 0; z < gridSize; z++)
            {
                int row = z * gridSize;
                for (int x = 0; x < gridSize; x++)
                {
                    int a = row + x;
                    float ha = _water[a];
                    float etaA = _terrain[a] + ha;

                    if (x < gridSize - 1)
                    {
                        int b = a + 1;
                        float hb = _water[b];
                        float bFace = Mathf.Max(_terrain[a], _terrain[b]);
                        float hAS = Mathf.Max(0f, etaA - bFace);
                        float hBS = Mathf.Max(0f, _terrain[b] + hb - bFace);
                        float hFace = Mathf.Max(hAS, hBS);
                        float q = _qx[a] * baseDamp + gDt * hFace * (hAS - hBS + windFx);
                        float maxOut = hAS > 1e-5f ? ha * faceCap : 0f;
                        float maxIn = hBS > 1e-5f ? -hb * faceCap : 0f;
                        _qx[a] = Mathf.Clamp(q, maxIn, maxOut);
                    }
                    else _qx[a] = 0f;

                    if (z < gridSize - 1)
                    {
                        int b = a + gridSize;
                        float hb = _water[b];
                        float bFace = Mathf.Max(_terrain[a], _terrain[b]);
                        float hAS = Mathf.Max(0f, etaA - bFace);
                        float hBS = Mathf.Max(0f, _terrain[b] + hb - bFace);
                        float hFace = Mathf.Max(hAS, hBS);
                        float q = _qz[a] * baseDamp + gDt * hFace * (hAS - hBS + windFz);
                        float maxOut = hAS > 1e-5f ? ha * faceCap : 0f;
                        float maxIn = hBS > 1e-5f ? -hb * faceCap : 0f;
                        _qz[a] = Mathf.Clamp(q, maxIn, maxOut);
                    }
                    else _qz[a] = 0f;
                }
            }

            // 2) Konservative Höhen-Aktualisierung (exakte Massenerhaltung)
            float dtInvArea = subDt / area;
            for (int z = 0; z < gridSize; z++)
            {
                int row = z * gridSize;
                for (int x = 0; x < gridSize; x++)
                {
                    int i = row + x;
                    float qL = x > 0 ? _qx[i - 1] : 0f;
                    float qR = _qx[i];
                    float qT = z > 0 ? _qz[i - gridSize] : 0f;
                    float qB = _qz[i];
                    _water[i] = Mathf.Max(0f, _water[i] + (qL - qR + qT - qB) * dtInvArea);
                }
            }
        }
    }`;

  const unityScript = `// ============================================================================
// TinyAqua -> Unity C# Transpiler Export
// Solver: ${solverLabel(solver.mode)} | Preset: ${ir.sourcePreset}
// Koordinaten: ${opts.autoConvertCoords ? 'Unity Left-Handed Y-Up (automatisch konvertiert)' : 'Unverändert Y-Up'}
// ============================================================================
using UnityEngine;

[RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
public class TinyAquaWaterSolver : MonoBehaviour
{
    [Header("Simulation (Synchronisiert aus TinyAqua)")]
    [Range(32, 128)] public int gridSize = ${n};
    public float worldSize = ${fmtF(solver.worldSizeMeters)};
    public bool adaptiveCfl = ${solver.adaptiveCfl ? 'true' : 'false'};

    [Header("Physik-Parameter")]
    public float gravity = ${fmtF(physics.gravityMs2)};
    public float waterDensity = ${fmtF(physics.waterDensityKgM3)};
    [Range(0.001f, 0.25f)] public float viscosity = ${fmtF(physics.viscosity)};
    public float surfaceTension = ${fmtF(physics.surfaceTensionNm)};
    public float windSpeed = ${fmtF(physics.windSpeedMs)};
    public float waveAmplitude = ${fmtF(physics.waveAmplitudeM)};
    public float turbulence = ${fmtF(physics.turbulenceStrength)};
    [Range(-20f, 120f)] public float temperatureC = ${fmtF(physics.temperatureC)};

    private Mesh _mesh;
    private Vector3[] _verts;
    private Vector2[] _uvs;
    private Color[] _colors; // r = Wassertiefe, g = Schaum-Hint
    private float[] _terrain;
    private float[] _water;
    private float[] _qx;
    private float[] _qz;
${isParticle ? `    private Vector3[] _pPos;\n    private Vector3[] _pVel;\n` : ''}${isGerstner ? `    private float _simTime;\n` : ''}
    private void Awake()
    {
        int len = gridSize * gridSize;
        _terrain = new float[len];
        _water = new float[len];
        _qx = new float[len];
        _qz = new float[len];

        // Start-Szenario: Dammbruch-Säule auf der linken Seite
        for (int z = 0; z < gridSize; z++)
        {
            for (int x = 0; x < gridSize; x++)
            {
                int i = z * gridSize + x;
                _terrain[i] = 0.08f;
                _water[i] = x < gridSize / 3 ? 1.15f : 0.22f;
            }
        }
${isParticle ? `
        int pCount = ${solver.particleCount};
        _pPos = new Vector3[pCount];
        _pVel = new Vector3[pCount];
        int side = Mathf.CeilToInt(Mathf.Pow(pCount, 1f / 3f));
        for (int i = 0; i < pCount; i++)
        {
            int ix = i % side;
            int iz = (i / side) % side;
            int iy = i / (side * side);
            _pPos[i] = new Vector3(-2.6f + ix * 0.34f, 0.3f + iy * 0.34f, -2.2f + iz * 0.34f);
        }` : ''}
        BuildWaterMesh();
    }

    private void FixedUpdate()
    {
        StepSimulation(Time.fixedDeltaTime);
        SyncMeshVertices();
    }

    /// <summary>Öffentliche API: Erzeugt einen physischen Wasser-Impuls (z.B. Spieler-Sprung oder Boot).</summary>
    public void ApplyImpulse(Vector3 worldPos, float strength = 0.65f, float radius = 0.9f)
    {
        Vector3 local = transform.InverseTransformPoint(worldPos);
        float dx = worldSize / (gridSize - 1);
        float halfW = worldSize * 0.5f;
        for (int z = 1; z < gridSize - 1; z++)
        {
            float wz = z * dx - halfW;
            for (int x = 1; x < gridSize - 1; x++)
            {
                float wx = x * dx - halfW;
                float dist = Vector2.Distance(new Vector2(wx, wz), new Vector2(local.x, local.z));
                if (dist < radius)
                {
                    float w = Mathf.Cos((dist / radius) * Mathf.PI * 0.5f);
                    _water[z * gridSize + x] = Mathf.Max(0f, _water[z * gridSize + x] + strength * w * 0.3f);
                }
            }
        }
    }

${csharpPhysicsStep}

    private void BuildWaterMesh()
    {
        int len = gridSize * gridSize;
        _mesh = new Mesh { name = "TinyAquaWaterMesh" };
        if (len > 65000) _mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;

        _verts = new Vector3[len];
        _uvs = new Vector2[len];
        _colors = new Color[len];
        int[] tris = new int[(gridSize - 1) * (gridSize - 1) * 6];

        float dx = worldSize / (gridSize - 1);
        float halfW = worldSize * 0.5f;
        for (int z = 0; z < gridSize; z++)
        {
            for (int x = 0; x < gridSize; x++)
            {
                int i = z * gridSize + x;
                _verts[i] = new Vector3(x * dx - halfW, _terrain[i] + _water[i], z * dx - halfW);
                _uvs[i] = new Vector2((float)x / (gridSize - 1), (float)z / (gridSize - 1));
            }
        }

        int t = 0;
        for (int z = 0; z < gridSize - 1; z++)
        {
            for (int x = 0; x < gridSize - 1; x++)
            {
                int i = z * gridSize + x;
                tris[t++] = i; tris[t++] = i + gridSize; tris[t++] = i + 1;
                tris[t++] = i + 1; tris[t++] = i + gridSize; tris[t++] = i + gridSize + 1;
            }
        }

        _mesh.vertices = _verts;
        _mesh.uv = _uvs;
        _mesh.colors = _colors;
        _mesh.triangles = tris;
        _mesh.RecalculateNormals();
        GetComponent<MeshFilter>().sharedMesh = _mesh;
    }

    private void SyncMeshVertices()
    {
        for (int i = 0; i < _verts.Length; i++)
        {
            float h = _water[i];
            _verts[i].y = _terrain[i] + h;
            float foam = Mathf.Clamp01((Mathf.Abs(_qx[i]) + Mathf.Abs(_qz[i])) * 6.5f);
            _colors[i] = new Color(h, foam, temperatureC <= 0f ? 1f : 0f, 1f);
        }
        _mesh.vertices = _verts;
        _mesh.colors = _colors;
        _mesh.RecalculateNormals();
    }
}
`;

  const unityShader = `// ============================================================================
// TinyAqua -> Unity URP Physical Water Shader (HLSL)
// Optik: Pope & Fry (1997) Beer-Lambert Absorption + IAPWS Fresnel (IOR=${fmt(optics.ior, 3)})
// ============================================================================
Shader "TinyAqua/PhysicalWaterURP"
{
    Properties
    {
        _AbsorptionRGB ("Beer-Lambert Absorption (1/m)", Vector) = (${fmt(optics.absorptionRgbPerMeter[0], 3)}, ${fmt(optics.absorptionRgbPerMeter[1], 3)}, ${fmt(optics.absorptionRgbPerMeter[2], 3)}, 0)
        _ShallowColor  ("Shallow Water Tint", Color) = (${fmt(optics.shallowColorRgb[0], 3)}, ${fmt(optics.shallowColorRgb[1], 3)}, ${fmt(optics.shallowColorRgb[2], 3)}, 1)
        _DeepColor     ("Deep Water Tint", Color) = (${fmt(optics.deepColorRgb[0], 3)}, ${fmt(optics.deepColorRgb[1], 3)}, ${fmt(optics.deepColorRgb[2], 3)}, 1)
        _WaterF0       ("Fresnel F0 (Air->Water)", Range(0.01, 0.1)) = ${fmt(optics.f0, 4)}
        _FoamColor     ("Whitewater Foam", Color) = (0.94, 0.98, 1.0, 1.0)
        _Smoothness    ("Micro-Roughness Smoothness", Range(0.5, 0.99)) = 0.94
        _RippleSpeed   ("Wind Ripple Speed", Float) = ${fmt(0.4 + physics.windSpeedMs * 0.12, 3)}
    }

    SubShader
    {
        Tags { "RenderType"="Transparent" "Queue"="Transparent" "RenderPipeline"="UniversalPipeline" }
        Blend SrcAlpha OneMinusSrcAlpha
        ZWrite Off
        Cull Off

        Pass
        {
            Name "TinyAquaForward"
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
                float4 color      : COLOR; // r = Tiefe, g = Schaum, b = Eis-Faktor
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 worldPos   : TEXCOORD0;
                float3 worldNormal: TEXCOORD1;
                float2 uv         : TEXCOORD2;
                float4 waterData  : TEXCOORD3;
            };

            CBUFFER_START(UnityPerMaterial)
                float4 _AbsorptionRGB;
                float4 _ShallowColor;
                float4 _DeepColor;
                float4 _FoamColor;
                float _WaterF0;
                float _Smoothness;
                float _RippleSpeed;
            CBUFFER_END

            Varyings vert(Attributes IN)
            {
                Varyings OUT;
                VertexPositionInputs posInputs = GetVertexPositionInputs(IN.positionOS.xyz);
                OUT.positionCS = posInputs.positionCS;
                OUT.worldPos = posInputs.positionWS;
                OUT.worldNormal = TransformObjectToWorldNormal(IN.normalOS);
                OUT.uv = IN.uv;
                OUT.waterData = IN.color;
                return OUT;
            }

            float3 MicroRippleNormal(float2 p, float t)
            {
                float2 wind = float2(${fmtFloat(physics.windDirX)}, ${fmtFloat(windZUnity)});
                float w1 = sin(dot(p * 4.2, wind) - t * 2.1);
                float w2 = cos(dot(p * 7.5, float2(-wind.y, wind.x)) - t * 3.1);
                return normalize(float3(w1 * 0.045, 1.0, w2 * 0.045));
            }

            half4 frag(Varyings IN) : SV_Target
            {
                float depth = max(0.001, IN.waterData.r);
                float foamMask = saturate(IN.waterData.g);
                float iceMask = saturate(IN.waterData.b);

                float3 V = normalize(GetWorldSpaceViewDir(IN.worldPos));
                float3 N = normalize(IN.worldNormal + (MicroRippleNormal(IN.worldPos.xz, _Time.y * _RippleSpeed) - float3(0, 1, 0)) * (1.0 - iceMask));
                Light mainLight = GetMainLight();
                float3 L = normalize(mainLight.direction);
                float3 H = normalize(L + V);

                // 1) Schlick-Fresnel (F0 = ((n-1)/(n+1))^2 = 0.0204)
                float NdotV = saturate(dot(N, V));
                float fresnel = _WaterF0 + (1.0 - _WaterF0) * pow(1.0 - NdotV, 5.0);

                // 2) Snell-Brechungspfad & Pope-Fry Beer-Lambert Transmittanz
                float eta = 1.0 / ${fmt(optics.ior, 3)};
                float cosT = sqrt(max(0.06, 1.0 - eta * eta * max(0.0, 1.0 - NdotV * NdotV)));
                float opticalPath = depth / cosT;
                float3 transmittance = exp(-_AbsorptionRGB.rgb * opticalPath);

                // 3) Volumenstreuung + Himmelsreflexion + GGX-Sonnenreflex
                float3 waterBody = lerp(_DeepColor.rgb, _ShallowColor.rgb, transmittance);
                float3 skyReflect = lerp(float3(0.42, 0.62, 0.82), float3(0.84, 0.92, 1.0), pow(1.0 - NdotV, 2.0));
                float specPower = lerp(320.0, 48.0, iceMask);
                float spec = pow(saturate(dot(N, H)), specPower) * mainLight.color.r * 2.2;

                float3 col = lerp(waterBody, skyReflect, fresnel) + spec * (1.0 - foamMask * 0.6);
                col = lerp(col, _FoamColor.rgb, foamMask * 0.82);

                float alpha = saturate(1.0 - dot(transmittance, float3(0.33, 0.34, 0.33)) * (1.0 - fresnel) + foamMask * 0.55 + iceMask * 0.45);
                return half4(col, clamp(alpha, 0.14, 0.98));
            }
            ENDHLSL
        }
    }
}
`;

  const unityCompute = `// ============================================================================
// TinyAqua -> Unity GPU Compute Shader (Arakawa-C SWE / Wave Step)
// ============================================================================
#pragma kernel StepFluxes
#pragma kernel StepHeight

cbuffer SimParams
{
    uint GridSize;
    float Dt;
    float Dx;
    float Gravity;
    float Damping;
    float WindFx;
    float WindFz;
};

StructuredBuffer<float> TerrainBuf;
RWStructuredBuffer<float> WaterBuf;
RWStructuredBuffer<float> FluxXBuf;
RWStructuredBuffer<float> FluxZBuf;

[numthreads(8, 8, 1)]
void StepFluxes(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= GridSize || id.y >= GridSize) return;
    uint a = id.y * GridSize + id.x;
    float ha = WaterBuf[a];
    float etaA = TerrainBuf[a] + ha;
    float faceCap = 0.245 * (Dx * Dx) / max(1e-5, Dt);
    float gDt = Gravity * Dt;

    if (id.x + 1 < GridSize)
    {
        uint b = a + 1;
        float hb = WaterBuf[b];
        float bFace = max(TerrainBuf[a], TerrainBuf[b]);
        float hAS = max(0.0, etaA - bFace);
        float hBS = max(0.0, TerrainBuf[b] + hb - bFace);
        float q = FluxXBuf[a] * Damping + gDt * max(hAS, hBS) * (hAS - hBS + WindFx);
        FluxXBuf[a] = clamp(q, hBS > 1e-5 ? -hb * faceCap : 0.0, hAS > 1e-5 ? ha * faceCap : 0.0);
    }
    if (id.y + 1 < GridSize)
    {
        uint b = a + GridSize;
        float hb = WaterBuf[b];
        float bFace = max(TerrainBuf[a], TerrainBuf[b]);
        float hAS = max(0.0, etaA - bFace);
        float hBS = max(0.0, TerrainBuf[b] + hb - bFace);
        float q = FluxZBuf[a] * Damping + gDt * max(hAS, hBS) * (hAS - hBS + WindFz);
        FluxZBuf[a] = clamp(q, hBS > 1e-5 ? -hb * faceCap : 0.0, hAS > 1e-5 ? ha * faceCap : 0.0);
    }
}

[numthreads(8, 8, 1)]
void StepHeight(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= GridSize || id.y >= GridSize) return;
    uint i = id.y * GridSize + id.x;
    float qL = id.x > 0 ? FluxXBuf[i - 1] : 0.0;
    float qR = id.x + 1 < GridSize ? FluxXBuf[i] : 0.0;
    float qT = id.y > 0 ? FluxZBuf[i - GridSize] : 0.0;
    float qB = id.y + 1 < GridSize ? FluxZBuf[i] : 0.0;
    WaterBuf[i] = max(0.0, WaterBuf[i] + (qL - qR + qT - qB) * (Dt / (Dx * Dx)));
}
`;

  const readme = `# TinyAqua -> Unity (URP) Integration

1. Kopiere \`TinyAquaWaterSolver.cs\`, \`TinyAquaWaterURP.shader\` (und optional \`TinyAquaWaterCompute.compute\`) in deinen Unity-Ordner \`Assets/TinyAqua/\`.
2. Erstelle ein neues Material mit Shader **TinyAqua/PhysicalWaterURP**.
3. Erstelle ein leeres GameObject, füge die Komponente **TinyAquaWaterSolver** hinzu und weise dem MeshRenderer das Wasser-Material zu.
4. Starte den Play-Mode — alle Parameter (${solver.mode.toUpperCase()}, ${n}×${n}, g=${fmt(physics.gravityMs2, 2)} m/s², T=${fmt(physics.temperatureC, 1)} °C) sind direkt im Inspector anpassbar.
5. Interaktion aus deinem Spielcode: \`waterSolver.ApplyImpulse(hit.point, 0.8f, 1.0f);\`.
`;

  const files: GeneratedEngineFile[] = [];
  if (opts.includePhysics) {
    files.push({
      id: 'unity-cs',
      filename: 'TinyAquaWaterSolver.cs',
      label: 'C# Solver',
      language: 'csharp',
      mimeType: 'text/plain',
      content: unityScript,
    });
  }
  if (opts.includeShader) {
    files.push({
      id: 'unity-shader',
      filename: 'TinyAquaWaterURP.shader',
      label: 'URP Shader',
      language: 'hlsl',
      mimeType: 'text/plain',
      content: unityShader,
    });
  }
  if (opts.includePhysics) {
    files.push({
      id: 'unity-compute',
      filename: 'TinyAquaWaterCompute.compute',
      label: 'Compute HLSL',
      language: 'hlsl',
      mimeType: 'text/plain',
      content: unityCompute,
    });
  }
  files.push({
    id: 'unity-readme',
    filename: 'README_Unity.md',
    label: 'Anleitung',
    language: 'markdown',
    mimeType: 'text/markdown',
    content: readme,
  });

  return { files, translations };
}

// ============================================================================
// 2. UNREAL ENGINE 5 — C++ AActor + ProceduralMesh + HLSL Material Custom Node
// ============================================================================
function generateUnrealFiles(
  ir: WaterSimulationIR,
  opts: EngineExportOptions,
): { files: GeneratedEngineFile[]; translations: TranslationStep[] } {
  const { solver, physics, optics } = ir;
  const scale = opts.autoConvertCoords ? 100.0 : 1.0;
  const unitLabel = opts.autoConvertCoords ? 'cm (×100 automatisch)' : 'm';
  const worldUe = solver.worldSizeMeters * scale;
  const gravUe = physics.gravityMs2 * scale;
  const absPerCm = optics.absorptionRgbPerMeter.map((v) => v / scale);

  const translations: TranslationStep[] = [
    {
      category: 'Koordinaten & Einheiten',
      source: 'Right-Handed Y-Up · Meter',
      target: opts.autoConvertCoords
        ? 'UE5 Left-Handed Z-Up · Zentimeter (×100, Y↔Z getauscht)'
        : 'Unverändert (Meter)',
    },
    {
      category: 'Gravitation',
      source: `${fmt(physics.gravityMs2, 2)} m/s²`,
      target: `${fmt(gravUe, 1)} ${opts.autoConvertCoords ? 'cm/s²' : 'm/s²'}`,
    },
    {
      category: 'Optik-Absorption',
      source: `σ = [${optics.absorptionRgbPerMeter.map((v) => fmt(v, 3)).join(', ')}] m⁻¹`,
      target: `σ = [${absPerCm.map((v) => fmt(v, 5)).join(', ')}] ${opts.autoConvertCoords ? 'cm⁻¹' : 'm⁻¹'}`,
    },
    {
      category: 'Engine-Bridge',
      source: 'TinyAqua WaterEngine',
      target: 'UProceduralMeshComponent (AActor) + HLSL Material Node',
    },
  ];

  const headerCpp = `// ============================================================================
// TinyAqua -> Unreal Engine 5 C++ Header (AActor + UProceduralMeshComponent)
// Solver: ${solverLabel(solver.mode)} | Einheiten: ${unitLabel}
// ============================================================================
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ProceduralMeshComponent.h"
#include "TinyAquaWaterActor.generated.h"

UCLASS()
class YOURGAME_API ATinyAquaWaterActor : public AActor
{
    GENERATED_BODY()

public:
    ATinyAquaWaterActor();

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "TinyAqua")
    UProceduralMeshComponent* WaterMesh;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TinyAqua|Simulation")
    int32 GridSize = ${solver.gridSize};

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TinyAqua|Simulation")
    float WorldSizeUnits = ${fmtF(worldUe, 1)}; // ${unitLabel}

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TinyAqua|Physics")
    float Gravity = ${fmtF(gravUe, opts.autoConvertCoords ? 1 : 2)}; // ${opts.autoConvertCoords ? 'cm/s^2' : 'm/s^2'}

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TinyAqua|Physics")
    float Viscosity = ${fmtF(physics.viscosity)};

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TinyAqua|Physics")
    float WindSpeed = ${fmtF(physics.windSpeedMs * scale, 1)};

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TinyAqua|Physics")
    float TemperatureC = ${fmtF(physics.temperatureC, 1)};

    UFUNCTION(BlueprintCallable, Category = "TinyAqua")
    void ApplyWaterImpulse(FVector WorldLocation, float Strength = ${fmtF(0.65 * scale, 1)}, float Radius = ${fmtF(0.95 * scale, 1)});

protected:
    virtual void BeginPlay() override;
    virtual void Tick(float DeltaTime) override;

private:
    TArray<float> Terrain;
    TArray<float> Water;
    TArray<float> FluxX;
    TArray<float> FluxY;
    TArray<FVector> Vertices;
    TArray<FVector> Normals;
    TArray<FVector2D> UVs;
    TArray<FLinearColor> VertexColors;
    TArray<int32> Triangles;

    void StepPhysics(float Dt);
    void UpdateWaterMesh();
};
`;

  const sourceCpp = `// ============================================================================
// TinyAqua -> Unreal Engine 5 C++ Implementation
// Automatisch übersetzt: Y-Up (m) -> UE5 Z-Up (${unitLabel})
// ============================================================================
#include "TinyAquaWaterActor.h"

ATinyAquaWaterActor::ATinyAquaWaterActor()
{
    PrimaryActorTick.bCanEverTick = true;
    WaterMesh = CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("TinyAquaWaterMesh"));
    RootComponent = WaterMesh;
    WaterMesh->bUseAsyncCooking = false;
}

void ATinyAquaWaterActor::BeginPlay()
{
    Super::BeginPlay();

    const int32 Len = GridSize * GridSize;
    Terrain.Init(${fmtF(0.08 * scale, 2)}, Len);
    Water.SetNumZeroed(Len);
    FluxX.SetNumZeroed(Len);
    FluxY.SetNumZeroed(Len);
    Vertices.SetNum(Len);
    Normals.Init(FVector::UpVector, Len);
    UVs.SetNum(Len);
    VertexColors.SetNum(Len);

    const float Dx = WorldSizeUnits / (GridSize - 1);
    const float HalfW = WorldSizeUnits * 0.5f;

    for (int32 y = 0; y < GridSize; ++y)
    {
        for (int32 x = 0; x < GridSize; ++x)
        {
            const int32 i = y * GridSize + x;
            Water[i] = (x < GridSize / 3) ? ${fmtF(1.15 * scale, 2)} : ${fmtF(0.22 * scale, 2)};
            // UE5 Z-Up: (X, Y) = horizontale Ebene, Z = Höhe
            Vertices[i] = FVector(x * Dx - HalfW, y * Dx - HalfW, Terrain[i] + Water[i]);
            UVs[i] = FVector2D((float)x / (GridSize - 1), (float)y / (GridSize - 1));
            VertexColors[i] = FLinearColor(Water[i] / ${fmtF(scale, 1)}, 0.f, TemperatureC <= 0.f ? 1.f : 0.f, 1.f);
        }
    }

    Triangles.Reserve((GridSize - 1) * (GridSize - 1) * 6);
    for (int32 y = 0; y < GridSize - 1; ++y)
    {
        for (int32 x = 0; x < GridSize - 1; ++x)
        {
            const int32 i = y * GridSize + x;
            Triangles.Add(i); Triangles.Add(i + GridSize); Triangles.Add(i + 1);
            Triangles.Add(i + 1); Triangles.Add(i + GridSize); Triangles.Add(i + GridSize + 1);
        }
    }

    WaterMesh->CreateMeshSection_LinearColor(0, Vertices, Triangles, Normals, UVs, VertexColors, TArray<FProcMeshTangent>(), false);
}

void ATinyAquaWaterActor::Tick(float DeltaTime)
{
    Super::Tick(DeltaTime);
    StepPhysics(FMath::Min(DeltaTime, 1.0f / 60.0f));
    UpdateWaterMesh();
}

void ATinyAquaWaterActor::ApplyWaterImpulse(FVector WorldLocation, float Strength, float Radius)
{
    const FVector Local = GetActorTransform().InverseTransformPosition(WorldLocation);
    const float Dx = WorldSizeUnits / (GridSize - 1);
    const float HalfW = WorldSizeUnits * 0.5f;
    for (int32 y = 1; y < GridSize - 1; ++y)
    {
        const float wy = y * Dx - HalfW;
        for (int32 x = 1; x < GridSize - 1; ++x)
        {
            const float wx = x * Dx - HalfW;
            const float Dist = FVector2D::Distance(FVector2D(wx, wy), FVector2D(Local.X, Local.Y));
            if (Dist < Radius)
            {
                const float W = FMath::Cos((Dist / Radius) * HALF_PI);
                Water[y * GridSize + x] = FMath::Max(0.f, Water[y * GridSize + x] + Strength * W * 0.3f);
            }
        }
    }
}

void ATinyAquaWaterActor::StepPhysics(float Dt)
{
    const float Dx = WorldSizeUnits / (GridSize - 1);
    const float Area = Dx * Dx;
    float MaxH = 1.0f;
    for (float H : Water) MaxH = FMath::Max(MaxH, H);

    const int32 Substeps = FMath::Clamp(FMath::CeilToInt((1.6f * FMath::Sqrt(Gravity * MaxH) * Dt) / (0.44f * Dx)), 1, 8);
    const float SubDt = Dt / Substeps;
    const float GDt = Gravity * SubDt;
    const float FaceCap = 0.245f * Area / SubDt;
    const float BaseDamp = FMath::Exp(-Viscosity * 5.0f * SubDt);
    const float WindFx = ${fmtF(physics.windDirX)} * WindSpeed * 0.0009f * Dx;
    const float WindFy = ${fmtF(physics.windDirZ)} * WindSpeed * 0.0009f * Dx;

    for (int32 s = 0; s < Substeps; ++s)
    {
        for (int32 y = 0; y < GridSize; ++y)
        {
            const int32 Row = y * GridSize;
            for (int32 x = 0; x < GridSize; ++x)
            {
                const int32 A = Row + x;
                const float Ha = Water[A];
                const float EtaA = Terrain[A] + Ha;

                if (x + 1 < GridSize)
                {
                    const int32 B = A + 1;
                    const float Hb = Water[B];
                    const float BFace = FMath::Max(Terrain[A], Terrain[B]);
                    const float HAS = FMath::Max(0.f, EtaA - BFace);
                    const float HBS = FMath::Max(0.f, Terrain[B] + Hb - BFace);
                    const float Q = FluxX[A] * BaseDamp + GDt * FMath::Max(HAS, HBS) * (HAS - HBS + WindFx);
                    FluxX[A] = FMath::Clamp(Q, HBS > 1e-4f ? -Hb * FaceCap : 0.f, HAS > 1e-4f ? Ha * FaceCap : 0.f);
                }
                if (y + 1 < GridSize)
                {
                    const int32 B = A + GridSize;
                    const float Hb = Water[B];
                    const float BFace = FMath::Max(Terrain[A], Terrain[B]);
                    const float HAS = FMath::Max(0.f, EtaA - BFace);
                    const float HBS = FMath::Max(0.f, Terrain[B] + Hb - BFace);
                    const float Q = FluxY[A] * BaseDamp + GDt * FMath::Max(HAS, HBS) * (HAS - HBS + WindFy);
                    FluxY[A] = FMath::Clamp(Q, HBS > 1e-4f ? -Hb * FaceCap : 0.f, HAS > 1e-4f ? Ha * FaceCap : 0.f);
                }
            }
        }

        const float DtInvArea = SubDt / Area;
        for (int32 y = 0; y < GridSize; ++y)
        {
            const int32 Row = y * GridSize;
            for (int32 x = 0; x < GridSize; ++x)
            {
                const int32 I = Row + x;
                const float QL = x > 0 ? FluxX[I - 1] : 0.f;
                const float QR = x + 1 < GridSize ? FluxX[I] : 0.f;
                const float QT = y > 0 ? FluxY[I - GridSize] : 0.f;
                const float QB = y + 1 < GridSize ? FluxY[I] : 0.f;
                Water[I] = FMath::Max(0.f, Water[I] + (QL - QR + QT - QB) * DtInvArea);
            }
        }
    }
}

void ATinyAquaWaterActor::UpdateWaterMesh()
{
    const float InvTwoDx = 0.5f / (WorldSizeUnits / (GridSize - 1));
    for (int32 y = 0; y < GridSize; ++y)
    {
        for (int32 x = 0; x < GridSize; ++x)
        {
            const int32 I = y * GridSize + x;
            Vertices[I].Z = Terrain[I] + Water[I];
            const float hL = Terrain[y * GridSize + FMath::Max(0, x - 1)] + Water[y * GridSize + FMath::Max(0, x - 1)];
            const float hR = Terrain[y * GridSize + FMath::Min(GridSize - 1, x + 1)] + Water[y * GridSize + FMath::Min(GridSize - 1, x + 1)];
            const float hD = Terrain[FMath::Max(0, y - 1) * GridSize + x] + Water[FMath::Max(0, y - 1) * GridSize + x];
            const float hU = Terrain[FMath::Min(GridSize - 1, y + 1) * GridSize + x] + Water[FMath::Min(GridSize - 1, y + 1) * GridSize + x];
            Normals[I] = FVector((hL - hR) * InvTwoDx, (hD - hU) * InvTwoDx, 1.f).GetSafeNormal();
            VertexColors[I].R = Water[I] / ${fmtF(scale, 1)};
        }
    }
    WaterMesh->UpdateMeshSection_LinearColor(0, Vertices, Normals, UVs, VertexColors, TArray<FProcMeshTangent>());
}
`;

  const ueHlslNode = `// ============================================================================
// TinyAqua -> Unreal Engine 5 Material Custom Node (HLSL)
// Inputs: WorldNormal (float3), CameraVector (float3), WaterDepthM (float), FoamMask (float)
// Output: float4 (RGB = Wasserfarbe, A = Opacity)
// ============================================================================
float3 N = normalize(WorldNormal);
float3 V = normalize(CameraVector);
float NdotV = saturate(dot(N, V));

// 1) Physikalischer Schlick-Fresnel (IOR = ${fmt(optics.ior, 3)}, F0 = ${fmt(optics.f0, 4)})
float F0 = ${fmtFloat(optics.f0, 4)};
float Fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

// 2) Snell-Brechungspfad & Pope-Fry Beer-Lambert Absorption (m^-1)
float Eta = 1.0 / ${fmtFloat(optics.ior, 3)};
float CosT = sqrt(max(0.06, 1.0 - Eta * Eta * max(0.0, 1.0 - NdotV * NdotV)));
float OpticalPathM = max(0.001, WaterDepthM) / CosT;
float3 SigmaRGB = float3(${fmtFloat(optics.absorptionRgbPerMeter[0], 3)}, ${fmtFloat(optics.absorptionRgbPerMeter[1], 3)}, ${fmtFloat(optics.absorptionRgbPerMeter[2], 3)});
float3 Transmittance = exp(-SigmaRGB * OpticalPathM);

float3 ShallowCol = float3(${fmtFloat(optics.shallowColorRgb[0], 3)}, ${fmtFloat(optics.shallowColorRgb[1], 3)}, ${fmtFloat(optics.shallowColorRgb[2], 3)});
float3 DeepCol    = float3(${fmtFloat(optics.deepColorRgb[0], 3)}, ${fmtFloat(optics.deepColorRgb[1], 3)}, ${fmtFloat(optics.deepColorRgb[2], 3)});
float3 SkyCol     = lerp(float3(0.38, 0.58, 0.80), float3(0.86, 0.93, 1.0), pow(1.0 - NdotV, 2.0));

float3 Body = lerp(DeepCol, ShallowCol, Transmittance);
float3 FinalRGB = lerp(Body, SkyCol, Fresnel);
FinalRGB = lerp(FinalRGB, float3(0.95, 0.98, 1.0), saturate(FoamMask) * 0.82);

float Opacity = clamp(1.0 - dot(Transmittance, float3(0.33, 0.34, 0.33)) * (1.0 - Fresnel) + FoamMask * 0.5, 0.14, 0.98);
return float4(FinalRGB, Opacity);
`;

  const readme = `# TinyAqua -> Unreal Engine 5 Integration

1. Füge in deiner \`*.Build.cs\` das Modul \`"ProceduralMeshComponent"\` zu \`PublicDependencyModuleNames\` hinzu.
2. Kopiere \`TinyAquaWaterActor.h\` und \`TinyAquaWaterActor.cpp\` in \`Source/YourGame/\` und passe \`YOURGAME_API\` an deinen Projekt-Namen an.
3. Erstelle ein Translucent-Material (Single Layer Water oder Surface TranslucentVolume), füge einen **Custom HLSL Node** ein und kopiere \`TinyAquaWaterMaterial.hlsl\` hinein.
4. Platziere **ATinyAquaWaterActor** im Level — Koordinaten wurden automatisch von Meter (Y-Up) auf **UE5 Zentimeter (Z-Up, ×100)** umgerechnet.
`;

  const files: GeneratedEngineFile[] = [];
  if (opts.includePhysics) {
    files.push(
      {
        id: 'ue5-h',
        filename: 'TinyAquaWaterActor.h',
        label: 'C++ Header (.h)',
        language: 'cpp',
        mimeType: 'text/plain',
        content: headerCpp,
      },
      {
        id: 'ue5-cpp',
        filename: 'TinyAquaWaterActor.cpp',
        label: 'C++ Actor (.cpp)',
        language: 'cpp',
        mimeType: 'text/plain',
        content: sourceCpp,
      },
    );
  }
  if (opts.includeShader) {
    files.push({
      id: 'ue5-hlsl',
      filename: 'TinyAquaWaterMaterial.hlsl',
      label: 'Material HLSL',
      language: 'hlsl',
      mimeType: 'text/plain',
      content: ueHlslNode,
    });
  }
  files.push({
    id: 'ue5-readme',
    filename: 'README_Unreal5.md',
    label: 'Anleitung',
    language: 'markdown',
    mimeType: 'text/markdown',
    content: readme,
  });

  return { files, translations };
}

// ============================================================================
// 3. GODOT 4 — GDScript MeshInstance3D + Godot Spatial Shader (.gdshader)
// ============================================================================
function generateGodotFiles(
  ir: WaterSimulationIR,
  opts: EngineExportOptions,
): { files: GeneratedEngineFile[]; translations: TranslationStep[] } {
  const { solver, physics, optics } = ir;
  const translations: TranslationStep[] = [
    {
      category: 'Koordinaten',
      source: 'Right-Handed Y-Up (m)',
      target: 'Godot 4 Right-Handed Y-Up (m · 1:1 kompatibel)',
    },
    {
      category: 'Physik-Kernel',
      source: `Float32Array (${solver.mode.toUpperCase()})`,
      target: 'PackedFloat32Array + _physics_process() in GDScript',
    },
    {
      category: 'Optik-Shader',
      source: 'GLSL Fragment Shader',
      target: 'Godot 4 shader_type spatial (ALBEDO, ROUGHNESS, ALPHA)',
    },
  ];

  const gdScript = `# ============================================================================
# TinyAqua -> Godot 4 GDScript Water Controller
# Solver: ${solverLabel(solver.mode)} | Preset: ${ir.sourcePreset}
# ============================================================================
extends MeshInstance3D
class_name TinyAquaWater

@export_range(32, 96, 16) var grid_size: int = ${solver.gridSize}
@export var world_size: float = ${fmtFloat(solver.worldSizeMeters)}
@export var gravity: float = ${fmtFloat(physics.gravityMs2)}
@export_range(0.001, 0.25, 0.001) var viscosity: float = ${fmtFloat(physics.viscosity)}
@export var wind_speed: float = ${fmtFloat(physics.windSpeedMs)}
@export var wave_amplitude: float = ${fmtFloat(physics.waveAmplitudeM)}
@export_range(-20.0, 120.0, 1.0) var temperature_c: float = ${fmtFloat(physics.temperatureC)}

var _terrain := PackedFloat32Array()
var _water := PackedFloat32Array()
var _qx := PackedFloat32Array()
var _qz := PackedFloat32Array()
var _verts := PackedVector3Array()
var _normals := PackedVector3Array()
var _uvs := PackedVector2Array()
var _colors := PackedColorArray()
var _indices := PackedInt32Array()
var _array_mesh := ArrayMesh.new()
var _sim_time: float = 0.0

func _ready() -> void:
\tvar total := grid_size * grid_size
\t_terrain.resize(total)
\t_water.resize(total)
\t_qx.resize(total)
\t_qz.resize(total)
\t_verts.resize(total)
\t_normals.resize(total)
\t_uvs.resize(total)
\t_colors.resize(total)

\tvar dx := world_size / float(grid_size - 1)
\tvar half_w := world_size * 0.5
\tfor z in range(grid_size):
\t\tfor x in range(grid_size):
\t\t\tvar i := z * grid_size + x
\t\t\t_terrain[i] = 0.08
\t\t\t_water[i] = 1.15 if x < grid_size / 3 else 0.22
\t\t\t_verts[i] = Vector3(x * dx - half_w, _terrain[i] + _water[i], z * dx - half_w)
\t\t\t_normals[i] = Vector3.UP
\t\t\t_uvs[i] = Vector2(float(x) / float(grid_size - 1), float(z) / float(grid_size - 1))
\t\t\t_colors[i] = Color(_water[i], 0.0, 1.0 if temperature_c <= 0.0 else 0.0, 1.0)

\tfor z in range(grid_size - 1):
\t\tfor x in range(grid_size - 1):
\t\t\tvar i := z * grid_size + x
\t\t\t_indices.append_array([i, i + 1, i + grid_size, i + 1, i + grid_size + 1, i + grid_size])

\tmesh = _array_mesh
\t_rebuild_mesh()

func _physics_process(delta: float) -> void:
\t_step_physics(minf(delta, 1.0 / 60.0))
\t_rebuild_mesh()

func apply_impulse(world_pos: Vector3, strength: float = 0.65, radius: float = 0.95) -> void:
\tvar local := to_local(world_pos)
\tvar dx := world_size / float(grid_size - 1)
\tvar half_w := world_size * 0.5
\tfor z in range(1, grid_size - 1):
\t\tvar wz := z * dx - half_w
\t\tfor x in range(1, grid_size - 1):
\t\t\tvar wx := x * dx - half_w
\t\t\tvar dist := Vector2(wx - local.x, wz - local.z).length()
\t\t\tif dist < radius:
\t\t\t\tvar w := cos((dist / radius) * PI * 0.5)
\t\t\t\t_water[z * grid_size + x] = maxf(0.0, _water[z * grid_size + x] + strength * w * 0.3)

func _step_physics(dt: float) -> void:
\t_sim_time += dt
\tvar dx := world_size / float(grid_size - 1)
\tvar area := dx * dx
\tvar substeps := 2
\tvar sub_dt := dt / float(substeps)
\tvar g_dt := gravity * sub_dt
\tvar face_cap := 0.245 * area / sub_dt
\tvar damp := exp(-viscosity * 5.0 * sub_dt)
\tvar wind_fx := ${fmtFloat(physics.windDirX)} * wind_speed * 0.0009 * dx
\tvar wind_fz := ${fmtFloat(physics.windDirZ)} * wind_speed * 0.0009 * dx

\tfor _s in range(substeps):
\t\tfor z in range(grid_size):
\t\t\tvar row := z * grid_size
\t\t\tfor x in range(grid_size):
\t\t\t\tvar a := row + x
\t\t\t\tvar ha := _water[a]
\t\t\t\tvar eta_a := _terrain[a] + ha
\t\t\t\tif x < grid_size - 1:
\t\t\t\t\tvar b := a + 1
\t\t\t\t\tvar hb := _water[b]
\t\t\t\t\tvar b_face := maxf(_terrain[a], _terrain[b])
\t\t\t\t\tvar h_as := maxf(0.0, eta_a - b_face)
\t\t\t\t\tvar h_bs := maxf(0.0, _terrain[b] + hb - b_face)
\t\t\t\t\tvar q := _qx[a] * damp + g_dt * maxf(h_as, h_bs) * (h_as - h_bs + wind_fx)
\t\t\t\t\t_qx[a] = clampf(q, -hb * face_cap if h_bs > 1e-5 else 0.0, ha * face_cap if h_as > 1e-5 else 0.0)
\t\t\t\tif z < grid_size - 1:
\t\t\t\t\tvar b := a + grid_size
\t\t\t\t\tvar hb := _water[b]
\t\t\t\t\tvar b_face := maxf(_terrain[a], _terrain[b])
\t\t\t\t\tvar h_as := maxf(0.0, eta_a - b_face)
\t\t\t\t\tvar h_bs := maxf(0.0, _terrain[b] + hb - b_face)
\t\t\t\t\tvar q := _qz[a] * damp + g_dt * maxf(h_as, h_bs) * (h_as - h_bs + wind_fz)
\t\t\t\t\t_qz[a] = clampf(q, -hb * face_cap if h_bs > 1e-5 else 0.0, ha * face_cap if h_as > 1e-5 else 0.0)

\t\tvar dt_inv_area := sub_dt / area
\t\tfor z in range(grid_size):
\t\t\tvar row := z * grid_size
\t\t\tfor x in range(grid_size):
\t\t\t\tvar i := row + x
\t\t\t\tvar ql := _qx[i - 1] if x > 0 else 0.0
\t\t\t\tvar qr := _qx[i] if x < grid_size - 1 else 0.0
\t\t\t\tvar qt := _qz[i - grid_size] if z > 0 else 0.0
\t\t\t\tvar qb := _qz[i] if z < grid_size - 1 else 0.0
\t\t\t\t_water[i] = maxf(0.0, _water[i] + (ql - qr + qt - qb) * dt_inv_area)

func _rebuild_mesh() -> void:
\tvar inv_2dx := 0.5 / (world_size / float(grid_size - 1))
\tfor z in range(grid_size):
\t\tfor x in range(grid_size):
\t\t\tvar i := z * grid_size + x
\t\t\tvar h := _water[i]
\t\t\t_verts[i].y = _terrain[i] + h
\t\t\tvar h_l := _terrain[z * grid_size + maxi(0, x - 1)] + _water[z * grid_size + maxi(0, x - 1)]
\t\t\tvar h_r := _terrain[z * grid_size + mini(grid_size - 1, x + 1)] + _water[z * grid_size + mini(grid_size - 1, x + 1)]
\t\t\tvar h_t := _terrain[maxi(0, z - 1) * grid_size + x] + _water[maxi(0, z - 1) * grid_size + x]
\t\t\tvar h_b := _terrain[mini(grid_size - 1, z + 1) * grid_size + x] + _water[mini(grid_size - 1, z + 1) * grid_size + x]
\t\t\t_normals[i] = Vector3((h_l - h_r) * inv_2dx, 1.0, (h_t - h_b) * inv_2dx).normalized()
\t\t\tvar foam := clampf((absf(_qx[i]) + absf(_qz[i])) * 6.5, 0.0, 1.0)
\t\t\t_colors[i] = Color(h, foam, 1.0 if temperature_c <= 0.0 else 0.0, 1.0)

\t_array_mesh.clear_surfaces()
\tvar arrays := []
\tarrays.resize(Mesh.ARRAY_MAX)
\tarrays[Mesh.ARRAY_VERTEX] = _verts
\tarrays[Mesh.ARRAY_NORMAL] = _normals
\tarrays[Mesh.ARRAY_TEX_UV] = _uvs
\tarrays[Mesh.ARRAY_COLOR] = _colors
\tarrays[Mesh.ARRAY_INDEX] = _indices
\t_array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
`;

  const gdShader = `// ============================================================================
// TinyAqua -> Godot 4 Spatial PBR Water Shader (.gdshader)
// Optik: Pope & Fry Beer-Lambert Absorption + IAPWS Fresnel (IOR=${fmt(optics.ior, 3)})
// ============================================================================
shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, specular_schlick_ggx;

uniform vec3 absorption_rgb = vec3(${fmtFloat(optics.absorptionRgbPerMeter[0], 3)}, ${fmtFloat(optics.absorptionRgbPerMeter[1], 3)}, ${fmtFloat(optics.absorptionRgbPerMeter[2], 3)});
uniform vec3 shallow_color : source_color = vec3(${fmtFloat(optics.shallowColorRgb[0], 3)}, ${fmtFloat(optics.shallowColorRgb[1], 3)}, ${fmtFloat(optics.shallowColorRgb[2], 3)});
uniform vec3 deep_color : source_color = vec3(${fmtFloat(optics.deepColorRgb[0], 3)}, ${fmtFloat(optics.deepColorRgb[1], 3)}, ${fmtFloat(optics.deepColorRgb[2], 3)});
uniform vec3 foam_color : source_color = vec3(0.95, 0.98, 1.0);
uniform float water_f0 = ${fmtFloat(optics.f0, 4)};
uniform float ripple_speed = ${fmtFloat(0.4 + physics.windSpeedMs * 0.12, 3)};

varying vec3 v_world_pos;

void vertex() {
\tv_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
\tfloat depth = max(0.001, COLOR.r);
\tfloat foam = clamp(COLOR.g, 0.0, 1.0);
\tfloat ice = clamp(COLOR.b, 0.0, 1.0);

\t// Feine Wind-Kapillarwellen auf der Normalen
\tvec2 wind = vec2(${fmtFloat(physics.windDirX)}, ${fmtFloat(physics.windDirZ)});
\tfloat t = TIME * ripple_speed;
\tfloat r1 = sin(dot(v_world_pos.xz * 4.5, wind) - t * 2.2) * 0.04;
\tfloat r2 = cos(dot(v_world_pos.xz * 7.8, vec2(-wind.y, wind.x)) - t * 3.1) * 0.04;
\tvec3 n = normalize(NORMAL + vec3(r1, 0.0, r2) * (1.0 - ice));

\tfloat ndotv = clamp(dot(n, VIEW), 0.0, 1.0);
\tfloat fresnel = water_f0 + (1.0 - water_f0) * pow(1.0 - ndotv, 5.0);

\tfloat eta = 1.0 / ${fmtFloat(optics.ior, 3)};
\tfloat cos_t = sqrt(max(0.06, 1.0 - eta * eta * max(0.0, 1.0 - ndotv * ndotv)));
\tvec3 transmittance = exp(-absorption_rgb * (depth / cos_t));

\tvec3 water_col = mix(deep_color, shallow_color, transmittance);
\tvec3 sky_col = mix(vec3(0.42, 0.62, 0.82), vec3(0.86, 0.93, 1.0), pow(1.0 - ndotv, 2.0));
\tvec3 col = mix(water_col, sky_col, fresnel);
\tcol = mix(col, foam_color, foam * 0.82);

\tNORMAL = n;
\tALBEDO = col;
\tMETALLIC = 0.0;
\tSPECULAR = mix(0.62, 0.35, ice);
\tROUGHNESS = mix(0.06, 0.38, max(foam, ice));
\tALPHA = clamp(1.0 - dot(transmittance, vec3(0.33, 0.34, 0.33)) * (1.0 - fresnel) + foam * 0.55 + ice * 0.4, 0.14, 0.98);
}
`;

  const readme = `# TinyAqua -> Godot 4 Integration

1. Speichere \`tiny_aqua_water.gd\` und \`tiny_aqua_water.gdshader\` in deinem Projektordner \`res://water/\`.
2. Füge deiner 3D-Szene einen **MeshInstance3D**-Node hinzu und hänge das Script \`tiny_aqua_water.gd\` an.
3. Erstelle ein **ShaderMaterial**, weise \`tiny_aqua_water.gdshader\` zu und setze es als \`Material Override\` am MeshInstance3D.
4. Godot 4 nutzt wie TinyAqua ein **Right-Handed Y-Up-System in Metern** — keine Achsenkonvertierung nötig!
`;

  const files: GeneratedEngineFile[] = [];
  if (opts.includePhysics) {
    files.push({
      id: 'godot-gd',
      filename: 'tiny_aqua_water.gd',
      label: 'GDScript',
      language: 'gdscript',
      mimeType: 'text/plain',
      content: gdScript,
    });
  }
  if (opts.includeShader) {
    files.push({
      id: 'godot-shader',
      filename: 'tiny_aqua_water.gdshader',
      label: 'Spatial Shader',
      language: 'glsl',
      mimeType: 'text/plain',
      content: gdShader,
    });
  }
  files.push({
    id: 'godot-readme',
    filename: 'README_Godot4.md',
    label: 'Anleitung',
    language: 'markdown',
    mimeType: 'text/markdown',
    content: readme,
  });

  return { files, translations };
}

// ============================================================================
// 4. THREE.JS / WEBGL2 — Self-Contained TypeScript Class + Standalone GLSL
// ============================================================================
function generateThreeJsFiles(
  ir: WaterSimulationIR,
  opts: EngineExportOptions,
): { files: GeneratedEngineFile[]; translations: TranslationStep[] } {
  const { solver, physics, optics } = ir;
  const translations: TranslationStep[] = [
    {
      category: 'Koordinaten',
      source: 'Right-Handed Y-Up (m)',
      target: 'Three.js Right-Handed Y-Up (m · 1:1)',
    },
    {
      category: 'Physik-Kernel',
      source: `WaterEngine (${solver.mode.toUpperCase()})`,
      target: 'Eigenständige TinyAquaWater-Klasse (THREE.Mesh)',
    },
    {
      category: 'Optik-Shader',
      source: 'Pope & Fry WaterOptics',
      target: 'GLSL ES 3.00 Vertex + Fragment ShaderMaterial',
    },
  ];

  const glslShader = `// ============================================================================
// TinyAqua -> Standalone GLSL ES 3.00 PBR Water Shader
// Optik: Pope & Fry Beer-Lambert + IAPWS Schlick-Fresnel (IOR=${fmt(optics.ior, 3)})
// ============================================================================

// --- VERTEX SHADER ---
attribute float aWaterDepth;
attribute float aFoam;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vDepth;
varying float vFoam;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vDepth = aWaterDepth;
  vFoam = aFoam;
  gl_Position = projectionMatrix * viewMatrix * wp;
}

// --- FRAGMENT SHADER ---
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uAbsorption;
uniform vec3 uShallowColor;
uniform vec3 uDeepColor;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vDepth;
varying float vFoam;

void main() {
  float depth = max(0.001, vDepth);
  vec2 wind = vec2(${fmtFloat(physics.windDirX)}, ${fmtFloat(physics.windDirZ)});
  float r1 = sin(dot(vWorldPos.xz * 4.5, wind) - uTime * 2.2) * 0.04;
  float r2 = cos(dot(vWorldPos.xz * 7.8, vec2(-wind.y, wind.x)) - uTime * 3.1) * 0.04;
  vec3 N = normalize(vWorldNormal + vec3(r1, 0.0, r2));
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 L = normalize(uSunDir);
  vec3 H = normalize(L + V);

  float NdotV = clamp(dot(N, V), 0.0, 1.0);
  float F0 = ${fmtFloat(optics.f0, 4)};
  float fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

  float eta = 1.0 / ${fmtFloat(optics.ior, 3)};
  float cosT = sqrt(max(0.06, 1.0 - eta * eta * max(0.0, 1.0 - NdotV * NdotV)));
  vec3 transmittance = exp(-uAbsorption * (depth / cosT));

  vec3 body = mix(uDeepColor, uShallowColor, transmittance);
  vec3 sky = mix(vec3(0.42, 0.62, 0.82), vec3(0.88, 0.94, 1.0), pow(1.0 - NdotV, 2.0));
  float spec = pow(clamp(dot(N, H), 0.0, 1.0), 280.0) * 2.2;

  vec3 col = mix(body, sky, fresnel) + vec3(spec) * (1.0 - vFoam * 0.6);
  col = mix(col, vec3(0.95, 0.98, 1.0), clamp(vFoam, 0.0, 1.0) * 0.82);
  float alpha = clamp(1.0 - dot(transmittance, vec3(0.33, 0.34, 0.33)) * (1.0 - fresnel) + vFoam * 0.5, 0.14, 0.98);
  gl_FragColor = vec4(col, alpha);
}
`;

  const tsClass = `// ============================================================================
// TinyAqua -> Three.js Drop-In Water Module (TypeScript)
// Nutzung: const water = new TinyAquaWater(); scene.add(water); water.update(dt);
// ============================================================================
import * as THREE from 'three';

export class TinyAquaWater extends THREE.Mesh {
  public readonly n = ${solver.gridSize};
  public readonly worldSize = ${fmt(solver.worldSizeMeters, 2)};
  public readonly terrain: Float32Array;
  public readonly water: Float32Array;
  private readonly qx: Float32Array;
  private readonly qz: Float32Array;
  private readonly depthAttr: THREE.BufferAttribute;
  private readonly foamAttr: THREE.BufferAttribute;
  private readonly shaderMat: THREE.ShaderMaterial;

  constructor() {
    const n = ${solver.gridSize};
    const worldSize = ${fmt(solver.worldSizeMeters, 2)};
    const geo = new THREE.PlaneGeometry(worldSize, worldSize, n - 1, n - 1);
    geo.rotateX(-Math.PI / 2);

    const len = n * n;
    const depthArr = new Float32Array(len);
    const foamArr = new Float32Array(len);
    const depthAttr = new THREE.BufferAttribute(depthArr, 1);
    const foamAttr = new THREE.BufferAttribute(foamArr, 1);
    geo.setAttribute('aWaterDepth', depthAttr);
    geo.setAttribute('aFoam', foamAttr);

    const mat = new THREE.ShaderMaterial({
      transparent: true,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uSunDir: { value: new THREE.Vector3(0.45, 0.82, 0.35).normalize() },
        uAbsorption: { value: new THREE.Vector3(${fmt(optics.absorptionRgbPerMeter[0], 3)}, ${fmt(optics.absorptionRgbPerMeter[1], 3)}, ${fmt(optics.absorptionRgbPerMeter[2], 3)}) },
        uShallowColor: { value: new THREE.Vector3(${fmt(optics.shallowColorRgb[0], 3)}, ${fmt(optics.shallowColorRgb[1], 3)}, ${fmt(optics.shallowColorRgb[2], 3)}) },
        uDeepColor: { value: new THREE.Vector3(${fmt(optics.deepColorRgb[0], 3)}, ${fmt(optics.deepColorRgb[1], 3)}, ${fmt(optics.deepColorRgb[2], 3)}) },
      },
      vertexShader: \`
        attribute float aWaterDepth;
        attribute float aFoam;
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying float vDepth;
        varying float vFoam;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          vDepth = aWaterDepth;
          vFoam = aFoam;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      \`,
      fragmentShader: \`
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uAbsorption;
        uniform vec3 uShallowColor;
        uniform vec3 uDeepColor;
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying float vDepth;
        varying float vFoam;
        void main() {
          float depth = max(0.001, vDepth);
          vec3 N = normalize(vWorldNormal);
          vec3 V = normalize(cameraPosition - vWorldPos);
          vec3 L = normalize(uSunDir);
          vec3 H = normalize(L + V);
          float NdotV = clamp(dot(N, V), 0.0, 1.0);
          float fresnel = ${fmtFloat(optics.f0, 4)} + (1.0 - ${fmtFloat(optics.f0, 4)}) * pow(1.0 - NdotV, 5.0);
          float eta = 1.0 / ${fmtFloat(optics.ior, 3)};
          float cosT = sqrt(max(0.06, 1.0 - eta * eta * max(0.0, 1.0 - NdotV * NdotV)));
          vec3 trans = exp(-uAbsorption * (depth / cosT));
          vec3 col = mix(mix(uDeepColor, uShallowColor, trans), vec3(0.75, 0.88, 0.98), fresnel);
          col += vec3(pow(clamp(dot(N, H), 0.0, 1.0), 260.0) * 2.0);
          col = mix(col, vec3(0.95, 0.98, 1.0), clamp(vFoam, 0.0, 1.0) * 0.8);
          float alpha = clamp(1.0 - dot(trans, vec3(0.33, 0.34, 0.33)) * (1.0 - fresnel) + vFoam * 0.5, 0.14, 0.98);
          gl_FragColor = vec4(col, alpha);
        }
      \`,
    });

    super(geo, mat);
    this.terrain = new Float32Array(len).fill(0.08);
    this.water = new Float32Array(len);
    this.qx = new Float32Array(len);
    this.qz = new Float32Array(len);
    this.depthAttr = depthAttr;
    this.foamAttr = foamAttr;
    this.shaderMat = mat;

    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        this.water[z * n + x] = x < n / 3 ? 1.15 : 0.22;
      }
    }
    this.syncGeometry();
  }

  public update(dtRaw: number): void {
    const dt = Math.min(1 / 60, Math.max(0.001, dtRaw));
    this.shaderMat.uniforms.uTime.value += dt;
    const n = this.n;
    const dx = this.worldSize / (n - 1);
    const area = dx * dx;
    const substeps = 2;
    const subDt = dt / substeps;
    const gDt = ${fmt(physics.gravityMs2, 3)} * subDt;
    const faceCap = (0.245 * area) / subDt;
    const damp = Math.exp(-${fmt(physics.viscosity, 4)} * 5.0 * subDt);
    const windFx = ${fmt(physics.windDirX, 4)} * ${fmt(physics.windSpeedMs, 3)} * 0.0009 * dx;
    const windFz = ${fmt(physics.windDirZ, 4)} * ${fmt(physics.windSpeedMs, 3)} * 0.0009 * dx;

    for (let s = 0; s < substeps; s++) {
      for (let z = 0; z < n; z++) {
        const row = z * n;
        for (let x = 0; x < n; x++) {
          const a = row + x;
          const ha = this.water[a];
          const etaA = this.terrain[a] + ha;
          if (x + 1 < n) {
            const b = a + 1;
            const hb = this.water[b];
            const bFace = Math.max(this.terrain[a], this.terrain[b]);
            const hAS = Math.max(0, etaA - bFace);
            const hBS = Math.max(0, this.terrain[b] + hb - bFace);
            const q = this.qx[a] * damp + gDt * Math.max(hAS, hBS) * (hAS - hBS + windFx);
            this.qx[a] = Math.max(hBS > 1e-5 ? -hb * faceCap : 0, Math.min(hAS > 1e-5 ? ha * faceCap : 0, q));
          }
          if (z + 1 < n) {
            const b = a + n;
            const hb = this.water[b];
            const bFace = Math.max(this.terrain[a], this.terrain[b]);
            const hAS = Math.max(0, etaA - bFace);
            const hBS = Math.max(0, this.terrain[b] + hb - bFace);
            const q = this.qz[a] * damp + gDt * Math.max(hAS, hBS) * (hAS - hBS + windFz);
            this.qz[a] = Math.max(hBS > 1e-5 ? -hb * faceCap : 0, Math.min(hAS > 1e-5 ? ha * faceCap : 0, q));
          }
        }
      }
      const dtInvArea = subDt / area;
      for (let z = 0; z < n; z++) {
        const row = z * n;
        for (let x = 0; x < n; x++) {
          const i = row + x;
          const qL = x > 0 ? this.qx[i - 1] : 0;
          const qR = x + 1 < n ? this.qx[i] : 0;
          const qT = z > 0 ? this.qz[i - n] : 0;
          const qB = z + 1 < n ? this.qz[i] : 0;
          this.water[i] = Math.max(0, this.water[i] + (qL - qR + qT - qB) * dtInvArea);
        }
      }
    }
    this.syncGeometry();
  }

  private syncGeometry(): void {
    const pos = this.geometry.attributes.position as THREE.BufferAttribute;
    const depthArr = this.depthAttr.array as Float32Array;
    const foamArr = this.foamAttr.array as Float32Array;
    for (let i = 0; i < this.water.length; i++) {
      pos.setY(i, this.terrain[i] + this.water[i]);
      depthArr[i] = this.water[i];
      foamArr[i] = Math.min(1, (Math.abs(this.qx[i]) + Math.abs(this.qz[i])) * 6.5);
    }
    pos.needsUpdate = true;
    this.depthAttr.needsUpdate = true;
    this.foamAttr.needsUpdate = true;
    this.geometry.computeVertexNormals();
  }
}
`;

  const readme = `# TinyAqua -> Three.js / WebGL2 Integration

1. Kopiere \`TinyAquaWater.ts\` in dein Projekt.
2. Einbinden in 3 Zeilen:
   \`\`\`ts
   import { TinyAquaWater } from './TinyAquaWater';
   const water = new TinyAquaWater();
   scene.add(water);
   // Im Animations-Loop: water.update(deltaSec);
   \`\`\`
3. Der eigenständige GLSL-Shader liegt zusätzlich in \`tinyAquaWater.glsl\`.
`;

  const files: GeneratedEngineFile[] = [];
  if (opts.includePhysics) {
    files.push({
      id: 'three-ts',
      filename: 'TinyAquaWater.ts',
      label: 'Three.js Klasse',
      language: 'typescript',
      mimeType: 'text/plain',
      content: tsClass,
    });
  }
  if (opts.includeShader) {
    files.push({
      id: 'three-glsl',
      filename: 'tinyAquaWater.glsl',
      label: 'GLSL Shader',
      language: 'glsl',
      mimeType: 'text/plain',
      content: glslShader,
    });
  }
  files.push({
    id: 'three-readme',
    filename: 'README_ThreeJS.md',
    label: 'Anleitung',
    language: 'markdown',
    mimeType: 'text/markdown',
    content: readme,
  });

  return { files, translations };
}

// ============================================================================
// 5. WEBGPU / WGSL — Native Compute + Render Pipeline
// ============================================================================
function generateWebGpuFiles(
  ir: WaterSimulationIR,
  opts: EngineExportOptions,
): { files: GeneratedEngineFile[]; translations: TranslationStep[] } {
  const { solver, physics, optics } = ir;
  const translations: TranslationStep[] = [
    {
      category: 'Shader-Sprache',
      source: 'GLSL / HLSL',
      target: 'WebGPU WGSL (@compute @workgroup_size(8,8) + @fragment)',
    },
    {
      category: 'Speicherlayout',
      source: 'SharedArrayBuffer / Float32Array',
      target: 'GPUBuffer storage<read_write> + 16-Byte aligned Uniforms',
    },
    {
      category: 'Optik',
      source: 'Pope & Fry Beer-Lambert + Fresnel',
      target: 'WGSL vec3<f32> PBR-Fragment-Pass',
    },
  ];

  const wgsl = `// ============================================================================
// TinyAqua -> WebGPU WGSL Compute + Physical Water Render Shader
// Solver: ${solverLabel(solver.mode)} | Gitter: ${solver.gridSize}x${solver.gridSize}
// ============================================================================
struct SimUniforms {
  gridSize : u32,
  _pad0    : u32,
  dt       : f32,
  dx       : f32,
  gravity  : f32,
  damping  : f32,
  windFx   : f32,
  windFz   : f32,
  time     : f32,
  f0       : f32,
  ior      : f32,
  _pad1    : f32,
  absorption : vec4<f32>,
  shallowCol : vec4<f32>,
  deepCol    : vec4<f32>,
};

@group(0) @binding(0) var<uniform> u : SimUniforms;
@group(0) @binding(1) var<storage, read> terrain : array<f32>;
@group(0) @binding(2) var<storage, read_write> water : array<f32>;
@group(0) @binding(3) var<storage, read_write> fluxX : array<f32>;
@group(0) @binding(4) var<storage, read_write> fluxZ : array<f32>;

@compute @workgroup_size(8, 8, 1)
fn step_fluxes(@builtin(global_invocation_id) gid : vec3<u32>) {
  let n = u.gridSize;
  if (gid.x >= n || gid.y >= n) { return; }
  let a = gid.y * n + gid.x;
  let ha = water[a];
  let etaA = terrain[a] + ha;
  let faceCap = 0.245 * (u.dx * u.dx) / max(1e-5, u.dt);
  let gDt = u.gravity * u.dt;

  if (gid.x + 1u < n) {
    let b = a + 1u;
    let hb = water[b];
    let bFace = max(terrain[a], terrain[b]);
    let hAS = max(0.0, etaA - bFace);
    let hBS = max(0.0, terrain[b] + hb - bFace);
    let q = fluxX[a] * u.damping + gDt * max(hAS, hBS) * (hAS - hBS + u.windFx);
    let lo = select(0.0, -hb * faceCap, hBS > 1e-5);
    let hi = select(0.0, ha * faceCap, hAS > 1e-5);
    fluxX[a] = clamp(q, lo, hi);
  }
  if (gid.y + 1u < n) {
    let b = a + n;
    let hb = water[b];
    let bFace = max(terrain[a], terrain[b]);
    let hAS = max(0.0, etaA - bFace);
    let hBS = max(0.0, terrain[b] + hb - bFace);
    let q = fluxZ[a] * u.damping + gDt * max(hAS, hBS) * (hAS - hBS + u.windFz);
    let lo = select(0.0, -hb * faceCap, hBS > 1e-5);
    let hi = select(0.0, ha * faceCap, hAS > 1e-5);
    fluxZ[a] = clamp(q, lo, hi);
  }
}

@compute @workgroup_size(8, 8, 1)
fn step_height(@builtin(global_invocation_id) gid : vec3<u32>) {
  let n = u.gridSize;
  if (gid.x >= n || gid.y >= n) { return; }
  let i = gid.y * n + gid.x;
  let qL = select(0.0, fluxX[i - 1u], gid.x > 0u);
  let qR = select(0.0, fluxX[i], gid.x + 1u < n);
  let qT = select(0.0, fluxZ[i - n], gid.y > 0u);
  let qB = select(0.0, fluxZ[i], gid.y + 1u < n);
  water[i] = max(0.0, water[i] + (qL - qR + qT - qB) * (u.dt / (u.dx * u.dx)));
}

// --- PHYSICAL WATER FRAGMENT PASS ---
struct FragIn {
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNormal : vec3<f32>,
  @location(2) waterDepth : f32,
  @location(3) foamMask : f32,
};

@fragment
fn fs_water(in : FragIn) -> @location(0) vec4<f32> {
  let N = normalize(in.worldNormal);
  let V = normalize(vec3<f32>(0.0, 5.5, 8.5) - in.worldPos);
  let L = normalize(vec3<f32>(0.45, 0.82, 0.35));
  let H = normalize(L + V);
  let NdotV = clamp(dot(N, V), 0.0, 1.0);
  let fresnel = u.f0 + (1.0 - u.f0) * pow(1.0 - NdotV, 5.0);
  let eta = 1.0 / u.ior;
  let cosT = sqrt(max(0.06, 1.0 - eta * eta * max(0.0, 1.0 - NdotV * NdotV)));
  let trans = exp(-u.absorption.rgb * (max(0.001, in.waterDepth) / cosT));
  let body = mix(u.deepCol.rgb, u.shallowCol.rgb, trans);
  let sky = mix(vec3<f32>(0.42, 0.62, 0.82), vec3<f32>(0.88, 0.94, 1.0), pow(1.0 - NdotV, 2.0));
  let spec = pow(clamp(dot(N, H), 0.0, 1.0), 280.0) * 2.2;
  var col = mix(body, sky, fresnel) + vec3<f32>(spec) * (1.0 - in.foamMask * 0.6);
  col = mix(col, vec3<f32>(0.95, 0.98, 1.0), clamp(in.foamMask, 0.0, 1.0) * 0.82);
  let alpha = clamp(1.0 - dot(trans, vec3<f32>(0.33, 0.34, 0.33)) * (1.0 - fresnel) + in.foamMask * 0.5, 0.14, 0.98);
  return vec4<f32>(col, alpha);
}
`;

  const tsBootstrap = `// ============================================================================
// TinyAqua -> WebGPU Uniform Buffer Packing & Dispatch Helper (TypeScript)
// ============================================================================
export const TINYAQUA_WEBGPU_UNIFORMS = {
  gridSize: ${solver.gridSize},
  dx: ${fmt(solver.worldSizeMeters / (solver.gridSize - 1), 5)},
  gravity: ${fmt(physics.gravityMs2, 3)},
  damping: ${fmt(Math.exp(-physics.viscosity * 5.0 * (1 / 120)), 5)},
  windFx: ${fmt(physics.windDirX * physics.windSpeedMs * 0.0009 * (solver.worldSizeMeters / (solver.gridSize - 1)), 6)},
  windFz: ${fmt(physics.windDirZ * physics.windSpeedMs * 0.0009 * (solver.worldSizeMeters / (solver.gridSize - 1)), 6)},
  f0: ${fmt(optics.f0, 5)},
  ior: ${fmt(optics.ior, 3)},
  absorption: [${optics.absorptionRgbPerMeter.map((v) => fmt(v, 3)).join(', ')}, 0.0],
  shallowCol: [${optics.shallowColorRgb.map((v) => fmt(v, 3)).join(', ')}, 1.0],
  deepCol: [${optics.deepColorRgb.map((v) => fmt(v, 3)).join(', ')}, 1.0],
} as const;

export function packSimUniforms(dt: number, time: number): ArrayBuffer {
  const buf = new ArrayBuffer(96);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = TINYAQUA_WEBGPU_UNIFORMS.gridSize;
  f32[2] = dt;
  f32[3] = TINYAQUA_WEBGPU_UNIFORMS.dx;
  f32[4] = TINYAQUA_WEBGPU_UNIFORMS.gravity;
  f32[5] = TINYAQUA_WEBGPU_UNIFORMS.damping;
  f32[6] = TINYAQUA_WEBGPU_UNIFORMS.windFx;
  f32[7] = TINYAQUA_WEBGPU_UNIFORMS.windFz;
  f32[8] = time;
  f32[9] = TINYAQUA_WEBGPU_UNIFORMS.f0;
  f32[10] = TINYAQUA_WEBGPU_UNIFORMS.ior;
  f32.set(TINYAQUA_WEBGPU_UNIFORMS.absorption, 12);
  f32.set(TINYAQUA_WEBGPU_UNIFORMS.shallowCol, 16);
  f32.set(TINYAQUA_WEBGPU_UNIFORMS.deepCol, 20);
  return buf;
}
`;

  const readme = `# TinyAqua -> WebGPU / WGSL Integration

1. Lade \`tiny_aqua_water.wgsl\` über \`device.createShaderModule({ code })\`.
2. Erstelle zwei Compute-Pipelines für \`step_fluxes\` und \`step_height\` mit Workgroup-Größe \`Math.ceil(gridSize / 8)\`.
3. Schreibe pro Frame den 96-Byte Uniform-Block mit \`packSimUniforms(dt, time)\` aus \`tinyAquaWebGPU.ts\`.
`;

  const files: GeneratedEngineFile[] = [];
  if (opts.includePhysics || opts.includeShader) {
    files.push({
      id: 'webgpu-wgsl',
      filename: 'tiny_aqua_water.wgsl',
      label: 'WGSL Shader',
      language: 'wgsl',
      mimeType: 'text/plain',
      content: wgsl,
    });
  }
  files.push(
    {
      id: 'webgpu-ts',
      filename: 'tinyAquaWebGPU.ts',
      label: 'TS Uniforms',
      language: 'typescript',
      mimeType: 'text/plain',
      content: tsBootstrap,
    },
    {
      id: 'webgpu-readme',
      filename: 'README_WebGPU.md',
      label: 'Anleitung',
      language: 'markdown',
      mimeType: 'text/markdown',
      content: readme,
    },
  );

  return { files, translations };
}

export function generateEnginePackage(
  engine: TargetGameEngine,
  config: SimulationConfig,
  options: EngineExportOptions = {
    includePhysics: true,
    includeShader: true,
    autoConvertCoords: true,
    includeHeightmap: true,
  },
  nowIso?: string,
  terrainSnapshot?: TerrainExportSnapshot | null,
): GeneratedEnginePackage {
  const ir = buildWaterIR(config, nowIso);
  const meta = ENGINE_TARGETS.find((e) => e.id === engine) ?? ENGINE_TARGETS[0];

  let generated: { files: GeneratedEngineFile[]; translations: TranslationStep[] };
  switch (engine) {
    case 'unity':
      generated = generateUnityFiles(ir, options);
      break;
    case 'unreal5':
      generated = generateUnrealFiles(ir, options);
      break;
    case 'godot4':
      generated = generateGodotFiles(ir, options);
      break;
    case 'threejs':
      generated = generateThreeJsFiles(ir, options);
      break;
    case 'webgpu':
      generated = generateWebGpuFiles(ir, options);
      break;
  }

  // Always attach the portable Intermediate Representation JSON manifest
  const irFile: GeneratedEngineFile = {
    id: 'water-ir',
    filename: 'tinyaqua_water_ir.json',
    label: 'Water IR',
    language: 'json',
    mimeType: 'application/json',
    content: JSON.stringify(ir, null, 2) + '\n',
  };

  const extraTextFiles: GeneratedEngineFile[] = [];
  const binaryFiles: GeneratedBinaryFile[] = [];
  let terrainPreview: EncodedTerrainAssets | null = null;
  const translations = [...generated.translations];

  if (options.includeHeightmap !== false && terrainSnapshot) {
    const unitScale = engine === 'unreal5' && options.autoConvertCoords ? 100 : 1;
    terrainPreview = buildTerrainExportAssets(terrainSnapshot, unitScale);
    extraTextFiles.push({
      id: 'heightmap-meta',
      filename: 'heightmap_meta.json',
      label: 'Terrain (.json)',
      language: 'json',
      mimeType: 'application/json',
      content: terrainPreview.metaJson + '\n',
    });
    binaryFiles.push(
      {
        filename: 'heightmap_terrain.png',
        mimeType: 'image/png',
        bytes: terrainPreview.pngBytes,
      },
      {
        filename: 'heightmap_terrain_16bit.raw',
        mimeType: 'application/octet-stream',
        bytes: terrainPreview.raw16Bytes,
      },
    );
    translations.push({
      category: 'Gelände & Dämme',
      source: `Float32Array (${terrainSnapshot.gridSize}×${terrainSnapshot.gridSize})`,
      target: `heightmap_terrain.png (8-Bit) + .raw (16-Bit, ${terrainPreview.minHeightM.toFixed(2)}–${terrainPreview.maxHeightM.toFixed(2)} m)`,
    });
  }

  return {
    engine,
    engineName: meta.name,
    subtitle: meta.pipeline,
    languages: meta.languages,
    zipFilename: `TinyAqua_${engine}_${config.solverMode}_${config.gridSize}.zip`,
    ir,
    translations,
    files: [...generated.files, irFile, ...extraTextFiles],
    binaryFiles,
    terrainPreview,
  };
}

// ============================================================================
// LIVE SHADER & CODE TRANSLATOR (GLSL -> HLSL / Godot / WGSL)
// ============================================================================
export const DEFAULT_TRANSLATOR_SNIPPET = `// TinyAqua Physik-Optik (GLSL-Ausgangscode)
vec3 evalWaterOptics(vec3 normal, vec3 viewDir, float depthM, float foam) {
  float ndotv = clamp(dot(normal, viewDir), 0.0, 1.0);
  float f0 = 0.0204;
  float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);

  vec3 sigma = vec3(0.44, 0.088, 0.036);
  float eta = 1.0 / 1.333;
  float cosT = sqrt(max(0.06, 1.0 - eta * eta * max(0.0, 1.0 - ndotv * ndotv)));
  vec3 trans = exp(-sigma * (depthM / cosT));

  vec3 body = mix(vec3(0.015, 0.11, 0.20), vec3(0.09, 0.42, 0.49), trans);
  vec3 sky = mix(vec3(0.42, 0.62, 0.82), vec3(0.88, 0.94, 1.0), fract(ndotv));
  vec3 col = mix(body, sky, fresnel);
  return mix(col, vec3(0.95, 0.98, 1.0), foam * 0.82);
}`;

export interface ShaderTranslationResult {
  target: ShaderDialect;
  code: string;
  appliedRules: string[];
}

export function translateWaterShaderCode(
  sourceGlsl: string,
  target: ShaderDialect,
): ShaderTranslationResult {
  const appliedRules: string[] = [];
  let code = sourceGlsl;

  const replaceWord = (from: RegExp, to: string, ruleLabel: string) => {
    const next = code.replace(from, to);
    if (next !== code) {
      code = next;
      if (!appliedRules.includes(ruleLabel)) appliedRules.push(ruleLabel);
    }
  };

  if (target === 'glsl') {
    return {
      target,
      code,
      appliedRules: ['Natives GLSL ES 3.00 (keine Umwandlung nötig)'],
    };
  }

  if (target === 'hlsl') {
    replaceWord(/\bvec2\b/g, 'float2', 'vec2 -> float2');
    replaceWord(/\bvec3\b/g, 'float3', 'vec3 -> float3');
    replaceWord(/\bvec4\b/g, 'float4', 'vec4 -> float4');
    replaceWord(/\bivec2\b/g, 'int2', 'ivec2 -> int2');
    replaceWord(/\bivec3\b/g, 'int3', 'ivec3 -> int3');
    replaceWord(/\bivec4\b/g, 'int4', 'ivec4 -> int4');
    replaceWord(/\bmat2\b/g, 'float2x2', 'mat2 -> float2x2');
    replaceWord(/\bmat3\b/g, 'float3x3', 'mat3 -> float3x3');
    replaceWord(/\bmat4\b/g, 'float4x4', 'mat4 -> float4x4');
    replaceWord(/\bmix\s*\(/g, 'lerp(', 'mix() -> lerp()');
    replaceWord(/\bfract\s*\(/g, 'frac(', 'fract() -> frac()');
    replaceWord(/\bmod\s*\(/g, 'fmod(', 'mod() -> fmod()');
    replaceWord(/\binversesqrt\s*\(/g, 'rsqrt(', 'inversesqrt() -> rsqrt()');
    replaceWord(/\bdFdx\s*\(/g, 'ddx(', 'dFdx() -> ddx()');
    replaceWord(/\bdFdy\s*\(/g, 'ddy(', 'dFdy() -> ddy()');
    replaceWord(/\btexture2D\s*\(/g, 'tex2D(', 'texture2D() -> tex2D()');
    replaceWord(/\batan\s*\(([^,]+),([^)]+)\)/g, 'atan2($1,$2)', 'atan(y,x) -> atan2(y,x)');
    return {
      target,
      code: `// Übersetzt nach HLSL (Unity URP / Unreal Engine 5)\n${code}`,
      appliedRules: appliedRules.length > 0 ? appliedRules : ['Keine GLSL-Spezialtypen gefunden'],
    };
  }

  if (target === 'godot') {
    replaceWord(/\bgl_FragColor\b/g, 'ALBEDO', 'gl_FragColor -> ALBEDO');
    replaceWord(/\btexture2D\s*\(/g, 'texture(', 'texture2D() -> texture()');
    replaceWord(/\buTime\b/g, 'TIME', 'uTime -> TIME');
    replaceWord(/\bmodelMatrix\b/g, 'MODEL_MATRIX', 'modelMatrix -> MODEL_MATRIX');
    replaceWord(/\bcameraPosition\b/g, 'CAMERA_POSITION_WORLD', 'cameraPosition -> CAMERA_POSITION_WORLD');
    const header = code.includes('shader_type') ? '' : 'shader_type spatial;\n// Übersetzt nach Godot 4 Shading Language\n';
    if (header) appliedRules.unshift('shader_type spatial hinzugefügt');
    return {
      target,
      code: `${header}${code}`,
      appliedRules: appliedRules.length > 0 ? appliedRules : ['Godot 4 verwendet GLSL-nahe Syntax'],
    };
  }

  // target === 'wgsl'
  // Convert C-style function declarations: `vec3 foo(vec3 a, float b)` -> `fn foo(a: vec3<f32>, b: f32) -> vec3<f32>`
  const fnRegex = /\b(void|float|int|uint|bool|vec2|vec3|vec4|mat3|mat4)\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*\{/g;
  const mapTypeWgsl = (t: string): string => {
    switch (t) {
      case 'float': return 'f32';
      case 'int': return 'i32';
      case 'uint': return 'u32';
      case 'vec2': return 'vec2<f32>';
      case 'vec3': return 'vec3<f32>';
      case 'vec4': return 'vec4<f32>';
      case 'mat3': return 'mat3x3<f32>';
      case 'mat4': return 'mat4x4<f32>';
      default: return t;
    }
  };
  const nextFn = code.replace(fnRegex, (_m, ret: string, name: string, paramsRaw: string) => {
    const params = paramsRaw
      .split(',')
      .map((p) => p.trim())
      .filter(Boolean)
      .map((p) => {
        const parts = p.split(/\s+/);
        if (parts.length >= 2) {
          return `${parts[parts.length - 1]}: ${mapTypeWgsl(parts[parts.length - 2])}`;
        }
        return p;
      })
      .join(', ');
    const retStr = ret === 'void' ? '' : ` -> ${mapTypeWgsl(ret)}`;
    return `fn ${name}(${params})${retStr} {`;
  });
  if (nextFn !== code) {
    code = nextFn;
    appliedRules.push('Funktionssignaturen -> WGSL fn (...) -> T');
  }

  // Convert local variable declarations: `float x = ...;` -> `var x: f32 = ...;`
  const varRegex = /^(\s*)(float|int|uint|bool|vec2|vec3|vec4|mat3|mat4)\s+([a-zA-Z_]\w*)\s*=/gm;
  const nextVar = code.replace(varRegex, (_m, indent: string, typ: string, name: string) => {
    return `${indent}var ${name}: ${mapTypeWgsl(typ)} =`;
  });
  if (nextVar !== code) {
    code = nextVar;
    appliedRules.push('Variablen -> var name: type');
  }

  replaceWord(/\bvec2\s*\(/g, 'vec2<f32>(', 'vec2() -> vec2<f32>()');
  replaceWord(/\bvec3\s*\(/g, 'vec3<f32>(', 'vec3() -> vec3<f32>()');
  replaceWord(/\bvec4\s*\(/g, 'vec4<f32>(', 'vec4() -> vec4<f32>()');
  replaceWord(/\binversesqrt\s*\(/g, 'inverseSqrt(', 'inversesqrt() -> inverseSqrt()');
  replaceWord(/\bdFdx\s*\(/g, 'dpdx(', 'dFdx() -> dpdx()');
  replaceWord(/\bdFdy\s*\(/g, 'dpdy(', 'dFdy() -> dpdy()');

  return {
    target,
    code: `// Übersetzt nach WebGPU WGSL\n${code}`,
    appliedRules: appliedRules.length > 0 ? appliedRules : ['WGSL-Syntax übernommen'],
  };
}

// ============================================================================
// ZERO-DEPENDENCY PKZIP BUILDER (Store / CRC32 — Valid in Windows/macOS/Linux)
// ============================================================================
const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function crc32Bytes(data: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    crc = CRC32_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export function buildZipArchive(
  entries: Array<{ filename: string; content: string | Uint8Array }>,
): Uint8Array {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.filename);
    const dataBytes =
      typeof entry.content === 'string' ? encoder.encode(entry.content) : entry.content;
    const crc = crc32Bytes(dataBytes);

    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true); // Local file header signature
    lv.setUint16(4, 20, true); // Version needed
    lv.setUint16(6, 0x0800, true); // UTF-8 filename flag
    lv.setUint16(8, 0, true); // Compression: 0 (STORE)
    lv.setUint16(10, 0, true); // Mod time
    lv.setUint16(12, 0x5421, true); // Mod date
    lv.setUint32(14, crc, true);
    lv.setUint32(18, dataBytes.length, true);
    lv.setUint32(22, dataBytes.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    localHeader.set(nameBytes, 30);

    const centralHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true); // Central directory signature
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x5421, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, dataBytes.length, true);
    cv.setUint32(24, dataBytes.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    centralHeader.set(nameBytes, 46);

    localParts.push(localHeader, dataBytes);
    centralParts.push(centralHeader);
    offset += localHeader.length + dataBytes.length;
  }

  let centralSize = 0;
  for (const cp of centralParts) centralSize += cp.length;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true); // End of central directory
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const totalSize = offset + centralSize + eocd.length;
  const out = new Uint8Array(totalSize);
  let pos = 0;
  for (const p of localParts) {
    out.set(p, pos);
    pos += p.length;
  }
  for (const p of centralParts) {
    out.set(p, pos);
    pos += p.length;
  }
  out.set(eocd, pos);
  return out;
}
