import * as THREE from 'three';
import {
  GTAO_SSGI_WGSL,
  PARTICLE_BILLBOARD_WGSL,
  POST_PROCESS_WGSL,
  SHADOW_WGSL,
  SKY_FLOOR_WGSL,
  SOLID_INSTANCED_WGSL,
  TERRAIN_WGSL,
  WATER_SURFACE_WGSL,
} from './webgpuShaders';
import {
  MAX_PARTICLES,
  WORLD_SIZE,
  WaterEngine,
  isParticleSolver,
} from './waterEngine';
import {
  PHOTOREALISTIC_PBR_MAP,
  type PbrMaterialKey,
} from './photorealisticPbrCatalog';
import { loadPbrLayerPixels } from './proceduralTextures';
import { computeMolecularDensityState } from './molecularDensity';
import type {
  GpuRuntimeDiagnostics,
  GraphicsSettings,
  RenderMode,
  SimulationConfig,
} from '../types';

// Local WebGPU runtime aliases (keeps TypeScript compilation independent of @webgpu/types)
/* eslint-disable @typescript-eslint/no-explicit-any */
type WgpuAdapter = any;
type WgpuDevice = any;
type WgpuContext = any;
type WgpuBuffer = any;
type WgpuTexture = any;
type WgpuSampler = any;
type WgpuPipeline = any;
type WgpuBindGroup = any;
type WgpuQuerySet = any;
/* eslint-enable @typescript-eslint/no-explicit-any */

const PBR_TEX_SIZE = 512;
const PBR_LAYER_KEYS: PbrMaterialKey[] = ['concrete', 'rock', 'asphalt', 'steel', 'wood', 'ice'];
const PBR_FALLBACK_LAYER_DATA: Array<{ rgb: [number, number, number]; rough: number }> = [
  { rgb: [132, 138, 144], rough: 196 }, // 0: concrete
  { rgb: [104, 98, 88], rough: 204 },   // 1: rock
  { rgb: [68, 72, 78], rough: 214 },    // 2: asphalt
  { rgb: [118, 128, 140], rough: 96 },  // 3: steel
  { rgb: [148, 114, 78], rough: 184 },  // 4: wood
  { rgb: [198, 228, 242], rough: 48 },  // 5: ice
];

export type WebGPUProbeResult = {
  available: boolean;
  reason: string | null;
  adapterName: string;
  adapterVendor: string;
  adapterArch: string;
  maxTextureDimension2D: number;
  maxBufferSizeMb: number;
  features: string[];
  timestampQuerySupported: boolean;
  adapter: WgpuAdapter | null;
};

const SUN_DIR = new THREE.Vector3(12, 8.2, 9.5).normalize();
const SHADOW_MAP_SIZE = 2048;
const UNIFORM_FLOATS = 16 * 4 + 4 * 8; // 4 mat4 + 8 vec4 = 96 floats (384 bytes)
const UNIFORM_BYTES = 96 * 4;

// Halton (2,3) 8-point subpixel jitter for TAA
const HALTON_JITTER: ReadonlyArray<[number, number]> = [
  [0.5, 0.333333],
  [0.25, 0.666667],
  [0.75, 0.111111],
  [0.125, 0.444444],
  [0.625, 0.777778],
  [0.375, 0.222222],
  [0.875, 0.555556],
  [0.0625, 0.888889],
];

const RENDER_MODE_TO_INT: Record<RenderMode, number> = {
  pbr: 0,
  toon: 1,
  pressure: 2,
  velocity: 3,
  erosion: 4,
  wireframe: 5,
  froude: 6,
  molecular: 7,
};

export async function probeWebGPUCapabilities(): Promise<WebGPUProbeResult> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return {
      available: false,
      reason: 'navigator.gpu nicht vorhanden (Browser ohne WebGPU)',
      adapterName: 'Kein WebGPU-Adapter',
      adapterVendor: 'n/a',
      adapterArch: 'n/a',
      maxTextureDimension2D: 0,
      maxBufferSizeMb: 0,
      features: [],
      timestampQuerySupported: false,
      adapter: null,
    };
  }
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const gpu = (navigator as any).gpu;
    const adapter: WgpuAdapter = await gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      return {
        available: false,
        reason: 'requestAdapter() lieferte keinen GPU-Adapter (z. B. Sandbox/Headless)',
        adapterName: 'Kein WebGPU-Adapter',
        adapterVendor: 'n/a',
        adapterArch: 'n/a',
        maxTextureDimension2D: 0,
        maxBufferSizeMb: 0,
        features: [],
        timestampQuerySupported: false,
        adapter: null,
      };
    }
    const info = adapter.info ?? {};
    const features: string[] = [];
    if (adapter.features && typeof adapter.features.forEach === 'function') {
      adapter.features.forEach((f: string) => features.push(f));
    }
    const limits = adapter.limits ?? {};
    const maxTex = Number(limits.maxTextureDimension2D ?? 8192);
    const maxBufBytes = Number(limits.maxBufferSize ?? 268435456);
    const tsSupported = features.includes('timestamp-query');
    const adapterName =
      info.description || info.device || info.vendor || 'WebGPU-Adapter (anonymisiert)';

    return {
      available: true,
      reason: null,
      adapterName,
      adapterVendor: info.vendor || 'unbekannt',
      adapterArch: info.architecture || 'unbekannt',
      maxTextureDimension2D: maxTex,
      maxBufferSizeMb: Math.round(maxBufBytes / (1024 * 1024)),
      features,
      timestampQuerySupported: tsSupported,
      adapter,
    };
  } catch (err) {
    return {
      available: false,
      reason: err instanceof Error ? err.message : 'WebGPU-Adapter-Fehler',
      adapterName: 'WebGPU-Fehler',
      adapterVendor: 'n/a',
      adapterArch: 'n/a',
      maxTextureDimension2D: 0,
      maxBufferSizeMb: 0,
      features: [],
      timestampQuerySupported: false,
      adapter: null,
    };
  }
}

export function probeWebGL2Available(): { available: boolean; maxTextureSize: number; renderer: string } {
  if (typeof document === 'undefined') {
    return { available: false, maxTextureSize: 0, renderer: 'n/a' };
  }
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' });
    if (!gl) return { available: false, maxTextureSize: 0, renderer: 'n/a' };
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) ?? 'WebGL2')
      : 'WebGL2';
    // Release context immediately so we never leak WebGL slots
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return { available: true, maxTextureSize: maxTex, renderer };
  } catch {
    return { available: false, maxTextureSize: 0, renderer: 'n/a' };
  }
}

// Build unit box (24 verts, 36 indices) with outward normals
function createUnitBoxGeometry(): { verts: Float32Array; indices: Uint16Array } {
  const faces: Array<{ n: [number, number, number]; p: Array<[number, number, number]> }> = [
    { n: [0, 1, 0], p: [[-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5]] },
    { n: [0, -1, 0], p: [[-0.5, -0.5, 0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5]] },
    { n: [1, 0, 0], p: [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]] },
    { n: [-1, 0, 0], p: [[-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, -0.5]] },
    { n: [0, 0, 1], p: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    { n: [0, 0, -1], p: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
  ];
  const verts = new Float32Array(24 * 6);
  const indices = new Uint16Array(36);
  let vi = 0;
  let ii = 0;
  for (let f = 0; f < 6; f++) {
    const base = f * 4;
    const face = faces[f];
    for (let k = 0; k < 4; k++) {
      verts[vi++] = face.p[k][0];
      verts[vi++] = face.p[k][1];
      verts[vi++] = face.p[k][2];
      verts[vi++] = face.n[0];
      verts[vi++] = face.n[1];
      verts[vi++] = face.n[2];
    }
    indices[ii++] = base;
    indices[ii++] = base + 1;
    indices[ii++] = base + 2;
    indices[ii++] = base;
    indices[ii++] = base + 2;
    indices[ii++] = base + 3;
  }
  return { verts, indices };
}

// Build low-poly icosphere/UV-sphere for GPU-instanced 3D solver particles
function createUnitSphereGeometry(latSegs = 8, lonSegs = 12): { verts: Float32Array; indices: Uint16Array } {
  const vList: number[] = [];
  const iList: number[] = [];
  for (let y = 0; y <= latSegs; y++) {
    const v = y / latSegs;
    const phi = v * Math.PI;
    for (let x = 0; x <= lonSegs; x++) {
      const u = x / lonSegs;
      const theta = u * Math.PI * 2;
      const nx = Math.sin(phi) * Math.cos(theta);
      const ny = Math.cos(phi);
      const nz = Math.sin(phi) * Math.sin(theta);
      vList.push(nx, ny, nz, nx, ny, nz);
    }
  }
  const stride = lonSegs + 1;
  for (let y = 0; y < latSegs; y++) {
    for (let x = 0; x < lonSegs; x++) {
      const a = y * stride + x;
      const b = a + stride;
      iList.push(a, b, a + 1);
      iList.push(b, b + 1, a + 1);
    }
  }
  return { verts: new Float32Array(vList), indices: new Uint16Array(iList) };
}

async function compileVerifiedShader(
  device: WgpuDevice,
  label: string,
  code: string,
): Promise<WgpuBuffer> {
  const mod = device.createShaderModule({ label, code });
  if (typeof mod.getCompilationInfo === 'function') {
    const info = await mod.getCompilationInfo();
    const errors = (info.messages ?? []).filter((m: { type: string }) => m.type === 'error');
    if (errors.length > 0) {
      const msg = errors
        .map((e: { lineNum?: number; message?: string }) => `L${e.lineNum ?? '?'}: ${e.message ?? ''}`)
        .join('; ');
      throw new Error(`WGSL-Kompilierungsfehler in ${label}: ${msg}`);
    }
  }
  return mod;
}

export class TinyAquaWebGPURenderer {
  private device: WgpuDevice;
  private context: WgpuContext;
  private canvasFormat: string;
  private probe: WebGPUProbeResult;

  // Frame uniforms
  private uniformBuffer: WgpuBuffer;
  private uniformData = new Float32Array(UNIFORM_FLOATS + 4);

  // Offscreen render targets
  private width = 1;
  private height = 1;
  private shadowTex: WgpuTexture;
  private sceneColorTex!: WgpuTexture;
  private sceneNormalTex!: WgpuTexture;
  private sceneDepthTex!: WgpuTexture;
  private sceneLitTex!: WgpuTexture;
  private historyTex!: WgpuTexture;

  // Live simulation data textures (decoupled from viewport resolution)
  private simGridN = 0;
  private simField0Tex: WgpuTexture | null = null;
  private simField1Tex: WgpuTexture | null = null;
  private simField0Data = new Float32Array(0);
  private simField1Data = new Float32Array(0);

  // Dynamic heightfield meshes (terrain + water)
  private terrainVertBuf: WgpuBuffer | null = null;
  private waterVertBuf: WgpuBuffer | null = null;
  private gridIdxBuf: WgpuBuffer | null = null;
  private gridIdxCount = 0;
  private terrainVertCpu = new Float32Array(0);
  private waterVertCpu = new Float32Array(0);

  // Instanced solid geometry (boxes for obstacles/crates, spheres for 3D particles)
  private boxVertBuf: WgpuBuffer;
  private boxIdxBuf: WgpuBuffer;
  private boxIdxCount: number;
  private sphereVertBuf: WgpuBuffer;
  private sphereIdxBuf: WgpuBuffer;
  private sphereIdxCount: number;
  private boxInstBuf: WgpuBuffer;
  private boxInstCpu = new Float32Array(512 * 16);
  private sphereInstBuf: WgpuBuffer;
  private sphereInstCpu = new Float32Array(2048 * 16);

  // Photorealistic 6-layer PBR texture arrays (concrete, rock, asphalt, steel, wood, ice)
  private pbrAlbedoTex: WgpuTexture;
  private pbrNormalRoughTex: WgpuTexture;
  private pbrSampler: WgpuSampler;

  // Instanced visual spray/steam billboards
  private quadVertBuf: WgpuBuffer;
  private billboardInstBuf: WgpuBuffer;
  private billboardInstCpu = new Float32Array(MAX_PARTICLES * 8);

  // Pipelines
  private shadowMeshPipeline!: WgpuPipeline;
  private shadowInstPipeline!: WgpuPipeline;
  private skyPipeline!: WgpuPipeline;
  private terrainPipeline!: WgpuPipeline;
  private solidInstPipeline!: WgpuPipeline;
  private gtaoPipeline!: WgpuPipeline;
  private waterPipeline!: WgpuPipeline;
  private billboardPipeline!: WgpuPipeline;
  private postPipeline!: WgpuPipeline;

  // Cached bind groups (each created from its own pipeline's getBindGroupLayout(0))
  private shadowMeshBG!: WgpuBindGroup;
  private shadowInstBG!: WgpuBindGroup;
  private skyBG!: WgpuBindGroup;
  private billboardBG!: WgpuBindGroup;
  private terrainBG: WgpuBindGroup | null = null;
  private solidInstBG!: WgpuBindGroup;
  private gtaoBG!: WgpuBindGroup;
  private waterBG: WgpuBindGroup | null = null;
  private postBG!: WgpuBindGroup;

  // WebGPU validation, device.lost & verified-frame state
  private onRuntimeError?: (reason: string) => void;
  private runtimeErrorLatched = false;
  private hasSubmittedVerifiedFrame = false;
  private uncapturedErrorHandler: ((ev: { error?: { message?: string } }) => void) | null = null;

  // Optional GPU timestamp query
  private timestampSupported = false;
  private querySet: WgpuQuerySet | null = null;
  private queryResolveBuf: WgpuBuffer | null = null;
  private queryReadBuf: WgpuBuffer | null = null;
  private queryReadPending = false;
  private lastGpuMs: number | null = null;

  // Camera matrices & TAA state
  private viewMat = new THREE.Matrix4();
  private projMat = new THREE.Matrix4();
  private viewProjMat = new THREE.Matrix4();
  private invViewProjMat = new THREE.Matrix4();
  private prevViewProjMat = new THREE.Matrix4();
  private lightViewProjMat = new THREE.Matrix4();
  private frameIndex = 0;
  private prevCamPos = new THREE.Vector3(999, 999, 999);
  private prevCamTarget = new THREE.Vector3(999, 999, 999);
  private smoothedExposure = 1.05;
  private disposed = false;

  private constructor(
    device: WgpuDevice,
    context: WgpuContext,
    canvasFormat: string,
    probe: WebGPUProbeResult,
    onRuntimeError?: (reason: string) => void,
  ) {
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.probe = probe;
    this.onRuntimeError = onRuntimeError;
    this.timestampSupported = probe.timestampQuerySupported;

    // Watch device.lost for clean one-shot fallback
    if (device.lost && typeof device.lost.then === 'function') {
      device.lost.then((info: { reason?: string; message?: string }) => {
        if (this.disposed || info?.reason === 'destroyed') return;
        this.reportRuntimeError(
          `WebGPU-Device verloren (${info?.reason ?? 'unknown'}): ${info?.message || 'ohne Details'}`,
        );
      });
    }

    // Watch uncaptured WebGPU validation / OOM errors
    if (typeof device.addEventListener === 'function') {
      this.uncapturedErrorHandler = (ev: { error?: { message?: string } }) => {
        if (this.disposed) return;
        const msg = ev?.error?.message || 'Unbekannter WebGPU-Validierungsfehler';
        this.reportRuntimeError(`WebGPU-Fehler: ${msg}`);
      };
      device.addEventListener('uncapturederror', this.uncapturedErrorHandler);
    }

    // 1. Uniform buffer
    this.uniformBuffer = device.createBuffer({
      label: 'FrameUniforms',
      size: UNIFORM_BYTES,
      usage: 0x0040 | 0x0008, // UNIFORM | COPY_DST
    });

    // 2. Shadow depth map (2048x2048 depth32float)
    this.shadowTex = device.createTexture({
      label: 'ShadowDepth',
      size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE],
      format: 'depth32float',
      usage: 0x10 | 0x04, // RENDER_ATTACHMENT | TEXTURE_BINDING
    });

    // 2b. Photorealistic PBR 2D Texture Arrays (6 seamless layers, upgraded asynchronously)
    this.pbrAlbedoTex = device.createTexture({
      label: 'PbrAlbedoArray',
      size: [PBR_TEX_SIZE, PBR_TEX_SIZE, PBR_LAYER_KEYS.length],
      dimension: '2d',
      format: 'rgba8unorm',
      usage: 0x04 | 0x02, // TEXTURE_BINDING | COPY_DST
    });
    this.pbrNormalRoughTex = device.createTexture({
      label: 'PbrNormalRoughArray',
      size: [PBR_TEX_SIZE, PBR_TEX_SIZE, PBR_LAYER_KEYS.length],
      dimension: '2d',
      format: 'rgba8unorm',
      usage: 0x04 | 0x02, // TEXTURE_BINDING | COPY_DST
    });
    this.pbrSampler = device.createSampler({
      label: 'PbrRepeatSampler',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      magFilter: 'linear',
      minFilter: 'linear',
    });
    this.initializePbrFallbacks();

    // 3. Static unit box, sphere, and billboard quad buffers
    const box = createUnitBoxGeometry();
    this.boxIdxCount = box.indices.length;
    this.boxVertBuf = this.createStaticBuffer('UnitBoxVerts', box.verts, 0x0020);
    this.boxIdxBuf = this.createStaticBuffer('UnitBoxIdx', box.indices, 0x0010);

    const sph = createUnitSphereGeometry(8, 12);
    this.sphereIdxCount = sph.indices.length;
    this.sphereVertBuf = this.createStaticBuffer('UnitSphereVerts', sph.verts, 0x0020);
    this.sphereIdxBuf = this.createStaticBuffer('UnitSphereIdx', sph.indices, 0x0010);

    const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
    this.quadVertBuf = this.createStaticBuffer('BillboardQuad', quadVerts, 0x0020);

    this.boxInstBuf = device.createBuffer({
      label: 'BoxInstances',
      size: this.boxInstCpu.byteLength,
      usage: 0x0020 | 0x0008, // VERTEX | COPY_DST
    });
    this.sphereInstBuf = device.createBuffer({
      label: 'SphereInstances',
      size: this.sphereInstCpu.byteLength,
      usage: 0x0020 | 0x0008,
    });
    this.billboardInstBuf = device.createBuffer({
      label: 'BillboardInstances',
      size: this.billboardInstCpu.byteLength,
      usage: 0x0020 | 0x0008,
    });

    // 4. Optional timestamp query set
    if (this.timestampSupported) {
      try {
        this.querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
        this.queryResolveBuf = device.createBuffer({
          size: 16,
          usage: 0x0200 | 0x0004, // QUERY_RESOLVE | COPY_SRC
        });
        this.queryReadBuf = device.createBuffer({
          size: 16,
          usage: 0x0008 | 0x0001, // COPY_DST | MAP_READ
        });
      } catch {
        this.timestampSupported = false;
      }
    }

    // Precompute directional light view-projection matrix covering [-7, 7]^2
    const lightCam = new THREE.OrthographicCamera(-7.8, 7.8, 7.8, -7.8, 1.0, 34.0);
    lightCam.position.copy(SUN_DIR).multiplyScalar(16.0);
    lightCam.lookAt(0, 0.5, 0);
    lightCam.updateMatrixWorld();
    lightCam.updateProjectionMatrix();
    this.lightViewProjMat.multiplyMatrices(lightCam.projectionMatrix, lightCam.matrixWorldInverse);
  }

  private createStaticBuffer(label: string, data: ArrayBufferView, usageFlag: number): WgpuBuffer {
    const paddedSize = Math.ceil(data.byteLength / 4) * 4;
    const buf = this.device.createBuffer({
      label,
      size: paddedSize,
      usage: usageFlag | 0x0008,
    });
    this.device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return buf;
  }

  private initializePbrFallbacks(): void {
    const pixelCount = PBR_TEX_SIZE * PBR_TEX_SIZE;
    const albBuf = new Uint8Array(pixelCount * 4);
    const nrBuf = new Uint8Array(pixelCount * 4);
    const bytesPerRow = PBR_TEX_SIZE * 4;

    for (let layer = 0; layer < PBR_LAYER_KEYS.length; layer++) {
      const fb = PBR_FALLBACK_LAYER_DATA[layer];
      const [r, g, b] = fb.rgb;
      const roughByte = fb.rough;
      for (let i = 0; i < pixelCount; i++) {
        const p = i << 2;
        albBuf[p] = r;
        albBuf[p + 1] = g;
        albBuf[p + 2] = b;
        albBuf[p + 3] = 255;
        nrBuf[p] = 128;
        nrBuf[p + 1] = 128;
        nrBuf[p + 2] = 255;
        nrBuf[p + 3] = roughByte;
      }
      this.device.queue.writeTexture(
        { texture: this.pbrAlbedoTex, origin: { x: 0, y: 0, z: layer } },
        albBuf,
        { bytesPerRow, rowsPerImage: PBR_TEX_SIZE },
        [PBR_TEX_SIZE, PBR_TEX_SIZE, 1],
      );
      this.device.queue.writeTexture(
        { texture: this.pbrNormalRoughTex, origin: { x: 0, y: 0, z: layer } },
        nrBuf,
        { bytesPerRow, rowsPerImage: PBR_TEX_SIZE },
        [PBR_TEX_SIZE, PBR_TEX_SIZE, 1],
      );
    }
  }

  private async loadPhotorealisticPbrLayers(): Promise<void> {
    const bytesPerRow = PBR_TEX_SIZE * 4;
    for (let layer = 0; layer < PBR_LAYER_KEYS.length; layer++) {
      if (this.disposed) return;
      const key = PBR_LAYER_KEYS[layer];
      const spec = PHOTOREALISTIC_PBR_MAP[key];
      const pixels = await loadPbrLayerPixels(spec.imageUrl, {
        size: PBR_TEX_SIZE,
        normalStrength: spec.normalStrength,
        minRough: spec.minRough,
        maxRough: spec.maxRough,
      });
      if (!pixels || this.disposed) continue;
      this.device.queue.writeTexture(
        { texture: this.pbrAlbedoTex, origin: { x: 0, y: 0, z: layer } },
        pixels.albedo,
        { bytesPerRow, rowsPerImage: PBR_TEX_SIZE },
        [PBR_TEX_SIZE, PBR_TEX_SIZE, 1],
      );
      this.device.queue.writeTexture(
        { texture: this.pbrNormalRoughTex, origin: { x: 0, y: 0, z: layer } },
        pixels.normalRough,
        { bytesPerRow, rowsPerImage: PBR_TEX_SIZE },
        [PBR_TEX_SIZE, PBR_TEX_SIZE, 1],
      );
      await new Promise<void>((resolve) => {
        if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
          window.requestAnimationFrame(() => resolve());
        } else {
          setTimeout(resolve, 0);
        }
      });
    }
  }

  public isFrameVerified(): boolean {
    return this.hasSubmittedVerifiedFrame && !this.runtimeErrorLatched && !this.disposed;
  }

  private reportRuntimeError(reason: string): void {
    if (this.runtimeErrorLatched || this.disposed) return;
    this.runtimeErrorLatched = true;
    this.hasSubmittedVerifiedFrame = false;
    this.onRuntimeError?.(reason);
  }

  public static async create(
    canvas: HTMLCanvasElement,
    existingProbe?: WebGPUProbeResult,
    onRuntimeError?: (reason: string) => void,
  ): Promise<TinyAquaWebGPURenderer> {
    const probe = existingProbe ?? (await probeWebGPUCapabilities());
    if (!probe.available || !probe.adapter) {
      throw new Error(probe.reason ?? 'WebGPU nicht verfügbar');
    }

    const requiredFeatures: string[] = [];
    if (probe.timestampQuerySupported) {
      requiredFeatures.push('timestamp-query');
    }

    let device: WgpuDevice;
    try {
      device = await probe.adapter.requestDevice({ requiredFeatures });
    } catch {
      // Retry without optional timestamp-query
      device = await probe.adapter.requestDevice();
      probe.timestampQuerySupported = false;
    }

    const context = canvas.getContext('webgpu') as WgpuContext | null;
    if (!context) {
      device.destroy();
      throw new Error('canvas.getContext("webgpu") lieferte null');
    }

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const canvasFormat: string = (navigator as any).gpu.getPreferredCanvasFormat();
    context.configure({
      device,
      format: canvasFormat,
      alphaMode: 'opaque',
      usage: 0x10 | 0x04, // RENDER_ATTACHMENT | TEXTURE_BINDING
    });

    const renderer = new TinyAquaWebGPURenderer(
      device,
      context,
      canvasFormat,
      probe,
      onRuntimeError,
    );
    try {
      await renderer.initPipelines();
      renderer.resize(Math.max(1, canvas.width || 800), Math.max(1, canvas.height || 600));
      void renderer.loadPhotorealisticPbrLayers();
    } catch (err) {
      renderer.dispose();
      throw err;
    }
    return renderer;
  }

  private async initPipelines(): Promise<void> {
    const device = this.device;
    const hasErrorScopes =
      typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    if (hasErrorScopes) {
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
    }

    const [
      shadowMod,
      skyMod,
      terrainMod,
      solidMod,
      gtaoMod,
      waterMod,
      billboardMod,
      postMod,
    ] = await Promise.all([
      compileVerifiedShader(device, 'SHADOW_WGSL', SHADOW_WGSL),
      compileVerifiedShader(device, 'SKY_FLOOR_WGSL', SKY_FLOOR_WGSL),
      compileVerifiedShader(device, 'TERRAIN_WGSL', TERRAIN_WGSL),
      compileVerifiedShader(device, 'SOLID_INSTANCED_WGSL', SOLID_INSTANCED_WGSL),
      compileVerifiedShader(device, 'GTAO_SSGI_WGSL', GTAO_SSGI_WGSL),
      compileVerifiedShader(device, 'WATER_SURFACE_WGSL', WATER_SURFACE_WGSL),
      compileVerifiedShader(device, 'PARTICLE_BILLBOARD_WGSL', PARTICLE_BILLBOARD_WGSL),
      compileVerifiedShader(device, 'POST_PROCESS_WGSL', POST_PROCESS_WGSL),
    ]);

    const meshVertLayout = [
      {
        arrayStride: 8 * 4, // pos3 + norm3 + uv2
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
        ],
      },
    ];

    const instSolidVertLayouts = [
      {
        arrayStride: 6 * 4,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
        ],
      },
      {
        arrayStride: 16 * 4,
        stepMode: 'instance',
        attributes: [
          { shaderLocation: 2, offset: 0, format: 'float32x4' },
          { shaderLocation: 3, offset: 16, format: 'float32x4' },
          { shaderLocation: 4, offset: 32, format: 'float32x4' },
          { shaderLocation: 5, offset: 48, format: 'float32x4' },
        ],
      },
    ];

    // 1. Shadow depth pipelines
    this.shadowMeshPipeline = device.createRenderPipeline({
      label: 'ShadowMesh',
      layout: 'auto',
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 8 * 4,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.shadowInstPipeline = device.createRenderPipeline({
      label: 'ShadowInstanced',
      layout: 'auto',
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_instanced',
        buffers: [
          {
            arrayStride: 6 * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          },
          {
            arrayStride: 16 * 4,
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 2, offset: 0, format: 'float32x4' },
              { shaderLocation: 3, offset: 16, format: 'float32x4' },
            ],
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // 2. Sky dome pipeline (MRT: rgba16float color + rgba16float normalRough)
    this.skyPipeline = device.createRenderPipeline({
      label: 'SkyDome',
      layout: 'auto',
      vertex: { module: skyMod, entryPoint: 'vs_main' },
      fragment: {
        module: skyMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });

    // 3. Terrain PBR + POM + PCSS + Caustics pipeline (MRT)
    this.terrainPipeline = device.createRenderPipeline({
      label: 'TerrainPBR',
      layout: 'auto',
      vertex: { module: terrainMod, entryPoint: 'vs_main', buffers: meshVertLayout },
      fragment: {
        module: terrainMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // 4. Instanced Solids (obstacles, buoys, 3D solver particles) (MRT)
    this.solidInstPipeline = device.createRenderPipeline({
      label: 'SolidInstancedPBR',
      layout: 'auto',
      vertex: { module: solidMod, entryPoint: 'vs_main', buffers: instSolidVertLayouts },
      fragment: {
        module: solidMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // 5. GTAO + SSGI fullscreen pass
    this.gtaoPipeline = device.createRenderPipeline({
      label: 'GTAO_SSGI',
      layout: 'auto',
      vertex: { module: gtaoMod, entryPoint: 'vs_main' },
      fragment: {
        module: gtaoMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // 6. Physically-based Water/Ice/Steam surface pass (alpha-blended over sceneLit, read-only depth test)
    this.waterPipeline = device.createRenderPipeline({
      label: 'WaterSurfacePBR',
      layout: 'auto',
      vertex: { module: waterMod, entryPoint: 'vs_main', buffers: meshVertLayout },
      fragment: {
        module: waterMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      // Read-only depth test so PASS 4 can legally sample sceneDepthTex while depth-testing against opaque scene
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });

    // 7. Visual auxiliary particle billboards (spray, droplets, steam)
    this.billboardPipeline = device.createRenderPipeline({
      label: 'VisualBillboards',
      layout: 'auto',
      vertex: {
        module: billboardMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 2 * 4,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
          },
          {
            arrayStride: 8 * 4,
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 1, offset: 0, format: 'float32x4' },
              { shaderLocation: 2, offset: 16, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: billboardMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });

    // 8. HDR Post-Processing (Volumetric Fog + Bloom + TAA + AgX/ACES Tone Mapping)
    this.postPipeline = device.createRenderPipeline({
      label: 'PostProcessHDR',
      layout: 'auto',
      vertex: { module: postMod, entryPoint: 'vs_main' },
      fragment: {
        module: postMod,
        entryPoint: 'fs_main',
        targets: [{ format: this.canvasFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // Per-pipeline bind groups (layout:'auto' layouts are pipeline-exclusive per WebGPU spec)
    const uniformEntry = [{ binding: 0, resource: { buffer: this.uniformBuffer } }];
    this.shadowMeshBG = device.createBindGroup({
      label: 'ShadowMeshBG',
      layout: this.shadowMeshPipeline.getBindGroupLayout(0),
      entries: uniformEntry,
    });
    this.shadowInstBG = device.createBindGroup({
      label: 'ShadowInstancedBG',
      layout: this.shadowInstPipeline.getBindGroupLayout(0),
      entries: uniformEntry,
    });
    this.skyBG = device.createBindGroup({
      label: 'SkyDomeBG',
      layout: this.skyPipeline.getBindGroupLayout(0),
      entries: uniformEntry,
    });
    this.billboardBG = device.createBindGroup({
      label: 'VisualBillboardsBG',
      layout: this.billboardPipeline.getBindGroupLayout(0),
      entries: uniformEntry,
    });

    this.solidInstBG = device.createBindGroup({
      label: 'SolidInstancedBG',
      layout: this.solidInstPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.shadowTex.createView() },
        { binding: 2, resource: this.pbrAlbedoTex.createView({ dimension: '2d-array' }) },
        { binding: 3, resource: this.pbrNormalRoughTex.createView({ dimension: '2d-array' }) },
        { binding: 4, resource: this.pbrSampler },
      ],
    });

    if (hasErrorScopes) {
      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr) {
        throw new Error(`WebGPU Pipeline-Validierungsfehler: ${valErr.message || 'unbekannt'}`);
      }
      if (oomErr) {
        throw new Error(`WebGPU Out-of-Memory bei Pipeline-Erstellung: ${oomErr.message || 'unbekannt'}`);
      }
    }
  }

  public resize(width: number, height: number): void {
    const w = Math.max(64, Math.min(this.probe.maxTextureDimension2D || 4096, Math.round(width)));
    const h = Math.max(64, Math.min(this.probe.maxTextureDimension2D || 4096, Math.round(height)));
    if (w === this.width && h === this.height && this.sceneColorTex) return;

    this.width = w;
    this.height = h;

    this.sceneColorTex?.destroy();
    this.sceneNormalTex?.destroy();
    this.sceneDepthTex?.destroy();
    this.sceneLitTex?.destroy();
    this.historyTex?.destroy();

    const colorUsage = 0x10 | 0x04 | 0x02 | 0x01; // RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_DST | COPY_SRC
    this.sceneColorTex = this.device.createTexture({
      label: 'SceneColorHDR',
      size: [w, h],
      format: 'rgba16float',
      usage: colorUsage,
    });
    this.sceneNormalTex = this.device.createTexture({
      label: 'SceneNormalRough',
      size: [w, h],
      format: 'rgba16float',
      usage: 0x10 | 0x04,
    });
    this.sceneDepthTex = this.device.createTexture({
      label: 'SceneDepth',
      size: [w, h],
      format: 'depth32float',
      usage: 0x10 | 0x04,
    });
    this.sceneLitTex = this.device.createTexture({
      label: 'SceneLitHDR',
      size: [w, h],
      format: 'rgba16float',
      usage: colorUsage,
    });
    this.historyTex = this.device.createTexture({
      label: 'TaaHistoryHDR',
      size: [w, h],
      format: 'rgba16float',
      usage: colorUsage,
    });

    this.gtaoBG = this.device.createBindGroup({
      layout: this.gtaoPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.sceneColorTex.createView() },
        { binding: 2, resource: this.sceneNormalTex.createView() },
        { binding: 3, resource: this.sceneDepthTex.createView() },
      ],
    });

    this.postBG = this.device.createBindGroup({
      layout: this.postPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.sceneLitTex.createView() },
        { binding: 2, resource: this.historyTex.createView() },
        { binding: 3, resource: this.sceneDepthTex.createView() },
      ],
    });

    this.rebuildSimBindGroups();
  }

  private ensureSimGridResources(n: number): void {
    if (this.simGridN === n && this.simField0Tex && this.terrainVertBuf) return;
    this.simGridN = n;

    this.simField0Tex?.destroy();
    this.simField1Tex?.destroy();
    this.terrainVertBuf?.destroy();
    this.waterVertBuf?.destroy();
    this.gridIdxBuf?.destroy();

    this.simField0Data = new Float32Array(n * n * 4);
    this.simField1Data = new Float32Array(n * n * 4);
    this.simField0Tex = this.device.createTexture({
      label: 'SimField0',
      size: [n, n],
      format: 'rgba32float',
      usage: 0x04 | 0x02, // TEXTURE_BINDING | COPY_DST
    });
    this.simField1Tex = this.device.createTexture({
      label: 'SimField1',
      size: [n, n],
      format: 'rgba32float',
      usage: 0x04 | 0x02,
    });

    const vertCount = n * n;
    this.terrainVertCpu = new Float32Array(vertCount * 8);
    this.waterVertCpu = new Float32Array(vertCount * 8);
    // Pre-fill constant XZ & UV coordinates
    for (let z = 0; z < n; z++) {
      const v = z / (n - 1);
      const wz = (v - 0.5) * WORLD_SIZE;
      for (let x = 0; x < n; x++) {
        const u = x / (n - 1);
        const wx = (u - 0.5) * WORLD_SIZE;
        const o = (z * n + x) * 8;
        this.terrainVertCpu[o] = wx;
        this.terrainVertCpu[o + 2] = wz;
        this.terrainVertCpu[o + 4] = 1;
        this.terrainVertCpu[o + 6] = u;
        this.terrainVertCpu[o + 7] = v;

        this.waterVertCpu[o] = wx;
        this.waterVertCpu[o + 2] = wz;
        this.waterVertCpu[o + 4] = 1;
        this.waterVertCpu[o + 6] = u;
        this.waterVertCpu[o + 7] = v;
      }
    }

    this.terrainVertBuf = this.device.createBuffer({
      label: 'TerrainVerts',
      size: this.terrainVertCpu.byteLength,
      usage: 0x0020 | 0x0008,
    });
    this.waterVertBuf = this.device.createBuffer({
      label: 'WaterVerts',
      size: this.waterVertCpu.byteLength,
      usage: 0x0020 | 0x0008,
    });

    const quadCount = (n - 1) * (n - 1);
    const indices = new Uint32Array(quadCount * 6);
    let ii = 0;
    for (let z = 0; z < n - 1; z++) {
      for (let x = 0; x < n - 1; x++) {
        const i00 = z * n + x;
        const i10 = i00 + 1;
        const i01 = i00 + n;
        const i11 = i01 + 1;
        indices[ii++] = i00;
        indices[ii++] = i01;
        indices[ii++] = i10;
        indices[ii++] = i10;
        indices[ii++] = i01;
        indices[ii++] = i11;
      }
    }
    this.gridIdxCount = indices.length;
    this.gridIdxBuf = this.createStaticBuffer('GridIndices', indices, 0x0010);

    this.rebuildSimBindGroups();
  }

  private rebuildSimBindGroups(): void {
    if (!this.simField0Tex || !this.simField1Tex || !this.sceneLitTex) return;
    this.terrainBG = this.device.createBindGroup({
      layout: this.terrainPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.simField0Tex.createView() },
        { binding: 2, resource: this.simField1Tex.createView() },
        { binding: 3, resource: this.shadowTex.createView() },
        { binding: 4, resource: this.pbrAlbedoTex.createView({ dimension: '2d-array' }) },
        { binding: 5, resource: this.pbrNormalRoughTex.createView({ dimension: '2d-array' }) },
        { binding: 6, resource: this.pbrSampler },
      ],
    });
    this.waterBG = this.device.createBindGroup({
      layout: this.waterPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.sceneLitTex.createView() },
        { binding: 2, resource: this.sceneDepthTex.createView() },
        { binding: 3, resource: this.simField0Tex.createView() },
        { binding: 4, resource: this.simField1Tex.createView() },
        { binding: 5, resource: this.shadowTex.createView() },
      ],
    });
  }

  private uploadSimulationFields(engine: WaterEngine): void {
    const n = engine.n;
    this.ensureSimGridResources(n);

    const f0 = this.simField0Data;
    const f1 = this.simField1Data;
    const tv = this.terrainVertCpu;
    const wv = this.waterVertCpu;
    const twoDx = 2 * engine.dx;

    const terrain = engine.terrain;
    const water = engine.water;
    const obstacle = engine.obstacle;
    const obstacleTop = engine.obstacleTop;
    const velX = engine.velX;
    const velZ = engine.velZ;
    const vort = engine.vorticity;
    const sed = engine.sediment;
    const ice = engine.ice;
    const gw = engine.groundwater;

    // 1. Pack read-only simulation textures + vertex Y positions
    for (let i = 0; i < n * n; i++) {
      const b = terrain[i];
      const h = water[i];
      const isObs = obstacle[i] !== 0;
      const effBed = isObs && obstacleTop[i] > b ? obstacleTop[i] : b;
      const isWet = h > 0.006 || ice[i] > 0.01;
      const overtopBlend = isObs && isWet ? Math.max(0, Math.min(1, (h - 0.008) / 0.045)) : 0;

      let waterY = b - 0.06;
      let tuckedWallDepth = 0;
      if (isWet) {
        waterY = effBed + h + (isObs ? 0.036 : 0);
      } else if (isObs) {
        const gx = i % n;
        const gz = (i - gx) / n;
        let nbMaxY = -Infinity;
        let nbMaxDepth = 0;
        const tryNb = (nIdx: number) => {
          const nh = water[nIdx];
          if (nh > 0.006 || ice[nIdx] > 0.01) {
            const nb = terrain[nIdx];
            const nObs = obstacle[nIdx] !== 0;
            const nEff = nObs && obstacleTop[nIdx] > nb ? obstacleTop[nIdx] : nb;
            const ny = nEff + nh;
            if (ny > nbMaxY) nbMaxY = ny;
            if (!nObs && nh > nbMaxDepth) nbMaxDepth = nh;
          }
        };
        if (gx > 0) tryNb(i - 1);
        if (gx < n - 1) tryNb(i + 1);
        if (gz > 0) tryNb(i - n);
        if (gz < n - 1) tryNb(i + n);
        if (nbMaxY > -Infinity) {
          waterY = Math.min(effBed - 0.05, nbMaxY);
          if (nbMaxY < effBed - 0.04) tuckedWallDepth = nbMaxDepth;
        }
      }

      const o4 = i * 4;
      f0[o4] = effBed;
      f0[o4 + 1] = isWet ? h + overtopBlend * 0.68 : tuckedWallDepth;
      f0[o4 + 2] = velX[i];
      f0[o4 + 3] = velZ[i];

      f1[o4] = vort[i];
      f1[o4 + 1] = sed[i];
      f1[o4 + 2] = ice[i];
      f1[o4 + 3] = Math.min(1, gw[i] * 2.5 + (h > 0.005 ? 1 : 0));

      const o8 = i * 8;
      tv[o8 + 1] = b;
      wv[o8 + 1] = waterY;
    }

    // 1b. Exact box-edge overfall nappe clearance so exterior water triangles clear concrete corners
    if (engine.obstacleBoxes.length > 0) {
      const worldSize = engine.dx * (n - 1);
      const halfW = worldSize * 0.5;
      const invWorld = (n - 1) / worldSize;
      for (const box of engine.obstacleBoxes) {
        if (box.blocksFlow === false) continue;
        const minX = box.x - box.width * 0.5;
        const maxX = box.x + box.width * 0.5;
        const minZ = box.z - box.depth * 0.5;
        const maxZ = box.z + box.depth * 0.5;
        const crestY = (box.yBase !== undefined ? box.yBase : -0.1) + box.height;
        const clearanceY = crestY + 0.032;

        const gx0 = Math.max(0, Math.floor((minX + halfW) * invWorld) - 1);
        const gx1 = Math.min(n - 1, Math.ceil((maxX + halfW) * invWorld) + 1);
        const gz0 = Math.max(0, Math.floor((minZ + halfW) * invWorld) - 1);
        const gz1 = Math.min(n - 1, Math.ceil((maxZ + halfW) * invWorld) + 1);

        for (let gz = gz0; gz <= gz1; gz++) {
          const wz = (gz / (n - 1) - 0.5) * worldSize;
          for (let gx = gx0; gx <= gx1; gx++) {
            const idx = gz * n + gx;
            if (obstacle[idx] !== 0) continue;
            const wx = (gx / (n - 1) - 0.5) * worldSize;

            let liftedY = wv[idx * 8 + 1];
            let wasLifted = false;
            for (let dz = -1; dz <= 1; dz++) {
              const nz = gz + dz;
              if (nz < 0 || nz >= n) continue;
              const nWz = (nz / (n - 1) - 0.5) * worldSize;
              if (nWz < minZ - 1e-4 || nWz > maxZ + 1e-4) continue;
              for (let dx = -1; dx <= 1; dx++) {
                if (dx === 0 && dz === 0) continue;
                const nx = gx + dx;
                if (nx < 0 || nx >= n) continue;
                const nIdx = nz * n + nx;
                if (obstacle[nIdx] === 0) continue;
                if (water[nIdx] <= 0.006 && ice[nIdx] <= 0.01) continue;
                const nWx = (nx / (n - 1) - 0.5) * worldSize;
                if (nWx < minX - 1e-4 || nWx > maxX + 1e-4) continue;

                const yIn = wv[nIdx * 8 + 1];
                if (yIn < crestY + 0.02) continue;

                let tEdge = 1.0;
                const dxSeg = wx - nWx;
                const dzSeg = wz - nWz;
                if (dxSeg > 1e-6 && wx > maxX) {
                  tEdge = Math.min(tEdge, (maxX - nWx) / dxSeg);
                } else if (dxSeg < -1e-6 && wx < minX) {
                  tEdge = Math.min(tEdge, (minX - nWx) / dxSeg);
                }
                if (dzSeg > 1e-6 && wz > maxZ) {
                  tEdge = Math.min(tEdge, (maxZ - nWz) / dzSeg);
                } else if (dzSeg < -1e-6 && wz < minZ) {
                  tEdge = Math.min(tEdge, (minZ - nWz) / dzSeg);
                }

                const tClamped = Math.max(0.08, Math.min(0.98, tEdge));
                const reqY = Math.min(yIn, (clearanceY - yIn * (1 - tClamped)) / tClamped);
                if (reqY > liftedY) {
                  liftedY = reqY;
                  wasLifted = true;
                }
              }
            }
            if (wasLifted) {
              wv[idx * 8 + 1] = liftedY;
              f0[idx * 4 + 1] = Math.max(f0[idx * 4 + 1], 0.58);
            }
          }
        }
      }
    }

    // 2. Fast analytical finite-difference vertex normals
    for (let z = 0; z < n; z++) {
      const zU = z > 0 ? z - 1 : 0;
      const zD = z < n - 1 ? z + 1 : n - 1;
      const row = z * n;
      const rowU = zU * n;
      const rowD = zD * n;
      for (let x = 0; x < n; x++) {
        const xL = x > 0 ? x - 1 : 0;
        const xR = x < n - 1 ? x + 1 : n - 1;
        const o8 = (row + x) * 8;

        // Terrain normal
        const tnx = terrain[row + xL] - terrain[row + xR];
        const tnz = terrain[rowU + x] - terrain[rowD + x];
        const tinv = 1 / Math.sqrt(tnx * tnx + twoDx * twoDx + tnz * tnz);
        tv[o8 + 3] = tnx * tinv;
        tv[o8 + 4] = twoDx * tinv;
        tv[o8 + 5] = tnz * tinv;

        // Water surface normal from final smoothed/lifted mesh heights
        const eL = wv[(row + xL) * 8 + 1];
        const eR = wv[(row + xR) * 8 + 1];
        const eU = wv[(rowU + x) * 8 + 1];
        const eD = wv[(rowD + x) * 8 + 1];
        const wnx = eL - eR;
        const wnz = eU - eD;
        const winv = 1 / Math.sqrt(wnx * wnx + twoDx * twoDx + wnz * wnz);
        wv[o8 + 3] = wnx * winv;
        wv[o8 + 4] = twoDx * winv;
        wv[o8 + 5] = wnz * winv;
      }
    }

    const q = this.device.queue;
    q.writeTexture(
      { texture: this.simField0Tex },
      f0.buffer,
      { bytesPerRow: n * 16, rowsPerImage: n },
      { width: n, height: n },
    );
    q.writeTexture(
      { texture: this.simField1Tex },
      f1.buffer,
      { bytesPerRow: n * 16, rowsPerImage: n },
      { width: n, height: n },
    );
    q.writeBuffer(this.terrainVertBuf, 0, tv.buffer);
    q.writeBuffer(this.waterVertBuf, 0, wv.buffer);
  }

  private packInstances(
    engine: WaterEngine,
    config: SimulationConfig,
    probePos: { x: number; z: number } | null,
  ): { boxCount: number; sphereCount: number; billboardCount: number } {
    let boxCount = 0;
    const bArr = this.boxInstCpu;
    const pushBox = (
      x: number,
      y: number,
      z: number,
      sx: number,
      sy: number,
      sz: number,
      r: number,
      g: number,
      b: number,
      rough: number,
      metal: number,
      emissive = 0,
      matLayer = -1,
      uvScale = 0.42,
      normalStrength = 0.9,
    ) => {
      if (boxCount >= 512) return;
      const o = boxCount * 16;
      bArr[o] = x;
      bArr[o + 1] = y;
      bArr[o + 2] = z;
      bArr[o + 3] = sx;
      bArr[o + 4] = sy;
      bArr[o + 5] = sz;
      bArr[o + 6] = rough;
      bArr[o + 7] = metal;
      bArr[o + 8] = r;
      bArr[o + 9] = g;
      bArr[o + 10] = b;
      bArr[o + 11] = emissive;
      bArr[o + 12] = matLayer;
      bArr[o + 13] = uvScale;
      bArr[o + 14] = normalStrength;
      bArr[o + 15] = 0;
      boxCount++;
    };

    // Flume perimeter base plinth (brushed steel) & retaining walls (photorealistic hydraulic concrete)
    const wallH = 1.6;
    const half = WORLD_SIZE * 0.5;
    pushBox(0, -0.35, 0, WORLD_SIZE + 0.4, 0.5, WORLD_SIZE + 0.4, 0.62, 0.67, 0.73, 0.42, 0.52, 0, 3, 0.28, 0.65);
    pushBox(-half - 0.12, wallH * 0.35, 0, 0.22, wallH, WORLD_SIZE + 0.44, 0.88, 0.90, 0.92, 0.74, 0.04, 0, 0, 0.36, 0.85);
    pushBox(half + 0.12, wallH * 0.35, 0, 0.22, wallH, WORLD_SIZE + 0.44, 0.88, 0.90, 0.92, 0.74, 0.04, 0, 0, 0.36, 0.85);
    pushBox(0, wallH * 0.35, -half - 0.12, WORLD_SIZE + 0.44, wallH, 0.22, 0.88, 0.90, 0.92, 0.74, 0.04, 0, 0, 0.36, 0.85);

    // Obstacles from simulation engine mapped directly to photorealistic PBR layers
    for (const ob of engine.obstacleBoxes) {
      if (ob.destroyed) continue;
      const cy = (ob.yBase ?? -0.1) + ob.height * 0.5;
      if (ob.kind === 'bridge_deck') {
        // Layer 2: Basalt Asphalt road deck
        pushBox(ob.x, cy, ob.z, ob.width, ob.height, ob.depth, 0.95, 0.96, 0.98, 0.78, 0.04, 0, 2, 0.48, 0.92);
      } else if (ob.kind === 'steel_gate') {
        // Layer 3: Brushed Titanium Steel sluice gate
        pushBox(ob.x, cy, ob.z, ob.width, ob.height, ob.depth, 0.84, 0.89, 0.95, 0.32, 0.82, 0, 3, 0.55, 0.75);
      } else if (ob.kind === 'railing') {
        // Layer 3: Brushed Steel bridge railing
        pushBox(ob.x, cy, ob.z, ob.width, ob.height, ob.depth, 0.92, 0.95, 0.98, 0.28, 0.86, 0, 3, 0.75, 0.65);
      } else {
        // Layer 0: Hydraulic Concrete (dams, piers, breakwaters, weirs, baffles)
        pushBox(ob.x, cy, ob.z, ob.width, ob.height, ob.depth, 0.96, 0.96, 0.95, 0.72, 0.03, 0, 0, 0.42, 0.95);
      }
    }

    // Floating bodies
    if (config.buoyancyEnabled) {
      for (const body of engine.bodies) {
        if (body.id === 'buoy') {
          pushBox(body.x, body.y, body.z, body.size * 0.85, body.size * 0.75, body.size * 0.85, 0.78, 0.24, 0.12, 0.38, 0.45, 0, -1);
          pushBox(body.x, body.y + body.size * 0.65, body.z, 0.08, body.size * 0.55, 0.08, 0.85, 0.90, 0.94, 0.28, 0.85, 0, 3, 1.2, 0.6);
        } else if (body.id === 'ice') {
          // Layer 5: Glacial Ice block
          pushBox(body.x, body.y, body.z, body.size, body.size * 0.8, body.size, 0.95, 0.99, 1.0, 0.16, 0.04, 0, 5, 0.95, 0.85);
        } else {
          // Layer 4: Weathered Coastal Oak wooden crate
          pushBox(body.x, body.y, body.z, body.size, body.size, body.size, 0.98, 0.94, 0.90, 0.68, 0.02, 0, 4, 0.95, 0.92);
        }
      }
    }

    // 3D Sensor Probe beacon
    if (probePos) {
      const idx = engine.worldToIndex(probePos.x, probePos.z);
      const py = engine.getEffectiveBed(idx) + engine.water[idx];
      pushBox(probePos.x, py + 0.65, probePos.z, 0.05, 1.3, 0.05, 0.86, 0.90, 0.94, 0.25, 0.85, 0, 3, 1.4, 0.55);
      pushBox(probePos.x, py + 1.35, probePos.z, 0.18, 0.18, 0.18, 0.14, 0.82, 0.92, 0.2, 0.1, 1.4, -1);
    }

    if (boxCount > 0) {
      this.device.queue.writeBuffer(this.boxInstBuf, 0, bArr.buffer, 0, boxCount * 16 * 4);
    }

    // 3D Particle solver spheres (GPU instanced, untextured)
    let sphereCount = 0;
    const sArr = this.sphereInstCpu;
    if (isParticleSolver(config.solverMode)) {
      const ps = engine.particleSolver;
      const isIce = config.temperatureC <= 0;
      const radius = config.particleCount > 900 ? 0.17 : 0.21;
      for (let i = 0; i < ps.count && sphereCount < 2048; i++) {
        const i3 = i * 3;
        const px = ps.pos[i3];
        const py = ps.pos[i3 + 1];
        const pz = ps.pos[i3 + 2];
        if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
        const spd = Math.hypot(ps.vel[i3], ps.vel[i3 + 1], ps.vel[i3 + 2]);
        const foam = Math.min(1, spd * 0.22);
        const o = sphereCount * 16;
        sArr[o] = px;
        sArr[o + 1] = py;
        sArr[o + 2] = pz;
        sArr[o + 3] = radius;
        sArr[o + 4] = radius;
        sArr[o + 5] = radius;
        sArr[o + 6] = isIce ? 0.22 : 0.08 + foam * 0.35;
        sArr[o + 7] = 0.02;
        if (config.renderMode === 'velocity') {
          const t = Math.min(1, spd / 4.5);
          sArr[o + 8] = 0.08 + t * 0.15;
          sArr[o + 9] = 0.28 + t * 0.62;
          sArr[o + 10] = 0.55 + t * 0.15;
        } else if (isIce) {
          sArr[o + 8] = 0.72;
          sArr[o + 9] = 0.86;
          sArr[o + 10] = 0.96;
        } else {
          sArr[o + 8] = 0.08 + foam * 0.72;
          sArr[o + 9] = 0.32 + foam * 0.56;
          sArr[o + 10] = 0.48 + foam * 0.44;
        }
        sArr[o + 11] = 0;
        sArr[o + 12] = -1;
        sArr[o + 13] = 1;
        sArr[o + 14] = 0;
        sArr[o + 15] = 0;
        sphereCount++;
      }
      if (sphereCount > 0) {
        this.device.queue.writeBuffer(this.sphereInstBuf, 0, sArr.buffer, 0, sphereCount * 16 * 4);
      }
    }

    // Visual auxiliary spray/mist/steam billboards (purely visual, zero physics modification)
    let billboardCount = 0;
    if (config.showParticles || config.temperatureC >= 86) {
      const pArr = this.billboardInstCpu;
      for (let i = 0; i < MAX_PARTICLES; i++) {
        const life = engine.pLife[i];
        if (life <= 0) continue;
        const i3 = i * 3;
        const kind = engine.pKind[i]; // 0 = droplet/spray, 1 = steam
        const maxL = Math.max(0.05, engine.pMaxLife[i]);
        const frac = Math.max(0, Math.min(1, life / maxL));
        const o = billboardCount * 8;
        pArr[o] = engine.pPos[i3];
        pArr[o + 1] = engine.pPos[i3 + 1];
        pArr[o + 2] = engine.pPos[i3 + 2];
        pArr[o + 3] = kind === 1 ? 0.32 + (1 - frac) * 0.45 : 0.14;
        pArr[o + 4] = kind === 1 ? 0.88 : 0.92;
        pArr[o + 5] = kind === 1 ? 0.90 : 0.95;
        pArr[o + 6] = kind === 1 ? 0.93 : 0.98;
        pArr[o + 7] = (kind === 1 ? 0.34 : 0.62) * frac;
        billboardCount++;
      }
      if (billboardCount > 0) {
        this.device.queue.writeBuffer(this.billboardInstBuf, 0, pArr.buffer, 0, billboardCount * 8 * 4);
      }
    }

    return { boxCount, sphereCount, billboardCount };
  }

  public renderFrame(
    engine: WaterEngine,
    config: SimulationConfig,
    graphics: GraphicsSettings,
    cameraPos: THREE.Vector3,
    cameraTarget: THREE.Vector3,
    probePos: { x: number; z: number } | null,
  ): { renderCpuMs: number; renderGpuMs: number | null; drawCalls: number; gpuMemoryEstimateKb: number } {
    if (this.disposed) {
      return { renderCpuMs: 0, renderGpuMs: null, drawCalls: 0, gpuMemoryEstimateKb: 0 };
    }
    const tCpu0 = performance.now();
    this.uploadSimulationFields(engine);
    const { boxCount, sphereCount, billboardCount } = this.packInstances(engine, config, probePos);

    // Camera matrices (WebGPU NDC Z in [0, 1])
    const aspect = this.width / Math.max(1, this.height);
    this.projMat.makePerspective(
      -Math.tan((42 * Math.PI) / 360) * 0.1 * aspect,
      Math.tan((42 * Math.PI) / 360) * 0.1 * aspect,
      Math.tan((42 * Math.PI) / 360) * 0.1,
      -Math.tan((42 * Math.PI) / 360) * 0.1,
      0.1,
      120.0,
      THREE.WebGPUCoordinateSystem,
    );
    this.viewMat.lookAt(cameraPos, cameraTarget, new THREE.Vector3(0, 1, 0)).invert();
    // wait: Matrix4.lookAt builds a rotation+translation matrix for object-to-world; viewMatrix = inverse!
    const camWorld = new THREE.Matrix4().lookAt(cameraPos, cameraTarget, new THREE.Vector3(0, 1, 0));
    camWorld.setPosition(cameraPos);
    this.viewMat.copy(camWorld).invert();

    this.prevViewProjMat.copy(this.viewProjMat);
    this.viewProjMat.multiplyMatrices(this.projMat, this.viewMat);
    this.invViewProjMat.copy(this.viewProjMat).invert();

    const camMoved =
      cameraPos.distanceToSquared(this.prevCamPos) > 1e-5 ||
      cameraTarget.distanceToSquared(this.prevCamTarget) > 1e-5;
    this.prevCamPos.copy(cameraPos);
    this.prevCamTarget.copy(cameraTarget);

    // Halton TAA subpixel jitter (only when TAA enabled & static/smooth)
    const jIdx = this.frameIndex % HALTON_JITTER.length;
    const jx = graphics.enableTaa ? ((HALTON_JITTER[jIdx][0] - 0.5) * 1.4) / this.width : 0;
    const jy = graphics.enableTaa ? ((HALTON_JITTER[jIdx][1] - 0.5) * 1.4) / this.height : 0;

    // Gentle auto-exposure target (higher exposure slightly in icy/bright scenes is damped)
    const targetExp = config.temperatureC <= 0 ? 0.96 : 1.06;
    this.smoothedExposure += (targetExp - this.smoothedExposure) * 0.08;

    // Pack FrameUniforms
    const u = this.uniformData;
    u.set(this.viewProjMat.elements, 0);
    u.set(this.invViewProjMat.elements, 16);
    u.set(this.prevViewProjMat.elements, 32);
    u.set(this.lightViewProjMat.elements, 48);

    // cameraPosTime
    u[64] = cameraPos.x;
    u[65] = cameraPos.y;
    u[66] = cameraPos.z;
    u[67] = engine.time;
    // sunDirIntensity
    u[68] = SUN_DIR.x;
    u[69] = SUN_DIR.y;
    u[70] = SUN_DIR.z;
    u[71] = 2.65;
    // viewportSim
    u[72] = this.width;
    u[73] = this.height;
    u[74] = engine.n;
    u[75] = WORLD_SIZE;
    // envParams
    u[76] = config.temperatureC;
    u[77] = config.windSpeed;
    u[78] = (config.windAngle * Math.PI) / 180;
    u[79] = RENDER_MODE_TO_INT[config.renderMode] ?? 0;
    // flagsA
    u[80] = graphics.enableSsr ? 1 : 0;
    u[81] = graphics.enableGtao ? 1 : 0;
    u[82] = graphics.enablePcss ? 1 : 0;
    u[83] = graphics.enableCaustics ? 1 : 0;
    // flagsB
    u[84] = graphics.enableVolumetricFog ? 1 : 0;
    u[85] = graphics.enableBloom ? 1 : 0;
    u[86] = graphics.enableTaa ? 1 : 0;
    u[87] = graphics.toneMapping === 'aces' ? 1 : 0;
    // jitterExposure
    u[88] = jx;
    u[89] = jy;
    u[90] = this.smoothedExposure;
    u[91] = camMoved || this.frameIndex === 0 ? 1 : 0;
    // molOptics (Lorentz-Lorenz IOR, Fresnel F0, Beer-Lambert density scale, capillary tension scale)
    const molOptics = computeMolecularDensityState({
      waterDensityKgM3: config.waterDensity,
      temperatureC: config.temperatureC,
    });
    u[92] = molOptics.refractiveIndexN;
    u[93] = molOptics.fresnelF0;
    u[94] = molOptics.opticalAbsorptionScale;
    u[95] = molOptics.capillaryTensionScale;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, u.buffer, 0, UNIFORM_BYTES);

    if (this.disposed || this.runtimeErrorLatched) {
      return {
        renderCpuMs: 0,
        renderGpuMs: this.lastGpuMs,
        drawCalls: 0,
        gpuMemoryEstimateKb: 0,
      };
    }

    const hasErrorScopes =
      typeof this.device.pushErrorScope === 'function' &&
      typeof this.device.popErrorScope === 'function';
    if (hasErrorScopes) {
      this.device.pushErrorScope('out-of-memory');
      this.device.pushErrorScope('validation');
    }

    const encoder = this.device.createCommandEncoder({ label: 'TinyAquaFrame' });
    let drawCalls = 0;

    const useTs = Boolean(this.timestampSupported && this.querySet && !this.queryReadPending);

    // PASS 1: Directional Shadow Map (2048x2048)
    {
      const passDesc: Record<string, unknown> = {
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.shadowTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      };
      if (useTs) {
        passDesc.timestampWrites = { querySet: this.querySet, beginningOfPassWriteIndex: 0 };
      }
      const pass = encoder.beginRenderPass(passDesc);
      pass.setPipeline(this.shadowMeshPipeline);
      pass.setBindGroup(0, this.shadowMeshBG);
      pass.setVertexBuffer(0, this.terrainVertBuf);
      pass.setIndexBuffer(this.gridIdxBuf, 'uint32');
      pass.drawIndexed(this.gridIdxCount);
      drawCalls++;

      if (boxCount > 0) {
        pass.setPipeline(this.shadowInstPipeline);
        pass.setBindGroup(0, this.shadowInstBG);
        pass.setVertexBuffer(0, this.boxVertBuf);
        pass.setVertexBuffer(1, this.boxInstBuf);
        pass.setIndexBuffer(this.boxIdxBuf, 'uint16');
        pass.drawIndexed(this.boxIdxCount, boxCount);
        drawCalls++;
      }
      if (sphereCount > 0) {
        pass.setPipeline(this.shadowInstPipeline);
        pass.setBindGroup(0, this.shadowInstBG);
        pass.setVertexBuffer(0, this.sphereVertBuf);
        pass.setVertexBuffer(1, this.sphereInstBuf);
        pass.setIndexBuffer(this.sphereIdxBuf, 'uint16');
        pass.drawIndexed(this.sphereIdxCount, sphereCount);
        drawCalls++;
      }
      pass.end();
    }

    // PASS 2: Opaque Scene (Sky + Terrain PBR/POM/Caustics + Instanced Obstacles/Bodies/3D Particles)
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.sceneColorTex.createView(),
            clearValue: { r: 0.12, g: 0.22, b: 0.36, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
          {
            view: this.sceneNormalTex.createView(),
            clearValue: { r: 0.5, g: 1.0, b: 0.5, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.sceneDepthTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });

      // Sky dome
      pass.setPipeline(this.skyPipeline);
      pass.setBindGroup(0, this.skyBG);
      pass.draw(3);
      drawCalls++;

      // Terrain
      if (this.terrainBG) {
        pass.setPipeline(this.terrainPipeline);
        pass.setBindGroup(0, this.terrainBG);
        pass.setVertexBuffer(0, this.terrainVertBuf);
        pass.setIndexBuffer(this.gridIdxBuf, 'uint32');
        pass.drawIndexed(this.gridIdxCount);
        drawCalls++;
      }

      // Instanced boxes (flume, obstacles, crates, probe)
      if (boxCount > 0) {
        pass.setPipeline(this.solidInstPipeline);
        pass.setBindGroup(0, this.solidInstBG);
        pass.setVertexBuffer(0, this.boxVertBuf);
        pass.setVertexBuffer(1, this.boxInstBuf);
        pass.setIndexBuffer(this.boxIdxBuf, 'uint16');
        pass.drawIndexed(this.boxIdxCount, boxCount);
        drawCalls++;
      }

      // Instanced 3D solver particles
      if (sphereCount > 0) {
        pass.setPipeline(this.solidInstPipeline);
        pass.setBindGroup(0, this.solidInstBG);
        pass.setVertexBuffer(0, this.sphereVertBuf);
        pass.setVertexBuffer(1, this.sphereInstBuf);
        pass.setIndexBuffer(this.sphereIdxBuf, 'uint16');
        pass.drawIndexed(this.sphereIdxCount, sphereCount);
        drawCalls++;
      }
      pass.end();
    }

    // PASS 3: GTAO + Contact Shadows + Subtle SSGI -> sceneLitTex
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.sceneLitTex.createView(),
            loadOp: 'clear',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            storeOp: 'store',
          },
        ],
      });
      pass.setPipeline(this.gtaoPipeline);
      pass.setBindGroup(0, this.gtaoBG);
      pass.draw(3);
      drawCalls++;
      pass.end();
    }

    // PASS 4: Physically-Based Water Surface (Snell Refraction + Beer-Lambert + SSS + SSR + Fresnel + Foam + Ice)
    // Uses read-only depth attachment (depthReadOnly: true, depthLoadOp/depthStoreOp omitted,
    // depthWriteEnabled: false on both WaterSurfacePBR and VisualBillboards) so sceneDepthTex
    // can be legally sampled in waterBG binding 2 while preserving opaque occlusion & PASS 5 fog depth.
    encoder.copyTextureToTexture(
      { texture: this.sceneLitTex },
      { texture: this.sceneColorTex },
      [this.width, this.height],
    );
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.sceneColorTex.createView(),
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.sceneDepthTex.createView(),
          depthReadOnly: true,
        },
      });

      if (!isParticleSolver(config.solverMode) && this.waterBG) {
        pass.setPipeline(this.waterPipeline);
        pass.setBindGroup(0, this.waterBG);
        pass.setVertexBuffer(0, this.waterVertBuf);
        pass.setIndexBuffer(this.gridIdxBuf, 'uint32');
        pass.drawIndexed(this.gridIdxCount);
        drawCalls++;
      }

      if (billboardCount > 0) {
        pass.setPipeline(this.billboardPipeline);
        pass.setBindGroup(0, this.billboardBG);
        pass.setVertexBuffer(0, this.quadVertBuf);
        pass.setVertexBuffer(1, this.billboardInstBuf);
        pass.draw(6, billboardCount);
        drawCalls++;
      }
      pass.end();
    }

    // Copy HDR composite into sceneLitTex for post-process read
    encoder.copyTextureToTexture(
      { texture: this.sceneColorTex },
      { texture: this.sceneLitTex },
      [this.width, this.height],
    );

    // PASS 5: HDR Post-Processing (Volumetric Fog + Bloom + TAA + AgX/ACES -> Swapchain)
    {
      const swapView = this.context.getCurrentTexture().createView();
      const passDesc: Record<string, unknown> = {
        colorAttachments: [
          {
            view: swapView,
            loadOp: 'clear',
            clearValue: { r: 0.05, g: 0.08, b: 0.14, a: 1 },
            storeOp: 'store',
          },
        ],
      };
      if (useTs) {
        passDesc.timestampWrites = { querySet: this.querySet, endOfPassWriteIndex: 1 };
      }
      const pass = encoder.beginRenderPass(passDesc);
      pass.setPipeline(this.postPipeline);
      pass.setBindGroup(0, this.postBG);
      pass.draw(3);
      drawCalls++;
      pass.end();
    }

    // Save current HDR frame into TAA history buffer
    encoder.copyTextureToTexture(
      { texture: this.sceneLitTex },
      { texture: this.historyTex },
      [this.width, this.height],
    );

    if (useTs && this.queryResolveBuf && this.queryReadBuf) {
      encoder.resolveQuerySet(this.querySet, 0, 2, this.queryResolveBuf, 0);
      encoder.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, 16);
    }

    this.device.queue.submit([encoder.finish()]);

    // Validate submitted frame via WebGPU error scopes; mark active only after error-free submission
    if (hasErrorScopes) {
      Promise.all([this.device.popErrorScope(), this.device.popErrorScope()])
        .then(([valErr, oomErr]: [{ message?: string } | null, { message?: string } | null]) => {
          if (this.disposed) return;
          if (valErr) {
            this.reportRuntimeError(
              `WebGPU Frame-Validierungsfehler: ${valErr.message || 'unbekannt'}`,
            );
          } else if (oomErr) {
            this.reportRuntimeError(
              `WebGPU Out-of-Memory im Frame: ${oomErr.message || 'unbekannt'}`,
            );
          } else if (!this.runtimeErrorLatched) {
            this.hasSubmittedVerifiedFrame = true;
          }
        })
        .catch(() => {
          // Ignore scope rejection after device destroy
        });
    } else if (!this.runtimeErrorLatched) {
      this.hasSubmittedVerifiedFrame = true;
    }

    // Async GPU timestamp readback (non-blocking)
    if (useTs && this.queryReadBuf) {
      this.queryReadPending = true;
      const readBuf = this.queryReadBuf;
      readBuf
        .mapAsync(1) // GPUMapMode.READ
        .then(() => {
          if (!this.disposed) {
            const arr = new BigUint64Array(readBuf.getMappedRange());
            const deltaNs = Number(arr[1] - arr[0]);
            if (deltaNs >= 0 && deltaNs < 5e8) {
              this.lastGpuMs = deltaNs / 1e6;
            }
          }
          readBuf.unmap();
          this.queryReadPending = false;
        })
        .catch(() => {
          this.queryReadPending = false;
        });
    }

    this.frameIndex++;
    const renderCpuMs = performance.now() - tCpu0;

    // Honest VRAM allocation estimate (4x rgba16float + 1x depth32float + 2048^2 shadow + sim textures)
    const pixelBytes = this.width * this.height * (4 * 8 + 4);
    const shadowBytes = SHADOW_MAP_SIZE * SHADOW_MAP_SIZE * 4;
    const simBytes = this.simGridN * this.simGridN * 32;
    const gpuMemoryEstimateKb = Math.round((pixelBytes + shadowBytes + simBytes) / 1024);

    return {
      renderCpuMs,
      renderGpuMs: this.lastGpuMs,
      drawCalls,
      gpuMemoryEstimateKb,
    };
  }

  public getDiagnostics(
    renderCpuMs: number,
    renderGpuMs: number | null,
    frameMs: number,
    fps: number,
    drawCalls: number,
    gpuMemoryEstimateKb: number,
    renderScaleActual: number,
    webgl2Available: boolean,
  ): GpuRuntimeDiagnostics {
    const verified = this.isFrameVerified();
    return {
      activeBackend: 'webgpu',
      webgpuAvailable: true,
      webgl2Available,
      adapterName: this.probe.adapterName,
      adapterVendor: this.probe.adapterVendor,
      adapterArch: this.probe.adapterArch,
      maxTextureDimension2D: this.probe.maxTextureDimension2D,
      maxBufferSizeMb: this.probe.maxBufferSizeMb,
      features: this.probe.features,
      timestampQuerySupported: this.timestampSupported,
      pipelineStatus: verified ? 'ok' : 'fallback',
      fallbackReason: verified ? null : 'Warte auf fehlerfreien WebGPU-Frame…',
      renderWidth: this.width,
      renderHeight: this.height,
      renderScaleActual,
      renderCpuMs,
      renderGpuMs,
      frameMs,
      fps,
      drawCalls,
      gpuMemoryEstimateKb,
    };
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.hasSubmittedVerifiedFrame = false;
    if (this.uncapturedErrorHandler && typeof this.device?.removeEventListener === 'function') {
      this.device.removeEventListener('uncapturederror', this.uncapturedErrorHandler);
      this.uncapturedErrorHandler = null;
    }
    this.uniformBuffer?.destroy();
    this.shadowTex?.destroy();
    this.pbrAlbedoTex?.destroy();
    this.pbrNormalRoughTex?.destroy();
    this.sceneColorTex?.destroy();
    this.sceneNormalTex?.destroy();
    this.sceneDepthTex?.destroy();
    this.sceneLitTex?.destroy();
    this.historyTex?.destroy();
    this.simField0Tex?.destroy();
    this.simField1Tex?.destroy();
    this.terrainVertBuf?.destroy();
    this.waterVertBuf?.destroy();
    this.gridIdxBuf?.destroy();
    this.boxVertBuf?.destroy();
    this.boxIdxBuf?.destroy();
    this.sphereVertBuf?.destroy();
    this.sphereIdxBuf?.destroy();
    this.quadVertBuf?.destroy();
    this.boxInstBuf?.destroy();
    this.sphereInstBuf?.destroy();
    this.billboardInstBuf?.destroy();
    this.querySet?.destroy();
    this.queryResolveBuf?.destroy();
    this.queryReadBuf?.destroy();
    this.device?.destroy();
  }
}
