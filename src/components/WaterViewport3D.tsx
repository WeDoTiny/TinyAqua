import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { ContactShadows, OrbitControls } from '@react-three/drei';
import {
  MAX_PARTICLES,
  VOXEL_COUNT,
  VOXEL_X,
  VOXEL_Y,
  VOXEL_Z,
  WORLD_SIZE,
  WaterEngine,
  isParticleSolver,
} from '../services/waterEngine';
import {
  buildPerimeterSkirtGeometry,
  createMistSpriteTexture,
  createPlaceholderPbrSet,
  createWaterNormalTexture,
  updatePerimeterSkirt,
  upgradePbrSetFromImageUrl,
  type PbrTextureSet,
} from '../services/proceduralTextures';
import { PHOTOREALISTIC_PBR_MAP } from '../services/photorealisticPbrCatalog';
import { getSkyPreset, type SkyPresetId } from '../services/skyAtmosphere';
import {
  computeLorentzLorenzIor,
  computeMolecularDensityState,
} from '../services/molecularDensity';
import type { HandCursorState } from './LocalAiPanel';
import type {
  ProbeData,
  SimulationConfig,
  TelemetrySample,
  ToneMappingMode,
  ToolMode,
} from '../types';

export type CameraPresetId = 'iso' | 'top' | 'side' | 'closeup';

const CAMERA_PRESETS: Record<
  CameraPresetId,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  iso: { pos: [8.8, 7.6, 9.2], target: [0, 0.35, 0] },
  top: { pos: [0.01, 13.8, 0.2], target: [0, 0, 0] },
  side: { pos: [0.1, 3.2, 12.6], target: [0, 0.55, 0] },
  closeup: { pos: [5.4, 3.8, 5.6], target: [0, 0.4, 0] },
};

function detectSoftwareWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return false;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = ext
      ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '')
      : String(gl.getParameter(gl.RENDERER) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(renderer);
  } catch {
    return false;
  }
}

export type AiPhotoTexturePack = {
  terrain: PbrTextureSet | null;
  concrete: PbrTextureSet | null;
  asphalt: PbrTextureSet | null;
};

type WaterSceneProps = {
  renderBeforeCaptureRef?: React.MutableRefObject<(() => void) | null>;
  engineRef: React.MutableRefObject<WaterEngine>;
  config: SimulationConfig;
  isPlaying: boolean;
  stepSignal: number;
  toolMode: ToolMode;
  probePos: { x: number; z: number } | null;
  onProbeSelect: (x: number, z: number) => void;
  onTelemetry: (sample: TelemetrySample, probe: ProbeData | null) => void;
  terrainRaise: boolean;
  obstacleRevision?: number;
  onObstaclesChanged?: () => void;
  onTiltChange?: (tiltX: number, tiltZ: number) => void;
  handCursorRef?: React.MutableRefObject<HandCursorState>;
  aiTextures?: AiPhotoTexturePack;
  cameraPreset?: CameraPresetId;
  cameraPresetNonce?: number;
  skyPreset?: SkyPresetId;
  toneMapping?: ToneMappingMode;
  isSoftwareGl?: boolean;
};

function computeFastNormals(
  n: number,
  twoDx: number,
  posArr: Float32Array,
  normAttr: THREE.BufferAttribute,
): void {
  const nArr = normAttr.array as Float32Array;
  for (let z = 0; z < n; z++) {
    const zU = z > 0 ? z - 1 : 0;
    const zD = z < n - 1 ? z + 1 : n - 1;
    const row = z * n;
    const rowU = zU * n;
    const rowD = zD * n;
    for (let x = 0; x < n; x++) {
      const xL = x > 0 ? x - 1 : 0;
      const xR = x < n - 1 ? x + 1 : n - 1;
      const hL = posArr[(row + xL) * 3 + 1];
      const hR = posArr[(row + xR) * 3 + 1];
      const hU = posArr[(rowU + x) * 3 + 1];
      const hD = posArr[(rowD + x) * 3 + 1];
      const nx = hL - hR;
      const ny = twoDx;
      const nz = hU - hD;
      const invLen = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      const o = (row + x) * 3;
      nArr[o] = nx * invLen;
      nArr[o + 1] = ny * invLen;
      nArr[o + 2] = nz * invLen;
    }
  }
  normAttr.needsUpdate = true;
}

const VEL_FIELD_GRID = 14;
const VEL_FIELD_COUNT = VEL_FIELD_GRID * VEL_FIELD_GRID;

// Cinematic 32-degree golden-daylight sun angle for dramatic wave glints, relief shadows & caustics
const SUN_DIRECTION = new THREE.Vector3(12, 8.2, 9.5).normalize();

const GLSL_NOISE_LIB = /* glsl */ `
  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbm2(vec2 p) {
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    float v = 0.65 * vnoise(p);
    v += 0.35 * vnoise(rot * p * 2.04 + vec2(17.1, 31.7));
    return v;
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 3; i++) {
      v += a * vnoise(p);
      p = rot * p * 2.03 + vec2(17.1, 31.7);
      a *= 0.5;
    }
    return v;
  }

  // Crisp cellular Voronoi ridge network for physically focused underwater solar caustics
  float voronoiCaustic(vec2 p, float t) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float f1 = 8.0;
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec2 g = vec2(float(i), float(j));
        vec2 cell = n + g;
        float h1 = hash21(cell);
        float h2 = hash21(cell + vec2(37.2, 17.7));
        vec2 o = 0.5 + 0.42 * sin(t * 1.15 + 6.2831 * vec2(h1, h2));
        vec2 r = g + o - f;
        float d = dot(r, r);
        f1 = min(f1, d);
      }
    }
    return sqrt(f1);
  }

  uniform vec3 uZenithCol;
  uniform vec3 uMidSkyCol;
  uniform vec3 uHorizonCol;
  uniform vec3 uWarmHazeCol;
  uniform vec3 uSunDiscCol;
  uniform vec3 uCloudShadowCol;
  uniform vec3 uCloudSunlitCol;

  vec3 sampleAtmosphereFast(vec3 dir, vec3 sunDir, float time, bool detailedClouds) {
    vec3 d = normalize(dir);
    float up = clamp(d.y, 0.0, 1.0);
    float horizon = pow(1.0 - up, 3.6);

    vec3 zenithCol = uZenithCol;
    vec3 midSkyCol = uMidSkyCol;
    vec3 horizonCol = uHorizonCol;

    vec3 sky = mix(midSkyCol, zenithCol, pow(up, 0.56));
    sky = mix(sky, horizonCol, horizon);

    // Warm Mie forward-scattering solar aureole & HDR sun disk
    float sunDot = max(dot(d, sunDir), 0.0);
    vec3 warmHaze = uWarmHazeCol;
    vec3 sunCol = uSunDiscCol;
    sky += warmHaze * pow(sunDot, 4.2) * 0.42 * (0.45 + 0.55 * horizon);
    sky += sunCol * pow(sunDot, 72.0) * 1.95;
    sky += sunCol * smoothstep(0.9985, 0.9997, sunDot) * 16.0;

    if (d.y > 0.025) {
      vec2 cloudUv = d.xz / (d.y + 0.22) * 1.1 + vec2(time * 0.010, time * 0.004);
      float c = detailedClouds ? fbm(cloudUv * 1.4) : fbm2(cloudUv * 1.35);
      float cloudMask = smoothstep(0.46, 0.78, c) * smoothstep(0.025, 0.20, d.y);
      vec3 cloudShadow = uCloudShadowCol;
      vec3 cloudSunlit = mix(uCloudSunlitCol, warmHaze, pow(sunDot, 2.2) * 0.45) * 1.28;
      vec3 cloudCol = mix(cloudShadow, cloudSunlit, smoothstep(0.42, 0.76, c) * 0.80 + 0.20 * pow(sunDot, 1.5));
      sky = mix(sky, cloudCol, cloudMask * 0.84);
    } else {
      sky = mix(horizonCol * 0.65, vec3(0.03, 0.05, 0.085), clamp(-d.y * 4.5, 0.0, 1.0));
    }

    return sky;
  }
`;

const SKY_VERTEX_SHADER = /* glsl */ `
  varying vec3 vDir;
  void main() {
    vDir = position;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSunDir;
  varying vec3 vDir;
  ${GLSL_NOISE_LIB}
  void main() {
    vec3 col = sampleAtmosphereFast(vDir, normalize(uSunDir), uTime, true);
    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const FLOOR_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldPos;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const FLOOR_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uSunDir;
  varying vec3 vWorldPos;
  ${GLSL_NOISE_LIB}
  void main() {
    vec2 p = vWorldPos.xz;
    float dist = length(p);
    // Subtle travertine/architectural slate studio floor in linear radiance space
    float g1 = vnoise(p * 0.35);
    float g2 = vnoise(p * 2.2);
    vec3 baseCol = mix(vec3(0.11, 0.145, 0.19), vec3(0.17, 0.205, 0.245), g1 * 0.65 + g2 * 0.35);

    // Subtle architectural tile seams near the flume (fwidth-filtered to eliminate far-field moiré/shimmer)
    vec2 gridUv = p * 0.25;
    vec2 grid = abs(fract(gridUv + 0.5) - 0.5);
    vec2 gridFw = fwidth(gridUv);
    float seamFilter = max(0.018, max(gridFw.x, gridFw.y) * 1.75);
    float seamDistFade = 1.0 - smoothstep(10.0, 26.0, dist);
    float seam = mix(1.0, smoothstep(0.006, seamFilter, min(grid.x, grid.y)), seamDistFade);
    baseCol *= mix(0.86, 1.0, seam);

    // Soft daylight gradient + warm sun reflection
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 H = normalize(L + V);
    float sheen = pow(max(H.y, 0.0), 22.0) * 0.20;
    vec3 col = baseCol * (0.86 + 0.14 * g1) * mix(vec3(0.42, 0.48, 0.62), vec3(1.05, 1.02, 0.98), clamp(uHorizonCol.r * 0.7 + uHorizonCol.b * 0.3, 0.2, 1.0)) + uSunDiscCol * sheen;

    // Seamless radial atmospheric fade into the horizon sky
    vec3 horizonHaze = uHorizonCol * 0.82;
    float fogT = smoothstep(11.0, 46.0, dist);
    col = mix(col, horizonHaze, fogT);

    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const TERRAIN_VERTEX_SHADER = /* glsl */ `
  attribute float aWaterDepth;
  attribute float aSediment;
  attribute float aIce;
  attribute float aWetness;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vWaterDepth;
  varying float vSediment;
  varying float vIce;
  varying float vWetness;

  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vWaterDepth = aWaterDepth;
    vSediment = aSediment;
    vIce = aIce;
    vWetness = aWetness;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSunDir;
  uniform float uWaterIor;
  uniform float uOpticalDensity;
  uniform sampler2D uDetailMap;
  uniform sampler2D uNormalMap;
  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vWaterDepth;
  varying float vSediment;
  varying float vIce;
  varying float vWetness;

  ${GLSL_NOISE_LIB}

  // Crisp dual-octave cellular Voronoi solar caustic network (focused bright filaments + dark troughs)
  float causticPattern(vec2 p, float t) {
    float c1 = voronoiCaustic(p * 1.45 + vec2(t * 0.24, -t * 0.18), t);
    float c2 = voronoiCaustic(p * 2.35 + vec2(-t * 0.20, t * 0.27), t * 1.25 + 2.1);
    float ridge = clamp(c1 * 0.72 + c2 * 0.46, 0.0, 1.0);
    return pow(ridge, 4.2);
  }

  void main() {
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 N0 = normalize(vNormal);

    vec2 uv = vWorldPos.xz;
    // Dual-scale rotated UV albedo breaks tiling while keeping micro normal crisp & fast
    vec2 pbrUvA = uv * 0.36;
    vec2 pbrUvB = mat2(0.8, -0.6, 0.6, 0.8) * uv * 0.14;
    vec3 detailColA = texture2D(uDetailMap, pbrUvA).rgb;
    vec3 detailColB = texture2D(uDetailMap, pbrUvB).rgb;
    vec3 detailNrm = texture2D(uNormalMap, pbrUvA).xyz * 2.0 - 1.0;
    vec3 detailCol = detailColA * 0.68 + detailColB * 0.32;

    // Triplanar side-projected rock strata on steep slopes
    float slope = 1.0 - clamp(N0.y, 0.0, 1.0);
    float triBlend = smoothstep(0.18, 0.48, slope);
    if (triBlend > 0.01) {
      vec2 cliffUv = vec2((vWorldPos.x + vWorldPos.z) * 0.24, vWorldPos.y * 0.55);
      vec3 cliffCol = texture2D(uDetailMap, cliffUv).rgb;
      vec3 cliffNrm = texture2D(uNormalMap, cliffUv).xyz * 2.0 - 1.0;
      detailCol = mix(detailCol, cliffCol * 0.72 + detailColB * 0.28, triBlend);
      detailNrm = normalize(mix(detailNrm, cliffNrm, triBlend));
    }

    float macro = vnoise(uv * 0.48);
    float micro = vnoise(uv * 3.1);
    float grain = detailCol.r;
    float strata = sin(vWorldPos.y * 22.0 + macro * 5.6) * 0.5 + 0.5;

    float elev = vWorldPos.y;
    float rockMask = smoothstep(0.11, 0.36, slope + (macro - 0.5) * 0.16);
    float grassMask = smoothstep(0.28, 0.82, elev) * (1.0 - smoothstep(0.15, 0.33, slope)) * (1.0 - clamp(vWetness, 0.0, 1.0));
    float mossCrevice = smoothstep(0.15, 0.45, vWetness) * (1.0 - smoothstep(0.12, 0.32, vWaterDepth)) * smoothstep(0.42, 0.72, macro);

    // Perturb surface normal with Sobel PBR normal map
    float nrmStrength = mix(0.62, 0.26, grassMask) + rockMask * 0.32;
    vec3 N = normalize(N0 + vec3(detailNrm.x, 0.0, detailNrm.y) * nrmStrength);

    // Linear-space photorealistic riverbed cobbles, stratified granite, natural alpine grass & wet moss
    vec3 photoBed = max(detailCol, vec3(0.002));
    vec3 sandCol = mix(photoBed * vec3(1.12, 1.04, 0.92), vec3(0.16, 0.125, 0.088), macro * 0.22);
    vec3 rockCol = mix(photoBed * vec3(0.92, 0.93, 0.95), vec3(0.13, 0.125, 0.118), strata * 0.25);
    vec3 grassCol = mix(vec3(0.028, 0.075, 0.018), vec3(0.088, 0.145, 0.032), macro * 0.56 + micro * 0.44);
    vec3 mossCol = vec3(0.024, 0.068, 0.016);

    vec3 albedo = mix(sandCol, grassCol * mix(vec3(0.75), vec3(1.25), photoBed), grassMask * 0.84);
    albedo = mix(albedo, rockCol, rockMask);
    albedo = mix(albedo, mossCol, mossCrevice * 0.38);

    // Realistic capillary porous darkening on wet shoreline & submerged riverbed
    float wet = clamp(vWetness + smoothstep(0.0, 0.052, vWaterDepth), 0.0, 1.0);
    albedo *= mix(1.0, 0.52, wet);

    // Multi-Bounce Global Illumination (Linear HDR daylight rig)
    float NoL = max(dot(N, L), 0.0);
    float shadowSide = clamp(0.5 - 0.5 * dot(N, L), 0.0, 1.0);

    vec3 sunLight = vec3(1.0, 0.91, 0.78) * NoL * 2.15;
    float skyVis = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyIrradiance = mix(vec3(0.12, 0.20, 0.32), vec3(0.28, 0.50, 0.84), pow(skyVis, 0.85)) * 0.52;

    float horizFactor = 1.0 - abs(N.y);
    vec3 terrainBounce = vec3(0.26, 0.20, 0.13) * (0.20 + 0.38 * shadowSide) * (0.45 + 0.55 * horizFactor);

    float nearWater = smoothstep(0.55, 0.0, max(0.0, elev - 0.25)) * (1.0 - smoothstep(0.05, 0.25, vWaterDepth));
    vec3 waterRadiosity = vec3(0.03, 0.28, 0.34) * nearWater * (0.35 + 0.65 * horizFactor) * 0.35;

    float cavityAo = clamp(0.46 + 0.26 * macro + 0.28 * grain, 0.34, 1.0);
    float multiBounceAo = mix(cavityAo, sqrt(cavityAo), 0.45);

    vec3 indirectGI = (skyIrradiance + terrainBounce + waterRadiosity) * multiBounceAo;
    vec3 color = albedo * (sunLight * cavityAo + indirectGI);

    // Precompute screen-space derivatives in uniform control flow to avoid 2x2 quad shoreline artifacts
    vec3 dNdxT = dFdx(N);
    vec3 dNdyT = dFdy(N);
    float nVarT = clamp(dot(dNdxT, dNdxT) + dot(dNdyT, dNdyT), 0.0, 0.5);
    vec2 fwBed = fwidth(vWorldPos.xz);

    // Glossy wet-rock Fresnel specular sheen along shoreline & damp stones (with Kaplanyan-Hill specular AA)
    if (wet > 0.05 && vWaterDepth < 0.035) {
      vec3 H = normalize(L + V);
      float wetExp = mix(105.0, 22.0, clamp(nVarT * 2.6, 0.0, 1.0));
      float fres = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 4.2);
      float wetSpec = pow(max(dot(N, H), 0.0), wetExp) * wet * (0.95 / (1.0 + nVarT * 2.2)) * NoL;
      color += vec3(1.0, 0.94, 0.84) * wetSpec + vec3(0.28, 0.52, 0.82) * fres * wet * 0.30;
    }

    // Crisp Voronoi underwater solar caustics with Lorentz-Lorenz IOR dispersion & fwidth anti-aliasing
    if (vWaterDepth > 0.012) {
      float iorRatio = clamp((uWaterIor - 1.0) / 0.333, 0.45, 1.65);
      float caustAa = 1.0 - smoothstep(0.05, 0.24, max(fwBed.x, fwBed.y));
      vec2 caustUv = vWorldPos.xz - (L.xz / max(0.35, L.y)) * vWaterDepth * (0.48 * iorRatio);
      float disp = clamp(vWaterDepth * 0.038 * iorRatio, 0.009, 0.062);
      float cR = causticPattern(caustUv + vec2(disp, -disp * 0.45), uTime);
      float cG = causticPattern(caustUv, uTime);
      float cB = causticPattern(caustUv - vec2(disp, -disp * 0.45), uTime);
      vec3 caustics = vec3(cR * 0.98, cG * 1.04, cB * 1.14) * caustAa;

      float clarity = exp(-vWaterDepth * 0.46 * uOpticalDensity) * clamp(1.0 - vSediment * 9.5, 0.0, 1.0) * clamp(1.0 - vIce * 3.5, 0.0, 1.0);
      float fadeIn = smoothstep(0.012, 0.068, vWaterDepth);
      // Scale caustics by sunlit riverbed albedo so dark crevices stay grounded and sunlit cobbles dance
      color += (albedo * 0.65 + vec3(0.18)) * caustics * vec3(1.0, 0.98, 0.94) * clarity * fadeIn * (0.42 + 0.95 * NoL) * 3.1;
    }

    gl_FragColor = vec4(color, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const WATER_VERTEX_SHADER = /* glsl */ `
  attribute float aDepth;
  attribute float aFoam;
  attribute float aSediment;
  attribute float aIce;
  attribute vec2 aVel;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vDepth;
  varying float vFoam;
  varying float vSediment;
  varying float vIce;
  varying vec2 vVel;

  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPosition.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vDepth = aDepth;
    vFoam = aFoam;
    vSediment = aSediment;
    vIce = aIce;
    vVel = aVel;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const WATER_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uTempC;
  uniform float uWindSpeed;
  uniform float uWaterIor;
  uniform float uWaterF0;
  uniform float uOpticalDensity;
  uniform float uCapillaryAmp;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform sampler2D uWaterNormalMap;
  uniform sampler2D uRefractionMap;
  uniform vec2 uResolution;
  uniform float uHasRefraction;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vDepth;
  varying float vFoam;
  varying float vSediment;
  varying float vIce;
  varying vec2 vVel;

  ${GLSL_NOISE_LIB}

  // Dual-phase velocity-advected capillary normal map + fwidth-filtered gravity-capillary wavelets
  vec3 computeRealWaterNormal(vec3 N, vec3 worldPos, vec2 flowVel, float time, float damp) {
    float windK = 0.65 + clamp(uWindSpeed * 0.11, 0.0, 1.4);
    vec2 p = worldPos.xz;
    vec2 fwXZ = fwidth(p);
    float footprint = max(fwXZ.x, fwXZ.y);
    // Smooth Nyquist footprint attenuation eliminates distant & grazing capillary shimmer
    float fineFilter = 1.0 - smoothstep(0.030, 0.18, footprint);
    float midFilter = 1.0 - smoothstep(0.085, 0.36, footprint);
    vec2 grad = vec2(0.0);

    // 3 coherent physical gravity-capillary wave trains
    float ph1 = dot(p, vec2(2.2, 1.35)) + time * 1.72 * windK;
    grad += vec2(2.2, 1.35) * cos(ph1) * 0.011 * midFilter;

    float ph2 = dot(p, vec2(-1.85, 3.05)) - time * 2.15 * windK;
    grad += vec2(-1.85, 3.05) * cos(ph2) * 0.0085 * midFilter;

    float ph3 = dot(p, vec2(4.9, -3.7)) + time * 2.95 * windK;
    grad += vec2(4.9, -3.7) * cos(ph3) * 0.0040 * fineFilter;

    // Dual-phase Flow Mapping: capillary ripples physically stream along the live velocity vector field
    vec2 clampedFlow = clamp(flowVel, vec2(-2.6), vec2(2.6));
    vec2 advect = clampedFlow * 0.24 + vec2(0.14, 0.08) * windK;
    float cycle = time * 0.34;
    float phase0 = fract(cycle);
    float phase1 = fract(cycle + 0.5);
    float blend = abs(2.0 * phase0 - 1.0);

    vec2 baseUv = p * 0.28;
    vec3 n0 = texture2D(uWaterNormalMap, baseUv - advect * phase0).xyz * 2.0 - 1.0;
    vec3 n1 = texture2D(uWaterNormalMap, baseUv - advect * phase1 + vec2(0.37, 0.61)).xyz * 2.0 - 1.0;
    vec2 flowGradA = mix(n0.xy, n1.xy, blend) * midFilter;

    // High-frequency counter-scrolling wind micro-ripples attenuated cleanly by screen-space footprint
    vec2 uvFine0 = p * 0.62 - advect * (phase0 * 1.35) + vec2(time * 0.032, -time * 0.025);
    vec2 uvFine1 = p * 0.62 - advect * (phase1 * 1.35) + vec2(time * 0.032 + 0.51, -time * 0.025 + 0.29);
    vec3 f0 = texture2D(uWaterNormalMap, uvFine0).xyz * 2.0 - 1.0;
    vec3 f1 = texture2D(uWaterNormalMap, uvFine1).xyz * 2.0 - 1.0;
    vec2 flowGradB = mix(f0.xy, f1.xy, blend) * fineFilter;

    float flowBoost = clamp(length(clampedFlow) * 0.24, 0.0, 0.62);
    vec2 texGrad = (flowGradA * 0.66 + flowGradB * 0.44) * (0.18 + flowBoost * 0.14);

    // Lighter/lower-density water ripples slightly more easily; dense viscous brine tightens capillary slopes
    float densityRippleMod = clamp(1.12 / max(0.75, uCapillaryAmp), 0.72, 1.30);
    float amp = (0.64 + clamp(uWindSpeed * 0.065, 0.0, 0.90) + flowBoost * 0.38) * damp * densityRippleMod;
    return normalize(vec3(
      N.x + (grad.x + texGrad.x) * amp,
      max(0.28, N.y),
      N.z + (grad.y + texGrad.y) * amp
    ));
  }

  void main() {
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    float iceMask = clamp(vIce * 3.8, 0.0, 1.0);
    float speed = length(vVel);

    // Compute all screen-space derivatives BEFORE discard so 2x2 quad neighbors along shorelines never get NaN spikes
    float fwDepth = fwidth(vDepth + vIce);
    vec3 baseN = normalize(vNormal);
    if (!gl_FrontFacing) baseN = -baseN;
    vec3 N = computeRealWaterNormal(baseN, vWorldPos, vVel, uTime, 1.0 - iceMask * 0.88);
    vec3 dNdx = dFdx(N);
    vec3 dNdy = dFdy(N);
    float normalVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.45);

    if (vDepth < 0.005 && vIce < 0.01) discard;

    // 1. Live Lorentz-Lorenz Schlick-Fresnel (F0 scales physically with molecular number density n)
    float NoV = max(dot(N, V), 0.001);
    float NoL = max(dot(N, L), 0.0);
    float ior = mix(uWaterIor, 1.309, iceMask);
    float F0 = mix(uWaterF0, 0.0179, iceMask);
    float fresnel = F0 + (1.0 - F0) * pow(1.0 - NoV, 5.0);

    // 2. True Snell Screen-Space Refraction + Chromatic R/G/B Dispersion driven by live IOR
    vec2 screenUv = gl_FragCoord.xy / max(uResolution, vec2(1.0));
    float edgeDamp = smoothstep(
      0.0,
      0.045,
      min(min(screenUv.x, 1.0 - screenUv.x), min(screenUv.y, 1.0 - screenUv.y))
    );
    vec3 viewN = normalize(mat3(viewMatrix) * N);
    float iorScale = clamp((ior - 1.0) / 0.333, 0.45, 1.65);
    float refrStrength = clamp(vDepth * 0.82, 0.015, 0.72) * 0.062 * iorScale * (1.0 - iceMask * 0.85) * edgeDamp;
    vec2 refrShift = viewN.xy * refrStrength;

    vec3 bgLinear = vec3(0.04, 0.12, 0.16);
    if (uHasRefraction > 0.5) {
      float dispSpan = 0.065 * iorScale;
      vec2 uvR = clamp(screenUv + refrShift * (1.0 - dispSpan), vec2(0.003), vec2(0.997));
      vec2 uvG = clamp(screenUv + refrShift, vec2(0.003), vec2(0.997));
      vec2 uvB = clamp(screenUv + refrShift * (1.0 + dispSpan), vec2(0.003), vec2(0.997));
      bgLinear = vec3(
        texture2D(uRefractionMap, uvR).r,
        texture2D(uRefractionMap, uvG).g,
        texture2D(uRefractionMap, uvB).b
      );
    }

    // 3. Pope & Fry (1997) Physical Beer-Lambert Spectral Transmission scaled by molecular density
    float sinI2 = max(0.0, 1.0 - NoV * NoV);
    float cosT = sqrt(max(0.18, 1.0 - sinI2 / (ior * ior)));
    float opticalPath = (vDepth / max(0.35, cosT)) * clamp(uOpticalDensity, 0.45, 1.85);
    float turbidity = clamp(vSediment * 12.0, 0.0, 0.85);
    vec3 sigmaA = vec3(0.44, 0.088, 0.036) + turbidity * vec3(1.65, 2.05, 2.85);
    vec3 transmittance = exp(-sigmaA * opticalPath * 1.38);

    float skyIrrad = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    // Molecular packing shifts volume scatter from airy pale cyan (low n) to deep emerald-cobalt (dense brine)
    float densityShift = clamp((uOpticalDensity - 0.72) / 0.65, 0.0, 1.0);
    vec3 lightWaterScatter = vec3(0.018, 0.115, 0.148);
    vec3 denseBrineScatter = vec3(0.003, 0.048, 0.082);
    vec3 clearScatter = mix(lightWaterScatter, denseBrineScatter, densityShift) * (0.45 + 0.55 * skyIrrad);
    vec3 siltScatter = vec3(0.16, 0.115, 0.062) * (0.42 + 0.58 * NoL);
    vec3 volumeScatter = mix(clearScatter, siltScatter, turbidity);

    vec3 refractedCol = bgLinear * transmittance + volumeScatter * (vec3(1.0) - transmittance);

    // 4. Physical emerald-aqua Subsurface Scattering (SSS) through thin backlit wave crests
    vec3 H_sss = normalize(L + N * 0.42);
    float sssDot = pow(clamp(dot(V, -H_sss), 0.0, 1.0), 3.6);
    float crestSlope = smoothstep(0.05, 0.32, 1.0 - clamp(baseN.y, 0.0, 1.0));
    float waveThinness = smoothstep(0.03, 0.28, vDepth) * exp(-vDepth * 0.78 * uOpticalDensity) * (0.30 + 0.70 * crestSlope) * (1.0 - turbidity * 0.8);
    vec3 sssCol = vec3(0.022, 0.30, 0.29) * sssDot * waveThinness * 1.45 * (1.0 - iceMask);

    // 5. Mirror-Crisp Atmospheric Sky/Cloud Reflection + Kaplanyan-Hill Specular-AA Dual-Lobe GGX
    vec3 R = reflect(-V, N);
    vec3 envRefl = sampleAtmosphereFast(vec3(R.x, max(R.y, 0.015), R.z), L, uTime, true);

    vec3 H = normalize(L + V);
    float NoH = max(dot(N, H), 0.0);
    // Screen-space normal variance widens GGX roughness cleanly so wave edges & grazing angles never shimmer
    float aaRough2 = normalVar * 0.58;
    float baseR1 = mix(0.018, 0.18, iceMask);
    float r1 = clamp(sqrt(baseR1 * baseR1 + aaRough2), 0.018, 0.52);
    float a1 = r1 * r1 * r1 * r1;
    float d1 = NoH * NoH * (a1 - 1.0) + 1.0;
    float specSharp = clamp((a1 / max(3.14159 * d1 * d1, 0.00012)) * 0.34, 0.0, 11.0);
    // Broad solar horizon shimmer lobe
    float r2 = clamp(sqrt(0.10 * 0.10 + aaRough2 * 0.65), 0.10, 0.58);
    float a2 = r2 * r2 * r2 * r2;
    float d2 = NoH * NoH * (a2 - 1.0) + 1.0;
    float specBroad = clamp((a2 / max(3.14159 * d2 * d2, 0.00012)) * 0.092, 0.0, 2.0);

    float reflWeight = clamp(fresnel * 1.06 + 0.022, 0.03, 0.95);
    vec3 color = mix(refractedCol + sssCol, envRefl, reflWeight);
    color += uSunColor * (specSharp + specBroad) * NoL * (1.0 - turbidity * 0.3);

    // 6. Flow-advected cellular lacy aerated whitewater foam & broken waterfall streaks
    float waveSteepness = 1.0 - clamp(N.y, 0.0, 1.0);
    float breakingCrest = smoothstep(0.18, 0.50, waveSteepness) * smoothstep(0.05, 0.28, vDepth);
    float foamMask = 0.0;
    if ((vFoam > 0.015 || vDepth < 0.085 || breakingCrest > 0.02) && iceMask < 0.95) {
      vec2 foamFlow = clamp(vVel, vec2(-2.4), vec2(2.4)) * 0.18;
      float fCycle = uTime * 0.34;
      float fp0 = fract(fCycle);
      float fp1 = fract(fCycle + 0.5);
      float fb = abs(2.0 * fp0 - 1.0);
      // Flow-aligned anisotropic streak scale breaks up solid white waterfall sheets into frothy ribbons
      vec2 streakUv = vWorldPos.xz * 4.8 + vec2(0.0, vWorldPos.y * 3.4);
      float nMacro = mix(
        fbm2(streakUv - foamFlow * fp0),
        fbm2(streakUv - foamFlow * fp1 + vec2(3.1, 7.4)),
        fb
      );
      float nMicro = vnoise(vWorldPos.xz * 18.0 + vec2(vWorldPos.y * 9.0, 0.0) - foamFlow * 0.9 + vec2(uTime * 0.28, -uTime * 0.24));
      float lacyPattern = pow(smoothstep(0.30, 0.80, nMacro * 0.58 + nMicro * 0.42), 1.35);

      // Subtle delicate shoreline micro-foam (only where water laps at shore/walls)
      float shoreBand = smoothstep(0.068, 0.008, vDepth) * smoothstep(0.06, 0.65, speed + 0.12) * (0.20 + 0.80 * lacyPattern);
      float crestFoam = clamp((vFoam * 0.88 + breakingCrest * 0.58) * (0.24 + 0.95 * lacyPattern), 0.0, 1.0);
      foamMask = clamp(crestFoam + shoreBand * 0.48, 0.0, 1.0) * (1.0 - iceMask);

      vec3 foamLit = vec3(0.93, 0.96, 0.99) * (vec3(0.26, 0.40, 0.58) * 0.66 + vec3(1.0, 0.94, 0.84) * NoL * 1.15);
      color = mix(color, foamLit, foamMask * 0.84);
    }

    // 7. Crystalline glacial ice sheet & boiling steam bubbles
    if (iceMask > 0.01) {
      float iceFacet = fbm2(vWorldPos.xz * 5.2);
      vec3 iceCol = mix(vec3(0.36, 0.60, 0.78), vec3(0.86, 0.94, 0.98), clamp(fresnel + iceFacet * 0.38, 0.0, 1.0));
      color = mix(color, iceCol * (0.55 + 0.65 * NoL), iceMask * 0.88);
    }
    if (uTempC > 92.0) {
      float boil = clamp((uTempC - 92.0) / 18.0, 0.0, 0.48);
      float fizz = vnoise(vWorldPos.xz * 15.0 + vec2(uTime * 7.2, -uTime * 6.1));
      color = mix(color, vec3(0.95, 0.97, 1.0), boil * smoothstep(0.45, 0.85, fizz) * 0.70);
    }

    // Smooth fwidth-aware shoreline contact fade (prevents stair-stepping & Kantenflimmern along shore)
    float shoreFade = smoothstep(0.004, max(0.028, 0.004 + fwDepth * 1.65), vDepth + vIce);
    float alpha = uHasRefraction > 0.5
      ? shoreFade
      : clamp(max(1.0 - exp(-vDepth * 1.8), max(fresnel * 0.94, max(foamMask * 0.96, iceMask * 0.95))), 0.22, 0.99) * shoreFade;

    gl_FragColor = vec4(color, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const WATER_SKIRT_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying vec3 vNormal;

  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const WATER_SKIRT_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSunDir;
  uniform float uWaterF0;
  uniform float uOpticalDensity;
  uniform sampler2D uRefractionMap;
  uniform vec2 uResolution;
  uniform float uHasRefraction;

  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying vec3 vNormal;

  ${GLSL_NOISE_LIB}

  void main() {
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 N = normalize(vNormal);
    vec3 L = normalize(uSunDir);
    float NoV = max(dot(N, V), 0.02);
    float fresnel = uWaterF0 + (1.0 - uWaterF0) * pow(1.0 - NoV, 4.5);

    // Subtle refraction through acrylic cutaway wall into submerged water volume
    vec2 screenUv = gl_FragCoord.xy / max(uResolution, vec2(1.0));
    float ripple = sin(vUv.x * 16.0 + uTime * 2.1) * 0.0028 * smoothstep(0.5, 1.0, vUv.y);
    vec3 bgCol = uHasRefraction > 0.5
      ? texture2D(uRefractionMap, clamp(screenUv + vec2(ripple, ripple * 0.6), vec2(0.004), vec2(0.996))).rgb
      : vec3(0.04, 0.14, 0.22);

    // Depth-dependent vertical Beer-Lambert attenuation scaled by live molecular density
    float depthFrac = clamp(1.0 - vUv.y, 0.0, 1.0);
    vec3 volTrans = exp(-vec3(0.75, 0.22, 0.10) * (0.45 + depthFrac * 1.65) * clamp(uOpticalDensity, 0.45, 1.85));
    vec3 deepTint = mix(vec3(0.015, 0.12, 0.19), vec3(0.005, 0.048, 0.095), depthFrac);
    vec3 col = bgCol * volTrans + deepTint * (vec3(1.0) - volTrans);

    // Gentle sunlit internal water-column rays descending from top surface
    float shaft = pow(0.5 + 0.5 * sin(vUv.x * 11.0 + uTime * 1.15 - depthFrac * 2.2), 3.0);
    col += vec3(0.04, 0.19, 0.24) * shaft * (1.0 - depthFrac) * 0.45;

    // Bright glass-water top capillary meniscus edge
    float meniscus = smoothstep(0.92, 0.996, vUv.y);
    vec3 skyRefl = sampleAtmosphereFast(reflect(-V, N), L, uTime, false);
    col = mix(col, skyRefl, fresnel * 0.40);
    col += vec3(0.62, 0.86, 0.98) * meniscus * 0.92;

    gl_FragColor = vec4(col, uHasRefraction > 0.5 ? 0.95 : 0.68);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function buildGridGeometry(
  n: number,
  mode: 'basic' | 'water' | 'terrain' = 'basic',
): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const count = n * n;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);

  for (let z = 0; z < n; z++) {
    const wz = (z / (n - 1) - 0.5) * WORLD_SIZE;
    for (let x = 0; x < n; x++) {
      const wx = (x / (n - 1) - 0.5) * WORLD_SIZE;
      const i3 = (z * n + x) * 3;
      positions[i3] = wx;
      positions[i3 + 1] = 0;
      positions[i3 + 2] = wz;
      colors[i3] = 0.2;
      colors[i3 + 1] = 0.5;
      colors[i3 + 2] = 0.8;
    }
  }

  const indices: number[] = [];
  for (let z = 0; z < n - 1; z++) {
    for (let x = 0; x < n - 1; x++) {
      const a = z * n + x;
      const b = a + 1;
      const c = a + n;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  if (mode === 'water') {
    geo.setAttribute('aDepth', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aFoam', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aSediment', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aIce', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aVel', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  } else if (mode === 'terrain') {
    geo.setAttribute('aWaterDepth', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aSediment', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aIce', new THREE.BufferAttribute(new Float32Array(count), 1));
    geo.setAttribute('aWetness', new THREE.BufferAttribute(new Float32Array(count), 1));
  }
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function heatColor(tRaw: number, out: [number, number, number]): void {
  const t = Math.max(0, Math.min(1, tRaw));
  if (t < 0.25) {
    const u = t / 0.25;
    out[0] = 0.05;
    out[1] = 0.15 + u * 0.55;
    out[2] = 0.45 + u * 0.5;
  } else if (t < 0.55) {
    const u = (t - 0.25) / 0.3;
    out[0] = 0.05 + u * 0.35;
    out[1] = 0.7 + u * 0.25;
    out[2] = 0.95 - u * 0.65;
  } else if (t < 0.8) {
    const u = (t - 0.55) / 0.25;
    out[0] = 0.4 + u * 0.58;
    out[1] = 0.95 - u * 0.35;
    out[2] = 0.3 - u * 0.25;
  } else {
    const u = (t - 0.8) / 0.2;
    out[0] = 0.98;
    out[1] = 0.6 - u * 0.48;
    out[2] = 0.05 + u * 0.2;
  }
}

function WaterLabScene({
  renderBeforeCaptureRef,
  engineRef,
  config,
  isPlaying,
  stepSignal,
  toolMode,
  probePos,
  onProbeSelect,
  onTelemetry,
  terrainRaise,
  obstacleRevision = 0,
  onObstaclesChanged,
  onTiltChange,
  handCursorRef,
  aiTextures,
  cameraPreset = 'iso',
  cameraPresetNonce = 0,
  skyPreset = 'noon',
  toneMapping = 'agx',
  isSoftwareGl = false,
}: WaterSceneProps) {
  const { gl, scene, camera, invalidate } = useThree();
  const skySpec = useMemo(() => getSkyPreset(skyPreset), [skyPreset]);
  const orbitRef = useRef<any>(null);
  const camTransitionRef = useRef<{
    active: boolean;
    pos: THREE.Vector3;
    target: THREE.Vector3;
  }>({
    active: false,
    pos: new THREE.Vector3(8.8, 7.6, 9.2),
    target: new THREE.Vector3(0, 0.35, 0),
  });

  useEffect(() => {
    if (cameraPresetNonce <= 0) return;
    const spec = CAMERA_PRESETS[cameraPreset] ?? CAMERA_PRESETS.iso;
    if (isSoftwareGl) {
      camera.position.set(spec.pos[0], spec.pos[1], spec.pos[2]);
      const ctrl = orbitRef.current;
      if (ctrl && ctrl.target) {
        ctrl.target.set(spec.target[0], spec.target[1], spec.target[2]);
        ctrl.update();
      } else {
        camera.lookAt(spec.target[0], spec.target[1], spec.target[2]);
      }
      camTransitionRef.current.active = false;
      invalidate();
      return;
    }
    camTransitionRef.current.pos.set(spec.pos[0], spec.pos[1], spec.pos[2]);
    camTransitionRef.current.target.set(
      spec.target[0],
      spec.target[1],
      spec.target[2],
    );
    camTransitionRef.current.active = true;
  }, [camera, cameraPreset, cameraPresetNonce, invalidate, isSoftwareGl]);

  // Software-WebGL demand-loop driver (~6 Hz while playing) so headless/SwiftShader never starves the compositor
  useEffect(() => {
    if (!isSoftwareGl) return;
    invalidate();
    if (!isPlaying) return;
    const id = window.setInterval(() => invalidate(), 160);
    return () => window.clearInterval(id);
  }, [isSoftwareGl, isPlaying, invalidate, stepSignal, obstacleRevision, config]);

  useEffect(() => {
    const dom = gl.domElement;
    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
    };
    dom.addEventListener('webglcontextlost', handleContextLost, false);
    return () => {
      dom.removeEventListener('webglcontextlost', handleContextLost, false);
    };
  }, [gl]);

  const waterMeshRef = useRef<THREE.Mesh>(null);
  const waterSkirtMeshRef = useRef<THREE.Mesh>(null);

  const refractRT = useMemo(() => {
    const supportsHalfFloat =
      gl.capabilities.isWebGL2 &&
      Boolean(gl.extensions.get('EXT_color_buffer_float'));
    return new THREE.WebGLRenderTarget(512, 512, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      type: supportsHalfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType,
      // Keep samples: 0 for HalfFloat HDR RT so WebGL2 never triggers GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE on ANGLE/Metal
      samples: 0,
      depthBuffer: true,
      stencilBuffer: false,
    });
  }, [gl]);

  useEffect(() => {
    return () => {
      refractRT.dispose();
    };
  }, [refractRT]);

  const captureRefractionPassRef = useRef<() => void>(() => {});

  useEffect(() => {
    if (!renderBeforeCaptureRef) return;
    renderBeforeCaptureRef.current = () => {
      captureRefractionPassRef.current();
      gl.render(scene, camera);
    };
    return () => {
      renderBeforeCaptureRef.current = null;
    };
  }, [gl, scene, camera, renderBeforeCaptureRef]);

  const terrainGeo = useMemo(
    () => buildGridGeometry(config.gridSize, 'terrain'),
    [config.gridSize],
  );
  const waterGeo = useMemo(
    () => buildGridGeometry(config.gridSize, 'water'),
    [config.gridSize],
  );
  const gwGeo = useMemo(
    () => buildGridGeometry(config.gridSize, 'basic'),
    [config.gridSize],
  );
  const terrainSkirtGeo = useMemo(
    () => buildPerimeterSkirtGeometry(config.gridSize),
    [config.gridSize],
  );
  const waterSkirtGeo = useMemo(
    () => buildPerimeterSkirtGeometry(config.gridSize),
    [config.gridSize],
  );

  // Instant 16x16 neutral placeholders (< 1ms) upgraded immediately to 512px photorealistic PBR scans
  const concreteTex = useMemo(() => createPlaceholderPbrSet('#8a9299', 0.78, 2), []);
  const asphaltTex = useMemo(() => createPlaceholderPbrSet('#3c4147', 0.82, 3), []);
  const steelTex = useMemo(() => createPlaceholderPbrSet('#6a7684', 0.36, 2), []);
  const woodTex = useMemo(() => createPlaceholderPbrSet('#9e754a', 0.72, 1), []);
  const rockTex = useMemo(() => createPlaceholderPbrSet('#6b665e', 0.84, 3), []);
  const iceTex = useMemo(() => createPlaceholderPbrSet('#b8e2f6', 0.22, 2), []);
  const waterNormalTex = useMemo(() => {
    const tex = createWaterNormalTexture();
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = Math.min(8, gl.capabilities.getMaxAnisotropy());
    tex.needsUpdate = true;
    return tex;
  }, [gl]);
  const mistTex = useMemo(() => createMistSpriteTexture(), []);

  const activeRockTex = aiTextures?.terrain ?? rockTex;
  const activeConcreteTex = aiTextures?.concrete ?? concreteTex;
  const activeAsphaltTex = aiTextures?.asphalt ?? asphaltTex;

  // Sequentially upgrade all 6 PBR texture sets in-place with crisp 512px photorealistic scans
  useEffect(() => {
    let cancelled = false;
    const texSize = 512;
    const tasks: Array<[PbrTextureSet, keyof typeof PHOTOREALISTIC_PBR_MAP]> = [
      [concreteTex, 'concrete'],
      [rockTex, 'rock'],
      [asphaltTex, 'asphalt'],
      [steelTex, 'steel'],
      [woodTex, 'wood'],
      [iceTex, 'ice'],
    ];

    void (async () => {
      for (const [target, key] of tasks) {
        if (cancelled) return;
        const spec = PHOTOREALISTIC_PBR_MAP[key];
        await upgradePbrSetFromImageUrl(target, spec.imageUrl, {
          size: texSize,
          normalStrength: spec.normalStrength,
          minRough: spec.minRough,
          maxRough: spec.maxRough,
          repeat: spec.repeat,
        });
        if (!cancelled) {
          invalidate();
          await new Promise<void>((resolve) => {
            window.requestAnimationFrame(() => window.setTimeout(resolve, 24));
          });
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [concreteTex, rockTex, asphaltTex, steelTex, woodTex, iceTex, invalidate]);

  const sharedAtmoUniforms = useMemo(
    () => ({
      uZenithCol: { value: new THREE.Vector3(...skySpec.zenithRgb) },
      uMidSkyCol: { value: new THREE.Vector3(...skySpec.midSkyRgb) },
      uHorizonCol: { value: new THREE.Vector3(...skySpec.horizonRgb) },
      uWarmHazeCol: { value: new THREE.Vector3(...skySpec.warmHazeRgb) },
      uSunDiscCol: { value: new THREE.Vector3(...skySpec.sunDiscRgb) },
      uCloudShadowCol: { value: new THREE.Vector3(...skySpec.cloudShadowRgb) },
      uCloudSunlitCol: { value: new THREE.Vector3(...skySpec.cloudSunlitRgb) },
    }),
    // Initialized once; mutated reactively in skySpec effect below
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const skyShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: SKY_VERTEX_SHADER,
        fragmentShader: SKY_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uSunDir: { value: SUN_DIRECTION.clone() },
          ...sharedAtmoUniforms,
        },
        side: THREE.BackSide,
        depthWrite: false,
      }),
    [sharedAtmoUniforms],
  );

  const floorShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: FLOOR_VERTEX_SHADER,
        fragmentShader: FLOOR_FRAGMENT_SHADER,
        uniforms: {
          uSunDir: { value: SUN_DIRECTION.clone() },
          ...sharedAtmoUniforms,
        },
      }),
    [sharedAtmoUniforms],
  );

  const terrainShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: TERRAIN_VERTEX_SHADER,
        fragmentShader: TERRAIN_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uSunDir: { value: SUN_DIRECTION.clone() },
          uWaterIor: { value: 1.333 },
          uOpticalDensity: { value: 1.0 },
          uDetailMap: { value: rockTex.map },
          uNormalMap: { value: rockTex.normalMap },
          ...sharedAtmoUniforms,
        },
      }),
    [rockTex, sharedAtmoUniforms],
  );

  useEffect(() => {
    terrainShaderMat.uniforms.uDetailMap.value = activeRockTex.map;
    terrainShaderMat.uniforms.uNormalMap.value = activeRockTex.normalMap;
    terrainShaderMat.needsUpdate = true;
  }, [terrainShaderMat, activeRockTex]);

  const waterShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: WATER_VERTEX_SHADER,
        fragmentShader: WATER_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uTempC: { value: 18 },
          uWindSpeed: { value: 3.5 },
          uWaterIor: { value: 1.333 },
          uWaterF0: { value: 0.02037 },
          uOpticalDensity: { value: 1.0 },
          uCapillaryAmp: { value: 1.0 },
          uSunDir: { value: SUN_DIRECTION.clone() },
          uSunColor: { value: new THREE.Color('#fff2d6') },
          uWaterNormalMap: { value: waterNormalTex },
          uRefractionMap: { value: refractRT.texture },
          uResolution: { value: new THREE.Vector2(1024, 768) },
          uHasRefraction: { value: 0 },
          ...sharedAtmoUniforms,
        },
        transparent: true,
        depthWrite: false,
        side: THREE.FrontSide,
      }),
    [waterNormalTex, refractRT, sharedAtmoUniforms],
  );

  const waterSkirtShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: WATER_SKIRT_VERTEX_SHADER,
        fragmentShader: WATER_SKIRT_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uSunDir: { value: SUN_DIRECTION.clone() },
          uWaterF0: { value: 0.02037 },
          uOpticalDensity: { value: 1.0 },
          uRefractionMap: { value: refractRT.texture },
          uResolution: { value: new THREE.Vector2(1024, 768) },
          uHasRefraction: { value: 0 },
          ...sharedAtmoUniforms,
        },
        transparent: true,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
        side: THREE.FrontSide,
      }),
    [refractRT, sharedAtmoUniforms],
  );

  const visualParticleGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(MAX_PARTICLES * 3), 3),
    );
    g.setAttribute(
      'color',
      new THREE.BufferAttribute(new Float32Array(MAX_PARTICLES * 3), 3),
    );
    return g;
  }, []);

  useEffect(() => {
    return () => {
      terrainGeo.dispose();
      waterGeo.dispose();
      gwGeo.dispose();
      terrainSkirtGeo.dispose();
      waterSkirtGeo.dispose();
    };
  }, [terrainGeo, waterGeo, gwGeo, terrainSkirtGeo, waterSkirtGeo]);

  const tankFrameGeo = useMemo(
    () => new THREE.BoxGeometry(WORLD_SIZE + 0.14, 2.8, WORLD_SIZE + 0.14),
    [],
  );

  useEffect(() => {
    return () => {
      visualParticleGeo.dispose();
      tankFrameGeo.dispose();
      skyShaderMat.dispose();
      floorShaderMat.dispose();
      terrainShaderMat.dispose();
      waterShaderMat.dispose();
      waterSkirtShaderMat.dispose();
      concreteTex.dispose();
      asphaltTex.dispose();
      steelTex.dispose();
      woodTex.dispose();
      rockTex.dispose();
      iceTex.dispose();
      waterNormalTex.dispose();
      mistTex.dispose();
    };
  }, [
    visualParticleGeo,
    tankFrameGeo,
    skyShaderMat,
    floorShaderMat,
    terrainShaderMat,
    waterShaderMat,
    waterSkirtShaderMat,
    concreteTex,
    asphaltTex,
    steelTex,
    woodTex,
    rockTex,
    iceTex,
    waterNormalTex,
    mistTex,
  ]);

  // Sync atmospheric uniforms & rebuild PMREM IBL environment whenever Sky Preset changes
  useEffect(() => {
    sharedAtmoUniforms.uZenithCol.value.set(...skySpec.zenithRgb);
    sharedAtmoUniforms.uMidSkyCol.value.set(...skySpec.midSkyRgb);
    sharedAtmoUniforms.uHorizonCol.value.set(...skySpec.horizonRgb);
    sharedAtmoUniforms.uWarmHazeCol.value.set(...skySpec.warmHazeRgb);
    sharedAtmoUniforms.uSunDiscCol.value.set(...skySpec.sunDiscRgb);
    sharedAtmoUniforms.uCloudShadowCol.value.set(...skySpec.cloudShadowRgb);
    sharedAtmoUniforms.uCloudSunlitCol.value.set(...skySpec.cloudSunlitRgb);

    const [sx, sy, sz] = skySpec.sunDir;
    skyShaderMat.uniforms.uSunDir.value.set(sx, sy, sz);
    floorShaderMat.uniforms.uSunDir.value.set(sx, sy, sz);
    terrainShaderMat.uniforms.uSunDir.value.set(sx, sy, sz);
    waterShaderMat.uniforms.uSunDir.value.set(sx, sy, sz);
    waterSkirtShaderMat.uniforms.uSunDir.value.set(sx, sy, sz);
    waterShaderMat.uniforms.uSunColor.value.setRGB(
      skySpec.waterSunRgb[0],
      skySpec.waterSunRgb[1],
      skySpec.waterSunRgb[2],
    );
    gl.toneMappingExposure = skySpec.exposure;

    if (config.renderMode !== 'pbr') {
      scene.environment = null;
      invalidate();
      return;
    }

    const pmrem = new THREE.PMREMGenerator(gl);
    pmrem.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    const domeGeo = new THREE.SphereGeometry(20, 32, 24);
    const domeMesh = new THREE.Mesh(domeGeo, skyShaderMat);
    envScene.add(domeMesh);

    const bounceGeo = new THREE.PlaneGeometry(36, 36);
    const bounceMat = new THREE.MeshBasicMaterial({ color: skySpec.hemiGroundColor });
    const bounceMesh = new THREE.Mesh(bounceGeo, bounceMat);
    bounceMesh.rotation.x = -Math.PI / 2;
    bounceMesh.position.y = -4;
    envScene.add(bounceMesh);

    const envRT = pmrem.fromScene(envScene, 0.04);
    scene.environment = envRT.texture;
    invalidate();

    return () => {
      if (scene.environment === envRT.texture) {
        scene.environment = null;
      }
      envRT.dispose();
      domeGeo.dispose();
      bounceGeo.dispose();
      bounceMat.dispose();
      pmrem.dispose();
    };
  }, [
    gl,
    scene,
    skySpec,
    sharedAtmoUniforms,
    skyShaderMat,
    floorShaderMat,
    terrainShaderMat,
    waterShaderMat,
    waterSkirtShaderMat,
    config.renderMode,
    invalidate,
  ]);

  // Sync HDR tone mapping operator (AgX vs ACES Filmic) without rebaking PMREM IBL
  useEffect(() => {
    const targetMode =
      toneMapping === 'aces' ? THREE.ACESFilmicToneMapping : THREE.AgXToneMapping;
    if (gl.toneMapping !== targetMode) {
      gl.toneMapping = targetMode;
    }
    skyShaderMat.needsUpdate = true;
    floorShaderMat.needsUpdate = true;
    terrainShaderMat.needsUpdate = true;
    waterShaderMat.needsUpdate = true;
    waterSkirtShaderMat.needsUpdate = true;
    scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.material) return;
      if (Array.isArray(mesh.material)) {
        for (const m of mesh.material) m.needsUpdate = true;
      } else {
        mesh.material.needsUpdate = true;
      }
    });
    invalidate();
  }, [
    gl,
    scene,
    toneMapping,
    skyShaderMat,
    floorShaderMat,
    terrainShaderMat,
    waterShaderMat,
    waterSkirtShaderMat,
    invalidate,
  ]);

  const basinGroupRef = useRef<THREE.Group>(null);
  const handCursorMeshRef = useRef<THREE.Group>(null);
  const fluidInstancedRef = useRef<THREE.InstancedMesh>(null);
  const voxelInstancedRef = useRef<THREE.InstancedMesh>(null);
  const velFieldInstancedRef = useRef<THREE.InstancedMesh>(null);
  const sprayInstancedRef = useRef<THREE.InstancedMesh>(null);
  const bodyRefs = useRef<Array<THREE.Group | null>>([]);
  const bodyWakeRefs = useRef<Array<THREE.Mesh | null>>([]);
  const obstacleMeshRefs = useRef<Array<THREE.Mesh | null>>([]);
  const buoyArrowRefs = useRef<Array<THREE.Mesh | null>>([]);
  const gravArrowRefs = useRef<Array<THREE.Mesh | null>>([]);
  const probeBeaconRef = useRef<THREE.Group>(null);

  // Pre-allocated ballistic 3D breaking-wave spray/mist buffers (zero GC per frame)
  const SPRAY_COUNT = 260;
  const sprayStateRef = useRef({
    pos: new Float32Array(SPRAY_COUNT * 3),
    vel: new Float32Array(SPRAY_COUNT * 3),
    life: new Float32Array(SPRAY_COUNT),
    maxLife: new Float32Array(SPRAY_COUNT),
    scale: new Float32Array(SPRAY_COUNT),
    cursor: 0,
    lastTime: 0,
    rng: 0x51a7c3d1,
  });

  const lastStepSignal = useRef(stepSignal);
  const prevVoxelModeRef = useRef(config.voxelMode);
  const lastTerrainVersionRef = useRef(-1);
  const lastVoxelsVersionRef = useRef(-1);
  const lastObstaclesVersionRef = useRef(engineRef.current.obstaclesVersion);
  const meshDirtyRef = useRef(true);
  const particlesClearedRef = useRef(false);
  const isPointerDown = useRef(false);
  const activeMouseButtonRef = useRef<number | null>(null);
  const tiltDragStartRef = useRef<{ x: number; y: number; tiltX: number; tiltZ: number } | null>(null);
  const fpsAccum = useRef({ frames: 0, dtSum: 0, physSum: 0, lastReport: 0 });
  const tmpColorRef = useRef<[number, number, number]>([0, 0, 0]);
  const dummyObj = useMemo(() => new THREE.Object3D(), []);
  const threeColor = useMemo(() => new THREE.Color(), []);

  useEffect(() => {
    const handleGlobalUp = () => {
      isPointerDown.current = false;
      activeMouseButtonRef.current = null;
      tiltDragStartRef.current = null;
    };
    window.addEventListener('pointerup', handleGlobalUp);
    return () => window.removeEventListener('pointerup', handleGlobalUp);
  }, []);

  useEffect(() => {
    meshDirtyRef.current = true;
    lastTerrainVersionRef.current = -1;
    lastVoxelsVersionRef.current = -1;
  }, [config, probePos, obstacleRevision]);

  const particleMode = isParticleSolver(config.solverMode);

  const syncMeshes = (engine: WaterEngine) => {
    const tmpColor = tmpColorRef.current;
    const n = engine.n;
    const len = n * n;
    const tPos = terrainGeo.attributes.position as THREE.BufferAttribute;
    const tCol = terrainGeo.attributes.color as THREE.BufferAttribute;
    const tWaterDepth = terrainGeo.attributes.aWaterDepth as THREE.BufferAttribute;
    const tSed = terrainGeo.attributes.aSediment as THREE.BufferAttribute;
    const tIce = terrainGeo.attributes.aIce as THREE.BufferAttribute;
    const tWet = terrainGeo.attributes.aWetness as THREE.BufferAttribute;
    const wPos = waterGeo.attributes.position as THREE.BufferAttribute;
    const wCol = waterGeo.attributes.color as THREE.BufferAttribute;
    const wDepth = waterGeo.attributes.aDepth as THREE.BufferAttribute;
    const wFoam = waterGeo.attributes.aFoam as THREE.BufferAttribute;
    const wSed = waterGeo.attributes.aSediment as THREE.BufferAttribute;
    const wIce = waterGeo.attributes.aIce as THREE.BufferAttribute;
    const wVel = waterGeo.attributes.aVel as THREE.BufferAttribute;
    const gwPos = gwGeo.attributes.position as THREE.BufferAttribute;

    if (tPos.count !== len || wPos.count !== len) return;

    const mode = config.renderMode;
    const pbrMode = mode === 'pbr';
    const temp = config.temperatureC;
    const simTime = engine.time;
    const showGw = config.showGroundwater && !config.voxelMode && !particleMode;
    const showContWater = !particleMode && !config.voxelMode;

    const voxelModeChanged = prevVoxelModeRef.current !== config.voxelMode;
    prevVoxelModeRef.current = config.voxelMode;
    const terrainVersionChanged = lastTerrainVersionRef.current !== engine.terrainVersion;
    const terrainChanged =
      terrainVersionChanged ||
      engine.stepCount <= 2 ||
      voxelModeChanged ||
      (config.erosionRate > 0.005 && engine.stepCount % 6 === 0);
    if (terrainChanged) {
      lastTerrainVersionRef.current = engine.terrainVersion;
    }

    const molOptics = computeMolecularDensityState({
      waterDensityKgM3: config.waterDensity,
      temperatureC: temp,
    });
    skyShaderMat.uniforms.uTime.value = simTime;
    terrainShaderMat.uniforms.uTime.value = simTime;
    terrainShaderMat.uniforms.uWaterIor.value = molOptics.refractiveIndexN;
    terrainShaderMat.uniforms.uOpticalDensity.value = molOptics.opticalAbsorptionScale;
    waterShaderMat.uniforms.uTime.value = simTime;
    waterShaderMat.uniforms.uTempC.value = temp;
    waterShaderMat.uniforms.uWindSpeed.value = config.windSpeed;
    waterShaderMat.uniforms.uWaterIor.value = molOptics.refractiveIndexN;
    waterShaderMat.uniforms.uWaterF0.value = molOptics.fresnelF0;
    waterShaderMat.uniforms.uOpticalDensity.value = molOptics.opticalAbsorptionScale;
    waterShaderMat.uniforms.uCapillaryAmp.value = molOptics.capillaryTensionScale;
    waterSkirtShaderMat.uniforms.uTime.value = simTime;
    waterSkirtShaderMat.uniforms.uWaterF0.value = molOptics.fresnelF0;
    waterSkirtShaderMat.uniforms.uOpticalDensity.value = molOptics.opticalAbsorptionScale;

    const terrainArr = engine.terrain;
    const initTerrainArr = engine.initialTerrain;
    const waterArr = engine.water;
    const obsArr = engine.obstacle;
    const obsTopArr = engine.obstacleTop;
    const gwArr = engine.groundwater;
    const sedArr = engine.sediment;
    const iceArr = engine.ice;
    const velXArr = engine.velX;
    const velZArr = engine.velZ;
    const vortArr = engine.vorticity;

    const tPosArr = tPos.array as Float32Array;
    const tColArr = tCol.array as Float32Array;
    const tWdArr = tWaterDepth.array as Float32Array;
    const tSedArr = tSed.array as Float32Array;
    const tIceArr = tIce.array as Float32Array;
    const tWetArr = tWet.array as Float32Array;
    const wPosArr = wPos.array as Float32Array;
    const wColArr = wCol.array as Float32Array;
    const wDepthArr = wDepth.array as Float32Array;
    const wFoamArr = wFoam.array as Float32Array;
    const wSedArr = wSed.array as Float32Array;
    const wIceArr = wIce.array as Float32Array;
    const wVelArr = wVel.array as Float32Array;
    const gwPosArr = gwPos.array as Float32Array;

    for (let i = 0; i < len; i++) {
      const i3 = i * 3;
      const b = terrainArr[i];
      const h = waterArr[i];
      const gw = gwArr[i];
      const sed = sedArr[i];
      const ice = iceArr[i];

      if (terrainChanged) {
        tPosArr[i3 + 1] = b;
      }
      if (showGw) {
        gwPosArr[i3 + 1] = gw > 0.005 ? b - 0.14 + gw * 0.25 : b - 0.32;
      }

      if (pbrMode) {
        tWdArr[i] = particleMode ? 0 : h;
        tSedArr[i] = sed;
        tIceArr[i] = ice;
        tWetArr[i] = h > 0.01 ? 1.0 : Math.min(1.0, gw * 4.5);
      } else if (mode === 'erosion') {
        const dB = b - initTerrainArr[i];
        if (dB < -0.005) {
          const k = Math.min(1, -dB * 5.5);
          tColArr[i3] = 0.25 + k * 0.7;
          tColArr[i3 + 1] = 0.22 - k * 0.1;
          tColArr[i3 + 2] = 0.28 + k * 0.45;
        } else if (dB > 0.005) {
          const k = Math.min(1, dB * 5.5);
          tColArr[i3] = 0.35 + k * 0.62;
          tColArr[i3 + 1] = 0.32 + k * 0.45;
          tColArr[i3 + 2] = 0.2 - k * 0.1;
        } else {
          tColArr[i3] = 0.24;
          tColArr[i3 + 1] = 0.27;
          tColArr[i3 + 2] = 0.31;
        }
      } else {
        const wet = h > 0.02 || gw > 0.05 ? 0.64 : 1.0;
        const elevT = Math.max(0, Math.min(1, (b + 0.2) / 1.5));
        tColArr[i3] = (0.34 + elevT * 0.24) * wet;
        tColArr[i3 + 1] = (0.31 + elevT * 0.21) * wet;
        tColArr[i3 + 2] = (0.26 + elevT * 0.16) * wet;
      }

      if (showContWater) {
        const isObs = obsArr[i] !== 0;
        const effBed = isObs && obsTopArr[i] > b ? obsTopArr[i] : b;
        const isWetCell = h > 0.006 || ice > 0.01;

        let waterY = b - 0.06;
        let tuckedWallDepth = 0;

        if (isWetCell) {
          waterY = effBed + h + ice * 0.25 + (isObs ? 0.036 : 0);
        } else if (isObs) {
          // Dry obstacle vertex: tuck strictly inside the opaque concrete box at the adjacent waterline
          // so calm/sloshing water meets vertical walls cleanly without plunging curtains or pale shore halos.
          const gx = i % n;
          const gz = (i - gx) / n;
          let nbMaxY = -Infinity;
          let nbMaxDepth = 0;
          const tryNb = (nIdx: number) => {
            const nh = waterArr[nIdx];
            const nIce = iceArr[nIdx];
            if (nh > 0.006 || nIce > 0.01) {
              const nb = terrainArr[nIdx];
              const nObs = obsArr[nIdx] !== 0;
              const nEff = nObs && obsTopArr[nIdx] > nb ? obsTopArr[nIdx] : nb;
              const ny = nEff + nh + nIce * 0.25;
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
            // Keep full deep-water opacity right up to dry vertical walls; feather softly if cresting onto top face.
            if (nbMaxY < effBed - 0.04) {
              tuckedWallDepth = nbMaxDepth;
            }
          }
        }
        wPosArr[i3 + 1] = waterY;

        const vx = velXArr[i];
        const vz = velZArr[i];
        const spd = Math.sqrt(vx * vx + vz * vz);
        const vort = Math.abs(vortArr[i]);

        if (pbrMode) {
          const frLocal = spd / Math.sqrt(Math.max(0.05, config.gravity * Math.max(h, 0.01)));
          const jumpFoam = frLocal > 0.92 ? Math.min(0.62, (frLocal - 0.92) * 0.52) : 0;
          const baseFoam = Math.min(1, Math.max(0, vort * 0.42 + spd * 0.09 + jumpFoam - 0.20));
          const overtopBlend = isObs && isWetCell
            ? Math.max(0, Math.min(1, (h - 0.008) / 0.045))
            : 0;
          const foamVal = overtopBlend > 0
            ? Math.min(1, baseFoam + overtopBlend * Math.min(0.68, spd * 0.30 + 0.24))
            : baseFoam;
          // Aerated overtopping sheet increases optical thickness so bright concrete doesn't shimmer through
          wDepthArr[i] = isWetCell
            ? h + overtopBlend * 0.68
            : tuckedWallDepth;
          wFoamArr[i] = foamVal;
          wSedArr[i] = sed;
          wIceArr[i] = ice;
          wVelArr[i * 2] = vx;
          wVelArr[i * 2 + 1] = vz;
        } else if (mode === 'froude') {
          const fr = spd / Math.sqrt(Math.max(0.04, config.gravity * Math.max(h, 0.01)));
          const elevFrac = ((waterY * 4.0) % 1 + 1) % 1;
          const isoBand = elevFrac < 0.07 || elevFrac > 0.93 ? 0.14 : 0;
          if (Math.abs(fr - 1.0) < 0.085) {
            // Razor-sharp glowing critical transition isoline (Fr ≈ 1.0 hydraulic jump)
            wColArr[i3] = 1.0;
            wColArr[i3 + 1] = 0.96;
            wColArr[i3 + 2] = 0.78;
          } else if (fr < 1.0) {
            // Subcritical: Deep Aerospace Cobalt -> Laser Cyan
            const t = Math.min(1, fr);
            wColArr[i3] = Math.min(1, 0.05 + t * 0.10 + isoBand);
            wColArr[i3 + 1] = Math.min(1, 0.14 + t * 0.66 + isoBand);
            wColArr[i3 + 2] = Math.min(1, 0.48 + t * 0.44 + isoBand);
          } else {
            // Supercritical Jet: Telemetry Amber -> Crimson Shock
            const t = Math.min(1, (fr - 1.0) / 1.4);
            wColArr[i3] = Math.min(1, 0.94 + t * 0.06);
            wColArr[i3 + 1] = Math.max(0.14, 0.64 - t * 0.48 + isoBand * 0.5);
            wColArr[i3 + 2] = Math.min(1, 0.10 + t * 0.14 + isoBand * 0.5);
          }
        } else if (mode === 'pressure') {
          const pKpa = (config.waterDensity * config.gravity * h) / 1000;
          heatColor(pKpa / 18, tmpColor);
          const elevFrac = ((waterY * 4.0) % 1 + 1) % 1;
          const iso = elevFrac < 0.06 || elevFrac > 0.94 ? 0.12 : 0;
          wColArr[i3] = Math.min(1, tmpColor[0] + iso);
          wColArr[i3 + 1] = Math.min(1, tmpColor[1] + iso);
          wColArr[i3 + 2] = Math.min(1, tmpColor[2] + iso);
        } else if (mode === 'velocity') {
          heatColor(spd * 0.32 + vort * 0.22, tmpColor);
          wColArr[i3] = tmpColor[0];
          wColArr[i3 + 1] = tmpColor[1];
          wColArr[i3 + 2] = tmpColor[2];
        } else if (mode === 'molecular') {
          // Calibrated H2O Molecular Number Density n(x,z) [H2O/nm³]:
          // Ice Ih (~30.7/nm³ open hexagonal lattice) -> Pale Glacial Cyan with subtle lattice modulation
          // Liquid (~28..43/nm³ + hydrostatic compression & wave crest energy) -> Deep Cobalt -> Laser Cyan -> Emerald-Gold (Brine)
          // Vapor (~0.019/nm³) -> Low-density Warm Amber
          const elevFrac = ((waterY * 4.0) % 1 + 1) % 1;
          const isoBand = elevFrac < 0.055 || elevFrac > 0.945 ? 0.14 : 0;
          if (config.temperatureC >= 99) {
            // Gas / Vapor phase (~0.019 H2O/nm³)
            wColArr[i3] = Math.min(1, 0.95 + isoBand);
            wColArr[i3 + 1] = Math.min(1, 0.56 - Math.min(0.2, spd * 0.05) + isoBand);
            wColArr[i3 + 2] = Math.min(1, 0.24 + isoBand);
          } else if (ice > 0.04 || config.temperatureC <= 0) {
            // Hexagonal Ice Ih (~30.65 H2O/nm³ — 8.3% less dense than 4°C water)
            const hexWave = 0.5 + 0.5 * Math.sin(wPosArr[i3] * 8.0) * Math.cos(wPosArr[i3 + 2] * 8.0);
            wColArr[i3] = Math.min(1, 0.58 + hexWave * 0.22 + isoBand);
            wColArr[i3 + 1] = Math.min(1, 0.84 + hexWave * 0.11 + isoBand);
            wColArr[i3 + 2] = Math.min(1, 0.98);
          } else {
            // Liquid H2O packing: normalized across 850..1260 kg/m³ (28.4..42.1 H2O/nm³) + local hydrostatic depth compression
            const baseNorm = Math.max(0, Math.min(1, (config.waterDensity - 850) / 410));
            const hydroBoost = Math.min(0.32, (h / 1.6) * 0.26 + spd * 0.03);
            const t = Math.max(0, Math.min(1, baseNorm * 0.74 + hydroBoost));
            if (t < 0.5) {
              const u = t * 2;
              wColArr[i3] = Math.min(1, 0.03 + u * 0.04 + isoBand);
              wColArr[i3 + 1] = Math.min(1, 0.14 + u * 0.58 + isoBand);
              wColArr[i3 + 2] = Math.min(1, 0.56 + u * 0.34 + isoBand);
            } else {
              const u = (t - 0.5) * 2;
              wColArr[i3] = Math.min(1, 0.07 + u * 0.85 + isoBand);
              wColArr[i3 + 1] = Math.min(1, 0.72 - u * 0.18 + isoBand);
              wColArr[i3 + 2] = Math.min(1, 0.90 - u * 0.74 + isoBand);
            }
          }
        } else if (mode === 'erosion') {
          const sedK = Math.min(1, sed * 18);
          wColArr[i3] = 0.12 + sedK * 0.78;
          wColArr[i3 + 1] = 0.42 + sedK * 0.18;
          wColArr[i3 + 2] = 0.68 - sedK * 0.48;
        } else if (mode === 'wireframe') {
          wColArr[i3] = 0.15;
          wColArr[i3 + 1] = 0.85;
          wColArr[i3 + 2] = 0.96;
        } else if (mode === 'toon') {
          if (ice > 0.08) {
            wColArr[i3] = 0.82;
            wColArr[i3 + 1] = 0.95;
            wColArr[i3 + 2] = 1.0;
          } else if (vort > 0.75 || h < 0.09) {
            wColArr[i3] = 0.88;
            wColArr[i3 + 1] = 0.97;
            wColArr[i3 + 2] = 1.0;
          } else if (h < 0.55) {
            wColArr[i3] = 0.12;
            wColArr[i3 + 1] = 0.75;
            wColArr[i3 + 2] = 0.88;
          } else {
            wColArr[i3] = 0.04;
            wColArr[i3 + 1] = 0.36;
            wColArr[i3 + 2] = 0.68;
          }
        } else {
          wColArr[i3] = 0.06;
          wColArr[i3 + 1] = 0.46;
          wColArr[i3 + 2] = 0.62;
        }
      }
    }

    // Overfall nappe clearance along exact obstacle box edges:
    // Ensures coarse-grid triangles cascading off actively overtopping walls clear the sharp concrete corners.
    if (showContWater && engine.obstacleBoxes.length > 0) {
      const invWorld = (n - 1) / WORLD_SIZE;
      const halfW = WORLD_SIZE * 0.5;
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
          const wz = (gz / (n - 1) - 0.5) * WORLD_SIZE;
          for (let gx = gx0; gx <= gx1; gx++) {
            const idx = gz * n + gx;
            if (obsArr[idx] !== 0) continue;
            const wx = (gx / (n - 1) - 0.5) * WORLD_SIZE;

            let liftedY = wPosArr[idx * 3 + 1];
            let wasLifted = false;
            for (let dz = -1; dz <= 1; dz++) {
              const nz = gz + dz;
              if (nz < 0 || nz >= n) continue;
              const nWz = (nz / (n - 1) - 0.5) * WORLD_SIZE;
              if (nWz < minZ - 1e-4 || nWz > maxZ + 1e-4) continue;
              for (let dx = -1; dx <= 1; dx++) {
                if (dx === 0 && dz === 0) continue;
                const nx = gx + dx;
                if (nx < 0 || nx >= n) continue;
                const nIdx = nz * n + nx;
                if (obsArr[nIdx] === 0) continue;
                if (waterArr[nIdx] <= 0.006 && iceArr[nIdx] <= 0.01) continue;
                const nWx = (nx / (n - 1) - 0.5) * WORLD_SIZE;
                if (nWx < minX - 1e-4 || nWx > maxX + 1e-4) continue;

                const yIn = wPosArr[nIdx * 3 + 1];
                if (yIn < crestY + 0.02) continue;

                // Exact ray-AABB exit fraction tEdge in (0, 1] along segment (inside -> outside)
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
              wPosArr[idx * 3 + 1] = liftedY;
              if (pbrMode) {
                wDepthArr[idx] = Math.max(wDepthArr[idx], 0.58);
                wFoamArr[idx] = Math.max(wFoamArr[idx], 0.44);
              }
            }
          }
        }
      }
    }

    const twoDx = (2 * WORLD_SIZE) / (n - 1);

    if (pbrMode) {
      tWaterDepth.needsUpdate = true;
      tSed.needsUpdate = true;
      tIce.needsUpdate = true;
      tWet.needsUpdate = true;
    } else {
      tCol.needsUpdate = true;
    }
    if (terrainChanged) {
      tPos.needsUpdate = true;
      computeFastNormals(n, twoDx, tPosArr, terrainGeo.attributes.normal as THREE.BufferAttribute);
      updatePerimeterSkirt(terrainSkirtGeo, n, terrainArr, null, -0.2);
    }
    if (showGw) {
      gwPos.needsUpdate = true;
    }

    if (showContWater) {
      wPos.needsUpdate = true;
      if (pbrMode) {
        wDepth.needsUpdate = true;
        wFoam.needsUpdate = true;
        wSed.needsUpdate = true;
        wIce.needsUpdate = true;
        wVel.needsUpdate = true;
      } else {
        wCol.needsUpdate = true;
      }
      computeFastNormals(n, twoDx, wPosArr, waterGeo.attributes.normal as THREE.BufferAttribute);
      updatePerimeterSkirt(waterSkirtGeo, n, terrainArr, waterArr, -0.2, obsArr, obsTopArr);
    }

    // Sync 3D Velocity Vector Field (Scientific Flow Instrument)
    if (config.showVelocityField && showContWater && velFieldInstancedRef.current) {
      const vInst = velFieldInstancedRef.current;
      let k = 0;
      for (let gz = 0; gz < VEL_FIELD_GRID; gz++) {
        const iz = Math.min(n - 1, Math.round(((gz + 0.5) / VEL_FIELD_GRID) * (n - 1)));
        const wz = (iz / (n - 1) - 0.5) * WORLD_SIZE;
        for (let gx = 0; gx < VEL_FIELD_GRID; gx++) {
          const ix = Math.min(n - 1, Math.round(((gx + 0.5) / VEL_FIELD_GRID) * (n - 1)));
          const wx = (ix / (n - 1) - 0.5) * WORLD_SIZE;
          const idx = iz * n + ix;
          const h = engine.water[idx];
          const vx = engine.velX[idx];
          const vz = engine.velZ[idx];
          const spd = Math.sqrt(vx * vx + vz * vz);

          if (h < 0.03 || spd < 0.06) {
            dummyObj.position.set(0, -100, 0);
            dummyObj.scale.setScalar(0.001);
          } else {
            const surfY = engine.getEffectiveBed(idx) + h + 0.14;
            dummyObj.position.set(wx, surfY, wz);
            const yaw = Math.atan2(vx, vz);
            dummyObj.rotation.set(Math.PI * 0.5, yaw, 0);
            const lenScale = Math.min(1.65, 0.25 + spd * 0.35);
            dummyObj.scale.set(0.06, lenScale * 0.45, 0.06);
            heatColor(Math.min(1, spd / 3.5), tmpColor);
            threeColor.setRGB(tmpColor[0], tmpColor[1], tmpColor[2]);
            vInst.setColorAt(k, threeColor);
          }
          dummyObj.updateMatrix();
          vInst.setMatrixAt(k, dummyObj.matrix);
          k++;
        }
      }
      vInst.instanceMatrix.needsUpdate = true;
      if (vInst.instanceColor) vInst.instanceColor.needsUpdate = true;
    }

    // Sync 3D Particle Fluid Solver InstancedMesh (Direct Float32Array Matrix Writes — Zero TRS overhead)
    if (particleMode && fluidInstancedRef.current) {
      const ps = engine.particleSolver;
      const inst = fluidInstancedRef.current;
      const radiusScale =
        config.particleCount >= 1400 ? 0.145 : config.particleCount >= 900 ? 0.17 : 0.21;
      const matArr = inst.instanceMatrix.array as Float32Array;
      const pos = ps.pos;
      const vel = ps.vel;

      for (let i = 0; i < ps.count; i++) {
        const i3 = i * 3;
        const o = i * 16;
        matArr[o] = radiusScale;
        matArr[o + 1] = 0;
        matArr[o + 2] = 0;
        matArr[o + 3] = 0;
        matArr[o + 4] = 0;
        matArr[o + 5] = radiusScale;
        matArr[o + 6] = 0;
        matArr[o + 7] = 0;
        matArr[o + 8] = 0;
        matArr[o + 9] = 0;
        matArr[o + 10] = radiusScale;
        matArr[o + 11] = 0;
        matArr[o + 12] = pos[i3];
        matArr[o + 13] = pos[i3 + 1];
        matArr[o + 14] = pos[i3 + 2];
        matArr[o + 15] = 1;

        if (mode === 'pressure') {
          heatColor(ps.pressure[i] / 14000, tmpColor);
          threeColor.setRGB(tmpColor[0], tmpColor[1], tmpColor[2]);
        } else if (mode === 'velocity' || mode === 'froude') {
          const vx = vel[i3];
          const vy = vel[i3 + 1];
          const vz = vel[i3 + 2];
          const spd = Math.sqrt(vx * vx + vy * vy + vz * vz);
          if (mode === 'froude') {
            const fr = spd / Math.sqrt(Math.max(0.25, config.gravity * 0.45));
            if (Math.abs(fr - 1.0) < 0.1) threeColor.setRGB(1.0, 0.96, 0.78);
            else if (fr < 1.0) threeColor.setRGB(0.06 + fr * 0.12, 0.2 + fr * 0.62, 0.56 + fr * 0.36);
            else {
              const t = Math.min(1, (fr - 1.0) / 1.4);
              threeColor.setRGB(0.95 + t * 0.05, Math.max(0.15, 0.62 - t * 0.45), 0.12);
            }
          } else {
            heatColor(spd / 4.5, tmpColor);
            threeColor.setRGB(tmpColor[0], tmpColor[1], tmpColor[2]);
          }
        } else if (ps.phaseState[i] === 1) {
          threeColor.setRGB(0.76, 0.93, 1.0); // Ice
        } else if (ps.phaseState[i] === 2) {
          threeColor.setRGB(0.88, 0.92, 0.96); // Steam
        } else if (mode === 'toon') {
          threeColor.setRGB(0.1, 0.72, 0.92);
        } else {
          const vx = vel[i3];
          const vy = vel[i3 + 1];
          const vz = vel[i3 + 2];
          const spd = Math.sqrt(vx * vx + vy * vy + vz * vz);
          const foam = Math.min(0.7, spd * 0.18);
          threeColor.setRGB(
            0.05 + foam * 0.85,
            0.52 + foam * 0.42,
            0.84 + foam * 0.15,
          );
        }
        inst.setColorAt(i, threeColor);
      }
      inst.instanceMatrix.needsUpdate = true;
      if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    }

    // Sync Dynamic Voxel World InstancedMesh (Direct Float32Array Matrix Writes, version-gated)
    if (
      config.voxelMode &&
      voxelInstancedRef.current &&
      lastVoxelsVersionRef.current !== engine.voxelsVersion
    ) {
      lastVoxelsVersionRef.current = engine.voxelsVersion;
      const vInst = voxelInstancedRef.current;
      const cellW = WORLD_SIZE / VOXEL_X;
      const cellH = 2.4 / VOXEL_Y;
      const sx = cellW * 0.94;
      const sy = cellH * 0.94;
      const halfWorld = WORLD_SIZE * 0.5;
      const matArr = vInst.instanceMatrix.array as Float32Array;
      const voxels = engine.voxels;

      for (let vy = 0; vy < VOXEL_Y; vy++) {
        const wy = (vy + 0.5) * cellH;
        const yOff = vy * VOXEL_Z;
        for (let vz = 0; vz < VOXEL_Z; vz++) {
          const wz = (vz + 0.5) * cellW - halfWorld;
          const yzOff = (yOff + vz) * VOXEL_X;
          for (let vx = 0; vx < VOXEL_X; vx++) {
            const idx = yzOff + vx;
            const mat = voxels[idx];
            const o = idx * 16;
            if (mat === 0) {
              matArr[o] = 0;
              matArr[o + 1] = 0;
              matArr[o + 2] = 0;
              matArr[o + 3] = 0;
              matArr[o + 4] = 0;
              matArr[o + 5] = 0;
              matArr[o + 6] = 0;
              matArr[o + 7] = 0;
              matArr[o + 8] = 0;
              matArr[o + 9] = 0;
              matArr[o + 10] = 0;
              matArr[o + 11] = 0;
              matArr[o + 12] = 0;
              matArr[o + 13] = -100;
              matArr[o + 14] = 0;
              matArr[o + 15] = 1;
            } else {
              matArr[o] = sx;
              matArr[o + 1] = 0;
              matArr[o + 2] = 0;
              matArr[o + 3] = 0;
              matArr[o + 4] = 0;
              matArr[o + 5] = sy;
              matArr[o + 6] = 0;
              matArr[o + 7] = 0;
              matArr[o + 8] = 0;
              matArr[o + 9] = 0;
              matArr[o + 10] = sx;
              matArr[o + 11] = 0;
              matArr[o + 12] = (vx + 0.5) * cellW - halfWorld;
              matArr[o + 13] = wy;
              matArr[o + 14] = wz;
              matArr[o + 15] = 1;

              if (mat === 1) threeColor.setRGB(0.32, 0.36, 0.42); // Rock/Dam
              else if (mat === 2) threeColor.setRGB(0.46, 0.39, 0.30); // Dry Soil
              else if (mat === 3) threeColor.setRGB(0.26, 0.25, 0.24); // Saturated Soil
              else if (mat === 5) threeColor.setRGB(0.78, 0.94, 1.0); // Ice
              else threeColor.setRGB(0.08, 0.58, 0.82); // Water
              vInst.setColorAt(idx, threeColor);
            }
          }
        }
      }
      vInst.instanceMatrix.needsUpdate = true;
      if (vInst.instanceColor) vInst.instanceColor.needsUpdate = true;
    }

    // Sync Floating Bodies & Dynamic Speed-Reactive Wake Rings
    if (config.buoyancyEnabled) {
      for (let i = 0; i < engine.bodies.length; i++) {
        const b = engine.bodies[i];
        const grp = bodyRefs.current[i];
        if (grp) {
          grp.position.set(b.x, b.y, b.z);
          grp.rotation.set(b.rotX, 0, b.rotZ);
        }
        const wake = bodyWakeRefs.current[i];
        if (wake) {
          const bSpeed = Math.hypot(b.vx, b.vz);
          const pulse = 1 + 0.14 * Math.sin(engine.time * 4.5 + i * 1.7);
          const wakeScale = (0.9 + Math.min(0.85, bSpeed * 0.42)) * pulse;
          wake.scale.set(wakeScale, wakeScale, 1);
          const wMat = wake.material as THREE.MeshBasicMaterial;
          wMat.opacity = b.buoyancyForceN > 1 ? Math.min(0.36, 0.09 + bSpeed * 0.22) : 0;
        }
        const bArrow = buoyArrowRefs.current[i];
        if (bArrow) {
          const s = Math.max(0.05, Math.min(1.6, b.buoyancyForceN / 2200));
          bArrow.scale.set(1, s, 1);
          bArrow.position.y = b.size * 0.5 + s * 0.45;
        }
        const gArrow = gravArrowRefs.current[i];
        if (gArrow) {
          const s = Math.max(0.05, Math.min(1.6, b.gravityForceN / 2200));
          gArrow.scale.set(1, s, 1);
          gArrow.position.y = -(b.size * 0.5 + s * 0.45);
        }
      }
    }

    // Update 3D Ballistic Breaking-Wave Spray & Gischt InstancedMesh (zero allocations)
    const sprayMesh = sprayInstancedRef.current;
    if (sprayMesh) {
      const sp = sprayStateRef.current;
      const dtRaw = engine.time - sp.lastTime;
      const dtSpray = dtRaw > 0 && dtRaw < 0.15 ? dtRaw : 0.016;
      sp.lastTime = engine.time;
      const nextRand = () => {
        let x = sp.rng;
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        sp.rng = x >>> 0;
        return (sp.rng & 0xffff) / 65535;
      };

      const enableSpray = !particleMode && config.temperatureC > 0 && config.temperatureC < 96;
      const grav = Math.max(1.5, config.gravity);
      const windRad = (config.windAngle * Math.PI) / 180;
      const windAx = Math.cos(windRad) * config.windSpeed * 0.18;
      const windAz = Math.sin(windRad) * config.windSpeed * 0.18;

      if (enableSpray) {
        const stride = Math.max(2, Math.floor(n / 18));
        const halfW = WORLD_SIZE * 0.5;
        const cellW = WORLD_SIZE / (n - 1);
        let spawnedThisStep = 0;
        const maxSpawn = 16;

        for (let gz = 1; gz < n - 1 && spawnedThisStep < maxSpawn; gz += stride) {
          const row = gz * n;
          for (let gx = 1; gx < n - 1 && spawnedThisStep < maxSpawn; gx += stride) {
            const idx = row + gx;
            const d = engine.water[idx];
            if (d < 0.035) continue;
            const vx = engine.velX[idx];
            const vz = engine.velZ[idx];
            const spd = Math.hypot(vx, vz);
            const c = Math.sqrt(Math.max(0.05, grav * d));
            const fr = spd / c;
            const eta = engine.terrain[idx] + d;
            const slope =
              Math.abs(eta - (engine.terrain[idx - 1] + engine.water[idx - 1])) +
              Math.abs(eta - (engine.terrain[idx - n] + engine.water[idx - n]));

            if ((fr > 0.85 && spd > 1.05) || slope > 0.34) {
              const slot = sp.cursor;
              sp.cursor = (sp.cursor + 1) % SPRAY_COUNT;
              const o3 = slot * 3;
              sp.pos[o3] = gx * cellW - halfW + (nextRand() - 0.5) * cellW;
              sp.pos[o3 + 1] = eta + 0.04 + nextRand() * 0.1;
              sp.pos[o3 + 2] = gz * cellW - halfW + (nextRand() - 0.5) * cellW;
              sp.vel[o3] = vx * 0.65 + (nextRand() - 0.5) * 1.1;
              sp.vel[o3 + 1] = 1.05 + Math.min(2.6, spd * 0.45 + slope * 1.4) + nextRand() * 0.9;
              sp.vel[o3 + 2] = vz * 0.65 + (nextRand() - 0.5) * 1.1;
              const ml = 0.38 + nextRand() * 0.52;
              sp.life[slot] = ml;
              sp.maxLife[slot] = ml;
              sp.scale[slot] = 0.55 + nextRand() * 0.95;
              spawnedThisStep++;
            }
          }
        }
      }

      const matArr = sprayMesh.instanceMatrix.array as Float32Array;
      for (let i = 0; i < SPRAY_COUNT; i++) {
        const o16 = i * 16;
        if (!enableSpray || sp.life[i] <= 0) {
          matArr[o16] = 0;
          matArr[o16 + 5] = 0;
          matArr[o16 + 10] = 0;
          matArr[o16 + 12] = 0;
          matArr[o16 + 13] = -80;
          matArr[o16 + 14] = 0;
          matArr[o16 + 15] = 1;
          continue;
        }
        sp.life[i] -= dtSpray;
        const o3 = i * 3;
        sp.vel[o3] = sp.vel[o3] * 0.97 + windAx * dtSpray;
        sp.vel[o3 + 1] -= grav * 0.55 * dtSpray;
        sp.vel[o3 + 2] = sp.vel[o3 + 2] * 0.97 + windAz * dtSpray;
        sp.pos[o3] += sp.vel[o3] * dtSpray;
        sp.pos[o3 + 1] += sp.vel[o3 + 1] * dtSpray;
        sp.pos[o3 + 2] += sp.vel[o3 + 2] * dtSpray;

        if (sp.pos[o3 + 1] < 0.02 || Math.abs(sp.pos[o3]) > WORLD_SIZE * 0.52 || Math.abs(sp.pos[o3 + 2]) > WORLD_SIZE * 0.52) {
          sp.life[i] = 0;
        }
        const lifeT = Math.max(0, sp.life[i] / Math.max(0.05, sp.maxLife[i]));
        const s = sp.scale[i] * Math.sin(lifeT * Math.PI);
        const vyStretch = 1 + Math.min(1.4, Math.abs(sp.vel[o3 + 1]) * 0.25);

        matArr[o16] = s;
        matArr[o16 + 1] = 0;
        matArr[o16 + 2] = 0;
        matArr[o16 + 3] = 0;
        matArr[o16 + 4] = 0;
        matArr[o16 + 5] = s * vyStretch;
        matArr[o16 + 6] = 0;
        matArr[o16 + 7] = 0;
        matArr[o16 + 8] = 0;
        matArr[o16 + 9] = 0;
        matArr[o16 + 10] = s;
        matArr[o16 + 11] = 0;
        matArr[o16 + 12] = sp.pos[o3];
        matArr[o16 + 13] = sp.pos[o3 + 1];
        matArr[o16 + 14] = sp.pos[o3 + 2];
        matArr[o16 + 15] = 1;
      }
      sprayMesh.instanceMatrix.needsUpdate = true;
    }

    // Sync Visual Auxiliary Particles (always show rising steam when >= 86°C)
    const showAuxParticles = !particleMode && (config.showParticles || config.temperatureC >= 86);
    if (showAuxParticles || !particlesClearedRef.current) {
      const pPosAttr = visualParticleGeo.attributes.position as THREE.BufferAttribute;
      const pColAttr = visualParticleGeo.attributes.color as THREE.BufferAttribute;
      const pPosArr = pPosAttr.array as Float32Array;
      const pColArr = pColAttr.array as Float32Array;
      for (let i = 0; i < MAX_PARTICLES; i++) {
        const i3 = i * 3;
        if (!showAuxParticles || engine.pLife[i] <= 0) {
          pPosArr[i3] = 0;
          pPosArr[i3 + 1] = -50;
          pPosArr[i3 + 2] = 0;
          continue;
        }
        pPosArr[i3] = engine.pPos[i3];
        pPosArr[i3 + 1] = engine.pPos[i3 + 1];
        pPosArr[i3 + 2] = engine.pPos[i3 + 2];
        const kind = engine.pKind[i];
        if (kind === 0) {
          pColArr[i3] = 0.9;
          pColArr[i3 + 1] = 0.97;
          pColArr[i3 + 2] = 1.0;
        } else if (kind === 1) {
          pColArr[i3] = 0.85;
          pColArr[i3 + 1] = 0.62;
          pColArr[i3 + 2] = 0.28;
        } else {
          pColArr[i3] = 0.92;
          pColArr[i3 + 1] = 0.95;
          pColArr[i3 + 2] = 0.99;
        }
      }
      pPosAttr.needsUpdate = true;
      pColAttr.needsUpdate = true;
      particlesClearedRef.current = !showAuxParticles;
    }

    if (probeBeaconRef.current && probePos) {
      const p = engine.sampleProbe(probePos.x, probePos.z, config);
      probeBeaconRef.current.position.set(
        probePos.x,
        p.surfaceElevation + 0.05,
        probePos.z,
      );
    }

    if (basinGroupRef.current) {
      basinGroupRef.current.rotation.z = -engine.tiltX * 0.72;
      basinGroupRef.current.rotation.x = engine.tiltZ * 0.72;
    }

    // Live hydraulic stress & pre-breach fracture glow on dams/obstacles
    if (!config.voxelMode && engine.obstacleBoxes.length > 0) {
      for (let i = 0; i < engine.obstacleBoxes.length; i++) {
        const mesh = obstacleMeshRefs.current[i];
        if (!mesh) continue;
        const box = engine.obstacleBoxes[i];
        const mat = mesh.material as THREE.MeshStandardMaterial | undefined;
        if (!mat || !mat.emissive) continue;
        const maxHp = Math.max(1, box.maxHp ?? 100);
        const hp = box.hp ?? maxHp;
        const damage = Math.max(0, Math.min(1, 1 - hp / maxHp));
        const stress = Math.max(0, Math.min(1, (box.stress ?? 0) / 0.85));
        const strain = Math.max(damage, stress * 0.78);
        if (strain > 0.06) {
          const pulse = 0.72 + 0.28 * Math.sin(engine.time * (5 + strain * 10) + i);
          mat.emissive.setRGB(
            0.95 * strain,
            0.34 * strain * (1 - damage * 0.75),
            0.06 * strain,
          );
          mat.emissiveIntensity = strain * 1.15 * pulse;
        } else {
          mat.emissive.setRGB(0, 0, 0);
          mat.emissiveIntensity = 0;
        }
      }
    }

    if (handCursorMeshRef.current && handCursorRef) {
      const hc = handCursorRef.current;
      handCursorMeshRef.current.visible = hc.active;
      if (hc.active) {
        const idx = engine.worldToIndex(hc.x, hc.z);
        const surfY = engine.getEffectiveBed(idx) + engine.water[idx] + 0.25;
        handCursorMeshRef.current.position.set(hc.x, surfY, hc.z);
      }
    }
  };

  const lastSyncedStepRef = useRef(-1);
  const lastSyncedTerrainRef = useRef(-1);
  const lastSyncedVoxelsRef = useRef(-1);

  useFrame((_state, delta) => {
    const dt = Math.min(delta, 0.05);
    const trans = camTransitionRef.current;
    if (trans.active) {
      const lambda = isSoftwareGl ? 18 : 7.5;
      camera.position.x = THREE.MathUtils.damp(camera.position.x, trans.pos.x, lambda, dt);
      camera.position.y = THREE.MathUtils.damp(camera.position.y, trans.pos.y, lambda, dt);
      camera.position.z = THREE.MathUtils.damp(camera.position.z, trans.pos.z, lambda, dt);
      const ctrl = orbitRef.current;
      if (ctrl && ctrl.target) {
        ctrl.target.x = THREE.MathUtils.damp(ctrl.target.x, trans.target.x, lambda, dt);
        ctrl.target.y = THREE.MathUtils.damp(ctrl.target.y, trans.target.y, lambda, dt);
        ctrl.target.z = THREE.MathUtils.damp(ctrl.target.z, trans.target.z, lambda, dt);
        ctrl.update();
      } else {
        camera.lookAt(trans.target);
      }
      if (camera.position.distanceToSquared(trans.pos) < 0.0025) {
        camera.position.copy(trans.pos);
        if (ctrl && ctrl.target) {
          ctrl.target.copy(trans.target);
          ctrl.update();
        }
        trans.active = false;
      }
    }

    const engine = engineRef.current;
    const needsSync =
      meshDirtyRef.current ||
      engine.stepCount !== lastSyncedStepRef.current ||
      engine.terrainVersion !== lastSyncedTerrainRef.current ||
      engine.voxelsVersion !== lastSyncedVoxelsRef.current;

    if (needsSync) {
      lastSyncedStepRef.current = engine.stepCount;
      lastSyncedTerrainRef.current = engine.terrainVersion;
      lastSyncedVoxelsRef.current = engine.voxelsVersion;
      syncMeshes(engine);
      meshDirtyRef.current = false;
    }

    // Real-time screen-space refraction pass (renders opaque underwater world before water surface)
    const captureRefractionPass = () => {
      if (config.renderMode !== 'pbr' || particleMode || config.voxelMode) return;
      const wMesh = waterMeshRef.current;
      const sMesh = waterSkirtMeshRef.current;
      const domW = gl.domElement.width;
      const domH = gl.domElement.height;
      if (domW < 8 || domH < 8) return;

      const rtScale = isSoftwareGl ? 0.68 : 1.0;
      const rtW = Math.max(128, Math.floor(domW * rtScale));
      const rtH = Math.max(128, Math.floor(domH * rtScale));
      if (refractRT.width !== rtW || refractRT.height !== rtH) {
        refractRT.setSize(rtW, rtH);
      }

      waterShaderMat.uniforms.uResolution.value.set(domW, domH);
      waterSkirtShaderMat.uniforms.uResolution.value.set(domW, domH);

      const prevWaterVis = wMesh ? wMesh.visible : false;
      const prevSkirtVis = sMesh ? sMesh.visible : false;
      if (wMesh) wMesh.visible = false;
      if (sMesh) sMesh.visible = false;

      const prevRT = gl.getRenderTarget();
      gl.setRenderTarget(refractRT);
      gl.clear();
      gl.render(scene, camera);
      gl.setRenderTarget(prevRT);

      if (wMesh) wMesh.visible = prevWaterVis;
      if (sMesh) sMesh.visible = prevSkirtVis;

      waterShaderMat.uniforms.uHasRefraction.value = 1;
      waterSkirtShaderMat.uniforms.uHasRefraction.value = 1;
    };

    captureRefractionPassRef.current = captureRefractionPass;
    captureRefractionPass();
  });

  const handleInteraction = (e: ThreeEvent<PointerEvent>, buttonOverride?: number) => {
    if (toolMode === 'orbit' || toolMode === 'tilt') return;
    const btn = buttonOverride ?? activeMouseButtonRef.current ?? e.button;
    // Maus 3 (middle mouse button) always belongs to OrbitControls camera
    if (btn === 1) return;
    e.stopPropagation();
    const { x, z } = e.point;
    const engine = engineRef.current;

    if (toolMode === 'water') {
      const delta = btn === 2 ? -0.32 : 0.28;
      engine.modifyWaterBrush(x, z, delta, 1.15, config.solverMode, config);
      meshDirtyRef.current = true;
    } else if (toolMode === 'destroy') {
      const breached = engine.breachObstacleAt(x, z, 1.25);
      engine.applyImpulse(x, z, 0.9, 1.1, config.solverMode);
      if (breached) onObstaclesChanged?.();
      meshDirtyRef.current = true;
    } else if (toolMode === 'impulse') {
      engine.applyImpulse(x, z, 0.8, 0.95, config.solverMode);
      meshDirtyRef.current = true;
    } else if (toolMode === 'terrain') {
      const raise = btn === 2 ? false : terrainRaise;
      engine.sculptTerrain(x, z, raise ? 0.16 : -0.16, 1.0);
      meshDirtyRef.current = true;
    } else if (toolMode === 'voxel') {
      const place = btn === 2 ? false : terrainRaise;
      engine.editVoxelColumn(x, z, place);
      meshDirtyRef.current = true;
    } else if (toolMode === 'probe') {
      onProbeSelect(x, z);
      meshDirtyRef.current = true;
    }
  };

  const handleMeshPointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (e.button === 1 || toolMode === 'orbit') return;
    isPointerDown.current = true;
    activeMouseButtonRef.current = e.button;
    if (toolMode === 'tilt') {
      e.stopPropagation();
      if (e.button === 2) {
        engineRef.current.setTilt(0, 0);
        onTiltChange?.(0, 0);
        meshDirtyRef.current = true;
        return;
      }
      tiltDragStartRef.current = {
        x: e.clientX,
        y: e.clientY,
        tiltX: engineRef.current.tiltX,
        tiltZ: engineRef.current.tiltZ,
      };
      return;
    }
    handleInteraction(e, e.button);
  };

  const handleMeshPointerUp = () => {
    isPointerDown.current = false;
    activeMouseButtonRef.current = null;
    tiltDragStartRef.current = null;
  };

  const handleMeshPointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (!isPointerDown.current || toolMode === 'orbit') return;
    if ((e.buttons & 4) !== 0) return;
    if (toolMode === 'tilt' && tiltDragStartRef.current) {
      e.stopPropagation();
      const dx = (e.clientX - tiltDragStartRef.current.x) * 0.0024;
      const dy = (e.clientY - tiltDragStartRef.current.y) * 0.0024;
      const nextX = Math.max(-0.32, Math.min(0.32, tiltDragStartRef.current.tiltX + dx));
      const nextZ = Math.max(-0.32, Math.min(0.32, tiltDragStartRef.current.tiltZ + dy));
      engineRef.current.setTilt(nextX, nextZ);
      onTiltChange?.(nextX, nextZ);
      meshDirtyRef.current = true;
      return;
    }
    const btn =
      (e.buttons & 2) !== 0
        ? 2
        : (e.buttons & 1) !== 0
          ? 0
          : activeMouseButtonRef.current;
    if (btn === null || btn === 1) return;
    handleInteraction(e, btn);
  };

  const isWireframe = config.renderMode === 'wireframe';
  const isPbr = config.renderMode === 'pbr';

  return (
    <>
      <color attach="background" args={[isPbr ? skySpec.backgroundHex : '#060b14']} />
      <fog
        attach="fog"
        args={[isPbr ? skySpec.fogHex : '#060b14', isPbr ? 22 : 18, isPbr ? 66 : 36]}
      />

      {/* Photorealistic Atmospheric Sky Dome (Rayleigh + Mie + Drifting Clouds) */}
      {isPbr && (
        <mesh material={skyShaderMat} scale={[62, 62, 62]}>
          <sphereGeometry args={[1, 32, 24]} />
        </mesh>
      )}

      {/* Dynamic Time-of-Day Daylight / Sunset / Night Lighting Rig */}
      <ambientLight
        intensity={isPbr ? skySpec.ambientIntensity : 0.5}
        color={isPbr ? skySpec.ambientColor : '#cbd5e1'}
      />
      <hemisphereLight
        args={[
          isPbr ? skySpec.hemiSkyColor : '#7dd3fc',
          isPbr ? skySpec.hemiGroundColor : '#1e293b',
          isPbr ? skySpec.hemiIntensity : 0.65,
        ]}
      />
      <directionalLight
        position={[skySpec.sunLightPos[0], skySpec.sunLightPos[1], skySpec.sunLightPos[2]]}
        intensity={isPbr ? skySpec.sunIntensity : 1.65}
        color={isPbr ? skySpec.sunColor : '#f8fafc'}
        castShadow={isPbr && !isSoftwareGl}
        shadow-mapSize-width={512}
        shadow-mapSize-height={512}
        shadow-camera-near={1}
        shadow-camera-far={34}
        shadow-camera-left={-9}
        shadow-camera-right={9}
        shadow-camera-top={9}
        shadow-camera-bottom={-9}
        shadow-bias={-0.0006}
      />
      <pointLight
        position={[-7, 6, -6]}
        intensity={isPbr ? skySpec.rimLightIntensity : 0.9}
        color={isPbr ? skySpec.rimLightColor : '#38bdf8'}
      />

      {/* Tilting Basin Group: Visual tilt matches physical lateral gravity */}
      <group ref={basinGroupRef}>
      {/* Tank Containment Frame & Optical Acrylic Lab Walls */}
      <group position={[0, 1.1, 0]}>
        <lineSegments>
          <edgesGeometry args={[tankFrameGeo]} />
          <lineBasicMaterial
            color={isPbr ? '#e0f2fe' : '#38bdf8'}
            transparent
            opacity={isPbr ? 0.35 : 0.45}
          />
        </lineSegments>
        <mesh renderOrder={1}>
          <boxGeometry args={[WORLD_SIZE + 0.10, 2.78, WORLD_SIZE + 0.10]} />
          <meshStandardMaterial
            color="#e0f2fe"
            transparent
            opacity={isPbr ? 0.06 : 0.04}
            roughness={0.08}
            metalness={0.12}
            depthWrite={false}
            side={THREE.BackSide}
          />
        </mesh>
      </group>

      {/* Architectural Dark Brushed-Titanium Cutaway Plinth */}
      <mesh position={[0, -0.35, 0]} receiveShadow>
        <boxGeometry args={[WORLD_SIZE + 0.16, 0.44, WORLD_SIZE + 0.16]} />
        <meshStandardMaterial
          color={isPbr ? '#9aa8b8' : '#0f172a'}
          map={isPbr ? steelTex.map : undefined}
          normalMap={isPbr ? steelTex.normalMap : undefined}
          normalScale={[0.6, 0.6]}
          roughnessMap={isPbr ? steelTex.roughnessMap : undefined}
          roughness={isPbr ? 0.92 : 0.42}
          metalness={isPbr ? 0.72 : 0.58}
        />
      </mesh>

      {/* Photorealistic Infinity Architectural Horizon Floor & Baked Contact Shadows (PBR) */}
      {isPbr && (
        <>
          <mesh
            rotation={[-Math.PI / 2, 0, 0]}
            position={[0, -0.58, 0]}
            material={floorShaderMat}
          >
            <planeGeometry args={[120, 120]} />
          </mesh>
          {!isSoftwareGl && (
            <ContactShadows
              position={[0, -0.57, 0]}
              opacity={0.52}
              scale={22}
              blur={2.1}
              far={4}
              frames={1}
              resolution={256}
              color="#0a121e"
            />
          )}
        </>
      )}

      {/* Dynamic Terrain: Photorealistic Multi-Biome & Chromatic Caustics Shader in PBR */}
      <mesh
        geometry={terrainGeo}
        material={isPbr ? terrainShaderMat : undefined}
        visible={!config.voxelMode}
        receiveShadow
        onPointerDown={handleMeshPointerDown}
        onPointerUp={handleMeshPointerUp}
        onPointerMove={handleMeshPointerMove}
      >
        {!isPbr && (
          <meshStandardMaterial
            vertexColors
            roughness={0.86}
            metalness={0.05}
            wireframe={isWireframe}
          />
        )}
      </mesh>

      {/* Solid Geological Cross-Section Skirt along 4 Tank Sides */}
      {!config.voxelMode && !isWireframe && (
        <mesh geometry={terrainSkirtGeo} receiveShadow>
          <meshStandardMaterial
            color={isPbr ? '#e5dfd6' : '#1e293b'}
            map={isPbr ? activeRockTex.map : undefined}
            normalMap={isPbr ? activeRockTex.normalMap : undefined}
            normalScale={[1.35, 1.35]}
            roughnessMap={isPbr ? activeRockTex.roughnessMap : undefined}
            roughness={0.95}
            metalness={0.04}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}

      {/* Groundwater Subsurface Table */}
      {config.showGroundwater && !config.voxelMode && !particleMode && (
        <mesh geometry={gwGeo}>
          <meshStandardMaterial
            color="#38bdf8"
            transparent
            opacity={0.28}
            roughness={0.4}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}

      {/* Continuous Water Mesh (SWE & Gerstner): Real Snell Optical Shader in PBR, Diagnostic Material otherwise */}
      {!particleMode && !config.voxelMode && (
        <>
          <mesh
            ref={waterMeshRef}
            geometry={waterGeo}
            material={config.renderMode === 'pbr' ? waterShaderMat : undefined}
            renderOrder={2}
            onPointerDown={handleMeshPointerDown}
            onPointerUp={handleMeshPointerUp}
            onPointerMove={handleMeshPointerMove}
          >
            {config.renderMode !== 'pbr' && (
              <meshStandardMaterial
                vertexColors
                transparent={!isWireframe}
                opacity={
                  isWireframe
                    ? 1
                    : config.renderMode === 'toon'
                      ? 0.92
                      : 0.88
                }
                roughness={0.48}
                metalness={0.04}
                wireframe={isWireframe}
                side={THREE.FrontSide}
              />
            )}
          </mesh>

          {/* Optical Water Volume Cross-Section pressing against Tank Acrylic Wall */}
          {!isWireframe && (
            <mesh
              ref={waterSkirtMeshRef}
              geometry={waterSkirtGeo}
              material={isPbr ? waterSkirtShaderMat : undefined}
              renderOrder={3}
            >
              {!isPbr && (
                <meshStandardMaterial
                  color="#0284c7"
                  transparent
                  opacity={0.44}
                  roughness={0.14}
                  metalness={0.12}
                  depthWrite={false}
                  side={THREE.FrontSide}
                />
              )}
            </mesh>
          )}
        </>
      )}

      {/* 3D Velocity Vector Field (Hydrodynamic Flow Instrument) */}
      {config.showVelocityField && !particleMode && !config.voxelMode && (
        <instancedMesh
          ref={velFieldInstancedRef}
          args={[undefined, undefined, VEL_FIELD_COUNT]}
        >
          <coneGeometry args={[1, 2.2, 6]} />
          <meshBasicMaterial toneMapped={false} />
        </instancedMesh>
      )}

      {/* 3D Particle/Hybrid Fluid Solver Cloud (SPH, PBF, FLIP, APIC, MPM) */}
      {particleMode && (
        <instancedMesh
          key={`fluid-inst-${config.particleCount}`}
          ref={fluidInstancedRef}
          args={[undefined, undefined, config.particleCount]}
        >
          <sphereGeometry args={[1, 10, 10]} />
          {config.renderMode === 'pbr' ? (
            <meshPhysicalMaterial
              roughness={0.04}
              metalness={0.04}
              clearcoat={1.0}
              clearcoatRoughness={0.04}
              ior={computeLorentzLorenzIor(
                config.waterDensity,
                config.temperatureC <= 0 ? 'ice' : config.temperatureC >= 100 ? 'vapor' : 'liquid',
              )}
              reflectivity={0.92}
              transparent
              opacity={0.86}
              wireframe={isWireframe}
            />
          ) : (
            <meshStandardMaterial
              roughness={0.55}
              metalness={0.04}
              wireframe={isWireframe}
            />
          )}
        </instancedMesh>
      )}

      {/* Dynamic 3D Voxel World Overlay */}
      {config.voxelMode && (
        <instancedMesh
          ref={voxelInstancedRef}
          args={[undefined, undefined, VOXEL_COUNT]}
          onPointerDown={handleMeshPointerDown}
          onPointerUp={handleMeshPointerUp}
          onPointerMove={handleMeshPointerMove}
        >
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial
            roughness={0.5}
            metalness={0.08}
            wireframe={isWireframe}
          />
        </instancedMesh>
      )}

      {/* Static Architectural Test Platforms: 3D Bridges, Piers, Sluice Gates, Dams & Breakwaters */}
      {!config.voxelMode &&
        engineRef.current.obstacleBoxes.map((box, idx) => {
          const yCenter =
            box.yBase !== undefined ? box.yBase + box.height * 0.5 : box.height * 0.5 - 0.1;
          const isDeck = box.kind === 'bridge_deck';
          const isRailing = box.kind === 'railing';
          const isSteel = box.kind === 'steel_gate';
          const pbrSet = isDeck
            ? activeAsphaltTex
            : isSteel || isRailing
              ? steelTex
              : activeConcreteTex;
          const matColor = isDeck
            ? isPbr
              ? '#eaedf1'
              : '#334155'
            : isRailing
              ? isPbr
                ? '#e6edf4'
                : '#64748b'
              : isSteel
                ? isPbr
                  ? '#c2cdd8'
                  : '#334155'
                : isPbr
                  ? '#d4dce4'
                  : '#334155';
          return (
            <mesh
              key={`obs-${idx}-${config.obstacleLayout}-${obstacleRevision}`}
              ref={(el) => {
                obstacleMeshRefs.current[idx] = el;
              }}
              position={[box.x, yCenter, box.z]}
              castShadow={isPbr}
              receiveShadow={isPbr}
              onPointerDown={handleMeshPointerDown}
              onPointerUp={handleMeshPointerUp}
              onPointerMove={handleMeshPointerMove}
            >
              <boxGeometry args={[box.width, box.height, box.depth]} />
              <meshStandardMaterial
                color={matColor}
                map={isPbr ? pbrSet.map : undefined}
                normalMap={isPbr ? pbrSet.normalMap : undefined}
                normalScale={isDeck ? [1.1, 1.1] : isSteel ? [0.85, 0.85] : [1.3, 1.3]}
                roughnessMap={isPbr ? pbrSet.roughnessMap : undefined}
                roughness={isPbr ? 1.0 : isSteel ? 0.35 : 0.82}
                metalness={isSteel ? 0.82 : isRailing ? 0.65 : isDeck ? 0.06 : 0.05}
              />
            </mesh>
          );
        })}

      {/* Floating Rigid Bodies (Detailed FSI Buoy, Timber Crate & Glacial Ice Block) */}
      {config.buoyancyEnabled &&
        engineRef.current.bodies.map((body, idx) => (
          <group
            key={body.id}
            ref={(el) => {
              bodyRefs.current[idx] = el;
            }}
            position={[body.x, body.y, body.z]}
          >
            {body.id === 'buoy' ? (
              <group>
                {/* 1. Flared Steel Buoyancy Hull */}
                <mesh position={[0, -body.size * 0.04, 0]}>
                  <cylinderGeometry
                    args={[body.size * 0.48, body.size * 0.38, body.size * 0.62, 24]}
                  />
                  <meshStandardMaterial
                    color="#c93c1c"
                    normalMap={isPbr ? steelTex.normalMap : undefined}
                    normalScale={[0.45, 0.45]}
                    roughnessMap={isPbr ? steelTex.roughnessMap : undefined}
                    roughness={isPbr ? 0.68 : 0.38}
                    metalness={0.48}
                  />
                </mesh>
                {/* 2. Vulcanized Black Matte Rubber Fender Collar */}
                <mesh position={[0, body.size * 0.16, 0]} rotation={[Math.PI / 2, 0, 0]}>
                  <torusGeometry args={[body.size * 0.49, body.size * 0.085, 12, 28]} />
                  <meshStandardMaterial color="#1b212b" roughness={0.88} metalness={0.06} />
                </mesh>
                {/* 3. Reflective White Safety Ring */}
                <mesh position={[0, body.size * 0.32, 0]}>
                  <cylinderGeometry
                    args={[body.size * 0.38, body.size * 0.46, body.size * 0.16, 24]}
                  />
                  <meshStandardMaterial color="#f1f5f9" roughness={0.26} metalness={0.18} />
                </mesh>
                {/* 4. Galvanized Steel Deck Plate */}
                <mesh position={[0, body.size * 0.42, 0]}>
                  <cylinderGeometry args={[body.size * 0.40, body.size * 0.40, 0.04, 20]} />
                  <meshStandardMaterial
                    color="#94a3b8"
                    map={isPbr ? steelTex.map : undefined}
                    roughness={0.38}
                    metalness={0.84}
                  />
                </mesh>
                {/* 5-7. Tripod Lattice Instrument Tower (3 Angled Steel Struts) */}
                {[0, 1, 2].map((leg) => {
                  const a = (leg * Math.PI * 2) / 3;
                  return (
                    <mesh
                      key={leg}
                      position={[
                        Math.cos(a) * body.size * 0.16,
                        body.size * 0.72,
                        Math.sin(a) * body.size * 0.16,
                      ]}
                      rotation={[Math.sin(a) * 0.22, 0, -Math.cos(a) * 0.22]}
                    >
                      <cylinderGeometry args={[0.018, 0.024, body.size * 0.64, 8]} />
                      <meshStandardMaterial color="#cbd5e1" roughness={0.28} metalness={0.88} />
                    </mesh>
                  );
                })}
                {/* 8. Tilted Photovoltaic Solar Cap */}
                <mesh position={[0, body.size * 1.02, 0]} rotation={[0.18, 0.4, 0]}>
                  <boxGeometry args={[body.size * 0.34, 0.03, body.size * 0.28]} />
                  <meshStandardMaterial color="#0f2b4c" roughness={0.14} metalness={0.45} />
                </mesh>
                {/* 9. Fresnel Navigation Beacon Lens */}
                <mesh position={[0, body.size * 1.12, 0]}>
                  <sphereGeometry args={[0.068, 14, 14]} />
                  <meshStandardMaterial
                    color="#fbbf24"
                    emissive="#f59e0b"
                    emissiveIntensity={2.4}
                    roughness={0.12}
                    toneMapped={false}
                  />
                </mesh>
              </group>
            ) : body.id === 'ice' ? (
              <group>
                {/* 1. Broad Submerged Glacial Ice Shelf */}
                <mesh position={[0, -body.size * 0.08, 0]} rotation={[0, 0.35, 0]}>
                  <cylinderGeometry args={[body.size * 0.56, body.size * 0.64, body.size * 0.48, 7]} />
                  <meshStandardMaterial
                    color="#b8e9ff"
                    map={isPbr ? iceTex.map : undefined}
                    normalMap={isPbr ? iceTex.normalMap : undefined}
                    normalScale={[0.85, 0.85]}
                    roughness={0.16}
                    metalness={0.08}
                    transparent
                    opacity={0.86}
                  />
                </mesh>
                {/* 2. Fractured Crystalline Upper Ridge */}
                <mesh position={[body.size * 0.06, body.size * 0.18, -body.size * 0.04]} scale={[1.1, 0.58, 0.92]}>
                  <dodecahedronGeometry args={[body.size * 0.42, 0]} />
                  <meshStandardMaterial
                    color="#dff6ff"
                    map={isPbr ? iceTex.map : undefined}
                    roughness={0.12}
                    metalness={0.1}
                    transparent
                    opacity={0.9}
                  />
                </mesh>
                {/* 3. Frosted Matte Snow Cap */}
                <mesh position={[0, body.size * 0.34, 0]}>
                  <cylinderGeometry args={[body.size * 0.36, body.size * 0.48, body.size * 0.12, 7]} />
                  <meshStandardMaterial color="#f1f8ff" roughness={0.82} metalness={0.02} />
                </mesh>
              </group>
            ) : (
              <group>
                {/* 1. Recessed Oak Plank Core */}
                <mesh>
                  <boxGeometry args={[body.size * 0.92, body.size * 0.92, body.size * 0.92]} />
                  <meshStandardMaterial
                    color={isPbr ? '#e8cfa9' : body.color}
                    map={isPbr ? woodTex.map : undefined}
                    normalMap={isPbr ? woodTex.normalMap : undefined}
                    normalScale={[1.0, 1.0]}
                    roughnessMap={isPbr ? woodTex.roughnessMap : undefined}
                    roughness={isPbr ? 0.92 : 0.78}
                    metalness={0.04}
                  />
                </mesh>
                {/* 2-5. Outer Timber Frame Battens (Top/Bottom Perimeter Rails) */}
                {[-1, 1].map((ySign) => (
                  <group key={ySign} position={[0, ySign * body.size * 0.44, 0]}>
                    <mesh position={[0, 0, body.size * 0.45]}>
                      <boxGeometry args={[body.size * 1.02, body.size * 0.14, body.size * 0.12]} />
                      <meshStandardMaterial
                        color="#9b6e42"
                        map={isPbr ? woodTex.map : undefined}
                        roughness={0.84}
                        metalness={0.04}
                      />
                    </mesh>
                    <mesh position={[0, 0, -body.size * 0.45]}>
                      <boxGeometry args={[body.size * 1.02, body.size * 0.14, body.size * 0.12]} />
                      <meshStandardMaterial
                        color="#9b6e42"
                        map={isPbr ? woodTex.map : undefined}
                        roughness={0.84}
                        metalness={0.04}
                      />
                    </mesh>
                    <mesh position={[body.size * 0.45, 0, 0]}>
                      <boxGeometry args={[body.size * 0.12, body.size * 0.14, body.size * 0.94]} />
                      <meshStandardMaterial
                        color="#9b6e42"
                        map={isPbr ? woodTex.map : undefined}
                        roughness={0.84}
                        metalness={0.04}
                      />
                    </mesh>
                    <mesh position={[-body.size * 0.45, 0, 0]}>
                      <boxGeometry args={[body.size * 0.12, body.size * 0.14, body.size * 0.94]} />
                      <meshStandardMaterial
                        color="#9b6e42"
                        map={isPbr ? woodTex.map : undefined}
                        roughness={0.84}
                        metalness={0.04}
                      />
                    </mesh>
                  </group>
                ))}
                {/* 6-7. Diagonal Structural Cross-Braces */}
                {[-1, 1].map((zSign) => (
                  <mesh
                    key={zSign}
                    position={[0, 0, zSign * body.size * 0.47]}
                    rotation={[0, 0, Math.PI / 4]}
                  >
                    <boxGeometry args={[body.size * 1.12, body.size * 0.11, body.size * 0.06]} />
                    <meshStandardMaterial
                      color="#8b5e34"
                      map={isPbr ? woodTex.map : undefined}
                      roughness={0.86}
                      metalness={0.04}
                    />
                  </mesh>
                ))}
                {/* 8-11. Dark Riveted Corner Steel Reinforcement Posts */}
                {[
                  [-1, -1],
                  [1, -1],
                  [-1, 1],
                  [1, 1],
                ].map(([cx, cz], ci) => (
                  <mesh
                    key={ci}
                    position={[cx * body.size * 0.47, 0, cz * body.size * 0.47]}
                  >
                    <boxGeometry args={[body.size * 0.11, body.size * 1.03, body.size * 0.11]} />
                    <meshStandardMaterial color="#334155" roughness={0.34} metalness={0.82} />
                  </mesh>
                ))}
              </group>
            )}

            {/* Dynamic Speed-Reactive Foam Wake Ring */}
            <mesh
              ref={(el) => {
                bodyWakeRefs.current[idx] = el;
              }}
              position={[0, -body.size * 0.12, 0]}
              rotation={[-Math.PI / 2, 0, 0]}
            >
              <ringGeometry args={[body.size * 0.64, body.size * 0.84, 28]} />
              <meshBasicMaterial
                color="#e0f2fe"
                transparent
                opacity={0.16}
                depthWrite={false}
                side={THREE.DoubleSide}
              />
            </mesh>

            {config.showForceVectors && (
              <>
                <mesh
                  ref={(el) => {
                    buoyArrowRefs.current[idx] = el;
                  }}
                  position={[0, body.size, 0]}
                >
                  <cylinderGeometry args={[0.035, 0.035, 0.9, 8]} />
                  <meshBasicMaterial color="#10b981" />
                </mesh>
                <mesh
                  ref={(el) => {
                    gravArrowRefs.current[idx] = el;
                  }}
                  position={[0, -body.size, 0]}
                >
                  <cylinderGeometry args={[0.035, 0.035, 0.9, 8]} />
                  <meshBasicMaterial color="#f43f5e" />
                </mesh>
              </>
            )}
          </group>
        ))}

      {/* 3D Ballistic Breaking-Wave Spray & Whitewater Gischt Droplets (InstancedMesh) */}
      <instancedMesh
        ref={sprayInstancedRef}
        args={[undefined, undefined, SPRAY_COUNT]}
        frustumCulled={false}
        renderOrder={4}
      >
        <icosahedronGeometry args={[0.052, 0]} />
        <meshStandardMaterial
          color="#f0f9ff"
          roughness={0.22}
          metalness={0.04}
          transparent
          opacity={0.82}
          depthWrite={false}
        />
      </instancedMesh>

      {/* Visual Auxiliary Particles: Soft Gaussian Droplets, Spray & Steam Mist */}
      <points geometry={visualParticleGeo}>
        <pointsMaterial
          size={0.28}
          map={mistTex}
          alphaTest={0.01}
          vertexColors
          transparent
          opacity={0.72}
          depthWrite={false}
        />
      </points>

      {/* 3D Sensor Probe Beacon */}
      {probePos && (
        <group ref={probeBeaconRef} position={[probePos.x, 1.0, probePos.z]}>
          <mesh position={[0, 0.65, 0]}>
            <cylinderGeometry args={[0.022, 0.022, 1.3, 12]} />
            <meshStandardMaterial color="#e2e8f0" metalness={0.85} roughness={0.2} />
          </mesh>
          <mesh position={[0, 1.35, 0]}>
            <octahedronGeometry args={[0.14, 0]} />
            <meshStandardMaterial
              color="#22d3ee"
              emissive="#06b6d4"
              emissiveIntensity={1.6}
              toneMapped={false}
              wireframe
            />
          </mesh>
        </group>
      )}

      {/* 3D MediaPipe Live Hand-Tracking Cursor Ring */}
      <group ref={handCursorMeshRef} visible={false}>
        <mesh rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.38, 0.56, 24]} />
          <meshBasicMaterial
            color="#34d399"
            transparent
            opacity={0.85}
            side={THREE.DoubleSide}
            toneMapped={false}
          />
        </mesh>
        <mesh position={[0, 0.35, 0]}>
          <sphereGeometry args={[0.14, 14, 14]} />
          <meshStandardMaterial
            color="#34d399"
            emissive="#10b981"
            emissiveIntensity={1.8}
            toneMapped={false}
          />
        </mesh>
      </group>
      </group>

      <OrbitControls
        ref={orbitRef}
        makeDefault
        enabled
        mouseButtons={{
          LEFT: toolMode === 'orbit' ? THREE.MOUSE.ROTATE : undefined,
          MIDDLE: THREE.MOUSE.ROTATE,
          RIGHT: toolMode === 'orbit' ? THREE.MOUSE.PAN : undefined,
        }}
        enableDamping={!isSoftwareGl}
        dampingFactor={0.07}
        minDistance={5}
        maxDistance={24}
        maxPolarAngle={Math.PI * 0.48}
        onStart={() => {
          camTransitionRef.current.active = false;
        }}
      />
    </>
  );
}

export type WaterViewport3DProps = WaterSceneProps & {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
};

export const WaterViewport3D = React.memo(function WaterViewport3D({
  canvasRef,
  ...sceneProps
}: WaterViewport3DProps) {
  const isSoftwareGl = useMemo(() => detectSoftwareWebGL(), []);

  return (
    <Canvas
      ref={canvasRef}
      frameloop={isSoftwareGl ? 'demand' : 'always'}
      shadows={!isSoftwareGl}
      dpr={isSoftwareGl ? 1 : [1, 2]}
      resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}
      camera={{ position: [8.8, 7.6, 9.2], fov: 42 }}
      gl={{
        preserveDrawingBuffer: false,
        antialias: true,
        stencil: false,
        powerPreference: 'high-performance',
        toneMapping:
          sceneProps.toneMapping === 'aces'
            ? THREE.ACESFilmicToneMapping
            : THREE.AgXToneMapping,
        toneMappingExposure: 1.05,
      }}
      onContextMenu={(e) => e.preventDefault()}
      style={{ width: '100%', height: '100%' }}
      className="block"
    >
      <WaterLabScene {...sceneProps} isSoftwareGl={isSoftwareGl} />
    </Canvas>
  );
});
