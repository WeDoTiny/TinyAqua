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
  createAsphaltTextures,
  createConcreteTextures,
  createIceTextures,
  createMistSpriteTexture,
  createRockStrataTextures,
  createSteelTextures,
  createWaterNormalTexture,
  createWoodTextures,
  updatePerimeterSkirt,
  type PbrTextureSet,
} from '../services/proceduralTextures';
import type { HandCursorState } from './LocalAiPanel';
import type {
  ProbeData,
  SimulationConfig,
  TelemetrySample,
  ToolMode,
} from '../types';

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

  vec3 sampleAtmosphereFast(vec3 dir, vec3 sunDir, float time, bool detailedClouds) {
    vec3 d = normalize(dir);
    float up = clamp(d.y, 0.0, 1.0);
    float horizon = pow(1.0 - up, 3.8);

    // Photographic Rayleigh sky with warm luminous golden-cyan horizon
    vec3 zenithCol = vec3(0.09, 0.30, 0.64);
    vec3 midSkyCol = vec3(0.32, 0.59, 0.87);
    vec3 horizonCol = vec3(0.82, 0.88, 0.94);

    vec3 sky = mix(midSkyCol, zenithCol, pow(up, 0.58));
    sky = mix(sky, horizonCol, horizon);

    // Warm Mie forward-scattering solar aureole & sun disk
    float sunDot = max(dot(d, sunDir), 0.0);
    vec3 warmHaze = vec3(1.0, 0.86, 0.68);
    vec3 sunCol = vec3(1.0, 0.94, 0.82);
    sky += warmHaze * pow(sunDot, 4.5) * 0.24 * (0.45 + 0.55 * horizon);
    sky += sunCol * pow(sunDot, 72.0) * 0.95;
    sky += sunCol * smoothstep(0.9986, 0.9997, sunDot) * 5.2;

    if (d.y > 0.025) {
      vec2 cloudUv = d.xz / (d.y + 0.22) * 1.1 + vec2(time * 0.010, time * 0.004);
      float c = detailedClouds ? fbm(cloudUv * 1.4) : fbm2(cloudUv * 1.35);
      float cloudMask = smoothstep(0.46, 0.78, c) * smoothstep(0.025, 0.20, d.y);
      vec3 cloudShadow = vec3(0.66, 0.74, 0.85);
      vec3 cloudSunlit = mix(vec3(0.98, 0.97, 0.95), vec3(1.0, 0.93, 0.82), pow(sunDot, 2.5));
      vec3 cloudCol = mix(cloudShadow, cloudSunlit, smoothstep(0.42, 0.76, c) * 0.75 + 0.25 * pow(sunDot, 1.5));
      sky = mix(sky, cloudCol, cloudMask * 0.80);
    } else {
      sky = mix(horizonCol * 0.76, vec3(0.11, 0.16, 0.23), clamp(-d.y * 4.5, 0.0, 1.0));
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
    // Subtle travertine/architectural slate studio floor with fine stone micro-grain
    float g1 = vnoise(p * 0.35);
    float g2 = vnoise(p * 2.2);
    vec3 baseCol = mix(vec3(0.36, 0.41, 0.47), vec3(0.45, 0.49, 0.54), g1 * 0.65 + g2 * 0.35);

    // Subtle architectural tile seams near the flume
    vec2 grid = abs(fract(p * 0.25 + 0.5) - 0.5);
    float seam = smoothstep(0.008, 0.022, min(grid.x, grid.y));
    baseCol *= mix(0.88, 1.0, seam);

    // Soft daylight gradient + warm sun reflection
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 H = normalize(L + V);
    float sheen = pow(max(H.y, 0.0), 22.0) * 0.16;
    vec3 col = baseCol * (0.86 + 0.14 * g1) + vec3(1.0, 0.94, 0.84) * sheen;

    // Seamless radial atmospheric fade into the horizon sky
    vec3 horizonHaze = vec3(0.74, 0.83, 0.91);
    float fogT = smoothstep(11.0, 48.0, dist);
    col = mix(col, horizonHaze, fogT);

    gl_FragColor = vec4(col, 1.0);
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
  uniform sampler2D uDetailMap;
  uniform sampler2D uNormalMap;
  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vWaterDepth;
  varying float vSediment;
  varying float vIce;
  varying float vWetness;

  ${GLSL_NOISE_LIB}

  // Crisp refractive caustic interference web (2 noise lookups total)
  float causticPattern(vec2 p, float t) {
    float n1 = vnoise(p * 2.3 + vec2(t * 0.44, -t * 0.31));
    float n2 = vnoise(p * 3.1 + vec2(-t * 0.36, t * 0.52));
    float r1 = 1.0 - abs(n1 * 2.0 - 1.0);
    float r2 = 1.0 - abs(n2 * 2.0 - 1.0);
    return pow(clamp(r1 * r2, 0.0, 1.0), 2.8);
  }

  void main() {
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 N0 = normalize(vNormal);

    vec2 uv = vWorldPos.xz;
    // Dual-scale rotated UV sampling eliminates visible tiling while keeping crisp close-up cobbles
    vec2 pbrUvA = uv * 0.36;
    vec2 pbrUvB = mat2(0.8, -0.6, 0.6, 0.8) * uv * 0.14;
    vec3 detailColA = texture2D(uDetailMap, pbrUvA).rgb;
    vec3 detailColB = texture2D(uDetailMap, pbrUvB).rgb;
    vec3 detailNrmA = texture2D(uNormalMap, pbrUvA).xyz * 2.0 - 1.0;
    vec3 detailNrmB = texture2D(uNormalMap, pbrUvB).xyz * 2.0 - 1.0;

    // Triplanar side-projected rock strata on steep cliffs (prevents vertical UV stretching)
    float slope = 1.0 - clamp(N0.y, 0.0, 1.0);
    float triBlend = smoothstep(0.18, 0.48, slope);
    vec2 cliffUv = vec2((vWorldPos.x + vWorldPos.z) * 0.24, vWorldPos.y * 0.55);
    vec3 cliffCol = texture2D(uDetailMap, cliffUv).rgb;
    vec3 cliffNrm = texture2D(uNormalMap, cliffUv).xyz * 2.0 - 1.0;

    vec3 detailCol = mix(detailColA * 0.68 + detailColB * 0.32, cliffCol * 0.72 + detailColB * 0.28, triBlend);
    vec3 detailNrm = normalize(mix(detailNrmA * 0.72 + detailNrmB * 0.28, cliffNrm, triBlend));

    float macro = vnoise(uv * 0.48);
    float micro = vnoise(uv * 3.1);
    float grain = detailCol.r;
    float strata = sin(vWorldPos.y * 22.0 + macro * 5.6) * 0.5 + 0.5;

    float elev = vWorldPos.y;
    float rockMask = smoothstep(0.11, 0.36, slope + (macro - 0.5) * 0.16);
    float grassMask = smoothstep(0.28, 0.82, elev) * (1.0 - smoothstep(0.15, 0.33, slope)) * (1.0 - clamp(vWetness, 0.0, 1.0));
    float mossCrevice = smoothstep(0.15, 0.45, vWetness) * (1.0 - smoothstep(0.12, 0.32, vWaterDepth)) * smoothstep(0.42, 0.72, macro);

    // Perturb surface normal with Sobel PBR normal map (crisp cobbles & cliff fractures, softer on grass)
    float nrmStrength = mix(0.62, 0.26, grassMask) + rockMask * 0.32;
    vec3 N = normalize(N0 + vec3(detailNrm.x, 0.0, detailNrm.y) * nrmStrength);

    // Photorealistic mineral riverbed cobbles, stratified granite cliff, organic alpine grass & wet moss
    vec3 sandCol = mix(vec3(0.50, 0.43, 0.34), vec3(0.26, 0.22, 0.18), grain * 0.72 + macro * 0.28);
    vec3 rockCol = mix(vec3(0.20, 0.21, 0.23), vec3(0.44, 0.41, 0.37), strata * 0.48 + grain * 0.52);
    vec3 grassCol = mix(vec3(0.15, 0.24, 0.11), vec3(0.30, 0.38, 0.17), macro * 0.60 + micro * 0.40);
    vec3 mossCol = vec3(0.12, 0.22, 0.09);

    vec3 albedo = mix(sandCol, grassCol, grassMask * 0.84);
    albedo = mix(albedo, rockCol, rockMask);
    albedo = mix(albedo, mossCol, mossCrevice * 0.42);
    // Modulate biome albedo with photographic Voronoi pebble/rock micro-detail
    albedo *= mix(vec3(0.66), vec3(1.34), detailCol);

    // Realistic capillary porous darkening on wet shoreline & riverbed
    float wet = clamp(vWetness + smoothstep(0.0, 0.052, vWaterDepth), 0.0, 1.0);
    albedo *= mix(1.0, 0.44, wet);

    // Multi-Bounce Global Illumination (Warm Golden Sun + Cool Sky SH + Warm Stone Bounce + Water Radiosity)
    float NoL = max(dot(N, L), 0.0);
    float shadowSide = clamp(0.5 - 0.5 * dot(N, L), 0.0, 1.0);

    vec3 sunLight = vec3(1.0, 0.92, 0.80) * NoL * 1.72;
    float skyVis = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyIrradiance = mix(vec3(0.26, 0.37, 0.50), vec3(0.45, 0.69, 0.95), pow(skyVis, 0.8)) * 0.58;

    float horizFactor = 1.0 - abs(N.y);
    vec3 terrainBounce = vec3(0.54, 0.44, 0.31) * (0.22 + 0.42 * shadowSide) * (0.45 + 0.55 * horizFactor);

    float nearWater = smoothstep(0.55, 0.0, max(0.0, elev - 0.25)) * (1.0 - smoothstep(0.05, 0.25, vWaterDepth));
    vec3 waterRadiosity = vec3(0.06, 0.48, 0.54) * nearWater * (0.35 + 0.65 * horizFactor) * 0.48;

    float cavityAo = clamp(0.48 + 0.24 * macro + 0.28 * grain, 0.36, 1.0);
    float multiBounceAo = mix(cavityAo, sqrt(cavityAo), 0.45);

    vec3 indirectGI = (skyIrradiance + terrainBounce + waterRadiosity) * multiBounceAo;
    vec3 color = albedo * (sunLight * cavityAo + indirectGI);

    // Glossy wet-rock Fresnel specular sheen along shoreline & damp stones
    if (wet > 0.05 && vWaterDepth < 0.035) {
      vec3 H = normalize(L + V);
      float fres = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 4.2);
      float wetSpec = pow(max(dot(N, H), 0.0), 96.0) * wet * 0.85 * NoL;
      color += vec3(1.0, 0.95, 0.86) * wetSpec + vec3(0.50, 0.72, 0.92) * fres * wet * 0.28;
    }

    // Crisp underwater caustics with chromatic RGB optical dispersion along sun ray
    if (vWaterDepth > 0.015) {
      vec2 caustUv = vWorldPos.xz - L.xz / max(0.32, L.y) * vWaterDepth * 0.62;
      float disp = clamp(vWaterDepth * 0.045, 0.012, 0.055);
      float cR = causticPattern(caustUv + vec2(disp, -disp * 0.5), uTime);
      float cG = causticPattern(caustUv, uTime);
      float cB = causticPattern(caustUv - vec2(disp, -disp * 0.5), uTime);
      vec3 caustics = vec3(cR * 0.96, cG * 1.08, cB * 1.24);

      float clarity = exp(-vWaterDepth * 0.56) * clamp(1.0 - vSediment * 10.5, 0.0, 1.0) * clamp(1.0 - vIce * 3.5, 0.0, 1.0);
      float fadeIn = smoothstep(0.015, 0.072, vWaterDepth);
      color += caustics * vec3(0.86, 1.0, 1.08) * clarity * fadeIn * (0.48 + 0.90 * NoL) * 1.85;

      vec3 bedTint = exp(-vec3(0.40, 0.125, 0.052) * vWaterDepth);
      color *= mix(vec3(1.0), bedTint, 0.56);
    }

    gl_FragColor = vec4(color, 1.0);
  }
`;

const WATER_VERTEX_SHADER = /* glsl */ `
  attribute float aDepth;
  attribute float aFoam;
  attribute float aSediment;
  attribute float aIce;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vDepth;
  varying float vFoam;
  varying float vSediment;
  varying float vIce;

  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPosition.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vDepth = aDepth;
    vFoam = aFoam;
    vSediment = aSediment;
    vIce = aIce;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const WATER_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uTempC;
  uniform float uWindSpeed;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform sampler2D uWaterNormalMap;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vDepth;
  varying float vFoam;
  varying float vSediment;
  varying float vIce;

  ${GLSL_NOISE_LIB}

  // Hybrid PBR capillary normal map (dual-scrolling) + analytical gravity swell spectrum
  vec3 computePhotorealisticWaterNormal(vec3 N, vec3 worldPos, float time, float damp) {
    float speed = 0.72 + clamp(uWindSpeed * 0.11, 0.0, 1.5);
    vec2 p = worldPos.xz;
    vec2 grad = vec2(0.0);

    // 3 analytical gravity wave trains for coherent swell
    float ph1 = dot(p, vec2(2.1, 1.3)) + time * 1.65 * speed;
    grad += vec2(2.1, 1.3) * cos(ph1) * 0.013;

    float ph2 = dot(p, vec2(-1.7, 2.9)) - time * 2.05 * speed;
    grad += vec2(-1.7, 2.9) * cos(ph2) * 0.010;

    float ph3 = dot(p, vec2(4.6, -3.5)) + time * 2.85 * speed;
    grad += vec2(4.6, -3.5) * cos(ph3) * 0.0045;

    // Dual-scrolling PBR capillary normal map for razor-sharp photographic micro-ripples
    vec2 uvA = p * 0.24 + vec2(time * 0.055 * speed, time * 0.032 * speed);
    vec2 uvB = p * 0.46 + vec2(-time * 0.042 * speed, time * 0.068 * speed);
    vec3 nA = texture2D(uWaterNormalMap, uvA).xyz * 2.0 - 1.0;
    vec3 nB = texture2D(uWaterNormalMap, uvB).xyz * 2.0 - 1.0;
    vec2 texGrad = (nA.xy * 0.62 + nB.xy * 0.48) * 0.16;

    float amp = (0.58 + clamp(uWindSpeed * 0.065, 0.0, 0.9)) * damp;
    return normalize(vec3(
      N.x + (grad.x + texGrad.x) * amp,
      max(0.28, N.y),
      N.z + (grad.y + texGrad.y) * amp
    ));
  }

  void main() {
    if (vDepth < 0.005 && vIce < 0.01) discard;

    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    float iceMask = clamp(vIce * 3.8, 0.0, 1.0);

    vec3 baseN = normalize(vNormal);
    if (!gl_FrontFacing) baseN = -baseN;
    vec3 N = computePhotorealisticWaterNormal(baseN, vWorldPos, uTime, 1.0 - iceMask * 0.88);

    // 1. Exact Schlick-Fresnel for air -> water (F0 = 0.0204)
    float NoV = max(dot(N, V), 0.001);
    float NoL = max(dot(N, L), 0.0);
    float F0 = mix(0.0204, 0.018, iceMask);
    float fresnel = F0 + (1.0 - F0) * pow(1.0 - NoV, 5.0);

    // 2. Beer-Lambert spectral depth absorption along true optical path
    vec3 sigmaWater = vec3(0.58, 0.14, 0.055);
    float opticalPath = vDepth / max(0.32, NoV);
    vec3 transmittance = exp(-sigmaWater * opticalPath * 1.4);

    vec3 shallowCol = vec3(0.04, 0.50, 0.55);
    vec3 deepCol = vec3(0.006, 0.068, 0.155);
    vec3 waterBody = mix(deepCol, shallowCol, clamp(transmittance.g * 0.82 + transmittance.b * 0.18, 0.0, 1.0));

    // Suspended sediment turbidity (silt scattering)
    float turbidity = clamp(vSediment * 13.0, 0.0, 0.85);
    vec3 siltColor = vec3(0.42, 0.31, 0.18) * (0.52 + 0.48 * NoL);
    waterBody = mix(waterBody, siltColor, turbidity);

    // 3. Backlit emerald wave-crest Subsurface Scattering (SSS) + internal volume GI
    vec3 H_sss = normalize(L + N * 0.45);
    float sssDot = pow(clamp(dot(V, -H_sss), 0.0, 1.0), 3.4);
    float waveThinness = clamp(1.0 - vDepth * 0.62, 0.18, 1.0) * (1.0 - turbidity * 0.75);
    vec3 sssCol = vec3(0.03, 0.68, 0.62) * sssDot * waveThinness * 0.78 * (1.0 - iceMask);

    float skyIrrad = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 volumeGI = vec3(0.02, 0.21, 0.29) * (0.45 + 0.55 * skyIrrad) * (1.0 - turbidity * 0.65) * (1.0 - iceMask);
    waterBody += volumeGI * clamp(1.0 - exp(-vDepth * 1.4), 0.15, 1.0);

    // 4. Coherent sky + cloud reflection + Dual-Lobe GGX Photographic Sun Glitter
    vec3 R = reflect(-V, N);
    vec3 envRefl = sampleAtmosphereFast(R, L, uTime, false);

    vec3 H = normalize(L + V);
    float NoH = max(dot(N, H), 0.0);
    // Sharp micro-glitter lobe
    float r1 = mix(0.022, 0.20, iceMask);
    float a1 = r1 * r1 * r1 * r1;
    float d1 = NoH * NoH * (a1 - 1.0) + 1.0;
    float specSharp = clamp((a1 / max(3.14159 * d1 * d1, 0.0001)) * 0.16, 0.0, 6.8);
    // Broad solar sheen lobe
    float r2 = 0.13;
    float a2 = r2 * r2 * r2 * r2;
    float d2 = NoH * NoH * (a2 - 1.0) + 1.0;
    float specBroad = clamp((a2 / max(3.14159 * d2 * d2, 0.0001)) * 0.055, 0.0, 1.2);

    vec3 color = mix(waterBody + sssCol, envRefl, clamp(fresnel * 0.95 + 0.035, 0.0, 0.98));
    color += uSunColor * (specSharp + specBroad) * NoL * (1.0 - turbidity * 0.35);

    // 5. Lacy cellular whitewater foam + breaking-wave steepness surf edges
    float waveSteepness = 1.0 - clamp(N.y, 0.0, 1.0);
    float breakingCrest = smoothstep(0.14, 0.42, waveSteepness) * smoothstep(0.05, 0.22, vDepth);
    float foamMask = 0.0;
    if ((vFoam > 0.015 || vDepth < 0.11 || breakingCrest > 0.02) && iceMask < 0.95) {
      float foamNoise = fbm2(vWorldPos.xz * 4.8 + vec2(uTime * 0.38, -uTime * 0.30));
      float foamFine = vnoise(vWorldPos.xz * 13.5 - vec2(uTime * 0.55, uTime * 0.42));
      float lacyPattern = smoothstep(0.28, 0.75, foamNoise * 0.65 + foamFine * 0.35);

      float shoreBand = smoothstep(0.105, 0.010, vDepth) * (0.46 + 0.54 * lacyPattern);
      float crestFoam = clamp((vFoam + breakingCrest * 0.72) * (0.52 + 0.85 * lacyPattern), 0.0, 1.0);
      foamMask = clamp(crestFoam + shoreBand * 0.72, 0.0, 1.0) * (1.0 - iceMask);

      vec3 foamGI = vec3(0.44, 0.60, 0.78) * 0.48 + vec3(1.0, 0.94, 0.84) * NoL * 0.74;
      vec3 foamLit = vec3(0.97, 0.99, 1.0) * foamGI;
      color = mix(color, foamLit, foamMask * 0.92);
    }

    // 6. Crystalline ice sheet & boiling shimmer
    if (iceMask > 0.01) {
      float iceFacet = fbm2(vWorldPos.xz * 5.2);
      vec3 iceCol = mix(vec3(0.66, 0.85, 0.96), vec3(0.93, 0.98, 1.0), clamp(fresnel + iceFacet * 0.35, 0.0, 1.0));
      color = mix(color, iceCol, iceMask * 0.88);
    }
    if (uTempC > 92.0) {
      float boil = clamp((uTempC - 92.0) / 18.0, 0.0, 0.48);
      float fizz = vnoise(vWorldPos.xz * 14.0 + vec2(uTime * 7.0, -uTime * 6.0));
      color = mix(color, vec3(0.96, 0.98, 1.0), boil * smoothstep(0.45, 0.85, fizz) * 0.65);
    }

    // Optical transparency: crystal-clear over shallow pebbles, rich & reflective in deep/foamy/frozen water
    float depthAlpha = 1.0 - exp(-vDepth * (1.85 + turbidity * 5.2));
    float shoreFade = smoothstep(0.005, 0.030, vDepth + vIce);
    float alpha = clamp(max(depthAlpha, max(fresnel * 0.94, max(foamMask * 0.94, iceMask * 0.94))), 0.14, 0.985) * shoreFade;

    gl_FragColor = vec4(color, alpha);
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
}: WaterSceneProps) {
  const { gl, scene, camera } = useThree();

  useEffect(() => {
    if (!renderBeforeCaptureRef) return;
    renderBeforeCaptureRef.current = () => {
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

  const concreteTex = useMemo(() => createConcreteTextures(), []);
  const asphaltTex = useMemo(() => createAsphaltTextures(), []);
  const steelTex = useMemo(() => createSteelTextures(), []);
  const woodTex = useMemo(() => createWoodTextures(), []);
  const rockTex = useMemo(() => createRockStrataTextures(), []);
  const iceTex = useMemo(() => createIceTextures(), []);
  const waterNormalTex = useMemo(() => createWaterNormalTexture(), []);
  const mistTex = useMemo(() => createMistSpriteTexture(), []);

  const activeRockTex = aiTextures?.terrain ?? rockTex;
  const activeConcreteTex = aiTextures?.concrete ?? concreteTex;
  const activeAsphaltTex = aiTextures?.asphalt ?? asphaltTex;

  const skyShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: SKY_VERTEX_SHADER,
        fragmentShader: SKY_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uSunDir: { value: SUN_DIRECTION.clone() },
        },
        side: THREE.BackSide,
        depthWrite: false,
      }),
    [],
  );

  const floorShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: FLOOR_VERTEX_SHADER,
        fragmentShader: FLOOR_FRAGMENT_SHADER,
        uniforms: {
          uSunDir: { value: SUN_DIRECTION.clone() },
        },
      }),
    [],
  );

  // Real-time GPU PMREM Image-Based Global Illumination (diffuse irradiance + pre-filtered specular IBL)
  useEffect(() => {
    if (config.renderMode !== 'pbr') {
      scene.environment = null;
      return;
    }

    const pmrem = new THREE.PMREMGenerator(gl);
    pmrem.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    const domeGeo = new THREE.SphereGeometry(20, 32, 24);
    const domeMesh = new THREE.Mesh(domeGeo, skyShaderMat);
    envScene.add(domeMesh);

    // Lower hemisphere warm terrain + aquamarine water bounce card for indirect IBL radiosity
    const bounceGeo = new THREE.PlaneGeometry(36, 36);
    const bounceMat = new THREE.MeshBasicMaterial({ color: '#2b5868' });
    const bounceMesh = new THREE.Mesh(bounceGeo, bounceMat);
    bounceMesh.rotation.x = -Math.PI / 2;
    bounceMesh.position.y = -4;
    envScene.add(bounceMesh);

    const envRT = pmrem.fromScene(envScene, 0.04);
    scene.environment = envRT.texture;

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
  }, [gl, scene, skyShaderMat, config.renderMode]);

  const terrainShaderMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: TERRAIN_VERTEX_SHADER,
        fragmentShader: TERRAIN_FRAGMENT_SHADER,
        uniforms: {
          uTime: { value: 0 },
          uSunDir: { value: SUN_DIRECTION.clone() },
          uDetailMap: { value: rockTex.map },
          uNormalMap: { value: rockTex.normalMap },
        },
      }),
    [rockTex],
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
          uSunDir: { value: SUN_DIRECTION.clone() },
          uSunColor: { value: new THREE.Color('#fff2d6') },
          uWaterNormalMap: { value: waterNormalTex },
        },
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    [waterNormalTex],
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
    () => new THREE.BoxGeometry(WORLD_SIZE + 0.08, 2.8, WORLD_SIZE + 0.08),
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
    concreteTex,
    asphaltTex,
    steelTex,
    woodTex,
    rockTex,
    iceTex,
    waterNormalTex,
    mistTex,
  ]);

  const basinGroupRef = useRef<THREE.Group>(null);
  const handCursorMeshRef = useRef<THREE.Group>(null);
  const fluidInstancedRef = useRef<THREE.InstancedMesh>(null);
  const voxelInstancedRef = useRef<THREE.InstancedMesh>(null);
  const velFieldInstancedRef = useRef<THREE.InstancedMesh>(null);
  const bodyRefs = useRef<Array<THREE.Group | null>>([]);
  const obstacleMeshRefs = useRef<Array<THREE.Mesh | null>>([]);
  const buoyArrowRefs = useRef<Array<THREE.Mesh | null>>([]);
  const gravArrowRefs = useRef<Array<THREE.Mesh | null>>([]);
  const probeBeaconRef = useRef<THREE.Group>(null);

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

    skyShaderMat.uniforms.uTime.value = simTime;
    terrainShaderMat.uniforms.uTime.value = simTime;
    waterShaderMat.uniforms.uTime.value = simTime;
    waterShaderMat.uniforms.uTempC.value = temp;
    waterShaderMat.uniforms.uWindSpeed.value = config.windSpeed;

    const terrainArr = engine.terrain;
    const initTerrainArr = engine.initialTerrain;
    const waterArr = engine.water;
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
        wPosArr[i3 + 1] = h > 0.006 || ice > 0.01 ? b + h + ice * 0.25 : b - 0.06;

        const vx = velXArr[i];
        const vz = velZArr[i];
        const spd = Math.sqrt(vx * vx + vz * vz);
        const vort = Math.abs(vortArr[i]);

        if (pbrMode) {
          const foamVal = Math.min(1, Math.max(0, vort * 0.42 + spd * 0.09 - 0.22));
          wDepthArr[i] = h;
          wFoamArr[i] = foamVal;
          wSedArr[i] = sed;
          wIceArr[i] = ice;
        } else if (mode === 'pressure') {
          const pKpa = (config.waterDensity * config.gravity * h) / 1000;
          heatColor(pKpa / 18, tmpColor);
          wColArr[i3] = tmpColor[0];
          wColArr[i3 + 1] = tmpColor[1];
          wColArr[i3 + 2] = tmpColor[2];
        } else if (mode === 'velocity') {
          heatColor(spd * 0.32 + vort * 0.22, tmpColor);
          wColArr[i3] = tmpColor[0];
          wColArr[i3 + 1] = tmpColor[1];
          wColArr[i3 + 2] = tmpColor[2];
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
      } else {
        wCol.needsUpdate = true;
      }
      computeFastNormals(n, twoDx, wPosArr, waterGeo.attributes.normal as THREE.BufferAttribute);
      updatePerimeterSkirt(waterSkirtGeo, n, terrainArr, waterArr, -0.2);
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
            const surfY = engine.terrain[idx] + h + 0.14;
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
        } else if (mode === 'velocity') {
          const vx = vel[i3];
          const vy = vel[i3 + 1];
          const vz = vel[i3 + 2];
          const spd = Math.sqrt(vx * vx + vy * vy + vz * vz);
          heatColor(spd / 4.5, tmpColor);
          threeColor.setRGB(tmpColor[0], tmpColor[1], tmpColor[2]);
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

    // Sync Floating Bodies
    if (config.buoyancyEnabled) {
      for (let i = 0; i < engine.bodies.length; i++) {
        const b = engine.bodies[i];
        const grp = bodyRefs.current[i];
        if (grp) {
          grp.position.set(b.x, b.y, b.z);
          grp.rotation.set(b.rotX, 0, b.rotZ);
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
        const surfY = engine.terrain[idx] + engine.water[idx] + 0.25;
        handCursorMeshRef.current.position.set(hc.x, surfY, hc.z);
      }
    }
  };

  const lastSyncedStepRef = useRef(-1);
  const lastSyncedTerrainRef = useRef(-1);
  const lastSyncedVoxelsRef = useRef(-1);

  useFrame(() => {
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
      <color attach="background" args={[isPbr ? '#8db4d8' : '#060b14']} />
      <fog attach="fog" args={[isPbr ? '#b8d2ea' : '#060b14', isPbr ? 24 : 18, isPbr ? 68 : 36]} />

      {/* Photorealistic Atmospheric Sky Dome (Rayleigh + Mie + Drifting Clouds) */}
      {isPbr && (
        <mesh material={skyShaderMat} scale={[62, 62, 62]}>
          <sphereGeometry args={[1, 32, 24]} />
        </mesh>
      )}

      {/* Photographic Golden-Daylight Rig */}
      <ambientLight intensity={isPbr ? 0.28 : 0.5} color={isPbr ? '#dbeafe' : '#cbd5e1'} />
      <hemisphereLight
        args={[isPbr ? '#a8d8ff' : '#7dd3fc', isPbr ? '#42392f' : '#1e293b', isPbr ? 0.92 : 0.65]}
      />
      <directionalLight
        position={[12, 8.2, 9.5]}
        intensity={isPbr ? 2.75 : 1.65}
        color={isPbr ? '#fff0d4' : '#f8fafc'}
        castShadow={isPbr}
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
        intensity={isPbr ? 0.52 : 0.9}
        color={isPbr ? '#93c5fd' : '#38bdf8'}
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
        <mesh>
          <boxGeometry args={[WORLD_SIZE + 0.06, 2.78, WORLD_SIZE + 0.06]} />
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
          color={isPbr ? '#384454' : '#0f172a'}
          map={isPbr ? steelTex.map : undefined}
          normalMap={isPbr ? steelTex.normalMap : undefined}
          normalScale={[0.55, 0.55]}
          roughnessMap={isPbr ? steelTex.roughnessMap : undefined}
          roughness={isPbr ? 0.9 : 0.42}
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
            color={isPbr ? '#8a7a68' : '#1e293b'}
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

      {/* Continuous Water Mesh (SWE & Gerstner): Optical GLSL Shader in PBR, Diagnostic Material otherwise */}
      {!particleMode && !config.voxelMode && (
        <>
          <mesh
            geometry={waterGeo}
            material={config.renderMode === 'pbr' ? waterShaderMat : undefined}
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
                side={THREE.DoubleSide}
              />
            )}
          </mesh>

          {/* Translucent Water Volume Cross-Section pressing against Tank Glass */}
          {!isWireframe && (
            <mesh geometry={waterSkirtGeo}>
              <meshStandardMaterial
                color={isPbr ? '#0c5c78' : '#0284c7'}
                transparent
                opacity={isPbr ? 0.54 : 0.42}
                roughness={0.12}
                metalness={0.15}
                depthWrite={false}
                side={THREE.DoubleSide}
              />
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
          <sphereGeometry args={[1, 8, 8]} />
          <meshStandardMaterial
            roughness={config.renderMode === 'pbr' ? 0.14 : 0.55}
            metalness={config.renderMode === 'pbr' ? 0.16 : 0.04}
            wireframe={isWireframe}
          />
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
              ? '#e2e8f0'
              : '#334155'
            : isRailing
              ? isPbr
                ? '#e2e8f0'
                : '#64748b'
              : isSteel
                ? isPbr
                  ? '#94a3b8'
                  : '#334155'
                : isPbr
                  ? '#f1f5f9'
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
                {/* Maritime Buoy Lower Hull */}
                <mesh>
                  <cylinderGeometry
                    args={[body.size * 0.44, body.size * 0.52, body.size * 0.72, 24]}
                  />
                  <meshStandardMaterial
                    color="#d9461f"
                    normalMap={isPbr ? steelTex.normalMap : undefined}
                    normalScale={[0.45, 0.45]}
                    roughnessMap={isPbr ? steelTex.roughnessMap : undefined}
                    roughness={isPbr ? 0.85 : 0.34}
                    metalness={0.55}
                  />
                </mesh>
                {/* Reflective White Safety Collar */}
                <mesh position={[0, body.size * 0.36, 0]}>
                  <cylinderGeometry
                    args={[body.size * 0.36, body.size * 0.44, body.size * 0.18, 24]}
                  />
                  <meshStandardMaterial
                    color="#f1f5f9"
                    normalMap={isPbr ? steelTex.normalMap : undefined}
                    normalScale={[0.3, 0.3]}
                    roughness={0.28}
                    metalness={0.25}
                  />
                </mesh>
                {/* Steel Instrument Mast */}
                <mesh position={[0, body.size * 0.68, 0]}>
                  <cylinderGeometry args={[0.028, 0.036, body.size * 0.55, 10]} />
                  <meshStandardMaterial
                    color="#cbd5e1"
                    map={isPbr ? steelTex.map : undefined}
                    normalMap={isPbr ? steelTex.normalMap : undefined}
                    roughnessMap={isPbr ? steelTex.roughnessMap : undefined}
                    roughness={0.8}
                    metalness={0.88}
                  />
                </mesh>
                {/* Navigation Beacon Light */}
                <mesh position={[0, body.size * 0.98, 0]}>
                  <sphereGeometry args={[0.065, 12, 12]} />
                  <meshStandardMaterial
                    color="#fbbf24"
                    emissive="#f59e0b"
                    emissiveIntensity={2.2}
                    toneMapped={false}
                  />
                </mesh>
              </group>
            ) : body.id === 'ice' ? (
              <mesh>
                <boxGeometry args={[body.size, body.size * 0.85, body.size]} />
                <meshStandardMaterial
                  color="#dff5ff"
                  map={isPbr ? iceTex.map : undefined}
                  normalMap={isPbr ? iceTex.normalMap : undefined}
                  normalScale={[0.9, 0.9]}
                  roughnessMap={isPbr ? iceTex.roughnessMap : undefined}
                  roughness={isPbr ? 0.9 : 0.14}
                  metalness={0.08}
                  transparent
                  opacity={0.86}
                />
              </mesh>
            ) : (
              <mesh>
                <boxGeometry args={[body.size, body.size, body.size]} />
                <meshStandardMaterial
                  color={isPbr ? '#f3dfc6' : body.color}
                  map={isPbr ? woodTex.map : undefined}
                  normalMap={isPbr ? woodTex.normalMap : undefined}
                  normalScale={[0.95, 0.95]}
                  roughnessMap={isPbr ? woodTex.roughnessMap : undefined}
                  roughness={isPbr ? 1.0 : 0.76}
                  metalness={0.04}
                />
              </mesh>
            )}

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
        makeDefault
        enabled
        mouseButtons={{
          LEFT: toolMode === 'orbit' ? THREE.MOUSE.ROTATE : undefined,
          MIDDLE: THREE.MOUSE.ROTATE,
          RIGHT: toolMode === 'orbit' ? THREE.MOUSE.PAN : undefined,
        }}
        enableDamping
        dampingFactor={0.07}
        minDistance={5}
        maxDistance={24}
        maxPolarAngle={Math.PI * 0.48}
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
  return (
    <Canvas
      ref={canvasRef}
      shadows
      dpr={1}
      resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}
      camera={{ position: [8.8, 7.6, 9.2], fov: 42 }}
      gl={{
        preserveDrawingBuffer: true,
        antialias: true,
        stencil: false,
        powerPreference: 'high-performance',
        toneMapping: THREE.ACESFilmicToneMapping,
        toneMappingExposure: 1.05,
      }}
      onContextMenu={(e) => e.preventDefault()}
      style={{ width: '100%', height: '100%' }}
      className="block"
    >
      <WaterLabScene {...sceneProps} />
    </Canvas>
  );
});
