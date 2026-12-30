// TinyAqua Physically-Based WebGPU WGSL Shader Suite
// Pure rendering shaders — read-only access to simulation state, zero physics modification.
// Uses textureLoad + manual bilinear filtering on rgba32float sim fields so it runs on every
// WebGPU adapter without requiring the optional `float32-filterable` feature.

export const FRAME_UNIFORMS_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  cameraPosTime: vec4<f32>,    // xyz = cameraPos, w = simTime
  sunDirIntensity: vec4<f32>,  // xyz = normalize(sunDir), w = sunIntensity
  viewportSim: vec4<f32>,      // x = width, y = height, z = simGridN, w = worldSize
  envParams: vec4<f32>,        // x = temperatureC, y = windSpeed, z = windAngleRad, w = renderMode (0..5)
  flagsA: vec4<f32>,           // x = enableSsr, y = enableGtao, z = enablePcss, w = enableCaustics
  flagsB: vec4<f32>,           // x = enableVolFog, y = enableBloom, z = enableTaa, w = toneMap (0=AgX, 1=ACES)
  jitterExposure: vec4<f32>,   // x = jitterX, y = jitterY, z = exposure, w = cameraMoved
};
`;

export const COMMON_MATH_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;

fn hash21(p_in: vec2<f32>) -> f32 {
  var p = fract(p_in * vec2<f32>(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

fn vnoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm3(p_in: vec2<f32>) -> f32 {
  var p = p_in;
  var v = 0.0;
  var a = 0.5;
  let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
  for (var i = 0; i < 3; i = i + 1) {
    v += a * vnoise(p);
    p = rot * p * 2.03 + vec2<f32>(17.1, 31.7);
    a *= 0.5;
  }
  return v;
}

// Physical Rayleigh + Mie HDRI sky probe (parallax-corrected reflection fallback & sky dome)
fn sampleAtmosphericSky(dir_in: vec3<f32>, sunDir: vec3<f32>, time: f32, withClouds: bool) -> vec3<f32> {
  let d = normalize(dir_in);
  let up = clamp(d.y, 0.0, 1.0);
  let horizon = pow(1.0 - up, 3.6);

  // Natural physical daylight sky (linear HDR, no neon saturation)
  let zenithCol = vec3<f32>(0.085, 0.24, 0.56);
  let midSkyCol = vec3<f32>(0.28, 0.51, 0.78);
  let horizonCol = vec3<f32>(0.76, 0.83, 0.90);

  var sky = mix(midSkyCol, zenithCol, pow(up, 0.58));
  sky = mix(sky, horizonCol, horizon);

  let sunDot = max(dot(d, sunDir), 0.0);
  let warmHaze = vec3<f32>(1.0, 0.86, 0.68);
  let sunCol = vec3<f32>(1.0, 0.94, 0.84);
  sky += warmHaze * pow(sunDot, 5.0) * 0.22 * (0.45 + 0.55 * horizon);
  sky += sunCol * pow(sunDot, 96.0) * 1.15;
  sky += sunCol * smoothstep(0.9988, 0.9997, sunDot) * 6.5;

  if (withClouds && d.y > 0.025) {
    let cloudUv = (d.xz / (d.y + 0.22)) * 1.05 + vec2<f32>(time * 0.008, time * 0.003);
    let c = fbm3(cloudUv * 1.35);
    let cloudMask = smoothstep(0.47, 0.78, c) * smoothstep(0.025, 0.20, d.y);
    let cloudShadow = vec3<f32>(0.58, 0.66, 0.76);
    let cloudLit = mix(vec3<f32>(0.96, 0.95, 0.93), vec3<f32>(1.0, 0.92, 0.80), pow(sunDot, 2.5));
    let cloudCol = mix(cloudShadow, cloudLit, smoothstep(0.42, 0.76, c) * 0.75 + 0.25 * pow(sunDot, 1.5));
    sky = mix(sky, cloudCol, cloudMask * 0.75);
  } else if (d.y <= 0.025) {
    sky = mix(horizonCol * 0.72, vec3<f32>(0.12, 0.16, 0.21), clamp(-d.y * 4.5, 0.0, 1.0));
  }
  return sky;
}

// Cook-Torrance GGX Microfacet BRDF
fn distributionGGX(NdotH: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 1e-6);
}

fn geometrySchlickGGX(NdotV: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) * 0.125;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

fn geometrySmith(NdotV: f32, NdotL: f32, roughness: f32) -> f32 {
  return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

fn fresnelSchlick(cosTheta: f32, F0: vec3<f32>) -> vec3<f32> {
  return F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn cookTorranceDirect(
  N: vec3<f32>,
  V: vec3<f32>,
  L: vec3<f32>,
  albedo: vec3<f32>,
  roughness: f32,
  metallic: f32,
  lightRadiance: vec3<f32>,
) -> vec3<f32> {
  let NdotL = max(dot(N, L), 0.0);
  let NdotV = max(dot(N, V), 1e-4);
  if (NdotL <= 0.0) { return vec3<f32>(0.0); }
  let H = normalize(V + L);
  let NdotH = max(dot(N, H), 0.0);
  let HdotV = max(dot(H, V), 0.0);

  let F0 = mix(vec3<f32>(0.04), albedo, metallic);
  let D = distributionGGX(NdotH, max(roughness, 0.04));
  let G = geometrySmith(NdotV, NdotL, max(roughness, 0.04));
  let F = fresnelSchlick(HdotV, F0);

  let spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
  return (kD * albedo / PI + spec) * lightRadiance * NdotL;
}

// Manual bilinear sample on rgba32float simulation texture (universal WebGPU compatibility)
fn sampleSimBilinear(tex: texture_2d<f32>, uv_in: vec2<f32>, gridN: f32) -> vec4<f32> {
  let uv = clamp(uv_in, vec2<f32>(0.0), vec2<f32>(1.0));
  let f = uv * (gridN - 1.0);
  let i0 = vec2<i32>(floor(f));
  let maxI = i32(gridN) - 1;
  let i1 = min(i0 + vec2<i32>(1, 1), vec2<i32>(maxI, maxI));
  let t = fract(f);
  let c00 = textureLoad(tex, i0, 0);
  let c10 = textureLoad(tex, vec2<i32>(i1.x, i0.y), 0);
  let c01 = textureLoad(tex, vec2<i32>(i0.x, i1.y), 0);
  let c11 = textureLoad(tex, i1, 0);
  return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

// PCSS (Percentage-Closer Soft Shadows) with blocker search + 12-tap Vogel disk PCF
fn sampleShadowPCSS(
  shadowTex: texture_depth_2d,
  worldPos: vec3<f32>,
  lightViewProj: mat4x4<f32>,
  enablePcss: f32,
) -> f32 {
  let lp = lightViewProj * vec4<f32>(worldPos, 1.0);
  let ndc = lp.xyz / max(lp.w, 1e-5);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z < 0.0 || ndc.z > 1.0) {
    return 1.0;
  }
  let dim = vec2<f32>(textureDimensions(shadowTex));
  let maxCoord = vec2<i32>(dim) - vec2<i32>(1);
  let bias = 0.0022;
  let receiverZ = ndc.z - bias;

  if (enablePcss < 0.5) {
    let coord = clamp(vec2<i32>(uv * dim), vec2<i32>(0), maxCoord);
    let d = textureLoad(shadowTex, coord, 0);
    return select(0.25, 1.0, receiverZ <= d);
  }

  // Step 1: Blocker search (8 taps)
  var blockerSum = 0.0;
  var blockerCount = 0.0;
  let searchRadius = 6.0 / dim.x;
  for (var i = 0; i < 8; i = i + 1) {
    let angle = f32(i) * 2.3999632 + hash21(worldPos.xz * 7.1) * 6.2831;
    let r = sqrt((f32(i) + 0.5) / 8.0) * searchRadius;
    let sc = clamp(vec2<i32>((uv + vec2<f32>(cos(angle), sin(angle)) * r) * dim), vec2<i32>(0), maxCoord);
    let sd = textureLoad(shadowTex, sc, 0);
    if (sd < receiverZ) {
      blockerSum += sd;
      blockerCount += 1.0;
    }
  }
  if (blockerCount < 0.5) {
    return 1.0;
  }
  let avgBlocker = blockerSum / blockerCount;
  let penumbra = clamp((receiverZ - avgBlocker) * 42.0, 1.2, 7.0) / dim.x;

  // Step 2: 12-tap Vogel disk PCF
  var lit = 0.0;
  for (var i = 0; i < 12; i = i + 1) {
    let angle = f32(i) * 2.3999632 + hash21(worldPos.xz * 13.7) * 6.2831;
    let r = sqrt((f32(i) + 0.5) / 12.0) * penumbra;
    let sc = clamp(vec2<i32>((uv + vec2<f32>(cos(angle), sin(angle)) * r) * dim), vec2<i32>(0), maxCoord);
    let sd = textureLoad(shadowTex, sc, 0);
    lit += select(0.0, 1.0, receiverZ <= sd);
  }
  return mix(0.22, 1.0, lit / 12.0);
}
`;

export const SHADOW_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VertexIn {
  @location(0) pos: vec3<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> @builtin(position) vec4<f32> {
  return u.lightViewProj * vec4<f32>(v.pos, 1.0);
}

struct InstVertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) instPosScale: vec4<f32>, // xyz = center, w = uniformScale (or scaleX)
  @location(3) instScaleYZKind: vec4<f32>, // x = scaleY, y = scaleZ, z = kind, w = unused
};

@vertex
fn vs_instanced(v: InstVertexIn) -> @builtin(position) vec4<f32> {
  let sx = v.instPosScale.w;
  let sy = select(sx, v.instScaleYZKind.x, v.instScaleYZKind.x > 0.0);
  let sz = select(sx, v.instScaleYZKind.y, v.instScaleYZKind.y > 0.0);
  let wp = v.instPosScale.xyz + v.pos * vec3<f32>(sx, sy, sz);
  return u.lightViewProj * vec4<f32>(wp, 1.0);
}
`;

export const SKY_FLOOR_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}
${COMMON_MATH_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = pts[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.99999, 1.0);
  out.uv = p * 0.5 + 0.5;
  return out;
}

struct FragOut {
  @location(0) color: vec4<f32>,
  @location(1) normalRough: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FragOut {
  let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let farClip = u.invViewProj * vec4<f32>(ndc, 1.0, 1.0);
  let farWorld = farClip.xyz / max(farClip.w, 1e-5);
  let rayDir = normalize(farWorld - u.cameraPosTime.xyz);
  let skyCol = sampleAtmosphericSky(rayDir, normalize(u.sunDirIntensity.xyz), u.cameraPosTime.w, true);
  var out: FragOut;
  out.color = vec4<f32>(skyCol, 1.0);
  out.normalRough = vec4<f32>(0.0, 1.0, 0.0, 1.0);
  return out;
}
`;

export const TERRAIN_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}
${COMMON_MATH_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var simField0: texture_2d<f32>; // (terrain, waterDepth, velX, velZ)
@group(0) @binding(2) var simField1: texture_2d<f32>; // (vorticity, sediment, ice, wetness)
@group(0) @binding(3) var shadowTex: texture_depth_2d;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNorm: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VsOut {
  var out: VsOut;
  out.worldPos = v.pos;
  out.worldNorm = normalize(v.norm);
  out.uv = v.uv;
  var clip = u.viewProj * vec4<f32>(v.pos, 1.0);
  clip.x += u.jitterExposure.x * clip.w;
  clip.y += u.jitterExposure.y * clip.w;
  out.clipPos = clip;
  return out;
}

struct FragOut {
  @location(0) color: vec4<f32>,
  @location(1) normalRough: vec4<f32>,
};

// Real refracted caustics computed from live water surface height & curvature
fn computeWaterCaustics(uv: vec2<f32>, waterDepth: f32, time: f32, gridN: f32) -> f32 {
  if (waterDepth < 0.015) { return 0.0; }
  let eps = 1.0 / max(gridN, 16.0);
  let hC = sampleSimBilinear(simField0, uv, gridN).y;
  let hL = sampleSimBilinear(simField0, uv - vec2<f32>(eps, 0.0), gridN).y;
  let hR = sampleSimBilinear(simField0, uv + vec2<f32>(eps, 0.0), gridN).y;
  let hT = sampleSimBilinear(simField0, uv - vec2<f32>(0.0, eps), gridN).y;
  let hB = sampleSimBilinear(simField0, uv + vec2<f32>(0.0, eps), gridN).y;
  // Focusing from positive concavity (Laplacian) of real wave surface
  let lap = -(hL + hR + hT + hB - 4.0 * hC);
  let macroFocus = clamp(lap * 14.0, 0.0, 1.6);

  // Fine capillary caustic interference pattern advected by wave field
  let p1 = uv * 28.0 + vec2<f32>(time * 0.45, -time * 0.32);
  let p2 = uv * 36.0 + vec2<f32>(-time * 0.38, time * 0.51);
  let c1 = abs(vnoise(p1) - 0.5);
  let c2 = abs(vnoise(p2) - 0.5);
  let web = pow(clamp(1.0 - min(c1, c2) * 3.8, 0.0, 1.0), 3.2);

  let depthFade = smoothstep(0.015, 0.14, waterDepth) * exp(-waterDepth * 0.65);
  return (web * 0.72 + macroFocus * 0.55) * depthFade;
}

@fragment
fn fs_main(in: VsOut) -> FragOut {
  let gridN = u.viewportSim.z;
  let sim0 = sampleSimBilinear(simField0, in.uv, gridN);
  let sim1 = sampleSimBilinear(simField1, in.uv, gridN);
  let waterDepth = sim0.y;
  let sediment = sim1.y;
  let ice = sim1.z;
  let wetness = clamp(sim1.w + smoothstep(0.0, 0.05, waterDepth), 0.0, 1.0);

  let V = normalize(u.cameraPosTime.xyz - in.worldPos);
  let L = normalize(u.sunDirIntensity.xyz);
  let geomN = normalize(in.worldNorm);

  // Parallax Occlusion Mapping (POM) micro-relief on terrain bed/rock
  let tangentView = V.xz / max(abs(V.y), 0.35);
  var pomUv = in.worldPos.xz * 1.45;
  let hPom = fbm3(pomUv);
  pomUv -= tangentView * (0.5 - hPom) * 0.032;

  // Procedural micro-normal from POM height field
  let e = 0.025;
  let h0 = fbm3(pomUv);
  let hx = fbm3(pomUv + vec2<f32>(e, 0.0));
  let hz = fbm3(pomUv + vec2<f32>(0.0, e));
  let microN = normalize(vec3<f32>((h0 - hx) * 1.6, 1.0, (h0 - hz) * 1.6));
  let N = normalize(geomN + vec3<f32>(microN.x, 0.0, microN.z) * 0.32);

  // Natural geological riverbed / shoreline / wet gravel / rock strata albedo
  let slope = 1.0 - clamp(geomN.y, 0.0, 1.0);
  let gravelCol = mix(vec3<f32>(0.34, 0.31, 0.26), vec3<f32>(0.48, 0.43, 0.35), h0);
  let rockCol = mix(vec3<f32>(0.24, 0.25, 0.27), vec3<f32>(0.36, 0.35, 0.33), fbm3(pomUv * 2.1));
  let sedCol = vec3<f32>(0.46, 0.39, 0.28);

  var albedo = mix(gravelCol, rockCol, smoothstep(0.18, 0.55, slope));
  albedo = mix(albedo, sedCol, clamp(sediment * 3.0, 0.0, 0.65));

  // Wetness darkening (physical total internal reflection inside porous wet stone/sand)
  albedo *= mix(1.0, 0.52, wetness);
  var roughness = mix(0.84, 0.26, wetness);

  // Frost/ice coating on cold shoreline
  if (ice > 0.02) {
    let frost = clamp(ice * 3.0, 0.0, 0.8);
    albedo = mix(albedo, vec3<f32>(0.76, 0.85, 0.92), frost);
    roughness = mix(roughness, 0.22, frost);
  }

  // Scientific Erosion Mode override
  let renderMode = i32(round(u.envParams.w));
  if (renderMode == 4) {
    albedo = mix(vec3<f32>(0.18, 0.24, 0.34), vec3<f32>(0.85, 0.52, 0.16), clamp(sediment * 4.5, 0.0, 1.0));
    roughness = 0.7;
  }

  let shadow = sampleShadowPCSS(shadowTex, in.worldPos, u.lightViewProj, u.flagsA.z);
  let sunRad = vec3<f32>(1.0, 0.95, 0.87) * u.sunDirIntensity.w * shadow;

  // Underwater Beer-Lambert sunlight attenuation + animated caustics
  var underwaterTint = vec3<f32>(1.0);
  var causticBoost = 0.0;
  if (waterDepth > 0.008) {
    let sigmaA = vec3<f32>(0.45, 0.14, 0.065) + sediment * vec3<f32>(0.55, 0.42, 0.28);
    underwaterTint = exp(-sigmaA * waterDepth * 1.15);
    if (u.flagsA.w > 0.5 && renderMode == 0) {
      causticBoost = computeWaterCaustics(in.uv, waterDepth, u.cameraPosTime.w, gridN) * shadow;
    }
  }

  let direct = cookTorranceDirect(N, V, L, albedo, roughness, 0.02, sunRad * underwaterTint);

  // Hemispherical sky IBL ambient
  let skyAmb = sampleAtmosphericSky(N, L, u.cameraPosTime.w, false);
  let groundAmb = vec3<f32>(0.14, 0.13, 0.12);
  let ibl = mix(groundAmb, skyAmb, N.y * 0.5 + 0.5) * albedo * 0.34 * underwaterTint;

  // Caustics energy projected onto submerged bed
  let causticCol = vec3<f32>(0.92, 0.97, 1.0) * albedo * causticBoost * 1.35 * underwaterTint;

  var col = direct + ibl + causticCol;

  // Subtle wet-stone clearcoat sheen on shoreline
  if (wetness > 0.2 && waterDepth < 0.02) {
    let H = normalize(V + L);
    let coat = pow(max(dot(N, H), 0.0), 64.0) * 0.28 * shadow * wetness;
    col += vec3<f32>(1.0, 0.96, 0.90) * coat;
  }

  var out: FragOut;
  out.color = vec4<f32>(col, 1.0);
  out.normalRough = vec4<f32>(N * 0.5 + 0.5, roughness);
  return out;
}
`;

export const SOLID_INSTANCED_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}
${COMMON_MATH_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var shadowTex: texture_depth_2d;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) instPosScale: vec4<f32>,    // xyz = center, w = scaleX
  @location(3) instScaleYZKind: vec4<f32>, // x = scaleY, y = scaleZ, z = roughness, w = metallic
  @location(4) instColor: vec4<f32>,       // rgb = albedo, a = emissive
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNorm: vec3<f32>,
  @location(2) albedo: vec3<f32>,
  @location(3) matParams: vec3<f32>, // x = roughness, y = metallic, z = emissive
};

@vertex
fn vs_main(v: VertexIn) -> VsOut {
  let sx = v.instPosScale.w;
  let sy = select(sx, v.instScaleYZKind.x, v.instScaleYZKind.x > 0.0);
  let sz = select(sx, v.instScaleYZKind.y, v.instScaleYZKind.y > 0.0);
  let wp = v.instPosScale.xyz + v.pos * vec3<f32>(sx, sy, sz);

  var out: VsOut;
  out.worldPos = wp;
  out.worldNorm = normalize(v.norm / max(vec3<f32>(sx, sy, sz), vec3<f32>(1e-4)));
  out.albedo = v.instColor.rgb;
  out.matParams = vec3<f32>(v.instScaleYZKind.z, v.instScaleYZKind.w, v.instColor.a);
  var clip = u.viewProj * vec4<f32>(wp, 1.0);
  clip.x += u.jitterExposure.x * clip.w;
  clip.y += u.jitterExposure.y * clip.w;
  out.clipPos = clip;
  return out;
}

struct FragOut {
  @location(0) color: vec4<f32>,
  @location(1) normalRough: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FragOut {
  let N = normalize(in.worldNorm);
  let V = normalize(u.cameraPosTime.xyz - in.worldPos);
  let L = normalize(u.sunDirIntensity.xyz);
  let roughness = clamp(in.matParams.x, 0.06, 0.96);
  let metallic = clamp(in.matParams.y, 0.0, 1.0);

  // Subtle surface grain on concrete/stone obstacles
  let grain = vnoise(in.worldPos.xz * 4.5 + in.worldPos.y * 3.1);
  let albedo = in.albedo * (0.92 + 0.14 * grain);

  let shadow = sampleShadowPCSS(shadowTex, in.worldPos, u.lightViewProj, u.flagsA.z);
  let sunRad = vec3<f32>(1.0, 0.95, 0.87) * u.sunDirIntensity.w * shadow;
  let direct = cookTorranceDirect(N, V, L, albedo, roughness, metallic, sunRad);

  let R = reflect(-V, N);
  let envRefl = sampleAtmosphericSky(R, L, u.cameraPosTime.w, false);
  let F = fresnelSchlick(max(dot(N, V), 0.0), mix(vec3<f32>(0.04), albedo, metallic));
  let skyDiff = sampleAtmosphericSky(N, L, u.cameraPosTime.w, false) * albedo * (1.0 - metallic) * 0.30;
  let specEnv = envRefl * F * (1.0 - roughness * 0.72) * 0.55;
  let emissive = albedo * in.matParams.z;

  var out: FragOut;
  out.color = vec4<f32>(direct + skyDiff + specEnv + emissive, 1.0);
  out.normalRough = vec4<f32>(N * 0.5 + 0.5, roughness);
  return out;
}
`;

export const GTAO_SSGI_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}
${COMMON_MATH_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var sceneColorTex: texture_2d<f32>;
@group(0) @binding(2) var sceneNormTex: texture_2d<f32>;
@group(0) @binding(3) var sceneDepthTex: texture_depth_2d;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = pts[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn reconstructWorldPos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let wp = u.invViewProj * vec4<f32>(ndc, depth, 1.0);
  return wp.xyz / max(wp.w, 1e-5);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let dim = vec2<f32>(textureDimensions(sceneColorTex));
  let maxC = vec2<i32>(dim) - vec2<i32>(1);
  let coord = clamp(vec2<i32>(in.uv * dim), vec2<i32>(0), maxC);
  let baseCol = textureLoad(sceneColorTex, coord, 0).rgb;
  let depth = textureLoad(sceneDepthTex, coord, 0);

  // Skip sky or when GTAO is disabled
  if (depth >= 0.9995 || u.flagsA.y < 0.5) {
    return vec4<f32>(baseCol, 1.0);
  }

  let worldPos = reconstructWorldPos(in.uv, depth);
  let N = normalize(textureLoad(sceneNormTex, coord, 0).rgb * 2.0 - 1.0);

  // Horizon-based GTAO + subtle 1-bounce SSGI diffuse indirect (8 radial samples)
  var occ = 0.0;
  var bounce = vec3<f32>(0.0);
  let rotBase = hash21(vec2<f32>(coord)) * 6.28318;
  let radiusPx = clamp(24.0 / max(length(worldPos - u.cameraPosTime.xyz), 2.0), 4.0, 26.0);

  for (var i = 0; i < 8; i = i + 1) {
    let ang = rotBase + f32(i) * (6.28318 / 8.0);
    let stepR = radiusPx * (0.45 + 0.55 * fract(f32(i) * 0.6180339));
    let off = vec2<f32>(cos(ang), sin(ang)) * stepR;
    let sc = clamp(coord + vec2<i32>(off), vec2<i32>(0), maxC);
    let sd = textureLoad(sceneDepthTex, sc, 0);
    if (sd >= 0.9995) { continue; }
    let sUv = (vec2<f32>(sc) + 0.5) / dim;
    let sPos = reconstructWorldPos(sUv, sd);
    let diff = sPos - worldPos;
    let dist = length(diff);
    if (dist > 0.01 && dist < 1.35) {
      let dir = diff / dist;
      let horizonCos = max(dot(N, dir) - 0.08, 0.0);
      let atten = 1.0 - smoothstep(0.15, 1.35, dist);
      occ += horizonCos * atten;
      // Subtle single-bounce SSGI indirect radiance
      let sCol = textureLoad(sceneColorTex, sc, 0).rgb;
      bounce += sCol * horizonCos * atten;
    }
  }

  let ao = clamp(1.0 - (occ / 8.0) * 1.15, 0.42, 1.0);
  let ssgi = (bounce / 8.0) * 0.14;
  return vec4<f32>(baseCol * ao + ssgi, 1.0);
}
`;

export const WATER_SURFACE_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}
${COMMON_MATH_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var sceneLitTex: texture_2d<f32>;
@group(0) @binding(2) var sceneDepthTex: texture_depth_2d;
@group(0) @binding(3) var simField0: texture_2d<f32>; // (terrain, waterDepth, velX, velZ)
@group(0) @binding(4) var simField1: texture_2d<f32>; // (vorticity, sediment, ice, wetness)
@group(0) @binding(5) var shadowTex: texture_depth_2d;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNorm: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VsOut {
  var out: VsOut;
  out.worldPos = v.pos;
  out.worldNorm = normalize(v.norm);
  out.uv = v.uv;
  var clip = u.viewProj * vec4<f32>(v.pos, 1.0);
  clip.x += u.jitterExposure.x * clip.w;
  clip.y += u.jitterExposure.y * clip.w;
  out.clipPos = clip;
  return out;
}

fn worldToScreen(wp: vec3<f32>) -> vec3<f32> {
  let clip = u.viewProj * vec4<f32>(wp, 1.0);
  let ndc = clip.xyz / max(clip.w, 1e-5);
  return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

fn sampleSceneColorClamped(uv: vec2<f32>, dim: vec2<f32>) -> vec3<f32> {
  let maxC = vec2<i32>(dim) - vec2<i32>(1);
  let c = clamp(vec2<i32>(uv * dim), vec2<i32>(0), maxC);
  return textureLoad(sceneLitTex, c, 0).rgb;
}

// Screen-Space Reflection (SSR) ray march against opaque sceneDepth, with clean fallback mask
fn traceSSR(worldPos: vec3<f32>, reflDir: vec3<f32>, dim: vec2<f32>) -> vec4<f32> {
  let maxC = vec2<i32>(dim) - vec2<i32>(1);
  var stepLen = 0.22;
  for (var i = 1; i <= 16; i = i + 1) {
    let samplePos = worldPos + reflDir * (stepLen * f32(i));
    let scr = worldToScreen(samplePos);
    if (scr.x < 0.02 || scr.x > 0.98 || scr.y < 0.02 || scr.y > 0.98 || scr.z <= 0.0 || scr.z >= 1.0) {
      break;
    }
    let sc = clamp(vec2<i32>(scr.xy * dim), vec2<i32>(0), maxC);
    let sceneD = textureLoad(sceneDepthTex, sc, 0);
    if (sceneD < 0.999 && scr.z > sceneD && (scr.z - sceneD) < 0.018) {
      let edgeFade = smoothstep(0.02, 0.12, min(min(scr.x, 1.0 - scr.x), min(scr.y, 1.0 - scr.y)));
      let distFade = 1.0 - f32(i) / 16.0;
      let hitCol = textureLoad(sceneLitTex, sc, 0).rgb;
      return vec4<f32>(hitCol, edgeFade * distFade * 0.85);
    }
    stepLen *= 1.12;
  }
  return vec4<f32>(0.0);
}

// Advected multi-octave capillary micro-ripples (natural wind & flow alignment)
fn capillaryMicroNormal(worldXZ: vec2<f32>, vel: vec2<f32>, windDir: vec2<f32>, windSpd: f32, time: f32) -> vec3<f32> {
  let adv1 = worldXZ * 2.4 - (vel * 0.28 + windDir * (0.25 + windSpd * 0.06)) * time;
  let adv2 = worldXZ * 5.6 + (windDir.yx * vec2<f32>(-1.0, 1.0) * 0.35 - vel * 0.18) * time;
  let e = 0.04;
  let h0 = fbm3(adv1) * 0.65 + vnoise(adv2) * 0.35;
  let hx = fbm3(adv1 + vec2<f32>(e, 0.0)) * 0.65 + vnoise(adv2 + vec2<f32>(e, 0.0)) * 0.35;
  let hz = fbm3(adv1 + vec2<f32>(0.0, e)) * 0.65 + vnoise(adv2 + vec2<f32>(0.0, e)) * 0.35;
  let amp = 0.22 + clamp(windSpd * 0.025 + length(vel) * 0.08, 0.0, 0.45);
  return normalize(vec3<f32>((h0 - hx) * amp / e * 0.16, 1.0, (h0 - hz) * amp / e * 0.16));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let gridN = u.viewportSim.z;
  let sim0 = sampleSimBilinear(simField0, in.uv, gridN);
  let sim1 = sampleSimBilinear(simField1, in.uv, gridN);
  let depth = sim0.y;
  let ice = sim1.z;
  if (depth < 0.004 && ice < 0.01) {
    discard;
  }

  let vel = vec2<f32>(sim0.z, sim0.w);
  let speed = length(vel);
  let vort = abs(sim1.x);
  let sediment = sim1.y;
  let tempC = u.envParams.x;
  let windSpd = u.envParams.y;
  let windAng = u.envParams.z;
  let renderMode = i32(round(u.envParams.w));
  let time = u.cameraPosTime.w;

  let dim = vec2<f32>(textureDimensions(sceneLitTex));
  let screenUv = in.clipPos.xy / dim;

  // Scientific scalar visualization modes (crisp, readable overlays)
  if (renderMode == 2) {
    // Pressure P = rho*g*h (0..18 kPa)
    let pNorm = clamp(depth / 1.8, 0.0, 1.0);
    let col = mix(vec3<f32>(0.08, 0.32, 0.68), vec3<f32>(0.92, 0.32, 0.14), pNorm);
    return vec4<f32>(col, 0.92);
  }
  if (renderMode == 3) {
    // Velocity |v| (0..4.5 m/s)
    let vNorm = clamp(speed / 4.5, 0.0, 1.0);
    let col = mix(vec3<f32>(0.06, 0.22, 0.45), vec3<f32>(0.18, 0.88, 0.62), vNorm);
    return vec4<f32>(col, 0.92);
  }

  let V = normalize(u.cameraPosTime.xyz - in.worldPos);
  let L = normalize(u.sunDirIntensity.xyz);
  let windDir = vec2<f32>(cos(windAng), sin(windAng));

  // Combine real simulation mesh normal with advected capillary micro-ripples
  let iceFrac = clamp(ice * 4.5 + select(0.0, 0.85, tempC <= 0.0 && depth > 0.02), 0.0, 1.0);
  let microN = capillaryMicroNormal(in.worldPos.xz, vel, windDir, windSpd, time);
  let macroN = normalize(in.worldNorm);
  let N = normalize(mix(
    normalize(vec3<f32>(macroN.x + microN.x * 0.55, max(macroN.y, 0.25), macroN.z + microN.z * 0.55)),
    normalize(vec3<f32>(macroN.x * 0.45 + microN.x * 0.15, 1.0, macroN.z * 0.45 + microN.z * 0.15)),
    iceFrac
  ));

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, L), 0.0);

  // 1) True Snell Refraction + Chromatic Dispersion sampling opaque underwater sceneLit
  let refrDir = refract(-V, N, 1.0 / 1.333);
  let refrOffset = (refrDir.xz * clamp(depth, 0.02, 1.4) * 0.045) * (1.0 - iceFrac * 0.7);
  let refrUvR = clamp(screenUv + refrOffset * 0.94, vec2<f32>(0.005), vec2<f32>(0.995));
  let refrUvG = clamp(screenUv + refrOffset * 1.00, vec2<f32>(0.005), vec2<f32>(0.995));
  let refrUvB = clamp(screenUv + refrOffset * 1.06, vec2<f32>(0.005), vec2<f32>(0.995));
  let bgCol = vec3<f32>(
    sampleSceneColorClamped(refrUvR, dim).r,
    sampleSceneColorClamped(refrUvG, dim).g,
    sampleSceneColorClamped(refrUvB, dim).b
  );

  // 2) Beer-Lambert depth-dependent absorption + suspended sediment turbidity
  let opticalDepth = depth / max(NdotV, 0.28);
  let sigmaA = vec3<f32>(0.45, 0.14, 0.065) + sediment * vec3<f32>(0.55, 0.42, 0.28);
  let transmittance = exp(-sigmaA * opticalDepth);
  let deepScatterCol = mix(vec3<f32>(0.025, 0.11, 0.16), vec3<f32>(0.18, 0.17, 0.12), clamp(sediment * 2.5, 0.0, 0.8));
  var refractedCol = bgCol * transmittance + deepScatterCol * (vec3<f32>(1.0) - transmittance);

  // 3) Single-scattering Subsurface Scattering (SSS) through thin backlit wave crests
  let shadow = sampleShadowPCSS(shadowTex, in.worldPos, u.lightViewProj, u.flagsA.z);
  let backLight = pow(clamp(dot(V, -L + N * 0.42), 0.0, 1.0), 3.2);
  let crestThin = smoothstep(0.05, 0.45, depth) * (1.0 - smoothstep(0.45, 1.8, depth)) * (0.35 + 0.65 * clamp(1.0 - macroN.y, 0.0, 1.0));
  let sssCol = vec3<f32>(0.07, 0.34, 0.36) * backLight * crestThin * (0.4 + 0.6 * shadow) * u.sunDirIntensity.w;
  refractedCol += sssCol;

  // 4) Hybrid Reflections: SSR ray-march + Parallax-Corrected HDRI Sky Probe fallback
  let R = reflect(-V, N);
  var reflCol = sampleAtmosphericSky(vec3<f32>(R.x, max(R.y, 0.01), R.z), L, time, true);
  if (u.flagsA.x > 0.5 && iceFrac < 0.75) {
    let ssr = traceSSR(in.worldPos, R, dim);
    reflCol = mix(reflCol, ssr.rgb, ssr.a);
  }

  // 5) Schlick Fresnel (n_water = 1.333 -> F0 = 0.02; n_ice = 1.309 -> F0 = 0.018)
  let F0 = mix(0.02, 0.018, iceFrac);
  let fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

  // 6) Cook-Torrance GGX Microfacet Sun Glint (physical specular without mirror exaggeration)
  let H = normalize(V + L);
  let NdotH = max(dot(N, H), 0.0);
  let waterRough = mix(0.045 + clamp(windSpd * 0.008, 0.0, 0.09), 0.24, iceFrac);
  let D = distributionGGX(NdotH, waterRough);
  let G = geometrySmith(NdotV, max(NdotL, 0.001), waterRough);
  let sunGlint = vec3<f32>(1.0, 0.96, 0.88) * ((D * G * fresnel) / max(4.0 * NdotV * max(NdotL, 0.05), 0.05)) * NdotL * shadow * u.sunDirIntensity.w * 0.35;

  var surfaceCol = mix(refractedCol, reflCol, clamp(fresnel * 0.92, 0.02, 0.90)) + sunGlint;

  // 7) Water -> Ice Crystalline Phase Transition (parallax fracture lines + frost roughness)
  if (iceFrac > 0.01) {
    let crackUv = in.worldPos.xz * 2.2 - (V.xz / max(abs(V.y), 0.4)) * 0.06;
    let crack = smoothstep(0.45, 0.50, abs(vnoise(crackUv) - 0.5));
    let iceCol = mix(vec3<f32>(0.70, 0.83, 0.92), vec3<f32>(0.90, 0.95, 0.98), 1.0 - crack);
    let iceLit = iceCol * (0.38 + 0.62 * NdotL * shadow) + reflCol * fresnel * 0.65;
    surfaceCol = mix(surfaceCol, iceLit, iceFrac * 0.86);
  }

  // 8) Physically driven Foam & Whitecaps (vorticity, high speed, steep crests, shallow shoreline)
  let foamNoise = fbm3(in.worldPos.xz * 3.8 - vel * time * 0.25);
  let shoreFoam = smoothstep(0.14, 0.015, depth) * smoothstep(0.15, 0.85, speed + 0.25);
  let turbFoam = smoothstep(0.55, 2.4, vort * 0.55 + speed * 0.42) * smoothstep(0.32, 0.72, foamNoise);
  let crestFoam = smoothstep(0.12, 0.38, 1.0 - macroN.y) * smoothstep(0.35, 0.75, foamNoise);
  let foamMask = clamp((shoreFoam * 0.55 + turbFoam * 0.75 + crestFoam * 0.5) * (1.0 - iceFrac * 0.8), 0.0, 0.88);
  let foamCol = vec3<f32>(0.91, 0.93, 0.95) * (0.42 + 0.58 * NdotL * shadow);
  surfaceCol = mix(surfaceCol, foamCol, foamMask);

  // Subtle hot-water surface steam haze when T >= 86°C
  if (tempC >= 86.0) {
    let steamAmt = clamp((tempC - 86.0) / 28.0, 0.0, 0.45) * fbm3(in.worldPos.xz * 1.3 + vec2<f32>(0.0, time * 0.45));
    surfaceCol = mix(surfaceCol, vec3<f32>(0.86, 0.89, 0.92), steamAmt * 0.55);
  }

  // Smooth shoreline alpha feathering (prevents hard dry-cell stair-stepping)
  let alpha = smoothstep(0.004, 0.045, depth + ice);
  return vec4<f32>(surfaceCol, alpha);
}
`;

export const PARTICLE_BILLBOARD_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VertexIn {
  @location(0) corner: vec2<f32>,
  @location(1) instPosSize: vec4<f32>,  // xyz = worldPos, w = size
  @location(2) instColorAlpha: vec4<f32>,
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) localUv: vec2<f32>,
  @location(1) colorAlpha: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VsOut {
  let camPos = u.cameraPosTime.xyz;
  let toCam = normalize(camPos - v.instPosSize.xyz);
  let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), toCam));
  let up = cross(toCam, right);
  let wp = v.instPosSize.xyz + (right * v.corner.x + up * v.corner.y) * v.instPosSize.w;

  var out: VsOut;
  out.clipPos = u.viewProj * vec4<f32>(wp, 1.0);
  out.localUv = v.corner;
  out.colorAlpha = v.instColorAlpha;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.localUv, in.localUv);
  if (r2 > 1.0) { discard; }
  let soft = exp(-r2 * 3.4) * (1.0 - r2);
  return vec4<f32>(in.colorAlpha.rgb, in.colorAlpha.a * soft);
}
`;

export const POST_PROCESS_WGSL = /* wgsl */ `
${FRAME_UNIFORMS_WGSL}
${COMMON_MATH_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var hdrColorTex: texture_2d<f32>;
@group(0) @binding(2) var historyTex: texture_2d<f32>;
@group(0) @binding(3) var sceneDepthTex: texture_depth_2d;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = pts[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

// AgX Tone Mapping (photographic highlight desaturation, zero neon clipping)
fn agxDefaultContrastApprox(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn toneMapAgX(val_in: vec3<f32>) -> vec3<f32> {
  let agxMat = mat3x3<f32>(
    vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
  );
  let agxMatInv = mat3x3<f32>(
    vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
    vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
    vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
  );
  let minEv = -12.47393;
  let maxEv = 4.026069;
  var val = agxMat * max(val_in, vec3<f32>(1e-6));
  val = clamp(log2(val), vec3<f32>(minEv), vec3<f32>(maxEv));
  val = (val - minEv) / (maxEv - minEv);
  val = agxDefaultContrastApprox(val);
  val = agxMatInv * val;
  return clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));
}

// ACES Filmic Tone Mapping (Narkowicz fit)
fn toneMapACES(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let dim = vec2<f32>(textureDimensions(hdrColorTex));
  let maxC = vec2<i32>(dim) - vec2<i32>(1);
  let coord = clamp(vec2<i32>(in.uv * dim), vec2<i32>(0), maxC);
  var hdr = textureLoad(hdrColorTex, coord, 0).rgb;
  let depth = textureLoad(sceneDepthTex, coord, 0);
  let renderMode = i32(round(u.envParams.w));

  // Subtle physical Volumetric Fog & Aerial Perspective (distant geometry only, never obscures lab overlays)
  if (u.flagsB.x > 0.5 && depth < 0.9995 && renderMode == 0) {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let wp4 = u.invViewProj * vec4<f32>(ndc, depth, 1.0);
    let wp = wp4.xyz / max(wp4.w, 1e-5);
    let dist = length(wp - u.cameraPosTime.xyz);
    let viewDir = (wp - u.cameraPosTime.xyz) / max(dist, 1e-4);
    let sunAmt = pow(max(dot(viewDir, normalize(u.sunDirIntensity.xyz)), 0.0), 6.0);
    let fogFactor = 1.0 - exp(-max(dist - 12.0, 0.0) * 0.018);
    let fogCol = mix(vec3<f32>(0.68, 0.78, 0.87), vec3<f32>(1.0, 0.91, 0.78), sunAmt * 0.45);
    hdr = mix(hdr, fogCol, clamp(fogFactor, 0.0, 0.42));
  }

  // Thresholded subtle physical Bloom (only on bright HDR specular glints > 1.35, off in scalar modes)
  if (u.flagsB.y > 0.5 && renderMode == 0) {
    var bloom = vec3<f32>(0.0);
    let offs = array<vec2<i32>, 8>(
      vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2),
      vec2<i32>(3, 3), vec2<i32>(-3, 3), vec2<i32>(3, -3), vec2<i32>(-3, -3)
    );
    for (var i = 0; i < 8; i = i + 1) {
      let s = textureLoad(hdrColorTex, clamp(coord + offs[i], vec2<i32>(0), maxC), 0).rgb;
      let luma = dot(s, vec3<f32>(0.2126, 0.7152, 0.0722));
      bloom += max(s - vec3<f32>(1.35), vec3<f32>(0.0)) * smoothstep(1.35, 3.0, luma);
    }
    hdr += (bloom / 8.0) * 0.22;
  }

  // TAA Temporal Blend with 3x3 Neighborhood Clamping + Camera Motion Rejection
  if (u.flagsB.z > 0.5 && u.jitterExposure.w < 0.5) {
    var minC = hdr;
    var maxCol = hdr;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        let nb = textureLoad(hdrColorTex, clamp(coord + vec2<i32>(dx, dy), vec2<i32>(0), maxC), 0).rgb;
        minC = min(minC, nb);
        maxCol = max(maxCol, nb);
      }
    }
    let hist = clamp(textureLoad(historyTex, coord, 0).rgb, minC, maxCol);
    hdr = mix(hdr, hist, 0.35);
  }

  // Exposure + Tone Mapping (AgX default or ACES Filmic)
  let exposed = hdr * u.jitterExposure.z;
  var mapped = select(toneMapAgX(exposed), toneMapACES(exposed), u.flagsB.w > 0.5);

  // sRGB OETF (linear -> display sRGB)
  mapped = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(mapped, 1.0);
}
`;
