import type { GpuBenchmarkPoint } from '../types';

// Real WebGL2 GPGPU Ping-Pong Shallow Water Equations (Mei et al. 2007)
// Measures actual GPU fragment-shader step time via gl.finish() and exact VRAM texture allocation.

const VERT_SRC = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// Pass 1: Compute mass-conserving outgoing pipe fluxes (fL, fR, fT, fB)
const FLUX_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uState; // (terrain, water, vx, vz)
uniform sampler2D uFlux;  // (fL, fR, fT, fB)
uniform vec2 uTexel;
uniform float uDt;
uniform float uDx;
uniform float uG;
out vec4 outFlux;
void main() {
  vec4 c = texture(uState, vUv);
  vec4 f = texture(uFlux, vUv);
  float H = c.r + c.g;
  float area = uDx * uDx;
  float factor = (uDt * area * uG) / uDx;
  float damp = exp(-0.02 * 108.0 * uDt);

  vec4 cL = texture(uState, vUv - vec2(uTexel.x, 0.0));
  vec4 cR = texture(uState, vUv + vec2(uTexel.x, 0.0));
  vec4 cT = texture(uState, vUv - vec2(0.0, uTexel.y));
  vec4 cB = texture(uState, vUv + vec2(0.0, uTexel.y));

  float fL = vUv.x > uTexel.x ? max(0.0, f.x * damp + factor * (H - (cL.r + cL.g))) : 0.0;
  float fR = vUv.x < 1.0 - uTexel.x ? max(0.0, f.y * damp + factor * (H - (cR.r + cR.g))) : 0.0;
  float fT = vUv.y > uTexel.y ? max(0.0, f.z * damp + factor * (H - (cT.r + cT.g))) : 0.0;
  float fB = vUv.y < 1.0 - uTexel.y ? max(0.0, f.w * damp + factor * (H - (cB.r + cB.g))) : 0.0;

  float sumF = fL + fR + fT + fB;
  if (sumF > 1e-6) {
    float k = min(1.0, (c.g * area) / (uDt * sumF));
    fL *= k; fR *= k; fT *= k; fB *= k;
  }
  outFlux = vec4(fL, fR, fT, fB);
}
`;

// Pass 2: Integrate water height h and velocity (vx, vz) from fluxes
const HEIGHT_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uState;
uniform sampler2D uFlux;
uniform vec2 uTexel;
uniform float uDt;
uniform float uDx;
out vec4 outState;
void main() {
  vec4 c = texture(uState, vUv);
  vec4 f = texture(uFlux, vUv);
  float inL = vUv.x > uTexel.x ? texture(uFlux, vUv - vec2(uTexel.x, 0.0)).y : 0.0;
  float inR = vUv.x < 1.0 - uTexel.x ? texture(uFlux, vUv + vec2(uTexel.x, 0.0)).x : 0.0;
  float inT = vUv.y > uTexel.y ? texture(uFlux, vUv - vec2(0.0, uTexel.y)).w : 0.0;
  float inB = vUv.y < 1.0 - uTexel.y ? texture(uFlux, vUv + vec2(0.0, uTexel.y)).z : 0.0;
  float outSum = f.x + f.y + f.z + f.w;
  float area = uDx * uDx;
  float hNew = max(0.0, c.g + (uDt * (inL + inR + inT + inB - outSum)) / area);
  float hAvg = max(0.05, 0.5 * (c.g + hNew));
  float vx = clamp(0.5 * (inL - f.x + f.y - inR) / (uDx * hAvg), -10.0, 10.0);
  float vz = clamp(0.5 * (inT - f.z + f.w - inB) / (uDx * hAvg), -10.0, 10.0);
  outState = vec4(c.r, hNew, vx, vz);
}
`;

function compileProgram(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
): WebGLProgram | null {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  if (!vs || !fs) return null;
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) return null;
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) return null;
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
  return prog;
}

export function runWebGL2GpuSweBenchmark(): {
  supported: boolean;
  formatNote: string;
  points: GpuBenchmarkPoint[];
} {
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      return {
        supported: false,
        formatNote: 'WebGL2 nicht verfügbar',
        points: [],
      };
    }

    const extFloat = gl.getExtension('EXT_color_buffer_float');
    const extHalf = gl.getExtension('EXT_color_buffer_half_float');
    if (!extFloat && !extHalf) {
      return {
        supported: false,
        formatNote: 'Keine Float-FBO-Erweiterung (EXT_color_buffer_float)',
        points: [],
      };
    }

    const use32F = Boolean(extFloat);
    const internalFormat = use32F ? gl.RGBA32F : gl.RGBA16F;
    const texType = use32F ? gl.FLOAT : gl.HALF_FLOAT;
    const bytesPerChannel = use32F ? 4 : 2;
    const formatLabel = use32F ? 'RGBA32F' : 'RGBA16F';

    const fluxProg = compileProgram(gl, VERT_SRC, FLUX_FRAG_SRC);
    const heightProg = compileProgram(gl, VERT_SRC, HEIGHT_FRAG_SRC);
    if (!fluxProg || !heightProg) {
      return {
        supported: false,
        formatNote: 'GLSL-Shader-Kompilierung fehlgeschlagen',
        points: [],
      };
    }

    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );

    const createTex = (size: number, data: Float32Array | null) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        internalFormat,
        size,
        size,
        0,
        gl.RGBA,
        use32F ? gl.FLOAT : texType,
        use32F ? data : null,
      );
      return tex;
    };

    const points: GpuBenchmarkPoint[] = [];
    const sizes = [128, 256, 512];

    for (const sz of sizes) {
      const initState = new Float32Array(sz * sz * 4);
      for (let z = 0; z < sz; z++) {
        for (let x = 0; x < sz; x++) {
          const i4 = (z * sz + x) * 4;
          initState[i4] = 0.2;
          initState[i4 + 1] = x < sz * 0.35 ? 1.5 : 0.25;
        }
      }

      const stateA = createTex(sz, initState);
      const stateB = createTex(sz, null);
      const fluxA = createTex(sz, null);
      const fluxB = createTex(sz, null);

      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fluxB, 0);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        gl.deleteTexture(stateA);
        gl.deleteTexture(stateB);
        gl.deleteTexture(fluxA);
        gl.deleteTexture(fluxB);
        gl.deleteFramebuffer(fbo);
        continue;
      }

      gl.viewport(0, 0, sz, sz);
      const warmupSteps = 3;
      const steps = 32;
      const dt = 1 / 60;
      const dx = 10 / sz;

      let curState = stateA;
      let nxtState = stateB;
      let curFlux = fluxA;
      let nxtFlux = fluxB;

      const runOneStep = () => {
        // Pass 1: Flux
        gl.useProgram(fluxProg);
        const posLoc1 = gl.getAttribLocation(fluxProg, 'aPos');
        gl.enableVertexAttribArray(posLoc1);
        gl.vertexAttribPointer(posLoc1, 2, gl.FLOAT, false, 0, 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, curState);
        gl.uniform1i(gl.getUniformLocation(fluxProg, 'uState'), 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, curFlux);
        gl.uniform1i(gl.getUniformLocation(fluxProg, 'uFlux'), 1);
        gl.uniform2f(gl.getUniformLocation(fluxProg, 'uTexel'), 1 / sz, 1 / sz);
        gl.uniform1f(gl.getUniformLocation(fluxProg, 'uDt'), dt);
        gl.uniform1f(gl.getUniformLocation(fluxProg, 'uDx'), dx);
        gl.uniform1f(gl.getUniformLocation(fluxProg, 'uG'), 9.81);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, nxtFlux, 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        // Pass 2: Height
        gl.useProgram(heightProg);
        const posLoc2 = gl.getAttribLocation(heightProg, 'aPos');
        gl.enableVertexAttribArray(posLoc2);
        gl.vertexAttribPointer(posLoc2, 2, gl.FLOAT, false, 0, 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, curState);
        gl.uniform1i(gl.getUniformLocation(heightProg, 'uState'), 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, nxtFlux);
        gl.uniform1i(gl.getUniformLocation(heightProg, 'uFlux'), 1);
        gl.uniform2f(gl.getUniformLocation(heightProg, 'uTexel'), 1 / sz, 1 / sz);
        gl.uniform1f(gl.getUniformLocation(heightProg, 'uDt'), dt);
        gl.uniform1f(gl.getUniformLocation(heightProg, 'uDx'), dx);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, nxtState, 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        const tmpS = curState;
        curState = nxtState;
        nxtState = tmpS;
        const tmpF = curFlux;
        curFlux = nxtFlux;
        nxtFlux = tmpF;
      };

      // Untimed warm-up to exclude first-draw pipeline compilation
      for (let w = 0; w < warmupSteps; w++) runOneStep();
      gl.finish();

      // Timed GPU+CPU round-trip measurement (gl.finish)
      const t0 = performance.now();
      for (let s = 0; s < steps; s++) runOneStep();
      gl.finish();
      const elapsedMs = performance.now() - t0;
      const avgMs = elapsedMs / steps;

      // Exact texture VRAM payload: 4 ping-pong textures * sz * sz * 4 RGBA * bytesPerChannel
      const vramBytes = 4 * sz * sz * 4 * bytesPerChannel;
      points.push({
        label: `GPU SWE ${sz}×${sz}`,
        gridSize: sz,
        activeCells: sz * sz,
        measuredStepMs: avgMs,
        measuredVramKb: Math.round(vramBytes / 1024),
        textureFormat: formatLabel,
        fits60Hz: avgMs <= 16.6,
        fits30Hz: avgMs <= 33.3,
      });

      gl.deleteTexture(stateA);
      gl.deleteTexture(stateB);
      gl.deleteTexture(fluxA);
      gl.deleteTexture(fluxB);
      gl.deleteFramebuffer(fbo);
    }

    gl.deleteBuffer(quadBuf);
    gl.deleteProgram(fluxProg);
    gl.deleteProgram(heightProg);

    return {
      supported: points.length > 0,
      formatNote: `WebGL2 GPGPU (${formatLabel}, 4 Texturen, Warm-up + gl.finish() Round-Trip)`,
      points,
    };
  } catch {
    return {
      supported: false,
      formatNote: 'WebGL2 GPGPU-Test auf diesem Gerät nicht verfügbar',
      points: [],
    };
  }
}
