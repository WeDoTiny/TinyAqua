import { pipeline, env, RawImage } from '@huggingface/transformers';
import {
  FilesetResolver,
  HandLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';

// Mandatory sandbox configuration for Transformers.js inside SafeContentFrame
env.allowLocalModels = false;
env.useBrowserCache = true;

declare global {
  interface Window {
    cv: any;
  }
}

/* ============================================================================
 * 1. TRANSFORMERS.JS — Local Depth Anything v2 Small (Photo -> 3D Terrain)
 * ========================================================================== */

const DEPTH_MODEL_ID = 'onnx-community/depth-anything-v2-small';
const DEPTH_MODEL_REVISION = '4472b7362082ad9968fee890ca0f1e5aca36b93d';
const pipePromises = new Map<string, Promise<any>>();

async function getDepthPipeline(onProgress?: (pct: number) => void): Promise<any> {
  const key = `depth-estimation:${DEPTH_MODEL_ID}`;
  let pending = pipePromises.get(key);
  if (!pending) {
    const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
    const progressCb = (info: any) => {
      if (info?.status === 'progress' && typeof info.progress === 'number') {
        onProgress?.(Math.min(100, Math.max(0, Math.round(info.progress))));
      }
    };

    pending = (async () => {
      if (hasWebGpu) {
        try {
          return await pipeline('depth-estimation', DEPTH_MODEL_ID, {
            device: 'webgpu',
            revision: DEPTH_MODEL_REVISION,
            progress_callback: progressCb,
          });
        } catch {
          // Graceful fallback to WASM if WebGPU adapter is unavailable
        }
      }
      return await pipeline('depth-estimation', DEPTH_MODEL_ID, {
        device: 'wasm',
        revision: DEPTH_MODEL_REVISION,
        progress_callback: progressCb,
      });
    })().catch((err) => {
      pipePromises.delete(key);
      throw err;
    });
    pipePromises.set(key, pending);
  }
  return pending;
}

export type DepthTerrainResult = {
  heightmap: Float32Array;
  gridSize: number;
  previewDataUrl: string;
  inferenceMs: number;
};

export async function estimateDepthHeightmap(
  imageDataUrl: string,
  gridSize: number,
  options: {
    heightScale: number;
    invert: boolean;
    smoothPasses?: number;
  },
  onProgress?: (pct: number) => void,
): Promise<DepthTerrainResult> {
  const t0 = performance.now();
  const depthEstimator = await getDepthPipeline(onProgress);
  const rawImg = await RawImage.fromURL(imageDataUrl);
  const result = await depthEstimator(rawImg);
  const depthRaw: RawImage = result.depth ?? result;
  const rgba = depthRaw.rgba();

  const fullCanvas = document.createElement('canvas');
  fullCanvas.width = rgba.width;
  fullCanvas.height = rgba.height;
  const fullCtx = fullCanvas.getContext('2d')!;
  fullCtx.putImageData(
    new ImageData(new Uint8ClampedArray(rgba.data), rgba.width, rgba.height),
    0,
    0,
  );
  const previewDataUrl = fullCanvas.toDataURL('image/png');

  const gridCanvas = document.createElement('canvas');
  gridCanvas.width = gridSize;
  gridCanvas.height = gridSize;
  const gridCtx = gridCanvas.getContext('2d')!;
  gridCtx.imageSmoothingEnabled = true;
  gridCtx.imageSmoothingQuality = 'high';
  gridCtx.drawImage(fullCanvas, 0, 0, gridSize, gridSize);
  const sampled = gridCtx.getImageData(0, 0, gridSize, gridSize).data;
  fullCanvas.width = 0;
  fullCanvas.height = 0;
  gridCanvas.width = 0;
  gridCanvas.height = 0;

  const len = gridSize * gridSize;
  const rawNorm = new Float32Array(len);
  let minV = 255;
  let maxV = 0;
  for (let i = 0; i < len; i++) {
    const v = sampled[i * 4];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const span = Math.max(1, maxV - minV);
  for (let i = 0; i < len; i++) {
    let t = (sampled[i * 4] - minV) / span;
    if (options.invert) t = 1 - t;
    rawNorm[i] = t;
  }

  const passes = options.smoothPasses ?? 2;
  let cur = rawNorm;
  let tmp = new Float32Array(len);
  for (let p = 0; p < passes; p++) {
    for (let z = 0; z < gridSize; z++) {
      const zU = z > 0 ? z - 1 : 0;
      const zD = z < gridSize - 1 ? z + 1 : gridSize - 1;
      for (let x = 0; x < gridSize; x++) {
        const xL = x > 0 ? x - 1 : 0;
        const xR = x < gridSize - 1 ? x + 1 : gridSize - 1;
        const idx = z * gridSize + x;
        tmp[idx] =
          (cur[idx] * 4 +
            cur[z * gridSize + xL] +
            cur[z * gridSize + xR] +
            cur[zU * gridSize + x] +
            cur[zD * gridSize + x]) *
          0.125;
      }
    }
    const swap = cur;
    cur = tmp;
    tmp = swap;
  }

  const heightmap = new Float32Array(len);
  const scale = Math.max(0.25, Math.min(2.6, options.heightScale));
  for (let i = 0; i < len; i++) {
    heightmap[i] = 0.06 + cur[i] * scale;
  }

  return {
    heightmap,
    gridSize,
    previewDataUrl,
    inferenceMs: performance.now() - t0,
  };
}

/* ============================================================================
 * 2. OPENCV.JS — Local Floorplan, Map & Contour Scanner (Walls & Channels)
 * ========================================================================== */

const OPENCV_CDN =
  import.meta.env.BASE_URL+'vendor/opencv.js';
const OPENCV_DOWNLOAD_TIMEOUT_MS = 120_000;
const OPENCV_INIT_TIMEOUT_MS = 30_000;
let cvLoadPromise: Promise<void> | null = null;

export function loadOpenCV(): Promise<void> {
  if (window.cv?.Mat) return Promise.resolve();
  if (cvLoadPromise) return cvLoadPromise;

  let settled = false;
  const promise = new Promise<void>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let poll: ReturnType<typeof setInterval> | undefined;
    let scriptEl: HTMLScriptElement | null = null;
    let hookedCv: any = null;
    let prevOnInit: unknown;
    let hadOwnOnInit = false;
    let onInit: (() => void) | undefined;

    const cleanup = () => {
      clearTimeout(timer);
      clearInterval(poll);
      scriptEl?.removeEventListener('load', onLoad);
      scriptEl?.removeEventListener('error', onError);
      if (hookedCv && hookedCv.onRuntimeInitialized === onInit) {
        try {
          if (hadOwnOnInit) hookedCv.onRuntimeInitialized = prevOnInit;
          else delete hookedCv.onRuntimeInitialized;
        } catch {
          // Ignore read-only Emscripten Module properties during teardown.
        }
      }
      hookedCv = null;
    };

    const succeed = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };

    const fail = (message: string, removeScript: boolean) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (removeScript) {
        (scriptEl ?? document.querySelector(`script[src="${OPENCV_CDN}"]`))?.remove();
        if (window.cv && !window.cv.Mat) window.cv = undefined;
      }
      cvLoadPromise = null;
      reject(new Error(message));
    };

    const waitForMat = (cv: any) => {
      if (settled) return;
      if (cv?.Mat) return succeed();
      const isThenable = typeof cv?.then === 'function';
      if (!isThenable && (!cv || typeof cv !== 'object')) {
        return fail('OpenCV.js Runtime konnte nicht initialisiert werden.', true);
      }

      timer = setTimeout(
        () => fail('Zeitüberschreitung beim Initialisieren von OpenCV.js.', true),
        OPENCV_INIT_TIMEOUT_MS,
      );

      if (isThenable) {
        try {
          cv.then(
            (resolved: any) => {
              if (settled) return;
              const instance =
                resolved && typeof resolved === 'object' ? resolved : window.cv;
              if (!instance?.Mat) {
                return fail('OpenCV.js Runtime konnte nicht initialisiert werden.', true);
              }
              window.cv = instance;
              succeed();
            },
            () => fail('OpenCV.js Runtime konnte nicht initialisiert werden.', true),
          );
        } catch {
          fail('OpenCV.js Runtime konnte nicht initialisiert werden.', true);
        }
        return;
      }

      try {
        hadOwnOnInit = Object.prototype.hasOwnProperty.call(
          cv,
          'onRuntimeInitialized',
        );
        prevOnInit = cv.onRuntimeInitialized;
        const prevFn = typeof prevOnInit === 'function' ? prevOnInit : undefined;
        onInit = () => {
          prevFn?.();
          succeed();
        };
        hookedCv = cv;
        cv.onRuntimeInitialized = onInit;
      } catch {
        // Read-only property: fall through to bounded poll below.
      }
      poll = setInterval(() => {
        if (window.cv?.Mat) succeed();
      }, 100);
    };

    function onLoad() {
      clearTimeout(timer);
      scriptEl?.removeEventListener('load', onLoad);
      scriptEl?.removeEventListener('error', onError);
      waitForMat(window.cv);
    }
    function onError() {
      fail('OpenCV.js konnte nicht vom CDN geladen werden.', true);
    }

    if (window.cv) return waitForMat(window.cv);

    let existing = document.querySelector<HTMLScriptElement>(
      `script[src="${OPENCV_CDN}"]`,
    );
    if (existing?.dataset.cvState === 'error') {
      existing.remove();
      existing = null;
    } else if (existing?.dataset.cvState === 'loaded') {
      return waitForMat(window.cv);
    }

    scriptEl = existing ?? document.createElement('script');
    if (!scriptEl.dataset.cvState) {
      const el = scriptEl;
      el.dataset.cvState = 'loading';
      const detachTrack = () => {
        el.removeEventListener('load', markLoaded);
        el.removeEventListener('error', markError);
      };
      const markLoaded = () => {
        detachTrack();
        el.dataset.cvState = 'loaded';
      };
      const markError = () => {
        detachTrack();
        el.dataset.cvState = 'error';
        el.remove();
      };
      el.addEventListener('load', markLoaded);
      el.addEventListener('error', markError);
    }
    scriptEl.addEventListener('load', onLoad);
    scriptEl.addEventListener('error', onError);
    timer = setTimeout(
      () => fail('Zeitüberschreitung beim Laden von OpenCV.js.', false),
      OPENCV_DOWNLOAD_TIMEOUT_MS,
    );
    if (!existing) {
      scriptEl.src = OPENCV_CDN;
      scriptEl.async = true;
      document.head.appendChild(scriptEl);
    }
  });

  if (!settled) cvLoadPromise = promise;
  return promise;
}

export type FloorplanScanResult = {
  obstacleMask: Uint8Array;
  gridSize: number;
  previewDataUrl: string;
  contourCount: number;
  wallCoveragePct: number;
  processMs: number;
};

function loadImageElement(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Bild konnte nicht geladen werden.'));
    img.src = dataUrl;
  });
}

export async function extractFloorplanObstacles(
  imageDataUrl: string,
  gridSize: number,
  options: {
    mode: 'walls' | 'edges';
    threshold: number;
    invert: boolean;
  },
): Promise<FloorplanScanResult> {
  await loadOpenCV();
  const t0 = performance.now();
  const img = await loadImageElement(imageDataUrl);

  const workSize = 256;
  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = workSize;
  srcCanvas.height = workSize;
  const srcCtx = srcCanvas.getContext('2d')!;
  srcCtx.drawImage(img, 0, 0, workSize, workSize);

  const previewCanvas = document.createElement('canvas');
  previewCanvas.width = workSize;
  previewCanvas.height = workSize;

  const cv = window.cv;
  const src = cv.imread(srcCanvas);
  const gray = new cv.Mat();
  const blurred = new cv.Mat();
  const binary = new cv.Mat();
  const morphed = new cv.Mat();
  const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  const previewMat = new cv.Mat();
  const resized = new cv.Mat();

  let contourCount = 0;
  const obstacleMask = new Uint8Array(gridSize * gridSize);
  let wallCells = 0;

  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    if (options.mode === 'edges') {
      const lowT = Math.max(15, Math.round(options.threshold * 0.45));
      const highT = Math.max(lowT + 20, Math.round(options.threshold * 1.15));
      cv.Canny(blurred, binary, lowT, highT, 3, false);
      cv.dilate(binary, morphed, kernel, new cv.Point(-1, -1), 2);
    } else {
      const threshType = options.invert
        ? cv.THRESH_BINARY
        : cv.THRESH_BINARY_INV;
      cv.threshold(blurred, binary, options.threshold, 255, threshType);
      cv.morphologyEx(binary, morphed, cv.MORPH_CLOSE, kernel);
    }

    cv.findContours(
      morphed,
      contours,
      hierarchy,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE,
    );
    contourCount = contours.size();

    cv.cvtColor(morphed, previewMat, cv.COLOR_GRAY2RGBA);
    const contourColor = new cv.Scalar(34, 211, 238, 255);
    cv.drawContours(previewMat, contours, -1, contourColor, 2);
    cv.imshow(previewCanvas, previewMat);

    cv.resize(
      morphed,
      resized,
      new cv.Size(gridSize, gridSize),
      0,
      0,
      cv.INTER_AREA,
    );
    const data = resized.data as Uint8Array;
    for (let z = 0; z < gridSize; z++) {
      for (let x = 0; x < gridSize; x++) {
        const idx = z * gridSize + x;
        const isBorder =
          x === 0 || z === 0 || x === gridSize - 1 || z === gridSize - 1;
        if (!isBorder && data[idx] > 90) {
          obstacleMask[idx] = 1;
          wallCells++;
        }
      }
    }
  } finally {
    src.delete();
    gray.delete();
    blurred.delete();
    binary.delete();
    morphed.delete();
    kernel.delete();
    contours.delete();
    hierarchy.delete();
    previewMat.delete();
    resized.delete();
  }

  const previewDataUrl = previewCanvas.toDataURL('image/png');
  srcCanvas.width = 0;
  srcCanvas.height = 0;
  previewCanvas.width = 0;
  previewCanvas.height = 0;

  return {
    obstacleMask,
    gridSize,
    previewDataUrl,
    contourCount,
    wallCoveragePct: (wallCells / Math.max(1, gridSize * gridSize)) * 100,
    processMs: performance.now() - t0,
  };
}

/* ============================================================================
 * 3. MEDIAPIPE VISION — Local Real-Time Hand Tracking (Webcam -> Water Wake)
 * ========================================================================== */

const MEDIAPIPE_WASM_CDN =
  import.meta.env.BASE_URL+'vendor/mediapipe';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

let visionFilesetPromise: Promise<any> | null = null;
let preloadStarted = false;

function getVisionFileset(): Promise<any> {
  if (!visionFilesetPromise) {
    visionFilesetPromise = FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN).catch(
      (err) => {
        visionFilesetPromise = null;
        throw err;
      },
    );
  }
  return visionFilesetPromise;
}

/**
 * Non-blocking background warm-up for all local in-browser AI runtimes & models
 * (OpenCV.js, MediaPipe Vision WASM, and Depth Anything v2 Small).
 * Shares singleton promises so user clicks join in-flight downloads with ~0 wait time.
 */
export function preloadLocalAiModels(): void {
  if (preloadStarted || typeof window === 'undefined') return;
  preloadStarted = true;
  void loadOpenCV().catch(() => {});
  void getVisionFileset().catch(() => {});
  void getDepthPipeline().catch(() => {});
}

export type HandGestureType = 'stir' | 'pinch' | 'fist';

export async function createLocalHandLandmarker(): Promise<HandLandmarker> {
  const vision = await getVisionFileset();
  try {
    return await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      numHands: 2,
    });
  } catch {
    return await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      numHands: 2,
    });
  }
}

export function classifyHandGesture(
  landmarks: NormalizedLandmark[],
): {
  gesture: HandGestureType;
  normX: number;
  normY: number;
} {
  const wrist = landmarks[0];
  const thumbTip = landmarks[4];
  const indexTip = landmarks[8];
  const middleTip = landmarks[12];
  const ringTip = landmarks[16];
  const pinkyTip = landmarks[20];
  const middleMcp = landmarks[9];

  const dist2D = (a: NormalizedLandmark, b: NormalizedLandmark) =>
    Math.hypot(a.x - b.x, a.y - b.y);

  const palmScale = Math.max(0.06, dist2D(wrist, middleMcp));
  const pinchRatio = dist2D(thumbTip, indexTip) / palmScale;

  const avgFingerCurl =
    (dist2D(indexTip, wrist) +
      dist2D(middleTip, wrist) +
      dist2D(ringTip, wrist) +
      dist2D(pinkyTip, wrist)) /
    (4 * palmScale);

  let gesture: HandGestureType = 'stir';
  if (avgFingerCurl < 1.18) {
    gesture = 'fist';
  } else if (pinchRatio < 0.42) {
    gesture = 'pinch';
  }

  const controlPt = gesture === 'fist' ? middleMcp : indexTip;
  return {
    gesture,
    normX: 1 - controlPt.x,
    normY: controlPt.y,
  };
}

export type AiScenarioSpec = {
  name: string;
  description: string;
  terrainType:
    | 'basin'
    | 'river'
    | 'dam_valley'
    | 'tsunami_coast'
    | 'thermal_caldera'
    | 'flat_reference';
  obstacleLayout: 'none' | 'bridge' | 'dam' | 'sluice' | 'harbor' | 'pillars' | 'channel';
  initialWaterLevel: number;
  damBreak: boolean;
  tsunamiPulse: boolean;
  temperatureC: number;
  rainRate: number;
  windSpeed: number;
  destructionEnabled: boolean;
  aerialImagePrompt: string;
};

const VALID_TERRAINS = new Set([
  'basin',
  'river',
  'dam_valley',
  'tsunami_coast',
  'thermal_caldera',
  'flat_reference',
]);

const VALID_OBSTACLES = new Set([
  'none',
  'bridge',
  'dam',
  'sluice',
  'harbor',
  'pillars',
  'channel',
]);

export async function generateAiScenarioSpec(
  userPrompt: string,
): Promise<AiScenarioSpec> {
  const { Flow } = await import('../platform/browser');
  const systemInstruction = `You are a hydro-physics scenario designer for a 3D water simulation lab.
Convert the user's description into a single valid JSON object (no markdown fences, no commentary) with these exact keys:
- name: short German title (max 36 chars)
- description: 1 concise German sentence (max 110 chars)
- terrainType: one of "basin" | "river" | "dam_valley" | "tsunami_coast" | "thermal_caldera" | "flat_reference"
- obstacleLayout: one of "none" | "bridge" | "dam" | "sluice" | "harbor" | "pillars" | "channel"
- initialWaterLevel: number between 0.25 and 1.55
- damBreak: boolean
- tsunamiPulse: boolean
- temperatureC: number between -15 and 105
- rainRate: number between 0 and 1.4
- windSpeed: number between 0 and 14
- destructionEnabled: boolean
- aerialImagePrompt: concise English top-down orthographic elevation map / satellite terrain photo prompt matching the user's landscape, high contrast bright peaks and dark valleys, no text or labels.`;

  const res = await Flow.generate.text(
    `Erstelle ein realistisches 3D-Wasser-Experiment für: "${userPrompt.trim()}"`,
    { systemInstruction, thinkingLevel: 'low' },
  );

  const rawText = (res.text || '').trim();
  const jsonMatch = rawText.match(/\{[\s\S]*\}/);
  if (!jsonMatch) {
    throw new Error('Die KI-Antwort enthielt keine gültige Szenario-Struktur.');
  }
  const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;

  const clamp = (v: unknown, min: number, max: number, fallback: number) => {
    const n = typeof v === 'number' && Number.isFinite(v) ? v : fallback;
    return Math.max(min, Math.min(max, n));
  };

  const terrainType = VALID_TERRAINS.has(String(parsed.terrainType))
    ? (String(parsed.terrainType) as AiScenarioSpec['terrainType'])
    : 'dam_valley';
  const obstacleLayout = VALID_OBSTACLES.has(String(parsed.obstacleLayout))
    ? (String(parsed.obstacleLayout) as AiScenarioSpec['obstacleLayout'])
    : 'dam';

  return {
    name:
      typeof parsed.name === 'string' && parsed.name.trim()
        ? parsed.name.trim().slice(0, 40)
        : 'KI-Szenario',
    description:
      typeof parsed.description === 'string' && parsed.description.trim()
        ? parsed.description.trim().slice(0, 140)
        : userPrompt.trim().slice(0, 140),
    terrainType,
    obstacleLayout,
    initialWaterLevel: clamp(parsed.initialWaterLevel, 0.25, 1.55, 0.65),
    damBreak: Boolean(parsed.damBreak),
    tsunamiPulse: Boolean(parsed.tsunamiPulse),
    temperatureC: Math.round(clamp(parsed.temperatureC, -15, 105, 18)),
    rainRate: Number(clamp(parsed.rainRate, 0, 1.4, 0.2).toFixed(2)),
    windSpeed: Number(clamp(parsed.windSpeed, 0, 14, 2.5).toFixed(1)),
    destructionEnabled:
      typeof parsed.destructionEnabled === 'boolean' ? parsed.destructionEnabled : true,
    aerialImagePrompt:
      typeof parsed.aerialImagePrompt === 'string' && parsed.aerialImagePrompt.trim()
        ? parsed.aerialImagePrompt.trim()
        : `Top-down orthographic aerial terrain elevation view of ${userPrompt.trim()}, dramatic mountains and carved river valley, high contrast lighting, no text`,
  };
}

