export type SkyPresetId = 'dawn' | 'noon' | 'sunset' | 'night';

export type SkyPresetSpec = {
  id: SkyPresetId;
  label: string;
  sunDir: readonly [number, number, number];
  sunLightPos: readonly [number, number, number];
  sunColor: string;
  sunIntensity: number;
  ambientColor: string;
  ambientIntensity: number;
  hemiSkyColor: string;
  hemiGroundColor: string;
  hemiIntensity: number;
  rimLightColor: string;
  rimLightIntensity: number;
  backgroundHex: string;
  fogHex: string;
  zenithRgb: readonly [number, number, number];
  midSkyRgb: readonly [number, number, number];
  horizonRgb: readonly [number, number, number];
  warmHazeRgb: readonly [number, number, number];
  sunDiscRgb: readonly [number, number, number];
  cloudShadowRgb: readonly [number, number, number];
  cloudSunlitRgb: readonly [number, number, number];
  floorTintRgb: readonly [number, number, number];
  waterSunRgb: readonly [number, number, number];
  exposure: number;
};

function normalize3(x: number, y: number, z: number): readonly [number, number, number] {
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

export const SKY_PRESETS: Record<SkyPresetId, SkyPresetSpec> = {
  dawn: {
    id: 'dawn',
    label: 'Morgen',
    sunDir: normalize3(0.86, 0.28, 0.42),
    sunLightPos: [14.5, 4.8, 7.2],
    sunColor: '#ffd4a3',
    sunIntensity: 2.35,
    ambientColor: '#fed7aa',
    ambientIntensity: 0.26,
    hemiSkyColor: '#93c5fd',
    hemiGroundColor: '#574337',
    hemiIntensity: 0.84,
    rimLightColor: '#a5b4fc',
    rimLightIntensity: 0.48,
    backgroundHex: '#b8b6cc',
    fogHex: '#d9c5bd',
    zenithRgb: [0.08, 0.16, 0.42],
    midSkyRgb: [0.34, 0.44, 0.72],
    horizonRgb: [0.95, 0.72, 0.56],
    warmHazeRgb: [1.0, 0.64, 0.36],
    sunDiscRgb: [1.0, 0.84, 0.60],
    cloudShadowRgb: [0.42, 0.38, 0.54],
    cloudSunlitRgb: [1.0, 0.82, 0.66],
    floorTintRgb: [0.80, 0.74, 0.72],
    waterSunRgb: [1.0, 0.82, 0.62],
    exposure: 1.05,
  },
  noon: {
    id: 'noon',
    label: 'Mittag',
    sunDir: normalize3(0.56, 0.68, 0.47),
    sunLightPos: [10.5, 12.6, 8.8],
    sunColor: '#fff4de',
    sunIntensity: 2.85,
    ambientColor: '#dbeafe',
    ambientIntensity: 0.28,
    hemiSkyColor: '#a8d8ff',
    hemiGroundColor: '#42392f',
    hemiIntensity: 0.94,
    rimLightColor: '#93c5fd',
    rimLightIntensity: 0.52,
    backgroundHex: '#8db4d8',
    fogHex: '#b8d2ea',
    zenithRgb: [0.032, 0.165, 0.56],
    midSkyRgb: [0.15, 0.44, 0.90],
    horizonRgb: [0.64, 0.80, 0.95],
    warmHazeRgb: [1.0, 0.80, 0.54],
    sunDiscRgb: [1.0, 0.94, 0.82],
    cloudShadowRgb: [0.38, 0.49, 0.65],
    cloudSunlitRgb: [0.98, 0.97, 0.95],
    floorTintRgb: [0.64, 0.76, 0.88],
    waterSunRgb: [1.0, 0.95, 0.86],
    exposure: 1.08,
  },
  sunset: {
    id: 'sunset',
    label: 'Abend',
    sunDir: normalize3(-0.88, 0.18, 0.44),
    sunLightPos: [-15.2, 3.4, 7.6],
    sunColor: '#ff9d5c',
    sunIntensity: 2.45,
    ambientColor: '#fdba74',
    ambientIntensity: 0.22,
    hemiSkyColor: '#fb923c',
    hemiGroundColor: '#3b242c',
    hemiIntensity: 0.74,
    rimLightColor: '#60a5fa',
    rimLightIntensity: 0.62,
    backgroundHex: '#8f5d5e',
    fogHex: '#c97b5d',
    zenithRgb: [0.06, 0.08, 0.28],
    midSkyRgb: [0.36, 0.20, 0.38],
    horizonRgb: [0.96, 0.46, 0.26],
    warmHazeRgb: [1.0, 0.42, 0.16],
    sunDiscRgb: [1.0, 0.68, 0.36],
    cloudShadowRgb: [0.28, 0.19, 0.32],
    cloudSunlitRgb: [1.0, 0.62, 0.34],
    floorTintRgb: [0.68, 0.46, 0.42],
    waterSunRgb: [1.0, 0.64, 0.34],
    exposure: 1.02,
  },
  night: {
    id: 'night',
    label: 'Nacht',
    sunDir: normalize3(-0.44, 0.62, -0.65),
    sunLightPos: [-8.5, 11.5, -12.0],
    sunColor: '#9ec5ff',
    sunIntensity: 1.15,
    ambientColor: '#1e3a5f',
    ambientIntensity: 0.32,
    hemiSkyColor: '#3b6ea5',
    hemiGroundColor: '#0c1420',
    hemiIntensity: 0.58,
    rimLightColor: '#38bdf8',
    rimLightIntensity: 0.75,
    backgroundHex: '#071120',
    fogHex: '#0c1b30',
    zenithRgb: [0.008, 0.018, 0.055],
    midSkyRgb: [0.018, 0.045, 0.115],
    horizonRgb: [0.055, 0.115, 0.21],
    warmHazeRgb: [0.28, 0.48, 0.78],
    sunDiscRgb: [0.76, 0.88, 1.0],
    cloudShadowRgb: [0.03, 0.06, 0.12],
    cloudSunlitRgb: [0.24, 0.36, 0.54],
    floorTintRgb: [0.10, 0.15, 0.22],
    waterSunRgb: [0.68, 0.84, 1.0],
    exposure: 0.96,
  },
};

export const SKY_PRESET_LIST: ReadonlyArray<SkyPresetSpec> = [
  SKY_PRESETS.dawn,
  SKY_PRESETS.noon,
  SKY_PRESETS.sunset,
  SKY_PRESETS.night,
];

export function getSkyPreset(id: SkyPresetId | undefined): SkyPresetSpec {
  if (!id || !(id in SKY_PRESETS)) return SKY_PRESETS.noon;
  return SKY_PRESETS[id];
}
