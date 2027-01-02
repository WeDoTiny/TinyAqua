import type { AiScenarioSpec } from './localAiService';

export type ProceduralHeightmapOptions = {
  terrainType: AiScenarioSpec['terrainType'];
  gridSize: number;
  seed: number;
  heightScale: number;
  invert?: boolean;
};

export type ProceduralHeightmapResult = {
  heightmap: Float32Array;
  gridSize: number;
  minHeight: number;
  maxHeight: number;
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function hashString(input: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 1;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function extractExplicitTemperatureC(text: string): number | null {
  const match = text.match(/(-?\d+(?:[.,]\d+)?)\s*(?:°\s*c|°c|grad\b|celsius\b|\bc\b)/i);
  if (!match) return null;
  const parsed = Number.parseFloat(match[1].replace(',', '.'));
  if (!Number.isFinite(parsed)) return null;
  return clamp(Math.round(parsed), -20, 120);
}

/**
 * Deterministic 100% browser-local hydraulic scenario parser (German & English).
 * Translates natural-language experiment descriptions into a valid AiScenarioSpec
 * without any cloud API or external LLM call.
 */
export function parseLocalScenarioPrompt(rawPrompt: string): AiScenarioSpec {
  const cleaned = rawPrompt.trim().replace(/\s+/g, ' ');
  const text = cleaned.toLowerCase();

  // 1. Temperature
  let temperatureC = extractExplicitTemperatureC(cleaned);
  if (temperatureC === null) {
    if (/(kochend|sied|dampf|vulkan|caldera|magma|lava|geysir|boiling|steam|thermal)/i.test(text)) {
      temperatureC = 96;
    } else if (/(gefroren|eis|frost|gletscher|arktis|winter|freeze|frozen|ice|glacier)/i.test(text)) {
      temperatureC = -10;
    } else if (/(kalt|gebirg|alpen|schmelzwasser|cold|alpine)/i.test(text)) {
      temperatureC = 6;
    } else if (/(warm|tropisch|sommer|tropical)/i.test(text)) {
      temperatureC = 28;
    } else {
      temperatureC = 18;
    }
  }

  // 2. Terrain type
  let terrainType: AiScenarioSpec['terrainType'] = 'basin';
  if (/(caldera|vulkan|krater|geysir|thermal)/i.test(text)) {
    terrainType = 'thermal_caldera';
  } else if (/(tsunami|küste|kueste|hafen|strand|meer|ozean|welle|coast|harbor|harbour|shore|beach)/i.test(text)) {
    terrainType = 'tsunami_coast';
  } else if (/(stausee|staumauer|damm|tal|alpen|talsperre|schlucht|dam|valley|reservoir|canyon)/i.test(text)) {
    terrainType = 'dam_valley';
  } else if (/(fluss|bach|strom|kanal|gebirgsfluss|river|stream|channel|creek)/i.test(text)) {
    terrainType = 'river';
  } else if (/(flach|referenz|labor|tank|ebene|flat|reference|tank|benchmark)/i.test(text)) {
    terrainType = 'flat_reference';
  }

  // 3. Obstacle layout
  let obstacleLayout: AiScenarioSpec['obstacleLayout'] = 'none';
  if (/(staumauer|damm|talsperre|wehr|dam\b|weir)/i.test(text)) {
    obstacleLayout = 'dam';
  } else if (/(brücke|bruecke|viadukt|bridge)/i.test(text)) {
    obstacleLayout = 'bridge';
  } else if (/(hafen|wellenbrecher|mole|kai|harbor|harbour|breakwater|pier)/i.test(text)) {
    obstacleLayout = 'harbor';
  } else if (/(schleuse|schieber|tor|sluice|gate)/i.test(text)) {
    obstacleLayout = 'sluice';
  } else if (/(pfeiler|säule|saeule|stadt|gebäude|gebaeude|pillar|column|city)/i.test(text)) {
    obstacleLayout = 'pillars';
  } else if (/(kanal|gerinne|engstelle|channel|flume)/i.test(text)) {
    obstacleLayout = 'channel';
  } else if (terrainType === 'dam_valley') {
    obstacleLayout = 'dam';
  } else if (terrainType === 'tsunami_coast') {
    obstacleLayout = 'harbor';
  }

  // 4. Hydrodynamic events
  const damBreak = /(dammbruch|bruch|flutwelle|sturzflut|dam\s*break|breach|surge|flood)/i.test(text);
  const tsunamiPulse = /(tsunami|sturmflut|monsterwelle|stoßwelle|stoss|shockwave|tidal\s*wave)/i.test(text);
  const destructionEnabled =
    damBreak ||
    tsunamiPulse ||
    /(zerstör|zerstoer|einsturz|erosion|destruc|collapse|break)/i.test(text);

  // 5. Weather forcing
  let rainRate = 0;
  if (/(starkregen|unwetter|monsun|wolkenbruch|platzregen|heavy\s*rain|storm|deluge)/i.test(text)) {
    rainRate = 0.62;
  } else if (/(regen|niederschlag|schauer|rain|drizzle)/i.test(text)) {
    rainRate = 0.28;
  }

  let windSpeed = 2.4;
  if (/(orkan|hurrikan|sturm|böe|boee|gale|hurricane|storm)/i.test(text)) {
    windSpeed = 14.5;
  } else if (/(stark.*wind|windig|heavy\s*wind|windy)/i.test(text)) {
    windSpeed = 9.5;
  } else if (/(wind|brise|breeze)/i.test(text)) {
    windSpeed = 5.5;
  } else if (/(windstill|ruhig|still|calm)/i.test(text)) {
    windSpeed = 0.5;
  }

  // 6. Initial water level
  let initialWaterLevel = 0.56;
  if (/(tief|hochwasser|überflut|ueberflut|voll|stausee|deep|high\s*water|flood)/i.test(text)) {
    initialWaterLevel = 0.88;
  } else if (/(flach|niedrig|trocken|wenig|shallow|low\s*water|dry)/i.test(text)) {
    initialWaterLevel = 0.34;
  } else if (tsunamiPulse) {
    initialWaterLevel = 0.66;
  } else if (damBreak) {
    initialWaterLevel = 0.82;
  }

  // 7. Short human-readable title & description
  const terrainLabelMap: Record<AiScenarioSpec['terrainType'], string> = {
    basin: 'Becken-Setup',
    river: 'Flusslauf',
    dam_valley: 'Alpen-Stautal',
    tsunami_coast: 'Küstenbecken',
    thermal_caldera: 'Thermal-Caldera',
    flat_reference: 'Referenz-Gerinne',
  };

  let name = terrainLabelMap[terrainType];
  if (cleaned.length > 0) {
    const firstChunk = cleaned.split(/[,;.!?]/)[0].trim();
    if (firstChunk.length >= 4 && firstChunk.length <= 36) {
      name = firstChunk;
    } else if (firstChunk.length > 36) {
      name = `${firstChunk.slice(0, 33).trimEnd()}…`;
    }
  }

  const tags: string[] = [];
  if (damBreak) tags.push('Dammbruch');
  if (tsunamiPulse) tags.push('Tsunami-Impuls');
  if (rainRate >= 0.5) tags.push('Starkregen');
  else if (rainRate > 0) tags.push('Regen');
  if (temperatureC <= 0) tags.push(`Frost ${temperatureC} °C`);
  else if (temperatureC >= 85) tags.push(`Thermal ${temperatureC} °C`);

  const summaryParts = [
    `Lokales Setup (${terrainLabelMap[terrainType]}, ${temperatureC} °C`,
    obstacleLayout !== 'none' ? `, Struktur: ${obstacleLayout}` : '',
    tags.length > 0 ? `, ${tags.join(' + ')}` : '',
    ').',
  ];
  const description = summaryParts.join('').slice(0, 110);

  return {
    name,
    description,
    terrainType,
    obstacleLayout,
    initialWaterLevel: clamp(initialWaterLevel, 0.25, 1.35),
    damBreak,
    tsunamiPulse,
    temperatureC,
    rainRate: clamp(rainRate, 0, 1),
    windSpeed: clamp(windSpeed, 0, 18),
    destructionEnabled,
    aerialImagePrompt: cleaned || name,
  };
}

function makeValueNoise2D(seed: number, coarseN = 16): (u: number, v: number) => number {
  const rand = mulberry32(seed);
  const grid = new Float32Array((coarseN + 1) * (coarseN + 1));
  for (let i = 0; i < grid.length; i++) {
    grid[i] = rand();
  }
  const sampleGrid = (gx: number, gz: number) => {
    const ix = ((gx % coarseN) + coarseN) % coarseN;
    const iz = ((gz % coarseN) + coarseN) % coarseN;
    return grid[iz * (coarseN + 1) + ix];
  };
  return (u: number, v: number) => {
    const x = clamp(u, 0, 0.9999) * coarseN;
    const z = clamp(v, 0, 0.9999) * coarseN;
    const x0 = Math.floor(x);
    const z0 = Math.floor(z);
    const fx = x - x0;
    const fz = z - z0;
    const sx = fx * fx * (3 - 2 * fx);
    const sz = fz * fz * (3 - 2 * fz);
    const n00 = sampleGrid(x0, z0);
    const n10 = sampleGrid(x0 + 1, z0);
    const n01 = sampleGrid(x0, z0 + 1);
    const n11 = sampleGrid(x0 + 1, z0 + 1);
    const nx0 = n00 + (n10 - n00) * sx;
    const nx1 = n01 + (n11 - n01) * sx;
    return nx0 + (nx1 - nx0) * sz;
  };
}

/**
 * Generates a deterministic procedural 2D terrain heightmap matching a scenario's geomorphology.
 * Works purely in JS/TypedArrays (usable in Node tests and browser without cloud calls).
 */
export function generateProceduralHeightmap(
  options: ProceduralHeightmapOptions,
): ProceduralHeightmapResult {
  const gridSize = Math.max(16, Math.min(256, Math.round(options.gridSize)));
  const heightScale = clamp(options.heightScale, 0.2, 3.0);
  const seed = options.seed || 1337;
  const n1 = makeValueNoise2D(seed, 8);
  const n2 = makeValueNoise2D(seed ^ 0x9e3779b9, 16);
  const n3 = makeValueNoise2D(seed ^ 0x85ebca6b, 32);

  const heightmap = new Float32Array(gridSize * gridSize);
  let minH = Infinity;
  let maxH = -Infinity;

  for (let z = 0; z < gridSize; z++) {
    const v = z / (gridSize - 1); // 0..1
    const zn = v * 2 - 1; // -1..1
    for (let x = 0; x < gridSize; x++) {
      const u = x / (gridSize - 1);
      const xn = u * 2 - 1;
      const fbm = 0.56 * n1(u, v) + 0.29 * n2(u, v) + 0.15 * n3(u, v);

      let raw = 0;
      switch (options.terrainType) {
        case 'dam_valley': {
          // Steep alpine gorge running along X with upper reservoir on left (-X)
          const valleyWall = Math.pow(Math.abs(zn), 1.65) * 1.15;
          const longitudinalSlope = (1 - u) * 0.36;
          const ridge = (fbm - 0.35) * 0.38;
          raw = Math.max(0.05, valleyWall + longitudinalSlope + ridge);
          break;
        }
        case 'river': {
          // S-curved meandering river channel carved into terraced banks
          const meander = 0.28 * Math.sin(u * Math.PI * 2.2 + (seed % 7) * 0.35);
          const distFromChannel = Math.abs(zn - meander);
          const bank = Math.min(1.0, Math.pow(distFromChannel / 0.55, 1.8));
          const slope = (1 - u) * 0.24;
          raw = 0.08 + bank * 0.85 + slope + (fbm - 0.45) * 0.24;
          break;
        }
        case 'tsunami_coast': {
          // Deep ocean floor on left (-X) rising to coastal shelf and hilly hinterland on right (+X)
          const shelf = 1 / (1 + Math.exp(-(xn - 0.15) * 5.2));
          const cove = 0.14 * Math.cos(zn * Math.PI * 1.6);
          raw = 0.04 + shelf * 0.92 + Math.max(0, shelf - 0.3) * (cove + (fbm - 0.4) * 0.45);
          break;
        }
        case 'thermal_caldera': {
          // Volcanic crater ring surrounding a recessed hydrothermal lake
          const r = Math.hypot(xn, zn);
          const rim = Math.exp(-Math.pow((r - 0.68) / 0.22, 2)) * 1.05;
          const centerVent = Math.exp(-Math.pow(r / 0.16, 2)) * 0.28;
          raw = 0.06 + rim + centerVent + (fbm - 0.4) * 0.25;
          break;
        }
        case 'flat_reference': {
          raw = 0.08 + (fbm - 0.5) * 0.03;
          break;
        }
        case 'basin':
        default: {
          // Natural watershed bowl with gentle central shoals
          const r = Math.hypot(xn * 0.95, zn * 0.95);
          const bowl = Math.pow(clamp(r, 0, 1.15), 2.1) * 0.78;
          raw = 0.06 + bowl + (fbm - 0.4) * 0.35;
          break;
        }
      }

      if (options.invert) {
        raw = 1.25 - raw;
      }

      const h = Math.max(0, raw * heightScale);
      heightmap[z * gridSize + x] = h;
      if (h < minH) minH = h;
      if (h > maxH) maxH = h;
    }
  }

  return {
    heightmap,
    gridSize,
    minHeight: Number.isFinite(minH) ? minH : 0,
    maxHeight: Number.isFinite(maxH) ? maxH : 0,
  };
}

export function deriveSeedFromPrompt(prompt: string): number {
  return hashString(prompt.trim().toLowerCase() || 'tinyaqua');
}

/**
 * Renders a small grayscale/bathymetric preview PNG data URL for browser display.
 * Returns null in non-DOM environments.
 */
export function renderHeightmapPreviewDataUrl(
  heightmap: Float32Array,
  gridSize: number,
): string | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = gridSize;
  canvas.height = gridSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  let minH = Infinity;
  let maxH = -Infinity;
  for (let i = 0; i < heightmap.length; i++) {
    if (heightmap[i] < minH) minH = heightmap[i];
    if (heightmap[i] > maxH) maxH = heightmap[i];
  }
  const span = Math.max(1e-5, maxH - minH);
  const img = ctx.createImageData(gridSize, gridSize);
  for (let i = 0; i < heightmap.length; i++) {
    const t = clamp((heightmap[i] - minH) / span, 0, 1);
    const p = i * 4;
    // Scientific bathymetry/hypsometry ramp: deep slate -> cyan -> stone -> pale ridge
    img.data[p] = Math.round(18 + t * 185);
    img.data[p + 1] = Math.round(42 + t * 175);
    img.data[p + 2] = Math.round(78 + (1 - Math.abs(t - 0.5) * 2) * 95 + t * 55);
    img.data[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}
