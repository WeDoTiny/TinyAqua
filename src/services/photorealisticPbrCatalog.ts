import concreteDamUrl from '../assets/images/pbr_concrete_dam_1798768879498.jpg';
import rockRiverbedUrl from '../assets/images/pbr_rock_riverbed_1798768879688.jpg';
import asphaltRoadUrl from '../assets/images/pbr_asphalt_road_1798768880377.jpg';
import brushedSteelUrl from '../assets/images/pbr_brushed_steel_1798768881523.jpg';
import weatheredWoodUrl from '../assets/images/pbr_weathered_wood_1798768881467.jpg';
import glacialIceUrl from '../assets/images/pbr_glacial_ice_1798768881778.jpg';
import type { ObstacleLayout } from '../types';

export type PbrMaterialKey = 'concrete' | 'rock' | 'asphalt' | 'steel' | 'wood' | 'ice';

export type PhotorealisticPbrSpec = {
  id: PbrMaterialKey;
  label: string;
  surfaceRole: string;
  imageUrl: string;
  normalStrength: number;
  minRough: number;
  maxRough: number;
  repeat: number;
  fallbackGradient: string;
  inspectLayout?: ObstacleLayout;
  inspectTempC?: number;
};

export const PHOTOREALISTIC_PBR_MAP: Record<PbrMaterialKey, PhotorealisticPbrSpec> = {
  concrete: {
    id: 'concrete',
    label: 'Wasserbau-Beton',
    surfaceRole: 'Dämme, Molen & Wehrwände',
    imageUrl: concreteDamUrl,
    normalStrength: 3.4,
    minRough: 0.42,
    maxRough: 0.92,
    repeat: 2,
    fallbackGradient: 'linear-gradient(135deg, #646b70, #8a8f92)',
    inspectLayout: 'dam',
  },
  rock: {
    id: 'rock',
    label: 'Alpen-Flussgestein',
    surfaceRole: 'Flussbett, Klippen & Profil',
    imageUrl: rockRiverbedUrl,
    normalStrength: 4.4,
    minRough: 0.36,
    maxRough: 0.94,
    repeat: 3,
    fallbackGradient: 'linear-gradient(135deg, #3c3a35, #6c665d)',
    inspectLayout: 'dam',
  },
  asphalt: {
    id: 'asphalt',
    label: 'Basalt-Asphalt',
    surfaceRole: 'Brückenfahrbahn',
    imageUrl: asphaltRoadUrl,
    normalStrength: 3.6,
    minRough: 0.56,
    maxRough: 0.95,
    repeat: 4,
    fallbackGradient: 'linear-gradient(135deg, #2b2f35, #474d54)',
    inspectLayout: 'bridge',
  },
  steel: {
    id: 'steel',
    label: 'Titan-Stahl',
    surfaceRole: 'Schleusen, Geländer & Sockel',
    imageUrl: brushedSteelUrl,
    normalStrength: 2.3,
    minRough: 0.22,
    maxRough: 0.52,
    repeat: 2,
    fallbackGradient: 'linear-gradient(135deg, #4b5563, #7c8795)',
    inspectLayout: 'sluice',
  },
  wood: {
    id: 'wood',
    label: 'Küsten-Eiche',
    surfaceRole: 'FSI-Schwimmkörper (Holzkiste)',
    imageUrl: weatheredWoodUrl,
    normalStrength: 3.5,
    minRough: 0.48,
    maxRough: 0.88,
    repeat: 1,
    fallbackGradient: 'linear-gradient(135deg, #6e4e2e, #9c7447)',
    inspectLayout: 'dam',
  },
  ice: {
    id: 'ice',
    label: 'Gletscher-Eis',
    surfaceRole: 'Kristalliner Eisblock & Frost',
    imageUrl: glacialIceUrl,
    normalStrength: 2.6,
    minRough: 0.08,
    maxRough: 0.34,
    repeat: 1,
    fallbackGradient: 'linear-gradient(135deg, #8fd3e8, #d8f1fa)',
    inspectTempC: -8,
  },
};

export const PHOTOREALISTIC_PBR_CATALOG: PhotorealisticPbrSpec[] = [
  PHOTOREALISTIC_PBR_MAP.concrete,
  PHOTOREALISTIC_PBR_MAP.rock,
  PHOTOREALISTIC_PBR_MAP.asphalt,
  PHOTOREALISTIC_PBR_MAP.steel,
  PHOTOREALISTIC_PBR_MAP.wood,
  PHOTOREALISTIC_PBR_MAP.ice,
];
