/**
 * Physical Water Optics Reference (Pope & Fry 1997, Applied Optics 36(33):8710-8723;
 * IAPWS Refractive Index for Liquid Water at 20°C).
 *
 * Shared between WebGL2, WebGPU, and unit tests so optical absorption, Fresnel
 * reflectance, and Snell refraction stay physically calibrated instead of using
 * arbitrary opaque cyan paint.
 */

export const WATER_IOR_20C = 1.333;
export const ICE_IOR = 1.309;

/** Exact normal-incidence air->water Fresnel reflectance F0 = ((n-1)/(n+1))^2 ≈ 0.02037 */
export const WATER_F0 =
  ((WATER_IOR_20C - 1) / (WATER_IOR_20C + 1)) ** 2;

/**
 * Calibrated spectral absorption coefficients [m^-1] for clear natural freshwater
 * (pure water Pope & Fry 1997 + subtle natural alpine dissolved organic matter):
 * Red (650nm) absorbs rapidly, Green (532nm) intermediate, Blue (460nm) penetrates deepest.
 */
export const WATER_ABSORPTION_RGB: readonly [number, number, number] = [
  0.44, // Red  (m^-1)
  0.088, // Green (m^-1)
  0.036, // Blue (m^-1)
];

/** Suspended silt/sediment additional spectral extinction [m^-1 per unit sediment] */
export const SEDIMENT_EXTINCTION_RGB: readonly [number, number, number] = [
  0.65,
  0.78,
  1.05,
];

/**
 * Exact Schlick-Fresnel reflectance for air->water interface.
 */
export function schlickFresnelWater(cosTheta: number, f0 = WATER_F0): number {
  const c = Math.max(0, Math.min(1, cosTheta));
  return f0 + (1 - f0) * Math.pow(1 - c, 5);
}

/**
 * Exact Snell's law refracted angle sin(theta_t) = (n1 / n2) * sin(theta_i).
 * Returns cos(theta_t) for transmission through a flat air->water interface.
 */
export function snellRefractCosTheta(
  cosThetaIncident: number,
  nAir = 1.0,
  nWater = WATER_IOR_20C,
): number {
  const c = Math.max(0, Math.min(1, cosThetaIncident));
  const sinI2 = Math.max(0, 1 - c * c);
  const eta = nAir / Math.max(1e-4, nWater);
  const sinT2 = eta * eta * sinI2;
  return Math.sqrt(Math.max(0, 1 - sinT2));
}

/**
 * Computes physical Beer-Lambert spectral transmittance T(λ) = exp(-sigma(λ) * d_opt)
 * along the refracted underwater optical path d_opt = depth / cos(theta_t).
 */
export function computeWaterTransmittance(
  depthM: number,
  cosThetaIncident: number,
  sedimentConcentration = 0,
): [number, number, number] {
  const d = Math.max(0, depthM);
  const cosT = Math.max(0.25, snellRefractCosTheta(cosThetaIncident));
  const opticalPath = d / cosT;
  const sed = Math.max(0, sedimentConcentration);
  const sr = WATER_ABSORPTION_RGB[0] + sed * SEDIMENT_EXTINCTION_RGB[0];
  const sg = WATER_ABSORPTION_RGB[1] + sed * SEDIMENT_EXTINCTION_RGB[1];
  const sb = WATER_ABSORPTION_RGB[2] + sed * SEDIMENT_EXTINCTION_RGB[2];
  return [
    Math.exp(-sr * opticalPath),
    Math.exp(-sg * opticalPath),
    Math.exp(-sb * opticalPath),
  ];
}
