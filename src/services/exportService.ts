import { Flow } from '../platform/browser';
import { AUDIT_CORRECTIONS, SOLVER_DOCS } from '../constants';
import { evaluateWaterSystems } from './waterSystemsModel';
import type {
  BenchmarkResult,
  FeschResearchReport,
  HardwareCapabilities,
  ProbeData,
  ScalingLimitReport,
  SimulationConfig,
  SolverMode,
  TelemetrySample,
  ValidationTestResult,
  WaterSystemParams,
} from '../types';

function utf8ToBase64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

function timestampSlug(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(
    d.getHours(),
  )}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

export async function exportJsonReport(payload: {
  config: SimulationConfig;
  systemParams?: WaterSystemParams;
  latestTelemetry: TelemetrySample | null;
  telemetryHistory: TelemetrySample[];
  probe: ProbeData | null;
  benchmarks: BenchmarkResult[];
  validationResults: ValidationTestResult[];
  scalingReport: ScalingLimitReport | null;
  feschReport: FeschResearchReport | null;
  hardware: HardwareCapabilities;
}): Promise<boolean> {
  const activeSolverDoc = SOLVER_DOCS.find((s) => s.id === payload.config.solverMode);
  const multiscaleAnalysis = payload.systemParams
    ? evaluateWaterSystems(payload.config, payload.systemParams, payload.latestTelemetry)
    : null;
  const report = {
    tool: 'TinyAqua',
    schemaVersion: '6.0-multiscale-audited',
    exportedAt: new Date().toISOString(),
    dataOriginPolicy: {
      measured: 'Direkt aus Solver-Zustand, Byte-Puffern und performance.now() gemessen',
      analytical: 'Aus geschlossenen physikalischen/chemischen Referenzformeln berechnet',
      visual: 'Darstellungseffekte (z.B. PBR-Farben, Hilfspartikel)',
    },
    auditCorrections: AUDIT_CORRECTIONS,
    validationSuiteResults: payload.validationResults,
    empiricalScalingLimits: payload.scalingReport,
    feschResearchStudy: payload.feschReport,
    multiscaleWaterSystems: payload.systemParams
      ? {
          params: payload.systemParams,
          analysis: multiscaleAnalysis,
        }
      : null,
    hardwareDetected: payload.hardware,
    experimentConfig: payload.config,
    solverDocumentation: activeSolverDoc ?? null,
    measuredLatest: payload.latestTelemetry
      ? {
          time: payload.latestTelemetry.time,
          physicsStepMs: payload.latestTelemetry.physicsMs,
          conservation: payload.latestTelemetry.conservation,
          voxelMeasured: payload.latestTelemetry.voxelStats,
        }
      : null,
    analyticalReferences: payload.latestTelemetry?.analytical ?? null,
    currentProbe: payload.probe,
    measuredTelemetrySeries: payload.telemetryHistory.map((s) => ({
      t: s.time,
      physicsMs: s.physicsMs,
      massErrorPct: s.conservation.massErrorPct,
      totalEnergyJ: s.conservation.totalEnergyJ,
      cfl: s.conservation.cflNumber,
      substeps: s.conservation.substepsUsed,
      maxPressureKpa: s.maxPressureKpa,
      sedimentKg: s.sedimentMassKg,
    })),
    measuredBenchmarks: payload.benchmarks,
  };
  const jsonStr = JSON.stringify(report, null, 2);
  const res = await Flow.download({
    base64: utf8ToBase64(jsonStr),
    mimeType: 'application/json',
    filename: `TinyAqua_Forschungsdaten_${timestampSlug()}.json`,
  });
  return res.isSuccess;
}

export async function exportCsvTelemetry(
  history: TelemetrySample[],
  benchmarks: BenchmarkResult[],
): Promise<boolean> {
  const lines: string[] = [];
  lines.push(
    'Zeit_s,Physik_ms_Gemessen,Massenerhaltungsfehler_pct,Impuls_kgms,Energie_Gesamt_J,CFL_Zahl,MaxDruck_kPa,Sediment_kg,Eisanteil_pct',
  );
  for (const s of history) {
    lines.push(
      [
        s.time.toFixed(3),
        s.physicsMs.toFixed(4),
        s.conservation.massErrorPct.toFixed(4),
        s.conservation.totalMomentumKgMs.toFixed(2),
        s.conservation.totalEnergyJ.toFixed(2),
        s.conservation.cflNumber.toFixed(4),
        s.maxPressureKpa.toFixed(3),
        s.sedimentMassKg.toFixed(2),
        s.iceCoveragePct.toFixed(1),
      ].join(','),
    );
  }

  if (benchmarks.length > 0) {
    lines.push('');
    lines.push(
      'Benchmark_ID,Szenario,Solver,Gitter,Partikel,Frames,dt_s,AvgStep_ms_Gemessen,P95Step_ms_Gemessen,MaxStep_ms_Gemessen,SimHz_Gemessen,Speicher_Bytes_Gemessen,Massenfehler_pct,CFL_End,Stabil,Seed',
    );
    for (const b of benchmarks) {
      lines.push(
        [
          b.id,
          `"${b.scenarioName.replace(/"/g, '""')}"`,
          b.solverMode,
          `${b.gridSize}x${b.gridSize}`,
          b.particleCount,
          b.framesSimulated,
          b.dtFixed.toFixed(5),
          b.measuredAvgStepMs.toFixed(4),
          b.measuredP95StepMs.toFixed(4),
          b.measuredMaxStepMs.toFixed(4),
          b.achievableSimHz.toFixed(1),
          b.measuredMemoryBytes,
          b.massErrorPct.toFixed(4),
          b.finalCfl.toFixed(4),
          b.isStable ? 'JA' : 'NEIN',
          b.seed,
        ].join(','),
      );
    }
  }

  const res = await Flow.download({
    base64: utf8ToBase64(lines.join('\n')),
    mimeType: 'text/csv',
    filename: `TinyAqua_Messdaten_${timestampSlug()}.csv`,
  });
  return res.isSuccess;
}

export async function exportMarkdownSummary(payload: {
  config: SimulationConfig;
  systemParams?: WaterSystemParams;
  latestTelemetry: TelemetrySample | null;
  benchmarks: BenchmarkResult[];
  validationResults: ValidationTestResult[];
  scalingReport: ScalingLimitReport | null;
  feschReport: FeschResearchReport | null;
  hardware: HardwareCapabilities;
}): Promise<boolean> {
  const {
    config,
    systemParams,
    latestTelemetry,
    benchmarks,
    validationResults,
    scalingReport,
    feschReport,
    hardware,
  } = payload;
  const doc = SOLVER_DOCS.find((s) => s.id === config.solverMode);

  const md: string[] = [
    '# TinyAqua – Wissenschaftlicher Forschungs- & Benchmark-Bericht',
    '',
    `- **Erstellt am:** ${new Date().toLocaleString('de-DE')}`,
    `- **Experiment-Szenario:** \`${config.presetId}\` (Seed: ${config.seed})`,
    `- **Aktives Verfahren:** ${doc ? doc.name : config.solverMode} (${doc?.classification ?? ''})`,
    `- **Auflösung:** Gitter ${config.gridSize}×${config.gridSize} | Partikel ${config.particleCount} | Voxel-Modus: ${config.voxelMode ? 'Aktiv' : 'Inaktiv'}`,
    `- **Hardware-Erkennung (Browser):** WebGL2=${hardware.webgl2Supported ? 'Ja' : 'Nein'}, WebGPU=${hardware.webgpuSupported ? 'Ja' : 'Nein'}, MaxTexture=${hardware.maxTextureSize}px, CPU-Threads=${hardware.hardwareConcurrency}`,
    '',
  ];

  if (systemParams) {
    const sys = evaluateWaterSystems(config, systemParams, latestTelemetry);
    md.push(
      '## Multiskalen-Wasseranalyse (Molekular → Global)',
      `- **Molekular & Physikalisch:** Phase=${sys.phaseLabel}, ρ(T,S)=${sys.densityKgM3.toFixed(2)} kg/m³ (Max bei ${sys.densityMaxTempC.toFixed(1)} °C), H-Brücken=${sys.hydrogenBondsPerMolecule.toFixed(2)}/H₂O, σ=${sys.surfaceTensionMNm.toFixed(1)} mN/m, μ=${sys.dynamicViscosityMPas.toFixed(2)} mPa·s`,
      `- **Chemisch (${sys.chemicalStatus}):** O₂=${sys.dissolvedOxygenActualMgL.toFixed(2)} mg/L (Sättigung ${sys.dissolvedOxygenSatMgL.toFixed(1)} mg/L), pH=${sys.phValue.toFixed(2)}, Aragonit Ω=${sys.aragoniteOmega.toFixed(2)}, Trübung=${sys.turbidityNtu.toFixed(1)} NTU`,
      `- **Ökologisch (${sys.ecologicalStatus}):** Biodiversitäts-Index=${sys.biodiversityIndex}/100, Algenblüte-Risiko=${sys.eutrophicationRiskPct}%, O₂-Stress=${sys.hypoxiaRisk}, Retentionspuffer=${sys.wetlandBufferPct}%`,
      `- **Gesellschaft & Globaler Kreislauf (${sys.waterStressClass}):** Wasserstress=${sys.waterStressPct}%, Sturzflut-Risiko=${sys.floodRiskPct}%, P=${sys.precipMmYr} mm/a, ET=${sys.evapotranspirationMmYr} mm/a, Abfluss=${sys.surfaceRunoffMmYr} mm/a, GW-Neubildung=${sys.groundwaterRechargeMmYr} mm/a`,
      '',
    );
  }

  if (doc) {
    md.push(
      '## 1. Mathematisches Modell & Quellen',
      doc.summary,
      '',
      '**Gleichungen:**',
      ...doc.governingEquations.map((eq) => `- \`${eq}\``),
      '',
      '**Wissenschaftliche Referenzen:**',
      ...doc.references.map((ref) => `- ${ref}`),
      '',
      '**Annahmen & Einschränkungen:**',
      ...doc.assumptions.map((a) => `- Annahme: ${a}`),
      ...doc.limitations.map((l) => `- Einschränkung: ${l}`),
      '',
    );
  }

  if (latestTelemetry) {
    const c = latestTelemetry.conservation;
    const a = latestTelemetry.analytical;
    const v = latestTelemetry.voxelStats;
    md.push(
      '## 2. Gemessene Erhaltungsgrößen & Verifikation [Gemessen]',
      `- **Startmasse M₀:** ${c.initialMassKg.toFixed(1)} kg | **Aktuelle Masse M(t):** ${c.currentMassKg.toFixed(1)} kg (**Fehler ΔM:** ${c.massErrorPct.toFixed(3)} %)`,
      `- **Gesamtimpuls |P|:** ${c.totalMomentumKgMs.toFixed(1)} kg·m/s`,
      `- **Energiebilanz:** E_kin = ${c.kineticEnergyJ.toFixed(1)} J, E_pot = ${c.potentialEnergyJ.toFixed(1)} J, E_ges = ${c.totalEnergyJ.toFixed(1)} J`,
      `- **Numerische Stabilität:** CFL = ${c.cflNumber.toFixed(3)}, NaN = ${c.hasNaN ? 'JA' : 'Nein'}, Status = ${c.isStable ? 'Stabil' : 'Warnung'}`,
      '',
      '## 3. Analytische Referenzwerte [Analytische Referenz]',
      `- **Hydrostatischer Druck an Messsonde (P = ρ·g·h):** ${a.hydrostaticPressureAtProbeKpa.toFixed(3)} kPa`,
      `- **Flachwasser-Wellengeschwindigkeit (c = √(g·h)):** ${a.shallowWaveCelerityMs.toFixed(3)} m/s`,
      `- **Jurin-Kapillarstieg (r = 2 mm, γ = ${config.surfaceTension} N/m, θ = ${config.contactAngleDeg}°):** ${a.jurinCapillaryRiseMm.toFixed(2)} mm`,
      `- **Ritter-Dammbruch-Frontgeschwindigkeit (2√(g·h₀)):** ${a.ritterDamFrontVelocityMs.toFixed(2)} m/s`,
      '',
      '## 4. Voxel-Speicher, RLE-Kompression & Streaming [Gemessen]',
      `- **Voxel-Volumen:** ${v.totalVoxels} Voxel (${v.solidVoxels} Fest, ${v.waterVoxels} Wasser/Eis), aktive Chunks: ${v.activeChunks}/${v.totalChunks}`,
      `- **Rohspeicher vs. RLE-komprimiert:** ${v.rawBytes} B → ${v.rleCompressedBytes} B (Faktor ${v.compressionRatio.toFixed(2)}×)`,
      `- **Aktiver Zellanteil (Adaptivität):** ${v.activeCellRatioPct.toFixed(1)} % | **Delta-Streaming:** ${v.dirtyChunkStreamBytesPerSec} B/s`,
      '',
    );
  }

  if (validationResults.length > 0) {
    md.push(
      '## 5. Wissenschaftliche Validierungs-Suite [Gemessen]',
      '',
      '| Test | Kategorie | Status | Messergebnis | Referenz |',
      '| --- | --- | :---: | --- | --- |',
    );
    for (const vr of validationResults) {
      md.push(
        `| ${vr.title} | ${vr.category} | ${vr.passed ? 'PASS' : 'FAIL'} | ${vr.measuredSummary} | ${vr.referenceSummary} |`,
      );
    }
    md.push('');
  }

  if (feschReport) {
    md.push(
      '## 6. FESCH-Systemstudie (10k–100M Voxel, Fragmentierung & Langzeit) [Gemessen]',
      '_Einordnung: Verwandt mit Tall Cells (Irving et al. 2006; Chentanez & Müller 2011), H-RLE (Houston et al. 2006) & VDB (Museth 2013)._',
      '',
      '**Gestaffelte Skalierung (Repräsentiert vs. Gespeichert vs. Aktiv vs. Simuliert):**',
      '| Stufe | Gitter | Repräsentiert | Gespeichert | Aktiv / Simuliert | FESCH RAM (KB) | Dicht-Äquiv. (MB) | Schritt (ms) | ΔM (%) |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
      ...feschReport.scaleTiers.map(
        (t) =>
          `| ${t.tierLabel} | ${t.dims} | ${t.representedVoxels} | ${t.storedVoxels} | ${t.simulatedVoxelsPerStep} | ${t.feschMemoryKb} | ${t.denseEquivalentMb.toFixed(2)} | ${t.stepMs.toFixed(3)} | ${t.massErrorPct.toFixed(5)} |`,
      ),
      '',
      '**Best-, Durchschnitts- & Worst-Case-Fragmentierung (32³ = 32.768 Voxel):**',
      '| Regime | Ø Spannen/Spalte | Dicht (B) | VDB (B) | FESCH (B) | Bewertung |',
      '| --- | ---: | ---: | ---: | ---: | --- |',
      ...feschReport.fragmentationCases.map(
        (c) =>
          `| ${c.regime} | ${c.avgSpansPerCol.toFixed(2)} | ${c.denseBytes} | ${c.vdbBytes} | ${c.feschBytes} | ${c.verdict} |`,
      ),
      '',
      '**Langzeitvalidierung (10 Minuten / 6 Stunden / 7 Tage):**',
      '| Horizont | Sim-Zeit (s) | Schritte | dt (s) | Rechenzeit (ms) | ΔM (%) | Status |',
      '| --- | ---: | ---: | ---: | ---: | ---: | :---: |',
      ...feschReport.longTermHorizons.map(
        (h) =>
          `| ${h.horizonLabel} | ${h.simulatedSeconds} | ${h.stepsExecuted} | ${h.dtSeconds} | ${h.wallClockMs.toFixed(2)} | ${h.massErrorPct.toFixed(6)} | ${h.passed ? 'PASS' : 'FAIL'} |`,
      ),
      '',
    );
  }

  if (scalingReport) {
    const pw = scalingReport.persistentWorld;
    md.push(
      '## 7. Empirische Skalierungsgrenzen (CPU & GPU), Sparse-Strukturen & Off-Screen-Welt [Gemessen]',
      `- **Gemessenes 60-Hz-Limit (CPU SWE):** ${scalingReport.maxSweCells60Hz} Zellen | **60-Hz-Limit (CPU 3D-PBF):** ${scalingReport.maxParticles60Hz} Partikel | **60-Hz-Limit (GPU SWE):** ${scalingReport.maxGpuCells60Hz > 0 ? `${scalingReport.maxGpuCells60Hz} Zellen` : 'Nicht unterstützt'}`,
      `- **GPU-Modus:** ${scalingReport.gpuFormatNote}`,
      `- **Persistente Off-Screen-Welt (${pw.totalChunks} Chunks / ${pw.worldAreaKm2.toFixed(1)} km²):** ${pw.stepMs.toFixed(3)} ms/Schritt, ${(pw.memoryBytes / 1024).toFixed(1)} KB RAM, aktiv: ${pw.activeWetChunks}/${pw.totalChunks} Chunks, ΔM = ${pw.massErrorPct.toFixed(5)} %`,
      '',
    );
    if (scalingReport.gpuLimits.length > 0) {
      md.push(
        '**WebGL2-GPGPU-SWE-Messung (Warm-up + gl.finish() Round-Trip & exakter Textur-VRAM):**',
        '| GPU-Gitter | Zellen | Schritt (ms) | VRAM (KB) | Format | 60 Hz |',
        '| --- | ---: | ---: | ---: | --- | :---: |',
        ...scalingReport.gpuLimits.map(
          (g) =>
            `| ${g.label} | ${g.activeCells} | ${g.measuredStepMs.toFixed(3)} | ${g.measuredVramKb} | ${g.textureFormat} | ${g.fits60Hz ? 'JA' : 'NEIN'} |`,
        ),
        '',
      );
    }
    if (scalingReport.dataStructures.length > 0) {
      md.push(
        '**Sparse & hierarchische Datenstrukturen (16.384 Voxel inkl. Höhlen-Aquifer):**',
        '| Struktur | RAM (Bytes) | Ersparnis | Aufbau (ms) | Iteration (ms) | Überhänge |',
        '| --- | ---: | ---: | ---: | ---: | :---: |',
        ...scalingReport.dataStructures.map(
          (d) =>
            `| ${d.name} | ${d.memoryBytes} | ${d.savingsVsDense.toFixed(2)}× | ${d.buildMs.toFixed(3)} | ${d.iterateWetMs.toFixed(3)} | ${d.supportsOverhangs ? 'JA' : 'Nein'} |`,
        ),
        '',
      );
    }
    md.push(
      '**Verlustfreie Voxel-Kompression (Bit-exakt geprüft):**',
      '| Verfahren | Bytes | Faktor | Encode (ms) | Decode (ms) | Verlustfrei |',
      '| --- | ---: | ---: | ---: | ---: | :---: |',
      ...scalingReport.compressionResults.map(
        (c) =>
          `| ${c.method} | ${c.bytes} | ${c.ratio.toFixed(2)}× | ${c.encodeMs.toFixed(3)} | ${c.decodeMs.toFixed(3)} | ${c.verifiedLossless ? 'JA' : 'FEHLER'} |`,
      ),
      '',
    );
  }

  if (benchmarks.length > 0) {
    md.push(
      '## 8. Reproduzierbare Vergleichs-Benchmarks [Gemessen via performance.now()]',
      '',
      '| Solver | Szenario | Ø Schritt (ms) | P95 (ms) | Sim-Hz | Speicher (KB) | ΔM (%) | CFL | Stabil |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |',
    );
    for (const b of benchmarks) {
      md.push(
        `| ${b.solverMode.toUpperCase()} | ${b.scenarioName} | ${b.measuredAvgStepMs.toFixed(3)} | ${b.measuredP95StepMs.toFixed(3)} | ${b.achievableSimHz.toFixed(0)} | ${(b.measuredMemoryBytes / 1024).toFixed(1)} | ${b.massErrorPct.toFixed(3)} | ${b.finalCfl.toFixed(3)} | ${b.isStable ? 'Ja' : 'Nein'} |`,
      );
    }
    md.push('');
  }

  md.push(
    '## 9. Validierungs-Audit & Korrekturprotokoll',
    ...AUDIT_CORRECTIONS.map(
      (a) => `- **${a.id} (${a.solver}):** ${a.correction} _(${a.reference})_`,
    ),
    '',
  );

  const res = await Flow.download({
    base64: utf8ToBase64(md.join('\n')),
    mimeType: 'text/markdown',
    filename: `TinyAqua_Dokumentation_${timestampSlug()}.md`,
  });
  return res.isSuccess;
}

export async function exportSolverAlgorithmCode(
  solverMode: SolverMode,
  config: SimulationConfig,
): Promise<boolean> {
  const doc = SOLVER_DOCS.find((s) => s.id === solverMode);
  const header = [
    `// ============================================================================`,
    `// TinyAqua – Portabler Engine-Referenzalgorithmus (${solverMode.toUpperCase()})`,
    `// Verfahren: ${doc?.name ?? solverMode} (${doc?.classification ?? ''})`,
    `// Exportiert am: ${new Date().toISOString()}`,
    `// Referenzen:`,
    ...(doc?.references.map((r) => `//   - ${r}`) ?? []),
    `// Gleichungen:`,
    ...(doc?.governingEquations.map((eq) => `//   - ${eq}`) ?? []),
    `// ============================================================================`,
    ``,
    `export const ENGINE_WATER_PARAMS = {`,
    `  solver: '${solverMode}',`,
    `  gravity: ${config.gravity}, // m/s^2`,
    `  waterDensity: ${config.waterDensity}, // kg/m^3`,
    `  viscosity: ${config.viscosity},`,
    `  surfaceTension: ${config.surfaceTension}, // N/m`,
    `  contactAngleDeg: ${config.contactAngleDeg},`,
    `  permeabilityKs: ${config.permeabilityKs}, // Darcy K_s`,
    `  gridSize: ${config.gridSize},`,
    `  particleCount: ${config.particleCount},`,
    `  fixedDt: 1 / 60,`,
    `} as const;`,
    ``,
  ].join('\n');

  const bodyBySolver: Record<SolverMode, string> = {
    swe: `// Kern-Schritt: 2D-Flachwassergleichungen (Virtuelles Rohr-Modell, massenerhaltend, zeitschritt-invariante Dämpfung)
export function stepShallowWater(
  n: number, dx: number, dt: number, g: number, viscosity: number,
  terrain: Float32Array, water: Float32Array,
  fluxL: Float32Array, fluxR: Float32Array, fluxT: Float32Array, fluxB: Float32Array,
  velX: Float32Array, velZ: Float32Array
) {
  const area = dx * dx;
  const factor = (dt * area * g) / dx;
  const damping = Math.exp(-viscosity * 108 * dt); // Substep-invariant
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const i = z * n + x;
      const totalH = terrain[i] + water[i];
      let fL = x > 0 ? Math.max(0, fluxL[i] * damping + factor * (totalH - terrain[i - 1] - water[i - 1])) : 0;
      let fR = x < n - 1 ? Math.max(0, fluxR[i] * damping + factor * (totalH - terrain[i + 1] - water[i + 1])) : 0;
      let fT = z > 0 ? Math.max(0, fluxT[i] * damping + factor * (totalH - terrain[i - n] - water[i - n])) : 0;
      let fB = z < n - 1 ? Math.max(0, fluxB[i] * damping + factor * (totalH - terrain[i + n] - water[i + n])) : 0;
      const sum = fL + fR + fT + fB;
      if (sum > 1e-6) {
        const k = Math.min(1, (water[i] * area) / (dt * sum));
        fL *= k; fR *= k; fT *= k; fB *= k;
      }
      fluxL[i] = fL; fluxR[i] = fR; fluxT[i] = fT; fluxB[i] = fB;
    }
  }
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const i = z * n + x;
      const inL = x > 0 ? fluxR[i - 1] : 0;
      const inR = x < n - 1 ? fluxL[i + 1] : 0;
      const inT = z > 0 ? fluxB[i - n] : 0;
      const inB = z < n - 1 ? fluxT[i + n] : 0;
      const out = fluxL[i] + fluxR[i] + fluxT[i] + fluxB[i];
      const hOld = water[i];
      const hNew = Math.max(0, hOld + (dt * (inL + inR + inT + inB - out)) / area);
      water[i] = hNew;
      const hAvg = Math.max(0.05, 0.5 * (hOld + hNew));
      velX[i] = (0.5 * (inL - fluxL[i] + fluxR[i] - inR)) / (dx * hAvg);
      velZ[i] = (0.5 * (inT - fluxT[i] + fluxB[i] - inB)) / (dx * hAvg);
    }
  }
}`,
    sph: `// Kern-Schritt: WCSPH (Monaghan 1992 / Becker & Teschner 2007 – Auditiert AUD-01)
// 1) Spatial Hash aufbauen (Zellgröße = h) -> O(N) Nachbarsuche
// 2) Dichte: rho_i = sum_j m_j * W_poly6(|r_ij|, h)
//    Tait-EOS (gamma = 7, c_s = 12 m/s): p_i = (rho_0 * c_s^2 / 7) * max(0, (rho_i / rho_0)^7 - 1)
// 3) Symmetrische Impulskräfte:
//    a_press = -sum_j m_j * (p_i / rho_i^2 + p_j / rho_j^2) * gradW_spiky
//    a_visc  =  mu * sum_j m_j * (v_j - v_i) / (rho_i * rho_j) * lapW_visc
//    a_coh   = -gamma * (1 - r/h) * r_hat
// 4) Adaptives CFL-Substepping + Symplektischer Euler: v += a * dt; x += v * dt.`,
    pbf: `// Kern-Schritt: Position Based Fluids (Macklin & Müller 2013 – Auditiert AUD-02)
// 1) Vorhersage: v_i += g * dt; x*_i = x_i + v_i * dt; Spatial Hash bauen
// 2) Iteriere (3–4x):
//    a) C_i = max(0, rho_i / rho_0 - 1)
//    b) lambda_i = -C_i / (sum_k |grad_{p_k} C_i|^2 + eps)
//    c) s_corr = -k * (W_poly6(r, h) / W_poly6(0.2*h, h))^4
//    d) delta_p_i = (1 / rho_0) * sum_j m_j * (lambda_i + lambda_j + s_corr) * gradW_spiky
//    e) x*_i += delta_p_i; Kollisions- & Randprojektion
// 3) Geschwindigkeit: v_i = (x*_i - x_i) / dt; impulserhaltende XSPH-Viskosität; x_i = x*_i.`,
    flip: `// Kern-Schritt: FLIP (Zhu & Bridson 2005 – Auditiert AUD-03)
// 1) P2G: 3-Knoten-quadratische B-Spline-Gewichte auf 3D-Gitter (m_g, u_g); u_old = u_g
// 2) Externe Kräfte (Gravitation/Wind) auf Gitter anwenden; Solid-Cell-Maskierung (u·n = 0)
// 3) Inkompressible Druckprojektion: div(u*) -> Jacobi-Poisson -> u^{n+1} = u* - (dt/rho)*grad(p)
// 4) G2P: v_p = (1 - alpha) * u_grid + alpha * (v_p + u_grid - u_old), alpha = 0.95
// 5) Advektion: x_p += v_p * dt; Rand- & Hinderniskollision.`,
    apic: `// Kern-Schritt: APIC (Jiang et al. 2015 – Auditiert AUD-03)
// 1) P2G (3-Knoten-quadratische B-Splines): (m*v)_i = sum_p w_ip * m_p * (v_p + C_p * (x_i - x_p))
// 2) Gitterkräfte + Solid-Cell-Maskierung + divergenzfreie Druckprojektion
// 3) G2P: v_p = sum_i w_ip * v_i^{n+1}
//         C_p = (4 / dx^2) * sum_i w_ip * v_i^{n+1} * (x_i - x_p)^T   (exaktes D_p^-1 = 4/dx^2)
// 4) Advektion: x_p += v_p * dt (erhält Linear- und Drehimpuls ohne FLIP-Rauschen).`,
    mpm: `// Kern-Schritt: MLS-MPM (Hu et al. 2018 – Auditiert AUD-04) – Mehrphasen Wasser/Eis
// 1) P2G (quadratische B-Splines): Druck p = -K * (J_p - 1);
//    Vollständiger symmetrischer 3x3-Cauchy-Tensor: sigma = -p*I + 2*mu(T)*dev(D_p)
//    Impuls + Spannungsforce: f_i = -sum_p V_p * (4/dx^2) * w_ip * sigma_p * (x_i - x_p)
// 2) Gitter-Integration + Solid-Cell-Randbedingungen
// 3) G2P: v_p, C_p wie in APIC; Volumenverhältnis J_p^{n+1} = J_p^n * (1 + dt * tr(C_p))
// 4) Advektion: x_p += v_p * dt.`,
    gerstner: `// Kern-Schritt: Analytisches Gerstner-Spektrum (Vertex-Shader für Spiel-Ozeane)
// Hinweis: Rein kinematisch/visuell, keine Massenerhaltung.
// eta(x,z,t) = sum_k A_k * sin(k_x*x + k_z*z - sqrt(g*|k|)*t)`,
  };

  const fullCode = header + bodyBySolver[solverMode] + '\n';
  const res = await Flow.download({
    base64: utf8ToBase64(fullCode),
    mimeType: 'text/plain',
    filename: `TinyAqua_Engine_${solverMode.toUpperCase()}_${timestampSlug()}.txt`,
  });
  return res.isSuccess;
}

export async function downloadCanvasPng(
  canvas: HTMLCanvasElement,
): Promise<boolean> {
  const dataUrl = canvas.toDataURL('image/png');
  const base64 = dataUrl.split(',')[1];
  const res = await Flow.download({
    base64,
    mimeType: 'image/png',
    filename: `TinyAqua_Snapshot_${timestampSlug()}.png`,
  });
  return res.isSuccess;
}

export async function saveCanvasToGallery(
  canvas: HTMLCanvasElement,
  presetId: string,
): Promise<string> {
  const dataUrl = canvas.toDataURL('image/png');
  const base64 = dataUrl.split(',')[1];
  const { mediaId } = await Flow.save({
    base64,
    mimeType: 'image/png',
    name: `TinyAqua_${presetId}_${timestampSlug()}`,
  });
  return mediaId;
}

export async function exportProbeCsv(
  history: Array<{
    t: number;
    depth: number;
    speed: number;
    pressureKpa: number;
    froude: number;
  }>,
  probePos: { x: number; z: number } | null,
): Promise<boolean> {
  const lines: string[] = [];
  const posMeta = probePos
    ? `# Sondenposition: x=${probePos.x.toFixed(2)}m, z=${probePos.z.toFixed(2)}m`
    : '# Sondenposition: nicht gesetzt';
  lines.push(posMeta);
  lines.push('Zeit_s,Wassertiefe_m,Geschwindigkeit_ms,Druck_kPa,Froude_Zahl');
  for (const pt of history) {
    lines.push(
      [
        pt.t.toFixed(3),
        pt.depth.toFixed(4),
        pt.speed.toFixed(4),
        pt.pressureKpa.toFixed(3),
        pt.froude.toFixed(4),
      ].join(','),
    );
  }
  const res = await Flow.download({
    base64: utf8ToBase64(lines.join('\n')),
    mimeType: 'text/csv',
    filename: `TinyAqua_Sonde_${timestampSlug()}.csv`,
  });
  return res.isSuccess;
}

export async function downloadRecordedVideo(
  blob: Blob,
  presetId: string,
): Promise<boolean> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      if (typeof reader.result === 'string') resolve(reader.result);
      else reject(new Error('Video konnte nicht kodiert werden.'));
    };
    reader.onerror = () => reject(new Error('Video-Lesefehler.'));
    reader.readAsDataURL(blob);
  });
  const base64 = dataUrl.split(',')[1] ?? '';
  const cleanPreset = presetId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 20) || 'sim';
  const res = await Flow.download({
    base64,
    mimeType: 'video/webm',
    filename: `TinyAqua_${cleanPreset}_${timestampSlug()}.webm`,
  });
  return res.isSuccess;
}

export async function downloadEngineTextFile(
  filename: string,
  content: string,
  mimeType = 'text/plain',
): Promise<boolean> {
  const res = await Flow.download({
    base64: utf8ToBase64(content),
    mimeType,
    filename,
  });
  return res.isSuccess;
}

export async function downloadEngineZipPackage(
  zipFilename: string,
  zipBytes: Uint8Array,
): Promise<boolean> {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < zipBytes.length; i += chunkSize) {
    const slice = zipBytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  const res = await Flow.download({
    base64: btoa(binary),
    mimeType: 'application/zip',
    filename: zipFilename,
  });
  return res.isSuccess;
}
