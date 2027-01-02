import React from 'react';
import { BookOpen, CheckCircle, Code2, Cpu, Layers, ShieldCheck } from 'lucide-react';
import { AUDIT_CORRECTIONS, SOLVER_DOCS } from '../constants';
import type {
  BenchmarkResult,
  FeschResearchReport,
  HardwareCapabilities,
  ScalingLimitReport,
  SolverMode,
  ValidationTestResult,
} from '../types';

type DocumentationPanelProps = {
  activeSolver: SolverMode;
  hardware: HardwareCapabilities;
  benchmarks: BenchmarkResult[];
  validationResults: ValidationTestResult[];
  scalingReport: ScalingLimitReport | null;
  feschReport: FeschResearchReport | null;
  onExportCode: () => void;
};

export function DocumentationPanel({
  activeSolver,
  hardware,
  benchmarks,
  validationResults,
  scalingReport,
  feschReport,
  onExportCode,
}: DocumentationPanelProps) {
  const activeDoc =
    SOLVER_DOCS.find((s) => s.id === activeSolver) ?? SOLVER_DOCS[0];

  // Derive evidence-based recommendation from actual measured benchmarks (no fabricated numbers)
  const latestBySolver = new Map<SolverMode, BenchmarkResult>();
  for (const b of benchmarks) {
    if (!latestBySolver.has(b.solverMode)) {
      latestBySolver.set(b.solverMode, b);
    }
  }
  const sweMeas = latestBySolver.get('swe');
  const particleCandidates = (['pbf', 'sph', 'apic', 'flip', 'mpm'] as SolverMode[])
    .map((m) => latestBySolver.get(m))
    .filter((x): x is BenchmarkResult => Boolean(x))
    .sort((a, b) => a.measuredAvgStepMs - b.measuredAvgStepMs);
  const fastestNearField = particleCandidates[0];
  const deltaComp = scalingReport?.compressionResults.find(
    (c) => c.method === 'Delta-XOR + RLE',
  );
  const feschStruct = scalingReport?.dataStructures?.find((d) =>
    d.name.startsWith('FESCH'),
  );
  const worstCaseFrag = feschReport?.fragmentationCases.find((c) =>
    c.regime.startsWith('Worst-Case'),
  );
  const tier100M = feschReport?.scaleTiers.find((t) => t.tierLabel === '100M');

  return (
    <div className="space-y-3.5">
      {/* Honest Scientific Positioning of FESCH vs. Literature (No False Novelty) */}
      <section className="rounded-xl bg-slate-900/85 border border-amber-500/35 p-3 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-amber-300">
          <BookOpen size={14} />
          <span>Wissenschaftliche Einordnung: FESCH vs. Stand der Forschung</span>
        </div>
        <p className="text-[10px] text-slate-300 leading-relaxed">
          FESCH (2.5D-Spaltenintervalle + ereignisgesteuerte Queue) ist{' '}
          <strong>kein grundsätzlich neues Verfahren</strong>, sondern eine
          speichereffiziente Variante etablierter Methoden:{' '}
          <em>Tall Cells</em> (Irving et al. 2006; Chentanez &amp; Müller 2011),{' '}
          <em>H-RLE Level Sets</em> (Houston et al. 2006),{' '}
          <em>Layered Terrain</em> (Benes &amp; Forsbach 2001) und{' '}
          <em>VDB</em> (Museth 2013).
        </p>
        <div className="space-y-1 text-[10px]">
          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800 text-emerald-300/90">
            <strong>Geeignet (Best-/Durchschnittsfall, k̄ ≤ 2 Spannen/Spalte):</strong>{' '}
            Ozeane, Flüsse, Höhlen, Aquifere. Zeit O(A·k̄), Speicher O(C_wet·k̄).
            {tier100M &&
              ` Gemessen bei 100M repräsentierten Voxeln: ${tier100M.feschMemoryKb} KB RAM (${tier100M.stepMs.toFixed(2)} ms/Schritt) vs. ${tier100M.denseEquivalentMb.toFixed(1)} MB dicht.`}
          </div>
          <div className="p-2 rounded-lg bg-slate-950 border border-rose-500/30 text-rose-300/90">
            <strong>Verwerfungskriterium (Worst-Case 3D-Gischt, k̄ ≫ 4):</strong>{' '}
            Bei stark fragmentierter 3D-Turbulenz übersteigen Spannen-Metadaten + Split/Merge-Aufwand
            ein dichtes 3D-Gitter bzw. VDB.
            {worstCaseFrag &&
              ` Gemessen: ${worstCaseFrag.verdict}.`}{' '}
            Dort wird FESCH bewusst <strong>verworfen</strong> und durch lokales 3D-PBF/APIC/VDB ersetzt.
          </div>
        </div>
      </section>

      {/* Audit & Mathematical Correction Log */}
      <section className="rounded-xl bg-slate-900/85 border border-emerald-500/30 p-3 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-300">
          <CheckCircle size={14} />
          <span>Validierungs-Audit &amp; Korrekturprotokoll ({AUDIT_CORRECTIONS.length})</span>
        </div>
        <div className="space-y-2">
          {AUDIT_CORRECTIONS.map((item) => (
            <div
              key={item.id}
              className="p-2 rounded-lg bg-slate-950/80 border border-slate-800 space-y-1 text-[10px]"
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-cyan-300">
                  {item.id} · {item.solver}
                </span>
                <span className="text-slate-500 truncate max-w-[180px]">
                  {item.reference}
                </span>
              </div>
              <div className="text-rose-300/90">
                <strong>Befund:</strong> {item.defect}
              </div>
              <div className="text-emerald-300/90">
                <strong>Korrektur:</strong> {item.correction}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Evidence-Based HydroGraph-Hybrid Multi-Scale Voxel Engine Architecture */}
      <section className="rounded-xl bg-slate-900/85 border border-cyan-500/30 p-3 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
          <Layers size={14} />
          <span>Abgeleitete Architektur: FESCH / HydroGraph-Hybrid (4 Ebenen)</span>
        </div>
        <p className="text-[11px] text-slate-300 leading-relaxed">
          Erst aus den real gemessenen CPU-/GPU-Skalierungsgrenzen, Sparse-Datenstrukturen,
          Fehlernormen und Kompressionsraten ergibt sich eine konservative 4-Ebenen-Architektur
          für große dynamische Voxel-Welten:
        </p>
        <div className="space-y-1.5 text-[10px]">
          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
            <strong className="text-indigo-300 block">
              Ebene 0 (Off-Screen / Welt): Ereignisgesteuerter Sparse-HydroGraph
            </strong>
            <span className="text-slate-400">
              {scalingReport
                ? `Gemessen (${scalingReport.persistentWorld.totalChunks.toLocaleString('de-DE')} Chunks / ${scalingReport.persistentWorld.worldAreaKm2.toFixed(1)} km²): ${scalingReport.persistentWorld.stepMs.toFixed(3)} ms/Schritt, ${(scalingReport.persistentWorld.memoryBytes / 1024).toFixed(1)} KB RAM, nur ${scalingReport.persistentWorld.activeWetChunks} aktive Chunks (Wake-on-Flux, ΔM=${scalingReport.persistentWorld.massErrorPct.toFixed(4)}%).`
                : 'Starte den Skalierungs-Profiler im Bench-Tab für echte 4.096-Chunk-Messwerte.'}
            </span>
          </div>
          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
            <strong className="text-sky-300 block">
              Ebene 1 (Ozeane / Horizont): Analytisches Gerstner-Spektrum
            </strong>
            <span className="text-slate-400">
              O(1) Speicher, GPU-Vertex-Shader für endlose Ozeanwellen ohne Massentransport-Kosten.
            </span>
          </div>
          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
            <strong className="text-cyan-300 block">
              Ebene 2 (Flüsse, Fluten, Höhlen, Grundwasser): GPU-SWE + FESCH 2.5D-Spalten
            </strong>
            <span className="text-slate-400">
              {scalingReport
                ? `CPU-60Hz-Limit: ${scalingReport.maxSweCells60Hz.toLocaleString('de-DE')} Zellen${scalingReport.maxGpuCells60Hz > 0 ? ` · GPU-SWE-60Hz-Limit: ${scalingReport.maxGpuCells60Hz.toLocaleString('de-DE')} Zellen` : ''}. `
                : sweMeas
                  ? `Gemessen: Ø ${sweMeas.measuredAvgStepMs.toFixed(2)} ms/Schritt, ΔM=${sweMeas.massErrorPct.toFixed(3)}%. `
                  : ''}
              {feschStruct
                ? `FESCH 2.5D-Spalten sparen ${feschStruct.savingsVsDense.toFixed(1)}× RAM vs. 3D-Array bei geschichteten Höhlen. `
                : 'Konservative Berger-Colella-Refluxing-Übergänge (ΔM=0 %) & paarweiser Darcy-Fluss. '}
              {deltaComp
                ? `Delta-XOR+RLE: ${deltaComp.ratio.toFixed(2)}× (Bit-exakt).`
                : ''}
            </span>
          </div>
          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
            <strong className="text-emerald-300 block">
              Ebene 3 (Nahfeld / 3D-Spritzer / Eis): Lokales{' '}
              {fastestNearField
                ? fastestNearField.solverMode.toUpperCase()
                : 'PBF / APIC / MLS-MPM'}
            </strong>
            <span className="text-slate-400">
              {scalingReport
                ? `CPU-60Hz-Limit: bis ${scalingReport.maxParticles60Hz} 3D-Partikel. `
                : ''}
              {fastestNearField
                ? `Schnellster gemessener 3D-Solver: ${fastestNearField.solverMode.toUpperCase()} mit Ø ${fastestNearField.measuredAvgStepMs.toFixed(2)} ms/Schritt (${fastestNearField.particleCount} Partikel). `
                : ''}
              Konservative SWE↔Partikel-Grenzkopplung (ΔM=0 %, ΔP=0 %).
            </span>
          </div>
        </div>
        {validationResults.length > 0 && (
          <div className="text-[10px] text-emerald-300 pt-1">
            Validierungsstatus:{' '}
            {validationResults.filter((v) => v.passed).length}/
            {validationResults.length} wissenschaftliche Referenztests bestanden.
          </div>
        )}
      </section>

      {/* Active Solver Deep Documentation */}
      <section className="rounded-xl bg-slate-900/85 border border-slate-800 p-3 space-y-2.5">
        <div>
          <div className="flex items-center gap-1.5 text-xs font-bold text-white">
            <BookOpen size={14} className="text-cyan-400" />
            <span>{activeDoc.name}</span>
          </div>
          <span className="inline-block mt-1 text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300">
            {activeDoc.classification} · Kosten: {activeDoc.costTag}
          </span>
        </div>

        <p className="text-[11px] text-slate-300 leading-relaxed">
          {activeDoc.summary}
        </p>

        <div
          className="space-y-1 text-[10px] text-cyan-200 bg-slate-950/90 border border-slate-800 rounded-lg p-2"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          {activeDoc.governingEquations.map((eq) => (
            <div key={eq} className="break-words">
              {eq}
            </div>
          ))}
        </div>

        <ul className="space-y-1 text-[10px] text-slate-400 list-disc pl-4">
          {activeDoc.references.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>

        <button
          type="button"
          onClick={onExportCode}
          className="w-full py-2 px-3 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-cyan-200 text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
        >
          <Code2 size={14} />
          Engine-Algorithmus ({activeSolver.toUpperCase()}) exportieren (.txt)
        </button>
      </section>

      {/* Hardware & Data Origin Policy */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-3 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-slate-200">
          <Cpu size={14} className="text-amber-400" />
          <span>GPU-Parallelisierung &amp; Hardware-Erkennung</span>
        </div>
        <div
          className="grid grid-cols-2 gap-1.5 text-[10px]"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          <div className="p-2 rounded bg-slate-950 border border-slate-800">
            <span className="text-slate-500 block">WebGL2</span>
            <span className={hardware.webgl2Supported ? 'text-emerald-300' : 'text-rose-400'}>
              {hardware.webgl2Supported ? 'Verfügbar' : 'Nein'}
            </span>
          </div>
          <div className="p-2 rounded bg-slate-950 border border-slate-800">
            <span className="text-slate-500 block">WebGPU Compute</span>
            <span className={hardware.webgpuSupported ? 'text-emerald-300' : 'text-amber-300'}>
              {hardware.webgpuSupported ? 'API erkannt' : 'Nicht aktiv'}
            </span>
          </div>
          <div className="p-2 rounded bg-slate-950 border border-slate-800">
            <span className="text-slate-500 block">Max. Textur</span>
            <span className="text-slate-200">{hardware.maxTextureSize} px</span>
          </div>
          <div className="p-2 rounded bg-slate-950 border border-slate-800">
            <span className="text-slate-500 block">CPU-Threads</span>
            <span className="text-slate-200">{hardware.hardwareConcurrency}</span>
          </div>
        </div>
        <div className="flex items-center gap-1.5 text-[10px] text-slate-400 pt-1">
          <ShieldCheck size={12} className="text-emerald-400 shrink-0" />
          <span>
            Strikte Trennung von gemessenen Werten, analytischen Referenzen und
            visuellen Effekten. Keine erfundenen Benchmarks oder VRAM-Schätzungen.
          </span>
        </div>
      </section>

      {/* Multiscale Water Systems Documentation & Primary References */}
      <section className="rounded-xl bg-slate-900/80 border border-cyan-500/25 p-3 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-300">
          <BookOpen size={14} />
          <span>Multiskalen-Wassermodell &amp; Quellen (Tab „System“)</span>
        </div>
        <ul className="space-y-1 text-[10px] text-slate-300 list-disc pl-4 leading-relaxed">
          <li>
            <strong>Molekular / Dichteanomalie:</strong> Kell (1975) &amp; UNESCO EOS-80
            Polynom für ρ(T, S) (Dichtemaximum 3.98 °C bei 0 PSU); Vogel-Fulcher-Tammann-Viskosität.
          </li>
          <li>
            <strong>Chemie (O₂ &amp; Karbonat):</strong> Benson &amp; Krause (1984) für
            temperatur-/salinitätsabhängige O₂-Sättigung; Revelle-Puffer-Näherung nach
            Zeebe &amp; Wolf-Gladrow (2001) für pH &amp; Aragonit-Sättigung Ω.
          </li>
          <li>
            <strong>Ökologie &amp; Globaler Kreislauf:</strong> Trenberth et al. (2007)
            Basisflüsse (10³ km³/a) mit Clausius-Clapeyron-Skalierung (+7 %/K);
            Falkenmark (1989) / WRI-Wasserstress-Verhältnis W / (R + G).
          </li>
        </ul>
        <p className="text-[10px] text-slate-400 leading-relaxed">
          <strong>Modellannahme:</strong> Ökologische Indizes (Biodiversität, Algenblüte)
          und regionale Wasserbilanzen sind gekoppelte analytische Indikatormodelle aus
          den realen 3D-Simulationsgrößen (T, Strömung, Sediment, Grundwasser) und
          keine standortspezifische Feldmessung.
        </p>
      </section>

      {/* Keyboard Shortcuts & Viewport Controls Reference */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-3 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-bold text-slate-200">
          <BookOpen size={14} className="text-cyan-400" />
          <span>Bedienung &amp; Tastaturkürzel</span>
        </div>
        <div
          className="grid grid-cols-2 gap-1.5 text-[10px]"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          {[
            ['Leertaste', 'Start / Pause'],
            ['S', 'Einzelschritt (1/60 s)'],
            ['R', 'Experiment zurücksetzen'],
            ['F', 'Flutwelle auslösen'],
            ['P', 'Live-Querschnitt (X/Z)'],
            ['H', 'Kino-Vollbildmodus'],
            ['1 – 8', '3D-Werkzeuge wählen'],
            ['Maus 3', 'Kamera immer drehen'],
          ].map(([keyLabel, desc]) => (
            <div
              key={keyLabel}
              className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-slate-950 border border-slate-800"
            >
              <span className="text-cyan-300 font-semibold">{keyLabel}</span>
              <span className="text-slate-400 font-sans truncate">{desc}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
