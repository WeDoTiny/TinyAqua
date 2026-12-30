import React from 'react';
import { Activity, BookOpen, Cpu, Droplets, Layers, X } from 'lucide-react';

type IntroModalProps = {
  open: boolean;
  onClose: () => void;
};

export function IntroModal({ open, onClose }: IntroModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4">
      <div className="relative w-full max-w-lg rounded-2xl bg-[#0b1322] border border-cyan-500/30 shadow-2xl shadow-cyan-950/50 p-6 text-slate-100">
        <button
          type="button"
          onClick={onClose}
          aria-label="Schließen"
          className="absolute top-4 right-4 p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/80 transition-colors"
        >
          <X size={18} />
        </button>

        <div className="flex items-center gap-3 mb-4">
          <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-400 to-sky-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 shrink-0">
            <Droplets size={24} className="text-slate-950" />
          </div>
          <div>
            <h2
              className="text-2xl font-bold tracking-tight text-white"
              style={{ fontFamily: "'Space Grotesk', sans-serif" }}
            >
              TinyAqua
            </h2>
            <p className="text-xs text-cyan-300/90">
              Experimentelles Wasserforschungslabor · Standalone-Vorabversion
            </p>
          </div>
        </div>

        <p className="text-sm text-slate-300 leading-relaxed mb-4">
          Untersuche das Verhalten von Wasser in physikalischen, chemischen,
          ökologischen und gesellschaftlichen Kontexten. Modelle und Grafik sind experimentell. Sechs der 67 numerischen Referenzprüfungen sind derzeit nicht bestanden; keine wissenschaftliche Freigabe.
        </p>

        <div className="space-y-2.5 mb-6">
          <div className="flex items-start gap-2.5 text-xs text-slate-300">
            <Layers size={16} className="text-cyan-400 shrink-0 mt-0.5" />
            <span>
              <strong className="text-white">6 Numerische Solver + Voxel-Welt:</strong>{' '}
              SWE, SPH, PBF, FLIP, APIC, MPM (und Gerstner-Baseline) mit
              experimenteller PBR-Visualisierung und
              bidirektionalem Voxel-Modus.
            </span>
          </div>
          <div className="flex items-start gap-2.5 text-xs text-slate-300">
            <Activity size={16} className="text-emerald-400 shrink-0 mt-0.5" />
            <span>
              <strong className="text-white">Multiskalen-Systemforschung:</strong>{' '}
              Live-Kopplung von Dichteanomalie, O₂-Sättigung, CO₂/pH-Versauerung,
              Biodiversität, Wasserstress und globalem Wasserkreislauf im Tab
              <em> System</em>.
            </span>
          </div>
          <div className="flex items-start gap-2.5 text-xs text-slate-300">
            <Cpu size={16} className="text-amber-400 shrink-0 mt-0.5" />
            <span>
              <strong className="text-white">Validierung &amp; Reale Benchmarks:</strong>{' '}
              Strikte Trennung von gemessenen Simulationswerten (ΔM, Impuls,
              Energie, CFL), analytischen Referenzen (ρ·g·h, Jurin, Ritter) und
              FESCH-Skalierungsstudien.
            </span>
          </div>
          <div className="flex items-start gap-2.5 text-xs text-slate-300">
            <BookOpen size={16} className="text-sky-400 shrink-0 mt-0.5" />
            <span>
              <strong className="text-white">Dokumentation &amp; Export:</strong>{' '}
              Exportiere vollständige Forschungsberichte (JSON/CSV/Markdown)
              inkl. System-Analysen sowie portable Solver-Algorithmen (.txt).
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={onClose}
          className="w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 hover:from-cyan-400 hover:to-sky-400 text-slate-950 font-semibold text-sm transition-all shadow-lg shadow-cyan-500/20 cursor-pointer"
        >
          TinyAqua Labor starten
        </button>
      </div>
    </div>
  );
}
