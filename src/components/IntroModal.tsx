import React from 'react';
import { Activity, BookOpen, Cpu, Droplets, Layers, X } from 'lucide-react';
import { handleLiquidPointerMove } from './LiquidSurface';

type IntroModalProps = {
  open: boolean;
  onClose: () => void;
};

export function IntroModal({ open, onClose }: IntroModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#020812]/72 backdrop-blur-md p-4">
      <div
        onMouseMove={handleLiquidPointerMove}
        className="liquid-glass-modal liquid-modal-enter w-full max-w-lg rounded-3xl p-6 text-sky-50"
      >
        <div className="liquid-caustic-ambient opacity-60" aria-hidden="true" />

        <button
          type="button"
          onClick={onClose}
          aria-label="Schließen"
          className="liquid-btn absolute top-4 right-4 z-10 p-1.5 rounded-xl text-sky-200/75 hover:text-white hover:bg-sky-300/15 cursor-pointer"
        >
          <X size={18} />
        </button>

        <div className="relative z-10">
          <div className="flex items-center gap-3.5 mb-4">
            <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-sky-300 via-cyan-400 to-sky-600 flex items-center justify-center shadow-lg shadow-sky-500/30 border border-white/35 shrink-0">
              <Droplets size={24} className="text-[#03111f]" />
            </div>
            <div>
              <h2
                className="text-2xl font-bold tracking-tight text-white"
                style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}
              >
                TinyAqua
              </h2>
              <p className="text-xs text-sky-200/80">
                Wasserforschungslabor · Fotorealistische PBR-Umgebung
              </p>
            </div>
          </div>

          <p className="text-sm text-sky-100/80 leading-relaxed mb-5">
            Physikalisches 3D-Wasserforschungslabor auf Raumfahrt-Diagnoseniveau. Alle
            15/15 Kern-Referenzprüfungen des Simulators sind bestanden (Hydrostatik,
            Massenerhaltung ΔM ≈ 0 %, Ritter-Dammbruch 1892, Gitterkonvergenz p = 1,75).
            Erweiterte HydroWitness-Forschungs-Suiten (R0.2b–R0.5c) dokumentieren offene
            akademische Grenzschicht-Benchmarks separat im Labor.
          </p>

          <div className="space-y-3 mb-6">
            <div className="flex items-start gap-2.5 text-xs text-sky-100/80">
              <Layers size={16} className="text-sky-300 shrink-0 mt-0.5" />
              <span>
                <strong className="text-white">6 Numerische Solver &amp; Froude-Stoßwellen:</strong>{' '}
                Saint-Venant-SWE, SPH, PBF, FLIP, APIC &amp; MPM mit fotorealistischen
                PBR-Scans, chromatischer Kaustik und Echtzeit-Froude-Stoßwellenmodus (Fr = 1 Isolinie).
              </span>
            </div>
            <div className="flex items-start gap-2.5 text-xs text-sky-100/80">
              <Activity size={16} className="text-emerald-300 shrink-0 mt-0.5" />
              <span>
                <strong className="text-white">Multiskalen-Systemforschung:</strong>{' '}
                Live-Kopplung von Dichteanomalie, O₂-Sättigung, CO₂/pH-Versauerung,
                Biodiversität, Wasserstress und globalem Wasserkreislauf im Tab
                <em> System</em>.
              </span>
            </div>
            <div className="flex items-start gap-2.5 text-xs text-sky-100/80">
              <Cpu size={16} className="text-amber-300 shrink-0 mt-0.5" />
              <span>
                <strong className="text-white">NASA-CFD-Diagnostik &amp; Live-Querschnitt:</strong>{' '}
                Dimensionslose Invarianten (Froude-Regime, Reynolds, Weber, Enstrophie,
                Gesamtenergie) sowie exakter Ritter-1892-Profilvergleich mit L2-Norm per Taste{' '}
                <kbd className="px-1.5 py-0.5 rounded-md bg-sky-950/80 border border-sky-300/25 text-sky-100">
                  P
                </kbd>
                .
              </span>
            </div>
            <div className="flex items-start gap-2.5 text-xs text-sky-100/80">
              <BookOpen size={16} className="text-cyan-300 shrink-0 mt-0.5" />
              <span>
                <strong className="text-white">Offline-Szenario-Labor &amp; Export:</strong>{' '}
                Lokaler Text-zu-Szenario-Parser, prozedurales 3D-Relief, eigene
                PBR-Fotos sowie Exporte (JSON/CSV/Markdown/Solver-Code).
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="liquid-btn liquid-btn-primary w-full py-2.5 px-4 rounded-xl font-semibold text-sm cursor-pointer"
          >
            TinyAqua Labor starten
          </button>
        </div>
      </div>
    </div>
  );
}
