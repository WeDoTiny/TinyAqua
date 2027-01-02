import React, { useMemo } from 'react';
import {
  Atom,
  FlaskConical,
  Globe,
  Leaf,
  Users,
  AlertTriangle,
  Sparkles,
} from 'lucide-react';
import type {
  SimulationConfig,
  TelemetrySample,
  WaterSystemParams,
} from '../types';
import {
  INTERDISCIPLINARY_SCENARIOS,
  computeWaterDensity,
  evaluateWaterSystems,
} from '../services/waterSystemsModel';
import { massDensityToNumberDensityNm3 } from '../services/molecularDensity';

type WaterSystemsPanelProps = {
  config: SimulationConfig;
  systemParams: WaterSystemParams;
  telemetry: TelemetrySample | null;
  onUpdateSystemParams: (patch: Partial<WaterSystemParams>) => void;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
};

function MiniSlider({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (v: number) => void;
}) {
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-300">{label}</span>
        <span
          className="text-cyan-300 font-semibold tabular-nums"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          {step < 1 ? value.toFixed(1) : Math.round(value)} {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full h-1.5 rounded-lg appearance-none bg-slate-800 accent-cyan-400 cursor-pointer"
      />
    </div>
  );
}

function DensityAnomalySvg({
  tempC,
  salinityPsu,
}: {
  tempC: number;
  salinityPsu: number;
}) {
  const { pathD, dotX, dotY, maxTempC } = useMemo(() => {
    const w = 240;
    const h = 68;
    const tMin = -6;
    const tMax = 40;
    const pts: Array<{ t: number; rho: number }> = [];
    let rhoMin = Infinity;
    let rhoMax = -Infinity;
    let peakT = 3.98;

    for (let i = 0; i <= 46; i++) {
      const t = tMin + (i / 46) * (tMax - tMin);
      const rho = computeWaterDensity(t, salinityPsu);
      pts.push({ t, rho });
      if (rho < rhoMin) rhoMin = rho;
      if (rho > rhoMax) {
        rhoMax = rho;
        peakT = t;
      }
    }
    const span = Math.max(1, rhoMax - rhoMin);
    const mapX = (t: number) => 8 + ((t - tMin) / (tMax - tMin)) * (w - 16);
    const mapY = (rho: number) => h - 10 - ((rho - rhoMin) / span) * (h - 20);

    const d = pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${mapX(p.t).toFixed(1)} ${mapY(p.rho).toFixed(1)}`)
      .join(' ');
    const clampedT = Math.max(tMin, Math.min(tMax, tempC));
    const curRho = computeWaterDensity(clampedT, salinityPsu);

    return {
      pathD: d,
      dotX: mapX(clampedT),
      dotY: mapY(curRho),
      maxTempC: peakT,
    };
  }, [tempC, salinityPsu]);

  return (
    <div className="rounded-lg bg-slate-950/75 border border-slate-800/80 p-2">
      <div className="flex items-center justify-between text-[10px] text-slate-400 mb-1">
        <span>Dichteanomalie ρ(T) (−6 °C … 40 °C)</span>
        <span className="text-sky-300">Max bei {maxTempC.toFixed(1)} °C</span>
      </div>
      <svg viewBox="0 0 240 68" className="w-full h-[68px] overflow-visible">
        <line x1="8" y1="58" x2="232" y2="58" stroke="#1e293b" strokeWidth="1" />
        <path d={pathD} fill="none" stroke="#38bdf8" strokeWidth="2" />
        <circle cx={dotX} cy={dotY} r="4" fill="#fbbf24" stroke="#0f172a" strokeWidth="1.5" />
      </svg>
    </div>
  );
}

export const WaterSystemsPanel = React.memo(function WaterSystemsPanel({
  config,
  systemParams,
  telemetry,
  onUpdateSystemParams,
  onUpdateConfig,
}: WaterSystemsPanelProps) {
  const analysis = useMemo(
    () => evaluateWaterSystems(config, systemParams, telemetry),
    [config, systemParams, telemetry],
  );

  const applyScenario = (scenarioId: string) => {
    const sc = INTERDISCIPLINARY_SCENARIOS.find((s) => s.id === scenarioId);
    if (!sc) return;
    onUpdateSystemParams(sc.systemPatch);
    onUpdateConfig(sc.configPatch);
  };

  const handleSalinityChange = (salinityPsu: number) => {
    onUpdateSystemParams({ salinityPsu });
    const newRho = Math.round(computeWaterDensity(config.temperatureC, salinityPsu));
    onUpdateConfig({ waterDensity: Math.max(910, Math.min(1100, newRho)) });
  };

  const handleSealingChange = (urbanSealingPct: number) => {
    onUpdateSystemParams({ urbanSealingPct });
    // Couple urban sealing inversely to Darcy soil permeability in the live 3D solver
    const ks = Math.max(0.01, Number(((1 - urbanSealingPct / 100) * 0.22).toFixed(3)));
    onUpdateConfig({ permeabilityKs: ks });
  };

  const badgeTone = (status: string) => {
    if (status === 'Optimal' || status === 'Stabil' || status === 'Kein Stress') {
      return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
    }
    if (status === 'Belastet' || status === 'Gefährdet' || status === 'Mäßig') {
      return 'bg-amber-500/15 text-amber-300 border-amber-500/30';
    }
    return 'bg-rose-500/15 text-rose-300 border-rose-500/30';
  };

  const f = analysis.globalCycleFlux1000Km3Yr;

  return (
    <div className="space-y-4">
      {/* Scale Ladder Header */}
      <section className="rounded-xl bg-slate-900/70 border border-slate-800/90 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h3
            className="text-xs font-bold uppercase tracking-wider text-cyan-300 flex items-center gap-1.5"
            style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}
          >
            <Globe size={14} />
            Multiskalen-Wasserforschung
          </h3>
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-200 font-mono">
            0.3 nm → 10⁴ km
          </span>
        </div>
        <p className="text-[11px] leading-relaxed text-slate-300">
          Koppelt die laufende 3D-Hydrodynamik live an molekulare Bindungen, Wasserchemie,
          aquatische Ökosysteme und den globalen Wasserkreislauf.
        </p>
        <div className="grid grid-cols-4 gap-1 text-center text-[9px] font-medium">
          <div className="rounded-md bg-sky-500/10 border border-sky-500/25 py-1 text-sky-300">
            Molekular
            <div className="text-[8px] text-slate-400">H₂O · nm</div>
          </div>
          <div className="rounded-md bg-violet-500/10 border border-violet-500/25 py-1 text-violet-300">
            Chemisch
            <div className="text-[8px] text-slate-400">pH · O₂</div>
          </div>
          <div className="rounded-md bg-emerald-500/10 border border-emerald-500/25 py-1 text-emerald-300">
            Ökologisch
            <div className="text-[8px] text-slate-400">Habitat</div>
          </div>
          <div className="rounded-md bg-amber-500/10 border border-amber-500/25 py-1 text-amber-300">
            Gesellschaft
            <div className="text-[8px] text-slate-400">Kreislauf</div>
          </div>
        </div>
      </section>

      {/* Interdisciplinary Scenarios */}
      <section className="space-y-1.5">
        <h4 className="text-[11px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
          <Sparkles size={12} className="text-cyan-400" />
          Interdisziplinäre Forschungsszenarien
        </h4>
        <div className="space-y-1.5">
          {INTERDISCIPLINARY_SCENARIOS.map((sc) => (
            <button
              key={sc.id}
              type="button"
              onClick={() => applyScenario(sc.id)}
              className="w-full text-left p-2.5 rounded-xl bg-slate-900/65 border border-slate-800 hover:border-cyan-500/50 hover:bg-slate-900 transition-all cursor-pointer"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-100">{sc.title}</span>
                <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300 shrink-0">
                  {sc.scaleTag}
                </span>
              </div>
              <p className="text-[10px] text-slate-400 mt-1 leading-snug">{sc.summary}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Coupled Environmental & Societal Controls */}
      <section className="rounded-xl bg-slate-900/60 border border-slate-800/80 p-3 space-y-2.5">
        <h4 className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
          Gekoppelte Umwelt- &amp; Gesellschaftsparameter
        </h4>
        <MiniSlider
          label="Salinität (Süßwasser ↔ Ozean)"
          value={systemParams.salinityPsu}
          min={0}
          max={40}
          step={0.5}
          unit="PSU"
          onChange={handleSalinityChange}
        />
        <MiniSlider
          label="Atmosphärisches CO₂"
          value={systemParams.co2Ppm}
          min={280}
          max={850}
          step={10}
          unit="ppm"
          onChange={(co2Ppm) => onUpdateSystemParams({ co2Ppm })}
        />
        <MiniSlider
          label="Nährstoff- & Düngereintrag"
          value={systemParams.nutrientLoadMgL}
          min={0}
          max={25}
          step={0.5}
          unit="mg/L"
          onChange={(nutrientLoadMgL) => onUpdateSystemParams({ nutrientLoadMgL })}
        />
        <MiniSlider
          label="Bodenversiegelung (koppelt Darcy-Permeabilität)"
          value={systemParams.urbanSealingPct}
          min={0}
          max={95}
          step={1}
          unit="%"
          onChange={handleSealingChange}
        />
        <MiniSlider
          label="Menschliche Wasserentnahme"
          value={systemParams.humanWithdrawalMmYr}
          min={20}
          max={850}
          step={10}
          unit="mm/a"
          onChange={(humanWithdrawalMmYr) => onUpdateSystemParams({ humanWithdrawalMmYr })}
        />
        <MiniSlider
          label="Globale Erwärmung (ΔT)"
          value={systemParams.globalWarmingDeltaC}
          min={0}
          max={4.5}
          step={0.1}
          unit="°C"
          onChange={(globalWarmingDeltaC) => onUpdateSystemParams({ globalWarmingDeltaC })}
        />
      </section>

      {/* 1. Molecular & Physical Context */}
      <section className="rounded-xl bg-slate-900/60 border border-sky-500/25 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-bold text-sky-300 flex items-center gap-1.5">
            <Atom size={14} />
            1. Molekular &amp; Physikalisch
          </h4>
          <span className="text-[10px] text-slate-300 font-mono">{analysis.phaseLabel}</span>
        </div>
        <DensityAnomalySvg tempC={config.temperatureC} salinityPsu={systemParams.salinityPsu} />
        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">Dichte ρ &amp; Moleküldichte n</div>
            <div className="font-mono font-semibold text-slate-100 tabular-nums">
              {analysis.densityKgM3.toFixed(1)} kg/m³
            </div>
            <div className="font-mono text-[10px] text-cyan-300 tabular-nums">
              {config.temperatureC >= 100
                ? '0.019 H₂O/nm³'
                : `${massDensityToNumberDensityNm3(analysis.densityKgM3).toFixed(2)} H₂O/nm³`}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">H-Brücken / H₂O</div>
            <div className="font-mono font-semibold text-sky-300">
              {analysis.hydrogenBondsPerMolecule.toFixed(2)} · 1.85 D
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">Oberflächenspannung</div>
            <div className="font-mono font-semibold text-slate-100">
              {analysis.surfaceTensionMNm.toFixed(1)} mN/m
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">Dyn. Viskosität / Gefrierpkt.</div>
            <div className="font-mono font-semibold text-slate-100">
              {analysis.dynamicViscosityMPas.toFixed(2)} mPa·s · {analysis.freezingPointC.toFixed(1)}°C
            </div>
          </div>
        </div>
      </section>

      {/* 2. Chemical Context */}
      <section className="rounded-xl bg-slate-900/60 border border-violet-500/25 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-bold text-violet-300 flex items-center gap-1.5">
            <FlaskConical size={14} />
            2. Chemisches Gleichgewicht
          </h4>
          <span
            className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold ${badgeTone(analysis.chemicalStatus)}`}
          >
            {analysis.chemicalStatus}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">Gelöster Sauerstoff (O₂)</div>
            <div className="font-mono font-semibold text-slate-100">
              {analysis.dissolvedOxygenActualMgL.toFixed(2)} mg/L
            </div>
            <div className="text-[9px] text-slate-400">
              Sättigung {analysis.dissolvedOxygenSatMgL.toFixed(1)} mg/L ({Math.round(analysis.oxygenSaturationPct)}%)
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">pH-Wert &amp; Aragonit Ω</div>
            <div className="font-mono font-semibold text-violet-200">
              pH {analysis.phValue.toFixed(2)} · Ω {analysis.aragoniteOmega.toFixed(2)}
            </div>
            <div className="text-[9px] text-slate-400">
              {analysis.aragoniteOmega < 1.0
                ? 'Korrosiv (Kalkauflösung)'
                : analysis.aragoniteOmega < 2.5
                  ? 'Versauerungsstress'
                  : 'Puffer stabil'}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2 col-span-2 flex items-center justify-between">
            <span className="text-[10px] text-slate-400">
              Sediment- &amp; Nährstofftrübung (Live aus 3D-Erosion)
            </span>
            <span className="font-mono font-semibold text-amber-200">
              {analysis.turbidityNtu.toFixed(1)} NTU
            </span>
          </div>
        </div>
      </section>

      {/* 3. Ecological Context */}
      <section className="rounded-xl bg-slate-900/60 border border-emerald-500/25 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
            <Leaf size={14} />
            3. Ökologie &amp; Aquatische Habitate
          </h4>
          <span
            className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold ${badgeTone(analysis.ecologicalStatus)}`}
          >
            {analysis.ecologicalStatus}
          </span>
        </div>
        <div className="space-y-1.5 text-[11px]">
          <div className="flex items-center justify-between">
            <span className="text-slate-300">Biodiversitäts- &amp; Habitat-Index</span>
            <span className="font-mono font-semibold text-emerald-300">
              {analysis.biodiversityIndex} / 100
            </span>
          </div>
          <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-rose-500 via-amber-400 to-emerald-400 transition-all"
              style={{ width: `${analysis.biodiversityIndex}%` }}
            />
          </div>
        </div>
        <div className="grid grid-cols-3 gap-1.5 text-[10px]">
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-slate-400">Algenblüte</div>
            <div className="font-mono font-semibold text-amber-300">
              {analysis.eutrophicationRiskPct}%
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-slate-400">O₂-Stress</div>
            <div className="font-mono font-semibold text-slate-100 truncate">
              {analysis.hypoxiaRisk}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-slate-400">Retentionspuffer</div>
            <div className="font-mono font-semibold text-cyan-300">
              {analysis.wetlandBufferPct}%
            </div>
          </div>
        </div>
      </section>

      {/* 4. Societal & Global Hydrological Cycle */}
      <section className="rounded-xl bg-slate-900/60 border border-amber-500/25 p-3 space-y-2.5">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-bold text-amber-300 flex items-center gap-1.5">
            <Users size={14} />
            4. Gesellschaft &amp; Globaler Wasserkreislauf
          </h4>
          <span
            className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold ${badgeTone(analysis.waterStressClass)}`}
          >
            {analysis.waterStressClass}
          </span>
        </div>

        {/* Global Hydrological Cycle SVG Schematic */}
        <div className="rounded-lg bg-slate-950/80 border border-slate-800/80 p-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400 mb-1">
            <span>Globaler Fluss (10³ km³/a · Trenberth-Bilanz)</span>
            <span className="text-amber-300">
              Extremregen +{analysis.clausiusClapeyronBoostPct}% (C.-C.)
            </span>
          </div>
          <svg viewBox="0 0 260 76" className="w-full h-[76px]">
            {/* Ocean & Land blocks */}
            <rect x="6" y="48" width="112" height="22" rx="4" fill="#0c4a6e" />
            <text x="62" y="62" textAnchor="middle" fill="#bae6fd" fontSize="8" fontWeight="600">
              Ozean
            </text>
            <rect x="136" y="44" width="118" height="26" rx="4" fill="#292524" stroke="#57534e" />
            <text x="195" y="60" textAnchor="middle" fill="#e7e5e4" fontSize="8" fontWeight="600">
              Land &amp; Gesellschaft
            </text>
            {/* Clouds */}
            <rect x="28" y="6" width="204" height="18" rx="9" fill="#1e293b" stroke="#38bdf8" strokeOpacity="0.4" />
            <text x="130" y="18" textAnchor="middle" fill="#e0f2fe" fontSize="7.5">
              Atmosphäre · Feuchtetransport → +{f.riverRunoff}
            </text>
            {/* Arrows / Flux numbers */}
            <text x="36" y="38" textAnchor="middle" fill="#38bdf8" fontSize="8" fontWeight="600">
              ↑ {f.oceanEvap}
            </text>
            <text x="90" y="38" textAnchor="middle" fill="#7dd3fc" fontSize="8" fontWeight="600">
              ↓ {f.oceanPrecip}
            </text>
            <text x="164" y="37" textAnchor="middle" fill="#34d399" fontSize="8" fontWeight="600">
              ↓ {f.landPrecip}
            </text>
            <text x="224" y="37" textAnchor="middle" fill="#fbbf24" fontSize="8" fontWeight="600">
              ↑ {f.landEvap}
            </text>
            <text x="127" y="56" textAnchor="middle" fill="#22d3ee" fontSize="7.5" fontWeight="700">
              ←{f.riverRunoff}
            </text>
          </svg>
        </div>

        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">Regionale Bilanz (mm/a)</div>
            <div className="font-mono text-[10px] text-slate-200 mt-0.5">
              P {analysis.precipMmYr} · ET {analysis.evapotranspirationMmYr}
            </div>
            <div className="font-mono text-[10px] text-cyan-300">
              Abfluss {analysis.surfaceRunoffMmYr} · GW {analysis.groundwaterRechargeMmYr}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2">
            <div className="text-[10px] text-slate-400">Wasserstress &amp; Flutrisiko</div>
            <div className="font-mono font-semibold text-amber-300">
              Stress {analysis.waterStressPct}%
            </div>
            <div className="font-mono text-[10px] text-rose-300 flex items-center gap-1">
              <AlertTriangle size={10} />
              Sturzflut {analysis.floodRiskPct}%
            </div>
          </div>
        </div>
      </section>
    </div>
  );
});
