import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FlaskConical,
  Play,
  RefreshCw,
  XCircle,
} from 'lucide-react';
import { Flow } from '../platform/browser';
import { runRitterComparison } from '../services/ritterLabHelper';
import { runHydroWitnessR02Suite } from '../services/hydroWitnessValidation';
import { runHydroWitnessR03Suite } from '../services/hydroWitnessValidation2d';
import { runHydroWitnessR04Suite } from '../services/hydroWitnessValidationR04';
import { runHydroWitnessR05Suite } from '../services/hydroWitnessValidationR05';
import type { Swe1DOrder } from '../services/hydroWitnessSwe1d';

type SuiteKey = 'R0.2b' | 'R0.3' | 'R0.4c' | 'R0.5c';

type GenericCheck = {
  id: string;
  title: string;
  passed: boolean;
  toleranceSpec: string;
  measuredSummary: string;
};

type SuiteRunState = {
  key: SuiteKey;
  label: string;
  subtitle: string;
  checks: GenericCheck[];
  passedCount: number;
  totalCount: number;
  wallMs: number;
};

const SUITE_META: Array<{
  key: SuiteKey;
  label: string;
  subtitle: string;
  run: () => { checks: GenericCheck[] };
}> = [
  {
    key: 'R0.2b',
    label: 'R0.2b · 1D Konservative SWE',
    subtitle: 'Lake-at-Rest, Ritter-Konvergenz, Energie & Negativkontrollen',
    run: () => runHydroWitnessR02Suite(),
  },
  {
    key: 'R0.3',
    label: 'R0.3 · 2D Konservative SWE',
    subtitle: 'X/Z-Symmetrie, Schrägströmung, Radial-Dammbruch & CFL-Guards',
    run: () => runHydroWitnessR03Suite(),
  },
  {
    key: 'R0.4c',
    label: 'R0.4c · Vertikale Scherung & Audit',
    subtitle: 'Poiseuille, Eigenmoden, Witness-Audit (enthält bekannte NO-GO-Gates)',
    run: () => runHydroWitnessR04Suite(),
  },
  {
    key: 'R0.5c',
    label: 'R0.5c · Adaptive Modalsäule',
    subtitle: 'Kausales Fehler-Ledger, A/B-Benchmarks & Negativkontrollen',
    run: () => {
      const report = runHydroWitnessR05Suite();
      return {
        checks: report.checks.map((c) => ({
          id: c.id,
          title: `${c.group} · ${c.id}`,
          passed: c.passed,
          toleranceSpec: 'Vordeklariertes R0.5c-Verifikationsgate (siehe Bericht)',
          measuredSummary: c.summary,
        })),
      };
    },
  },
];

function yieldFrame(): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, 16));
}

export function HydroWitnessPanel({
  onToast,
}: {
  onToast?: (msg: string) => void;
}) {
  const [order, setOrder] = useState<Swe1DOrder>(2);
  const [nCells, setNCells] = useState<number>(200);
  const [targetTime, setTargetTime] = useState<number>(1.0);

  const [suiteResults, setSuiteResults] = useState<
    Partial<Record<SuiteKey, SuiteRunState>>
  >({});
  const [runningKey, setRunningKey] = useState<SuiteKey | 'all' | null>(null);
  const [expandedSuites, setExpandedSuites] = useState<Record<string, boolean>>({});

  const ritter = useMemo(
    () =>
      runRitterComparison({
        nCells,
        order,
        targetTime,
        h0: 1.4,
        gravity: 9.81,
        maxPlotPoints: 160,
      }),
    [nCells, order, targetTime],
  );

  // Build SVG coordinates for Ritter profile chart
  const chart = useMemo(() => {
    const W = 320;
    const H = 132;
    const padL = 28;
    const padR = 10;
    const padT = 12;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const xSpan = ritter.xMax - ritter.xMin;
    const yMax = ritter.h0 * 1.12;

    const sx = (x: number) => padL + ((x - ritter.xMin) / xSpan) * plotW;
    const sy = (h: number) => padT + plotH - (Math.max(0, h) / yMax) * plotH;

    const numLine = ritter.points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.hNum).toFixed(1)}`)
      .join(' ');
    const anaLine = ritter.points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.hAna).toFixed(1)}`)
      .join(' ');
    const firstX = ritter.points[0]?.x ?? ritter.xMin;
    const lastX = ritter.points[ritter.points.length - 1]?.x ?? ritter.xMax;
    const baseY = sy(0).toFixed(1);
    const numArea = `${numLine} L${sx(lastX).toFixed(1)},${baseY} L${sx(firstX).toFixed(1)},${baseY} Z`;

    return {
      W,
      H,
      padL,
      padR,
      padT,
      padB,
      sx,
      sy,
      numLine,
      anaLine,
      numArea,
      baseY: sy(0),
      damX: sx(0),
      frontAnaX: sx(ritter.front1PctAna),
      frontNumX: sx(ritter.front1PctNum),
    };
  }, [ritter]);

  const executeSingleSuite = async (key: SuiteKey) => {
    const meta = SUITE_META.find((m) => m.key === key);
    if (!meta) return;
    const t0 = performance.now();
    const res = meta.run();
    const wallMs = performance.now() - t0;
    const checks: GenericCheck[] = res.checks.map((c) => ({
      id: c.id,
      title: c.title,
      passed: c.passed,
      toleranceSpec: c.toleranceSpec,
      measuredSummary: c.measuredSummary,
    }));
    const passedCount = checks.filter((c) => c.passed).length;
    setSuiteResults((prev) => ({
      ...prev,
      [key]: {
        key,
        label: meta.label,
        subtitle: meta.subtitle,
        checks,
        passedCount,
        totalCount: checks.length,
        wallMs,
      },
    }));
    setExpandedSuites((prev) => ({ ...prev, [key]: true }));
  };

  const handleRunSuite = async (key: SuiteKey) => {
    if (runningKey) return;
    setRunningKey(key);
    await yieldFrame();
    try {
      await executeSingleSuite(key);
      onToast?.(`HydroWitness ${key} abgeschlossen`);
    } finally {
      setRunningKey(null);
    }
  };

  const handleRunAllSuites = async () => {
    if (runningKey) return;
    setRunningKey('all');
    try {
      for (const meta of SUITE_META) {
        await yieldFrame();
        await executeSingleSuite(meta.key);
      }
      onToast?.('Alle 4 HydroWitness-Forschungssuiten abgeschlossen');
    } finally {
      setRunningKey(null);
    }
  };

  const handleExportReport = async () => {
    const completedSuites = Object.values(suiteResults).filter(
      (s): s is SuiteRunState => Boolean(s),
    );
    const payload = {
      exportedAt: new Date().toISOString(),
      ritterInteractiveComparison: {
        order: ritter.order,
        nCells: ritter.nCells,
        targetTime: ritter.targetTime,
        l1H: ritter.l1H,
        l2H: ritter.l2H,
        l1Q: ritter.l1Q,
        front1PctNum: ritter.front1PctNum,
        front1PctAna: ritter.front1PctAna,
        front1PctErr: ritter.front1PctErr,
        maxInterfaceCfl: ritter.maxInterfaceCfl,
        wallMs: ritter.wallMs,
      },
      suites: completedSuites,
    };
    const json = JSON.stringify(payload, null, 2);
    const bytes = new TextEncoder().encode(json);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
      binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    }
    try {
      await Flow.download({
        base64: btoa(binary),
        mimeType: 'application/json;charset=utf-8',
        filename: `tinyaqua-hydrowitness-${Date.now()}.json`,
      });
      onToast?.('HydroWitness-Bericht als JSON exportiert');
    } catch {
      onToast?.('HydroWitness-JSON-Export fehlgeschlagen');
    }
  };

  const completedList = SUITE_META.map((m) => suiteResults[m.key]).filter(
    (s): s is SuiteRunState => Boolean(s),
  );
  const totalPassed = completedList.reduce((acc, s) => acc + s.passedCount, 0);
  const totalChecks = completedList.reduce((acc, s) => acc + s.totalCount, 0);

  return (
    <div className="space-y-3 pt-2 border-t border-slate-800/90">
      {/* Section A: Interactive 1D Ritter Analytical vs Numerical Lab */}
      <div className="rounded-xl bg-slate-900/75 border border-slate-800 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-cyan-300">
            <FlaskConical size={14} />
            <span>Ritter (1892) 1D-SWE Labor</span>
          </div>
          <span
            className="text-[10px] text-slate-400 tabular-nums"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {ritter.wallMs.toFixed(1)} ms · {ritter.steps} Schr.
          </span>
        </div>

        <p className="text-[10px] text-slate-400 leading-snug">
          Direkter Vergleich der konservativen HydroWitness-1D-SWE (HLL + Audusse)
          gegen die exakte Ritter-Dammbruch-Lösung (h₀ = 1.40 m, trockenes Bett).
        </p>

        {/* Controls */}
        <div className="grid grid-cols-3 gap-1.5">
          <div className="space-y-1">
            <div className="text-[9px] uppercase tracking-wider text-slate-500 font-semibold">
              Schema
            </div>
            <div className="grid grid-cols-2 gap-1">
              {([1, 2] as const).map((ord) => (
                <button
                  key={ord}
                  type="button"
                  onClick={() => setOrder(ord)}
                  className={`py-1 rounded text-[10px] font-semibold border cursor-pointer transition-colors ${
                    order === ord
                      ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                      : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  O{ord}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-[9px] uppercase tracking-wider text-slate-500 font-semibold">
              Gitter N
            </div>
            <div className="grid grid-cols-3 gap-0.5">
              {[100, 200, 400].map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => setNCells(n)}
                  className={`py-1 rounded text-[9px] font-semibold border tabular-nums cursor-pointer transition-colors ${
                    nCells === n
                      ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                      : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                >
                  {n}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-[9px] uppercase tracking-wider text-slate-500 font-semibold">
              Zeit T
            </div>
            <div className="grid grid-cols-3 gap-0.5">
              {[0.5, 1.0, 1.5].map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setTargetTime(t)}
                  className={`py-1 rounded text-[9px] font-semibold border tabular-nums cursor-pointer transition-colors ${
                    targetTime === t
                      ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                      : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                >
                  {t.toFixed(1)}s
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* SVG Profile Overlay */}
        <div className="rounded-lg bg-slate-950 border border-slate-800/90 p-1.5">
          <svg
            viewBox={`0 0 ${chart.W} ${chart.H}`}
            className="w-full h-32 block"
            role="img"
            aria-label="Ritter 1892 Dammbruch Profilvergleich numerisch gegen analytisch"
          >
            {/* Horizontal grid lines */}
            {[0, 0.7, 1.4].map((hVal) => {
              const y = chart.sy(hVal);
              return (
                <g key={hVal}>
                  <line
                    x1={chart.padL}
                    x2={chart.W - chart.padR}
                    y1={y}
                    y2={y}
                    stroke="#1e293b"
                    strokeWidth={1}
                  />
                  <text
                    x={chart.padL - 4}
                    y={y + 3}
                    textAnchor="end"
                    fill="#64748b"
                    fontSize={8}
                    fontFamily="'JetBrains Mono', monospace"
                  >
                    {hVal.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {/* Dam origin line x = 0 */}
            <line
              x1={chart.damX}
              x2={chart.damX}
              y1={chart.padT}
              y2={chart.baseY}
              stroke="#334155"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
            <text
              x={chart.damX}
              y={chart.H - 6}
              textAnchor="middle"
              fill="#64748b"
              fontSize={8}
              fontFamily="'JetBrains Mono', monospace"
            >
              x=0
            </text>
            <text
              x={chart.padL}
              y={chart.H - 6}
              textAnchor="start"
              fill="#64748b"
              fontSize={8}
              fontFamily="'JetBrains Mono', monospace"
            >
              -10m
            </text>
            <text
              x={chart.W - chart.padR}
              y={chart.H - 6}
              textAnchor="end"
              fill="#64748b"
              fontSize={8}
              fontFamily="'JetBrains Mono', monospace"
            >
              +10m
            </text>

            {/* 1% Front marker */}
            <line
              x1={chart.frontAnaX}
              x2={chart.frontAnaX}
              y1={chart.padT}
              y2={chart.baseY}
              stroke="#f59e0b"
              strokeOpacity={0.45}
              strokeWidth={1}
              strokeDasharray="3 2"
            />

            {/* Numerical fill + curve */}
            <path d={chart.numArea} fill="rgba(34, 211, 238, 0.14)" />
            <path
              d={chart.numLine}
              fill="none"
              stroke="#22d3ee"
              strokeWidth={1.8}
              strokeLinejoin="round"
            />

            {/* Exact Ritter analytical curve */}
            <path
              d={chart.anaLine}
              fill="none"
              stroke="#fbbf24"
              strokeWidth={1.5}
              strokeDasharray="4 2.5"
              strokeLinejoin="round"
            />
          </svg>

          <div className="flex items-center justify-between px-1 pt-1 text-[9px] text-slate-400">
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-cyan-400" />
              h_num ({order === 2 ? 'MUSCL-SSPRK2' : 'Godunov O1'})
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 border-t border-dashed border-amber-400" />
              h_Ritter (exakt)
            </span>
          </div>
        </div>

        {/* Metrics grid */}
        <div
          className="grid grid-cols-4 gap-1 text-center"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          <div className="rounded-lg bg-slate-950/90 border border-slate-800 px-1.5 py-1">
            <div className="text-[8px] text-slate-500">L₁(h)</div>
            <div className="text-[11px] font-semibold text-cyan-300 tabular-nums">
              {ritter.l1H.toFixed(4)}m
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/90 border border-slate-800 px-1.5 py-1">
            <div className="text-[8px] text-slate-500">L₁(q)</div>
            <div className="text-[11px] font-semibold text-sky-300 tabular-nums">
              {ritter.l1Q.toFixed(4)}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/90 border border-slate-800 px-1.5 py-1">
            <div className="text-[8px] text-slate-500">|Δx₁%|</div>
            <div className="text-[11px] font-semibold text-amber-300 tabular-nums">
              {ritter.front1PctErr.toFixed(3)}m
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/90 border border-slate-800 px-1.5 py-1">
            <div className="text-[8px] text-slate-500">CFL_if</div>
            <div className="text-[11px] font-semibold text-emerald-300 tabular-nums">
              {ritter.maxInterfaceCfl.toFixed(3)}
            </div>
          </div>
        </div>
      </div>

      {/* Section B: Isolated HydroWitness Verification Suites R0.2b - R0.5c */}
      <div className="rounded-xl bg-slate-900/75 border border-slate-800 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-slate-100">
              HydroWitness-Forschungssuiten (R0.2b–R0.5c)
            </div>
            <div className="text-[10px] text-slate-400">
              Isolierte CPU-Referenzmodule · offene Fehler-Gates ungeschönt
            </div>
          </div>
          {totalChecks > 0 && (
            <span
              className={`text-[10px] font-semibold px-1.5 py-0.5 rounded border tabular-nums ${
                totalPassed === totalChecks
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                  : 'bg-amber-500/15 text-amber-200 border-amber-500/35'
              }`}
              style={{ fontFamily: "'JetBrains Mono', monospace" }}
            >
              {totalPassed}/{totalChecks}
            </span>
          )}
        </div>

        <div className="flex gap-1.5">
          <button
            type="button"
            disabled={runningKey !== null}
            onClick={() => void handleRunAllSuites()}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-lg text-[11px] font-semibold bg-cyan-500/20 text-cyan-200 border border-cyan-500/40 hover:bg-cyan-500/30 disabled:opacity-50 transition-colors cursor-pointer"
          >
            {runningKey === 'all' ? (
              <RefreshCw size={12} className="animate-spin" />
            ) : (
              <Play size={12} />
            )}
            <span>
              {runningKey === 'all'
                ? 'Prüfe Suiten…'
                : 'Alle 4 Suiten ausführen'}
            </span>
          </button>

          <button
            type="button"
            onClick={() => void handleExportReport()}
            title="HydroWitness-Ergebnisse & Ritter-Profil als JSON exportieren"
            aria-label="HydroWitness-Bericht als JSON exportieren"
            className="flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg text-[11px] font-medium bg-slate-800 text-slate-200 border border-slate-700 hover:bg-slate-700 transition-colors cursor-pointer"
          >
            <Download size={12} />
            <span>JSON</span>
          </button>
        </div>

        {/* Individual Suite Cards */}
        <div className="space-y-1.5">
          {SUITE_META.map((meta) => {
            const res = suiteResults[meta.key];
            const isExpanded = Boolean(expandedSuites[meta.key]);
            const isBusy = runningKey === meta.key || runningKey === 'all';
            const allPassed = res ? res.passedCount === res.totalCount : false;

            return (
              <div
                key={meta.key}
                className="rounded-lg bg-slate-950/80 border border-slate-800 overflow-hidden"
              >
                <div className="flex items-center justify-between gap-2 px-2.5 py-2">
                  <button
                    type="button"
                    disabled={!res}
                    aria-expanded={res ? isExpanded : undefined}
                    onClick={() =>
                      setExpandedSuites((prev) => ({
                        ...prev,
                        [meta.key]: !prev[meta.key],
                      }))
                    }
                    className="flex-1 min-w-0 flex items-center gap-1.5 text-left cursor-pointer disabled:cursor-default"
                  >
                    {res ? (
                      isExpanded ? (
                        <ChevronDown size={13} className="text-slate-400 shrink-0" />
                      ) : (
                        <ChevronRight size={13} className="text-slate-400 shrink-0" />
                      )
                    ) : (
                      <AlertTriangle size={12} className="text-slate-500 shrink-0" />
                    )}
                    <div className="min-w-0">
                      <div className="text-[11px] font-semibold text-slate-100 truncate">
                        {meta.label}
                      </div>
                      <div className="text-[9px] text-slate-500 truncate">
                        {meta.subtitle}
                      </div>
                    </div>
                  </button>

                  <div className="flex items-center gap-1.5 shrink-0">
                    {res && (
                      <span
                        className={`text-[10px] font-semibold px-1.5 py-0.5 rounded tabular-nums ${
                          allPassed
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : 'bg-rose-500/15 text-rose-300'
                        }`}
                        style={{ fontFamily: "'JetBrains Mono', monospace" }}
                      >
                        {res.passedCount}/{res.totalCount}
                      </span>
                    )}
                    <button
                      type="button"
                      disabled={runningKey !== null}
                      onClick={() => void handleRunSuite(meta.key)}
                      aria-label={`Suite ${meta.key} ausführen`}
                      className="px-2 py-1 rounded text-[10px] font-semibold bg-slate-800 text-slate-200 hover:bg-slate-700 disabled:opacity-45 cursor-pointer"
                    >
                      {isBusy ? '…' : res ? 'Neu' : 'Start'}
                    </button>
                  </div>
                </div>

                {res && isExpanded && (
                  <div className="border-t border-slate-800/80 px-2.5 py-2 space-y-1.5 max-h-56 overflow-y-auto">
                    <div className="text-[9px] text-slate-500 flex justify-between">
                      <span>Laufzeit: {res.wallMs.toFixed(0)} ms</span>
                      <span>
                        {allPassed
                          ? 'Alle Gates bestanden'
                          : `${res.totalCount - res.passedCount} Gate(s) nicht bestanden (NO-GO)`}
                      </span>
                    </div>
                    {res.checks.map((c) => (
                      <div
                        key={c.id}
                        className={`rounded-md p-1.5 border text-[10px] space-y-0.5 ${
                          c.passed
                            ? 'bg-emerald-950/20 border-emerald-500/25'
                            : 'bg-rose-950/25 border-rose-500/35'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-1.5">
                          <div className="font-semibold text-slate-100 leading-tight">
                            <span
                              className="text-[9px] text-slate-400 mr-1"
                              style={{ fontFamily: "'JetBrains Mono', monospace" }}
                            >
                              {c.id}
                            </span>
                            {c.title}
                          </div>
                          {c.passed ? (
                            <CheckCircle2
                              size={12}
                              className="text-emerald-400 shrink-0 mt-0.5"
                            />
                          ) : (
                            <XCircle
                              size={12}
                              className="text-rose-400 shrink-0 mt-0.5"
                            />
                          )}
                        </div>
                        <div
                          className="text-[9px] text-slate-300 leading-snug break-words"
                          style={{ fontFamily: "'JetBrains Mono', monospace" }}
                        >
                          {c.measuredSummary}
                        </div>
                        {!c.passed && (
                          <div className="text-[9px] text-rose-300/90 leading-snug">
                            Toleranz: {c.toleranceSpec}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
