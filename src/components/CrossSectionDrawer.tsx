import React, { useEffect, useMemo, useState } from 'react';
import { Activity, X } from 'lucide-react';
import {
  compareSliceToRitter1892,
  computeCfdMissionDiagnostics,
  type CfdMissionDiagnostics,
  type FlowRegimeLabel,
} from '../services/cfdDiagnostics';
import {
  sampleCrossSection,
  type CrossSectionAxis,
  type CrossSectionSnapshot,
} from '../services/crossSectionSampler';
import { WORLD_SIZE, type WaterEngine } from '../services/waterEngine';
import type { SimulationConfig } from '../types';

type CrossSectionDrawerProps = {
  engineRef: React.MutableRefObject<WaterEngine>;
  config: SimulationConfig;
  probePos: { x: number; z: number } | null;
  onClose: () => void;
};

function formatCompactSci(val: number): string {
  if (!Number.isFinite(val) || val < 1e-3) return '0';
  if (val >= 1e6) return `${(val / 1e6).toFixed(2)}M`;
  if (val >= 1e3) return `${(val / 1e3).toFixed(1)}k`;
  return val.toFixed(0);
}

function regimeTone(regime: FlowRegimeLabel): string {
  switch (regime) {
    case 'Superkritisch':
      return 'text-rose-300';
    case 'Transkritisch':
      return 'text-amber-300';
    case 'Subkritisch':
      return 'text-cyan-300';
    default:
      return 'text-sky-200/70';
  }
}

export function CrossSectionDrawer({
  engineRef,
  config,
  probePos,
  onClose,
}: CrossSectionDrawerProps) {
  const [axis, setAxis] = useState<CrossSectionAxis>('x');
  const [showVelocity, setShowVelocity] = useState(true);
  const [showRitter, setShowRitter] = useState(config.presetId === 'dam_flood');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [state, setState] = useState<{
    snapshot: CrossSectionSnapshot;
    cfd: CfdMissionDiagnostics;
    damRef: { xDam: number; h0: number; elapsedSec: number };
  } | null>(null);

  useEffect(() => {
    let lastSig = '';
    const capture = () => {
      const eng = engineRef.current;
      const fixedCoord =
        axis === 'x' ? (probePos?.z ?? 0) : (probePos?.x ?? 0);
      const sig = `${eng.n}:${eng.stepCount}:${eng.terrainVersion}:${eng.obstaclesVersion}:${axis}:${fixedCoord.toFixed(3)}:${config.gravity}:${config.waterDensity}:${config.surfaceTension}:${config.temperatureC}`;
      if (sig === lastSig) return;
      lastSig = sig;
      const snapshot = sampleCrossSection(
        {
          n: eng.n,
          terrain: eng.terrain,
          water: eng.water,
          groundwater: eng.groundwater,
          velX: eng.velX,
          velZ: eng.velZ,
          ice: eng.ice,
          obstacle: eng.obstacle,
          obstacleTop: eng.obstacleTop,
        },
        axis,
        fixedCoord,
        WORLD_SIZE,
        config.gravity,
      );
      const cfd = computeCfdMissionDiagnostics(
        {
          n: eng.n,
          dx: eng.dx,
          terrain: eng.terrain,
          water: eng.water,
          velX: eng.velX,
          velZ: eng.velZ,
          vorticity: eng.vorticity,
          obstacle: eng.obstacle,
          obstacleTop: eng.obstacleTop,
        },
        {
          gravity: config.gravity,
          waterDensity: config.waterDensity,
          surfaceTension: config.surfaceTension,
          temperatureC: config.temperatureC,
        },
      );
      setState({
        snapshot,
        cfd,
        damRef: eng.getDamBreakReference(),
      });
    };

    capture();
    const timer = window.setInterval(capture, 140);
    return () => window.clearInterval(timer);
  }, [
    axis,
    config.gravity,
    config.surfaceTension,
    config.temperatureC,
    config.waterDensity,
    engineRef,
    probePos,
  ]);

  const ritterOverlay = useMemo(() => {
    if (!state || !showRitter) return null;
    const { snapshot, damRef } = state;
    return compareSliceToRitter1892(
      snapshot.points,
      damRef.h0,
      damRef.xDam,
      damRef.elapsedSec,
      config.gravity,
    );
  }, [config.gravity, showRitter, state]);

  if (!state) return null;

  const { snapshot, cfd } = state;
  const W = 384;
  const H = 114;
  const padL = 26;
  const padR = 10;
  const padT = 10;
  const padB = 18;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const half = snapshot.worldSize * 0.5;
  const minY = Math.min(0, snapshot.minElev - 0.15);
  const maxRitterSurface = ritterOverlay
    ? Math.max(
        ...ritterOverlay.points.map(
          (rp, idx) => (snapshot.points[idx]?.bed ?? 0) + rp.depth,
        ),
      )
    : 0;
  const maxY = Math.max(minY + 1.2, snapshot.maxElev + 0.2, maxRitterSurface + 0.15);

  const sx = (coord: number) => padL + ((coord + half) / snapshot.worldSize) * plotW;
  const sy = (elev: number) =>
    padT + plotH - ((elev - minY) / (maxY - minY)) * plotH;
  const bottomY = sy(minY);

  const pts = snapshot.points;
  const bedCoords = pts.map((p) => `${sx(p.coord).toFixed(1)},${sy(p.bed).toFixed(1)}`);
  const bedPoly = `M${padL},${bottomY.toFixed(1)} L${bedCoords.join(' L')} L${(
    padL + plotW
  ).toFixed(1)},${bottomY.toFixed(1)} Z`;

  const surfCoords = pts.map(
    (p) => `${sx(p.coord).toFixed(1)},${sy(p.surface).toFixed(1)}`,
  );
  const bedReverse = [...pts]
    .reverse()
    .map((p) => `${sx(p.coord).toFixed(1)},${sy(p.bed).toFixed(1)}`);
  const waterPoly = `M${surfCoords.join(' L')} L${bedReverse.join(' L')} Z`;
  const surfaceLine = `M${surfCoords.join(' L')}`;

  const ritterLine =
    ritterOverlay && ritterOverlay.points.length === pts.length
      ? ritterOverlay.points
          .map((rp, idx) => {
            const elev = pts[idx].bed + rp.depth;
            return `${idx === 0 ? 'M' : 'L'}${sx(rp.coord).toFixed(1)},${sy(elev).toFixed(1)}`;
          })
          .join(' ')
      : null;

  const velScale = Math.max(1.5, snapshot.maxSpeed);
  const speedLine = pts
    .map((p, idx) => {
      const y = padT + plotH - (p.speed / velScale) * plotH * 0.88;
      return `${idx === 0 ? 'M' : 'L'}${sx(p.coord).toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const probeAlong =
    probePos !== null ? (axis === 'x' ? probePos.x : probePos.z) : null;
  const hoveredPt =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < pts.length ? pts[hoverIdx] : null;

  const handleSvgMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
    const t = Math.max(0, Math.min(1, (relX - padL) / plotW));
    const idx = Math.round(t * (pts.length - 1));
    setHoverIdx(idx);
  };

  return (
    <div
      data-testid="cross-section-drawer"
      className="liquid-glass-hud liquid-panel-enter w-[396px] max-w-[calc(100vw-2rem)] rounded-2xl p-3 text-sky-50 pointer-events-auto"
    >
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <Activity size={13} className="text-sky-300 shrink-0" />
          <span className="text-[11px] font-semibold text-white truncate">
            CFD-Querschnitt
          </span>
          <span
            className="text-[10px] text-sky-200/70 tabular-nums shrink-0"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {axis === 'x' ? 'z' : 'x'}={snapshot.sliceCoord.toFixed(1)}m
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {(['x', 'z'] as const).map((a) => (
            <button
              key={a}
              type="button"
              onClick={() => setAxis(a)}
              className={`liquid-btn px-1.5 py-0.5 rounded-lg text-[10px] font-semibold border cursor-pointer ${
                axis === a
                  ? 'bg-sky-400/24 border-sky-300/55 text-white'
                  : 'bg-slate-950/45 border-sky-200/15 text-sky-200/70 hover:text-white'
              }`}
            >
              {a.toUpperCase()}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setShowVelocity((v) => !v)}
            title="Strömungsgeschwindigkeit |v| ein-/ausblenden"
            className={`liquid-btn px-1.5 py-0.5 rounded-lg text-[10px] font-semibold border cursor-pointer ${
              showVelocity
                ? 'bg-amber-400/20 border-amber-300/55 text-amber-100'
                : 'bg-slate-950/45 border-sky-200/15 text-sky-200/70 hover:text-white'
            }`}
          >
            |v|
          </button>
          <button
            type="button"
            onClick={() => setShowRitter((v) => !v)}
            title="Analytische Ritter-Dammbruch-Referenz (1892) überlagern"
            className={`liquid-btn px-1.5 py-0.5 rounded-lg text-[10px] font-semibold border cursor-pointer ${
              showRitter
                ? 'bg-emerald-400/20 border-emerald-300/55 text-emerald-100'
                : 'bg-slate-950/45 border-sky-200/15 text-sky-200/70 hover:text-white'
            }`}
          >
            Ritter
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Querschnitt schließen"
            className="liquid-btn p-1 rounded-lg text-sky-200/70 hover:text-white hover:bg-sky-300/15 cursor-pointer"
          >
            <X size={13} />
          </button>
        </div>
      </div>

      {/* Live cursor or Ritter analytical error strip */}
      <div
        className="flex items-center justify-between gap-2 text-[9.5px] text-sky-200/80 mb-1.5 tabular-nums whitespace-nowrap"
        style={{ fontFamily: "'JetBrains Mono', monospace" }}
      >
        {hoveredPt ? (
          <span className="truncate">
            {axis}={hoveredPt.coord.toFixed(2)}m · h={hoveredPt.depth.toFixed(2)}m · |v|={hoveredPt.speed.toFixed(2)}m/s · Fr={hoveredPt.froude.toFixed(2)}
          </span>
        ) : (
          <span className={`truncate ${regimeTone(cfd.regime)}`}>
            {cfd.regime} · Sub {cfd.subcriticalPct.toFixed(0)}% · Tr {cfd.transcriticalPct.toFixed(0)}% · Sup {cfd.supercriticalPct.toFixed(0)}%
          </span>
        )}
        {ritterOverlay && !hoveredPt && (
          <span className="text-emerald-300 shrink-0">
            L2 {ritterOverlay.l2DepthM.toFixed(2)}m
          </span>
        )}
      </div>

      <div className="rounded-xl bg-[#04101d]/80 border border-sky-200/15 overflow-hidden">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-[114px] block cursor-crosshair"
          role="img"
          aria-label="Hydraulisches CFD-Höhen-, Geschwindigkeits- und Ritter-1892-Profil"
          onMouseMove={handleSvgMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          <defs>
            <linearGradient id="liquidProfileWater" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.52" />
              <stop offset="100%" stopColor="#0284c7" stopOpacity="0.16" />
            </linearGradient>
          </defs>
          {/* Reference elevation lines */}
          {[minY, (minY + maxY) * 0.5, maxY].map((val, idx) => {
            const y = sy(val);
            return (
              <g key={idx}>
                <line
                  x1={padL}
                  x2={W - padR}
                  y1={y}
                  y2={y}
                  stroke="rgba(148, 216, 245, 0.14)"
                  strokeWidth={1}
                />
                <text
                  x={padL - 3}
                  y={y + 3}
                  textAnchor="end"
                  fill="#7dd3fc"
                  fillOpacity={0.62}
                  fontSize={7.5}
                  fontFamily="'JetBrains Mono', monospace"
                >
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Water volume */}
          <path d={waterPoly} fill="url(#liquidProfileWater)" />
          <path d={surfaceLine} fill="none" stroke="#7dd3fc" strokeWidth={1.7} />

          {/* Exact Ritter (1892) Analytical Dam-Break Overlay */}
          {ritterLine && (
            <path
              d={ritterLine}
              fill="none"
              stroke="#34d399"
              strokeWidth={1.45}
              strokeDasharray="4 2.5"
            />
          )}

          {/* Bed terrain polygon */}
          <path d={bedPoly} fill="#1e2d3d" stroke="#7aa2be" strokeWidth={1.1} />

          {/* Speed overlay */}
          {showVelocity && snapshot.maxSpeed > 0.02 && (
            <path
              d={speedLine}
              fill="none"
              stroke="#fbbf24"
              strokeWidth={1.15}
              strokeDasharray="3 2"
            />
          )}

          {/* Probe marker */}
          {probeAlong !== null && (
            <line
              x1={sx(probeAlong)}
              x2={sx(probeAlong)}
              y1={padT}
              y2={bottomY}
              stroke="#fb7185"
              strokeWidth={1.1}
              strokeDasharray="2 2"
            />
          )}

          {/* Interactive hover crosshair */}
          {hoveredPt && (
            <g>
              <line
                x1={sx(hoveredPt.coord)}
                x2={sx(hoveredPt.coord)}
                y1={padT}
                y2={bottomY}
                stroke="#e0f2fe"
                strokeOpacity={0.7}
                strokeWidth={1}
              />
              <circle
                cx={sx(hoveredPt.coord)}
                cy={sy(hoveredPt.surface)}
                r={2.8}
                fill="#38bdf8"
                stroke="#ffffff"
                strokeWidth={1}
              />
            </g>
          )}

          {/* Axis ticks */}
          <text
            x={padL}
            y={H - 4}
            textAnchor="start"
            fill="#7dd3fc"
            fillOpacity={0.55}
            fontSize={7.5}
            fontFamily="'JetBrains Mono', monospace"
          >
            -{half.toFixed(0)}m
          </text>
          <text
            x={padL + plotW * 0.5}
            y={H - 4}
            textAnchor="middle"
            fill="#7dd3fc"
            fillOpacity={0.55}
            fontSize={7.5}
            fontFamily="'JetBrains Mono', monospace"
          >
            0m
          </text>
          <text
            x={padL + plotW}
            y={H - 4}
            textAnchor="end"
            fill="#7dd3fc"
            fillOpacity={0.55}
            fontSize={7.5}
            fontFamily="'JetBrains Mono', monospace"
          >
            +{half.toFixed(0)}m
          </text>
        </svg>
      </div>

      {/* Froude Regime Split Bar (3px aerospace precision bar) */}
      <div className="mt-2 h-1 w-full rounded-full bg-slate-900/80 overflow-hidden flex">
        <div
          className="h-full bg-cyan-400/85 transition-all duration-150"
          style={{ width: `${cfd.subcriticalPct}%` }}
        />
        <div
          className="h-full bg-amber-300/90 transition-all duration-150"
          style={{ width: `${cfd.transcriticalPct}%` }}
        />
        <div
          className="h-full bg-rose-400/90 transition-all duration-150"
          style={{ width: `${cfd.supercriticalPct}%` }}
        />
      </div>

      {/* 2-Row NASA CFD Diagnostics Readout (tabular-nums) */}
      <div
        className="grid grid-cols-4 gap-x-2 gap-y-1.5 mt-2 pt-1.5 border-t border-sky-200/12 text-left"
        style={{ fontFamily: "'JetBrains Mono', monospace" }}
      >
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">max h</div>
          <div className="text-[10.5px] font-semibold text-sky-300 tabular-nums">
            {snapshot.maxDepth.toFixed(2)} m
          </div>
        </div>
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">max |v|</div>
          <div className="text-[10.5px] font-semibold text-amber-300 tabular-nums">
            {snapshot.maxSpeed.toFixed(2)} m/s
          </div>
        </div>
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">max Fr</div>
          <div className={`text-[10.5px] font-semibold tabular-nums ${regimeTone(cfd.regime)}`}>
            {cfd.maxFroude.toFixed(2)}
          </div>
        </div>
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">E_ges</div>
          <div className="text-[10.5px] font-semibold text-sky-100 tabular-nums">
            {(cfd.totalEnergyJ / 1000).toFixed(1)} kJ
          </div>
        </div>

        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">Re_max</div>
          <div className="text-[10.5px] font-semibold text-cyan-200 tabular-nums">
            {formatCompactSci(cfd.maxReynolds)}
          </div>
        </div>
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">We_max</div>
          <div className="text-[10.5px] font-semibold text-indigo-200 tabular-nums">
            {formatCompactSci(cfd.maxWeber)}
          </div>
        </div>
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">Enstroph.</div>
          <div className="text-[10.5px] font-semibold text-violet-200 tabular-nums">
            {cfd.enstrophy.toFixed(1)}
          </div>
        </div>
        <div>
          <div className="text-[8px] uppercase tracking-wider text-sky-200/55">Benetzt</div>
          <div className="text-[10.5px] font-semibold text-emerald-300 tabular-nums">
            {cfd.wetAreaPct.toFixed(0)} %
          </div>
        </div>
      </div>
    </div>
  );
}
