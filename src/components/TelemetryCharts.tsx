import React from 'react';
import type { TelemetrySample } from '../types';

type SparklineProps = {
  title: string;
  unit: string;
  color: string;
  values: number[];
  tag: 'Gemessen' | 'Analytisch';
  minFloor?: number;
};

function SparklineCard({
  title,
  unit,
  color,
  values,
  tag,
  minFloor = 0,
}: SparklineProps) {
  const width = 260;
  const height = 52;
  const latest = values.length > 0 ? values[values.length - 1] : 0;
  const maxVal = Math.max(minFloor + 0.001, ...values, 0.1);
  const minVal = Math.min(minFloor, ...values);
  const range = Math.max(0.001, maxVal - minVal);

  const points = values
    .map((v, i) => {
      const x =
        values.length <= 1 ? width : (i / (values.length - 1)) * width;
      const y = height - ((v - minVal) / range) * (height - 8) - 4;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5">
      <div className="flex items-center justify-between gap-2 mb-1">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="text-[11px] font-medium text-slate-300 truncate">
            {title}
          </span>
          <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 shrink-0">
            {tag}
          </span>
        </div>
        <span
          className="text-xs font-semibold tabular-nums shrink-0"
          style={{
            color,
            fontFamily: "'JetBrains Mono', monospace",
          }}
        >
          {latest.toFixed(2)} {unit}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-12 overflow-visible"
        preserveAspectRatio="none"
      >
        <line
          x1="0"
          y1={height * 0.5}
          x2={width}
          y2={height * 0.5}
          stroke="#1e293b"
          strokeDasharray="3 3"
          strokeWidth="1"
        />
        {values.length > 1 && (
          <polyline
            fill="none"
            stroke={color}
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
            points={points}
          />
        )}
      </svg>
    </div>
  );
}

export function TelemetryCharts({ history }: { history: TelemetrySample[] }) {
  const recent = history.slice(-60);

  return (
    <div className="space-y-2">
      <SparklineCard
        title="Physik-Schrittzeit (CPU)"
        unit="ms"
        color="#22d3ee"
        tag="Gemessen"
        values={recent.map((s) => s.physicsMs)}
      />
      <SparklineCard
        title="Massenerhaltungsfehler ΔM"
        unit="%"
        color="#a78bfa"
        tag="Gemessen"
        minFloor={-1}
        values={recent.map((s) => s.conservation.massErrorPct)}
      />
      <SparklineCard
        title="Mechanische Gesamtenergie"
        unit="J"
        color="#10b981"
        tag="Gemessen"
        values={recent.map((s) => s.conservation.totalEnergyJ)}
      />
      <SparklineCard
        title="CFL-Stabilitätszahl"
        unit=""
        color="#f59e0b"
        tag="Gemessen"
        values={recent.map((s) => s.conservation.cflNumber)}
      />
    </div>
  );
}
