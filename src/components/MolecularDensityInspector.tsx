import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Atom, Layers } from 'lucide-react';
import type { SimulationConfig, TelemetrySample, WaterSystemParams } from '../types';
import {
  H2O_MOLECULE_SPECS,
  MOLECULAR_DENSITY_PRESETS,
  computeMolecularDensityState,
  computeSingleMoleculeDetails,
  formatScientificMolecules,
  massDensityToNumberDensityNm3,
  numberDensityToMassDensityKgM3,
  type MolecularDensityState,
} from '../services/molecularDensity';

type MolecularDensityInspectorProps = {
  config: SimulationConfig;
  systemParams: WaterSystemParams;
  telemetry: TelemetrySample | null;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
  onUpdateSystemParams: (patch: Partial<WaterSystemParams>) => void;
};

type SimMolecule = {
  x: number; // 0..1 normalized in 2.0 nm box
  y: number;
  vx: number;
  vy: number;
  angle: number;
  vAngle: number;
  hexX: number;
  hexY: number;
};

type SimIon = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  charge: 1 | -1;
};

type SelectedMolTelemetry = {
  index: number;
  relSpeed: number;
  activeBonds: number;
};

const MAX_MOLECULES = 68;
const MAX_IONS = 12;
const HOH_HALF_ANGLE = (104.45 * Math.PI) / 360; // exact 52.225° half-angle
const MIN_DENSITY_KG = 700;
const MAX_DENSITY_KG = 1400;
const MIN_NM3 = Number(massDensityToNumberDensityNm3(MIN_DENSITY_KG).toFixed(2));
const MAX_NM3 = Number(massDensityToNumberDensityNm3(MAX_DENSITY_KG).toFixed(2));

function createHexagonalTargets(count: number): Array<{ x: number; y: number }> {
  // Honeycomb lattice (2D projection of hexagonal Ice Ih cages with open rings)
  const pts: Array<{ x: number; y: number }> = [];
  const scale = 0.135;
  const dx = scale * 1.5;
  const dy = scale * Math.sqrt(3);
  for (let row = -1; row <= 8; row++) {
    for (let col = -1; col <= 8; col++) {
      const cx = col * dx + 0.08;
      const cy = row * dy + (col % 2 !== 0 ? dy * 0.5 : 0) + 0.06;
      const p1 = { x: cx, y: cy };
      const p2 = { x: cx + scale * 0.5, y: cy + scale * 0.28 };
      if (p1.x > 0.04 && p1.x < 0.96 && p1.y > 0.06 && p1.y < 0.78) pts.push(p1);
      if (p2.x > 0.04 && p2.x < 0.96 && p2.y > 0.06 && p2.y < 0.78) pts.push(p2);
    }
  }
  while (pts.length < count) {
    pts.push({
      x: 0.1 + ((pts.length * 0.6180339) % 0.8),
      y: 0.1 + ((pts.length * 0.381966) % 0.66),
    });
  }
  return pts;
}

function MolecularMicroscopeCanvas({
  state,
  temperatureC,
  selectedIdx,
  onSelectMolecule,
  onSelectedTelemetry,
}: {
  state: MolecularDensityState;
  temperatureC: number;
  selectedIdx: number;
  onSelectMolecule: (index: number) => void;
  onSelectedTelemetry: (info: SelectedMolTelemetry) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const moleculesRef = useRef<SimMolecule[]>([]);
  const activeCountRef = useRef<number>(36);
  const stateRef = useRef({ state, temperatureC, selectedIdx, onSelectedTelemetry });
  stateRef.current = { state, temperatureC, selectedIdx, onSelectedTelemetry };

  const handleCanvasClick = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = (e.clientX - rect.left) / rect.width;
      const ny = (e.clientY - rect.top) / rect.height;
      const mols = moleculesRef.current;
      const count = Math.min(mols.length, activeCountRef.current);
      if (count <= 0) return;

      let bestIdx = 0;
      let bestDistSq = Infinity;
      const aspect = rect.height / rect.width;
      for (let i = 0; i < count; i++) {
        const dx = mols[i].x - nx;
        const dy = (mols[i].y - ny) * aspect;
        const dSq = dx * dx + dy * dy;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIdx = i;
        }
      }
      onSelectMolecule(bestIdx);
    },
    [onSelectMolecule],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const hexTargets = createHexagonalTargets(MAX_MOLECULES);
    const molecules: SimMolecule[] = Array.from({ length: MAX_MOLECULES }, (_, i) => {
      const gx = ((i * 0.754877666) % 0.88) + 0.06;
      const gy = ((i * 0.56984029) % 0.70) + 0.07;
      const ang = (i * 2.39996) % (Math.PI * 2);
      return {
        x: gx,
        y: gy,
        vx: Math.cos(ang) * 0.12,
        vy: Math.sin(ang) * 0.12,
        angle: ang,
        vAngle: (i % 2 === 0 ? 1 : -1) * 0.8,
        hexX: hexTargets[i % hexTargets.length].x,
        hexY: hexTargets[i % hexTargets.length].y,
      };
    });
    moleculesRef.current = molecules;

    const ions: SimIon[] = Array.from({ length: MAX_IONS }, (_, i) => ({
      x: ((i * 0.618 + 0.15) % 0.82) + 0.09,
      y: ((i * 0.414 + 0.18) % 0.64) + 0.1,
      vx: Math.cos(i * 1.9) * 0.06,
      vy: Math.sin(i * 1.9) * 0.06,
      charge: i % 2 === 0 ? 1 : -1,
    }));

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let rafId = 0;
    let lastTs = performance.now();
    let lastReportTs = 0;

    const drawFrame = (now: number) => {
      const dt = Math.min(0.04, Math.max(0.004, (now - lastTs) / 1000));
      lastTs = now;

      const {
        state: st,
        temperatureC: tC,
        selectedIdx: rawSel,
        onSelectedTelemetry: reportSel,
      } = stateRef.current;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cssW = canvas.clientWidth || 306;
      const cssH = canvas.clientHeight || 156;
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Visible molecule count scales directly with real physical number density n (H2O/nm³)
      const activeCount =
        st.phase === 'vapor'
          ? 5
          : Math.max(16, Math.min(MAX_MOLECULES, Math.round(st.moleculesPerNm3 * 1.34)));
      activeCountRef.current = activeCount;
      const selIdx = Math.max(0, Math.min(activeCount - 1, rawSel));

      const activeIons =
        st.phase === 'vapor'
          ? 0
          : Math.min(MAX_IONS, Math.round(st.saltIonsPerNm3 * 7.5));

      // Background obsidian optical field
      const bgGrad = ctx.createLinearGradient(0, 0, 0, cssH);
      if (st.phase === 'ice') {
        bgGrad.addColorStop(0, '#071426');
        bgGrad.addColorStop(1, '#0b1e36');
      } else if (st.phase === 'vapor') {
        bgGrad.addColorStop(0, '#120d16');
        bgGrad.addColorStop(1, '#0b1322');
      } else {
        bgGrad.addColorStop(0, '#04101d');
        bgGrad.addColorStop(1, '#071b2f');
      }
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, cssW, cssH);

      // Subtle 0.5 nm calibrated coordinate grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.lineWidth = 1;
      for (let gx = 1; gx < 4; gx++) {
        const x = (gx / 4) * cssW;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, cssH);
        ctx.stroke();
      }
      for (let gy = 1; gy < 3; gy++) {
        const y = (gy / 3) * cssH;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(cssW, y);
        ctx.stroke();
      }

      // Update positions according to thermodynamic phase & molecular packing
      const motionScale = reducedMotion ? 0 : 1;
      const thermalAgitation =
        st.phase === 'ice'
          ? 0.015
          : st.phase === 'vapor'
            ? 0.52 + Math.max(0, tC - 100) * 0.008
            : (0.075 + Math.max(0, tC) * 0.0024) / Math.pow(Math.max(0.7, st.buoyancyLiftRatio), 0.35);

      for (let i = 0; i < activeCount; i++) {
        const m = molecules[i];
        if (st.phase === 'ice') {
          const k = 7.5;
          const jitterX = Math.sin(now * 0.014 + i * 2.1) * 0.0035 * motionScale;
          const jitterY = Math.cos(now * 0.016 + i * 1.7) * 0.0035 * motionScale;
          m.x += ((m.hexX + jitterX - m.x) * k) * dt * motionScale + (reducedMotion ? (m.hexX - m.x) * 0.35 : 0);
          m.y += ((m.hexY + jitterY - m.y) * k) * dt * motionScale + (reducedMotion ? (m.hexY - m.y) * 0.35 : 0);
          const targetAng = (i % 3) * ((Math.PI * 2) / 3) + Math.PI / 6;
          m.angle += (targetAng - m.angle) * 4 * dt * motionScale;
        } else {
          if (st.phase === 'liquid' && motionScale > 0) {
            const minSep = 0.082 / Math.sqrt(Math.max(0.65, st.moleculesPerNm3 / 33.4));
            const minSepSq = minSep * minSep;
            for (let j = i + 1; j < activeCount; j++) {
              const o = molecules[j];
              const dx = m.x - o.x;
              const dy = (m.y - o.y) * (cssH / cssW);
              const dSq = dx * dx + dy * dy;
              if (dSq > 1e-6 && dSq < minSepSq) {
                const dist = Math.sqrt(dSq);
                const push = ((minSep - dist) / minSep) * 0.42 * dt;
                const nx = dx / dist;
                const ny = dy / dist;
                m.vx += nx * push;
                m.vy += ny * push * (cssW / cssH);
                o.vx -= nx * push;
                o.vy -= ny * push * (cssW / cssH);
              }
            }
          }

          const spd = Math.hypot(m.vx, m.vy) || 0.001;
          const desired = thermalAgitation * (0.75 + ((i * 37) % 10) * 0.05);
          const blend = st.phase === 'vapor' ? 0.06 : 0.14;
          const nextSpd = spd + (desired - spd) * blend;
          m.vx = (m.vx / spd) * nextSpd;
          m.vy = (m.vy / spd) * nextSpd;

          m.x += m.vx * dt * motionScale;
          m.y += m.vy * dt * motionScale;
          m.angle += m.vAngle * (st.phase === 'vapor' ? 3.2 : 1.0 + Math.max(0, tC) * 0.015) * dt * motionScale;

          if (m.x < 0.04) {
            m.x = 0.04;
            m.vx = Math.abs(m.vx);
          } else if (m.x > 0.96) {
            m.x = 0.96;
            m.vx = -Math.abs(m.vx);
          }
          if (m.y < 0.08) {
            m.y = 0.08;
            m.vy = Math.abs(m.vy);
          } else if (m.y > 0.78) {
            m.y = 0.78;
            m.vy = -Math.abs(m.vy);
          }
        }
      }

      for (let i = 0; i < activeIons; i++) {
        const ion = ions[i];
        ion.x += ion.vx * dt * motionScale;
        ion.y += ion.vy * dt * motionScale;
        if (ion.x < 0.07 || ion.x > 0.93) ion.vx *= -1;
        if (ion.y < 0.1 || ion.y > 0.75) ion.vy *= -1;
      }

      // Draw Hydrogen Bonds (dashed cyan links) & count live bonds on selected molecule
      let selBondCount = 0;
      if (st.phase !== 'vapor') {
        const bondDistPx = st.phase === 'ice' ? cssW * 0.168 : cssW * 0.132;
        const bondDistSq = bondDistPx * bondDistPx;
        ctx.save();
        for (let i = 0; i < activeCount; i++) {
          const ax = molecules[i].x * cssW;
          const ay = molecules[i].y * cssH;
          for (let j = i + 1; j < activeCount; j++) {
            const bx = molecules[j].x * cssW;
            const by = molecules[j].y * cssH;
            const dx = ax - bx;
            const dy = ay - by;
            const dSq = dx * dx + dy * dy;
            if (dSq < bondDistSq && dSq > 64) {
              const isSelectedEdge = i === selIdx || j === selIdx;
              if (isSelectedEdge) selBondCount++;
              const baseAlpha =
                (1 - Math.sqrt(dSq) / bondDistPx) *
                (st.phase === 'ice' ? 0.68 : Math.max(0.16, st.hydrogenBondsPerMolecule * 0.13));
              ctx.setLineDash(isSelectedEdge ? [3.5, 2] : [2.5, 2.5]);
              ctx.lineWidth = isSelectedEdge ? 1.85 : st.phase === 'ice' ? 1.3 : 0.95;
              ctx.strokeStyle = isSelectedEdge
                ? 'rgba(103, 232, 249, 0.92)'
                : st.phase === 'ice'
                  ? `rgba(125, 211, 252, ${baseAlpha.toFixed(2)})`
                  : `rgba(56, 189, 248, ${baseAlpha.toFixed(2)})`;
              ctx.beginPath();
              ctx.moveTo(ax, ay);
              ctx.lineTo(bx, by);
              ctx.stroke();
            }
          }
        }
        ctx.restore();
      }

      // Draw dissolved Na+ / Cl- ions (electrostriction cores)
      for (let i = 0; i < activeIons; i++) {
        const ion = ions[i];
        const ix = ion.x * cssW;
        const iy = ion.y * cssH;
        const isNa = ion.charge > 0;
        ctx.beginPath();
        ctx.arc(ix, iy, 12, 0, Math.PI * 2);
        ctx.strokeStyle = isNa ? 'rgba(167, 139, 250, 0.25)' : 'rgba(52, 211, 153, 0.25)';
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(ix, iy, isNa ? 4.4 : 5.4, 0, Math.PI * 2);
        ctx.fillStyle = isNa ? '#a78bfa' : '#34d399';
        ctx.fill();
      }

      // Draw H2O Molecules (O atom + two H atoms at 104.45° H-O-H bond angle)
      const bondLen = 6.2;
      const oRadius = 4.3;
      const hRadius = 2.4;

      for (let i = 0; i < activeCount; i++) {
        const m = molecules[i];
        const isSel = i === selIdx;
        const ox = m.x * cssW;
        const oy = m.y * cssH;
        const h1x = ox + Math.cos(m.angle - HOH_HALF_ANGLE) * bondLen;
        const h1y = oy + Math.sin(m.angle - HOH_HALF_ANGLE) * bondLen;
        const h2x = ox + Math.cos(m.angle + HOH_HALF_ANGLE) * bondLen;
        const h2y = oy + Math.sin(m.angle + HOH_HALF_ANGLE) * bondLen;

        // Selection ring + electric dipole vector arrow on focused molecule
        if (isSel) {
          ctx.save();
          ctx.beginPath();
          ctx.arc(ox, oy, 14.5, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(103, 232, 249, 0.92)';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          // Electric dipole moment arrow μ (pointing from O- toward H+ bisector)
          const dipLen = 15.5;
          const dx = Math.cos(m.angle);
          const dy = Math.sin(m.angle);
          const tipX = ox + dx * dipLen;
          const tipY = oy + dy * dipLen;
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.92)';
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(ox - dx * 4, oy - dy * 4);
          ctx.lineTo(tipX, tipY);
          ctx.stroke();
          // Arrow head
          ctx.fillStyle = 'rgba(251, 191, 36, 0.95)';
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - dx * 4.5 - dy * 2.4, tipY - dy * 4.5 + dx * 2.4);
          ctx.lineTo(tipX - dx * 4.5 + dy * 2.4, tipY - dy * 4.5 - dx * 2.4);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }

        // Covalent O-H sticks
        ctx.strokeStyle = isSel ? 'rgba(240, 249, 255, 0.95)' : 'rgba(226, 232, 240, 0.65)';
        ctx.lineWidth = isSel ? 1.8 : 1.4;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(h1x, h1y);
        ctx.moveTo(ox, oy);
        ctx.lineTo(h2x, h2y);
        ctx.stroke();

        // Oxygen core
        ctx.beginPath();
        ctx.arc(ox, oy, isSel ? oRadius + 0.7 : oRadius, 0, Math.PI * 2);
        ctx.fillStyle = st.phase === 'ice' ? '#38bdf8' : st.phase === 'vapor' ? '#fb923c' : '#ef4444';
        ctx.fill();

        // Specular highlight on O atom
        ctx.beginPath();
        ctx.arc(ox - 1.3, oy - 1.3, 1.3, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.5)';
        ctx.fill();

        // Hydrogen atoms
        ctx.fillStyle = '#f8fafc';
        ctx.beginPath();
        ctx.arc(h1x, h1y, isSel ? hRadius + 0.4 : hRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(h2x, h2y, isSel ? hRadius + 0.4 : hRadius, 0, Math.PI * 2);
        ctx.fill();

        // Subtle partial charge markers on focused molecule
        if (isSel) {
          ctx.font = '8.5px "JetBrains Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillStyle = '#fde68a';
          ctx.fillText('δ⁻', ox - Math.cos(m.angle) * 11, oy - Math.sin(m.angle) * 11 + 3);
        }
      }

      // Throttled live telemetry callback for the selected molecule (~4 Hz)
      if (now - lastReportTs > 240 && activeCount > 0) {
        lastReportTs = now;
        const m = molecules[selIdx];
        const mSpd = Math.hypot(m.vx, m.vy);
        const relSpd = st.phase === 'ice'
          ? 0.32 + Math.abs(Math.sin(now * 0.004 + selIdx)) * 0.14
          : Math.max(0.45, Math.min(1.85, mSpd / Math.max(0.02, thermalAgitation)));
        reportSel({
          index: selIdx,
          relSpeed: relSpd,
          activeBonds: st.phase === 'vapor' ? 0 : Math.min(4, Math.max(st.phase === 'ice' ? 4 : 0, selBondCount)),
        });
      }

      // Calibration footer scrim
      ctx.fillStyle = 'rgba(4, 11, 22, 0.84)';
      ctx.fillRect(0, cssH - 22, cssW, 22);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, cssH - 22);
      ctx.lineTo(cssW, cssH - 22);
      ctx.stroke();

      const barW = cssW * 0.20;
      const barX = cssW - barW - 10;
      const barY = cssH - 7;
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.82)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(barX, barY - 3);
      ctx.lineTo(barX, barY);
      ctx.lineTo(barX + barW, barY);
      ctx.lineTo(barX + barW, barY - 3);
      ctx.stroke();

      ctx.font = '9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = 'rgba(226, 232, 240, 0.82)';
      ctx.textAlign = 'right';
      ctx.fillText('0.5 nm', barX - 6, cssH - 7);

      ctx.textAlign = 'left';
      ctx.fillStyle = 'rgba(186, 230, 253, 0.85)';
      ctx.fillText(`H₂O #${selIdx + 1} · Klick = Info`, 8, cssH - 7);

      if (!reducedMotion) {
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <div className="relative rounded-xl overflow-hidden border border-sky-300/20 bg-slate-950">
      <canvas
        ref={canvasRef}
        data-testid="molecular-microscope-canvas"
        onClick={handleCanvasClick}
        title="Auf ein H₂O-Molekül klicken, um dessen physikalische Daten anzuzeigen"
        className="w-full h-[156px] block cursor-crosshair"
      />
    </div>
  );
}

export const MolecularDensityInspector = React.memo(function MolecularDensityInspector({
  config,
  systemParams,
  telemetry,
  onUpdateConfig,
  onUpdateSystemParams,
}: MolecularDensityInspectorProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [selectedLive, setSelectedLive] = useState<SelectedMolTelemetry>({
    index: 0,
    relSpeed: 1.0,
    activeBonds: 3,
  });

  const probePressureKpa = telemetry?.analytical.hydrostaticPressureAtProbeKpa ?? 0;
  const totalWaterVolumeM3 = useMemo(() => {
    if (!telemetry) return 12;
    const rho = Math.max(1, config.waterDensity);
    return telemetry.conservation.surfaceWaterMassKg / rho;
  }, [telemetry, config.waterDensity]);

  const molState = useMemo(
    () =>
      computeMolecularDensityState({
        waterDensityKgM3: config.waterDensity,
        temperatureC: config.temperatureC,
        salinityPsu: systemParams.salinityPsu,
        pressureKpa: probePressureKpa,
        waterVolumeM3: totalWaterVolumeM3,
      }),
    [
      config.waterDensity,
      config.temperatureC,
      systemParams.salinityPsu,
      probePressureKpa,
      totalWaterVolumeM3,
    ],
  );

  const selectedMolecule = useMemo(
    () =>
      computeSingleMoleculeDetails(
        selectedLive.index,
        molState,
        selectedLive.relSpeed,
        selectedLive.activeBonds,
      ),
    [selectedLive, molState],
  );

  const configuredNm3 = massDensityToNumberDensityNm3(config.waterDensity);
  const isMolecular3dActive = config.renderMode === 'molecular';

  const handleMolecularDensitySlider = (targetNm3: number) => {
    const nextRho = Math.round(
      Math.max(MIN_DENSITY_KG, Math.min(MAX_DENSITY_KG, numberDensityToMassDensityKgM3(targetNm3))),
    );
    onUpdateConfig({ waterDensity: nextRho });
  };

  const applyPreset = (presetId: string) => {
    const preset = MOLECULAR_DENSITY_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    onUpdateSystemParams({ salinityPsu: preset.salinityPsu });
    onUpdateConfig({
      temperatureC: preset.temperatureC,
      waterDensity: preset.waterDensity,
    });
  };

  const sliderPct = Math.max(
    0,
    Math.min(100, ((configuredNm3 - MIN_NM3) / Math.max(0.01, MAX_NM3 - MIN_NM3)) * 100),
  );

  return (
    <section
      id="molecular-density-section"
      data-testid="molecular-density-inspector"
      className="liquid-glass-section space-y-2.5"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold text-white min-w-0">
          <Atom size={13} className="text-cyan-300 shrink-0" />
          <span className="truncate">Moleküldichte & H₂O-Info</span>
        </div>
        <button
          type="button"
          data-testid="toggle-3d-molecular-mode"
          onClick={() =>
            onUpdateConfig({ renderMode: isMolecular3dActive ? 'pbr' : 'molecular' })
          }
          className={`liquid-glass-pill inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[10px] font-medium cursor-pointer whitespace-nowrap shrink-0 ${
            isMolecular3dActive ? 'liquid-glass-chip-active' : ''
          }`}
        >
          <Layers size={10} />
          <span>3D-Dichtefeld</span>
        </button>
      </div>

      {/* Live Phase & Reference Delta metadata */}
      <div className="flex items-center justify-between text-[10.5px] text-sky-100/75">
        <span className="text-white font-medium truncate">{molState.phaseLabel}</span>
        <span
          className={`tabular-nums shrink-0 ${
            molState.phase === 'vapor'
              ? 'text-amber-200'
              : molState.deltaVsMaxPct < -2
                ? 'text-sky-200'
                : 'text-emerald-200'
          }`}
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          {molState.deltaVsMaxPct >= 0 ? '+' : ''}
          {molState.deltaVsMaxPct.toFixed(1)}% vs 4 °C
        </span>
      </div>

      {/* Interactive 2.0 x 1.0 nm H2O Molecular Microscope Canvas */}
      <MolecularMicroscopeCanvas
        state={molState}
        temperatureC={config.temperatureC}
        selectedIdx={selectedIdx}
        onSelectMolecule={setSelectedIdx}
        onSelectedTelemetry={setSelectedLive}
      />

      {/* Selected H2O Molecule Information Card (Molekül-Steckbrief) */}
      <div
        data-testid="selected-molecule-card"
        className="liquid-glass-inset rounded-xl p-2 space-y-1.5"
      >
        <div className="flex items-center justify-between gap-2 text-[10.5px]">
          <span className="font-semibold text-cyan-200 whitespace-nowrap shrink-0">
            {selectedMolecule.label}
          </span>
          <span className="text-[9.5px] text-sky-100/75 truncate">
            {selectedMolecule.coordinationState}
          </span>
        </div>
        <div
          className="grid grid-cols-2 gap-x-2 gap-y-1 text-[9.5px] text-sky-100/85 tabular-nums"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          <div className="truncate">
            <span className="text-sky-200/55">v: </span>
            <span className="text-white">
              {Math.round(selectedMolecule.speedMs)} m/s ({selectedMolecule.kineticEnergyMeV.toFixed(0)} meV)
            </span>
          </div>
          <div className="truncate">
            <span className="text-sky-200/55">H-Br: </span>
            <span className="text-cyan-200">
              {selectedMolecule.activeHBonds}× ({selectedMolecule.hBondEnergyKjMol.toFixed(0)} kJ/mol)
            </span>
          </div>
          <div className="truncate">
            <span className="text-sky-200/55">O–H: </span>
            <span className="text-white">
              {selectedMolecule.ohBondNm.toFixed(3)} nm · {selectedMolecule.hohAngleDeg.toFixed(1)}°
            </span>
          </div>
          <div className="truncate">
            <span className="text-sky-200/55">μ: </span>
            <span className="text-amber-200">
              {selectedMolecule.dipoleDebye.toFixed(2)} D · δO {H2O_MOLECULE_SPECS.oxygenPartialChargeE}e
            </span>
          </div>
        </div>
        <div
          className="flex items-center justify-between gap-1 text-[9px] text-sky-100/65 border-t border-sky-200/10 pt-1 tabular-nums whitespace-nowrap"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          <span>M {H2O_MOLECULE_SPECS.molarMassGmol.toFixed(2)} g/mol</span>
          <span>r_vdW {H2O_MOLECULE_SPECS.vdwRadiusNm} nm</span>
          <span>Vₘ {molState.molarVolumeCm3Mol.toFixed(1)} cm³/mol</span>
        </div>
      </div>

      {/* Bidirectional Molecular Number Density Slider (700..1400 kg/m³ <-> 23.4..46.8 H2O/nm³) */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-[10.5px]">
          <span className="text-sky-100/85">Moleküldichte n (steuert Optik & Physik)</span>
          <span
            className="text-cyan-200 font-semibold tabular-nums"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {molState.phase === 'vapor'
              ? `${molState.moleculesPerNm3.toFixed(3)} /nm³`
              : `${molState.moleculesPerNm3.toFixed(2)} /nm³`}
          </span>
        </div>
        <input
          type="range"
          data-testid="molecular-density-slider"
          aria-label="Moleküldichte in Molekülen pro Kubiknanometer"
          min={MIN_NM3}
          max={MAX_NM3}
          step={0.1}
          value={Number(configuredNm3.toFixed(2))}
          onChange={(e) => handleMolecularDensitySlider(parseFloat(e.target.value))}
          style={{ ['--pct' as string]: `${sliderPct.toFixed(1)}%` }}
          className="liquid-slider w-full"
        />
        <div
          className="flex items-center justify-between text-[9.5px] text-sky-100/70 tabular-nums"
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          <span>{MIN_NM3.toFixed(1)}/nm³</span>
          <span className="text-white">
            ρ = {molState.effectiveMassDensityKgM3.toFixed(0)} kg/m³
          </span>
          <span>{MAX_NM3.toFixed(1)}/nm³</span>
        </div>
      </div>

      {/* 6 One-Click Molecular State Presets (Clean 2x3 Recessed Trough) */}
      <div className="liquid-glass-inset p-1 rounded-xl grid grid-cols-3 gap-0.5">
        {MOLECULAR_DENSITY_PRESETS.map((preset) => {
          const isMatch =
            Math.abs(config.temperatureC - preset.temperatureC) <= 2 &&
            Math.abs(config.waterDensity - preset.waterDensity) <= 20;
          return (
            <button
              key={preset.id}
              type="button"
              title={preset.description}
              onClick={() => applyPreset(preset.id)}
              className={`liquid-glass-chip py-1 px-1.5 rounded-lg text-[10px] font-medium cursor-pointer whitespace-nowrap truncate ${
                isMatch ? 'liquid-glass-chip-active' : ''
              }`}
            >
              {preset.shortLabel}
            </button>
          );
        })}
      </div>

      {/* Physical Effects ON & IN the Water (Unified 2x2 Hairline-Divided Trough) */}
      <div className="liquid-glass-inset rounded-xl grid grid-cols-2 overflow-hidden text-[10.5px]">
        <div className="p-2 border-r border-b border-white/[0.07] min-w-0">
          <div className="text-[9.5px] text-sky-100/65 truncate">Lichtbrechung</div>
          <div
            className="text-xs font-semibold text-cyan-200 tabular-nums whitespace-nowrap"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            n = {molState.refractiveIndexN.toFixed(4)}
          </div>
          <div
            className="text-[9px] text-sky-100/65 tabular-nums mt-0.5 truncate"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            F₀ {(molState.fresnelF0 * 100).toFixed(2)}% · Abs ×{molState.opticalAbsorptionScale.toFixed(2)}
          </div>
        </div>

        <div className="p-2 border-b border-white/[0.07] min-w-0">
          <div className="text-[9.5px] text-sky-100/65 truncate">Schall &amp; Modul K</div>
          <div
            className="text-xs font-semibold text-white tabular-nums whitespace-nowrap"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {Math.round(molState.speedOfSoundMs)}
            <span className="text-[9.5px] font-normal text-sky-100/65 ml-1">m/s</span>
          </div>
          <div
            className="text-[9px] text-sky-100/65 tabular-nums mt-0.5 truncate"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            K {molState.bulkModulusGpa.toFixed(2)} GPa · d {molState.meanSpacingNm.toFixed(2)} nm
          </div>
        </div>

        <div className="p-2 border-r border-white/[0.07] min-w-0">
          <div className="text-[9.5px] text-sky-100/65 truncate">Viskosität &amp; Auftrieb</div>
          <div
            className="text-xs font-semibold text-white tabular-nums whitespace-nowrap"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {molState.phase === 'ice'
              ? 'Festkörper'
              : `${molState.dynamicViscosityMpaS.toFixed(2)} mPa·s`}
          </div>
          <div
            className="text-[9px] text-sky-100/65 tabular-nums mt-0.5 truncate"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            Lift ×{molState.buoyancyLiftRatio.toFixed(2)} · η {molState.packingFractionPct.toFixed(1)}%
          </div>
        </div>

        <div className="p-2 min-w-0">
          <div className="text-[9.5px] text-sky-100/65 truncate">H₂O im 3D-Becken</div>
          <div
            className="text-xs font-semibold text-emerald-200 tabular-nums whitespace-nowrap"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {formatScientificMolecules(molState.totalBasinMolecules)}
          </div>
          <div
            className="text-[9px] text-sky-100/65 tabular-nums mt-0.5 truncate"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {molState.molarityMolPerL.toFixed(1)} mol/L · +{molState.hydrostaticCompressionPpm.toFixed(1)} ppm
          </div>
        </div>
      </div>
    </section>
  );
});
