export type WaterAudioTelemetryInput = {
  avgVelocityMs: number;
  maxVelocityMs: number;
  kineticEnergyJ: number;
  maxFroude: number;
  turbulenceIndex: number;
  temperatureC: number;
  isPlaying: boolean;
};

export type WaterAudioParams = {
  masterGain: number;
  rumbleGain: number;
  rumbleFreqHz: number;
  brookGain: number;
  brookFreqHz: number;
  sprayGain: number;
  sprayFreqHz: number;
  phaseWindGain: number;
  phaseWindFreqHz: number;
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Pure physics-to-acoustics mapping: translates fluid kinematics (velocity,
 * kinetic energy, Froude number, and thermodynamic phase) into calibrated
 * multi-band procedural audio gains and filter frequencies.
 */
export function computeWaterAudioParams(input: WaterAudioTelemetryInput): WaterAudioParams {
  if (!input.isPlaying) {
    return {
      masterGain: 0,
      rumbleGain: 0,
      rumbleFreqHz: 110,
      brookGain: 0,
      brookFreqHz: 520,
      sprayGain: 0,
      sprayFreqHz: 2400,
      phaseWindGain: 0,
      phaseWindFreqHz: 1200,
    };
  }

  const speedNorm = clamp(input.avgVelocityMs / 2.2, 0, 1);
  const peakNorm = clamp(input.maxVelocityMs / 5.0, 0, 1);
  const energyNorm = clamp(Math.log10(1 + Math.max(0, input.kineticEnergyJ) * 0.015) / 3.2, 0, 1);
  const froudeNorm = clamp((input.maxFroude - 0.35) / 2.4, 0, 1);
  const turbNorm = clamp(input.turbulenceIndex / 1.4, 0, 1);

  const isFrozen = input.temperatureC <= 0;
  const isSteam = input.temperatureC >= 95;
  const liquidFactor = isFrozen ? 0.14 : isSteam ? 0.35 : 1.0;

  // Deep hydrodynamic rumble (dam breaks, surge fronts, hydraulic jumps)
  const rumbleGain = clamp((0.06 + energyNorm * 0.55 + peakNorm * 0.25) * liquidFactor, 0, 0.72);
  const rumbleFreqHz = 85 + peakNorm * 145 + froudeNorm * 65;

  // Mid-band turbulent brook / sloshing babble
  const brookGain = clamp((0.05 + speedNorm * 0.42 + turbNorm * 0.24) * liquidFactor, 0, 0.62);
  const brookFreqHz = 420 + speedNorm * 740 + turbNorm * 280;

  // High-frequency breaking-wave surf & aerated foam spray
  const sprayGain = clamp((froudeNorm * 0.42 + peakNorm * 0.22) * liquidFactor, 0, 0.52);
  const sprayFreqHz = 1900 + froudeNorm * 2200;

  // Thermodynamic phase acoustics: crisp polar wind (ice) or steam hiss (boiling)
  let phaseWindGain = 0;
  let phaseWindFreqHz = 1200;
  if (isFrozen) {
    phaseWindGain = clamp(0.14 + speedNorm * 0.18, 0.1, 0.34);
    phaseWindFreqHz = 680 + Math.abs(input.temperatureC) * 14;
  } else if (isSteam) {
    phaseWindGain = clamp(0.22 + (input.temperatureC - 95) * 0.015, 0.18, 0.46);
    phaseWindFreqHz = 3400 + (input.temperatureC - 95) * 45;
  }

  return {
    masterGain: 0.38,
    rumbleGain,
    rumbleFreqHz,
    brookGain,
    brookFreqHz,
    sprayGain,
    sprayFreqHz,
    phaseWindGain,
    phaseWindFreqHz,
  };
}

/**
 * Zero-dependency Web Audio API procedural fluid sound synthesizer.
 * Uses pre-generated pink/white noise buffers routed through modulated
 * biquad filter banks with smooth exponential ramps (no clicks or 404s).
 */
export class WaterAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private rumbleGain: GainNode | null = null;
  private rumbleFilter: BiquadFilterNode | null = null;
  private brookGain: GainNode | null = null;
  private brookFilter: BiquadFilterNode | null = null;
  private sprayGain: GainNode | null = null;
  private sprayFilter: BiquadFilterNode | null = null;
  private phaseGain: GainNode | null = null;
  private phaseFilter: BiquadFilterNode | null = null;
  private lfoOsc: OscillatorNode | null = null;
  private sources: AudioBufferSourceNode[] = [];
  private enabled = false;

  public isEnabled(): boolean {
    return this.enabled;
  }

  public async setEnabled(next: boolean): Promise<boolean> {
    this.enabled = next;
    if (!next) {
      if (this.ctx && this.masterGain) {
        this.masterGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08);
      }
      return false;
    }

    if (typeof window === 'undefined') {
      this.enabled = false;
      return false;
    }

    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        this.enabled = false;
        return false;
      }
      this.initGraph(new AudioCtx());
    }

    if (this.ctx && this.ctx.state === 'suspended') {
      try {
        await this.ctx.resume();
      } catch {
        this.enabled = false;
        return false;
      }
    }
    return true;
  }

  private initGraph(ctx: AudioContext): void {
    this.ctx = ctx;

    // 4-second seamless pink noise buffer
    const sr = ctx.sampleRate;
    const len = sr * 4;
    const pinkBuf = ctx.createBuffer(1, len, sr);
    const pink = pinkBuf.getChannelData(0);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    let b5 = 0;
    let b6 = 0;
    for (let i = 0; i < len; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      pink[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.065;
      b6 = white * 0.115926;
    }

    const master = ctx.createGain();
    master.gain.value = 0;
    master.connect(ctx.destination);
    this.masterGain = master;

    const createBand = (
      type: BiquadFilterType,
      freq: number,
      q: number,
      offsetSec: number,
    ): { filter: BiquadFilterNode; gain: GainNode } => {
      const src = ctx.createBufferSource();
      src.buffer = pinkBuf;
      src.loop = true;

      const filter = ctx.createBiquadFilter();
      filter.type = type;
      filter.frequency.value = freq;
      filter.Q.value = q;

      const gain = ctx.createGain();
      gain.gain.value = 0;

      src.connect(filter);
      filter.connect(gain);
      gain.connect(master);
      src.start(0, offsetSec % 4);
      this.sources.push(src);
      return { filter, gain };
    };

    const rumble = createBand('lowpass', 120, 0.9, 0.0);
    this.rumbleFilter = rumble.filter;
    this.rumbleGain = rumble.gain;

    const brook = createBand('bandpass', 620, 1.35, 1.3);
    this.brookFilter = brook.filter;
    this.brookGain = brook.gain;

    const spray = createBand('highpass', 2400, 0.7, 2.7);
    this.sprayFilter = spray.filter;
    this.sprayGain = spray.gain;

    const phase = createBand('bandpass', 1400, 2.2, 0.6);
    this.phaseFilter = phase.filter;
    this.phaseGain = phase.gain;

    // Gentle organic wave-swell LFO on brook bandpass frequency
    const lfo = ctx.createOscillator();
    const lfoDepth = ctx.createGain();
    lfo.frequency.value = 0.28;
    lfoDepth.gain.value = 110;
    lfo.connect(lfoDepth);
    lfoDepth.connect(brook.filter.frequency);
    lfo.start();
    this.lfoOsc = lfo;
  }

  public updateFromTelemetry(input: WaterAudioTelemetryInput): void {
    if (!this.enabled || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const p = computeWaterAudioParams(input);
    const tau = 0.14;

    this.masterGain.gain.setTargetAtTime(p.masterGain, now, tau);
    this.rumbleGain?.gain.setTargetAtTime(p.rumbleGain, now, tau);
    this.rumbleFilter?.frequency.setTargetAtTime(p.rumbleFreqHz, now, tau);
    this.brookGain?.gain.setTargetAtTime(p.brookGain, now, tau);
    this.brookFilter?.frequency.setTargetAtTime(p.brookFreqHz, now, tau);
    this.sprayGain?.gain.setTargetAtTime(p.sprayGain, now, tau);
    this.sprayFilter?.frequency.setTargetAtTime(p.sprayFreqHz, now, tau);
    this.phaseGain?.gain.setTargetAtTime(p.phaseWindGain, now, tau);
    this.phaseFilter?.frequency.setTargetAtTime(p.phaseWindFreqHz, now, tau);
  }

  public dispose(): void {
    this.enabled = false;
    try {
      this.lfoOsc?.stop();
    } catch {
      // ignore
    }
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        // ignore
      }
    }
    this.sources = [];
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
