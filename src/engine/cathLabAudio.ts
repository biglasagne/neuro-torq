/**
 * Procedural WebAudio Cath-Lab Soundscape Engine (Zero external audio files)
 *
 * Synthesizes hospital-authentic angiosuite acoustics strictly on demand:
 * 1. ECG / SpO2 cardiac monitor beep synced to Ford (2005) 72 BPM cardiac phase
 * 2. Soft low-pass fluoroscopy pedal hum + 3 f/s DSA shutter clicks
 * 3. Aspiration vacuum pump with realistic acoustic clot-corking pitch drop (~128 Hz -> ~58 Hz)
 * 4. IEC-inspired milestone, warning, and critical clinical event cues
 *
 * 100% autoplay-safe: AudioContext is created lazily ONLY inside unlock() or setEnabled(true),
 * and degrades gracefully to a silent no-op in Node/Vitest or audio-disabled browsers.
 */

import type { SimulationState } from '../types/simulation';

export interface CathLabAudioController {
  readonly enabled: boolean;
  setEnabled: (enabled: boolean) => void;
  unlock: () => void;
  update: (simState: SimulationState, nowMs: number) => void;
  playEventCue: (kind: 'milestone' | 'warning' | 'critical') => void;
  dispose: () => void;
}

type AudioContextCtor = new () => AudioContext;

function getAudioContextConstructor(): AudioContextCtor | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    AudioContext?: AudioContextCtor;
    webkitAudioContext?: AudioContextCtor;
  };
  return win.AudioContext ?? win.webkitAudioContext ?? null;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function createCathLabAudio(): CathLabAudioController {
  let enabled = false;
  let disposed = false;

  let ctx: AudioContext | null = null;
  let masterGain: GainNode | null = null;

  // Persistent continuous synth graph: Fluoro pedal hum
  let fluoroOsc: OscillatorNode | null = null;
  let fluoroFilter: BiquadFilterNode | null = null;
  let fluoroGain: GainNode | null = null;

  // Persistent continuous synth graph: Aspiration vacuum pump
  let pumpOsc: OscillatorNode | null = null;
  let pumpSubOsc: OscillatorNode | null = null;
  let pumpLfo: OscillatorNode | null = null;
  let pumpLfoGain: GainNode | null = null;
  let pumpFilter: BiquadFilterNode | null = null;
  let pumpGain: GainNode | null = null;

  // Persistent continuous synth graph: v8 3DRA / Table-Side DynaCT gantry motor hum
  let gantryOsc: OscillatorNode | null = null;
  let gantryFilter: BiquadFilterNode | null = null;
  let gantryGain: GainNode | null = null;

  // Timing state for periodic ECG beep, DSA frame clicks & perforation crisis cadence
  let prevCardiacPhase: number | null = null;
  let lastEcgBeepMs = -1000;
  let lastDsaTickMs = -1000;
  let lastCrisisToneMs = -2000;

  function ensureGraph(): AudioContext | null {
    if (disposed) return null;
    if (ctx) return ctx;

    const Ctor = getAudioContextConstructor();
    if (!Ctor) return null;

    try {
      const audioCtx = new Ctor();
      const now = audioCtx.currentTime;

      const master = audioCtx.createGain();
      master.gain.setValueAtTime(enabled ? 1.0 : 0.0, now);
      master.connect(audioCtx.destination);

      // 1. Soft Fluoroscopy Pedal Hum (110 Hz triangle -> 220 Hz lowpass)
      const fOsc = audioCtx.createOscillator();
      fOsc.type = 'triangle';
      fOsc.frequency.setValueAtTime(110, now);

      const fFilter = audioCtx.createBiquadFilter();
      fFilter.type = 'lowpass';
      fFilter.frequency.setValueAtTime(220, now);
      fFilter.Q.setValueAtTime(0.8, now);

      const fGain = audioCtx.createGain();
      fGain.gain.setValueAtTime(0.0, now);

      fOsc.connect(fFilter);
      fFilter.connect(fGain);
      fGain.connect(master);
      fOsc.start(now);

      // 2. Aspiration Vacuum Pump (sawtooth + half-octave sub + 16 Hz free-flow flutter -> lowpass)
      const pOsc = audioCtx.createOscillator();
      pOsc.type = 'sawtooth';
      pOsc.frequency.setValueAtTime(128, now);

      const pSub = audioCtx.createOscillator();
      pSub.type = 'triangle';
      pSub.frequency.setValueAtTime(64, now);

      const pSubGain = audioCtx.createGain();
      pSubGain.gain.setValueAtTime(0.55, now);

      const pFilter = audioCtx.createBiquadFilter();
      pFilter.type = 'lowpass';
      pFilter.frequency.setValueAtTime(260, now);
      pFilter.Q.setValueAtTime(1.5, now);

      const pGain = audioCtx.createGain();
      pGain.gain.setValueAtTime(0.0, now);

      const lfo = audioCtx.createOscillator();
      lfo.type = 'sine';
      lfo.frequency.setValueAtTime(16, now);

      const lfoDepth = audioCtx.createGain();
      lfoDepth.gain.setValueAtTime(0.0, now);

      lfo.connect(lfoDepth);
      lfoDepth.connect(pGain.gain);

      pOsc.connect(pFilter);
      pSub.connect(pSubGain);
      pSubGain.connect(pFilter);
      pFilter.connect(pGain);
      pGain.connect(master);

      pOsc.start(now);
      pSub.start(now);
      lfo.start(now);

      // 3. v8 Low Gantry Servo Motor Hum (active only during 200-deg 3DRA / DynaCT spin)
      const gOsc = audioCtx.createOscillator();
      gOsc.type = 'triangle';
      gOsc.frequency.setValueAtTime(74, now);

      const gFilter = audioCtx.createBiquadFilter();
      gFilter.type = 'lowpass';
      gFilter.frequency.setValueAtTime(155, now);
      gFilter.Q.setValueAtTime(0.9, now);

      const gGain = audioCtx.createGain();
      gGain.gain.setValueAtTime(0.0, now);

      gOsc.connect(gFilter);
      gFilter.connect(gGain);
      gGain.connect(master);
      gOsc.start(now);

      ctx = audioCtx;
      masterGain = master;
      fluoroOsc = fOsc;
      fluoroFilter = fFilter;
      fluoroGain = fGain;
      pumpOsc = pOsc;
      pumpSubOsc = pSub;
      pumpLfo = lfo;
      pumpLfoGain = lfoDepth;
      pumpFilter = pFilter;
      pumpGain = pGain;
      gantryOsc = gOsc;
      gantryFilter = gFilter;
      gantryGain = gGain;

      return ctx;
    } catch {
      return null;
    }
  }

  function resumeSafe(audioCtx: AudioContext | null): void {
    if (!audioCtx || disposed) return;
    if (audioCtx.state === 'suspended') {
      try {
        const res = audioCtx.resume();
        if (res && typeof res.catch === 'function') {
          res.catch(() => {
            // Ignore autoplay rejection until next user gesture
          });
        }
      } catch {
        // Safe no-op
      }
    }
  }

  function scheduleTone(
    audioCtx: AudioContext,
    dest: AudioNode,
    startOffsetSec: number,
    durationSec: number,
    freqHz: number,
    peakGain: number,
    type: OscillatorType = 'sine',
    endFreqHz?: number
  ): void {
    try {
      const t0 = audioCtx.currentTime + Math.max(0, startOffsetSec);
      const t1 = t0 + Math.max(0.012, durationSec);
      const attackEnd = t0 + Math.min(0.005, durationSec * 0.25);
      const releaseStart = Math.max(attackEnd, t1 - Math.min(0.015, durationSec * 0.35));

      const osc = audioCtx.createOscillator();
      const env = audioCtx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freqHz, t0);
      if (endFreqHz !== undefined && endFreqHz !== freqHz) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreqHz), t1);
      }

      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(peakGain, attackEnd);
      env.gain.setValueAtTime(peakGain, releaseStart);
      env.gain.exponentialRampToValueAtTime(0.0001, t1);

      osc.connect(env);
      env.connect(dest);

      osc.onended = () => {
        try {
          osc.disconnect();
          env.disconnect();
        } catch {
          // Ignore cleanup errors
        }
      };

      osc.start(t0);
      osc.stop(t1 + 0.005);
    } catch {
      // Never throw from audio synthesis
    }
  }

  function playDsaShutterClick(audioCtx: AudioContext, dest: AudioNode): void {
    try {
      const t0 = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const bp = audioCtx.createBiquadFilter();
      const env = audioCtx.createGain();

      osc.type = 'triangle';
      osc.frequency.setValueAtTime(1180, t0);
      osc.frequency.exponentialRampToValueAtTime(420, t0 + 0.018);

      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(980, t0);
      bp.Q.setValueAtTime(2.2, t0);

      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(0.024, t0 + 0.002);
      env.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.022);

      osc.connect(bp);
      bp.connect(env);
      env.connect(dest);

      osc.onended = () => {
        try {
          osc.disconnect();
          bp.disconnect();
          env.disconnect();
        } catch {
          // Ignore
        }
      };

      osc.start(t0);
      osc.stop(t0 + 0.026);
    } catch {
      // Safe no-op
    }
  }

  function silenceContinuous(audioCtx: AudioContext): void {
    const now = audioCtx.currentTime;
    try {
      fluoroGain?.gain.setTargetAtTime(0.0, now, 0.04);
      pumpGain?.gain.setTargetAtTime(0.0, now, 0.05);
      pumpLfoGain?.gain.setTargetAtTime(0.0, now, 0.05);
      gantryGain?.gain.setTargetAtTime(0.0, now, 0.05);
    } catch {
      // Safe no-op
    }
  }

  return {
    get enabled(): boolean {
      return enabled;
    },

    setEnabled(next: boolean): void {
      if (disposed) return;
      enabled = Boolean(next);
      if (enabled) {
        const audioCtx = ensureGraph();
        if (audioCtx && masterGain) {
          resumeSafe(audioCtx);
          masterGain.gain.setTargetAtTime(1.0, audioCtx.currentTime, 0.03);
        }
      } else if (ctx && masterGain) {
        masterGain.gain.setTargetAtTime(0.0, ctx.currentTime, 0.035);
        silenceContinuous(ctx);
      }
    },

    unlock(): void {
      if (disposed) return;
      const audioCtx = ensureGraph();
      resumeSafe(audioCtx);
    },

    update(simState: SimulationState, nowMs: number): void {
      if (disposed || !enabled) return;

      const phase = simState.deformation?.cardiacPhase;
      const prev = prevCardiacPhase;
      if (typeof phase === 'number' && Number.isFinite(phase)) {
        prevCardiacPhase = phase;
      }

      if (!ctx || !masterGain || ctx.state !== 'running') {
        return;
      }

      const now = ctx.currentTime;

      // 1. ECG / SpO2 cardiac monitor beep:
      //    - Normally synced to Ford (2005) 72 BPM systolic R-wave onset (phase ~0.08)
      //    - During v8 Cushing reflex bradycardia (HR < 68 BPM), dynamically slows tempo & lowers pitch!
      const hrBpm = clamp(simState.perforation?.heartRateBpm ?? 72, 42, 140);
      const unsealedPerf = Boolean(simState.perforation?.active && !simState.perforation?.sealed);

      if (hrBpm < 68) {
        const beatIntervalMs = 60000 / hrBpm;
        if (nowMs - lastEcgBeepMs >= beatIntervalMs) {
          lastEcgBeepMs = nowMs;
          const bradyFrac = clamp((72 - hrBpm) / 24, 0, 1);
          const solemnFreqHz = 720 - 110 * bradyFrac; // solemn 720 -> 610 Hz Cushing bradycardia tone
          scheduleTone(ctx, masterGain, 0, 0.068, solemnFreqHz, 0.046, 'sine');
        }
      } else if (typeof phase === 'number' && prev !== null) {
        const crossed =
          (prev < 0.08 && phase >= 0.08) ||
          (prev > 0.75 && phase >= 0.08 && phase < 0.35);
        if (crossed && nowMs - lastEcgBeepMs >= 350) {
          lastEcgBeepMs = nowMs;
          const activeDev = simState.coaxial.devices[simState.coaxial.activeDevice];
          const highStress =
            simState.coaxial.maxWallStress > 0.65 ||
            Boolean(activeDev?.buckling) ||
            (simState.thrombus.status === 'retrieving' &&
              (simState.deformation?.maxShiftMm ?? 0) > 4.2);
          const ecgFreqHz = highStress ? 860 : 780;
          scheduleTone(ctx, masterGain, 0, 0.052, ecgFreqHz, 0.042, 'sine');
        }
      }

      // 1b. v8 Subtle Gated Crisis Tone during active unsealed vessel perforation
      if (unsealedPerf && nowMs - lastCrisisToneMs >= 1800) {
        lastCrisisToneMs = nowMs;
        scheduleTone(ctx, masterGain, 0.0, 0.075, 523.25, 0.032, 'triangle');
        scheduleTone(ctx, masterGain, 0.11, 0.095, 440.0, 0.030, 'triangle');
      }

      // 2. Soft Fluoroscopy Pedal Hum + 3 f/s DSA Frame Acquisition Shutter Clicks
      const dsaRunning = simState.fluoroMode === 'dsa' && simState.contrast.dsaActive;
      const fluoroActive = simState.fluoroPedalDown || dsaRunning;
      if (fluoroGain && fluoroFilter) {
        const targetHum = fluoroActive ? (dsaRunning ? 0.022 : 0.017) : 0.0;
        fluoroGain.gain.setTargetAtTime(targetHum, now, 0.045);
        fluoroFilter.frequency.setTargetAtTime(dsaRunning ? 255 : 210, now, 0.05);
      }
      if (dsaRunning && nowMs - lastDsaTickMs >= 330) {
        lastDsaTickMs = nowMs;
        playDsaShutterClick(ctx, masterGain);
      }

      // 3. Aspiration Vacuum Pump with Acoustic Clot-Corking Pitch Drop & 2 Hz Cyclic RapidPulse Sync
      if (pumpGain && pumpOsc && pumpSubOsc && pumpFilter && pumpLfoGain && pumpLfo) {
        if (simState.coaxial.aspirationPumpOn) {
          const absVac = Math.abs(simState.coaxial.vacuumInHg);
          const isCyclic = simState.coaxial.aspirationMode === 'cyclic';
          // 0 = free-flow canister (~-17.5 inHg); 1 = full clot corking (~-27.5..-28.6 inHg)
          const corkFrac = clamp((absVac - 18.0) / 9.8, 0, 1);

          const baseFreq = 128 - 70 * corkFrac; // 128 Hz free-flow -> 58 Hz muffled heavy corked throb
          const cutoffHz = 265 - 127 * corkFrac; // 265 Hz -> 138 Hz low-pass muffling
          const targetGain = isCyclic
            ? 0.025 + 0.014 * corkFrac
            : 0.028 + 0.007 * corkFrac;
          const flutterDepth = 0.0045 * (1 - 0.85 * corkFrac);
          const flutterRate = 16 - 9 * corkFrac;
          // Fast tracking constant in Cyclic 2 Hz mode so rhythmic suction pulses are crisply audible!
          const tc = isCyclic ? 0.022 : 0.09;

          pumpOsc.frequency.setTargetAtTime(baseFreq, now, tc);
          pumpSubOsc.frequency.setTargetAtTime(baseFreq * 0.5, now, tc);
          pumpFilter.frequency.setTargetAtTime(cutoffHz, now, tc);
          pumpGain.gain.setTargetAtTime(targetGain, now, isCyclic ? 0.02 : 0.07);
          pumpLfo.frequency.setTargetAtTime(flutterRate, now, 0.08);
          pumpLfoGain.gain.setTargetAtTime(flutterDepth, now, 0.08);
        } else {
          pumpGain.gain.setTargetAtTime(0.0, now, 0.06);
          pumpLfoGain.gain.setTargetAtTime(0.0, now, 0.06);
        }
      }

      // 4. v8 Subtle Low Gantry Motor Hum during 200-deg 3DRA / Table-Side DynaCT Spin
      if (gantryGain && gantryOsc) {
        const spinning = Boolean(simState.dynaCt && simState.dynaCt.spinMode !== 'idle');
        if (spinning) {
          const prog = clamp(simState.dynaCt?.spinProgress ?? 0.5, 0, 1);
          const spinPitch = 70 + 12 * Math.sin(Math.PI * prog);
          gantryOsc.frequency.setTargetAtTime(spinPitch, now, 0.08);
          gantryGain.gain.setTargetAtTime(0.021, now, 0.06);
        } else {
          gantryGain.gain.setTargetAtTime(0.0, now, 0.06);
        }
      }
    },

    playEventCue(kind: 'milestone' | 'warning' | 'critical'): void {
      if (disposed || !enabled || !ctx || !masterGain || ctx.state !== 'running') {
        return;
      }

      if (kind === 'milestone') {
        // Ascending clinical confirmation chime (D5 -> A5)
        scheduleTone(ctx, masterGain, 0.0, 0.08, 587.33, 0.045, 'sine');
        scheduleTone(ctx, masterGain, 0.085, 0.14, 880.0, 0.05, 'sine');
      } else if (kind === 'warning') {
        // Restrained IEC medium-priority double-tone (660 Hz)
        scheduleTone(ctx, masterGain, 0.0, 0.07, 660.0, 0.044, 'triangle');
        scheduleTone(ctx, masterGain, 0.115, 0.08, 660.0, 0.044, 'triangle');
      } else {
        // Urgent high-priority clinical alert (A5 -> B5 -> A5)
        scheduleTone(ctx, masterGain, 0.0, 0.065, 880.0, 0.056, 'triangle');
        scheduleTone(ctx, masterGain, 0.095, 0.065, 987.77, 0.058, 'triangle');
        scheduleTone(ctx, masterGain, 0.19, 0.085, 880.0, 0.056, 'triangle');
      }
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      enabled = false;

      const nodesToStop: Array<OscillatorNode | null> = [
        fluoroOsc,
        pumpOsc,
        pumpSubOsc,
        pumpLfo,
        gantryOsc,
      ];
      for (const osc of nodesToStop) {
        if (!osc) continue;
        try {
          osc.stop();
          osc.disconnect();
        } catch {
          // Already stopped
        }
      }

      const audioNodes: Array<AudioNode | null> = [
        fluoroFilter,
        fluoroGain,
        pumpFilter,
        pumpGain,
        pumpLfoGain,
        gantryFilter,
        gantryGain,
        masterGain,
      ];
      for (const node of audioNodes) {
        if (!node) continue;
        try {
          node.disconnect();
        } catch {
          // Ignore
        }
      }

      if (ctx) {
        try {
          const closeRes = ctx.close();
          if (closeRes && typeof closeRes.catch === 'function') {
            closeRes.catch(() => {
              // Ignore
            });
          }
        } catch {
          // Ignore
        }
      }

      ctx = null;
      masterGain = null;
      fluoroOsc = null;
      fluoroFilter = null;
      fluoroGain = null;
      pumpOsc = null;
      pumpSubOsc = null;
      pumpLfo = null;
      pumpLfoGain = null;
      pumpFilter = null;
      pumpGain = null;
      gantryOsc = null;
      gantryFilter = null;
      gantryGain = null;
    },
  };
}
