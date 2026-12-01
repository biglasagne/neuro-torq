import React from 'react';
import { HelpCircle, Volume2, VolumeX } from 'lucide-react';
import type { ClinicalCase, SimulationState } from '../types/simulation';

export type AppStage = 'studio' | 'angio';

export interface HeaderBarProps {
  stage: AppStage;
  onChangeStage: (stage: AppStage) => void;
  activeCase: ClinicalCase;
  simState: SimulationState;
  audioEnabled: boolean;
  onToggleAudio: () => void;
  onOpenHelp: () => void;
  onOpenDebrief: () => void;
}

function formatDuration(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function modalityTag(c: ClinicalCase): { label: string; cls: string } {
  if (c.isRealData || c.volume.isRealScan) {
    return c.modality === 'TOF-MRA'
      ? { label: '3T MRA', cls: 'border-[#4a3f6b] text-[#c4b5fd] bg-[#161325]' }
      : { label: 'REAL CTA', cls: 'border-[#255947] text-[#7ad8b0] bg-[#0e201a]' };
  }
  return { label: 'SIM', cls: 'border-[#324156] text-slate-400 bg-[#0c1017]' };
}

// Precomputed 1-beat P-QRS-T synthetic ECG waveform over 44x16 SVG viewport
const ECG_W = 44;
const ECG_H = 16;
const ECG_BASELINE = 11.4;
const ECG_SAMPLES = 44;

function evalEcgNorm(p: number): number {
  const gauss = (c: number, w: number, a: number) => {
    const d = (p - c) / w;
    return a * Math.exp(-0.5 * d * d);
  };
  return (
    gauss(0.11, 0.028, 0.17) +
    gauss(0.195, 0.01, -0.14) +
    gauss(0.225, 0.011, 0.96) +
    gauss(0.26, 0.012, -0.25) +
    gauss(0.46, 0.055, 0.27)
  );
}

const ECG_POINTS: Array<{ x: number; y: number }> = Array.from({ length: ECG_SAMPLES + 1 }, (_, i) => {
  const p = i / ECG_SAMPLES;
  const x = (p * ECG_W).toFixed(1);
  const y = Math.max(1.2, Math.min(ECG_H - 1.2, ECG_BASELINE - evalEcgNorm(p) * 9.6));
  return { x: Number(x), y: Number(y.toFixed(1)) };
});

const ECG_FULL_POLYLINE = ECG_POINTS.map((pt) => `${pt.x},${pt.y}`).join(' ');

function buildSweepSegments(phase: number): { head: { x: number; y: number }; segments: string[] } {
  const norm = ((phase % 1) + 1) % 1;
  const headIdx = Math.min(ECG_SAMPLES, Math.max(0, Math.round(norm * ECG_SAMPLES)));
  const trailLen = 22;
  const startIdx = headIdx - trailLen;
  const segments: string[] = [];

  if (startIdx >= 0) {
    segments.push(
      ECG_POINTS.slice(startIdx, headIdx + 1)
        .map((pt) => `${pt.x},${pt.y}`)
        .join(' ')
    );
  } else {
    const wrappedStart = ECG_SAMPLES + startIdx;
    if (wrappedStart < ECG_SAMPLES) {
      segments.push(
        ECG_POINTS.slice(wrappedStart, ECG_SAMPLES + 1)
          .map((pt) => `${pt.x},${pt.y}`)
          .join(' ')
      );
    }
    if (headIdx > 0) {
      segments.push(
        ECG_POINTS.slice(0, headIdx + 1)
          .map((pt) => `${pt.x},${pt.y}`)
          .join(' ')
      );
    }
  }

  return { head: ECG_POINTS[headIdx], segments };
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  stage,
  onChangeStage,
  activeCase,
  simState,
  audioEnabled,
  onToggleAudio,
  onOpenHelp,
  onOpenDebrief,
}) => {
  const { metrics, fluoroPedalDown, deformation, examMode, perforation } = simState;
  const tag = modalityTag(activeCase);
  const inAngio = stage === 'angio';

  const cardiacPhase = deformation?.cardiacPhase ?? 0;
  const cardiacFlow = deformation?.cardiacFlowFactor ?? 1;
  const ecg = inAngio ? buildSweepSegments(cardiacPhase) : null;
  const activeUnsealedPerf = Boolean(perforation?.active && !perforation.sealed);
  const hrBpm = Math.round(perforation?.heartRateBpm ?? 72);
  const sysMmHg = Math.round(
    perforation?.active ? perforation.systolicBp : 138 + (cardiacFlow - 1) * 2.2
  );
  const diaMmHg = Math.round(perforation?.active ? perforation.diastolicBp : 76);
  const icpMmHg = Math.round(perforation?.icpMmHg ?? 12);
  const ecgStroke = activeUnsealedPerf ? '#ef6a6a' : '#4ec99a';
  const ecgHeadFill = activeUnsealedPerf ? '#fca5a5' : '#7be0b8';

  const segBtn = (active: boolean) =>
    `px-3 h-[28px] rounded-[5px] text-[12px] font-semibold transition-colors whitespace-nowrap flex items-center gap-1.5 ${
      active
        ? 'bg-[#2f6ea8] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.14)]'
        : 'text-slate-400 hover:text-slate-100 hover:bg-[#1b2230]'
    }`;

  return (
    <header className="h-11 shrink-0 bg-[#11161f] border-b border-[#252f3f] px-3 flex items-center gap-2.5 select-none z-30">
      {/* Wordmark + numbered stage switch */}
      <div className="flex items-center gap-2.5 shrink-0">
        <div className="text-[15px] font-bold tracking-tight text-slate-100 leading-none">
          Neuro<span className="text-[#5299d3]">VIST</span>
        </div>
        <div className="flex items-center bg-[#0b0f15] border border-[#252f3f] rounded-md p-0.5">
          <button type="button" onClick={() => onChangeStage('studio')} className={segBtn(!inAngio)}>
            <span className={`font-mono text-[10.5px] ${!inAngio ? 'text-white/85' : 'text-slate-500'}`}>
              1
            </span>
            <span>Case Prep</span>
          </button>
          <button type="button" onClick={() => onChangeStage('angio')} className={segBtn(inAngio)}>
            <span className={`font-mono text-[10.5px] ${inAngio ? 'text-white/85' : 'text-slate-500'}`}>
              2
            </span>
            <span>Angio Suite</span>
          </button>
        </div>
      </div>

      {/* Patient ribbon */}
      <div className="min-w-0 flex-1 flex items-center gap-1.5 text-[12px]">
        <span className={`shrink-0 px-1.5 py-0.5 rounded border text-[10px] font-mono font-semibold ${tag.cls}`}>
          {tag.label}
        </span>
        <span className="truncate font-semibold text-slate-200">{activeCase.occlusionLabel}</span>
        <span className="hidden md:inline shrink-0 text-slate-600">·</span>
        <span className="hidden md:inline shrink-0 font-mono text-slate-300 tabular-nums">
          {activeCase.patientAge}
          {activeCase.patientSex}
        </span>
        <span className="hidden xl:inline shrink-0 text-slate-600">·</span>
        <span className="hidden xl:inline shrink-0 font-mono text-slate-300 tabular-nums">
          NIHSS {activeCase.nihss}
        </span>
        {activeCase.archType !== 'Custom' && (
          <>
            <span className="hidden 2xl:inline shrink-0 text-slate-600">·</span>
            <span className="hidden 2xl:inline shrink-0 text-slate-400">{activeCase.archType} arch</span>
          </>
        )}
      </div>

      {/* Recessed hospital telemetry group + actions */}
      <div className="flex items-center gap-1.5 shrink-0">
        {inAngio && (
          <div className="flex items-center h-[30px] px-2 rounded-md bg-[#0b0f15] border border-[#252f3f] gap-2 font-mono text-[11.5px] tabular-nums text-slate-300 shrink-0">
            {/* Live ECG / ABP vitals micro-strip (+ Cushing reflex & progressive ICP badge) */}
            {ecg && (
              <>
                <div
                  title={`Patient Vitals · ${hrBpm} bpm · ABP ${sysMmHg}/${diaMmHg} mmHg${
                    activeUnsealedPerf ? ` · ICP ${icpMmHg} mmHg (Cushing reflex)` : ''
                  }`}
                  className="hidden lg:flex items-center gap-1.5 shrink-0"
                >
                  <svg
                    width={ECG_W}
                    height={ECG_H}
                    viewBox={`0 0 ${ECG_W} ${ECG_H}`}
                    className="shrink-0 overflow-visible"
                    aria-hidden="true"
                  >
                    <polyline
                      points={ECG_FULL_POLYLINE}
                      fill="none"
                      stroke={ecgStroke}
                      strokeOpacity="0.24"
                      strokeWidth="1"
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                    {ecg.segments.map((pts, idx) => (
                      <polyline
                        key={idx}
                        points={pts}
                        fill="none"
                        stroke={ecgStroke}
                        strokeWidth="1.2"
                        strokeLinejoin="round"
                        strokeLinecap="round"
                      />
                    ))}
                    <circle cx={ecg.head.x} cy={ecg.head.y} r="1.35" fill={ecgHeadFill} />
                  </svg>
                  <span
                    className={`font-semibold ${
                      activeUnsealedPerf ? 'text-[#fca5a5]' : 'text-[#4ec99a]'
                    }`}
                  >
                    {hrBpm}
                    <span className="text-slate-500 font-normal ml-0.5 text-[10px]">bpm</span>
                  </span>
                  <span className="hidden xl:inline text-slate-600">·</span>
                  <span
                    className={`hidden xl:inline ${
                      activeUnsealedPerf ? 'text-[#f3ca74] font-semibold' : 'text-slate-300'
                    }`}
                  >
                    {sysMmHg}/{diaMmHg}
                  </span>
                </div>
                {activeUnsealedPerf && (
                  <span
                    title={`Intracranial Pressure ${icpMmHg} mmHg — Inflate BGC Balloon (B) for emergency tamponade`}
                    className="px-1.5 py-[1px] rounded border border-[#cf4a4a]/80 bg-[#2a1215] text-[#fca5a5] font-semibold text-[10.5px] animate-alert-blink shrink-0"
                  >
                    ICP {icpMmHg}
                  </span>
                )}
                <span className="hidden lg:inline h-4 w-px bg-[#252f3f] shrink-0" />
              </>
            )}

            {/* Dose & outcome strip */}
            <div className="flex items-center gap-2">
              <span
                title="Fluoroscopy exposure time"
                className={fluoroPedalDown ? 'text-[#d99b26] font-semibold animate-xray-pulse' : ''}
              >
                <span className="text-slate-500 mr-1">FLU</span>
                {formatDuration(metrics.fluoroTimeSec)}
              </span>
              <span title="Dose area product (mGy·cm²)">
                <span className="text-slate-500 mr-1">DAP</span>
                {Math.round(metrics.dapMgyCm2)}
                <span className="text-slate-500 text-[9.5px] ml-0.5 hidden 2xl:inline">mGy·cm²</span>
              </span>
              <span title="Iodine contrast administered">
                <span className="text-slate-500 mr-1">CM</span>
                {metrics.contrastUsedMl.toFixed(0)}
                <span className="text-slate-500 text-[9.5px] ml-0.5">mL</span>
              </span>

              {examMode ? (
                <div className="flex items-center gap-1.5">
                  <span
                    title="Total procedure elapsed time"
                    className="hidden xl:inline text-slate-300"
                  >
                    <span className="text-slate-500 mr-1">T</span>
                    {formatDuration(metrics.procedureElapsedSec)}
                  </span>
                  <span
                    title="Fellowship Blind Exam Mode — live mTICI revealed at End Case Debrief"
                    className="px-1.5 py-[1px] rounded border border-[#d99b26]/70 text-[#f3ca74] bg-[#221a0c] font-semibold text-[10.5px] tracking-wide"
                  >
                    BLIND EXAM
                  </span>
                </div>
              ) : (
                <span
                  title={`Reperfusion ${Math.round(metrics.reperfusionPercent)}%`}
                  className={`px-1.5 py-[1px] rounded border font-semibold text-[11px] ${
                    metrics.mticiGrade === '3' || metrics.mticiGrade === '2c' || metrics.mticiGrade === '2b'
                      ? 'border-[#2d936c] text-[#4ec99a] bg-[#10281f]'
                      : 'border-[#324156] text-slate-200 bg-[#11161f]'
                  }`}
                >
                  mTICI {metrics.mticiGrade}
                </span>
              )}
            </div>
          </div>
        )}

        <button
          type="button"
          onClick={onToggleAudio}
          aria-pressed={audioEnabled}
          title="Cath-lab audio: ECG · X-ray · Aspiration corking pitch"
          className={`hosp-btn h-[30px] w-[30px] px-0 ${audioEnabled ? 'hosp-btn-active' : ''}`}
        >
          {audioEnabled ? (
            <Volume2 className="w-3.5 h-3.5" />
          ) : (
            <VolumeX className="w-3.5 h-3.5 text-slate-400" />
          )}
        </button>

        <button
          type="button"
          onClick={onOpenHelp}
          title="Controls, workflow guide & hardware"
          className="hosp-btn h-[30px] px-2.5 text-[12px]"
        >
          <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
          <span>Controls</span>
        </button>

        {inAngio && (
          <button
            type="button"
            onClick={onOpenDebrief}
            className="hosp-btn hosp-btn-ok h-[30px] px-3 text-[12px]"
          >
            End Case
          </button>
        )}
      </div>
    </header>
  );
};
