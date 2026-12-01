import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Copy,
  FileDown,
  FileJson,
  Scan,
  ShieldCheck,
  X,
  XCircle,
} from 'lucide-react';
import type {
  ClinicalCase,
  MTICIGrade,
  PerforationState,
  ProcedureMetrics,
  ProcedureReportData,
  SkinDoseMapState,
} from '../types/simulation';
import { computeProficiencyBreakdown } from '../engine/metricsEngine';
import {
  buildAttendingGhostCurve,
  createEmptyProcedureReport,
  downloadDicomSrJson,
  exportProcedureReportHtml,
} from '../engine/procedureRecorder';
import { createInitialSkinDoseMap } from '../engine/skinDoseTracker';
import { DynaCtModal } from './DynaCtModal';

export interface MetricsModalProps {
  open: boolean;
  clinicalCase: ClinicalCase;
  metrics: ProcedureMetrics;
  reportData?: ProcedureReportData;
  skinDose?: SkinDoseMapState;
  perforation?: PerforationState;
  hasNextCase: boolean;
  onContinue: () => void;
  onRetry: () => void;
  onNextCase: () => void;
  onBackToStudio: () => void;
}

const MTICI_DESCRIPTIONS: Record<
  MTICIGrade,
  { label: string; detail: string; accent: string; border: string }
> = {
  '3': {
    label: 'Complete Reperfusion',
    detail: 'Full antegrade filling of all distal branches in the target territory.',
    accent: 'text-[#4ec99a]',
    border: 'border-[#2d936c]/70',
  },
  '2c': {
    label: 'Near-Complete Reperfusion',
    detail: 'Near-complete distal filling with slow flow in a few cortical branches.',
    accent: 'text-[#4ec99a]',
    border: 'border-[#2d936c]/70',
  },
  '2b': {
    label: 'Substantial Reperfusion',
    detail: 'Antegrade reperfusion of at least half of the occluded territory.',
    accent: 'text-[#8cc0ea]',
    border: 'border-[#2f6ea8]/80',
  },
  '2a': {
    label: 'Partial Reperfusion',
    detail: 'Antegrade reperfusion of less than half of the occluded territory.',
    accent: 'text-[#e3b04b]',
    border: 'border-[#d99b26]/60',
  },
  '1': {
    label: 'Minimal Penetration',
    detail: 'Contrast passes the occlusion with minimal distal branch filling.',
    accent: 'text-[#e3b04b]',
    border: 'border-[#d99b26]/60',
  },
  '0': {
    label: 'No Reperfusion',
    detail: 'No antegrade flow beyond the point of occlusion.',
    accent: 'text-[#ef6a6a]',
    border: 'border-[#cf4a4a]/60',
  },
};

function formatTime(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function skinDoseColor(mgy: number): string {
  if (mgy <= 1.5) return '#0d131c';
  if (mgy < 18) return '#132234';
  if (mgy < 55) return '#1a3656';
  if (mgy < 120) return '#225282';
  if (mgy < 350) return '#2c72b0';
  if (mgy < 800) return '#3896cc';
  if (mgy < 1400) return '#9c731d';
  if (mgy < 2000) return '#d99b26';
  return '#cf4a4a';
}

function formatCranialAngle(laoRao: number, cranCaud: number): string {
  const lr = Math.round(laoRao);
  const cc = Math.round(cranCaud);
  const lrStr = lr === 0 ? 'AP 0°' : lr > 0 ? `LAO ${lr}°` : `RAO ${Math.abs(lr)}°`;
  const ccStr = cc === 0 ? '0°' : cc > 0 ? `CRAN ${cc}°` : `CAUD ${Math.abs(cc)}°`;
  return `${lrStr} · ${ccStr}`;
}

export const MetricsModal: React.FC<MetricsModalProps> = ({
  open,
  clinicalCase,
  metrics,
  reportData,
  skinDose,
  perforation,
  hasNextCase,
  onContinue,
  onRetry,
  onNextCase,
  onBackToStudio,
}) => {
  const breakdown = useMemo(() => computeProficiencyBreakdown(metrics), [metrics]);
  const [copied, setCopied] = useState(false);
  const [rightTab, setRightTab] = useState<'events' | 'ghost' | 'skinDose'>('events');
  const [dynaCtOpen, setDynaCtOpen] = useState(false);

  const safeReport = reportData ?? createEmptyProcedureReport(false);
  const safeSkinDose = useMemo(
    () => skinDose ?? createInitialSkinDoseMap(),
    [skinDose]
  );

  const ghostChart = useMemo(() => {
    const timeline = safeReport.timeline;
    const maxT = Math.max(
      20,
      metrics.procedureElapsedSec,
      timeline.length > 0 ? timeline[timeline.length - 1].tSec : 0
    );
    const ghost = buildAttendingGhostCurve(maxT);

    const W = 380;
    const H = 175;
    const padL = 28;
    const padR = 28;
    const padT = 12;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxForce = 20;
    const maxShift = 8;

    const xOf = (t: number) => padL + (Math.min(maxT, Math.max(0, t)) / maxT) * plotW;
    const yForce = (f: number) => padT + (1 - Math.min(maxForce, Math.max(0, f)) / maxForce) * plotH;
    const yShift = (s: number) => padT + (1 - Math.min(maxShift, Math.max(0, s)) / maxShift) * plotH;

    const topPts = ghost.map((g) => `${xOf(g.tSec).toFixed(1)},${yForce(g.forceMaxN).toFixed(1)}`).join(' ');
    const botPts = [...ghost]
      .reverse()
      .map((g) => `${xOf(g.tSec).toFixed(1)},${yForce(g.forceMinN).toFixed(1)}`)
      .join(' ');
    const bandPolygon = `${topPts} ${botPts}`;

    const forceLine = timeline
      .map((p) => `${xOf(p.tSec).toFixed(1)},${yForce(p.tipForceN).toFixed(1)}`)
      .join(' ');
    const shiftLine = timeline
      .map((p) => `${xOf(p.tSec).toFixed(1)},${yShift(p.vesselShiftMm).toFixed(1)}`)
      .join(' ');

    const spikes = timeline
      .filter((p) => p.tipForceN > 12)
      .map((p) => ({
        x: xOf(p.tSec),
        y: yForce(p.tipForceN),
        severe: p.tipForceN > 15,
      }));

    const milestones = timeline
      .filter((p) => Boolean(p.eventCode))
      .map((p) => ({
        x: xOf(p.tSec),
        code: p.eventCode!,
      }));

    return { W, H, padL, padR, padT, padB, maxT, yForce, yShift, bandPolygon, forceLine, shiftLine, spikes, milestones };
  }, [safeReport.timeline, metrics.procedureElapsedSec]);

  if (!open) return null;

  const mticiMeta = MTICI_DESCRIPTIONS[metrics.mticiGrade] ?? MTICI_DESCRIPTIONS['0'];
  const score = Math.round(Math.max(0, Math.min(100, metrics.overallScore)));

  const handleCopySummary = async () => {
    const lines = [
      'NeuroVIST Mechanical Thrombectomy Procedure Note',
      `Case: ${clinicalCase.title} — ${clinicalCase.occlusionLabel} (${clinicalCase.patientAge}${clinicalCase.patientSex}, NIHSS ${clinicalCase.nihss})${safeReport.examModeUsed ? ' [BLIND EXAM]' : ''}`,
      `Final Reperfusion: mTICI ${metrics.mticiGrade} (${mticiMeta.label}, ${Math.round(metrics.reperfusionPercent)}%)`,
      `Passes: ${metrics.passesAttempted} | Control DSA: ${metrics.controlDsaPerformed ? 'Performed' : 'Not performed'}`,
      `Fluoro Time: ${formatTime(metrics.fluoroTimeSec)} (${metrics.dsaRunsCount} DSA runs) | DAP: ${Math.round(metrics.dapMgyCm2)} mGy·cm² | Contrast: ${metrics.contrastUsedMl.toFixed(1)} mL`,
      `Peak Tip Force: ${metrics.peakForceN.toFixed(1)} N | Wall Events: ${metrics.wallTraumaEvents}`,
      `Proficiency Score: ${score}/100 (${breakdown.grade})`,
    ];
    const text = lines.join('\n');
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2200);
    } catch {
      setCopied(false);
    }
  };

  const radius = 38;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - score / 100);
  const scoreColor =
    score >= 85 ? '#2d936c' : score >= 70 ? '#5299d3' : score >= 50 ? '#d99b26' : '#cf4a4a';
  const passedCount = breakdown.categories.filter((c: { passed: boolean }) => c.passed).length;

  const kpis: Array<{ label: string; value: string; sub: string; warn?: boolean }> = [
    { label: 'Passes', value: String(metrics.passesAttempted), sub: 'First-pass goal ≤ 1' },
    { label: 'Fluoro time', value: formatTime(metrics.fluoroTimeSec), sub: `${metrics.dsaRunsCount} DSA runs` },
    { label: 'DAP', value: String(Math.round(metrics.dapMgyCm2)), sub: 'mGy·cm²' },
    { label: 'Contrast', value: metrics.contrastUsedMl.toFixed(1), sub: 'mL' },
    {
      label: 'Peak force',
      value: `${metrics.peakForceN.toFixed(1)} N`,
      sub: 'Tip force',
      warn: metrics.peakForceN > 15,
    },
    {
      label: 'Wall events',
      value: String(metrics.wallTraumaEvents),
      sub: 'Safe goal: 0',
      warn: metrics.wallTraumaEvents > 0,
    },
  ];

  return (
    <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-3">
      <div className="w-full max-w-4xl max-h-[92vh] flex flex-col rounded-lg bg-[#11161f] border border-[#324156] shadow-[0_20px_60px_rgba(0,0,0,0.7)] overflow-hidden">
        {/* Header */}
        <div className="px-4 py-2.5 border-b border-[#252f3f] flex items-center justify-between gap-4 shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="text-[14.5px] font-semibold text-slate-50 leading-tight">Case Debrief</h2>
              {safeReport.examModeUsed && (
                <span className="px-1.5 py-[1px] rounded border border-[#d99b26]/70 text-[#f3ca74] bg-[#221a0c] font-mono text-[10px] font-semibold">
                  BLIND EXAM
                </span>
              )}
            </div>
            <p className="text-[11.5px] text-slate-400 truncate">
              {clinicalCase.occlusionLabel} · {clinicalCase.patientAge}
              {clinicalCase.patientSex} · NIHSS {clinicalCase.nihss}
              {clinicalCase.archType === 'Custom' ? '' : ` · ${clinicalCase.archType} arch`}
            </p>
          </div>
          <button
            type="button"
            onClick={onContinue}
            className="w-7 h-7 rounded-md flex items-center justify-center text-slate-400 hover:text-slate-100 hover:bg-[#1b2230]"
            title="Close"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-[1.5fr_1fr] gap-2.5">
            {/* mTICI */}
            <div className={`rounded-lg p-3 bg-[#0e131a] border ${mticiMeta.border}`}>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-500">
                Final angiographic outcome
              </div>
              <div className="mt-1 flex items-baseline gap-2.5 flex-wrap">
                <span className={`text-[28px] leading-none font-bold font-mono ${mticiMeta.accent}`}>
                  mTICI {metrics.mticiGrade}
                </span>
                <span className="text-[14px] font-semibold text-slate-100">{mticiMeta.label}</span>
              </div>
              <p className="mt-1 text-[12px] text-slate-400 leading-snug">{mticiMeta.detail}</p>
              <div className="mt-2">
                <div className="flex justify-between text-[11.5px] text-slate-400 mb-1">
                  <span>Target territory reperfusion</span>
                  <span className="font-mono tabular-nums text-slate-200">
                    {Math.round(metrics.reperfusionPercent)}%
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-[#0b0f15] border border-[#252f3f] overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${Math.max(2, Math.min(100, metrics.reperfusionPercent))}%`,
                      backgroundColor: metrics.reperfusionPercent >= 50 ? '#2d936c' : '#d99b26',
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Score */}
            <div className="rounded-lg p-3 bg-[#0e131a] border border-[#252f3f] flex items-center gap-3.5">
              <div className="relative w-20 h-20 shrink-0 flex items-center justify-center">
                <svg className="w-20 h-20 -rotate-90" viewBox="0 0 96 96">
                  <circle cx="48" cy="48" r={radius} fill="none" stroke="#222d3f" strokeWidth="7" />
                  <circle
                    cx="48"
                    cy="48"
                    r={radius}
                    fill="none"
                    stroke={scoreColor}
                    strokeWidth="7"
                    strokeLinecap="round"
                    strokeDasharray={circumference}
                    strokeDashoffset={dashOffset}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center">
                  <span className="text-[22px] font-bold font-mono text-slate-50 tabular-nums leading-none">
                    {score}
                  </span>
                  <span className="text-[9.5px] font-mono text-slate-500">/ 100</span>
                </div>
              </div>
              <div className="min-w-0 space-y-0.5">
                <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-500">
                  Proficiency
                </div>
                <div className="text-[14px] font-semibold text-slate-50 leading-tight">{breakdown.grade}</div>
                <div className="text-[11.5px] text-slate-400">
                  Control DSA:{' '}
                  <span className={metrics.controlDsaPerformed ? 'text-[#4ec99a]' : 'text-[#e3b04b]'}>
                    {metrics.controlDsaPerformed ? 'Done' : 'Not performed'}
                  </span>
                </div>
                <div className="text-[11.5px] text-slate-400 font-mono tabular-nums">
                  Procedure {formatTime(metrics.procedureElapsedSec)}
                </div>
              </div>
            </div>
          </div>

          {/* KPIs */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
            {kpis.map((k) => (
              <div key={k.label} className="rounded-md px-2.5 py-2 bg-[#0e131a] border border-[#252f3f]">
                <div className="text-[11px] text-slate-500">{k.label}</div>
                <div
                  className={`text-[17px] leading-tight font-semibold font-mono tabular-nums ${
                    k.warn ? 'text-[#ef6a6a]' : 'text-slate-50'
                  }`}
                >
                  {k.value}
                </div>
                <div className="text-[10.5px] text-slate-500">{k.sub}</div>
              </div>
            ))}
          </div>

          {/* Benchmarks + Event Log / Force & Ghost Switch */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5">
            <div className="rounded-lg bg-[#0e131a] border border-[#252f3f] p-2.5">
              <div className="flex items-center justify-between mb-1.5">
                <h3 className="text-[12px] font-semibold text-slate-200">Benchmarks</h3>
                <span className="text-[11px] font-mono text-slate-400">
                  {passedCount}/{breakdown.categories.length} passed
                </span>
              </div>
              <div className="space-y-1">
                {breakdown.categories.map(
                  (cat: { label: string; value: string; benchmark: string; passed: boolean }) => (
                    <div
                      key={cat.label}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-md bg-[#11161f] border border-[#252f3f]"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        {cat.passed ? (
                          <CheckCircle2 className="w-3.5 h-3.5 text-[#2d936c] shrink-0" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5 text-[#cf4a4a] shrink-0" />
                        )}
                        <div className="min-w-0 leading-tight">
                          <div className="text-[12px] font-medium text-slate-100 truncate">{cat.label}</div>
                          <div className="text-[10.5px] text-slate-500">Target: {cat.benchmark}</div>
                        </div>
                      </div>
                      <div
                        className={`text-[11.5px] font-mono font-semibold shrink-0 tabular-nums ${
                          cat.passed ? 'text-[#4ec99a]' : 'text-[#ef6a6a]'
                        }`}
                      >
                        {cat.value}
                      </div>
                    </div>
                  )
                )}
              </div>
            </div>

            <div className="rounded-lg bg-[#0e131a] border border-[#252f3f] p-2.5 flex flex-col max-h-[340px]">
              <div className="flex items-center justify-between gap-2 mb-1.5 shrink-0">
                <div className="flex items-center bg-[#090c10] border border-[#252f3f] rounded p-0.5">
                  <button
                    type="button"
                    onClick={() => setRightTab('events')}
                    className={`px-2 py-0.5 rounded-[3px] text-[11px] font-semibold transition-colors ${
                      rightTab === 'events'
                        ? 'bg-[#2f6ea8] text-white'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    Event Log
                  </button>
                  <button
                    type="button"
                    onClick={() => setRightTab('ghost')}
                    className={`px-2 py-0.5 rounded-[3px] text-[11px] font-semibold transition-colors ${
                      rightTab === 'ghost'
                        ? 'bg-[#2f6ea8] text-white'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    Force &amp; Ghost
                  </button>
                  <button
                    type="button"
                    onClick={() => setRightTab('skinDose')}
                    className={`px-2 py-0.5 rounded-[3px] text-[11px] font-semibold transition-colors ${
                      rightTab === 'skinDose'
                        ? 'bg-[#2f6ea8] text-white'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    Skin Dose
                  </button>
                </div>
                <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                  {rightTab === 'events'
                    ? `${metrics.warnings.length} event${metrics.warnings.length === 1 ? '' : 's'}`
                    : rightTab === 'ghost'
                      ? `${safeReport.timeline.length} samples`
                      : `PSD ${Math.round(safeSkinDose.peakSkinDoseMgy)} mGy`}
                </span>
              </div>

              {rightTab === 'events' ? (
                metrics.warnings.length === 0 ? (
                  <div className="flex-1 flex flex-col items-center justify-center text-center py-6 px-4 rounded-md bg-[#10281f]/60 border border-[#2d936c]/30">
                    <ShieldCheck className="w-7 h-7 text-[#2d936c] mb-2" />
                    <div className="text-[13px] font-semibold text-[#8be0bd]">Clean safety record</div>
                    <p className="text-[12px] text-slate-400 mt-1 max-w-xs">
                      No wall trauma, buckling, or distal embolization alerts were recorded.
                    </p>
                  </div>
                ) : (
                  <div className="flex-1 overflow-y-auto space-y-1.5 pr-1">
                    {metrics.warnings.map((w) => {
                      const tone =
                        w.severity === 'critical'
                          ? 'border-[#cf4a4a]/50 bg-[#2a1517] text-[#f0a8a8]'
                          : w.severity === 'warning'
                            ? 'border-[#d99b26]/50 bg-[#2a2010] text-[#ecc67a]'
                            : 'border-[#324156] bg-[#161d29] text-slate-300';
                      return (
                        <div key={w.id} className={`px-2.5 py-1.5 rounded-md border text-[11.5px] flex items-start gap-2 ${tone}`}>
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-[10.5px] font-semibold">{w.code}</span>
                              <span className="font-mono text-[10.5px] opacity-75 tabular-nums">
                                T+{formatTime(w.timestampSec)}
                              </span>
                            </div>
                            <div className="mt-0.5 leading-snug">{w.message}</div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )
              ) : rightTab === 'ghost' ? (
                <div className="flex-1 flex flex-col justify-between gap-2">
                  <svg
                    viewBox={`0 0 ${ghostChart.W} ${ghostChart.H}`}
                    className="w-full h-[185px] rounded-md bg-[#090c10] border border-[#252f3f]"
                  >
                    {/* Horizontal grid lines */}
                    {[5, 10, 15].map((n) => (
                      <line
                        key={n}
                        x1={ghostChart.padL}
                        y1={ghostChart.yForce(n)}
                        x2={ghostChart.W - ghostChart.padR}
                        y2={ghostChart.yForce(n)}
                        stroke={n === 15 ? 'rgba(207,74,74,0.35)' : '#1c2533'}
                        strokeWidth="1"
                        strokeDasharray={n === 15 ? '3,3' : undefined}
                      />
                    ))}

                    {/* Attending Optimal Ghost Band (1.2-6.2 N) */}
                    <polygon
                      points={ghostChart.bandPolygon}
                      fill="rgba(16, 185, 129, 0.16)"
                      stroke="rgba(16, 185, 129, 0.45)"
                      strokeWidth="1"
                    />

                    {/* Milestone vertical ticks along X-axis */}
                    {ghostChart.milestones.map((m, idx) => (
                      <line
                        key={`${m.code}-${idx}`}
                        x1={m.x}
                        y1={ghostChart.H - ghostChart.padB - 6}
                        x2={m.x}
                        y2={ghostChart.H - ghostChart.padB}
                        stroke="#d99b26"
                        strokeWidth="1.4"
                      />
                    ))}

                    {/* Vessel Shift trace (mm, dashed muted cyan) */}
                    {ghostChart.shiftLine && (
                      <polyline
                        points={ghostChart.shiftLine}
                        fill="none"
                        stroke="#38bdf8"
                        strokeOpacity="0.8"
                        strokeWidth="1.4"
                        strokeDasharray="4,3"
                      />
                    )}

                    {/* Operator Tip Force trace (N, clinical steel-blue) */}
                    {ghostChart.forceLine && safeReport.timeline.length >= 2 && (
                      <polyline
                        points={ghostChart.forceLine}
                        fill="none"
                        stroke="#5299d3"
                        strokeWidth="2"
                        strokeLinejoin="round"
                      />
                    )}
                    {safeReport.timeline.length < 2 && (
                      <text
                        x={ghostChart.W / 2}
                        y={ghostChart.padT + 42}
                        textAnchor="middle"
                        fontSize="10"
                        fill="#64748b"
                        fontFamily="ui-sans-serif, system-ui, sans-serif"
                      >
                        Navigate in Angio Suite to record live tip-force telemetry
                      </text>
                    )}

                    {/* Force spike markers (>12 N amber, >15 N red) */}
                    {ghostChart.spikes.map((sp, i) => (
                      <circle
                        key={i}
                        cx={sp.x}
                        cy={sp.y}
                        r="2.8"
                        fill={sp.severe ? '#dc2626' : '#d99b26'}
                      />
                    ))}

                    {/* Axes labels */}
                    <text x="4" y={ghostChart.yForce(15) + 3} fontSize="8.5" fill="#94a3b8" fontFamily="monospace">
                      15N
                    </text>
                    <text x="4" y={ghostChart.yForce(5) + 3} fontSize="8.5" fill="#94a3b8" fontFamily="monospace">
                      5N
                    </text>
                    <text
                      x={ghostChart.W - ghostChart.padR + 4}
                      y={ghostChart.yShift(4) + 3}
                      fontSize="8.5"
                      fill="#38bdf8"
                      fontFamily="monospace"
                    >
                      4mm
                    </text>
                    <text
                      x={ghostChart.padL}
                      y={ghostChart.H - 6}
                      fontSize="8.5"
                      fill="#64748b"
                      fontFamily="monospace"
                    >
                      0s
                    </text>
                    <text
                      x={ghostChart.W - ghostChart.padR - 22}
                      y={ghostChart.H - 6}
                      fontSize="8.5"
                      fill="#64748b"
                      fontFamily="monospace"
                    >
                      {Math.round(ghostChart.maxT)}s
                    </text>
                  </svg>

                  <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[10.5px] text-slate-400">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-[#5299d3]" />
                      Your Force (N)
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 border-t border-dashed border-[#38bdf8]" />
                      Vessel Shift (mm)
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-2 rounded-[2px] bg-[#10b981]/30 border border-[#10b981]/60" />
                      Attending Band (1.2–6.2 N)
                    </span>
                  </div>
                </div>
              ) : (() => {
                const cols = Math.max(1, safeSkinDose.cols);
                const rows = Math.max(1, safeSkinDose.rows);
                const padL = 30;
                const padR = 10;
                const padT = 10;
                const padB = 22;
                const W = 380;
                const H = 175;
                const plotW = W - padL - padR;
                const plotH = H - padT - padB;
                const cellW = plotW / cols;
                const cellH = plotH / rows;
                const psd = Math.round(safeSkinDose.peakSkinDoseMgy);
                let hotIdx = -1;
                let hotVal = 1;
                for (let i = 0; i < safeSkinDose.gridMgy.length; i++) {
                  if (safeSkinDose.gridMgy[i] > hotVal) {
                    hotVal = safeSkinDose.gridMgy[i];
                    hotIdx = i;
                  }
                }
                const hotCol = hotIdx >= 0 ? hotIdx % cols : -1;
                const hotRow = hotIdx >= 0 ? Math.floor(hotIdx / cols) : -1;

                return (
                  <div className="flex-1 flex flex-col justify-between gap-2">
                    <svg
                      viewBox={`0 0 ${W} ${H}`}
                      className="w-full h-[185px] rounded-md bg-[#090c10] border border-[#252f3f]"
                    >
                      {Array.from({ length: rows }).map((_, r) =>
                        Array.from({ length: cols }).map((__, c) => {
                          const val = safeSkinDose.gridMgy[r * cols + c] ?? 0;
                          return (
                            <rect
                              key={`${r}-${c}`}
                              x={padL + c * cellW + 0.6}
                              y={padT + r * cellH + 0.6}
                              width={Math.max(1, cellW - 1.2)}
                              height={Math.max(1, cellH - 1.2)}
                              rx="1.5"
                              fill={skinDoseColor(val)}
                              stroke="#151d29"
                              strokeWidth="0.6"
                            />
                          );
                        })
                      )}
                      {hotIdx >= 0 && (
                        <circle
                          cx={padL + (hotCol + 0.5) * cellW}
                          cy={padT + (hotRow + 0.5) * cellH}
                          r={Math.min(cellW, cellH) * 0.42}
                          fill="none"
                          stroke="#f8fafc"
                          strokeWidth="1.4"
                        />
                      )}
                      {/* Axis ticks */}
                      <text x={padL - 4} y={padT + 8} textAnchor="end" fontSize="8" fill="#64748b" fontFamily="monospace">
                        +45°
                      </text>
                      <text x={padL - 4} y={padT + plotH * 0.5 + 3} textAnchor="end" fontSize="8" fill="#64748b" fontFamily="monospace">
                        0°
                      </text>
                      <text x={padL - 4} y={padT + plotH} textAnchor="end" fontSize="8" fill="#64748b" fontFamily="monospace">
                        −45°
                      </text>
                      <text x={padL} y={H - 6} textAnchor="start" fontSize="8" fill="#64748b" fontFamily="monospace">
                        RAO 135°
                      </text>
                      <text x={padL + plotW * 0.5} y={H - 6} textAnchor="middle" fontSize="8" fill="#94a3b8" fontFamily="monospace">
                        AP 0°
                      </text>
                      <text x={padL + plotW} y={H - 6} textAnchor="end" fontSize="8" fill="#64748b" fontFamily="monospace">
                        LAO 135°
                      </text>
                    </svg>

                    <div className="space-y-1 px-0.5 text-[10.5px]">
                      <div className="flex items-center justify-between gap-2 font-mono tabular-nums">
                        <span
                          className={
                            psd >= 2000
                              ? 'text-[#fca5a5] font-semibold'
                              : psd >= 800
                                ? 'text-[#f3ca74] font-semibold'
                                : 'text-[#7ad8b0] font-semibold'
                          }
                        >
                          PSD {psd} mGy / 2000 mGy
                        </span>
                        <span className="text-slate-400">
                          Hotspot:{' '}
                          <span className="text-slate-200">
                            {psd > 0
                              ? formatCranialAngle(
                                  safeSkinDose.hotspotLaoRaoDeg,
                                  safeSkinDose.hotspotCranCaudDeg
                                )
                              : 'None'}
                          </span>
                        </span>
                      </div>
                      <div className="text-slate-400 leading-snug truncate" title={safeSkinDose.alaraAdvice ?? undefined}>
                        {safeSkinDose.alaraAdvice ??
                          'ALARA skin entrance dose well below 2 Gy threshold — maintain collimation & angle spreading.'}
                      </div>
                    </div>
                  </div>
                );
              })()}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="px-4 py-2.5 border-t border-[#252f3f] flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 flex-wrap">
            <button type="button" onClick={onBackToStudio} className="hosp-btn h-8 px-2.5 text-[11.5px]">
              Back to Case Prep
            </button>
            <button
              type="button"
              onClick={() => void handleCopySummary()}
              title="Copy structured procedure note to clipboard"
              className={`hosp-btn h-8 px-2 text-[11.5px] ${copied ? 'hosp-btn-ok' : ''}`}
            >
              {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5 text-slate-400" />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              type="button"
              onClick={() => exportProcedureReportHtml(clinicalCase, metrics, safeReport)}
              title="Open printable clinical procedure note with Baseline/Control DSA images"
              className="hosp-btn h-8 px-2 text-[11.5px]"
            >
              <FileDown className="w-3.5 h-3.5 text-slate-400" />
              <span>Export PDF</span>
            </button>
            <button
              type="button"
              onClick={() => downloadDicomSrJson(clinicalCase, metrics, safeReport)}
              title="Download structured DICOM-SR telemetry JSON"
              className="hosp-btn h-8 px-2 text-[11.5px]"
            >
              <FileJson className="w-3.5 h-3.5 text-slate-400" />
              <span>JSON</span>
            </button>
            <button
              type="button"
              onClick={() => setDynaCtOpen(true)}
              title="Inspect Table-Side syngo DynaCT cone-beam CT hemorrhage check"
              className="hosp-btn h-8 px-2 text-[11.5px]"
            >
              <Scan className="w-3.5 h-3.5 text-[#8cc0ea]" />
              <span>DynaCT Check</span>
            </button>
          </div>
          <div className="flex items-center gap-1.5">
            <button type="button" onClick={onContinue} className="hosp-btn h-8 px-2.5 text-[11.5px]">
              Continue Practicing
            </button>
            <button type="button" onClick={onRetry} className="hosp-btn h-8 px-2.5 text-[11.5px]">
              Retry Case
            </button>
            {hasNextCase && (
              <button type="button" onClick={onNextCase} className="hosp-btn hosp-btn-primary h-8 px-3 text-[11.5px]">
                <span>Next Case</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      </div>

      <DynaCtModal
        open={dynaCtOpen}
        clinicalCase={clinicalCase}
        perforation={perforation}
        wallTraumaEvents={metrics.wallTraumaEvents}
        contrastUsedMl={metrics.contrastUsedMl}
        onClose={() => setDynaCtOpen(false)}
      />
    </div>
  );
};
