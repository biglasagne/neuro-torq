import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Check,
  ChevronUp,
  Copy,
  FileDown,
  FileJson,
  Info,
  OctagonAlert,
  RotateCcw,
  ScanLine,
  ShieldCheck,
  TriangleAlert,
  X,
} from 'lucide-react';
import type {
  ClinicalCase,
  PerforationState,
  ProcedureMetrics,
  ProcedureReportData,
  ProcedureTimelineSample,
  SafetyWarning,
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
import { GLOSSARY, MTICI_META, caseDisplayName, formatClock } from '../data/glossary';
import { useBrand } from '../state/brand';
import { Button, Chip, Dialog, Segmented, cx, type ChipTone } from './ui';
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

type DetailTab = 'benchmarks' | 'events' | 'force' | 'skin';

/* Live CSS token colours, for SVG attributes so charts follow the active brand theme. */
const HEX = {
  surface1: 'rgb(var(--c-surface-1))',
  line: 'rgb(var(--c-line))',
  ink1: 'rgb(var(--c-ink-1))',
  ink2: 'rgb(var(--c-ink-2))',
  ink3: 'rgb(var(--c-ink-3))',
  accent: 'rgb(var(--c-accent))',
  warn: 'rgb(var(--c-warn))',
  danger: 'rgb(var(--c-danger))',
  info: 'rgb(var(--c-info))',
} as const;

/* -------------------------------------------------------------------------- */
/* Plain-language copy                                                         */
/* -------------------------------------------------------------------------- */

interface BenchmarkRow {
  label: string;
  /** Clinical name, shown as the tooltip. */
  clinical: string;
  value: string;
  target: string;
  passed: boolean;
}

/**
 * The engine decides pass / fail (computeProficiencyBreakdown); this only renames the seven
 * benchmarks in plain words. Rows are matched by position; an unknown row keeps the engine's text.
 */
function buildBenchmarkRows(
  metrics: ProcedureMetrics,
  categories: Array<{ label: string; value: string; benchmark: string; passed: boolean }>
): BenchmarkRow[] {
  const attempts = metrics.passesAttempted;
  const wall = metrics.wallTraumaEvents;
  const plain: Array<Omit<BenchmarkRow, 'passed'>> = [
    {
      label: 'Blood flow restored',
      clinical: 'Reperfusion outcome (mTICI)',
      value: `mTICI ${metrics.mticiGrade} · ${Math.round(metrics.reperfusionPercent)}%`,
      target: 'mTICI 2b or better',
    },
    {
      label: 'Clot out on the first attempt',
      clinical: 'First-pass effect',
      value: `${attempts} ${attempts === 1 ? 'attempt' : 'attempts'}`,
      target: '1 attempt',
    },
    {
      label: 'X-ray time',
      clinical: 'Fluoroscopy time',
      value: formatClock(metrics.fluoroTimeSec),
      target: 'under 05:00',
    },
    {
      label: 'Dose',
      clinical: 'Radiation dose (dose-area product, DAP)',
      value: `${Math.round(metrics.dapMgyCm2).toLocaleString('en-US')} mGy·cm²`,
      target: 'under 15,000 mGy·cm²',
    },
    {
      label: 'Contrast',
      clinical: 'Iodine contrast volume',
      value: `${metrics.contrastUsedMl.toFixed(1)} mL`,
      target: 'under 80 mL',
    },
    {
      label: 'Gentle on the artery',
      clinical: 'Vessel wall safety: peak tip force and wall trauma alerts',
      value: `${metrics.peakForceN.toFixed(1)} N · ${wall} wall ${wall === 1 ? 'alert' : 'alerts'}`,
      target: 'under 14 N, no wall alerts',
    },
    {
      label: 'Final angiogram',
      clinical: 'Control DSA confirmation',
      value: metrics.controlDsaPerformed ? 'Taken' : 'Not taken',
      target: 'taken at the end',
    },
  ];
  return categories.map((cat, i) =>
    plain[i]
      ? { ...plain[i], passed: cat.passed }
      : { label: cat.label, clinical: cat.label, value: cat.value, target: cat.benchmark, passed: cat.passed }
  );
}

/** One sentence of feed-forward, chosen from the first benchmark that was missed. */
function nextTimeTip(
  rows: BenchmarkRow[],
  metrics: ProcedureMetrics
): { heading: string; text: string } {
  const firstMissed = rows.findIndex((r) => !r.passed);
  if (firstMissed === -1) {
    return {
      heading: 'Well done',
      text: 'Every benchmark met. Try a harder case next, or switch to exam mode and do it without hints.',
    };
  }
  const tips = [
    metrics.passesAttempted === 0
      ? 'The clot was not pulled out this time. Follow the guidance bar under the X-ray one step at a time, or watch the demo first.'
      : 'Let the stent grip for a few more seconds and keep suction on while you pull.',
    'Aim for one attempt: wait until the stent has fully gripped the clot, then pull back slowly and steadily.',
    'Plan each move on the roadmap before you make it. Less time moving means less X-ray time.',
    'Narrow the beam and take fewer angiograms to bring the dose down.',
    'Use short contrast puffs and fewer angiograms to save contrast.',
    'Advance more gently — ease off when the force bar turns amber.',
    'Always finish with an angiogram to confirm the result.',
  ];
  return {
    heading: 'Next time',
    text: tips[firstMissed] ?? 'Open the benchmarks below to see what to work on.',
  };
}

/** "A+ — Attending Level" → { letter: "A+", plain: "Expert level" } */
function plainGrade(grade: string): { letter: string; plain: string } {
  const letter = grade.split(' ')[0] || '';
  const plain =
    letter === 'A+'
      ? 'Expert level'
      : letter === 'A'
        ? 'Proficient'
        : letter === 'B'
          ? 'Competent'
          : letter === 'C'
            ? 'Developing'
            : 'Needs practice';
  return { letter, plain };
}

/**
 * Plain-language line for each event the simulator records, keyed by its code. The engine's own
 * (clinical) message stays available as the tooltip. Unknown codes fall back to that message.
 */
const EVENT_COPY: Record<string, string> = {
  CLOT_INTEGRATED: 'The stent gripped the clot.',
  RIM_LOCKED: 'The clot got stuck at the catheter tip.',
  ADAPT_CORKED: 'The clot was captured at the catheter tip.',
  VACUUM_LOST: 'Suction was turned off during the pull and the clot came loose.',
  BEND_SHEAR_OFF: 'The clot sheared off at a sharp bend.',
  FAST_RETRIEVAL: 'Pulled back too fast.',
  NO_FLOW_ARREST: 'Pulled the clot back without the balloon inflated.',
  NO_ASPIRATION: 'Pulled the clot back with suction off.',
  DISTAL_EMBOLIZATION: 'A clot fragment escaped downstream.',
  CLOT_EXTRACTED: 'The clot was removed.',
  VASOSPASM: 'The artery went into spasm.',
  VASOSPASM_RESOLVED: 'The spasm settled.',
  VERAPAMIL_INFUSED: 'Verapamil was given to relax the artery.',
  VESSEL_PERFORATION: 'The artery wall was punctured and started to bleed.',
  PERFORATION_SEALED: 'The bleeding was sealed with the balloon.',
  CYCLIC_ASPIRATION: 'Switched to pulsed suction.',
  PUSH_AND_FLUFF: 'The stent was deployed with a firm grip.',
  BGC_MOVED_INFLATED: 'Tried to move the balloon guide while its balloon was inflated.',
  STENT_PUSHED_DEPLOYED: 'Tried to push the stent forward while it was open.',
  OPHTHALMIC_LEDGE: 'The aspiration catheter caught on a ledge in the carotid bend.',
  UNSUPPORTED_MICROCATHETER: 'The microcatheter went ahead of the wire.',
  FIRM_CLOT_BUCKLING: 'High resistance while crossing a firm clot.',
  WIRE_PERFORATION_RISK: 'The wire reached the end of the artery.',
  VESSEL_SIZE_MISMATCH: 'The device was too large for that artery.',
  WALL_STRESS_HIGH: 'Pushed too hard on the artery wall.',
  PERFORATOR_STRETCH: 'Pulled too hard and stretched small side branches.',
  THREE_DRA_COMPLETE: '3D spin finished.',
};

function plainEvent(code: string, fallback?: string): string {
  if (EVENT_COPY[code]) return EVENT_COPY[code];
  if (fallback) return fallback;
  const s = code.replace(/_/g, ' ').toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function formatArmAngle(laoRao: number, cranCaud: number): string {
  const lr = Math.round(laoRao);
  const cc = Math.round(cranCaud);
  const lrStr = lr === 0 ? 'AP 0°' : lr > 0 ? `LAO ${lr}°` : `RAO ${Math.abs(lr)}°`;
  const ccStr = cc === 0 ? '0°' : cc > 0 ? `CRAN ${cc}°` : `CAUD ${Math.abs(cc)}°`;
  return `${lrStr} · ${ccStr}`;
}

/** Width of an element in CSS pixels, so the charts draw 1:1 and their text keeps its size. */
function useElementWidth<T extends HTMLElement>(fallback: number): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => {
      const w = Math.round(el.clientWidth);
      if (w > 0) setWidth(w);
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/* -------------------------------------------------------------------------- */
/* Benchmarks                                                                  */
/* -------------------------------------------------------------------------- */

const BenchmarkList: React.FC<{ rows: BenchmarkRow[] }> = ({ rows }) => (
  <ul className="m-0 list-none p-0">
    {rows.map((row, i) => (
      <li
        key={row.label}
        className={cx('flex h-8 items-center gap-3', i > 0 && 'border-t border-line')}
      >
        <span className="min-w-0 flex-1 truncate text-13 text-ink-1" title={row.clinical}>
          {row.label}
        </span>
        <span className="w-[136px] shrink-0 whitespace-nowrap text-right text-13 font-medium text-ink-1">
          {row.value}
        </span>
        <span className="w-[176px] shrink-0 whitespace-nowrap text-12 text-ink-3">Target: {row.target}</span>
        <span
          className={cx(
            'flex w-[64px] shrink-0 items-center gap-1.5 text-12 font-medium',
            row.passed ? 'text-accent' : 'text-danger'
          )}
        >
          {row.passed ? <Check className="h-3.5 w-3.5" /> : <X className="h-3.5 w-3.5" />}
          {row.passed ? 'Met' : 'Missed'}
        </span>
      </li>
    ))}
  </ul>
);

/* -------------------------------------------------------------------------- */
/* What happened (event log)                                                   */
/* -------------------------------------------------------------------------- */

const EventList: React.FC<{ warnings: SafetyWarning[] }> = ({ warnings }) => {
  if (warnings.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center text-center">
        <ShieldCheck className="h-7 w-7 text-accent" />
        <div className="mt-3 text-14 font-medium text-ink-1">A clean run</div>
        <p className="mt-1 max-w-sm text-13 text-ink-2">
          Nothing went wrong: no injuries to the artery wall, no kinked devices and no clot fragments
          escaping downstream.
        </p>
      </div>
    );
  }
  return (
    <ul className="m-0 h-full list-none overflow-y-auto p-0 pr-1">
      {warnings.map((w, i) => {
        const icon =
          w.severity === 'critical' ? (
            <OctagonAlert className="h-4 w-4 text-danger" aria-label="Serious" />
          ) : w.severity === 'warning' ? (
            <TriangleAlert className="h-4 w-4 text-warn" aria-label="Caution" />
          ) : (
            <Info className="h-4 w-4 text-ink-3" aria-label="Note" />
          );
        return (
          <li
            key={w.id}
            className={cx('flex items-start gap-3 py-2', i > 0 && 'border-t border-line')}
            title={w.message}
          >
            <span className="mt-px shrink-0">{icon}</span>
            <span className="min-w-0 flex-1 text-13 text-ink-1">{plainEvent(w.code, w.message)}</span>
            <span className="shrink-0 text-12 text-ink-3">{formatClock(w.timestampSec)}</span>
          </li>
        );
      })}
    </ul>
  );
};

/* -------------------------------------------------------------------------- */
/* Force trace                                                                 */
/* -------------------------------------------------------------------------- */

/** One marker per excursion above 12 N: the highest sample of each run, not every sample. */
function forcePeaks(timeline: ProcedureTimelineSample[]): ProcedureTimelineSample[] {
  const peaks: ProcedureTimelineSample[] = [];
  let best: ProcedureTimelineSample | null = null;
  for (const p of timeline) {
    if (p.tipForceN > 12) {
      if (!best || p.tipForceN > best.tipForceN) best = p;
    } else if (best) {
      peaks.push(best);
      best = null;
    }
  }
  if (best) peaks.push(best);
  return peaks;
}

const FT = {
  H: 172,
  padL: 30,
  padR: 10,
  forceTop: 18,
  forceBottom: 94,
  stretchTop: 124,
  stretchBottom: 152,
  maxForce: 20,
  maxStretch: 8,
} as const;

/**
 * Two small charts that share one time axis: the force at the device tip (against the range an
 * expert stays in) and how far the artery was stretched. Hover to read any moment.
 */
const ForceTrace: React.FC<{ timeline: ProcedureTimelineSample[]; elapsedSec: number }> = ({
  timeline,
  elapsedSec,
}) => {
  const [hover, setHover] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [wrapRef, W] = useElementWidth<HTMLDivElement>(624);

  const chart = useMemo(() => {
    const maxT = Math.max(20, elapsedSec, timeline.length > 0 ? timeline[timeline.length - 1].tSec : 0);
    const plotW = W - FT.padL - FT.padR;
    const xOf = (t: number) => FT.padL + (Math.min(maxT, Math.max(0, t)) / maxT) * plotW;
    const yForce = (f: number) =>
      FT.forceTop +
      (1 - Math.min(FT.maxForce, Math.max(0, f)) / FT.maxForce) * (FT.forceBottom - FT.forceTop);
    const yStretch = (s: number) =>
      FT.stretchTop +
      (1 - Math.min(FT.maxStretch, Math.max(0, s)) / FT.maxStretch) * (FT.stretchBottom - FT.stretchTop);

    const expert = buildAttendingGhostCurve(maxT);
    const bandTop = expert.map((g) => `${xOf(g.tSec).toFixed(1)},${yForce(g.forceMaxN).toFixed(1)}`);
    const bandBottom = [...expert]
      .reverse()
      .map((g) => `${xOf(g.tSec).toFixed(1)},${yForce(g.forceMinN).toFixed(1)}`);

    return {
      maxT,
      plotW,
      xOf,
      yForce,
      yStretch,
      band: [...bandTop, ...bandBottom].join(' '),
      forceLine: timeline.map((p) => `${xOf(p.tSec).toFixed(1)},${yForce(p.tipForceN).toFixed(1)}`).join(' '),
      stretchLine: timeline
        .map((p) => `${xOf(p.tSec).toFixed(1)},${yStretch(p.vesselShiftMm).toFixed(1)}`)
        .join(' '),
      spikes: forcePeaks(timeline).map((p) => ({
        x: xOf(p.tSec),
        y: yForce(p.tipForceN),
        severe: p.tipForceN > 15,
      })),
      events: timeline.filter((p) => Boolean(p.eventCode)).map((p) => xOf(p.tSec)),
    };
  }, [timeline, elapsedSec, W]);

  const hasTrace = timeline.length >= 2;
  const hovered = hover !== null && hasTrace ? timeline[hover] : null;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg || !hasTrace) return;
    const rect = svg.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
    const t = ((x - FT.padL) / chart.plotW) * chart.maxT;
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < timeline.length; i++) {
      const d = Math.abs(timeline[i].tSec - t);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    setHover(best);
  };

  const axisText = { fontSize: 11, fill: HEX.ink3 } as const;
  const right = W - FT.padR;
  const hx = hovered ? chart.xOf(hovered.tSec) : 0;

  return (
    <div className="flex h-full flex-col justify-between">
      <div ref={wrapRef} className="relative">
        <svg
          ref={svgRef}
          width={W}
          height={FT.H}
          viewBox={`0 0 ${W} ${FT.H}`}
          className="block"
          role="img"
          aria-label="Force at the device tip and artery stretch over the course of the procedure"
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        >
          {/* Force */}
          <text x={0} y={11} {...axisText}>
            Force at the tip (N)
          </text>
          {[5, 10].map((n) => (
            <line key={n} x1={FT.padL} x2={right} y1={chart.yForce(n)} y2={chart.yForce(n)} stroke={HEX.line} />
          ))}
          <line x1={FT.padL} x2={right} y1={FT.forceBottom} y2={FT.forceBottom} stroke={HEX.line} />
          {[5, 10, 15].map((n) => (
            <text key={n} x={FT.padL - 8} y={chart.yForce(n) + 4} textAnchor="end" {...axisText}>
              {n}
            </text>
          ))}
          <polygon points={chart.band} fill={HEX.accent} fillOpacity={0.14} />
          <line
            x1={FT.padL}
            x2={right}
            y1={chart.yForce(15)}
            y2={chart.yForce(15)}
            stroke={HEX.danger}
            strokeOpacity={0.65}
          />
          <text x={right} y={chart.yForce(15) - 5} textAnchor="end" {...axisText}>
            Too much force above 15 N
          </text>
          {chart.events.map((x, i) => (
            <line
              key={i}
              x1={x}
              x2={x}
              y1={FT.forceBottom + 2}
              y2={FT.forceBottom + 8}
              stroke={HEX.ink2}
              strokeWidth={2}
              strokeLinecap="round"
            />
          ))}
          {hasTrace ? (
            <polyline
              points={chart.forceLine}
              fill="none"
              stroke={HEX.info}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          ) : null}
          {chart.spikes.map((sp, i) => (
            <circle
              key={i}
              cx={sp.x}
              cy={sp.y}
              r={4}
              fill={sp.severe ? HEX.danger : HEX.warn}
              stroke={HEX.surface1}
              strokeWidth={2}
            />
          ))}

          {/* Artery stretch */}
          <text x={0} y={FT.stretchTop - 9} {...axisText}>
            Artery stretch (mm)
          </text>
          <line x1={FT.padL} x2={right} y1={chart.yStretch(4)} y2={chart.yStretch(4)} stroke={HEX.line} />
          <line x1={FT.padL} x2={right} y1={FT.stretchBottom} y2={FT.stretchBottom} stroke={HEX.line} />
          {[4, 8].map((n) => (
            <text key={n} x={FT.padL - 8} y={chart.yStretch(n) + 4} textAnchor="end" {...axisText}>
              {n}
            </text>
          ))}
          {hasTrace ? (
            <polyline
              points={chart.stretchLine}
              fill="none"
              stroke={HEX.ink2}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          ) : null}

          {/* Shared time axis */}
          {[0, 0.25, 0.5, 0.75, 1].map((u) => (
            <text
              key={u}
              x={FT.padL + u * chart.plotW}
              y={FT.H - 4}
              textAnchor={u === 0 ? 'start' : u === 1 ? 'end' : 'middle'}
              {...axisText}
            >
              {formatClock(u * chart.maxT)}
            </text>
          ))}

          {/* Hover read-out */}
          {hovered ? (
            <g pointerEvents="none">
              <line x1={hx} x2={hx} y1={FT.forceTop} y2={FT.stretchBottom} stroke={HEX.ink3} />
              <circle
                cx={hx}
                cy={chart.yForce(hovered.tipForceN)}
                r={4}
                fill={HEX.info}
                stroke={HEX.surface1}
                strokeWidth={2}
              />
              <circle
                cx={hx}
                cy={chart.yStretch(hovered.vesselShiftMm)}
                r={4}
                fill={HEX.ink2}
                stroke={HEX.surface1}
                strokeWidth={2}
              />
            </g>
          ) : null}
        </svg>

        {hovered ? (
          <div
            className="nv-popover pointer-events-none absolute top-3 z-10 whitespace-nowrap px-3 py-2 text-12 text-ink-2"
            style={{
              left: hx,
              transform: hx > W * 0.6 ? 'translateX(calc(-100% - 12px))' : 'translateX(12px)',
            }}
          >
            <div className="text-ink-3">{formatClock(hovered.tSec)}</div>
            <div>
              Force <span className="font-medium text-ink-1">{hovered.tipForceN.toFixed(1)} N</span>
            </div>
            <div>
              Stretch <span className="font-medium text-ink-1">{hovered.vesselShiftMm.toFixed(1)} mm</span>
            </div>
            {hovered.eventCode ? <div className="text-ink-1">{plainEvent(hovered.eventCode)}</div> : null}
          </div>
        ) : null}

        {!hasTrace ? (
          <div className="pointer-events-none absolute inset-x-0 top-[46px] text-center text-13 text-ink-2">
            Nothing recorded yet. Move a device and its force will be traced here.
          </div>
        ) : null}
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-12 text-ink-2">
        <span className="inline-flex items-center gap-2">
          <span className="h-0.5 w-4 rounded-full bg-info" />
          Your force
        </span>
        <span className="inline-flex items-center gap-2" title="The force an experienced operator stays within">
          <span className="h-2.5 w-4 rounded-sm bg-accent/25" />
          Expert range, 1.2–6.2 N
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-warn" />
          Over 12 N
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-danger" />
          Over 15 N
        </span>
        <span className="inline-flex items-center gap-2" title="A moment listed under “What happened”">
          <span className="h-2 w-0.5 rounded-full bg-ink-2" />
          Event
        </span>
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* Skin dose                                                                   */
/* -------------------------------------------------------------------------- */

/** Sequential ramp for entrance skin dose (mGy). Unchanged from the dose tracker's map. */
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

const SKIN_RAMP_SAMPLES = [0, 10, 30, 80, 200, 500, 1000, 1700, 2500];

const SkinDosePanel: React.FC<{ skinDose: SkinDoseMapState }> = ({ skinDose }) => {
  const cols = Math.max(1, skinDose.cols);
  const rows = Math.max(1, skinDose.rows);
  const [wrapRef, fullW] = useElementWidth<HTMLDivElement>(624);
  const W = Math.max(240, fullW - 252);
  const H = 176;
  const padL = 62;
  const padR = 2;
  const padT = 4;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const cellW = plotW / cols;
  const cellH = plotH / rows;
  const psd = Math.round(skinDose.peakSkinDoseMgy);

  let hotIdx = -1;
  let hotVal = 1;
  for (let i = 0; i < skinDose.gridMgy.length; i++) {
    if (skinDose.gridMgy[i] > hotVal) {
      hotVal = skinDose.gridMgy[i];
      hotIdx = i;
    }
  }
  const hotCol = hotIdx >= 0 ? hotIdx % cols : -1;
  const hotRow = hotIdx >= 0 ? Math.floor(hotIdx / cols) : -1;

  // The dose grid runs from foot-tilt (row 0) to head-tilt and from RAO (column 0) to LAO.
  const yOfRow = (r: number) => padT + (rows - 1 - r) * cellH;
  const azOf = (c: number) => -135 + (c + 0.5) * (270 / cols);
  const elOf = (r: number) => -45 + (r + 0.5) * (90 / rows);

  const status: { tone: ChipTone; word: string; icon: React.ReactNode } =
    psd >= 2000
      ? { tone: 'danger', word: 'Over the limit', icon: <OctagonAlert className="h-3.5 w-3.5" /> }
      : psd >= 800
        ? { tone: 'warn', word: 'Getting high', icon: <TriangleAlert className="h-3.5 w-3.5" /> }
        : { tone: 'accent', word: 'Safe', icon: <Check className="h-3.5 w-3.5" /> };

  const away = skinDose.hotspotLaoRaoDeg >= 0 ? 'RAO' : 'LAO';
  const advice =
    psd >= 2000
      ? `Over 2 Gy the skin can redden. Swing the frontal X-ray arm about 20° towards ${away}, narrow the beam and take fewer angiograms.`
      : psd >= 800
        ? `Getting close to 1 Gy. Swing the frontal X-ray arm about 15° towards ${away}, or narrow the beam.`
        : 'Well below the 2 Gy limit. Keep the beam narrow and change the angle now and then to spread the dose.';

  const axisText = { fontSize: 11, fill: HEX.ink3 } as const;

  return (
    <div ref={wrapRef} className="flex h-full gap-6">
      <svg
        width={W}
        height={H}
        viewBox={`0 0 ${W} ${H}`}
        className="block shrink-0"
        role="img"
        aria-label="Map of X-ray dose to the skin, by X-ray arm angle"
      >
        {Array.from({ length: rows }).map((_, r) =>
          Array.from({ length: cols }).map((__, c) => {
            const val = skinDose.gridMgy[r * cols + c] ?? 0;
            return (
              <rect
                key={`${r}-${c}`}
                x={padL + c * cellW + 1}
                y={yOfRow(r) + 1}
                width={Math.max(1, cellW - 2)}
                height={Math.max(1, cellH - 2)}
                rx={2}
                fill={skinDoseColor(val)}
              >
                <title>{`${formatArmAngle(azOf(c), elOf(r))} — ${Math.round(val).toLocaleString('en-US')} mGy`}</title>
              </rect>
            );
          })
        )}
        {hotIdx >= 0 ? (
          <circle
            cx={padL + (hotCol + 0.5) * cellW}
            cy={yOfRow(hotRow) + cellH * 0.5}
            r={Math.min(cellW, cellH) * 0.42}
            fill="none"
            stroke={HEX.ink1}
            strokeWidth={1.5}
            pointerEvents="none"
          />
        ) : null}
        <text x={padL - 8} y={padT + 12} textAnchor="end" {...axisText}>
          CRAN 45°
        </text>
        <text x={padL - 8} y={padT + plotH * 0.5 + 4} textAnchor="end" {...axisText}>
          0°
        </text>
        <text x={padL - 8} y={padT + plotH - 2} textAnchor="end" {...axisText}>
          CAUD 45°
        </text>
        <text x={padL} y={H - 4} textAnchor="start" {...axisText}>
          RAO 135°
        </text>
        <text x={padL + plotW * 0.5} y={H - 4} textAnchor="middle" {...axisText}>
          AP 0°
        </text>
        <text x={padL + plotW} y={H - 4} textAnchor="end" {...axisText}>
          LAO 135°
        </text>
      </svg>

      <div className="flex min-w-0 flex-1 flex-col" style={{ height: H }}>
        <div className="nv-label" title="Peak skin dose (PSD): the highest dose any one patch of skin received">
          Highest skin dose
        </div>
        <div className="mt-1 flex items-center gap-2">
          <span className="text-20 font-semibold text-ink-1">
            {psd.toLocaleString('en-US')}
            <span className="ml-1 text-13 font-normal text-ink-2">mGy</span>
          </span>
          <Chip tone={status.tone} icon={status.icon}>
            {status.word}
          </Chip>
        </div>
        <div className="mt-1 text-12 text-ink-3">
          Limit 2,000 mGy · hottest spot{' '}
          {psd > 0 ? formatArmAngle(skinDose.hotspotLaoRaoDeg, skinDose.hotspotCranCaudDeg) : 'none yet'}
        </div>
        <p className="mt-3 text-13 text-ink-2" title={skinDose.alaraAdvice ?? undefined}>
          {advice}
        </p>
        <div className="mt-auto">
          <div className="flex gap-0.5">
            {SKIN_RAMP_SAMPLES.map((v) => (
              <span key={v} className="h-2 flex-1 rounded-sm" style={{ backgroundColor: skinDoseColor(v) }} />
            ))}
          </div>
          <div className="mt-1 flex justify-between text-12 text-ink-3">
            <span>0</span>
            <span>2,000+ mGy</span>
          </div>
        </div>
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* Results                                                                     */
/* -------------------------------------------------------------------------- */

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
  const [brand] = useBrand();
  const breakdown = useMemo(() => computeProficiencyBreakdown(metrics), [metrics]);
  const [tab, setTab] = useState<DetailTab>('benchmarks');
  const [copied, setCopied] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [dynaCtOpen, setDynaCtOpen] = useState(false);

  const bodyRef = useRef<HTMLDivElement | null>(null);
  const exportRef = useRef<HTMLDivElement | null>(null);
  const copiedTimerRef = useRef<number | null>(null);

  const safeReport = useMemo(() => reportData ?? createEmptyProcedureReport(false), [reportData]);
  const safeSkinDose = useMemo(() => skinDose ?? createInitialSkinDoseMap(), [skinDose]);

  // Start from the summary every time Results opens.
  useEffect(() => {
    if (open) return;
    setTab('benchmarks');
    setExportOpen(false);
    setDynaCtOpen(false);
    setCopied(false);
  }, [open]);

  useEffect(
    () => () => {
      if (copiedTimerRef.current !== null) window.clearTimeout(copiedTimerRef.current);
    },
    []
  );

  // Escape closes the export menu first, then Results. A dialog stacked on top (the CT check,
  // help) handles its own Escape, so this one stands down unless Results is the top dialog.
  const escRef = useRef({ exportOpen, onContinue });
  escRef.current = { exportOpen, onContinue };
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      const mine = bodyRef.current?.closest('[role="dialog"]');
      const all = document.querySelectorAll('[role="dialog"]');
      if (mine && all.length > 0 && all[all.length - 1] !== mine) return;
      e.stopPropagation();
      if (escRef.current.exportOpen) setExportOpen(false);
      else escRef.current.onContinue();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [open]);

  // Click outside closes the export menu.
  useEffect(() => {
    if (!exportOpen) return;
    const onDown = (e: PointerEvent) => {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) setExportOpen(false);
    };
    window.addEventListener('pointerdown', onDown, true);
    return () => window.removeEventListener('pointerdown', onDown, true);
  }, [exportOpen]);

  if (!open) return null;

  const outcome = MTICI_META[metrics.mticiGrade] ?? MTICI_META['0'];
  const tone: 'accent' | 'warn' | 'danger' = outcome.success
    ? 'accent'
    : metrics.mticiGrade === '2a'
      ? 'warn'
      : 'danger';
  const reperfusion = Math.round(Math.max(0, Math.min(100, metrics.reperfusionPercent)));
  const score = Math.round(Math.max(0, Math.min(100, metrics.overallScore)));
  const grade = plainGrade(breakdown.grade);
  const rows = buildBenchmarkRows(metrics, breakdown.categories);
  const metCount = rows.filter((r) => r.passed).length;
  const tip = nextTimeTip(rows, metrics);
  const caseName = caseDisplayName(clinicalCase.occlusionLabel);
  const mticiMeaning = GLOSSARY.find((g) => g.term === 'mTICI')?.meaning ?? '';

  const ringRadius = 44;
  const ringLength = 2 * Math.PI * ringRadius;

  const handleCopySummary = async () => {
    const lines = [
      `${brand.productName} results · ${brand.companyName}`,
      `Case: ${caseName} (${clinicalCase.patientAge} ${clinicalCase.patientSex}, NIHSS ${clinicalCase.nihss})${safeReport.examModeUsed ? ' [exam mode]' : ''}`,
      `Result: ${outcome.plain} — mTICI ${metrics.mticiGrade} (${outcome.clinical}, ${reperfusion}%)`,
      `Attempts: ${metrics.passesAttempted} | Final angiogram: ${metrics.controlDsaPerformed ? 'taken' : 'not taken'}`,
      `Total time: ${formatClock(metrics.procedureElapsedSec)} | X-ray time: ${formatClock(metrics.fluoroTimeSec)} (${metrics.dsaRunsCount} ${metrics.dsaRunsCount === 1 ? 'angiogram' : 'angiograms'}) | Dose: ${Math.round(metrics.dapMgyCm2)} mGy·cm² | Contrast: ${metrics.contrastUsedMl.toFixed(1)} mL`,
      `Peak force: ${metrics.peakForceN.toFixed(1)} N | Wall alerts: ${metrics.wallTraumaEvents}`,
      `Score: ${score}/100 (${breakdown.grade})`,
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
      if (copiedTimerRef.current !== null) window.clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = window.setTimeout(() => setCopied(false), 2200);
    } catch {
      setCopied(false);
    }
  };

  const numbers: Array<{ label: string; value: string; unit?: string; title: string }> = [
    {
      label: 'Attempts',
      value: String(metrics.passesAttempted),
      title: 'How many times you pulled back to remove the clot (passes). One is the goal.',
    },
    {
      label: 'Total time',
      value: formatClock(metrics.procedureElapsedSec),
      title: 'Time from the start of the case',
    },
    {
      label: 'X-ray time',
      value: formatClock(metrics.fluoroTimeSec),
      title: `Fluoroscopy time · ${metrics.dsaRunsCount} ${metrics.dsaRunsCount === 1 ? 'angiogram' : 'angiograms'} recorded`,
    },
    {
      label: 'Contrast',
      value: metrics.contrastUsedMl.toFixed(1),
      unit: 'mL',
      title: 'Iodine contrast injected',
    },
    {
      label: 'Peak force',
      value: metrics.peakForceN.toFixed(1),
      unit: 'N',
      title: 'The hardest any device tip pushed on the artery wall',
    },
  ];

  const eventCount = metrics.warnings.length;
  const detailMeta =
    tab === 'benchmarks'
      ? `${metCount} of ${rows.length} met`
      : tab === 'events'
        ? eventCount === 0
          ? 'No events'
          : `${eventCount} ${eventCount === 1 ? 'event' : 'events'}`
        : tab === 'force'
          ? `Peak ${metrics.peakForceN.toFixed(1)} N`
          : `Peak ${Math.round(safeSkinDose.peakSkinDoseMgy).toLocaleString('en-US')} mGy`;

  const nextIsPrimary = outcome.success && hasNextCase;

  const menuItem =
    'flex h-9 w-full items-center gap-3 rounded-control border-0 bg-transparent px-3 text-left text-13 text-ink-1 hover:bg-surface-2 cursor-pointer';

  const footer = (
    <>
      <div className="flex items-center gap-2">
        <Button variant="ghost" onClick={onBackToStudio}>
          Back to cases
        </Button>
        <div ref={exportRef} className="relative">
          <Button
            aria-haspopup="menu"
            aria-expanded={exportOpen}
            onClick={() => setExportOpen((v) => !v)}
            icon={copied ? <Check className="h-4 w-4 text-accent" /> : undefined}
          >
            {copied ? 'Copied' : 'Export'}
            {copied ? null : (
              <ChevronUp className={cx('h-4 w-4 text-ink-3', exportOpen && 'rotate-180')} />
            )}
          </Button>
          {exportOpen ? (
            <div role="menu" className="nv-popover nv-rise absolute bottom-full left-0 z-10 mb-2 w-60 p-1">
              <button
                type="button"
                role="menuitem"
                className={menuItem}
                title="Copy a short text summary to the clipboard"
                onClick={() => {
                  setExportOpen(false);
                  void handleCopySummary();
                }}
              >
                <Copy className="h-4 w-4 text-ink-3" />
                Copy summary
              </button>
              <button
                type="button"
                role="menuitem"
                className={menuItem}
                title="Open a printable report with the before and after angiograms"
                onClick={() => {
                  setExportOpen(false);
                  exportProcedureReportHtml(clinicalCase, metrics, safeReport);
                }}
              >
                <FileDown className="h-4 w-4 text-ink-3" />
                Save as PDF
              </button>
              <button
                type="button"
                role="menuitem"
                className={menuItem}
                title="Download every measurement as a structured file (DICOM-SR style JSON)"
                onClick={() => {
                  setExportOpen(false);
                  downloadDicomSrJson(clinicalCase, metrics, safeReport);
                }}
              >
                <FileJson className="h-4 w-4 text-ink-3" />
                Download data (JSON)
              </button>
              <div className="nv-divider my-1" />
              <button
                type="button"
                role="menuitem"
                className={menuItem}
                title="Cone-beam CT (DynaCT) to look for bleeding in the brain"
                onClick={() => {
                  setExportOpen(false);
                  setDynaCtOpen(true);
                }}
              >
                <ScanLine className="h-4 w-4 text-ink-3" />
                CT check for bleeding
              </button>
            </div>
          ) : null}
        </div>
      </div>
      <div className="flex items-center gap-2">
        <Button variant="ghost" onClick={onContinue} title="Close Results and carry on with this case">
          Keep practising
        </Button>
        {nextIsPrimary ? (
          <>
            <Button onClick={onRetry} icon={<RotateCcw className="h-4 w-4" />}>
              Try again
            </Button>
            <Button variant="primary" onClick={onNextCase}>
              Next case
              <ArrowRight className="h-4 w-4" />
            </Button>
          </>
        ) : (
          <>
            {hasNextCase ? <Button onClick={onNextCase}>Next case</Button> : null}
            <Button variant="primary" onClick={onRetry} icon={<RotateCcw className="h-4 w-4" />}>
              Try again
            </Button>
          </>
        )}
      </div>
    </>
  );

  return (
    <>
      <Dialog
        open={open}
        onClose={onContinue}
        title="Results"
        widthClass="max-w-3xl"
        closeOnEscape={false}
        subtitle={
          <span className="inline-flex items-center gap-2">
            <span
              title={`${clinicalCase.occlusionLabel} · NIHSS ${clinicalCase.nihss}${
                clinicalCase.archType === 'Custom' ? '' : ` · ${clinicalCase.archType} arch`
              }`}
            >
              {caseName} · {clinicalCase.patientAge} {clinicalCase.patientSex}
            </span>
            {safeReport.examModeUsed ? (
              <Chip tone="warn" title="Done without hints">
                Exam
              </Chip>
            ) : null}
          </span>
        }
        footer={footer}
      >
        <div ref={bodyRef} className="flex flex-col gap-4">
          {/* Verdict */}
          <section className="flex items-center gap-8">
            <div className="min-w-0 flex-1">
              <h3 className="nv-display m-0">{outcome.plain}</h3>
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <Chip
                  tone={tone}
                  title={mticiMeaning}
                  icon={
                    outcome.success ? <Check className="h-3.5 w-3.5" /> : <X className="h-3.5 w-3.5" />
                  }
                >
                  mTICI {metrics.mticiGrade}
                </Chip>
                <span className="text-13 text-ink-2" title={outcome.detail}>
                  {outcome.clinical}
                </span>
              </div>
              <div className="mt-4 text-13 text-ink-2">
                <span className="font-medium text-ink-1">{reperfusion}%</span> of the blocked territory is
                flowing again
              </div>
              <div
                className={cx(
                  'mt-2 h-1.5 overflow-hidden rounded-full',
                  tone === 'accent' ? 'bg-accent/15' : tone === 'warn' ? 'bg-warn/15' : 'bg-danger/15'
                )}
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={reperfusion}
              >
                <div
                  className={cx(
                    'h-full rounded-full',
                    tone === 'accent' ? 'bg-accent' : tone === 'warn' ? 'bg-warn' : 'bg-danger'
                  )}
                  style={{ width: `${reperfusion}%` }}
                />
              </div>
              {!metrics.controlDsaPerformed ? (
                <p className="m-0 mt-3 flex items-center gap-2 text-13 text-ink-2">
                  <TriangleAlert className="h-4 w-4 shrink-0 text-warn" />
                  No final angiogram was taken, so the result is unconfirmed.
                </p>
              ) : null}
            </div>

            <div className="flex w-[148px] shrink-0 flex-col items-center text-center" title={breakdown.grade}>
              <div className="relative h-[104px] w-[104px]">
                <svg viewBox="0 0 104 104" className="h-full w-full -rotate-90" aria-hidden="true">
                  <circle cx="52" cy="52" r={ringRadius} fill="none" strokeWidth="8" className="stroke-surface-3" />
                  {score > 0 ? (
                    <circle
                      cx="52"
                      cy="52"
                      r={ringRadius}
                      fill="none"
                      strokeWidth="8"
                      strokeLinecap="round"
                      className="stroke-accent"
                      strokeDasharray={ringLength}
                      strokeDashoffset={ringLength * (1 - score / 100)}
                    />
                  ) : null}
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center">
                  <span className="text-28 font-semibold text-ink-1">{score}</span>
                  <span className="-mt-1 text-12 text-ink-3">/ 100</span>
                </div>
              </div>
              <div className="mt-2 text-13 font-medium text-ink-1">{grade.plain}</div>
              <div className="text-12 text-ink-3">Score · grade {grade.letter}</div>
            </div>
          </section>

          {/* One takeaway */}
          <section className="rounded-panel bg-accent/10 p-4">
            <div className="text-12 font-medium text-accent">{tip.heading}</div>
            <p className="m-0 mt-1 text-14 text-ink-1">{tip.text}</p>
          </section>

          {/* Five numbers */}
          <section className="grid grid-cols-5 gap-2">
            {numbers.map((n) => (
              <div key={n.label} className="rounded-control bg-surface-2 px-3 py-2.5" title={n.title}>
                <div className="text-12 text-ink-3">{n.label}</div>
                <div className="mt-0.5 text-20 font-semibold text-ink-1">
                  {n.value}
                  {n.unit ? <span className="ml-1 text-13 font-normal text-ink-2">{n.unit}</span> : null}
                </div>
              </div>
            ))}
          </section>

          {/* Details on demand */}
          <section>
            <div className="flex items-center justify-between gap-3">
              <Segmented<DetailTab>
                ariaLabel="Result details"
                value={tab}
                onChange={setTab}
                options={[
                  { value: 'benchmarks', label: 'Benchmarks' },
                  { value: 'events', label: 'What happened', title: 'Everything the simulator flagged, in order' },
                  { value: 'force', label: 'Force trace', title: 'How hard you pushed, moment by moment' },
                  { value: 'skin', label: 'Skin dose', title: 'Where the X-ray dose landed on the skin' },
                ]}
              />
              <span className="text-12 text-ink-3">{detailMeta}</span>
            </div>
            <div className="mt-3 h-[204px]">
              {tab === 'benchmarks' ? (
                <BenchmarkList rows={rows} />
              ) : tab === 'events' ? (
                <EventList warnings={metrics.warnings} />
              ) : tab === 'force' ? (
                <ForceTrace timeline={safeReport.timeline} elapsedSec={metrics.procedureElapsedSec} />
              ) : (
                <SkinDosePanel skinDose={safeSkinDose} />
              )}
            </div>
          </section>
        </div>
      </Dialog>

      <DynaCtModal
        open={dynaCtOpen}
        clinicalCase={clinicalCase}
        perforation={perforation}
        wallTraumaEvents={metrics.wallTraumaEvents}
        contrastUsedMl={metrics.contrastUsedMl}
        onClose={() => setDynaCtOpen(false)}
      />
    </>
  );
};
