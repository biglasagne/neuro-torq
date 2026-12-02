import type {
  ClinicalCase,
  ProcedureMetrics,
  ProcedureReportData,
  ProcedureTimelineSample,
  SimulationState,
} from '../types/simulation';
import { computeProficiencyBreakdown } from './metricsEngine';
import { MTICI_META, caseDisplayName, patientPhrase } from '../data/glossary';

const MAX_TIMELINE_SAMPLES = 600;
const MIN_SAMPLE_INTERVAL_SEC = 0.5;

export interface AttendingGhostPoint {
  tSec: number;
  forceMinN: number;
  forceMaxN: number;
  forceNominalN: number;
  shiftMaxMm: number;
}

export function createEmptyProcedureReport(examModeUsed = false): ProcedureReportData {
  return {
    timeline: [],
    baselineDsaDataUrl: null,
    controlDsaDataUrl: null,
    examModeUsed,
  };
}

/**
 * Appends a compact telemetry sample to `report.timeline` at most every 0.5s,
 * or immediately when a new warning/milestone event is recorded.
 * Safely caps the timeline at 600 samples.
 */
export function appendTimelineSample(
  report: ProcedureReportData,
  simState: SimulationState
): ProcedureReportData {
  const tSec = Math.max(0, simState.metrics.procedureElapsedSec);
  const warnings = simState.metrics.warnings;
  const latestWarning = warnings.length > 0 ? warnings[warnings.length - 1] : null;
  const lastSample = report.timeline.length > 0 ? report.timeline[report.timeline.length - 1] : null;

  const isNewEvent =
    latestWarning !== null &&
    Math.abs(latestWarning.timestampSec - tSec) < 0.75 &&
    (!lastSample || lastSample.eventCode !== latestWarning.code || tSec - lastSample.tSec >= 1.5);

  const dueByTime = !lastSample || tSec - lastSample.tSec >= MIN_SAMPLE_INTERVAL_SEC;
  if (!dueByTime && !isNewEvent) {
    if (simState.examMode && !report.examModeUsed) {
      report.examModeUsed = true;
    }
    return report;
  }

  const sample: ProcedureTimelineSample = {
    tSec: Number(tSec.toFixed(2)),
    tipForceN: Number(Math.max(0, simState.coaxial.hapticForceN).toFixed(2)),
    vesselShiftMm: Number(Math.max(0, simState.deformation?.maxShiftMm ?? 0).toFixed(2)),
    reperfusionPercent: Math.round(simState.metrics.reperfusionPercent),
    fluoroOn: Boolean(simState.fluoroPedalDown),
    ...(isNewEvent && latestWarning ? { eventCode: latestWarning.code } : {}),
  };

  if (report.timeline.length >= MAX_TIMELINE_SAMPLES) {
    // Downsample older half gently while preserving events and latest trajectory
    const compacted: ProcedureTimelineSample[] = [];
    for (let i = 0; i < report.timeline.length; i++) {
      if (i % 2 === 0 || report.timeline[i].eventCode || i >= report.timeline.length - 40) {
        compacted.push(report.timeline[i]);
      }
    }
    report.timeline = compacted;
  }

  report.timeline.push(sample);
  if (simState.examMode) {
    report.examModeUsed = true;
  }
  return report;
}

/**
 * Generates an attending-level optimal force & vessel-shift benchmark envelope
 * across the procedure duration (`1.2–6.2 N` tip force, `0.4–2.6 mm` traction shift).
 */
export function buildAttendingGhostCurve(durationSec: number): AttendingGhostPoint[] {
  const total = Math.max(20, durationSec);
  const count = 25;
  const pts: AttendingGhostPoint[] = [];

  for (let i = 0; i < count; i++) {
    const u = i / (count - 1);
    const tSec = u * total;
    // Gentle physiological envelope: baseline access -> siphon/clot crossing (~0.35-0.55) -> controlled retrieval (~0.68-0.84) -> control DSA
    const navBump = Math.exp(-Math.pow((u - 0.42) / 0.16, 2));
    const pullBump = Math.exp(-Math.pow((u - 0.74) / 0.12, 2));

    const forceMinN = Number((1.2 + 0.6 * navBump + 0.9 * pullBump).toFixed(2));
    const forceMaxN = Number((3.6 + 1.5 * navBump + 2.6 * pullBump).toFixed(2));
    const clampedMax = Math.min(6.2, forceMaxN);
    const forceNominalN = Number(((forceMinN + clampedMax) * 0.5).toFixed(2));
    const shiftMaxMm = Number((0.4 + 0.8 * navBump + 2.2 * pullBump).toFixed(2));

    pts.push({
      tSec: Number(tSec.toFixed(2)),
      forceMinN,
      forceMaxN: clampedMax,
      forceNominalN,
      shiftMaxMm: Math.min(2.6, shiftMaxMm),
    });
  }

  return pts;
}

function formatTime(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Plain-language line for each event the simulator records, keyed by its code. The engine's own
 * (clinical) message stays available as the tooltip. Unknown codes fall back to that message.
 * Shared by the Results dialog and the printable report.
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

export function plainEvent(code: string, fallback?: string): string {
  if (EVENT_COPY[code]) return EVENT_COPY[code];
  if (fallback) return fallback;
  const s = code.replace(/_/g, ' ').toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function buildPrintableTimelineSvg(timeline: ProcedureTimelineSample[], durationSec: number): string {
  const w = 640;
  const h = 150;
  const padL = 36;
  const padR = 36;
  const padT = 14;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxT = Math.max(15, durationSec, timeline[timeline.length - 1]?.tSec ?? 15);
  const maxF = 20;
  const maxS = 8;

  const xOf = (t: number) => padL + (Math.min(maxT, Math.max(0, t)) / maxT) * plotW;
  const yForce = (f: number) => padT + (1 - Math.min(maxF, Math.max(0, f)) / maxF) * plotH;
  const yShift = (s: number) => padT + (1 - Math.min(maxS, Math.max(0, s)) / maxS) * plotH;

  const ghost = buildAttendingGhostCurve(maxT);
  const bandTop = ghost.map((g) => `${xOf(g.tSec).toFixed(1)},${yForce(g.forceMaxN).toFixed(1)}`).join(' ');
  const bandBot = [...ghost]
    .reverse()
    .map((g) => `${xOf(g.tSec).toFixed(1)},${yForce(g.forceMinN).toFixed(1)}`)
    .join(' ');

  const forcePts = timeline.map((p) => `${xOf(p.tSec).toFixed(1)},${yForce(p.tipForceN).toFixed(1)}`).join(' ');
  const shiftPts = timeline
    .map((p) => `${xOf(p.tSec).toFixed(1)},${yShift(p.vesselShiftMm).toFixed(1)}`)
    .join(' ');

  const font = 'font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif"';
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" style="display:block;width:100%;height:auto">
    <line x1="${padL}" y1="${yForce(5)}" x2="${w - padR}" y2="${yForce(5)}" stroke="#deded9" stroke-width="1"/>
    <line x1="${padL}" y1="${yForce(10)}" x2="${w - padR}" y2="${yForce(10)}" stroke="#deded9" stroke-width="1"/>
    <line x1="${padL}" y1="${yForce(0)}" x2="${w - padR}" y2="${yForce(0)}" stroke="#deded9" stroke-width="1"/>
    <line x1="${padL}" y1="${yForce(15)}" x2="${w - padR}" y2="${yForce(15)}" stroke="#b3261e" stroke-opacity="0.55" stroke-width="1"/>
    <polygon points="${bandTop} ${bandBot}" fill="#0b7a62" fill-opacity="0.13"/>
    ${shiftPts ? `<polyline points="${shiftPts}" fill="none" stroke="#55554f" stroke-width="1.25" stroke-dasharray="4,3" stroke-linejoin="round"/>` : ''}
    ${forcePts ? `<polyline points="${forcePts}" fill="none" stroke="#1b1b19" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round"/>` : ''}
    <text x="${padL - 6}" y="${yForce(15) + 3.5}" text-anchor="end" font-size="10" fill="#55554f" ${font}>15 N</text>
    <text x="${padL - 6}" y="${yForce(10) + 3.5}" text-anchor="end" font-size="10" fill="#55554f" ${font}>10 N</text>
    <text x="${padL - 6}" y="${yForce(5) + 3.5}" text-anchor="end" font-size="10" fill="#55554f" ${font}>5 N</text>
    <text x="${w - padR + 6}" y="${yShift(4) + 3.5}" font-size="10" fill="#55554f" ${font}>4 mm</text>
    <text x="${padL}" y="${h - 5}" font-size="10" fill="#55554f" ${font}>${formatTime(0)}</text>
    <text x="${w - padR}" y="${h - 5}" text-anchor="end" font-size="10" fill="#55554f" ${font}>${formatTime(maxT)}</text>
  </svg>`;
}

function triggerFileDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
    a.remove();
  }, 1500);
}

/**
 * Generates a hospital-grade printable clinical procedure note (with embedded Baseline & Control DSA
 * keyframes when captured, mTICI outcome, dosimetry, Attending-Ghost chart, benchmarks, and event log).
 * Opens a print-ready window or falls back cleanly to a downloadable HTML report when popups are blocked.
 */
export function exportProcedureReportHtml(
  clinicalCase: ClinicalCase,
  metrics: ProcedureMetrics,
  reportData: ProcedureReportData
): void {
  const breakdown = computeProficiencyBreakdown(metrics);
  const fpe =
    metrics.passesAttempted === 1 &&
    (metrics.mticiGrade === '2c' || metrics.mticiGrade === '3');
  const nowIso = new Date().toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  const score = Math.round(Math.max(0, Math.min(100, metrics.overallScore)));

  const outcome = MTICI_META[metrics.mticiGrade] ?? MTICI_META['0'];
  const caseName = caseDisplayName(clinicalCase.occlusionLabel);
  const reperfusion = Math.round(Math.max(0, Math.min(100, metrics.reperfusionPercent)));
  const gradeLetter = breakdown.grade.split(' ')[0] || '';
  const gradePlain =
    gradeLetter === 'A+'
      ? 'Expert level'
      : gradeLetter === 'A'
        ? 'Proficient'
        : gradeLetter === 'B'
          ? 'Competent'
          : gradeLetter === 'C'
            ? 'Developing'
            : 'Needs practice';
  const source = clinicalCase.isRealData
    ? `Real patient scan${clinicalCase.datasetSource ? ` · ${clinicalCase.datasetSource}` : ''}`
    : (clinicalCase.datasetSource ?? 'Training anatomy');

  const dsaImagesHtml =
    reportData.baselineDsaDataUrl || reportData.controlDsaDataUrl
      ? `<section class="section">
          <h2>Angiograms: before and after</h2>
          <div class="dsa-grid">
            <figure class="dsa-card">
              ${
                reportData.baselineDsaDataUrl
                  ? `<img src="${reportData.baselineDsaDataUrl}" alt="First angiogram" />`
                  : `<div class="dsa-empty">No first angiogram was recorded</div>`
              }
              <figcaption><b>Before</b> · first angiogram · ${escapeHtml(caseName)}</figcaption>
            </figure>
            <figure class="dsa-card">
              ${
                reportData.controlDsaDataUrl
                  ? `<img src="${reportData.controlDsaDataUrl}" alt="Final angiogram" />`
                  : `<div class="dsa-empty">No final angiogram was recorded</div>`
              }
              <figcaption><b>After</b> · final angiogram · mTICI ${escapeHtml(metrics.mticiGrade)} (${reperfusion}%)</figcaption>
            </figure>
          </div>
        </section>`
      : '';

  // Plain names for the engine's benchmarks; the engine's own (clinical) name stays underneath.
  const benchmarkNames: Record<string, string> = {
    'Reperfusion Outcome (mTICI)': 'Blood flow restored',
    'First-Pass Effect': 'Clot out on the first attempt',
    'Fluoroscopy Time': 'X-ray time',
    'Radiation Dose (DAP)': 'Dose',
    'Iodine Contrast Volume': 'Contrast',
    'Vessel Wall Safety & Haptics': 'Gentle on the artery',
    'Control DSA Confirmation': 'Final angiogram',
  };
  const metCount = breakdown.categories.filter((c) => c.passed).length;

  const benchmarksRows = breakdown.categories
    .map(
      (c) => `<tr>
        <td>${escapeHtml(benchmarkNames[c.label] ?? c.label)}${
          benchmarkNames[c.label] ? `<div class="small muted">${escapeHtml(c.label)}</div>` : ''
        }</td>
        <td class="num">${escapeHtml(c.value)}</td>
        <td class="muted">${escapeHtml(c.benchmark)}</td>
        <td class="${c.passed ? 'ok' : 'fail'}">${c.passed ? '&#10003; Met' : '&#10005; Missed'}</td>
      </tr>`
    )
    .join('');

  const warningRows =
    metrics.warnings.length === 0
      ? `<tr><td colspan="3" class="muted">A clean run: nothing was flagged.</td></tr>`
      : metrics.warnings
          .map(
            (w) => `<tr>
              <td class="num nowrap">${formatTime(w.timestampSec)}</td>
              <td>${escapeHtml(plainEvent(w.code, w.message))}</td>
              <td class="small muted nowrap">${escapeHtml(w.code)}</td>
            </tr>`
          )
          .join('');

  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NeuroVIST results — ${escapeHtml(caseName)}</title>
<style>
  @page { size: auto; margin: 14mm; }
  * { box-sizing: border-box; }
  html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; color: #1b1b19; background: #fafaf8; margin: 0; padding: 32px 24px; font-size: 13px; line-height: 1.45; font-variant-numeric: tabular-nums; }
  .wrap { max-width: 760px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; padding-bottom: 12px; border-bottom: 1px solid #deded9; }
  .brand { font-size: 13px; font-weight: 600; letter-spacing: -0.01em; }
  .brand span { color: #0b7a62; }
  header .meta { font-size: 12px; color: #55554f; text-align: right; }
  .verdict { display: flex; justify-content: space-between; align-items: flex-start; gap: 32px; padding: 24px 0 20px; }
  .eyebrow { font-size: 12px; color: #55554f; }
  h1 { margin: 4px 0 0; font-size: 28px; line-height: 1.2; font-weight: 600; letter-spacing: -0.02em; }
  .verdict .line { margin-top: 8px; color: #55554f; }
  .verdict .line b { color: #1b1b19; font-weight: 600; }
  .pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-right: 6px; border: 1px solid #deded9; color: #1b1b19; background: #fff; }
  .pill.good { border-color: #0b7a62; color: #0b7a62; }
  .pill.bad { border-color: #b3261e; color: #b3261e; }
  .pill.exam { border-color: #8a5a00; color: #8a5a00; }
  .bar { margin-top: 12px; height: 6px; border-radius: 999px; background: #e9e9e4; overflow: hidden; max-width: 420px; }
  .bar i { display: block; height: 100%; border-radius: 999px; background: #0b7a62; }
  .bar.bad i { background: #b3261e; }
  .note { margin-top: 10px; font-size: 12px; color: #8a5a00; }
  .score { flex: none; text-align: right; }
  .score .n { font-size: 40px; line-height: 1; font-weight: 600; letter-spacing: -0.02em; }
  .score .n small { font-size: 14px; font-weight: 400; color: #55554f; letter-spacing: 0; }
  .score .g { margin-top: 6px; font-weight: 600; }
  .score .s { font-size: 12px; color: #55554f; }
  .kpis { display: grid; grid-template-columns: repeat(6, 1fr); border-top: 1px solid #deded9; border-bottom: 1px solid #deded9; margin-bottom: 24px; }
  .kpi { padding: 12px 12px 12px 0; }
  .kpi + .kpi { padding-left: 12px; border-left: 1px solid #deded9; }
  .kpi .k { font-size: 12px; color: #55554f; }
  .kpi .v { font-size: 18px; font-weight: 600; margin-top: 2px; white-space: nowrap; }
  .kpi .v small { font-size: 12px; font-weight: 400; color: #55554f; }
  .section { margin-bottom: 24px; page-break-inside: avoid; break-inside: avoid; }
  .section h2 { font-size: 14px; font-weight: 600; margin: 0 0 8px; display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
  .section h2 span { font-size: 12px; font-weight: 400; color: #55554f; }
  .dsa-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .dsa-card { margin: 0; }
  .dsa-card img { display: block; width: 100%; height: 230px; object-fit: contain; background: #000; border-radius: 8px; }
  .dsa-empty { height: 230px; display: flex; align-items: center; justify-content: center; color: #55554f; font-size: 12px; border: 1px dashed #deded9; border-radius: 8px; }
  .dsa-card figcaption { padding-top: 6px; color: #55554f; font-size: 12px; }
  .dsa-card figcaption b { color: #1b1b19; font-weight: 600; }
  .chart { border: 1px solid #deded9; border-radius: 8px; background: #fff; padding: 8px 4px 4px; }
  .legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin-top: 8px; font-size: 12px; color: #55554f; }
  .legend i { display: inline-block; vertical-align: middle; margin-right: 6px; }
  .legend .l-force { width: 16px; border-top: 2px solid #1b1b19; }
  .legend .l-band { width: 16px; height: 9px; background: rgba(11,122,98,0.18); border-radius: 2px; }
  .legend .l-stretch { width: 16px; border-top: 1.5px dashed #55554f; }
  .legend .l-limit { width: 16px; border-top: 1px solid #b3261e; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 12px 7px 0; border-bottom: 1px solid #deded9; vertical-align: top; }
  th:last-child, td:last-child { padding-right: 0; }
  th { font-size: 12px; font-weight: 500; color: #55554f; }
  .num { font-weight: 600; }
  .small { font-size: 11px; }
  .muted { color: #55554f; font-weight: 400; }
  .nowrap { white-space: nowrap; }
  .ok { color: #0b7a62; font-weight: 600; white-space: nowrap; }
  .fail { color: #b3261e; font-weight: 600; white-space: nowrap; }
  footer { margin-top: 8px; padding-top: 10px; border-top: 1px solid #deded9; font-size: 11px; color: #55554f; display: flex; justify-content: space-between; gap: 16px; }
  @media print { body { padding: 0; background: #fff; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">Neuro<span>VIST</span> · Results</div>
    <div class="meta">${escapeHtml(nowIso)} · ${escapeHtml(source)}</div>
  </header>

  <div class="verdict">
    <div>
      <div class="eyebrow">${escapeHtml(caseName)} · ${escapeHtml(patientPhrase(clinicalCase.patientAge, clinicalCase.patientSex))} · NIHSS ${clinicalCase.nihss} · ASPECTS ${clinicalCase.aspectsScore}</div>
      <h1>${escapeHtml(outcome.plain)}</h1>
      <div class="line">
        <span class="pill ${outcome.success ? 'good' : 'bad'}">mTICI ${escapeHtml(metrics.mticiGrade)}</span>${
          fpe ? '<span class="pill good">First attempt</span>' : ''
        }${reportData.examModeUsed ? '<span class="pill exam">Exam mode</span>' : ''}
        ${escapeHtml(outcome.clinical)} · <b>${reperfusion}%</b> of the blocked territory is flowing again
      </div>
      <div class="bar${outcome.success ? '' : ' bad'}"><i style="width:${reperfusion}%"></i></div>
      ${
        metrics.controlDsaPerformed
          ? ''
          : '<div class="note">No final angiogram was taken, so the result is unconfirmed.</div>'
      }
    </div>
    <div class="score">
      <div class="n">${score}<small> / 100</small></div>
      <div class="g">${escapeHtml(gradePlain)}</div>
      <div class="s">Score · grade ${escapeHtml(gradeLetter)}</div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="k">Attempts</div><div class="v">${metrics.passesAttempted}</div></div>
    <div class="kpi"><div class="k">Total time</div><div class="v">${formatTime(metrics.procedureElapsedSec)}</div></div>
    <div class="kpi"><div class="k">X-ray time</div><div class="v">${formatTime(metrics.fluoroTimeSec)}</div></div>
    <div class="kpi"><div class="k">Dose</div><div class="v">${Math.round(metrics.dapMgyCm2).toLocaleString('en-US')} <small>mGy·cm²</small></div></div>
    <div class="kpi"><div class="k">Contrast</div><div class="v">${metrics.contrastUsedMl.toFixed(1)} <small>mL</small></div></div>
    <div class="kpi"><div class="k">Peak force</div><div class="v">${metrics.peakForceN.toFixed(1)} <small>N</small></div></div>
  </div>

  ${dsaImagesHtml}

  <section class="section">
    <h2>Benchmarks <span>${metCount} of ${breakdown.categories.length} met</span></h2>
    <table>
      <thead><tr><th>Benchmark</th><th>Your result</th><th>Target</th><th>Outcome</th></tr></thead>
      <tbody>${benchmarksRows}</tbody>
    </table>
  </section>

  <section class="section">
    <h2>Force trace <span>Force at the device tip and artery stretch over time</span></h2>
    <div class="chart">${buildPrintableTimelineSvg(reportData.timeline, metrics.procedureElapsedSec)}</div>
    <div class="legend">
      <span><i class="l-force"></i>Your force</span>
      <span><i class="l-band"></i>Expert range, 1.2–6.2 N</span>
      <span><i class="l-limit"></i>Too much force above 15 N</span>
      <span><i class="l-stretch"></i>Artery stretch (right axis)</span>
    </div>
  </section>

  <section class="section">
    <h2>What happened <span>${metrics.warnings.length} ${metrics.warnings.length === 1 ? 'event' : 'events'}</span></h2>
    <table>
      <thead><tr><th>Time</th><th>Event</th><th>Code</th></tr></thead>
      <tbody>${warningRows}</tbody>
    </table>
  </section>

  <footer>
    <span>NeuroVIST thrombectomy simulator${clinicalCase.anatomyVariantNote ? ` · ${escapeHtml(clinicalCase.anatomyVariantNote)}` : ''}</span>
    <span>Training record from a simulation. Not a patient record.</span>
  </footer>
</div>
</body>
</html>`;

  try {
    const popup = typeof window !== 'undefined' ? window.open('', '_blank', 'width=960,height=780') : null;
    if (popup && popup.document) {
      popup.document.open();
      popup.document.write(html);
      popup.document.close();
      window.setTimeout(() => {
        try {
          popup.focus();
          popup.print();
        } catch {
          // Print dialog may be suppressed in headless contexts
        }
      }, 220);
      return;
    }
  } catch {
    // Fall back to direct HTML report download
  }

  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  triggerFileDownload(blob, `NeuroVIST_Report_${clinicalCase.id}.html`);
}

/**
 * Exports structured DICOM-SR-style JSON telemetry for fellowship review or research analytics.
 */
export function downloadDicomSrJson(
  clinicalCase: ClinicalCase,
  metrics: ProcedureMetrics,
  reportData: ProcedureReportData
): void {
  const breakdown = computeProficiencyBreakdown(metrics);
  const payload = {
    schema: 'NeuroVIST.DICOM-SR.v1',
    generatedAtUtc: new Date().toISOString(),
    examModeUsed: reportData.examModeUsed,
    case: {
      id: clinicalCase.id,
      title: clinicalCase.title,
      occlusionLabel: clinicalCase.occlusionLabel,
      modality: clinicalCase.modality,
      isRealData: Boolean(clinicalCase.isRealData),
      datasetSource: clinicalCase.datasetSource ?? null,
      patientAge: clinicalCase.patientAge,
      patientSex: clinicalCase.patientSex,
      nihss: clinicalCase.nihss,
      aspectsScore: clinicalCase.aspectsScore,
      archType: clinicalCase.archType,
    },
    outcome: {
      mticiGrade: metrics.mticiGrade,
      reperfusionPercent: Math.round(metrics.reperfusionPercent),
      firstPassEffect:
        metrics.passesAttempted === 1 &&
        (metrics.mticiGrade === '2c' || metrics.mticiGrade === '3'),
      passesAttempted: metrics.passesAttempted,
      controlDsaPerformed: metrics.controlDsaPerformed,
      overallScore: Math.round(metrics.overallScore),
      proficiencyGrade: breakdown.grade,
    },
    dosimetryAndHaptics: {
      procedureElapsedSec: Number(metrics.procedureElapsedSec.toFixed(1)),
      fluoroTimeSec: Number(metrics.fluoroTimeSec.toFixed(1)),
      dsaRunsCount: metrics.dsaRunsCount,
      dapMgyCm2: Math.round(metrics.dapMgyCm2),
      contrastUsedMl: Number(metrics.contrastUsedMl.toFixed(1)),
      peakForceN: Number(metrics.peakForceN.toFixed(2)),
      wallTraumaEvents: metrics.wallTraumaEvents,
    },
    benchmarks: breakdown.categories,
    warnings: metrics.warnings,
    timeline: reportData.timeline,
    keyframesCaptured: {
      baselineDsa: Boolean(reportData.baselineDsaDataUrl),
      controlDsa: Boolean(reportData.controlDsaDataUrl),
    },
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  triggerFileDownload(blob, `NeuroVIST_DICOM_SR_${clinicalCase.id}.json`);
}
