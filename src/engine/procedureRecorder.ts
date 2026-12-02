import type {
  ClinicalCase,
  ProcedureMetrics,
  ProcedureReportData,
  ProcedureTimelineSample,
  SimulationState,
} from '../types/simulation';
import { computeProficiencyBreakdown } from './metricsEngine';
import { getBrand } from '../state/brand';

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

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;border:1px solid #d5dce6;border-radius:6px;background:#fbfcfe">
    <line x1="${padL}" y1="${yForce(5)}" x2="${w - padR}" y2="${yForce(5)}" stroke="#e6ecf3" stroke-width="1"/>
    <line x1="${padL}" y1="${yForce(10)}" x2="${w - padR}" y2="${yForce(10)}" stroke="#e6ecf3" stroke-width="1"/>
    <line x1="${padL}" y1="${yForce(15)}" x2="${w - padR}" y2="${yForce(15)}" stroke="#f3d5d5" stroke-width="1" stroke-dasharray="3,3"/>
    <polygon points="${bandTop} ${bandBot}" fill="rgba(16,185,129,0.16)" stroke="rgba(16,185,129,0.45)" stroke-width="1"/>
    ${forcePts ? `<polyline points="${forcePts}" fill="none" stroke="#2563eb" stroke-width="2"/>` : ''}
    ${shiftPts ? `<polyline points="${shiftPts}" fill="none" stroke="#0891b2" stroke-width="1.5" stroke-dasharray="4,3"/>` : ''}
    <text x="6" y="${yForce(15) + 3}" font-size="9" fill="#64748b" font-family="monospace">15N</text>
    <text x="6" y="${yForce(5) + 3}" font-size="9" fill="#64748b" font-family="monospace">5N</text>
    <text x="${w - padR + 4}" y="${yShift(4) + 3}" font-size="9" fill="#0e7490" font-family="monospace">4mm</text>
    <text x="${padL}" y="${h - 6}" font-size="9" fill="#64748b" font-family="monospace">0s</text>
    <text x="${w - padR - 24}" y="${h - 6}" font-size="9" fill="#64748b" font-family="monospace">${Math.round(maxT)}s</text>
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

  const dsaImagesHtml =
    reportData.baselineDsaDataUrl || reportData.controlDsaDataUrl
      ? `<section class="section">
          <h2>Angiographic Keyframes (Baseline vs. Final Control DSA)</h2>
          <div class="dsa-grid">
            <figure class="dsa-card">
              ${
                reportData.baselineDsaDataUrl
                  ? `<img src="${reportData.baselineDsaDataUrl}" alt="Baseline DSA" />`
                  : `<div class="dsa-empty">Baseline DSA not captured</div>`
              }
              <figcaption>Baseline Pre-Thrombectomy DSA · ${escapeHtml(clinicalCase.occlusionLabel)}</figcaption>
            </figure>
            <figure class="dsa-card">
              ${
                reportData.controlDsaDataUrl
                  ? `<img src="${reportData.controlDsaDataUrl}" alt="Control DSA" />`
                  : `<div class="dsa-empty">Control DSA not captured</div>`
              }
              <figcaption>Post-Retrieval Control DSA · mTICI ${escapeHtml(metrics.mticiGrade)} (${Math.round(metrics.reperfusionPercent)}%)</figcaption>
            </figure>
          </div>
        </section>`
      : '';

  const benchmarksRows = breakdown.categories
    .map(
      (c) => `<tr>
        <td>${escapeHtml(c.label)}</td>
        <td class="mono">${escapeHtml(c.value)}</td>
        <td class="mono muted">${escapeHtml(c.benchmark)}</td>
        <td class="${c.passed ? 'ok' : 'fail'}">${c.passed ? 'PASS' : 'REVIEW'}</td>
      </tr>`
    )
    .join('');

  const warningRows =
    metrics.warnings.length === 0
      ? `<tr><td colspan="3" class="muted">No safety alerts or wall trauma events recorded.</td></tr>`
      : metrics.warnings
          .map(
            (w) => `<tr>
              <td class="mono">T+${formatTime(w.timestampSec)}</td>
              <td class="mono">${escapeHtml(w.code)}</td>
              <td>${escapeHtml(w.message)}</td>
            </tr>`
          )
          .join('');

  const brand = getBrand();
  const reportAccent = brand.id === 'torq-red' ? '#c81e1e' : '#248abc';

  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>${escapeHtml(brand.productName)} Clinical Procedure Note — ${escapeHtml(clinicalCase.occlusionLabel)}</title>
<style>
  @page { size: letter; margin: 14mm; }
  * { box-sizing: border-box; }
  body { font-family: 'Barlow', -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; color: #121316; background: #fff; margin: 0; padding: 20px; font-size: 12px; line-height: 1.4; }
  .wrap { max-width: 820px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid ${reportAccent}; padding-bottom: 10px; margin-bottom: 14px; }
  header h1 { margin: 0; font-size: 18px; color: #0f172a; letter-spacing: -0.01em; }
  header .sub { font-size: 11px; color: #475569; margin-top: 2px; }
  header .meta { text-align: right; font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 10.5px; color: #475569; }
  .banner { display: grid; grid-template-columns: 1.4fr 1fr; gap: 12px; margin-bottom: 14px; }
  .card { border: 1px solid #cbd5e1; border-radius: 4px; padding: 10px 12px; background: #f8fafc; }
  .mtici { font-size: 24px; font-weight: 800; font-family: 'IBM Plex Mono', ui-monospace, monospace; color: #047857; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 10px; font-weight: 700; font-family: 'IBM Plex Mono', ui-monospace, monospace; border: 1px solid #94a3b8; color: #1e293b; margin-left: 6px; }
  .badge.fpe { border-color: #059669; color: #047857; background: #ecfdf5; }
  .badge.exam { border-color: #b45309; color: #92400e; background: #fffbeb; }
  .kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 14px; }
  .kpi { border: 1px solid #cbd5e1; border-radius: 4px; padding: 7px 9px; }
  .kpi .k { font-size: 10px; text-transform: uppercase; color: #64748b; }
  .kpi .v { font-size: 15px; font-weight: 700; font-family: 'IBM Plex Mono', ui-monospace, monospace; margin-top: 2px; }
  .section { margin-bottom: 14px; page-break-inside: avoid; }
  .section h2 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: #334155; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; margin: 0 0 8px 0; }
  .dsa-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .dsa-card { margin: 0; border: 1px solid #cbd5e1; border-radius: 4px; overflow: hidden; background: #0b0f15; }
  .dsa-card img { display: block; width: 100%; height: 210px; object-fit: contain; background: #0b0f15; }
  .dsa-empty { height: 210px; display: flex; align-items: center; justify-content: center; color: #94a3b8; font-size: 11px; }
  .dsa-card figcaption { padding: 5px 8px; background: #f1f5f9; color: #334155; font-size: 10.5px; font-weight: 600; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #e2e8f0; }
  th { background: #f1f5f9; color: #334155; font-size: 10px; text-transform: uppercase; }
  .mono { font-family: 'IBM Plex Mono', ui-monospace, monospace; }
  .muted { color: #64748b; }
  .ok { color: #047857; font-weight: 700; font-family: 'IBM Plex Mono', ui-monospace, monospace; }
  .fail { color: #b91c1c; font-weight: 700; font-family: 'IBM Plex Mono', ui-monospace, monospace; }
  footer { margin-top: 16px; border-top: 1px solid #cbd5e1; padding-top: 8px; font-size: 10px; color: #64748b; display: flex; justify-content: space-between; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>${escapeHtml(brand.productName)} Neuro-Interventional Procedure Note</h1>
      <div class="sub">Mechanical Thrombectomy Clinical Proficiency &amp; Dosimetry Report · ${escapeHtml(brand.tagline)}</div>
    </div>
    <div class="meta">
      <div>Generated: ${escapeHtml(nowIso)}</div>
      <div>${escapeHtml(clinicalCase.datasetSource ?? `${brand.productName} Vascular Twin Suite`)}</div>
    </div>
  </header>

  <div class="banner">
    <div class="card">
      <div style="font-size:10px;text-transform:uppercase;color:#64748b;font-weight:600">Patient &amp; Target Occlusion</div>
      <div style="font-size:14px;font-weight:700;margin-top:2px">${escapeHtml(clinicalCase.title)}</div>
      <div style="margin-top:3px;color:#334155">
        ${clinicalCase.patientAge}${clinicalCase.patientSex} · NIHSS ${clinicalCase.nihss} · ASPECTS ${clinicalCase.aspectsScore} · ${escapeHtml(clinicalCase.occlusionLabel)}
        ${reportData.examModeUsed ? '<span class="badge exam">BLIND EXAM</span>' : ''}
      </div>
      ${clinicalCase.anatomyVariantNote ? `<div style="margin-top:3px;font-size:10.5px;color:#475569">${escapeHtml(clinicalCase.anatomyVariantNote)}</div>` : ''}
    </div>
    <div class="card">
      <div style="font-size:10px;text-transform:uppercase;color:#64748b;font-weight:600">Angiographic Outcome</div>
      <div style="display:flex;align-items:center;margin-top:2px">
        <span class="mtici">mTICI ${escapeHtml(metrics.mticiGrade)}</span>
        ${fpe ? '<span class="badge fpe">FIRST-PASS EFFECT</span>' : ''}
      </div>
      <div style="margin-top:3px;color:#334155">
        Reperfusion: <b>${Math.round(metrics.reperfusionPercent)}%</b> · Proficiency: <b>${score}/100 (${escapeHtml(breakdown.grade)})</b>
      </div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="k">Groin-Reperf</div><div class="v">${formatTime(metrics.procedureElapsedSec)}</div></div>
    <div class="kpi"><div class="k">Fluoro Time</div><div class="v">${formatTime(metrics.fluoroTimeSec)}</div></div>
    <div class="kpi"><div class="k">DAP Dose</div><div class="v">${Math.round(metrics.dapMgyCm2)}</div></div>
    <div class="kpi"><div class="k">Contrast</div><div class="v">${metrics.contrastUsedMl.toFixed(1)} mL</div></div>
    <div class="kpi"><div class="k">Passes</div><div class="v">${metrics.passesAttempted}</div></div>
    <div class="kpi"><div class="k">Peak Force</div><div class="v">${metrics.peakForceN.toFixed(1)} N</div></div>
  </div>

  ${dsaImagesHtml}

  <section class="section">
    <h2>Force &amp; Vessel Shift Timeline vs. Attending Optimal Envelope (1.2–6.2 N)</h2>
    ${buildPrintableTimelineSvg(reportData.timeline, metrics.procedureElapsedSec)}
  </section>

  <section class="section">
    <h2>Clinical Proficiency Benchmarks</h2>
    <table>
      <thead><tr><th>Criterion</th><th>Measured</th><th>Benchmark</th><th>Status</th></tr></thead>
      <tbody>${benchmarksRows}</tbody>
    </table>
  </section>

  <section class="section">
    <h2>Procedural &amp; Safety Event Log</h2>
    <table>
      <thead><tr><th>Time</th><th>Code</th><th>Clinical Message</th></tr></thead>
      <tbody>${warningRows}</tbody>
    </table>
  </section>

  <footer>
    <span>${escapeHtml(brand.productName)} · ${escapeHtml(brand.companyName)}</span>
    <span>Educational &amp; simulation record — not for diagnostic patient charting</span>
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
  triggerFileDownload(blob, `${brand.exportPrefix}_Report_${clinicalCase.id}.html`);
}

/**
 * Exports structured DICOM-SR-style JSON telemetry for fellowship review or research analytics.
 */
export function downloadDicomSrJson(
  clinicalCase: ClinicalCase,
  metrics: ProcedureMetrics,
  reportData: ProcedureReportData
): void {
  const brand = getBrand();
  const breakdown = computeProficiencyBreakdown(metrics);
  const payload = {
    schema: `${brand.exportPrefix}.DICOM-SR.v1`,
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
  triggerFileDownload(blob, `${brand.exportPrefix}_DICOM_SR_${clinicalCase.id}.json`);
}
