import type {
  ClinicalCase,
  MTICIGrade,
  ProcedureMetrics,
  ProctorStep,
  SafetyWarning,
  SimulationState,
  VascularGraph,
} from '../types/simulation';
import {
  clamp,
  computeReperfusionAndMTICI,
  createInitialContrastState,
} from './hemodynamics';
import {
  createInitialCoaxialState,
  createInitialPerforationState,
  createInitialThrombusState,
  createInitialVasospasmState,
  type PhysicsEvent,
} from './catheterPhysics';
import { createInitialDeformationAndParticles } from './wasmPhysicsBridge';

const WALL_TRAUMA_CODES = new Set<string>([
  'WALL_STRESS_HIGH',
  'WIRE_PERFORATION_RISK',
  'VESSEL_SIZE_MISMATCH',
  'BGC_MOVED_INFLATED',
  'STENT_PUSHED_DEPLOYED',
  'VESSEL_PERFORATION',
]);

function createInitialProctorSteps(): ProctorStep[] {
  return [
    {
      id: 'baseline_dsa',
      title: '1. Baseline Angiogram (DSA)',
      detail: 'Run DSA with contrast injection (X / C) to identify arterial occlusion cutoff.',
      completed: false,
      active: true,
    },
    {
      id: 'roadmap',
      title: '2. Capture Arterial Roadmap',
      detail: 'Capture peak arterial opacification (R) for live roadmap navigation.',
      completed: false,
      active: false,
    },
    {
      id: 'cross_wire',
      title: '3. Cross Clot with Microwire',
      detail: 'Steer Synchro-2 J-tip (A/D torque, W advance) past bifurcations & distal to thrombus.',
      completed: false,
      active: false,
    },
    {
      id: 'cross_micro',
      title: '4. Track Microcatheter Distally',
      detail: 'Advance Phenom 21 microcatheter over the microwire across the occlusion zone.',
      completed: false,
      active: false,
    },
    {
      id: 'position_aspiration',
      title: '5. Position 6F Aspiration Catheter',
      detail: 'Advance SOFIA Plus 6F toward the proximal clot face for distal support / ADAPT.',
      completed: false,
      active: false,
    },
    {
      id: 'engage_clot',
      title: '6. Engage Thrombus (Stent / ADAPT)',
      detail: 'Unsheathe Solitaire X (U) for 4s mesh integration, or cork clot face with Vacuum (V).',
      completed: false,
      active: false,
    },
    {
      id: 'extract_clot',
      title: '7. Flow-Arrested Clot Extraction',
      detail: 'Inflate FlowGate2 BGC (B), keep Vacuum ON (V), and retract slowly (<12 mm/s).',
      completed: false,
      active: false,
    },
    {
      id: 'control_dsa',
      title: '8. Control DSA Verification',
      detail: 'Deflate BGC and perform Control DSA (X) to confirm mTICI reperfusion.',
      completed: false,
      active: false,
    },
  ];
}

/**
 * Creates a complete initial `SimulationState` for any built-in or custom imported `ClinicalCase`.
 */
export function createInitialSimulationState(clinicalCase: ClinicalCase): SimulationState {
  const coaxial = createInitialCoaxialState(clinicalCase);
  const thrombus = createInitialThrombusState(clinicalCase);
  const contrast = createInitialContrastState(clinicalCase.graph, thrombus);
  const { deformation, particles, microCfd } = createInitialDeformationAndParticles(
    clinicalCase.graph,
    thrombus.firmness,
    thrombus.lengthMm
  );
  const { reperfusionPercent, mticiGrade } = computeReperfusionAndMTICI(
    clinicalCase.graph,
    thrombus,
    contrast.nodeFlowFactor
  );

  const metrics: ProcedureMetrics = {
    procedureElapsedSec: 0,
    fluoroTimeSec: 0,
    dsaRunsCount: 0,
    dapMgyCm2: 0,
    contrastUsedMl: 0,
    peakForceN: coaxial.hapticForceN,
    wallTraumaEvents: 0,
    passesAttempted: 0,
    reperfusionPercent,
    mticiGrade,
    controlDsaPerformed: false,
    warnings: [],
    proctorSteps: createInitialProctorSteps(),
    overallScore: 0,
  };

  return {
    caseId: clinicalCase.id,
    running: true,
    fluoroPedalDown: false,
    fluoroMode: 'fluoro',
    show3DOverlayOnFluoro: false,
    showVesselLabels: false,
    proctorEnabled: true,
    examMode: false,
    autopilotActive: false,
    autopilotPhase: '',
    planeA: { ...clinicalCase.recommendedPlaneA },
    planeB: { ...clinicalCase.recommendedPlaneB },
    coaxial,
    thrombus,
    contrast,
    metrics,
    deformation,
    particles,
    microCfd,
    vasospasm: createInitialVasospasmState(),
    perforation: createInitialPerforationState(),
    dynaCt: {
      spinMode: 'idle',
      spinProgress: 0,
      completed: false,
    },
  };
}

function scoreMTICI(grade: MTICIGrade): number {
  switch (grade) {
    case '3':
      return 45;
    case '2c':
      return 41;
    case '2b':
      return 35;
    case '2a':
      return 20;
    case '1':
      return 10;
    case '0':
    default:
      return 0;
  }
}

/**
 * Updates procedure timing, collimation-adjusted DAP radiation dose, iodine contrast volume,
 * peak haptic force, deduplicated safety warnings, 8-step proctor checklist, mTICI grade,
 * and weighted 0..100 clinical proficiency score.
 */
export function updateProcedureMetrics(
  state: SimulationState,
  graph: VascularGraph,
  dtSec: number,
  newEvents: PhysicsEvent[]
): ProcedureMetrics {
  const dt = Math.max(0, dtSec);
  const prev = state.metrics;
  const { coaxial, thrombus, contrast, planeA, fluoroMode, fluoroPedalDown } = state;

  // 1. Procedure & Fluoroscopy Time
  const procedureElapsedSec = prev.procedureElapsedSec + (state.running ? dt : 0);
  const fluoroTimeSec = prev.fluoroTimeSec + (fluoroPedalDown ? dt : 0);

  // 2. Collimation & FOV-Adjusted Dose Area Product (mGy·cm²)
  const openCollimArea = clamp(
    (1 - 2 * clamp(planeA.collimationX, 0, 0.44)) * (1 - 2 * clamp(planeA.collimationY, 0, 0.44)),
    0.18,
    1.0
  );
  const fovMagFactor = Math.pow(22 / clamp(planeA.fovCm, 11, 32), 1.35);
  const biplaneFactor = 1.6;

  let dapIncrement = 0;
  if (fluoroMode === 'dsa' && (contrast.dsaActive || fluoroPedalDown)) {
    // High-dose DSA digital cine acquisition (~14 mGy·cm²/s base)
    dapIncrement = 14.0 * openCollimArea * fovMagFactor * biplaneFactor * dt;
  } else if (fluoroPedalDown) {
    // Pulsed 15 fps fluoroscopy (~2.2 mGy·cm²/s base)
    dapIncrement = 2.2 * openCollimArea * fovMagFactor * biplaneFactor * dt;
  }
  const dapMgyCm2 = prev.dapMgyCm2 + dapIncrement;

  // 3. Contrast Volume (mL)
  const contrastUsedMl =
    prev.contrastUsedMl + (contrast.injecting ? contrast.rateMlPerSec * dt : 0);

  // 4. DSA Runs & Control DSA Confirmation
  let dsaRunsCount = prev.dsaRunsCount;
  if (dt > 0 && contrast.dsaActive && contrast.dsaElapsedSec > 0 && contrast.dsaElapsedSec <= dt + 0.002) {
    dsaRunsCount += 1;
  }

  const clotRemoved =
    thrombus.status === 'extracted' ||
    (thrombus.status === 'fragmented' && thrombus.extractionProgress >= 0.98);

  const controlDsaPerformed =
    prev.controlDsaPerformed ||
    (clotRemoved &&
      !coaxial.bgcBalloonInflated &&
      (fluoroMode === 'dsa' || contrast.dsaActive) &&
      (contrast.injecting || contrast.dsaElapsedSec >= 0.35));

  // 5. Peak Force & Deduplicated Safety Warnings
  const peakForceN = Math.max(prev.peakForceN, coaxial.hapticForceN);
  const warnings: SafetyWarning[] = [...prev.warnings];
  let wallTraumaEvents = prev.wallTraumaEvents;

  for (const ev of newEvents) {
    const dedupWindowSec = ev.severity === 'info' ? Infinity : 4.5;
    const isDuplicate = warnings.some(
      (w) =>
        w.code === ev.code &&
        (dedupWindowSec === Infinity || procedureElapsedSec - w.timestampSec < dedupWindowSec)
    );
    if (isDuplicate) continue;

    warnings.push({
      id: `${ev.code}_${Math.round(procedureElapsedSec * 100)}_${warnings.length}`,
      timestampSec: procedureElapsedSec,
      severity: ev.severity,
      code: ev.code,
      message: ev.message,
    });

    if (WALL_TRAUMA_CODES.has(ev.code)) {
      wallTraumaEvents += 1;
    }
  }

  const trimmedWarnings = warnings.length > 30 ? warnings.slice(warnings.length - 30) : warnings;

  // 6. Reperfusion Percentage & Modified TICI Grade
  const { reperfusionPercent, mticiGrade } = computeReperfusionAndMTICI(
    graph,
    thrombus,
    contrast.nodeFlowFactor
  );

  // 7. Proctor 8-Step Checklist Progression (sticky once completed)
  const firstClotNode =
    graph.nodes[thrombus.coveredNodeIds[0]] ?? graph.nodes[thrombus.anchorNodeId];
  const lastClotNode =
    graph.nodes[thrombus.coveredNodeIds[thrombus.coveredNodeIds.length - 1]] ?? firstClotNode;
  const clotProxArc = firstClotNode?.arcLengthFromRoot ?? 0;
  const clotDistArc = lastClotNode?.arcLengthFromRoot ?? clotProxArc + 8;

  const wire = coaxial.devices.microwire;
  const mc = coaxial.devices.microcatheter;
  const asp = coaxial.devices.aspiration;
  const stent = coaxial.devices.stentriever;

  const wireCrossed =
    (wire.inserted &&
      wire.pathNodeIds.includes(thrombus.anchorNodeId) &&
      wire.insertionMm >= clotDistArc - 1) ||
    stent.inserted ||
    clotRemoved;

  const mcCrossed =
    (mc.inserted &&
      mc.pathNodeIds.includes(thrombus.anchorNodeId) &&
      mc.insertionMm >= clotDistArc - 2) ||
    coaxial.stentrieverDeployed > 0.1 ||
    (thrombus.status === 'engaged' && coaxial.aspirationPumpOn) ||
    clotRemoved;

  const aspPositioned =
    (asp.inserted && asp.insertionMm >= Math.max(0, clotProxArc - 35)) ||
    thrombus.status === 'engaged' ||
    thrombus.status === 'retrieving' ||
    clotRemoved;

  const clotEngaged =
    thrombus.engagement >= 0.7 ||
    thrombus.status === 'engaged' ||
    thrombus.status === 'retrieving' ||
    clotRemoved;

  const stepConditions: Record<string, boolean> = {
    baseline_dsa: dsaRunsCount >= 1 || contrastUsedMl >= 4,
    roadmap: contrast.roadmapCaptured,
    cross_wire: wireCrossed,
    cross_micro: mcCrossed,
    position_aspiration: aspPositioned,
    engage_clot: clotEngaged,
    extract_clot: clotRemoved,
    control_dsa: controlDsaPerformed,
  };

  let foundActive = false;
  const proctorSteps: ProctorStep[] = prev.proctorSteps.map((step) => {
    const completed = step.completed || Boolean(stepConditions[step.id]);
    const active = !completed && !foundActive;
    if (active) foundActive = true;
    return {
      ...step,
      completed,
      active,
    };
  });

  // 8. Weighted Overall Proficiency Score (0..100)
  const completedStepsCount = proctorSteps.filter((s) => s.completed).length;

  const mticiPts = scoreMTICI(mticiGrade); // 0..45
  const passPts = clotRemoved
    ? prev.passesAttempted <= 1
      ? 15
      : prev.passesAttempted === 2
        ? 11
        : prev.passesAttempted === 3
          ? 7
          : 3
    : Math.round((completedStepsCount / 8) * 10); // 0..15

  const emboliPenalty = thrombus.distalEmboliNodeIds.length > 0 ? 8 : 0;
  const forcePenalty = peakForceN > 16 ? 4 : peakForceN > 13.5 ? 2 : 0;
  const safetyPts = Math.max(0, 20 - wallTraumaEvents * 3 - forcePenalty - emboliPenalty); // 0..20

  const fluoroPts = fluoroTimeSec < 180 ? 5 : fluoroTimeSec < 360 ? 3 : 1;
  const contrastPts = contrastUsedMl <= 65 ? 5 : contrastUsedMl <= 100 ? 3 : 1;
  const stewardshipPts = fluoroPts + contrastPts; // 2..10

  const protocolPts = Math.round((completedStepsCount / proctorSteps.length) * 10); // 0..10

  const overallScore = clamp(
    Math.round(mticiPts + passPts + safetyPts + stewardshipPts + protocolPts),
    0,
    100
  );

  return {
    procedureElapsedSec,
    fluoroTimeSec,
    dsaRunsCount,
    dapMgyCm2,
    contrastUsedMl,
    peakForceN,
    wallTraumaEvents,
    passesAttempted: prev.passesAttempted,
    reperfusionPercent,
    mticiGrade,
    controlDsaPerformed,
    warnings: trimmedWarnings,
    proctorSteps,
    overallScore,
  };
}

function formatMinSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

/**
 * Generates structured Mentice-style Clinical Proficiency Assessment breakdown for the Debrief Modal.
 */
export function computeProficiencyBreakdown(metrics: ProcedureMetrics): {
  grade: string;
  categories: Array<{ label: string; value: string; benchmark: string; passed: boolean }>;
} {
  const successfulReperfusion =
    metrics.mticiGrade === '2b' || metrics.mticiGrade === '2c' || metrics.mticiGrade === '3';
  const excellentReperfusion = metrics.mticiGrade === '2c' || metrics.mticiGrade === '3';

  let grade: string;
  if (metrics.overallScore >= 90 && excellentReperfusion) {
    grade = 'A+ — Attending Level';
  } else if (metrics.overallScore >= 80 && successfulReperfusion) {
    grade = 'A — Proficient';
  } else if (metrics.overallScore >= 65 && successfulReperfusion) {
    grade = 'B — Competent';
  } else if (metrics.overallScore >= 45) {
    grade = 'C — Developing';
  } else {
    grade = 'D — Needs Practice';
  }

  const categories = [
    {
      label: 'Reperfusion Outcome (mTICI)',
      value: `mTICI ${metrics.mticiGrade} (${Math.round(metrics.reperfusionPercent)}%)`,
      benchmark: '≥ mTICI 2b (≥50%)',
      passed: successfulReperfusion,
    },
    {
      label: 'First-Pass Effect',
      value: `${metrics.passesAttempted} ${metrics.passesAttempted === 1 ? 'pass' : 'passes'}`,
      benchmark: '1 pass recanalization',
      passed: successfulReperfusion && metrics.passesAttempted <= 1,
    },
    {
      label: 'Fluoroscopy Time',
      value: formatMinSec(metrics.fluoroTimeSec),
      benchmark: '< 05:00',
      passed: metrics.fluoroTimeSec < 300,
    },
    {
      label: 'Radiation Dose (DAP)',
      value: `${Math.round(metrics.dapMgyCm2).toLocaleString()} mGy·cm²`,
      benchmark: '< 15,000 mGy·cm²',
      passed: metrics.dapMgyCm2 < 15000,
    },
    {
      label: 'Iodine Contrast Volume',
      value: `${metrics.contrastUsedMl.toFixed(1)} mL`,
      benchmark: '< 80.0 mL',
      passed: metrics.contrastUsedMl < 80,
    },
    {
      label: 'Vessel Wall Safety & Haptics',
      value: `Peak ${metrics.peakForceN.toFixed(1)} N · ${metrics.wallTraumaEvents} alerts`,
      benchmark: '< 14.0 N & 0 trauma',
      passed: metrics.peakForceN < 14.0 && metrics.wallTraumaEvents === 0,
    },
    {
      label: 'Control DSA Confirmation',
      value: metrics.controlDsaPerformed ? 'Completed' : 'Not Performed',
      benchmark: 'Final mTICI angiogram',
      passed: metrics.controlDsaPerformed,
    },
  ];

  return { grade, categories };
}
