import { describe, expect, it } from 'vitest';
import { getBuiltInCaseById } from '../../data/cases';
import { FINE_CONTROL_SCALE, computeCoach, describeNotice, gentleZones, noticeTone } from '../coach';
import {
  deployOrRetractStentriever,
  infuseIntraArterialVerapamil,
  setActiveDevice,
  stepSimulationPhysics,
  toggleAspirationMode,
  toggleAspirationPump,
  toggleBgcBalloon,
  type SimulationInputs,
} from '../catheterPhysics';
import { captureRoadmapMask } from '../hemodynamics';
import { createInitialSimulationState } from '../metricsEngine';
import { computePreOpAnatomySummary } from '../preOpPlanner';
import { stepAutopilotThrombectomy, triggerComplicationDrill } from '../thrombectomyEngine';
import type { CoachActionId, CoachState } from '../../components/procedureTypes';
import type {
  ClinicalCase,
  DeviceId,
  SafetyWarning,
  SimulationState,
} from '../../types/simulation';

const DT = 0.05;
const KEY_SPEED_MM_S = 22; // W / S
const KEY_TORQUE_DEG_S = 150; // A / D
const FINE_SCALE = FINE_CONTROL_SCALE; // Shift

const IDLE: SimulationInputs = {
  advanceSpeedMmPerSec: 0,
  torqueSpeedDegPerSec: 0,
  injectingContrast: false,
  contrastRateMlPerSec: 5,
  fluoroPedalDown: false,
};

function coachFor(clinicalCase: ClinicalCase, simState: SimulationState, extra?: Partial<Parameters<typeof computeCoach>[0]>): CoachState {
  return computeCoach({
    simState,
    clinicalCase,
    recommendedStrategy: computePreOpAnatomySummary(clinicalCase).recommendedStrategy,
    ...extra,
  });
}

function step(state: SimulationState, clinicalCase: ClinicalCase, inputs: Partial<SimulationInputs> = {}, seconds = DT): SimulationState {
  let next = state;
  for (let t = 0; t < seconds - 1e-9; t += DT) {
    next = stepSimulationPhysics(next, clinicalCase.graph, DT, { ...IDLE, ...inputs });
  }
  return next;
}

/** One angiogram run exactly as the app does it: trigger + 2.6 s of contrast. */
function runAngiogram(state: SimulationState, clinicalCase: ClinicalCase): SimulationState {
  let next = stepSimulationPhysics({ ...state, fluoroMode: 'dsa' }, clinicalCase.graph, DT, {
    ...IDLE,
    injectingContrast: true,
    fluoroPedalDown: true,
    dsaTriggered: true,
  });
  next = step(next, clinicalCase, { injectingContrast: true, fluoroPedalDown: true }, 2.6);
  return next;
}

function captureRoadmap(state: SimulationState): SimulationState {
  return { ...state, fluoroMode: 'roadmap', contrast: captureRoadmapMask(state.contrast) };
}

/** What AngioSuite's executor does for each one-click coach action. */
function applyAction(state: SimulationState, clinicalCase: ClinicalCase, id: CoachActionId): SimulationState {
  if (id.startsWith('select:')) return setActiveDevice(state, id.slice(7) as DeviceId);
  switch (id) {
    case 'run_angiogram':
      return runAngiogram(state, clinicalCase);
    case 'capture_roadmap':
      return captureRoadmap(state);
    case 'deploy_stent':
      return deployOrRetractStentriever(
        state,
        clinicalCase.graph,
        state.coaxial.stentrieverDeployed > 0.5 ? 0 : 1
      );
    case 'start_suction':
      return state.coaxial.aspirationPumpOn ? state : toggleAspirationPump(state);
    case 'switch_suction_pulsed':
      return state.coaxial.aspirationMode === 'cyclic' ? state : toggleAspirationMode(state);
    case 'inflate_balloon':
      return state.coaxial.bgcBalloonInflated ? state : toggleBgcBalloon(state);
    case 'deflate_balloon':
      return state.coaxial.bgcBalloonInflated ? toggleBgcBalloon(state) : state;
    case 'give_verapamil':
      return infuseIntraArterialVerapamil(state).state;
    default:
      return state;
  }
}

/**
 * A newcomer who does ONLY what the guidance bar says: clicks its button when there is one,
 * otherwise holds the keys named in the instruction for the highlighted control.
 */
function followTheCoach(clinicalCase: ClinicalCase, maxTicks = 6000) {
  let state = createInitialSimulationState(clinicalCase);
  const titles: string[] = [];
  const actions: string[] = [];
  let finished = false;

  for (let tick = 0; tick < maxTicks; tick++) {
    const coach = coachFor(clinicalCase, state);
    if (titles[titles.length - 1] !== coach.title) titles.push(coach.title);

    if (coach.action?.id === 'open_results') {
      finished = true;
      break;
    }
    if (coach.action) {
      actions.push(coach.action.id);
      state = applyAction(state, clinicalCase, coach.action.id);
      state = step(state, clinicalCase);
      continue;
    }

    const fine = coach.body.includes('[Shift]') ? FINE_SCALE : 1;
    const inputs: Partial<SimulationInputs> = {};
    if (coach.highlight.includes('steer')) {
      inputs.torqueSpeedDegPerSec = coach.body.includes('[A]') ? -KEY_TORQUE_DEG_S : KEY_TORQUE_DEG_S;
    } else if (coach.highlight.includes('advance')) {
      inputs.advanceSpeedMmPerSec = KEY_SPEED_MM_S * fine;
    } else if (coach.highlight.includes('retract')) {
      inputs.advanceSpeedMmPerSec = -KEY_SPEED_MM_S * fine;
    }
    if (inputs.torqueSpeedDegPerSec || inputs.advanceSpeedMmPerSec) inputs.fluoroPedalDown = true;
    state = step(state, clinicalCase, inputs);
  }

  return { state, titles, actions, finished };
}

function warning(code: string, severity: SafetyWarning['severity'] = 'warning'): SafetyWarning {
  return { id: `${code}_1`, timestampSec: 1, severity, code, message: `engine text for ${code}` };
}

describe('coach: the single next step', () => {
  const rm1 = getBuiltInCaseById('rm1');

  it('starts with one button: run the first angiogram', () => {
    const coach = coachFor(rm1, createInitialSimulationState(rm1));
    expect(coach.tone).toBe('guide');
    expect(coach.stepIndex).toBe(0);
    expect(coach.stepCount).toBe(8);
    expect(coach.phaseIndex).toBe(0);
    expect(coach.phaseDone).toEqual([false, false, false, false, false]);
    expect(coach.title).toBe('Take the first angiogram');
    expect(coach.action).toEqual({ id: 'run_angiogram', label: 'Run angiogram', shortcut: 'X' });
    expect(coach.highlight).toEqual(['angiogram']);
  });

  it('says "recording" while the angiogram runs, then offers the roadmap', () => {
    let state = createInitialSimulationState(rm1);
    state = stepSimulationPhysics({ ...state, fluoroMode: 'dsa' }, rm1.graph, DT, {
      ...IDLE,
      injectingContrast: true,
      fluoroPedalDown: true,
      dsaTriggered: true,
    });
    state = step(state, rm1, { injectingContrast: true, fluoroPedalDown: true }, 1.0);

    const recording = coachFor(rm1, state);
    expect(recording.tone).toBe('working');
    expect(recording.title).toBe('Recording the angiogram…');
    expect(recording.action).toBeNull();
    expect(recording.progress).toBeGreaterThan(0.2);
    expect(recording.progress).toBeLessThan(1);

    state = step(state, rm1, { injectingContrast: true, fluoroPedalDown: true }, 1.6);
    state = step(state, rm1, {}, 0.2);
    const roadmap = coachFor(rm1, state);
    expect(roadmap.tone).toBe('guide');
    expect(roadmap.stepIndex).toBe(1);
    expect(roadmap.phaseIndex).toBe(1);
    expect(roadmap.phaseDone[0]).toBe(true);
    expect(roadmap.action).toEqual({ id: 'capture_roadmap', label: 'Capture roadmap', shortcut: 'R' });

    // The click really ends with a captured roadmap.
    state = applyAction(state, rm1, 'capture_roadmap');
    expect(state.contrast.roadmapCaptured).toBe(true);
  });

  it('after the roadmap: asks for the wire if another device is active', () => {
    let state = captureRoadmap(runAngiogram(createInitialSimulationState(rm1), rm1));
    state = step(setActiveDevice(state, 'bgc'), rm1);

    const coach = coachFor(rm1, state);
    expect(coach.stepIndex).toBe(2);
    expect(coach.phaseIndex).toBe(2);
    expect(coach.title).toBe('Cross the clot with the wire');
    expect(coach.action).toEqual({ id: 'select:microwire', label: 'Select the wire', shortcut: '4' });
    expect(coach.highlight).toEqual(['device:microwire']);

    // The click really makes the wire the active device.
    state = applyAction(state, rm1, 'select:microwire');
    expect(state.coaxial.activeDevice).toBe('microwire');
  });

  it('with the wire active: no button, the Advance control is highlighted and the key is named', () => {
    let state = captureRoadmap(runAngiogram(createInitialSimulationState(rm1), rm1));
    state = step(setActiveDevice(state, 'microwire'), rm1);

    const coach = coachFor(rm1, state);
    expect(coach.stepIndex).toBe(2);
    expect(coach.action).toBeNull();
    expect(coach.body).toContain('[W]');
    expect(['advance', 'steer']).toContain(coach.highlight[0]);

    // Far from any fork the instruction is simply "advance".
    if (!state.coaxial.upcomingBifurcation) {
      expect(coach.highlight).toEqual(['advance']);
    }
  });

  it('at a fork it names the branch that leads to the clot and the key that turns toward it', () => {
    let state = captureRoadmap(runAngiogram(createInitialSimulationState(rm1), rm1));
    // The checklist ticks the roadmap off on the next physics step (the wire starts selected).
    state = step(state, rm1);
    let sawSteer = false;
    for (let i = 0; i < 1200; i++) {
      const coach = coachFor(rm1, state);
      if (coach.stepIndex !== 2) break;
      if (coach.highlight.includes('steer')) {
        sawSteer = true;
        expect(coach.body).toMatch(/^Branch ahead\. Tap \[(A|D)\] to aim for .+, then keep advancing\.$/);
        const dir = coach.body.includes('[A]') ? -1 : 1;
        state = step(state, rm1, { torqueSpeedDegPerSec: dir * KEY_TORQUE_DEG_S, fluoroPedalDown: true });
      } else if (coach.highlight.includes('advance')) {
        const fine = coach.body.includes('[Shift]') ? FINE_SCALE : 1;
        state = step(state, rm1, { advanceSpeedMmPerSec: KEY_SPEED_MM_S * fine, fluoroPedalDown: true });
      } else {
        state = step(state, rm1, { advanceSpeedMmPerSec: -KEY_SPEED_MM_S, fluoroPedalDown: true });
      }
    }
    expect(sawSteer).toBe(true);
    // Following the hints got the wire through the clot without a wrong turn.
    expect(state.metrics.proctorSteps[2].completed).toBe(true);
  });

  it('an unsealed perforation outranks everything, with the balloon as the rescue', () => {
    let state = createInitialSimulationState(rm1);
    state = triggerComplicationDrill(state, rm1.graph, 'perforation');
    // Even with a notice on show and a replay open, the alarm wins.
    const coach = coachFor(rm1, state, { notice: warning('FAST_RETRIEVAL'), replayActive: true });
    expect(coach.tone).toBe('alarm');
    expect(coach.stepIndex).toBeNull();
    expect(coach.action).toEqual({ id: 'inflate_balloon', label: 'Inflate balloon', shortcut: 'B' });
    expect(coach.highlight).toEqual(['balloon']);

    // Inflate: the alarm stays, now showing the seal progress, until the bleed stops.
    state = applyAction(state, rm1, 'inflate_balloon');
    state = step(state, rm1, {}, 2);
    const sealing = coachFor(rm1, state);
    expect(sealing.tone).toBe('alarm');
    expect(sealing.action).toBeNull();
    expect(sealing.progress).toBeGreaterThan(0.2);

    state = step(state, rm1, {}, 5);
    expect(state.perforation?.sealed).toBe(true);
    const sealed = coachFor(rm1, state);
    expect(sealed.title).toBe('Bleeding stopped');
    expect(sealed.action?.id).toBe('run_ct_check');

    // Once the CT check is done the normal guidance returns.
    state = { ...state, dynaCt: { spinMode: 'idle', spinProgress: 1, completed: true } };
    const resumed = coachFor(rm1, state);
    expect(resumed.stepIndex).toBe(0);
    // The balloon is still up from the rescue: the angiogram needs the blood flowing again first.
    expect(resumed.action).toEqual({ id: 'deflate_balloon', label: 'Deflate balloon', shortcut: 'B' });
    state = applyAction(state, rm1, 'deflate_balloon');
    expect(coachFor(rm1, state).action?.id).toBe('run_angiogram');
  });

  it('the alarm also wins during the demo and in exam mode (where it carries no button)', () => {
    let state = createInitialSimulationState(rm1);
    state = triggerComplicationDrill(state, rm1.graph, 'perforation');
    expect(coachFor(rm1, { ...state, autopilotActive: true, autopilotPhase: '3/8 x' }).tone).toBe('alarm');
    const exam = coachFor(rm1, { ...state, examMode: true });
    expect(exam.tone).toBe('alarm');
    expect(exam.action).toBeNull();
    expect(exam.highlight).toEqual([]);
  });

  it('vasospasm: verapamil is the one-click rescue, then it waits', () => {
    let state = createInitialSimulationState(rm1);
    state = triggerComplicationDrill(state, rm1.graph, 'vasospasm');
    const coach = coachFor(rm1, state);
    expect(coach.tone).toBe('caution');
    expect(coach.title).toBe('Artery spasm');
    expect(coach.action).toEqual({ id: 'give_verapamil', label: 'Give verapamil' });

    state = applyAction(state, rm1, 'give_verapamil');
    state = step(state, rm1, {}, 1);
    const relaxing = coachFor(rm1, state);
    expect(relaxing.tone).toBe('caution');
    expect(relaxing.action).toBeNull();
    expect(relaxing.progress).toBeGreaterThan(0);

    state = step(state, rm1, {}, 7);
    expect(coachFor(rm1, state).tone).toBe('guide');
  });

  it('demo tone: narrates the phase in plain words and offers "Stop demo"', () => {
    const state: SimulationState = {
      ...createInitialSimulationState(rm1),
      autopilotActive: true,
      autopilotPhase: '3/8 Steering Synchro-2 Microwire Across Thrombus',
    };
    const coach = coachFor(rm1, state);
    expect(coach.tone).toBe('demo');
    expect(coach.title).toBe('Demo: steering the wire through the clot');
    expect(coach.body).toContain('Press any control to take over.');
    expect(coach.stepIndex).toBe(2);
    expect(coach.phaseIndex).toBe(2);
    expect(coach.action).toEqual({ id: 'stop_demo', label: 'Stop demo', shortcut: 'P' });
    expect(coach.highlight).toEqual([]);
    expect(coach.title).not.toMatch(/Synchro|Microwire|Thrombus/);

    const starting = coachFor(rm1, { ...state, autopilotPhase: 'Starting Autonomous Thrombectomy Demo...' });
    expect(starting.title).toBe('Demo: starting the demo');
    expect(starting.stepIndex).toBeNull();
  });

  it('exam tone: guidance is off, no button, no highlight', () => {
    let state: SimulationState = { ...createInitialSimulationState(rm1), examMode: true };
    const coach = coachFor(rm1, state);
    expect(coach.tone).toBe('exam');
    expect(coach.title).toBe('Exam mode');
    expect(coach.body).toBe('Guidance is off. Press Finish when you are done.');
    expect(coach.action).toBeNull();
    expect(coach.highlight).toEqual([]);

    // Still silent later on, even mid-angiogram.
    state = step({ ...state, fluoroMode: 'dsa' }, rm1, { injectingContrast: true, dsaTriggered: true });
    expect(coachFor(rm1, state).tone).toBe('exam');
  });

  it('a replay hands the primary button to the replay bar', () => {
    const coach = coachFor(rm1, createInitialSimulationState(rm1), { replayActive: true });
    expect(coach.title).toBe('Reviewing the angiogram');
    expect(coach.action).toBeNull();
  });

  it('transient notices: plain words, good news keeps the next step button, cautions bring their fix', () => {
    const base = createInitialSimulationState(rm1);

    const good = coachFor(rm1, base, { notice: warning('CLOT_INTEGRATED', 'info') });
    expect(good.tone).toBe('success');
    expect(good.title).toBe('The stent has gripped the clot');
    expect(good.dismissible).toBe(true);
    expect(good.action?.id).toBe('run_angiogram'); // the step underneath stays one click away

    const caution = coachFor(rm1, base, { notice: warning('NO_FLOW_ARREST') });
    expect(caution.tone).toBe('caution');
    expect(caution.action?.id).toBe('inflate_balloon');
    expect(caution.body).not.toMatch(/BGC|FlowGate/);

    const noFix = coachFor(rm1, base, { notice: warning('FAST_RETRIEVAL') });
    expect(noFix.tone).toBe('caution');
    expect(noFix.action).toBeNull();
    expect(noFix.body).toContain('[Shift]');

    // Warnings that a persistent state already shows are never doubled up.
    expect(describeNotice(warning('VASOSPASM'), base)).toBeNull();
    expect(describeNotice(warning('VESSEL_PERFORATION', 'critical'), base)).toBeNull();
    expect(coachFor(rm1, base, { notice: warning('RIM_LOCKED') }).stepIndex).toBe(0);

    // Unknown codes fall back to the engine text with a tone from the severity.
    const unknown = describeNotice(warning('SOMETHING_NEW', 'critical'), base);
    expect(unknown?.tone).toBe('caution');
    expect(unknown?.body).toBe('engine text for SOMETHING_NEW');
    expect(noticeTone({ code: 'CLOT_EXTRACTED', severity: 'info' })).toBe('success');
    expect(noticeTone({ code: 'CLOT_EXTRACTED', severity: 'warning' })).toBe('caution');

    // The demo narrates itself: notices do not interrupt it.
    const demo = coachFor(
      rm1,
      { ...base, autopilotActive: true, autopilotPhase: '1/8 Baseline DSA' },
      { notice: warning('NO_FLOW_ARREST') }
    );
    expect(demo.tone).toBe('demo');
  });

  it('firm clot stuck at the catheter tip: pulsed suction is the rescue', () => {
    const base = createInitialSimulationState(rm1);
    const state: SimulationState = {
      ...base,
      coaxial: { ...base.coaxial, aspirationPumpOn: true, aspirationRimLocked: true, aspirationMode: 'static' },
    };
    const coach = coachFor(rm1, state);
    expect(coach.tone).toBe('caution');
    expect(coach.title).toBe('Clot stuck at the tip');
    expect(coach.action).toEqual({
      id: 'switch_suction_pulsed',
      label: 'Switch to pulsed suction',
      shortcut: 'Shift+V',
    });
    const pulsed = applyAction(state, rm1, 'switch_suction_pulsed');
    expect(coachFor(rm1, pulsed).title).not.toBe('Clot stuck at the tip');
  });
});

describe('coach: agrees with the demo', () => {
  it('narrates every phase of the demo in order and ends on "Procedure complete"', () => {
    const rm1 = getBuiltInCaseById('rm1');
    let state: SimulationState = { ...createInitialSimulationState(rm1), autopilotActive: true };
    const seenSteps: number[] = [];
    let done = false;

    for (let i = 0; i < 2400 && !done; i++) {
      const auto = stepAutopilotThrombectomy(state, rm1.graph, DT);
      if (auto.statePatch) state = { ...state, ...auto.statePatch };
      state = stepSimulationPhysics(state, rm1.graph, DT, auto.inputs);
      state = { ...state, autopilotPhase: auto.phaseLabel, autopilotActive: !auto.done };
      done = auto.done;
      if (!done) {
        const coach = coachFor(rm1, state);
        expect(coach.tone).toBe('demo');
        expect(coach.action?.id).toBe('stop_demo');
        if (coach.stepIndex !== null && seenSteps[seenSteps.length - 1] !== coach.stepIndex) {
          seenSteps.push(coach.stepIndex);
        }
      }
    }

    expect(done).toBe(true);
    expect(seenSteps).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    // The demo stops injecting 2 s into its final angiogram: the coach must not keep "recording".
    expect(state.contrast.dsaElapsedSec).toBeLessThan(2.6);

    const end = coachFor(rm1, state);
    expect(end.tone).toBe('success');
    expect(end.title).toBe('Procedure complete');
    expect(end.body).toBe('Artery fully reopened (mTICI 3).');
    expect(end.action).toEqual({ id: 'open_results', label: 'See results' });
    expect(end.phaseDone).toEqual([true, true, true, true, true]);
  });

  it('taking over mid-demo, the coach asks for exactly what the simulator still needs', () => {
    const rm1 = getBuiltInCaseById('rm1');
    let state: SimulationState = { ...createInitialSimulationState(rm1), autopilotActive: true };
    // Let the demo run until the stent has gripped the clot, then take over.
    for (let i = 0; i < 2400; i++) {
      const auto = stepAutopilotThrombectomy(state, rm1.graph, DT);
      if (auto.statePatch) state = { ...state, ...auto.statePatch };
      state = stepSimulationPhysics(state, rm1.graph, DT, auto.inputs);
      if (state.thrombus.status === 'engaged' && state.coaxial.stentIntegration > 0.9) break;
    }
    state = { ...state, autopilotActive: false, autopilotPhase: 'Manual Takeover' };
    expect(state.thrombus.status).toBe('engaged');

    // Balloon → suction → (stent retriever already active) → slow pull.
    let coach = coachFor(rm1, state);
    expect(coach.stepIndex).toBe(6);
    expect(coach.action?.id).toBe('inflate_balloon');
    state = applyAction(state, rm1, 'inflate_balloon');

    coach = coachFor(rm1, state);
    expect(coach.action?.id).toBe('start_suction');
    state = applyAction(state, rm1, 'start_suction');

    // If another device is active, the pull would do nothing: the coach asks for the stent retriever.
    const wrongDevice = setActiveDevice(state, 'aspiration');
    expect(coachFor(rm1, wrongDevice).action).toEqual({
      id: 'select:stentriever',
      label: 'Select the stent retriever',
      shortcut: '5',
    });

    coach = coachFor(rm1, state);
    expect(coach.action).toBeNull();
    expect(coach.highlight).toEqual(['retract']);
    expect(coach.body).toContain('[Shift] + [S]');

    // Pull at the taught speed until the clot is out; the balloon deflates by itself.
    for (let i = 0; i < 600 && state.thrombus.status !== 'extracted'; i++) {
      state = step(state, rm1, { advanceSpeedMmPerSec: -KEY_SPEED_MM_S * FINE_SCALE, fluoroPedalDown: true });
    }
    expect(state.thrombus.status).toBe('extracted');
    expect(state.thrombus.distalEmboliNodeIds).toEqual([]);

    coach = coachFor(rm1, state);
    expect(coach.stepIndex).toBe(7);
    expect(coach.action).toEqual({ id: 'run_angiogram', label: 'Run final angiogram', shortcut: 'X' });

    // Re-inflating the balloon blocks the final angiogram from counting: deflate comes first.
    const reinflated = toggleBgcBalloon(state);
    expect(coachFor(rm1, reinflated).action).toEqual({ id: 'deflate_balloon', label: 'Deflate balloon', shortcut: 'B' });

    state = applyAction(state, rm1, 'run_angiogram');
    expect(state.metrics.controlDsaPerformed).toBe(true);
    state = step(state, rm1, {}, 0.5);
    expect(coachFor(rm1, state).title).toBe('Procedure complete');
  });
});

describe('coach: the on-screen hold buttons (no Shift key) are slowed exactly where the coach says "gently"', () => {
  const BUTTON_SPEED_MM_S = 20; // the dock's Advance / Retract buttons

  it('no gentle zone at the start of a case', () => {
    const rm1 = getBuiltInCaseById('rm1');
    expect(gentleZones(createInitialSimulationState(rm1), rm1)).toEqual({ advance: false, retract: false });
  });

  it('a gripped clot: Retract is gentle, and the slowed button brings the clot out whole', () => {
    const rm1 = getBuiltInCaseById('rm1');
    let state: SimulationState = { ...createInitialSimulationState(rm1), autopilotActive: true };
    for (let i = 0; i < 2400; i++) {
      const auto = stepAutopilotThrombectomy(state, rm1.graph, DT);
      if (auto.statePatch) state = { ...state, ...auto.statePatch };
      state = stepSimulationPhysics(state, rm1.graph, DT, auto.inputs);
      if (state.thrombus.status === 'engaged' && state.coaxial.stentIntegration > 0.9) break;
    }
    state = { ...state, autopilotActive: false, autopilotPhase: 'Manual Takeover' };
    state = applyAction(state, rm1, 'inflate_balloon');
    state = applyAction(state, rm1, 'start_suction');

    const zones = gentleZones(state, rm1);
    expect(zones.retract).toBe(true);
    // The coach asks for the slow pull in the same state.
    expect(coachFor(rm1, state).body).toContain('[Shift] + [S]');

    for (let i = 0; i < 600 && state.thrombus.status !== 'extracted'; i++) {
      const speed = gentleZones(state, rm1).retract ? BUTTON_SPEED_MM_S * FINE_CONTROL_SCALE : BUTTON_SPEED_MM_S;
      state = step(state, rm1, { advanceSpeedMmPerSec: -speed, fluoroPedalDown: true });
    }
    expect(state.thrombus.status).toBe('extracted');
    expect(state.thrombus.distalEmboliNodeIds).toEqual([]);
    expect(state.metrics.warnings.some((w) => w.code === 'FAST_RETRIEVAL')).toBe(false);
    expect(gentleZones(state, rm1).retract).toBe(false);
  });

  it('a firm clot: Advance is gentle while the wire tip is in it, and matches the coach wording', () => {
    const carotid = getBuiltInCaseById('carotid_t');
    expect(createInitialSimulationState(carotid).thrombus.firmness).toBe('firm_calcified');
    let state = captureRoadmap(runAngiogram(createInitialSimulationState(carotid), carotid));
    state = step(state, carotid);
    let sawGentle = false;
    for (let i = 0; i < 2500; i++) {
      const coach = coachFor(carotid, state);
      if (coach.stepIndex !== 2) break;
      const zones = gentleZones(state, carotid);
      const coachSaysGently = coach.highlight.includes('advance') && coach.body.includes('[Shift]');
      if (zones.advance) sawGentle = true;
      // Wherever the zone is on and the coach asks to advance, the coach asks for Shift too.
      if (zones.advance && coach.highlight.includes('advance')) expect(coachSaysGently).toBe(true);
      const inputs: Partial<SimulationInputs> = { fluoroPedalDown: true };
      if (coach.highlight.includes('steer')) {
        inputs.torqueSpeedDegPerSec = coach.body.includes('[A]') ? -KEY_TORQUE_DEG_S : KEY_TORQUE_DEG_S;
      } else if (coach.highlight.includes('advance')) {
        // A mouse-only user: the on-screen button, slowed only by the gentle zone.
        inputs.advanceSpeedMmPerSec = zones.advance ? BUTTON_SPEED_MM_S * FINE_CONTROL_SCALE : BUTTON_SPEED_MM_S;
      } else if (coach.highlight.includes('retract')) {
        inputs.advanceSpeedMmPerSec = -BUTTON_SPEED_MM_S;
      }
      state = step(state, carotid, inputs);
    }
    expect(sawGentle).toBe(true);
    expect(state.perforation?.active ?? false).toBe(false);
    expect(state.metrics.proctorSteps[2].completed).toBe(true);
  });
});

describe('coach: following only the guidance bar finishes the case', () => {
  for (const caseId of ['rm1', 'lm2_tortuous', 'basilar_top', 'carotid_t']) {
    it(`${caseId}: every instruction moves the procedure forward to a reopened artery`, () => {
      const clinicalCase = getBuiltInCaseById(caseId);
      const run = followTheCoach(clinicalCase);
      const trail = `${run.titles.join(' → ')} | ${run.actions.join(', ')}`;

      expect(run.finished, trail).toBe(true);
      // Forks that follow each other closely are announced in time: no wrong turn on the way.
      expect(run.titles, trail).not.toContain('Wrong branch');
      expect(run.state.thrombus.status, trail).toBe('extracted');
      expect(run.state.metrics.controlDsaPerformed).toBe(true);
      expect(run.state.metrics.passesAttempted).toBe(1);
      expect(run.state.thrombus.distalEmboliNodeIds).toEqual([]);
      expect(['2b', '2c', '3']).toContain(run.state.metrics.mticiGrade);
      expect(run.state.perforation?.active ?? false).toBe(false);

      // The pictures come first, and every case ends with the final angiogram.
      expect(run.actions[0]).toBe('run_angiogram');
      expect(run.actions[1]).toBe('capture_roadmap');
      expect(run.actions[run.actions.length - 1]).toBe('run_angiogram');
    });
  }
});
