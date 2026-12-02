/**
 * The coach: one pure function that turns the live simulation state into the single
 * "what do I do now" message shown in the guidance bar under the X-ray.
 *
 * It mirrors the checks the simulator itself makes (see `stepThrombectomyInteraction`,
 * `stepAutopilotThrombectomy` and the proctor conditions in `metricsEngine`), so every
 * instruction is something that really moves the procedure forward:
 *
 *  - the stent only grips if it opens ACROSS the clot, so "Deploy stent" is offered only when
 *    the delivery tip is in the right place;
 *  - only the active device pulls the clot (the stent retriever, or the aspiration catheter
 *    for suction-only), so the coach asks for that device before the pull;
 *  - a pull faster than 12 mm/s shears the clot, and a plain key press moves at 22 mm/s, so
 *    the pull is always taught as Shift + S;
 *  - the final angiogram only counts with the balloon deflated.
 *
 * No React in here. Unit tests: src/engine/__tests__/coach.test.ts
 */
import type {
  ClinicalCase,
  DeviceId,
  DeviceState,
  SafetyWarning,
  SimulationState,
  ThrombusState,
  VascularGraph,
  VesselNode,
} from '../types/simulation';
import type {
  CoachAction,
  CoachState,
  CoachTarget,
  CoachTone,
} from '../components/procedureTypes';
import {
  DEVICE_META,
  MTICI_META,
  PROCEDURE_PHASES,
  STEP_TITLES,
  STEP_WHY,
} from '../data/glossary';
import {
  computeOptimalTorqueForBranch,
  getPathFromRoot,
  selectBifurcationChild,
  shortestAngleDeltaDeg,
} from './hemodynamics';

export interface CoachInput {
  simState: SimulationState;
  clinicalCase: ClinicalCase;
  /** `computePreOpAnatomySummary(case).recommendedStrategy` (memoised by the caller). */
  recommendedStrategy: string;
  /** True while a recorded angiogram is being replayed. */
  replayActive?: boolean;
  /** The transient notice currently on show (the newest engine warning), if any. */
  notice?: SafetyWarning | null;
}

/* -------------------------------------------------------------------------- */
/* Constants shared with the engine                                            */
/* -------------------------------------------------------------------------- */

const STEP_IDS = [
  'baseline_dsa',
  'roadmap',
  'cross_wire',
  'cross_micro',
  'position_aspiration',
  'engage_clot',
  'extract_clot',
  'control_dsa',
] as const;
type StepId = (typeof STEP_IDS)[number];

/** Working length of the stent retriever (thrombectomyEngine / catheterPhysics). */
const STENT_LENGTH_MM = 20;
/** Seconds of contrast injected by one angiogram run (AngioSuite's auto-contrast burst). */
export const ANGIOGRAM_INJECT_SEC = 2.6;
/** From this force the dock turns amber-to-red and the engine starts provoking spasm. */
const HIGH_FORCE_N = 9;

const SELECT_LABEL: Record<DeviceId, string> = {
  bgc: 'Select the balloon guide',
  aspiration: 'Select the aspiration catheter',
  microcatheter: 'Select the microcatheter',
  microwire: 'Select the wire',
  stentriever: 'Select the stent retriever',
};

function selectAction(id: DeviceId, label: string = SELECT_LABEL[id]): CoachAction {
  return { id: `select:${id}`, label, shortcut: DEVICE_META[id].key };
}

const ACT = {
  angiogram: { id: 'run_angiogram', label: 'Run angiogram', shortcut: 'X' },
  finalAngiogram: { id: 'run_angiogram', label: 'Run final angiogram', shortcut: 'X' },
  roadmap: { id: 'capture_roadmap', label: 'Capture roadmap', shortcut: 'R' },
  deployStent: { id: 'deploy_stent', label: 'Deploy stent', shortcut: 'U' },
  /** Same control as "Deploy stent": the U key toggles between deployed and resheathed. */
  resheathStent: { id: 'deploy_stent', label: 'Resheath stent', shortcut: 'U' },
  useStent: { id: 'deploy_stent', label: 'Use the stent instead', shortcut: 'U' },
  startSuction: { id: 'start_suction', label: 'Start suction', shortcut: 'V' },
  suctionOnly: { id: 'start_suction', label: 'Use suction only', shortcut: 'V' },
  pulsed: { id: 'switch_suction_pulsed', label: 'Switch to pulsed suction', shortcut: 'Shift+V' },
  inflate: { id: 'inflate_balloon', label: 'Inflate balloon', shortcut: 'B' },
  deflate: { id: 'deflate_balloon', label: 'Deflate balloon', shortcut: 'B' },
  verapamil: { id: 'give_verapamil', label: 'Give verapamil' },
  ctCheck: { id: 'run_ct_check', label: 'Run CT check' },
  results: { id: 'open_results', label: 'See results' },
  stopDemo: { id: 'stop_demo', label: 'Stop demo', shortcut: 'P' },
} as const satisfies Record<string, CoachAction>;

/* -------------------------------------------------------------------------- */
/* Clot geometry (cached per graph + clot position)                            */
/* -------------------------------------------------------------------------- */

interface ClotGeometry {
  /** Arc length from the root to the near and far ends of the clot. */
  proxArc: number;
  distArc: number;
  /** Root → clot → far end of the clot. A device on this path is in the right artery. */
  targetPath: string[];
  targetSet: Set<string>;
  /** How far the aspiration catheter should be brought (the demo's own target), or -Infinity. */
  aspTargetArc: number;
  /** False when the artery is too narrow for the aspiration catheter to touch the clot. */
  aspCanReachClot: boolean;
}

const geometryCache = new WeakMap<VascularGraph, { key: string; geometry: ClotGeometry }>();

function clotGeometry(
  graph: VascularGraph,
  thrombus: ThrombusState,
  aspirationOdMm: number
): ClotGeometry {
  const covered = thrombus.coveredNodeIds;
  const key = `${thrombus.anchorNodeId}|${covered.length}|${covered[0] ?? ''}|${
    covered[covered.length - 1] ?? ''
  }|${aspirationOdMm}`;
  const cached = geometryCache.get(graph);
  if (cached && cached.key === key) return cached.geometry;

  const firstNode = graph.nodes[covered[0]] ?? graph.nodes[thrombus.anchorNodeId];
  const lastNode = graph.nodes[covered[covered.length - 1]] ?? firstNode;
  const proxArc = firstNode?.arcLengthFromRoot ?? 0;
  const distArc = lastNode?.arcLengthFromRoot ?? proxArc + 8;

  const targetPath = getPathFromRoot(graph, thrombus.anchorNodeId);
  const targetSet = new Set(targetPath);
  for (const id of covered) {
    if (graph.nodes[id] && !targetSet.has(id)) {
      targetPath.push(id);
      targetSet.add(id);
    }
  }

  // Same walk as the demo (phase 5): as close as 4.5 mm to the clot, while the artery is wide enough.
  let aspTargetArc = -Infinity;
  for (const id of targetPath) {
    const node = graph.nodes[id];
    if (!node) continue;
    if (node.arcLengthFromRoot > proxArc - 4.5) break;
    if (node.radius * 2 < aspirationOdMm * 0.78) break;
    aspTargetArc = node.arcLengthFromRoot;
  }

  // The engine refuses to let the aspiration catheter into a lumen under 72% of its diameter.
  let reachArc = -Infinity;
  let blocked = false;
  for (const id of targetPath) {
    const node = graph.nodes[id];
    if (!node) continue;
    if (node.arcLengthFromRoot > proxArc) break;
    if (node.radius * 2 < aspirationOdMm * 0.72) {
      blocked = true;
      break;
    }
    reachArc = node.arcLengthFromRoot;
  }
  const aspCanReachClot = !blocked || proxArc - reachArc <= 6.5;

  const geometry: ClotGeometry = {
    proxArc,
    distArc,
    targetPath,
    targetSet,
    aspTargetArc,
    aspCanReachClot,
  };
  geometryCache.set(graph, { key, geometry });
  return geometry;
}

/** True when the device has turned into an artery that does not lead to the clot. */
function hasLeftTargetPath(device: DeviceState, geometry: ClotGeometry): boolean {
  const n = Math.min(device.pathNodeIds.length, geometry.targetPath.length);
  for (let i = 0; i < n; i++) {
    if (device.pathNodeIds[i] !== geometry.targetPath[i]) return true;
  }
  return false;
}

function isOnClotBranch(device: DeviceState, thrombus: ThrombusState): boolean {
  return (
    device.pathNodeIds.includes(thrombus.anchorNodeId) ||
    device.pathNodeIds.some((id) => thrombus.coveredNodeIds.includes(id))
  );
}

interface ForkAhead {
  /** The branch that leads to the clot. */
  desired: VesselNode;
  /** True when the wire tip already points into it. */
  aligned: boolean;
  /** Which key turns the tip toward it by the shorter way. */
  key: 'A' | 'D';
  /**
   * True when a second fork follows within a few millimetres and the tip, as it points now,
   * would take the wrong branch there. At full speed that fork arrives in about a third of a
   * second, too soon to re-aim, so the first fork has to be passed slowly.
   */
  secondForkNeedsReaim: boolean;
}

/** How soon after one fork a second one counts as "straight after" (mm along the artery). */
const CLOSE_FORK_MM = 10;

/** Walks on from `from` along the path to the clot: does a fork that needs a new aim follow closely? */
function closeForkNeedsReaim(
  graph: VascularGraph,
  from: VesselNode,
  torqueDeg: number,
  geometry: ClotGeometry
): boolean {
  let curr: VesselNode | undefined = from;
  let travelledMm = 0;
  let steps = 0;
  while (curr && travelledMm <= CLOSE_FORK_MM && steps < 12) {
    const onPath: VesselNode | undefined = curr.childrenIds
      .map((id) => graph.nodes[id])
      .find((child): child is VesselNode => Boolean(child) && geometry.targetSet.has(child.id));
    if (!onPath) return false;
    if (curr.childrenIds.length >= 2) {
      const selection = selectBifurcationChild(graph, curr, torqueDeg);
      return selection ? selection.selectedChild.id !== onPath.id : false;
    }
    const dx = onPath.position.x - curr.position.x;
    const dy = onPath.position.y - curr.position.y;
    const dz = onPath.position.z - curr.position.z;
    travelledMm += Math.max(0.5, Math.sqrt(dx * dx + dy * dy + dz * dz));
    curr = onPath;
    steps++;
  }
  return false;
}

/** The name of the wrong artery a device has turned into, when it has a name of its own. */
function wrongBranchName(
  graph: VascularGraph,
  device: DeviceState,
  geometry: ClotGeometry
): string | null {
  const n = Math.min(device.pathNodeIds.length, geometry.targetPath.length);
  for (let i = 0; i < n; i++) {
    if (device.pathNodeIds[i] !== geometry.targetPath[i]) {
      const off = graph.nodes[device.pathNodeIds[i]]?.segmentName;
      const on = graph.nodes[geometry.targetPath[i]]?.segmentName;
      return off && off !== on ? off : null;
    }
  }
  return null;
}

const optimalTorqueCache = new WeakMap<VascularGraph, Map<string, number>>();

/**
 * The next fork within ~18 mm of the wire tip, if it matters for reaching the clot.
 * Same look-ahead as `computeUpcomingBifurcation`, plus which branch is the right one.
 */
function forkAhead(graph: VascularGraph, wire: DeviceState, geometry: ClotGeometry): ForkAhead | null {
  if (!wire.inserted || wire.pathNodeIds.length === 0) return null;
  let curr: VesselNode | undefined = graph.nodes[wire.pathNodeIds[wire.pathNodeIds.length - 1]];
  if (!curr) return null;
  let lookAheadMm = Math.max(0, curr.arcLengthFromRoot - wire.insertionMm);
  let steps = 0;

  while (curr && lookAheadMm <= 18.5 && steps < 12) {
    if (curr.childrenIds.length >= 2) {
      const selection = selectBifurcationChild(graph, curr, wire.torqueDeg);
      if (!selection) return null;
      const desired = curr.childrenIds
        .map((id) => graph.nodes[id])
        .find((child): child is VesselNode => Boolean(child) && geometry.targetSet.has(child.id));
      // A fork beyond the clot: either branch will do.
      if (!desired) return null;

      let perGraph = optimalTorqueCache.get(graph);
      if (!perGraph) {
        perGraph = new Map();
        optimalTorqueCache.set(graph, perGraph);
      }
      const cacheKey = `${curr.id}>${desired.id}`;
      let optimalDeg = perGraph.get(cacheKey);
      if (optimalDeg === undefined) {
        optimalDeg = computeOptimalTorqueForBranch(graph, curr, desired.id);
        perGraph.set(cacheKey, optimalDeg);
      }
      const errorDeg = shortestAngleDeltaDeg(wire.torqueDeg, optimalDeg);
      return {
        desired,
        aligned: selection.selectedChild.id === desired.id,
        key: errorDeg >= 0 ? 'D' : 'A',
        secondForkNeedsReaim: closeForkNeedsReaim(graph, desired, wire.torqueDeg, geometry),
      };
    }
    if (curr.childrenIds.length !== 1) break;
    const next: VesselNode | undefined = graph.nodes[curr.childrenIds[0]];
    if (!next) break;
    const dx = next.position.x - curr.position.x;
    const dy = next.position.y - curr.position.y;
    const dz = next.position.z - curr.position.z;
    lookAheadMm += Math.max(0.5, Math.sqrt(dx * dx + dy * dy + dz * dz));
    curr = next;
    steps++;
  }
  return null;
}

/* -------------------------------------------------------------------------- */
/* Gentle zones (for the on-screen hold buttons, which have no Shift key)      */
/* -------------------------------------------------------------------------- */

/** The fine-control factor the Shift key applies to W / S. */
export const FINE_CONTROL_SCALE = 0.36;

/** From this alignment score the tip is firmly aimed at a branch. */
export const BRANCH_ALIGNED_SCORE = 0.45;

/** Names of the artery segments on the way from the access point to the clot. */
export function routeToClotNames(graph: VascularGraph, clotNodeId: string): Set<string> {
  const names = new Set<string>();
  let node: VesselNode | undefined = graph.nodes[clotNodeId];
  let guard = 0;
  while (node && guard++ < 8192) {
    names.add(node.segmentName);
    node = node.parentId ? graph.nodes[node.parentId] : undefined;
  }
  return names;
}

export interface BranchHint {
  /** 'aim': `branch` leads to the clot. 'pointing': off the route, `branch` is just where the tip points. */
  kind: 'aim' | 'pointing';
  branch: string;
  /** Firmly aimed at `branch` (null when there is no right answer). */
  aligned: boolean | null;
}

/**
 * The on-screen branch hint (dock hint line and the pill on the X-ray), so both name the same
 * branch. `upcomingBifurcation.selectedBranchName` is where the tip points NOW, which is not
 * necessarily where the clot is: this works out the branch that actually leads to the clot.
 */
export function branchHintFor(
  routeToClot: ReadonlySet<string>,
  bif: SimulationState['coaxial']['upcomingBifurcation']
): BranchHint | null {
  if (!bif) return null;
  const pointing = bif.selectedBranchName;
  if (routeToClot.has(pointing)) {
    // Heading the right way. Only worth a hint when it is a real turn off the parent vessel.
    if (bif.parentName === pointing) return null;
    return { kind: 'aim', branch: pointing, aligned: bif.alignmentScore > BRANCH_ALIGNED_SCORE };
  }
  if (routeToClot.has(bif.alternativeBranchName)) {
    return { kind: 'aim', branch: bif.alternativeBranchName, aligned: false };
  }
  // Beyond the clot or off the route: just say where the tip is pointing.
  if (bif.parentName !== pointing) return { kind: 'pointing', branch: pointing, aligned: null };
  return null;
}

function clotStillInPlace(thrombus: ThrombusState): boolean {
  return thrombus.status === 'occluding' || thrombus.status === 'engaged';
}

/** True while the device tip is inside (or about to enter) a firm clot, where a fast push buckles. */
function tipInFirmClot(
  device: DeviceState,
  thrombus: ThrombusState,
  proxArc: number,
  distArc: number
): boolean {
  return (
    thrombus.firmness === 'firm_calcified' &&
    clotStillInPlace(thrombus) &&
    device.inserted &&
    device.insertionMm >= proxArc - 4 &&
    device.insertionMm <= distArc + 2
  );
}

/**
 * Where only a slow move is safe, i.e. exactly where the coach says "hold [Shift]":
 *  - pulling while the clot is gripped (faster than 12 mm/s shears it apart);
 *  - pushing the wire or microcatheter through a firm clot (a fast push buckles and can puncture);
 *  - passing a fork with the wire when a second fork that needs a new aim follows straight after.
 * AngioSuite uses this to slow the on-screen Advance / Retract buttons, which cannot be
 * combined with Shift, so that pressing the highlighted control always does the right thing.
 */
export function gentleZones(
  simState: SimulationState,
  clinicalCase: ClinicalCase
): { advance: boolean; retract: boolean } {
  const { coaxial, thrombus } = simState;
  const activeId = coaxial.activeDevice;
  // Only the stent retriever or the aspiration catheter can be carrying the clot.
  const retract =
    (thrombus.status === 'engaged' || thrombus.status === 'retrieving') &&
    (activeId === 'stentriever' || activeId === 'aspiration');
  let advance = false;
  if (activeId === 'microwire' || activeId === 'microcatheter') {
    const geometry = clotGeometry(
      clinicalCase.graph,
      thrombus,
      coaxial.devices.aspiration.outerDiameterMm
    );
    advance = tipInFirmClot(coaxial.devices[activeId], thrombus, geometry.proxArc, geometry.distArc);
    if (!advance && activeId === 'microwire' && thrombus.status === 'occluding') {
      const wire = coaxial.devices.microwire;
      if (!hasLeftTargetPath(wire, geometry)) {
        const fork = forkAhead(clinicalCase.graph, wire, geometry);
        advance = Boolean(fork && fork.aligned && fork.secondForkNeedsReaim);
      }
    }
  }
  return { advance, retract };
}

/* -------------------------------------------------------------------------- */
/* Transient notices (engine warnings in plain words)                          */
/* -------------------------------------------------------------------------- */

export interface NoticeCopy {
  tone: Extract<CoachTone, 'caution' | 'success'>;
  title: string;
  body: string;
  /** A one-click fix, when there is an obvious one. */
  action?: CoachAction | null;
  highlight?: CoachTarget[];
}

/** Engine warnings that a persistent coach state already covers (so they are never shown twice). */
const NOTICE_COVERED_BY_STATE = new Set([
  'VASOSPASM',
  'VESSEL_PERFORATION',
  'OPHTHALMIC_LEDGE',
  'RIM_LOCKED',
]);

const SUCCESS_NOTICE_CODES = new Set([
  'CLOT_INTEGRATED',
  'CLOT_EXTRACTED',
  'ADAPT_CORKED',
  'PUSH_AND_FLUFF',
  'CYCLIC_ASPIRATION',
  'VERAPAMIL_INFUSED',
  'VASOSPASM_RESOLVED',
  'PERFORATION_SEALED',
  'THREE_DRA_COMPLETE',
]);

/** Whether a warning reads as good news (short, green) or as a caution (longer, amber). */
export function noticeTone(warning: Pick<SafetyWarning, 'code' | 'severity'>): 'caution' | 'success' {
  if (warning.severity !== 'info') return 'caution';
  return SUCCESS_NOTICE_CODES.has(warning.code) ? 'success' : 'caution';
}

/** Plain-language version of an engine warning. Returns null when it should not be shown at all. */
export function describeNotice(warning: SafetyWarning, simState: SimulationState): NoticeCopy | null {
  const { coaxial, thrombus } = simState;
  if (NOTICE_COVERED_BY_STATE.has(warning.code)) return null;

  switch (warning.code) {
    case 'CLOT_INTEGRATED':
      return {
        tone: 'success',
        title: 'The stent has gripped the clot',
        body: 'Next: pause blood flow, turn on suction, then pull back slowly.',
      };
    case 'ADAPT_CORKED':
      return {
        tone: 'success',
        title: 'Clot captured',
        body: 'The clot is held at the catheter tip. Keep suction on while you pull back.',
      };
    case 'CLOT_EXTRACTED':
      return thrombus.distalEmboliNodeIds.length > 0
        ? {
            tone: 'caution',
            title: 'The main clot is out, but a piece escaped',
            body: 'A fragment has blocked a smaller branch downstream. Take the final angiogram to see the result.',
          }
        : {
            tone: 'success',
            title: 'The clot is out',
            body: 'Take a final angiogram to confirm that blood is flowing again.',
          };
    case 'CYCLIC_ASPIRATION':
      return {
        tone: 'success',
        title: 'Pulsed suction is on',
        body: 'The pulsing works a firm clot loose from the catheter tip.',
      };
    case 'PUSH_AND_FLUFF':
      return {
        tone: 'success',
        title: 'Firm grip is on',
        body: 'The stent is pressing harder into the clot, so it holds better around bends.',
      };
    case 'VERAPAMIL_INFUSED':
      return {
        tone: 'success',
        title: 'Verapamil given',
        body: 'The artery is relaxing. Wait a few seconds before you move on.',
      };
    case 'VASOSPASM_RESOLVED':
      return {
        tone: 'success',
        title: 'The spasm has settled',
        body: 'Blood is flowing normally again. Carry on gently.',
      };
    case 'PERFORATION_SEALED':
      // While the CT check is still due, the "Bleeding stopped" state shows instead.
      return simState.dynaCt?.completed
        ? { tone: 'success', title: 'Bleeding stopped', body: 'The puncture has sealed.' }
        : null;
    case 'THREE_DRA_COMPLETE':
      return {
        tone: 'success',
        title: '3D spin complete',
        body: 'The frontal X-ray has moved to the best angle for this clot.',
      };
    case 'VACUUM_LOST':
      return {
        tone: 'caution',
        title: 'Suction stopped and the clot came loose',
        body: 'Turn suction back on and let it grip the clot again before you pull.',
        action: coaxial.aspirationPumpOn ? null : ACT.startSuction,
        highlight: ['suction'],
      };
    case 'BEND_SHEAR_OFF':
      return {
        tone: 'caution',
        title: 'The clot slipped off at a bend',
        body: 'Grip it again. This time bring the aspiration catheter closer, or press [Shift+U] for a firm grip.',
      };
    case 'FAST_RETRIEVAL':
      return {
        tone: 'caution',
        title: 'Pulling too fast',
        body: 'Hold [Shift] while you pull with [S], so the clot stays in one piece.',
        highlight: ['retract'],
      };
    case 'NO_FLOW_ARREST':
      return {
        tone: 'caution',
        title: 'Blood flow is not paused',
        body: 'Inflate the balloon so that fragments cannot be carried downstream.',
        action: coaxial.bgcBalloonInflated ? null : ACT.inflate,
        highlight: ['balloon'],
      };
    case 'NO_ASPIRATION':
      return {
        tone: 'caution',
        title: 'Suction is off',
        body: 'Turn on suction to catch the clot as it comes back.',
        action: coaxial.aspirationPumpOn ? null : ACT.startSuction,
        highlight: ['suction'],
      };
    case 'DISTAL_EMBOLIZATION':
      return {
        tone: 'caution',
        title: 'A piece of the clot broke off',
        body: 'It has blocked a smaller branch downstream. Keep going, and pull more slowly.',
      };
    case 'BGC_MOVED_INFLATED':
      return {
        tone: 'caution',
        title: 'Deflate the balloon before moving the guide',
        body: 'Moving the balloon guide while it is inflated can tear the artery.',
        action: coaxial.bgcBalloonInflated ? ACT.deflate : null,
        highlight: ['balloon'],
      };
    case 'STENT_PUSHED_DEPLOYED':
      return {
        tone: 'caution',
        title: 'An open stent cannot be pushed forward',
        body: 'Pull back with [S] to bring the clot out, or press [U] to resheath the stent.',
      };
    case 'UNSUPPORTED_MICROCATHETER':
      return {
        tone: 'caution',
        title: 'The microcatheter is ahead of the wire',
        body: 'It needs the wire in front of it. Push the wire further first.',
        action: coaxial.activeDevice === 'microwire' ? null : selectAction('microwire'),
        highlight: ['device:microwire'],
      };
    case 'FIRM_CLOT_BUCKLING':
      return {
        tone: 'caution',
        title: 'This clot is firm',
        body: 'Go slowly: hold [Shift] + [W] to ease through it.',
        highlight: ['advance'],
      };
    case 'WIRE_PERFORATION_RISK':
      return {
        tone: 'caution',
        title: 'End of the artery',
        body: 'Stop pushing. Pull back a little with [S].',
        highlight: ['retract'],
      };
    case 'VESSEL_SIZE_MISMATCH':
      return {
        tone: 'caution',
        title: 'This artery is too narrow for that device',
        body: 'Leave it where it is and carry on with a thinner device.',
      };
    case 'WALL_STRESS_HIGH':
      return {
        tone: 'caution',
        title: 'Too much force',
        body: 'Ease off and pull back a little with [S].',
        highlight: ['retract'],
      };
    case 'PERFORATOR_STRETCH':
      return {
        tone: 'caution',
        title: 'The artery is being stretched',
        body: 'Pull more slowly and steadily: hold [Shift] with [S].',
        highlight: ['retract'],
      };
    default:
      return {
        tone: noticeTone(warning),
        title: warning.severity === 'info' ? 'Note' : 'Careful',
        body: warning.message,
      };
  }
}

/* -------------------------------------------------------------------------- */
/* Demo narration                                                              */
/* -------------------------------------------------------------------------- */

function demoNarration(simState: SimulationState): { stepIndex: number | null; title: string } {
  const label = simState.autopilotPhase;
  const match = /^(\d)\/8/.exec(label);
  if (!match) return { stepIndex: null, title: 'Starting the demo' };
  const stepIndex = Number(match[1]) - 1;
  const { coaxial } = simState;
  switch (stepIndex) {
    case 0:
      return { stepIndex, title: 'Taking the first angiogram' };
    case 1:
      return { stepIndex, title: 'Saving a roadmap' };
    case 2:
      return {
        stepIndex,
        title: /reposition/i.test(label)
          ? 'Pulling the wire back to choose the right branch'
          : 'Steering the wire through the clot',
      };
    case 3:
      return { stepIndex, title: 'Sliding the microcatheter over the wire' };
    case 4:
      return { stepIndex, title: 'Bringing the aspiration catheter up to the clot' };
    case 5:
      return {
        stepIndex,
        title:
          coaxial.stentrieverDeployed < 0.99
            ? 'Opening the stent across the clot'
            : 'Letting the stent grip the clot',
      };
    case 6:
      return { stepIndex, title: 'Pulling the clot out with the balloon up and suction on' };
    default:
      return { stepIndex: 7, title: 'Taking the final angiogram' };
  }
}

/* -------------------------------------------------------------------------- */
/* computeCoach                                                                */
/* -------------------------------------------------------------------------- */

type Guidance = Pick<CoachState, 'tone' | 'title' | 'body'> &
  Partial<Pick<CoachState, 'action' | 'secondaryAction' | 'highlight' | 'progress' | 'dismissible'>> & {
    /** Which of the 8 steps this guidance belongs to (null = not step-driven). */
    step: StepId | null;
  };

export function computeCoach(input: CoachInput): CoachState {
  const { simState, clinicalCase, recommendedStrategy, replayActive = false, notice = null } = input;
  const { coaxial, thrombus, contrast, metrics } = simState;
  const graph = clinicalCase.graph;
  const steps = metrics.proctorSteps;
  const stepCount = steps.length || STEP_IDS.length;
  const isExam = Boolean(simState.examMode);

  const stepDone = (id: StepId): boolean => Boolean(steps.find((s) => s.id === id)?.completed);
  const clotRemoved =
    thrombus.status === 'extracted' ||
    (thrombus.status === 'fragmented' && thrombus.extractionProgress >= 0.98);
  const finished = clotRemoved && metrics.controlDsaPerformed;

  /* ---- Top-bar phase progress (from the sticky checklist) ---- */
  const phaseDone = PROCEDURE_PHASES.map((phase) =>
    finished ? true : phase.stepIndices.every((i) => Boolean(steps[i]?.completed))
  );
  const firstOpenStep = steps.findIndex((s) => !s.completed);
  const phaseOfStep = (stepIndex: number): number => {
    const idx = PROCEDURE_PHASES.findIndex((p) => p.stepIndices.includes(stepIndex));
    return idx >= 0 ? idx : PROCEDURE_PHASES.length - 1;
  };
  const defaultPhaseIndex =
    finished || firstOpenStep < 0 ? PROCEDURE_PHASES.length - 1 : phaseOfStep(firstOpenStep);

  const finish = (g: Guidance, stepIndexOverride?: number | null): CoachState => {
    const stepIndex =
      stepIndexOverride !== undefined
        ? stepIndexOverride
        : g.step
          ? STEP_IDS.indexOf(g.step)
          : null;
    return {
      tone: g.tone,
      stepIndex,
      stepCount,
      phaseIndex: stepIndex !== null && !finished ? phaseOfStep(stepIndex) : defaultPhaseIndex,
      phaseDone,
      title: g.title,
      body: g.body,
      action: g.action ?? null,
      secondaryAction: g.secondaryAction ?? null,
      highlight: g.highlight ?? [],
      progress: g.progress ?? null,
      dismissible: g.dismissible ?? false,
    };
  };

  /** In exam mode alerts still show, but without the one-click rescue or dock highlight. */
  const alert = (g: Guidance): CoachState =>
    finish(isExam ? { ...g, action: null, secondaryAction: null, highlight: [] } : g);

  /* ---- 1. Unsealed perforation ---- */
  const perforation = simState.perforation;
  if (perforation?.active && !perforation.sealed) {
    if (!coaxial.bgcBalloonInflated) {
      return alert({
        step: null,
        tone: 'alarm',
        title: 'The artery is punctured and bleeding',
        body: 'Inflate the balloon now. It blocks the artery so the puncture can seal.',
        action: ACT.inflate,
        highlight: ['balloon'],
        progress: perforation.tamponadeProgress > 0.01 ? perforation.tamponadeProgress : null,
      });
    }
    return alert({
      step: null,
      tone: 'alarm',
      title: 'Sealing the puncture…',
      body: 'Keep the balloon inflated until the bleeding stops. Do not move any device.',
      progress: perforation.tamponadeProgress,
    });
  }

  /* ---- 2. Sealed perforation: a CT check is due ---- */
  const spinMode = simState.dynaCt?.spinMode ?? 'idle';
  if (perforation?.active && perforation.sealed && !simState.dynaCt?.completed) {
    if (spinMode === 'dynact') {
      return alert({
        step: null,
        tone: 'working',
        title: 'Running the CT check…',
        body: 'The X-ray arm is spinning around the head to look for blood.',
        progress: simState.dynaCt?.spinProgress ?? 0,
      });
    }
    return alert({
      step: null,
      tone: 'success',
      title: 'Bleeding stopped',
      body: 'Run a CT check to see how much blood escaped before you carry on.',
      action: spinMode === 'idle' ? ACT.ctCheck : null,
    });
  }

  /* ---- 3. Vasospasm ---- */
  const spasm = simState.vasospasm;
  if (spasm?.active && spasm.severity >= 0.08) {
    const where = spasm.segmentName ? ` (${spasm.segmentName})` : '';
    if (spasm.verapamilActiveSec > 0.1) {
      return alert({
        step: null,
        tone: 'caution',
        title: 'The artery is relaxing…',
        body: 'Verapamil is working. Wait a few seconds before you move on.',
        progress: Math.min(1, Math.max(0, 1 - spasm.verapamilActiveSec / 7)),
      });
    }
    return alert({
      step: null,
      tone: 'caution',
      title: 'Artery spasm',
      body: `The artery${where} has clamped down around the device. Give verapamil to relax it, then carry on gently.`,
      action: ACT.verapamil,
    });
  }

  /* ---- 4. Aspiration catheter caught on the ophthalmic ledge ---- */
  const wire = coaxial.devices.microwire;
  const mc = coaxial.devices.microcatheter;
  const asp = coaxial.devices.aspiration;
  const stent = coaxial.devices.stentriever;
  const active = coaxial.activeDevice;

  const demoRunning = Boolean(simState.autopilotActive);

  if (coaxial.ophthalmicLedgeSnagged && !demoRunning) {
    if (active !== 'microcatheter') {
      return alert({
        step: null,
        tone: 'caution',
        title: 'The aspiration catheter is caught',
        body: 'Its tip has snagged on the opening of a side branch. Send the microcatheter ahead as a rail, then try again.',
        action: selectAction('microcatheter', 'Switch to the microcatheter'),
        highlight: ['device:microcatheter'],
      });
    }
    return alert({
      step: null,
      tone: 'caution',
      title: 'The aspiration catheter is caught',
      body: 'Hold [W] to slide the microcatheter ahead of it. Then select the aspiration catheter and advance again.',
      highlight: ['advance'],
    });
  }

  /* ---- 4b. Clot stuck at the catheter tip (steady suction cannot pull a firm clot in) ---- */
  const pulsed = (coaxial.aspirationMode ?? 'static') === 'cyclic';
  if (
    coaxial.aspirationRimLocked &&
    coaxial.aspirationPumpOn &&
    !pulsed &&
    !clotRemoved &&
    !demoRunning
  ) {
    return alert({
      step: null,
      tone: 'caution',
      title: 'Clot stuck at the tip',
      body: 'This clot is too firm for steady suction. Pulsed suction works it loose.',
      action: ACT.pulsed,
      highlight: ['suction'],
    });
  }

  /* ---- 4c. The X-ray arm is spinning (3D spin / CT check) ---- */
  if (spinMode !== 'idle') {
    return finish({
      step: null,
      tone: 'working',
      title: spinMode === '3dra' ? 'Finding the best angle…' : 'Running the CT check…',
      body:
        spinMode === '3dra'
          ? 'The X-ray arm is spinning around the head to build a 3D picture.'
          : 'The X-ray arm is spinning around the head to look for blood.',
      progress: simState.dynaCt?.spinProgress ?? 0,
    });
  }

  /* ---- 5. Transient notice ---- */
  const noticeCopy = notice ? describeNotice(notice, simState) : null;
  // The demo narrates itself (and the engine never raises an emergency during it).
  const showNotice = noticeCopy !== null && !demoRunning;

  /* ---- 6. Replaying a recorded angiogram (the replay bar owns the primary button) ---- */
  if (replayActive && !showNotice) {
    return finish({
      step: null,
      tone: 'guide',
      title: 'Reviewing the angiogram',
      body: 'Step through the recording frame by frame. Press [Esc] to go back to the live X-ray.',
    });
  }

  /* ---- 7. Demo ---- */
  if (demoRunning) {
    const narration = demoNarration(simState);
    const why = narration.stepIndex !== null ? STEP_WHY[STEP_IDS[narration.stepIndex]] : '';
    const gripping = narration.stepIndex === 5 && coaxial.stentrieverDeployed >= 0.99;
    return finish(
      {
        step: null,
        tone: 'demo',
        title: `Demo: ${narration.title.charAt(0).toLowerCase()}${narration.title.slice(1)}`,
        body: `${why ? `${why} ` : ''}Press any control to take over.`,
        action: ACT.stopDemo,
        progress: gripping ? coaxial.stentIntegration : null,
      },
      narration.stepIndex
    );
  }

  /* ---- 8. Exam ---- */
  if (isExam && !showNotice) {
    return finish({
      step: null,
      tone: 'exam',
      title: 'Exam mode',
      body: 'Guidance is off. Press Finish when you are done.',
    });
  }

  /* ---- The step-by-step guidance (also the base under a notice) ---- */
  const guidance = stepGuidance();

  if (showNotice && noticeCopy) {
    // Good news keeps the next step's button so nobody has to wait for the notice to clear.
    const keepStepAction = noticeCopy.tone === 'success' && !isExam;
    return alert({
      step: guidance.step,
      tone: noticeCopy.tone,
      title: noticeCopy.title,
      body: noticeCopy.body,
      action: noticeCopy.action ?? (keepStepAction ? guidance.action : null),
      secondaryAction: null,
      highlight: noticeCopy.highlight ?? (keepStepAction ? guidance.highlight : []),
      dismissible: true,
    });
  }

  return finish(guidance);

  /* ======================================================================== */

  function stepGuidance(): Guidance {
    const geometry = clotGeometry(graph, thrombus, asp.outerDiameterMm);
    const { proxArc, distArc } = geometry;

    /* ---- An angiogram is being recorded right now ---- */
    // Once the result is confirmed, only an injection that is still running counts as recording
    // (the demo stops injecting 2 s into its final run and is finished at that moment).
    const recording =
      simState.fluoroMode === 'dsa' &&
      contrast.dsaActive &&
      (contrast.injecting || (!finished && contrast.dsaElapsedSec < ANGIOGRAM_INJECT_SEC));
    if (recording) {
      const progress = Math.min(1, contrast.dsaElapsedSec / ANGIOGRAM_INJECT_SEC);
      if (clotRemoved) {
        return {
          step: 'control_dsa',
          tone: 'working',
          title: 'Recording the final angiogram…',
          body: 'Watch the blood reach the branches beyond where the clot was.',
          progress,
        };
      }
      if (!contrast.roadmapCaptured) {
        return {
          step: 'baseline_dsa',
          tone: 'working',
          title: 'Recording the angiogram…',
          body: 'Watch the contrast stop where the clot is.',
          progress,
        };
      }
      return {
        step: null,
        tone: 'working',
        title: 'Recording an angiogram…',
        body: 'The picture shows where blood is flowing right now.',
        progress,
      };
    }

    /* ---- Done ---- */
    if (finished) {
      const outcome = MTICI_META[metrics.mticiGrade];
      return {
        step: null,
        tone: 'success',
        title: 'Procedure complete',
        body: `${outcome.plain} (mTICI ${metrics.mticiGrade}).`,
        action: ACT.results,
      };
    }

    /* ---- Step 8: the clot is out, confirm the result ---- */
    if (clotRemoved) {
      if (coaxial.bgcBalloonInflated) {
        return {
          step: 'control_dsa',
          tone: 'guide',
          title: STEP_TITLES.control_dsa,
          body: 'The clot is out. Let the blood flow again before the final picture.',
          action: ACT.deflate,
          highlight: ['balloon'],
        };
      }
      return {
        step: 'control_dsa',
        tone: 'guide',
        title: STEP_TITLES.control_dsa,
        body: 'The clot is out. A final angiogram confirms that blood is flowing again.',
        action: ACT.finalAngiogram,
        highlight: ['angiogram'],
      };
    }

    /* ---- Step 7: the clot is gripped, bring it out ---- */
    if (thrombus.status === 'engaged' || thrombus.status === 'retrieving') {
      return extractGuidance();
    }

    /* ---- Steps 1-2: pictures first ---- */
    if (!stepDone('baseline_dsa')) {
      // An inflated balloon blocks the artery the contrast has to flow through
      // (it is left inflated after a puncture has been sealed, for instance).
      if (coaxial.bgcBalloonInflated) {
        return {
          step: 'baseline_dsa',
          tone: 'guide',
          title: STEP_TITLES.baseline_dsa,
          body: 'The balloon is still inflated and is pausing the blood flow. Deflate it before the angiogram.',
          action: ACT.deflate,
          highlight: ['balloon'],
        };
      }
      return {
        step: 'baseline_dsa',
        tone: 'guide',
        title: STEP_TITLES.baseline_dsa,
        body: STEP_WHY.baseline_dsa,
        action: ACT.angiogram,
        highlight: ['angiogram'],
      };
    }
    if (!stepDone('roadmap')) {
      return {
        step: 'roadmap',
        tone: 'guide',
        title: STEP_TITLES.roadmap,
        body: STEP_WHY.roadmap,
        action: ACT.roadmap,
        highlight: ['roadmap'],
      };
    }

    /* ---- Steps 3-6 while the clot is still in place ---- */
    const stentOpen = coaxial.stentrieverDeployed >= 0.3 && stent.inserted;
    if (stentOpen) return stentGripGuidance();

    if (!stepDone('cross_wire')) return wireGuidance();
    if (!stepDone('cross_micro')) return microcatheterGuidance();

    const suctionChosen =
      geometry.aspCanReachClot &&
      (coaxial.aspirationPumpOn || recommendedStrategy.startsWith('ADAPT'));

    // Step 5 lasts until the aspiration catheter is where the demo parks it (close enough to
    // shield the pull), not just the 35 mm the checklist accepts.
    const aspStillFar =
      geometry.aspTargetArc > -Infinity &&
      asp.insertionMm < geometry.aspTargetArc - 4 &&
      !asp.buckling &&
      asp.tipForceN < 11.5;
    if (!stepDone('position_aspiration') || (aspStillFar && !suctionChosen)) {
      return aspirationGuidance(false);
    }

    return suctionChosen ? suctionGripGuidance() : stentReadyGuidance();

    /* ------------------------------------------------------------------ */

    function tooMuchForce(device: DeviceState, step: StepId): Guidance | null {
      if (device.buckling) {
        return {
          step,
          tone: 'caution',
          title: 'Too much force',
          body: 'The device is buckling. Pull back a little with [S], then advance gently with [Shift] + [W].',
          highlight: ['retract'],
        };
      }
      if (device.tipForceN < HIGH_FORCE_N) return null;
      return {
        step,
        tone: 'caution',
        title: 'Too much force',
        body: 'Ease off for a moment, then advance gently with [Shift] + [W].',
        highlight: ['advance'],
      };
    }

    function inFirmClot(device: DeviceState): boolean {
      return tipInFirmClot(device, thrombus, proxArc, distArc);
    }

    function wireGuidance(): Guidance {
      const step: StepId = 'cross_wire';
      if (active !== 'microwire' || !wire.inserted) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_wire,
          body: STEP_WHY.cross_wire,
          action: selectAction('microwire'),
          highlight: ['device:microwire'],
        };
      }
      if (hasLeftTargetPath(wire, geometry)) {
        const branch = wrongBranchName(graph, wire, geometry);
        return {
          step,
          tone: 'caution',
          title: 'Wrong branch',
          body: `The wire has gone into ${branch ?? 'a side branch'}. Hold [S] to pull it back to the fork, then steer again.`,
          highlight: ['retract'],
        };
      }
      // Inside a firm clot the resistance is expected: the answer is to go slowly, not to back off.
      if (inFirmClot(wire)) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_wire,
          body: 'This clot is firm. Hold [Shift] + [W] to ease the wire through it slowly.',
          highlight: ['advance'],
        };
      }
      const force = tooMuchForce(wire, step);
      if (force) return force;

      const fork = forkAhead(graph, wire, geometry);
      if (fork && !fork.aligned) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_wire,
          body: `Branch ahead. Tap [${fork.key}] to aim for ${fork.desired.segmentName}, then keep advancing.`,
          highlight: ['steer'],
        };
      }
      if (fork && fork.secondForkNeedsReaim) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_wire,
          body: 'Hold [Shift] + [W] to ease past this branch, then let go. Another branch follows straight after.',
          highlight: ['advance'],
        };
      }
      return {
        step,
        tone: 'guide',
        title: STEP_TITLES.cross_wire,
        body: fork
          ? `Hold [W] to keep advancing. The tip is aimed at ${fork.desired.segmentName}.`
          : 'Hold [W] to push the wire through the clot and a little beyond it.',
        highlight: ['advance'],
      };
    }

    function microcatheterGuidance(): Guidance {
      const step: StepId = 'cross_micro';
      // The engine stops the microcatheter 10 mm past the wire tip and warns from 4 mm.
      if (wire.inserted && mc.insertionMm >= wire.insertionMm + 3.5) {
        if (active === 'microwire') {
          return {
            step,
            tone: 'guide',
            title: STEP_TITLES.cross_micro,
            body: 'Hold [W] to push the wire a little further ahead, so the microcatheter can follow it.',
            highlight: ['advance'],
          };
        }
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_micro,
          body: 'The microcatheter has overtaken the wire. Push the wire further ahead first.',
          action: selectAction('microwire'),
          highlight: ['device:microwire'],
        };
      }
      if (active !== 'microcatheter') {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_micro,
          body: STEP_WHY.cross_micro,
          action: selectAction('microcatheter'),
          highlight: ['device:microcatheter'],
        };
      }
      if (inFirmClot(mc)) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.cross_micro,
          body: 'This clot is firm. Hold [Shift] + [W] to ease the microcatheter through it slowly.',
          highlight: ['advance'],
        };
      }
      const force = tooMuchForce(mc, step);
      if (force) return force;
      return {
        step,
        tone: 'guide',
        title: STEP_TITLES.cross_micro,
        body: 'Hold [W] to slide the microcatheter over the wire and past the clot.',
        highlight: ['advance'],
      };
    }

    function aspirationGuidance(toTouchClot: boolean): Guidance {
      const step: StepId = toTouchClot ? 'engage_clot' : 'position_aspiration';
      const title = toTouchClot ? STEP_TITLES.engage_clot : STEP_TITLES.position_aspiration;
      if (active !== 'aspiration') {
        return {
          step,
          tone: 'guide',
          title,
          body: toTouchClot
            ? 'Suction only works with the catheter tip touching the clot.'
            : STEP_WHY.position_aspiration,
          action: selectAction('aspiration'),
          highlight: ['device:aspiration'],
        };
      }
      const force = tooMuchForce(asp, step);
      if (force) return force;
      return {
        step,
        tone: 'guide',
        title,
        body: toTouchClot
          ? 'Hold [W] until the tip touches the clot. It stops there by itself.'
          : 'Hold [W] until its tip reaches the near side of the clot.',
        highlight: ['advance'],
      };
    }

    /** Stent technique, stent still sheathed: is the delivery tip where the stent must open? */
    function stentReadyGuidance(): Guidance {
      const step: StepId = 'engage_clot';
      // A stent that is already loaded opens where it sits; otherwise it loads at the microcatheter tip.
      const carrier = stent.inserted ? stent : mc;
      const tipArc = carrier.insertionMm;
      const farEnough = isOnClotBranch(carrier, thrombus) && tipArc >= proxArc + 3;
      const notTooFar = tipArc - STENT_LENGTH_MM <= distArc + 3;

      if (farEnough && notTooFar) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.engage_clot,
          body: 'The microcatheter is across the clot. Open the stent so its mesh can grip.',
          action: ACT.deployStent,
          secondaryAction: geometry.aspCanReachClot ? ACT.suctionOnly : null,
          highlight: ['stent'],
        };
      }
      if (farEnough && !notTooFar) {
        if (active !== 'microcatheter' && !stent.inserted) {
          return {
            step,
            tone: 'guide',
            title: STEP_TITLES.engage_clot,
            body: 'The microcatheter tip is too far past the clot for the stent to reach it.',
            action: selectAction('microcatheter'),
            highlight: ['device:microcatheter'],
          };
        }
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.engage_clot,
          body: 'Hold [S] to bring the tip back until it sits just past the clot.',
          highlight: ['retract'],
        };
      }
      // Not through the clot (any more). With the stent loaded, the wire has to go back in first.
      if (stent.inserted) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.engage_clot,
          body: 'The stent is not through the clot yet. Go back to the wire and cross the clot first.',
          action: selectAction('microwire'),
          highlight: ['device:microwire'],
        };
      }
      const wireAcross =
        wire.inserted && wire.pathNodeIds.includes(thrombus.anchorNodeId) && wire.insertionMm >= distArc - 1;
      return wireAcross ? microcatheterGuidance() : wireGuidance();
    }

    /** Stent technique, stent open: wait for it to grip (or fix a stent that missed). */
    function stentGripGuidance(): Guidance {
      const step: StepId = 'engage_clot';
      const stentProxArc = stent.insertionMm - STENT_LENGTH_MM * coaxial.stentrieverDeployed;
      const overlaps =
        isOnClotBranch(stent, thrombus) &&
        stent.insertionMm >= proxArc + 3 &&
        stentProxArc <= distArc + 3;
      if (!overlaps && coaxial.stentrieverDeployed >= 0.65) {
        return {
          step,
          tone: 'caution',
          title: 'The stent missed the clot',
          body: 'It opened in the wrong place. Resheath it, then put the microcatheter tip just past the clot.',
          action: ACT.resheathStent,
          highlight: ['stent'],
        };
      }
      const toughClot =
        recommendedStrategy.startsWith('SAVE') || thrombus.firmness === 'firm_calcified';
      const offerFirmGrip = toughClot && !coaxial.stentPushFluff && coaxial.stentrieverDeployed > 0.5;
      return {
        step,
        tone: 'working',
        title: 'The stent is gripping the clot…',
        body: offerFirmGrip
          ? 'Wait for the mesh to bite. Press [Shift+U] for a firm grip on this tough clot.'
          : 'Wait a few seconds for the mesh to bite. Do not pull yet.',
        highlight: offerFirmGrip ? ['stent'] : [],
        progress: coaxial.stentIntegration,
      };
    }

    /** Suction-only technique: catheter on the clot, suction on, wait for the grip. */
    function suctionGripGuidance(): Guidance {
      const step: StepId = 'engage_clot';
      const gapMm = proxArc - asp.insertionMm;
      const atClot = isOnClotBranch(asp, thrombus) || geometry.targetSet.has(asp.tipNodeId);
      if (!(atClot && gapMm >= -5 && gapMm <= 6.5)) {
        return aspirationGuidance(true);
      }
      if (!coaxial.aspirationPumpOn) {
        const stentPossible =
          mc.inserted && isOnClotBranch(mc, thrombus) && mc.insertionMm >= proxArc + 3;
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.engage_clot,
          body: 'The catheter tip is touching the clot. Turn on suction to draw the clot into it.',
          action: ACT.startSuction,
          secondaryAction: stentPossible ? ACT.useStent : null,
          highlight: ['suction'],
        };
      }
      return {
        step,
        tone: 'working',
        title: 'Suction is gripping the clot…',
        body: 'Keep the catheter still while the clot is drawn into its tip.',
        progress: Math.min(1, Math.max(thrombus.engagement, coaxial.clotIngestionFrac ?? 0) / 0.7),
      };
    }

    /** Step 7. Only the active device pulls the clot, and only a slow pull keeps it whole. */
    function extractGuidance(): Guidance {
      const step: StepId = 'extract_clot';
      const withStent = stent.inserted && coaxial.stentrieverDeployed >= 0.45;
      const puller: DeviceId = withStent ? 'stentriever' : 'aspiration';

      if (withStent && coaxial.stentIntegration < 0.55) return stentGripGuidance();

      if (!coaxial.bgcBalloonInflated) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.extract_clot,
          body: 'First pause the blood flow, so that no fragment can be carried downstream.',
          action: ACT.inflate,
          highlight: ['balloon'],
        };
      }
      if (!coaxial.aspirationPumpOn) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.extract_clot,
          body: withStent
            ? 'Turn on suction to catch the clot as it comes back.'
            : 'Suction is what holds the clot. Turn it back on before you pull.',
          action: ACT.startSuction,
          highlight: ['suction'],
        };
      }
      if (active !== puller) {
        return {
          step,
          tone: 'guide',
          title: STEP_TITLES.extract_clot,
          body: withStent
            ? 'The stent retriever is the device you pull. Select it.'
            : 'The clot is held at the tip of the aspiration catheter. Select it to pull.',
          action: selectAction(puller),
          highlight: [`device:${puller}`],
        };
      }
      if (thrombus.status === 'retrieving') {
        return {
          step,
          tone: 'working',
          title: 'Pulling the clot out…',
          body: 'Keep holding [Shift] + [S]. Slow and steady, until the clot is inside the catheter.',
          highlight: ['retract'],
          progress: thrombus.extractionProgress,
        };
      }
      return {
        step,
        tone: 'guide',
        title: STEP_TITLES.extract_clot,
        body: 'Hold [Shift] + [S] to pull back slowly and steadily. A fast pull breaks the clot apart.',
        highlight: ['retract'],
      };
    }
  }
}
