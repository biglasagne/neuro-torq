/**
 * NeuroVIST v10 shared vocabulary.
 *
 * One plain-language name for everything a user sees, with the clinical term kept for
 * tooltips and the manual. Every component reads labels from here so the app, the help
 * dialog and the manual all say the same words.
 */
import type { DeviceId, MTICIGrade, ThrombusFirmness } from '../types/simulation';

/* -------------------------------------------------------------------------- */
/* Screens                                                                     */
/* -------------------------------------------------------------------------- */

export const SCREEN_NAMES = {
  cases: 'Cases',
  procedure: 'Procedure',
  results: 'Results',
} as const;

/* -------------------------------------------------------------------------- */
/* Devices (the five nested tools, outermost → innermost)                      */
/* -------------------------------------------------------------------------- */

export interface DeviceMeta {
  id: DeviceId;
  /** Number key that selects it. */
  key: string;
  /** Plain name shown on the device button. */
  name: string;
  /** Shortest readable form, for tight spaces and the X-ray overlay. */
  short: string;
  /** Clinical term, shown in tooltips and the manual. */
  clinical: string;
  /** One sentence: what it is for. */
  purpose: string;
  /** Identity colour: the same in the dock and on the device in the 3D view. */
  color: string;
}

export const DEVICE_ORDER: DeviceId[] = ['bgc', 'aspiration', 'microcatheter', 'microwire', 'stentriever'];

export const DEVICE_META: Record<DeviceId, DeviceMeta> = {
  bgc: {
    id: 'bgc',
    key: '1',
    name: 'Balloon guide',
    short: 'Guide',
    clinical: '8F balloon guide catheter (BGC)',
    purpose: 'The large outer tube parked in the neck. Its balloon pauses blood flow while you pull the clot out.',
    color: '#6ea8ff',
  },
  aspiration: {
    id: 'aspiration',
    key: '2',
    name: 'Aspiration',
    short: 'Aspiration',
    clinical: '6F aspiration (intermediate) catheter',
    purpose: 'A suction tube you bring right up to the clot.',
    color: '#b59cff',
  },
  microcatheter: {
    id: 'microcatheter',
    key: '3',
    name: 'Microcatheter',
    short: 'Microcath',
    clinical: '0.021″ microcatheter',
    purpose: 'A thin tube that follows the wire through the clot and delivers the stent.',
    color: '#5fd0e6',
  },
  microwire: {
    id: 'microwire',
    key: '4',
    name: 'Wire',
    short: 'Wire',
    clinical: '0.014″ microwire with a steerable J-tip',
    purpose: 'The steerable guide wire. It goes first and everything else follows it.',
    color: '#f2d14b',
  },
  stentriever: {
    id: 'stentriever',
    key: '5',
    name: 'Stent retriever',
    short: 'Stent',
    clinical: 'Stent retriever (stentriever)',
    purpose: 'A mesh that opens inside the clot, grips it, and pulls it out.',
    color: '#f3f3ee',
  },
};

/* -------------------------------------------------------------------------- */
/* Actions (dock buttons and coach copy)                                       */
/* -------------------------------------------------------------------------- */

export interface ActionMeta {
  label: string;
  key: string;
  /** Clinical term for the tooltip. */
  clinical: string;
  /** One-sentence explanation for tooltips and the help dialog. */
  hint: string;
}

export const ACTION_META = {
  advance: {
    label: 'Advance',
    key: 'W',
    clinical: 'Advance the active device',
    hint: 'Hold to push the selected device forward. Hold Shift for fine control.',
  },
  retract: {
    label: 'Retract',
    key: 'S',
    clinical: 'Withdraw the active device',
    hint: 'Hold to pull the selected device back. Hold Shift for fine control.',
  },
  steerLeft: {
    label: 'Steer left',
    key: 'A',
    clinical: 'Torque counter-clockwise',
    hint: 'Turn the wire tip to choose a branch.',
  },
  steerRight: {
    label: 'Steer right',
    key: 'D',
    clinical: 'Torque clockwise',
    hint: 'Turn the wire tip to choose a branch.',
  },
  angiogram: {
    label: 'Angiogram',
    key: 'X',
    clinical: 'Digital subtraction angiography (DSA) run',
    hint: 'Inject contrast and record a clean picture of the arteries.',
  },
  roadmap: {
    label: 'Roadmap',
    key: 'R',
    clinical: 'Roadmap overlay',
    hint: 'Keep the arteries drawn on the live X-ray so you can see where to steer.',
  },
  contrast: {
    label: 'Contrast puff',
    key: 'C',
    clinical: 'Hand injection of iodinated contrast',
    hint: 'Hold to inject a little contrast and briefly light up the arteries.',
  },
  xray: {
    label: 'X-ray',
    key: 'Space',
    clinical: 'Fluoroscopy pedal',
    hint: 'Hold for live X-ray. It also turns on by itself whenever you move a device.',
  },
  balloon: {
    label: 'Balloon',
    key: 'B',
    clinical: 'Balloon guide catheter inflation (proximal flow arrest)',
    hint: 'Inflate the guide balloon to pause blood flow while you pull the clot out.',
  },
  suction: {
    label: 'Suction',
    key: 'V',
    clinical: 'Aspiration pump',
    hint: 'Turn on suction through the aspiration catheter.',
  },
  suctionPulsed: {
    label: 'Pulsed suction',
    key: 'Shift+V',
    clinical: 'Cyclic (2 Hz) aspiration',
    hint: 'Pulse the suction to work a firm clot loose.',
  },
  stent: {
    label: 'Deploy stent',
    key: 'U',
    clinical: 'Unsheath the stent retriever',
    hint: 'Open the stent retriever across the clot. Press again to pull it back into the microcatheter.',
  },
  stentBoost: {
    label: 'Firm grip',
    key: 'Shift+U',
    clinical: 'Active push-and-fluff deployment',
    hint: 'Push while deploying so the stent opens wider and grips harder.',
  },
} as const satisfies Record<string, ActionMeta>;

/* -------------------------------------------------------------------------- */
/* Procedure phases (top-bar progress) and the 8 guided steps                  */
/* -------------------------------------------------------------------------- */

export interface PhaseMeta {
  label: string;
  /** Indices into the 8 proctor steps that belong to this phase. */
  stepIndices: number[];
}

export const PROCEDURE_PHASES: PhaseMeta[] = [
  { label: 'Angiogram', stepIndices: [0] },
  { label: 'Roadmap', stepIndices: [1] },
  { label: 'Navigate', stepIndices: [2, 3, 4] },
  { label: 'Retrieve', stepIndices: [5, 6] },
  { label: 'Confirm', stepIndices: [7] },
];

/** Plain-language titles for the 8 guided steps, keyed by ProctorStep.id. */
export const STEP_TITLES: Record<string, string> = {
  baseline_dsa: 'Take the first angiogram',
  roadmap: 'Save a roadmap',
  cross_wire: 'Cross the clot with the wire',
  cross_micro: 'Follow with the microcatheter',
  position_aspiration: 'Bring the aspiration catheter to the clot',
  engage_clot: 'Grip the clot',
  extract_clot: 'Pull the clot out',
  control_dsa: 'Check the result',
};

/** Why each step matters, one sentence (shown in the checklist and the manual). */
export const STEP_WHY: Record<string, string> = {
  baseline_dsa: 'An angiogram shows the arteries and exactly where the clot stops the blood.',
  roadmap: 'A roadmap keeps the arteries visible on the live X-ray while you steer.',
  cross_wire: 'The wire goes first. Everything else slides over it.',
  cross_micro: 'The microcatheter carries the stent retriever to the far side of the clot.',
  position_aspiration: 'Suction works best with the catheter tip touching the clot.',
  engage_clot: 'The stent needs a few seconds to grip the clot before you pull.',
  extract_clot: 'Pausing blood flow and keeping suction on stops fragments escaping downstream.',
  control_dsa: 'A final angiogram confirms that blood is flowing again.',
};

/* -------------------------------------------------------------------------- */
/* Outcome                                                                     */
/* -------------------------------------------------------------------------- */

export interface OutcomeMeta {
  /** Plain headline for the result. */
  plain: string;
  /** Clinical label. */
  clinical: string;
  detail: string;
  /** mTICI 2b or better counts as a successful reopening. */
  success: boolean;
}

export const MTICI_META: Record<MTICIGrade, OutcomeMeta> = {
  '3': {
    plain: 'Artery fully reopened',
    clinical: 'Complete reperfusion',
    detail: 'Blood reaches every branch beyond where the clot was.',
    success: true,
  },
  '2c': {
    plain: 'Artery almost fully reopened',
    clinical: 'Near-complete reperfusion',
    detail: 'Nearly every branch fills, with slow flow in a few small ones.',
    success: true,
  },
  '2b': {
    plain: 'Artery mostly reopened',
    clinical: 'Substantial reperfusion',
    detail: 'More than half of the territory beyond the clot is filling again.',
    success: true,
  },
  '2a': {
    plain: 'Artery partly reopened',
    clinical: 'Partial reperfusion',
    detail: 'Less than half of the territory beyond the clot is filling.',
    success: false,
  },
  '1': {
    plain: 'Barely any flow past the clot',
    clinical: 'Minimal reperfusion',
    detail: 'Contrast passes the clot but hardly fills the branches beyond it.',
    success: false,
  },
  '0': {
    plain: 'Artery still blocked',
    clinical: 'No reperfusion',
    detail: 'No blood is getting past the clot yet.',
    success: false,
  },
};

/* -------------------------------------------------------------------------- */
/* Case descriptors                                                            */
/* -------------------------------------------------------------------------- */

export const DIFFICULTY_META: Record<
  'Standard' | 'Challenging' | 'Complex',
  { label: string; hint: string; level: 1 | 2 | 3 }
> = {
  Standard: { label: 'Beginner', hint: 'Straightforward anatomy. Start here.', level: 1 },
  Challenging: { label: 'Intermediate', hint: 'Tortuous or unusual anatomy.', level: 2 },
  Complex: { label: 'Advanced', hint: 'Difficult access and a stubborn clot.', level: 3 },
};

export const CLOT_FIRMNESS_META: Record<ThrombusFirmness, { label: string; hint: string }> = {
  soft: { label: 'Soft', hint: 'Fresh, red clot. Suction alone often works.' },
  mixed: { label: 'Mixed', hint: 'Typical clot. Stent retriever plus suction works well.' },
  firm_calcified: {
    label: 'Firm',
    hint: 'Tough, fibrin-rich or calcified clot. Expect to need pulsed suction or a firm stent grip.',
  },
};

/** Plain-language names for the technique recommendation from the pre-op planner. */
export function plainStrategy(strategy: string): { name: string; summary: string } {
  if (strategy.startsWith('ADAPT')) {
    return {
      name: 'Suction only',
      summary: 'Bring the aspiration catheter to the clot and suck it out (ADAPT).',
    };
  }
  if (strategy.startsWith('SAVE')) {
    return {
      name: 'Stent retriever with a firm grip, plus suction',
      summary: 'Deploy the stent with a firm grip, then pull it out under suction (SAVE).',
    };
  }
  return {
    name: 'Stent retriever plus suction',
    summary: 'Grip the clot with the stent, then pull it into the suction catheter (Solumbra).',
  };
}

/* -------------------------------------------------------------------------- */
/* Glossary (help dialog + manual)                                             */
/* -------------------------------------------------------------------------- */

export interface GlossaryEntry {
  term: string;
  meaning: string;
}

export const GLOSSARY: GlossaryEntry[] = [
  { term: 'Thrombectomy', meaning: 'Removing a blood clot from an artery with catheters instead of open surgery.' },
  { term: 'Angiogram (DSA)', meaning: 'An X-ray recording made while contrast flows through the arteries. Bone is subtracted so only vessels show.' },
  { term: 'Roadmap', meaning: 'The artery outline from an angiogram, kept on the live X-ray as a guide.' },
  { term: 'Contrast', meaning: 'Iodine dye that makes blood visible on X-ray.' },
  { term: 'Fluoroscopy', meaning: 'Live, low-dose X-ray video. Shown here simply as "X-ray".' },
  { term: 'Frontal / Lateral', meaning: 'The two X-ray views: from the front (plane A) and from the side (plane B).' },
  { term: 'mTICI', meaning: 'The 0–3 score for how well blood flow was restored. 2b or higher counts as success; 3 is perfect.' },
  { term: 'First pass', meaning: 'Reopening the artery on the first retrieval attempt, the best predictor of a good outcome.' },
  { term: 'Balloon guide (BGC)', meaning: 'The outer catheter in the neck. Inflating its balloon pauses flow so fragments cannot escape.' },
  { term: 'Aspiration (ADAPT)', meaning: 'Removing the clot by suction through a large catheter touching the clot.' },
  { term: 'Stent retriever', meaning: 'A wire mesh that opens inside the clot, grips it and is pulled out with it.' },
  { term: 'M1, M2, ICA, basilar', meaning: 'Names of brain arteries. M1 is the main trunk of the middle cerebral artery; M2 its branches; ICA the internal carotid; the basilar feeds the back of the brain.' },
  { term: 'NIHSS', meaning: 'Stroke severity score from 0 to 42. Higher is worse.' },
  { term: 'LAO / RAO, cranial / caudal', meaning: 'Directions the X-ray arm is tilted: left/right and toward the head/feet.' },
  { term: 'Dose (DAP)', meaning: 'How much X-ray the patient has received. Less is better.' },
  { term: 'Vasospasm', meaning: 'An artery clamping down after being irritated by a device. Treated with a relaxing drug (verapamil).' },
  { term: 'Perforation', meaning: 'A device puncturing the artery wall, causing bleeding. An emergency: pause flow with the balloon.' },
];

/* -------------------------------------------------------------------------- */
/* Case display helpers                                                        */
/* -------------------------------------------------------------------------- */

/**
 * Turns an engine occlusion label into a plain case name:
 *   "R-MCA M1 (Proximal)"            → "Right M1 occlusion"
 *   "L-MCA M2 Superior Division"     → "Left M2 occlusion"
 *   "Basilar Artery Tip (Bilateral P1)" → "Basilar tip occlusion"
 *   "R-ICA Terminus"                 → "Right carotid terminus occlusion"
 * Unknown labels fall back to the original text.
 */
export function caseDisplayName(occlusionLabel: string): string {
  let s = occlusionLabel
    .replace(/\s*\([^)]*\)/g, '')
    .replace(/\s*\+.*$/, '')
    .replace(/\s+occlusion\s*$/i, '')
    .trim();
  if (!s) return occlusionLabel;
  let side = '';
  const sideMatch = /^(R|L)-/.exec(s);
  if (sideMatch) {
    side = sideMatch[1] === 'R' ? 'Right ' : 'Left ';
    s = s.slice(2);
  }
  s = s
    .replace(/\bMCA\s+(M\d)\b.*$/i, '$1')
    .replace(/\bACA\s+(A\d)\b.*$/i, '$1')
    .replace(/\bPCA\s+(P\d)\b.*$/i, '$1')
    .replace(/\bICA\s+Terminus\b/i, 'carotid terminus')
    .replace(/\bICA\b/i, 'internal carotid')
    .replace(/\bBasilar Artery Tip\b/i, 'Basilar tip')
    .replace(/\bBasilar Artery\b/i, 'Basilar');
  // Sentence case: artery labels from imported scans and moved clots arrive capitalised
  // ("Internal carotid Cavernous/Supraclinoid"). Abbreviations such as M1 or ACom are kept.
  const name = `${side}${s}`
    .trim()
    .replace(
      /([\s/-])([A-Z][a-z]{2,})\b/g,
      (_match, sep: string, word: string) => `${sep}${word.toLowerCase()}`
    );
  return `${name.charAt(0).toUpperCase()}${name.slice(1)} occlusion`;
}

/** "67-year-old man" */
export function patientPhrase(age: number, sex: 'M' | 'F'): string {
  return `${age}-year-old ${sex === 'F' ? 'woman' : 'man'}`;
}

/** mm:ss for timers. */
export function formatClock(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec));
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}
