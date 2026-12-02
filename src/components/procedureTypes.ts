/**
 * Shared contracts between the procedure-screen components
 * (AngioSuite ↔ CoachBar ↔ VistControlDeck ↔ MorePanel ↔ viewports).
 */
import type { DeviceId } from '../types/simulation';

/** Monitor layout: frontal X-ray + 3D (default) · both X-ray planes · both planes + 3D. */
export type SuiteLayout = 'single-3d' | 'biplane' | 'biplane-3d';

/**
 * A control the coach can point at ("this is what to press next").
 * The dock renders the `nv-next` highlight on the matching control.
 */
export type CoachTarget =
  | `device:${DeviceId}`
  | 'advance'
  | 'retract'
  | 'steer'
  | 'angiogram'
  | 'roadmap'
  | 'contrast'
  | 'balloon'
  | 'suction'
  | 'stent'
  | 'finish';

/** Something the coach's primary button can do with one click. */
export type CoachActionId =
  | 'run_angiogram'
  | 'capture_roadmap'
  | `select:${DeviceId}`
  | 'deploy_stent'
  | 'start_suction'
  | 'switch_suction_pulsed'
  | 'inflate_balloon'
  | 'deflate_balloon'
  | 'give_verapamil'
  | 'run_ct_check'
  | 'open_results'
  | 'stop_demo';

export type CoachTone = 'guide' | 'working' | 'success' | 'caution' | 'alarm' | 'demo' | 'exam';

export interface CoachAction {
  id: CoachActionId;
  /** Verb + object, e.g. "Run angiogram". Never "Next". */
  label: string;
  /** Keyboard shortcut shown as a key cap on the button, e.g. "X". */
  shortcut?: string;
}

/**
 * Everything the guidance bar shows at one moment. Exactly one of these is on screen:
 * the single source of "what do I do now".
 */
export interface CoachState {
  tone: CoachTone;
  /** 0-based index of the active step and the total, for "Step 3 of 8". Null when not step-driven. */
  stepIndex: number | null;
  stepCount: number;
  /** 0-based index into PROCEDURE_PHASES for the top-bar progress display. */
  phaseIndex: number;
  /** Per-phase completion for the top-bar progress display. */
  phaseDone: boolean[];
  /** Short plain-language headline, e.g. "Cross the clot with the wire". */
  title: string;
  /** One or two short sentences. Key caps are written as [W], [Shift+V]. */
  body: string;
  /** The one-click next action, when one exists. */
  action: CoachAction | null;
  /** A quieter alternative, e.g. "Use suction instead". */
  secondaryAction?: CoachAction | null;
  /** Controls in the dock to highlight as "press this". */
  highlight: CoachTarget[];
  /** 0..1 progress for "working" states (stent gripping, bleed sealing…). */
  progress?: number | null;
  /** True if the user may dismiss it (transient notices). */
  dismissible?: boolean;
}

/** Tabs of the "More" panel — the single home for everything that is not a core control. */
export type MoreTab = 'view' | 'imaging' | 'training' | 'settings';

export interface UsbRigInfo {
  supported: boolean;
  connected: boolean;
  connecting: boolean;
  portLabel: string;
  error: string | null;
  onToggle: () => void;
}

export interface SystemInfo {
  physics: string;
  gpu: string;
}
