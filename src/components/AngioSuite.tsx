/**
 * The procedure screen.
 *
 * Top to bottom: a quiet top bar (case, phase progress, three stats, Help / More / Finish),
 * the monitor bay (X-ray and 3D image wells), the replay bar (only while reviewing a recorded
 * angiogram), the guidance bar (`CoachBar`: the one place that says what to do next) and the
 * dock (`VistControlDeck`). Everything that is not a core control lives in the More panel,
 * a right-hand drawer over the bay.
 *
 * This component owns the simulation loop: the requestAnimationFrame physics loop below runs
 * entirely on refs, so it must stay mounted for the whole procedure.
 */
import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Droplets,
  Pause,
  Play,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type {
  CArmAngles,
  ClinicalCase,
  DeviceId,
  DsaCineFrameMeta,
  FluoroMode,
  IflowAnalysisSummary,
  SafetyWarning,
  SimulationState,
} from '../types/simulation';
import {
  advanceActiveDevice,
  deployOrRetractStentriever,
  infuseIntraArterialVerapamil,
  rotateActiveDeviceTorque,
  setActiveDevice,
  stepSimulationPhysics,
  toggleAspirationMode,
  toggleAspirationPump,
  toggleBgcBalloon,
  toggleStentPushFluff,
  type SimulationInputs,
} from '../engine/catheterPhysics';
import type { CathLabAudioController } from '../engine/cathLabAudio';
import { FINE_CONTROL_SCALE, computeCoach, gentleZones } from '../engine/coach';
import { captureRoadmapMask } from '../engine/hemodynamics';
import { computeOptimalWorkingAngle, computePreOpAnatomySummary } from '../engine/preOpPlanner';
import { accumulateSkinDose } from '../engine/skinDoseTracker';
import {
  stepAutopilotThrombectomy,
  triggerComplicationDrill,
} from '../engine/thrombectomyEngine';
import type { DiyRigPacket } from '../engine/webSerialRig';
import { PROCEDURE_PHASES, caseDisplayName, formatClock } from '../data/glossary';
import { usePrefs } from '../state/prefs';
import { CoachBar } from './CoachBar';
import { DynaCtModal } from './DynaCtModal';
import { FluoroscopyViewport } from './FluoroscopyViewport';
import { MorePanel, type DsaToolsPatch } from './MorePanel';
import { VascularTwin3D } from './VascularTwin3D';
import { VistControlDeck } from './VistControlDeck';
import type {
  CoachActionId,
  CoachState,
  MoreTab,
  SuiteLayout,
  SystemInfo,
  UsbRigInfo,
} from './procedureTypes';
import { Button, Chip, IconButton, cx } from './ui';

export interface AngioSuiteProps {
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  onSimStateChange: (next: SimulationState) => void;
  onResetCase: () => void;
  /** Opens Results. */
  onOpenDebrief: () => void;
  onOpenHelp?: () => void;
  /** Back to the Cases screen (also closes Results). */
  onExitToCases: () => void;
  /** Start the demo as soon as the screen opens ("Watch demo" on the Cases screen). */
  startWithDemo?: boolean;
  /** Freeze the simulation and its clock (while Results is open on top of this screen). */
  paused?: boolean;
  audioEnabled: boolean;
  onToggleAudio: () => void;
  usbRig?: UsbRigInfo;
  systemInfo?: SystemInfo;
  rigPacketListenerRef?: React.MutableRefObject<((pkt: DiyRigPacket) => void) | null>;
  audioEngine?: CathLabAudioController | null;
  onToggleExamMode?: () => void;
  onTimelineSample?: (simState: SimulationState) => void;
  onDsaKeyframeCaptured?: (kind: 'baseline' | 'control', dataUrl: string) => void;
}

const KEY_TO_DEVICE: Record<string, DeviceId> = {
  '1': 'bgc',
  '2': 'aspiration',
  '3': 'microcatheter',
  '4': 'microwire',
  '5': 'stentriever',
};

/** Monitor grid per layout. `minmax(0, …)` keeps a canvas from forcing its column wider. */
const BAY_GRID: Record<SuiteLayout, string> = {
  'single-3d': 'grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]',
  biplane: 'grid-cols-[minmax(0,1fr)_minmax(0,1fr)]',
  'biplane-3d': 'grid-cols-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,0.8fr)]',
};

/** Plain words for the phases of a recorded angiogram. */
const REPLAY_PHASE_WORD: Record<DsaCineFrameMeta['phase'], string> = {
  mask: 'before contrast',
  arterial: 'arterial',
  capillary: 'capillary',
  venous: 'venous',
};

/** Colours of the two measuring points on the colour flow map (the X-ray draws the same rings). */
const ROI_COLOR = { roi1: '#f5b544', roi2: '#7cb8f2' } as const;

export const AngioSuite: React.FC<AngioSuiteProps> = ({
  clinicalCase,
  simState,
  onSimStateChange,
  onResetCase,
  onOpenDebrief,
  onOpenHelp,
  onExitToCases,
  startWithDemo,
  paused = false,
  audioEnabled,
  onToggleAudio,
  usbRig,
  systemInfo,
  rigPacketListenerRef,
  audioEngine,
  onToggleExamMode,
  onTimelineSample,
  onDsaKeyframeCaptured,
}) => {
  const [prefs, updatePrefs] = usePrefs();
  const [moreOpen, setMoreOpen] = useState<boolean>(false);
  const [moreTab, setMoreTab] = useState<MoreTab>('view');
  const [dynaCtOpen, setDynaCtOpen] = useState<boolean>(false);
  const [contrastRateMlPerSec, setContrastRateMlPerSec] = useState<number>(5);

  const spinRef = useRef<{
    mode: '3dra' | 'dynact';
    elapsedSec: number;
    durationSec: number;
    startPlaneA: CArmAngles;
    targetAngles?: { laoRaoDeg: number; cranCaudDeg: number; label: string };
  } | null>(null);

  const isExam = Boolean(simState.examMode);

  // Replay of the last recorded angiogram + colour flow map (only offered after an angiogram)
  const [cineRunId, setCineRunId] = useState<number>(0);
  const [cineFrames, setCineFrames] = useState<DsaCineFrameMeta[]>([]);
  const [cineReplayIndex, setCineReplayIndex] = useState<number | null>(null);
  const [cinePlaying, setCinePlaying] = useState<boolean>(false);
  const [iflowActive, setIflowActive] = useState<boolean>(false);
  const [iflowSummary, setIflowSummary] = useState<IflowAnalysisSummary | null>(null);
  const [iflowCardHidden, setIflowCardHidden] = useState<boolean>(false);
  const cineRoadmapGetterRef = useRef<((frameIndex: number) => Record<string, number> | null) | null>(
    null
  );
  const cineReplayIndexRef = useRef<number | null>(null);
  cineReplayIndexRef.current = cineReplayIndex;

  // The newest engine warning / milestone, shown in the guidance bar for 6 seconds
  const [activeAlert, setActiveAlert] = useState<SafetyWarning | null>(null);
  const seenWarningIdsRef = useRef<Set<string>>(new Set());
  const alertTimerRef = useRef<number | null>(null);

  const dismissAlert = useCallback(() => {
    if (alertTimerRef.current !== null) {
      window.clearTimeout(alertTimerRef.current);
      alertTimerRef.current = null;
    }
    setActiveAlert(null);
  }, []);

  // Live simulation refs so rAF runs at silky 60fps without stale closures
  const simStateRef = useRef<SimulationState>(simState);
  simStateRef.current = simState;

  const clinicalCaseRef = useRef<ClinicalCase>(clinicalCase);
  clinicalCaseRef.current = clinicalCase;

  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  const onSimStateChangeRef = useRef(onSimStateChange);
  onSimStateChangeRef.current = onSimStateChange;

  const contrastRateRef = useRef(contrastRateMlPerSec);
  contrastRateRef.current = contrastRateMlPerSec;

  const audioEngineRef = useRef<CathLabAudioController | null>(audioEngine ?? null);
  audioEngineRef.current = audioEngine ?? null;

  const onTimelineSampleRef = useRef(onTimelineSample);
  onTimelineSampleRef.current = onTimelineSample;

  // Live continuous operator inputs (keyboard + tactile deck buttons + optional WebSerial hardware rig)
  const keysRef = useRef<Set<string>>(new Set());
  const deckAdvanceSpeedRef = useRef<number>(0);
  /** What the dock's Advance / Retract control asked for, before any gentle-zone slowing. */
  const deckRawAdvanceRef = useRef<number>(0);
  const deckTorqueSpeedRef = useRef<number>(0);
  const deckInjectingRef = useRef<boolean>(false);
  const deckPedalRef = useRef<boolean>(false);
  const pendingDsaTriggerRef = useRef<boolean>(false);
  const dsaAutoContrastSecRef = useRef<number>(0);
  const prevDsaRunsCountRef = useRef<number>(simState.metrics.dsaRunsCount);

  // WebSerial DIY rig accumulators (integrated cleanly inside rAF without 100 Hz React re-renders)
  const rigWireDeltaRef = useRef<number>(0);
  const rigDegDeltaRef = useRef<number>(0);
  const rigMcDeltaRef = useRef<number>(0);
  const rigInjectSecRef = useRef<number>(0);
  const rigPedalRef = useRef<boolean>(false);
  const rigPrevFlagsRef = useRef<{ dsa: boolean; bgc: boolean; asp: boolean; stent: boolean }>({
    dsa: false,
    bgc: false,
    asp: false,
    stent: false,
  });

  const exitCineReview = useCallback(() => {
    setIflowActive(false);
    setIflowSummary(null);
    setIflowCardHidden(false);
    if (cineReplayIndexRef.current !== null) {
      setCinePlaying(false);
      setCineReplayIndex(null);
    }
  }, []);

  // Reset transient timers and cine buffer when switching cases
  useEffect(() => {
    keysRef.current.clear();
    deckAdvanceSpeedRef.current = 0;
    deckRawAdvanceRef.current = 0;
    deckTorqueSpeedRef.current = 0;
    deckInjectingRef.current = false;
    deckPedalRef.current = false;
    pendingDsaTriggerRef.current = false;
    dsaAutoContrastSecRef.current = 0;
    rigWireDeltaRef.current = 0;
    rigDegDeltaRef.current = 0;
    rigMcDeltaRef.current = 0;
    rigInjectSecRef.current = 0;
    rigPedalRef.current = false;
    prevDsaRunsCountRef.current = 0;
    spinRef.current = null;
    setDynaCtOpen(false);
    setCinePlaying(false);
    setCineReplayIndex(null);
    setCineFrames([]);
    setIflowActive(false);
    setIflowSummary(null);
    setIflowCardHidden(false);
    setCineRunId((id) => id + 1);
    seenWarningIdsRef.current.clear();
    dismissAlert();
  }, [clinicalCase.id, dismissAlert]);

  // Surface new engine safety warnings and milestone notices in the guidance bar
  useEffect(() => {
    const warnings = simState.metrics.warnings;
    if (warnings.length === 0) {
      seenWarningIdsRef.current.clear();
      dismissAlert();
      return;
    }
    const unseen: SafetyWarning[] = [];
    for (const w of warnings) {
      if (!seenWarningIdsRef.current.has(w.id)) {
        seenWarningIdsRef.current.add(w.id);
        unseen.push(w);
      }
    }
    if (unseen.length === 0) return;
    // Prefer highest-severity unseen warning (critical > warning > info), latest first
    const rank = (s: SafetyWarning['severity']) => (s === 'critical' ? 3 : s === 'warning' ? 2 : 1);
    let chosen = unseen[unseen.length - 1];
    for (let i = unseen.length - 2; i >= 0; i--) {
      if (rank(unseen[i].severity) > rank(chosen.severity)) {
        chosen = unseen[i];
      }
    }
    const audio = audioEngineRef.current;
    if (audio) {
      if (chosen.severity === 'critical') {
        audio.playEventCue('critical');
      } else if (
        chosen.severity === 'warning' ||
        chosen.code === 'RIM_LOCKED' ||
        chosen.code === 'OPHTHALMIC_LEDGE' ||
        chosen.code === 'VASOSPASM'
      ) {
        audio.playEventCue('warning');
      } else if (
        chosen.code === 'CLOT_INTEGRATED' ||
        chosen.code === 'CLOT_EXTRACTED' ||
        chosen.code === 'ADAPT_CORKED' ||
        chosen.code === 'PUSH_AND_FLUFF' ||
        chosen.code === 'CYCLIC_ASPIRATION' ||
        chosen.code === 'VERAPAMIL_INFUSED' ||
        chosen.code === 'VASOSPASM_RESOLVED' ||
        chosen.code === 'PERFORATION_SEALED' ||
        chosen.code === 'THREE_DRA_COMPLETE'
      ) {
        audio.playEventCue('milestone');
      }
    }
    if (alertTimerRef.current !== null) {
      window.clearTimeout(alertTimerRef.current);
    }
    setActiveAlert(chosen);
    alertTimerRef.current = window.setTimeout(() => {
      alertTimerRef.current = null;
      setActiveAlert(null);
    }, 6000);
  }, [simState.metrics.warnings, dismissAlert]);

  // Cleanup auto-dismiss timer on unmount
  useEffect(() => {
    return () => {
      if (alertTimerRef.current !== null) {
        window.clearTimeout(alertTimerRef.current);
      }
    };
  }, []);

  // Smooth 6 fps cine playback interval while playing
  useEffect(() => {
    if (cineReplayIndex === null || !cinePlaying || cineFrames.length === 0) return;
    const total = cineFrames.length;
    const timer = window.setInterval(() => {
      setCineReplayIndex((cur) => (cur === null ? null : (cur + 1) % total));
    }, 167);
    return () => window.clearInterval(timer);
  }, [cineReplayIndex, cinePlaying, cineFrames.length]);

  // Helper to apply an immediate discrete mutation to simState
  const mutateState = useCallback(
    (updater: (prev: SimulationState) => SimulationState, disableAutopilot = false) => {
      let base = simStateRef.current;
      if (disableAutopilot && base.autopilotActive) {
        base = { ...base, autopilotActive: false, autopilotPhase: 'Manual Control' };
      }
      const next = updater(base);
      simStateRef.current = next;
      onSimStateChangeRef.current(next);
    },
    []
  );

  // Discrete control handlers
  const handleSelectDevice = useCallback(
    (deviceId: DeviceId) => {
      mutateState((s) => setActiveDevice(s, deviceId), true);
    },
    [mutateState]
  );

  const handleToggleBgcBalloon = useCallback(() => {
    mutateState((s) => toggleBgcBalloon(s), true);
  }, [mutateState]);

  const handleToggleAspirationPump = useCallback(() => {
    mutateState((s) => toggleAspirationPump(s), true);
  }, [mutateState]);

  const handleToggleAspirationMode = useCallback(() => {
    mutateState((s) => toggleAspirationMode(s), true);
  }, [mutateState]);

  const handleDeployStentriever = useCallback(
    (targetDeploy: number) => {
      mutateState(
        (s) => deployOrRetractStentriever(s, clinicalCaseRef.current.graph, targetDeploy),
        true
      );
    },
    [mutateState]
  );

  const handleTogglePushFluff = useCallback(() => {
    mutateState((s) => toggleStentPushFluff(s), true);
  }, [mutateState]);

  const handleInfuseVerapamil = useCallback(() => {
    mutateState((s) => infuseIntraArterialVerapamil(s).state, true);
  }, [mutateState]);

  const handleTriggerDrill = useCallback(
    (kind: 'vasospasm' | 'perforation') => {
      setMoreOpen(false);
      exitCineReview();
      mutateState((s) => triggerComplicationDrill(s, clinicalCaseRef.current.graph, kind), true);
    },
    [exitCineReview, mutateState]
  );

  const handleStart3draSpin = useCallback(() => {
    if (spinRef.current !== null) return;
    setMoreOpen(false);
    exitCineReview();
    const cur = simStateRef.current;
    const targetAngles = computeOptimalWorkingAngle(clinicalCaseRef.current.graph, cur.thrombus);
    spinRef.current = {
      mode: '3dra',
      elapsedSec: 0,
      durationSec: 2.6,
      startPlaneA: { ...cur.planeA },
      targetAngles,
    };
    mutateState(
      (s) => ({
        ...s,
        dynaCt: {
          spinMode: '3dra',
          spinProgress: 0,
          completed: Boolean(s.dynaCt?.completed),
        },
      }),
      true
    );
  }, [exitCineReview, mutateState]);

  const handleStartDynaCtSpin = useCallback(() => {
    if (spinRef.current !== null) return;
    setMoreOpen(false);
    exitCineReview();
    const cur = simStateRef.current;
    spinRef.current = {
      mode: 'dynact',
      elapsedSec: 0,
      durationSec: 2.4,
      startPlaneA: { ...cur.planeA },
    };
    mutateState(
      (s) => ({
        ...s,
        dynaCt: {
          spinMode: 'dynact',
          spinProgress: 0,
          completed: Boolean(s.dynaCt?.completed),
        },
      }),
      true
    );
  }, [exitCineReview, mutateState]);

  const handleStepAdvanceMm = useCallback(
    (deltaMm: number) => {
      exitCineReview();
      mutateState(
        (s) => advanceActiveDevice(s, clinicalCaseRef.current.graph, deltaMm, 0.15),
        true
      );
    },
    [exitCineReview, mutateState]
  );

  const handleRotateTorqueDelta = useCallback(
    (deltaDeg: number) => {
      mutateState(
        (s) => rotateActiveDeviceTorque(s, clinicalCaseRef.current.graph, deltaDeg),
        true
      );
    },
    [mutateState]
  );

  const handleSetFluoroMode = useCallback(
    (mode: FluoroMode, triggerDsaBurst = false) => {
      exitCineReview();
      if (mode === 'dsa' && triggerDsaBurst) {
        pendingDsaTriggerRef.current = true;
        dsaAutoContrastSecRef.current = 2.6;
      } else if (mode !== 'dsa') {
        dsaAutoContrastSecRef.current = 0;
      }
      mutateState((s) => ({ ...s, fluoroMode: mode }), false);
    },
    [exitCineReview, mutateState]
  );

  const handleCaptureRoadmap = useCallback(() => {
    exitCineReview();
    mutateState(
      (s) => ({
        ...s,
        fluoroMode: 'roadmap',
        contrast: captureRoadmapMask(s.contrast),
      }),
      false
    );
  }, [exitCineReview, mutateState]);

  const handleToggleDsa = useCallback(() => {
    if (simStateRef.current.fluoroMode === 'dsa') {
      handleSetFluoroMode('fluoro', false);
    } else {
      handleSetFluoroMode('dsa', true);
    }
  }, [handleSetFluoroMode]);

  const handleToggleRoadmap = useCallback(() => {
    if (
      simStateRef.current.fluoroMode === 'roadmap' &&
      simStateRef.current.contrast.roadmapCaptured
    ) {
      handleSetFluoroMode('fluoro', false);
    } else {
      handleCaptureRoadmap();
    }
  }, [handleCaptureRoadmap, handleSetFluoroMode]);

  const handleSetDsaTools = useCallback(
    (patch: DsaToolsPatch) => {
      mutateState((s) => ({ ...s, contrast: { ...s.contrast, ...patch } }));
    },
    [mutateState]
  );

  const handleOpenCineReview = useCallback(() => {
    if (cineReplayIndexRef.current !== null) {
      setIflowActive(false);
      setIflowSummary(null);
      setIflowCardHidden(false);
      setCinePlaying(false);
      setCineReplayIndex(null);
      return;
    }
    if (cineFrames.length === 0) return;
    // Land on the peak arterial frame if captured, otherwise frame 0
    const arterialFrames = cineFrames.filter((f) => f.phase === 'arterial');
    const startIdx =
      arterialFrames.length > 0
        ? arterialFrames[Math.floor(arterialFrames.length * 0.6)].index
        : 0;
    setMoreOpen(false);
    setCinePlaying(false);
    setCineReplayIndex(Math.min(cineFrames.length - 1, Math.max(0, startIdx)));
  }, [cineFrames]);

  const handleUseCineFrameAsRoadmap = useCallback(() => {
    const idx = cineReplayIndexRef.current;
    if (idx === null) return;
    const snap = cineRoadmapGetterRef.current?.(idx);
    if (!snap) return;
    mutateState(
      (s) => ({
        ...s,
        fluoroMode: 'roadmap',
        contrast: {
          ...s.contrast,
          roadmapConcentrations: { ...snap },
          roadmapCaptured: true,
        },
      }),
      false
    );
    setCinePlaying(false);
    setCineReplayIndex(null);
  }, [mutateState]);

  const handleResetAll = useCallback(() => {
    spinRef.current = null;
    setDynaCtOpen(false);
    setMoreOpen(false);
    setCinePlaying(false);
    setCineReplayIndex(null);
    setCineFrames([]);
    setIflowActive(false);
    setIflowSummary(null);
    setIflowCardHidden(false);
    setCineRunId((id) => id + 1);
    prevDsaRunsCountRef.current = 0;
    seenWarningIdsRef.current.clear();
    dismissAlert();
    onResetCase();
  }, [dismissAlert, onResetCase]);

  /** Start or stop the demo. The demo never runs in exam mode. */
  const handleToggleAutopilot = useCallback(() => {
    const starting = !simStateRef.current.autopilotActive;
    if (starting && simStateRef.current.examMode) return;
    exitCineReview();
    // Starting from the More panel: get the panel out of the way so the demo can be watched.
    if (starting) setMoreOpen(false);
    mutateState(
      (s) => ({
        ...s,
        autopilotActive: starting,
        autopilotPhase: starting ? 'Starting Autonomous Thrombectomy Demo...' : 'Manual Control',
      }),
      false
    );
  }, [exitCineReview, mutateState]);

  // "Watch demo" on the Cases screen: start the demo as soon as the procedure opens.
  // (Sets the flag rather than toggling it, so a repeated effect run cannot switch it off again.)
  useEffect(() => {
    if (!startWithDemo) return;
    const cur = simStateRef.current;
    if (cur.examMode || cur.autopilotActive) return;
    mutateState(
      (s) => ({
        ...s,
        autopilotActive: true,
        autopilotPhase: 'Starting Autonomous Thrombectomy Demo...',
      }),
      false
    );
  }, [startWithDemo, mutateState]);

  /** The executor for the guidance bar's one-click actions: each calls the existing handler. */
  const handleCoachAction = useCallback(
    (id: CoachActionId) => {
      const cur = simStateRef.current;
      if (id.startsWith('select:')) {
        handleSelectDevice(id.slice('select:'.length) as DeviceId);
        return;
      }
      switch (id) {
        case 'run_angiogram':
          // Always starts a fresh run (the X key toggles; this must never switch one off).
          handleSetFluoroMode('dsa', true);
          break;
        case 'capture_roadmap':
          // Always ends with a captured roadmap (the R key toggles it off again).
          handleCaptureRoadmap();
          break;
        case 'deploy_stent':
          handleDeployStentriever(cur.coaxial.stentrieverDeployed > 0.5 ? 0 : 1);
          break;
        case 'start_suction':
          if (!cur.coaxial.aspirationPumpOn) handleToggleAspirationPump();
          break;
        case 'switch_suction_pulsed':
          if ((cur.coaxial.aspirationMode ?? 'static') !== 'cyclic') handleToggleAspirationMode();
          break;
        case 'inflate_balloon':
          if (!cur.coaxial.bgcBalloonInflated) handleToggleBgcBalloon();
          break;
        case 'deflate_balloon':
          if (cur.coaxial.bgcBalloonInflated) handleToggleBgcBalloon();
          break;
        case 'give_verapamil':
          handleInfuseVerapamil();
          break;
        case 'run_ct_check':
          handleStartDynaCtSpin();
          break;
        case 'open_results':
          onOpenDebrief();
          break;
        case 'stop_demo':
          if (cur.autopilotActive) handleToggleAutopilot();
          break;
        default:
          break;
      }
    },
    [
      handleCaptureRoadmap,
      handleDeployStentriever,
      handleInfuseVerapamil,
      handleSelectDevice,
      handleSetFluoroMode,
      handleStartDynaCtSpin,
      handleToggleAspirationMode,
      handleToggleAspirationPump,
      handleToggleBgcBalloon,
      handleToggleAutopilot,
      onOpenDebrief,
    ]
  );

  // Register optional Chrome WebSerial DIY Hardware Rig packet handler
  useEffect(() => {
    if (!rigPacketListenerRef) return;
    rigPacketListenerRef.current = (pkt: DiyRigPacket) => {
      if (Number.isFinite(pkt.wire_mm) && Math.abs(pkt.wire_mm) > 0.001) {
        rigWireDeltaRef.current += Math.max(-12, Math.min(12, pkt.wire_mm));
      }
      if (Number.isFinite(pkt.deg) && Math.abs(pkt.deg) > 0.05) {
        rigDegDeltaRef.current += Math.max(-45, Math.min(45, pkt.deg));
      }
      if (Number.isFinite(pkt.mc_mm) && Math.abs(pkt.mc_mm) > 0.001) {
        rigMcDeltaRef.current += Math.max(-12, Math.min(12, pkt.mc_mm));
      }
      if (Number.isFinite(pkt.syr_ml) && pkt.syr_ml > 0.01) {
        rigInjectSecRef.current = 0.22;
      }
      rigPedalRef.current = Boolean(pkt.fluoro);

      const prev = rigPrevFlagsRef.current;
      if (pkt.dsa && !prev.dsa) {
        handleSetFluoroMode('dsa', true);
      }
      if (pkt.bgc && !prev.bgc) {
        handleToggleBgcBalloon();
      }
      if (pkt.asp && !prev.asp) {
        handleToggleAspirationPump();
      }
      if (pkt.stent && !prev.stent) {
        const deployed = simStateRef.current.coaxial.stentrieverDeployed;
        handleDeployStentriever(deployed > 0.5 ? 0 : 1);
      }
      rigPrevFlagsRef.current = {
        dsa: Boolean(pkt.dsa),
        bgc: Boolean(pkt.bgc),
        asp: Boolean(pkt.asp),
        stent: Boolean(pkt.stent),
      };
    };
    return () => {
      rigPacketListenerRef.current = null;
      rigPedalRef.current = false;
    };
  }, [
    rigPacketListenerRef,
    handleDeployStentriever,
    handleSetFluoroMode,
    handleToggleAspirationPump,
    handleToggleBgcBalloon,
  ]);

  // Global keyboard shortcuts (help, ? and H, belongs to App)
  useEffect(() => {
    const isTypingElement = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTypingElement(e.target)) return;
      const keyLower = e.key.toLowerCase();

      // Prevent browser scrolling on Space / Arrows
      if (
        e.code === 'Space' ||
        e.key === 'ArrowUp' ||
        e.key === 'ArrowDown' ||
        e.key === 'ArrowLeft' ||
        e.key === 'ArrowRight'
      ) {
        e.preventDefault();
      }

      // Space is the X-ray pedal. A button that still has focus must not be "clicked" by it.
      if (e.code === 'Space' && document.activeElement instanceof HTMLButtonElement) {
        document.activeElement.blur();
      }

      // Space, W, S, X or Esc leave the replay and go back to the live X-ray
      if (
        cineReplayIndexRef.current !== null &&
        (e.code === 'Space' ||
          keyLower === 'w' ||
          keyLower === 's' ||
          e.key === 'ArrowUp' ||
          e.key === 'ArrowDown' ||
          keyLower === 'x' ||
          e.key === 'Escape')
      ) {
        exitCineReview();
        if (e.key === 'Escape') return;
      }

      // Continuous keys
      if (
        keyLower === 'w' ||
        keyLower === 's' ||
        keyLower === 'a' ||
        keyLower === 'd' ||
        keyLower === 'c' ||
        e.code === 'Space' ||
        e.key === 'ArrowUp' ||
        e.key === 'ArrowDown' ||
        e.key === 'ArrowLeft' ||
        e.key === 'ArrowRight' ||
        e.key === 'Shift'
      ) {
        keysRef.current.add(e.code === 'Space' ? 'Space' : keyLower);
        if (
          simStateRef.current.autopilotActive &&
          keyLower !== 'shift' &&
          e.code !== 'Space'
        ) {
          mutateState((s) => ({ ...s, autopilotActive: false, autopilotPhase: 'Manual Takeover' }));
        }
      }

      if (e.repeat) return;

      // Device selection 1-5
      if (KEY_TO_DEVICE[e.key]) {
        handleSelectDevice(KEY_TO_DEVICE[e.key]);
        return;
      }

      // Discrete clinical hotkeys
      if (keyLower === 'r') {
        if (
          simStateRef.current.fluoroMode === 'roadmap' &&
          simStateRef.current.contrast.roadmapCaptured
        ) {
          handleSetFluoroMode('fluoro', false);
        } else {
          handleCaptureRoadmap();
        }
      } else if (keyLower === 'x') {
        if (simStateRef.current.fluoroMode === 'dsa') {
          handleSetFluoroMode('fluoro', false);
        } else {
          handleSetFluoroMode('dsa', true);
        }
      } else if (keyLower === 'b') {
        handleToggleBgcBalloon();
      } else if (keyLower === 'v' && e.shiftKey) {
        handleToggleAspirationMode();
      } else if (keyLower === 'v') {
        handleToggleAspirationPump();
      } else if (keyLower === 'u' && e.shiftKey) {
        handleTogglePushFluff();
      } else if (keyLower === 'u') {
        const deployed = simStateRef.current.coaxial.stentrieverDeployed;
        handleDeployStentriever(deployed > 0.5 ? 0 : 1);
      } else if (keyLower === 'm' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        setMoreOpen((v) => !v);
      } else if (keyLower === 'p' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        handleToggleAutopilot();
      } else if (e.key === 'Escape') {
        setMoreOpen(false);
        exitCineReview();
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      const keyLower = e.key.toLowerCase();
      keysRef.current.delete(e.code === 'Space' ? 'Space' : keyLower);
    };

    const onBlur = () => {
      keysRef.current.clear();
      deckAdvanceSpeedRef.current = 0;
      deckRawAdvanceRef.current = 0;
      deckTorqueSpeedRef.current = 0;
      deckInjectingRef.current = false;
      deckPedalRef.current = false;
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [
    exitCineReview,
    handleCaptureRoadmap,
    handleDeployStentriever,
    handleSelectDevice,
    handleSetFluoroMode,
    handleToggleAspirationMode,
    handleToggleAspirationPump,
    handleToggleAutopilot,
    handleToggleBgcBalloon,
    handleTogglePushFluff,
    mutateState,
  ]);

  // Real-Time requestAnimationFrame Simulation Loop (substepped <=0.05s for 1x wall-clock accuracy)
  useEffect(() => {
    let rafId = 0;
    let lastTimeMs = performance.now();
    let lastReactPushMs = 0;

    const MAX_FRAME_ELAPSED_SEC = 0.25;
    const MAX_SUBSTEP_SEC = 0.05;

    const tick = (nowMs: number) => {
      const elapsedSec = Math.max(0.001, (nowMs - lastTimeMs) / 1000);
      lastTimeMs = nowMs;

      let current = simStateRef.current;
      const graph = clinicalCaseRef.current.graph;

      // Detect external reset (e.g., Retry Case from MetricsModal)
      if (current.metrics.dsaRunsCount === 0 && prevDsaRunsCountRef.current > 0) {
        prevDsaRunsCountRef.current = 0;
        setCinePlaying(false);
        setCineReplayIndex(null);
        setCineFrames([]);
        setIflowActive(false);
        setIflowSummary(null);
        setIflowCardHidden(false);
        setCineRunId((id) => id + 1);
      }

      if (current.running && !pausedRef.current) {
        const clampedTotalSec = Math.min(MAX_FRAME_ELAPSED_SEC, elapsedSec);
        const substeps = Math.max(1, Math.ceil(clampedTotalSec / MAX_SUBSTEP_SEC));
        const subDtSec = clampedTotalSec / substeps;

        let anyDynamicActivity = false;
        let forceImmediatePush = false;
        let freshDsaStarted = false;

        // Apply accumulated WebSerial DIY hardware rig deltas once per frame
        if (
          Math.abs(rigWireDeltaRef.current) > 0.001 ||
          Math.abs(rigMcDeltaRef.current) > 0.001 ||
          Math.abs(rigDegDeltaRef.current) > 0.05
        ) {
          if (current.autopilotActive) {
            current = { ...current, autopilotActive: false, autopilotPhase: 'USB Rig Takeover' };
          }
          if (Math.abs(rigMcDeltaRef.current) > 0.001) {
            const mcDelta = rigMcDeltaRef.current;
            rigMcDeltaRef.current = 0;
            const prevDev = current.coaxial.activeDevice;
            current = setActiveDevice(current, 'microcatheter');
            current = advanceActiveDevice(current, graph, mcDelta, clampedTotalSec);
            if (prevDev !== 'microcatheter' && Math.abs(rigWireDeltaRef.current) > 0.001) {
              current = setActiveDevice(current, prevDev);
            }
            anyDynamicActivity = true;
          }
          if (Math.abs(rigWireDeltaRef.current) > 0.001) {
            const wDelta = rigWireDeltaRef.current;
            rigWireDeltaRef.current = 0;
            current = advanceActiveDevice(current, graph, wDelta, clampedTotalSec);
            anyDynamicActivity = true;
          }
          if (Math.abs(rigDegDeltaRef.current) > 0.05) {
            const degDelta = rigDegDeltaRef.current;
            rigDegDeltaRef.current = 0;
            current = rotateActiveDeviceTorque(current, graph, degDelta);
            anyDynamicActivity = true;
          }
        }

        for (let stepIdx = 0; stepIdx < substeps; stepIdx++) {
          let inputs: SimulationInputs;

          if (current.autopilotActive) {
            const auto = stepAutopilotThrombectomy(current, graph, subDtSec);
            if (auto.statePatch) {
              current = { ...current, ...auto.statePatch };
            }
            inputs = auto.inputs;
            if (inputs.dsaTriggered) {
              freshDsaStarted = true;
              forceImmediatePush = true;
            }
            const finishedAutopilot = auto.done;
            current = {
              ...current,
              autopilotPhase: auto.phaseLabel,
              autopilotActive: finishedAutopilot ? false : current.autopilotActive,
            };
            if (finishedAutopilot) {
              forceImmediatePush = true;
            }
          } else {
            const keys = keysRef.current;
            const fineScale = keys.has('shift') ? 0.36 : 1.0;

            let advanceSpeed = deckAdvanceSpeedRef.current;
            if (keys.has('w') || keys.has('arrowup')) advanceSpeed += 22 * fineScale;
            if (keys.has('s') || keys.has('arrowdown')) advanceSpeed -= 22 * fineScale;

            let torqueSpeed = deckTorqueSpeedRef.current;
            if (keys.has('a') || keys.has('arrowleft')) torqueSpeed -= 150 * fineScale;
            if (keys.has('d') || keys.has('arrowright')) torqueSpeed += 150 * fineScale;

            // DSA auto-contrast burst timer
            let dsaBurstContrast = false;
            if (dsaAutoContrastSecRef.current > 0) {
              dsaAutoContrastSecRef.current = Math.max(
                0,
                dsaAutoContrastSecRef.current - subDtSec
              );
              dsaBurstContrast = true;
            }

            // WebSerial syringe pulse timer
            let rigInjecting = false;
            if (rigInjectSecRef.current > 0) {
              rigInjectSecRef.current = Math.max(0, rigInjectSecRef.current - subDtSec);
              rigInjecting = true;
            }

            const injectingContrast =
              keys.has('c') || deckInjectingRef.current || dsaBurstContrast || rigInjecting;

            // Auto-energize fluoroscopy when moving wire/catheter or injecting contrast so operators never feel stuck,
            // while releasing everything cleanly enters authentic Last Image Hold (LIH).
            const activeManipulation =
              Math.abs(advanceSpeed) > 0.05 ||
              Math.abs(torqueSpeed) > 0.1 ||
              injectingContrast;

            const fluoroPedalDown =
              keys.has('Space') || deckPedalRef.current || rigPedalRef.current || activeManipulation;

            const dsaTriggered = pendingDsaTriggerRef.current;
            if (dsaTriggered) {
              pendingDsaTriggerRef.current = false;
              freshDsaStarted = true;
              forceImmediatePush = true;
            }

            inputs = {
              advanceSpeedMmPerSec: advanceSpeed,
              torqueSpeedDegPerSec: torqueSpeed,
              injectingContrast,
              contrastRateMlPerSec: contrastRateRef.current,
              fluoroPedalDown,
              dsaTriggered,
            };
          }

          current = stepSimulationPhysics(current, graph, subDtSec, inputs);

          if (
            current.autopilotActive ||
            current.fluoroPedalDown ||
            current.contrast.injecting ||
            current.contrast.dsaActive ||
            current.coaxial.aspirationPumpOn ||
            current.coaxial.stentrieverDeployed > 0 ||
            Boolean(current.perforation?.active && !current.perforation.sealed) ||
            Boolean(current.vasospasm?.verapamilActiveSec && current.vasospasm.verapamilActiveSec > 0) ||
            Math.abs(inputs.advanceSpeedMmPerSec) > 0 ||
            Math.abs(inputs.torqueSpeedDegPerSec) > 0
          ) {
            anyDynamicActivity = true;
          }
        }

        // Smooth 200-deg 3DRA working-angle spin & Table-Side DynaCT rotational animation
        const spin = spinRef.current;
        const spinWasActive = spin !== null;
        if (spin) {
          spin.elapsedSec += clampedTotalSec;
          const p = Math.min(1, spin.elapsedSec / spin.durationSec);
          const eased = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
          anyDynamicActivity = true;
          forceImmediatePush = true;

          if (p < 1) {
            const spinLaoRao = -90 + eased * 180;
            const spinCran = spin.startPlaneA.cranCaud * (1 - Math.sin(p * Math.PI) * 0.35);
            current = {
              ...current,
              planeA: {
                ...current.planeA,
                laoRao: spinLaoRao,
                cranCaud: spinCran,
              },
              dynaCt: {
                spinMode: spin.mode,
                spinProgress: p,
                completed: Boolean(current.dynaCt?.completed),
              },
            };
          } else {
            spinRef.current = null;
            if (spin.mode === '3dra' && spin.targetAngles) {
              const target = spin.targetAngles;
              current = {
                ...current,
                planeA: {
                  ...spin.startPlaneA,
                  laoRao: target.laoRaoDeg,
                  cranCaud: target.cranCaudDeg,
                  panX: 0,
                  panY: 0,
                },
                dynaCt: {
                  spinMode: 'idle',
                  spinProgress: 1,
                  completed: Boolean(current.dynaCt?.completed),
                },
              };
              const toast: SafetyWarning = {
                id: `THREE_DRA_COMPLETE_${Math.round(nowMs)}`,
                timestampSec: current.metrics.procedureElapsedSec,
                severity: 'info',
                code: 'THREE_DRA_COMPLETE',
                message: `3DRA complete — Plane A snapped to optimal working view (${target.label}).`,
              };
              if (alertTimerRef.current !== null) {
                window.clearTimeout(alertTimerRef.current);
              }
              setActiveAlert(toast);
              audioEngineRef.current?.playEventCue('milestone');
              alertTimerRef.current = window.setTimeout(() => {
                alertTimerRef.current = null;
                setActiveAlert(null);
              }, 6000);
            } else {
              current = {
                ...current,
                planeA: { ...spin.startPlaneA },
                dynaCt: {
                  spinMode: 'idle',
                  spinProgress: 1,
                  completed: true,
                },
              };
              setDynaCtOpen(true);
            }
          }
        }

        // Accumulate cranial entrance Peak Skin Dose (ALARA CAREguard)
        const nextSkinDose = accumulateSkinDose(
          current.skinDose,
          current.planeA,
          current.planeB,
          clampedTotalSec,
          current.fluoroPedalDown || spinWasActive,
          current.contrast.dsaActive || spinWasActive
        );
        if (nextSkinDose !== current.skinDose) {
          current = { ...current, skinDose: nextSkinDose };
        }

        if (freshDsaStarted || current.metrics.dsaRunsCount > prevDsaRunsCountRef.current) {
          prevDsaRunsCountRef.current = current.metrics.dsaRunsCount;
          setCinePlaying(false);
          setCineReplayIndex(null);
          setCineFrames([]);
          setIflowActive(false);
          setIflowSummary(null);
          setIflowCardHidden(false);
          setCineRunId((id) => id + 1);
        }

        simStateRef.current = current;
        onTimelineSampleRef.current?.(current);

        // Keep ECG micro-strip smooth (~15 Hz) when idle and ~60 Hz when actively manipulating
        const minPushIntervalMs = anyDynamicActivity ? 16 : 66;
        if (forceImmediatePush || nowMs - lastReactPushMs >= minPushIntervalMs) {
          lastReactPushMs = nowMs;
          onSimStateChangeRef.current(current);
        }
      }

      // While paused (Results is open) the X-ray and pump hum fade out with the picture frozen
      const heard = simStateRef.current;
      audioEngineRef.current?.update(
        pausedRef.current
          ? {
              ...heard,
              fluoroPedalDown: false,
              contrast: { ...heard.contrast, dsaActive: false },
              coaxial: { ...heard.coaxial, aspirationPumpOn: false },
            }
          : heard,
        nowMs
      );

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const proctorSteps = simState.metrics.proctorSteps;
  const metrics = simState.metrics;

  const effectiveLayout: SuiteLayout = isExam ? 'biplane' : prefs.layout;

  const canReplayCine = cineFrames.length >= 3 && !simState.autopilotActive;
  const inCineReview = cineReplayIndex !== null && cineFrames.length > 0;
  const clampedCineIdx = inCineReview
    ? Math.min(cineFrames.length - 1, Math.max(0, cineReplayIndex))
    : 0;
  const activeCineFrame = inCineReview ? cineFrames[clampedCineIdx] : null;
  const showIflowCard = inCineReview && iflowActive && iflowSummary !== null && !iflowCardHidden;

  /* ---- The coach: the one "what do I do now" message ---- */
  const recommendedStrategy = useMemo(
    () => computePreOpAnatomySummary(clinicalCase).recommendedStrategy,
    [clinicalCase]
  );
  const coach = useMemo(
    () =>
      computeCoach({
        simState,
        clinicalCase,
        recommendedStrategy,
        replayActive: inCineReview,
        notice: activeAlert,
      }),
    [simState, clinicalCase, recommendedStrategy, inCineReview, activeAlert]
  );
  const coachRef = useRef<CoachState>(coach);
  coachRef.current = coach;

  const handleCoachBarAction = useCallback(
    (id: CoachActionId) => {
      // Acting on a notice answers it: let the next instruction show straight away.
      if (coachRef.current.dismissible) dismissAlert();
      handleCoachAction(id);
    },
    [dismissAlert, handleCoachAction]
  );

  /* ---- On-screen Advance / Retract: slowed where only a gentle move is safe ---- */
  // The dock buttons cannot be combined with Shift, so where the coach says "hold Shift"
  // (pulling a gripped clot, crossing a firm clot) they move at the fine-control speed.
  // Precision controls bring their own speed lever, so nothing is slowed for them.
  const gentle = gentleZones(simState, clinicalCase);
  const slowAdvance = gentle.advance && !prefs.precisionControls;
  const slowRetract = gentle.retract && !prefs.precisionControls;
  const slowRef = useRef({ advance: slowAdvance, retract: slowRetract });
  slowRef.current = { advance: slowAdvance, retract: slowRetract };

  const applyDeckAdvanceSpeed = useCallback((rawSpeed: number) => {
    deckRawAdvanceRef.current = rawSpeed;
    const slow = rawSpeed > 0 ? slowRef.current.advance : rawSpeed < 0 ? slowRef.current.retract : false;
    deckAdvanceSpeedRef.current = slow ? rawSpeed * FINE_CONTROL_SCALE : rawSpeed;
  }, []);

  // A button that is being held follows the zone as the device moves into or out of it.
  useEffect(() => {
    if (deckRawAdvanceRef.current !== 0) applyDeckAdvanceSpeed(deckRawAdvanceRef.current);
  }, [slowAdvance, slowRetract, applyDeckAdvanceSpeed]);

  /* ---- Top bar: always one line. Measure, then show as much as fits. ---- */
  const topBarRef = useRef<HTMLDivElement | null>(null);
  const topLeftRef = useRef<HTMLDivElement | null>(null);
  const topStatsRef = useRef<HTMLDivElement | null>(null);
  const topActionsRef = useRef<HTMLDivElement | null>(null);
  const statsWidthRef = useRef<number>(264);
  const [topFit, setTopFit] = useState<{ phases: PhaseDisplay; stats: boolean }>({
    phases: 'current',
    stats: true,
  });

  const measureTopBar = useCallback(() => {
    const bar = topBarRef.current;
    const left = topLeftRef.current;
    const actions = topActionsRef.current;
    if (!bar || !left || !actions) return;
    const statsEl = topStatsRef.current;
    if (statsEl && statsEl.offsetWidth > 0) statsWidthRef.current = statsEl.offsetWidth;
    const free =
      bar.clientWidth - TOP_BAR_PADDING_PX - left.offsetWidth - actions.offsetWidth - 2 * TOP_BAR_GAP_PX;
    const freeWithStats = free - statsWidthRef.current - TOP_BAR_GAP_PX;
    const phasesFor = (w: number): PhaseDisplay =>
      w >= PHASES_FULL_PX ? 'full' : w >= PHASES_CURRENT_PX ? 'current' : 'dots';
    const next =
      freeWithStats >= PHASES_DOTS_PX
        ? { phases: phasesFor(freeWithStats), stats: true }
        : { phases: phasesFor(free), stats: false };
    setTopFit((prev) => (prev.phases === next.phases && prev.stats === next.stats ? prev : next));
  }, []);

  useLayoutEffect(() => {
    measureTopBar();
    const observer = new ResizeObserver(measureTopBar);
    for (const el of [topBarRef.current, topLeftRef.current, topStatsRef.current, topActionsRef.current]) {
      if (el) observer.observe(el);
    }
    return () => observer.disconnect();
  }, [measureTopBar]);

  const perforation = simState.perforation;
  const bleeding = Boolean(perforation?.active && !perforation.sealed);
  const modeChip = simState.autopilotActive
    ? { tone: 'accent' as const, label: 'Demo', title: 'The demo is performing the procedure. Press any control to take over.' }
    : isExam
      ? { tone: 'warn' as const, label: 'Exam', title: 'Exam mode: no hints. You are scored.' }
      : { tone: 'neutral' as const, label: 'Guided', title: 'Guided mode: the guidance bar shows each next step.' };

  const stats: Array<{ label: string; value: string; title: string }> = [
    { label: 'Time', value: formatClock(metrics.procedureElapsedSec), title: 'Procedure time' },
    { label: 'X-ray', value: formatClock(metrics.fluoroTimeSec), title: 'X-ray time (fluoroscopy time)' },
    {
      label: 'Contrast',
      value: `${Math.round(metrics.contrastUsedMl)} mL`,
      title: 'Contrast used (iodinated contrast volume)',
    },
  ];

  const stepReplay = (delta: number) => {
    setCinePlaying(false);
    setCineReplayIndex((i) =>
      i === null ? 0 : (i + delta + cineFrames.length) % Math.max(1, cineFrames.length)
    );
  };

  return (
    <div className="relative flex h-full min-h-0 flex-1 flex-col overflow-hidden bg-canvas">
      {/* ------------------------------------------------------------------ */}
      {/* 1 · Top bar                                                         */}
      {/* ------------------------------------------------------------------ */}
      <header
        ref={topBarRef}
        className="flex h-[52px] shrink-0 select-none items-center gap-4 px-3"
        // Buttons here never keep keyboard focus after a click: Space and Enter belong to the simulator.
        onMouseDown={(e) => e.preventDefault()}
      >
        <div ref={topLeftRef} className="flex shrink-0 items-center gap-2">
          <Button
            variant="ghost"
            className="!px-2.5"
            icon={<ArrowLeft className="h-4 w-4" aria-hidden="true" />}
            onClick={onExitToCases}
            title="Back to the list of cases"
          >
            Cases
          </Button>
          <span
            className="ml-1 max-w-[280px] truncate text-14 font-medium text-ink-1"
            title={clinicalCase.occlusionLabel}
          >
            {caseDisplayName(clinicalCase.occlusionLabel)}
          </span>
          <span className="whitespace-nowrap text-13 text-ink-3">
            {clinicalCase.patientAge} {clinicalCase.patientSex}
          </span>
          <Chip tone={modeChip.tone} title={modeChip.title} className="ml-1">
            {modeChip.label}
          </Chip>
        </div>

        <div className="flex min-w-0 flex-1 items-center justify-center">
          {isExam ? null : <PhaseProgress coach={coach} display={topFit.phases} />}
        </div>

        <div
          ref={topStatsRef}
          className={cx('shrink-0 items-center gap-4 text-12', topFit.stats ? 'flex' : 'hidden')}
        >
          {stats.map((stat) => (
            <span key={stat.label} className="whitespace-nowrap text-ink-3" title={stat.title}>
              {stat.label} <span className="ml-1 font-medium text-ink-1">{stat.value}</span>
            </span>
          ))}
        </div>

        <div ref={topActionsRef} className="flex shrink-0 items-center gap-1">
          {bleeding && perforation ? (
            <Chip
              tone="danger"
              className="nv-alarm mr-2"
              icon={<Droplets className="h-3.5 w-3.5" aria-hidden="true" />}
              title="The artery is punctured. ICP is the pressure inside the skull, in mmHg."
            >
              Bleeding · ICP {Math.round(perforation.icpMmHg)}
            </Chip>
          ) : null}
          <IconButton
            label={audioEnabled ? 'Sound is on. Click to mute.' : 'Sound is off. Click to turn it on.'}
            aria-pressed={audioEnabled}
            onClick={onToggleAudio}
          >
            {audioEnabled ? (
              <Volume2 className="h-4 w-4" aria-hidden="true" />
            ) : (
              <VolumeX className="h-4 w-4" aria-hidden="true" />
            )}
          </IconButton>
          <Button variant="ghost" onClick={() => onOpenHelp?.()} title="Controls and shortcuts (?)">
            Help
          </Button>
          <Button
            variant={moreOpen ? 'on' : 'ghost'}
            aria-expanded={moreOpen}
            onClick={() => setMoreOpen((v) => !v)}
            title="View, imaging, training and settings (M)"
          >
            More
          </Button>
          <Button
            className="ml-1"
            onClick={onOpenDebrief}
            title="End the procedure and see your results"
          >
            Finish
          </Button>
        </div>
      </header>

      {/* ------------------------------------------------------------------ */}
      {/* 2 · Monitor bay (+ the More drawer and the colour-flow chart)       */}
      {/* ------------------------------------------------------------------ */}
      <div className="relative min-h-0 flex-1 px-2">
        <div className={cx('grid h-full min-h-0 gap-2', BAY_GRID[effectiveLayout])}>
          {/* Frontal is always mounted: it owns the recorded angiogram frames. */}
          <div className="nv-well min-h-0 min-w-0">
            <FluoroscopyViewport
              planeLabel="PLANE A — FRONTAL"
              clinicalCase={clinicalCase}
              simState={simState}
              angles={simState.planeA}
              onChangeAngles={(next) => mutateState((s) => ({ ...s, planeA: next }))}
              compact={effectiveLayout !== 'biplane'}
              detailedHud={prefs.detailedHud}
              cineRunId={cineRunId}
              cineReplayIndex={cineReplayIndex}
              onCineFramesChange={setCineFrames}
              cineRoadmapGetterRef={cineRoadmapGetterRef}
              iflowActive={inCineReview && iflowActive}
              onIflowSummaryChange={setIflowSummary}
              onDsaKeyframeCaptured={onDsaKeyframeCaptured}
            />
          </div>

          {effectiveLayout !== 'single-3d' && (
            <div className="nv-well min-h-0 min-w-0">
              <FluoroscopyViewport
                planeLabel="PLANE B — LATERAL"
                clinicalCase={clinicalCase}
                simState={simState}
                angles={simState.planeB}
                onChangeAngles={(next) => mutateState((s) => ({ ...s, planeB: next }))}
                compact={effectiveLayout !== 'biplane'}
                detailedHud={prefs.detailedHud}
                cineRunId={cineRunId}
                cineReplayIndex={cineReplayIndex}
                iflowActive={inCineReview && iflowActive}
              />
            </div>
          )}

          {effectiveLayout !== 'biplane' && (
            <div className="nv-well min-h-0 min-w-0">
              <VascularTwin3D
                clinicalCase={clinicalCase}
                simState={simState}
                showCArmRays={prefs.showCArmBeams}
                showFlow={prefs.showFlow}
                className="h-full w-full"
              />
            </div>
          )}
        </div>

        {showIflowCard && iflowSummary ? (
          <FlowChartCard summary={iflowSummary} onHide={() => setIflowCardHidden(true)} />
        ) : null}

        {/* 6 · More: the one level-2 place, a drawer over the bay */}
        {moreOpen && (
          <div className="absolute bottom-2 right-2 top-2 z-30 w-[380px] max-w-[94vw]">
            <MorePanel
              clinicalCase={clinicalCase}
              simState={simState}
              showCArmRays={prefs.showCArmBeams}
              contrastRateMlPerSec={contrastRateMlPerSec}
              onToggleCArmRays={() => updatePrefs({ showCArmBeams: !prefs.showCArmBeams })}
              onChangeContrastRate={setContrastRateMlPerSec}
              onChangeContrastSource={(source) =>
                mutateState((s) => ({ ...s, contrast: { ...s.contrast, sourceDevice: source } }))
              }
              onUpdatePlaneA={(planeA) => mutateState((s) => ({ ...s, planeA }))}
              onUpdatePlaneB={(planeB) => mutateState((s) => ({ ...s, planeB }))}
              onApplyPreset={(planeA: CArmAngles, planeB?: CArmAngles) =>
                mutateState((s) => ({ ...s, planeA, planeB: planeB ?? s.planeB }))
              }
              onToggle3DOverlay={() =>
                mutateState((s) => ({
                  ...s,
                  show3DOverlayOnFluoro: s.examMode ? false : !s.show3DOverlayOnFluoro,
                }))
              }
              onToggleVesselLabels={() =>
                mutateState((s) => ({ ...s, showVesselLabels: !s.showVesselLabels }))
              }
              onSetDsaTools={handleSetDsaTools}
              onStart3draSpin={handleStart3draSpin}
              onStartDynaCtSpin={handleStartDynaCtSpin}
              onTriggerDrill={handleTriggerDrill}
              onResetCase={handleResetAll}
              onClose={() => setMoreOpen(false)}
              tab={moreTab}
              onChangeTab={setMoreTab}
              layout={prefs.layout}
              onChangeLayout={(layout) => updatePrefs({ layout })}
              showFlow={prefs.showFlow}
              onToggleFlow={() => updatePrefs({ showFlow: !prefs.showFlow })}
              detailedHud={prefs.detailedHud}
              onToggleDetailedHud={() => updatePrefs({ detailedHud: !prefs.detailedHud })}
              precision={prefs.precisionControls}
              onTogglePrecision={() => updatePrefs({ precisionControls: !prefs.precisionControls })}
              autopilotActive={Boolean(simState.autopilotActive)}
              onToggleAutopilot={handleToggleAutopilot}
              examMode={isExam}
              onToggleExamMode={onToggleExamMode}
              proctorSteps={proctorSteps}
              canReplay={canReplayCine}
              onReplay={handleOpenCineReview}
              audioEnabled={audioEnabled}
              onToggleAudio={onToggleAudio}
              onOpenHelp={() => onOpenHelp?.()}
              usbRig={usbRig}
              systemInfo={systemInfo}
            />
          </div>
        )}
      </div>

      {/* ------------------------------------------------------------------ */}
      {/* 3 · Replay bar (only while reviewing a recorded angiogram)          */}
      {/* ------------------------------------------------------------------ */}
      {inCineReview && activeCineFrame && (
        <section
          aria-label="Replay"
          className="nv-card nv-rise mx-2 mt-2 flex h-[44px] shrink-0 select-none items-center gap-3 px-2"
          onMouseDown={(e) => {
            // Buttons never keep focus (the scrubber must, or it could not be dragged).
            if (!(e.target instanceof HTMLInputElement)) e.preventDefault();
          }}
        >
          <div className="flex shrink-0 items-center gap-1">
            <IconButton
              size="sm"
              variant={cinePlaying ? 'on' : 'secondary'}
              label={cinePlaying ? 'Pause the replay' : 'Play the replay'}
              onClick={() => setCinePlaying((p) => !p)}
            >
              {cinePlaying ? (
                <Pause className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </IconButton>
            <IconButton size="sm" label="Previous frame" onClick={() => stepReplay(-1)}>
              <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
            </IconButton>
            <IconButton size="sm" label="Next frame" onClick={() => stepReplay(1)}>
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            </IconButton>
          </div>

          <span className="min-w-[204px] shrink-0 whitespace-nowrap text-13 text-ink-2">
            Frame <span className="font-medium text-ink-1">{clampedCineIdx + 1}</span> of{' '}
            {cineFrames.length} · {activeCineFrame.elapsedSec.toFixed(1)} s ·{' '}
            {REPLAY_PHASE_WORD[activeCineFrame.phase]}
          </span>

          <input
            type="range"
            className="nv-slider min-w-[120px] flex-1"
            min={0}
            max={Math.max(0, cineFrames.length - 1)}
            step={1}
            value={clampedCineIdx}
            onChange={(e) => {
              setCinePlaying(false);
              setCineReplayIndex(Number(e.target.value));
            }}
            // Let go of the keyboard afterwards, so W / S / Space reach the simulator again.
            onPointerUp={(e) => e.currentTarget.blur()}
            aria-label="Replay position"
          />

          <div className="flex shrink-0 items-center gap-2">
            <Button
              size="sm"
              variant={iflowActive ? 'on' : 'secondary'}
              aria-pressed={iflowActive}
              disabled={cineFrames.length < 4}
              onClick={() => {
                setIflowActive((prev) => {
                  const next = !prev;
                  if (next) setIflowCardHidden(false);
                  else setIflowSummary(null);
                  return next;
                });
              }}
              title={
                cineFrames.length >= 4
                  ? 'Colours each artery by how long the contrast took to arrive (parametric time-to-peak map, iFlow)'
                  : 'Needs at least 4 recorded frames'
              }
            >
              Colour flow map
            </Button>
            <Button
              size="sm"
              disabled={!activeCineFrame.hasRoadmapSnapshot}
              onClick={handleUseCineFrameAsRoadmap}
              title={
                activeCineFrame.hasRoadmapSnapshot
                  ? 'Keep the arteries of this frame on the live X-ray as the roadmap'
                  : 'Move to a frame where the arteries are filled with contrast'
              }
            >
              Use as roadmap
            </Button>
            <Button size="sm" variant="primary" shortcut="Esc" onClick={exitCineReview}>
              Back to live
            </Button>
          </div>
        </section>
      )}

      {/* ------------------------------------------------------------------ */}
      {/* 4 · Guidance bar                                                    */}
      {/* ------------------------------------------------------------------ */}
      <CoachBar
        className="mx-2 mt-2"
        coach={coach}
        onAction={handleCoachBarAction}
        onDismiss={dismissAlert}
      />

      {/* ------------------------------------------------------------------ */}
      {/* 5 · Dock                                                            */}
      {/* ------------------------------------------------------------------ */}
      <div className="h-[148px] shrink-0 p-2">
        <VistControlDeck
          clinicalCase={clinicalCase}
          simState={simState}
          highlight={coach.highlight}
          precision={prefs.precisionControls}
          canReplay={canReplayCine}
          onReplay={handleOpenCineReview}
          replayActive={inCineReview}
          onSelectDevice={handleSelectDevice}
          onSetManualAdvanceSpeed={(speed) => {
            if (Math.abs(speed) > 0) {
              exitCineReview();
              if (simStateRef.current.autopilotActive) {
                mutateState((s) => ({
                  ...s,
                  autopilotActive: false,
                  autopilotPhase: 'Manual Takeover',
                }));
              }
            }
            applyDeckAdvanceSpeed(speed);
          }}
          onStepAdvanceMm={handleStepAdvanceMm}
          onSetManualTorqueSpeed={(degPerSec) => {
            if (Math.abs(degPerSec) > 0 && simStateRef.current.autopilotActive) {
              mutateState((s) => ({ ...s, autopilotActive: false, autopilotPhase: 'Manual Takeover' }));
            }
            deckTorqueSpeedRef.current = degPerSec;
          }}
          onRotateTorqueDelta={handleRotateTorqueDelta}
          onSetInjectingContrast={(injecting) => {
            if (injecting) exitCineReview();
            deckInjectingRef.current = injecting;
          }}
          onPedalChange={(down) => {
            if (down) exitCineReview();
            deckPedalRef.current = down;
          }}
          onToggleDsa={handleToggleDsa}
          onToggleRoadmap={handleToggleRoadmap}
          onToggleBgcBalloon={handleToggleBgcBalloon}
          onToggleAspirationPump={handleToggleAspirationPump}
          onToggleAspirationMode={handleToggleAspirationMode}
          onDeployStentriever={handleDeployStentriever}
          onTogglePushFluff={handleTogglePushFluff}
        />
      </div>

      {/* CT check for bleeding (opens by itself when the CT spin finishes) */}
      <DynaCtModal
        open={dynaCtOpen}
        clinicalCase={clinicalCase}
        perforation={simState.perforation}
        wallTraumaEvents={simState.metrics.wallTraumaEvents}
        contrastUsedMl={simState.metrics.contrastUsedMl}
        onClose={() => setDynaCtOpen(false)}
      />
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* Top-bar phase progress                                                      */
/* -------------------------------------------------------------------------- */

/** How much of the phase progress fits: every label, only the current one, or just the dots. */
type PhaseDisplay = 'full' | 'current' | 'dots';

/** Horizontal padding of the top bar and the gap between its groups (px-3, gap-4). */
const TOP_BAR_PADDING_PX = 24;
const TOP_BAR_GAP_PX = 16;
/** Room the phase progress needs in each display mode (measured, with a little slack). */
const PHASES_FULL_PX = 518;
const PHASES_CURRENT_PX = 284;
const PHASES_DOTS_PX = 232;

/** Five numbered dots joined by short lines. Read-only: it shows progress, it is not navigation. */
function PhaseProgress({ coach, display }: { coach: CoachState; display: PhaseDisplay }) {
  const allDone = coach.phaseDone.length > 0 && coach.phaseDone.every(Boolean);
  return (
    <ol aria-label="Procedure progress" className="flex items-center text-13">
      {PROCEDURE_PHASES.map((phase, i) => {
        const done = Boolean(coach.phaseDone[i]);
        const current = !allDone && !done && i === coach.phaseIndex;
        const showLabel = display === 'full' || (display === 'current' && current);
        const status = done ? 'done' : current ? 'now' : 'to do';
        return (
          <li
            key={phase.label}
            className="flex items-center"
            aria-current={current ? 'step' : undefined}
            title={`${i + 1}. ${phase.label}: ${status}`}
          >
            {i > 0 ? (
              <span
                aria-hidden="true"
                className={cx('mx-2 h-px w-4', coach.phaseDone[i - 1] ? 'bg-line-strong' : 'bg-line')}
              />
            ) : null}
            <span
              aria-hidden="true"
              className={cx(
                'flex h-[20px] w-[20px] shrink-0 items-center justify-center rounded-full text-12 font-medium',
                done
                  ? 'bg-surface-3 text-accent'
                  : current
                    ? 'border-[1.5px] border-accent text-accent'
                    : 'border-[1.5px] border-line-strong text-ink-3'
              )}
            >
              {done ? <Check className="h-3 w-3" strokeWidth={3} /> : i + 1}
            </span>
            <span
              className={cx(
                'whitespace-nowrap',
                showLabel ? 'ml-1.5' : 'sr-only',
                done ? 'text-ink-2' : current ? 'font-medium text-ink-1' : 'text-ink-3'
              )}
            >
              {phase.label}
              <span className="sr-only"> ({status})</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}

/* -------------------------------------------------------------------------- */
/* Colour flow map: time-density chart                                         */
/* -------------------------------------------------------------------------- */

/**
 * How the contrast arrives at two points on the frontal X-ray over the recorded angiogram
 * (time-density curves). Point 2 peaking much later than point 1 means slow flow in between.
 */
function FlowChartCard({ summary, onHide }: { summary: IflowAnalysisSummary; onHide: () => void }) {
  const W = 256;
  const H = 104;
  const padL = 24;
  const padR = 8;
  const padT = 8;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxT = Math.max(0.5, summary.maxTimeSec);
  const xOf = (t: number) => padL + Math.max(0, Math.min(1, t / maxT)) * plotW;
  const yOf = (v: number) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;
  const toPath = (pts: Array<{ t: number; v: number }>) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.t).toFixed(1)},${yOf(p.v).toFixed(1)}`).join(' ');

  const delay = summary.cctSec;
  const delayed = delay > 4.5;
  const axisText = {
    fill: '#8c8c85',
    fontSize: 11,
    fontFamily: "'Geist Variable', system-ui, sans-serif",
  } as const;
  const curves = [
    { roi: summary.roi1, color: ROI_COLOR.roi1, name: 'Point 1' },
    { roi: summary.roi2, color: ROI_COLOR.roi2, name: 'Point 2' },
  ];

  return (
    <div
      className="nv-popover nv-rise absolute bottom-12 right-4 z-20 w-[288px] select-none p-4"
      onMouseDown={(e) => e.preventDefault()}
    >
      <div className="flex items-center justify-between gap-2">
        <span
          className="text-13 font-medium text-ink-1"
          title="Time-density curves: how much contrast is at each point over time"
        >
          Contrast arrival
        </span>
        <IconButton size="sm" label="Hide the chart (the colour flow map stays on)" onClick={onHide}>
          <X className="h-3.5 w-3.5" aria-hidden="true" />
        </IconButton>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 block w-full" role="img" aria-label="Contrast over time at the two points">
        <line x1={padL} y1={padT + plotH * 0.5} x2={padL + plotW} y2={padT + plotH * 0.5} stroke="#2e2e2b" strokeDasharray="2 3" strokeWidth="1" />
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#3e3e3a" strokeWidth="1" />
        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#3e3e3a" strokeWidth="1" />
        <text x={padL - 5} y={padT + 9} textAnchor="end" {...axisText}>
          1
        </text>
        <text x={padL - 5} y={padT + plotH + 1} textAnchor="end" {...axisText}>
          0
        </text>
        <text x={padL} y={H - 4} textAnchor="start" {...axisText}>
          0 s
        </text>
        <text x={padL + plotW * 0.5} y={H - 4} textAnchor="middle" {...axisText}>
          {(maxT * 0.5).toFixed(1)} s
        </text>
        <text x={padL + plotW} y={H - 4} textAnchor="end" {...axisText}>
          {maxT.toFixed(1)} s
        </text>
        {curves.map(({ roi, color }) => (
          <g key={roi.id}>
            {roi.samples.length >= 2 ? (
              <path d={toPath(roi.samples)} fill="none" stroke={color} strokeWidth="1.75" strokeLinejoin="round" />
            ) : null}
            <line
              x1={xOf(roi.ttpSec)}
              y1={yOf(roi.peakDensity)}
              x2={xOf(roi.ttpSec)}
              y2={padT + plotH}
              stroke={color}
              strokeOpacity="0.45"
              strokeDasharray="2 2"
              strokeWidth="1"
            />
            <circle cx={xOf(roi.ttpSec)} cy={yOf(roi.peakDensity)} r="2.6" fill={color} />
          </g>
        ))}
      </svg>

      <div className="mt-2 flex items-center justify-between gap-2 text-12 text-ink-2">
        {curves.map(({ roi, color, name }) => (
          <span key={roi.id} className="inline-flex items-center gap-1.5 whitespace-nowrap" title={`${roi.label}: contrast peaks after ${roi.ttpSec.toFixed(1)} s (time to peak)`}>
            <span aria-hidden="true" className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: color }} />
            {name} <span className="font-medium text-ink-1">{roi.ttpSec.toFixed(1)} s</span>
          </span>
        ))}
        <Chip
          tone={delayed ? 'warn' : 'accent'}
          title="How much later the contrast peaks at point 2 than at point 1 (cerebral circulation time). Over 4.5 s is slow."
        >
          {delayed ? 'Slow' : 'Delay'} {delay < 0 ? '−' : ''}
          {Math.abs(delay).toFixed(1)} s
        </Chip>
      </div>

      <p className="mt-2 text-12 text-ink-3">Click the frontal X-ray to move the two points.</p>
    </div>
  );
}
