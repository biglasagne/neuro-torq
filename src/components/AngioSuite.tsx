import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Bot,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  EyeOff,
  Film,
  Info,
  Keyboard,
  ListChecks,
  Pause,
  Play,
  Route,
  ShieldAlert,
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
import { captureRoadmapMask } from '../engine/hemodynamics';
import { computeOptimalWorkingAngle } from '../engine/preOpPlanner';
import { accumulateSkinDose } from '../engine/skinDoseTracker';
import {
  stepAutopilotThrombectomy,
  triggerComplicationDrill,
} from '../engine/thrombectomyEngine';
import type { DiyRigPacket } from '../engine/webSerialRig';
import { FluoroscopyViewport } from './FluoroscopyViewport';
import { VascularTwin3D } from './VascularTwin3D';
import { VistControlDeck } from './VistControlDeck';
import { CArmPanel, type DsaToolsPatch } from './CArmPanel';
import { DynaCtModal } from './DynaCtModal';

export type MonitorLayout = 'biplane' | 'biplane-3d' | 'single-3d';

export interface AngioSuiteProps {
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  onSimStateChange: (next: SimulationState) => void;
  onResetCase: () => void;
  onOpenDebrief: () => void;
  onOpenHelp?: () => void;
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

const CINE_PHASE_COLOR: Record<DsaCineFrameMeta['phase'], string> = {
  mask: '#475569',
  arterial: '#5299d3',
  capillary: '#648ba8',
  venous: '#6f7fbf',
};

export const AngioSuite: React.FC<AngioSuiteProps> = ({
  clinicalCase,
  simState,
  onSimStateChange,
  onResetCase,
  onOpenDebrief,
  onOpenHelp,
  rigPacketListenerRef,
  audioEngine,
  onToggleExamMode,
  onTimelineSample,
  onDsaKeyframeCaptured,
}) => {
  const [layout, setLayout] = useState<MonitorLayout>('biplane-3d');
  const [showCArmRays, setShowCArmRays] = useState<boolean>(true);
  const [proctorOpen, setProctorOpen] = useState<boolean>(false);
  const [controlsOpen, setControlsOpen] = useState<boolean>(false);
  const [cArmOpen, setCArmOpen] = useState<boolean>(false);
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

  // Siemens Pilot DSA Cine Review + syngo iFlow state (progressively disclosed only after a DSA run)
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

  // Close Proctor drawer automatically when entering Blind Exam Mode
  useEffect(() => {
    if (isExam) setProctorOpen(false);
  }, [isExam]);

  // Live clinical safety/milestone alert banner (auto-dismissed after 6 seconds)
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

  // Surface new engine safety warnings and milestone notices in the docked guidance strip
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
      setCArmOpen(false);
      exitCineReview();
      mutateState((s) => triggerComplicationDrill(s, clinicalCaseRef.current.graph, kind), true);
    },
    [exitCineReview, mutateState]
  );

  const handleStart3draSpin = useCallback(() => {
    if (spinRef.current !== null) return;
    setCArmOpen(false);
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
    setCArmOpen(false);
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
    setCArmOpen(false);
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
    setCArmOpen(false);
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

  /** Case Flow pills jump to the recommended imaging mode / device for each procedural stage. */
  const handleFlowStage = useCallback(
    (stageIdx: number) => {
      exitCineReview();
      if (stageIdx === 0 || stageIdx === 4) {
        handleSetFluoroMode('dsa', true);
      } else if (stageIdx === 1) {
        handleCaptureRoadmap();
      } else if (stageIdx === 2) {
        mutateState((s) => setActiveDevice(s, 'microwire'), true);
      } else if (stageIdx === 3) {
        mutateState((s) => setActiveDevice(s, 'stentriever'), true);
      }
    },
    [exitCineReview, handleCaptureRoadmap, handleSetFluoroMode, mutateState]
  );

  const handleToggleAutopilot = useCallback(() => {
    exitCineReview();
    mutateState((s) => {
      const nextActive = !s.autopilotActive;
      return {
        ...s,
        autopilotActive: nextActive,
        autopilotPhase: nextActive ? 'Starting Autonomous Thrombectomy Demo...' : 'Manual Control',
      };
    }, false);
  }, [exitCineReview, mutateState]);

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

  // Global Cath Lab Keyboard Shortcuts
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

      // Pressing Space, W, S, X, or Esc exits Cine Review cleanly back to live fluoroscopy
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
      } else if (e.key === '?' || (keyLower === 'h' && !e.ctrlKey && !e.metaKey)) {
        e.preventDefault();
        setControlsOpen((v) => {
          const next = !v;
          if (next) setProctorOpen(false);
          return next;
        });
      } else if (e.key === 'Escape') {
        setCArmOpen(false);
        setControlsOpen(false);
        setProctorOpen(false);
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

      if (current.running) {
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

      audioEngineRef.current?.update(simStateRef.current, nowMs);

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const proctorSteps = simState.metrics.proctorSteps;
  const completedSteps = proctorSteps.filter((s) => s.completed).length;
  const totalSteps = proctorSteps.length;
  const allStepsComplete = totalSteps > 0 && completedSteps === totalSteps;
  const activeProctorIdx = useMemo(() => {
    const idx = proctorSteps.findIndex((s) => s.active && !s.completed);
    if (idx >= 0) return idx;
    return proctorSteps.findIndex((s) => !s.completed);
  }, [proctorSteps]);
  const activeProctorStep = activeProctorIdx >= 0 ? proctorSteps[activeProctorIdx] : null;

  const isPositiveMilestone =
    activeAlert !== null &&
    activeAlert.severity === 'info' &&
    (activeAlert.code === 'CLOT_INTEGRATED' ||
      activeAlert.code === 'CLOT_EXTRACTED' ||
      activeAlert.code === 'ADAPT_CORKED' ||
      activeAlert.code === 'PUSH_AND_FLUFF' ||
      activeAlert.code === 'CYCLIC_ASPIRATION' ||
      activeAlert.code === 'VERAPAMIL_INFUSED' ||
      activeAlert.code === 'VASOSPASM_RESOLVED' ||
      activeAlert.code === 'PERFORATION_SEALED' ||
      activeAlert.code === 'THREE_DRA_COMPLETE');
  const isCautionAlert =
    activeAlert !== null &&
    (activeAlert.severity === 'warning' ||
      activeAlert.code === 'RIM_LOCKED' ||
      activeAlert.code === 'OPHTHALMIC_LEDGE' ||
      activeAlert.code === 'VASOSPASM');

  const perfState = simState.perforation;
  const spasmState = simState.vasospasm;
  const unsealedPerf = Boolean(perfState?.active && !perfState.sealed);
  const sealedPerfNeedsDynaCt = Boolean(
    perfState?.active && perfState.sealed && !simState.dynaCt?.completed
  );
  const activeSpasm = Boolean(spasmState?.active && spasmState.severity >= 0.08);
  const ledgeSnagged = Boolean(simState.coaxial.ophthalmicLedgeSnagged);

  // Case Flow strip: group the proctor steps into 5 clinical phases
  const FLOW_STAGES = [
    { label: 'Baseline DSA', from: 0, to: 0 },
    { label: 'Roadmap', from: 1, to: 1 },
    { label: 'Navigate', from: 2, to: 4 },
    { label: 'Retrieve', from: 5, to: 6 },
    { label: 'Control DSA', from: 7, to: 7 },
  ];
  const stageDone = FLOW_STAGES.map(
    (st) =>
      proctorSteps.length > st.to &&
      proctorSteps.slice(st.from, st.to + 1).every((p) => p.completed)
  );
  const currentStage = Math.max(0, stageDone.findIndex((d) => !d));
  const activeStageIdx = stageDone.every(Boolean) ? FLOW_STAGES.length - 1 : currentStage;

  const stripBtn = (active: boolean) =>
    `hosp-btn h-7 px-2 2xl:px-2.5 text-[11.5px] 2xl:text-[12px] shrink-0 ${active ? 'hosp-btn-active' : ''}`;

  const layoutOptions: Array<{ id: MonitorLayout; label: string }> = [
    { id: 'biplane', label: 'Biplane' },
    { id: 'biplane-3d', label: 'Biplane + 3D' },
    { id: 'single-3d', label: 'Plane A + 3D' },
  ];

  const effectiveLayout: MonitorLayout = isExam ? 'biplane' : layout;

  const gridCols =
    effectiveLayout === 'biplane'
      ? 'md:grid-cols-2'
      : effectiveLayout === 'biplane-3d'
        ? 'md:grid-cols-[1fr_1fr_0.72fr]'
        : 'md:grid-cols-[1.3fr_1fr]';

  const canReplayCine = cineFrames.length >= 3 && !simState.autopilotActive;
  const inCineReview = cineReplayIndex !== null && cineFrames.length > 0;
  const clampedCineIdx = inCineReview
    ? Math.min(cineFrames.length - 1, Math.max(0, cineReplayIndex))
    : 0;
  const activeCineFrame = inCineReview ? cineFrames[clampedCineIdx] : null;
  const showIflowCard =
    inCineReview &&
    iflowActive &&
    iflowSummary !== null &&
    !iflowCardHidden &&
    !controlsOpen &&
    !proctorOpen;

  // Contextual 1-click bedside action in the Guidance Strip
  const guidanceCta = useMemo(() => {
    if (allStepsComplete) {
      return {
        label: 'View Case Debrief',
        onClick: onOpenDebrief,
        tone: 'emerald' as const,
      };
    }
    if (simState.thrombus.status === 'extracted' && !simState.metrics.controlDsaPerformed) {
      return {
        label: 'Run Control DSA',
        onClick: () => handleSetFluoroMode('dsa', true),
        tone: 'blue' as const,
      };
    }
    if (activeProctorIdx === 0) {
      return {
        label: 'Run Baseline DSA',
        onClick: () => handleSetFluoroMode('dsa', true),
        tone: 'blue' as const,
      };
    }
    if (activeProctorIdx === 1) {
      return {
        label: 'Capture Roadmap',
        onClick: handleCaptureRoadmap,
        tone: 'blue' as const,
      };
    }
    return null;
  }, [
    allStepsComplete,
    activeProctorIdx,
    simState.thrombus.status,
    simState.metrics.controlDsaPerformed,
    onOpenDebrief,
    handleSetFluoroMode,
    handleCaptureRoadmap,
  ]);

  // Subtle phase gradient stops for the cine scrubber track
  const cinePhaseTrackBackground = useMemo(() => {
    if (cineFrames.length < 2) return '#222d3f';
    const denom = cineFrames.length - 1;
    const stops = cineFrames.map((f, i) => {
      const pct = ((i / denom) * 100).toFixed(1);
      return `${CINE_PHASE_COLOR[f.phase]} ${pct}%`;
    });
    return `linear-gradient(90deg, ${stops.join(', ')})`;
  }, [cineFrames]);

  return (
    <div className="relative flex-1 min-h-0 flex flex-col bg-[#090c10] overflow-hidden">
      {/* Case Flow strip (36px) — connected Siemens procedural step bar (or clean Blind Exam bar) */}
      <div className="h-9 shrink-0 px-2.5 bg-[#0e131a] border-b border-[#252f3f] flex items-center justify-between gap-2 select-none">
        {isExam ? (
          <div className="flex items-center gap-2 min-w-0">
            <span className="inline-flex items-center gap-1.5 px-2 h-6 rounded-full bg-[#241b0b] border border-[#d99b26]/65 text-[#f3ca74] text-[11px] font-mono font-semibold uppercase tracking-wider shrink-0">
              <EyeOff className="w-3 h-3" />
              Blind Exam
            </span>
            <span className="text-[12px] text-slate-300 font-medium truncate">
              Pure biplane fluoroscopy · 3D Twin, Proctor, Guidance &amp; live mTICI hidden until Debrief
            </span>
          </div>
        ) : (
          <div className="flex items-center min-w-0">
            <span className="hidden 2xl:inline text-[10px] font-semibold uppercase tracking-wider text-slate-500 mr-2 shrink-0">
              Case flow
            </span>
            {FLOW_STAGES.map((st, idx) => {
              const done = stageDone[idx];
              const active = idx === activeStageIdx && !allStepsComplete;
              return (
                <React.Fragment key={st.label}>
                  <button
                    type="button"
                    onClick={() => handleFlowStage(idx)}
                    title={`Set up imaging for: ${st.label}`}
                    className={`h-7 px-2 2xl:px-2.5 rounded-full border text-[11.5px] 2xl:text-[12px] font-semibold whitespace-nowrap flex items-center gap-1.5 transition-colors shrink-0 ${
                      active
                        ? 'bg-[#1d3a56] border-[#2f6ea8] text-slate-50'
                        : done
                          ? 'bg-[#10281f] border-[#2d936c]/60 text-[#7ad8b0]'
                          : 'bg-[#131a25] border-[#263142] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {done ? (
                      <Check className="w-3 h-3" />
                    ) : (
                      <span className="font-mono text-[10.5px] opacity-75">{idx + 1}</span>
                    )}
                    <span>{st.label}</span>
                  </button>
                  {idx < FLOW_STAGES.length - 1 && (
                    <span
                      aria-hidden="true"
                      className={`w-2 2xl:w-3 h-px shrink-0 transition-colors ${
                        done ? 'bg-[#2d936c]/75' : 'bg-[#263142]'
                      }`}
                    />
                  )}
                </React.Fragment>
              );
            })}
          </div>
        )}

        <div className="flex items-center gap-1.5 shrink-0">
          {!isExam && (
            <div className="hidden md:flex items-center bg-[#0c1017] border border-[#252f3f] rounded-md p-0.5 shrink-0">
              {layoutOptions.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setLayout(opt.id)}
                  className={`px-2 h-6 rounded-[4px] text-[11.5px] font-semibold whitespace-nowrap transition-colors ${
                    layout === opt.id
                      ? 'bg-[#2f6ea8] text-white'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          {canReplayCine && (
            <button
              type="button"
              onClick={handleOpenCineReview}
              title="Scrub last captured DSA Cine run frame by frame"
              className={stripBtn(inCineReview)}
            >
              <Film className="w-3.5 h-3.5 text-[#8cc0ea]" />
              <span>
                Replay DSA{' '}
                <span className="font-mono text-[11px] opacity-80">({cineFrames.length})</span>
              </span>
            </button>
          )}

          {!isExam && (
            <button
              type="button"
              onClick={handleToggleAutopilot}
              title={simState.autopilotActive ? simState.autopilotPhase : 'Watch a complete procedure'}
              className={stripBtn(simState.autopilotActive)}
            >
              {simState.autopilotActive ? (
                <>
                  <Pause className="w-3.5 h-3.5" />
                  <span>Stop Demo</span>
                </>
              ) : (
                <>
                  <Bot className="w-3.5 h-3.5 text-slate-400" />
                  <span>Auto Demo</span>
                </>
              )}
            </button>
          )}

          {!isExam && (
            <button
              type="button"
              onClick={() =>
                setProctorOpen((v) => {
                  const next = !v;
                  if (next) setControlsOpen(false);
                  return next;
                })
              }
              className={stripBtn(proctorOpen)}
            >
              <ListChecks className="w-3.5 h-3.5" />
              <span>
                Proctor{' '}
                <span className="font-mono tabular-nums">
                  {completedSteps}/{totalSteps}
                </span>
              </span>
            </button>
          )}

          {onToggleExamMode && !simState.autopilotActive && (
            <button
              type="button"
              onClick={onToggleExamMode}
              title={
                isExam
                  ? 'Exit Blind Exam Mode and restore 3D Twin, Proctor, Guidance, and live mTICI'
                  : 'Switch to Fellowship Blind Exam Mode (pure biplane fluoroscopy — hides 3D Twin, Proctor, Guidance & live mTICI)'
              }
              className={`hosp-btn h-7 px-2 text-[11.5px] shrink-0 ${
                isExam
                  ? 'border-[#d99b26]/70 bg-[#241b0b] text-[#f3ca74] hover:bg-[#2f230e]'
                  : ''
              }`}
            >
              <EyeOff className="w-3.5 h-3.5" />
              <span>{isExam ? 'Exit Exam' : 'Exam'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() =>
              setControlsOpen((v) => {
                const next = !v;
                if (next) setProctorOpen(false);
                return next;
              })
            }
            title="Quick controls cheat sheet (? or H)"
            className={stripBtn(controlsOpen)}
          >
            <Keyboard className="w-3.5 h-3.5" />
            <span className="hidden 2xl:inline">Quick Controls</span>
            <kbd className="px-1 rounded bg-black/30 text-[10.5px] font-mono">?</kbd>
          </button>
        </div>
      </div>

      {/* Docked 28px Hospital Guidance & Status Strip (progressive-disclosure crisis CTAs; hidden in Blind Exam Mode) */}
      {!isExam && (unsealedPerf && perfState ? (
        <div
          role="alert"
          aria-live="assertive"
          className="h-7 shrink-0 px-2.5 border-b bg-[#281115] border-[#dc2626]/65 text-[#fca5a5] flex items-center justify-between gap-2 text-[11.5px] select-none"
        >
          <div className="flex items-center gap-2 min-w-0">
            <ShieldAlert className="w-3.5 h-3.5 text-[#ef4444] shrink-0 animate-alert-blink" />
            <span className="font-mono text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#dc2626]/30 text-[#fecaca] shrink-0">
              Emergency
            </span>
            <span className="truncate font-semibold">
              VESSEL PERFORATION · ICP {Math.round(perfState.icpMmHg)} mmHg —{' '}
              {simState.coaxial.bgcBalloonInflated
                ? `BGC tamponade in progress (${Math.round(perfState.tamponadeProgress * 100)}%)`
                : `Inflate BGC (B) for tamponade (${Math.round(perfState.tamponadeProgress * 100)}%)`}
            </span>
          </div>
          {!simState.coaxial.bgcBalloonInflated ? (
            <button
              type="button"
              onClick={handleToggleBgcBalloon}
              className="h-5 px-2.5 rounded bg-[#7f1d1d] hover:bg-[#991b1b] border border-[#ef4444] text-white text-[10.5px] font-semibold shrink-0 transition-colors"
            >
              Inflate BGC (B)
            </button>
          ) : (
            <span className="font-mono text-[10.5px] tabular-nums px-2 py-0.5 rounded bg-[#36161b] border border-[#ef4444]/50 text-[#fecaca] shrink-0">
              Tamponade {Math.round(perfState.tamponadeProgress * 100)}%
            </span>
          )}
        </div>
      ) : sealedPerfNeedsDynaCt ? (
        <div
          role="status"
          aria-live="polite"
          className="h-7 shrink-0 px-2.5 border-b bg-[#0d2018] border-[#10b981]/55 text-[#86efac] flex items-center justify-between gap-2 text-[11.5px] select-none"
        >
          <div className="flex items-center gap-2 min-w-0">
            <CheckCircle2 className="w-3.5 h-3.5 text-[#10b981] shrink-0" />
            <span className="font-mono text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#10b981]/20 text-[#a7f3d0] shrink-0">
              Hemostasis
            </span>
            <span className="truncate font-medium">
              Perforation sealed via tamponade — run Table-Side DynaCT to rule out expanding SAH
            </span>
          </div>
          <button
            type="button"
            onClick={handleStartDynaCtSpin}
            disabled={(simState.dynaCt?.spinMode ?? 'idle') !== 'idle'}
            className="h-5 px-2.5 rounded bg-[#143a2b] hover:bg-[#194a36] border border-[#2d936c] text-[#a7f3d0] text-[10.5px] font-semibold shrink-0 transition-colors disabled:opacity-50"
          >
            Table-Side DynaCT
          </button>
        </div>
      ) : activeSpasm && spasmState ? (
        <div
          role="status"
          aria-live="polite"
          className="h-7 shrink-0 px-2.5 border-b bg-[#221a0c] border-[#d99b26]/55 text-[#f3ca74] flex items-center justify-between gap-2 text-[11.5px] select-none"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 text-[#d99b26] shrink-0" />
            <span className="font-mono text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#d99b26]/20 text-[#fde68a] shrink-0">
              Vasospasm
            </span>
            <span className="truncate font-medium">
              {spasmState.verapamilActiveSec > 0.1
                ? `IA Verapamil infusing (${spasmState.segmentName}, −${Math.round(spasmState.severity * 100)}% caliber) — smooth muscle relaxing…`
                : `Mechanical vasospasm (${spasmState.segmentName}, −${Math.round(spasmState.severity * 100)}% caliber) — infuse IA Verapamil`}
            </span>
          </div>
          {spasmState.verapamilActiveSec <= 0.1 ? (
            <button
              type="button"
              onClick={handleInfuseVerapamil}
              className="h-5 px-2.5 rounded bg-[#36280d] hover:bg-[#463411] border border-[#d99b26]/75 text-[#fde68a] text-[10.5px] font-semibold shrink-0 transition-colors"
            >
              Infuse IA Verapamil
            </button>
          ) : (
            <span className="font-mono text-[10.5px] tabular-nums text-[#a7f3d0] shrink-0">
              Verapamil {spasmState.verapamilDoseMg} mg active
            </span>
          )}
        </div>
      ) : ledgeSnagged ? (
        <div
          role="status"
          aria-live="polite"
          className="h-7 shrink-0 px-2.5 border-b bg-[#221a0c] border-[#d99b26]/50 text-[#f3ca74] flex items-center justify-between gap-2 text-[11.5px] select-none"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 text-[#d99b26] shrink-0" />
            <span className="font-mono text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#d99b26]/20 text-[#fde68a] shrink-0">
              Ledge
            </span>
            <span className="truncate font-medium">
              6F caught on ophthalmic ledge — advance Microcatheter (3) ahead or align 35° bevel (A/D)
            </span>
          </div>
          <button
            type="button"
            onClick={() => handleSelectDevice('microcatheter')}
            className="h-5 px-2.5 rounded bg-[#36280d] hover:bg-[#463411] border border-[#d99b26]/70 text-[#fde68a] text-[10.5px] font-semibold shrink-0 transition-colors"
          >
            Select Micro (3)
          </button>
        </div>
      ) : activeAlert ? (
        <div
          role="status"
          aria-live="polite"
          className={`h-7 shrink-0 px-2.5 border-b flex items-center justify-between gap-2 text-[11.5px] select-none transition-colors ${
            activeAlert.severity === 'critical'
              ? 'bg-[#241114] border-[#dc2626]/55 text-[#fca5a5]'
              : isCautionAlert
                ? 'bg-[#221a0c] border-[#d99b26]/50 text-[#f3ca74]'
                : isPositiveMilestone
                  ? 'bg-[#0d2018] border-[#10b981]/50 text-[#86efac]'
                  : 'bg-[#101c2a] border-[#5299d3]/45 text-[#b6d7f2]'
          }`}
        >
          <div className="flex items-center gap-2 min-w-0">
            {activeAlert.severity === 'critical' ? (
              <ShieldAlert className="w-3.5 h-3.5 text-[#ef4444] shrink-0" />
            ) : isCautionAlert ? (
              <AlertTriangle className="w-3.5 h-3.5 text-[#d99b26] shrink-0" />
            ) : isPositiveMilestone ? (
              <CheckCircle2 className="w-3.5 h-3.5 text-[#10b981] shrink-0" />
            ) : (
              <Info className="w-3.5 h-3.5 text-[#5299d3] shrink-0" />
            )}
            <span
              className={`font-mono text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded shrink-0 ${
                activeAlert.severity === 'critical'
                  ? 'bg-[#dc2626]/25 text-[#fecaca]'
                  : isCautionAlert
                    ? 'bg-[#d99b26]/20 text-[#fde68a]'
                    : isPositiveMilestone
                      ? 'bg-[#10b981]/20 text-[#a7f3d0]'
                      : 'bg-[#5299d3]/20 text-[#cfe5f8]'
              }`}
            >
              {activeAlert.severity === 'critical'
                ? 'Alert'
                : isCautionAlert
                  ? 'Caution'
                  : isPositiveMilestone
                    ? 'Milestone'
                    : 'Notice'}
            </span>
            <span className="truncate font-medium">{activeAlert.message}</span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            {activeAlert.code === 'RIM_LOCKED' &&
              simState.coaxial.aspirationMode !== 'cyclic' && (
                <button
                  type="button"
                  onClick={handleToggleAspirationMode}
                  className="h-5 px-2 rounded bg-[#36280d] hover:bg-[#463411] border border-[#d99b26]/70 text-[#fde68a] text-[10.5px] font-semibold shrink-0 transition-colors"
                >
                  Switch to Cyclic 2Hz
                </button>
              )}
            <button
              type="button"
              onClick={dismissAlert}
              title="Dismiss alert"
              className="shrink-0 p-0.5 rounded hover:bg-white/10 opacity-75 hover:opacity-100 transition-opacity"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      ) : simState.autopilotActive ? (
        <div className="h-7 shrink-0 px-2.5 bg-[#0f1722] border-b border-[#253245] flex items-center justify-between gap-3 text-[11.5px] select-none">
          <div className="flex items-center gap-2 min-w-0">
            <span className="w-1.5 h-1.5 rounded-full bg-[#5299d3] shrink-0" />
            <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#8cc0ea] shrink-0">
              Auto Demo
            </span>
            <span className="text-slate-200 truncate">{simState.autopilotPhase}</span>
          </div>
          <span className="text-[11px] text-slate-500 shrink-0 hidden sm:inline">
            Move any control to take over
          </span>
        </div>
      ) : allStepsComplete ? (
        <div className="h-7 shrink-0 px-2.5 bg-[#0d1f18] border-b border-[#2d936c]/45 flex items-center justify-between gap-2 text-[11.5px] select-none">
          <div className="flex items-center gap-2 min-w-0">
            <CheckCircle2 className="w-3.5 h-3.5 text-[#10b981] shrink-0" />
            <span className="font-semibold text-[#86efac] shrink-0">Procedure complete</span>
            <span className="text-slate-300 font-mono tabular-nums truncate">
              mTICI {simState.metrics.mticiGrade} · {Math.round(simState.metrics.reperfusionPercent)}%
              reperfused · Score {Math.round(simState.metrics.overallScore)}/100
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenDebrief}
            className="h-5 px-2.5 rounded bg-[#143a2b] hover:bg-[#194a36] border border-[#2d936c] text-[#a7f3d0] text-[11px] font-semibold shrink-0 transition-colors"
          >
            View Case Debrief
          </button>
        </div>
      ) : (
        <div className="h-7 shrink-0 px-2.5 bg-[#0b1017] border-b border-[#222c3b] flex items-center justify-between gap-2 text-[11.5px] select-none">
          <div className="flex items-center gap-2 min-w-0">
            {activeProctorStep ? (
              <>
                <span className="font-mono text-[10px] font-bold px-1.5 py-0.5 rounded bg-[#16283c] border border-[#2f6ea8]/60 text-[#8cc0ea] shrink-0 tabular-nums">
                  Step {activeProctorIdx + 1}/{totalSteps}
                </span>
                <span className="font-semibold text-slate-200 shrink-0">
                  {activeProctorStep.title.replace(/^\d+\.\s*/, '')}
                </span>
                <span className="text-slate-500 shrink-0">—</span>
                <span className="text-slate-400 truncate">{activeProctorStep.detail}</span>
              </>
            ) : (
              <span className="text-slate-400 truncate">
                {clinicalCase.title} · {clinicalCase.occlusionLabel}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {simState.coaxial.upcomingBifurcation &&
              simState.coaxial.activeDevice === 'microwire' && (
                <span className="hidden lg:inline font-mono text-[10.5px] text-[#7ad8b0] bg-[#10281f] border border-[#2d936c]/50 px-1.5 py-0.5 rounded">
                  Steer → {simState.coaxial.upcomingBifurcation.selectedBranchName} (A/D)
                </span>
              )}
            {guidanceCta && (
              <button
                type="button"
                onClick={guidanceCta.onClick}
                className="h-5 px-2.5 rounded bg-[#173049] hover:bg-[#1e3e5e] border border-[#2f6ea8] text-[#cfe5f8] text-[11px] font-semibold shrink-0 transition-colors"
              >
                {guidanceCta.label}
              </button>
            )}
          </div>
        </div>
      ))}

      {/* MONITOR BAY */}
      <div className="relative flex-1 min-h-0 p-1.5 overflow-hidden">
        <div className={`w-full h-full grid grid-cols-1 gap-1.5 min-h-0 ${gridCols}`}>
          <div className="hosp-monitor rounded-md overflow-hidden min-h-0 relative">
            <FluoroscopyViewport
              planeLabel="PLANE A — FRONTAL"
              clinicalCase={clinicalCase}
              simState={simState}
              angles={simState.planeA}
              onChangeAngles={(next) => mutateState((s) => ({ ...s, planeA: next }))}
              compact={effectiveLayout !== 'biplane'}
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
            <div className="hosp-monitor rounded-md overflow-hidden min-h-0 relative">
              <FluoroscopyViewport
                planeLabel="PLANE B — LATERAL"
                clinicalCase={clinicalCase}
                simState={simState}
                angles={simState.planeB}
                onChangeAngles={(next) => mutateState((s) => ({ ...s, planeB: next }))}
                compact={effectiveLayout !== 'biplane'}
                cineRunId={cineRunId}
                cineReplayIndex={cineReplayIndex}
                iflowActive={inCineReview && iflowActive}
              />
            </div>
          )}

          {effectiveLayout !== 'biplane' && (
            <div className="hosp-monitor rounded-md overflow-hidden min-h-0 relative flex flex-col">
              <VascularTwin3D
                clinicalCase={clinicalCase}
                simState={simState}
                showCArmRays={showCArmRays}
                className="w-full h-full"
              />
            </div>
          )}
        </div>

        {/* Compact Siemens syngo iFlow Time-Density Curve (TDC) Card (non-blocking) */}
        {showIflowCard && iflowSummary && (() => {
          const maxT = Math.max(0.5, iflowSummary.maxTimeSec);
          const padL = 22;
          const padR = 8;
          const padT = 8;
          const padB = 18;
          const plotW = 248 - padL - padR;
          const plotH = 92 - padT - padB;
          const xOf = (t: number) => padL + Math.max(0, Math.min(1, t / maxT)) * plotW;
          const yOf = (v: number) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;
          const toPath = (pts: Array<{ t: number; v: number }>) =>
            pts
              .map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.t).toFixed(1)},${yOf(p.v).toFixed(1)}`)
              .join(' ');

          const r1 = iflowSummary.roi1;
          const r2 = iflowSummary.roi2;
          const cct = iflowSummary.cctSec;
          const cctDelayed = cct > 4.5;

          return (
            <div className="absolute top-10 right-3 z-20 w-[276px] rounded-lg bg-[#11161f]/95 backdrop-blur-sm border border-[#324156] shadow-[0_10px_30px_rgba(0,0,0,0.7)] overflow-hidden select-none">
              <div className="h-8 px-2.5 border-b border-[#252f3f] flex items-center justify-between">
                <div className="flex items-center gap-1.5 min-w-0">
                  <Activity className="w-3.5 h-3.5 text-[#8cc0ea] shrink-0" />
                  <span className="text-[11.5px] font-semibold text-slate-100 truncate">
                    syngo iFlow · TDC
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setIflowCardHidden(true)}
                  className="text-slate-400 hover:text-slate-100 text-base leading-none px-1"
                  title="Hide TDC card (keep iFlow color map)"
                >
                  ×
                </button>
              </div>

              <div className="p-2.5 space-y-2">
                <svg
                  viewBox="0 0 248 92"
                  className="w-full h-[92px] rounded bg-[#0b0f15] border border-[#222c3b] block"
                >
                  {/* Subtle calibration grid */}
                  <line
                    x1={padL}
                    y1={padT + plotH * 0.5}
                    x2={padL + plotW}
                    y2={padT + plotH * 0.5}
                    stroke="#1e2736"
                    strokeDasharray="2 2"
                    strokeWidth="0.8"
                  />
                  <line
                    x1={padL}
                    y1={padT}
                    x2={padL}
                    y2={padT + plotH}
                    stroke="#2a364a"
                    strokeWidth="1"
                  />
                  <line
                    x1={padL}
                    y1={padT + plotH}
                    x2={padL + plotW}
                    y2={padT + plotH}
                    stroke="#2a364a"
                    strokeWidth="1"
                  />
                  {/* Y axis labels */}
                  <text x={padL - 4} y={padT + 4} textAnchor="end" fill="#64748b" fontSize="7.5" fontFamily="ui-monospace, monospace">
                    1.0
                  </text>
                  <text x={padL - 4} y={padT + plotH + 2} textAnchor="end" fill="#64748b" fontSize="7.5" fontFamily="ui-monospace, monospace">
                    0
                  </text>
                  {/* X axis labels */}
                  <text x={padL} y={88} textAnchor="start" fill="#64748b" fontSize="7.5" fontFamily="ui-monospace, monospace">
                    0s
                  </text>
                  <text x={padL + plotW * 0.5} y={88} textAnchor="middle" fill="#64748b" fontSize="7.5" fontFamily="ui-monospace, monospace">
                    {(maxT * 0.5).toFixed(1)}s
                  </text>
                  <text x={padL + plotW} y={88} textAnchor="end" fill="#64748b" fontSize="7.5" fontFamily="ui-monospace, monospace">
                    {maxT.toFixed(1)}s
                  </text>

                  {/* ROI 1 Proximal (amber) */}
                  {r1.samples.length >= 2 && (
                    <path
                      d={toPath(r1.samples)}
                      fill="none"
                      stroke="#f59e0b"
                      strokeWidth="1.75"
                      strokeLinejoin="round"
                    />
                  )}
                  <line
                    x1={xOf(r1.ttpSec)}
                    y1={yOf(r1.peakDensity)}
                    x2={xOf(r1.ttpSec)}
                    y2={padT + plotH}
                    stroke="#f59e0b"
                    strokeOpacity="0.45"
                    strokeDasharray="2 2"
                    strokeWidth="1"
                  />
                  <circle cx={xOf(r1.ttpSec)} cy={yOf(r1.peakDensity)} r="2.6" fill="#f59e0b" />

                  {/* ROI 2 Distal (cyan) */}
                  {r2.samples.length >= 2 && (
                    <path
                      d={toPath(r2.samples)}
                      fill="none"
                      stroke="#22d3ee"
                      strokeWidth="1.75"
                      strokeLinejoin="round"
                    />
                  )}
                  <line
                    x1={xOf(r2.ttpSec)}
                    y1={yOf(r2.peakDensity)}
                    x2={xOf(r2.ttpSec)}
                    y2={padT + plotH}
                    stroke="#22d3ee"
                    strokeOpacity="0.45"
                    strokeDasharray="2 2"
                    strokeWidth="1"
                  />
                  <circle cx={xOf(r2.ttpSec)} cy={yOf(r2.peakDensity)} r="2.6" fill="#22d3ee" />
                </svg>

                <div className="flex items-center justify-between gap-1.5 text-[10.5px] font-mono tabular-nums">
                  <div className="flex items-center gap-1 text-slate-200">
                    <span className="w-2 h-2 rounded-full bg-[#f59e0b] shrink-0" />
                    <span className="text-slate-400">R1</span>
                    <span>{r1.ttpSec.toFixed(1)}s</span>
                  </div>
                  <div className="flex items-center gap-1 text-slate-200">
                    <span className="w-2 h-2 rounded-full bg-[#22d3ee] shrink-0" />
                    <span className="text-slate-400">R2</span>
                    <span>{r2.ttpSec.toFixed(1)}s</span>
                  </div>
                  <div
                    className={`px-1.5 py-0.5 rounded border font-semibold ${
                      cctDelayed
                        ? 'bg-[#241b0b] border-[#d99b26]/65 text-[#f3ca74]'
                        : 'bg-[#10281f] border-[#2d936c]/60 text-[#7ad8b0]'
                    }`}
                    title="Cerebral Circulation Time (ROI 2 TTP − ROI 1 TTP)"
                  >
                    CCT {cct >= 0 ? '' : '−'}
                    {Math.abs(cct).toFixed(1)}s
                  </div>
                </div>

                <div className="text-[10px] text-slate-400 leading-tight">
                  Click Plane A to reposition ROI 1 (Prox) / ROI 2 (Dist)
                </div>
              </div>
            </div>
          );
        })()}

        {/* Quick Controls cheat sheet (non-blocking) */}
        {controlsOpen && (
          <div className="absolute top-10 right-3 z-20 w-[320px] max-h-[calc(100%-52px)] flex flex-col rounded-lg bg-[#11161f]/95 backdrop-blur-sm border border-[#324156] shadow-[0_10px_30px_rgba(0,0,0,0.7)] overflow-hidden">
            <div className="h-9 px-3 border-b border-[#252f3f] flex items-center justify-between shrink-0">
              <span className="text-[12.5px] font-semibold text-slate-100">Quick Controls</span>
              <button
                type="button"
                onClick={() => setControlsOpen(false)}
                className="text-slate-400 hover:text-slate-100 text-base leading-none px-1"
                title="Close (Esc)"
              >
                ×
              </button>
            </div>
            <div className="overflow-y-auto p-2.5 space-y-1.5">
              {[
                { keys: '1 – 5', desc: 'Select device: BGC · Aspiration · Micro · Wire · Stent' },
                { keys: 'W / S  ·  ↑ / ↓', desc: 'Advance / retract active device (Shift = fine)' },
                { keys: 'A / D  ·  ← / →', desc: 'Torque wire J-tip or 6F 35° aspiration bevel' },
                { keys: 'Space (hold)', desc: 'X-ray pedal · release for Last Image Hold' },
                { keys: 'C (hold)', desc: 'Inject contrast through the active catheter' },
                { keys: 'X  ·  R', desc: 'X: DSA run · R: 3D Roadmap (tracks C-arm angles)' },
                { keys: 'B · V / ⇧V · U / ⇧U', desc: 'B: BGC · V: vacuum (⇧V: 2Hz) · U: stent (⇧U: fluff)' },
                { keys: 'Mouse on a monitor', desc: 'Drag: C-arm · Shift+drag: pan · Wheel: FOV' },
              ].map((row) => (
                <div key={row.keys} className="px-2.5 py-1.5 rounded-md bg-[#0e131a] border border-[#252f3f]">
                  <div className="font-mono text-[11.5px] font-semibold text-[#8cc0ea]">{row.keys}</div>
                  <div className="text-[12px] text-slate-300 leading-snug">{row.desc}</div>
                </div>
              ))}
            </div>
            {onOpenHelp && (
              <div className="px-3 py-2 border-t border-[#252f3f] flex justify-end shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    setControlsOpen(false);
                    onOpenHelp();
                  }}
                  className="text-[12px] font-semibold text-[#8cc0ea] hover:text-white underline underline-offset-2"
                >
                  Full guide →
                </button>
              </div>
            )}
          </div>
        )}

        {/* Guided Proctor */}
        {proctorOpen && !simState.examMode && (
          <div className="absolute top-10 right-3 z-20 w-[290px] max-h-[calc(100%-52px)] flex flex-col rounded-lg bg-[#11161f]/95 backdrop-blur-sm border border-[#324156] shadow-[0_10px_30px_rgba(0,0,0,0.7)] overflow-hidden">
            <div className="h-9 px-3 border-b border-[#252f3f] flex items-center justify-between shrink-0">
              <span className="text-[12.5px] font-semibold text-slate-100">
                Guided Proctor{' '}
                <span className="font-mono text-slate-400 tabular-nums">
                  {completedSteps}/{totalSteps}
                </span>
              </span>
              <button
                type="button"
                onClick={() => setProctorOpen(false)}
                className="text-slate-400 hover:text-slate-100 text-base leading-none px-1"
                title="Close"
              >
                ×
              </button>
            </div>
            <div className="overflow-y-auto p-2 space-y-1">
              {proctorSteps.map((step, idx) => (
                <div
                  key={step.id}
                  className={`px-2.5 py-1.5 rounded-md border flex items-start gap-2 ${
                    step.completed
                      ? 'bg-[#10281f] border-[#2d936c]/50'
                      : step.active
                        ? 'bg-[#1d3a56] border-[#2f6ea8]'
                        : 'bg-[#0e131a] border-[#252f3f]'
                  }`}
                >
                  <span
                    className={`mt-[1px] w-4 h-4 rounded-full shrink-0 flex items-center justify-center text-[10px] font-mono ${
                      step.completed
                        ? 'bg-[#2d936c] text-white'
                        : step.active
                          ? 'bg-[#5299d3] text-[#0a1118] font-bold'
                          : 'bg-[#19212e] text-slate-500'
                    }`}
                  >
                    {step.completed ? <Check className="w-2.5 h-2.5" /> : idx + 1}
                  </span>
                  <div className="min-w-0 leading-tight">
                    <div
                      className={`text-[12px] font-semibold ${
                        step.completed || step.active ? 'text-slate-100' : 'text-slate-400'
                      }`}
                    >
                      {step.title.replace(/^\d+\.\s*/, '')}
                    </div>
                    {step.active && !step.completed && (
                      <div className="text-[11px] text-slate-300 mt-0.5 leading-snug">{step.detail}</div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Docked 40px Siemens Pilot DSA Cine Review Strip (zero overlap with monitor HUDs) */}
      {inCineReview && activeCineFrame && (
        <div className="h-10 shrink-0 bg-[#0e131a] border-t border-[#252f3f] px-3 flex items-center gap-3 select-none">
          <div className="flex items-center gap-1.5 shrink-0">
            <span className="hidden lg:inline text-[10.5px] font-semibold uppercase tracking-wider text-slate-500 mr-1">
              DSA Cine
            </span>
            <button
              type="button"
              onClick={() => setCinePlaying((p) => !p)}
              title={cinePlaying ? 'Pause Cine Review' : 'Play DSA Cine (6 fps)'}
              className={`hosp-btn h-7 w-7 px-0 ${cinePlaying ? 'hosp-btn-active' : ''}`}
            >
              {cinePlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            </button>
            <button
              type="button"
              onClick={() => {
                setCinePlaying(false);
                setCineReplayIndex((i) =>
                  i === null ? 0 : (i - 1 + cineFrames.length) % cineFrames.length
                );
              }}
              title="Previous frame"
              className="hosp-btn h-7 w-7 px-0"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setCinePlaying(false);
                setCineReplayIndex((i) => (i === null ? 0 : (i + 1) % cineFrames.length));
              }}
              title="Next frame"
              className="hosp-btn h-7 w-7 px-0"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex-1 min-w-[160px] flex flex-col justify-center gap-0.5">
            <div className="flex items-center justify-between text-[10.5px] font-mono tabular-nums leading-none">
              <span className="text-slate-200 font-semibold">
                F{clampedCineIdx + 1}/{cineFrames.length} · {activeCineFrame.elapsedSec.toFixed(1)}s ·{' '}
                <span className="uppercase text-[#8cc0ea]">{activeCineFrame.phase}</span>
              </span>
              <span className="hidden md:inline text-[10px] text-slate-500">
                Mask · Arterial · Capillary · Venous
              </span>
            </div>
            <div className="relative flex items-center h-3.5">
              <div
                className="absolute inset-x-0 h-[3px] rounded-full opacity-75 pointer-events-none"
                style={{ background: cinePhaseTrackBackground }}
              />
              <input
                type="range"
                min={0}
                max={Math.max(0, cineFrames.length - 1)}
                step={1}
                value={clampedCineIdx}
                onChange={(e) => {
                  setCinePlaying(false);
                  setCineReplayIndex(Number(e.target.value));
                }}
                aria-label="DSA Cine Frame Scrubber"
                className="cath-slider relative z-10 !bg-transparent"
              />
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => {
                setIflowActive((prev) => {
                  const next = !prev;
                  if (next) {
                    setIflowCardHidden(false);
                    setControlsOpen(false);
                    setProctorOpen(false);
                  } else {
                    setIflowSummary(null);
                  }
                  return next;
                });
              }}
              disabled={cineFrames.length < 4}
              title={
                cineFrames.length >= 4
                  ? 'Siemens syngo iFlow: parametric Time-to-Peak perfusion map & dual-ROI Time-Density Curves'
                  : 'Capture at least 4 DSA frames to compute syngo iFlow perfusion map'
              }
              className={`hosp-btn relative overflow-hidden h-7 px-2.5 text-[11.5px] ${
                iflowActive ? 'hosp-btn-active' : ''
              }`}
            >
              <Activity className="w-3.5 h-3.5" />
              <span>iFlow</span>
              <span
                aria-hidden="true"
                className="absolute inset-x-1 bottom-0 h-[2px] rounded-full opacity-90"
                style={{
                  background:
                    'linear-gradient(90deg, #dc2626 0%, #f59e0b 28%, #22c55e 56%, #06b6d4 78%, #2563eb 100%)',
                }}
              />
            </button>
            <button
              type="button"
              onClick={handleUseCineFrameAsRoadmap}
              disabled={!activeCineFrame.hasRoadmapSnapshot}
              title={
                activeCineFrame.hasRoadmapSnapshot
                  ? 'Load this exact arterial frame as the active Roadmap mask'
                  : 'Scrub to an opacified arterial frame to create a Roadmap'
              }
              className="hosp-btn hosp-btn-active h-7 px-2.5 text-[11.5px]"
            >
              <Route className="w-3.5 h-3.5" />
              <span>Use Frame as Roadmap</span>
            </button>
            <button
              type="button"
              onClick={exitCineReview}
              title="Exit Cine Review and return to live fluoroscopy (Esc)"
              className="hosp-btn h-7 px-2.5 text-[11.5px]"
            >
              <X className="w-3.5 h-3.5" />
              <span>Back to Live</span>
            </button>
          </div>
        </div>
      )}

      {/* BEDSIDE CONSOLE (158px) */}
      <div className="h-[158px] shrink-0 p-2 bg-[#0b0e13] border-t border-[#252f3f]">
        <VistControlDeck
          clinicalCase={clinicalCase}
          simState={simState}
          cArmOpen={cArmOpen}
          onToggleCArm={() => setCArmOpen((v) => !v)}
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
            deckAdvanceSpeedRef.current = speed;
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

      {/* C-Arm & DSA Tools popover (anchored above the console) */}
      {cArmOpen && (
        <div
          className={`absolute right-2 ${inCineReview ? 'bottom-[206px]' : 'bottom-[166px]'} z-30 max-h-[calc(100%-174px)] flex`}
        >
          <CArmPanel
            clinicalCase={clinicalCase}
            simState={simState}
            showCArmRays={showCArmRays}
            contrastRateMlPerSec={contrastRateMlPerSec}
            onToggleCArmRays={() => setShowCArmRays((v) => !v)}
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
            onClose={() => setCArmOpen(false)}
          />
        </div>
      )}

      {/* Table-Side syngo DynaCT Cone-Beam CT Hemorrhage Check Modal */}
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
