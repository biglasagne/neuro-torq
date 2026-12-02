import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ClinicalCase, ProcedureReportData, SimulationState } from './types/simulation';
import { getBuiltInCases } from './data/cases';
import { createInitialSimulationState } from './engine/metricsEngine';
import { createCathLabAudio } from './engine/cathLabAudio';
import { appendTimelineSample, createEmptyProcedureReport } from './engine/procedureRecorder';
import { REAL_CASE_SUMMARIES, loadRealClinicalCase } from './engine/realCaseLoader';
import { initPhysicsWasm, isPhysicsWasmReady } from './engine/wasmPhysicsBridge';
import { isWebGlDrrActive } from './engine/webglDrrEngine';
import { isGpuAngioActive } from './engine/webglAngioRenderer';
import {
  connectWebSerialRig,
  isWebSerialSupported,
  type DiyRigPacket,
  type WebSerialRigHandle,
} from './engine/webSerialRig';
import { setPrefs } from './state/prefs';
import type { SystemInfo, UsbRigInfo } from './components/procedureTypes';
import { HeaderBar, type AppStage } from './components/HeaderBar';
import { HelpDialog } from './components/HelpDialog';
import { CaseStudio } from './components/CaseStudio';
import { AngioSuite } from './components/AngioSuite';
import { MetricsModal } from './components/MetricsModal';

/** Which engines are running, in plain words. Shown under More → Settings on the procedure screen. */
function useSystemInfo(): SystemInfo {
  const [info, setInfo] = useState<SystemInfo>({ physics: 'Starting…', gpu: 'Checking…' });
  useEffect(() => {
    let cancelled = false;
    let physicsSettled = false;
    const read = (): SystemInfo => ({
      physics: isPhysicsWasmReady()
        ? 'Fast (WebAssembly)'
        : physicsSettled
          ? 'Standard (JavaScript)'
          : 'Starting…',
      gpu:
        isGpuAngioActive() || isWebGlDrrActive()
          ? 'Graphics card (WebGL 2)'
          : 'Processor (no graphics acceleration)',
    });
    const poll = () => {
      if (cancelled) return;
      const next = read();
      setInfo((prev) => (prev.physics === next.physics && prev.gpu === next.gpu ? prev : next));
    };
    void initPhysicsWasm().finally(() => {
      physicsSettled = true;
      poll();
    });
    const t = window.setInterval(poll, 1500);
    poll();
    return () => {
      cancelled = true;
      window.clearInterval(t);
    };
  }, []);
  return info;
}

/** True when the keystroke is going into a field the user is typing in. */
function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag !== 'INPUT') return false;
  // Sliders, checkboxes and buttons do not take text, so shortcuts stay live on them.
  const type = (target as HTMLInputElement).type;
  return !['range', 'checkbox', 'radio', 'button', 'submit', 'reset', 'file', 'color'].includes(type);
}

export default function App() {
  const builtInCases = useMemo(() => getBuiltInCases(), []);
  const [customCases, setCustomCases] = useState<ClinicalCase[]>([]);
  const [realCases, setRealCases] = useState<Record<string, ClinicalCase>>({});
  const [loadingCaseId, setLoadingCaseId] = useState<string | null>(null);
  const [realLoadError, setRealLoadError] = useState<string | null>(null);

  // Ordered case list: loaded real scans first, then synthetic arch-to-cortex cases, then imports
  const allCases = useMemo(() => {
    const loadedReal = REAL_CASE_SUMMARIES.map((s) => realCases[s.id]).filter(
      (c): c is ClinicalCase => Boolean(c)
    );
    return [...loadedReal, ...builtInCases, ...customCases];
  }, [builtInCases, customCases, realCases]);
  const userPickedCaseRef = useRef(false);

  const [stage, setStage] = useState<AppStage>('studio');
  const stageRef = useRef(stage);
  stageRef.current = stage;
  const [activeCase, setActiveCase] = useState<ClinicalCase>(() => builtInCases[0]);
  const [simState, setSimState] = useState<SimulationState>(() =>
    createInitialSimulationState(builtInCases[0])
  );

  const [showDebriefModal, setShowDebriefModal] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  // True when the current procedure was launched with "Watch demo"
  const [launchDemo, setLaunchDemo] = useState(false);
  const systemInfo = useSystemInfo();

  const openHelp = useCallback(() => setHelpOpen(true), []);
  const closeHelp = useCallback(() => setHelpOpen(false), []);

  // Procedural WebAudio soundscape of the angio room (strictly user-unlocked, defaults to muted)
  const audioEngine = useMemo(() => createCathLabAudio(), []);
  const [audioEnabled, setAudioEnabled] = useState(false);

  useEffect(() => {
    return () => {
      audioEngine.dispose();
    };
  }, [audioEngine]);

  // Smoothly quiet the continuous X-ray / pump hum whenever leaving the procedure for Cases
  const simStateRef = useRef(simState);
  simStateRef.current = simState;
  useEffect(() => {
    if (stage !== 'angio' && audioEnabled) {
      const s = simStateRef.current;
      audioEngine.update(
        {
          ...s,
          fluoroPedalDown: false,
          contrast: { ...s.contrast, dsaActive: false },
          coaxial: { ...s.coaxial, aspirationPumpOn: false },
        },
        performance.now()
      );
    }
  }, [stage, audioEnabled, audioEngine]);

  const handleToggleAudio = useCallback(() => {
    setAudioEnabled((prev) => {
      const next = !prev;
      if (next) audioEngine.unlock();
      audioEngine.setEnabled(next);
      return next;
    });
  }, [audioEngine]);

  // Procedure telemetry timeline & Baseline/Control DSA keyframe report recorder
  const reportDataRef = useRef<ProcedureReportData>(createEmptyProcedureReport(false));
  const [reportSnapshot, setReportSnapshot] = useState<ProcedureReportData>(() =>
    createEmptyProcedureReport(false)
  );

  const resetProcedureReport = useCallback((examModeUsed = false) => {
    const fresh = createEmptyProcedureReport(examModeUsed);
    reportDataRef.current = fresh;
    setReportSnapshot(fresh);
  }, []);

  const handleTimelineSample = useCallback((state: SimulationState) => {
    reportDataRef.current = appendTimelineSample(reportDataRef.current, state);
  }, []);

  const handleDsaKeyframeCaptured = useCallback(
    (kind: 'baseline' | 'control', dataUrl: string) => {
      const prev = reportDataRef.current;
      reportDataRef.current =
        kind === 'baseline'
          ? { ...prev, baselineDsaDataUrl: dataUrl }
          : { ...prev, controlDsaDataUrl: dataUrl };
    },
    []
  );

  const handleOpenDebrief = useCallback(() => {
    setReportSnapshot({
      ...reportDataRef.current,
      timeline: [...reportDataRef.current.timeline],
    });
    setShowDebriefModal(true);
  }, []);

  // Optional Chrome/Edge USB WebSerial DIY Hardware Rig state
  const webSerialSupported = useMemo(() => isWebSerialSupported(), []);
  const rigHandleRef = useRef<WebSerialRigHandle | null>(null);
  const rigPacketListenerRef = useRef<((pkt: DiyRigPacket) => void) | null>(null);
  const [rigConnecting, setRigConnecting] = useState(false);
  const [rigConnected, setRigConnected] = useState(false);
  const [rigPortLabel, setRigPortLabel] = useState('');
  const [rigError, setRigError] = useState<string | null>(null);

  // Echo live haptic force & wall stress back to connected USB hardware rig (throttled inside driver)
  useEffect(() => {
    if (!rigConnected || stage !== 'angio') return;
    rigHandleRef.current?.sendHaptics(
      simState.coaxial.hapticForceN,
      simState.coaxial.maxWallStress > 0.65
    );
  }, [rigConnected, stage, simState.coaxial.hapticForceN, simState.coaxial.maxWallStress]);

  // Cleanly disconnect WebSerial port on unmount
  useEffect(() => {
    return () => {
      void rigHandleRef.current?.disconnect();
      rigHandleRef.current = null;
    };
  }, []);

  const handleToggleUsbRig = useCallback(async () => {
    setRigError(null);
    if (rigHandleRef.current?.connected) {
      await rigHandleRef.current.disconnect();
      rigHandleRef.current = null;
      setRigConnected(false);
      setRigPortLabel('');
      return;
    }
    setRigConnecting(true);
    try {
      const handle = await connectWebSerialRig(
        (pkt) => {
          rigPacketListenerRef.current?.(pkt);
        },
        () => {
          rigHandleRef.current = null;
          setRigConnected(false);
          setRigPortLabel('');
        }
      );
      rigHandleRef.current = handle;
      setRigConnected(handle.connected);
      setRigPortLabel(handle.portLabel);
    } catch (err) {
      const name = err instanceof Error ? err.name : '';
      if (name !== 'NotFoundError' && name !== 'AbortError') {
        setRigError(err instanceof Error ? err.message : 'Unable to open USB serial port.');
      }
    } finally {
      setRigConnecting(false);
    }
  }, []);

  const usbRig = useMemo<UsbRigInfo>(
    () => ({
      supported: webSerialSupported,
      connected: rigConnected,
      connecting: rigConnecting,
      portLabel: rigPortLabel,
      error: rigError,
      onToggle: () => void handleToggleUsbRig(),
    }),
    [webSerialSupported, rigConnected, rigConnecting, rigPortLabel, rigError, handleToggleUsbRig]
  );

  // Help is one surface for the whole app. This listener is registered once, in the capture phase,
  // so it runs before the procedure screen's own key handling and before any dialog's Escape handler.
  const helpOpenRef = useRef(helpOpen);
  helpOpenRef.current = helpOpen;
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const isHelpKey =
        !e.ctrlKey && !e.metaKey && !e.altKey && (e.key === '?' || e.key.toLowerCase() === 'h');

      if (helpOpenRef.current) {
        if (e.key === 'Escape' || isHelpKey) {
          e.preventDefault();
          if (!e.repeat) setHelpOpen(false);
        }
        // While help is on top, keys must not drive the devices or close whatever is underneath.
        // (Key releases still get through, so nothing stays "held".)
        e.stopImmediatePropagation();
        return;
      }

      if (isHelpKey && !isTypingTarget(e.target)) {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!e.repeat) setHelpOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, []);

  // Esc closes Results (unless something on top of it, such as the CT check, already took the key)
  useEffect(() => {
    if (!showDebriefModal) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !isTypingTarget(e.target)) setShowDebriefModal(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showDebriefModal]);

  const activateCase = useCallback(
    (found: ClinicalCase) => {
      setActiveCase(found);
      setSimState(createInitialSimulationState(found));
      resetProcedureReport(false);
    },
    [resetProcedureReport]
  );

  const loadRealCase = useCallback(
    async (caseId: string, activate: boolean) => {
      const cached = realCases[caseId];
      if (cached) {
        if (activate) activateCase(cached);
        return;
      }
      setLoadingCaseId(caseId);
      setRealLoadError(null);
      try {
        const loaded = await loadRealClinicalCase(caseId);
        setRealCases((prev) => ({ ...prev, [caseId]: loaded }));
        if (activate) activateCase(loaded);
      } catch (err) {
        setRealLoadError(
          err instanceof Error ? err.message : 'Unable to load real clinical scan.'
        );
      } finally {
        setLoadingCaseId((cur) => (cur === caseId ? null : cur));
      }
    },
    [realCases, activateCase]
  );

  // Auto-load Real Patient Head CTA (TopCoW 2024) on startup
  useEffect(() => {
    const startupId = 'topcow_ct_004';
    let cancelled = false;
    setLoadingCaseId(startupId);
    loadRealClinicalCase(startupId)
      .then((loaded) => {
        if (cancelled) return;
        setRealCases((prev) => ({ ...prev, [startupId]: loaded }));
        // Never swap the case under a procedure that is already running
        if (!userPickedCaseRef.current && stageRef.current === 'studio') {
          activateCase(loaded);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setRealLoadError(err instanceof Error ? err.message : 'Unable to load real clinical scan.');
      })
      .finally(() => {
        if (!cancelled) setLoadingCaseId((cur) => (cur === startupId ? null : cur));
      });
    return () => {
      cancelled = true;
    };
  }, [activateCase]);

  const handleSelectCase = useCallback(
    (caseId: string) => {
      userPickedCaseRef.current = true;
      const found = allCases.find((c) => c.id === caseId);
      if (found) {
        activateCase(found);
        return;
      }
      if (REAL_CASE_SUMMARIES.some((s) => s.id === caseId)) {
        void loadRealCase(caseId, true);
      }
    },
    [allCases, activateCase, loadRealCase]
  );

  const handleImportCustomCase = useCallback(
    (customCase: ClinicalCase) => {
      userPickedCaseRef.current = true;
      setCustomCases((prev) => [...prev, customCase]);
      setActiveCase(customCase);
      setSimState(createInitialSimulationState(customCase));
      resetProcedureReport(false);
    },
    [resetProcedureReport]
  );

  const handleLaunchAngioSuite = useCallback(
    (configuredCase: ClinicalCase, examMode = false, options?: { demo?: boolean }) => {
      setPrefs({ welcomed: true });
      // The demo never runs in exam mode
      const demo = Boolean(options?.demo) && !examMode;
      setLaunchDemo(demo);
      setActiveCase(configuredCase);
      const initial = createInitialSimulationState(configuredCase);
      setSimState({
        ...initial,
        examMode,
        show3DOverlayOnFluoro: examMode ? false : initial.show3DOverlayOnFluoro,
        proctorEnabled: examMode ? false : initial.proctorEnabled,
        // "Watch demo": the procedure opens with the demo already running. The procedure screen
        // also gets `startWithDemo`, but switching it on after mounting can lose a race with the
        // first physics frame, so the state it mounts with already says so.
        autopilotActive: demo,
        autopilotPhase: demo ? 'Starting Autonomous Thrombectomy Demo...' : initial.autopilotPhase,
      });
      resetProcedureReport(examMode);
      setShowDebriefModal(false);
      setStage('angio');
    },
    [resetProcedureReport]
  );

  const handleToggleExamMode = useCallback(() => {
    setSimState((prev) => {
      const nextExam = !prev.examMode;
      if (nextExam) {
        reportDataRef.current = { ...reportDataRef.current, examModeUsed: true };
      }
      return {
        ...prev,
        examMode: nextExam,
        autopilotActive: nextExam ? false : prev.autopilotActive,
        autopilotPhase: nextExam ? 'Exam mode' : prev.autopilotPhase,
        show3DOverlayOnFluoro: nextExam ? false : prev.show3DOverlayOnFluoro,
        proctorEnabled: nextExam ? false : prev.proctorEnabled,
      };
    });
  }, []);

  const handleResetCase = useCallback(() => {
    const keepExam = Boolean(simStateRef.current.examMode);
    const initial = createInitialSimulationState(activeCase);
    setSimState({
      ...initial,
      examMode: keepExam,
      show3DOverlayOnFluoro: keepExam ? false : initial.show3DOverlayOnFluoro,
      proctorEnabled: keepExam ? false : initial.proctorEnabled,
    });
    resetProcedureReport(keepExam);
    setLaunchDemo(false);
    setShowDebriefModal(false);
  }, [activeCase, resetProcedureReport]);

  const handleExitToCases = useCallback(() => {
    setShowDebriefModal(false);
    setLaunchDemo(false);
    setStage('studio');
  }, []);

  const activeCaseIndex = allCases.findIndex((c) => c.id === activeCase.id);
  const hasNextCase = allCases.length > 1;

  const handleNextCase = useCallback(() => {
    if (allCases.length === 0) return;
    const keepExam = Boolean(simStateRef.current.examMode);
    const nextIdx = activeCaseIndex >= 0 ? (activeCaseIndex + 1) % allCases.length : 0;
    const next = allCases[nextIdx];
    const initial = createInitialSimulationState(next);
    setActiveCase(next);
    setSimState({
      ...initial,
      examMode: keepExam,
      show3DOverlayOnFluoro: keepExam ? false : initial.show3DOverlayOnFluoro,
      proctorEnabled: keepExam ? false : initial.proctorEnabled,
    });
    resetProcedureReport(keepExam);
    setLaunchDemo(false);
    setShowDebriefModal(false);
    setStage('angio');
  }, [allCases, activeCaseIndex, resetProcedureReport]);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-canvas text-ink-1">
      {stage === 'studio' ? (
        <>
          <HeaderBar onOpenHelp={openHelp} />
          <CaseStudio
            cases={allCases}
            realSummaries={REAL_CASE_SUMMARIES}
            loadingCaseId={loadingCaseId}
            loadError={realLoadError}
            activeCase={activeCase}
            onSelectCase={handleSelectCase}
            onImportCustomCase={handleImportCustomCase}
            onLaunchAngioSuite={handleLaunchAngioSuite}
            onOpenHelp={openHelp}
          />
        </>
      ) : (
        <main className="flex min-h-0 flex-1 flex-col">
          <AngioSuite
            clinicalCase={activeCase}
            simState={simState}
            onSimStateChange={setSimState}
            onResetCase={handleResetCase}
            onOpenDebrief={handleOpenDebrief}
            onOpenHelp={openHelp}
            onExitToCases={handleExitToCases}
            startWithDemo={launchDemo}
            paused={showDebriefModal}
            audioEnabled={audioEnabled}
            onToggleAudio={handleToggleAudio}
            usbRig={usbRig}
            systemInfo={systemInfo}
            rigPacketListenerRef={rigPacketListenerRef}
            audioEngine={audioEngine}
            onToggleExamMode={handleToggleExamMode}
            onTimelineSample={handleTimelineSample}
            onDsaKeyframeCaptured={handleDsaKeyframeCaptured}
          />
        </main>
      )}

      {/* Results */}
      <MetricsModal
        open={showDebriefModal}
        clinicalCase={activeCase}
        metrics={simState.metrics}
        reportData={reportSnapshot}
        skinDose={simState.skinDose}
        perforation={simState.perforation}
        hasNextCase={hasNextCase}
        onContinue={() => setShowDebriefModal(false)}
        onRetry={handleResetCase}
        onNextCase={handleNextCase}
        onBackToStudio={handleExitToCases}
      />

      {/* The one help surface, on top of everything else */}
      <HelpDialog open={helpOpen} onClose={closeHelp} />
    </div>
  );
}
