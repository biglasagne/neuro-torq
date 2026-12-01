import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Usb, X } from 'lucide-react';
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
import { HeaderBar, type AppStage } from './components/HeaderBar';
import { CaseStudio } from './components/CaseStudio';
import { AngioSuite } from './components/AngioSuite';
import { MetricsModal } from './components/MetricsModal';

const SHORTCUT_ITEMS: Array<{ keys: string; action: string }> = [
  { keys: 'W / S · ↑ / ↓', action: 'Advance / retract active device (Shift = fine)' },
  { keys: 'A / D · ← / →', action: 'Torque wire J-tip or 6F 35° aspiration bevel' },
  { keys: '1 – 5', action: 'Select: 1 BGC · 2 Asp · 3 Micro · 4 Wire · 5 Stent' },
  { keys: 'Space (hold)', action: 'Live Fluoroscopy foot pedal (release for LIH)' },
  { keys: 'C (hold)', action: 'Inject iodine contrast through active catheter' },
  { keys: 'X  ·  R', action: 'X: DSA Cine · R: Angle-tracking 3D Roadmap' },
  { keys: 'B  ·  V  ·  U', action: 'B: BGC balloon · V: Vacuum · U: Deploy stent' },
  { keys: 'Shift + V', action: 'Toggle Static vs Cyclic 2 Hz aspiration' },
  { keys: 'Shift + U', action: 'Toggle Active Push-and-Fluff stent flare (+35%)' },
  { keys: 'Mouse · ? / H', action: 'Drag: C-arm · Shift+drag: pan · Wheel: FOV' },
];

/** Backend capability readout (WASM 1D+3D Micro-CFD + GPU Polychromatic Angio) shown in Controls & Guide. */
function useSystemInfo(): { physics: string; gpu: string } {
  const [info, setInfo] = useState({ physics: 'Starting…', gpu: 'Detecting…' });
  useEffect(() => {
    let cancelled = false;
    const resolveGpu = () =>
      isGpuAngioActive()
        ? 'GPU (WebGL2 Polychromatic)'
        : isWebGlDrrActive()
          ? 'GPU (WebGL2)'
          : 'CPU';
    void initPhysicsWasm().finally(() => {
      if (!cancelled) {
        setInfo((prev) => ({
          ...prev,
          physics: isPhysicsWasmReady() ? 'WASM (1D + 3D Micro-CFD)' : 'JavaScript',
        }));
      }
    });
    const poll = () => {
      if (cancelled) return;
      setInfo((prev) => ({
        physics: isPhysicsWasmReady()
          ? 'WASM (1D + 3D Micro-CFD)'
          : prev.physics === 'Starting…'
            ? prev.physics
            : 'JavaScript',
        gpu: resolveGpu(),
      }));
    };
    const t = window.setInterval(poll, 1500);
    poll();
    return () => {
      cancelled = true;
      window.clearInterval(t);
    };
  }, []);
  return info;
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
  const [activeCase, setActiveCase] = useState<ClinicalCase>(() => builtInCases[0]);
  const [simState, setSimState] = useState<SimulationState>(() =>
    createInitialSimulationState(builtInCases[0])
  );

  const [showDebriefModal, setShowDebriefModal] = useState(false);
  const [showHelpModal, setShowHelpModal] = useState(false);
  const systemInfo = useSystemInfo();

  // Procedural WebAudio cath-lab soundscape (strictly user-unlocked, defaults to muted)
  const audioEngine = useMemo(() => createCathLabAudio(), []);
  const [audioEnabled, setAudioEnabled] = useState(false);

  useEffect(() => {
    return () => {
      audioEngine.dispose();
    };
  }, [audioEngine]);

  // Smoothly quiet continuous fluoro/pump hum whenever leaving the Angio Suite for Case Studio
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

  // Global keyboard shortcut: `?` or `H` toggles Quick Controls modal (in Studio) and `Esc` closes modals
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable) {
        return;
      }
      if (e.key === 'Escape') {
        if (showHelpModal) setShowHelpModal(false);
        else if (showDebriefModal) setShowDebriefModal(false);
        return;
      }
      if (stage === 'studio' && (e.key === '?' || (e.key.toLowerCase() === 'h' && !e.ctrlKey && !e.metaKey))) {
        e.preventDefault();
        setShowHelpModal((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [stage, showHelpModal, showDebriefModal]);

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
        if (!userPickedCaseRef.current) {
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
    (configuredCase: ClinicalCase, examMode = false) => {
      setActiveCase(configuredCase);
      const initial = createInitialSimulationState(configuredCase);
      setSimState({
        ...initial,
        examMode,
        show3DOverlayOnFluoro: examMode ? false : initial.show3DOverlayOnFluoro,
        proctorEnabled: examMode ? false : initial.proctorEnabled,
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
        autopilotPhase: nextExam ? 'Blind Exam Mode' : prev.autopilotPhase,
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
    setShowDebriefModal(false);
  }, [activeCase, resetProcedureReport]);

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
    setShowDebriefModal(false);
    setStage('angio');
  }, [allCases, activeCaseIndex, resetProcedureReport]);

  return (
    <div className="h-screen w-screen flex flex-col bg-[#090c10] text-slate-100 overflow-hidden">
      <HeaderBar
        stage={stage}
        onChangeStage={setStage}
        activeCase={activeCase}
        simState={simState}
        audioEnabled={audioEnabled}
        onToggleAudio={handleToggleAudio}
        onOpenHelp={() => setShowHelpModal(true)}
        onOpenDebrief={handleOpenDebrief}
      />

      {stage === 'studio' ? (
        <CaseStudio
          cases={allCases}
          realSummaries={REAL_CASE_SUMMARIES}
          loadingCaseId={loadingCaseId}
          loadError={realLoadError}
          activeCase={activeCase}
          onSelectCase={handleSelectCase}
          onImportCustomCase={handleImportCustomCase}
          onLaunchAngioSuite={handleLaunchAngioSuite}
        />
      ) : (
        <AngioSuite
          clinicalCase={activeCase}
          simState={simState}
          onSimStateChange={setSimState}
          onResetCase={handleResetCase}
          onOpenDebrief={handleOpenDebrief}
          onOpenHelp={() => setShowHelpModal(true)}
          rigPacketListenerRef={rigPacketListenerRef}
          audioEngine={audioEngine}
          onToggleExamMode={handleToggleExamMode}
          onTimelineSample={handleTimelineSample}
          onDsaKeyframeCaptured={handleDsaKeyframeCaptured}
        />
      )}

      {/* Clinical Proficiency & Case Debrief Modal */}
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
        onBackToStudio={() => {
          setShowDebriefModal(false);
          setStage('studio');
        }}
      />

      {/* Zero-scroll Unified Controls & Guide Modal */}
      {showHelpModal && (
        <div
          className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-3"
          onClick={() => setShowHelpModal(false)}
        >
          <div
            className="w-full max-w-3xl max-h-[92vh] flex flex-col rounded-lg bg-[#11161f] border border-[#324156] shadow-[0_20px_60px_rgba(0,0,0,0.7)] overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-2.5 border-b border-[#252f3f] flex items-center justify-between shrink-0">
              <div>
                <h2 className="text-[14.5px] font-semibold text-slate-50 leading-tight">
                  Controls &amp; Clinical Workflow Guide
                </h2>
                <p className="text-[11px] text-slate-400">
                  Press <kbd className="font-mono text-slate-300">?</kbd> or{' '}
                  <kbd className="font-mono text-slate-300">Esc</kbd> anytime to close
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowHelpModal(false)}
                className="w-7 h-7 rounded-md flex items-center justify-center text-slate-400 hover:text-slate-100 hover:bg-[#1b2230]"
                title="Close"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-4 space-y-3 overflow-y-auto">
              {/* Compact 2-Column Keyboard & Mouse Controls */}
              <div>
                <div className="hosp-zone-label mb-1.5">Keyboard &amp; Mouse</div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                  {SHORTCUT_ITEMS.map((item) => (
                    <div
                      key={item.keys}
                      className="flex items-center justify-between gap-2.5 px-2.5 py-1.5 rounded-md bg-[#0e131a] border border-[#252f3f]"
                    >
                      <kbd className="px-1.5 py-0.5 rounded bg-[#19212e] border border-[#324156] text-[10.5px] font-mono font-semibold text-[#8cc0ea] shrink-0">
                        {item.keys}
                      </kbd>
                      <span className="text-[11.5px] text-slate-300 text-right leading-tight">
                        {item.action}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Concise 2-Column Clinical Techniques */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div className="rounded-md bg-[#0e131a] border border-[#252f3f] p-2.5">
                  <div className="text-[12.5px] font-semibold text-slate-100 mb-1">
                    Stentriever (Solumbra) Workflow
                  </div>
                  <ol className="text-[11.5px] text-slate-300 space-y-0.5 list-decimal list-inside leading-snug">
                    <li>Run Baseline DSA (X) and capture Roadmap (R).</li>
                    <li>Steer 0.014″ wire (4) across clot with A/D torque.</li>
                    <li>Track Microcatheter (3) distal to the thrombus.</li>
                    <li>Advance 6F Aspiration (2) up to proximal clot face.</li>
                    <li>Deploy Stent (U), wait for integration, then inflate BGC (B), start Vacuum (V), and pull slowly (S).</li>
                  </ol>
                </div>
                <div className="rounded-md bg-[#0e131a] border border-[#252f3f] p-2.5">
                  <div className="text-[12.5px] font-semibold text-slate-100 mb-1">
                    ADAPT Direct Aspiration &amp; Safety
                  </div>
                  <ul className="text-[11.5px] text-slate-300 space-y-0.5 list-disc list-inside leading-snug">
                    <li>Track 6F Aspiration (2) within 2–6 mm and align its 35° bevel (A/D) to the clot face.</li>
                    <li>Engage Vacuum (V); switch to <strong>Cyclic 2Hz (Shift+V)</strong> if a firm clot stalls at the rim.</li>
                    <li>Inflate BGC Balloon (B) before retrieval to prevent distal emboli and limit M1 perforator shift.</li>
                    <li>Use <strong>Replay DSA</strong> to scrub phases, view <strong>iFlow</strong> perfusion, or set an arterial Roadmap.</li>
                    <li>Click <strong>Auto Demo</strong> anytime to watch a full procedure; any key takes over immediately.</li>
                  </ul>
                </div>
              </div>

              {/* Bottom System & Hardware Strip */}
              <div className="rounded-md bg-[#0e131a] border border-[#252f3f] px-3 py-2">
                <div className="hosp-zone-label mb-1.5">System &amp; Hardware</div>
                <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 text-[11.5px]">
                  <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1">
                    <span>
                      <span className="text-slate-500 mr-1">Physics:</span>
                      <span className="font-mono text-slate-200">{systemInfo.physics}</span>
                    </span>
                    <span>
                      <span className="text-slate-500 mr-1">X-ray:</span>
                      <span className="font-mono text-slate-200">{systemInfo.gpu}</span>
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <Usb className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    <span className="text-slate-300">DIY Hardware Rig</span>
                    {rigConnected && rigPortLabel && (
                      <span className="font-mono text-[10.5px] text-[#4ec99a]">· {rigPortLabel}</span>
                    )}
                    {webSerialSupported ? (
                      <button
                        type="button"
                        onClick={() => void handleToggleUsbRig()}
                        disabled={rigConnecting}
                        className={`hosp-btn h-7 px-2.5 text-[11px] shrink-0 ${
                          rigConnected ? 'hosp-btn-ok' : ''
                        }`}
                      >
                        {rigConnecting
                          ? 'Connecting…'
                          : rigConnected
                            ? 'Disconnect'
                            : 'Connect USB Rig'}
                      </button>
                    ) : (
                      <span className="text-[10.5px] font-mono text-slate-500">
                        Chrome / Edge USB WebSerial ready
                      </span>
                    )}
                  </div>
                </div>
                {rigError && <div className="mt-1 text-[11px] text-[#f0a8a8]">{rigError}</div>}
              </div>
            </div>

            <div className="px-4 py-2 border-t border-[#252f3f] flex items-center justify-between gap-2 shrink-0">
              <a
                href="./docs/"
                target="_blank"
                rel="noopener noreferrer"
                className="hosp-btn h-8 px-3 text-[12px] inline-flex items-center gap-1.5 text-slate-200 hover:text-white"
              >
                <BookOpen className="w-3.5 h-3.5 text-[#5aa8ff]" />
                Full Illustrated User Manual ↗
              </a>
              <button
                type="button"
                onClick={() => setShowHelpModal(false)}
                className="hosp-btn hosp-btn-primary h-8 px-4 text-[12.5px]"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
