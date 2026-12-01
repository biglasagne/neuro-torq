import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Orbit, RotateCcw, Scan, X } from 'lucide-react';
import type { CArmAngles, ClinicalCase, SimulationState } from '../types/simulation';

export interface DsaToolsPatch {
  pixelShiftX?: number;
  pixelShiftY?: number;
  landmarkMix?: number;
}

export interface CArmPanelProps {
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  showCArmRays: boolean;
  contrastRateMlPerSec: number;
  onToggleCArmRays: () => void;
  onChangeContrastRate: (rate: number) => void;
  onChangeContrastSource: (source: 'bgc' | 'aspiration' | 'microcatheter') => void;
  onUpdatePlaneA: (angles: CArmAngles) => void;
  onUpdatePlaneB: (angles: CArmAngles) => void;
  onApplyPreset: (planeA: CArmAngles, planeB?: CArmAngles) => void;
  onToggle3DOverlay: () => void;
  onToggleVesselLabels: () => void;
  onSetDsaTools: (patch: DsaToolsPatch) => void;
  onStart3draSpin?: () => void;
  onStartDynaCtSpin?: () => void;
  onTriggerDrill?: (kind: 'vasospasm' | 'perforation') => void;
  onResetCase: () => void;
  onClose: () => void;
}

const FOV_OPTIONS = [32, 22, 16, 11];
const CONTRAST_RATES = [3, 5, 8];

function formatLaoRao(deg: number): string {
  const r = Math.round(deg);
  if (r === 0) return 'AP 0°';
  return r > 0 ? `LAO ${r}°` : `RAO ${Math.abs(r)}°`;
}

function formatCranCaud(deg: number): string {
  const r = Math.round(deg);
  if (r === 0) return '0°';
  return r > 0 ? `CRAN ${r}°` : `CAUD ${Math.abs(r)}°`;
}

const SectionTitle: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
    {children}
  </div>
);

export const CArmPanel: React.FC<CArmPanelProps> = ({
  clinicalCase,
  simState,
  showCArmRays,
  contrastRateMlPerSec,
  onToggleCArmRays,
  onChangeContrastRate,
  onChangeContrastSource,
  onUpdatePlaneA,
  onUpdatePlaneB,
  onApplyPreset,
  onToggle3DOverlay,
  onToggleVesselLabels,
  onSetDsaTools,
  onStart3draSpin,
  onStartDynaCtSpin,
  onTriggerDrill,
  onResetCase,
  onClose,
}) => {
  const [selectedPlane, setSelectedPlane] = useState<'A' | 'B'>('A');
  const [confirmReset, setConfirmReset] = useState<boolean>(false);
  const confirmTimerRef = useRef<number | null>(null);
  const activeAngles = selectedPlane === 'A' ? simState.planeA : simState.planeB;
  const updateActiveAngles = selectedPlane === 'A' ? onUpdatePlaneA : onUpdatePlaneB;
  const { contrast } = simState;

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
    };
  }, []);

  const handleResetAngles = () => {
    const rec =
      selectedPlane === 'A' ? clinicalCase.recommendedPlaneA : clinicalCase.recommendedPlaneB;
    updateActiveAngles({ ...rec });
  };

  const handleResetCaseClick = () => {
    if (!confirmReset) {
      setConfirmReset(true);
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = window.setTimeout(() => {
        setConfirmReset(false);
        confirmTimerRef.current = null;
      }, 3000);
      return;
    }
    if (confirmTimerRef.current !== null) {
      window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = null;
    }
    setConfirmReset(false);
    onResetCase();
  };

  const pixelShiftX = contrast.pixelShiftX ?? 0;
  const pixelShiftY = contrast.pixelShiftY ?? 0;
  const landmarkPct = Math.round((contrast.landmarkMix ?? 0.08) * 100);
  const spinMode = simState.dynaCt?.spinMode ?? 'idle';
  const psdMgy = Math.round(simState.skinDose?.peakSkinDoseMgy ?? 0);
  const psdHigh = psdMgy >= 2000;
  const psdWarn = psdMgy >= 800 && !psdHigh;
  const alaraAdvice = simState.skinDose?.alaraAdvice ?? null;

  const presets: Array<{
    label: string;
    planeA: Partial<CArmAngles>;
    planeB?: Partial<CArmAngles>;
  }> = [
    { label: 'Working', planeA: clinicalCase.recommendedPlaneA, planeB: clinicalCase.recommendedPlaneB },
    { label: 'AP Townes', planeA: { laoRao: 0, cranCaud: 15, panX: 0, panY: 0 } },
    { label: 'Lateral', planeA: { laoRao: 90, cranCaud: 0, panX: 0, panY: 0 } },
    { label: 'R-M1 Working', planeA: { laoRao: -16, cranCaud: 12, fovCm: 22, panX: 0, panY: 0 } },
    { label: 'L-M2 Working', planeA: { laoRao: 20, cranCaud: 14, fovCm: 22, panX: 0, panY: 0 } },
    { label: 'Basilar Tip', planeA: { laoRao: 0, cranCaud: 24, fovCm: 16, panX: 0, panY: 0 } },
    { label: 'Arch LAO 35°', planeA: { laoRao: 35, cranCaud: 0, fovCm: 32, panX: 0, panY: -45 } },
  ];

  const isPresetActive = (p: (typeof presets)[number]): boolean => {
    const target = p.planeB ? simState.planeA : activeAngles;
    const matchLao =
      p.planeA.laoRao === undefined || Math.abs(target.laoRao - p.planeA.laoRao) <= 1.5;
    const matchCran =
      p.planeA.cranCaud === undefined || Math.abs(target.cranCaud - p.planeA.cranCaud) <= 1.5;
    const matchFov =
      p.planeA.fovCm === undefined || Math.abs(target.fovCm - p.planeA.fovCm) <= 0.5;
    const matchPanY =
      p.planeA.panY === undefined || Math.abs(target.panY - p.planeA.panY) <= 5;
    if (!matchLao || !matchCran || !matchFov || !matchPanY) return false;
    if (p.planeB) {
      const b = simState.planeB;
      const bLao = p.planeB.laoRao === undefined || Math.abs(b.laoRao - p.planeB.laoRao) <= 1.5;
      const bCran =
        p.planeB.cranCaud === undefined || Math.abs(b.cranCaud - p.planeB.cranCaud) <= 1.5;
      return bLao && bCran;
    }
    return true;
  };

  const applyPreset = (p: (typeof presets)[number]) => {
    const nextA: CArmAngles = { ...simState.planeA, ...p.planeA };
    const nextB: CArmAngles | undefined = p.planeB ? { ...simState.planeB, ...p.planeB } : undefined;
    if (selectedPlane === 'B' && !p.planeB) {
      onUpdatePlaneB({ ...simState.planeB, ...p.planeA });
      return;
    }
    onApplyPreset(nextA, nextB);
  };

  const toggleBtn = (active: boolean) =>
    `hosp-btn h-8 px-2.5 text-[12px] ${active ? 'hosp-btn-active' : ''}`;

  return (
    <div className="w-[430px] max-w-[94vw] max-h-full flex flex-col rounded-lg bg-[#11161f] border border-[#324156] shadow-[0_10px_30px_rgba(0,0,0,0.6)] overflow-hidden select-none">
      <div className="h-10 px-3 flex items-center justify-between border-b border-[#252f3f] shrink-0">
        <span className="text-[13px] font-semibold text-slate-100">C-Arm &amp; DSA Tools</span>
        <button
          type="button"
          onClick={onClose}
          className="w-7 h-7 rounded flex items-center justify-center text-slate-400 hover:text-slate-100 hover:bg-[#1b2230]"
          title="Close"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="overflow-y-auto p-3 space-y-3.5">
        {/* Plane + presets */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <SectionTitle>Working views</SectionTitle>
            <div className="flex items-center gap-1 -mt-1.5">
              {(['A', 'B'] as const).map((pl) => (
                <button
                  key={pl}
                  type="button"
                  onClick={() => setSelectedPlane(pl)}
                  className={toggleBtn(selectedPlane === pl)}
                >
                  Plane {pl}
                </button>
              ))}
              <button
                type="button"
                onClick={handleResetAngles}
                title={`Restore recommended working angles for Plane ${selectedPlane}`}
                className="hosp-btn h-8 px-2 text-[11.5px] text-slate-300"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset Angles</span>
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {presets.map((p) => {
              const matched = isPresetActive(p);
              return (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => applyPreset(p)}
                  className={`hosp-btn h-8 px-2.5 text-[12px] ${matched ? 'hosp-btn-active' : ''}`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Angles */}
        <div className="grid grid-cols-2 gap-x-5 gap-y-3">
          <div>
            <div className="flex items-center justify-between text-[12px] mb-1">
              <span className="text-slate-400">LAO / RAO</span>
              <span className="font-mono text-slate-100 tabular-nums">
                {formatLaoRao(activeAngles.laoRao)}
              </span>
            </div>
            <input
              type="range"
              min={-90}
              max={90}
              step={1}
              value={Math.round(activeAngles.laoRao)}
              onChange={(e) => updateActiveAngles({ ...activeAngles, laoRao: Number(e.target.value) })}
              className="cath-slider"
            />
          </div>
          <div>
            <div className="flex items-center justify-between text-[12px] mb-1">
              <span className="text-slate-400">CRAN / CAUD</span>
              <span className="font-mono text-slate-100 tabular-nums">
                {formatCranCaud(activeAngles.cranCaud)}
              </span>
            </div>
            <input
              type="range"
              min={-45}
              max={45}
              step={1}
              value={Math.round(activeAngles.cranCaud)}
              onChange={(e) => updateActiveAngles({ ...activeAngles, cranCaud: Number(e.target.value) })}
              className="cath-slider"
            />
          </div>
          <div className="min-w-0">
            <div className="text-[12px] text-slate-400 mb-1">Field of view</div>
            <div className="grid grid-cols-4 gap-1">
              {FOV_OPTIONS.map((fov) => (
                <button
                  key={fov}
                  type="button"
                  onClick={() => updateActiveAngles({ ...activeAngles, fovCm: fov })}
                  className={`hosp-btn h-8 px-1 text-[10.5px] font-mono whitespace-nowrap ${
                    Math.round(activeAngles.fovCm) === fov ? 'hosp-btn-active' : ''
                  }`}
                >
                  {fov} cm
                </button>
              ))}
            </div>
          </div>
          <div>
            <div className="flex items-center justify-between text-[12px] mb-1">
              <span className="text-slate-400">Collimation X / Y</span>
              <span className="font-mono text-slate-300 tabular-nums">
                {Math.round(activeAngles.collimationX * 100)} / {Math.round(activeAngles.collimationY * 100)}%
              </span>
            </div>
            <div className="space-y-2.5 pt-1">
              <input
                type="range"
                min={0}
                max={0.42}
                step={0.02}
                value={activeAngles.collimationX}
                onChange={(e) => updateActiveAngles({ ...activeAngles, collimationX: Number(e.target.value) })}
                className="cath-slider cath-slider-amber"
              />
              <input
                type="range"
                min={0}
                max={0.42}
                step={0.02}
                value={activeAngles.collimationY}
                onChange={(e) => updateActiveAngles({ ...activeAngles, collimationY: Number(e.target.value) })}
                className="cath-slider cath-slider-amber"
              />
            </div>
          </div>
        </div>

        {/* 3D Imaging & ALARA Skin Dose */}
        <div className="rounded-md border border-[#252f3f] bg-[#0e131a] p-2.5">
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-500">
              3D Imaging &amp; ALARA
            </div>
            <span
              title="Cranial Peak Skin Dose (CAREguard deterministic threshold: 2000 mGy)"
              className={`px-1.5 py-[1px] rounded border font-mono text-[10.5px] tabular-nums font-semibold ${
                psdHigh
                  ? 'border-[#cf4a4a]/75 bg-[#2a1215] text-[#fca5a5]'
                  : psdWarn
                    ? 'border-[#d99b26]/70 bg-[#241b0b] text-[#f3ca74]'
                    : 'border-[#2c384a] bg-[#141b26] text-slate-300'
              }`}
            >
              PSD {psdMgy} mGy
            </span>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={onStart3draSpin}
              disabled={!onStart3draSpin || spinMode !== 'idle' || simState.autopilotActive}
              title="Run 200° 3D Rotational Angiography spin and snap Plane A to optimal working angle"
              className={`hosp-btn h-8 px-2.5 text-[11.5px] ${
                spinMode === '3dra' ? 'hosp-btn-active' : ''
              }`}
            >
              <Orbit className="w-3.5 h-3.5 text-[#8cc0ea] shrink-0" />
              <span>{spinMode === '3dra' ? '3DRA Spinning…' : '3DRA Angle Spin'}</span>
            </button>
            <button
              type="button"
              onClick={onStartDynaCtSpin}
              disabled={!onStartDynaCtSpin || spinMode !== 'idle' || simState.autopilotActive}
              title="Run 200° flat-panel cone-beam CT spin and open Table-Side syngo DynaCT"
              className={`hosp-btn h-8 px-2.5 text-[11.5px] ${
                spinMode === 'dynact' ? 'hosp-btn-active' : ''
              }`}
            >
              <Scan className="w-3.5 h-3.5 text-[#8cc0ea] shrink-0" />
              <span>{spinMode === 'dynact' ? 'Reconstructing…' : 'Table-Side DynaCT'}</span>
            </button>
          </div>
          {alaraAdvice && (
            <div className="mt-1.5 text-[11px] text-[#f3ca74] leading-snug">{alaraAdvice}</div>
          )}
        </div>

        {/* DSA tools */}
        <div className="rounded-md border border-[#252f3f] bg-[#0e131a] p-2.5">
          <div className="flex items-center justify-between">
            <SectionTitle>DSA image tools</SectionTitle>
            <button
              type="button"
              onClick={() => onSetDsaTools({ pixelShiftX: 0, pixelShiftY: 0 })}
              className="hosp-btn h-7 px-2.5 text-[11.5px] -mt-1.5"
              title="Re-register the subtraction mask to cancel bone-edge ghosting"
            >
              Auto Pixel Shift
            </button>
          </div>
          <div className="grid grid-cols-3 gap-x-3 gap-y-2">
            <div>
              <div className="flex justify-between text-[11.5px] mb-1">
                <span className="text-slate-400">Shift ΔX</span>
                <span className="font-mono text-slate-200 tabular-nums">{pixelShiftX.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.25}
                value={pixelShiftX}
                onChange={(e) => onSetDsaTools({ pixelShiftX: Number(e.target.value) })}
                className="cath-slider"
              />
            </div>
            <div>
              <div className="flex justify-between text-[11.5px] mb-1">
                <span className="text-slate-400">Shift ΔY</span>
                <span className="font-mono text-slate-200 tabular-nums">{pixelShiftY.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.25}
                value={pixelShiftY}
                onChange={(e) => onSetDsaTools({ pixelShiftY: Number(e.target.value) })}
                className="cath-slider"
              />
            </div>
            <div>
              <div className="flex justify-between text-[11.5px] mb-1">
                <span className="text-slate-400">Landmarking</span>
                <span className="font-mono text-slate-200 tabular-nums">{landmarkPct}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={25}
                step={1}
                value={landmarkPct}
                onChange={(e) => onSetDsaTools({ landmarkMix: Number(e.target.value) / 100 })}
                className="cath-slider"
              />
            </div>
          </div>
        </div>

        {/* Injection */}
        <div>
          <SectionTitle>Contrast injection</SectionTitle>
          <div className="flex items-center gap-1.5 flex-wrap">
            {CONTRAST_RATES.map((rate) => (
              <button
                key={rate}
                type="button"
                onClick={() => onChangeContrastRate(rate)}
                className={`${toggleBtn(contrastRateMlPerSec === rate)} font-mono`}
              >
                {rate} mL/s
              </button>
            ))}
            <select
              value={contrast.sourceDevice}
              onChange={(e) =>
                onChangeContrastSource(e.target.value as 'bgc' | 'aspiration' | 'microcatheter')
              }
              title="Injection catheter"
              className="h-8 px-2 rounded-md bg-[#19212e] border border-[#263142] text-[12px] text-slate-200 outline-none ml-auto"
            >
              <option value="bgc">via 8F BGC</option>
              <option value="aspiration">via 6F Aspiration</option>
              <option value="microcatheter">via Microcatheter</option>
            </select>
          </div>
        </div>

        {/* Teaching overlays */}
        <div>
          <SectionTitle>Teaching overlays</SectionTitle>
          <div className="flex gap-1.5 flex-wrap">
            <button type="button" onClick={onToggle3DOverlay} className={toggleBtn(simState.show3DOverlayOnFluoro)}>
              3D Vessel Overlay
            </button>
            <button type="button" onClick={onToggleCArmRays} className={toggleBtn(showCArmRays)}>
              C-Arm Beams in 3D
            </button>
            <button type="button" onClick={onToggleVesselLabels} className={toggleBtn(simState.showVesselLabels)}>
              Vessel Labels
            </button>
          </div>
        </div>
      </div>

      <div className="px-3 py-2 border-t border-[#252f3f] shrink-0 flex items-center justify-between gap-2">
        {confirmReset ? (
          <span className="text-[11px] text-[#fca5a5]">
            Click again within 3s to confirm full case reset
          </span>
        ) : (
          <div className="flex items-center gap-1.5">
            {onTriggerDrill && (
              <>
                <button
                  type="button"
                  onClick={() => onTriggerDrill('vasospasm')}
                  disabled={Boolean(simState.examMode || simState.autopilotActive)}
                  title={
                    simState.examMode
                      ? 'Crisis drills are disabled in Blind Exam Mode'
                      : 'Launch catheter-induced mechanical vasospasm drill (rescue with IA Verapamil)'
                  }
                  className="hosp-btn h-7 px-2 text-[11px] text-slate-300 disabled:opacity-40"
                >
                  Spasm Drill
                </button>
                <button
                  type="button"
                  onClick={() => onTriggerDrill('perforation')}
                  disabled={Boolean(simState.examMode || simState.autopilotActive)}
                  title={
                    simState.examMode
                      ? 'Crisis drills are disabled in Blind Exam Mode'
                      : 'Launch vessel perforation & SAH drill (rescue with BGC tamponade + DynaCT)'
                  }
                  className="hosp-btn h-7 px-2 text-[11px] text-slate-300 disabled:opacity-40"
                >
                  Perf. Drill
                </button>
              </>
            )}
          </div>
        )}
        <button
          type="button"
          onClick={handleResetCaseClick}
          className={`hosp-btn h-8 px-3 text-[12px] shrink-0 ${
            confirmReset
              ? 'bg-[#7f1d1d] border-[#dc2626] text-white hover:bg-[#991b1b]'
              : 'hosp-btn-hazard'
          }`}
          title="Reset devices, clot, and metrics for this case (2-click safety)"
        >
          {confirmReset ? (
            <>
              <AlertTriangle className="w-3.5 h-3.5" />
              <span>Confirm Reset?</span>
            </>
          ) : (
            <>
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Case</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
};
