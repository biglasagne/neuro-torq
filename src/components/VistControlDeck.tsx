import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowUp, ChevronUp, Droplets, RotateCcw, RotateCw } from 'lucide-react';
import type { ClinicalCase, DeviceId, SimulationState } from '../types/simulation';

export interface VistControlDeckProps {
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  cArmOpen: boolean;
  onToggleCArm: () => void;
  onSelectDevice: (deviceId: DeviceId) => void;
  onSetManualAdvanceSpeed: (speedMmPerSec: number) => void;
  onStepAdvanceMm: (deltaMm: number) => void;
  onSetManualTorqueSpeed: (degPerSec: number) => void;
  onRotateTorqueDelta: (deltaDeg: number) => void;
  onSetInjectingContrast: (injecting: boolean) => void;
  onPedalChange: (down: boolean) => void;
  onToggleDsa: () => void;
  onToggleRoadmap: () => void;
  onToggleBgcBalloon: () => void;
  onToggleAspirationPump: () => void;
  onToggleAspirationMode?: () => void;
  onDeployStentriever: (targetDeploy: number) => void;
  onTogglePushFluff?: () => void;
}

const DEVICE_ORDER: Array<{ id: DeviceId; key: string; label: string; spec: string }> = [
  {
    id: 'bgc',
    key: '1',
    label: '8F BGC',
    spec: 'FlowGate2 8F · 2.7 mm OD — Proximal flow arrest',
  },
  {
    id: 'aspiration',
    key: '2',
    label: '6F Asp',
    spec: 'SOFIA Plus 6F · 2.1 mm OD — Distal aspiration',
  },
  {
    id: 'microcatheter',
    key: '3',
    label: 'Micro',
    spec: 'Phenom 21 · 0.7 mm OD — Microcatheter',
  },
  {
    id: 'microwire',
    key: '4',
    label: '0.014″ Wire',
    spec: 'Synchro-2 0.014″ — Steerable J-tip wire',
  },
  {
    id: 'stentriever',
    key: '5',
    label: 'Stent',
    spec: 'Solitaire X 4×20 mm — Stentriever',
  },
];

const DEVICE_LABELS: Record<DeviceId, string> = {
  bgc: '8F BGC',
  aspiration: '6F Asp',
  microcatheter: 'Micro',
  microwire: '0.014″ Wire',
  stentriever: 'Stent',
};

/** Short anatomical label for console rows ("R-MCA M1" stays as-is, long names are trimmed). */
function shortSegment(name: string | undefined): string {
  if (!name) return 'Access';
  return name.length > 16 ? `${name.slice(0, 15)}…` : name;
}

const ZONE_HDR =
  'text-[9.5px] font-semibold uppercase tracking-[0.08em] text-slate-500 leading-none select-none';

export const VistControlDeck: React.FC<VistControlDeckProps> = ({
  clinicalCase,
  simState,
  cArmOpen,
  onToggleCArm,
  onSelectDevice,
  onSetManualAdvanceSpeed,
  onStepAdvanceMm,
  onSetManualTorqueSpeed,
  onRotateTorqueDelta,
  onSetInjectingContrast,
  onPedalChange,
  onToggleDsa,
  onToggleRoadmap,
  onToggleBgcBalloon,
  onToggleAspirationPump,
  onToggleAspirationMode,
  onDeployStentriever,
  onTogglePushFluff,
}) => {
  const { coaxial, contrast, thrombus } = simState;
  const activeDev = coaxial.devices[coaxial.activeDevice];
  const wireActive = coaxial.activeDevice === 'microwire';
  const aspActive = coaxial.activeDevice === 'aspiration';
  const dialActive = wireActive || aspActive;

  // Spring-return linear shuttle (-1..+1)
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const [throttle, setThrottle] = useState(0);

  // Rotary torque dial
  const dialRef = useRef<SVGSVGElement | null>(null);
  const lastDialAngleRef = useRef<number | null>(null);

  // Tap (<180ms -> crisp 15° nudge) vs press-and-hold (>=180ms -> smooth 140°/s spin) for A / D buttons
  const torquePressRef = useRef<{
    dir: -1 | 1;
    downAt: number;
    timer: number | null;
    holding: boolean;
  } | null>(null);

  useEffect(() => {
    return () => {
      if (torquePressRef.current?.timer != null) {
        window.clearTimeout(torquePressRef.current.timer);
      }
    };
  }, []);

  const handleTorqueBtnDown = (dir: -1 | 1) => {
    if (torquePressRef.current?.timer != null) {
      window.clearTimeout(torquePressRef.current.timer);
    }
    const rec = {
      dir,
      downAt: performance.now(),
      timer: window.setTimeout(() => {
        if (torquePressRef.current === rec) {
          rec.holding = true;
          onSetManualTorqueSpeed(dir * 140);
        }
      }, 180),
      holding: false,
    };
    torquePressRef.current = rec;
  };

  const handleTorqueBtnUp = (dir: -1 | 1, commitTap: boolean) => {
    const rec = torquePressRef.current;
    torquePressRef.current = null;
    if (rec?.timer != null) {
      window.clearTimeout(rec.timer);
    }
    if (rec?.holding) {
      onSetManualTorqueSpeed(0);
    } else if (commitTap && rec && rec.dir === dir && performance.now() - rec.downAt < 180) {
      onRotateTorqueDelta(dir * 15);
    } else {
      onSetManualTorqueSpeed(0);
    }
  };

  const updateThrottle = useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const rel = ((clientX - rect.left) / rect.width) * 2 - 1;
      const clamped = Math.max(-1, Math.min(1, rel));
      const v = Math.abs(clamped) < 0.08 ? 0 : clamped;
      setThrottle(v);
      onSetManualAdvanceSpeed(v * 28);
    },
    [onSetManualAdvanceSpeed]
  );

  const releaseThrottle = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    setThrottle(0);
    onSetManualAdvanceSpeed(0);
  };

  const pointerAngle = (clientX: number, clientY: number): number | null => {
    const svg = dialRef.current;
    if (!svg) return null;
    const r = svg.getBoundingClientRect();
    return (Math.atan2(clientY - (r.top + r.height / 2), clientX - (r.left + r.width / 2)) * 180) / Math.PI;
  };

  // Force bar
  const forceN = Math.max(0, Math.min(25, coaxial.hapticForceN));
  const forceHazard = activeDev.buckling || forceN >= 15;
  const forceColor = forceHazard ? '#dc2626' : forceN >= 8 ? '#d99b26' : '#6b7a90';
  const vesselShift = simState.deformation?.maxShiftMm ?? 0;

  // Thrombectomy states & truthful Deploy Stent readiness
  const vacuumAbs = Math.min(29, Math.abs(coaxial.vacuumInHg));
  const aspMode = coaxial.aspirationMode ?? 'static';
  const isCyclicAsp = aspMode === 'cyclic';
  const ingestPct = Math.round(Math.max(0, Math.min(1, coaxial.clotIngestionFrac ?? 0)) * 100);
  const rimLocked = coaxial.aspirationPumpOn && Boolean(coaxial.aspirationRimLocked) && !isCyclicAsp;
  const corked =
    coaxial.aspirationPumpOn &&
    !rimLocked &&
    (ingestPct >= 95 || (vacuumAbs >= 24 && ingestPct <= 8));
  const showAspModePill = coaxial.aspirationPumpOn && Boolean(onToggleAspirationMode);
  const integrationPct = Math.round(Math.max(0, Math.min(1, coaxial.stentIntegration)) * 100);
  const stentDeployed = coaxial.stentrieverDeployed > 0.5;
  const clotExtracted = thrombus.status === 'extracted';
  const showPushFluff = stentDeployed && !clotExtracted && Boolean(onTogglePushFluff);
  const pushFluffOn = Boolean(coaxial.stentPushFluff);
  const isExam = Boolean(simState.examMode);

  const mcDev = coaxial.devices.microcatheter;
  const mcTipNode = clinicalCase.graph.nodes[mcDev.tipNodeId];
  const clotAnchorNode = clinicalCase.graph.nodes[thrombus.anchorNodeId];
  let mcReadyAtClot = false;
  if (mcDev.inserted && mcTipNode && clotAnchorNode && !clotExtracted) {
    const dist3d = Math.hypot(
      mcDev.tipPosition.x - clotAnchorNode.position.x,
      mcDev.tipPosition.y - clotAnchorNode.position.y,
      mcDev.tipPosition.z - clotAnchorNode.position.z
    );
    const crossedOnBranch =
      mcDev.pathNodeIds.includes(thrombus.anchorNodeId) ||
      (mcTipNode.territory === clotAnchorNode.territory &&
        mcTipNode.arcLengthFromRoot >= clotAnchorNode.arcLengthFromRoot - 14);
    mcReadyAtClot = dist3d <= 14 || crossedOnBranch;
  }

  let stentStatusText = 'Cross clot first';
  let stentStatusCls = 'text-slate-400';
  if (clotExtracted) {
    stentStatusText = 'Extracted ✓';
    stentStatusCls = 'text-[#6ee7b7] font-semibold';
  } else if (stentDeployed && integrationPct >= 85) {
    stentStatusText = showPushFluff ? 'Ready · Pull (S)' : 'Integrated — Pull (S)';
    stentStatusCls = 'text-[#6ee7b7] font-semibold';
  } else if (stentDeployed) {
    stentStatusText = showPushFluff ? `Integ. ${integrationPct}%` : `Integrating ${integrationPct}%`;
    stentStatusCls = 'text-slate-100';
  } else if (mcReadyAtClot) {
    stentStatusText = 'Ready at clot';
    stentStatusCls = 'text-[#8cc0ea] font-semibold';
  }

  const torque = ((activeDev.torqueDeg % 360) + 360) % 360;
  const bif = coaxial.upcomingBifurcation;
  const validBif =
    !isExam && wireActive && bif !== null && bif.parentName !== bif.selectedBranchName;
  const goodBifAlign = validBif && bif.alignmentScore > 0.45;
  const bevelAlign = coaxial.aspirationBevelAlign ?? 0;
  const goodBevelAlign = !isExam && aspActive && bevelAlign >= 0.8;
  const dialAligned = goodBifAlign || goodBevelAlign;

  const microCfd = simState.microCfd;
  const showSuctionReadout =
    !isExam &&
    aspActive &&
    !clotExtracted &&
    Boolean(microCfd?.active) &&
    (microCfd?.tipToClotMm ?? 99) <= 16;
  const suctionPct = Math.round(
    Math.max(0, Math.min(1, microCfd?.captureEfficiency ?? 0)) * 100
  );

  const modeBtn = (active: boolean) => `hosp-btn ${active ? 'hosp-btn-active' : ''}`;

  return (
    <section className="h-full grid grid-cols-[22fr_32fr_23fr_23fr] gap-2 select-none">
      {/* ZONE 1 — COAXIAL STACK */}
      <div className="hosp-surface rounded-md p-1.5 flex flex-col gap-[3px] min-h-0">
        <div className="flex items-center justify-between px-0.5 pb-0.5 shrink-0">
          <span className={ZONE_HDR}>COAXIAL STACK</span>
          <span className="text-[9.5px] font-mono text-slate-600">1–5</span>
        </div>
        {DEVICE_ORDER.map(({ id, key, label, spec }) => {
          const dev = coaxial.devices[id];
          const isActive = coaxial.activeDevice === id;
          const seg = dev.inserted
            ? shortSegment(clinicalCase.graph.nodes[dev.tipNodeId]?.segmentName)
            : 'Standby';
          const dot =
            id === 'bgc' && coaxial.bgcBalloonInflated
              ? '#d99b26'
              : id === 'aspiration' && coaxial.aspirationPumpOn
                ? '#2d936c'
                : id === 'stentriever' && coaxial.stentrieverDeployed > 0.05
                  ? '#5299d3'
                  : null;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectDevice(id)}
              title={spec}
              className={`flex-1 min-h-0 px-2 rounded-[4px] border flex items-center gap-1.5 text-left transition-colors ${
                isActive
                  ? 'bg-[#1d3a56] border-[#2f6ea8]'
                  : 'bg-[#19212e] border-[#263142] hover:bg-[#202a3b]'
              }`}
            >
              <span
                className={`w-[16px] h-[16px] rounded-[3px] text-[10.5px] font-mono font-bold flex items-center justify-center shrink-0 ${
                  isActive ? 'bg-[#5299d3] text-[#0a1118]' : 'bg-[#0e131a] text-slate-400'
                }`}
              >
                {key}
              </span>
              <span className="text-[12px] font-semibold text-slate-100 truncate">{label}</span>
              <span className="ml-auto text-[11px] text-slate-400 truncate max-w-[48%] text-right">
                {seg}
              </span>
              <span
                className="w-1.5 h-1.5 rounded-full shrink-0"
                style={{ backgroundColor: dot ?? 'transparent' }}
              />
            </button>
          );
        })}
      </div>

      {/* ZONE 2 — DRIVE & TORQUE */}
      <div className="hosp-surface rounded-md p-1.5 flex flex-col gap-1 min-h-0">
        <div className="flex items-center justify-between px-0.5 shrink-0">
          <span className={ZONE_HDR}>DRIVE &amp; TORQUE</span>
          <span className="px-1.5 py-[1px] rounded bg-[#16293d] border border-[#2a4a6a] text-[10px] font-semibold text-[#8cc0ea] leading-tight">
            {DEVICE_LABELS[coaxial.activeDevice]}
          </span>
        </div>

        <div className="flex-1 min-h-0 flex items-stretch gap-2">
          <div className="flex-1 min-w-0 flex flex-col justify-between gap-1">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onPointerDown={() => onSetManualAdvanceSpeed(-20)}
                onPointerUp={() => onSetManualAdvanceSpeed(0)}
                onPointerLeave={() => onSetManualAdvanceSpeed(0)}
                onPointerCancel={() => onSetManualAdvanceSpeed(0)}
                className="hosp-btn h-8 text-[12.5px]"
              >
                <ArrowDown className="w-3.5 h-3.5 text-slate-400" />
                <span>Retract</span>
                <span className="text-[10px] font-mono text-slate-500">S</span>
              </button>
              <button
                type="button"
                onPointerDown={() => onSetManualAdvanceSpeed(20)}
                onPointerUp={() => onSetManualAdvanceSpeed(0)}
                onPointerLeave={() => onSetManualAdvanceSpeed(0)}
                onPointerCancel={() => onSetManualAdvanceSpeed(0)}
                className="hosp-btn hosp-btn-active h-8 text-[12.5px]"
              >
                <ArrowUp className="w-3.5 h-3.5" />
                <span>Advance</span>
                <span className="text-[10px] font-mono text-slate-300/70">W</span>
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onStepAdvanceMm(-2.5)}
                title="Fine step back (2.5 mm)"
                className="hosp-btn h-7 w-7 text-[10.5px] font-mono shrink-0 px-0"
              >
                −2
              </button>
              <div
                ref={trackRef}
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  draggingRef.current = true;
                  updateThrottle(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (draggingRef.current) updateThrottle(e.clientX);
                }}
                onPointerUp={releaseThrottle}
                onPointerCancel={releaseThrottle}
                title="Drag the shuttle: left pulls back, right pushes forward"
                className="relative flex-1 h-7 rounded-md bg-[#0b0f15] border border-[#263142] cursor-ew-resize overflow-hidden touch-none"
              >
                <div className="absolute left-1/2 top-1.5 bottom-1.5 w-px bg-[#324156]" />
                <div className="absolute inset-0 flex items-center justify-between px-2 text-[9.5px] font-mono text-slate-600 pointer-events-none">
                  <span>PULL</span>
                  <span>PUSH</span>
                </div>
                <div
                  className="absolute top-[3px] bottom-[3px] w-7 -ml-3.5 rounded-[4px] bg-gradient-to-b from-[#b9c6d8] to-[#8396ae] border border-[#d5dfec] pointer-events-none"
                  style={{ left: `${50 + throttle * 42}%` }}
                />
              </div>
              <button
                type="button"
                onClick={() => onStepAdvanceMm(2.5)}
                title="Fine step forward (2.5 mm)"
                className="hosp-btn h-7 w-7 text-[10.5px] font-mono shrink-0 px-0"
              >
                +2
              </button>
            </div>

            <div>
              <div className="flex items-center justify-between text-[11px] mb-1">
                <span
                  className={`shrink-0 whitespace-nowrap ${
                    forceHazard ? 'text-[#ef6a6a] font-semibold' : 'text-slate-400'
                  }`}
                >
                  {forceHazard ? 'BUCKLING RISK' : 'Tip force'}
                  <span className="font-mono tabular-nums text-slate-200 ml-1.5">
                    {forceN.toFixed(1)} N
                  </span>
                </span>
                <span className="text-slate-400 truncate whitespace-nowrap min-w-0 ml-2 text-right">
                  {validBif ? (
                    <>
                      {bif.parentName} →{' '}
                      <b className={goodBifAlign ? 'text-[#6ee7b7] font-semibold' : 'text-slate-200 font-semibold'}>
                        {bif.selectedBranchName}
                      </b>
                    </>
                  ) : showSuctionReadout && microCfd ? (
                    <span className="font-mono tabular-nums">
                      Gap {microCfd.tipToClotMm.toFixed(1)} mm ·{' '}
                      <b className={suctionPct >= 75 ? 'text-[#6ee7b7] font-semibold' : 'text-slate-200 font-semibold'}>
                        Suction {suctionPct}%
                      </b>
                    </span>
                  ) : vesselShift > 0.05 ? (
                    <span className="font-mono tabular-nums">Vessel shift {vesselShift.toFixed(1)} mm</span>
                  ) : (
                    ''
                  )}
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-[#0b0f15] border border-[#263142] overflow-hidden">
                <div
                  className={`h-full rounded-full transition-[width] duration-75 ${
                    forceHazard ? 'animate-alert-blink' : ''
                  }`}
                  style={{ width: `${Math.max(2, (forceN / 25) * 100)}%`, backgroundColor: forceColor }}
                />
              </div>
            </div>
          </div>

          {/* Torque dial (active for 0.014" wire J-tip OR 6F 35° angled aspiration bevel) */}
          <div
            className={`w-[96px] shrink-0 flex flex-col items-center justify-between transition-opacity ${
              dialActive ? 'opacity-100' : 'opacity-60'
            }`}
          >
            <svg
              ref={dialRef}
              viewBox="0 0 100 100"
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                lastDialAngleRef.current = pointerAngle(e.clientX, e.clientY);
              }}
              onPointerMove={(e) => {
                if (lastDialAngleRef.current === null) return;
                const next = pointerAngle(e.clientX, e.clientY);
                if (next === null) return;
                let delta = next - lastDialAngleRef.current;
                if (delta > 180) delta -= 360;
                if (delta < -180) delta += 360;
                lastDialAngleRef.current = next;
                if (Math.abs(delta) > 0.2) onRotateTorqueDelta(delta);
              }}
              onPointerUp={() => {
                lastDialAngleRef.current = null;
              }}
              onPointerCancel={() => {
                lastDialAngleRef.current = null;
              }}
              className="w-[78px] h-[78px] cursor-grab active:cursor-grabbing touch-none"
            >
              <title>
                {wireActive
                  ? 'Drag to steer 0.014″ wire J-tip (A / D)'
                  : aspActive
                    ? 'Drag to orient 6F 35° angled bevel squarely against clot face (A / D)'
                    : 'Select 0.014″ Wire (4) or 6F Asp (2) to steer tip (A / D)'}
              </title>
              <circle
                cx="50"
                cy="50"
                r="46"
                fill="#0b0f15"
                stroke={dialAligned ? '#2d936c' : dialActive ? '#5299d3' : '#324156'}
                strokeWidth={dialAligned || dialActive ? '2.4' : '1.8'}
              />
              {Array.from({ length: 12 }).map((_, i) => {
                const rad = (i * 30 * Math.PI) / 180;
                return (
                  <line
                    key={i}
                    x1={50 + Math.cos(rad) * 38}
                    y1={50 + Math.sin(rad) * 38}
                    x2={50 + Math.cos(rad) * 44}
                    y2={50 + Math.sin(rad) * 44}
                    stroke={i % 3 === 0 ? '#64748b' : '#324156'}
                    strokeWidth={i % 3 === 0 ? 2 : 1.2}
                  />
                );
              })}
              <g transform={`rotate(${torque} 50 50)`}>
                <circle cx="50" cy="50" r="27" fill="#19212e" stroke="#3a4a62" strokeWidth="1.5" />
                {aspActive ? (
                  <>
                    <path
                      d="M 46.5 52 L 46.5 25 L 53.5 18 L 53.5 52 Z"
                      fill={goodBevelAlign ? '#2d936c' : '#2f6ea8'}
                      stroke={goodBevelAlign ? '#6ee7b7' : '#8cc0ea'}
                      strokeWidth="1.2"
                      strokeLinejoin="round"
                    />
                    <line
                      x1="46.5"
                      y1="25"
                      x2="53.5"
                      y2="18"
                      stroke="#e2e8f0"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                    />
                  </>
                ) : (
                  <>
                    <path
                      d="M 50 50 L 50 24 Q 50 15 59 15"
                      fill="none"
                      stroke={goodBifAlign ? '#4ec99a' : '#5299d3'}
                      strokeWidth="3.5"
                      strokeLinecap="round"
                    />
                    <circle cx="59" cy="15" r="3" fill="#e2e8f0" />
                  </>
                )}
              </g>
              <circle cx="50" cy="50" r="4" fill="#324156" />
              {dialActive && (
                <text
                  x="50"
                  y="90"
                  textAnchor="middle"
                  fill={dialAligned ? '#6ee7b7' : '#8cc0ea'}
                  fontSize={aspActive ? '7.8' : '9'}
                  fontWeight="700"
                  fontFamily="ui-monospace, monospace"
                >
                  {aspActive ? 'BEVEL 35°' : 'J-TIP'}
                </text>
              )}
            </svg>
            <div className="flex items-center gap-1 w-full">
              <button
                type="button"
                onPointerDown={() => handleTorqueBtnDown(-1)}
                onPointerUp={() => handleTorqueBtnUp(-1, true)}
                onPointerLeave={() => handleTorqueBtnUp(-1, false)}
                onPointerCancel={() => handleTorqueBtnUp(-1, false)}
                title="Tap: −15° · Hold: spin CCW (A)"
                className="hosp-btn h-6 flex-1 text-[10px] font-mono px-0"
              >
                <RotateCcw className="w-2.5 h-2.5" />A
              </button>
              <span className="text-[10.5px] font-mono tabular-nums text-slate-300 w-9 text-center">
                {Math.round(torque)}°
              </span>
              <button
                type="button"
                onPointerDown={() => handleTorqueBtnDown(1)}
                onPointerUp={() => handleTorqueBtnUp(1, true)}
                onPointerLeave={() => handleTorqueBtnUp(1, false)}
                onPointerCancel={() => handleTorqueBtnUp(1, false)}
                title="Tap: +15° · Hold: spin CW (D)"
                className="hosp-btn h-6 flex-1 text-[10px] font-mono px-0"
              >
                D<RotateCw className="w-2.5 h-2.5" />
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* ZONE 3 — X-RAY & ANGIO */}
      <div className="hosp-surface rounded-md p-1.5 flex flex-col gap-1 min-h-0">
        <div className="flex items-center justify-between px-0.5 shrink-0">
          <span className={ZONE_HDR}>X-RAY &amp; ANGIO</span>
          <span className="text-[9.5px] font-mono text-slate-600 uppercase">
            {simState.fluoroMode}
          </span>
        </div>
        <div className="flex-1 min-h-0 grid grid-cols-2 grid-rows-[1fr_1fr_26px] gap-1.5">
          <button
            type="button"
            onPointerDown={() => {
              onPedalChange(true);
              if (simState.fluoroMode === 'dsa') onToggleDsa();
            }}
            onPointerUp={() => onPedalChange(false)}
            onPointerLeave={() => onPedalChange(false)}
            onPointerCancel={() => onPedalChange(false)}
            title="Hold to energize the X-ray beam (Space)"
            className={`hosp-btn text-[12.5px] ${
              simState.fluoroPedalDown ? 'hosp-btn-xray animate-xray-pulse' : ''
            }`}
          >
            Fluoro <span className="text-[10px] font-mono opacity-60">Space</span>
          </button>
          <button
            type="button"
            onPointerDown={() => onSetInjectingContrast(true)}
            onPointerUp={() => onSetInjectingContrast(false)}
            onPointerLeave={() => onSetInjectingContrast(false)}
            onPointerCancel={() => onSetInjectingContrast(false)}
            title="Hold to inject iodinated contrast (C)"
            className={`hosp-btn text-[12.5px] ${contrast.injecting ? 'hosp-btn-active' : ''}`}
          >
            <Droplets className="w-3.5 h-3.5" />
            <span>Inject</span>
            <span className="text-[10px] font-mono opacity-60">C</span>
          </button>
          <button
            type="button"
            onClick={onToggleDsa}
            title="Digital subtraction angiography run (X)"
            className={`${modeBtn(simState.fluoroMode === 'dsa')} text-[12.5px]`}
          >
            DSA <span className="text-[10px] font-mono opacity-60">X</span>
          </button>
          <button
            type="button"
            onClick={onToggleRoadmap}
            title="Capture peak-opacification roadmap (R)"
            className={`${modeBtn(simState.fluoroMode === 'roadmap')} text-[12.5px]`}
          >
            Roadmap <span className="text-[10px] font-mono opacity-60">R</span>
          </button>
          <button
            type="button"
            onClick={onToggleCArm}
            className={`${modeBtn(cArmOpen)} col-span-2 text-[11.5px]`}
          >
            <span>C-Arm &amp; DSA Tools</span>
            <ChevronUp className={`w-3.5 h-3.5 transition-transform ${cArmOpen ? 'rotate-180' : ''}`} />
          </button>
        </div>
      </div>

      {/* ZONE 4 — THROMBECTOMY */}
      <div className="hosp-surface rounded-md p-1.5 flex flex-col gap-1 min-h-0">
        <div className="flex items-center justify-between px-0.5 shrink-0">
          <span className={ZONE_HDR}>THROMBECTOMY</span>
          <span className="text-[9.5px] font-mono text-slate-600">B · V · U</span>
        </div>
        <div className="flex-1 min-h-0 flex flex-col gap-1.5">
          <button
            type="button"
            onClick={onToggleBgcBalloon}
            title="Inflate / deflate balloon guide catheter (B)"
            className={`hosp-btn flex-1 min-h-0 px-2.5 justify-between text-[12.5px] ${
              coaxial.bgcBalloonInflated ? 'hosp-btn-xray' : ''
            }`}
          >
            <span className="whitespace-nowrap">
              BGC Balloon <span className="text-[10px] font-mono opacity-60 ml-0.5">B</span>
            </span>
            <span className="text-[11px] font-medium opacity-90 whitespace-nowrap">
              {coaxial.bgcBalloonInflated ? 'Flow arrest' : 'Deflated'}
            </span>
          </button>

          <div className="flex-1 min-h-0 flex items-stretch gap-1">
            <button
              type="button"
              onClick={onToggleAspirationPump}
              title="Aspiration vacuum pump (V)"
              className={`hosp-btn flex-1 min-w-0 px-2.5 justify-between text-[12.5px] ${
                coaxial.aspirationPumpOn ? 'hosp-btn-ok' : ''
              } ${corked ? 'animate-vacuum-pulse' : ''}`}
            >
              <span className="whitespace-nowrap">
                Aspiration <span className="text-[10px] font-mono opacity-60 ml-0.5">V</span>
              </span>
              <span
                className={`text-[10.5px] font-mono tabular-nums whitespace-nowrap truncate ml-1 ${
                  rimLocked ? 'text-[#f3ca74] font-semibold' : 'opacity-90'
                }`}
              >
                {!coaxial.aspirationPumpOn ? (
                  'Standby'
                ) : rimLocked ? (
                  <>
                    {coaxial.vacuumInHg.toFixed(0)}
                    <span className="hidden min-[1360px]:inline"> inHg</span> · Rim lock
                  </>
                ) : corked ? (
                  <>
                    {coaxial.vacuumInHg.toFixed(0)}
                    <span className="hidden min-[1360px]:inline"> inHg</span> · Corked
                  </>
                ) : ingestPct > 8 ? (
                  <>
                    {coaxial.vacuumInHg.toFixed(0)}
                    <span className="hidden min-[1360px]:inline"> inHg</span> · Ingest {ingestPct}%
                  </>
                ) : (
                  `${coaxial.vacuumInHg.toFixed(0)} inHg`
                )}
              </span>
            </button>

            {showAspModePill && (
              <button
                type="button"
                onClick={onToggleAspirationMode}
                title="Toggle Static (-28 inHg) vs Cyclic 2 Hz RapidPulse aspiration (Shift+V)"
                className={`hosp-btn shrink-0 px-2 text-[10.5px] whitespace-nowrap ${
                  isCyclicAsp
                    ? 'hosp-btn-active'
                    : rimLocked
                      ? 'hosp-btn-xray animate-alert-blink'
                      : ''
                }`}
              >
                <span className="font-semibold">
                  {isCyclicAsp ? 'Cyclic 2Hz' : 'Static → 2Hz'}
                </span>
              </button>
            )}
          </div>

          <div className="flex-1 min-h-0 flex items-stretch gap-1">
            <button
              type="button"
              onClick={() => onDeployStentriever(stentDeployed ? 0 : 1)}
              title="Unsheathe / resheathe the stentriever across the clot (U)"
              className={`hosp-btn relative overflow-hidden flex-1 min-w-0 px-2.5 justify-between text-[12.5px] ${
                stentDeployed
                  ? 'hosp-btn-active'
                  : mcReadyAtClot
                    ? 'border-[#3b6e9e] bg-[#16293d]/80'
                    : ''
              }`}
            >
              {stentDeployed && (
                <span
                  className="absolute inset-y-0 left-0 bg-[#2d936c]/35 transition-[width] duration-150"
                  style={{ width: `${integrationPct}%` }}
                />
              )}
              <span className="relative whitespace-nowrap">
                {stentDeployed ? 'Resheathe' : 'Deploy Stent'}{' '}
                <span className="text-[10px] font-mono opacity-60 ml-0.5">U</span>
              </span>
              <span
                className={`relative text-[11px] font-mono tabular-nums whitespace-nowrap truncate ml-1 ${stentStatusCls}`}
              >
                {stentStatusText}
              </span>
            </button>

            {showPushFluff && (
              <button
                type="button"
                onClick={onTogglePushFluff}
                title="Active Push-and-Fluff (Shift+U): flare nitinol stent struts +35% radially into firm fibrin clots (+18% vessel wall strain)"
                className={`hosp-btn shrink-0 px-2 text-[11px] gap-1 ${
                  pushFluffOn ? 'hosp-btn-active' : ''
                }`}
              >
                <span className="font-semibold">Fluff</span>
                <span className="text-[9.5px] font-mono opacity-80">
                  {pushFluffOn ? '+35%' : '⇧U'}
                </span>
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
