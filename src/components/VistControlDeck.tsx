/**
 * The control dock: where the user's hands are.
 *
 * Three calm groups, left to right: Devices (pick one) · Move (push, pull, steer it) ·
 * Actions (take pictures, treat). Everything else lives in the More panel.
 * The coach points at a control here by passing its `CoachTarget` in `highlight`.
 */
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Check,
  Minus,
  Play,
  Plus,
  RotateCcw,
  RotateCw,
} from "lucide-react";
import type {
  ClinicalCase,
  DeviceId,
  SimulationState,
} from "../types/simulation";
import { ACTION_META, DEVICE_META, DEVICE_ORDER } from "../data/glossary";
import { ANGIOGRAM_INJECT_SEC, branchHintFor, routeToClotNames } from "../engine/coach";
import type { CoachTarget } from "./procedureTypes";
import { Button, Kbd, SectionLabel, cx } from "./ui";

export interface VistControlDeckProps {
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  /** Controls the coach wants pressed next; each gets the `nv-next` highlight. */
  highlight?: ReadonlyArray<CoachTarget>;
  /** Adds the speed lever, small-step buttons and the manual X-ray pedal. */
  precision?: boolean;
  /** True once an angiogram has been recorded and can be replayed. */
  canReplay?: boolean;
  onReplay?: () => void;
  replayActive?: boolean;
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

/* -------------------------------------------------------------------------- */
/* Tuning (unchanged from the previous console)                                */
/* -------------------------------------------------------------------------- */

const BUTTON_ADVANCE_MM_PER_SEC = 20;
const LEVER_MAX_MM_PER_SEC = 28;
const LEVER_DEAD_ZONE = 0.08;
const STEP_MM = 2.5;
const STEER_TAP_MS = 180;
const STEER_TAP_DEG = 15;
const STEER_HOLD_DEG_PER_SEC = 140;
const FORCE_MAX_N = 25;
const FORCE_CAUTION_N = 8;
const FORCE_HAZARD_N = 15;

/** Where a long device name may break when its button is narrow (soft hyphen). */
const DEVICE_NAME_BREAKS: Partial<Record<DeviceId, string>> = {
  microcatheter: "Micro\u00ADcatheter",
};

// The root font size is 14px, so Tailwind's rem utilities are not on the 4px grid here:
// every size that matters in the dock is written in literal pixels.
const CARD = "nv-card flex min-h-0 min-w-0 flex-col p-[12px]";
const CARD_HEADER = "h-[20px] shrink-0";
const CARD_BODY_GAP = "mt-[6px]";

/**
 * The coach's "press this next" look. On top of the shared `nv-next` pulse, the control's key
 * cap turns mint, so it cannot be mistaken for a control that is merely switched on.
 */
const NEXT = "nv-next [&_.nv-kbd]:bg-accent [&_.nv-kbd]:text-on-accent";

function tooltip(
  meta: { hint: string; clinical: string },
  extra?: string,
): string {
  return `${meta.hint}${extra ? ` ${extra}` : ""} (${meta.clinical})`;
}

/* -------------------------------------------------------------------------- */
/* Held-key mirror: the dock button lights up while its key is down            */
/* -------------------------------------------------------------------------- */

type HeldKey =
  "advance" | "retract" | "steerLeft" | "steerRight" | "contrast" | "xray";

const NO_KEYS: ReadonlySet<HeldKey> = new Set<HeldKey>();

function heldKeyFor(e: KeyboardEvent): HeldKey | null {
  if (e.code === "Space") return "xray";
  switch (e.key.toLowerCase()) {
    case "w":
    case "arrowup":
      return "advance";
    case "s":
    case "arrowdown":
      return "retract";
    case "a":
    case "arrowleft":
      return "steerLeft";
    case "d":
    case "arrowright":
      return "steerRight";
    case "c":
      return "contrast";
    default:
      return null;
  }
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    target.isContentEditable
  );
}

/** Purely visual: which hold keys are down right now (the parent owns what they do). */
function useHeldKeys(): ReadonlySet<HeldKey> {
  const [held, setHeld] = useState<ReadonlySet<HeldKey>>(NO_KEYS);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || isTypingTarget(e.target))
        return;
      const key = heldKeyFor(e);
      if (!key) return;
      setHeld((prev) => (prev.has(key) ? prev : new Set(prev).add(key)));
    };
    const onKeyUp = (e: KeyboardEvent) => {
      const key = heldKeyFor(e);
      if (!key) return;
      setHeld((prev) => {
        if (!prev.has(key)) return prev;
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
    };
    const onBlur = () => setHeld((prev) => (prev.size === 0 ? prev : NO_KEYS));

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  return held;
}

/* -------------------------------------------------------------------------- */
/* Hold button                                                                 */
/* -------------------------------------------------------------------------- */

interface HoldButtonProps extends Omit<
  React.ButtonHTMLAttributes<HTMLButtonElement>,
  | "onClick"
  | "onPointerDown"
  | "onPointerUp"
  | "onPointerCancel"
  | "onPointerLeave"
  | "onLostPointerCapture"
  | "onKeyDown"
  | "onKeyUp"
  | "onBlur"
  | "onContextMenu"
> {
  onHoldStart: () => void;
  /** `committed` is true for a normal release and false when the press was interrupted. */
  onHoldEnd: (committed: boolean) => void;
  /** Show the pressed look from outside, e.g. while the matching key is held. */
  held?: boolean;
}

/**
 * A press-and-hold control that cannot stick. It captures the pointer, so the release
 * arrives even if the finger or cursor has left the button, and it always ends the hold
 * exactly once: on pointer up, pointer cancel, lost capture, window blur or unmount.
 * Its size never depends on the pressed state. Enter works as a hold for keyboard users.
 */
function HoldButton({
  onHoldStart,
  onHoldEnd,
  held,
  className,
  children,
  ...rest
}: HoldButtonProps) {
  // Pointer id of the press in progress, 'key' for an Enter hold, null when idle.
  const sourceRef = useRef<number | "key" | null>(null);
  const startRef = useRef(onHoldStart);
  startRef.current = onHoldStart;
  const endRef = useRef(onHoldEnd);
  endRef.current = onHoldEnd;
  const [pressed, setPressed] = useState(false);

  const begin = (source: number | "key"): boolean => {
    if (sourceRef.current !== null) return false;
    sourceRef.current = source;
    setPressed(true);
    startRef.current();
    return true;
  };

  const finish = (committed: boolean) => {
    if (sourceRef.current === null) return;
    sourceRef.current = null;
    setPressed(false);
    endRef.current(committed);
  };
  const finishRef = useRef(finish);
  finishRef.current = finish;

  useEffect(() => {
    const onWindowBlur = () => finishRef.current(false);
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("blur", onWindowBlur);
      if (sourceRef.current !== null) {
        sourceRef.current = null;
        endRef.current(false);
      }
    };
  }, []);

  return (
    <button
      type="button"
      {...rest}
      className={cx(
        "nv-btn touch-none",
        (pressed || held) && "!bg-line-strong",
        className,
      )}
      onPointerDown={(e) => {
        if (e.pointerType === "mouse" && e.button !== 0) return;
        if (!begin(e.pointerId)) return;
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          // No capture available: onPointerLeave below ends the hold instead.
        }
      }}
      onPointerUp={(e) => {
        if (sourceRef.current === e.pointerId) finish(true);
      }}
      onPointerCancel={(e) => {
        if (sourceRef.current === e.pointerId) finish(false);
      }}
      onLostPointerCapture={(e) => {
        if (sourceRef.current === e.pointerId) finish(false);
      }}
      onPointerLeave={(e) => {
        // With capture the pointer never "leaves"; this only matters if capture failed.
        if (
          sourceRef.current === e.pointerId &&
          !e.currentTarget.hasPointerCapture(e.pointerId)
        ) {
          finish(false);
        }
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter" && !e.repeat) {
          e.preventDefault();
          begin("key");
        }
      }}
      onKeyUp={(e) => {
        if (e.key === "Enter" && sourceRef.current === "key") finish(true);
      }}
      onBlur={() => {
        if (sourceRef.current === "key") finish(false);
      }}
      onContextMenu={(e) => e.preventDefault()}
    >
      {children}
    </button>
  );
}

/* -------------------------------------------------------------------------- */
/* Action button face: label + key cap, with an optional state line underneath  */
/* -------------------------------------------------------------------------- */

const ACTION_BUTTON =
  "h-auto min-w-0 flex-col items-stretch justify-center !gap-0 px-[10px] text-left";

function ActionFace({
  label,
  shortcut,
  state,
  stateClass,
  labelClass,
}: {
  label: string;
  shortcut: string;
  state?: React.ReactNode;
  stateClass?: string;
  labelClass?: string;
}) {
  return (
    <>
      <span className="relative flex w-full items-center justify-between gap-[6px]">
        <span
          className={cx(
            "min-w-0 truncate text-13 font-medium leading-[20px]",
            labelClass,
          )}
        >
          {label}
        </span>
        <Kbd>{shortcut}</Kbd>
      </span>
      {state ? (
        <span
          className={cx(
            "relative w-full truncate text-12 font-normal leading-[16px]",
            stateClass ?? "text-ink-2",
          )}
        >
          {state}
        </span>
      ) : null}
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* Dock                                                                        */
/* -------------------------------------------------------------------------- */

export const VistControlDeck: React.FC<VistControlDeckProps> = ({
  clinicalCase,
  simState,
  highlight,
  precision = false,
  canReplay = false,
  onReplay,
  replayActive = false,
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
  const graph = clinicalCase.graph;
  const activeId = coaxial.activeDevice;
  const activeDev = coaxial.devices[activeId];
  const wireActive = activeId === "microwire";
  const aspActive = activeId === "aspiration";
  const steerActive = wireActive || aspActive;
  const isExam = Boolean(simState.examMode);

  const heldKeys = useHeldKeys();
  const isNext = (target: CoachTarget): boolean =>
    Boolean(highlight?.includes(target));

  /* ---------- Steering: tap (<180 ms) = crisp 15° nudge, hold = smooth spin ---------- */

  const steerPressRef = useRef<{
    dir: -1 | 1;
    downAt: number;
    timer: number | null;
    holding: boolean;
  } | null>(null);

  useEffect(() => {
    return () => {
      if (steerPressRef.current?.timer != null)
        window.clearTimeout(steerPressRef.current.timer);
    };
  }, []);

  const handleSteerDown = (dir: -1 | 1) => {
    if (steerPressRef.current?.timer != null)
      window.clearTimeout(steerPressRef.current.timer);
    const rec = {
      dir,
      downAt: performance.now(),
      timer: window.setTimeout(() => {
        if (steerPressRef.current === rec) {
          rec.holding = true;
          onSetManualTorqueSpeed(dir * STEER_HOLD_DEG_PER_SEC);
        }
      }, STEER_TAP_MS),
      holding: false,
    };
    steerPressRef.current = rec;
  };

  const handleSteerUp = (dir: -1 | 1, commitTap: boolean) => {
    const rec = steerPressRef.current;
    steerPressRef.current = null;
    if (rec?.timer != null) window.clearTimeout(rec.timer);
    if (rec?.holding) {
      onSetManualTorqueSpeed(0);
    } else if (
      commitTap &&
      rec &&
      rec.dir === dir &&
      performance.now() - rec.downAt < STEER_TAP_MS
    ) {
      onRotateTorqueDelta(dir * STEER_TAP_DEG);
    } else {
      onSetManualTorqueSpeed(0);
    }
  };

  /* ---------- Steering dial (drag to rotate) ---------- */

  const dialRef = useRef<SVGSVGElement | null>(null);
  const lastDialAngleRef = useRef<number | null>(null);

  const pointerAngle = (clientX: number, clientY: number): number | null => {
    const svg = dialRef.current;
    if (!svg) return null;
    const r = svg.getBoundingClientRect();
    return (
      (Math.atan2(
        clientY - (r.top + r.height / 2),
        clientX - (r.left + r.width / 2),
      ) *
        180) /
      Math.PI
    );
  };

  const releaseDial = () => {
    lastDialAngleRef.current = null;
  };

  /* ---------- Speed lever (precision): spring-return, -1..+1 ---------- */

  const leverRef = useRef<HTMLDivElement | null>(null);
  const leverDraggingRef = useRef(false);
  const [lever, setLever] = useState(0);

  const updateLever = (clientX: number) => {
    const el = leverRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const rel = ((clientX - rect.left) / rect.width) * 2 - 1;
    const clamped = Math.max(-1, Math.min(1, rel));
    const v = Math.abs(clamped) < LEVER_DEAD_ZONE ? 0 : clamped;
    setLever(v);
    onSetManualAdvanceSpeed(v * LEVER_MAX_MM_PER_SEC);
  };

  const releaseLever = () => {
    if (!leverDraggingRef.current) return;
    leverDraggingRef.current = false;
    setLever(0);
    onSetManualAdvanceSpeed(0);
  };

  // Turning precision controls off while the lever is held must not leave the device moving.
  const releaseLeverRef = useRef(releaseLever);
  releaseLeverRef.current = releaseLever;
  useEffect(() => {
    if (!precision) releaseLeverRef.current();
    return () => releaseLeverRef.current();
  }, [precision]);

  /* ---------- Force ---------- */

  const forceN = Math.max(0, Math.min(FORCE_MAX_N, coaxial.hapticForceN));
  const forceHazard = activeDev.buckling || forceN >= FORCE_HAZARD_N;
  const forceCaution = !forceHazard && forceN >= FORCE_CAUTION_N;
  const forceFill = cx(
    "h-full rounded-full transition-[width] duration-75",
    forceHazard ? "bg-danger nv-alarm" : forceCaution ? "bg-warn" : "bg-ink-3",
  );
  const forceWidth = `${Math.max(2, (forceN / FORCE_MAX_N) * 100)}%`;

  /* ---------- Suction and stent states ---------- */

  const vacuumAbs = Math.min(29, Math.abs(coaxial.vacuumInHg));
  const pulsed = (coaxial.aspirationMode ?? "static") === "cyclic";
  const ingestPct = Math.round(
    Math.max(0, Math.min(1, coaxial.clotIngestionFrac ?? 0)) * 100,
  );
  const clotStuck =
    coaxial.aspirationPumpOn && Boolean(coaxial.aspirationRimLocked) && !pulsed;
  const clotCaptured =
    coaxial.aspirationPumpOn &&
    !clotStuck &&
    (ingestPct >= 95 || (vacuumAbs >= 24 && ingestPct <= 8));
  const showPulsed =
    coaxial.aspirationPumpOn && Boolean(onToggleAspirationMode);

  const gripPct = Math.round(
    Math.max(0, Math.min(1, coaxial.stentIntegration)) * 100,
  );
  const stentDeployed = coaxial.stentrieverDeployed > 0.5;
  const clotRemoved = thrombus.status === "extracted";
  const showFirmGrip =
    stentDeployed && !clotRemoved && Boolean(onTogglePushFluff);
  const firmGripOn = Boolean(coaxial.stentPushFluff);

  // Is the microcatheter across (or right at) the clot, so the stent can open inside it?
  const mcDev = coaxial.devices.microcatheter;
  const mcTipNode = graph.nodes[mcDev.tipNodeId];
  const clotAnchorNode = graph.nodes[thrombus.anchorNodeId];
  let stentReady = false;
  if (mcDev.inserted && mcTipNode && clotAnchorNode && !clotRemoved) {
    const dist3d = Math.hypot(
      mcDev.tipPosition.x - clotAnchorNode.position.x,
      mcDev.tipPosition.y - clotAnchorNode.position.y,
      mcDev.tipPosition.z - clotAnchorNode.position.z,
    );
    const crossedOnBranch =
      mcDev.pathNodeIds.includes(thrombus.anchorNodeId) ||
      (mcTipNode.territory === clotAnchorNode.territory &&
        mcTipNode.arcLengthFromRoot >= clotAnchorNode.arcLengthFromRoot - 14);
    stentReady = dist3d <= 14 || crossedOnBranch;
  }

  let stentState = "Cross the clot first";
  let stentStateClass = "text-ink-3";
  let stentMuted = !stentDeployed;
  if (clotRemoved) {
    stentState = "Clot removed";
    stentStateClass = "text-accent";
  } else if (stentDeployed && gripPct >= 85) {
    stentState = "Gripped — pull back";
    stentStateClass = "text-accent";
  } else if (stentDeployed) {
    stentState = `Gripping ${gripPct}%`;
    stentStateClass = "text-ink-1";
  } else if (stentReady) {
    stentState = "Ready";
    stentStateClass = "text-accent";
    stentMuted = false;
  }

  /* ---------- Hints (guided mode only) ---------- */

  // The branch that leads to the clot (shared with the pill on the X-ray, so both agree).
  const routeToClot = useMemo(
    () => routeToClotNames(graph, thrombus.anchorNodeId),
    [graph, thrombus.anchorNodeId]
  );
  const hint = !isExam && wireActive ? branchHintFor(routeToClot, coaxial.upcomingBifurcation) : null;
  const branchHint = hint && {
    text: hint.kind === 'aim' ? 'Branch ahead: aim for' : 'Branch ahead: pointing at',
    branch: hint.branch,
    aligned: hint.aligned,
  };

  const microCfd = simState.microCfd;
  const showSuctionReadout =
    !isExam &&
    aspActive &&
    !clotRemoved &&
    Boolean(microCfd?.active) &&
    (microCfd?.tipToClotMm ?? 99) <= 16;
  const suctionPct = Math.round(
    Math.max(0, Math.min(1, microCfd?.captureEfficiency ?? 0)) * 100,
  );

  // The slanted catheter tip only needs aiming once it is close to the clot.
  const tipFacesClot =
    showSuctionReadout && (coaxial.aspirationBevelAlign ?? 0) >= 0.8;
  const dialAligned = branchHint?.aligned === true || tipFacesClot;

  /* ---------- Read-outs ---------- */

  const tipAngle = Math.round(((activeDev.torqueDeg % 360) + 360) % 360);
  const activeMeta = DEVICE_META[activeId];
  const activeWhere = activeDev.inserted
    ? (graph.nodes[activeDev.tipNodeId]?.segmentName ?? "at the access point")
    : "not inserted";

  const steerTitle = wireActive
    ? `Drag the dial or tap A / D to turn the wire tip toward a branch. Tip angle ${tipAngle}°.`
    : aspActive
      ? `Drag the dial or tap A / D to turn the slanted catheter tip so it faces the clot. Tip angle ${tipAngle}°.`
      : "Steering works with the wire (press 4) or the aspiration catheter (press 2).";
  const steerNext = isNext("steer");

  const angiogramOn = simState.fluoroMode === "dsa";
  // "Recording" means contrast is still going in. The wash-out that follows is just the picture
  // on screen, and by then the guidance bar has moved on to the next step.
  const angiogramRecording =
    angiogramOn &&
    contrast.dsaActive &&
    (contrast.injecting || contrast.dsaElapsedSec < ANGIOGRAM_INJECT_SEC);
  const roadmapOn = simState.fluoroMode === "roadmap";

  const forceReadout = forceHazard ? (
    <span className="inline-flex items-center gap-1 font-medium text-danger nv-alarm">
      <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      Too much force · {forceN.toFixed(1)} N
    </span>
  ) : forceCaution ? (
    <span className="text-warn">Force {forceN.toFixed(1)} N</span>
  ) : (
    <span>
      Force <span className="text-ink-1">{forceN.toFixed(1)} N</span>
    </span>
  );

  return (
    <section
      aria-label="Controls"
      className="grid h-full select-none grid-cols-[1.35fr_1fr_1.35fr] gap-2"
      onMouseDown={(e) => {
        // Pressing a dock control must never steal keyboard focus: a focused button would
        // swallow Space / Enter, and a focused slider elsewhere would swallow W / S / A / D.
        e.preventDefault();
        const focused = document.activeElement;
        if (focused instanceof HTMLElement && isTypingTarget(focused))
          focused.blur();
      }}
    >
      {/* ------------------------------------------------------------------ */}
      {/* 1 · Devices                                                         */}
      {/* ------------------------------------------------------------------ */}
      <div className={CARD}>
        <SectionLabel
          className={CARD_HEADER}
          right={
            <span title="The selected device and where its tip is">
              <span className="text-ink-2">{activeMeta.short}</span> ·{" "}
              {activeWhere}
            </span>
          }
        >
          Devices
        </SectionLabel>

        <div
          className={cx(
            CARD_BODY_GAP,
            "grid min-h-0 flex-1 grid-cols-5 gap-[6px]",
          )}
        >
          {DEVICE_ORDER.map((id) => {
            const meta = DEVICE_META[id];
            const dev = coaxial.devices[id];
            const isActive = activeId === id;
            const next = !isActive && isNext(`device:${id}`);
            const where = dev.inserted
              ? graph.nodes[dev.tipNodeId]?.segmentName
              : undefined;
            const stateWord =
              id === "bgc" && coaxial.bgcBalloonInflated
                ? "Inflated"
                : id === "aspiration" && coaxial.aspirationPumpOn
                  ? "Suction on"
                  : id === "stentriever" && coaxial.stentrieverDeployed > 0.05
                    ? "Deployed"
                    : null;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onSelectDevice(id)}
                aria-pressed={isActive}
                aria-label={`${meta.name}, key ${meta.key}${stateWord ? `, ${stateWord.toLowerCase()}` : ""}`}
                title={`${meta.clinical}. ${meta.purpose} ${
                  dev.inserted
                    ? `Tip: ${where ?? "at the access point"}.`
                    : "Not inserted yet."
                } Press ${meta.key} to select.`}
                className={cx(
                  "flex min-h-0 min-w-0 flex-col justify-between rounded-control px-[8px] py-[6px] text-left transition-colors",
                  isActive
                    ? "nv-btn-on"
                    : next
                      ? cx(NEXT, "text-ink-1")
                      : "bg-surface-2 text-ink-1 hover:bg-surface-3",
                )}
              >
                <span className="flex items-center justify-between">
                  {next ? (
                    // The coach wants this device: its number becomes a mint key cap.
                    <Kbd className="-my-[2px]">{meta.key}</Kbd>
                  ) : (
                    <span
                      className={cx(
                        "font-mono text-12",
                        isActive ? "text-ink-2" : "text-ink-3",
                      )}
                    >
                      {meta.key}
                    </span>
                  )}
                  {/* Identity colour: filled once the device is inside the patient. */}
                  <span
                    aria-hidden="true"
                    className="h-[8px] w-[8px] shrink-0 rounded-full border-[1.5px]"
                    style={{
                      borderColor: meta.color,
                      backgroundColor: dev.inserted
                        ? meta.color
                        : "transparent",
                    }}
                  />
                </span>
                <span className="min-w-0">
                  <span className="block text-13 font-medium leading-[17px]">
                    {DEVICE_NAME_BREAKS[id] ?? meta.name}
                  </span>
                  {stateWord ? (
                    <span
                      className={cx(
                        "block truncate text-12",
                        id === "bgc" ? "text-warn" : "text-ink-2",
                      )}
                    >
                      {stateWord}
                    </span>
                  ) : null}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* ------------------------------------------------------------------ */}
      {/* 2 · Move                                                            */}
      {/* ------------------------------------------------------------------ */}
      <div className={CARD}>
        <SectionLabel
          className={CARD_HEADER}
          right={
            <span
              className="inline-flex items-center gap-2"
              title="How hard the device is pushing back"
            >
              {precision ? (
                <span className="inline-block h-[4px] w-[48px] overflow-hidden rounded-full bg-surface-3 align-middle">
                  <span
                    className={cx("block", forceFill)}
                    style={{ width: forceWidth }}
                  />
                </span>
              ) : null}
              {forceReadout}
            </span>
          }
        >
          Move
        </SectionLabel>

        <div
          className={cx(
            CARD_BODY_GAP,
            "flex min-h-[52px] flex-1 items-stretch gap-[8px]",
          )}
        >
          <HoldButton
            onHoldStart={() =>
              onSetManualAdvanceSpeed(-BUTTON_ADVANCE_MM_PER_SEC)
            }
            onHoldEnd={() => onSetManualAdvanceSpeed(0)}
            held={heldKeys.has("retract")}
            title={tooltip(ACTION_META.retract)}
            className={cx(
              "h-auto min-w-0 flex-1 flex-col !gap-[4px] px-[8px]",
              isNext("retract") && NEXT,
            )}
          >
            <span className="flex items-center gap-1.5 text-14 font-medium">
              <ArrowDown
                className="h-4 w-4 shrink-0 text-ink-2"
                aria-hidden="true"
              />
              {ACTION_META.retract.label}
            </span>
            <span className="flex items-center gap-1.5 text-12 font-normal text-ink-2">
              Hold <Kbd>{ACTION_META.retract.key}</Kbd>
            </span>
          </HoldButton>

          <HoldButton
            onHoldStart={() =>
              onSetManualAdvanceSpeed(BUTTON_ADVANCE_MM_PER_SEC)
            }
            onHoldEnd={() => onSetManualAdvanceSpeed(0)}
            held={heldKeys.has("advance")}
            title={tooltip(ACTION_META.advance)}
            className={cx(
              "h-auto min-w-0 flex-1 flex-col !gap-[4px] px-[8px]",
              isNext("advance") && NEXT,
            )}
          >
            <span className="flex items-center gap-1.5 text-14 font-medium">
              <ArrowUp
                className="h-4 w-4 shrink-0 text-ink-2"
                aria-hidden="true"
              />
              {ACTION_META.advance.label}
            </span>
            <span className="flex items-center gap-1.5 text-12 font-normal text-ink-2">
              Hold <Kbd>{ACTION_META.advance.key}</Kbd>
            </span>
          </HoldButton>

          {/* Steering: dimmed (but still usable) unless the wire or aspiration catheter is selected */}
          <div
            className={cx(
              "flex w-[104px] shrink-0 items-stretch gap-[2px] transition-opacity",
              !steerActive && !steerNext && "opacity-50",
            )}
            title={steerTitle}
          >
            <HoldButton
              onHoldStart={() => handleSteerDown(-1)}
              onHoldEnd={(committed) => handleSteerUp(-1, committed)}
              held={heldKeys.has("steerLeft")}
              aria-label={`${ACTION_META.steerLeft.label} (${ACTION_META.steerLeft.key})`}
              className={cx(
                "h-auto w-[28px] shrink-0 flex-col !gap-[4px] px-0",
                steerNext && NEXT,
              )}
            >
              <RotateCcw
                className="h-3.5 w-3.5 text-ink-2"
                aria-hidden="true"
              />
              <Kbd>{ACTION_META.steerLeft.key}</Kbd>
            </HoldButton>

            <svg
              ref={dialRef}
              viewBox="0 0 100 100"
              role="slider"
              aria-label="Steering dial"
              aria-valuemin={0}
              aria-valuemax={359}
              aria-valuenow={tipAngle}
              onPointerDown={(e) => {
                if (e.pointerType === "mouse" && e.button !== 0) return;
                try {
                  e.currentTarget.setPointerCapture(e.pointerId);
                } catch {
                  // Without capture the drag simply ends when the pointer leaves the dial.
                }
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
              onPointerUp={releaseDial}
              onPointerCancel={releaseDial}
              onLostPointerCapture={releaseDial}
              onPointerLeave={(e) => {
                if (!e.currentTarget.hasPointerCapture(e.pointerId))
                  releaseDial();
              }}
              className="h-[44px] w-[44px] shrink-0 cursor-grab touch-none self-center active:cursor-grabbing"
            >
              <circle
                cx="50"
                cy="50"
                r="46"
                className={cx(
                  "fill-surface-2",
                  dialAligned || steerNext
                    ? "stroke-accent"
                    : "stroke-line-strong",
                )}
                strokeWidth={dialAligned || steerNext ? 5 : 3}
              />
              {[0, 90, 180, 270].map((deg) => {
                const rad = (deg * Math.PI) / 180;
                return (
                  <line
                    key={deg}
                    x1={50 + Math.cos(rad) * 34}
                    y1={50 + Math.sin(rad) * 34}
                    x2={50 + Math.cos(rad) * 40}
                    y2={50 + Math.sin(rad) * 40}
                    className="stroke-line-strong"
                    strokeWidth="3"
                    strokeLinecap="round"
                  />
                );
              })}
              {/* The pointer wears the selected device's identity colour */}
              <g transform={`rotate(${tipAngle} 50 50)`}>
                {aspActive ? (
                  <path
                    d="M 42 58 L 42 30 L 58 17 L 58 58 Z"
                    fill={DEVICE_META.aspiration.color}
                    strokeLinejoin="round"
                  />
                ) : (
                  <>
                    <path
                      d="M 50 54 L 50 28 Q 50 15 63 15"
                      fill="none"
                      stroke={
                        wireActive ? DEVICE_META.microwire.color : "#8c8c85"
                      }
                      strokeWidth="7"
                      strokeLinecap="round"
                    />
                    <circle
                      cx="63"
                      cy="15"
                      r="5.5"
                      fill={wireActive ? "#eeeeea" : "#a8a8a1"}
                    />
                  </>
                )}
              </g>
              <circle cx="50" cy="50" r="6" className="fill-line-strong" />
            </svg>

            <HoldButton
              onHoldStart={() => handleSteerDown(1)}
              onHoldEnd={(committed) => handleSteerUp(1, committed)}
              held={heldKeys.has("steerRight")}
              aria-label={`${ACTION_META.steerRight.label} (${ACTION_META.steerRight.key})`}
              className={cx(
                "h-auto w-[28px] shrink-0 flex-col !gap-[4px] px-0",
                steerNext && NEXT,
              )}
            >
              <RotateCw className="h-3.5 w-3.5 text-ink-2" aria-hidden="true" />
              <Kbd>{ACTION_META.steerRight.key}</Kbd>
            </HoldButton>
          </div>
        </div>

        {precision ? (
          /* Precision row: same 24px the force bar + hint line take, so the dock never changes height */
          <div className="mt-[6px] flex h-[24px] shrink-0 items-stretch gap-[6px]">
            <button
              type="button"
              onClick={() => onStepAdvanceMm(-STEP_MM)}
              aria-label={`Small step back (${STEP_MM} mm)`}
              title={`Small step back (${STEP_MM} mm)`}
              className="nv-btn h-auto w-[28px] shrink-0 px-0"
            >
              <Minus className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <div
              ref={leverRef}
              role="slider"
              aria-label="Speed lever"
              aria-valuemin={-LEVER_MAX_MM_PER_SEC}
              aria-valuemax={LEVER_MAX_MM_PER_SEC}
              aria-valuenow={Math.round(lever * LEVER_MAX_MM_PER_SEC)}
              onPointerDown={(e) => {
                if (e.pointerType === "mouse" && e.button !== 0) return;
                try {
                  e.currentTarget.setPointerCapture(e.pointerId);
                } catch {
                  // Without capture the lever springs back when the pointer leaves it.
                }
                leverDraggingRef.current = true;
                updateLever(e.clientX);
              }}
              onPointerMove={(e) => {
                if (leverDraggingRef.current) updateLever(e.clientX);
              }}
              onPointerUp={releaseLever}
              onPointerCancel={releaseLever}
              onLostPointerCapture={releaseLever}
              onPointerLeave={(e) => {
                if (!e.currentTarget.hasPointerCapture(e.pointerId))
                  releaseLever();
              }}
              title="Speed lever: drag left to pull back, right to push forward. The further you drag, the faster it moves. It springs back when you let go."
              className="relative min-w-0 flex-1 cursor-ew-resize touch-none overflow-hidden rounded-control bg-surface-2"
            >
              <div className="absolute bottom-1.5 left-1/2 top-1.5 w-px bg-line-strong" />
              <div
                className={cx(
                  "pointer-events-none absolute inset-0 flex items-center justify-between px-[8px] text-12 text-ink-3 transition-opacity",
                  // The handle would slide over a label while the lever is held.
                  lever !== 0 && "opacity-0",
                )}
              >
                <span>Pull</span>
                <span>Push</span>
              </div>
              <div
                className={cx(
                  "pointer-events-none absolute bottom-[3px] top-[3px] -ml-2.5 w-5 rounded-[5px]",
                  lever !== 0 ? "bg-ink-1" : "bg-ink-2",
                )}
                style={{ left: `${50 + lever * 40}%` }}
              />
            </div>
            <button
              type="button"
              onClick={() => onStepAdvanceMm(STEP_MM)}
              aria-label={`Small step forward (${STEP_MM} mm)`}
              title={`Small step forward (${STEP_MM} mm)`}
              className="nv-btn h-auto w-[28px] shrink-0 px-0"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <HoldButton
              onHoldStart={() => {
                onPedalChange(true);
                if (simState.fluoroMode === "dsa") onToggleDsa();
              }}
              onHoldEnd={() => onPedalChange(false)}
              held={heldKeys.has("xray")}
              title={tooltip(ACTION_META.xray)}
              className={cx(
                "h-auto shrink-0 !gap-[6px] px-[8px] text-12",
                simState.fluoroPedalDown && "nv-btn-warn",
              )}
            >
              <span
                aria-hidden="true"
                className={cx(
                  "h-1.5 w-1.5 shrink-0 rounded-full",
                  simState.fluoroPedalDown ? "bg-warn nv-pulse" : "bg-ink-3",
                )}
              />
              {ACTION_META.xray.label}
              <Kbd>{ACTION_META.xray.key}</Kbd>
            </HoldButton>
          </div>
        ) : (
          <>
            <div
              role="meter"
              aria-label="Force"
              aria-valuemin={0}
              aria-valuemax={FORCE_MAX_N}
              aria-valuenow={Number(forceN.toFixed(1))}
              className="mt-[6px] h-[4px] shrink-0 overflow-hidden rounded-full bg-surface-3"
            >
              <div className={forceFill} style={{ width: forceWidth }} />
            </div>
            <div className="mt-[4px] flex h-[16px] shrink-0 items-center justify-between gap-[8px] text-12 text-ink-2">
              {branchHint ? (
                <>
                  <span
                    className="min-w-0 truncate"
                    title={`${branchHint.text} ${branchHint.branch}`}
                  >
                    {branchHint.text}{" "}
                    <span className="font-medium text-ink-1">
                      {branchHint.branch}
                    </span>
                  </span>
                  {branchHint.aligned === true ? (
                    <span className="inline-flex shrink-0 items-center gap-1 font-medium text-accent">
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      Aligned
                    </span>
                  ) : branchHint.aligned === false ? (
                    <span className="shrink-0 text-ink-3">Not aligned</span>
                  ) : null}
                </>
              ) : showSuctionReadout && microCfd ? (
                <>
                  <span className="min-w-0 truncate">
                    {microCfd.tipToClotMm.toFixed(1)} mm from the clot ·{" "}
                    <span
                      className={cx(
                        "font-medium",
                        suctionPct >= 75 ? "text-accent" : "text-ink-1",
                      )}
                    >
                      suction {suctionPct}%
                    </span>
                  </span>
                  {tipFacesClot ? (
                    <span className="inline-flex shrink-0 items-center gap-1 font-medium text-accent">
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      Aligned
                    </span>
                  ) : null}
                </>
              ) : null}
            </div>
          </>
        )}
      </div>

      {/* ------------------------------------------------------------------ */}
      {/* 3 · Actions                                                         */}
      {/* ------------------------------------------------------------------ */}
      <div className={CARD}>
        <div
          className={cx("flex items-center justify-between gap-2", CARD_HEADER)}
        >
          <span className="nv-label">Actions</span>
          <div className="flex min-w-0 items-center gap-1.5">
            {showPulsed ? (
              <Button
                size="sm"
                variant={pulsed ? "on" : clotStuck ? "warn" : "secondary"}
                shortcut={ACTION_META.suctionPulsed.key}
                onClick={onToggleAspirationMode}
                aria-pressed={pulsed}
                title={tooltip(
                  ACTION_META.suctionPulsed,
                  clotStuck
                    ? "The clot is stuck at the tip: switch to pulsed suction."
                    : undefined,
                )}
                className={cx("-my-[2px] h-[24px] px-[8px]", clotStuck && NEXT)}
              >
                Pulsed
              </Button>
            ) : null}
            {showFirmGrip ? (
              <Button
                size="sm"
                variant={firmGripOn ? "on" : "secondary"}
                shortcut={ACTION_META.stentBoost.key}
                onClick={onTogglePushFluff}
                aria-pressed={firmGripOn}
                title={tooltip(
                  ACTION_META.stentBoost,
                  "Stronger grip, slightly more stress on the artery wall.",
                )}
                className="-my-[2px] h-[24px] px-[8px]"
              >
                {ACTION_META.stentBoost.label}
              </Button>
            ) : null}
            <Button
              size="sm"
              variant={replayActive ? "on" : "ghost"}
              disabled={!canReplay || !onReplay}
              onClick={onReplay}
              aria-pressed={replayActive}
              icon={<Play className="h-3.5 w-3.5" aria-hidden="true" />}
              title={
                canReplay
                  ? "Replay the last angiogram frame by frame"
                  : "Run an angiogram first, then replay it here"
              }
              className="-my-[2px] h-[24px] px-[8px]"
            >
              Replay
            </Button>
          </div>
        </div>

        <div
          className={cx(
            CARD_BODY_GAP,
            "grid min-h-0 flex-1 grid-cols-3 grid-rows-2 gap-[6px]",
          )}
        >
          <button
            type="button"
            onClick={onToggleDsa}
            aria-pressed={angiogramOn}
            title={tooltip(ACTION_META.angiogram)}
            className={cx(
              "nv-btn",
              ACTION_BUTTON,
              angiogramRecording
                ? "nv-btn-warn"
                : angiogramOn
                  ? "nv-btn-on"
                  : "",
              isNext("angiogram") && NEXT,
            )}
          >
            <ActionFace
              label={ACTION_META.angiogram.label}
              shortcut={ACTION_META.angiogram.key}
              state={
                angiogramRecording
                  ? "Recording…"
                  : angiogramOn
                    ? "On screen"
                    : null
              }
              stateClass={angiogramRecording ? "text-warn nv-pulse" : undefined}
            />
          </button>

          <button
            type="button"
            onClick={onToggleRoadmap}
            aria-pressed={roadmapOn}
            title={tooltip(ACTION_META.roadmap)}
            className={cx(
              "nv-btn",
              ACTION_BUTTON,
              roadmapOn && "nv-btn-on",
              isNext("roadmap") && NEXT,
            )}
          >
            <ActionFace
              label={ACTION_META.roadmap.label}
              shortcut={ACTION_META.roadmap.key}
              state={roadmapOn ? "On screen" : null}
            />
          </button>

          <HoldButton
            onHoldStart={() => onSetInjectingContrast(true)}
            onHoldEnd={() => onSetInjectingContrast(false)}
            held={heldKeys.has("contrast")}
            title={tooltip(ACTION_META.contrast)}
            className={cx(
              ACTION_BUTTON,
              contrast.injecting && "nv-btn-on",
              isNext("contrast") && NEXT,
            )}
          >
            <ActionFace
              label={ACTION_META.contrast.label}
              shortcut={ACTION_META.contrast.key}
              state={contrast.injecting ? "Injecting…" : null}
            />
          </HoldButton>

          <button
            type="button"
            onClick={onToggleBgcBalloon}
            aria-pressed={coaxial.bgcBalloonInflated}
            title={tooltip(
              ACTION_META.balloon,
              coaxial.bgcBalloonInflated
                ? "Press again to deflate it and let blood flow again."
                : undefined,
            )}
            className={cx(
              "nv-btn",
              ACTION_BUTTON,
              coaxial.bgcBalloonInflated && "nv-btn-warn",
              isNext("balloon") && NEXT,
            )}
          >
            <ActionFace
              label={ACTION_META.balloon.label}
              shortcut={ACTION_META.balloon.key}
              state={coaxial.bgcBalloonInflated ? "Inflated" : null}
              stateClass="text-warn"
            />
          </button>

          <button
            type="button"
            onClick={onToggleAspirationPump}
            aria-pressed={coaxial.aspirationPumpOn}
            title={tooltip(
              ACTION_META.suction,
              coaxial.aspirationPumpOn
                ? `Now ${coaxial.vacuumInHg.toFixed(0)} inHg${
                    ingestPct > 8
                      ? `, clot ${ingestPct}% inside the catheter`
                      : ""
                  }.`
                : undefined,
            )}
            className={cx(
              "nv-btn",
              ACTION_BUTTON,
              coaxial.aspirationPumpOn && "nv-btn-on",
              isNext("suction") && NEXT,
            )}
          >
            <ActionFace
              label={ACTION_META.suction.label}
              shortcut={ACTION_META.suction.key}
              state={
                !coaxial.aspirationPumpOn
                  ? null
                  : clotStuck
                    ? "Clot stuck"
                    : clotCaptured
                      ? "Clot captured"
                      : pulsed
                        ? "On · pulsed"
                        : "On"
              }
              stateClass={
                clotStuck
                  ? "text-warn"
                  : clotCaptured
                    ? "text-accent"
                    : undefined
              }
            />
          </button>

          <button
            type="button"
            onClick={() => onDeployStentriever(stentDeployed ? 0 : 1)}
            aria-pressed={stentDeployed}
            title={tooltip(ACTION_META.stent)}
            className={cx(
              "nv-btn overflow-hidden",
              ACTION_BUTTON,
              stentDeployed && "nv-btn-on",
              isNext("stent") && NEXT,
            )}
          >
            {stentDeployed && !clotRemoved ? (
              <span
                aria-hidden="true"
                className="absolute inset-y-0 left-0 bg-accent/15 transition-[width] duration-150"
                style={{ width: `${gripPct}%` }}
              />
            ) : null}
            <ActionFace
              label={stentDeployed ? "Resheath stent" : ACTION_META.stent.label}
              shortcut={ACTION_META.stent.key}
              state={stentState}
              stateClass={stentStateClass}
              labelClass={
                stentMuted && !isNext("stent") ? "text-ink-2" : undefined
              }
            />
          </button>
        </div>
      </div>
    </section>
  );
};
