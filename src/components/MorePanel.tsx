/**
 * The "More" panel: the single level-2 home for everything on the procedure screen that is
 * not a core control. Four tabs — View · Imaging · Training · Settings.
 *
 * It is stateless with respect to the simulation (everything is read from `simState` and
 * the props) and fills whatever wrapper AngioSuite gives it (a 380px right-hand drawer).
 */
import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  ExternalLink,
  Keyboard,
  Orbit,
  Play,
  RotateCcw,
  Scan,
  Square,
  X,
} from 'lucide-react';
import type { CArmAngles, ClinicalCase, ProctorStep, SimulationState } from '../types/simulation';
import type { MoreTab, SuiteLayout, SystemInfo, UsbRigInfo } from './procedureTypes';
import { DEVICE_META, STEP_TITLES, STEP_WHY } from '../data/glossary';
import {
  Button,
  Chip,
  IconButton,
  Kbd,
  SectionLabel,
  Segmented,
  SliderRow,
  SwitchRow,
  cx,
  type ChipTone,
} from './ui';

export interface DsaToolsPatch {
  pixelShiftX?: number;
  pixelShiftY?: number;
  landmarkMix?: number;
}

type ContrastSource = 'bgc' | 'aspiration' | 'microcatheter';

export interface MorePanelProps {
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

  tab: MoreTab;
  onChangeTab: (t: MoreTab) => void;
  layout: SuiteLayout;
  onChangeLayout: (l: SuiteLayout) => void;
  showFlow: boolean;
  onToggleFlow: () => void;
  detailedHud: boolean;
  onToggleDetailedHud: () => void;
  precision: boolean;
  onTogglePrecision: () => void;
  autopilotActive: boolean;
  onToggleAutopilot: () => void;
  examMode: boolean;
  onToggleExamMode?: () => void;
  proctorSteps: ProctorStep[];
  canReplay: boolean;
  onReplay: () => void;
  audioEnabled: boolean;
  onToggleAudio: () => void;
  onOpenHelp: () => void;
  usbRig?: UsbRigInfo;
  systemInfo?: SystemInfo;
}

/* -------------------------------------------------------------------------- */
/* Static content                                                              */
/* -------------------------------------------------------------------------- */

const TABS: ReadonlyArray<{ value: MoreTab; label: string; title: string }> = [
  { value: 'view', label: 'View', title: 'Screens, X-ray angle and overlays' },
  { value: 'imaging', label: 'Imaging', title: 'Replay, contrast, 3D spin, CT check and dose' },
  { value: 'training', label: 'Training', title: 'Guidance, demo, checklist and emergencies' },
  { value: 'settings', label: 'Settings', title: 'Sound, precision controls and help' },
];

const LAYOUTS: ReadonlyArray<{ value: SuiteLayout; label: string; title: string }> = [
  { value: 'single-3d', label: 'X-ray + 3D', title: 'Frontal X-ray beside the 3D view' },
  { value: 'biplane', label: 'Two X-rays', title: 'Frontal and lateral X-ray side by side (biplane)' },
  { value: 'biplane-3d', label: 'Two X-rays + 3D', title: 'Frontal and lateral X-ray plus the 3D view' },
];

/** The four detector fields of view, widest first. */
const ZOOM_OPTIONS: ReadonlyArray<{ fovCm: number; label: string }> = [
  { fovCm: 32, label: 'Wide' },
  { fovCm: 22, label: 'Normal' },
  { fovCm: 16, label: 'Close' },
  { fovCm: 11, label: 'Closest' },
];

const CONTRAST_RATES = [3, 5, 8];

const CONTRAST_SOURCES: ReadonlyArray<{ value: ContrastSource; label: string }> = [
  { value: 'bgc', label: DEVICE_META.bgc.name },
  { value: 'aspiration', label: 'Aspiration catheter' },
  { value: 'microcatheter', label: DEVICE_META.microcatheter.name },
];

interface AnglePreset {
  id: string;
  label: string;
  title: string;
  planeA: Partial<CArmAngles>;
  planeB?: Partial<CArmAngles>;
}

const STANDARD_PRESETS: ReadonlyArray<AnglePreset> = [
  {
    id: 'townes',
    label: 'AP Townes',
    title: 'AP Townes view: straight on, tilted 15° toward the head',
    planeA: { laoRao: 0, cranCaud: 15, panX: 0, panY: 0 },
  },
  {
    id: 'lateral',
    label: 'Lateral 90°',
    title: 'True lateral: straight from the side (LAO 90°)',
    planeA: { laoRao: 90, cranCaud: 0, panX: 0, panY: 0 },
  },
  {
    id: 'arch',
    label: 'Aortic arch',
    title: 'Aortic arch view: LAO 35°, widest zoom, table moved down to the chest',
    planeA: { laoRao: 35, cranCaud: 0, fovCm: 32, panX: 0, panY: -45 },
  },
  {
    id: 'r-m1',
    label: 'Right M1',
    title: 'Right M1 working view: RAO 16°, CRAN 12°, normal zoom',
    planeA: { laoRao: -16, cranCaud: 12, fovCm: 22, panX: 0, panY: 0 },
  },
  {
    id: 'l-m2',
    label: 'Left M2',
    title: 'Left M2 working view: LAO 20°, CRAN 14°, normal zoom',
    planeA: { laoRao: 20, cranCaud: 14, fovCm: 22, panX: 0, panY: 0 },
  },
  {
    id: 'basilar',
    label: 'Basilar tip',
    title: 'Basilar tip working view: straight on, CRAN 24°, close zoom',
    planeA: { laoRao: 0, cranCaud: 24, fovCm: 16, panX: 0, panY: 0 },
  },
];

const DRILLS: ReadonlyArray<{ kind: 'vasospasm' | 'perforation'; label: string; title: string; line: string }> = [
  {
    kind: 'vasospasm',
    label: 'Artery spasm',
    title: 'Catheter-induced vasospasm drill',
    line: 'The artery clamps down around your device. Relax it with verapamil.',
  },
  {
    kind: 'perforation',
    label: 'Artery puncture',
    title: 'Vessel perforation drill',
    line: 'The artery wall bleeds. Inflate the balloon to seal it, then run a CT check.',
  },
];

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

function formatShift(v: number): string {
  if (v === 0) return '0';
  return `${v > 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;
}

/** Engine status strings → plain words (the raw string stays in the tooltip). */
function plainPhysics(raw: string): string {
  if (/wasm|webassembly/i.test(raw)) return 'fast';
  if (/javascript/i.test(raw)) return 'standard';
  return withoutBrackets(raw);
}

function plainXrayEngine(raw: string): string {
  if (/^(gpu|graphics)/i.test(raw)) return 'graphics card';
  if (/^(cpu|processor)/i.test(raw)) return 'processor (slower)';
  return withoutBrackets(raw);
}

/** "Fast (WebAssembly)" → "fast": the technical name stays in the tooltip. */
function withoutBrackets(raw: string): string {
  return raw.replace(/\s*\(.*\)\s*$/, '').toLowerCase();
}

/** "X-ray" that never breaks across two lines (word joiners around the hyphen). */
const XRAY = 'X\u2060-\u2060ray';

/* -------------------------------------------------------------------------- */
/* Local building blocks                                                       */
/* -------------------------------------------------------------------------- */

function Section({
  title,
  right,
  tight,
  children,
}: {
  title: string;
  right?: React.ReactNode;
  /** For lists of switch rows, which carry their own vertical padding. */
  tight?: boolean;
  children: React.ReactNode;
}) {
  return (
    <section>
      <div className={cx('flex h-7 items-center justify-between gap-3', tight ? 'mb-0' : 'mb-2')}>
        <SectionLabel>{title}</SectionLabel>
        {right}
      </div>
      <div className={tight ? undefined : 'space-y-3'}>{children}</div>
    </section>
  );
}

function Note({ children, className }: { children: React.ReactNode; className?: string }) {
  return <p className={cx('m-0 text-12 text-ink-3', className)}>{children}</p>;
}

/** Tiny schematic of a monitor layout: filled pane = X-ray, outlined pane with a dot = 3D. */
function LayoutGlyph({ layout }: { layout: SuiteLayout }) {
  const panes: Array<{ x: number; w: number; kind: 'xray' | '3d' }> =
    layout === 'single-3d'
      ? [
          { x: 1, w: 25, kind: 'xray' },
          { x: 29, w: 18, kind: '3d' },
        ]
      : layout === 'biplane'
        ? [
            { x: 1, w: 22, kind: 'xray' },
            { x: 25, w: 22, kind: 'xray' },
          ]
        : [
            { x: 1, w: 16, kind: 'xray' },
            { x: 19, w: 16, kind: 'xray' },
            { x: 37, w: 10, kind: '3d' },
          ];
  return (
    <svg width="48" height="28" viewBox="0 0 48 28" aria-hidden="true">
      {panes.map((p) =>
        p.kind === 'xray' ? (
          <rect key={p.x} x={p.x} y={1} width={p.w} height={26} rx={3} fill="currentColor" opacity={0.85} />
        ) : (
          <g key={p.x}>
            <rect
              x={p.x + 0.75}
              y={1.75}
              width={p.w - 1.5}
              height={24.5}
              rx={2.5}
              fill="none"
              stroke="currentColor"
              strokeWidth={1.5}
            />
            <circle cx={p.x + p.w / 2} cy={14} r={2.25} fill="currentColor" />
          </g>
        )
      )}
    </svg>
  );
}

/* -------------------------------------------------------------------------- */
/* Panel                                                                       */
/* -------------------------------------------------------------------------- */

export const MorePanel: React.FC<MorePanelProps> = ({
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
  tab,
  onChangeTab,
  layout,
  onChangeLayout,
  showFlow,
  onToggleFlow,
  detailedHud,
  onToggleDetailedHud,
  precision,
  onTogglePrecision,
  autopilotActive,
  onToggleAutopilot,
  examMode,
  onToggleExamMode,
  proctorSteps,
  canReplay,
  onReplay,
  audioEnabled,
  onToggleAudio,
  onOpenHelp,
  usbRig,
  systemInfo,
}) => {
  const [selectedPlane, setSelectedPlane] = useState<'A' | 'B'>('A');
  const [confirmReset, setConfirmReset] = useState(false);
  const confirmTimerRef = useRef<number | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
    };
  }, []);

  const isExam = examMode || Boolean(simState.examMode);
  const demoRunning = autopilotActive || simState.autopilotActive;
  const { contrast } = simState;

  const activeAngles = selectedPlane === 'A' ? simState.planeA : simState.planeB;
  const updateActiveAngles = selectedPlane === 'A' ? onUpdatePlaneA : onUpdatePlaneB;
  const planeName = selectedPlane === 'A' ? 'frontal' : 'lateral';

  /* ----- X-ray angle presets (behaviour unchanged from the old C-arm drawer) ----- */

  const bestViewPreset: AnglePreset = {
    id: 'best',
    label: 'Best view for this case',
    title: 'Recommended working angles for this case (sets both the frontal and the lateral X-ray)',
    planeA: clinicalCase.recommendedPlaneA,
    planeB: clinicalCase.recommendedPlaneB,
  };

  const isPresetActive = (p: AnglePreset): boolean => {
    const target = p.planeB ? simState.planeA : activeAngles;
    const matchLao = p.planeA.laoRao === undefined || Math.abs(target.laoRao - p.planeA.laoRao) <= 1.5;
    const matchCran = p.planeA.cranCaud === undefined || Math.abs(target.cranCaud - p.planeA.cranCaud) <= 1.5;
    const matchFov = p.planeA.fovCm === undefined || Math.abs(target.fovCm - p.planeA.fovCm) <= 0.5;
    const matchPanY = p.planeA.panY === undefined || Math.abs(target.panY - p.planeA.panY) <= 5;
    if (!matchLao || !matchCran || !matchFov || !matchPanY) return false;
    if (p.planeB) {
      const b = simState.planeB;
      const bLao = p.planeB.laoRao === undefined || Math.abs(b.laoRao - p.planeB.laoRao) <= 1.5;
      const bCran = p.planeB.cranCaud === undefined || Math.abs(b.cranCaud - p.planeB.cranCaud) <= 1.5;
      return bLao && bCran;
    }
    return true;
  };

  const applyPreset = (p: AnglePreset) => {
    const nextA: CArmAngles = { ...simState.planeA, ...p.planeA };
    const nextB: CArmAngles | undefined = p.planeB ? { ...simState.planeB, ...p.planeB } : undefined;
    if (selectedPlane === 'B' && !p.planeB) {
      onUpdatePlaneB({ ...simState.planeB, ...p.planeA });
      return;
    }
    onApplyPreset(nextA, nextB);
  };

  const handleResetAngles = () => {
    const rec = selectedPlane === 'A' ? clinicalCase.recommendedPlaneA : clinicalCase.recommendedPlaneB;
    updateActiveAngles({ ...rec });
  };

  /* ----- Restart case: two clicks within 3 s ----- */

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

  /**
   * A button that keeps focus after a mouse click would swallow the next Space / Enter
   * (Space is the X-ray pedal). Mouse clicks hand focus back; keyboard users keep theirs.
   */
  const releaseFocusAfterMouseClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.detail === 0) return;
    const el = document.activeElement;
    if (!(el instanceof HTMLElement) || !rootRef.current?.contains(el)) return;
    if (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA') return;
    el.blur();
  };

  /* ---------------------------------------------------------------------- */
  /* View                                                                    */
  /* ---------------------------------------------------------------------- */

  const shownLayout: SuiteLayout = isExam ? 'biplane' : layout;
  const zoomValue =
    ZOOM_OPTIONS.find((z) => Math.round(activeAngles.fovCm) === z.fovCm)?.fovCm.toString() ?? '';
  const lateralHidden = selectedPlane === 'B' && shownLayout === 'single-3d';

  const viewTab = (
    <>
      <Section title="Screens">
        <div className="grid grid-cols-3 gap-2" role="group" aria-label="Screens">
          {LAYOUTS.map((l) => {
            const selected = shownLayout === l.value;
            return (
              <button
                key={l.value}
                type="button"
                title={l.title}
                disabled={isExam}
                aria-pressed={selected}
                onClick={() => onChangeLayout(l.value)}
                className={cx(
                  'flex flex-col items-center gap-2 rounded-control border-0 px-1 pb-2.5 pt-3 text-12 font-medium transition-colors duration-150',
                  selected
                    ? 'bg-surface-3 text-ink-1 ring-[1.5px] ring-inset ring-accent/90'
                    : 'bg-surface-2 text-ink-2',
                  isExam ? 'cursor-not-allowed opacity-45' : 'cursor-pointer',
                  !isExam && !selected && 'hover:bg-surface-3 hover:text-ink-1'
                )}
              >
                <span className={selected ? 'text-ink-1' : 'text-ink-3'}>
                  <LayoutGlyph layout={l.value} />
                </span>
                <span>{l.label}</span>
              </button>
            );
          })}
        </div>
        {isExam ? <Note>Exam mode always shows the two X-rays.</Note> : null}
      </Section>

      <Section
        title="X-ray angle"
        right={
          <Button
            variant="ghost"
            size="sm"
            className="-mr-2.5"
            icon={<RotateCcw className="h-3.5 w-3.5" />}
            onClick={handleResetAngles}
            title={`Put the ${planeName} X-ray back to the recommended angle, zoom and beam for this case`}
          >
            Reset angles
          </Button>
        }
      >
        <Segmented
          fullWidth
          ariaLabel="Which X-ray to adjust"
          value={selectedPlane}
          onChange={setSelectedPlane}
          options={[
            { value: 'A', label: 'Frontal', title: 'Adjust the frontal X-ray (plane A)' },
            { value: 'B', label: 'Lateral', title: 'Adjust the lateral X-ray (plane B)' },
          ]}
        />
        {lateralHidden ? (
          <Note>{`The lateral ${XRAY} is not on screen. Pick a layout with two ${XRAY}s above to see it.`}</Note>
        ) : null}

        <div className="space-y-2">
          <Button
            className="w-full"
            variant={isPresetActive(bestViewPreset) ? 'on' : 'secondary'}
            aria-pressed={isPresetActive(bestViewPreset)}
            title={bestViewPreset.title}
            onClick={() => applyPreset(bestViewPreset)}
          >
            {bestViewPreset.label}
          </Button>
          <div className="grid grid-cols-3 gap-2">
            {STANDARD_PRESETS.map((p) => {
              const matched = isPresetActive(p);
              return (
                <Button
                  key={p.id}
                  size="sm"
                  variant={matched ? 'on' : 'secondary'}
                  aria-pressed={matched}
                  title={p.title}
                  onClick={() => applyPreset(p)}
                >
                  {p.label}
                </Button>
              );
            })}
          </div>
        </div>

        <div className="space-y-4 pt-1">
          <div title="LAO / RAO: rotate the X-ray arm toward the patient's left or right">
            <SliderRow
              label="Left / right tilt"
              valueLabel={formatLaoRao(activeAngles.laoRao)}
              min={-90}
              max={90}
              step={1}
              value={Math.round(activeAngles.laoRao)}
              onChange={(v) => updateActiveAngles({ ...activeAngles, laoRao: v })}
            />
          </div>
          <div title="CRAN / CAUD: tilt the X-ray arm toward the head or the feet">
            <SliderRow
              label="Head / foot tilt"
              valueLabel={formatCranCaud(activeAngles.cranCaud)}
              min={-45}
              max={45}
              step={1}
              value={Math.round(activeAngles.cranCaud)}
              onChange={(v) => updateActiveAngles({ ...activeAngles, cranCaud: v })}
            />
          </div>

          <div>
            <div className="mb-2 text-13 text-ink-2" title="Field of view">
              Zoom
            </div>
            <Segmented
              fullWidth
              ariaLabel="Zoom"
              value={zoomValue}
              onChange={(v) => updateActiveAngles({ ...activeAngles, fovCm: Number(v) })}
              options={ZOOM_OPTIONS.map((z) => ({
                value: String(z.fovCm),
                label: z.label,
                title: `${z.fovCm} cm field of view`,
              }))}
            />
          </div>

          <div className="space-y-4">
            <div title="Collimation, left and right shutters">
              <SliderRow
                label="Narrow the beam: sides"
                valueLabel={`${Math.round(activeAngles.collimationX * 100)}%`}
                min={0}
                max={0.42}
                step={0.02}
                value={activeAngles.collimationX}
                onChange={(v) => updateActiveAngles({ ...activeAngles, collimationX: v })}
              />
            </div>
            <div title="Collimation, top and bottom shutters">
              <SliderRow
                label="Narrow the beam: top and bottom"
                valueLabel={`${Math.round(activeAngles.collimationY * 100)}%`}
                min={0}
                max={0.42}
                step={0.02}
                value={activeAngles.collimationY}
                onChange={(v) => updateActiveAngles({ ...activeAngles, collimationY: v })}
              />
            </div>
            <Note>Less dose, sharper picture.</Note>
          </div>
        </div>
      </Section>

      <Section title="Overlays" tight>
        <SwitchRow
          label="Detailed read-outs on the X-ray"
          hint="Zoom, tube settings and frame rate in the corners"
          checked={detailedHud}
          onChange={() => onToggleDetailedHud()}
        />
        <SwitchRow
          label="Show arteries on the X-ray"
          hint={isExam ? 'Off in exam mode' : 'A teaching aid: draws the 3D arteries over the picture'}
          checked={simState.show3DOverlayOnFluoro && !isExam}
          disabled={isExam}
          onChange={() => onToggle3DOverlay()}
        />
        <SwitchRow
          label="Artery names"
          checked={simState.showVesselLabels}
          onChange={() => onToggleVesselLabels()}
        />
        <SwitchRow label="Blood-flow animation in 3D" checked={showFlow} onChange={() => onToggleFlow()} />
        <SwitchRow label="X-ray beams in 3D" checked={showCArmRays} onChange={() => onToggleCArmRays()} />
      </Section>
    </>
  );

  /* ---------------------------------------------------------------------- */
  /* Imaging                                                                 */
  /* ---------------------------------------------------------------------- */

  const pixelShiftX = contrast.pixelShiftX ?? 0;
  const pixelShiftY = contrast.pixelShiftY ?? 0;
  const landmarkPct = Math.round((contrast.landmarkMix ?? 0.08) * 100);
  const spinMode = simState.dynaCt?.spinMode ?? 'idle';
  const spinBlocked = spinMode !== 'idle' || demoRunning;

  const psdMgy = Math.round(simState.skinDose?.peakSkinDoseMgy ?? 0);
  const psdHigh = psdMgy >= 2000;
  const psdWarn = psdMgy >= 800 && !psdHigh;
  const alaraAdvice = simState.skinDose?.alaraAdvice ?? null;
  const doseTone: ChipTone = psdHigh ? 'danger' : psdWarn ? 'warn' : 'neutral';
  const doseWord = psdHigh ? 'High' : psdWarn ? 'Rising' : 'Low';
  const doseAwayFrom = (simState.skinDose?.hotspotLaoRaoDeg ?? 0) >= 0 ? 'RAO' : 'LAO';
  const doseAdvice = psdHigh
    ? `Skin dose is high in one spot. Tilt the frontal ${XRAY} about 20° toward ${doseAwayFrom}, narrow the beam and take fewer angiograms.`
    : psdWarn
      ? `Skin dose is building up in one spot. Tilt the frontal ${XRAY} about 15° toward ${doseAwayFrom}, or narrow the beam.`
      : 'Changing the angle now and then and narrowing the beam keeps skin dose low.';

  const imagingTab = (
    <>
      <Section title="Replay">
        <Button
          className="w-full"
          icon={<Play className="h-4 w-4" />}
          disabled={!canReplay}
          onClick={onReplay}
          title="Play back the last recorded angiogram frame by frame"
        >
          Replay last angiogram
        </Button>
        {!canReplay ? <Note>Nothing recorded yet. Run an angiogram first.</Note> : null}
      </Section>

      <Section title="Contrast">
        <div className="flex items-center justify-between gap-3">
          <span className="text-13 text-ink-2" title="Contrast injection rate">
            Injection speed
          </span>
          <Segmented
            size="sm"
            ariaLabel="Injection speed"
            value={String(contrastRateMlPerSec)}
            onChange={(v) => onChangeContrastRate(Number(v))}
            options={CONTRAST_RATES.map((rate) => ({ value: String(rate), label: `${rate} mL/s` }))}
          />
        </div>
        <label className="flex items-center justify-between gap-3">
          <span className="text-13 text-ink-2" title="Injection catheter">
            Inject through
          </span>
          <select
            className="nv-input w-[188px] cursor-pointer"
            value={contrast.sourceDevice}
            onChange={(e) => {
              onChangeContrastSource(e.target.value as ContrastSource);
              e.currentTarget.blur();
            }}
            onKeyUp={(e) => {
              if (e.key === 'Escape') e.currentTarget.blur();
            }}
          >
            {CONTRAST_SOURCES.map((s) => (
              <option key={s.value} value={s.value}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      </Section>

      <Section
        title="Clean up the angiogram"
        right={
          <Button
            variant="ghost"
            size="sm"
            className="-mr-2.5"
            onClick={() => onSetDsaTools({ pixelShiftX: 0, pixelShiftY: 0 })}
            title="Auto pixel shift: line the mask up again to remove ghost outlines of bone"
          >
            Align automatically
          </Button>
        }
      >
        <Note>If bone outlines ghost through the angiogram, nudge the picture until they vanish.</Note>
        <div title="Pixel shift, horizontal">
          <SliderRow
            label="Shift left / right"
            valueLabel={formatShift(pixelShiftX)}
            min={-2}
            max={2}
            step={0.25}
            value={pixelShiftX}
            onChange={(v) => onSetDsaTools({ pixelShiftX: v })}
          />
        </div>
        <div title="Pixel shift, vertical">
          <SliderRow
            label="Shift up / down"
            valueLabel={formatShift(pixelShiftY)}
            min={-2}
            max={2}
            step={0.25}
            value={pixelShiftY}
            onChange={(v) => onSetDsaTools({ pixelShiftY: v })}
          />
        </div>
        <div title="Landmarking: how much bone stays visible behind the arteries">
          <SliderRow
            label="Bone landmarks"
            valueLabel={`${landmarkPct}%`}
            min={0}
            max={25}
            step={1}
            value={landmarkPct}
            onChange={(v) => onSetDsaTools({ landmarkMix: v / 100 })}
          />
        </div>
      </Section>

      <Section title="3D and CT">
        <div className="space-y-1.5">
          <Button
            className="w-full"
            variant={spinMode === '3dra' ? 'on' : 'secondary'}
            icon={<Orbit className="h-4 w-4" />}
            disabled={!onStart3draSpin || spinBlocked}
            onClick={onStart3draSpin}
            title="3D rotational angiography: a 200° spin that finds the best working angle"
          >
            {spinMode === '3dra' ? 'Spinning…' : '3D spin — find the best angle'}
          </Button>
          <Note>{`The ${XRAY} arm sweeps around the head, then sets the frontal ${XRAY} to the clearest angle.`}</Note>
        </div>
        <div className="space-y-1.5">
          <Button
            className="w-full"
            variant={spinMode === 'dynact' ? 'on' : 'secondary'}
            icon={<Scan className="h-4 w-4" />}
            disabled={!onStartDynaCtSpin || spinBlocked}
            onClick={onStartDynaCtSpin}
            title="Cone-beam CT on the table (DynaCT) to look for bleeding"
          >
            {spinMode === 'dynact' ? 'Scanning…' : 'CT check for bleeding'}
          </Button>
          <Note>A quick CT on the table. Use it after a suspected artery puncture.</Note>
        </div>
        {demoRunning ? <Note>Not available while the demo is running.</Note> : null}
      </Section>

      <Section title="Skin dose">
        <div>
          <div className="flex items-center justify-between gap-3">
            <span
              className="text-13 text-ink-2"
              title="Peak skin dose (PSD). Skin reddening becomes possible from about 2,000 mGy."
            >
              Highest dose on the skin
            </span>
            <span className="flex items-center gap-2">
              <span className="text-13 font-medium text-ink-1">{psdMgy.toLocaleString('en-US')} mGy</span>
              <Chip tone={doseTone} icon={psdHigh || psdWarn ? <AlertTriangle className="h-3 w-3" /> : undefined}>
                {doseWord}
              </Chip>
            </span>
          </div>
          <div className="mt-2 h-1 overflow-hidden rounded-full bg-surface-3" aria-hidden="true">
            <div
              className={cx('h-full rounded-full', psdHigh ? 'bg-danger' : psdWarn ? 'bg-warn' : 'bg-ink-3')}
              style={{ width: `${Math.min(100, (psdMgy / 2000) * 100)}%` }}
            />
          </div>
        </div>
        <Note className={psdHigh || psdWarn ? '!text-ink-2' : undefined}>
          <span title={alaraAdvice ?? undefined}>{doseAdvice}</span>
        </Note>
      </Section>
    </>
  );

  /* ---------------------------------------------------------------------- */
  /* Training                                                                */
  /* ---------------------------------------------------------------------- */

  const doneCount = proctorSteps.filter((s) => s.completed).length;
  const currentStepId =
    proctorSteps.find((s) => s.active && !s.completed)?.id ?? proctorSteps.find((s) => !s.completed)?.id ?? null;
  const drillsBlocked = isExam || demoRunning;

  const trainingTab = (
    <>
      <Section title="Guidance">
        <Segmented
          fullWidth
          ariaLabel="Guidance"
          value={isExam ? 'exam' : 'guided'}
          onChange={(v) => {
            if ((v === 'exam') !== isExam) onToggleExamMode?.();
          }}
          options={[
            { value: 'guided', label: 'Guided', title: 'Step-by-step hints', disabled: !onToggleExamMode },
            { value: 'exam', label: 'Exam', title: 'No hints. You are scored.', disabled: !onToggleExamMode },
          ]}
        />
        <Note>
          {isExam
            ? 'Exam mode is on: no hints, no checklist. You are scored when you finish.'
            : 'Exam mode turns off the hints and the checklist, and scores you when you finish.'}
        </Note>
      </Section>

      <Section title="Demo">
        <Button
          className="w-full"
          variant={demoRunning ? 'on' : 'secondary'}
          icon={demoRunning ? <Square className="h-3.5 w-3.5" /> : <Play className="h-4 w-4" />}
          disabled={isExam}
          onClick={onToggleAutopilot}
          title={demoRunning ? 'Stop the demo and take over' : 'Watch the simulator do the whole procedure'}
        >
          <span>{demoRunning ? 'Stop demo' : 'Watch demo'}</span>
          {!isExam ? <Kbd>P</Kbd> : null}
        </Button>
        <Note>
          {isExam
            ? 'Not available in exam mode.'
            : 'The simulator does the whole procedure while you watch. Press any control to take over.'}
        </Note>
      </Section>

      <Section
        title="Checklist"
        right={
          !isExam && proctorSteps.length > 0 ? (
            <span className="text-12 text-ink-3">
              {doneCount} of {proctorSteps.length} done
            </span>
          ) : undefined
        }
      >
        {isExam ? (
          <Note>Hidden in exam mode.</Note>
        ) : (
          <ol className="m-0 list-none space-y-3 p-0">
            {proctorSteps.map((step) => {
              const current = step.id === currentStepId;
              const why = STEP_WHY[step.id] ?? step.detail;
              return (
                <li key={step.id} className="flex gap-3" aria-current={current ? 'step' : undefined}>
                  <span className="mt-px flex h-[18px] w-4 shrink-0 items-center justify-center">
                    {step.completed ? (
                      <Check className="h-4 w-4 text-accent" aria-label="Done" />
                    ) : current ? (
                      <span className="h-2 w-2 rounded-full bg-accent" role="img" aria-label="Current step" />
                    ) : (
                      <span className="h-2 w-2 rounded-full bg-surface-3" aria-hidden="true" />
                    )}
                  </span>
                  <span className="min-w-0">
                    <span
                      className={cx(
                        'block text-13 font-medium',
                        current ? 'text-ink-1' : 'text-ink-2'
                      )}
                    >
                      {STEP_TITLES[step.id] ?? step.title.replace(/^\d+\.\s*/, '')}
                    </span>
                    <span className="block text-12 text-ink-3">{why}</span>
                  </span>
                </li>
              );
            })}
          </ol>
        )}
      </Section>

      {onTriggerDrill ? (
        <Section title="Practice an emergency">
          <div className="grid grid-cols-2 gap-3">
            {DRILLS.map((d) => (
              <div key={d.kind} className="space-y-1.5">
                <Button
                  className="w-full"
                  disabled={drillsBlocked}
                  onClick={() => onTriggerDrill(d.kind)}
                  title={d.title}
                >
                  {d.label}
                </Button>
                <Note>{d.line}</Note>
              </div>
            ))}
          </div>
          {drillsBlocked ? (
            <Note>
              {isExam ? 'Not available in exam mode.' : 'Not available while the demo is running.'}
            </Note>
          ) : null}
        </Section>
      ) : null}

      <Section title="Start over">
        <Button
          className="w-full"
          variant={confirmReset ? 'danger-solid' : 'danger'}
          icon={
            confirmReset ? <AlertTriangle className="h-4 w-4" /> : <RotateCcw className="h-4 w-4" />
          }
          onClick={handleResetCaseClick}
          title="Put the devices, the clot and the score back to the start of this case"
        >
          {confirmReset ? 'Click again to restart' : 'Restart case'}
        </Button>
        <Note>Puts the devices, the clot and your score back to the start.</Note>
      </Section>
    </>
  );

  /* ---------------------------------------------------------------------- */
  /* Settings                                                                */
  /* ---------------------------------------------------------------------- */

  const rigStatus = usbRig?.connecting ? 'Connecting…' : usbRig?.connected ? 'Connected' : 'Not connected';

  const settingsTab = (
    <>
      <Section title="Preferences" tight>
        <SwitchRow
          label="Sound"
          hint="Equipment sounds and alerts"
          checked={audioEnabled}
          onChange={() => onToggleAudio()}
        />
        <SwitchRow
          label="Precision controls"
          hint={`Adds a speed lever, small-step buttons and a manual ${XRAY} pedal to the dock`}
          checked={precision}
          onChange={() => onTogglePrecision()}
        />
      </Section>

      <Section title="Help">
        <div className="space-y-2">
          <Button className="w-full" icon={<Keyboard className="h-4 w-4" />} onClick={onOpenHelp}>
            <span className="flex-1 text-left">Controls and shortcuts</span>
            <Kbd>?</Kbd>
          </Button>
          <a
            className="nv-btn w-full no-underline"
            href="./docs/"
            target="_blank"
            rel="noopener noreferrer"
            title="Opens the illustrated user manual in a new tab"
          >
            <BookOpen className="h-4 w-4" />
            <span className="flex-1 text-left">User manual</span>
            <ExternalLink className="h-3.5 w-3.5 text-ink-3" />
          </a>
        </div>
      </Section>

      {usbRig && usbRig.supported ? (
        <Section title="USB training rig">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-2">
              <Chip
                tone={usbRig.connected ? 'accent' : 'neutral'}
                icon={usbRig.connected ? <Check className="h-3 w-3" /> : undefined}
              >
                {rigStatus}
              </Chip>
              {usbRig.connected && usbRig.portLabel ? (
                <span className="min-w-0 truncate text-12 text-ink-3" title={usbRig.portLabel}>
                  {usbRig.portLabel}
                </span>
              ) : null}
            </div>
            <Button size="sm" className="shrink-0" disabled={usbRig.connecting} onClick={usbRig.onToggle}>
              {usbRig.connected ? 'Disconnect' : 'Connect'}
            </Button>
          </div>
          {usbRig.error ? (
            <p className="m-0 text-12 text-danger" role="alert">
              {usbRig.error}
            </p>
          ) : (
            <Note>Drive the devices with a home-built hardware controller plugged in over USB.</Note>
          )}
        </Section>
      ) : null}

      {systemInfo ? (
        <div className="space-y-0.5">
          <Note>
            <span title={systemInfo.physics}>Physics engine: {plainPhysics(systemInfo.physics)}</span>
          </Note>
          <Note>
            <span title={systemInfo.gpu}>X-ray engine: {plainXrayEngine(systemInfo.gpu)}</span>
          </Note>
        </div>
      ) : null}
    </>
  );

  const body =
    tab === 'view' ? viewTab : tab === 'imaging' ? imagingTab : tab === 'training' ? trainingTab : settingsTab;

  return (
    <div
      ref={rootRef}
      role="complementary"
      aria-label="More"
      className="nv-popover nv-rise flex h-full select-none flex-col overflow-hidden"
      onClick={releaseFocusAfterMouseClick}
    >
      <div className="flex shrink-0 items-center justify-between pb-2 pl-4 pr-2 pt-2">
        <h2 className="m-0 text-16 font-semibold text-ink-1">More</h2>
        <IconButton label="Close" onClick={onClose}>
          <X className="h-4 w-4" />
        </IconButton>
      </div>
      <div className="shrink-0 border-b border-line px-4 pb-3">
        <Segmented fullWidth ariaLabel="More" value={tab} onChange={onChangeTab} options={TABS} />
      </div>
      <div key={tab} className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 pb-5 pt-3">
        {body}
      </div>
    </div>
  );
};

export default MorePanel;
