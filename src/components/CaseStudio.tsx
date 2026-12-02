import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Check, ChevronRight, Loader2, Play, RefreshCw, Upload, X } from 'lucide-react';
import type {
  ClinicalCase,
  ImagingModality,
  PreOpAnatomySummary,
  SegmentationSettings,
  ThrombusFirmness,
  VascularGraph,
  Vec3,
} from '../types/simulation';
import { collectNodesForClot, findClosestVesselNode, getDescendants } from '../engine/anatomyGenerator';
import { parseMedicalFiles } from '../engine/volumeParser';
import {
  createCustomCaseFromImport,
  extractVascularGraphFromVolume,
} from '../engine/vesselSegmentation';
import {
  fetchSampleRealNiftiFile,
  TOPCOW_DATASET_LICENSE,
  TOPCOW_DATASET_SOURCE,
  type RealCaseSummary,
} from '../engine/realCaseLoader';
import { computePreOpAnatomySummary } from '../engine/preOpPlanner';
import {
  CLOT_FIRMNESS_META,
  DIFFICULTY_META,
  caseDisplayName,
  patientPhrase,
  plainStrategy,
} from '../data/glossary';
import { usePrefs } from '../state/prefs';
import { useBrand } from '../state/brand';
import { MPRViewer } from './MPRViewer';
import { VascularTwin3D } from './VascularTwin3D';
import {
  Button,
  Chip,
  IconButton,
  SectionLabel,
  Segmented,
  SliderRow,
  SwitchRow,
  cx,
  type SegmentedOption,
} from './ui';

export interface CaseStudioProps {
  cases: ClinicalCase[];
  realSummaries: RealCaseSummary[];
  loadingCaseId: string | null;
  loadError: string | null;
  activeCase: ClinicalCase;
  onSelectCase: (caseId: string) => void;
  onImportCustomCase: (customCase: ClinicalCase) => void;
  onLaunchAngioSuite: (
    configuredCase: ClinicalCase,
    examMode?: boolean,
    options?: { demo?: boolean }
  ) => void;
  onOpenHelp?: () => void;
}

/* -------------------------------------------------------------------------- */
/* Vocabulary local to this screen                                             */
/* -------------------------------------------------------------------------- */

type StudioView = 'briefing' | 'setup';
type LaunchMode = 'guided' | 'exam';

const VIEW_OPTIONS: ReadonlyArray<SegmentedOption<StudioView>> = [
  { value: 'briefing', label: 'Briefing', title: 'The patient, the plan and the anatomy' },
  { value: 'setup', label: 'Scan & clot setup', title: 'Look through the scan and change the clot' },
];

const MODE_OPTIONS: ReadonlyArray<SegmentedOption<LaunchMode>> = [
  { value: 'guided', label: 'Guided', title: 'Step-by-step hints' },
  { value: 'exam', label: 'Exam', title: 'No hints. You are scored.' },
];

interface WindowPreset {
  id: string;
  label: string;
  title: string;
  width: number;
  level: number;
}

const WINDOW_PRESETS: WindowPreset[] = [
  { id: 'cta', label: 'Arteries', title: 'CT angiography window (width 700, level 220)', width: 700, level: 220 },
  { id: 'brain', label: 'Brain', title: 'Brain tissue window (width 90, level 40)', width: 90, level: 40 },
  { id: 'bone', label: 'Bone', title: 'Bone window (width 2200, level 550)', width: 2200, level: 550 },
  { id: 'mra', label: 'MR', title: 'MR angiography window (width 650, level 300)', width: 650, level: 300 },
];

const WINDOW_OPTIONS: ReadonlyArray<SegmentedOption<string>> = WINDOW_PRESETS.map((p) => ({
  value: p.id,
  label: p.label,
  title: p.title,
}));

const FIRMNESS_ORDER: ThrombusFirmness[] = ['soft', 'mixed', 'firm_calcified'];

const FIRMNESS_OPTIONS: ReadonlyArray<SegmentedOption<ThrombusFirmness>> = FIRMNESS_ORDER.map((value) => ({
  value,
  label: CLOT_FIRMNESS_META[value].label,
  title: CLOT_FIRMNESS_META[value].hint,
}));

const ARCH_PLAIN: Record<PreOpAnatomySummary['archType'], string> = {
  'Type I': 'Gentle',
  'Type II': 'Moderate',
  'Type III': 'Steep',
};

const BEND_PLAIN: Record<PreOpAnatomySummary['siphonTortuosityGrade'], string> = {
  'Grade I': 'Gentle',
  'Grade II': 'Moderate',
  'Grade III': 'Tight',
  'Grade IV': 'Very tight',
};

const NIHSS_TITLE = 'NIHSS: stroke severity score from 0 to 42. Higher is worse.';

const isRealCase = (c: ClinicalCase) => Boolean(c.isRealData || c.volume.isRealScan);

function formatSpacing(s: [number, number, number]): string {
  const f = (v: number) => (v >= 1 ? v.toFixed(1) : v.toFixed(2));
  return `${f(s[0])} × ${f(s[1])} × ${f(s[2])} mm`;
}

function scanKind(modality: ImagingModality): 'CT' | 'MR' | 'image' {
  if (modality === 'TOF-MRA') return 'MR';
  if (modality === '2D-ANGIO') return 'image';
  return 'CT';
}

/** Short source label for a case card chip. */
function sourceChipLabel(modality: ImagingModality, training: boolean): string {
  if (training) return 'Training';
  const kind = scanKind(modality);
  return kind === 'image' ? 'Image' : `${kind} scan`;
}

/** Source phrase for the line under the case name. */
function sourcePhrase(c: Pick<ClinicalCase, 'modality'>, kind: 'real' | 'training' | 'import'): string {
  if (kind === 'training') return 'training anatomy';
  const scan = scanKind(c.modality);
  const noun = scan === 'image' ? 'angiogram image' : `${scan} scan`;
  return kind === 'import' ? `your imported ${noun}` : `real ${noun}`;
}

function nihssSeverity(nihss: number): string {
  if (nihss <= 4) return 'mild';
  if (nihss <= 15) return 'moderate';
  if (nihss <= 20) return 'moderate to severe';
  return 'severe';
}

/**
 * Plain case name in sentence case. `caseDisplayName` keeps whatever capitals the artery label
 * has ("Left internal carotid Cavernous/Supraclinoid occlusion"), which matters once the clot is
 * moved or a scan is imported; abbreviations such as M1, ACA and PCom stay as they are.
 */
function caseName(occlusionLabel: string): string {
  return caseDisplayName(occlusionLabel).replace(
    /([\s/-])([A-Z][a-z]{2,})\b/g,
    (_match, sep: string, word: string) => `${sep}${word.toLowerCase()}`
  );
}

/** "Right M1 occlusion" → "right M1" (keeps names such as "ACom" intact). */
function arteryFromName(displayName: string): string {
  const s = displayName.replace(/\s+occlusion$/i, '');
  if (s.length > 1 && /[a-z]/.test(s.charAt(1))) return `${s.charAt(0).toLowerCase()}${s.slice(1)}`;
  return s;
}

/**
 * The planner's one-line tip is written for specialists. Its five fixed openings map onto
 * plain sentences; anything unrecognised is shown as written.
 */
function plainTip(preOp: PreOpAnatomySummary): string {
  const note = preOp.difficultyNote;
  const width = `${preOp.targetCaliberMm.toFixed(1)} mm`;
  if (note.startsWith('360°')) {
    return 'The neck artery makes a full loop and the arch is steep. Slide the aspiration catheter over the microcatheter so it does not kink.';
  }
  if (note.startsWith('Firm/calcified')) {
    return 'The clot is firm. Inflate the balloon, then use a firm stent grip or pulsed suction to work it loose.';
  }
  if (note.startsWith('High siphon')) {
    return `The artery bends tightly on the way up (${preOp.siphonTortuosityGrade}). Take the aspiration catheter past the bends slowly, over the microcatheter.`;
  }
  if (note.startsWith('Distal')) {
    return `The artery is narrow at the clot (${width}). Pull back gently.`;
  }
  if (note.startsWith('Favorable')) {
    return `Access is straightforward and the artery is wide at the clot (${width}), so this should go smoothly.`;
  }
  return note;
}

/* -------------------------------------------------------------------------- */
/* Small local parts                                                           */
/* -------------------------------------------------------------------------- */

function CaseCard({
  name,
  meta,
  difficulty,
  source,
  selected,
  loading,
  startHere,
  title,
  onClick,
}: {
  name: string;
  meta: string;
  difficulty: ClinicalCase['difficulty'];
  source: string;
  selected: boolean;
  loading?: boolean;
  startHere?: boolean;
  title?: string;
  onClick: () => void;
}) {
  const level = DIFFICULTY_META[difficulty];
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={selected}
      aria-busy={loading || undefined}
      title={title}
      className={cx(
        'block w-full rounded-panel px-3 py-2.5 text-left transition-colors duration-150',
        selected ? 'bg-surface-3 ring-[1.5px] ring-inset ring-accent/90' : 'bg-surface-1 hover:bg-surface-2'
      )}
    >
      <span className="flex h-[22px] items-center justify-between gap-2">
        <span className="truncate text-14 font-medium text-ink-1">{name}</span>
        {loading ? (
          <Loader2 className="h-4 w-4 shrink-0 animate-spin text-ink-2" aria-label="Loading" />
        ) : startHere ? (
          <Chip tone="accent" className="shrink-0">
            Start here
          </Chip>
        ) : null}
      </span>
      <span className={cx('mt-0.5 block truncate text-12', selected ? 'text-ink-2' : 'text-ink-3')}>{meta}</span>
      <span className="mt-2 flex flex-wrap gap-1.5">
        <Chip title={level.hint} className={selected ? '!bg-surface-1' : undefined}>
          {level.label}
        </Chip>
        <Chip className={selected ? '!bg-surface-1' : undefined}>{source}</Chip>
      </span>
    </button>
  );
}

function CaseGroup({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <section>
      <h3 className="nv-label mb-2 px-1">{label}</h3>
      <div className="space-y-1.5">{children}</div>
    </section>
  );
}

function BriefCard({
  label,
  title,
  children,
}: {
  label: string;
  title?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="nv-card p-4" title={title}>
      <h3 className="nv-label mb-2">{label}</h3>
      {children}
    </section>
  );
}

function GlanceRow({ label, value, title }: { label: string; value: React.ReactNode; title?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1" title={title}>
      <dt className="text-13 text-ink-2">{label}</dt>
      <dd className="m-0 text-right text-13 font-medium text-ink-1">{value}</dd>
    </div>
  );
}

function SettingsSection({
  label,
  right,
  children,
}: {
  label: string;
  right?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section>
      <div className="mb-3 flex h-7 items-center justify-between gap-3">
        <SectionLabel>{label}</SectionLabel>
        {right}
      </div>
      {children}
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Cases screen                                                                */
/* -------------------------------------------------------------------------- */

export const CaseStudio: React.FC<CaseStudioProps> = ({
  cases,
  realSummaries,
  loadingCaseId,
  loadError,
  activeCase,
  onSelectCase,
  onImportCustomCase,
  onLaunchAngioSuite,
  onOpenHelp,
}) => {
  const [prefs, updatePrefs] = usePrefs();
  const [brand] = useBrand();

  // Working graph & clot configuration (resets when the case changes)
  const [workingGraph, setWorkingGraph] = useState<VascularGraph>(activeCase.graph);
  const [clotNodeId, setClotNodeId] = useState<string>(activeCase.initialClotNodeId);
  const [clotLengthMm, setClotLengthMm] = useState<number>(activeCase.initialClotLengthMm);
  const [clotFirmness, setClotFirmness] = useState<ThrombusFirmness>(activeCase.initialClotFirmness);

  // Scan display
  const [windowWidth, setWindowWidth] = useState<number>(activeCase.volume.defaultWindow ?? 700);
  const [windowLevel, setWindowLevel] = useState<number>(activeCase.volume.defaultLevel ?? 220);
  const [activePresetId, setActivePresetId] = useState<string>(
    activeCase.modality === 'TOF-MRA' ? 'mra' : 'cta'
  );
  const [showMip, setShowMip] = useState<boolean>(false);
  const [showSegOverlay, setShowSegOverlay] = useState<boolean>(true);

  // Level 1 (briefing) vs level 2 (scan & clot setup), and how the case is launched
  const [view, setView] = useState<StudioView>('briefing');
  const [launchMode, setLaunchMode] = useState<LaunchMode>('guided');

  // Vessel detection
  const [segSettings, setSegSettings] = useState<SegmentationSettings>({
    thresholdHu: activeCase.volume.vesselThresholdDefault ?? 240,
    skullStripEnabled: true,
    minBranchRadiusMm: 0.7,
    smoothingIterations: 2,
  });
  const [vesselVoxelCount, setVesselVoxelCount] = useState<number | null>(null);
  const [resegmentNotice, setResegmentNotice] = useState<string | null>(null);

  // Import
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [importBusy, setImportBusy] = useState(false);
  const [importFeedback, setImportFeedback] = useState<{
    kind: 'ok' | 'err';
    text: string;
    detail?: string;
  } | null>(null);

  // Which not-yet-loaded real scan the screen is waiting for (see `pendingSummary`)
  const [interacted, setInteracted] = useState(false);
  const [requestedId, setRequestedId] = useState<string | null>(null);

  // The 3D view is costly to build, so it mounts once the first case to show is known
  // (on a cold start that is the real scan that is still downloading, not the placeholder).
  const [twinMounted, setTwinMounted] = useState(false);

  useEffect(() => {
    setWorkingGraph(activeCase.graph);
    setClotNodeId(activeCase.initialClotNodeId);
    setClotLengthMm(activeCase.initialClotLengthMm);
    setClotFirmness(activeCase.initialClotFirmness);
    setWindowWidth(activeCase.volume.defaultWindow ?? 700);
    setWindowLevel(activeCase.volume.defaultLevel ?? 220);
    setActivePresetId(activeCase.modality === 'TOF-MRA' ? 'mra' : 'cta');
    setSegSettings((prev) => ({
      ...prev,
      thresholdHu: activeCase.volume.vesselThresholdDefault ?? 240,
    }));
    setVesselVoxelCount(null);
    setResegmentNotice(null);
  }, [activeCase]);

  const realList = useMemo(
    () =>
      realSummaries.map((rs) => ({
        summary: rs,
        loaded: cases.find((c) => c.id === rs.id) ?? null,
      })),
    [realSummaries, cases]
  );
  const syntheticCases = useMemo(
    () => cases.filter((c) => !isRealCase(c) && !c.isCustomImport),
    [cases]
  );
  const importedCases = useMemo(() => cases.filter((c) => c.isCustomImport), [cases]);

  // A real scan that is still downloading and will replace what is on screen: either the one
  // the user just picked, or (before any pick) the scan the app loads on startup.
  const pendingSummary = useMemo(() => {
    if (loadingCaseId === null || loadingCaseId === activeCase.id) return null;
    if (requestedId !== loadingCaseId && interacted) return null;
    return realSummaries.find((rs) => rs.id === loadingCaseId) ?? null;
  }, [loadingCaseId, activeCase.id, requestedId, interacted, realSummaries]);
  const pending = pendingSummary !== null;
  const selectedCaseId = pendingSummary ? pendingSummary.id : activeCase.id;

  useEffect(() => {
    if (twinMounted || pending) return;
    const timer = window.setTimeout(() => setTwinMounted(true), 60);
    return () => window.clearTimeout(timer);
  }, [twinMounted, pending]);

  // Keep the selected card in view (a freshly imported scan lands at the bottom of the list)
  const caseListRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    caseListRef.current
      ?.querySelector('[aria-pressed="true"]')
      ?.scrollIntoView({ block: 'nearest' });
  }, [selectedCaseId]);

  const handlePickCase = (caseId: string) => {
    if (loadingCaseId === caseId) return;
    setInteracted(true);
    setRequestedId(cases.some((c) => c.id === caseId) ? null : caseId);
    onSelectCase(caseId);
  };

  const selectedNode = workingGraph.nodes[clotNodeId] ?? workingGraph.nodes[workingGraph.rootNodeId];

  const coveredClotNodes = useMemo(() => {
    if (!selectedNode) return [];
    return collectNodesForClot(workingGraph, selectedNode.id, clotLengthMm);
  }, [workingGraph, selectedNode, clotLengthMm]);

  const clotMoved = clotNodeId !== activeCase.initialClotNodeId;
  const clotModified =
    clotMoved ||
    clotLengthMm !== activeCase.initialClotLengthMm ||
    clotFirmness !== activeCase.initialClotFirmness;

  const handleResetClot = () => {
    setClotNodeId(activeCase.initialClotNodeId);
    setClotLengthMm(activeCase.initialClotLengthMm);
    setClotFirmness(activeCase.initialClotFirmness);
  };

  const previewCase = useMemo<ClinicalCase>(() => {
    const movedClot = Boolean(selectedNode && selectedNode.id !== activeCase.initialClotNodeId);
    let configuredGraph = workingGraph;

    if (movedClot && selectedNode) {
      const targetSet = new Set<string>([
        selectedNode.id,
        ...coveredClotNodes,
        ...getDescendants(workingGraph, selectedNode.id),
      ]);
      const updatedNodes: VascularGraph['nodes'] = {};
      for (const [id, node] of Object.entries(workingGraph.nodes)) {
        updatedNodes[id] = { ...node, isTargetTerritory: targetSet.has(id) };
      }
      configuredGraph = { ...workingGraph, nodes: updatedNodes };
    }

    return {
      ...activeCase,
      graph: configuredGraph,
      initialClotNodeId: selectedNode ? selectedNode.id : activeCase.initialClotNodeId,
      initialClotLengthMm: clotLengthMm,
      initialClotFirmness: clotFirmness,
      occlusionLabel:
        movedClot && selectedNode ? `${selectedNode.segmentName} Occlusion` : activeCase.occlusionLabel,
    };
  }, [activeCase, workingGraph, selectedNode, coveredClotNodes, clotLengthMm, clotFirmness]);

  const preOp = useMemo(() => computePreOpAnatomySummary(previewCase), [previewCase]);

  const handleSelectMprPoint = (worldPos: Vec3) => {
    const closest = findClosestVesselNode(workingGraph, worldPos);
    if (closest) setClotNodeId(closest.id);
  };

  const handleResegment = () => {
    const extracted = extractVascularGraphFromVolume(activeCase.volume, segSettings, activeCase.graph);
    setWorkingGraph(extracted.graph);
    setVesselVoxelCount(extracted.vesselVoxelCount);
    if (!extracted.graph.nodes[clotNodeId]) setClotNodeId(extracted.suggestedClotNodeId);
    setResegmentNotice(
      `Found ${extracted.graph.orderedNodeIds.length.toLocaleString()} vessel points in ${extracted.vesselVoxelCount.toLocaleString()} voxels.`
    );
  };

  const handleFiles = async (fileList: FileList | File[] | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setImportBusy(true);
    setImportFeedback(null);
    try {
      const parsed = await parseMedicalFiles(files);
      const customName =
        files.length === 1
          ? files[0].name.replace(/\.(nii\.gz|nii|dcm|png|jpe?g|webp)$/i, '')
          : `DICOM Series (${files.length} slices)`;
      const importSeg: SegmentationSettings = {
        ...segSettings,
        thresholdHu: parsed.volume.vesselThresholdDefault || segSettings.thresholdHu,
      };
      const customCase = createCustomCaseFromImport(
        parsed.volume,
        importSeg,
        parsed.detectedFormat,
        customName
      );
      setInteracted(true);
      setRequestedId(null);
      onImportCustomCase(customCase);
      setImportFeedback({
        kind: 'ok',
        text: 'Scan imported. It is selected under Your scans.',
        detail: `${parsed.detectedFormat}: ${parsed.summary}`,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to read this scan.';
      setImportFeedback({ kind: 'err', text: message });
    } finally {
      setImportBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleLoadSample = async () => {
    setImportBusy(true);
    setImportFeedback(null);
    try {
      const sample = await fetchSampleRealNiftiFile();
      await handleFiles([sample]);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to fetch the sample scan.';
      setImportFeedback({ kind: 'err', text: message });
      setImportBusy(false);
    }
  };

  const handleLaunch = (demo: boolean) => {
    if (pending) return;
    updatePrefs({ welcomed: true });
    if (demo) onLaunchAngioSuite(previewCase, false, { demo: true });
    else onLaunchAngioSuite(previewCase, launchMode === 'exam');
  };

  const isMra = activeCase.modality === 'TOF-MRA';
  const isLowDynamicRange = activeCase.volume.maxVal <= 300;
  const threshMin = isLowDynamicRange ? 15 : 80;
  const threshMax = isLowDynamicRange
    ? Math.max(255, activeCase.volume.maxVal)
    : Math.min(1000, Math.max(600, activeCase.volume.maxVal));
  const clampedThreshold = Math.max(threshMin, Math.min(threshMax, segSettings.thresholdHu));

  /* ---------- What the header and the briefing say ---------- */

  const caseKind: 'real' | 'training' | 'import' = activeCase.isCustomImport
    ? 'import'
    : isRealCase(activeCase)
      ? 'real'
      : 'training';

  const displayName = pendingSummary
    ? caseName(pendingSummary.occlusionLabel)
    : caseName(previewCase.occlusionLabel);
  const headerPatient = pendingSummary
    ? patientPhrase(pendingSummary.patientAge, pendingSummary.patientSex)
    : patientPhrase(activeCase.patientAge, activeCase.patientSex);
  const headerNihss = pendingSummary ? pendingSummary.nihss : activeCase.nihss;
  const headerSource = pendingSummary
    ? sourcePhrase(pendingSummary, 'real')
    : sourcePhrase(activeCase, caseKind);

  const problemLead = `${/^(8|11|18)/.test(String(activeCase.patientAge)) ? 'An' : 'A'} ${patientPhrase(
    activeCase.patientAge,
    activeCase.patientSex
  )} with a ${nihssSeverity(
    activeCase.nihss
  )} stroke (NIHSS ${activeCase.nihss}). A blood clot is blocking the ${arteryFromName(
    displayName
  )}, and the brain beyond it is not getting blood.`;

  const problemDetail = clotMoved
    ? 'You moved the clot, so this is no longer the standard version of the case. Reset it in Scan & clot setup.'
    : caseKind === 'import'
      ? 'This is a scan you imported. Its arteries were detected automatically: open Scan & clot setup to check them or to move the clot.'
      : activeCase.clinicalSummary.replace(/\bSIMULATED\b/g, 'simulated').trim();

  const strategy = plainStrategy(preOp.recommendedStrategy);
  const firmness = CLOT_FIRMNESS_META[clotFirmness];
  const clotInPosterior = selectedNode?.territory === 'posterior';

  const scanLine = `${isMra ? 'MR angiogram' : activeCase.volume.modality === '2D-ANGIO' ? 'Angiogram image' : 'CT angiogram'} · ${activeCase.volume.dims.join(' × ')} voxels`;
  const scanLineTitle = [
    `Window width ${Math.round(windowWidth)}, level ${Math.round(windowLevel)}.`,
    activeCase.volume.isRealScan && activeCase.volume.originalSpacing
      ? `Scanner resolution ${formatSpacing(activeCase.volume.originalSpacing)}${
          activeCase.volume.originalDims ? ` (${activeCase.volume.originalDims.join(' × ')} voxels)` : ''
        }.`
      : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className="flex min-h-0 flex-1 overflow-hidden bg-canvas">
      {/* ------------------------------------------------------------------ */}
      {/* Left: the case list. The whole column accepts dropped scan files.   */}
      {/* ------------------------------------------------------------------ */}
      <aside
        className="relative flex min-h-0 w-[300px] shrink-0 flex-col bg-canvas min-[1360px]:w-[340px]"
        onDragOver={(e) => {
          e.preventDefault();
          setIsDraggingFile(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setIsDraggingFile(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setIsDraggingFile(false);
          void handleFiles(e.dataTransfer.files);
        }}
      >
        <div className="shrink-0 px-4 pb-3 pt-1">
          <h1 className="m-0 text-20 font-semibold text-ink-1">{brand.modules.cases}</h1>
          <p className="m-0 mt-0.5 text-13 text-ink-2">Patient scans and training anatomy</p>
        </div>

        <div ref={caseListRef} className="min-h-0 flex-1 space-y-4 overflow-y-auto px-3 pb-3">
          <CaseGroup label="Real patient scans">
            {realList.map(({ summary: rs, loaded }, index) => (
              <CaseCard
                key={rs.id}
                name={caseName(rs.occlusionLabel)}
                meta={`${rs.patientAge} ${rs.patientSex} · NIHSS ${rs.nihss}`}
                difficulty={rs.difficulty}
                source={sourceChipLabel(rs.modality, false)}
                selected={selectedCaseId === rs.id}
                loading={loadingCaseId === rs.id}
                startHere={index === 0 && !prefs.welcomed}
                title={`${rs.variantNote}${loaded ? '' : ' · The scan downloads when you pick it.'}`}
                onClick={() => handlePickCase(rs.id)}
              />
            ))}
            {loadError ? (
              <p role="alert" className="m-0 flex items-start gap-1.5 px-1 pt-1 text-12 text-danger">
                <AlertCircle className="mt-px h-3.5 w-3.5 shrink-0" />
                <span>Could not load the scan: {loadError}</span>
              </p>
            ) : null}
          </CaseGroup>

          <CaseGroup label="Training anatomy">
            {syntheticCases.map((c) => (
              <CaseCard
                key={c.id}
                name={caseName(c.occlusionLabel)}
                meta={`${c.patientAge} ${c.patientSex} · NIHSS ${c.nihss}`}
                difficulty={c.difficulty}
                source={sourceChipLabel(c.modality, true)}
                selected={selectedCaseId === c.id}
                title={c.subtitle}
                onClick={() => handlePickCase(c.id)}
              />
            ))}
          </CaseGroup>

          {importedCases.length > 0 ? (
            <CaseGroup label="Your scans">
              {importedCases.map((c) => (
                <CaseCard
                  key={c.id}
                  name={c.title}
                  meta={caseName(c.occlusionLabel)}
                  difficulty={c.difficulty}
                  source={sourceChipLabel(c.modality, false)}
                  selected={selectedCaseId === c.id}
                  title={c.subtitle}
                  onClick={() => handlePickCase(c.id)}
                />
              ))}
            </CaseGroup>
          ) : null}
        </div>

        <div className="shrink-0 px-3 pb-3 pt-1">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".dcm,.nii,.nii.gz,.gz,.png,.jpg,.jpeg,.webp"
            onChange={(e) => void handleFiles(e.target.files)}
            className="hidden"
          />
          {importFeedback ? (
            <p
              role="status"
              title={importFeedback.detail}
              className={cx(
                'm-0 mb-1 flex items-start gap-1.5 px-1 text-12',
                importFeedback.kind === 'ok' ? 'text-ink-2' : 'text-danger'
              )}
            >
              {importFeedback.kind === 'ok' ? (
                <Check className="mt-px h-3.5 w-3.5 shrink-0 text-accent" />
              ) : (
                <AlertCircle className="mt-px h-3.5 w-3.5 shrink-0" />
              )}
              <span>
                {importFeedback.kind === 'ok' ? importFeedback.text : `Could not import: ${importFeedback.text}`}
              </span>
            </p>
          ) : null}
          <Button
            variant="ghost"
            className="w-full !justify-start !px-2"
            disabled={importBusy}
            icon={
              importBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />
            }
            onClick={() => fileInputRef.current?.click()}
            title="Use your own scan: a DICOM series (.dcm), a NIfTI file (.nii, .nii.gz) or an angiogram picture (.png, .jpg, .webp). You can also drop files anywhere on this list."
          >
            {importBusy ? 'Reading scan…' : 'Import a scan…'}
          </Button>
          <p className="m-0 mt-1 px-2 text-12 text-ink-3">
            Real scans: {TOPCOW_DATASET_SOURCE} · {TOPCOW_DATASET_LICENSE}
          </p>
        </div>

        {isDraggingFile ? (
          <div className="nv-fade pointer-events-none absolute inset-2 z-10 flex items-center justify-center rounded-panel bg-canvas/90 ring-[1.5px] ring-inset ring-accent">
            <span className="flex items-center gap-2 text-14 font-medium text-ink-1">
              <Upload className="h-4 w-4 text-accent" />
              Drop the scan to import it
            </span>
          </div>
        ) : null}
      </aside>

      {/* ------------------------------------------------------------------ */}
      {/* Main: who the patient is, one Start button, then briefing or setup  */}
      {/* ------------------------------------------------------------------ */}
      <main className="flex min-w-0 flex-1 flex-col gap-3 pb-3 pl-1 pr-3">
        <header className="flex shrink-0 items-center justify-between gap-4 pl-1">
          <div className="min-w-0">
            <h2 className="nv-display m-0 truncate" title={displayName}>
              {displayName}
            </h2>
            <p className="m-0 mt-0.5 truncate text-14 text-ink-2">
              {headerPatient} · <span title={NIHSS_TITLE}>NIHSS {headerNihss}</span> · {headerSource}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {launchMode === 'guided' ? (
              <Button
                variant="ghost"
                icon={<Play className="h-4 w-4" />}
                disabled={pending}
                onClick={() => handleLaunch(true)}
                title="Watch the whole procedure done for you. Press any control to take over."
              >
                Watch demo
              </Button>
            ) : null}
            <Segmented
              ariaLabel="How to run the case"
              value={launchMode}
              options={MODE_OPTIONS}
              onChange={setLaunchMode}
            />
            <Button
              variant="primary"
              size="lg"
              className="w-[164px]"
              disabled={pending}
              icon={pending ? <Loader2 className="h-4 w-4 animate-spin" /> : undefined}
              onClick={() => handleLaunch(false)}
            >
              {pending ? 'Loading scan…' : 'Start case'}
            </Button>
          </div>
        </header>

        {/* First run only. Drawn above the header (order-first) but placed after it in the document,
            so the Start case button is the first thing called "Start case" for keyboards and tools. */}
        {!prefs.welcomed ? (
          <div className="nv-rise order-first flex shrink-0 items-center gap-2 rounded-panel border border-accent/25 bg-accent/10 py-2.5 pl-4 pr-2">
            <div className="min-w-0 flex-1">
              <div className="text-14 font-semibold text-ink-1">
                Welcome to {brand.productName}
                <span className="ml-2 text-12 font-normal text-ink-2">· {brand.tagline}</span>
              </div>
              <p className="m-0 text-13 text-ink-2">
                You will remove a blood clot from a brain artery. Press{' '}
                <span className="font-medium text-ink-1">Start case</span> and follow the guidance bar: it
                always shows the next step.
              </p>
            </div>
            {onOpenHelp ? (
              <Button
                variant="ghost"
                size="sm"
                className="hidden shrink-0 min-[1360px]:inline-flex"
                onClick={onOpenHelp}
              >
                See the controls
              </Button>
            ) : null}
            <IconButton
              label="Dismiss welcome"
              size="sm"
              className="shrink-0"
              onClick={() => updatePrefs({ welcomed: true })}
            >
              <X className="h-3.5 w-3.5" />
            </IconButton>
          </div>
        ) : null}

        <div className="flex h-[30px] shrink-0 items-center gap-3">
          <Segmented ariaLabel="What to show" size="sm" value={view} options={VIEW_OPTIONS} onChange={setView} />
          {view === 'setup' ? (
            <span className="min-w-0 truncate text-13 text-ink-2">
              Click an artery in any view to move the clot.
            </span>
          ) : null}
          <span className="ml-auto flex shrink-0 items-center gap-2">
            {clotModified && !pending ? (
              <Chip title="The clot differs from the standard version of this case. Reset it in Scan & clot setup.">
                Clot edited
              </Chip>
            ) : null}
            {launchMode === 'exam' ? (
              <Chip tone="warn">{brand.modules.exam}: no hints, you are scored</Chip>
            ) : null}
          </span>
        </div>

        <div
          className={cx(
            'relative grid min-h-0 flex-1 gap-2',
            view === 'briefing' ? 'grid-cols-[minmax(0,1fr)_360px]' : 'grid-cols-[minmax(0,1fr)_320px]'
          )}
        >
          {/* Images. The 3D view keeps its place in the tree in both views, so it never rebuilds. */}
          <div className="flex min-h-0 min-w-0 flex-col gap-2">
            {view === 'setup' ? (
              <div key="planes" className="min-h-0 flex-[1.15]">
                <MPRViewer
                  volume={activeCase.volume}
                  graph={workingGraph}
                  clotNodeId={previewCase.initialClotNodeId}
                  thresholdHu={segSettings.thresholdHu}
                  windowWidth={windowWidth}
                  windowLevel={windowLevel}
                  showSegmentationOverlay={showSegOverlay}
                  showMip={showMip}
                  onSelectClotPoint={handleSelectMprPoint}
                />
              </div>
            ) : null}
            <div key="twin" className="nv-well min-h-0 flex-1">
              {twinMounted ? (
                <VascularTwin3D
                  clinicalCase={previewCase}
                  clotNodeId={previewCase.initialClotNodeId}
                  clotLengthMm={clotLengthMm}
                  highlightThresholdHu={segSettings.thresholdHu}
                  onSelectVesselNode={view === 'setup' ? setClotNodeId : undefined}
                  className="h-full w-full"
                />
              ) : null}
            </div>
          </div>

          {view === 'briefing' ? (
            /* ---------- Briefing: three plain cards ---------- */
            <div className="flex min-h-0 flex-col gap-2 overflow-y-auto">
              <BriefCard label="The problem">
                <p className="m-0 text-14 text-ink-1">{problemLead}</p>
                {problemDetail ? <p className="m-0 mt-2 text-13 text-ink-2">{problemDetail}</p> : null}
              </BriefCard>

              <BriefCard label="The plan">
                <p className="m-0 text-14 font-medium text-ink-1">{strategy.name}</p>
                <p className="m-0 mt-1 text-13 text-ink-2">{strategy.summary}</p>
                <p className="m-0 mt-2 text-13 text-ink-2" title={preOp.difficultyNote}>
                  {plainTip(preOp)}
                </p>
              </BriefCard>

              <BriefCard
                label="Anatomy at a glance"
                title={`Recommended X-ray angle: ${preOp.recommendedPlaneA.label}. Clot to the nearest fork upstream: ${preOp.clotToBifurcationMm.toFixed(1)} mm.`}
              >
                <dl className="m-0">
                  <GlanceRow
                    label="Aortic arch"
                    value={`${ARCH_PLAIN[preOp.archType]} · ${preOp.archType}`}
                    title="How steeply the neck arteries leave the aorta. Steeper arches are harder to climb."
                  />
                  <GlanceRow
                    label={clotInPosterior ? 'Vertebral bends' : 'Carotid bends'}
                    value={`${BEND_PLAIN[preOp.siphonTortuosityGrade]} · ${preOp.siphonTortuosityGrade}`}
                    title={`How sharply the artery curves on the way to the clot (tortuosity index ${preOp.siphonTortuosityIndex.toFixed(2)}).`}
                  />
                  <GlanceRow label="Artery width at the clot" value={`${preOp.targetCaliberMm.toFixed(1)} mm`} />
                  <GlanceRow
                    label="Clot length and type"
                    value={`${clotLengthMm} mm · ${firmness.label.toLowerCase()}`}
                    title={firmness.hint}
                  />
                </dl>
              </BriefCard>
            </div>
          ) : (
            /* ---------- Scan & clot setup: everything adjustable, in one column ---------- */
            <div className="nv-card flex min-h-0 flex-col gap-5 overflow-y-auto p-4">
              <SettingsSection
                label="Clot"
                right={
                  clotModified ? (
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={handleResetClot}
                      title="Put the clot back where this case normally has it, with its usual length and firmness"
                    >
                      Reset clot
                    </Button>
                  ) : null
                }
              >
                <div
                  className="mb-4 flex items-baseline justify-between gap-3 text-13"
                  title={
                    selectedNode
                      ? `Artery ${(selectedNode.radius * 2).toFixed(1)} mm wide here. The clot covers ${coveredClotNodes.length} vessel points.`
                      : undefined
                  }
                >
                  <span className="shrink-0 text-ink-2">Location</span>
                  <span className="min-w-0 truncate font-medium text-ink-1">
                    {selectedNode?.segmentName ?? 'Not placed'}
                  </span>
                </div>
                <SliderRow
                  label="Length"
                  valueLabel={`${clotLengthMm} mm`}
                  min={8}
                  max={24}
                  step={1}
                  value={clotLengthMm}
                  onChange={setClotLengthMm}
                />
                <div className="mb-2 mt-4 text-13 text-ink-2">Firmness</div>
                <Segmented
                  ariaLabel="Clot firmness"
                  fullWidth
                  value={clotFirmness}
                  options={FIRMNESS_OPTIONS}
                  onChange={setClotFirmness}
                />
                <p className="m-0 mt-2 text-12 text-ink-3">{firmness.hint}</p>
              </SettingsSection>

              <SettingsSection label="Scan display">
                <Segmented
                  ariaLabel="What the scan brightness is tuned to show"
                  fullWidth
                  size="sm"
                  value={activePresetId}
                  options={WINDOW_OPTIONS}
                  onChange={(id) => {
                    const preset = WINDOW_PRESETS.find((p) => p.id === id);
                    if (!preset) return;
                    setActivePresetId(preset.id);
                    setWindowWidth(preset.width);
                    setWindowLevel(preset.level);
                  }}
                />
                <div className="mt-1">
                  <SwitchRow
                    label="Thick slab"
                    hint="Blends neighbouring slices so arteries are easier to follow"
                    checked={showMip}
                    onChange={setShowMip}
                  />
                  <SwitchRow
                    label="Show vessels"
                    hint="Colours the detected arteries on the scan"
                    checked={showSegOverlay}
                    onChange={setShowSegOverlay}
                  />
                </div>
                <p className="m-0 mt-1 text-12 text-ink-3" title={scanLineTitle}>
                  {scanLine}
                </p>
              </SettingsSection>

              <details className="group">
                <summary className="flex h-7 cursor-pointer list-none items-center gap-1.5 text-12 font-medium text-ink-3 transition-colors hover:text-ink-1 [&::-webkit-details-marker]:hidden">
                  <ChevronRight className="h-3.5 w-3.5 transition-transform duration-150 group-open:rotate-90" />
                  Vessel detection (advanced)
                </summary>
                <div className="space-y-4 pt-3">
                  <SliderRow
                    label={isMra ? 'Signal threshold' : 'Brightness threshold'}
                    valueLabel={`${Math.round(segSettings.thresholdHu)}${isMra ? '' : ' HU'}`}
                    min={threshMin}
                    max={threshMax}
                    step={5}
                    value={clampedThreshold}
                    onChange={(v) => setSegSettings((p) => ({ ...p, thresholdHu: v }))}
                  />
                  <SliderRow
                    label="Smallest vessel to keep"
                    valueLabel={`${segSettings.minBranchRadiusMm.toFixed(1)} mm`}
                    min={0.4}
                    max={2.0}
                    step={0.1}
                    value={segSettings.minBranchRadiusMm}
                    onChange={(v) => setSegSettings((p) => ({ ...p, minBranchRadiusMm: v }))}
                  />
                  <SwitchRow
                    label="Remove skull"
                    hint="Ignores bone so it is not mistaken for vessels"
                    checked={segSettings.skullStripEnabled}
                    onChange={(next) => setSegSettings((p) => ({ ...p, skullStripEnabled: next }))}
                  />
                  <div>
                    <Button
                      className="w-full"
                      icon={<RefreshCw className="h-4 w-4" />}
                      onClick={handleResegment}
                      title="Rebuild the artery tree from the scan with these settings"
                    >
                      Re-detect vessels
                    </Button>
                    <p className="m-0 mt-2 text-12 text-ink-3">
                      {resegmentNotice ??
                        `${workingGraph.orderedNodeIds.length.toLocaleString()} vessel points${
                          vesselVoxelCount !== null ? ` in ${vesselVoxelCount.toLocaleString()} voxels` : ''
                        }.`}
                    </p>
                  </div>
                  <div>
                    <Button
                      variant="ghost"
                      className="w-full"
                      disabled={importBusy}
                      icon={importBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : undefined}
                      onClick={() => void handleLoadSample()}
                      title="Downloads a sample head CT (.nii.gz) and imports it the same way as your own scan"
                    >
                      Load sample scan
                    </Button>
                    <p className="m-0 mt-2 text-12 text-ink-3">
                      Imports a real head CT as a new case under Your scans.
                    </p>
                  </div>
                </div>
              </details>
            </div>
          )}

          {pending ? (
            <div
              role="status"
              className="nv-fade absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 rounded-panel bg-canvas"
            >
              <Loader2 className="h-6 w-6 animate-spin text-ink-2" />
              <div className="text-center">
                <div className="text-14 font-medium text-ink-1">Loading the scan…</div>
                <div className="mt-0.5 text-13 text-ink-3">Real patient scans take a few seconds.</div>
              </div>
            </div>
          ) : null}
        </div>
      </main>
    </div>
  );
};
