import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  ChevronDown,
  ChevronRight,
  Loader2,
  RefreshCw,
  RotateCcw,
  Upload,
} from 'lucide-react';
import type {
  ClinicalCase,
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
import { fetchSampleRealNiftiFile, type RealCaseSummary } from '../engine/realCaseLoader';
import { computePreOpAnatomySummary } from '../engine/preOpPlanner';
import { MPRViewer } from './MPRViewer';
import { VascularTwin3D } from './VascularTwin3D';

export interface CaseStudioProps {
  cases: ClinicalCase[];
  realSummaries: RealCaseSummary[];
  loadingCaseId: string | null;
  loadError: string | null;
  activeCase: ClinicalCase;
  onSelectCase: (caseId: string) => void;
  onImportCustomCase: (customCase: ClinicalCase) => void;
  onLaunchAngioSuite: (configuredCase: ClinicalCase, examMode?: boolean) => void;
}

interface WindowPreset {
  id: string;
  label: string;
  width: number;
  level: number;
}

const WINDOW_PRESETS: WindowPreset[] = [
  { id: 'cta', label: 'CTA', width: 700, level: 220 },
  { id: 'brain', label: 'Brain', width: 90, level: 40 },
  { id: 'bone', label: 'Bone', width: 2200, level: 550 },
  { id: 'mra', label: 'MRA', width: 650, level: 300 },
];

const FIRMNESS_OPTIONS: Array<{ value: ThrombusFirmness; label: string; hint: string }> = [
  { value: 'soft', label: 'Soft fibrin', hint: 'Integrates quickly; higher fragmentation risk' },
  { value: 'mixed', label: 'Mixed', hint: 'Standard erythrocyte-fibrin clot' },
  { value: 'firm_calcified', label: 'Firm / calcified', hint: 'Harder to cross; more retrieval drag' },
];

const isRealCase = (c: ClinicalCase) => Boolean(c.isRealData || c.volume.isRealScan);

function formatSpacing(s: [number, number, number]): string {
  const f = (v: number) => (v >= 1 ? v.toFixed(1) : v.toFixed(2));
  return `${f(s[0])}×${f(s[1])}×${f(s[2])} mm`;
}

/** Splits an occlusion label cleanly into Line 1 (primary vessel) + optional Line 2 qualifier so worklist rows never suffer ugly mid-word truncation. */
function splitOcclusionLabel(label: string): { primary: string; qualifier: string | null } {
  const parenMatch = label.match(/^([^(]+?)\s*\(([^)]+)\)(.*)$/);
  if (parenMatch) {
    const primary = parenMatch[1].trim();
    const extra = `${parenMatch[2].trim()}${parenMatch[3] ? ` ${parenMatch[3].trim()}` : ''}`.trim();
    return { primary, qualifier: extra || null };
  }
  const plusIdx = label.indexOf(' + ');
  if (plusIdx > 0) {
    return { primary: label.slice(0, plusIdx).trim(), qualifier: label.slice(plusIdx + 3).trim() };
  }
  return { primary: label.trim(), qualifier: null };
}

export const CaseStudio: React.FC<CaseStudioProps> = ({
  cases,
  realSummaries,
  loadingCaseId,
  loadError,
  activeCase,
  onSelectCase,
  onImportCustomCase,
  onLaunchAngioSuite,
}) => {
  // Working graph & thrombus configuration (resets when the case changes)
  const [workingGraph, setWorkingGraph] = useState<VascularGraph>(activeCase.graph);
  const [clotNodeId, setClotNodeId] = useState<string>(activeCase.initialClotNodeId);
  const [clotLengthMm, setClotLengthMm] = useState<number>(activeCase.initialClotLengthMm);
  const [clotFirmness, setClotFirmness] = useState<ThrombusFirmness>(activeCase.initialClotFirmness);

  // MPR display
  const [windowWidth, setWindowWidth] = useState<number>(activeCase.volume.defaultWindow ?? 700);
  const [windowLevel, setWindowLevel] = useState<number>(activeCase.volume.defaultLevel ?? 220);
  const [activePresetId, setActivePresetId] = useState<string>(
    activeCase.modality === 'TOF-MRA' ? 'mra' : 'cta'
  );
  const [showMip, setShowMip] = useState<boolean>(false);
  const [showSegOverlay, setShowSegOverlay] = useState<boolean>(true);

  // Advanced segmentation & launch mode
  const [advancedOpen, setAdvancedOpen] = useState<boolean>(false);
  const [trainingOpen, setTrainingOpen] = useState<boolean>(true);
  const [launchExamMode, setLaunchExamMode] = useState<boolean>(false);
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
  const [importFeedback, setImportFeedback] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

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

  const selectedNode = workingGraph.nodes[clotNodeId] ?? workingGraph.nodes[workingGraph.rootNodeId];

  const coveredClotNodes = useMemo(() => {
    if (!selectedNode) return [];
    return collectNodesForClot(workingGraph, selectedNode.id, clotLengthMm);
  }, [workingGraph, selectedNode, clotLengthMm]);

  const clotModified =
    clotNodeId !== activeCase.initialClotNodeId ||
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
      `Extracted ${extracted.graph.orderedNodeIds.length} centerline nodes (${extracted.vesselVoxelCount.toLocaleString()} voxels)`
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
      onImportCustomCase(customCase);
      setImportFeedback({ kind: 'ok', text: `${parsed.detectedFormat}: ${parsed.summary}` });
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

  const isLowDynamicRange = activeCase.volume.maxVal <= 300;
  const threshMin = isLowDynamicRange ? 15 : 80;
  const threshMax = isLowDynamicRange
    ? Math.max(255, activeCase.volume.maxVal)
    : Math.min(1000, Math.max(600, activeCase.volume.maxVal));
  const clampedThreshold = Math.max(threshMin, Math.min(threshMax, segSettings.thresholdHu));

  const real = isRealCase(activeCase);
  const loadingActive = loadingCaseId !== null;
  const firmnessLabel = FIRMNESS_OPTIONS.find((f) => f.value === clotFirmness)?.label ?? '';

  const rowClass = (selected: boolean) =>
    `w-full text-left rounded-md border transition-colors ${
      selected
        ? 'bg-[#1a324b] border-[#2f6ea8] border-l-2 border-l-[#5299d3]'
        : 'bg-[#151c27] border-[#252f3f] hover:bg-[#1b2433] hover:border-[#324156]'
    }`;

  const pillBtn = (active: boolean) =>
    `px-2 h-6 rounded text-[11px] font-semibold transition-colors ${
      active ? 'bg-[#2f6ea8] text-white' : 'text-slate-400 hover:text-slate-100 hover:bg-[#1b2230]'
    }`;

  return (
    <div className="flex-1 min-h-0 flex overflow-hidden bg-[#090c10]">
      {/* LEFT: Hospital RIS/PACS Patient Worklist */}
      <aside className="w-[295px] xl:w-[315px] shrink-0 bg-[#11161f] border-r border-[#252f3f] flex flex-col min-h-0">
        <div className="flex-1 overflow-y-auto p-2.5 space-y-3 min-h-0">
          {/* Real clinical cases */}
          <div>
            <div className="flex items-center justify-between px-0.5 mb-1.5">
              <span className="hosp-zone-label">Patient Worklist</span>
              <span className="text-[10.5px] text-slate-500">TopCoW 2024</span>
            </div>
            <div className="space-y-1.5">
              {realList.map(({ summary: rs, loaded }) => {
                const selected = activeCase.id === rs.id;
                const loading = loadingCaseId === rs.id;
                const isMra = rs.modality === 'TOF-MRA';
                const { primary, qualifier } = splitOcclusionLabel(rs.occlusionLabel);
                return (
                  <button
                    key={rs.id}
                    type="button"
                    onClick={() => onSelectCase(rs.id)}
                    disabled={loading}
                    className={`${rowClass(selected)} px-2.5 py-2`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12.5px] font-semibold text-slate-100 leading-snug">
                        {primary}
                      </span>
                      <span
                        className={`shrink-0 text-[9.5px] font-mono font-semibold px-1.5 py-[1px] rounded border ${
                          isMra
                            ? 'border-[#4a3f6b] text-[#c4b5fd] bg-[#161325]'
                            : 'border-[#255947] text-[#7ad8b0] bg-[#0e201a]'
                        }`}
                      >
                        {isMra ? '3T MRA' : 'CTA'}
                      </span>
                    </div>
                    <div className="mt-0.5 flex items-center justify-between gap-2 text-[11px] text-slate-400 leading-snug">
                      <span className="truncate">
                        {qualifier ? `${qualifier} · ` : ''}
                        {rs.patientAge}
                        {rs.patientSex} · NIHSS {rs.nihss} · {rs.resolutionLabel}
                      </span>
                      {loading ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 text-[#8cc0ea]" />
                      ) : !loaded ? (
                        <span className="shrink-0 text-slate-500 text-[10.5px]">Load</span>
                      ) : null}
                    </div>
                    {selected && (
                      <p className="mt-1 text-[11px] leading-snug text-slate-400">{rs.variantNote}</p>
                    )}
                  </button>
                );
              })}
            </div>
            {loadError && (
              <div className="mt-1.5 px-2 py-1.5 rounded text-[11.5px] border border-[#cf4a4a]/50 bg-[#2a1517] text-[#f0a8a8]">
                Couldn’t load scan: {loadError}
              </div>
            )}
          </div>

          {/* Training scenarios */}
          <div>
            <button
              type="button"
              onClick={() => setTrainingOpen((v) => !v)}
              className="w-full flex items-center justify-between px-0.5 mb-1.5 text-left"
            >
              <span className="hosp-zone-label flex items-center gap-1">
                {trainingOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                Training Scenarios
              </span>
              <span className="text-[10.5px] font-mono text-slate-500">{syntheticCases.length}</span>
            </button>
            {trainingOpen && (
              <div className="space-y-1">
                {syntheticCases.map((c) => {
                  const { primary, qualifier } = splitOcclusionLabel(c.occlusionLabel);
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => onSelectCase(c.id)}
                      className={`${rowClass(activeCase.id === c.id)} px-2.5 py-1.5`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[12px] font-semibold text-slate-100 leading-snug">
                          {primary}
                        </span>
                        <span className="shrink-0 text-[9.5px] font-mono font-semibold px-1.5 py-[1px] rounded border border-[#324156] text-slate-400 bg-[#0c1017]">
                          SIM
                        </span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-400 truncate">
                        {qualifier ? `${qualifier} · ` : ''}
                        {c.patientAge}
                        {c.patientSex} · NIHSS {c.nihss} · {c.archType}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {importedCases.length > 0 && (
            <div>
              <div className="px-0.5 mb-1.5 hosp-zone-label">Imported Scans</div>
              <div className="space-y-1">
                {importedCases.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => onSelectCase(c.id)}
                    className={`${rowClass(activeCase.id === c.id)} px-2.5 py-1.5`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12px] font-semibold text-slate-100 truncate">{c.title}</span>
                      <span className="shrink-0 text-[9.5px] font-mono font-semibold px-1.5 py-[1px] rounded border border-[#2f6ea8]/60 text-[#8cc0ea] bg-[#142536]">
                        IMPORT
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400 truncate">{c.occlusionLabel}</div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Import card */}
        <div className="p-2.5 border-t border-[#252f3f] shrink-0">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingFile(true);
            }}
            onDragLeave={() => setIsDraggingFile(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDraggingFile(false);
              void handleFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`rounded-md border border-dashed px-3 py-2 cursor-pointer transition-colors ${
              isDraggingFile
                ? 'border-[#5299d3] bg-[#1d3a56]/50'
                : 'border-[#324156] bg-[#0e131a] hover:border-[#5299d3]'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".dcm,.nii,.nii.gz,.gz,.png,.jpg,.jpeg,.webp"
              onChange={(e) => void handleFiles(e.target.files)}
              className="hidden"
            />
            {importBusy ? (
              <div className="flex items-center gap-2 text-[12px] text-slate-300">
                <Loader2 className="w-4 h-4 animate-spin" />
                Reading scan…
              </div>
            ) : (
              <div className="flex items-center gap-2.5">
                <Upload className="w-4 h-4 text-slate-400 shrink-0" />
                <div className="min-w-0">
                  <div className="text-[12px] font-semibold text-slate-200">Import hospital scan</div>
                  <div className="text-[10.5px] text-slate-500">.dcm · .nii.gz · 2D angio image</div>
                </div>
              </div>
            )}
          </div>
          <div className="mt-1.5 px-0.5">
            <button
              type="button"
              onClick={() => void handleLoadSample()}
              disabled={importBusy}
              className="text-[11.5px] font-semibold text-[#8cc0ea] hover:text-white underline underline-offset-2 disabled:opacity-50"
            >
              Load sample real CTA (.nii.gz)
            </button>
            <div className="mt-0.5 text-[10px] text-slate-500">
              TopCoW 2024 · University Hospital Zurich · CC BY-NC-SA 4.0
            </div>
          </div>
          {importFeedback && (
            <div
              className={`mt-1.5 px-2 py-1.5 rounded text-[11px] border leading-snug ${
                importFeedback.kind === 'ok'
                  ? 'border-[#2d936c]/50 bg-[#10281f] text-[#8be0bd]'
                  : 'border-[#cf4a4a]/50 bg-[#2a1517] text-[#f0a8a8]'
              }`}
            >
              {importFeedback.text}
            </div>
          )}
        </div>
      </aside>

      {/* CENTER: PACS MPR + 3D Twin Preview & Launch */}
      <main className="flex-1 min-w-0 flex flex-col gap-1.5 p-1.5 overflow-hidden">
        {/* Compact Patient Summary & Launch Bar */}
        <div className="hosp-surface rounded-lg px-3.5 py-1.5 flex items-center justify-between gap-4 shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2 min-w-0">
              <h1 className="text-[14.5px] font-semibold text-slate-50 truncate">
                {real
                  ? `${activeCase.modality === 'TOF-MRA' ? 'Real 3T TOF-MRA' : 'Real Head CTA'} — ${previewCase.occlusionLabel}`
                  : previewCase.occlusionLabel}
              </h1>
              {loadingActive && <Loader2 className="w-3.5 h-3.5 animate-spin text-[#8cc0ea] shrink-0" />}
            </div>
            <div className="mt-0.5 flex items-center gap-2 flex-wrap text-[11.5px] text-slate-400">
              <span className="truncate">
                {activeCase.patientAge}
                {activeCase.patientSex} · NIHSS {activeCase.nihss} · ASPECTS {activeCase.aspectsScore} ·{' '}
                {activeCase.archType === 'Custom' ? '' : `${activeCase.archType} arch · `}
                Clot: <strong className="text-slate-200 font-semibold">{selectedNode?.segmentName ?? '—'}</strong>,{' '}
                {clotLengthMm} mm, {firmnessLabel.toLowerCase()}
              </span>
              {clotModified && (
                <button
                  type="button"
                  onClick={handleResetClot}
                  title="Restore default occlusion site and clot parameters"
                  className="inline-flex items-center gap-1 px-1.5 py-[1px] rounded border border-[#324156] bg-[#19212e] hover:bg-[#222c3b] text-[10.5px] font-semibold text-[#8cc0ea] shrink-0"
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  <span>Reset Clot</span>
                </button>
              )}
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <div
              role="group"
              aria-label="Session mode"
              title="Exam Mode hides 3D Twin, Proctor, Guidance, and live mTICI for realistic biplane testing"
              className="flex items-center bg-[#0b0f15] border border-[#252f3f] rounded-md p-0.5 h-10"
            >
              <button
                type="button"
                onClick={() => setLaunchExamMode(false)}
                className={`px-2.5 h-full rounded-[4px] text-[12px] font-semibold transition-colors ${
                  !launchExamMode
                    ? 'bg-[#233245] text-slate-100 border border-[#3a4d66]'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                Practice
              </button>
              <button
                type="button"
                onClick={() => setLaunchExamMode(true)}
                className={`px-2.5 h-full rounded-[4px] text-[12px] font-semibold transition-colors ${
                  launchExamMode
                    ? 'bg-[#2c210e] text-[#f3ca74] border border-[#d99b26]/70'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                Exam
              </button>
            </div>
            <button
              type="button"
              onClick={() => onLaunchAngioSuite(previewCase, launchExamMode)}
              disabled={loadingActive && loadingCaseId === activeCase.id}
              className="hosp-btn hosp-btn-primary h-10 px-4 text-[13.5px] shrink-0"
            >
              <span>Open in Angio Suite</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Compact 1-Line Pre-Op Anatomy Intelligence Strip */}
        <div
          title={`${preOp.recommendedStrategy} — ${preOp.difficultyNote}`}
          className="h-6 shrink-0 px-3 rounded-md bg-[#0e131a] border border-[#252f3f] flex items-center justify-between gap-3 text-[11px] font-mono tabular-nums text-slate-300 select-none overflow-hidden"
        >
          <div className="flex items-center gap-2 min-w-0 truncate">
            <span className="text-[10px] font-sans font-semibold uppercase tracking-wider text-[#8cc0ea] shrink-0">
              Pre-Op
            </span>
            <span className="text-slate-600 shrink-0">|</span>
            <span className="truncate">
              <span className="text-slate-500">Arch:</span> {preOp.archType}
              <span className="text-slate-600 mx-1.5">·</span>
              <span className="text-slate-500">Siphon:</span> {preOp.siphonTortuosityGrade}
              <span className="text-slate-600 mx-1.5">·</span>
              <span className="text-slate-500">Caliber:</span> {preOp.targetCaliberMm.toFixed(1)} mm
              <span className="text-slate-600 mx-1.5">·</span>
              <span className="text-slate-500">Clot→Bif:</span> {preOp.clotToBifurcationMm.toFixed(1)} mm
              <span className="text-slate-600 mx-1.5">·</span>
              <span className="text-slate-500">Optimal Plane A:</span>{' '}
              <span className="text-slate-100 font-semibold">{preOp.recommendedPlaneA.label}</span>
            </span>
          </div>
          <span className="hidden xl:inline text-[10.5px] font-sans text-slate-400 shrink-0 truncate max-w-[235px]">
            {preOp.recommendedStrategy}
          </span>
        </div>

        {/* Unified Siemens syngo.via 3-Plane MPR Card */}
        <div className="hosp-monitor rounded-lg flex flex-col flex-[1.08] min-h-0 overflow-hidden">
          <div className="h-[34px] px-2.5 bg-[#0e131a] border-b border-[#252f3f] flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0 font-mono text-[11px] text-slate-300">
              <span className="font-sans text-[12px] font-semibold text-slate-100 shrink-0">
                MPR
              </span>
              <span className="text-slate-600">|</span>
              <span className="text-slate-300 shrink-0">{activeCase.volume.modality}</span>
              <span className="hidden sm:inline text-slate-500 shrink-0 tabular-nums">
                {activeCase.volume.dims.join('×')}
              </span>
              <span className="hidden md:inline text-slate-500 shrink-0 tabular-nums">
                W:{Math.round(windowWidth)} L:{Math.round(windowLevel)}
              </span>
              {activeCase.volume.isRealScan && activeCase.volume.originalSpacing && (
                <span
                  className="hidden xl:inline px-1.5 py-[1px] rounded-sm bg-[#19212e] border border-[#263142] text-slate-300 text-[10px] shrink-0 tabular-nums"
                  title={`Original clinical scanner spacing${
                    activeCase.volume.originalDims ? ` (${activeCase.volume.originalDims.join('×')})` : ''
                  }`}
                >
                  {formatSpacing(activeCase.volume.originalSpacing)}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <div className="flex items-center bg-[#0b0f15] border border-[#252f3f] rounded p-0.5">
                {WINDOW_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      setActivePresetId(preset.id);
                      setWindowWidth(preset.width);
                      setWindowLevel(preset.level);
                    }}
                    className={pillBtn(activePresetId === preset.id)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setShowMip((v) => !v)}
                className={`hosp-btn h-6 px-2 text-[11px] ${showMip ? 'hosp-btn-active' : ''}`}
              >
                MIP
              </button>
              <button
                type="button"
                onClick={() => setShowSegOverlay((v) => !v)}
                className={`hosp-btn h-6 px-2 text-[11px] ${showSegOverlay ? 'hosp-btn-active' : ''}`}
              >
                Vessels
              </button>
            </div>
          </div>

          <div className="flex-1 min-h-0 p-1.5 overflow-hidden">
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
        </div>

        {/* 3D Vascular Twin Preview Card */}
        <div className="hosp-monitor rounded-lg flex flex-col flex-[0.92] min-h-0 overflow-hidden">
          <div className="h-7 px-2.5 bg-[#0e131a] border-b border-[#252f3f] flex items-center justify-between shrink-0">
            <span className="text-[11.5px] font-semibold text-slate-300">
              3D Cerebral Vasculature
              <span className="ml-2 text-slate-500 font-normal">
                Drag to rotate · Scroll to zoom · Click any artery to move occlusion
              </span>
            </span>
            <span className="text-[11px] font-mono text-slate-500 tabular-nums shrink-0">
              {workingGraph.orderedNodeIds.length} segments
              {vesselVoxelCount !== null ? ` · ${vesselVoxelCount.toLocaleString()} vox` : ''}
            </span>
          </div>
          <div className="flex-1 min-h-0 relative overflow-hidden">
            <VascularTwin3D
              clinicalCase={previewCase}
              clotNodeId={previewCase.initialClotNodeId}
              clotLengthMm={clotLengthMm}
              highlightThresholdHu={segSettings.thresholdHu}
              onSelectVesselNode={(nodeId: string) => setClotNodeId(nodeId)}
              className="w-full h-full"
            />
          </div>
        </div>

        {/* Advanced Segmentation & Thrombus Setup (collapsed by default) */}
        <div className="relative hosp-surface rounded-lg shrink-0">
          <button
            type="button"
            onClick={() => setAdvancedOpen((v) => !v)}
            className="w-full h-8 px-3 flex items-center justify-between text-left hover:bg-[#161d29] transition-colors rounded-lg"
          >
            <span className="flex items-center gap-1.5 text-[12px] font-semibold text-slate-300">
              {advancedOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              Advanced segmentation &amp; thrombus setup
            </span>
            <span className="text-[11px] font-mono text-slate-500 tabular-nums">
              {clotLengthMm} mm · {firmnessLabel}
            </span>
          </button>

          {advancedOpen && (
            <div className="absolute bottom-full left-0 right-0 mb-1.5 z-20 px-4 pb-3 pt-1 grid grid-cols-1 lg:grid-cols-2 gap-x-8 gap-y-3 rounded-lg bg-[#11161f] border border-[#324156] shadow-[0_-8px_30px_rgba(0,0,0,0.55)] max-h-[260px] overflow-y-auto">
              {/* Segmentation */}
              <div className="space-y-2.5 pt-2">
                <div className="hosp-zone-label">Vessel Segmentation</div>
                <div>
                  <div className="flex justify-between text-[12px] mb-1">
                    <span className="text-slate-400">
                      {activeCase.modality === 'TOF-MRA' ? 'Signal threshold' : 'HU threshold'}
                    </span>
                    <span className="font-mono text-slate-200 tabular-nums">
                      {Math.round(segSettings.thresholdHu)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={threshMin}
                    max={threshMax}
                    step={5}
                    value={clampedThreshold}
                    onChange={(e) => setSegSettings((p) => ({ ...p, thresholdHu: Number(e.target.value) }))}
                    className="cath-slider"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-[12px] mb-1">
                    <span className="text-slate-400">Min vessel radius</span>
                    <span className="font-mono text-slate-200 tabular-nums">
                      {segSettings.minBranchRadiusMm.toFixed(1)} mm
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.1}
                    value={segSettings.minBranchRadiusMm}
                    onChange={(e) =>
                      setSegSettings((p) => ({ ...p, minBranchRadiusMm: Number(e.target.value) }))
                    }
                    className="cath-slider"
                  />
                </div>
                <div className="flex items-center justify-between gap-2">
                  <label className="flex items-center gap-2 text-[12px] text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={segSettings.skullStripEnabled}
                      onChange={() =>
                        setSegSettings((p) => ({ ...p, skullStripEnabled: !p.skullStripEnabled }))
                      }
                      className="accent-[#2f6ea8] w-3.5 h-3.5"
                    />
                    Remove skull
                  </label>
                  <button
                    type="button"
                    onClick={handleResegment}
                    className="hosp-btn h-8 px-3 text-[12px]"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Re-segment
                  </button>
                </div>
                {resegmentNotice && (
                  <div className="text-[11.5px] font-mono text-slate-400">{resegmentNotice}</div>
                )}
              </div>

              {/* Thrombus */}
              <div className="space-y-2.5 pt-2">
                <div className="hosp-zone-label">Thrombus</div>
                <div className="text-[12px] text-slate-400">
                  Target artery:{' '}
                  <span className="text-slate-100 font-semibold">{selectedNode?.segmentName ?? '—'}</span>
                  {selectedNode && (
                    <span className="text-slate-500">
                      {' '}
                      · lumen {(selectedNode.radius * 2).toFixed(1)} mm · {coveredClotNodes.length} segments
                    </span>
                  )}
                </div>
                <div>
                  <div className="flex justify-between text-[12px] mb-1">
                    <span className="text-slate-400">Clot length</span>
                    <span className="font-mono text-slate-200 tabular-nums">{clotLengthMm} mm</span>
                  </div>
                  <input
                    type="range"
                    min={8}
                    max={24}
                    step={1}
                    value={clotLengthMm}
                    onChange={(e) => setClotLengthMm(Number(e.target.value))}
                    className="cath-slider cath-slider-rose"
                  />
                </div>
                <div>
                  <div className="text-[12px] text-slate-400 mb-1">Clot firmness</div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {FIRMNESS_OPTIONS.map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        title={opt.hint}
                        onClick={() => setClotFirmness(opt.value)}
                        className={`hosp-btn h-8 px-1 text-[11.5px] ${
                          clotFirmness === opt.value ? 'hosp-btn-active' : ''
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
