/**
 * Real-World Clinical Neurovascular Case Loader (TopCoW 2024 MICCAI Challenge)
 *
 * Loads pre-processed real human Head CTA / 3T TOF-MRA scans + expert 13-class Circle of Willis
 * segmentation masks + patient-specific centerline VascularGraphs generated offline by
 * `scripts/process_topcow_real_cases.py` and served from `public/real-cases/`.
 *
 * Asset layout (per case):
 *   <id>.case.json  — case metadata, compact vascular graph, volume header
 *   <id>.vol.gz     — gzipped little-endian Int16Array voxel data (LPS, idx = x + y*nx + z*nx*ny)
 *   <id>.mask.gz    — gzipped Uint8Array TopCoW class mask on the exact same voxel grid
 *
 * Source: TopCoW 2024 (University Hospital Zurich), https://topcow24.grand-challenge.org/
 * License: CC BY-NC-SA 4.0 — non-commercial research & education use with attribution.
 * Occlusion scenarios are SIMULATED on top of real patient anatomy; the source scans are not stroke cases.
 */
import type {
  CArmAngles,
  ClinicalCase,
  ImagingModality,
  MedicalVolume,
  ThrombusFirmness,
  VascularGraph,
  VesselNode,
  VesselTerritory,
} from '../types/simulation';
import { buildVenousSinusAtlas, finalizeVascularGraph, type CranialVault } from './anatomyGenerator';

/** Converts the serialized `[x, y, z]` vault fit into a `CranialVault`. */
export function toCranialVault(v: { center: [number, number, number]; semiAxes: [number, number, number] }): CranialVault {
  return {
    center: { x: v.center[0], y: v.center[1], z: v.center[2] },
    semiAxes: { x: v.semiAxes[0], y: v.semiAxes[1], z: v.semiAxes[2] },
  };
}

export interface RealCaseSummary {
  id: string;
  title: string;
  subtitle: string;
  modality: 'CTA' | 'TOF-MRA';
  resolutionLabel: string;
  occlusionLabel: string;
  variantNote: string;
  patientAge: number;
  patientSex: 'M' | 'F';
  nihss: number;
  difficulty: 'Standard' | 'Challenging' | 'Complex';
  archType: ClinicalCase['archType'];
}

export const TOPCOW_DATASET_SOURCE = 'TopCoW 2024 · University Hospital Zurich';
export const TOPCOW_DATASET_LICENSE = 'CC BY-NC-SA 4.0';
export const TOPCOW_DATASET_URL = 'https://topcow24.grand-challenge.org/';

/** TopCoW 2024 multi-class Circle of Willis label map */
export const TOPCOW_LABELS: Record<number, string> = {
  0: 'Background',
  1: 'Basilar Artery',
  2: 'R-PCA',
  3: 'L-PCA',
  4: 'R-ICA',
  5: 'R-MCA',
  6: 'L-ICA',
  7: 'L-MCA',
  8: 'R-PCom',
  9: 'L-PCom',
  10: 'ACom',
  11: 'R-ACA',
  12: 'L-ACA',
  15: '3rd A2',
};

export const REAL_CASE_SUMMARIES: RealCaseSummary[] = [
  {
    id: 'topcow_mr_008',
    title: 'Real 3T TOF-MRA — Left M1 MCA Occlusion',
    subtitle: 'TopCoW MR #008 · 0.30 mm 3T TOF-MRA · Simulated L-M1 Thrombus',
    modality: 'TOF-MRA',
    resolutionLabel: '0.30mm MRA',
    occlusionLabel: 'L-MCA M1 (Proximal)',
    variantNote: 'Rare 3rd A2 (median callosal artery) arising from the ACom',
    patientAge: 58,
    patientSex: 'F',
    nihss: 14,
    difficulty: 'Challenging',
    archType: 'Custom',
  },
  {
    id: 'topcow_ct_004',
    title: 'Real Head CTA — Right M1 MCA Occlusion',
    subtitle: 'TopCoW CT #004 · 0.41 mm Head CTA · Simulated R-M1 Thrombus',
    modality: 'CTA',
    resolutionLabel: '0.41mm CTA',
    occlusionLabel: 'R-MCA M1 (Proximal)',
    variantNote: 'Absent left PCom (incomplete posterior Circle of Willis)',
    patientAge: 67,
    patientSex: 'M',
    nihss: 17,
    difficulty: 'Standard',
    archType: 'Custom',
  },
  {
    id: 'topcow_ct_003',
    title: 'Real Head CTA — Basilar Tip Occlusion',
    subtitle: 'TopCoW CT #003 · 0.50 mm Head CTA · Simulated Basilar Apex Thrombus',
    modality: 'CTA',
    resolutionLabel: '0.50mm CTA',
    occlusionLabel: 'Basilar Artery Tip (Bilateral P1)',
    variantNote: 'All 12 CoW vessel classes annotated · left ACA fills via the ACom (discontinuous left A1)',
    patientAge: 63,
    patientSex: 'M',
    nihss: 23,
    difficulty: 'Challenging',
    archType: 'Custom',
  },
];

// ---------------------------------------------------------------------------
// Compact JSON asset schema (written by scripts/process_topcow_real_cases.py)
// ---------------------------------------------------------------------------

export interface RealCaseJsonNode {
  id: string;
  /** [x, y, z] LPS mm */
  p: [number, number, number];
  /** lumen radius mm */
  r: number;
  /** parent id (null for root) */
  pa: string | null;
  /** segment name */
  s: string;
  /** territory */
  t: VesselTerritory;
  /** 1 = downstream target territory */
  tt?: number;
  /** calcification 0..1 */
  c?: number;
}

export interface RealCaseJson {
  formatVersion: number;
  id: string;
  title: string;
  subtitle: string;
  patientAge: number;
  patientSex: 'M' | 'F';
  nihss: number;
  onsetMinutes: number;
  aspectsScore: number;
  occlusionLabel: string;
  archType: ClinicalCase['archType'];
  difficulty: ClinicalCase['difficulty'];
  clinicalSummary: string;
  modality: ImagingModality;
  recommendedPlaneA: CArmAngles;
  recommendedPlaneB: CArmAngles;
  initialClotNodeId: string;
  initialClotLengthMm: number;
  initialClotFirmness: ThrombusFirmness;
  datasetSource: string;
  datasetLicense: string;
  datasetUrl: string;
  anatomyVariantNote: string;
  graph: {
    id: string;
    rootNodeId: string;
    recommendedAccessNodeId: string;
    archType: VascularGraph['archType'];
    nodes: RealCaseJsonNode[];
    /** v2: inner-table ellipsoid fitted to the real scan (LPS mm) */
    cranialVault?: { center: [number, number, number]; semiAxes: [number, number, number] };
    /** v2: venous sinus atlas fitted to the patient's cranial vault (points as [x, y, z] LPS mm) */
    venousSinuses?: Array<{
      id: string;
      name: string;
      territory: VesselTerritory;
      points: Array<[number, number, number]>;
      radii: number[];
    }>;
  };
  volume: {
    id: string;
    modality: ImagingModality;
    patientLabel: string;
    dims: [number, number, number];
    spacing: [number, number, number];
    origin: { x: number; y: number; z: number };
    minVal: number;
    maxVal: number;
    defaultWindow: number;
    defaultLevel: number;
    vesselThresholdDefault: number;
    originalDims: [number, number, number];
    originalSpacing: [number, number, number];
    volFile: string;
    maskFile: string;
  };
}

/**
 * Pure (environment-agnostic) assembly of a ClinicalCase from already-decompressed assets.
 * Shared by the browser loader and the Node/Vitest test-suite.
 */
export function buildRealClinicalCaseFromAssets(
  json: RealCaseJson,
  volumeBytes: Uint8Array,
  maskBytes: Uint8Array | null
): ClinicalCase {
  const v = json.volume;
  const [nx, ny, nz] = v.dims;
  const voxelCount = nx * ny * nz;

  if (volumeBytes.byteLength !== voxelCount * 2) {
    throw new Error(
      `Real case "${json.id}": volume payload is ${volumeBytes.byteLength} bytes, expected ${voxelCount * 2} (${nx}×${ny}×${nz} Int16).`
    );
  }

  // Copy into an aligned buffer and decode little-endian Int16 explicitly
  const data = new Int16Array(voxelCount);
  const dv = new DataView(volumeBytes.buffer, volumeBytes.byteOffset, volumeBytes.byteLength);
  for (let i = 0; i < voxelCount; i++) {
    data[i] = dv.getInt16(i * 2, true);
  }

  let segmentationMask: Uint8Array | undefined;
  if (maskBytes) {
    if (maskBytes.byteLength !== voxelCount) {
      throw new Error(
        `Real case "${json.id}": mask payload is ${maskBytes.byteLength} bytes, expected ${voxelCount}.`
      );
    }
    segmentationMask = new Uint8Array(voxelCount);
    segmentationMask.set(maskBytes);
  }

  const volume: MedicalVolume = {
    id: v.id,
    modality: v.modality,
    patientLabel: v.patientLabel,
    dims: [nx, ny, nz],
    spacing: [v.spacing[0], v.spacing[1], v.spacing[2]],
    origin: { x: v.origin.x, y: v.origin.y, z: v.origin.z },
    data,
    minVal: v.minVal,
    maxVal: v.maxVal,
    defaultWindow: v.defaultWindow,
    defaultLevel: v.defaultLevel,
    vesselThresholdDefault: v.vesselThresholdDefault,
    isRealScan: true,
    datasetSource: json.datasetSource,
    originalDims: [v.originalDims[0], v.originalDims[1], v.originalDims[2]],
    originalSpacing: [v.originalSpacing[0], v.originalSpacing[1], v.originalSpacing[2]],
    segmentationMask,
  };

  // Rebuild full VesselNode records; derived fields (tangent, curvature, arc length, BFS order,
  // bounds) are recomputed by the shared finalizer so they are always consistent.
  const nodes: Record<string, VesselNode> = {};
  for (const jn of json.graph.nodes) {
    nodes[jn.id] = {
      id: jn.id,
      position: { x: jn.p[0], y: jn.p[1], z: jn.p[2] },
      radius: jn.r,
      parentId: jn.pa,
      childrenIds: [],
      segmentName: jn.s,
      territory: jn.t,
      arcLengthFromRoot: 0,
      tangent: { x: 0, y: 0, z: 1 },
      curvature: 0,
      isTargetTerritory: jn.tt === 1,
      calcification: jn.c ?? 0,
    };
  }
  for (const jn of json.graph.nodes) {
    if (jn.pa && nodes[jn.pa]) {
      nodes[jn.pa].childrenIds.push(jn.id);
    }
  }

  const graph = finalizeVascularGraph(
    json.graph.id,
    json.graph.rootNodeId,
    nodes,
    json.graph.recommendedAccessNodeId,
    json.graph.archType
  );

  // Cerebral venous sinuses: use the serialized patient-fitted atlas, else rebuild it from the vault fit.
  if (json.graph.venousSinuses && json.graph.venousSinuses.length > 0) {
    graph.venousSinuses = json.graph.venousSinuses.map((vs) => ({
      id: vs.id,
      name: vs.name,
      territory: vs.territory,
      points: vs.points.map((p) => ({ x: p[0], y: p[1], z: p[2] })),
      radii: [...vs.radii],
    }));
  } else if (json.graph.cranialVault) {
    graph.venousSinuses = buildVenousSinusAtlas(toCranialVault(json.graph.cranialVault));
  }

  return {
    id: json.id,
    title: json.title,
    subtitle: json.subtitle,
    patientAge: json.patientAge,
    patientSex: json.patientSex,
    nihss: json.nihss,
    onsetMinutes: json.onsetMinutes,
    aspectsScore: json.aspectsScore,
    occlusionLabel: json.occlusionLabel,
    archType: json.archType,
    difficulty: json.difficulty,
    clinicalSummary: json.clinicalSummary,
    modality: json.modality,
    recommendedPlaneA: { ...json.recommendedPlaneA },
    recommendedPlaneB: { ...json.recommendedPlaneB },
    initialClotNodeId: json.initialClotNodeId,
    initialClotLengthMm: json.initialClotLengthMm,
    initialClotFirmness: json.initialClotFirmness,
    graph,
    volume,
    isCustomImport: false,
    isRealData: true,
    datasetSource: json.datasetSource,
    datasetLicense: json.datasetLicense,
    datasetUrl: json.datasetUrl,
    anatomyVariantNote: json.anatomyVariantNote,
  };
}

// ---------------------------------------------------------------------------
// Browser fetch + gzip decompression
// ---------------------------------------------------------------------------

function resolveAssetUrl(fileName: string): string {
  const path = `real-cases/${fileName}`;
  if (typeof document !== 'undefined' && document.baseURI) {
    return new URL(path, document.baseURI).toString();
  }
  return `/${path}`;
}

async function fetchArrayBuffer(fileName: string): Promise<ArrayBuffer> {
  const res = await fetch(resolveAssetUrl(fileName));
  if (!res.ok) {
    throw new Error(`Failed to fetch real case asset "${fileName}" (HTTP ${res.status}).`);
  }
  return await res.arrayBuffer();
}

/**
 * Decompresses gzip payloads via the browser-native DecompressionStream. If the host already
 * transparently decoded the payload (Content-Encoding: gzip), the raw bytes are returned as-is.
 */
export async function gunzipBytes(buffer: ArrayBuffer): Promise<Uint8Array> {
  const bytes = new Uint8Array(buffer);
  const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!isGzip) return bytes;
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Gzip decompression (DecompressionStream) is unavailable in this browser.');
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const realCaseCache = new Map<string, Promise<ClinicalCase>>();

export function isRealCaseId(caseId: string): boolean {
  return REAL_CASE_SUMMARIES.some((s) => s.id === caseId);
}

/**
 * Fetches, decompresses and assembles a real TopCoW 2024 clinical case (memoized per id).
 */
export function loadRealClinicalCase(caseId: string): Promise<ClinicalCase> {
  const cached = realCaseCache.get(caseId);
  if (cached) return cached;

  const promise = (async () => {
    if (!isRealCaseId(caseId)) {
      throw new Error(`Unknown real clinical case id "${caseId}".`);
    }
    const jsonRes = await fetch(resolveAssetUrl(`${caseId}.case.json`));
    if (!jsonRes.ok) {
      throw new Error(`Failed to fetch real case metadata "${caseId}" (HTTP ${jsonRes.status}).`);
    }
    const json = (await jsonRes.json()) as RealCaseJson;

    const [volBuf, maskBuf] = await Promise.all([
      fetchArrayBuffer(json.volume.volFile),
      fetchArrayBuffer(json.volume.maskFile).catch(() => null),
    ]);
    const volBytes = await gunzipBytes(volBuf);
    const maskBytes = maskBuf ? await gunzipBytes(maskBuf) : null;
    return buildRealClinicalCaseFromAssets(json, volBytes, maskBytes);
  })();

  realCaseCache.set(caseId, promise);
  // Allow retry after transient network failures
  promise.catch(() => realCaseCache.delete(caseId));
  return promise;
}

export const SAMPLE_REAL_NIFTI_FILENAME = 'sample_topcow_ct_004.nii.gz';

/**
 * Fetches the resampled real TopCoW CT #004 Head CTA as a standard NIfTI-1 `.nii.gz` File,
 * so the live browser importer (`parseMedicalFiles`) can be exercised with one click.
 */
export async function fetchSampleRealNiftiFile(): Promise<File> {
  const buf = await fetchArrayBuffer(SAMPLE_REAL_NIFTI_FILENAME);
  return new File([buf], SAMPLE_REAL_NIFTI_FILENAME, { type: 'application/gzip' });
}
