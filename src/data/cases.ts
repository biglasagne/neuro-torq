import type { ClinicalCase, ImagingModality, VascularGraph } from '../types/simulation';
import {
  BUILT_IN_CASE_CONFIGS,
  buildClinicalCase,
  type BuiltInCaseKey,
} from '../engine/anatomyGenerator';

export interface PresetCaseSummary {
  id: BuiltInCaseKey;
  title: string;
  subtitle: string;
  patientAge: number;
  patientSex: 'M' | 'F';
  nihss: number;
  onsetMinutes: number;
  aspectsScore: number;
  occlusionLabel: string;
  archType: VascularGraph['archType'];
  difficulty: ClinicalCase['difficulty'];
  modality: ImagingModality;
  clinicalSummary: string;
}

const CASE_ORDER: BuiltInCaseKey[] = ['rm1', 'lm2_tortuous', 'basilar_top', 'carotid_t'];

export const PRESET_CASE_SUMMARIES: PresetCaseSummary[] = CASE_ORDER.map((key) => {
  const cfg = BUILT_IN_CASE_CONFIGS[key];
  return {
    id: cfg.key,
    title: cfg.title,
    subtitle: cfg.subtitle,
    patientAge: cfg.patientAge,
    patientSex: cfg.patientSex,
    nihss: cfg.nihss,
    onsetMinutes: cfg.onsetMinutes,
    aspectsScore: cfg.aspectsScore,
    occlusionLabel: cfg.occlusionLabel,
    archType: cfg.archType,
    difficulty: cfg.difficulty,
    modality: cfg.modality,
    clinicalSummary: cfg.clinicalSummary,
  };
});

const caseCache = new Map<BuiltInCaseKey, ClinicalCase>();
let allCasesCache: ClinicalCase[] | null = null;

function isBuiltInCaseKey(id: string): id is BuiltInCaseKey {
  return id === 'rm1' || id === 'lm2_tortuous' || id === 'basilar_top' || id === 'carotid_t';
}

export function getBuiltInCaseById(id: string): ClinicalCase {
  const key: BuiltInCaseKey = isBuiltInCaseKey(id) ? id : 'rm1';
  const existing = caseCache.get(key);
  if (existing) return existing;
  const built = buildClinicalCase(key);
  caseCache.set(key, built);
  return built;
}

export function getBuiltInCases(): ClinicalCase[] {
  if (allCasesCache) return allCasesCache;
  allCasesCache = CASE_ORDER.map((key) => getBuiltInCaseById(key));
  return allCasesCache;
}
