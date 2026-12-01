import { describe, expect, it } from 'vitest';
import { getBuiltInCaseById } from '../../data/cases';
import {
  buildRealClinicalCaseFromAssets,
  type RealCaseJson,
} from '../realCaseLoader';
import {
  computeOptimalWorkingAngle,
  computePreOpAnatomySummary,
} from '../preOpPlanner';
import {
  SKIN_DOSE_COLS,
  SKIN_DOSE_ROWS,
  accumulateSkinDose,
  createInitialSkinDoseMap,
} from '../skinDoseTracker';
import { renderDynaCtSlice } from '../dynaCtReconstructor';
import { createInitialThrombusState } from '../catheterPhysics';
import type { CArmAngles, ClinicalCase, PerforationState } from '../../types/simulation';

// Dynamic Node built-ins (browser tsconfig ships without @types/node)
const nodeFs: { readFileSync: (p: URL, enc?: string) => any } = await import('node:fs' as string);
const nodeZlib: { gunzipSync: (b: Uint8Array) => Uint8Array } = await import('node:zlib' as string);
const REAL_DIR = new URL('../../../public/real-cases/', import.meta.url);

function loadRealCase(id: string): ClinicalCase {
  const json = JSON.parse(nodeFs.readFileSync(new URL(`${id}.case.json`, REAL_DIR), 'utf8')) as RealCaseJson;
  const vol = new Uint8Array(nodeZlib.gunzipSync(nodeFs.readFileSync(new URL(json.volume.volFile, REAL_DIR))));
  const mask = new Uint8Array(nodeZlib.gunzipSync(nodeFs.readFileSync(new URL(json.volume.maskFile, REAL_DIR))));
  return buildRealClinicalCaseFromAssets(json, vol, mask);
}

describe('NeuroVIST v8 — Pre-Op Anatomy Planner', () => {
  it('computes realistic Pre-Op summaries & optimal working angles on real TopCoW CTA #004 and 3T MRA #008', () => {
    const ct004 = loadRealCase('topcow_ct_004');
    const mr008 = loadRealCase('topcow_mr_008');

    for (const c of [ct004, mr008]) {
      const summary = computePreOpAnatomySummary(c);
      expect(['Type I', 'Type II', 'Type III']).toContain(summary.archType);
      expect(['Grade I', 'Grade II', 'Grade III', 'Grade IV']).toContain(summary.siphonTortuosityGrade);
      expect(summary.siphonTortuosityIndex).toBeGreaterThan(1.0);
      expect(summary.targetCaliberMm).toBeGreaterThan(1.8);
      expect(summary.targetCaliberMm).toBeLessThan(4.5);
      expect(summary.clotToBifurcationMm).toBeGreaterThanOrEqual(0);
      expect(summary.clotToBifurcationMm).toBeLessThan(30);
      expect(summary.recommendedPlaneA.laoRaoDeg).toBeGreaterThanOrEqual(-55);
      expect(summary.recommendedPlaneA.laoRaoDeg).toBeLessThanOrEqual(55);
      expect(summary.recommendedPlaneA.cranCaudDeg).toBeGreaterThanOrEqual(-25);
      expect(summary.recommendedPlaneA.cranCaudDeg).toBeLessThanOrEqual(35);
      expect(summary.recommendedPlaneA.label).toMatch(/(AP|LAO|RAO).+·.+(CRAN|CAUD|0°)/);
      expect(summary.difficultyNote.length).toBeGreaterThan(10);

      // Direct computeOptimalWorkingAngle agrees with summary
      const direct = computeOptimalWorkingAngle(c.graph, createInitialThrombusState(c));
      expect(direct).toEqual(summary.recommendedPlaneA);
    }
  });

  it('distinguishes synthetic tortuous Grade IV / firm Carotid-T from favorable standard Type I M1', () => {
    const rm1 = computePreOpAnatomySummary(getBuiltInCaseById('rm1'));
    const tortuous = computePreOpAnatomySummary(getBuiltInCaseById('lm2_tortuous'));
    const carotidT = computePreOpAnatomySummary(getBuiltInCaseById('carotid_t'));
    const basilar = computePreOpAnatomySummary(getBuiltInCaseById('basilar_top'));

    expect(rm1.archType).toBe('Type I');
    expect(tortuous.archType).toBe('Type III');
    expect(tortuous.siphonTortuosityGrade).toBe('Grade IV');
    expect(tortuous.siphonTortuosityIndex).toBeGreaterThan(rm1.siphonTortuosityIndex);
    expect(tortuous.recommendedStrategy).toBe('SAVE + Push-and-Fluff');

    expect(carotidT.archType).toBe('Type II');
    expect(carotidT.recommendedStrategy).toBe('SAVE + Push-and-Fluff');
    expect(basilar.targetCaliberMm).toBeGreaterThan(2.0);
  });
});

describe('NeuroVIST v8 — Cranial ALARA Entrance Peak Skin Dose Tracker', () => {
  const basePlaneA: CArmAngles = {
    laoRao: 0,
    cranCaud: 8,
    fovCm: 22,
    panX: 0,
    panY: 0,
    collimationX: 0.04,
    collimationY: 0.04,
  };
  const basePlaneB: CArmAngles = {
    laoRao: 90,
    cranCaud: 0,
    fovCm: 22,
    panX: 0,
    panY: 0,
    collimationX: 0.04,
    collimationY: 0.04,
  };

  it('keeps zero dose when beam is off and accumulates higher dose during DSA than pulsed Fluoro', () => {
    const init = createInitialSkinDoseMap();
    expect(init.cols).toBe(SKIN_DOSE_COLS);
    expect(init.rows).toBe(SKIN_DOSE_ROWS);
    expect(init.gridMgy.length).toBe(162);

    const idle = accumulateSkinDose(init, basePlaneA, basePlaneB, 5, false, false);
    expect(idle.peakSkinDoseMgy).toBe(0);

    let fluoroMap = init;
    let dsaMap = init;
    for (let i = 0; i < 10; i++) {
      fluoroMap = accumulateSkinDose(fluoroMap, basePlaneA, basePlaneB, 0.5, true, false);
      dsaMap = accumulateSkinDose(dsaMap, basePlaneA, basePlaneB, 0.5, true, true);
    }
    expect(fluoroMap.peakSkinDoseMgy).toBeGreaterThan(0.5);
    expect(dsaMap.peakSkinDoseMgy).toBeGreaterThan(fluoroMap.peakSkinDoseMgy * 6);
  });

  it('reduces peak skin dose via ALARA tight collimation and C-arm angle spreading, and fires advice >= 800 mGy', () => {
    const collimatedA: CArmAngles = { ...basePlaneA, collimationX: 0.36, collimationY: 0.36 };
    const collimatedB: CArmAngles = { ...basePlaneB, collimationX: 0.36, collimationY: 0.36 };

    // 1. Wide-open static vs tightly collimated static
    let wide = createInitialSkinDoseMap();
    let tight = createInitialSkinDoseMap();
    for (let i = 0; i < 40; i++) {
      wide = accumulateSkinDose(wide, basePlaneA, basePlaneB, 0.5, true, true);
      tight = accumulateSkinDose(tight, collimatedA, collimatedB, 0.5, true, true);
    }
    expect(tight.peakSkinDoseMgy).toBeLessThan(wide.peakSkinDoseMgy * 0.85);
    // Tight collimation also reduces total irradiated grid integral dramatically
    const sumGrid = (g: Float32Array) => g.reduce((a, b) => a + b, 0);
    expect(sumGrid(tight.gridMgy)).toBeLessThan(sumGrid(wide.gridMgy) * 0.35);

    // 2. Angle spreading across two separated projections reduces peak skin dose vs staying parked
    let parked = createInitialSkinDoseMap();
    let spread = createInitialSkinDoseMap();
    const shiftedA: CArmAngles = { ...basePlaneA, laoRao: -40, cranCaud: 15 };
    const shiftedB: CArmAngles = { ...basePlaneB, laoRao: 55, cranCaud: -15 };
    for (let i = 0; i < 40; i++) {
      parked = accumulateSkinDose(parked, basePlaneA, basePlaneB, 0.5, true, true);
      spread = accumulateSkinDose(
        spread,
        i < 20 ? basePlaneA : shiftedA,
        i < 20 ? basePlaneB : shiftedB,
        0.5,
        true,
        true
      );
    }
    expect(spread.peakSkinDoseMgy).toBeLessThan(parked.peakSkinDoseMgy * 0.72);

    // 3. Prolonged DSA accumulation crosses 800 mGy ALARA warning threshold
    let heavy = createInitialSkinDoseMap();
    for (let i = 0; i < 450; i++) {
      heavy = accumulateSkinDose(heavy, basePlaneA, basePlaneB, 0.5, true, true);
    }
    expect(heavy.peakSkinDoseMgy).toBeGreaterThanOrEqual(800);
    expect(heavy.alaraAdvice).not.toBeNull();
    expect(heavy.alaraAdvice!).toMatch(/shift Plane A|collimation/i);
  });
});

describe('NeuroVIST v8 — Table-Side Flat-Panel DynaCT Reconstructor', () => {
  it('reconstructs clean atraumatic brain-window Axial & Coronal slices from real TopCoW CTA #004 and MRA #008', () => {
    const ct004 = loadRealCase('topcow_ct_004');
    const mr008 = loadRealCase('topcow_mr_008');

    for (const vol of [ct004.volume, mr008.volume, null]) {
      const axial = renderDynaCtSlice(vol, 'axial', 0.5, undefined, 0, 28);
      const coronal = renderDynaCtSlice(vol, 'coronal', 0.5, undefined, 0, 28);
      for (const img of [axial, coronal]) {
        expect(img.width).toBe(224);
        expect(img.height).toBe(224);
        expect(img.rgba.length).toBe(224 * 224 * 4);
        expect(img.sahDetected).toBe(false);
        expect(img.peakHyperdensityHu).toBeLessThan(70);
        expect(img.summaryText).toContain('No intracranial hemorrhage');
      }
    }
  });

  it('detects and renders hyperdense SAH & contrast extravasation (+120..+380 HU) on active perforation', () => {
    const ct004 = loadRealCase('topcow_ct_004');
    const clotPos = ct004.graph.nodes[ct004.initialClotNodeId].position;
    const perf: PerforationState = {
      active: true,
      sealed: false,
      position: { ...clotPos },
      nodeId: ct004.initialClotNodeId,
      segmentName: 'R-MCA M1',
      extravasationMl: 3.2,
      plumeIntensity: 0.85,
      icpMmHg: 31,
      tamponadeProgress: 0.2,
      heartRateBpm: 54,
      systolicBp: 178,
      diastolicBp: 98,
    };

    const cleanSlice = renderDynaCtSlice(ct004.volume, 'axial', 0.5, undefined, 0, 30);
    const sahSlice = renderDynaCtSlice(ct004.volume, 'axial', 0.5, perf, 1, 30);
    const stainSlice = renderDynaCtSlice(ct004.volume, 'axial', 0.5, undefined, 3, 30);

    expect(sahSlice.sahDetected).toBe(true);
    expect(sahSlice.peakHyperdensityHu).toBeGreaterThanOrEqual(150);
    expect(sahSlice.peakHyperdensityHu).toBeLessThanOrEqual(420);
    expect(sahSlice.summaryText).toMatch(/SAH|extravasation/i);

    // SAH slice must visibly brighten intracranial brain pixels compared to clean atraumatic scan
    let brightPixelsClean = 0;
    let brightPixelsSah = 0;
    for (let py = 56; py < 168; py++) {
      for (let px = 56; px < 168; px++) {
        const idx = (py * 224 + px) * 4;
        if (cleanSlice.rgba[idx] >= 220) brightPixelsClean += 1;
        if (sahSlice.rgba[idx] >= 220) brightPixelsSah += 1;
      }
    }
    expect(brightPixelsSah).toBeGreaterThan(brightPixelsClean + 40);

    // Repeated wall trauma without rupture shows mild contrast staining (~74-85 HU) without SAH
    expect(stainSlice.sahDetected).toBe(false);
    expect(stainSlice.peakHyperdensityHu).toBeGreaterThanOrEqual(72);
    expect(stainSlice.summaryText).toMatch(/contrast staining/i);
  });
});
