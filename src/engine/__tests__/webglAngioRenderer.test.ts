import { describe, expect, it } from 'vitest';
import {
  CAPSULE_STRIDE_FLOATS,
  MU_BONE_6BIN,
  MU_IODINE_6BIN,
  MU_METAL_6BIN,
  MU_SOFT_6BIN,
  NIST_ENERGY_KEV,
  disposeGpuAngio,
  evaluatePolychromaticDsaLog,
  evaluatePolychromaticIntensity,
  isGpuAngioActive,
  packAngioCapsules,
  renderGpuAngioFrameToContext,
} from '../webglAngioRenderer';
import { buildClinicalCase } from '../anatomyGenerator';
import { createInitialSimulationState } from '../metricsEngine';
import { createCArmCamera } from '../drrProjection';
import type { CArmAngles } from '../../types/simulation';

const W70 = [0.015, 0.145, 0.34, 0.31, 0.155, 0.035];
const W90 = [0.015, 0.105, 0.2, 0.24, 0.24, 0.2];

describe('webglAngioRenderer — 6-bin NIST Iodine/Pt K-edge polychromatic Beer-Lambert math', () => {
  it('captures the 33.17 keV Iodine K-edge jump and 78.39 keV Pt K-edge jump', () => {
    expect(NIST_ENERGY_KEV).toEqual([31, 38, 47, 56, 66, 80]);
    expect(MU_SOFT_6BIN.length).toBe(6);
    expect(MU_BONE_6BIN.length).toBe(6);
    // Iodine linear attenuation jumps >3.5× crossing 33.17 keV (31 -> 38 keV)
    expect(MU_IODINE_6BIN[1]).toBeGreaterThan(MU_IODINE_6BIN[0] * 3.5);
    // Above the K-edge, Iodine attenuation decreases monotonically with energy
    for (let k = 1; k < 5; k++) {
      expect(MU_IODINE_6BIN[k]).toBeGreaterThan(MU_IODINE_6BIN[k + 1]);
    }
    // Platinum/metal captures the 78.39 keV K-edge jump (66 -> 80 keV)
    expect(MU_METAL_6BIN[5]).toBeGreaterThan(MU_METAL_6BIN[4] * 2.5);
  });

  it('couples Iodine attenuation with bone beam-hardening and kVp hardening', () => {
    // Same 4 mm ICA iodine chord behind thin vault bone vs thick petrous pyramid
    const dsaThinBone = evaluatePolychromaticDsaLog(40, 4, 4.0, 0, W70);
    const dsaThickPetrous = evaluatePolychromaticDsaLog(40, 55, 4.0, 0, W70);
    expect(dsaThinBone).toBeGreaterThan(1.0);
    expect(dsaThickPetrous).toBeGreaterThan(0.5);
    // Thick petrous bone hardens the beam toward higher keV -> measurably lower log iodine contrast
    expect(dsaThickPetrous).toBeLessThan(dsaThinBone * 0.9);

    // Higher kVp (90 vs 70 kVp) also hardens the spectrum and lowers iodine contrast
    const dsa90kVp = evaluatePolychromaticDsaLog(40, 4, 4.0, 0, W90);
    expect(dsa90kVp).toBeLessThan(dsaThinBone);

    // Crossing vessels (8 mm) > single ICA (4 mm) > M4 cortical twig (0.8 mm) > 0
    const dsaM4 = evaluatePolychromaticDsaLog(40, 4, 0.8, 0, W70);
    const dsaCross = evaluatePolychromaticDsaLog(40, 4, 8.0, 0, W70);
    expect(dsaM4).toBeGreaterThan(0.2);
    expect(dsaThinBone).toBeGreaterThan(dsaM4 * 2.5);
    expect(dsaCross).toBeGreaterThan(dsaThinBone * 1.5);

    // Zero attenuation yields unity intensity
    expect(evaluatePolychromaticIntensity(0, 0, 0, 0, W70)).toBeCloseTo(1.0, 6);
  });
});

describe('webglAngioRenderer — instanced capsule packing & dynamic 3D Roadmap', () => {
  it('packs arterial, venous, gyral blush, devices, and 3D Roadmap with zero NaN across C-arm angles', () => {
    const clinicalCase = buildClinicalCase('rm1');
    const sim = createInitialSimulationState(clinicalCase);
    const buf = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);

    // Populate live arterial contrast, capillary blush, and late venous phase in DSA mode
    sim.fluoroMode = 'dsa';
    sim.contrast.dsaElapsedSec = 5.0;
    for (const id of clinicalCase.graph.orderedNodeIds) {
      sim.contrast.nodeConcentration[id] = 0.72;
      sim.contrast.roadmapConcentrations[id] = 0.85;
    }
    sim.contrast.roadmapCaptured = true;
    sim.contrast.capillaryBlush = {
      ...sim.contrast.capillaryBlush,
      right_aca: 0.75,
      right_mca: 0.65,
    };
    sim.contrast.venousPhaseByTerritory = {
      aorta: 0,
      right_ica: 0.5,
      left_ica: 0.2,
      right_eca: 0,
      left_eca: 0,
      right_mca: 0.78,
      left_mca: 0.22,
      right_aca: 0.74,
      left_aca: 0.2,
      posterior: 0.3,
    };

    const ap: CArmAngles = {
      laoRao: 0,
      cranCaud: 0,
      fovCm: 22,
      panX: 0,
      panY: 0,
      collimationX: 0,
      collimationY: 0,
    };
    const camAp = createCArmCamera(ap, 420, 360);
    const resDsa = packAngioCapsules(clinicalCase.graph, sim, camAp, buf);

    expect(resDsa.arterialCount).toBeGreaterThan(80);
    expect(resDsa.venousCount).toBeGreaterThan(40);
    expect(resDsa.blushCount).toBeGreaterThan(5);
    expect(resDsa.deviceCount).toBeGreaterThan(5);
    expect(resDsa.roadmapCount).toBe(0);
    expect(resDsa.count).toBe(
      resDsa.arterialCount +
        resDsa.venousCount +
        resDsa.blushCount +
        resDsa.deviceCount +
        resDsa.roadmapCount +
        resDsa.extravasationCount
    );

    for (let i = 0; i < resDsa.count * CAPSULE_STRIDE_FLOATS; i++) {
      expect(Number.isFinite(buf[i])).toBe(true);
    }

    // Switch to 3D Roadmap mode and verify dynamic 3D roadmap capsules pack across arbitrary C-arm angles
    sim.fluoroMode = 'roadmap';
    const oblique: CArmAngles = { ...ap, laoRao: 38, cranCaud: 16 };
    const lateral: CArmAngles = { ...ap, laoRao: 90, cranCaud: 0 };

    const resRmObl = packAngioCapsules(clinicalCase.graph, sim, createCArmCamera(oblique, 420, 360), buf);
    expect(resRmObl.roadmapCount).toBeGreaterThan(80);
    expect(resRmObl.venousCount).toBe(0);

    const resRmLat = packAngioCapsules(clinicalCase.graph, sim, createCArmCamera(lateral, 420, 360), buf);
    expect(resRmLat.roadmapCount).toBe(resRmObl.roadmapCount);
    for (let i = 0; i < resRmLat.count * CAPSULE_STRIDE_FLOATS; i++) {
      expect(Number.isFinite(buf[i])).toBe(true);
    }
  });

  it('dynamically constricts vasospasm arterial radii and emits finite SAH extravasation clouds', () => {
    const clinicalCase = buildClinicalCase('rm1');
    const sim = createInitialSimulationState(clinicalCase);
    const bufBase = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);
    const bufSpasm = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);

    sim.fluoroMode = 'dsa';
    for (const id of clinicalCase.graph.orderedNodeIds) {
      sim.contrast.nodeConcentration[id] = 0.85;
    }
    const ap: CArmAngles = {
      laoRao: 0,
      cranCaud: 0,
      fovCm: 22,
      panX: 0,
      panY: 0,
      collimationX: 0,
      collimationY: 0,
    };
    const camAp = createCArmCamera(ap, 420, 360);

    const baseRes = packAngioCapsules(clinicalCase.graph, sim, camAp, bufBase);
    expect(baseRes.extravasationCount).toBe(0);

    // Pick a contiguous M1/ICA arterial span to constrict via severe vasospasm
    const affectedIds = clinicalCase.graph.orderedNodeIds.slice(12, 32);
    const anchorPos = clinicalCase.graph.nodes[affectedIds[5]].position;

    sim.vasospasm = {
      active: true,
      severity: 0.6,
      segmentName: 'Right M1',
      affectedNodeIds: affectedIds,
      verapamilActiveSec: 0,
      verapamilDoseMg: 0,
    };
    sim.perforation = {
      active: true,
      sealed: false,
      position: { ...anchorPos },
      nodeId: affectedIds[5],
      segmentName: 'Right M1',
      extravasationMl: 3.4,
      plumeIntensity: 0.85,
      icpMmHg: 31,
      tamponadeProgress: 0,
      heartRateBpm: 54,
      systolicBp: 176,
      diastolicBp: 98,
    };

    const spasmRes = packAngioCapsules(clinicalCase.graph, sim, camAp, bufSpasm);
    expect(spasmRes.arterialCount).toBe(baseRes.arterialCount);
    expect(spasmRes.extravasationCount).toBeGreaterThanOrEqual(6);

    // Verify arterial radii constricted strictly on affected edges while remaining finite
    let baseRadSum = 0;
    let spasmRadSum = 0;
    let constrictedEdges = 0;
    for (let k = 0; k < baseRes.arterialCount; k++) {
      const o = k * CAPSULE_STRIDE_FLOATS;
      const r0Base = bufBase[o + 3];
      const r1Base = bufBase[o + 7];
      const r0Spasm = bufSpasm[o + 3];
      const r1Spasm = bufSpasm[o + 7];
      baseRadSum += r0Base + r1Base;
      spasmRadSum += r0Spasm + r1Spasm;
      if (r0Spasm < r0Base * 0.7 || r1Spasm < r1Base * 0.7) {
        constrictedEdges++;
      }
    }
    expect(constrictedEdges).toBeGreaterThanOrEqual(10);
    expect(spasmRadSum).toBeLessThan(baseRadSum);

    // Verify extravasation cloud instances are packed as shapeKind === 1 with positive R-channel density
    let cloudInstances = 0;
    for (let k = 0; k < spasmRes.count; k++) {
      const o = k * CAPSULE_STRIDE_FLOATS;
      for (let j = 0; j < CAPSULE_STRIDE_FLOATS; j++) {
        expect(Number.isFinite(bufSpasm[o + j])).toBe(true);
      }
      if (bufSpasm[o + 14] === 1 && bufSpasm[o + 8] > 0.02) {
        cloudInstances++;
        expect(bufSpasm[o + 3]).toBeGreaterThan(2.0);
      }
    }
    expect(cloudInstances).toBe(spasmRes.extravasationCount);
  });

  it('applies local directional wallContacts tenting cleanly to DSA arterial and 3D Roadmap capsules', () => {
    const clinicalCase = buildClinicalCase('rm1');
    const sim = createInitialSimulationState(clinicalCase);
    const bufBaseDsa = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);
    const bufBulgeDsa = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);
    const bufBaseRm = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);
    const bufBulgeRm = new Float32Array(4096 * CAPSULE_STRIDE_FLOATS);

    for (const id of clinicalCase.graph.orderedNodeIds) {
      sim.contrast.nodeConcentration[id] = 0.85;
      sim.contrast.roadmapConcentrations[id] = 0.85;
    }
    sim.contrast.roadmapCaptured = true;
    const ap: CArmAngles = {
      laoRao: 0,
      cranCaud: 0,
      fovCm: 22,
      panX: 0,
      panY: 0,
      collimationX: 0,
      collimationY: 0,
    };
    const camAp = createCArmCamera(ap, 420, 360);

    sim.fluoroMode = 'dsa';
    const baseDsaRes = packAngioCapsules(clinicalCase.graph, sim, camAp, bufBaseDsa);
    sim.fluoroMode = 'roadmap';
    const baseRmRes = packAngioCapsules(clinicalCase.graph, sim, camAp, bufBaseRm);

    // Inject a localized directional wall bulge contact on a mid-tree arterial node
    const targetId = clinicalCase.graph.orderedNodeIds[Math.min(20, clinicalCase.graph.orderedNodeIds.length - 1)];
    const targetNode = clinicalCase.graph.nodes[targetId];
    const restPositions = new Float32Array(clinicalCase.graph.orderedNodeIds.length * 3);
    for (let i = 0; i < clinicalCase.graph.orderedNodeIds.length; i++) {
      const p = clinicalCase.graph.nodes[clinicalCase.graph.orderedNodeIds[i]].position;
      restPositions[i * 3] = p.x;
      restPositions[i * 3 + 1] = p.y;
      restPositions[i * 3 + 2] = p.z;
    }
    sim.deformation = {
      positions: restPositions,
      wallStrain: new Float32Array(clinicalCase.graph.orderedNodeIds.length),
      cardiacPhase: 0,
      cardiacFlowFactor: 1,
      maxShiftMm: 0.4,
      straighteningMm: 0.2,
      wasmActive: false,
      maxWallBulgeMm: 0.85,
      wallContacts: [
        {
          position: { ...targetNode.position },
          normal: { x: 1, y: 0, z: 0 },
          bulgeMm: 0.85,
          radiusOfInfluenceMm: 9.0,
          strain: 0.72,
          nodeId: targetId,
          deviceId: 'microwire',
        },
      ],
    };

    sim.fluoroMode = 'dsa';
    const bulgeDsaRes = packAngioCapsules(clinicalCase.graph, sim, camAp, bufBulgeDsa);
    expect(bulgeDsaRes.arterialCount).toBe(baseDsaRes.arterialCount);

    let expandedDsaEdges = 0;
    let shiftedDsaEdges = 0;
    for (let k = 0; k < bulgeDsaRes.arterialCount; k++) {
      const o = k * CAPSULE_STRIDE_FLOATS;
      for (let j = 0; j < CAPSULE_STRIDE_FLOATS; j++) {
        expect(Number.isFinite(bufBulgeDsa[o + j])).toBe(true);
      }
      if (bufBulgeDsa[o + 3] > bufBaseDsa[o + 3] + 0.05 || bufBulgeDsa[o + 7] > bufBaseDsa[o + 7] + 0.05) {
        expandedDsaEdges++;
      }
      if (bufBulgeDsa[o] > bufBaseDsa[o] + 0.05 || bufBulgeDsa[o + 4] > bufBaseDsa[o + 4] + 0.05) {
        shiftedDsaEdges++;
      }
    }
    expect(expandedDsaEdges).toBeGreaterThanOrEqual(2);
    expect(shiftedDsaEdges).toBeGreaterThanOrEqual(2);

    // Also verify 3D Roadmap silhouettes gently tent outward with finite coordinates
    sim.fluoroMode = 'roadmap';
    const bulgeRmRes = packAngioCapsules(clinicalCase.graph, sim, camAp, bufBulgeRm);
    expect(bulgeRmRes.roadmapCount).toBe(baseRmRes.roadmapCount);
    let expandedRmEdges = 0;
    for (let k = 0; k < bulgeRmRes.count; k++) {
      const o = k * CAPSULE_STRIDE_FLOATS;
      for (let j = 0; j < CAPSULE_STRIDE_FLOATS; j++) {
        expect(Number.isFinite(bufBulgeRm[o + j])).toBe(true);
      }
      if (bufBulgeRm[o + 11] > 0.01 && (bufBulgeRm[o + 3] > bufBaseRm[o + 3] + 0.05 || bufBulgeRm[o + 7] > bufBaseRm[o + 7] + 0.05)) {
        expandedRmEdges++;
      }
    }
    expect(expandedRmEdges).toBeGreaterThanOrEqual(2);
  });
});

describe('webglAngioRenderer — graceful fallback without WebGL2', () => {
  it('returns null in Node without throwing and reports isGpuAngioActive() === false', () => {
    const clinicalCase = buildClinicalCase('rm1');
    const sim = createInitialSimulationState(clinicalCase);
    const fakeCtx = {} as unknown as CanvasRenderingContext2D;
    const params = {
      clinicalCase,
      simState: sim,
      angles: sim.planeA,
      widthCss: 480,
      heightCss: 400,
      dpr: 1,
      motionT: 0,
      noiseOffX: 0,
      noiseOffY: 0,
    };

    expect(() => renderGpuAngioFrameToContext(params, fakeCtx)).not.toThrow();
    expect(renderGpuAngioFrameToContext(params, fakeCtx)).toBeNull();
    expect(isGpuAngioActive()).toBe(false);
    expect(() => disposeGpuAngio()).not.toThrow();
    expect(() => disposeGpuAngio()).not.toThrow();
    expect(isGpuAngioActive()).toBe(false);
  });
});
