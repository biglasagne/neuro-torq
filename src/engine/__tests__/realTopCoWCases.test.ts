import { describe, expect, it } from 'vitest';
import {
  REAL_CASE_SUMMARIES,
  buildRealClinicalCaseFromAssets,
  type RealCaseJson,
} from '../realCaseLoader';
import { buildVenousSinusAtlas, getDescendants } from '../anatomyGenerator';
import { toCranialVault } from '../realCaseLoader';
import { parseNiftiBuffer } from '../volumeParser';
import { stepSimulationPhysics } from '../catheterPhysics';
import { stepAutopilotThrombectomy } from '../thrombectomyEngine';
import { createInitialSimulationState } from '../metricsEngine';
import type { ClinicalCase, MedicalVolume, SimulationState, Vec3 } from '../../types/simulation';

// Node built-ins loaded dynamically (the browser tsconfig ships no @types/node).
const nodeFs: { readFileSync: (p: URL, enc?: string) => any } = await import('node:fs' as string);
const nodeZlib: { gunzipSync: (b: Uint8Array) => Uint8Array } = await import('node:zlib' as string);
const readFileSync = nodeFs.readFileSync;
const gunzipSync = nodeZlib.gunzipSync;

const REAL_DIR = new URL('../../../public/real-cases/', import.meta.url);
const resolve = (_dir: URL, file: string) => new URL(file, REAL_DIR);

function loadRealCaseFromDisk(caseId: string): ClinicalCase {
  const json = JSON.parse(readFileSync(resolve(REAL_DIR, `${caseId}.case.json`), 'utf8')) as RealCaseJson;
  const vol = new Uint8Array(gunzipSync(readFileSync(resolve(REAL_DIR, json.volume.volFile))));
  const mask = new Uint8Array(gunzipSync(readFileSync(resolve(REAL_DIR, json.volume.maskFile))));
  return buildRealClinicalCaseFromAssets(json, vol, mask);
}

const caseCache = new Map<string, ClinicalCase>();
function getRealCase(caseId: string): ClinicalCase {
  let c = caseCache.get(caseId);
  if (!c) {
    c = loadRealCaseFromDisk(caseId);
    caseCache.set(caseId, c);
  }
  return c;
}

function voxelIndexAt(volume: MedicalVolume, p: Vec3): [number, number, number] {
  return [
    Math.round((p.x - volume.origin.x) / volume.spacing[0]),
    Math.round((p.y - volume.origin.y) / volume.spacing[1]),
    Math.round((p.z - volume.origin.z) / volume.spacing[2]),
  ];
}

/** Max mask label within a 3×3×3 neighbourhood of a world point (0 if outside the grid). */
function maskNear(volume: MedicalVolume, p: Vec3): number {
  const [nx, ny, nz] = volume.dims;
  const [ix, iy, iz] = voxelIndexAt(volume, p);
  let best = 0;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const x = ix + dx;
        const y = iy + dy;
        const z = iz + dz;
        if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
        best = Math.max(best, volume.segmentationMask![x + y * nx + z * nx * ny]);
      }
    }
  }
  return best;
}

function meanOf(values: number[]): number {
  return values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);
}

function runAutopilot(clinicalCase: ClinicalCase, maxSteps = 1600, dtSec = 0.05) {
  let state: SimulationState = { ...createInitialSimulationState(clinicalCase), autopilotActive: true };
  let done = false;
  let steps = 0;
  for (; steps < maxSteps; steps++) {
    const auto = stepAutopilotThrombectomy(state, clinicalCase.graph, dtSec);
    if (auto.statePatch) state = { ...state, ...auto.statePatch };
    state = stepSimulationPhysics(state, clinicalCase.graph, dtSec, auto.inputs);
    if (auto.done) {
      done = true;
      break;
    }
  }
  return { state, done, steps };
}

describe('Real TopCoW 2024 clinical cases (public/real-cases)', () => {
  it('exposes 3 real case summaries matching the generated assets', () => {
    expect(REAL_CASE_SUMMARIES.map((s) => s.id)).toEqual(['topcow_mr_008', 'topcow_ct_004', 'topcow_ct_003']);
    for (const s of REAL_CASE_SUMMARIES) {
      const c = getRealCase(s.id);
      expect(c.id).toBe(s.id);
      expect(c.modality).toBe(s.modality);
      expect(c.isRealData).toBe(true);
      expect(c.volume.isRealScan).toBe(true);
      expect(c.datasetLicense).toBe('CC BY-NC-SA 4.0');
      expect(c.datasetUrl).toContain('topcow24');
    }
  });

  for (const summary of REAL_CASE_SUMMARIES) {
    const id = summary.id;

    it(`${id}: volume + 13-class mask are aligned on the same LPS grid`, () => {
      const c = getRealCase(id);
      const v = c.volume;
      const [nx, ny, nz] = v.dims;
      expect(v.data.length).toBe(nx * ny * nz);
      expect(v.segmentationMask).toBeDefined();
      expect(v.segmentationMask!.length).toBe(nx * ny * nz);
      expect(Math.max(nx, ny, nz)).toBeLessThanOrEqual(176);
      expect(Math.max(nx, ny, nz)).toBeGreaterThanOrEqual(150); // v2 high-res (~1.0–1.15 mm) grid
      expect(v.spacing[0]).toBeLessThanOrEqual(1.2);
      expect(v.originalDims).toBeDefined();
      expect(v.originalSpacing![0]).toBeLessThan(0.55);

      // Mask labels present
      const present = new Set<number>();
      for (let i = 0; i < v.segmentationMask!.length; i++) present.add(v.segmentationMask![i]);
      for (const lab of [1, 2, 3, 4, 5, 6, 7, 11, 12]) expect(present.has(lab)).toBe(true);

      // LPS orientation from the mask itself: R-MCA (5) left of image centre in -X, L-MCA (7) in +X,
      // ACAs (11/12) anterior (-Y) to BA (1), MCA superior to ICA.
      const sums: Record<number, { x: number; y: number; z: number; n: number }> = {};
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          for (let x = 0; x < nx; x++) {
            const lab = v.segmentationMask![x + y * nx + z * nx * ny];
            if (!lab) continue;
            const s = (sums[lab] ??= { x: 0, y: 0, z: 0, n: 0 });
            s.x += v.origin.x + x * v.spacing[0];
            s.y += v.origin.y + y * v.spacing[1];
            s.z += v.origin.z + z * v.spacing[2];
            s.n += 1;
          }
        }
      }
      const mean = (lab: number) => ({ x: sums[lab].x / sums[lab].n, y: sums[lab].y / sums[lab].n, z: sums[lab].z / sums[lab].n });
      expect(mean(4).x).toBeLessThan(0);
      expect(mean(5).x).toBeLessThan(0);
      expect(mean(6).x).toBeGreaterThan(0);
      expect(mean(7).x).toBeGreaterThan(0);
      expect(mean(11).y).toBeLessThan(mean(1).y);
      expect(mean(12).y).toBeLessThan(mean(1).y);
      expect(mean(5).z).toBeGreaterThan(mean(4).z);
      expect(mean(2).z).toBeGreaterThan(mean(1).z);

      // Volume is bright inside the expert vessel mask (contrast CTA / TOF inflow signal)
      const inside: number[] = [];
      const outside: number[] = [];
      for (let i = 0; i < v.data.length; i += 7) {
        if (v.segmentationMask![i]) inside.push(v.data[i]);
        else if (v.modality === 'CTA' ? v.data[i] > -100 && v.data[i] < 200 : v.data[i] > 0) outside.push(v.data[i]);
      }
      for (let i = 0; i < v.data.length; i++) if (v.segmentationMask![i]) inside.push(v.data[i]);
      expect(meanOf(inside)).toBeGreaterThan(meanOf(outside) + 40);
      if (v.modality === 'CTA') {
        expect(v.minVal).toBeLessThanOrEqual(-900);
        expect(v.maxVal).toBeGreaterThan(1000);
      }
    });

    it(`${id}: real centerline graph is a single rooted tree, LPS-correct and aligned with the mask`, () => {
      const c = getRealCase(id);
      const g = c.graph;
      const ids = Object.keys(g.nodes);
      expect(ids.length).toBeGreaterThan(150);
      expect(g.orderedNodeIds.length).toBe(ids.length);
      expect(g.nodes[g.rootNodeId].parentId).toBeNull();
      for (const nid of g.orderedNodeIds) {
        const n = g.nodes[nid];
        if (n.parentId) {
          expect(g.nodes[n.parentId].childrenIds).toContain(nid);
          expect(n.arcLengthFromRoot).toBeGreaterThan(g.nodes[n.parentId].arcLengthFromRoot);
        }
        expect(Number.isFinite(n.position.x + n.position.y + n.position.z)).toBe(true);
        expect(Math.hypot(n.tangent.x, n.tangent.y, n.tangent.z)).toBeCloseTo(1, 2);
      }

      const nodesNamed = (prefix: string) => Object.values(g.nodes).filter((n) => n.segmentName.startsWith(prefix));
      expect(meanOf(nodesNamed('R-MCA').map((n) => n.position.x))).toBeLessThan(0);
      expect(meanOf(nodesNamed('L-MCA').map((n) => n.position.x))).toBeGreaterThan(0);
      const baY = meanOf(nodesNamed('Basilar').map((n) => n.position.y));
      expect(meanOf(nodesNamed('R-ACA').map((n) => n.position.y))).toBeLessThan(baY);
      expect(meanOf(nodesNamed('L-ACA').map((n) => n.position.y))).toBeLessThan(baY);
      expect(nodesNamed('R-MCA M1').length).toBeGreaterThan(2);
      expect(nodesNamed('L-MCA M1').length).toBeGreaterThan(2);

      // Anatomical Aortic Arch + Brachiocephalic + Bilateral ECA + Bilateral VA + Lush Cortical Fans
      expect(g.nodes[g.rootNodeId].segmentName).toContain('Aorta');
      const allNodes = Object.values(g.nodes);
      expect(allNodes.some((n) => n.segmentName.includes('Brachiocephalic'))).toBe(true);
      expect(allNodes.some((n) => n.territory === 'right_eca')).toBe(true);
      expect(allNodes.some((n) => n.territory === 'left_eca')).toBe(true);
      expect(allNodes.some((n) => n.segmentName.includes('R-Vertebral'))).toBe(true);
      expect(allNodes.some((n) => n.segmentName.includes('L-Vertebral'))).toBe(true);
      expect(allNodes.some((n) => n.segmentName.includes('Ophthalmic'))).toBe(true);
      expect(allNodes.filter((n) => n.segmentName.includes('R-MCA M4')).length).toBeGreaterThanOrEqual(14);
      expect(allNodes.filter((n) => n.segmentName.includes('L-MCA M4')).length).toBeGreaterThanOrEqual(14);
      expect(allNodes.filter((n) => n.segmentName.includes('ACA')).length).toBeGreaterThanOrEqual(40);
      expect(allNodes.filter((n) => n.segmentName.includes('PCA P3')).length).toBeGreaterThanOrEqual(16);

      // Proximal cervical runway for BGC / aspiration
      const minZ = Math.min(...allNodes.map((n) => n.position.z));
      expect(minZ).toBeLessThan(-145);
      const access = g.nodes[g.recommendedAccessNodeId];
      expect(access.radius).toBeGreaterThanOrEqual(1.8);

      // Clot + lush downstream target territory (all distal cortical candelabra branches tagged)
      const clot = g.nodes[c.initialClotNodeId];
      expect(clot).toBeDefined();
      expect(getDescendants(g, g.recommendedAccessNodeId)).toContain(c.initialClotNodeId);
      const targets = allNodes.filter((n) => n.isTargetTerritory);
      expect(targets.length).toBeGreaterThanOrEqual(80);
      if (id === 'topcow_ct_004') {
        expect(clot.segmentName).toMatch(/^R-MCA M1/);
        expect(targets.some((n) => n.segmentName.includes('R-MCA M4'))).toBe(true);
      } else if (id === 'topcow_mr_008') {
        expect(clot.segmentName).toMatch(/^L-MCA M1/);
        expect(targets.some((n) => n.segmentName.includes('L-MCA M4'))).toBe(true);
      } else {
        expect(clot.segmentName).toMatch(/^Basilar/);
        expect(targets.some((n) => n.segmentName.startsWith('R-PCA P3'))).toBe(true);
        expect(targets.some((n) => n.segmentName.startsWith('L-PCA P3'))).toBe(true);
      }

      // Real (non-synthetic) intracranial nodes sit inside the expert vessel mask
      const intracranial = Object.values(g.nodes).filter((n) =>
        /(ICA Supraclinoid|ICA Terminus|MCA M1|ACA A1|PCA P1|Basilar)/.test(n.segmentName)
      );
      expect(intracranial.length).toBeGreaterThan(20);
      const hits = intracranial.filter((n) => maskNear(c.volume, n.position) > 0).length;
      expect(hits / intracranial.length).toBeGreaterThan(0.85);
    });

    it(`${id}: patient-fitted cerebral venous sinus atlas is serialized and anatomically arranged`, () => {
      const c = getRealCase(id);
      const json = JSON.parse(readFileSync(resolve(REAL_DIR, `${id}.case.json`), 'utf8')) as RealCaseJson;
      const vs = c.graph.venousSinuses ?? [];
      const ids = vs.map((p) => p.id);
      for (const want of [
        'sss', 'iss', 'straight_sinus', 'galen',
        'deep_icv_r', 'deep_icv_l', 'deep_rosenthal_r', 'deep_rosenthal_l',
        'transverse_r', 'transverse_l', 'sigmoid_r', 'sigmoid_l', 'ijv_r', 'ijv_l',
        'cort_front_r', 'cort_front_l', 'cort_precentral_r', 'cort_precentral_l',
        'trolard_r', 'trolard_l', 'cort_rolandic_r', 'cort_rolandic_l',
        'cort_parietal_r', 'cort_parietal_l', 'cort_occip_r', 'cort_occip_l',
        'sylvian_sup_r', 'sylvian_sup_l', 'sylvian_inf_r', 'sylvian_inf_l',
        'labbe_r', 'labbe_l', 'cort_temp_r', 'cort_temp_l',
      ]) {
        expect(ids).toContain(want);
      }
      expect(vs.length).toBe(34);
      for (const p of vs) {
        expect(p.points.length).toBe(p.radii.length);
        expect(p.points.length).toBeGreaterThanOrEqual(3);
      }
      // Python serialization == shared TypeScript atlas for the same fitted vault (single source of geometry)
      const vault = toCranialVault(json.graph.cranialVault!);
      const ts = buildVenousSinusAtlas(vault);
      for (const tp of ts) {
        const sp = vs.find((p) => p.id === tp.id)!;
        expect(Math.abs(sp.points.length - tp.points.length)).toBeLessThanOrEqual(1);
        const n = Math.min(sp.points.length, tp.points.length);
        for (let i = 0; i < n - 1; i++) {
          const a = sp.points[i];
          const b = tp.points[i];
          expect(Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)).toBeLessThan(0.6);
        }
      }
      const byId = (k: string) => vs.find((p) => p.id === k)!;
      const sss = byId('sss');
      const vertexZ = Math.max(...sss.points.map((p) => p.z));
      const torcula = sss.points[sss.points.length - 1];
      expect(Math.max(...sss.points.map((p) => Math.abs(p.x - vault.center.x)))).toBeLessThan(2.5); // gentle midline undulation
      expect(sss.points[0].y).toBeLessThan(vault.center.y - 40); // frontal origin anterior
      expect(torcula.y).toBeGreaterThan(vault.center.y + 50); // torcula posterior
      expect(vertexZ).toBeGreaterThan(torcula.z + 40); // arches over the vertex
      expect(meanOf(byId('transverse_r').points.map((p) => p.x))).toBeLessThan(vault.center.x);
      expect(meanOf(byId('transverse_l').points.map((p) => p.x))).toBeGreaterThan(vault.center.x);
      const ijvR = byId('ijv_r').points;
      const jugEnd = ijvR[ijvR.length - 1];
      expect(jugEnd.z).toBeLessThan(torcula.z - 55); // descends via sigmoid + jugular bulb into IJV
      expect(Math.max(...sss.radii)).toBeGreaterThan(3.5);
      expect(Math.min(...byId('cort_front_r').radii)).toBeLessThanOrEqual(0.5);
      expect(Math.max(...byId('trolard_r').radii)).toBeLessThan(2.0);
    });

    it(`${id}: full live Auto-Thrombectomy reaches mTICI 3 with no stuck devices`, () => {
      const c = getRealCase(id);
      const { state, done } = runAutopilot(c);
      expect(done, `autopilot stalled in phase "${state.autopilotPhase}"`).toBe(true);
      expect(state.thrombus.status).toBe('extracted');
      expect(state.metrics.mticiGrade).toBe('3');
      expect(state.coaxial.devices.microwire.buckling).toBe(false);
    });
  }

  it('sample_topcow_ct_004.nii.gz parses through the live browser NIfTI importer', async () => {
    const gz = readFileSync(resolve(REAL_DIR, 'sample_topcow_ct_004.nii.gz'));
    const raw = gunzipSync(gz);
    const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
    const vol = await parseNiftiBuffer(buf, 'sample_topcow_ct_004.nii.gz');
    const ref = getRealCase('topcow_ct_004').volume;
    expect(vol.modality).toBe('CTA');
    // The live importer may gently downsample (>128 voxels/axis); physical field of view must be preserved.
    for (let a = 0; a < 3; a++) {
      expect(Math.abs(vol.dims[a] * vol.spacing[a] - ref.dims[a] * ref.spacing[a])).toBeLessThan(2 * vol.spacing[a] + 0.5);
    }
    expect(vol.minVal).toBe(-1024);
    expect(vol.maxVal).toBeGreaterThan(1000);
  });
});
