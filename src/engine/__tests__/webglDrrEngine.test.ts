import { describe, expect, it } from 'vitest';
import {
  GPU_DRR_BONE_MU_SCALE,
  GPU_DRR_SOFT_MU_SCALE,
  bakeDrrMaterialVolume,
  cameraRayDir,
  computeDrrGain,
  computeGpuDrrExposure,
  decodeDrrMaterial,
  disposeGpuDrr,
  encodeDrrMu,
  integrateDrrBakeRay,
  isWebGlDrrActive,
  renderGpuDrrToContext,
  type DrrMaterialBake,
} from '../webglDrrEngine';
import {
  DRR_SOFT_TISSUE_MU_MAX,
  createCArmCamera,
  getDrrSamplingProfile,
  projectPoint3DTo2D,
  sampleDrrMu,
} from '../drrProjection';
import { buildClinicalCase } from '../anatomyGenerator';
import { buildRealClinicalCaseFromAssets, type RealCaseJson } from '../realCaseLoader';
import type { CArmAngles, MedicalVolume } from '../../types/simulation';

const nodeFs: { readFileSync: (p: URL, enc?: string) => any } = await import('node:fs' as string);
const nodeZlib: { gunzipSync: (b: Uint8Array) => Uint8Array } = await import('node:zlib' as string);
const REAL_DIR = new URL('../../../public/real-cases/', import.meta.url);

function loadRealVolume(caseId: string): MedicalVolume {
  const json = JSON.parse(
    nodeFs.readFileSync(new URL(`${caseId}.case.json`, REAL_DIR), 'utf8')
  ) as RealCaseJson;
  const vol = new Uint8Array(nodeZlib.gunzipSync(nodeFs.readFileSync(new URL(json.volume.volFile, REAL_DIR))));
  const mask = new Uint8Array(nodeZlib.gunzipSync(nodeFs.readFileSync(new URL(json.volume.maskFile, REAL_DIR))));
  return buildRealClinicalCaseFromAssets(json, vol, mask).volume;
}

const AP: CArmAngles = { laoRao: 0, cranCaud: 0, fovCm: 22, panX: 0, panY: 0, collimationX: 0, collimationY: 0 };
const LAT: CArmAngles = { ...AP, laoRao: 90 };

const SOFT_Q = GPU_DRR_SOFT_MU_SCALE / 510 + 1e-9;
const BONE_Q = GPU_DRR_BONE_MU_SCALE / 510 + 1e-9;

/** Deterministic LCG so the sampled voxels are reproducible. */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function checkBakeAgainstCpu(volume: MedicalVolume | null, bake: DrrMaterialBake): void {
  const profile = getDrrSamplingProfile(volume);
  const [nx, ny, nz] = bake.dims;
  const rand = rng(1234);
  let nonZero = 0;
  for (let n = 0; n < 6000; n++) {
    const x = Math.floor(rand() * nx);
    const y = Math.floor(rand() * ny);
    const z = Math.floor(rand() * nz);
    const wx = bake.boundsMin.x + x * bake.spacing[0];
    const wy = bake.boundsMin.y + y * bake.spacing[1];
    const wz = bake.boundsMin.z + z * bake.spacing[2];
    const mu = Math.max(0, sampleDrrMu(volume, profile, wx, wy, wz));
    const i = (x + y * nx + z * nx * ny) * 2;
    const dec = decodeDrrMaterial(bake.data[i], bake.data[i + 1]);
    const softRef = Math.min(mu, DRR_SOFT_TISSUE_MU_MAX);
    const boneRef = Math.min(mu - softRef, GPU_DRR_BONE_MU_SCALE);
    expect(Math.abs(dec.soft - softRef)).toBeLessThanOrEqual(SOFT_Q);
    expect(Math.abs(dec.bone - boneRef)).toBeLessThanOrEqual(BONE_Q);
    if (mu > 0) nonZero++;
  }
  expect(nonZero).toBeGreaterThan(300);
}

/** Direct CPU integration of sampleDrrMu along the exact GPU ray (fine steps, midpoint rule). */
function cpuLineIntegral(volume: MedicalVolume | null, angles: CArmAngles, cx: number, cy: number): number {
  const profile = getDrrSamplingProfile(volume);
  const cam = createCArmCamera(angles, 256, 256);
  const d = cameraRayDir(cam, cx, cy);
  const o = cam.sourcePos;
  // slab test
  let t0 = 0;
  let t1 = 1e9;
  const oa = [o.x, o.y, o.z];
  const da = [d.x, d.y, d.z];
  const mn = [profile.boundsMin.x, profile.boundsMin.y, profile.boundsMin.z];
  const mx = [profile.boundsMax.x, profile.boundsMax.y, profile.boundsMax.z];
  for (let i = 0; i < 3; i++) {
    if (Math.abs(da[i]) < 1e-9) continue;
    let a = (mn[i] - oa[i]) / da[i];
    let b = (mx[i] - oa[i]) / da[i];
    if (a > b) [a, b] = [b, a];
    t0 = Math.max(t0, a);
    t1 = Math.min(t1, b);
  }
  if (t1 <= t0) return 0;
  const n = Math.ceil((t1 - t0) / 0.5);
  const dt = (t1 - t0) / n;
  let L = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + (i + 0.5) * dt;
    L += Math.max(0, sampleDrrMu(volume, profile, o.x + d.x * t, o.y + d.y * t, o.z + d.z * t)) * dt;
  }
  return L;
}

function checkLineIntegrals(volume: MedicalVolume | null, bake: DrrMaterialBake, angles: CArmAngles): void {
  const cam = createCArmCamera(angles, 256, 256);
  let compared = 0;
  let within = 0;
  let sumAbs = 0;
  let sumRef = 0;
  let worst = 0;
  for (let j = 1; j < 16; j++) {
    for (let i = 1; i < 16; i++) {
      const cx = i * 16;
      const cy = j * 16;
      const ref = cpuLineIntegral(volume, angles, cx, cy);
      const L = integrateDrrBakeRay(bake, cam, cx, cy, 0.75);
      const got = L.soft + L.bone;
      if (ref > 0.05) {
        compared++;
        const err = Math.abs(got - ref);
        if (err < Math.max(0.08 * ref, 0.02)) within++;
        worst = Math.max(worst, err / ref);
        sumAbs += err;
        sumRef += ref;
      }
    }
  }
  console.log(
    `[gpu-drr] line integrals ${angles.laoRao}/${angles.cranCaud}: ${compared} rays, ${((100 * within) / compared).toFixed(1)}% within 8%, mean abs err ${((100 * sumAbs) / sumRef).toFixed(2)}%, worst ${(100 * worst).toFixed(0)}%`
  );
  expect(compared).toBeGreaterThan(40);
  // Trilinear reconstruction of ~1.25–1.55 mm nodes vs the exact model: only rays grazing hard-edged
  // analytic boxes (mandibular ramus, vertebral end-plates) deviate (< 1 voxel edge shift).
  expect(within / compared).toBeGreaterThan(0.85);
  // aggregate image-level agreement
  expect(sumAbs / sumRef).toBeLessThan(0.035);
}

describe('webglDrrEngine — graceful fallback without WebGL2', () => {
  it('returns null in Node (no WebGL2) and never throws', () => {
    const fakeCtx = {} as unknown as CanvasRenderingContext2D;
    expect(() => renderGpuDrrToContext(null, AP, 256, 256, fakeCtx)).not.toThrow();
    expect(renderGpuDrrToContext(null, AP, 256, 256, fakeCtx)).toBeNull();
    expect(renderGpuDrrToContext(null, AP, 0, 0, fakeCtx)).toBeNull();
    expect(isWebGlDrrActive()).toBe(false);
    expect(() => disposeGpuDrr()).not.toThrow();
    expect(() => disposeGpuDrr()).not.toThrow();
    expect(isWebGlDrrActive()).toBe(false);
  });
});

describe('webglDrrEngine — RG8 dual-material bake matches sampleDrrMu', () => {
  it('split/encode math round-trips the CPU attenuation model', () => {
    for (const mu of [0, 0.0005, 0.0022, 0.0024, 0.0031, 0.012, 0.03, 0.044]) {
      const [r, g] = encodeDrrMu(mu);
      const d = decodeDrrMaterial(r, g);
      const soft = Math.min(mu, DRR_SOFT_TISSUE_MU_MAX);
      expect(Math.abs(d.soft - soft)).toBeLessThanOrEqual(SOFT_Q);
      expect(Math.abs(d.bone - (mu - soft))).toBeLessThanOrEqual(BONE_Q);
    }
    expect(encodeDrrMu(-0.01)).toEqual([0, 0]);
    expect(encodeDrrMu(1)[1]).toBe(255);
  });

  it('analytical skull (no volume): voxels, line integrals, budget', () => {
    const bake = bakeDrrMaterialVolume(null);
    console.log(`[gpu-drr] analytic bake ${bake.dims.join('x')} sp=${bake.spacing.map((s) => s.toFixed(2)).join('/')} ${(bake.data.length / 1048576).toFixed(1)} MB in ${bake.bakeMs.toFixed(0)} ms, boneClamp=${(bake.boneClampFraction * 100).toFixed(3)}%`);
    expect(bake.data.length).toBeLessThan(12 * 1048576);
    expect(Math.max(...bake.dims)).toBeLessThanOrEqual(256);
    expect(bake.dims[0] * bake.dims[1] * bake.dims[2]).toBeLessThanOrEqual(192 ** 3);
    expect(bake.boneClampFraction).toBeLessThan(0.001);
    checkBakeAgainstCpu(null, bake);
    checkLineIntegrals(null, bake, AP);
    checkLineIntegrals(null, bake, { ...LAT, cranCaud: 12 });
  });

  it('synthetic CTA case volume', () => {
    const volume = buildClinicalCase('rm1').volume;
    const bake = bakeDrrMaterialVolume(volume);
    console.log(`[gpu-drr] synthetic '${volume.id}' bake ${bake.dims.join('x')} in ${bake.bakeMs.toFixed(0)} ms, boneClamp=${(bake.boneClampFraction * 100).toFixed(3)}%`);
    expect(bake.boneClampFraction).toBeLessThan(0.001);
    checkBakeAgainstCpu(volume, bake);
    checkLineIntegrals(volume, bake, AP);
    checkLineIntegrals(volume, bake, LAT);
  });

  it('real TopCoW CTA (topcow_ct_004) incl. vessel-mask stripping + feather', () => {
    const volume = loadRealVolume('topcow_ct_004');
    expect(getDrrSamplingProfile(volume).kind).toBe('realCTA');
    const bake = bakeDrrMaterialVolume(volume);
    console.log(`[gpu-drr] real CTA bake ${bake.dims.join('x')} sp=${bake.spacing.map((s) => s.toFixed(2)).join('/')} in ${bake.bakeMs.toFixed(0)} ms, boneClamp=${(bake.boneClampFraction * 100).toFixed(3)}%`);
    expect(bake.boneClampFraction).toBeLessThan(0.001);
    checkBakeAgainstCpu(volume, bake);
    checkLineIntegrals(volume, bake, AP);
    checkLineIntegrals(volume, bake, LAT);
  });

  it('real TOF-MRA (topcow_mr_008) blends MR tissue + analytical skull', () => {
    const volume = loadRealVolume('topcow_mr_008');
    expect(getDrrSamplingProfile(volume).kind).toBe('realMRA');
    const bake = bakeDrrMaterialVolume(volume);
    checkBakeAgainstCpu(volume, bake);
    checkLineIntegrals(volume, bake, AP);
  });
});

describe('webglDrrEngine — AEC and geometry', () => {
  it('AEC raises kVp/mA for lateral vs AP and keeps transmission sane', () => {
    for (const volume of [null, loadRealVolume('topcow_ct_004')]) {
      const bake = bakeDrrMaterialVolume(volume);
      const camAp = createCArmCamera(AP, 256, 256);
      const camLat = createCArmCamera(LAT, 256, 256);
      const gain = computeDrrGain(bake, camAp);
      const ap = computeGpuDrrExposure(bake, camAp, gain);
      const lat = computeGpuDrrExposure(bake, camLat, gain);
      console.log(`[gpu-drr] AEC ${volume ? 'realCTA' : 'analytic'} gain=${gain.toFixed(3)} AP ${ap.kVp.toFixed(1)}kVp ${ap.mA.toFixed(2)}mA Teq=${ap.teqMm.toFixed(0)} T=${ap.meanTransmission.toFixed(3)} | LAT ${lat.kVp.toFixed(1)}kVp ${lat.mA.toFixed(2)}mA Teq=${lat.teqMm.toFixed(0)} T=${lat.meanTransmission.toFixed(3)}`);
      expect(lat.kVp).toBeGreaterThan(ap.kVp);
      expect(lat.mA).toBeGreaterThan(ap.mA);
      for (const e of [ap, lat]) {
        expect(e.kVp).toBeGreaterThanOrEqual(70);
        expect(e.kVp).toBeLessThanOrEqual(92);
        expect(e.meanTransmission).toBeGreaterThan(0.1);
        expect(e.meanTransmission).toBeLessThan(0.95);
      }
    }
  });

  it('GPU ray for a canvas point passes through every 3D point projectPoint3DTo2D maps there', () => {
    const angles: CArmAngles = { laoRao: 33, cranCaud: -17, fovCm: 16, panX: 12, panY: -7, collimationX: 0, collimationY: 0 };
    const cam = createCArmCamera(angles, 640, 480);
    for (const p of [
      { x: 0, y: 0, z: 0 },
      { x: 40, y: -30, z: 25 },
      { x: -55, y: 20, z: -60 },
    ]) {
      const pr = projectPoint3DTo2D(p, cam);
      const d = cameraRayDir(cam, pr.x, pr.y);
      const v = { x: p.x - cam.sourcePos.x, y: p.y - cam.sourcePos.y, z: p.z - cam.sourcePos.z };
      const len = Math.hypot(v.x, v.y, v.z);
      const dot = (v.x * d.x + v.y * d.y + v.z * d.z) / len;
      // perpendicular miss distance in mm
      expect(len * Math.sqrt(Math.max(0, 1 - dot * dot))).toBeLessThan(1e-3);
    }
  });
});
