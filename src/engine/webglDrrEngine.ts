import type { CArmAngles, MedicalVolume, Vec3 } from '../types/simulation';
import {
  createCArmCamera,
  getDrrSamplingProfile,
  sampleDrrMu,
  DRR_SOFT_TISSUE_MU_MAX,
  type CArmProjectionCamera,
  type DrrSamplingProfile,
} from './drrProjection';

/**
 * NeuroVIST WebGL2 GPU X-ray DRR engine (native skull radiograph).
 *
 * Pipeline (one shared offscreen WebGL2 context for both C-arm planes):
 *   0. Bake (once per volume): the CPU attenuation model `sampleDrrMu` is sampled on a regular
 *      grid covering `getDrrSamplingProfile(volume).boundsMin..boundsMax` (≈1.25–1.6 mm isotropic spacing,
 *      ≤256 per axis, ≤5.5 M voxels ≈ 176³) and split into a dual-material RG8 `sampler3D`:
 *         soft = min(μ, DRR_SOFT_TISSUE_MU_MAX)      R byte = soft / GPU_DRR_SOFT_MU_SCALE · 255
 *         bone = μ − soft                            G byte = bone / GPU_DRR_BONE_MU_SCALE · 255
 *      (μ in the CPU model's 1/mm units; core-WebGL2 LINEAR filtering on RG8, no float extensions.)
 *      An 8³-brick R8 occupancy grid (dilated by one brick) drives empty-space skipping and a
 *      64×64 R2 low-discrepancy (blue-noise-like) texture jitters the ray start.
 *   1. Ray pass: exact per-pixel perspective rays from `createCArmCamera(angles, w, h)`;
 *      accumulates (L_soft, L_bone) and evaluates a 6-bin polychromatic Beer-Lambert detector
 *      (31/38/47/56/66/80 keV, kVp-interpolated weights) -> primary transmission.
 *   2. Quarter-res scatter: 64² downsample + 9×9 Gaussian (Compton veil σ≈26 mm, glare σ≈10 mm).
 *   3. Compositor: scatter/glare mix, GSDF-like S-curve blended with the CPU tone curve, CPU-equivalent
 *      unsharp mask, vignette and phosphor tint -> RGBA8 drawn into the caller's 2D context.
 *
 * Physical-length conversion of the CPU μ units (documented scales):
 *   L_soft[mm water-eq]   = ∫ soft ds / SOFT_EQ_MU       (SOFT_EQ_MU = 0.0022 /mm ≙ brain/water)
 *   L_bone[mm cortical]   = ∫ bone ds / BONE_EQ_MU       (BONE_EQ_MU = 0.0022·μ_bone/μ_soft @56 keV)
 * so at 56 keV the polychromatic optical depth is exactly proportional to the CPU line integral;
 * a per-kVp scale `dScale` then re-anchors 150 mm of soft tissue to the CPU Beer-Lambert gain, which
 * keeps the overall brightness range identical to the CPU path while bone/beam-hardening contrast
 * follows the spectrum (harder, lower-contrast lateral views at higher AEC kVp).
 */

export interface GpuDrrResult {
  kVp: number;
  mA: number;
  meanTransmission: number;
  gpuMs: number;
}

export const GPU_DRR_LS_MAX_MM = 200;
export const GPU_DRR_LB_MAX_MM = 120;

export interface GpuSkullPrimaryHandle {
  gl: WebGL2RenderingContext;
  canvas: OffscreenCanvas | HTMLCanvasElement;
  floatRT: boolean;
  software: boolean;
  primTex: WebGLTexture;
  scatTex: WebGLTexture;
  rw: number;
  rh: number;
  exposure: GpuDrrExposure;
  lsMaxMm: number;
  lbMaxMm: number;
  cacheHit: boolean;
}

// ============================================================================
// Constants (material encoding, spectrum, exposure)
// ============================================================================

/** R channel full-scale: soft-tissue μ (1/mm, CPU model units) represented by byte 255. */
export const GPU_DRR_SOFT_MU_SCALE = DRR_SOFT_TISSUE_MU_MAX;
/** G channel full-scale: bone excess μ (1/mm, CPU model units) represented by byte 255. */
export const GPU_DRR_BONE_MU_SCALE = 0.045;

const SOFT_EQ_MU = 0.0022;
const BONE_EQ_MU = SOFT_EQ_MU * (0.068 / 0.0225);
const SOFT_REF_MM = 150;
/**
 * Spectral path compression κ: the CPU model's bone is ~3× denser than physical cortical bone, so
 * evaluating the 6-bin spectrum on the raw equivalent lengths would over-harden dense rays
 * (CPU density 2.1 -> 1.6). Scaling physical lengths by κ keeps realistic but mild beam hardening.
 */
const SPECTRAL_KAPPA = 0.3;


const MU_SOFT = [0.0385, 0.0301, 0.025, 0.0225, 0.0207, 0.0193];
const MU_BONE = [0.238, 0.146, 0.092, 0.068, 0.053, 0.0428];
const W70 = [0.015, 0.145, 0.34, 0.31, 0.155, 0.035];
const W80 = [0.012, 0.118, 0.255, 0.285, 0.215, 0.115];
const W90 = [0.015, 0.105, 0.2, 0.24, 0.24, 0.2];

/**
 * Bone-length compensation K_BONE (solved once): at the 70 kVp reference spectrum a dense ray
 * (CPU ∫soft = 0.33, ∫bone = 1.2 μ·mm) reproduces the CPU optical depth exactly, so bone contrast
 * equals the CPU path at the AP/70 kVp operating point and falls off only through genuine spectral
 * hardening when AEC raises kVp (steep obliques / lateral).
 */
const K_BONE = (() => {
  const w = spectralWeights(70);
  const softRef = 0.33;
  const boneRef = 1.2;
  const ls = (SPECTRAL_KAPPA * softRef) / SOFT_EQ_MU;
  const lb0 = (SPECTRAL_KAPPA * boneRef) / BONE_EQ_MU;
  const dScale70 = (SOFT_EQ_MU * SOFT_REF_MM) / polychromaticDensity(SOFT_REF_MM * SPECTRAL_KAPPA, 0, w);
  const target = softRef + boneRef;
  let lo = 0.5;
  let hi = 4;
  for (let i = 0; i < 48; i++) {
    const mid = 0.5 * (lo + hi);
    if (dScale70 * polychromaticDensity(ls, lb0 * mid, w) < target) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
})();

const BAKE_TARGET_SPACING_MM = 1.25;
const BAKE_MAX_AXIS = 256; // WebGL2 guarantees MAX_3D_TEXTURE_SIZE >= 256
const BAKE_MAX_VOXELS = 5_500_000;
const BRICK = 8;
const MAX_RAY_RES = 448;
const MAX_RAY_RES_SOFTWARE = 288;
const MAX_OUT_RES = 1024;
const SCATTER_RES = 64;
const FRAME_CACHE_MAX = 10;
const BAKE_CACHE_MAX = 2;

// ============================================================================
// Volume bake (pure JS, Node-testable)
// ============================================================================

export interface DrrMaterialBake {
  key: string;
  profile: DrrSamplingProfile;
  dims: [number, number, number];
  spacing: [number, number, number];
  boundsMin: Vec3;
  boundsMax: Vec3;
  /** Interleaved RG8: R = soft byte, G = bone byte, idx = 2*(x + y*nx + z*nx*ny) */
  data: Uint8Array;
  occDims: [number, number, number];
  /** R8 occupancy per 8³ brick (0 or 255), dilated by one brick */
  occupancy: Uint8Array;
  /** Fraction of voxels whose bone μ exceeded GPU_DRR_BONE_MU_SCALE (clamped) */
  boneClampFraction: number;
  bakeMs: number;
}

export function getDrrBakeKey(volume: MedicalVolume | null): string {
  if (!volume) return 'none';
  return `${volume.id}|${volume.dims.join('x')}|${volume.data.length}|${volume.isRealScan ? 1 : 0}`;
}

/** Choose the bake grid (node-aligned: node i sits at boundsMin + i*spacing, last node at boundsMax). */
export function planDrrBakeGrid(profile: DrrSamplingProfile): {
  dims: [number, number, number];
  spacing: [number, number, number];
} {
  const ext = [
    Math.max(1, profile.boundsMax.x - profile.boundsMin.x),
    Math.max(1, profile.boundsMax.y - profile.boundsMin.y),
    Math.max(1, profile.boundsMax.z - profile.boundsMin.z),
  ];
  let sp = BAKE_TARGET_SPACING_MM;
  let dims: [number, number, number] = [2, 2, 2];
  for (let iter = 0; iter < 64; iter++) {
    dims = ext.map((e) => Math.min(BAKE_MAX_AXIS, Math.max(8, Math.ceil(e / sp) + 1))) as [
      number,
      number,
      number,
    ];
    if (dims[0] * dims[1] * dims[2] <= BAKE_MAX_VOXELS) break;
    sp *= 1.05;
  }
  const spacing = ext.map((e, i) => e / (dims[i] - 1)) as [number, number, number];
  return { dims, spacing };
}

/** Split a CPU μ into the (R, G) byte pair stored in the 3D texture. */
export function encodeDrrMu(mu: number): [number, number] {
  const m = mu > 0 ? mu : 0;
  const soft = m < DRR_SOFT_TISSUE_MU_MAX ? m : DRR_SOFT_TISSUE_MU_MAX;
  const bone = m - soft;
  let r = Math.round((soft / GPU_DRR_SOFT_MU_SCALE) * 255);
  let g = Math.round((bone / GPU_DRR_BONE_MU_SCALE) * 255);
  if (r > 255) r = 255;
  if (g > 255) g = 255;
  return [r, g];
}

/** Inverse of encodeDrrMu: CPU μ (1/mm) for soft and bone. */
export function decodeDrrMaterial(r: number, g: number): { soft: number; bone: number } {
  return {
    soft: (r / 255) * GPU_DRR_SOFT_MU_SCALE,
    bone: (g / 255) * GPU_DRR_BONE_MU_SCALE,
  };
}

export function bakeDrrMaterialVolume(volume: MedicalVolume | null): DrrMaterialBake {
  const t0 = nowMs();
  const profile = getDrrSamplingProfile(volume);
  const { dims, spacing } = planDrrBakeGrid(profile);
  const [nx, ny, nz] = dims;
  const data = new Uint8Array(nx * ny * nz * 2);
  const scratch = { val: 0, feather: 0, maskCls: 0 };
  const bx = profile.boundsMin.x;
  const by = profile.boundsMin.y;
  const bz = profile.boundsMin.z;
  const softInv = 255 / GPU_DRR_SOFT_MU_SCALE;
  const boneInv = 255 / GPU_DRR_BONE_MU_SCALE;
  const softMax = DRR_SOFT_TISSUE_MU_MAX;
  let clamped = 0;
  let idx = 0;
  for (let z = 0; z < nz; z++) {
    const wz = bz + z * spacing[2];
    for (let y = 0; y < ny; y++) {
      const wy = by + y * spacing[1];
      for (let x = 0; x < nx; x++) {
        const wx = bx + x * spacing[0];
        let mu = sampleDrrMu(volume, profile, wx, wy, wz, scratch);
        if (mu > 0) {
          const soft = mu < softMax ? mu : softMax;
          const bone = mu - soft;
          let g = Math.round(bone * boneInv);
          if (g > 255) {
            g = 255;
            clamped++;
          }
          data[idx] = Math.round(soft * softInv);
          data[idx + 1] = g;
        } else {
          mu = 0;
        }
        idx += 2;
      }
    }
  }

  // 8³ occupancy bricks, dilated by one brick so trilinear taps + macro steps never skip matter
  const ox = Math.ceil(nx / BRICK);
  const oy = Math.ceil(ny / BRICK);
  const oz = Math.ceil(nz / BRICK);
  const raw = new Uint8Array(ox * oy * oz);
  for (let z = 0; z < nz; z++) {
    const bzI = ((z / BRICK) | 0) * ox * oy;
    for (let y = 0; y < ny; y++) {
      const byI = bzI + ((y / BRICK) | 0) * ox;
      let i = (x0Index(0, y, z, nx, ny)) * 2;
      for (let x = 0; x < nx; x++, i += 2) {
        if (data[i] !== 0 || data[i + 1] !== 0) raw[byI + ((x / BRICK) | 0)] = 1;
      }
    }
  }
  const occupancy = new Uint8Array(ox * oy * oz);
  for (let z = 0; z < oz; z++) {
    for (let y = 0; y < oy; y++) {
      for (let x = 0; x < ox; x++) {
        let any = 0;
        for (let dz = -1; dz <= 1 && !any; dz++) {
          const zz = z + dz;
          if (zz < 0 || zz >= oz) continue;
          for (let dy = -1; dy <= 1 && !any; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= oy) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= ox) continue;
              if (raw[xx + yy * ox + zz * ox * oy]) {
                any = 1;
                break;
              }
            }
          }
        }
        occupancy[x + y * ox + z * ox * oy] = any ? 255 : 0;
      }
    }
  }

  return {
    key: getDrrBakeKey(volume),
    profile,
    dims,
    spacing,
    boundsMin: { ...profile.boundsMin },
    boundsMax: { ...profile.boundsMax },
    data,
    occDims: [ox, oy, oz],
    occupancy,
    boneClampFraction: clamped / (nx * ny * nz),
    bakeMs: nowMs() - t0,
  };
}

function x0Index(x: number, y: number, z: number, nx: number, ny: number): number {
  return x + y * nx + z * nx * ny;
}

/**
 * Trilinear sample of the baked texture in CPU μ units — bit-for-bit the same addressing as the
 * GPU `texture(uVol, (f + 0.5) / n)` lookup with CLAMP_TO_EDGE. Writes into `out`.
 */
export function sampleDrrBake(
  bake: DrrMaterialBake,
  x: number,
  y: number,
  z: number,
  out: { soft: number; bone: number }
): void {
  const [nx, ny, nz] = bake.dims;
  let fx = (x - bake.boundsMin.x) / bake.spacing[0];
  let fy = (y - bake.boundsMin.y) / bake.spacing[1];
  let fz = (z - bake.boundsMin.z) / bake.spacing[2];
  fx = fx < 0 ? 0 : fx > nx - 1 ? nx - 1 : fx;
  fy = fy < 0 ? 0 : fy > ny - 1 ? ny - 1 : fy;
  fz = fz < 0 ? 0 : fz > nz - 1 ? nz - 1 : fz;
  const x0 = Math.min(nx - 2, fx | 0);
  const y0 = Math.min(ny - 2, fy | 0);
  const z0 = Math.min(nz - 2, fz | 0);
  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;
  const sY = nx * 2;
  const sZ = nx * ny * 2;
  const d = bake.data;
  const b = (x0 + y0 * nx + z0 * nx * ny) * 2;
  let soft = 0;
  let bone = 0;
  for (let c = 0; c < 2; c++) {
    const o = b + c;
    const c00 = d[o] + (d[o + 2] - d[o]) * tx;
    const c10 = d[o + sY] + (d[o + sY + 2] - d[o + sY]) * tx;
    const c01 = d[o + sZ] + (d[o + sZ + 2] - d[o + sZ]) * tx;
    const c11 = d[o + sZ + sY] + (d[o + sZ + sY + 2] - d[o + sZ + sY]) * tx;
    const c0 = c00 + (c10 - c00) * ty;
    const c1 = c01 + (c11 - c01) * ty;
    const v = c0 + (c1 - c0) * tz;
    if (c === 0) soft = v;
    else bone = v;
  }
  out.soft = (soft / 255) * GPU_DRR_SOFT_MU_SCALE;
  out.bone = (bone / 255) * GPU_DRR_BONE_MU_SCALE;
}

function intersectBox(
  o: Vec3,
  d: Vec3,
  bmin: Vec3,
  bmax: Vec3
): [number, number] | null {
  let t0 = 0;
  let t1 = 1e9;
  const oa = [o.x, o.y, o.z];
  const da = [d.x, d.y, d.z];
  const mn = [bmin.x, bmin.y, bmin.z];
  const mx = [bmax.x, bmax.y, bmax.z];
  for (let i = 0; i < 3; i++) {
    if (Math.abs(da[i]) < 1e-9) {
      if (oa[i] < mn[i] || oa[i] > mx[i]) return null;
      continue;
    }
    let a = (mn[i] - oa[i]) / da[i];
    let b = (mx[i] - oa[i]) / da[i];
    if (a > b) {
      const t = a;
      a = b;
      b = t;
    }
    if (a > t0) t0 = a;
    if (b < t1) t1 = b;
    if (t0 > t1) return null;
  }
  return [t0, t1];
}

/** Ray direction (unit) for canvas coordinate (cx, cy) — identical to the GPU ray pass. */
export function cameraRayDir(cam: CArmProjectionCamera, cx: number, cy: number): Vec3 {
  const offU = (cx - cam.width * 0.5) / cam.pxPerDetMm;
  const offV = (cam.height * 0.5 - cy) / cam.pxPerDetMm;
  const dx = cam.detectorCenter.x + cam.u.x * offU + cam.v.x * offV - cam.sourcePos.x;
  const dy = cam.detectorCenter.y + cam.u.y * offU + cam.v.y * offV - cam.sourcePos.y;
  const dz = cam.detectorCenter.z + cam.u.z * offU + cam.v.z * offV - cam.sourcePos.z;
  const inv = 1 / Math.hypot(dx, dy, dz);
  return { x: dx * inv, y: dy * inv, z: dz * inv };
}

/** CPU line integrals (∫soft ds, ∫bone ds in CPU μ·mm) through the bake along one camera ray. */
export function integrateDrrBakeRay(
  bake: DrrMaterialBake,
  cam: CArmProjectionCamera,
  cx: number,
  cy: number,
  stepMm = 1.5
): { soft: number; bone: number } {
  const d = cameraRayDir(cam, cx, cy);
  const hit = intersectBox(cam.sourcePos, d, bake.boundsMin, bake.boundsMax);
  const res = { soft: 0, bone: 0 };
  if (!hit || hit[1] - hit[0] < 1e-3) return res;
  const s = { soft: 0, bone: 0 };
  const span = hit[1] - hit[0];
  const n = Math.max(4, Math.ceil(span / stepMm));
  const dt = span / n;
  let t = hit[0] + dt * 0.5;
  for (let i = 0; i < n; i++, t += dt) {
    sampleDrrBake(
      bake,
      cam.sourcePos.x + d.x * t,
      cam.sourcePos.y + d.y * t,
      cam.sourcePos.z + d.z * t,
      s
    );
    res.soft += s.soft * dt;
    res.bone += s.bone * dt;
  }
  return res;
}

// ============================================================================
// Spectrum, AEC & tone calibration (pure JS)
// ============================================================================

export function spectralWeights(kVp: number): number[] {
  const u = Math.min(1, Math.max(0, (kVp - 70) * 0.05));
  const w: number[] = [];
  for (let k = 0; k < 6; k++) {
    w.push(u < 0.5 ? W70[k] + (W80[k] - W70[k]) * u * 2 : W80[k] + (W90[k] - W80[k]) * (u - 0.5) * 2);
  }
  const sum = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / sum);
}

/** Polychromatic optical depth −ln Σ w_k exp(−μs_k·Ls − μb_k·Lb) for physical path lengths (mm). */
export function polychromaticDensity(lsMm: number, lbMm: number, w: number[]): number {
  let I = 0;
  for (let k = 0; k < 6; k++) I += w[k] * Math.exp(-(MU_SOFT[k] * lsMm + MU_BONE[k] * lbMm));
  return -Math.log(Math.max(I, 1e-30));
}

/** Mean central-ROI (inner ~35 %) equivalent thickness L_soft + 3.2·L_bone (spec §1.4). */
function measureRoiThickness(bake: DrrMaterialBake, cam: CArmProjectionCamera): number {
  let sum = 0;
  const n = 7;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const cx = cam.width * (0.325 + (0.35 * (i + 0.5)) / n);
      const cy = cam.height * (0.325 + (0.35 * (j + 0.5)) / n);
      const L = integrateDrrBakeRay(bake, cam, cx, cy, 2.0);
      sum += L.soft / SOFT_EQ_MU + 3.2 * (L.bone / BONE_EQ_MU);
    }
  }
  return sum / (n * n);
}

const teqRefCache = new Map<string, number>();

export interface GpuDrrExposure {
  kVp: number;
  mA: number;
  teqMm: number;
  weights: number[];
  /** Optical-depth scale that anchors 150 mm soft tissue to the CPU Beer-Lambert gain */
  dScale: number;
  gain: number;
  spr: number;
  glare: number;
  meanTransmission: number;
}

/**
 * AEC (spec §1.4) from a coarse CPU probe through the same baked data the GPU marches:
 *   T_eq = mean central-ROI (L_soft + 3.2·L_bone) [mm water-eq], kVp = 70 + 0.18·(T_eq − 190),
 *   mA = 6.8·exp(0.011·(T_eq − 195)). Deterministic per view (no temporal damping, frames are cached).
 */
export function computeGpuDrrExposure(
  bake: DrrMaterialBake,
  cam: CArmProjectionCamera,
  gain: number
): GpuDrrExposure {
  const W = cam.width;
  const H = cam.height;
  // The CPU model's bone is radiographically exaggerated (~9× water instead of ~3×), so raw
  // ROI thickness is normalised per volume against a reference AP view (≙ 195 mm water-eq),
  // then blended with a gantry-obliquity prior (spec §1.4 "or smoothly from gantry obliquity"):
  // AP ≈ 195 mm, LAO/RAO 35° ≈ 210 mm, lateral ≈ 230 mm, steep cran/caud adds up to ~22 mm.
  let apRef = teqRefCache.get(bake.key);
  if (apRef === undefined) {
    const apCam = createCArmCamera(
      { laoRao: 0, cranCaud: 0, fovCm: 22, panX: 0, panY: 0, collimationX: 0, collimationY: 0 },
      128,
      128
    );
    apRef = Math.max(1, measureRoiThickness(bake, apCam));
    teqRefCache.set(bake.key, apRef);
  }
  const teqMeasured = (195 * measureRoiThickness(bake, cam)) / apRef;
  const lao = Math.abs(Math.sin((cam.angles.laoRao * Math.PI) / 180));
  const cc = Math.abs(Math.sin((cam.angles.cranCaud * Math.PI) / 180));
  const teqPrior = 195 + 35 * lao + 22 * cc;
  const teqMm = 0.35 * teqMeasured + 0.65 * teqPrior;
  const kVp = clamp(70 + 0.18 * (teqMm - 190), 70, 92);
  const mA = clamp(6.8 * Math.exp(0.011 * (teqMm - 195)), 5, 18);
  const weights = spectralWeights(kVp);
  const dScale =
    (gain * SOFT_EQ_MU * SOFT_REF_MM) / polychromaticDensity(SOFT_REF_MM * SPECTRAL_KAPPA, 0, weights);

  // Mean detector transmission over the whole field (12×12 probe)
  let tSum = 0;
  const fN = 12;
  for (let j = 0; j < fN; j++) {
    for (let i = 0; i < fN; i++) {
      const L = integrateDrrBakeRay(bake, cam, (W * (i + 0.5)) / fN, (H * (j + 0.5)) / fN, 3.0);
      const D =
        polychromaticDensity(
          (SPECTRAL_KAPPA * L.soft) / SOFT_EQ_MU,
          (SPECTRAL_KAPPA * K_BONE * L.bone) / BONE_EQ_MU,
          weights
        ) * dScale;
      tSum += Math.exp(-D);
    }
  }
  const spr = clamp(0.035 + 0.0005 * (teqMm - 190), 0.03, 0.08);
  return {
    kVp,
    mA,
    teqMm,
    weights,
    dScale,
    gain,
    spr,
    glare: 0.045,
    meanTransmission: tSum / (fN * fN),
  };
}

/**
 * Beer-Lambert gain identical in spirit to the CPU path: fixed 0.92 for synthetic / MRA / custom,
 * adaptive (97th-percentile line integral -> 16 % transmission) for real CTA, cached per volume.
 */
const gainCache = new Map<string, number>();
export function computeDrrGain(bake: DrrMaterialBake, cam: CArmProjectionCamera): number {
  if (bake.profile.kind !== 'realCTA') return 0.92;
  const hit = gainCache.get(bake.key);
  if (hit !== undefined) return hit;
  const N = 40;
  const samples: number[] = [];
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const L = integrateDrrBakeRay(
        bake,
        cam,
        (cam.width * (i + 0.5)) / N,
        (cam.height * (j + 0.5)) / N,
        2.6
      );
      const tot = L.soft + L.bone;
      if (tot > 0.02) samples.push(tot);
    }
  }
  let gain = 0.92;
  if (samples.length > 32) {
    samples.sort((a, b) => a - b);
    const l97 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.97))];
    gain = l97 > 1e-4 ? Math.log(1 / 0.16) / l97 : 0.92;
    gain = clamp(gain, 0.3, 3.0);
  }
  gainCache.set(bake.key, gain);
  return gain;
}

// ============================================================================
// GLSL
// ============================================================================

const VS = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FS_RAY = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D uVol;
uniform sampler3D uOcc;
uniform sampler2D uNoise;
uniform vec3 uSrc;
uniform vec3 uDetC;
uniform vec3 uAxU;
uniform vec3 uAxV;
uniform float uPxPerDetMm;
uniform vec2 uOutSize;
uniform vec2 uRtSize;
uniform vec3 uBMin;
uniform vec3 uBMax;
uniform vec3 uInvSp;
uniform vec3 uInvN;
uniform vec3 uOccInv;
uniform float uStep;
uniform float uMacro;
uniform float uSoftScale;
uniform float uBoneScale;
uniform float uW[6];
uniform float uDScale;
out vec4 o;
const float MU_S[6] = float[6](0.0385, 0.0301, 0.0250, 0.0225, 0.0207, 0.0193);
const float MU_B[6] = float[6](0.2380, 0.1460, 0.0920, 0.0680, 0.0530, 0.0428);
void main() {
  // Canvas coordinates of this ray (x right, y measured upward from the canvas bottom)
  vec2 c = gl_FragCoord.xy * (uOutSize / uRtSize);
  float offU = (c.x - 0.5 * uOutSize.x) / uPxPerDetMm;
  float offV = (c.y - 0.5 * uOutSize.y) / uPxPerDetMm;
  vec3 det = uDetC + uAxU * offU + uAxV * offV;
  vec3 rd = normalize(det - uSrc);
  vec3 inv = 1.0 / mix(rd, vec3(1e-9), vec3(equal(rd, vec3(0.0))));
  vec3 t0 = (uBMin - uSrc) * inv;
  vec3 t1 = (uBMax - uSrc) * inv;
  vec3 tmn = min(t0, t1);
  vec3 tmx = max(t0, t1);
  float tN = max(max(tmn.x, tmn.y), max(tmn.z, 0.0));
  float tF = min(min(tmx.x, tmx.y), tmx.z);
  float Ls = 0.0;
  float Lb = 0.0;
  if (tF > tN) {
    float jitter = texelFetch(uNoise, ivec2(gl_FragCoord.xy) & 63, 0).r;
    float t = tN + jitter * uStep;
    for (int i = 0; i < 1024; i++) {
      if (t >= tF) break;
      vec3 f = (uSrc + rd * t - uBMin) * uInvSp;
      if (texture(uOcc, (f + 0.5) * uOccInv).r < 0.5) {
        t += uMacro;
        continue;
      }
      vec2 m = texture(uVol, (f + 0.5) * uInvN).rg;
      float ds = min(uStep, tF - t);
      Ls += m.r * ds;
      Lb += m.g * ds;
      t += uStep;
    }
  }
  // CPU mu*mm integrals -> physical water-eq / cortical-bone path lengths (mm)
  float LsP = Ls * uSoftScale;
  float LbP = Lb * uBoneScale;
  float I = 0.0;
  for (int k = 0; k < 6; k++) {
    I += uW[k] * exp(-(MU_S[k] * LsP + MU_B[k] * LbP));
  }
  float D = -log(max(I, 1e-30)) * uDScale;
  // R = primary transmission exp(-D); G = physical Ls/200mm; B = physical Lb/120mm for unified polychromatic angio
  o = vec4(exp(-D), clamp(LsP / 200.0, 0.0, 1.0), clamp(LbP / 120.0, 0.0, 1.0), 1.0);
}`;

const FS_DOWN = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform vec2 uDstSize;
out vec4 o;
void main() {
  vec2 cell = 1.0 / uDstSize;
  vec2 base = (gl_FragCoord.xy - 0.5) * cell;
  float s = 0.0;
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      s += texture(uSrc, base + (vec2(float(i), float(j)) + 0.5) * 0.25 * cell).r;
    }
  }
  o = vec4(s * 0.0625, 0.0, 0.0, 1.0);
}`;

const FS_BLUR = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform vec2 uDstSize;
uniform vec2 uSigS;
uniform vec2 uSigG;
out vec4 o;
void main() {
  vec2 uv = gl_FragCoord.xy / uDstSize;
  float sS = 0.0;
  float sG = 0.0;
  float wSum = 0.0;
  for (int j = -4; j <= 4; j++) {
    for (int i = -4; i <= 4; i++) {
      vec2 k = vec2(float(i), float(j)) * 0.5;
      float w = exp(-0.5 * dot(k, k));
      sS += w * texture(uSrc, uv + k * uSigS).r;
      sG += w * texture(uSrc, uv + k * uSigG).r;
      wSum += w;
    }
  }
  o = vec4(sS / wSum, sG / wSum, 0.0, 1.0);
}`;

const FS_COMP = `#version 300 es
precision highp float;
uniform sampler2D uPrim;
uniform sampler2D uScat;
uniform vec2 uOutSize;
uniform vec2 uPrimTexel;
uniform float uSpr;
uniform float uGlare;
out vec4 o;
float detT(vec2 uv) {
  float T = texture(uPrim, uv).r;
  vec2 sg = texture(uScat, uv).rg;
  return ((1.0 - uGlare) * T + uSpr * sg.r + uGlare * sg.g) / (1.0 + uSpr);
}
float sig(float D) { return 1.0 / (1.0 + exp(1.92 * (D - 0.65))); }
float tone(float T) {
  float Tc = clamp(T, 1e-5, 1.0);
  float D = -log(Tc);
  float cpuCurve = pow(Tc, 0.88);
  float sCurve = sig(D) / sig(0.0);
  // Calibrated DICOM GSDF shoulder & toe for crisp bone-vs-parenchyma separation
  return 34.0 + 206.0 * mix(cpuCurve, sCurve, 0.56);
}
void main() {
  vec2 uv = gl_FragCoord.xy / uOutSize;
  float c = tone(detT(uv));
  // Two-scale radiographic bone-edge micro-contrast enhancement (petrous ridges, orbital rims, diploe)
  vec2 d1 = uPrimTexel * 1.15;
  float avgFine = 0.25 * (tone(detT(uv + vec2(d1.x, 0.0))) + tone(detT(uv - vec2(d1.x, 0.0)))
                        + tone(detT(uv + vec2(0.0, d1.y))) + tone(detT(uv - vec2(0.0, d1.y))));
  vec2 d2 = uPrimTexel * 2.4;
  float avgMed = 0.25 * (tone(detT(uv + vec2(d2.x, d2.y))) + tone(detT(uv - vec2(d2.x, d2.y)))
                       + tone(detT(uv + vec2(d2.x, -d2.y))) + tone(detT(uv - vec2(d2.x, -d2.y))));
  float lum = clamp(c + (c - avgFine) * 0.78 + (c - avgMed) * 0.24, 16.0, 244.0);
  vec2 n = (gl_FragCoord.xy - 0.5) * (2.0 / uOutSize) - 1.0;
  float r2 = dot(n, n);
  // Subtle physical anode heel effect (cathode-to-anode intensity tilt) + flat-panel vignetting
  lum *= (1.0 + 0.028 * n.y) * (1.0 - max(0.0, r2 - 0.52) * 0.16);
  float g = clamp(lum, 10.0, 244.0);
  float r = clamp(lum * 0.972, 8.0, 240.0);
  float b = clamp(lum * 1.016, 12.0, 248.0);
  o = vec4(r, g, b, 255.0) / 255.0;
}`;

// ============================================================================
// WebGL2 state
// ============================================================================

interface Prog {
  p: WebGLProgram;
  u: Record<string, WebGLUniformLocation | null>;
}

interface RenderTarget {
  tex: WebGLTexture;
  fbo: WebGLFramebuffer;
  w: number;
  h: number;
}

interface SkullPrimaryCacheEntry {
  prim: RenderTarget;
  scat: RenderTarget;
  exposure: GpuDrrExposure;
}

const SKULL_RT_CACHE_MAX = 4;

interface GlState {
  canvas: OffscreenCanvas | HTMLCanvasElement;
  isOffscreen: boolean;
  gl: WebGL2RenderingContext;
  lost: boolean;
  /** SwiftShader / llvmpipe: cap ray resolution so software GL never costs more than the CPU path */
  software: boolean;
  floatRT: boolean;
  vao: WebGLVertexArrayObject;
  ray: Prog;
  down: Prog;
  blur: Prog;
  comp: Prog;
  noiseTex: WebGLTexture;
  volTex: WebGLTexture | null;
  occTex: WebGLTexture | null;
  volBake: DrrMaterialBake | null;
  prim: RenderTarget | null;
  small: RenderTarget | null;
  scat: RenderTarget | null;
  /** Per-angle cached Pass-1 primary (T, Ls, Lb) + Pass-2b scatter textures for shared WebGL2 Angio pipeline */
  skullRtCache: Map<string, SkullPrimaryCacheEntry>;
  onLost: (e: Event) => void;
  onRestored: (e: Event) => void;
}

type FrameImage = ImageBitmap | HTMLCanvasElement | OffscreenCanvas;
interface FrameEntry {
  image: FrameImage;
  meta: Omit<GpuDrrResult, 'gpuMs'>;
}

let state: GlState | null = null;
let initFailed = false;
let uploadedOnce = false;
let timingSync = false;
const frameCache = new Map<string, FrameEntry>();
const bakeCache = new Map<string, DrrMaterialBake>();

/** Optional: force a 1-pixel readback after each new frame so `gpuMs` measures real GPU completion. */
export function setGpuDrrTimingSync(enabled: boolean): void {
  timingSync = enabled;
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function compileProgram(gl: WebGL2RenderingContext, fsSrc: string, uniforms: string[]): Prog {
  const mk = (type: number, src: string) => {
    const s = gl.createShader(type);
    if (!s) throw new Error('createShader failed');
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error(`GPU DRR shader compile error: ${log}`);
    }
    return s;
  };
  const vs = mk(gl.VERTEX_SHADER, VS);
  const fs = mk(gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  if (!p) throw new Error('createProgram failed');
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(`GPU DRR program link error: ${gl.getProgramInfoLog(p)}`);
  }
  const u: Record<string, WebGLUniformLocation | null> = {};
  for (const name of uniforms) u[name] = gl.getUniformLocation(p, name);
  return { p, u };
}

function createGlCanvas(): { canvas: OffscreenCanvas | HTMLCanvasElement; isOffscreen: boolean } | null {
  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      return { canvas: new OffscreenCanvas(16, 16), isOffscreen: true };
    } catch {
      /* fall through */
    }
  }
  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    const c = document.createElement('canvas');
    c.width = 16;
    c.height = 16;
    return { canvas: c, isOffscreen: false };
  }
  return null;
}

function ensureGl(): GlState | null {
  if (state) return state.lost ? null : state;
  if (initFailed) return null;
  try {
    const made = createGlCanvas();
    if (!made) {
      initFailed = true;
      return null;
    }
    const attrs: WebGLContextAttributes = {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    };
    const gl = (made.canvas as HTMLCanvasElement).getContext('webgl2', attrs) as
      | WebGL2RenderingContext
      | null;
    if (!gl || typeof gl.texImage3D !== 'function') {
      initFailed = true;
      return null;
    }
    const floatRT = !!gl.getExtension('EXT_color_buffer_float');
    let software = false;
    try {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const name = String(
        gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? ''
      );
      software = /swiftshader|llvmpipe|softpipe|software/i.test(name);
    } catch {
      software = false;
    }
    const ray = compileProgram(gl, FS_RAY, [
      'uVol', 'uOcc', 'uNoise', 'uSrc', 'uDetC', 'uAxU', 'uAxV', 'uPxPerDetMm', 'uOutSize',
      'uRtSize', 'uBMin', 'uBMax', 'uInvSp', 'uInvN', 'uOccInv', 'uStep', 'uMacro',
      'uSoftScale', 'uBoneScale', 'uW', 'uDScale',
    ]);
    const down = compileProgram(gl, FS_DOWN, ['uSrc', 'uDstSize']);
    const blur = compileProgram(gl, FS_BLUR, ['uSrc', 'uDstSize', 'uSigS', 'uSigG']);
    const comp = compileProgram(gl, FS_COMP, [
      'uPrim', 'uScat', 'uOutSize', 'uPrimTexel', 'uSpr', 'uGlare',
    ]);
    const vao = gl.createVertexArray();
    if (!vao) throw new Error('createVertexArray failed');

    // 64×64 R2 low-discrepancy ray jitter (blue-noise-like spectrum, zero runtime cost)
    const noise = new Uint8Array(64 * 64);
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const v = 0.5 + x * 0.7548776662466927 + y * 0.5698402909980532;
        noise[x + y * 64] = Math.floor((v - Math.floor(v)) * 255.99);
      }
    }
    const noiseTex = gl.createTexture();
    if (!noiseTex) throw new Error('createTexture failed');
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindTexture(gl.TEXTURE_2D, noiseTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 64, 64, 0, gl.RED, gl.UNSIGNED_BYTE, noise);
    setTexParams(gl, gl.TEXTURE_2D, gl.NEAREST, gl.REPEAT);

    const s: GlState = {
      canvas: made.canvas,
      isOffscreen: made.isOffscreen,
      gl,
      lost: false,
      software,
      floatRT,
      vao,
      ray,
      down,
      blur,
      comp,
      noiseTex,
      volTex: null,
      occTex: null,
      volBake: null,
      prim: null,
      small: null,
      scat: null,
      skullRtCache: new Map(),
      onLost: (e: Event) => {
        e.preventDefault();
        if (state === s) s.lost = true;
      },
      onRestored: () => {
        // All GL objects are gone: rebuild lazily on the next request
        if (state === s) {
          detachListeners(s);
          state = null;
          notifyDisposeListeners();
        }
      },
    };
    const target = made.canvas as unknown as EventTarget;
    if (typeof target.addEventListener === 'function') {
      target.addEventListener('webglcontextlost', s.onLost, false);
      target.addEventListener('webglcontextrestored', s.onRestored, false);
    }
    if (gl.getError() !== gl.NO_ERROR || gl.isContextLost()) throw new Error('GL init error');
    state = s;
    return s;
  } catch {
    initFailed = true;
    return null;
  }
}

function detachListeners(s: GlState): void {
  const target = s.canvas as unknown as EventTarget;
  if (typeof target.removeEventListener === 'function') {
    target.removeEventListener('webglcontextlost', s.onLost, false);
    target.removeEventListener('webglcontextrestored', s.onRestored, false);
  }
}

function setTexParams(gl: WebGL2RenderingContext, target: number, filter: number, wrap: number): void {
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrap);
  if (target === gl.TEXTURE_3D) gl.texParameteri(target, gl.TEXTURE_WRAP_R, wrap);
}

function ensureTarget(s: GlState, rt: RenderTarget | null, w: number, h: number): RenderTarget {
  const gl = s.gl;
  if (rt && rt.w === w && rt.h === h) return rt;
  if (rt) {
    gl.deleteTexture(rt.tex);
    gl.deleteFramebuffer(rt.fbo);
  }
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) throw new Error('RT alloc failed');
  gl.bindTexture(gl.TEXTURE_2D, tex);
  if (s.floatRT) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  }
  setTexParams(gl, gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    if (s.floatRT) {
      // Driver refused half-float color attachment: degrade to RGBA8 for good
      gl.deleteTexture(tex);
      gl.deleteFramebuffer(fbo);
      s.floatRT = false;
      return ensureTarget(s, null, w, h);
    }
    throw new Error('Incomplete framebuffer');
  }
  return { tex, fbo, w, h };
}

function getBake(volume: MedicalVolume | null): DrrMaterialBake {
  const key = getDrrBakeKey(volume);
  const hit = bakeCache.get(key);
  if (hit) {
    bakeCache.delete(key);
    bakeCache.set(key, hit);
    return hit;
  }
  const bake = bakeDrrMaterialVolume(volume);
  while (bakeCache.size >= BAKE_CACHE_MAX) {
    const oldest = bakeCache.keys().next().value;
    if (oldest === undefined) break;
    bakeCache.delete(oldest);
  }
  bakeCache.set(key, bake);
  return bake;
}

function uploadBake(s: GlState, bake: DrrMaterialBake): boolean {
  const gl = s.gl;
  if (s.volBake && s.volBake.key === bake.key && s.volTex && s.occTex) return true;
  if (s.volTex) gl.deleteTexture(s.volTex);
  if (s.occTex) gl.deleteTexture(s.occTex);
  s.volTex = null;
  s.occTex = null;
  s.volBake = null;
  const max3d = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) as number;
  if (Math.max(...bake.dims) > max3d) return false;
  const volTex = gl.createTexture();
  const occTex = gl.createTexture();
  if (!volTex || !occTex) return false;
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.bindTexture(gl.TEXTURE_3D, volTex);
  gl.texImage3D(
    gl.TEXTURE_3D, 0, gl.RG8, bake.dims[0], bake.dims[1], bake.dims[2], 0, gl.RG,
    gl.UNSIGNED_BYTE, bake.data
  );
  setTexParams(gl, gl.TEXTURE_3D, gl.LINEAR, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_3D, occTex);
  gl.texImage3D(
    gl.TEXTURE_3D, 0, gl.R8, bake.occDims[0], bake.occDims[1], bake.occDims[2], 0, gl.RED,
    gl.UNSIGNED_BYTE, bake.occupancy
  );
  setTexParams(gl, gl.TEXTURE_3D, gl.NEAREST, gl.CLAMP_TO_EDGE);
  if (gl.getError() !== gl.NO_ERROR) {
    gl.deleteTexture(volTex);
    gl.deleteTexture(occTex);
    return false;
  }
  s.volTex = volTex;
  s.occTex = occTex;
  s.volBake = bake;
  return true;
}

function makeFrameKey(
  bakeKey: string,
  angles: CArmAngles,
  w: number,
  h: number
): string {
  const q = (v: number, step: number) => Math.round(v / step) * step;
  return `${bakeKey}|${q(angles.laoRao, 0.5)}|${q(angles.cranCaud, 0.5)}|${q(angles.fovCm, 0.25)}|${Math.round(
    angles.panX
  )}|${Math.round(angles.panY)}|${w}x${h}`;
}

function closeImage(img: FrameImage): void {
  const bmp = img as ImageBitmap;
  if (typeof bmp.close === 'function') bmp.close();
}

function storeFrame(key: string, entry: FrameEntry): void {
  const old = frameCache.get(key);
  if (old) {
    frameCache.delete(key);
    closeImage(old.image);
  }
  while (frameCache.size >= FRAME_CACHE_MAX) {
    const oldest = frameCache.keys().next().value;
    if (oldest === undefined) break;
    const e = frameCache.get(oldest);
    frameCache.delete(oldest);
    if (e) closeImage(e.image);
  }
  frameCache.set(key, entry);
}

function drawToTarget(
  target: CanvasRenderingContext2D,
  img: CanvasImageSource,
  width: number,
  height: number
): void {
  // Mirror putImageData semantics of the CPU path: device pixels, no transform/alpha/filter
  target.save();
  target.setTransform(1, 0, 0, 1, 0, 0);
  target.globalAlpha = 1;
  target.globalCompositeOperation = 'source-over';
  if ('filter' in target) target.filter = 'none';
  target.imageSmoothingEnabled = true;
  target.drawImage(img, 0, 0, width, height);
  target.restore();
}

function snapshot(s: GlState, w: number, h: number): FrameImage | null {
  if (s.isOffscreen) {
    const oc = s.canvas as OffscreenCanvas;
    if (typeof oc.transferToImageBitmap === 'function') return oc.transferToImageBitmap();
  }
  if (typeof document === 'undefined') return null;
  const copy = document.createElement('canvas');
  copy.width = w;
  copy.height = h;
  const c2 = copy.getContext('2d');
  if (!c2) return null;
  c2.drawImage(s.canvas as HTMLCanvasElement, 0, 0);
  return copy;
}

const disposeListeners = new Set<() => void>();

/** Register a cleanup hook invoked whenever the shared WebGL2 DRR context is disposed or restored. */
export function onGpuDrrDispose(cb: () => void): () => void {
  disposeListeners.add(cb);
  return () => {
    disposeListeners.delete(cb);
  };
}

function notifyDisposeListeners(): void {
  for (const cb of disposeListeners) {
    try {
      cb();
    } catch {
      /* ignore */
    }
  }
}

function renderPrimaryAndScatter(
  s: GlState,
  bake: DrrMaterialBake,
  cam: CArmProjectionCamera,
  exp: GpuDrrExposure,
  primTarget: RenderTarget,
  scatTarget: RenderTarget
): void {
  const gl = s.gl;
  const camW = cam.width;
  const camH = cam.height;
  const rw = primTarget.w;
  const rh = primTarget.h;
  s.small = ensureTarget(s, s.small, SCATTER_RES, SCATTER_RES);

  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
  gl.disable(gl.SCISSOR_TEST);
  gl.bindVertexArray(s.vao);

  // ---- Pass 1: ray march + polychromatic primary (R=T, G=Ls/200mm, B=Lb/120mm)
  const r = s.ray;
  gl.bindFramebuffer(gl.FRAMEBUFFER, primTarget.fbo);
  gl.viewport(0, 0, rw, rh);
  gl.useProgram(r.p);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_3D, s.volTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_3D, s.occTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, s.noiseTex);
  gl.uniform1i(r.u.uVol, 0);
  gl.uniform1i(r.u.uOcc, 1);
  gl.uniform1i(r.u.uNoise, 2);
  gl.uniform3f(r.u.uSrc, cam.sourcePos.x, cam.sourcePos.y, cam.sourcePos.z);
  gl.uniform3f(r.u.uDetC, cam.detectorCenter.x, cam.detectorCenter.y, cam.detectorCenter.z);
  gl.uniform3f(r.u.uAxU, cam.u.x, cam.u.y, cam.u.z);
  gl.uniform3f(r.u.uAxV, cam.v.x, cam.v.y, cam.v.z);
  gl.uniform1f(r.u.uPxPerDetMm, cam.pxPerDetMm);
  gl.uniform2f(r.u.uOutSize, camW, camH);
  gl.uniform2f(r.u.uRtSize, rw, rh);
  gl.uniform3f(r.u.uBMin, bake.boundsMin.x, bake.boundsMin.y, bake.boundsMin.z);
  gl.uniform3f(r.u.uBMax, bake.boundsMax.x, bake.boundsMax.y, bake.boundsMax.z);
  gl.uniform3f(r.u.uInvSp, 1 / bake.spacing[0], 1 / bake.spacing[1], 1 / bake.spacing[2]);
  gl.uniform3f(r.u.uInvN, 1 / bake.dims[0], 1 / bake.dims[1], 1 / bake.dims[2]);
  gl.uniform3f(
    r.u.uOccInv,
    1 / (bake.occDims[0] * BRICK),
    1 / (bake.occDims[1] * BRICK),
    1 / (bake.occDims[2] * BRICK)
  );
  const minSp = Math.min(...bake.spacing);
  gl.uniform1f(r.u.uStep, minSp * 0.9);
  gl.uniform1f(r.u.uMacro, minSp * BRICK * 0.95);
  // texture() returns byte/255 -> CPU μ -> physical mm
  gl.uniform1f(r.u.uSoftScale, (SPECTRAL_KAPPA * GPU_DRR_SOFT_MU_SCALE) / SOFT_EQ_MU);
  gl.uniform1f(r.u.uBoneScale, (SPECTRAL_KAPPA * K_BONE * GPU_DRR_BONE_MU_SCALE) / BONE_EQ_MU);
  gl.uniform1fv(r.u.uW, new Float32Array(exp.weights));
  gl.uniform1f(r.u.uDScale, exp.dScale);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  // ---- Pass 2a: 64² downsample of the primary
  gl.bindFramebuffer(gl.FRAMEBUFFER, s.small.fbo);
  gl.viewport(0, 0, SCATTER_RES, SCATTER_RES);
  gl.useProgram(s.down.p);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, primTarget.tex);
  gl.uniform1i(s.down.u.uSrc, 0);
  gl.uniform2f(s.down.u.uDstSize, SCATTER_RES, SCATTER_RES);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  // ---- Pass 2b: Compton scatter (σ≈26 mm) + veiling glare (σ≈10 mm) at the detector
  const detWmm = camW / cam.pxPerDetMm;
  const detHmm = camH / cam.pxPerDetMm;
  gl.bindFramebuffer(gl.FRAMEBUFFER, scatTarget.fbo);
  gl.useProgram(s.blur.p);
  gl.bindTexture(gl.TEXTURE_2D, s.small.tex);
  gl.uniform1i(s.blur.u.uSrc, 0);
  gl.uniform2f(s.blur.u.uDstSize, SCATTER_RES, SCATTER_RES);
  gl.uniform2f(s.blur.u.uSigS, 26 / detWmm, 26 / detHmm);
  gl.uniform2f(s.blur.u.uSigG, 10 / detWmm, 10 / detHmm);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function renderFrame(
  s: GlState,
  bake: DrrMaterialBake,
  cam: CArmProjectionCamera,
  exp: GpuDrrExposure,
  outW: number,
  outH: number
): void {
  const gl = s.gl;
  const camW = cam.width;
  const camH = cam.height;
  const k = Math.min(1, (s.software ? MAX_RAY_RES_SOFTWARE : MAX_RAY_RES) / Math.max(camW, camH));
  const rw = Math.max(8, Math.round(camW * k));
  const rh = Math.max(8, Math.round(camH * k));
  s.prim = ensureTarget(s, s.prim, rw, rh);
  s.scat = ensureTarget(s, s.scat, SCATTER_RES, SCATTER_RES);
  renderPrimaryAndScatter(s, bake, cam, exp, s.prim, s.scat);

  // ---- Pass 3: compositor -> default framebuffer (outW × outH)
  const canvas = s.canvas;
  if (canvas.width !== outW) canvas.width = outW;
  if (canvas.height !== outH) canvas.height = outH;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, outW, outH);
  gl.useProgram(s.comp.p);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, s.prim.tex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, s.scat.tex);
  gl.uniform1i(s.comp.u.uPrim, 0);
  gl.uniform1i(s.comp.u.uScat, 1);
  gl.uniform2f(s.comp.u.uOutSize, outW, outH);
  gl.uniform2f(s.comp.u.uPrimTexel, 1 / rw, 1 / rh);
  gl.uniform1f(s.comp.u.uSpr, exp.spr);
  gl.uniform1f(s.comp.u.uGlare, exp.glare);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.bindVertexArray(null);

  if (timingSync) {
    const px = new Uint8Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  }
}

/**
 * Acquire cached per-angle Pass-1 skull primary optical-depth texture (R=T, G=Ls/200mm, B=Lb/120mm)
 * and quarter-res scatter texture on the shared WebGL2 context. Zero raymarching when stationary.
 */
export function acquireGpuSkullPrimary(
  volume: MedicalVolume | null,
  angles: CArmAngles,
  width: number,
  height: number
): GpuSkullPrimaryHandle | null {
  try {
    const W = Math.round(width);
    const H = Math.round(height);
    if (!(W >= 8 && H >= 8)) return null;
    const s = ensureGl();
    if (!s || s.gl.isContextLost()) {
      if (s) s.lost = true;
      return null;
    }

    const k = Math.min(1, (s.software ? MAX_RAY_RES_SOFTWARE : MAX_RAY_RES) / Math.max(W, H));
    const rw = Math.max(8, Math.round(W * k));
    const rh = Math.max(8, Math.round(H * k));
    const bakeKey = getDrrBakeKey(volume);
    const cacheKey = makeFrameKey(bakeKey, angles, rw, rh);

    const hit = s.skullRtCache.get(cacheKey);
    if (hit) {
      s.skullRtCache.delete(cacheKey);
      s.skullRtCache.set(cacheKey, hit);
      return {
        gl: s.gl,
        canvas: s.canvas,
        floatRT: s.floatRT,
        software: s.software,
        primTex: hit.prim.tex,
        scatTex: hit.scat.tex,
        rw: hit.prim.w,
        rh: hit.prim.h,
        exposure: hit.exposure,
        lsMaxMm: GPU_DRR_LS_MAX_MM,
        lbMaxMm: GPU_DRR_LB_MAX_MM,
        cacheHit: true,
      };
    }

    const bake = getBake(volume);
    if (!uploadBake(s, bake)) return null;
    uploadedOnce = true;

    const cam = createCArmCamera(angles, W, H);
    const gain = computeDrrGain(bake, cam);
    const exposure = computeGpuDrrExposure(bake, cam, gain);

    // Recycle oldest entry's FBOs if cache is full, otherwise allocate fresh pair
    let primRt: RenderTarget | null = null;
    let scatRt: RenderTarget | null = null;
    if (s.skullRtCache.size >= SKULL_RT_CACHE_MAX) {
      const oldestKey = s.skullRtCache.keys().next().value;
      if (oldestKey !== undefined) {
        const old = s.skullRtCache.get(oldestKey);
        s.skullRtCache.delete(oldestKey);
        if (old) {
          primRt = old.prim;
          scatRt = old.scat;
        }
      }
    }
    primRt = ensureTarget(s, primRt, rw, rh);
    scatRt = ensureTarget(s, scatRt, SCATTER_RES, SCATTER_RES);

    renderPrimaryAndScatter(s, bake, cam, exposure, primRt, scatRt);
    s.gl.bindVertexArray(null);
    s.gl.bindFramebuffer(s.gl.FRAMEBUFFER, null);
    if (s.gl.isContextLost() || s.lost) {
      s.lost = true;
      return null;
    }

    const entry: SkullPrimaryCacheEntry = { prim: primRt, scat: scatRt, exposure };
    s.skullRtCache.set(cacheKey, entry);

    return {
      gl: s.gl,
      canvas: s.canvas,
      floatRT: s.floatRT,
      software: s.software,
      primTex: entry.prim.tex,
      scatTex: entry.scat.tex,
      rw: entry.prim.w,
      rh: entry.prim.h,
      exposure: entry.exposure,
      lsMaxMm: GPU_DRR_LS_MAX_MM,
      lbMaxMm: GPU_DRR_LB_MAX_MM,
      cacheHit: false,
    };
  } catch {
    return null;
  }
}

// ============================================================================
// Public API
// ============================================================================

/** True once a WebGL2 context + shaders compiled and at least one volume uploaded successfully. */
export function isWebGlDrrActive(): boolean {
  return !!state && !state.lost && uploadedOnce;
}

/**
 * Draws the native skull DRR into `target` at (0, 0, width, height) (device pixels, transform ignored,
 * like putImageData). Returns null on ANY failure so the caller falls back to renderSkullDRRBuffer.
 * Never throws. Note: the first call for a new volume bakes it synchronously (~0.1–0.6 s, once).
 */
export function renderGpuDrrToContext(
  volume: MedicalVolume | null,
  angles: CArmAngles,
  width: number,
  height: number,
  target: CanvasRenderingContext2D
): GpuDrrResult | null {
  try {
    const W = Math.round(width);
    const H = Math.round(height);
    if (!(W >= 8 && H >= 8) || !target) return null;
    const s = ensureGl();
    if (!s || s.gl.isContextLost()) {
      if (s) s.lost = true;
      return null;
    }

    const bakeKey = getDrrBakeKey(volume);
    const frameKey = makeFrameKey(bakeKey, angles, W, H);
    const cached = frameCache.get(frameKey);
    if (cached) {
      frameCache.delete(frameKey);
      frameCache.set(frameKey, cached);
      drawToTarget(target, cached.image, W, H);
      return { ...cached.meta, gpuMs: 0 };
    }

    const bake = getBake(volume);
    if (!uploadBake(s, bake)) return null;
    uploadedOnce = true;

    const t0 = nowMs();
    const cam = createCArmCamera(angles, W, H);
    const gain = computeDrrGain(bake, cam);
    const exposure = computeGpuDrrExposure(bake, cam, gain);
    const scale = Math.min(1, MAX_OUT_RES / Math.max(W, H));
    const outW = Math.max(8, Math.round(W * scale));
    const outH = Math.max(8, Math.round(H * scale));

    const tGpu0 = nowMs();
    renderFrame(s, bake, cam, exposure, outW, outH);
    if (s.gl.isContextLost() || s.lost) {
      s.lost = true;
      return null;
    }
    const image = snapshot(s, outW, outH);
    const gpuMs = nowMs() - tGpu0;
    if (!image) return null;
    void t0;

    const meta = {
      kVp: Math.round(exposure.kVp * 10) / 10,
      mA: Math.round(exposure.mA * 100) / 100,
      meanTransmission: exposure.meanTransmission,
    };
    storeFrame(frameKey, { image, meta });
    drawToTarget(target, image, W, H);
    return { ...meta, gpuMs };
  } catch {
    return null;
  }
}

/** Releases every GPU resource, cached frame and baked volume. Safe to call repeatedly. */
export function disposeGpuDrr(): void {
  try {
    for (const e of frameCache.values()) closeImage(e.image);
  } catch {
    /* ignore */
  }
  frameCache.clear();
  bakeCache.clear();
  gainCache.clear();
  teqRefCache.clear();
  const s = state;
  state = null;
  uploadedOnce = false;
  initFailed = false;
  if (!s) return;
  try {
    detachListeners(s);
    const gl = s.gl;
    if (!gl.isContextLost()) {
      for (const entry of s.skullRtCache.values()) {
        gl.deleteTexture(entry.prim.tex);
        gl.deleteFramebuffer(entry.prim.fbo);
        gl.deleteTexture(entry.scat.tex);
        gl.deleteFramebuffer(entry.scat.fbo);
      }
      s.skullRtCache.clear();
      for (const rt of [s.prim, s.small, s.scat]) {
        if (rt) {
          gl.deleteTexture(rt.tex);
          gl.deleteFramebuffer(rt.fbo);
        }
      }
      if (s.volTex) gl.deleteTexture(s.volTex);
      if (s.occTex) gl.deleteTexture(s.occTex);
      gl.deleteTexture(s.noiseTex);
      gl.deleteVertexArray(s.vao);
      for (const p of [s.ray, s.down, s.blur, s.comp]) gl.deleteProgram(p.p);
      notifyDisposeListeners();
      const lose = gl.getExtension('WEBGL_lose_context');
      if (lose) lose.loseContext();
    } else {
      notifyDisposeListeners();
    }
  } catch {
    /* ignore */
  }
}
