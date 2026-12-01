/**
 * NeuroVIST v8 — Table-Side Flat-Panel Cone-Beam CT (*syngo DynaCT*) Reconstructor
 *
 * Reconstructs crisp 224×224 brain-window (W: 90, L: 40 HU) Axial & Coronal flat-panel
 * cone-beam CT slices directly from the patient's CT volume (or an analytical cranial CT
 * fallback for non-CT 3T TOF-MRA / 2D inputs) with realistic cone-beam hardening/streak
 * texture and physically localized hyperdense subarachnoid hemorrhage (SAH) + iodinated
 * contrast extravasation (+120 to +380 HU) following iatrogenic vessel perforation.
 */
import type { MedicalVolume, PerforationState } from '../types/simulation';

export interface DynaCtSliceImage {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  peakHyperdensityHu: number;
  sahDetected: boolean;
  summaryText: string;
}

const SLICE_SIZE = 224;
const BRAIN_WINDOW_WIDTH = 90;
const BRAIN_WINDOW_LEVEL = 40;
const BRAIN_WIN_LOW = BRAIN_WINDOW_LEVEL - BRAIN_WINDOW_WIDTH * 0.5; // -5 HU

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Smooth deterministic hash in [-1, +1] for cone-beam mottle & sulcal texture */
function hash2(x: number, y: number, seed: number): number {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return ((h & 0xffff) / 32767.5) - 1;
}

function sampleVolumeBilinear(
  volume: MedicalVolume,
  xMm: number,
  yMm: number,
  zMm: number
): { hu: number; inBounds: boolean; isVesselMask: boolean } {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;
  const fx = (xMm - volume.origin.x) / dx;
  const fy = (yMm - volume.origin.y) / dy;
  const fz = (zMm - volume.origin.z) / dz;

  if (fx < 0 || fy < 0 || fz < 0 || fx > nx - 1 || fy > ny - 1 || fz > nz - 1) {
    return { hu: -1000, inBounds: false, isVesselMask: false };
  }

  const ix0 = Math.floor(fx);
  const iy0 = Math.floor(fy);
  const iz0 = Math.floor(fz);
  const ix1 = Math.min(nx - 1, ix0 + 1);
  const iy1 = Math.min(ny - 1, iy0 + 1);
  const iz1 = Math.min(nz - 1, iz0 + 1);
  const tx = fx - ix0;
  const ty = fy - iy0;
  const tz = fz - iz0;

  const stride = nx * ny;
  const d = volume.data;
  const sampleAt = (ix: number, iy: number, iz: number) => d[iz * stride + iy * nx + ix];

  const c000 = sampleAt(ix0, iy0, iz0);
  const c100 = sampleAt(ix1, iy0, iz0);
  const c010 = sampleAt(ix0, iy1, iz0);
  const c110 = sampleAt(ix1, iy1, iz0);
  const c001 = sampleAt(ix0, iy0, iz1);
  const c101 = sampleAt(ix1, iy0, iz1);
  const c011 = sampleAt(ix0, iy1, iz1);
  const c111 = sampleAt(ix1, iy1, iz1);

  const c00 = c000 + (c100 - c000) * tx;
  const c10 = c010 + (c110 - c010) * tx;
  const c01 = c001 + (c101 - c001) * tx;
  const c11 = c011 + (c111 - c011) * tx;
  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;
  const hu = c0 + (c1 - c0) * tz;

  let isVesselMask = false;
  if (volume.segmentationMask) {
    const nnIdx = Math.round(fz) * stride + Math.round(fy) * nx + Math.round(fx);
    isVesselMask = (volume.segmentationMask[nnIdx] ?? 0) > 0;
  }

  return { hu, inBounds: true, isVesselMask };
}

/** Analytical cranial brain-window CT phantom used when source scan is non-CT (e.g. TOF-MRA) */
function sampleAnalyticalBrainCt(x: number, y: number, z: number): number {
  const absX = Math.abs(x);
  const r2Scalp = (x / 76) ** 2 + ((y - 8) / 92) ** 2 + ((z - 20) / 76) ** 2;
  const r2Vault = (x / 71) ** 2 + ((y - 8) / 86) ** 2 + ((z - 20) / 71) ** 2;
  const r2Inner = (x / 64.5) ** 2 + ((y - 8) / 79) ** 2 + ((z - 20) / 64.5) ** 2;

  if (z < -30) {
    const neckR2 = (x / 52) ** 2 + ((y - 6) / 54) ** 2;
    if (neckR2 > 1) return -1000;
    const airR2 = (x / 8.5) ** 2 + ((y + 10) / 8.5) ** 2;
    if (airR2 <= 1) return -920;
    const vbR2 = (x / 14) ** 2 + ((y - 14) / 11) ** 2;
    if (vbR2 <= 1) return 960;
    return 44;
  }

  if (r2Scalp > 1) return -1000;
  if (r2Vault > 1) return 42;
  if (r2Inner > 1) return 1120; // calvarium bone

  // Sphenoid / ethmoid sinus anterior skull base
  if (absX <= 11 && y >= -20 && y <= -3 && z >= -22 && z <= -6) return -880;
  // Petrous ridges
  if (z >= -24 && z <= -6 && absX >= 15 && absX <= 56) {
    const ridgeY = 2 + (absX - 15) * 0.45;
    const ridgeZ = -15 - (absX - 15) * 0.14;
    if (((y - ridgeY) / 8.5) ** 2 + ((z - ridgeZ) / 7.0) ** 2 <= 1) return 1260;
  }

  // Lateral ventricles (CSF ~8 HU)
  if (z >= 14 && z <= 35 && y >= -20 && y <= 32 && absX >= 2.2 && absX <= 18) {
    if (((absX - 9.2) / 7.2) ** 2 + ((y - 5) / 22) ** 2 + ((z - 24) / 9) ** 2 <= 1) {
      return 8;
    }
  }
  // Suprasellar / basal cisterns & Sylvian fissures (CSF ~10 HU)
  if (z >= -4 && z <= 12 && y >= -12 && y <= 12 && absX <= 7) {
    if ((absX / 6.5) ** 2 + ((y - 1) / 10) ** 2 + ((z - 4) / 7) ** 2 <= 1) return 10;
  }
  if (z >= 4 && z <= 22 && absX >= 32 && absX <= 54 && y >= -12 && y <= 14) {
    const sylv = ((absX - 43) / 9) ** 2 + ((y - 1) / 11) ** 2 + ((z - 13) / 4.2) ** 2;
    if (sylv <= 0.42) return 12;
  }
  // Falx / interhemispheric CSF
  if (z >= 26 && absX < 1.3 && y > -48 && y < 60) return 14;

  // Gray/white matter differentiation (outer cortical ribbon ~38 HU, centrum semiovale ~31 HU)
  return r2Inner > 0.72 ? 37.5 : 31.5;
}

/**
 * Reconstructs a 224×224 flat-panel cone-beam CT (*syngo DynaCT*) slice in brain window
 * (W: 90, L: 40 HU) with realistic beam hardening/mottle and localized SAH/contrast
 * extravasation when a perforation occurred.
 */
export function renderDynaCtSlice(
  volume: MedicalVolume | null,
  axis: 'axial' | 'coronal',
  sliceFrac: number,
  perforation: PerforationState | undefined,
  wallTraumaEvents: number,
  contrastUsedMl: number
): DynaCtSliceImage {
  const width = SLICE_SIZE;
  const height = SLICE_SIZE;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const f = clamp(sliceFrac, 0, 1);

  const isRealOrSynthCt = Boolean(volume && (volume.modality === 'CTA' || volume.modality === '3DRA'));
  const hasSah = Boolean(
    perforation && (perforation.active || perforation.extravasationMl > 0.12) && perforation.position
  );
  const perfPos = perforation?.position ?? null;
  const extravMl = perforation?.extravasationMl ?? 0;

  // Compute physical intracranial slice coordinate bounds in LPS mm
  let cx = 0;
  let cy = 8;
  let cz = 18;
  let zMin = -28;
  let zMax = 76;
  let yMin = -66;
  let yMax = 78;

  if (isRealOrSynthCt && volume) {
    const [nx, ny, nz] = volume.dims;
    const [dx, dy, dz] = volume.spacing;
    const vxMin = volume.origin.x;
    const vxMax = vxMin + (nx - 1) * dx;
    const vyMin = volume.origin.y;
    const vyMax = vyMin + (ny - 1) * dy;
    const vzMin = volume.origin.z;
    const vzMax = vzMin + (nz - 1) * dz;

    cx = 0.5 * (vxMin + vxMax);
    cy = 0.5 * (vyMin + vyMax);
    cz = clamp(0.5 * (vzMin + vzMax), -10, 32);
    zMin = Math.max(vzMin + 4, -32);
    zMax = Math.min(vzMax - 4, 78);
    if (zMax - zMin < 25) {
      zMin = vzMin;
      zMax = vzMax;
    }
    yMin = Math.max(vyMin + 4, -72);
    yMax = Math.min(vyMax - 4, 82);
    if (yMax - yMin < 25) {
      yMin = vyMin;
      yMax = vyMax;
    }
  }

  const fovMm = 188;
  const fixedZ = zMin + f * (zMax - zMin);
  const fixedY = yMin + f * (yMax - yMin);
  const seedBase = Math.round(f * 1000) + (axis === 'axial' ? 17 : 521);

  // Subtle residual non-bleed vessel wash-in density scaled by procedural contrast load
  const residualVesselHu = 43 + Math.min(11, contrastUsedMl * 0.14);

  // SAH peak amplitude (+155 .. +380 HU)
  const sahPeakBoost = hasSah
    ? clamp(135 + extravMl * 48 + (perforation?.active ? 55 : 22), 145, 345)
    : 0;
  const sahSpreadMm = hasSah ? clamp(10 + extravMl * 2.4, 10, 26) : 0;

  let peakIntracranialHu = 40;
  let peakSahHu = 0;
  let peakStainHu = 0;
  let sliceSahIntensityMax = 0;

  for (let py = 0; py < height; py++) {
    const nyNorm = (py + 0.5) / height - 0.5; // -0.5 .. +0.5
    for (let px = 0; px < width; px++) {
      const nxNorm = (px + 0.5) / width - 0.5;
      const outIdx = (py * width + px) * 4;

      // Circular cone-beam DynaCT reconstruction FOV mask
      const radialFov = Math.hypot(nxNorm * 2, nyNorm * 2);
      if (radialFov > 0.985) {
        rgba[outIdx] = 7;
        rgba[outIdx + 1] = 10;
        rgba[outIdx + 2] = 14;
        rgba[outIdx + 3] = 255;
        continue;
      }

      // LPS world coordinate for this pixel
      const wx = cx + nxNorm * fovMm; // -X right on left, +X left on right
      const wy = axis === 'axial' ? cy + nyNorm * fovMm : fixedY; // Axial: -Y anterior at top, +Y posterior at bottom
      const wz = axis === 'axial' ? fixedZ : cz - nyNorm * fovMm; // Coronal: +Z superior at top, -Z inferior at bottom

      let hu: number;
      if (isRealOrSynthCt && volume) {
        const s = sampleVolumeBilinear(volume, wx, wy, wz);
        hu = s.hu;
        // Wash out pre-op CTA arterial contrast (not dense skull bone) so post-op DynaCT reads as true native brain CT
        if (s.inBounds && hu > 110 && hu < 540) {
          const isIntracranialCore =
            s.isVesselMask ||
            ((wx - cx) / 58) ** 2 + ((wy - cy) / 72) ** 2 + ((wz - 18) / 58) ** 2 < 0.92;
          if (isIntracranialCore) {
            hu = residualVesselHu;
          }
        }
      } else {
        hu = sampleAnalyticalBrainCt(wx, wy, wz);
      }

      const isBone = hu >= 320;
      const isAir = hu <= -180;
      const innerR2 =
        ((wx - cx) / 58) ** 2 + ((wy - cy) / 70) ** 2 + ((wz - 20) / 56) ** 2;
      const inDeepParenchyma = !isBone && !isAir && innerR2 <= 0.78 && wz > -6;

      // Subtle flat-panel cone-beam DynaCT cupping + petrous streak + fine mottle
      if (!isAir) {
        const angle = Math.atan2(nyNorm, nxNorm);
        const streak =
          (Math.sin(angle * 14 + 0.7) * 0.6 + Math.cos(angle * 23 - 0.4) * 0.4) *
          (wz < 8 ? 2.4 : 1.1);
        const cupping = radialFov * radialFov * 3.8;
        const mottle = hash2(px, py, seedBase) * 2.3;
        hu += streak + cupping + mottle;
      }

      // Overlay hyperdense SAH + iodinated contrast extravasation if perforation occurred
      if (hasSah && perfPos && !isBone && !isAir) {
        const dxp = wx - perfPos.x;
        const dyp = wy - perfPos.y;
        const dzp = wz - perfPos.z;
        const dist3d = Math.hypot(dxp, dyp, dzp);

        // Organic multi-lobed focal hematoma + contrast cloud around rupture site
        const angXY = Math.atan2(dyp, dxp);
        const lobeMod = 0.78 + 0.22 * Math.sin(angXY * 3 + 0.6) * Math.cos(dzp * 0.25);
        const focalField = Math.exp(-((dist3d / (sahSpreadMm * lobeMod)) ** 2));

        // Dependent Sylvian fissure & basal cistern hyperdense tracking stripe
        const sideSign = perfPos.x < 0 ? -1 : 1;
        const sylvDist = Math.hypot(
          (wx - sideSign * 30) / 24,
          (wy - perfPos.y * 0.7) / 14,
          (wz - perfPos.z) / 9
        );
        const cisternDist = Math.hypot(wx / 16, (wy + 2) / 14, (wz - 4) / 8);
        const fissureWave = 0.65 + 0.35 * Math.sin(wx * 0.28 + wy * 0.22);
        const sylvianTrack = Math.exp(-sylvDist * sylvDist * 1.35) * fissureWave * 0.68;
        const basalTrack = Math.exp(-cisternDist * cisternDist * 1.5) * 0.55;

        const combined = clamp(Math.max(focalField, sylvianTrack, basalTrack), 0, 1);
        if (combined > 0.04) {
          const addedHu = combined * sahPeakBoost * (0.9 + 0.1 * hash2(px >> 1, py >> 1, 91));
          hu += addedHu;
          if (combined > sliceSahIntensityMax) sliceSahIntensityMax = combined;
          if (hu > peakSahHu) peakSahHu = hu;
        }
      } else if (!hasSah && wallTraumaEvents >= 2 && innerR2 <= 0.88 && !isBone && !isAir) {
        // Mild focal parenchymal contrast staining (+74..+82 HU) after repeated wall trauma without rupture
        const stainDist = Math.hypot((wx - (cx - 24)) / 10, (wy - cy) / 12, (wz - 14) / 10);
        if (stainDist < 1.6) {
          const stain = Math.exp(-stainDist * stainDist * 1.4) * 42;
          hu += stain;
          if (hu > peakStainHu) peakStainHu = hu;
        }
      }

      if (inDeepParenchyma && hu < 95 && hu > peakIntracranialHu) {
        peakIntracranialHu = hu;
      }

      // Brain window (W: 90, L: 40 HU) -> crisp radiological grayscale
      const norm = clamp((hu - BRAIN_WIN_LOW) / BRAIN_WINDOW_WIDTH, 0, 1);
      // Slight radial FOV edge feathering
      const edgeFade = radialFov > 0.94 ? clamp((0.985 - radialFov) / 0.045, 0, 1) : 1;
      const g = Math.round(norm * 255 * edgeFade);

      rgba[outIdx] = g;
      rgba[outIdx + 1] = g;
      rgba[outIdx + 2] = g;
      rgba[outIdx + 3] = 255;
    }
  }

  // Ensure reported peak hyperdensity reflects active SAH clearly even if scrolled slightly off the epicenter
  const reportedPeakHu = hasSah
    ? Math.max(
        Math.round(peakSahHu),
        sliceSahIntensityMax < 0.25 ? Math.round(42 + sahPeakBoost * 0.85) : 0
      )
    : wallTraumaEvents >= 2
      ? Math.max(74, Math.round(peakStainHu))
      : Math.round(clamp(peakIntracranialHu, 38, 62));

  let summaryText: string;
  if (hasSah) {
    const loc = perforation?.segmentName || 'intracranial bifurcation';
    summaryText = `Hyperdense SAH & contrast extravasation detected near ${loc} (${extravMl.toFixed(1)} mL, peak +${reportedPeakHu} HU).`;
  } else if (wallTraumaEvents >= 2) {
    summaryText = `Mild focal parenchymal contrast staining (+${reportedPeakHu} HU) without frank subarachnoid hemorrhage.`;
  } else {
    summaryText = 'No intracranial hemorrhage or contrast extravasation detected.';
  }

  return {
    width,
    height,
    rgba,
    peakHyperdensityHu: reportedPeakHu,
    sahDetected: hasSah,
    summaryText,
  };
}
