/**
 * NeuroVIST v8 — Cranial ALARA Entrance Peak Skin Dose (PSD) Tracker (*Siemens CAREguard*)
 *
 * Accumulates real-time biplane (Plane A + Plane B) entrance skin dose in mGy onto an
 * 18 × 9 cranial projection map (azimuth -135°..+135° × elevation -45°..+45°), modeling:
 *   - Pulsed fluoroscopy (~0.38 mGy/s) vs DSA acquisition (~3.8 mGy/s)
 *   - Automatic Exposure Control (AEC) obliquity & small-FOV inverse-magnification boosts
 *   - Collimation shutter footprint shrinkage & backscatter reduction
 *   - Deterministic ALARA skin-dose guidance at 800 mGy and 2000 mGy thresholds
 */
import type { CArmAngles, SkinDoseMapState } from '../types/simulation';

export const SKIN_DOSE_COLS = 18;
export const SKIN_DOSE_ROWS = 9;

const AZ_MIN_DEG = -135;
const AZ_MAX_DEG = 135;
const EL_MIN_DEG = -45;
const EL_MAX_DEG = 45;
const AZ_STEP_DEG = (AZ_MAX_DEG - AZ_MIN_DEG) / SKIN_DOSE_COLS; // 15°
const EL_STEP_DEG = (EL_MAX_DEG - EL_MIN_DEG) / SKIN_DOSE_ROWS; // 10°

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function createInitialSkinDoseMap(): SkinDoseMapState {
  return {
    cols: SKIN_DOSE_COLS,
    rows: SKIN_DOSE_ROWS,
    gridMgy: new Float32Array(SKIN_DOSE_COLS * SKIN_DOSE_ROWS),
    peakSkinDoseMgy: 0,
    hotspotLaoRaoDeg: 0,
    hotspotCranCaudDeg: 0,
    alaraAdvice: null,
  };
}

function depositPlaneEntranceDose(
  grid: Float32Array,
  angles: CArmAngles,
  dtSec: number,
  baseRateMgyPerSec: number,
  planeWeight: number
): void {
  const centerAz = clamp(angles.laoRao, AZ_MIN_DEG, AZ_MAX_DEG);
  const centerEl = clamp(angles.cranCaud, EL_MIN_DEG, EL_MAX_DEG);

  // Collimation blade closure (0 = wide open, 0.42 = tightly collimated)
  const openX = clamp(1 - angles.collimationX * 1.9, 0.16, 1.0);
  const openY = clamp(1 - angles.collimationY * 1.9, 0.16, 1.0);

  // AEC inverse-magnification factor (smaller FOV raises entrance dose rate)
  const fovScale = clamp(angles.fovCm / 22, 0.45, 1.5);
  const fovDoseBoost = clamp(Math.pow(22 / Math.max(10, angles.fovCm), 1.25), 0.65, 2.3);

  // Steeper obliquity traverses longer cranial/petrous pathlength -> AEC increases mA/kVp
  const obliquityBoost =
    1 +
    0.42 * Math.pow(Math.abs(angles.laoRao) / 90, 1.35) +
    0.32 * Math.pow(Math.abs(angles.cranCaud) / 45, 1.25);

  // Tight collimation reduces tissue backscatter factor (BSF) at skin entrance
  const backscatterFactor = 0.68 + 0.32 * openX * openY;

  const peakDoseIncrement =
    baseRateMgyPerSec * planeWeight * fovDoseBoost * obliquityBoost * backscatterFactor * dtSec;

  // Angular Gaussian beam footprint scaled by FOV and collimation openness
  const sigmaAz = Math.max(7.0, 21.0 * fovScale * openX);
  const sigmaEl = Math.max(5.5, 16.5 * fovScale * openY);
  const invTwoSigAz2 = 1 / (2 * sigmaAz * sigmaAz);
  const invTwoSigEl2 = 1 / (2 * sigmaEl * sigmaEl);

  for (let r = 0; r < SKIN_DOSE_ROWS; r++) {
    const cellEl = EL_MIN_DEG + (r + 0.5) * EL_STEP_DEG;
    const dEl = cellEl - centerEl;
    const ey = Math.exp(-dEl * dEl * invTwoSigEl2);
    if (ey < 0.005) continue;
    const rowOff = r * SKIN_DOSE_COLS;

    for (let c = 0; c < SKIN_DOSE_COLS; c++) {
      const cellAz = AZ_MIN_DEG + (c + 0.5) * AZ_STEP_DEG;
      const dAz = cellAz - centerAz;
      const ex = Math.exp(-dAz * dAz * invTwoSigAz2);
      if (ex < 0.005) continue;
      grid[rowOff + c] += peakDoseIncrement * ex * ey;
    }
  }
}

export function accumulateSkinDose(
  prev: SkinDoseMapState | undefined,
  planeA: CArmAngles,
  planeB: CArmAngles,
  dtSec: number,
  fluoroOn: boolean,
  dsaActive: boolean
): SkinDoseMapState {
  const base = prev ?? createInitialSkinDoseMap();
  if ((!fluoroOn && !dsaActive) || dtSec <= 0) {
    return base;
  }

  const clampedDt = clamp(dtSec, 0, 0.5);
  const nextGrid = new Float32Array(base.gridMgy);
  const baseRate = dsaActive ? 3.8 : 0.38; // mGy/s per frontal plane

  // Plane A (Frontal) + Plane B (Lateral) simultaneous biplane entrance deposition
  depositPlaneEntranceDose(nextGrid, planeA, clampedDt, baseRate, 1.0);
  depositPlaneEntranceDose(nextGrid, planeB, clampedDt, baseRate, 0.92);

  let peakMgy = 0;
  let peakCol = Math.floor(SKIN_DOSE_COLS / 2);
  let peakRow = Math.floor(SKIN_DOSE_ROWS / 2);

  for (let r = 0; r < SKIN_DOSE_ROWS; r++) {
    const rowOff = r * SKIN_DOSE_COLS;
    for (let c = 0; c < SKIN_DOSE_COLS; c++) {
      const val = nextGrid[rowOff + c];
      if (val > peakMgy) {
        peakMgy = val;
        peakCol = c;
        peakRow = r;
      }
    }
  }

  const hotspotLaoRaoDeg = Math.round(AZ_MIN_DEG + (peakCol + 0.5) * AZ_STEP_DEG);
  const hotspotCranCaudDeg = Math.round(EL_MIN_DEG + (peakRow + 0.5) * EL_STEP_DEG);

  let alaraAdvice: string | null = null;
  if (peakMgy >= 2000) {
    const shiftDir = hotspotLaoRaoDeg >= 0 ? '20° RAO' : '20° LAO';
    alaraAdvice = `Peak skin dose ≥ 2.0 Gy (erythema threshold) — shift Plane A ${shiftDir}, tighten collimation, and limit DSA runs.`;
  } else if (peakMgy >= 800) {
    const shiftDir = hotspotLaoRaoDeg >= 0 ? '15° RAO' : '15° LAO';
    alaraAdvice = `Peak skin dose approaching 1 Gy — shift Plane A ${shiftDir} or tighten collimation.`;
  }

  return {
    cols: SKIN_DOSE_COLS,
    rows: SKIN_DOSE_ROWS,
    gridMgy: nextGrid,
    peakSkinDoseMgy: Math.round(peakMgy * 10) / 10,
    hotspotLaoRaoDeg,
    hotspotCranCaudDeg,
    alaraAdvice,
  };
}
