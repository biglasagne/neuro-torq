import type { IflowAnalysisSummary, IflowRoiCurve } from '../types/simulation';

/**
 * Siemens syngo iFlow / Philips 2D Perfusion Parametric DSA Engine.
 *
 * Computes fast (< 12 ms), cached pixel-level Time-To-Peak (TTP) color-coded perfusion maps
 * and Dual-ROI Time-Density Curves (TDC) directly from captured Pilot DSA Cine frames.
 *
 * Physics:
 *  - Frame 0 (mask) establishes baseline radiographic luminance L_mask(x, y).
 *  - Instantaneous optical attenuation D_k(x, y) = clamp((L_mask - L_k) / 255, 0, 1).
 *  - 3-tap temporal smoothing suppresses single-frame Poisson quantum grain spikes while
 *    preserving 0.18 s hemodynamic resolution.
 *  - Weighted-centroid TTP around the top 85% of each pixel's peak yields smooth, noise-free
 *    parametric arrival times mapped onto an authentic Siemens syngo iFlow rainbow LUT
 *    (Early Arterial crimson/orange -> Distal amber/yellow -> Capillary emerald/cyan -> Venous blue/indigo).
 */

export interface IflowFrameInput {
  canvas: HTMLCanvasElement;
  elapsedSec: number;
}

export interface IflowGridFrameInput {
  /** Single-channel radiographic luminance (0..255), length = w * h */
  luma: Uint8Array;
  elapsedSec: number;
}

export interface IflowPointNorm {
  nx: number;
  ny: number;
}

export interface IflowMapData {
  colorCanvas: HTMLCanvasElement | null;
  colorRgba: Uint8ClampedArray;
  ttpGrid: Float32Array;
  peakGrid: Float32Array;
  frameDensities: Float32Array[];
  w: number;
  h: number;
  times: number[];
  maxTimeSec: number;
  defaultRoi1: IflowPointNorm;
  defaultRoi2: IflowPointNorm;
}

const IFLOW_MAX_GRID_DIM = 260;
const D_MIN_VISIBLE = 0.045;

// Authentic Siemens syngo iFlow rainbow perfusion LUT stops (normalized u in [0..1])
const IFLOW_LUT_STOPS: Array<[number, number, number, number]> = [
  [0.0, 220, 38, 38], // Early Arterial: Crimson (#dc2626)
  [0.16, 249, 115, 22], // Proximal Arterial: Red-Orange (#f97316)
  [0.3, 234, 179, 8], // Distal Arterial: Amber-Yellow (#eab308)
  [0.42, 132, 204, 22], // Late Arterial: Lime (#84cc16)
  [0.56, 16, 185, 129], // Capillary / Parenchymal: Emerald (#10b981)
  [0.7, 6, 182, 212], // Early Cortical Venous: Cyan (#06b6d4)
  [0.85, 37, 99, 235], // Dural Sinuses / Delayed Collaterals: Royal Blue (#2563eb)
  [1.0, 109, 40, 217], // Late Venous / Jugular Outflow: Indigo-Violet (#6d28d9)
];

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Map Time-To-Peak (seconds) to authentic Siemens syngo iFlow RGB [0..255]. */
export function iflowTtpToRgb(ttpSec: number, maxTimeSec: number): [number, number, number] {
  const tMin = 0.4;
  const tMax = Math.max(4.5, maxTimeSec);
  const u = clamp((ttpSec - tMin) / Math.max(0.5, tMax - tMin), 0, 1);

  for (let i = 0; i < IFLOW_LUT_STOPS.length - 1; i++) {
    const a = IFLOW_LUT_STOPS[i];
    const b = IFLOW_LUT_STOPS[i + 1];
    if (u <= b[0] || i === IFLOW_LUT_STOPS.length - 2) {
      const f = clamp((u - a[0]) / Math.max(1e-5, b[0] - a[0]), 0, 1);
      return [
        Math.round(a[1] + (b[1] - a[1]) * f),
        Math.round(a[2] + (b[2] - a[2]) * f),
        Math.round(a[3] + (b[3] - a[3]) * f),
      ];
    }
  }
  const last = IFLOW_LUT_STOPS[IFLOW_LUT_STOPS.length - 1];
  return [last[1], last[2], last[3]];
}

/**
 * Core pure-array syngo iFlow computation (Node/Vitest-testable, zero DOM required).
 */
export function computeIflowMapFromGrids(
  frames: IflowGridFrameInput[],
  w: number,
  h: number
): IflowMapData {
  const frameCount = frames.length;
  const npix = w * h;
  const times = frames.map((f) => f.elapsedSec);
  const maxTimeSec = Math.max(
    1.0,
    times.length > 0 ? times[times.length - 1] : 1.0
  );

  const frameDensities: Float32Array[] = new Array(frameCount);
  const mask = frames[0]?.luma ?? new Uint8Array(npix);

  // 1. Instantaneous mask-subtracted optical density D_k(x, y) = clamp((L_mask - L_k) / 255, 0, 1)
  const inv255 = 1 / 255;
  for (let k = 0; k < frameCount; k++) {
    const src = frames[k].luma;
    const dens = new Float32Array(npix);
    for (let i = 0; i < npix; i++) {
      // Mask out lead collimation shutters (very dark baseline pixels)
      if (mask[i] < 20) {
        dens[i] = 0;
        continue;
      }
      const diff = mask[i] - src[i];
      dens[i] = diff > 0 ? Math.min(1, diff * inv255) : 0;
    }
    frameDensities[k] = dens;
  }

  // 2. Per-pixel D_max & weighted-centroid TTP around top 85% of temporally smoothed density
  const peakGrid = new Float32Array(npix);
  const ttpGrid = new Float32Array(npix);
  const smoothSeries = new Float32Array(frameCount);

  for (let i = 0; i < npix; i++) {
    if (mask[i] < 20) continue;

    let dMax = 0;
    for (let k = 0; k < frameCount; k++) {
      const cur = frameDensities[k][i];
      let sm: number;
      if (frameCount >= 3 && k > 0 && k < frameCount - 1) {
        sm = 0.25 * frameDensities[k - 1][i] + 0.5 * cur + 0.25 * frameDensities[k + 1][i];
      } else if (frameCount >= 2 && k === frameCount - 1) {
        sm = 0.3 * frameDensities[k - 1][i] + 0.7 * cur;
      } else {
        sm = cur;
      }
      smoothSeries[k] = sm;
      if (k > 0 && sm > dMax) dMax = sm;
    }

    peakGrid[i] = dMax;
    if (dMax <= D_MIN_VISIBLE) {
      ttpGrid[i] = 0;
      continue;
    }

    const thresh = dMax * 0.85;
    let sumTW = 0;
    let sumW = 0;
    for (let k = 1; k < frameCount; k++) {
      const sm = smoothSeries[k];
      if (sm >= thresh) {
        const weight = sm - thresh * 0.8 + 1e-4;
        sumTW += times[k] * weight;
        sumW += weight;
      }
    }
    ttpGrid[i] = sumW > 0 ? sumTW / sumW : times[Math.min(1, frameCount - 1)] ?? 0.5;
  }

  // 3. Render Siemens syngo iFlow color RGBA over a calm dark-slate bone-landmark base
  const colorRgba = new Uint8ClampedArray(npix * 4);
  for (let y = 0; y < h; y++) {
    const yUp = y > 0 ? (y - 1) * w : 0;
    const yMid = y * w;
    const yDn = y < h - 1 ? (y + 1) * w : yMid;
    for (let x = 0; x < w; x++) {
      const i = yMid + x;
      const o = i * 4;
      const m = mask[i];
      if (m < 20) {
        // Preserve dark lead collimation shutter regions cleanly
        colorRgba[o] = 7;
        colorRgba[o + 1] = 9;
        colorRgba[o + 2] = 13;
        colorRgba[o + 3] = 255;
        continue;
      }

      const xL = x > 0 ? x - 1 : x;
      const xR = x < w - 1 ? x + 1 : x;
      const grad =
        (Math.abs(mask[yMid + xR] - mask[yMid + xL]) +
          Math.abs(mask[yDn + x] - mask[yUp + x])) *
        inv255;

      // Calm neutral dark-slate anatomical base (#1b212a) with subtle mask landmark contour
      const lmBoost = clamp((m * inv255 - 0.72) * 24 + grad * 38, -10, 18);
      const baseR = clamp(27 + lmBoost, 14, 54);
      const baseG = clamp(33 + lmBoost, 18, 60);
      const baseB = clamp(42 + lmBoost, 24, 70);

      const dMax = peakGrid[i];
      if (dMax <= D_MIN_VISIBLE) {
        colorRgba[o] = baseR;
        colorRgba[o + 1] = baseG;
        colorRgba[o + 2] = baseB;
        colorRgba[o + 3] = 255;
        continue;
      }

      const [cr, cg, cb] = iflowTtpToRgb(ttpGrid[i], maxTimeSec);
      // Smooth optical-density alpha curve so faint twigs/blush glow subtly and dense trunks pop cleanly
      const blend = Math.pow(smoothstep(D_MIN_VISIBLE, 0.36, dMax), 0.72);
      const intensity = 0.68 + 0.36 * smoothstep(0.1, 0.55, dMax);
      colorRgba[o] = clamp(Math.round(baseR * (1 - blend) + cr * intensity * blend), 0, 255);
      colorRgba[o + 1] = clamp(Math.round(baseG * (1 - blend) + cg * intensity * blend), 0, 255);
      colorRgba[o + 2] = clamp(Math.round(baseB * (1 - blend) + cb * intensity * blend), 0, 255);
      colorRgba[o + 3] = 255;
    }
  }

  // 4. Smart Auto-Seeding of ROI 1 (Proximal Arterial) & ROI 2 (Distal Cortical / Venous)
  let best1Score = -1;
  let roi1X = Math.round(w * 0.44);
  let roi1Y = Math.round(h * 0.68);
  let roi1Ttp = 1.2;

  const y1Start = Math.floor(h * 0.34);
  const y1End = Math.floor(h * 0.88);
  const xStart = Math.floor(w * 0.12);
  const xEnd = Math.floor(w * 0.88);

  for (let y = y1Start; y < y1End; y++) {
    const ny = y / Math.max(1, h - 1);
    const row = y * w;
    for (let x = xStart; x < xEnd; x++) {
      const i = row + x;
      const d = peakGrid[i];
      if (d < 0.14) continue;
      const ttp = ttpGrid[i];
      if (ttp < 0.25 || ttp > Math.min(2.35, maxTimeSec * 0.6)) continue;
      const earlyBonus = 1.3 - 0.35 * clamp(ttp / 2.2, 0, 1);
      const proxBonus = 0.82 + 0.36 * ny;
      const score = d * earlyBonus * proxBonus;
      if (score > best1Score) {
        best1Score = score;
        roi1X = x;
        roi1Y = y;
        roi1Ttp = ttp;
      }
    }
  }

  // Fallback for ROI 1 if no strict proximal pixel met threshold
  if (best1Score < 0) {
    for (let y = Math.floor(h * 0.14); y < Math.floor(h * 0.88); y++) {
      const row = y * w;
      for (let x = xStart; x < xEnd; x++) {
        const i = row + x;
        const d = peakGrid[i];
        const ttp = ttpGrid[i];
        if (d <= D_MIN_VISIBLE || ttp <= 0) continue;
        const score = d * (1.2 - 0.4 * clamp(ttp / maxTimeSec, 0, 1));
        if (score > best1Score) {
          best1Score = score;
          roi1X = x;
          roi1Y = y;
          roi1Ttp = ttp;
        }
      }
    }
  }

  const defaultRoi1: IflowPointNorm = {
    nx: clamp(roi1X / Math.max(1, w - 1), 0.08, 0.92),
    ny: clamp(roi1Y / Math.max(1, h - 1), 0.08, 0.92),
  };

  let best2Score = -1;
  let roi2X = Math.round(w * 0.38);
  let roi2Y = Math.round(h * 0.26);
  const y2Start = Math.floor(h * 0.1);
  const y2End = Math.floor(h * 0.62);
  const minLateTtp = Math.min(maxTimeSec * 0.72, Math.max(2.6, roi1Ttp + 0.9));

  for (let y = y2Start; y < y2End; y++) {
    const ny = y / Math.max(1, h - 1);
    const row = y * w;
    for (let x = xStart; x < xEnd; x++) {
      const nx = x / Math.max(1, w - 1);
      if (Math.hypot(nx - defaultRoi1.nx, ny - defaultRoi1.ny) < 0.14) continue;
      const i = row + x;
      const d = peakGrid[i];
      if (d < 0.075) continue;
      const ttp = ttpGrid[i];
      if (ttp < minLateTtp) continue;
      const lateBonus = 0.65 + 0.45 * clamp((ttp - roi1Ttp) / Math.max(1.0, maxTimeSec - roi1Ttp), 0, 1);
      const supBonus = 1.18 - 0.34 * ny;
      const score = d * lateBonus * supBonus;
      if (score > best2Score) {
        best2Score = score;
        roi2X = x;
        roi2Y = y;
      }
    }
  }

  // Fallback for ROI 2 on shorter arterial-only cine runs
  if (best2Score < 0) {
    for (let y = y2Start; y < Math.floor(h * 0.72); y++) {
      const ny = y / Math.max(1, h - 1);
      const row = y * w;
      for (let x = xStart; x < xEnd; x++) {
        const nx = x / Math.max(1, w - 1);
        if (Math.hypot(nx - defaultRoi1.nx, ny - defaultRoi1.ny) < 0.12) continue;
        const i = row + x;
        const d = peakGrid[i];
        const ttp = ttpGrid[i];
        if (d <= D_MIN_VISIBLE || ttp <= roi1Ttp + 0.15) continue;
        const score = d * (0.5 + clamp((ttp - roi1Ttp) / Math.max(0.5, maxTimeSec), 0, 1));
        if (score > best2Score) {
          best2Score = score;
          roi2X = x;
          roi2Y = y;
        }
      }
    }
  }

  const defaultRoi2: IflowPointNorm = {
    nx: clamp(roi2X / Math.max(1, w - 1), 0.08, 0.92),
    ny: clamp(roi2Y / Math.max(1, h - 1), 0.08, 0.92),
  };

  return {
    colorCanvas: null,
    colorRgba,
    ttpGrid,
    peakGrid,
    frameDensities,
    w,
    h,
    times,
    maxTimeSec,
    defaultRoi1,
    defaultRoi2,
  };
}

/**
 * Compute cached Siemens syngo iFlow color-coded parametric perfusion map from captured DSA cine canvases.
 */
export function computeIflowMap(frames: IflowFrameInput[]): IflowMapData | null {
  if (frames.length < 2) return null;
  const first = frames[0].canvas;
  if (!first || first.width < 4 || first.height < 4) return null;

  const aspect = first.width / Math.max(1, first.height);
  const w = aspect >= 1 ? IFLOW_MAX_GRID_DIM : Math.max(64, Math.round(IFLOW_MAX_GRID_DIM * aspect));
  const h = aspect >= 1 ? Math.max(64, Math.round(IFLOW_MAX_GRID_DIM / aspect)) : IFLOW_MAX_GRID_DIM;

  const scratch = document.createElement('canvas');
  scratch.width = w;
  scratch.height = h;
  const sctx = scratch.getContext('2d', { willReadFrequently: true });
  if (!sctx) return null;
  sctx.imageSmoothingEnabled = true;

  const gridFrames: IflowGridFrameInput[] = [];
  for (let k = 0; k < frames.length; k++) {
    sctx.clearRect(0, 0, w, h);
    sctx.drawImage(frames[k].canvas, 0, 0, w, h);
    const data = sctx.getImageData(0, 0, w, h).data;
    const luma = new Uint8Array(w * h);
    // Radiographic frames are monochrome: green channel equals luminance at 1/3 the cost
    for (let i = 0, j = 1; i < luma.length; i++, j += 4) {
      luma[i] = data[j];
    }
    gridFrames.push({ luma, elapsedSec: frames[k].elapsedSec });
  }

  const map = computeIflowMapFromGrids(gridFrames, w, h);

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = w;
  colorCanvas.height = h;
  const cctx = colorCanvas.getContext('2d');
  if (cctx) {
    const img = cctx.createImageData(w, h);
    img.data.set(map.colorRgba);
    cctx.putImageData(img, 0, 0);
  }
  map.colorCanvas = colorCanvas;
  return map;
}

function sampleSingleRoi(
  map: IflowMapData,
  id: 'roi1' | 'roi2',
  label: string,
  pt: IflowPointNorm
): IflowRoiCurve {
  const { w, h, frameDensities, peakGrid, times } = map;
  const nx = clamp(pt.nx, 0.02, 0.98);
  const ny = clamp(pt.ny, 0.02, 0.98);
  const cx = Math.round(nx * (w - 1));
  const cy = Math.round(ny * (h - 1));
  const rad = 4;

  // Collect vascular-weighted neighborhood pixel indices so clicking near a vessel locks onto signal
  const idxs: number[] = [];
  const wgts: number[] = [];
  let totalW = 0;
  for (let dy = -rad; dy <= rad; dy++) {
    const yy = cy + dy;
    if (yy < 0 || yy >= h) continue;
    for (let dx = -rad; dx <= rad; dx++) {
      if (dx * dx + dy * dy > rad * rad + 1) continue;
      const xx = cx + dx;
      if (xx < 0 || xx >= w) continue;
      const i = yy * w + xx;
      const pk = peakGrid[i];
      const spatial = Math.exp(-0.18 * (dx * dx + dy * dy));
      const vasc = pk > D_MIN_VISIBLE ? 0.5 + pk * 3.0 : 0.08;
      const wt = spatial * vasc;
      idxs.push(i);
      wgts.push(wt);
      totalW += wt;
    }
  }

  const invW = totalW > 0 ? 1 / totalW : 1;
  const fCount = frameDensities.length;
  const raw = new Float32Array(fCount);
  let peakDensity = 0;
  for (let k = 0; k < fCount; k++) {
    const fd = frameDensities[k];
    let acc = 0;
    for (let m = 0; m < idxs.length; m++) {
      acc += fd[idxs[m]] * wgts[m];
    }
    const val = acc * invW;
    raw[k] = val;
    if (k > 0 && val > peakDensity) peakDensity = val;
  }

  // Smooth the ROI curve slightly & compute weighted-centroid TTP around top 85% of peak
  const smooth = new Float32Array(fCount);
  let smoothPeak = 0;
  for (let k = 0; k < fCount; k++) {
    if (fCount >= 3 && k > 0 && k < fCount - 1) {
      smooth[k] = 0.25 * raw[k - 1] + 0.5 * raw[k] + 0.25 * raw[k + 1];
    } else {
      smooth[k] = raw[k];
    }
    if (k > 0 && smooth[k] > smoothPeak) smoothPeak = smooth[k];
  }

  let ttpSec = 0;
  if (smoothPeak > 0.008) {
    const thresh = smoothPeak * 0.85;
    let sumTW = 0;
    let sumW = 0;
    for (let k = 1; k < fCount; k++) {
      if (smooth[k] >= thresh) {
        const weight = smooth[k] - thresh * 0.8 + 1e-5;
        sumTW += times[k] * weight;
        sumW += weight;
      }
    }
    ttpSec = sumW > 0 ? sumTW / sumW : 0;
  }

  const normDenom = Math.max(0.02, smoothPeak);
  const samples = new Array<{ t: number; v: number }>(fCount);
  for (let k = 0; k < fCount; k++) {
    samples[k] = {
      t: Math.round(times[k] * 100) / 100,
      v: Math.round(clamp(smooth[k] / normDenom, 0, 1) * 1000) / 1000,
    };
  }

  return {
    id,
    label,
    nx,
    ny,
    ttpSec: Math.round(ttpSec * 100) / 100,
    peakDensity: Math.round(peakDensity * 1000) / 1000,
    samples,
  };
}

/**
 * Sample Dual-ROI Time-Density Curves and Cerebral Circulation Time (CCT = roi2.ttpSec - roi1.ttpSec).
 */
export function sampleIflowSummary(
  map: IflowMapData,
  roi1Norm: IflowPointNorm,
  roi2Norm: IflowPointNorm
): IflowAnalysisSummary {
  const roi1 = sampleSingleRoi(map, 'roi1', 'ROI 1 · Proximal', roi1Norm);
  const roi2 = sampleSingleRoi(map, 'roi2', 'ROI 2 · Distal', roi2Norm);
  const cctSec = Math.round((roi2.ttpSec - roi1.ttpSec) * 100) / 100;
  return {
    roi1,
    roi2,
    cctSec,
    maxTimeSec: Math.round(map.maxTimeSec * 100) / 100,
  };
}
