import { describe, expect, it } from 'vitest';
import {
  computeIflowMapFromGrids,
  iflowTtpToRgb,
  sampleIflowSummary,
  type IflowGridFrameInput,
} from '../iflowEngine';

function buildSyntheticDsaSequence(w: number, h: number, frameCount = 36): IflowGridFrameInput[] {
  const frames: IflowGridFrameInput[] = [];
  const baseVal = 204;

  // Region A (Proximal ICA): lower-center, peaks at t = 1.4s
  const ax = Math.round(w * 0.45);
  const ay = Math.round(h * 0.72);
  // Region B (Distal Cortical Vein): upper-right convexity, peaks at t = 5.2s
  const bx = Math.round(w * 0.34);
  const by = Math.round(h * 0.26);

  for (let k = 0; k < frameCount; k++) {
    const t = k * 0.2; // 0.0 .. 7.0 s
    const luma = new Uint8Array(w * h);
    const bolusA = k === 0 ? 0 : Math.exp(-0.5 * Math.pow((t - 1.4) / 0.55, 2));
    const bolusB = k === 0 ? 0 : Math.exp(-0.5 * Math.pow((t - 5.2) / 0.85, 2));

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        // Left collimation blade (0..7 px) stays black (< 20)
        if (x < 8) {
          luma[row + x] = 6;
          continue;
        }
        let v = baseVal;
        const dA = Math.hypot(x - ax, y - ay);
        if (dA < 10) {
          const profile = Math.max(0, 1 - dA / 10);
          v -= Math.round(145 * profile * bolusA);
        }
        const dB = Math.hypot(x - bx, y - by);
        if (dB < 12) {
          const profile = Math.max(0, 1 - dB / 12);
          v -= Math.round(110 * profile * bolusB);
        }
        luma[row + x] = Math.max(0, Math.min(255, v));
      }
    }
    frames.push({ luma, elapsedSec: t });
  }
  return frames;
}

describe('iflowEngine — Siemens syngo iFlow Parametric DSA', () => {
  it('maps TTP across the authentic crimson -> amber -> emerald -> blue/violet LUT', () => {
    const [rEarly, gEarly, bEarly] = iflowTtpToRgb(0.5, 7.5);
    expect(rEarly).toBeGreaterThan(200);
    expect(rEarly).toBeGreaterThan(bEarly * 3);

    const [rMid, gMid, bMid] = iflowTtpToRgb(2.5, 7.5);
    expect(rMid).toBeGreaterThan(160);
    expect(gMid).toBeGreaterThan(150);
    expect(bMid).toBeLessThan(80);

    const [rCap, gCap, bCap] = iflowTtpToRgb(4.4, 7.5);
    expect(gCap).toBeGreaterThan(150);
    expect(rCap).toBeLessThan(80);
    expect(bCap).toBeGreaterThan(100);

    const [rLate, gLate, bLate] = iflowTtpToRgb(7.2, 7.5);
    expect(bLate).toBeGreaterThan(180);
    expect(bLate).toBeGreaterThan(gLate * 2);
  });

  it('computes accurate pixel TTP, auto-seeds dual ROIs, and measures CCT cleanly', () => {
    const w = 160;
    const h = 128;
    const frames = buildSyntheticDsaSequence(w, h, 36);
    const map = computeIflowMapFromGrids(frames, w, h);

    // Static shutter pixel stays dark neutral
    const shutterOff = (64 * w + 2) * 4;
    expect(map.peakGrid[64 * w + 2]).toBe(0);
    expect(map.colorRgba[shutterOff]).toBeLessThan(20);

    // Static background pixel has zero optical density & calm dark-slate base
    const bgIdx = 64 * w + 120;
    expect(map.peakGrid[bgIdx]).toBe(0);
    expect(map.colorRgba[bgIdx * 4 + 2]).toBeGreaterThan(map.colorRgba[bgIdx * 4]);

    // Proximal ICA center peaks near 1.4 s with warm red-orange color
    const ax = Math.round(w * 0.45);
    const ay = Math.round(h * 0.72);
    const aIdx = ay * w + ax;
    expect(map.peakGrid[aIdx]).toBeGreaterThan(0.45);
    expect(Math.abs(map.ttpGrid[aIdx] - 1.4)).toBeLessThan(0.25);
    expect(map.colorRgba[aIdx * 4]).toBeGreaterThan(180);
    expect(map.colorRgba[aIdx * 4]).toBeGreaterThan(map.colorRgba[aIdx * 4 + 2] * 2);

    // Distal cortical vein center peaks near 5.2 s with cool cyan-blue color
    const bx = Math.round(w * 0.34);
    const by = Math.round(h * 0.26);
    const bIdx = by * w + bx;
    expect(map.peakGrid[bIdx]).toBeGreaterThan(0.32);
    expect(Math.abs(map.ttpGrid[bIdx] - 5.2)).toBeLessThan(0.3);
    expect(map.colorRgba[bIdx * 4 + 2]).toBeGreaterThan(150);

    // Auto-seeded ROIs lock onto the proximal arterial & distal venous regions automatically
    expect(Math.abs(map.defaultRoi1.nx - 0.45)).toBeLessThan(0.08);
    expect(Math.abs(map.defaultRoi1.ny - 0.72)).toBeLessThan(0.08);
    expect(Math.abs(map.defaultRoi2.nx - 0.34)).toBeLessThan(0.08);
    expect(Math.abs(map.defaultRoi2.ny - 0.26)).toBeLessThan(0.08);

    // Dual-ROI Time-Density Curve summary reports accurate Cerebral Circulation Time (~3.8 s)
    const summary = sampleIflowSummary(map, map.defaultRoi1, map.defaultRoi2);
    expect(summary.roi1.samples.length).toBe(36);
    expect(summary.roi2.samples.length).toBe(36);
    expect(Math.abs(summary.roi1.ttpSec - 1.4)).toBeLessThan(0.25);
    expect(Math.abs(summary.roi2.ttpSec - 5.2)).toBeLessThan(0.3);
    expect(summary.cctSec).toBeGreaterThan(3.3);
    expect(summary.cctSec).toBeLessThan(4.3);
    expect(Math.max(...summary.roi1.samples.map((s) => s.v))).toBeCloseTo(1, 2);
  });

  it('completes a full 260x208 32-frame iFlow analysis well under budget', () => {
    const frames = buildSyntheticDsaSequence(260, 208, 32);
    const t0 = performance.now();
    const map = computeIflowMapFromGrids(frames, 260, 208);
    const summary = sampleIflowSummary(map, map.defaultRoi1, map.defaultRoi2);
    const elapsedMs = performance.now() - t0;
    expect(summary.cctSec).toBeGreaterThan(2.5);
    expect(elapsedMs).toBeLessThan(350);
  });
});
