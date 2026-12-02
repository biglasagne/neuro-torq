import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Check, RotateCcw } from 'lucide-react';
import { Button, RichHint, cx } from './ui';
import { DEVICE_META } from '../data/glossary';
import { branchHintFor, routeToClotNames } from '../engine/coach';
import type {
  CArmAngles,
  ClinicalCase,
  DeviceState,
  DsaCineFrameMeta,
  FluoroMode,
  IflowAnalysisSummary,
  SimulationState,
  VascularGraph,
  Vec3,
  VesselTerritory,
} from '../types/simulation';
import {
  CArmProjectionCamera,
  createCArmCamera,
  projectPoint3DTo2D,
  renderSkullDRRBuffer,
} from '../engine/drrProjection';
import { renderGpuDrrToContext } from '../engine/webglDrrEngine';
import {
  isGpuAngioActive,
  renderGpuAngioFrameToContext,
} from '../engine/webglAngioRenderer';
import {
  computeIflowMap,
  iflowTtpToRgb,
  sampleIflowSummary,
  type IflowMapData,
  type IflowPointNorm,
} from '../engine/iflowEngine';

export interface FluoroscopyViewportProps {
  planeLabel: 'PLANE A — FRONTAL' | 'PLANE B — LATERAL';
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  angles: CArmAngles;
  onChangeAngles: (next: CArmAngles) => void;
  compact?: boolean;
  /**
   * Show the full technical read-outs (field of view, kV / mA, frame rate, patient tag,
   * vessel shift). Off by default: a newcomer only needs plane, mode, beam and device.
   */
  detailedHud?: boolean;
  cineRunId?: number;
  cineReplayIndex?: number | null;
  onCineFramesChange?: (frames: DsaCineFrameMeta[]) => void;
  cineRoadmapGetterRef?: React.MutableRefObject<
    ((frameIndex: number) => Record<string, number> | null) | null
  >;
  iflowActive?: boolean;
  onIflowSummaryChange?: (summary: IflowAnalysisSummary | null) => void;
  onDsaKeyframeCaptured?: (kind: 'baseline' | 'control', dataUrl: string) => void;
}

interface CapturedCineFrame {
  canvas: HTMLCanvasElement;
  elapsedSec: number;
  phase: DsaCineFrameMeta['phase'];
  roadmapSnapshot: Record<string, number> | null;
}

// ============================================================================
// Pre-baked Two-Scale CsI Radiographic Quantum Mottle Tiles (zero per-frame alloc)
// ============================================================================

const NOISE_TILE_COUNT = 8;
const NOISE_TILE_SIZE = 256;
let cachedNoiseTiles: HTMLCanvasElement[] | null = null;

function getNoiseTiles(): HTMLCanvasElement[] {
  if (cachedNoiseTiles) return cachedNoiseTiles;
  const tiles: HTMLCanvasElement[] = [];
  let seed = 0x9e3779b9;
  const nextRand = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return ((seed >>> 0) & 0xffff) / 65535;
  };
  const sz = NOISE_TILE_SIZE;
  const fine = new Float32Array(sz * sz);

  for (let t = 0; t < NOISE_TILE_COUNT; t++) {
    // Pass 1: zero-mean approximate Gaussian/Poisson photon fluctuation field
    for (let i = 0; i < fine.length; i++) {
      fine[i] = (nextRand() + nextRand() + nextRand() - 1.5) * 0.92;
    }
    const c = document.createElement('canvas');
    c.width = sz;
    c.height = sz;
    const ctx = c.getContext('2d');
    if (ctx) {
      const img = ctx.createImageData(sz, sz);
      const d = img.data;
      // Pass 2: combine fine single-pixel Poisson noise (60%) + 2px CsI phosphor-correlated
      // neighborhood average (40%) for authentic flat-panel radiographic quantum mottle
      for (let y = 0; y < sz; y++) {
        const yUp = ((y - 1 + sz) & (sz - 1)) * sz;
        const yMid = y * sz;
        const yDn = ((y + 1) & (sz - 1)) * sz;
        for (let x = 0; x < sz; x++) {
          const xL = (x - 1 + sz) & (sz - 1);
          const xR = (x + 1) & (sz - 1);
          const f = fine[yMid + x];
          const corr =
            (f * 2 +
              fine[yMid + xL] +
              fine[yMid + xR] +
              fine[yUp + x] +
              fine[yDn + x] +
              (fine[yUp + xL] + fine[yUp + xR] + fine[yDn + xL] + fine[yDn + xR]) * 0.5) *
            0.125;
          const combined = f * 0.6 + corr * 0.4;
          const bright = combined >= 0;
          // Authentic CsI grain leans subtly toward dark radiographic speckle
          const mag = Math.min(1, Math.abs(combined) * (bright ? 0.95 : 1.12));
          const o = (yMid + x) * 4;
          d[o] = bright ? 250 : 6;
          d[o + 1] = bright ? 252 : 8;
          d[o + 2] = bright ? 255 : 12;
          d[o + 3] = Math.round(mag * 116);
        }
      }
      ctx.putImageData(img, 0, 0);
    }
    tiles.push(c);
  }
  cachedNoiseTiles = tiles;
  return tiles;
}

// ============================================================================
// Small math / formatting helpers
// ============================================================================

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function normalize3(v: Vec3): Vec3 {
  const l = Math.hypot(v.x, v.y, v.z);
  if (l < 1e-6) return { x: 0, y: 0, z: 1 };
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x };
}

/** "LAO 30° · CRAN 10°"; a straight-on view reads "AP", a pure lateral "LAO 90°". */
function formatArmAngle(angles: CArmAngles): string {
  const lr = Math.round(angles.laoRao);
  const cc = Math.round(angles.cranCaud);
  const parts = [Math.abs(lr) < 1 ? 'AP' : lr > 0 ? `LAO ${lr}°` : `RAO ${Math.abs(lr)}°`];
  if (Math.abs(cc) >= 1) parts.push(cc > 0 ? `CRAN ${cc}°` : `CAUD ${Math.abs(cc)}°`);
  return parts.join(' · ');
}

// ----------------------------------------------------------------------------
// Chrome drawn on the canvas (label plates, markers, teaching overlay).
// "Graphite & Mint" token values; the X-ray picture itself never uses these.
// ----------------------------------------------------------------------------
const CHROME_FONT_FAMILY = '"Geist Mono Variable", ui-monospace, monospace';
const CHROME_LABEL_FONT = `500 10px ${CHROME_FONT_FAMILY}`;
const CHROME_MARKER_FONT = `600 10px ${CHROME_FONT_FAMILY}`;
const CHROME_PLATE = 'rgba(15, 15, 14, 0.8)';
const CHROME_HALO = 'rgba(15, 15, 14, 0.85)';
const CHROME_FRAME = 'rgba(62, 62, 58, 0.9)';
const CHROME_TEXT = '#c9c9c2';
const CHROME_TEXT_DIM = '#8c8c85';
/** Flow-map markers; the time-density chart draws its two curves in the same colours. */
const ROI_1_COLOR = '#f5b544';
const ROI_2_COLOR = '#7cb8f2';
/** Teaching overlay: arteries that are flowing / blocked beyond the clot (r, g, b). */
const OVERLAY_FLOWING_RGB = '124, 184, 242';
const OVERLAY_BLOCKED_RGB = '140, 140, 133';

function fillPlate(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r = 4
): void {
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
  ctx.fillStyle = CHROME_PLATE;
  ctx.fill();
}

function getOrientationLabels(camera: CArmProjectionCamera) {
  const ux = camera.u.x;
  const uy = camera.u.y;
  let right: string;
  let left: string;
  if (Math.abs(ux) >= Math.abs(uy)) {
    right = ux >= 0 ? 'L' : 'R';
    left = ux >= 0 ? 'R' : 'L';
  } else {
    right = uy >= 0 ? 'P' : 'A';
    left = uy >= 0 ? 'A' : 'P';
  }
  const top = camera.v.z >= 0 ? 'S' : 'I';
  const bottom = camera.v.z >= 0 ? 'I' : 'S';
  return { left, right, top, bottom };
}

/** Stable normal frame ⟂ tangent so torqueDeg rotates the 3D J-tip consistently in both planes. */
function buildWireNormalFrame(tangent: Vec3): { n1: Vec3; n2: Vec3 } {
  const t = normalize3(tangent);
  const ref: Vec3 = Math.abs(t.y) < 0.88 ? { x: 0, y: -1, z: 0 } : { x: 1, y: 0, z: 0 };
  const n1 = normalize3(cross3(ref, t));
  const n2 = normalize3(cross3(t, n1));
  return { n1, n2 };
}

function sampleCurveBackFromTip(
  pts: DeviceState['curvePoints'],
  distBackMm: number
): { position: Vec3; tangent: Vec3; radiusMm: number } | null {
  if (pts.length === 0) return null;
  if (pts.length === 1 || distBackMm <= 0) {
    const last = pts[pts.length - 1];
    const prev = pts[Math.max(0, pts.length - 2)];
    return {
      position: last.position,
      tangent: normalize3({
        x: last.position.x - prev.position.x,
        y: last.position.y - prev.position.y,
        z: last.position.z - prev.position.z,
      }),
      radiusMm: last.radiusMm,
    };
  }
  let accum = 0;
  for (let i = pts.length - 1; i >= 1; i--) {
    const a = pts[i];
    const b = pts[i - 1];
    const segLen = Math.hypot(
      a.position.x - b.position.x,
      a.position.y - b.position.y,
      a.position.z - b.position.z
    );
    if (accum + segLen >= distBackMm && segLen > 1e-5) {
      const f = (distBackMm - accum) / segLen;
      return {
        position: {
          x: a.position.x + (b.position.x - a.position.x) * f,
          y: a.position.y + (b.position.y - a.position.y) * f,
          z: a.position.z + (b.position.z - a.position.z) * f,
        },
        tangent: normalize3({
          x: a.position.x - b.position.x,
          y: a.position.y - b.position.y,
          z: a.position.z - b.position.z,
        }),
        radiusMm: a.radiusMm + (b.radiusMm - a.radiusMm) * f,
      };
    }
    accum += segLen;
  }
  const first = pts[0];
  const second = pts[1];
  return {
    position: first.position,
    tangent: normalize3({
      x: second.position.x - first.position.x,
      y: second.position.y - first.position.y,
      z: second.position.z - first.position.z,
    }),
    radiusMm: first.radiusMm,
  };
}

/** Andrew's monotone-chain convex hull (2D). */
function convexHull(points: Array<[number, number]>): Array<[number, number]> {
  if (points.length < 3) return points.slice();
  const pts = points.slice().sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const crossZ = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Array<[number, number]> = [];
  for (const p of pts) {
    while (lower.length >= 2 && crossZ(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Array<[number, number]> = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && crossZ(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

// ============================================================================
// Graph topology cache (index-aligned with graph.orderedNodeIds)
// ============================================================================

interface GraphTopo {
  n: number;
  ids: string[];
  index: Map<string, number>;
  parent: Int32Array;
  radius: Float32Array;
  territory: VesselTerritory[];
  /** Small distal parenchymal branch nodes that seed the capillary blush */
  distal: Uint8Array;
  baseX: Float32Array;
  baseY: Float32Array;
  baseZ: Float32Array;
  /** Subtle deterministic organic caliber/attenuation micro-variation (prevents CAD-spline look) */
  organicVar: Float32Array;
  /** Smooth 3D cortical gyral/sulcal parenchymal density multiplier for capillary blush */
  gyralMottle: Float32Array;
  /** Surface samples of the inner cranial vault (LPS) used to clip the blush to the brain */
  vaultSamples: Vec3[];
}

const topoCache = new WeakMap<VascularGraph, GraphTopo>();

function getTopo(graph: VascularGraph): GraphTopo {
  const hit = topoCache.get(graph);
  if (hit) return hit;
  const ids = graph.orderedNodeIds.filter((id) => !!graph.nodes[id]);
  const n = ids.length;
  const index = new Map<string, number>();
  ids.forEach((id, i) => index.set(id, i));
  const parent = new Int32Array(n).fill(-1);
  const radius = new Float32Array(n);
  const distal = new Uint8Array(n);
  const baseX = new Float32Array(n);
  const baseY = new Float32Array(n);
  const baseZ = new Float32Array(n);
  const organicVar = new Float32Array(n);
  const gyralMottle = new Float32Array(n);
  const territory: VesselTerritory[] = new Array(n);

  // Inner cranial vault ellipsoid (grown to enclose every intracranial node of real scans)
  const c: Vec3 = { x: 0, y: 8, z: 22 };
  let rx = 64;
  let ry = 79;
  let rz = 66;

  for (let i = 0; i < n; i++) {
    const node = graph.nodes[ids[i]];
    parent[i] = node.parentId ? index.get(node.parentId) ?? -1 : -1;
    radius[i] = node.radius;
    territory[i] = node.territory;
    baseX[i] = node.position.x;
    baseY[i] = node.position.y;
    baseZ[i] = node.position.z;
    distal[i] = node.radius <= 1.45 && node.position.z > -30 ? 1 : 0;

    // Smooth deterministic organic micro-variation along vessel segments (stronger on fine distal twigs)
    const px = node.position.x;
    const py = node.position.y;
    const pz = node.position.z;
    const wave =
      Math.sin(px * 0.27 + py * 0.19 + pz * 0.31) * 0.6 +
      Math.cos(px * 0.43 - py * 0.37 + i * 0.65) * 0.4;
    const amp = node.radius < 0.9 ? 0.16 : node.radius < 1.5 ? 0.11 : 0.05;
    organicVar[i] = clamp(1 + wave * amp, 0.8, 1.2);

    // Organic gyral-sulcal parenchymal mottle pattern in 3D cortical coordinates
    const gyral =
      Math.sin(px * 0.14 + pz * 0.12) * Math.cos(py * 0.15 - px * 0.09) +
      0.5 * Math.sin(py * 0.23 + pz * 0.21);
    gyralMottle[i] = clamp(0.95 + gyral * 0.32, 0.52, 1.38);

    if (node.position.z > -30) {
      rx = Math.max(rx, Math.abs(node.position.x - c.x) * 1.08 + 4);
      ry = Math.max(ry, Math.abs(node.position.y - c.y) * 1.08 + 4);
      rz = Math.max(rz, Math.abs(node.position.z - c.z) * 1.08 + 4);
    }
  }

  const vaultSamples: Vec3[] = [];
  for (let a = 0; a < 18; a++) {
    const th = (a / 18) * Math.PI * 2;
    for (let b = 1; b < 9; b++) {
      const ph = (b / 9) * Math.PI;
      vaultSamples.push({
        x: c.x + rx * Math.sin(ph) * Math.cos(th),
        y: c.y + ry * Math.sin(ph) * Math.sin(th),
        // Skull base flattens the inferior half of the vault
        z: c.z + rz * Math.cos(ph) * (Math.cos(ph) < 0 ? 0.62 : 1),
      });
    }
  }

  const topo: GraphTopo = {
    n,
    ids,
    index,
    parent,
    radius,
    territory,
    distal,
    baseX,
    baseY,
    baseZ,
    organicVar,
    gyralMottle,
    vaultSamples,
  };
  topoCache.set(graph, topo);
  return topo;
}

interface ProjBuf {
  x: Float32Array;
  y: Float32Array;
  s: Float32Array;
  vis: Uint8Array;
}

function makeProjBuf(n: number): ProjBuf {
  return { x: new Float32Array(n), y: new Float32Array(n), s: new Float32Array(n), vis: new Uint8Array(n) };
}

function projectAll(
  xs: Float32Array,
  ys: Float32Array,
  zs: Float32Array,
  n: number,
  camera: CArmProjectionCamera,
  out: ProjBuf
): void {
  const p: Vec3 = { x: 0, y: 0, z: 0 };
  for (let i = 0; i < n; i++) {
    p.x = xs[i];
    p.y = ys[i];
    p.z = zs[i];
    const r = projectPoint3DTo2D(p, camera);
    out.x[i] = r.x;
    out.y[i] = r.y;
    out.s[i] = r.scalePxPerMm;
    out.vis[i] = r.visible ? 1 : 0;
  }
}

// 5 physically graduated vessel diameter tiers (mm radius) for photographic cortical candelabras:
//   0: M4 cortical / ophthalmic / ECA twigs (r < 0.58 mm) -> delicate hairline charcoal-gray
//   1: M3 opercular / A3 pericallosal / P3  (r < 0.88 mm) -> fine crisp branch
//   2: M2 / A2 / P2                         (r < 1.35 mm) -> medium branch
//   3: M1 / A1 / BA / P1                    (r < 2.05 mm) -> dense trunk
//   4: ICA / CCA / Aorta / Vertebral        (r >= 2.05 mm) -> carbon-black main trunk
const R_TIERS = [0.45, 0.72, 1.12, 1.68, 2.65];
const R_MINW = [0.65, 0.95, 1.35, 1.85, 2.5];
const R_BEER_ATTEN = [0.46, 0.66, 0.84, 0.96, 1.05];
const NUM_R_TIERS = R_TIERS.length;

function radiusTier(r: number): number {
  if (r < 0.58) return 0;
  if (r < 0.88) return 1;
  if (r < 1.35) return 2;
  if (r < 2.05) return 3;
  return 4;
}

/**
 * Stroke every parent→child edge whose concentration exceeds minC, batched into
 * 5 graduated width-tier × alpha-tier buckets (≤ 15 strokes per call) with optional
 * Beer-Lambert diameter-dependent contrast density so fine M4 twigs stay delicate & lacy.
 */
function strokeEdgeBuckets(
  ctx: CanvasRenderingContext2D,
  topo: GraphTopo,
  proj: ProjBuf,
  conc: (i: number) => number,
  opts: {
    minC: number;
    cuts: number[]; // ascending thresholds splitting alpha tiers (length = alphas.length - 1)
    alphas: number[];
    widthMul: number;
    minW: number;
    rgb: string;
    isoScale: number;
    attenByDiameter?: boolean;
  }
): void {
  const tiers = opts.alphas.length;
  const buckets: number[][] = Array.from({ length: NUM_R_TIERS * tiers }, () => []);
  for (let i = 0; i < topo.n; i++) {
    const p = topo.parent[i];
    if (p < 0) continue;
    if (!proj.vis[i] && !proj.vis[p]) continue;
    const c = (conc(i) + conc(p)) * 0.5;
    if (c <= opts.minC) continue;
    let aT = 0;
    while (aT < opts.cuts.length && c >= opts.cuts[aT]) aT++;
    const wT = radiusTier((topo.radius[i] + topo.radius[p]) * 0.5);
    buckets[wT * tiers + aT].push(proj.x[p], proj.y[p], proj.x[i], proj.y[i]);
  }
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (let wT = 0; wT < NUM_R_TIERS; wT++) {
    const minPx = Math.min(opts.minW, R_MINW[wT]);
    const lw = Math.max(minPx, R_TIERS[wT] * 2 * opts.widthMul * opts.isoScale);
    const diamScale = opts.attenByDiameter ? R_BEER_ATTEN[wT] : 1;
    for (let aT = 0; aT < tiers; aT++) {
      const segs = buckets[wT * tiers + aT];
      if (segs.length === 0) continue;
      const alpha = clamp(opts.alphas[aT] * diamScale, 0.02, 0.96);
      ctx.strokeStyle = `rgba(${opts.rgb}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = lw;
      ctx.beginPath();
      for (let k = 0; k < segs.length; k += 4) {
        ctx.moveTo(segs[k], segs[k + 1]);
        ctx.lineTo(segs[k + 2], segs[k + 3]);
      }
      ctx.stroke();
    }
  }
  ctx.restore();
}

/**
 * Photographic 3-pass cylindrical Beer-Lambert iodine renderer drawn onto a white-cleared
 * 0.82× focal-spot MTF offscreen canvas, then composited via `multiply` onto DSA/Fluoro.
 *
 * Physics:
 *  - Computes per-edge 3D beam alignment `dot(unitEdgeTangent, beamDir)` so arterial loops
 *    turning end-on toward the X-ray beam (carotid siphon genu, M1/M2 curves, pericallosal bends)
 *    boost Beer-Lambert path length by `1 + 0.55 * dot²`, forming authentic dark focal knots.
 *  - Applies organic per-node micro-variation on distal segments so twigs never look like CAD splines.
 *  - Draws 3 concentric cylindrical chord passes (1.42× penumbra, 0.94× body, 0.52× dense axial core).
 */
const CYL_CUTS = [0.16, 0.34, 0.58, 0.88];
const CYL_EDGE_ALPHAS = [0.05, 0.11, 0.18, 0.24, 0.31];
const CYL_BODY_ALPHAS = [0.11, 0.23, 0.37, 0.50, 0.60];
const CYL_CORE_ALPHAS = [0.17, 0.35, 0.55, 0.72, 0.84];

function strokeCylindricalIodine(
  ctx: CanvasRenderingContext2D,
  topo: GraphTopo,
  proj: ProjBuf,
  xs: Float32Array,
  ys: Float32Array,
  zs: Float32Array,
  beamDir: Vec3,
  wallAt: (i: number) => number,
  coreAt: (i: number) => number,
  isoScale: number,
  strength: number,
  spasmMul?: (i: number) => number
): void {
  const tiers = CYL_EDGE_ALPHAS.length;
  const totalBuckets = NUM_R_TIERS * tiers;
  const edgeBuckets: number[][] = Array.from({ length: totalBuckets }, () => []);
  const bodyBuckets: number[][] = Array.from({ length: totalBuckets }, () => []);
  const coreBuckets: number[][] = Array.from({ length: totalBuckets }, () => []);

  const bx = beamDir.x;
  const by = beamDir.y;
  const bz = beamDir.z;

  for (let i = 0; i < topo.n; i++) {
    const p = topo.parent[i];
    if (p < 0) continue;
    if (!proj.vis[i] && !proj.vis[p]) continue;

    const cWall = (wallAt(i) + wallAt(p)) * 0.5;
    const cCore = (coreAt(i) + coreAt(p)) * 0.5;
    if (cWall <= 0.02 && cCore <= 0.02) continue;

    // End-on foreshortening Beer-Lambert path boost (1 + 0.55 * dot²)
    const dx = xs[i] - xs[p];
    const dy = ys[i] - ys[p];
    const dz = zs[i] - zs[p];
    const len = Math.hypot(dx, dy, dz);
    let foreshorten = 1;
    if (len > 1e-4) {
      const align = Math.abs(dx * bx + dy * by + dz * bz) / len;
      foreshorten = 1 + 0.55 * align * align;
    }

    const org = (topo.organicVar[i] + topo.organicVar[p]) * 0.5;
    const spM = spasmMul ? (spasmMul(i) + spasmMul(p)) * 0.5 : 1;
    const wT = radiusTier((topo.radius[i] + topo.radius[p]) * 0.5 * spM);
    const x0 = proj.x[p];
    const y0 = proj.y[p];
    const x1 = proj.x[i];
    const y1 = proj.y[i];

    const dEdge = cWall * foreshorten * org;
    if (dEdge > 0.02) {
      let aT = 0;
      while (aT < CYL_CUTS.length && dEdge >= CYL_CUTS[aT]) aT++;
      edgeBuckets[wT * tiers + aT].push(x0, y0, x1, y1);
    }

    const dBody = (cWall * 0.45 + cCore * 0.55) * foreshorten * org;
    if (dBody > 0.02) {
      let aT = 0;
      while (aT < CYL_CUTS.length && dBody >= CYL_CUTS[aT]) aT++;
      bodyBuckets[wT * tiers + aT].push(x0, y0, x1, y1);
    }

    const dCore = cCore * foreshorten * org;
    if (dCore > 0.025) {
      let aT = 0;
      while (aT < CYL_CUTS.length && dCore >= CYL_CUTS[aT]) aT++;
      coreBuckets[wT * tiers + aT].push(x0, y0, x1, y1);
    }
  }

  const drawPass = (
    buckets: number[][],
    alphas: number[],
    widthMul: number,
    minWMul: number,
    rgb: string
  ) => {
    for (let wT = 0; wT < NUM_R_TIERS; wT++) {
      const lw = Math.max(R_MINW[wT] * minWMul, R_TIERS[wT] * 2 * widthMul * isoScale);
      const diamScale = R_BEER_ATTEN[wT];
      for (let aT = 0; aT < tiers; aT++) {
        const segs = buckets[wT * tiers + aT];
        if (segs.length === 0) continue;
        const alpha = clamp(alphas[aT] * strength * diamScale, 0.015, 0.92);
        ctx.strokeStyle = `rgba(${rgb}, ${alpha.toFixed(3)})`;
        ctx.lineWidth = lw;
        ctx.beginPath();
        for (let k = 0; k < segs.length; k += 4) {
          ctx.moveTo(segs[k], segs[k + 1]);
          ctx.lineTo(segs[k + 2], segs[k + 3]);
        }
        ctx.stroke();
      }
    }
  };

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  // Pass 1: 1.42× soft focal-spot penumbra edge
  drawPass(edgeBuckets, CYL_EDGE_ALPHAS, 1.42, 1.25, '16, 20, 26');
  // Pass 2: 0.94× cylindrical vessel body
  drawPass(bodyBuckets, CYL_BODY_ALPHAS, 0.94, 0.92, '10, 14, 19');
  // Pass 3: 0.52× dense axial chord core
  drawPass(coreBuckets, CYL_CORE_ALPHAS, 0.52, 0.62, '6, 9, 13');
  ctx.restore();
}

type VenousStage = 'early_cortical' | 'deep_venous' | 'dural_sinus' | 'jugular_outflow';

function classifyVenousPath(id: string): { stage: VenousStage; midline: boolean; fine: boolean } {
  if (
    id.startsWith('cort_') ||
    id.startsWith('sylvian_') ||
    id.startsWith('trolard') ||
    id.startsWith('labbe')
  ) {
    return { stage: 'early_cortical', midline: false, fine: true };
  }
  if (
    id.startsWith('deep_') ||
    id.startsWith('icv') ||
    id === 'galen' ||
    id === 'straight_sinus' ||
    id === 'iss'
  ) {
    return {
      stage: 'deep_venous',
      midline: id === 'galen' || id === 'straight_sinus' || id === 'iss',
      fine: id.startsWith('deep_') || id.startsWith('icv'),
    };
  }
  if (id.startsWith('sigmoid') || id.startsWith('ijv')) {
    return { stage: 'jugular_outflow', midline: false, fine: false };
  }
  return { stage: 'dural_sinus', midline: id === 'sss', fine: false };
}

/** Smooth physiological venous wash-in / wash-out envelope for the 4 drainage stages. */
function venousStageEnvelope(stage: VenousStage, tSec: number): number {
  let tStart: number;
  let tPeak: number;
  let tEnd: number;
  let tailFloor: number;
  if (stage === 'early_cortical') {
    tStart = 3.3;
    tPeak = 4.8;
    tEnd = 8.5;
    tailFloor = 0.05;
  } else if (stage === 'deep_venous') {
    tStart = 3.7;
    tPeak = 5.4;
    tEnd = 9.0;
    tailFloor = 0.08;
  } else if (stage === 'dural_sinus') {
    tStart = 4.1;
    tPeak = 6.2;
    tEnd = 10.6;
    tailFloor = 0.22;
  } else {
    tStart = 4.7;
    tPeak = 7.2;
    tEnd = 11.8;
    tailFloor = 0.25;
  }
  if (tSec <= tStart) return 0;
  if (tSec <= tPeak) {
    const u = (tSec - tStart) / Math.max(0.1, tPeak - tStart);
    return u * u * (3 - 2 * u);
  }
  const v = clamp((tSec - tPeak) / Math.max(0.2, tEnd - tPeak), 0, 1);
  const fade = 1 - v * v * (3 - 2 * v);
  return tailFloor + (1 - tailFloor) * fade;
}

/**
 * Draw ONE continuous smooth tapered quadratic-spline venous ribbon with zero mid-path
 * round-cap overlap seams (eliminates translucent chunk join dots completely!).
 */
function fillTaperedVenousRibbon(
  ctx: CanvasRenderingContext2D,
  pts: Float32Array,
  widths: Float32Array,
  widthMul: number,
  alpha: number
): void {
  const m = pts.length / 2;
  if (m < 2) return;

  // Upsample smoothly along midpoint quadratic curves so tight bends stay organic
  const spineX: number[] = [];
  const spineY: number[] = [];
  const spineR: number[] = [];

  if (m === 2) {
    spineX.push(pts[0], pts[2]);
    spineY.push(pts[1], pts[3]);
    spineR.push(widths[0] * 0.5 * widthMul, widths[1] * 0.5 * widthMul);
  } else {
    spineX.push(pts[0]);
    spineY.push(pts[1]);
    spineR.push(widths[0] * 0.5 * widthMul);

    for (let i = 1; i < m - 1; i++) {
      const p0x = i === 1 ? pts[0] : (pts[(i - 1) * 2] + pts[i * 2]) * 0.5;
      const p0y = i === 1 ? pts[1] : (pts[(i - 1) * 2 + 1] + pts[i * 2 + 1]) * 0.5;
      const p1x = pts[i * 2];
      const p1y = pts[i * 2 + 1];
      const p2x = i === m - 2 ? pts[(m - 1) * 2] : (pts[i * 2] + pts[(i + 1) * 2]) * 0.5;
      const p2y = i === m - 2 ? pts[(m - 1) * 2 + 1] : (pts[i * 2 + 1] + pts[(i + 1) * 2 + 1]) * 0.5;

      const r0 = i === 1 ? widths[0] : (widths[i - 1] + widths[i]) * 0.5;
      const r2 = i === m - 2 ? widths[m - 1] : (widths[i] + widths[i + 1]) * 0.5;

      const sub = 3;
      for (let s = 1; s <= sub; s++) {
        const u = s / sub;
        const iu = 1 - u;
        const x = iu * iu * p0x + 2 * iu * u * p1x + u * u * p2x;
        const y = iu * iu * p0y + 2 * iu * u * p1y + u * u * p2y;
        const rad = (r0 + (r2 - r0) * u) * 0.5 * widthMul;
        const prevX = spineX[spineX.length - 1];
        const prevY = spineY[spineY.length - 1];
        if (Math.hypot(x - prevX, y - prevY) > 0.35 || (i === m - 2 && s === sub)) {
          spineX.push(x);
          spineY.push(y);
          spineR.push(Math.max(0.55, rad));
        }
      }
    }
  }

  const k = spineX.length;
  if (k < 2) return;

  const leftX = new Float32Array(k);
  const leftY = new Float32Array(k);
  const rightX = new Float32Array(k);
  const rightY = new Float32Array(k);

  for (let i = 0; i < k; i++) {
    const iPrev = i > 0 ? i - 1 : 0;
    const iNext = i < k - 1 ? i + 1 : k - 1;
    let tx = spineX[iNext] - spineX[iPrev];
    let ty = spineY[iNext] - spineY[iPrev];
    const len = Math.hypot(tx, ty);
    if (len > 1e-4) {
      tx /= len;
      ty /= len;
    } else {
      tx = 1;
      ty = 0;
    }
    const nx = -ty;
    const ny = tx;
    const r = spineR[i];
    leftX[i] = spineX[i] + nx * r;
    leftY[i] = spineY[i] + ny * r;
    rightX[i] = spineX[i] - nx * r;
    rightY[i] = spineY[i] - ny * r;
  }

  ctx.fillStyle = `rgba(20, 24, 30, ${alpha.toFixed(3)})`;
  ctx.beginPath();
  ctx.moveTo(leftX[0], leftY[0]);
  for (let i = 1; i < k; i++) {
    ctx.lineTo(leftX[i], leftY[i]);
  }
  // Smooth rounded distal tip
  const endAng = Math.atan2(leftY[k - 1] - spineY[k - 1], leftX[k - 1] - spineX[k - 1]);
  ctx.arc(spineX[k - 1], spineY[k - 1], spineR[k - 1], endAng, endAng + Math.PI, false);
  for (let i = k - 1; i >= 0; i--) {
    ctx.lineTo(rightX[i], rightY[i]);
  }
  // Smooth rounded proximal tip
  const startAng = Math.atan2(rightY[0] - spineY[0], rightX[0] - spineX[0]);
  ctx.arc(spineX[0], spineY[0], spineR[0], startAng, startAng + Math.PI, false);
  ctx.closePath();
  ctx.fill();
}

/**
 * True logarithmic DSA: S = ln(I_live) − ln(I_mask(x + δ)), where the static skull cancels to
 * neutral gray while physiological mask-vs-live micro-motion δ (minus operator pixel shift) leaves
 * crisp bright/dark dipole bone-edge ghosts along the petrous ridges, orbital rims, cranial vault,
 * and cervical vertebrae. Adds subtle physical anode heel tilt and inhomogeneous scatter shading.
 */
function computeDsaImage(
  lum: Float32Array,
  w: number,
  h: number,
  dx: number,
  dy: number,
  landmark: number,
  out: ImageData
): void {
  const d = out.data;
  const eps = 0.02;
  const lm = clamp(landmark, 0, 0.25);
  const invW = w > 1 ? 1 / (w - 1) : 1;
  const invH = h > 1 ? 1 / (h - 1) : 1;
  for (let y = 0; y < h; y++) {
    const yn = y * invH;
    // Physical anode heel shading (slightly brighter superiorly, subtly darker toward skull base/neck)
    const heel = (0.48 - yn) * 0.036;
    let sy = y + dy;
    sy = sy < 0 ? 0 : sy > h - 1.001 ? h - 1.001 : sy;
    const y0 = sy | 0;
    const ty = sy - y0;
    const r0 = y0 * w;
    const r1 = Math.min(h - 1, y0 + 1) * w;
    for (let x = 0; x < w; x++) {
      const xn = x * invW;
      let sx = x + dx;
      sx = sx < 0 ? 0 : sx > w - 1.001 ? w - 1.001 : sx;
      const x0 = sx | 0;
      const tx = sx - x0;
      const x1 = Math.min(w - 1, x0 + 1);
      const top = lum[r0 + x0] + (lum[r0 + x1] - lum[r0 + x0]) * tx;
      const bot = lum[r1 + x0] + (lum[r1 + x1] - lum[r1 + x0]) * tx;
      const mask = top + (bot - top) * ty;
      const live = lum[y * w + x];
      const s = Math.log(live + eps) - Math.log(mask + eps);
      // Soft-clamped logarithmic dipole gain so skull edges pop cleanly without cartoon clipping
      const dipole = Math.tanh(s * 1.65) * 0.36;
      // Subtle inhomogeneous scatter & dense-bone residual veil (eliminates sterile flat CSS gray)
      const scatterVeil =
        (live - 0.56) * 0.044 +
        0.011 * Math.sin(xn * 3.2 + yn * 1.8) * Math.cos(yn * 2.5 - xn * 1.4);
      let v = 0.79 + heel + scatterVeil + dipole;
      if (lm > 0) v = (1 - lm) * v + lm * (0.34 + live * 0.62);
      const g = clamp(Math.round(v * 255), 0, 255);
      const o = (y * w + x) * 4;
      d[o] = clamp(g - 3, 0, 255);
      d[o + 1] = g;
      d[o + 2] = clamp(g + 3, 0, 255);
      d[o + 3] = 255;
    }
  }
}

// ============================================================================
// Radiopaque devices (NIST-honest radiopacity hierarchy) drawn on their own layer
// ============================================================================

type Pt = { x: number; y: number; scale: number };

function drawDevices(
  ctx: CanvasRenderingContext2D,
  sim: SimulationState,
  camera: CArmProjectionCamera,
  mode: FluoroMode,
  nowMs: number
): void {
  const { devices, activeDevice, bgcBalloonInflated, aspirationPumpOn, stentrieverDeployed } =
    sim.coaxial;

  const projectCurve = (dev: DeviceState): Pt[] => {
    const out: Pt[] = [];
    for (let i = 0; i < dev.curvePoints.length; i++) {
      const p = projectPoint3DTo2D(dev.curvePoints[i].position, camera);
      if (p.visible) out.push({ x: p.x, y: p.y, scale: p.scalePxPerMm });
    }
    return out;
  };
  const strokePoly = (pts: Array<{ x: number; y: number }>) => {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();
  };
  /** Hollow braided catheter: dark walls ("tram-track") with a lighter lumen punched out of the layer. */
  const hollowShaft = (pts: Pt[], odPx: number, wallAlpha: number, lumenKeep: number) => {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = `rgba(16, 20, 26, ${wallAlpha})`;
    ctx.lineWidth = odPx;
    strokePoly(pts);
    ctx.globalCompositeOperation = 'destination-out';
    ctx.strokeStyle = `rgba(0, 0, 0, ${1 - lumenKeep})`;
    ctx.lineWidth = Math.max(0.8, odPx * 0.56);
    strokePoly(pts);
    ctx.restore();
  };
  const markerBand = (tip: Pt, prev: Pt, halfW: number, len: number) => {
    const ang = Math.atan2(tip.y - prev.y, tip.x - prev.x);
    ctx.save();
    ctx.translate(tip.x, tip.y);
    ctx.rotate(ang);
    ctx.fillStyle = '#04060a';
    ctx.fillRect(-len, -halfW, len, halfW * 2);
    ctx.restore();
  };

  // ---- 8F Balloon Guide Catheter ----
  const bgc = devices.bgc;
  if (bgc && bgc.inserted && bgc.curvePoints.length >= 2) {
    const pts = projectCurve(bgc);
    if (pts.length >= 2) {
      const tip = pts[pts.length - 1];
      const prev = pts[pts.length - 2];
      const od = clamp(bgc.outerDiameterMm * tip.scale, 3.2, 10);
      hollowShaft(pts, od, 0.52, 0.42);
      markerBand(tip, prev, od * 0.58, Math.max(2.4, 0.9 * tip.scale));
      if (bgcBalloonInflated) {
        // 50/50 contrast-filled compliant balloon: translucent gray oval + two dark internal markers
        const ang = Math.atan2(tip.y - prev.y, tip.x - prev.x);
        const rb = clamp(4.0 * tip.scale, 6.5, 20);
        const off = -rb * 1.15 - 3;
        ctx.save();
        ctx.translate(tip.x, tip.y);
        ctx.rotate(ang);
        const g = ctx.createRadialGradient(off, 0, rb * 0.2, off, 0, rb * 1.15);
        g.addColorStop(0, 'rgba(30, 36, 44, 0.26)');
        g.addColorStop(0.8, 'rgba(22, 28, 36, 0.42)');
        g.addColorStop(1, 'rgba(14, 18, 24, 0.58)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.ellipse(off, 0, rb * 1.15, rb * 0.86, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#05070a';
        ctx.fillRect(off - rb * 0.78, -2.2, 1.8, 4.4);
        ctx.fillRect(off + rb * 0.62, -2.2, 1.8, 4.4);
        ctx.restore();
      }
    }
  }

  // ---- 6F Aspiration / intermediate catheter ----
  const asp = devices.aspiration;
  if (asp && asp.inserted && asp.curvePoints.length >= 2) {
    const pts = projectCurve(asp);
    if (pts.length >= 2) {
      const tip = pts[pts.length - 1];
      const prev = pts[pts.length - 2];
      const od = clamp(asp.outerDiameterMm * tip.scale, 2.4, 7.6);
      hollowShaft(pts, od, 0.46, 0.4);
      markerBand(tip, prev, od * 0.6, Math.max(2.0, 0.8 * tip.scale));
      if (aspirationPumpOn) {
        // Subtle suction cue (educational, monochrome) streaming into the catheter mouth
        const ang = Math.atan2(tip.y - prev.y, tip.x - prev.x);
        const phase = (nowMs * 0.0045) % 1;
        ctx.save();
        ctx.translate(tip.x, tip.y);
        ctx.rotate(ang);
        ctx.lineWidth = 1.1;
        for (let k = 0; k < 2; k++) {
          const f = (phase + k * 0.5) % 1;
          const dist = 14 * (1 - f) + 3;
          ctx.strokeStyle = `rgba(16, 20, 26, ${(Math.sin(f * Math.PI) * 0.5).toFixed(2)})`;
          ctx.beginPath();
          ctx.moveTo(dist + 3.5, -3.8);
          ctx.lineTo(dist, 0);
          ctx.lineTo(dist + 3.5, 3.8);
          ctx.stroke();
        }
        ctx.restore();
      }
    }
  }

  // ---- 0.021" microcatheter: faint shaft, dual Pt markers 30 mm apart ----
  const mc = devices.microcatheter;
  if (mc && mc.inserted && mc.curvePoints.length >= 2) {
    const pts = projectCurve(mc);
    if (pts.length >= 2) {
      const tip = pts[pts.length - 1];
      const prev = pts[pts.length - 2];
      const od = clamp(mc.outerDiameterMm * tip.scale, 1.1, 2.6);
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = 'rgba(24, 30, 38, 0.36)';
      ctx.lineWidth = od;
      strokePoly(pts);
      ctx.restore();
      markerBand(tip, prev, Math.max(1.6, od * 0.85), Math.max(1.8, 0.7 * tip.scale));
      const prox = sampleCurveBackFromTip(mc.curvePoints, 30);
      if (prox) {
        const pp = projectPoint3DTo2D(prox.position, camera);
        if (pp.visible) {
          ctx.fillStyle = '#05070a';
          ctx.beginPath();
          ctx.arc(pp.x, pp.y, Math.max(1.5, od * 0.75), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  // ---- 0.014" microwire: faint steel shaft, dark Pt-W distal coil, true 3D torqued J-tip ----
  const wire = devices.microwire;
  if (wire && wire.inserted && wire.curvePoints.length >= 2) {
    const pts = projectCurve(wire);
    if (pts.length >= 2) {
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = 'rgba(30, 36, 44, 0.42)';
      ctx.lineWidth = 0.9;
      strokePoly(pts);

      const cp = wire.curvePoints;
      const distal: Array<{ x: number; y: number }> = [];
      let acc = 0;
      for (let i = cp.length - 1; i >= 0; i--) {
        const p = projectPoint3DTo2D(cp[i].position, camera);
        if (p.visible) distal.push({ x: p.x, y: p.y });
        if (i > 0) {
          acc += Math.hypot(
            cp[i].position.x - cp[i - 1].position.x,
            cp[i].position.y - cp[i - 1].position.y,
            cp[i].position.z - cp[i - 1].position.z
          );
          if (acc >= 30) break;
        }
      }
      if (distal.length >= 2) {
        ctx.strokeStyle = 'rgba(8, 10, 14, 0.9)';
        ctx.lineWidth = 1.55;
        strokePoly(distal);
      }

      const j2d: Array<{ x: number; y: number }> = [];
      if (wire.jTipPoints && wire.jTipPoints.length >= 2) {
        // Single-source-of-truth lumen-clamped elastic J-tip from physics solver
        for (let k = 0; k < wire.jTipPoints.length; k++) {
          const pj = projectPoint3DTo2D(wire.jTipPoints[k], camera);
          if (pj.visible) j2d.push({ x: pj.x, y: pj.y });
        }
      } else {
        // Tight lumen-clamped fallback if jTipPoints is absent
        const tipCp = cp[cp.length - 1];
        const prevCp = cp[cp.length - 2];
        const t = normalize3({
          x: tipCp.position.x - prevCp.position.x,
          y: tipCp.position.y - prevCp.position.y,
          z: tipCp.position.z - prevCp.position.z,
        });
        const { n1, n2 } = buildWireNormalFrame(t);
        const q = ((wire.distalTorqueDeg ?? wire.torqueDeg) * Math.PI) / 180;
        const bend: Vec3 = {
          x: n1.x * Math.cos(q) + n2.x * Math.sin(q),
          y: n1.y * Math.cos(q) + n2.y * Math.sin(q),
          z: n1.z * Math.cos(q) + n2.z * Math.sin(q),
        };
        const maxLat = Math.min(1.05, Math.max(0.45, tipCp.radiusMm * 0.65));
        for (let k = 0; k <= 6; k++) {
          const u = k / 6;
          const fwd = 2.8 * (u - 0.14 * u * u * u);
          const lat = maxLat * u * u;
          const pj = projectPoint3DTo2D(
            {
              x: tipCp.position.x + t.x * fwd + bend.x * lat,
              y: tipCp.position.y + t.y * fwd + bend.y * lat,
              z: tipCp.position.z + t.z * fwd + bend.z * lat,
            },
            camera
          );
          if (pj.visible) j2d.push({ x: pj.x, y: pj.y });
        }
      }
      if (j2d.length >= 2) {
        ctx.strokeStyle = '#05070a';
        ctx.lineWidth = 1.8;
        strokePoly(j2d);
        const end = j2d[j2d.length - 1];
        ctx.fillStyle = '#04060a';
        ctx.beginPath();
        ctx.arc(end.x, end.y, 1.4, 0, Math.PI * 2);
        ctx.fill();
        if (activeDevice === 'microwire' && mode !== 'dsa' && !sim.examMode) {
          // Teaching cue only: thin amber ring around the steerable tip (suppressed in exam mode)
          ctx.strokeStyle = 'rgba(245, 181, 68, 0.6)';
          ctx.lineWidth = 0.9;
          ctx.beginPath();
          ctx.arc(end.x, end.y, 4.5, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();
    }
  }

  // ---- Stentriever: gossamer NiTi struts, unmistakable Pt marker triad + proximal band ----
  const stent = devices.stentriever;
  if (stent && stent.inserted && stent.curvePoints.length >= 2) {
    const pts = projectCurve(stent);
    if (pts.length >= 2) {
      ctx.save();
      ctx.strokeStyle = 'rgba(24, 30, 38, 0.4)';
      ctx.lineWidth = 0.9;
      strokePoly(pts);

      if (stentrieverDeployed > 0.04) {
        const isFluffed = Boolean(sim.coaxial.stentPushFluff);
        const fluffScale = isFluffed ? 1.18 : 1.0;
        const lenMm = 4 + stentrieverDeployed * 20;
        const rings = Math.max(5, Math.round(lenMm / 2.2));
        const up: Array<{ x: number; y: number }> = [];
        const lo: Array<{ x: number; y: number }> = [];
        const ce: Array<{ x: number; y: number }> = [];
        for (let r = 0; r <= rings; r++) {
          const s = sampleCurveBackFromTip(stent.curvePoints, (r / rings) * lenMm);
          if (!s) continue;
          const pc = projectPoint3DTo2D(s.position, camera);
          if (!pc.visible) continue;
          const f = r / rings;
          const taper = f < 0.14 ? f / 0.14 : f > 0.86 ? (1 - f) / 0.14 : 1;
          const radial =
            Math.min(2.15, Math.max(1.2, s.radiusMm * 0.96)) *
            stentrieverDeployed *
            fluffScale *
            (0.25 + 0.75 * taper);
          const pa = projectPoint3DTo2D(
            { x: s.position.x + s.tangent.x * 2, y: s.position.y + s.tangent.y * 2, z: s.position.z + s.tangent.z * 2 },
            camera
          );
          const tdx = pa.x - pc.x;
          const tdy = pa.y - pc.y;
          const tl = Math.hypot(tdx, tdy) || 1;
          const nx = -tdy / tl;
          const ny = tdx / tl;
          const rp = Math.max(2.0, radial * pc.scalePxPerMm);
          up.push({ x: pc.x + nx * rp, y: pc.y + ny * rp });
          lo.push({ x: pc.x - nx * rp, y: pc.y - ny * rp });
          ce.push({ x: pc.x, y: pc.y });
        }
        if (ce.length >= 3) {
          // Faint diamond-cell struts: real 55–65 µm NiTi is barely visible (slightly bolder when Push-Fluff flares)
          ctx.strokeStyle = isFluffed ? 'rgba(12, 16, 24, 0.27)' : 'rgba(14, 18, 26, 0.2)';
          ctx.lineWidth = isFluffed ? 0.7 : 0.6;
          ctx.beginPath();
          for (let i = 0; i < ce.length - 1; i++) {
            ctx.moveTo(up[i].x, up[i].y);
            ctx.lineTo(lo[i + 1].x, lo[i + 1].y);
            ctx.moveTo(lo[i].x, lo[i].y);
            ctx.lineTo(up[i + 1].x, up[i + 1].y);
          }
          ctx.stroke();
          ctx.strokeStyle = isFluffed ? 'rgba(12, 16, 24, 0.19)' : 'rgba(14, 18, 26, 0.14)';
          strokePoly(up);
          strokePoly(lo);
          // Pt-Ir distal marker triad (darkest features after catheter tip bands)
          ctx.fillStyle = '#03050a';
          for (const m of [up[0], ce[0], lo[0]]) {
            ctx.beginPath();
            ctx.arc(m.x, m.y, 1.7, 0, Math.PI * 2);
            ctx.fill();
          }
          const pl = ce[ce.length - 1];
          ctx.beginPath();
          ctx.arc(pl.x, pl.y, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }
  }

  // Buckling / over-push cue on active device
  const act = devices[activeDevice];
  if (act && act.inserted && act.buckling) {
    const pt = projectPoint3DTo2D(act.tipPosition, camera);
    if (pt.visible) {
      const pulse = 0.55 + 0.45 * Math.sin(nowMs * 0.015);
      ctx.save();
      ctx.strokeStyle = `rgba(255, 122, 107, ${(0.8 * pulse).toFixed(2)})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 8 + pulse * 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
}

// ============================================================================
// AEC exposure estimate (Lateral / oblique / thicker paths raise kVp & mA)
// ============================================================================

function estimateExposure(angles: CArmAngles, mode: FluoroMode): { kVp: number; mA: number } {
  const lat = Math.abs(Math.sin((angles.laoRao * Math.PI) / 180));
  const cran = Math.abs(Math.sin((angles.cranCaud * Math.PI) / 180));
  const kVp = Math.round(72 + 10 * lat + 3 * cran + (mode === 'dsa' ? 6 : 0));
  const mA = mode === 'dsa' ? Math.round(280 * (1 + 0.35 * lat)) : +(7.4 * (1 + 0.4 * lat + 0.15 * cran)).toFixed(1);
  return { kVp, mA };
}

// ============================================================================
// Component
// ============================================================================

export const FluoroscopyViewport: React.FC<FluoroscopyViewportProps> = ({
  planeLabel,
  clinicalCase,
  simState,
  angles,
  onChangeAngles,
  compact = false,
  detailedHud = false,
  cineRunId = 0,
  cineReplayIndex = null,
  onCineFramesChange,
  cineRoadmapGetterRef,
  iflowActive = false,
  onIflowSummaryChange,
  onDsaKeyframeCaptured,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const source2DImgRef = useRef<HTMLImageElement | null>(null);
  const lastDrrKeyRef = useRef<string>('');

  const caseRef = useRef(clinicalCase);
  const simRef = useRef(simState);
  const anglesRef = useRef(angles);
  const onChangeAnglesRef = useRef(onChangeAngles);
  const cineRunIdRef = useRef(cineRunId);
  const cineReplayIndexRef = useRef(cineReplayIndex);
  const onCineFramesChangeRef = useRef(onCineFramesChange);
  const iflowActiveRef = useRef(iflowActive);
  const onIflowSummaryChangeRef = useRef(onIflowSummaryChange);
  const onDsaKeyframeCapturedRef = useRef(onDsaKeyframeCaptured);
  caseRef.current = clinicalCase;
  simRef.current = simState;
  anglesRef.current = angles;
  onChangeAnglesRef.current = onChangeAngles;
  cineRunIdRef.current = cineRunId;
  cineReplayIndexRef.current = cineReplayIndex;
  onCineFramesChangeRef.current = onCineFramesChange;
  iflowActiveRef.current = iflowActive;
  onIflowSummaryChangeRef.current = onIflowSummaryChange;
  onDsaKeyframeCapturedRef.current = onDsaKeyframeCaptured;

  // Local DSA Cine frame-buffer (up to 48 frames at 0.18s spacing, reset per cineRunId / case)
  const cineFramesRef = useRef<CapturedCineFrame[]>([]);
  const lastCaptureElapsedRef = useRef<number>(-1);
  const [cineTotalCount, setCineTotalCount] = useState<number>(0);

  // Cached Siemens syngo iFlow parametric perfusion map & interactive dual ROIs
  const iflowCacheRef = useRef<{ key: string; map: IflowMapData | null }>({ key: '', map: null });
  const iflowRoisRef = useRef<{
    roi1: IflowPointNorm;
    roi2: IflowPointNorm;
    nextSlot: 1 | 2;
  } | null>(null);
  const iflowRevRef = useRef<number>(0);
  const iflowEmittedKeyRef = useRef<string>('');

  // Tracks peak-arterial JPEG keyframe capture once per DSA run (baseline vs control)
  const capturedKeyframeTagRef = useRef<string>('');

  // Reset captured cine frames & iFlow cache whenever a new DSA run or case begins
  useEffect(() => {
    cineFramesRef.current = [];
    lastCaptureElapsedRef.current = -1;
    iflowCacheRef.current = { key: '', map: null };
    iflowRoisRef.current = null;
    iflowEmittedKeyRef.current = '';
    capturedKeyframeTagRef.current = '';
    setCineTotalCount(0);
    onCineFramesChangeRef.current?.([]);
  }, [cineRunId, clinicalCase.id]);

  // Emit null iFlow summary cleanly whenever exiting iFlow or Cine Review
  useEffect(() => {
    if (!iflowActive || cineReplayIndex == null) {
      iflowEmittedKeyRef.current = '';
      onIflowSummaryChangeRef.current?.(null);
    }
  }, [iflowActive, cineReplayIndex, cineRunId, clinicalCase.id]);

  // Expose frame-level roadmap concentration getter for "Use Frame as Roadmap"
  useEffect(() => {
    if (!cineRoadmapGetterRef) return;
    cineRoadmapGetterRef.current = (frameIndex: number) => {
      const frames = cineFramesRef.current;
      if (frames.length === 0) return null;
      const idx = clamp(Math.round(frameIndex), 0, frames.length - 1);
      return frames[idx]?.roadmapSnapshot ?? null;
    };
    return () => {
      cineRoadmapGetterRef.current = null;
    };
  }, [cineRoadmapGetterRef]);

  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({ w: 512, h: 420 });
  const viewportSizeRef = useRef(viewportSize);
  viewportSizeRef.current = viewportSize;
  const [gpuExposure, setGpuExposure] = useState<{ kVp: number; mA: number } | null>(null);
  const [gpuAngioActive, setGpuAngioActive] = useState<boolean>(() => isGpuAngioActive());
  const gpuAngioActiveRef = useRef<boolean>(gpuAngioActive);
  gpuAngioActiveRef.current = gpuAngioActive;

  const dragRef = useRef<{
    active: boolean;
    mode: 'orbit' | 'pan';
    startX: number;
    startY: number;
    startAngles: CArmAngles;
  } | null>(null);

  useEffect(() => {
    const url = clinicalCase.volume.source2DImageUrl;
    if (!url) {
      source2DImgRef.current = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      source2DImgRef.current = img;
      lastDrrKeyRef.current = '';
    };
    img.src = url;
  }, [clinicalCase.volume.source2DImageUrl]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      const w = Math.max(120, Math.round(rect.width));
      const h = Math.max(120, Math.round(rect.height));
      setViewportSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // ---------------------------------------------------------------------------
  // 60 FPS rendering loop (reads live props via refs; never restarts)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    let rafId = 0;
    const mk = () => document.createElement('canvas');
    const drrCanvas = mk(); // native skull DRR (DRR resolution)
    const dsaCanvas = mk(); // log-subtracted DSA background (DRR resolution)
    const noiseWeightCanvas = mk(); // signal-dependent grain weight σ ∝ 1/√I (DRR resolution)
    const blushCanvas = mk(); // gyral parenchymal capillary blush (0.4× display resolution)
    const iodineCanvas = mk(); // 0.82× focal-spot MTF arterial iodine layer (composited via multiply)
    const venousCanvas = mk(); // cached half-res 4-stage physiological venous drainage layer (multiply)
    const overlayCanvas = mk(); // cached 3D vessel overlay (device px)
    const roadmapCanvas = mk(); // 0.85× feathered Siemens ClearRoadmap mask silhouette
    const deviceCanvas = mk(); // device layer (device px), enables hollow catheter rails
    const noiseCanvas = mk(); // per-frame two-scale CsI quantum mottle composition (CSS px)

    let drrLum = new Float32Array(1);
    let drrLumW = 1;
    let drrLumH = 1;
    let dsaImg: ImageData | null = null;
    let lastDsaKey = '';
    let lastBlushKey = '';
    let lastVenousKey = '';
    let lastOverlayKey = '';
    let lastRoadmapKey = '';
    let lastRoadmapRef: Record<string, number> | null = null;
    let lastFrameSig = '';
    let lastReplayKey = '';
    let lastNoiseFrame = 0;
    let noiseIdx = 0;
    let noiseOffX = 0;
    let noiseOffY = 0;
    let motionT = 0; // DSA misregistration clock (frozen on LIH)
    let patterns: Array<CanvasPattern | null> | null = null;

    // Index-aligned projection state
    let topo: GraphTopo | null = null;
    let baseProj: ProjBuf = makeProjBuf(1);
    let liveProj: ProjBuf = makeProjBuf(1);
    let liveX = new Float32Array(1);
    let liveY = new Float32Array(1);
    let liveZ = new Float32Array(1);
    let baseProjKey = '';
    let hullPath: Path2D | null = null;
    let venousProj: Array<{
      id: string;
      pts: Float32Array;
      widths: Float32Array;
      territory: VesselTerritory;
      midline: boolean;
      stage: VenousStage;
      fine: boolean;
    }> = [];
    let refluxBoost = new Float32Array(1);

    const renderFrame = (nowMs: number) => {
      rafId = window.requestAnimationFrame(renderFrame);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const { w, h } = viewportSizeRef.current;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const targetW = Math.round(w * dpr);
      const targetH = Math.round(h * dpr);
      let resized = false;
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        resized = true;
      }

      // -----------------------------------------------------------------------
      // DSA Cine Replay Mode & Siemens syngo iFlow Parametric Perfusion View
      // -----------------------------------------------------------------------
      const curReplayIdx = cineReplayIndexRef.current;
      const capturedList = cineFramesRef.current;
      if (curReplayIdx != null && capturedList.length > 0) {
        const showIflow = Boolean(iflowActiveRef.current && capturedList.length >= 4);
        if (showIflow) {
          const iKey = `${cineRunIdRef.current}|${capturedList.length}`;
          if (iflowCacheRef.current.key !== iKey) {
            const map = computeIflowMap(capturedList);
            iflowCacheRef.current = { key: iKey, map };
            if (map) {
              iflowRoisRef.current = {
                roi1: { ...map.defaultRoi1 },
                roi2: { ...map.defaultRoi2 },
                nextSlot: 1,
              };
            } else {
              iflowRoisRef.current = null;
            }
            iflowEmittedKeyRef.current = '';
          }
          const map = iflowCacheRef.current.map;
          const rois = iflowRoisRef.current;
          const emitKey = `${iKey}|${iflowRevRef.current}`;
          if (map && rois && onIflowSummaryChangeRef.current && iflowEmittedKeyRef.current !== emitKey) {
            iflowEmittedKeyRef.current = emitKey;
            onIflowSummaryChangeRef.current(sampleIflowSummary(map, rois.roi1, rois.roi2));
          }

          const rKey = `iflow|${iKey}|${iflowRevRef.current}|${targetW}x${targetH}`;
          if (map && map.colorCanvas && (resized || rKey !== lastReplayKey)) {
            lastReplayKey = rKey;
            lastFrameSig = '';
            ctx.save();
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.imageSmoothingEnabled = true;
            ctx.drawImage(map.colorCanvas, 0, 0, targetW, targetH);

            // Overlay Siemens TTP Colorbar + Plane A interactive Dual-ROI crosshairs in CSS px
            ctx.scale(dpr, dpr);
            const barW = 8;
            const barH = clamp(h * 0.44, 72, Math.max(72, h - 120));
            // Sits left of the right-hand orientation letter so the two never touch
            const barX = w - 50;
            const barY = clamp((h - barH) * 0.5, 56, Math.max(56, h - barH - 44));

            // Plate holds the header, the bar and its three time labels (10px mono)
            fillPlate(ctx, barX - 38, barY - 22, barW + 44, barH + 30, 6);
            ctx.strokeStyle = CHROME_FRAME;
            ctx.lineWidth = 0.75;
            ctx.strokeRect(barX - 0.5, barY - 0.5, barW + 1, barH + 1);

            const steps = 28;
            const stepH = barH / steps;
            for (let s = 0; s < steps; s++) {
              const frac = s / Math.max(1, steps - 1);
              const tSec = 0.4 + frac * Math.max(0.5, Math.max(4.5, map.maxTimeSec) - 0.4);
              const [rr, gg, bb] = iflowTtpToRgb(tSec, map.maxTimeSec);
              ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
              ctx.fillRect(barX, barY + s * stepH, barW, stepH + 0.6);
            }

            ctx.font = CHROME_LABEL_FONT;
            ctx.fillStyle = CHROME_TEXT;
            ctx.textAlign = 'right';
            ctx.textBaseline = 'middle';
            ctx.fillText('0.4s', barX - 5, barY + 4);
            ctx.fillText(`${(map.maxTimeSec * 0.5).toFixed(1)}s`, barX - 5, barY + barH * 0.5);
            ctx.fillText(`${map.maxTimeSec.toFixed(1)}s`, barX - 5, barY + barH - 4);
            // Header in plain words: the colour shows when the contrast peaked (time to peak)
            ctx.fillStyle = CHROME_TEXT_DIM;
            ctx.textAlign = 'center';
            ctx.fillText('PEAK', barX - 12, barY - 11);

            // Frontal-plane markers: 1 (amber) & 2 (blue) crosshair rings
            if (rois && onIflowSummaryChangeRef.current) {
              const drawRoiMarker = (pt: IflowPointNorm, color: string, num: string) => {
                const rx = pt.nx * w;
                const ry = pt.ny * h;
                ctx.save();
                ctx.strokeStyle = CHROME_HALO;
                ctx.lineWidth = 3.2;
                ctx.beginPath();
                ctx.arc(rx, ry, 7, 0, Math.PI * 2);
                ctx.stroke();

                ctx.strokeStyle = color;
                ctx.lineWidth = 1.6;
                ctx.beginPath();
                ctx.arc(rx, ry, 7, 0, Math.PI * 2);
                ctx.moveTo(rx - 11, ry);
                ctx.lineTo(rx - 4, ry);
                ctx.moveTo(rx + 4, ry);
                ctx.lineTo(rx + 11, ry);
                ctx.moveTo(rx, ry - 11);
                ctx.lineTo(rx, ry - 4);
                ctx.moveTo(rx, ry + 4);
                ctx.lineTo(rx, ry + 11);
                ctx.stroke();

                fillPlate(ctx, rx + 9, ry - 17, 14, 14, 3);
                ctx.fillStyle = color;
                ctx.font = CHROME_MARKER_FONT;
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(num, rx + 16, ry - 9.5);
                ctx.restore();
              };
              drawRoiMarker(rois.roi1, ROI_1_COLOR, '1');
              drawRoiMarker(rois.roi2, ROI_2_COLOR, '2');
            }
            ctx.restore();
          }
          return;
        }

        const clampedIdx = clamp(Math.round(curReplayIdx), 0, capturedList.length - 1);
        const snap = capturedList[clampedIdx];
        const rKey = `${clampedIdx}|${capturedList.length}|${targetW}x${targetH}`;
        if (resized || rKey !== lastReplayKey) {
          lastReplayKey = rKey;
          lastFrameSig = ''; // ensure immediate live redraw when exiting replay
          ctx.save();
          ctx.setTransform(1, 0, 0, 1, 0, 0);
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(snap.canvas, 0, 0, targetW, targetH);
          ctx.restore();
        }
        return;
      }
      if (lastReplayKey !== '') {
        lastReplayKey = '';
        lastFrameSig = '';
      }

      const curCase = caseRef.current;
      const sim = simRef.current;
      const A = anglesRef.current;
      const mode = sim.fluoroMode;
      const contrast = sim.contrast;
      const liveXray = sim.fluoroPedalDown || contrast.injecting || contrast.dsaActive;

      if (liveXray && nowMs - lastNoiseFrame > 66) {
        // 15 p/s grain & misregistration update only while the beam is on (LIH freezes both)
        motionT += (nowMs - lastNoiseFrame) / 1000;
        if (motionT > 1e4) motionT = 0;
        lastNoiseFrame = nowMs;
        noiseIdx = (noiseIdx + 1) % NOISE_TILE_COUNT;
        noiseOffX = ((nowMs * 0.37) | 0) % NOISE_TILE_SIZE;
        noiseOffY = ((nowMs * 0.71) | 0) % NOISE_TILE_SIZE;
      }

      // ---- Graph topology + live (deformed) node positions ----
      const graph = curCase.graph;
      const t = getTopo(graph);
      if (t !== topo) {
        topo = t;
        baseProj = makeProjBuf(t.n);
        liveProj = makeProjBuf(t.n);
        liveX = new Float32Array(t.n);
        liveY = new Float32Array(t.n);
        liveZ = new Float32Array(t.n);
        refluxBoost = new Float32Array(t.n);
        baseProjKey = '';
      }
      const n = t.n;
      const def = sim.deformation;
      const hasDeform = !!def && def.positions.length === n * 3;
      let defHash = 0;
      if (hasDeform) {
        const pos = def!.positions;
        for (let i = 0; i < n; i++) {
          liveX[i] = pos[i * 3];
          liveY[i] = pos[i * 3 + 1];
          liveZ[i] = pos[i * 3 + 2];
        }
        const stride = Math.max(1, (n / 24) | 0);
        for (let i = 0; i < n; i += stride) defHash += pos[i * 3] * 1.3 + pos[i * 3 + 1] * 0.7 + pos[i * 3 + 2];
      }

      // ---- Dirty check: skip identical LIH frames ----
      const drrW = Math.max(200, Math.min(448, Math.round(w * 0.78)));
      const drrH = Math.max(200, Math.min(448, Math.round(h * 0.78)));
      const drrKey = `${curCase.volume.id}|${Math.round(A.laoRao * 2) / 2}|${Math.round(A.cranCaud * 2) / 2}|${
        Math.round(A.fovCm * 4) / 4
      }|${Math.round(A.panX)}|${Math.round(A.panY)}|${drrW}x${drrH}`;

      let concDigest = 0;
      const sampleStride = Math.max(1, (n / 28) | 0);
      const coreArr = contrast.nodeCoreConcentration;
      const hasCoreArr = !!coreArr && coreArr.length === n;
      for (let i = 0; i < n; i += sampleStride) {
        const cv = contrast.nodeConcentration[t.ids[i]] ?? 0;
        concDigest += hasCoreArr ? Math.max(cv, coreArr![i]) : cv;
      }
      let venousMax = 0;
      if (contrast.venousPhaseByTerritory) {
        for (const v of Object.values(contrast.venousPhaseByTerritory)) venousMax = Math.max(venousMax, v ?? 0);
      }
      let blushDigest = 0;
      for (const v of Object.values(contrast.capillaryBlush)) blushDigest += v ?? 0;

      const devs = sim.coaxial.devices;
      const devSig = (['bgc', 'aspiration', 'microcatheter', 'microwire', 'stentriever'] as const)
        .map((k) => `${devs[k].inserted ? 1 : 0}${devs[k].insertionMm.toFixed(1)}`)
        .join(',');
      const clot = sim.thrombus;
      const animTick =
        liveXray || sim.coaxial.aspirationPumpOn || devs[sim.coaxial.activeDevice]?.buckling ? (nowMs / 66) | 0 : 0;
      const frameSig = [
        drrKey,
        targetW,
        targetH,
        mode,
        liveXray ? noiseIdx : -1,
        animTick,
        A.collimationX.toFixed(2),
        A.collimationY.toFixed(2),
        sim.show3DOverlayOnFluoro ? 1 : 0,
        sim.showVesselLabels ? 1 : 0,
        sim.examMode ? 1 : 0,
        devSig,
        devs.microwire.torqueDeg.toFixed(0),
        (devs.microwire.distalTorqueDeg ?? devs.microwire.torqueDeg).toFixed(0),
        (devs.microwire.jTipWallContact ?? 0).toFixed(2),
        devs.microwire.jTipPoints?.length ?? 0,
        sim.coaxial.stentrieverDeployed.toFixed(2),
        sim.coaxial.stentPushFluff ? 1 : 0,
        sim.coaxial.bgcBalloonInflated ? 1 : 0,
        sim.coaxial.activeDevice,
        clot.status,
        clot.firmness,
        clot.anchorNodeId,
        clot.currentPosition.x.toFixed(1),
        clot.currentPosition.y.toFixed(1),
        clot.distalEmboliNodeIds.length,
        contrast.roadmapCaptured ? 1 : 0,
        mode === 'roadmap' ? Object.keys(contrast.roadmapConcentrations).length : 0,
        Math.round(concDigest * 30),
        Math.round(blushDigest * 20),
        Math.round(venousMax * 20),
        mode === 'dsa' && contrast.dsaElapsedSec >= 3.2 ? Math.round(contrast.dsaElapsedSec * 5) : 0,
        Math.round((contrast.refluxIntensity ?? 0) * 20),
        (contrast.pixelShiftX ?? 0).toFixed(2),
        (contrast.pixelShiftY ?? 0).toFixed(2),
        (contrast.landmarkMix ?? 0.08).toFixed(2),
        defHash.toFixed(1),
        (sim.deformation?.maxWallBulgeMm ?? 0).toFixed(2),
        sim.deformation?.wallContacts?.length ?? 0,
        Math.round(sim.metrics.reperfusionPercent),
        sim.vasospasm?.active ? Math.round((sim.vasospasm.severity ?? 0) * 50) : 0,
        sim.perforation?.active
          ? `${sim.perforation.sealed ? 1 : 0}:${Math.round(sim.perforation.plumeIntensity * 20)}:${Math.round(sim.perforation.extravasationMl * 10)}`
          : '0',
        sim.dynaCt?.spinMode ?? 'idle',
      ].join('|');
      const cineCaptureDue =
        mode === 'dsa' &&
        contrast.dsaElapsedSec <= 9.0 &&
        cineFramesRef.current.length < 48 &&
        (cineFramesRef.current.length === 0 ||
          contrast.dsaElapsedSec - lastCaptureElapsedRef.current >= 0.18 ||
          contrast.dsaElapsedSec + 0.05 < lastCaptureElapsedRef.current);
      if (!resized && !liveXray && !cineCaptureDue && frameSig === lastFrameSig) return;
      lastFrameSig = frameSig;

      const camera = createCArmCamera(A, w, h);
      const isoScale = camera.pxPerMmAtIso;

      // -----------------------------------------------------------------------
      // Fast Unified WebGL2 Polychromatic Angio Pipeline (Pass-1 Cached Skull +
      // Pass-2 Instanced Additive Vessels/Veins/Blush/3D-Roadmap + Pass-3 6-Bin K-Edge)
      // -----------------------------------------------------------------------
      const gpuAngioRes = renderGpuAngioFrameToContext(
        {
          clinicalCase: curCase,
          simState: sim,
          angles: A,
          widthCss: w,
          heightCss: h,
          dpr,
          motionT,
          noiseOffX,
          noiseOffY,
        },
        ctx
      );
      const usedGpuAngio = gpuAngioRes !== null;
      if (usedGpuAngio) {
        if (!gpuAngioActiveRef.current) {
          gpuAngioActiveRef.current = true;
          setGpuAngioActive(true);
        }
        setGpuExposure((prev) =>
          prev &&
          Math.abs(prev.kVp - gpuAngioRes.kVp) < 0.4 &&
          Math.abs(prev.mA - gpuAngioRes.mA) < 0.25
            ? prev
            : { kVp: gpuAngioRes.kVp, mA: gpuAngioRes.mA }
        );
        if (
          sim.show3DOverlayOnFluoro ||
          (clot.status !== 'extracted' && clot.firmness === 'firm_calcified' && mode !== 'dsa')
        ) {
          if (hasDeform) {
            projectAll(liveX, liveY, liveZ, n, camera, liveProj);
          } else if (baseProjKey !== drrKey + w + 'x' + h) {
            baseProjKey = drrKey + w + 'x' + h;
            projectAll(t.baseX, t.baseY, t.baseZ, n, camera, baseProj);
          }
        }
        ctx.save();
        ctx.scale(dpr, dpr);
        ctx.imageSmoothingEnabled = true;
        // Clip hybrid overlays & devices cleanly inside the GPU lead collimation aperture
        const gpuColX = clamp(A.collimationX, 0, 0.44) * w;
        const gpuColY = clamp(A.collimationY, 0, 0.44) * h;
        if (gpuColX > 0.5 || gpuColY > 0.5) {
          ctx.beginPath();
          ctx.rect(gpuColX, gpuColY, Math.max(1, w - gpuColX * 2), Math.max(1, h - gpuColY * 2));
          ctx.clip();
        }
      }

      const proj = hasDeform ? liveProj : baseProj;
      if (!usedGpuAngio) {
      // -----------------------------------------------------------------------
      // 1. Native skull DRR (WebGL2 GPU Polychromatic 6-Bin + CPU fallback)
      // -----------------------------------------------------------------------
      if (lastDrrKeyRef.current !== drrKey) {
        lastDrrKeyRef.current = drrKey;
        drrCanvas.width = drrW;
        drrCanvas.height = drrH;
        const dctx = drrCanvas.getContext('2d', { willReadFrequently: true });
        if (dctx) {
          const gpuRes = renderGpuDrrToContext(curCase.volume, A, drrW, drrH, dctx);
          if (gpuRes) {
            setGpuExposure((prev) =>
              prev && Math.abs(prev.kVp - gpuRes.kVp) < 0.4 && Math.abs(prev.mA - gpuRes.mA) < 0.25
                ? prev
                : { kVp: gpuRes.kVp, mA: gpuRes.mA }
            );
          } else {
            const img = renderSkullDRRBuffer(curCase.volume, A, drrW, drrH);
            dctx.putImageData(img, 0, 0);
          }
          const img2d = source2DImgRef.current;
          if (img2d && curCase.volume.dims[2] <= 3) {
            dctx.save();
            dctx.globalAlpha = 0.52;
            dctx.filter = 'grayscale(1) contrast(1.15)';
            const fit = Math.min(drrW / img2d.width, drrH / img2d.height) * 0.88;
            const dw = img2d.width * fit;
            const dh = img2d.height * fit;
            dctx.drawImage(img2d, (drrW - dw) * 0.5, (drrH - dh) * 0.5, dw, dh);
            dctx.restore();
          }
          const px = dctx.getImageData(0, 0, drrW, drrH).data;
          drrLum = new Float32Array(drrW * drrH);
          drrLumW = drrW;
          drrLumH = drrH;
          noiseWeightCanvas.width = drrW;
          noiseWeightCanvas.height = drrH;
          const nwCtx = noiseWeightCanvas.getContext('2d');
          const nw = nwCtx ? nwCtx.createImageData(drrW, drrH) : null;
          for (let i = 0, j = 0; i < drrLum.length; i++, j += 4) {
            const l = px[j + 1] / 255;
            drrLum[i] = l;
            if (nw) {
              // Quantum mottle σ ∝ 1/√I: skull base, petrous pyramids & neck are visibly grainier than vault
              const wgt = clamp(0.42 + 0.68 * (Math.sqrt(0.95 / Math.max(0.1, l)) - 1), 0.36, 1);
              nw.data[j] = 255;
              nw.data[j + 1] = 255;
              nw.data[j + 2] = 255;
              nw.data[j + 3] = Math.round(wgt * 255);
            }
          }
          if (nwCtx && nw) nwCtx.putImageData(nw, 0, 0);
          lastDsaKey = '';
        }
      }

      // Baseline projections (roadmap anchor, blush seeds, venous sinuses, skull hull) per angle
      if (baseProjKey !== drrKey + w + 'x' + h) {
        baseProjKey = drrKey + w + 'x' + h;
        projectAll(t.baseX, t.baseY, t.baseZ, n, camera, baseProj);
        const hullPts: Array<[number, number]> = [];
        for (const s of t.vaultSamples) {
          const p = projectPoint3DTo2D(s, camera);
          if (p.depth > 0) hullPts.push([p.x, p.y]);
        }
        const hull = convexHull(hullPts);
        hullPath = null;
        if (hull.length >= 3) {
          hullPath = new Path2D();
          hullPath.moveTo(hull[0][0], hull[0][1]);
          for (let i = 1; i < hull.length; i++) hullPath.lineTo(hull[i][0], hull[i][1]);
          hullPath.closePath();
        }
        venousProj = [];
        for (const vs of graph.venousSinuses ?? []) {
          if (vs.points.length < 2) continue;
          const m = vs.points.length;
          const pts = new Float32Array(m * 2);
          const widths = new Float32Array(m);
          const cls = classifyVenousPath(vs.id);
          const isSss = vs.id === 'sss';
          for (let i = 0; i < m; i++) {
            const p = projectPoint3DTo2D(vs.points[i], camera);
            pts[i * 2] = p.x;
            pts[i * 2 + 1] = p.y;
            const frac = m > 1 ? i / (m - 1) : 0;
            const baseR = vs.radii[i] ?? 2.0;
            // Realistic anatomical taper: anterior SSS narrow (~1.55 mm) widening smoothly toward torcula (~3.5 mm),
            // fine cortical & deep veins kept delicate (~0.42..1.25 mm)
            const physR = isSss
              ? 1.55 + frac * 1.95
              : cls.fine
              ? Math.min(1.25, baseR * 0.72)
              : Math.min(3.0, baseR * 0.76);
            widths[i] = Math.max(cls.fine ? 0.95 : 1.25, physR * 1.72 * p.scalePxPerMm);
          }
          venousProj.push({
            id: vs.id,
            pts,
            widths,
            territory: vs.territory,
            midline: cls.midline,
            stage: cls.stage,
            fine: cls.fine,
          });
        }
        lastBlushKey = '';
        lastVenousKey = '';
        lastRoadmapKey = '';
      }
      if (hasDeform) projectAll(liveX, liveY, liveZ, n, camera, liveProj);

      // -----------------------------------------------------------------------
      // 2. Background per mode
      // -----------------------------------------------------------------------
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.imageSmoothingEnabled = true;

      if (mode === 'dsa') {
        // Physiological mask-vs-live skull micro-motion (0.45–1.15 display px cardiac/respiratory drift)
        // minus operator Pixel-Shift ΔX/ΔY -> subtle crisp dipole ghosts at petrous/orbital/vault/cervical edges
        const toDrr = drrW / w;
        const natDx =
          0.62 + 0.30 * Math.sin(2 * Math.PI * 1.15 * motionT) + 0.18 * Math.sin(0.31 * motionT);
        const natDy =
          0.56 + 0.34 * Math.sin(2 * Math.PI * 0.24 * motionT + 0.7) + 0.14 * Math.cos(2 * Math.PI * 1.15 * motionT);
        const dxPx = (natDx - (contrast.pixelShiftX ?? 0)) * toDrr;
        const dyPx = (natDy - (contrast.pixelShiftY ?? 0)) * toDrr;
        const lm = contrast.landmarkMix ?? 0.08;
        const dsaKey = `${drrKey}|${dxPx.toFixed(2)}|${dyPx.toFixed(2)}|${lm.toFixed(2)}`;
        if (dsaKey !== lastDsaKey && drrLum.length === drrLumW * drrLumH && drrLumW > 1) {
          lastDsaKey = dsaKey;
          dsaCanvas.width = drrLumW;
          dsaCanvas.height = drrLumH;
          const sctx = dsaCanvas.getContext('2d');
          if (sctx) {
            if (!dsaImg || dsaImg.width !== drrLumW || dsaImg.height !== drrLumH) {
              dsaImg = sctx.createImageData(drrLumW, drrLumH);
            }
            computeDsaImage(drrLum, drrLumW, drrLumH, dxPx, dyPx, lm, dsaImg);
            sctx.putImageData(dsaImg, 0, 0);
          }
        }
        ctx.drawImage(dsaCanvas, 0, 0, w, h);
      } else if (mode === 'roadmap') {
        // Siemens ClearRoadmap: bone-compressed dark-slate radiograph
        ctx.drawImage(drrCanvas, 0, 0, w, h);
        ctx.fillStyle = 'rgba(11, 15, 21, 0.44)';
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.drawImage(drrCanvas, 0, 0, w, h);
      }

      // -----------------------------------------------------------------------
      // 3. Gyral Parenchymal Capillary Blush ("Brain Stain") with Pre-Extraction Avascular Wedge
      // -----------------------------------------------------------------------
      if ((mode === 'dsa' || contrast.injecting) && blushDigest > 0.03) {
        const bw = Math.max(64, Math.round(w * 0.4));
        const bh = Math.max(64, Math.round(h * 0.4));
        const terrKeys = Object.keys(contrast.capillaryBlush) as VesselTerritory[];
        const bKey = `${baseProjKey}|${Math.round(sim.metrics.reperfusionPercent / 4)}|${terrKeys
          .map((k) => Math.round((contrast.capillaryBlush[k] ?? 0) * 20))
          .join('')}`;
        if (bKey !== lastBlushKey) {
          lastBlushKey = bKey;
          blushCanvas.width = bw;
          blushCanvas.height = bh;
          const bctx = blushCanvas.getContext('2d');
          if (bctx) {
            bctx.clearRect(0, 0, bw, bh);
            const sx = bw / w;
            const sy = bh / h;
            // Spatial cell deduplication prevents dark pile-up over dense clusters while letting
            // perfused cortical territories form a mottled gyral cloud and leaving occluded territories pale
            const cellPx = Math.max(5, Math.round(8.5 * isoScale * sx));
            const cols = Math.ceil(bw / cellPx) + 1;
            const rows = Math.ceil(bh / cellPx) + 1;
            const occ = new Uint8Array(cols * rows);
            const flowMap = contrast.nodeFlowFactor;
            const concMap = contrast.nodeConcentration;

            for (let i = 0; i < n; i++) {
              if (!t.distal[i] || !baseProj.vis[i]) continue;
              const terr = t.territory[i];
              const terrBlush = contrast.capillaryBlush[terr] ?? 0;
              if (terrBlush <= 0.03) continue;
              const nid = t.ids[i];
              const patency = clamp(
                Math.max(flowMap[nid] ?? 0, (concMap[nid] ?? 0) * 1.15),
                0,
                1
              );
              const stain = terrBlush * patency;
              if (stain <= 0.035) continue;

              const bx = baseProj.x[i] * sx;
              const by = baseProj.y[i] * sy;
              if (bx < -20 || bx > bw + 20 || by < -20 || by > bh + 20) continue;
              const gx = clamp(Math.floor(bx / cellPx), 0, cols - 1);
              const gy = clamp(Math.floor(by / cellPx), 0, rows - 1);
              const cellIdx = gy * cols + gx;
              if (occ[cellIdx] >= 2) continue;
              occ[cellIdx]++;

              const mottle = t.gyralMottle[i];
              const cloudR = clamp((13.5 + 6.5 * mottle) * isoScale * sx, 6, bw * 0.16);
              const peakA = clamp(stain * mottle * 0.28, 0.02, 0.36);
              const g = bctx.createRadialGradient(bx, by, cloudR * 0.12, bx, by, cloudR);
              g.addColorStop(0, `rgba(14, 18, 24, ${peakA.toFixed(3)})`);
              g.addColorStop(0.55, `rgba(18, 22, 28, ${(peakA * 0.56).toFixed(3)})`);
              g.addColorStop(1, 'rgba(20, 24, 30, 0)');
              bctx.fillStyle = g;
              bctx.beginPath();
              bctx.arc(bx, by, cloudR, 0, Math.PI * 2);
              bctx.fill();
            }
          }
        }
        ctx.save();
        if (hullPath) ctx.clip(hullPath);
        ctx.globalCompositeOperation = 'multiply';
        // Capped cleanly <= 0.20 in DSA so avascular wedge vs perfused gyral stain reads photographically
        ctx.globalAlpha = mode === 'dsa' ? 0.195 : 0.07;
        ctx.drawImage(blushCanvas, 0, 0, w, h);
        ctx.restore();
      }

      // -----------------------------------------------------------------------
      // 4. Siemens ClearRoadmap: 0.85× feathered silver-white fluoroscopic mask on BASELINE anatomy
      // -----------------------------------------------------------------------
      if (mode === 'roadmap') {
        const src = contrast.roadmapCaptured ? contrast.roadmapConcentrations : contrast.nodeConcentration;
        const rmW = Math.max(120, Math.round(w * 0.85));
        const rmH = Math.max(120, Math.round(h * 0.85));
        const drawFeatheredRoadmap = (target: CanvasRenderingContext2D) => {
          // Soft outer penumbra halo so roadmap looks like a real captured fluoro mask, not sharp vector paint
          strokeEdgeBuckets(target, t, baseProj, (i) => src[t.ids[i]] ?? 0, {
            minC: 0.04,
            cuts: [0.35],
            alphas: [0.15, 0.30],
            widthMul: 1.32,
            minW: 2.1,
            rgb: '218, 226, 236',
            isoScale,
            attenByDiameter: true,
          });
          // Soft silver-white vessel core
          strokeEdgeBuckets(target, t, baseProj, (i) => src[t.ids[i]] ?? 0, {
            minC: 0.04,
            cuts: [0.35],
            alphas: [0.34, 0.70],
            widthMul: 0.92,
            minW: 1.4,
            rgb: '232, 238, 246',
            isoScale,
            attenByDiameter: true,
          });
        };
        if (contrast.roadmapCaptured) {
          const rmKey = `${baseProjKey}|${curCase.id}|${rmW}x${rmH}`;
          if (rmKey !== lastRoadmapKey || lastRoadmapRef !== contrast.roadmapConcentrations) {
            lastRoadmapKey = rmKey;
            lastRoadmapRef = contrast.roadmapConcentrations;
            roadmapCanvas.width = rmW;
            roadmapCanvas.height = rmH;
            const rctx = roadmapCanvas.getContext('2d');
            if (rctx) {
              rctx.setTransform(rmW / w, 0, 0, rmH / h, 0, 0);
              rctx.clearRect(0, 0, w, h);
              drawFeatheredRoadmap(rctx);
            }
          }
          ctx.drawImage(roadmapCanvas, 0, 0, w, h);
        } else {
          roadmapCanvas.width = rmW;
          roadmapCanvas.height = rmH;
          const rctx = roadmapCanvas.getContext('2d');
          if (rctx) {
            rctx.setTransform(rmW / w, 0, 0, rmH / h, 0, 0);
            rctx.clearRect(0, 0, w, h);
            drawFeatheredRoadmap(rctx);
            ctx.drawImage(roadmapCanvas, 0, 0, w, h);
          }
        }
      }

      // -----------------------------------------------------------------------
      // 5. Photographic 3-pass cylindrical Beer-Lambert iodine bolus (0.82× MTF -> multiply)
      // -----------------------------------------------------------------------
      const reflux = contrast.refluxIntensity ?? 0;
      let hasReflux = false;
      if (reflux > 0.02) {
        refluxBoost.fill(0);
        const srcDev = devs[contrast.sourceDevice];
        if (srcDev && srcDev.inserted && srcDev.pathNodeIds.length > 1) {
          const path = srcDev.pathNodeIds;
          let tipIdx = path.lastIndexOf(srcDev.tipNodeId);
          if (tipIdx < 0) tipIdx = path.length - 1;
          let dist = 0;
          for (let k = tipIdx; k >= 0; k--) {
            const gi = t.index.get(path[k]);
            if (gi === undefined) continue;
            if (k < tipIdx) {
              const gj = t.index.get(path[k + 1]);
              if (gj !== undefined) {
                dist += Math.hypot(t.baseX[gi] - t.baseX[gj], t.baseY[gi] - t.baseY[gj], t.baseZ[gi] - t.baseZ[gj]);
              }
            }
            if (dist > 45) break;
            refluxBoost[gi] = reflux * 0.75 * (1 - dist / 45);
            hasReflux = true;
          }
        }
      }
      const core = contrast.nodeCoreConcentration;
      const wall = contrast.nodeWallConcentration;
      const twoLayer = !!core && !!wall && core.length === n && wall.length === n;
      const concAt = (i: number): number => {
        const c = contrast.nodeConcentration[t.ids[i]] ?? 0;
        return hasReflux ? Math.max(c, refluxBoost[i]) : c;
      };
      const coreAt = twoLayer ? (i: number) => Math.max(core![i], hasReflux ? refluxBoost[i] : 0) : concAt;
      const wallAt = twoLayer ? (i: number) => Math.max(wall![i], hasReflux ? refluxBoost[i] * 0.8 : 0) : (i: number) => concAt(i) * 0.85;

      // Also verify peak core concentration or active perforation SAH plume so zero-contrast frames skip iodineCanvas
      const perf = sim.perforation;
      const hasExtravPlume = Boolean(
        perf && perf.position && (perf.plumeIntensity > 0.02 || perf.extravasationMl > 0.15)
      );
      let hasIodine = concDigest > 0.005 || hasReflux || hasExtravPlume;
      if (!hasIodine && twoLayer) {
        for (let i = 0; i < n; i += 4) {
          if (core![i] > 0.02 || wall![i] > 0.02) {
            hasIodine = true;
            break;
          }
        }
      }

      if (hasIodine) {
        const iw = Math.max(120, Math.round(w * 0.82));
        const ih = Math.max(120, Math.round(h * 0.82));
        if (iodineCanvas.width !== iw || iodineCanvas.height !== ih) {
          iodineCanvas.width = iw;
          iodineCanvas.height = ih;
        }
        const ictx = iodineCanvas.getContext('2d');
        if (ictx) {
          const strength = mode === 'dsa' ? 0.98 : mode === 'roadmap' ? 0.44 : 0.82;
          const posX = hasDeform ? liveX : t.baseX;
          const posY = hasDeform ? liveY : t.baseY;
          const posZ = hasDeform ? liveZ : t.baseZ;

          // Build Canvas2D fallback vasospasm constriction lookup
          const sp = sim.vasospasm;
          let spasmSet: Set<string> | null = null;
          let spasmCoreMul = 1;
          if (sp && sp.active && sp.severity > 0.02 && sp.affectedNodeIds.length > 0) {
            spasmSet = new Set(sp.affectedNodeIds);
            spasmCoreMul = Math.max(0.22, 1 - clamp(sp.severity, 0, 0.92) * 0.72);
          }

          // White background = identity in `multiply` compositing; dark strokes multiply transmission cleanly
          ictx.setTransform(1, 0, 0, 1, 0, 0);
          ictx.fillStyle = '#ffffff';
          ictx.fillRect(0, 0, iw, ih);
          ictx.setTransform(iw / w, 0, 0, ih / h, 0, 0);

          strokeCylindricalIodine(
            ictx,
            t,
            proj,
            posX,
            posY,
            posZ,
            camera.beamDir,
            wallAt,
            coreAt,
            isoScale,
            strength,
            spasmSet ? (idx) => (spasmSet!.has(t.ids[idx]) ? spasmCoreMul : 1) : undefined
          );

          // Feathered blunt arterial meniscus cutoff at the proximal clot face (pure radiographic occlusion sign)
          const ai = t.index.get(clot.anchorNodeId);
          if (clot.status !== 'extracted' && ai !== undefined && concAt(ai) > 0.12 && proj.vis[ai]) {
            const cMen = clamp(concAt(ai), 0.15, 1);
            const rPx = Math.max(2.4, t.radius[ai] * 1.12 * proj.s[ai]);
            ictx.fillStyle = `rgba(14, 18, 24, ${(0.34 * strength * cMen).toFixed(3)})`;
            ictx.beginPath();
            ictx.arc(proj.x[ai], proj.y[ai], rPx * 1.32, 0, Math.PI * 2);
            ictx.fill();
            ictx.fillStyle = `rgba(8, 11, 16, ${(0.68 * strength * cMen).toFixed(3)})`;
            ictx.beginPath();
            ictx.arc(proj.x[ai], proj.y[ai], rPx * 0.86, 0, Math.PI * 2);
            ictx.fill();
          }

          // Mirror pulsatile SAH contrast extravasation cloud in Canvas2D fallback
          if (hasExtravPlume && perf?.position) {
            const baseR = clamp(2.5 + perf.extravasationMl * 1.45, 2.5, 14.0);
            const cFlow = def?.cardiacFlowFactor ?? 1.0;
            const cPhase = def?.cardiacPhase ?? 0;
            const beatPulse = 1 + 0.16 * clamp(cFlow - 1.0, -0.4, 0.85) * (perf.sealed ? 0.12 : 1.0);
            const plumeStr = clamp(
              Math.max(perf.plumeIntensity * 0.9, Math.min(0.65, perf.extravasationMl * 0.14)) *
                (perf.sealed ? 0.6 : 1.0),
              0.04,
              1.0
            );
            const lobes: Array<[number, number, number, number, number]> = [
              [0, 0, 0, 0.72, 0.56],
              [0.62, 0.35, 0.25, 0.6, 0.36],
              [-0.55, 0.42, 0.3, 0.56, 0.34],
              [0.24, -0.68, 0.22, 0.58, 0.32],
              [-0.38, -0.46, -0.35, 0.52, 0.28],
              [0.48, -0.22, 0.58, 0.5, 0.26],
            ];
            for (let l = 0; l < lobes.length; l++) {
              const [dx, dy, dz, rMul, wgt] = lobes[l];
              const billow = l === 0 ? 1 : 0.9 + 0.14 * Math.sin(cPhase * Math.PI * 2 + l * 1.1);
              const off = baseR * 0.56 * billow;
              const lp = projectPoint3DTo2D(
                {
                  x: perf.position.x + dx * off,
                  y: perf.position.y + dy * off,
                  z: perf.position.z + dz * off,
                },
                camera
              );
              if (!lp.visible) continue;
              const rPx = clamp(baseR * rMul * beatPulse * billow * lp.scalePxPerMm, 3, 60);
              const aPeak = clamp(plumeStr * wgt * strength, 0.04, 0.72);
              const g = ictx.createRadialGradient(lp.x, lp.y, rPx * 0.1, lp.x, lp.y, rPx);
              g.addColorStop(0, `rgba(10, 14, 20, ${aPeak.toFixed(3)})`);
              g.addColorStop(0.55, `rgba(16, 20, 26, ${(aPeak * 0.5).toFixed(3)})`);
              g.addColorStop(1, 'rgba(18, 22, 28, 0)');
              ictx.fillStyle = g;
              ictx.beginPath();
              ictx.arc(lp.x, lp.y, rPx, 0, Math.PI * 2);
              ictx.fill();
            }
          }

          // Composite via true Beer-Lambert `multiply` (hardware bilinear upscale imparts ~0.4mm focal-spot MTF!)
          ctx.save();
          ctx.globalCompositeOperation = 'multiply';
          ctx.drawImage(iodineCanvas, 0, 0, w, h);
          ctx.restore();
        }
      }

      // -----------------------------------------------------------------------
      // 6. Staggered 4-stage physiological venous drainage (DSA mode, half-res -> multiply)
      // -----------------------------------------------------------------------
      if (mode === 'dsa' && venousMax > 0.04 && contrast.dsaElapsedSec >= 3.25 && venousProj.length > 0) {
        const vp = contrast.venousPhaseByTerritory!;
        const tElapsed = contrast.dsaElapsedSec;
        const vw = Math.max(96, Math.round(w * 0.5));
        const vh = Math.max(96, Math.round(h * 0.5));
        const vKey = `${baseProjKey}|${vw}x${vh}|${Math.round(tElapsed * 5)}|${Math.round(
          venousMax * 16
        )}|${Math.round((vp.right_mca ?? 0) * 12)}|${Math.round((vp.left_mca ?? 0) * 12)}`;

        if (vKey !== lastVenousKey) {
          lastVenousKey = vKey;
          if (venousCanvas.width !== vw || venousCanvas.height !== vh) {
            venousCanvas.width = vw;
            venousCanvas.height = vh;
          }
          const vctx = venousCanvas.getContext('2d');
          if (vctx) {
            vctx.setTransform(vw / w, 0, 0, vh / h, 0, 0);
            vctx.clearRect(0, 0, w, h);
            vctx.lineCap = 'round';
            vctx.lineJoin = 'round';

            const envCort = venousStageEnvelope('early_cortical', tElapsed);
            const envDeep = venousStageEnvelope('deep_venous', tElapsed);
            const envSinus = venousStageEnvelope('dural_sinus', tElapsed);
            const envJug = venousStageEnvelope('jugular_outflow', tElapsed);

            for (const vs of venousProj) {
              const stageEnv =
                vs.stage === 'early_cortical'
                  ? envCort
                  : vs.stage === 'deep_venous'
                  ? envDeep
                  : vs.stage === 'dural_sinus'
                  ? envSinus
                  : envJug;
              if (stageEnv <= 0.02) continue;

              const rawTerr = vs.midline ? venousMax : vp[vs.territory] ?? 0;
              // Contralateral lateral sinuses drain much more faintly (<= 0.35x ipsilateral)
              const hemiWeight = vs.midline || rawTerr >= venousMax * 0.55 ? 1.0 : 0.32;
              const vLevel = rawTerr * hemiWeight * stageEnv;
              if (vLevel <= 0.03) continue;

              // Soften midline SSS when viewed near-AP (end-on anterior/posterior fold) so its
              // outer edges melt seamlessly into the surrounding parenchymal stain
              const sssApSoft = vs.id === 'sss' && Math.abs(camera.beamDir.y) > 0.65;
              // Fine cortical & deep veins stay delicate; major dural sinuses build rich late density
              const maxAlpha = (vs.fine ? 0.21 : 0.28) * (sssApSoft ? 0.76 : 1);
              const coreAlpha = clamp(vLevel * maxAlpha, 0.014, maxAlpha);
              const midAlpha = coreAlpha * (sssApSoft ? 0.44 : 0.48);
              const haloAlpha = coreAlpha * (sssApSoft ? 0.3 : 0.24);

              // Continuous tapered quadratic-spline ribbons (natural taper, zero round-cap seam dots!)
              fillTaperedVenousRibbon(
                vctx,
                vs.pts,
                vs.widths,
                sssApSoft ? 1.72 : vs.fine ? 1.46 : 1.58,
                haloAlpha
              );
              fillTaperedVenousRibbon(
                vctx,
                vs.pts,
                vs.widths,
                sssApSoft ? 1.24 : vs.fine ? 1.04 : 1.14,
                midAlpha
              );
              fillTaperedVenousRibbon(
                vctx,
                vs.pts,
                vs.widths,
                sssApSoft ? 0.8 : vs.fine ? 0.68 : 0.76,
                coreAlpha
              );
            }
          }
        }
        ctx.save();
        ctx.globalCompositeOperation = 'multiply';
        ctx.drawImage(venousCanvas, 0, 0, w, h);
        ctx.restore();
      }
      } // end Canvas2D fallback Sections 1–6

      // -----------------------------------------------------------------------
      // 7. Optional educational 3D overlay (cached) + radiographically honest thrombus
      // -----------------------------------------------------------------------
      if (sim.show3DOverlayOnFluoro) {
        const flowSig = `${clot.status}|${clot.anchorNodeId}|${sim.coaxial.bgcBalloonInflated ? 1 : 0}|${Math.round(
          sim.metrics.reperfusionPercent
        )}|${clot.distalEmboliNodeIds.length}`;
        const ovKey = `${drrKey}|${curCase.id}|${sim.showVesselLabels ? 1 : 0}|${flowSig}|${targetW}x${targetH}|${defHash.toFixed(1)}`;
        if (ovKey !== lastOverlayKey) {
          lastOverlayKey = ovKey;
          overlayCanvas.width = targetW;
          overlayCanvas.height = targetH;
          const octx = overlayCanvas.getContext('2d');
          if (octx) {
            octx.setTransform(dpr, 0, 0, dpr, 0, 0);
            octx.clearRect(0, 0, w, h);
            const perfused = (i: number) => ((contrast.nodeFlowFactor[t.ids[i]] ?? 1) >= 0.35 ? 1 : 0);
            const ischemic = (i: number) => ((contrast.nodeFlowFactor[t.ids[i]] ?? 1) < 0.35 ? 1 : 0);
            strokeEdgeBuckets(octx, t, proj, perfused, {
              minC: 0.5, cuts: [], alphas: [0.24], widthMul: 1, minW: 1.4, rgb: OVERLAY_FLOWING_RGB, isoScale,
            });
            strokeEdgeBuckets(octx, t, proj, ischemic, {
              minC: 0.5, cuts: [], alphas: [0.22], widthMul: 1, minW: 1.4, rgb: OVERLAY_BLOCKED_RGB, isoScale,
            });
            if (sim.showVesselLabels) {
              const seen = new Set<string>();
              octx.font = CHROME_LABEL_FONT;
              octx.textBaseline = 'middle';
              for (let i = 0; i < n; i += 4) {
                const node = graph.nodes[t.ids[i]];
                let tag: string | null = null;
                if (node.segmentName.includes('M1')) tag = node.territory === 'left_mca' ? 'L-M1' : 'R-M1';
                else if (node.segmentName.includes('M2')) tag = node.territory === 'left_mca' ? 'L-M2' : 'R-M2';
                else if (node.segmentName.includes('Basilar')) tag = 'BA';
                else if (node.segmentName.includes('Cavernous')) tag = node.territory === 'left_ica' ? 'L-ICA' : 'R-ICA';
                else if (node.segmentName.includes('A1')) tag = node.territory === 'left_aca' ? 'L-A1' : 'R-A1';
                if (!tag || seen.has(tag) || !proj.vis[i]) continue;
                seen.add(tag);
                fillPlate(octx, proj.x[i] + 6, proj.y[i] - 7.5, octx.measureText(tag).width + 10, 15, 3);
                octx.fillStyle = CHROME_TEXT;
                octx.fillText(tag, proj.x[i] + 11, proj.y[i] + 0.5);
              }
            }
          }
        }
        ctx.save();
        ctx.globalAlpha = mode === 'dsa' ? 0.26 : 1;
        ctx.drawImage(overlayCanvas, 0, 0, w, h);
        ctx.globalAlpha = mode === 'dsa' ? 0.5 : 1;
        if (clot.status !== 'extracted') {
          const pulse = liveXray ? 0.78 + 0.22 * Math.sin(nowMs * 0.006) : 0.92;
          if (clot.status === 'retrieving' || clot.status === 'engaged') {
            const pc = projectPoint3DTo2D(clot.currentPosition, camera);
            if (pc.visible) {
              ctx.fillStyle = `rgba(220, 38, 38, ${(0.5 * pulse).toFixed(3)})`;
              ctx.beginPath();
              ctx.arc(pc.x, pc.y, Math.max(4.5, 2.2 * pc.scalePxPerMm), 0, Math.PI * 2);
              ctx.fill();
            }
          } else {
            const idx = clot.coveredNodeIds.map((id) => t.index.get(id)).filter((v): v is number => v !== undefined);
            const ai = t.index.get(clot.anchorNodeId);
            ctx.strokeStyle = `rgba(220, 38, 38, ${(0.62 * pulse).toFixed(3)})`;
            ctx.fillStyle = ctx.strokeStyle;
            ctx.lineCap = 'round';
            if (idx.length >= 2) {
              ctx.lineWidth = Math.max(4.5, (ai !== undefined ? t.radius[ai] : 1.4) * 2.3 * isoScale);
              ctx.beginPath();
              let started = false;
              for (const i of idx) {
                if (!proj.vis[i]) continue;
                if (!started) {
                  ctx.moveTo(proj.x[i], proj.y[i]);
                  started = true;
                } else ctx.lineTo(proj.x[i], proj.y[i]);
              }
              ctx.stroke();
            } else if (ai !== undefined && proj.vis[ai]) {
              ctx.beginPath();
              ctx.arc(proj.x[ai], proj.y[ai], Math.max(5, 2 * proj.s[ai]), 0, Math.PI * 2);
              ctx.fill();
            }
          }
          for (const eid of clot.distalEmboliNodeIds) {
            const i = t.index.get(eid);
            if (i === undefined || !proj.vis[i]) continue;
            ctx.fillStyle = 'rgba(245, 181, 68, 0.85)';
            ctx.beginPath();
            ctx.arc(proj.x[i], proj.y[i], 3.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      } else if (
        clot.status !== 'extracted' &&
        clot.firmness === 'firm_calcified' &&
        mode !== 'dsa'
      ) {
        // Pure hospital X-ray honesty: soft/mixed clots are radiolucent (seen only via DSA meniscus cutoff);
        // calcified clots show only a faint monochrome radiographic hyperdense speckle on native Fluoro/Roadmap
        ctx.save();
        ctx.fillStyle = mode === 'roadmap' ? 'rgba(215, 224, 234, 0.16)' : 'rgba(18, 22, 28, 0.22)';
        const specNodes =
          clot.status === 'retrieving' || clot.status === 'engaged'
            ? []
            : clot.coveredNodeIds.slice(0, 4);
        if (specNodes.length > 0) {
          for (let k = 0; k < specNodes.length; k++) {
            const ni = t.index.get(specNodes[k]);
            if (ni === undefined || !proj.vis[ni]) continue;
            const rSpec = clamp((0.65 + (k % 2) * 0.35) * proj.s[ni], 1.1, 2.4);
            ctx.beginPath();
            ctx.arc(proj.x[ni], proj.y[ni], rSpec, 0, Math.PI * 2);
            ctx.fill();
          }
        } else {
          const pc = projectPoint3DTo2D(clot.currentPosition, camera);
          if (pc.visible) {
            ctx.beginPath();
            ctx.arc(pc.x, pc.y, clamp(0.9 * pc.scalePxPerMm, 1.3, 2.4), 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      }

      // -----------------------------------------------------------------------
      // 8. Devices on their own layer (hollow rails via destination-out), then composited
      // -----------------------------------------------------------------------
      if (deviceCanvas.width !== targetW || deviceCanvas.height !== targetH) {
        deviceCanvas.width = targetW;
        deviceCanvas.height = targetH;
      }
      const dvx = deviceCanvas.getContext('2d');
      if (dvx) {
        dvx.setTransform(1, 0, 0, 1, 0, 0);
        dvx.clearRect(0, 0, targetW, targetH);
        dvx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawDevices(dvx, sim, camera, mode, nowMs);
        ctx.drawImage(deviceCanvas, 0, 0, w, h);
      }

      if (!usedGpuAngio) {
      // -----------------------------------------------------------------------
      // 9. Two-scale CsI signal-dependent Poisson-Gaussian quantum grain (σ ∝ 1/√I), frozen on LIH
      // -----------------------------------------------------------------------
      if (!patterns) patterns = getNoiseTiles().map((tile) => ctx.createPattern(tile, 'repeat'));
      const pat = patterns[noiseIdx];
      if (pat && noiseWeightCanvas.width > 1) {
        if (noiseCanvas.width !== w || noiseCanvas.height !== h) {
          noiseCanvas.width = w;
          noiseCanvas.height = h;
        }
        const nctx = noiseCanvas.getContext('2d');
        if (nctx) {
          nctx.globalCompositeOperation = 'source-over';
          nctx.clearRect(0, 0, w, h);
          nctx.save();
          nctx.translate(-noiseOffX, -noiseOffY);
          nctx.fillStyle = pat;
          nctx.fillRect(noiseOffX, noiseOffY, w, h);
          nctx.restore();
          nctx.globalCompositeOperation = 'destination-in';
          nctx.drawImage(noiseWeightCanvas, 0, 0, w, h);
          nctx.globalCompositeOperation = 'source-over';
          ctx.save();
          // Calibrated radiographic dose texture: gritty low-dose Fluoro/Roadmap, √2-variance crisp DSA cine
          ctx.globalAlpha = mode === 'dsa' ? 0.58 : mode === 'roadmap' ? 0.86 : 0.92;
          ctx.drawImage(noiseCanvas, 0, 0, w, h);
          ctx.restore();
        }
      }

      // -----------------------------------------------------------------------
      // 10. Flat-panel edge falloff, lead collimation shutters with 5px focal-spot penumbra, isocenter ticks
      // -----------------------------------------------------------------------
      const eg = ctx.createRadialGradient(w * 0.5, h * 0.5, Math.min(w, h) * 0.4, w * 0.5, h * 0.5, Math.hypot(w, h) * 0.56);
      eg.addColorStop(0, 'rgba(0,0,0,0)');
      eg.addColorStop(0.82, 'rgba(0,0,0,0.14)');
      eg.addColorStop(1, 'rgba(0,0,0,0.52)');
      ctx.fillStyle = eg;
      ctx.fillRect(0, 0, w, h);

      const colX = clamp(A.collimationX, 0, 0.44) * w;
      const colY = clamp(A.collimationY, 0, 0.44) * h;
      if (colX > 0.5 || colY > 0.5) {
        const pen = 5.5; // realistic X-ray focal-spot shutter penumbra (~5px, never a hard 1px CSS line)
        ctx.fillStyle = '#05070a';
        if (colX > 0.5) {
          ctx.fillRect(0, 0, colX, h);
          ctx.fillRect(w - colX, 0, colX, h);
          // Left blade inner penumbra
          const gL = ctx.createLinearGradient(colX, 0, colX + pen, 0);
          gL.addColorStop(0, 'rgba(5, 7, 10, 0.94)');
          gL.addColorStop(0.45, 'rgba(5, 7, 10, 0.34)');
          gL.addColorStop(1, 'rgba(5, 7, 10, 0)');
          ctx.fillStyle = gL;
          ctx.fillRect(colX, 0, pen, h);
          // Right blade inner penumbra
          const gR = ctx.createLinearGradient(w - colX, 0, w - colX - pen, 0);
          gR.addColorStop(0, 'rgba(5, 7, 10, 0.94)');
          gR.addColorStop(0.45, 'rgba(5, 7, 10, 0.34)');
          gR.addColorStop(1, 'rgba(5, 7, 10, 0)');
          ctx.fillStyle = gR;
          ctx.fillRect(w - colX - pen, 0, pen, h);
        }
        if (colY > 0.5) {
          ctx.fillStyle = '#05070a';
          ctx.fillRect(0, 0, w, colY);
          ctx.fillRect(0, h - colY, w, colY);
          // Top blade inner penumbra
          const gT = ctx.createLinearGradient(0, colY, 0, colY + pen);
          gT.addColorStop(0, 'rgba(5, 7, 10, 0.94)');
          gT.addColorStop(0.45, 'rgba(5, 7, 10, 0.34)');
          gT.addColorStop(1, 'rgba(5, 7, 10, 0)');
          ctx.fillStyle = gT;
          ctx.fillRect(0, colY, w, pen);
          // Bottom blade inner penumbra
          const gB = ctx.createLinearGradient(0, h - colY, 0, h - colY - pen);
          gB.addColorStop(0, 'rgba(5, 7, 10, 0.94)');
          gB.addColorStop(0.45, 'rgba(5, 7, 10, 0.34)');
          gB.addColorStop(1, 'rgba(5, 7, 10, 0)');
          ctx.fillStyle = gB;
          ctx.fillRect(0, h - colY - pen, w, pen);
        }
      }
      } // end Canvas2D fallback Sections 9–10

      // Isocentre ticks: neutral and faint
      ctx.strokeStyle = 'rgba(15, 15, 14, 0.2)';
      ctx.lineWidth = 1;
      const isoX = w * 0.5;
      const isoY = h * 0.5;
      ctx.beginPath();
      ctx.moveTo(isoX - 10, isoY);
      ctx.lineTo(isoX - 4, isoY);
      ctx.moveTo(isoX + 4, isoY);
      ctx.lineTo(isoX + 10, isoY);
      ctx.moveTo(isoX, isoY - 10);
      ctx.lineTo(isoX, isoY - 4);
      ctx.moveTo(isoX, isoY + 4);
      ctx.lineTo(isoX, isoY + 10);
      ctx.stroke();
      ctx.restore();

      // -----------------------------------------------------------------------
      // 11. DSA Cine Frame-Buffer Capture (every 0.18s up to 9.0s, max 48 frames)
      // -----------------------------------------------------------------------
      if (mode === 'dsa' && contrast.dsaElapsedSec <= 9.0 && cineReplayIndexRef.current == null) {
        const elapsed = contrast.dsaElapsedSec;
        const frames = cineFramesRef.current;
        // If elapsed reset backward (fresh run without cineRunId bump), reset buffer cleanly
        if (frames.length > 0 && elapsed + 0.05 < lastCaptureElapsedRef.current) {
          frames.length = 0;
          lastCaptureElapsedRef.current = -1;
          iflowCacheRef.current = { key: '', map: null };
          capturedKeyframeTagRef.current = '';
          setCineTotalCount(0);
          onCineFramesChangeRef.current?.([]);
        }
        const due =
          frames.length < 48 &&
          (frames.length === 0 || elapsed - lastCaptureElapsedRef.current >= 0.18);
        if (due) {
          const snapW = Math.max(160, Math.min(640, Math.round(w)));
          const snapH = Math.max(120, Math.round(snapW * (h / Math.max(1, w))));
          const snapCanvas = document.createElement('canvas');
          snapCanvas.width = snapW;
          snapCanvas.height = snapH;
          const sctx = snapCanvas.getContext('2d');
          if (sctx) {
            sctx.imageSmoothingEnabled = true;
            sctx.drawImage(canvas, 0, 0, snapW, snapH);
            const capPhase: DsaCineFrameMeta['phase'] =
              elapsed < 0.25
                ? 'mask'
                : contrast.angiographicPhase && contrast.angiographicPhase !== 'idle'
                ? contrast.angiographicPhase
                : elapsed < 2.4
                ? 'arterial'
                : elapsed < 4.0
                ? 'capillary'
                : 'venous';

            let maxConc = 0;
            for (let i = 0; i < n; i++) {
              const cv = contrast.nodeConcentration[t.ids[i]] ?? 0;
              if (cv > maxConc) maxConc = cv;
            }
            const roadmapSnapshot = maxConc > 0.12 ? { ...contrast.nodeConcentration } : null;

            frames.push({
              canvas: snapCanvas,
              elapsedSec: elapsed,
              phase: capPhase,
              roadmapSnapshot,
            });
            lastCaptureElapsedRef.current = elapsed;
            setCineTotalCount(frames.length);

            if (onCineFramesChangeRef.current) {
              const metas: DsaCineFrameMeta[] = frames.map((fr, idx) => ({
                index: idx,
                elapsedSec: fr.elapsedSec,
                phase: fr.phase,
                hasRoadmapSnapshot: fr.roadmapSnapshot !== null,
              }));
              onCineFramesChangeRef.current(metas);
            }
          }
        }

        // Automatic peak-arterial Baseline / Control DSA keyframe JPEG capture for Printable Report
        // (A first, early frame is kept as well: the demo saves its roadmap after 1.5 s, which
        // ends the run before the peak frame. The peak frame replaces it when the run gets there.)
        if (
          onDsaKeyframeCapturedRef.current &&
          elapsed >= 1.2 &&
          elapsed <= 2.75
        ) {
          const kind: 'baseline' | 'control' = clot.status === 'extracted' ? 'control' : 'baseline';
          const tag = `${cineRunIdRef.current}|${kind}|${elapsed >= 1.75 ? 'peak' : 'early'}`;
          if (capturedKeyframeTagRef.current !== tag) {
            capturedKeyframeTagRef.current = tag;
            try {
              const repW = Math.max(200, Math.min(480, Math.round(w)));
              const repH = Math.max(150, Math.round(repW * (h / Math.max(1, w))));
              const repCanvas = document.createElement('canvas');
              repCanvas.width = repW;
              repCanvas.height = repH;
              const rctx = repCanvas.getContext('2d');
              if (rctx) {
                rctx.imageSmoothingEnabled = true;
                rctx.drawImage(canvas, 0, 0, repW, repH);
                const dataUrl = repCanvas.toDataURL('image/jpeg', 0.82);
                if (dataUrl && dataUrl.startsWith('data:image/')) {
                  onDsaKeyframeCapturedRef.current(kind, dataUrl);
                }
              }
            } catch {
              // Ignore canvas export errors in restricted environments
            }
          }
        }
      }
    };

    rafId = window.requestAnimationFrame(renderFrame);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  // ---------------------------------------------------------------------------
  // Direct mouse interaction: click in iFlow = place ROI 1/2; drag = C-arm orbit; Shift/right = pan; wheel = FOV
  // ---------------------------------------------------------------------------
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    // Interactive Dual-ROI placement on Plane A while syngo iFlow is active
    if (
      e.button === 0 &&
      cineReplayIndexRef.current != null &&
      iflowActiveRef.current &&
      onIflowSummaryChangeRef.current &&
      iflowCacheRef.current.map
    ) {
      const rect = e.currentTarget.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const nx = clamp((e.clientX - rect.left) / rect.width, 0.04, 0.96);
        const ny = clamp((e.clientY - rect.top) / rect.height, 0.04, 0.96);
        const map = iflowCacheRef.current.map;
        const cur = iflowRoisRef.current ?? {
          roi1: { ...map.defaultRoi1 },
          roi2: { ...map.defaultRoi2 },
          nextSlot: 1 as const,
        };
        const nextRois =
          cur.nextSlot === 1
            ? { roi1: { nx, ny }, roi2: cur.roi2, nextSlot: 2 as const }
            : { roi1: cur.roi1, roi2: { nx, ny }, nextSlot: 1 as const };
        iflowRoisRef.current = nextRois;
        iflowRevRef.current += 1;
        iflowEmittedKeyRef.current = `${iflowCacheRef.current.key}|${iflowRevRef.current}`;
        onIflowSummaryChangeRef.current(sampleIflowSummary(map, nextRois.roi1, nextRois.roi2));
      }
      return;
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      mode: e.button === 2 || e.shiftKey ? 'pan' : 'orbit',
      startX: e.clientX,
      startY: e.clientY,
      startAngles: { ...anglesRef.current },
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || !drag.active) return;
    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    const base = drag.startAngles;
    if (drag.mode === 'orbit') {
      onChangeAnglesRef.current({
        ...anglesRef.current,
        laoRao: Math.round(clamp(base.laoRao + dx * 0.45, -90, 90) * 2) / 2,
        cranCaud: Math.round(clamp(base.cranCaud - dy * 0.35, -45, 45) * 2) / 2,
      });
    } else {
      const cam = createCArmCamera(base, viewportSizeRef.current.w, viewportSizeRef.current.h);
      const mmPerPx = 1 / Math.max(0.5, cam.pxPerMmAtIso);
      onChangeAnglesRef.current({
        ...anglesRef.current,
        panX: Math.round(clamp(base.panX + dx * mmPerPx, -120, 120)),
        panY: Math.round(clamp(base.panY + dy * mmPerPx, -120, 120)),
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.active) {
      dragRef.current = null;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // not captured
      }
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const step = e.deltaY > 0 ? 1.5 : -1.5;
    onChangeAnglesRef.current({
      ...anglesRef.current,
      fovCm: Math.round(clamp(anglesRef.current.fovCm + step, 8, 36) * 2) / 2,
    });
  };

  const handleDoubleClick = () => {
    onChangeAnglesRef.current({ ...anglesRef.current, panX: 0, panY: 0 });
  };

  // ---------------------------------------------------------------------------
  // On-image read-outs. Simple by default (plane, mode, beam, angle, device, scale);
  // `detailedHud` adds the technical telemetry. None of this touches the canvas.
  // ---------------------------------------------------------------------------
  const hudCamera = useMemo(
    () => createCArmCamera(angles, viewportSize.w, viewportSize.h),
    [angles, viewportSize.w, viewportSize.h]
  );
  const scale10MmPx = clamp(hudCamera.pxPerMmAtIso * 10, 16, 120);
  const orient = useMemo(() => getOrientationLabels(hudCamera), [hudCamera]);

  const isPlaneA = planeLabel.startsWith('PLANE A');
  const liveBeam = simState.fluoroPedalDown || simState.contrast.injecting || simState.contrast.dsaActive;
  const fallbackExposure = estimateExposure(angles, simState.fluoroMode);
  const exposure = gpuExposure
    ? {
        kVp: Math.round(gpuExposure.kVp + (simState.fluoroMode === 'dsa' ? 6 : 0)),
        mA:
          simState.fluoroMode === 'dsa'
            ? Math.round(gpuExposure.mA * 38)
            : +gpuExposure.mA.toFixed(1),
      }
    : fallbackExposure;

  // Recorded-angiogram replay state for this plane (frame read-out for the banner)
  const replayFrameInfo =
    cineReplayIndex != null && cineTotalCount > 0 && cineFramesRef.current.length > 0
      ? (() => {
          const idx = clamp(Math.round(cineReplayIndex), 0, cineFramesRef.current.length - 1);
          const fr = cineFramesRef.current[idx];
          const lastFr = cineFramesRef.current[cineFramesRef.current.length - 1];
          return {
            frameNum: idx + 1,
            total: cineFramesRef.current.length,
            elapsedSec: fr.elapsedSec,
            maxTimeSec: Math.max(1, lastFr?.elapsedSec ?? fr.elapsedSec),
            phase: fr.phase,
          };
        })()
      : null;
  const showingIflow = Boolean(replayFrameInfo && iflowActive && cineTotalCount >= 4);

  // Mode in plain words; the clinical term goes in the tooltip
  const angioPhase = simState.contrast.angiographicPhase;
  const modeInfo: { label: string; clinical: string } = showingIflow
    ? { label: 'Colour flow map', clinical: 'Parametric time-to-peak map (iFlow)' }
    : replayFrameInfo
    ? { label: 'Replay', clinical: 'Cine review of the recorded angiogram' }
    : simState.fluoroMode === 'dsa'
    ? {
        label: angioPhase && angioPhase !== 'idle' ? `Angiogram · ${angioPhase}` : 'Angiogram',
        clinical: 'Digital subtraction angiography (DSA) run',
      }
    : simState.fluoroMode === 'roadmap'
    ? { label: 'Roadmap', clinical: gpuAngioActive ? '3D roadmap overlay' : 'Roadmap overlay' }
    : { label: 'Live X-ray', clinical: 'Fluoroscopy' };

  const activeWarning = useMemo(() => {
    const ws = simState.metrics.warnings;
    if (!ws || ws.length === 0) return null;
    for (let i = ws.length - 1; i >= 0; i--) {
      const wn = ws[i];
      if (wn.severity === 'critical' || wn.severity === 'warning') {
        // Clear a stale "clot stuck at the tip" notice once pulsed suction frees it or the clot engages/clears
        if (
          wn.code === 'RIM_LOCKED' &&
          (!simState.coaxial.aspirationRimLocked ||
            simState.coaxial.aspirationMode === 'cyclic' ||
            simState.thrombus.status !== 'occluding')
        ) {
          continue;
        }
        // Clear stale complication notices immediately once resolved/sealed/cleared
        if (wn.code === 'VASOSPASM' && !simState.vasospasm?.active) continue;
        if (wn.code === 'VESSEL_PERFORATION' && (!simState.perforation?.active || simState.perforation.sealed)) {
          continue;
        }
        if (wn.code === 'OPHTHALMIC_LEDGE' && !simState.coaxial.ophthalmicLedgeSnagged) continue;
        const age = simState.metrics.procedureElapsedSec - wn.timestampSec;
        if (age <= 6.5 && age >= -1) return wn;
      }
    }
    return null;
  }, [
    simState.metrics.warnings,
    simState.metrics.procedureElapsedSec,
    simState.coaxial.aspirationRimLocked,
    simState.coaxial.aspirationMode,
    simState.coaxial.ophthalmicLedgeSnagged,
    simState.thrombus.status,
    simState.vasospasm?.active,
    simState.perforation?.active,
    simState.perforation?.sealed,
  ]);

  const activeDeviceMeta = DEVICE_META[simState.coaxial.activeDevice];
  // The branch that leads to the clot: the same one the dock and the guidance bar name
  const routeToClot = useMemo(
    () => routeToClotNames(clinicalCase.graph, simState.thrombus.anchorNodeId),
    [clinicalCase.graph, simState.thrombus.anchorNodeId]
  );
  const steerHint = branchHintFor(routeToClot, simState.coaxial.upcomingBifurcation);
  const shiftMm = simState.deformation?.maxShiftMm ?? 0;
  const patientTag = clinicalCase.volume.isRealScan
    ? `${clinicalCase.volume.modality} · ${clinicalCase.volume.patientLabel}`
    : clinicalCase.volume.modality;

  // 3D spin / CT scan progress is shown on the frontal monitor only (the arm that spins)
  const spinMode = isPlaneA ? simState.dynaCt?.spinMode ?? 'idle' : 'idle';
  const spinPercent = Math.round(clamp(simState.dynaCt?.spinProgress ?? 0, 0, 1) * 100);
  const spinning = (simState.dynaCt?.spinMode ?? 'idle') !== 'idle';

  // "Reset view": offered only once this plane has been tilted, moved or zoomed away from
  // the view recommended for the case (dragging the picture does that, often by accident).
  const recommendedView = isPlaneA ? clinicalCase.recommendedPlaneA : clinicalCase.recommendedPlaneB;
  const viewChanged =
    Math.abs(angles.laoRao - recommendedView.laoRao) > 0.25 ||
    Math.abs(angles.cranCaud - recommendedView.cranCaud) > 0.25 ||
    Math.abs(angles.fovCm - recommendedView.fovCm) > 0.25 ||
    Math.abs(angles.panX - recommendedView.panX) > 0.5 ||
    Math.abs(angles.panY - recommendedView.panY) > 0.5;
  const showResetView = viewChanged && !spinning && !replayFrameInfo;
  const handleResetView = (e: React.MouseEvent<HTMLButtonElement>) => {
    // Drop focus so Space / W / S keep driving the simulator, not this button
    e.currentTarget.blur();
    onChangeAngles({
      ...angles,
      laoRao: recommendedView.laoRao,
      cranCaud: recommendedView.cranCaud,
      fovCm: recommendedView.fovCm,
      panX: recommendedView.panX,
      panY: recommendedView.panY,
    });
  };

  // Hints that refer to the live picture are hidden while a recording is on screen
  const showRoadmapHint =
    !replayFrameInfo && simState.fluoroMode === 'roadmap' && !simState.contrast.roadmapCaptured;
  const showSteerHint =
    !replayFrameInfo &&
    !simState.examMode &&
    steerHint?.kind === 'aim' &&
    simState.coaxial.activeDevice === 'microwire';
  const branchAligned = steerHint?.aligned === true;
  // In guided mode the coach bar under the monitors owns alerts; on the image they show in exam mode only
  const examWarning = simState.examMode ? activeWarning : null;

  // Read-outs sit on a translucent black plate: invisible over the dark surround, legible over bright bone.
  // They accept the pointer only so their tooltips work; every event still bubbles to the root handlers.
  const hudPlate = 'nv-hud pointer-events-auto rounded-control bg-black/70 px-2 py-1';
  const orientCls = 'nv-hud nv-hud-dim absolute h-fit w-fit rounded-control bg-black/70 px-1.5 py-1';
  const pill =
    'pointer-events-auto flex h-7 max-w-full items-center gap-1.5 whitespace-nowrap rounded-full bg-surface-1/90 px-3 text-12 text-ink-1 nv-fade';

  return (
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onWheel={handleWheel}
      onDoubleClick={handleDoubleClick}
      onContextMenu={(e) => e.preventDefault()}
      className={cx(
        'relative h-full w-full min-h-[200px] select-none overflow-hidden rounded-panel bg-black',
        showingIflow && onIflowSummaryChange ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'
      )}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />

      {/* Orientation letters (which side of the patient is where) */}
      <span className={cx(orientCls, 'inset-x-0 top-2 mx-auto')}>{orient.top}</span>
      <span className={cx(orientCls, 'inset-x-0 bottom-2 mx-auto')}>{orient.bottom}</span>
      <span className={cx(orientCls, 'inset-y-0 left-2 my-auto')}>{orient.left}</span>
      <span className={cx(orientCls, 'inset-y-0 right-2 my-auto')}>{orient.right}</span>

      {/* Top: plane + mode (left), beam + angle (right), then one stack of message pills */}
      <div className="pointer-events-none absolute inset-x-2 top-2 flex flex-col gap-2">
        <div className="flex items-start justify-between gap-8">
          <div className={cx(hudPlate, 'min-w-0')}>
            <div className="text-ink-1" title={isPlaneA ? 'Plane A: frontal X-ray' : 'Plane B: lateral X-ray'}>
              {isPlaneA ? 'Frontal' : 'Lateral'}
            </div>
            <div className="truncate" title={modeInfo.clinical}>
              {modeInfo.label}
            </div>
            {detailedHud && !replayFrameInfo && (
              <div className="nv-hud-dim" title="Frame rate while the X-ray is on">
                {simState.fluoroMode === 'dsa' ? '3' : '15'}{' '}
                <span className="normal-case">{simState.fluoroMode === 'dsa' ? 'f/s' : 'p/s'}</span>
              </div>
            )}
          </div>

          <div className={cx(hudPlate, 'min-w-0 text-right')}>
            {liveBeam ? (
              <div className="flex items-center justify-end gap-1.5 text-warn" title="The X-ray beam is on">
                <span className="nv-pulse h-1.5 w-1.5 rounded-full bg-warn" />
                X-ray on
              </div>
            ) : replayFrameInfo ? (
              <div className="nv-hud-dim" title="This is a recorded angiogram, not a live picture">
                Recorded
              </div>
            ) : (
              <div
                className="nv-hud-dim"
                title="Last image hold: the X-ray is off and the last picture stays on screen. It turns on by itself when you move a device."
              >
                Paused
              </div>
            )}
            <div
              className="nv-hud-dim"
              title="X-ray arm angle: left / right tilt (LAO / RAO) and head / foot tilt (CRAN / CAUD). Drag the picture to change it."
            >
              {formatArmAngle(angles)}
            </div>
            {detailedHud && (
              <>
                <div className="nv-hud-dim" title="Field of view">
                  FOV {angles.fovCm.toFixed(0)} <span className="normal-case">cm</span>
                </div>
                <div className="nv-hud-dim max-w-[180px] truncate" title={patientTag}>
                  {patientTag}
                </div>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-col items-center gap-1.5">
          {spinMode !== 'idle' && !replayFrameInfo && (
            <div
              className={pill}
              title={
                spinMode === '3dra'
                  ? '3D rotational angiography (3DRA) spin'
                  : 'Cone-beam CT (DynaCT) spin'
              }
            >
              <span>
                {spinMode === '3dra' ? '3D spin' : 'CT scan'} · {spinPercent}%
              </span>
              <span className="h-1 w-12 overflow-hidden rounded-full bg-surface-3">
                <span className="block h-full rounded-full bg-accent" style={{ width: `${spinPercent}%` }} />
              </span>
            </div>
          )}

          {replayFrameInfo &&
            (showingIflow ? (
              <div className={pill} title="Parametric time-to-peak map (iFlow)">
                <span className="truncate">
                  Colour flow map{compact ? '' : ` · time to peak 0–${replayFrameInfo.maxTimeSec.toFixed(1)} s`}
                  {onIflowSummaryChange ? ' · click to place a marker' : ''}
                </span>
              </div>
            ) : (
              <div className={pill} title="Cine review of the recorded angiogram">
                <span className="truncate">
                  Replay · frame {replayFrameInfo.frameNum} of {replayFrameInfo.total} ·{' '}
                  {replayFrameInfo.elapsedSec.toFixed(1)} s ·{' '}
                  {replayFrameInfo.phase === 'mask' ? 'before contrast' : replayFrameInfo.phase}
                </span>
              </div>
            ))}

          {examWarning && (
            <div
              role="status"
              className="pointer-events-auto flex max-w-full items-start gap-2 rounded-[14px] bg-surface-1/90 px-3 py-1.5 text-12 text-ink-1 nv-fade"
            >
              <AlertTriangle
                aria-hidden="true"
                className={cx(
                  'mt-px h-3.5 w-3.5 shrink-0',
                  examWarning.severity === 'critical' ? 'nv-alarm text-danger' : 'text-warn'
                )}
              />
              <span className="min-w-0">{examWarning.message}</span>
            </div>
          )}

          {showRoadmapHint && (
            <div className={pill}>
              <RichHint
                className="truncate"
                text={
                  compact
                    ? 'Hold [C] to puff contrast, then press [R]'
                    : 'No roadmap yet. Hold [C] to puff contrast, then press [R]'
                }
              />
            </div>
          )}

          {showSteerHint && steerHint && (
            <div className={pill}>
              {branchAligned ? (
                <>
                  <Check aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-accent" />
                  <span className="shrink-0 font-medium text-accent">Aligned</span>
                  <span className="min-w-0 truncate text-ink-2">with {steerHint.branch}</span>
                </>
              ) : (
                <>
                  <RichHint className="shrink-0" text="Branch ahead — tap [A] [D] to aim for" />
                  <span className="min-w-0 truncate font-medium">{steerHint.branch}</span>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Bottom-left: what you are holding (+ exposure and vessel shift in detailed mode) */}
      <div className={cx(hudPlate, 'absolute bottom-2 left-2')}>
        {detailedHud && (
          <div className="nv-hud-dim" title="X-ray tube voltage and current">
            {exposure.kVp} <span className="normal-case">kV</span> · {exposure.mA}{' '}
            <span className="normal-case">mA</span>
          </div>
        )}
        {detailedHud && shiftMm > 0.5 && (
          <div className="nv-hud-dim" title="How far the devices are pushing the arteries out of place">
            Vessel shift {shiftMm.toFixed(1)} <span className="normal-case">mm</span>
          </div>
        )}
        <div className="flex items-center gap-1.5" title={`Selected device: ${activeDeviceMeta.clinical}`}>
          <span
            aria-hidden="true"
            className="h-1.5 w-1.5 shrink-0 rounded-full"
            style={{ backgroundColor: activeDeviceMeta.color }}
          />
          {activeDeviceMeta.short}
        </div>
      </div>

      {/* Bottom-right: reset control (only after the view was changed) above the 10 mm scale bar */}
      <div className="pointer-events-none absolute bottom-2 right-2 flex flex-col items-end gap-2">
        {showResetView && (
          <Button
            size="sm"
            className="pointer-events-auto nv-fade"
            icon={<RotateCcw aria-hidden="true" className="h-3.5 w-3.5" />}
            title="Go back to the recommended angle, position and zoom for this case"
            onPointerDown={(e) => e.stopPropagation()}
            onDoubleClick={(e) => e.stopPropagation()}
            onClick={handleResetView}
          >
            Reset view
          </Button>
        )}
        <div
          className={cx(hudPlate, 'flex flex-col items-end gap-1')}
          title="Scale: the bar is 10 mm long at the centre of the picture"
        >
          <div className="relative h-1.5" style={{ width: `${scale10MmPx}px` }}>
            <div className="absolute inset-x-0 top-1/2 h-px bg-ink-2" />
            <div className="absolute inset-y-0 left-0 w-px bg-ink-2" />
            <div className="absolute inset-y-0 right-0 w-px bg-ink-2" />
          </div>
          <div className="normal-case">10 mm</div>
        </div>
      </div>
    </div>
  );
};
