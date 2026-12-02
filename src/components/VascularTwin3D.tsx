import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RotateCcw } from 'lucide-react';
import {
  CArmAngles,
  ClinicalCase,
  DeviceState,
  SimulationState,
  VascularGraph,
  Vec3,
  VesselNode,
  WallBulgeContact,
} from '../types/simulation';
import { createCArmCamera } from '../engine/drrProjection';
import { DEVICE_META } from '../data/glossary';
import { IconButton, Segmented, cx } from './ui';

export interface VascularTwin3DProps {
  clinicalCase: ClinicalCase;
  simState?: SimulationState;
  clotNodeId?: string;
  clotLengthMm?: number;
  /** When set, the view becomes a clot picker: hover shows the artery, click reports its node. */
  onSelectVesselNode?: (nodeId: string) => void;
  showCArmRays?: boolean;
  /** Animate blood-flow particles. Default true. */
  showFlow?: boolean;
  highlightThresholdHu?: number;
  className?: string;
}

// ============================================================================
// Palette (TORQ M1 — Vulcanite & Glacier)
//
// One place for every colour the 3D view draws, so the scene, the devices in the
// dock and the legend dots can never drift apart.
//   CHROME  - scene background, lights, ghost head, accent cues. No meaning.
//   VESSEL  - what the arteries are telling you. Meaning must not change:
//             red = blood flowing, blue = blocked beyond the clot, dark red = clot.
//   DEVICE  - identity colours shared with the dock (DEVICE_META).
// ============================================================================

const hexFromCss = (css: string): number => parseInt(css.replace('#', ''), 16);

const CHROME = {
  background: 0x0b0b0a,
  ambient: 0xd6d5cf,
  key: 0xffffff,
  rim: 0xcfd3d0,
  fill: 0xd9c9b8,
  ghostShell: 0x8c8c85,
  ghostShellEmissive: 0x141413,
  ghostLines: 0x8c8c85,
  ghostNose: 0xa8a8a1,
  ghostNeck: 0x6e6e68,
  accent: 0x5bb6df,
  beamFrontal: 0x7cb8f2,
  beamLateral: 0xb59cff,
} as const;

const VESSEL = {
  flowing: 0xf43f5e,
  flowingExternal: 0xa65c6b,
  // Brighter than v9's 0x4e8bc4, which sank into the near-black background: the blocked
  // territory is the thing a newcomer most needs to find.
  blocked: 0x74a9e6,
  contrast: 0xcfe2f5,
  // Cases screen only: arteries brighten slightly as the vessel-detection threshold is lowered.
  // A light tint of the artery's own hue, so "flowing" stays red (a mint or blue tint turns it brown).
  detectionTint: 0xffc2b8,
  stretched: 0xd99b26,
  stretchedHigh: 0xc0283c,
  clot: 0x991b1b,
  clotGlow: 0xef4444,
  clotHalo: 0xf87171,
  veins: 0x6f7fbf,
  veinsEmissive: 0x1b1f3a,
  bleed: 0xdc2626,
  bleedEmissive: 0x991b1b,
  bleedHalo: 0xef4444,
  fragments: 0xea580c,
  fragmentsGlow: 0xf97316,
} as const;

/** Wall strain (0..1) above which the artery wall starts to turn amber. */
const STRAIN_VISIBLE_FROM = 0.15;

const DEVICE = {
  balloonGuide: hexFromCss(DEVICE_META.bgc.color),
  aspiration: hexFromCss(DEVICE_META.aspiration.color),
  microcatheter: hexFromCss(DEVICE_META.microcatheter.color),
  wire: hexFromCss(DEVICE_META.microwire.color),
  stent: hexFromCss(DEVICE_META.stentriever.color),
} as const;

/** A darker shade of the same hue, for the self-lit part of a device material. */
const shade = (hex: number, amount: number): number => new THREE.Color(hex).multiplyScalar(amount).getHex();

/** A lighter tint of the same hue (balloon membrane, suction ring, bevel cuff). */
const tint = (hex: number, amount: number): number =>
  new THREE.Color(hex).lerp(new THREE.Color(0xffffff), amount).getHex();

/**
 * Legend swatch for a vessel-wall colour, derived from the same constant the scene uses.
 * The artery shader writes the colour's linear components straight to the screen, shades the
 * body of a vessel to roughly 60% of it, and its translucent glass rim adds a little neutral
 * light. The dot goes through the same steps so it matches what is actually drawn (a plain
 * `#f43f5e` dot would look pinker and far brighter than the arteries).
 */
function vesselSwatch(hex: number): string {
  const c = new THREE.Color(hex);
  const to255 = (v: number) => Math.round(clamp(v * 0.62 + 0.08, 0, 1) * 255);
  return `rgb(${to255(c.r)} ${to255(c.g)} ${to255(c.b)})`;
}

/** Legend swatch for a lit, self-glowing material: its colour pulled toward its glow colour. */
const glowSwatch = (hex: number, glowHex: number, amount: number): string =>
  `#${new THREE.Color(hex).lerp(new THREE.Color(glowHex), amount).getHexString()}`;

/** Legend swatch for a plain material: its colour as authored. */
const materialSwatch = (hex: number): string => `#${hex.toString(16).padStart(6, '0')}`;

/**
 * Near-black plate behind overlay text (the X-ray monitors use the same one): invisible over the
 * dark surround, keeps the text legible when an artery passes behind it.
 */
const PLATE = 'rounded-control bg-canvas/80 px-2 py-1';

type QuickView = 'front' | 'side' | 'top';
/** 'free' = the user has rotated away from a preset, so no preset is marked as selected. */
type ViewSelection = QuickView | 'free';

const QUICK_VIEW_OPTIONS: ReadonlyArray<{ value: ViewSelection; label: string; title: string }> = [
  { value: 'front', label: 'Front', title: 'Look from the front (AP view)' },
  { value: 'side', label: 'Side', title: 'Look from the side (lateral view)' },
  { value: 'top', label: 'Top', title: 'Look down from above (axial view of the circle of Willis)' },
];

// ============================================================================
// LPS (mm) -> Three.js Right-Handed Y-Up Coordinate Mapping
//   +X (Patient Left)  -> +X (Viewer Right)
//   +Z (Superior)      -> +Y (Viewer Up)
//   -Y (Anterior/Nose) -> +Z (Toward Viewer)
// ============================================================================

function lpsToThree(p: Vec3, target = new THREE.Vector3()): THREE.Vector3 {
  return target.set(p.x, p.z, -p.y);
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function normalize3(v: Vec3): Vec3 {
  const l = Math.hypot(v.x, v.y, v.z);
  if (l < 1e-6) return { x: 0, y: 0, z: 1 };
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function collectDownstreamSet(
  graph: VascularGraph,
  startNodeId: string | undefined
): Set<string> {
  const result = new Set<string>();
  if (!startNodeId || !graph.nodes[startNodeId]) return result;
  const stack = [startNodeId];
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (result.has(id)) continue;
    result.add(id);
    const n = graph.nodes[id];
    if (n) {
      for (let i = 0; i < n.childrenIds.length; i++) {
        stack.push(n.childrenIds[i]);
      }
    }
  }
  return result;
}

function collectClotSpanNodes(
  graph: VascularGraph,
  anchorId: string | undefined,
  lengthMm: number
): VesselNode[] {
  if (!anchorId || !graph.nodes[anchorId]) return [];
  const out: VesselNode[] = [];
  let cur: VesselNode | undefined = graph.nodes[anchorId];
  let accum = 0;
  while (cur) {
    out.push(cur);
    if (accum >= lengthMm || cur.childrenIds.length === 0) break;
    // Follow largest caliber child (main trunk)
    let bestChild: VesselNode | undefined;
    for (const cid of cur.childrenIds) {
      const c = graph.nodes[cid];
      if (c && (!bestChild || c.radius > bestChild.radius)) {
        bestChild = c;
      }
    }
    if (!bestChild) break;
    const d = Math.hypot(
      bestChild.position.x - cur.position.x,
      bestChild.position.y - cur.position.y,
      bestChild.position.z - cur.position.z
    );
    accum += d;
    cur = bestChild;
  }
  return out;
}

// ============================================================================
// Procedural Seamless Subdivided Welded Vascular Tree BufferGeometry Builder
// ============================================================================

const TREE_RADIAL_SEGS = 16;
const CAP_LAT_RINGS = 2; // Intermediate hemisphere latitude rings (+ 1 apex) on terminal leaf tips

const RING_COS = new Float32Array(TREE_RADIAL_SEGS);
const RING_SIN = new Float32Array(TREE_RADIAL_SEGS);
for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
  const a = (s / TREE_RADIAL_SEGS) * Math.PI * 2;
  RING_COS[s] = Math.cos(a);
  RING_SIN[s] = Math.sin(a);
}

const CAP_PHI_COS = new Float32Array(CAP_LAT_RINGS);
const CAP_PHI_SIN = new Float32Array(CAP_LAT_RINGS);
for (let lat = 0; lat < CAP_LAT_RINGS; lat++) {
  const phi = ((lat + 1) / (CAP_LAT_RINGS + 1)) * (Math.PI * 0.5);
  CAP_PHI_COS[lat] = Math.cos(phi);
  CAP_PHI_SIN[lat] = Math.sin(phi);
}

const MAX_WALL_CONTACTS = 32;

interface VesselChainMeta {
  /** Index of first ring in the global ring arrays */
  ringStart: number;
  /** Total rings in this continuous welded chain (>= 2) */
  ringCount: number;
  /** Whether the first ring is a secondary branch seated inside its parent lumen */
  isSecondaryBranch: boolean;
  /** Parent radius clamp ratio for secondary branch ring 0 */
  parentNodeIdx: number;
  /** Terminal hemisphere dome cap base vertex index (-1 if no tip cap) */
  tipCapBaseVert: number;
  /** Proximal root dome cap base vertex index (-1 if no root cap) */
  rootCapBaseVert: number;
}

interface VesselTreeBuild {
  geometry: THREE.BufferGeometry;
  edgeList: Array<{ parentId: string; childId: string; a: THREE.Vector3; b: THREE.Vector3 }>;
  /** nodeId -> index into graph.orderedNodeIds (aligned with deformation buffers) */
  nodeIndex: Map<string, number>;
  /** Rest LPS positions aligned with graph.orderedNodeIds (N * 3) */
  restLps: Float32Array;
  /** Per-edge (aligned with edgeList) parent/child node indices for centerlines & tracers */
  edgeParentIdx: Int32Array;
  edgeChildIdx: Int32Array;
  /** Continuous welded arterial chains */
  chains: VesselChainMeta[];
  /** Per-chain persisted initial Bishop frame axis U (Three space, chains.length * 3) */
  chainInitU: Float32Array;
  /** Per-ring global metadata (totalRings) */
  totalRings: number;
  ringBaseVert: Int32Array;
  /** Catmull-Rom 4 control node indices per ring */
  ringCtrl0: Int32Array;
  ringCtrl1: Int32Array;
  ringCtrl2: Int32Array;
  ringCtrl3: Int32Array;
  /** Precomputed Catmull-Rom scalar weights per ring (w0, w1, w2, w3) */
  ringW0: Float32Array;
  ringW1: Float32Array;
  ringW2: Float32Array;
  ringW3: Float32Array;
  /** Linear radius / color interpolation parameter t in [0, 1] between ctrl1 -> ctrl2 */
  ringT: Float32Array;
  ringRad1: Float32Array;
  ringRad2: Float32Array;
  /** Preallocated per-frame scratch buffers (zero GC allocation during animation) */
  scratchCenter: Float32Array;
  scratchRadius: Float32Array;
  scratchTangent: Float32Array;
  scratchU: Float32Array;
  scratchV: Float32Array;
  scratchBulged: Uint8Array;
  /** Preallocated packed wall contacts buffer (MAX_WALL_CONTACTS * 9) */
  scratchContacts: Float32Array;
  /** Whether last deformation pass had any active wall bulge strain */
  hadWallBulge: boolean;
}

function buildVascularTreeGeometry(graph: VascularGraph): VesselTreeBuild {
  const N = graph.orderedNodeIds.length;
  const nodeIndex = new Map<string, number>();
  const restLps = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const id = graph.orderedNodeIds[i];
    nodeIndex.set(id, i);
    const p = graph.nodes[id]?.position;
    if (p) {
      restLps[i * 3] = p.x;
      restLps[i * 3 + 1] = p.y;
      restLps[i * 3 + 2] = p.z;
    }
  }

  // Edge list for centerlines & synthetic tracers
  const edgeList: VesselTreeBuild['edgeList'] = [];
  const eParent: number[] = [];
  const eChild: number[] = [];
  const pA = new THREE.Vector3();
  const pB = new THREE.Vector3();

  for (let i = 0; i < N; i++) {
    const childId = graph.orderedNodeIds[i];
    const child = graph.nodes[childId];
    if (!child || !child.parentId) continue;
    const parent = graph.nodes[child.parentId];
    if (!parent) continue;
    const parentIdx = nodeIndex.get(parent.id);
    if (parentIdx === undefined) continue;
    lpsToThree(parent.position, pA);
    lpsToThree(child.position, pB);
    if (pA.distanceToSquared(pB) < 0.0025) continue;
    edgeList.push({
      parentId: parent.id,
      childId: child.id,
      a: pA.clone(),
      b: pB.clone(),
    });
    eParent.push(parentIdx);
    eChild.push(i);
  }

  // ---------------------------------------------------------------------------
  // 1. Decompose VascularGraph into continuous arterial chains
  //    Main trunk always continues through the largest-caliber child (tie-break
  //    by straightest continuation angle) so Aorta->ICA->Siphon->M1->M2 and
  //    VA->BA->PCA form ONE seamless welded tube with zero horizontal seams.
  // ---------------------------------------------------------------------------
  const primaryChild = new Map<string, string>();
  for (let i = 0; i < N; i++) {
    const id = graph.orderedNodeIds[i];
    const node = graph.nodes[id];
    if (!node || node.childrenIds.length === 0) continue;
    if (node.childrenIds.length === 1) {
      const only = node.childrenIds[0];
      if (graph.nodes[only]) primaryChild.set(id, only);
      continue;
    }
    // Incoming direction from parent for straightness tie-breaker
    const parent = node.parentId ? graph.nodes[node.parentId] : undefined;
    let inX = 0;
    let inY = 0;
    let inZ = 1;
    let hasIn = false;
    if (parent) {
      const dx = node.position.x - parent.position.x;
      const dy = node.position.y - parent.position.y;
      const dz = node.position.z - parent.position.z;
      const len = Math.hypot(dx, dy, dz);
      if (len > 1e-4) {
        inX = dx / len;
        inY = dy / len;
        inZ = dz / len;
        hasIn = true;
      }
    }
    let bestId = '';
    let bestScore = -Infinity;
    for (let c = 0; c < node.childrenIds.length; c++) {
      const cid = node.childrenIds[c];
      const child = graph.nodes[cid];
      if (!child) continue;
      let alignBonus = 0;
      if (hasIn) {
        const dx = child.position.x - node.position.x;
        const dy = child.position.y - node.position.y;
        const dz = child.position.z - node.position.z;
        const len = Math.hypot(dx, dy, dz);
        if (len > 1e-4) {
          alignBonus = ((dx * inX + dy * inY + dz * inZ) / len) * 0.12;
        }
      }
      const score = child.radius + alignBonus;
      if (score > bestScore) {
        bestScore = score;
        bestId = cid;
      }
    }
    if (bestId) primaryChild.set(id, bestId);
  }

  // Collect every chain as an array of node indices
  const rawChains: Array<{ nodeIndices: number[]; isSecondaryBranch: boolean }> = [];
  const visitedEdge = new Set<string>();

  for (let i = 0; i < N; i++) {
    const id = graph.orderedNodeIds[i];
    const node = graph.nodes[id];
    if (!node) continue;

    // A chain starts at every root OR at every secondary branch child (where primaryChild[parent] !== id)
    const parent = node.parentId ? graph.nodes[node.parentId] : undefined;
    const isRoot = !parent;
    const isSecondary = Boolean(parent && primaryChild.get(parent.id) !== id);
    if (!isRoot && !isSecondary) continue;

    const seq: number[] = [];
    if (isSecondary && parent) {
      const pIdx = nodeIndex.get(parent.id);
      if (pIdx !== undefined) seq.push(pIdx);
    }

    let curId: string | undefined = id;
    let safety = 0;
    while (curId && safety++ < N + 4) {
      const idx = nodeIndex.get(curId);
      if (idx === undefined) break;
      if (seq.length > 0) {
        const prevIdx = seq[seq.length - 1];
        const eKey = `${prevIdx}>${idx}`;
        if (visitedEdge.has(eKey)) break;
        visitedEdge.add(eKey);
      }
      seq.push(idx);
      const nextId = primaryChild.get(curId);
      if (!nextId || nextId === curId) break;
      curId = nextId;
    }

    if (seq.length >= 2) {
      rawChains.push({ nodeIndices: seq, isSecondaryBranch: isSecondary });
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Build subdivided Catmull-Rom welded rings + terminal dome caps
  // ---------------------------------------------------------------------------
  const chains: VesselChainMeta[] = [];
  const ringBaseVertArr: number[] = [];
  const ringCtrl0Arr: number[] = [];
  const ringCtrl1Arr: number[] = [];
  const ringCtrl2Arr: number[] = [];
  const ringCtrl3Arr: number[] = [];
  const ringW0Arr: number[] = [];
  const ringW1Arr: number[] = [];
  const ringW2Arr: number[] = [];
  const ringW3Arr: number[] = [];
  const ringTArr: number[] = [];
  const ringRad1Arr: number[] = [];
  const ringRad2Arr: number[] = [];
  const chainInitUArr: number[] = [];

  const indices: number[] = [];
  let vertCursor = 0;
  const tau = 0.45; // Catmull-Rom tension: smooth C1 splines without carotid-siphon overshoot

  for (let c = 0; c < rawChains.length; c++) {
    const { nodeIndices, isSecondaryBranch } = rawChains[c];
    const M = nodeIndices.length;
    const ringStart = ringBaseVertArr.length;

    // Initial reference frame axis U from first segment direction
    const n0 = graph.nodes[graph.orderedNodeIds[nodeIndices[0]]];
    const n1 = graph.nodes[graph.orderedNodeIds[nodeIndices[1]]];
    let tx = n1.position.x - n0.position.x;
    let ty = n1.position.z - n0.position.z;
    let tz = -(n1.position.y - n0.position.y);
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl;
    ty /= tl;
    tz /= tl;
    let ux: number;
    let uy: number;
    let uz: number;
    if (Math.abs(ty) < 0.9) {
      // T × (0, 1, 0) = (-tz, 0, tx)
      ux = -tz;
      uy = 0;
      uz = tx;
    } else {
      // T × (1, 0, 0) = (0, tz, -ty)
      ux = 0;
      uy = tz;
      uz = -ty;
    }
    const ul = Math.hypot(ux, uy, uz) || 1;
    chainInitUArr.push(ux / ul, uy / ul, uz / ul);

    // Emit rings along each segment j -> j + 1
    for (let j = 0; j < M - 1; j++) {
      const idx0 = nodeIndices[Math.max(0, j - 1)];
      const idx1 = nodeIndices[j];
      const idx2 = nodeIndices[j + 1];
      const idx3 = nodeIndices[Math.min(M - 1, j + 2)];
      const node1 = graph.nodes[graph.orderedNodeIds[idx1]];
      const node2 = graph.nodes[graph.orderedNodeIds[idx2]];
      const r1 = Math.max(0.28, node1?.radius ?? 0.5);
      const r2 = Math.max(0.28, node2?.radius ?? 0.5);
      // 3 sub-steps/edge on major trunks (r >= 0.85 mm), 2 on distal twigs
      const subSteps = Math.max(r1, r2) >= 0.85 ? 3 : 2;
      const startStep = j === 0 ? 0 : 1; // Weld shared junction ring with zero duplication!

      for (let st = startStep; st <= subSteps; st++) {
        const t = st / subSteps;
        const t2 = t * t;
        const t3 = t2 * t;
        const w0 = tau * (-t + 2 * t2 - t3);
        const w1 = 1 + (tau - 3) * t2 + (2 - tau) * t3;
        const w2 = tau * t + (3 - 2 * tau) * t2 + (tau - 2) * t3;
        const w3 = tau * (-t2 + t3);

        ringBaseVertArr.push(vertCursor);
        ringCtrl0Arr.push(idx0);
        ringCtrl1Arr.push(idx1);
        ringCtrl2Arr.push(idx2);
        ringCtrl3Arr.push(idx3);
        ringW0Arr.push(w0);
        ringW1Arr.push(w1);
        ringW2Arr.push(w2);
        ringW3Arr.push(w3);
        ringTArr.push(t);
        // For secondary branch ring 0 inside parent lumen, seat gently inside parent caliber
        if (isSecondaryBranch && j === 0 && st === 0) {
          const seated = Math.min(r2 * 1.06, r1 * 0.92);
          ringRad1Arr.push(seated);
          ringRad2Arr.push(r2);
        } else {
          ringRad1Arr.push(r1);
          ringRad2Arr.push(r2);
        }

        vertCursor += TREE_RADIAL_SEGS;
      }
    }

    const ringCount = ringBaseVertArr.length - ringStart;

    // Outward-facing CCW quad strip indices connecting adjacent welded rings
    for (let r = 0; r < ringCount - 1; r++) {
      const b0 = ringBaseVertArr[ringStart + r];
      const b1 = ringBaseVertArr[ringStart + r + 1];
      for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
        const sNext = (s + 1) % TREE_RADIAL_SEGS;
        const i0 = b0 + s;
        const i1 = b0 + sNext;
        const i2 = b1 + s;
        const i3 = b1 + sNext;
        indices.push(i0, i1, i2, i1, i3, i2);
      }
    }

    // Smooth hemisphere dome cap ONLY at true terminal leaf tips
    const lastNode = graph.nodes[graph.orderedNodeIds[nodeIndices[M - 1]]];
    const hasTipCap = Boolean(lastNode && lastNode.childrenIds.length === 0);
    let tipCapBaseVert = -1;
    if (hasTipCap) {
      tipCapBaseVert = vertCursor;
      const lastTubeRingBase = ringBaseVertArr[ringStart + ringCount - 1];
      let prevRingBase = lastTubeRingBase;
      for (let lat = 0; lat < CAP_LAT_RINGS; lat++) {
        const curRingBase = vertCursor;
        vertCursor += TREE_RADIAL_SEGS;
        for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
          const sNext = (s + 1) % TREE_RADIAL_SEGS;
          const i0 = prevRingBase + s;
          const i1 = prevRingBase + sNext;
          const i2 = curRingBase + s;
          const i3 = curRingBase + sNext;
          indices.push(i0, i1, i2, i1, i3, i2);
        }
        prevRingBase = curRingBase;
      }
      const apexVert = vertCursor++;
      for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
        const sNext = (s + 1) % TREE_RADIAL_SEGS;
        indices.push(prevRingBase + s, prevRingBase + sNext, apexVert);
      }
    }

    // Clean proximal root dome cap on true tree roots (aortic root) so orbiting below has no hole
    const firstNode = graph.nodes[graph.orderedNodeIds[nodeIndices[0]]];
    const hasRootCap = Boolean(!isSecondaryBranch && firstNode && !firstNode.parentId);
    let rootCapBaseVert = -1;
    if (hasRootCap) {
      rootCapBaseVert = vertCursor;
      const firstTubeRingBase = ringBaseVertArr[ringStart];
      let prevRingBase = firstTubeRingBase;
      for (let lat = 0; lat < CAP_LAT_RINGS; lat++) {
        const curRingBase = vertCursor;
        vertCursor += TREE_RADIAL_SEGS;
        for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
          const sNext = (s + 1) % TREE_RADIAL_SEGS;
          const i0 = prevRingBase + s;
          const i1 = prevRingBase + sNext;
          const i2 = curRingBase + s;
          const i3 = curRingBase + sNext;
          indices.push(i0, i2, i1, i1, i2, i3);
        }
        prevRingBase = curRingBase;
      }
      const apexVert = vertCursor++;
      for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
        const sNext = (s + 1) % TREE_RADIAL_SEGS;
        indices.push(prevRingBase + s, apexVert, prevRingBase + sNext);
      }
    }

    chains.push({
      ringStart,
      ringCount,
      isSecondaryBranch,
      parentNodeIdx: nodeIndices[0],
      tipCapBaseVert,
      rootCapBaseVert,
    });
  }

  const totalVerts = vertCursor;
  const totalRings = ringBaseVertArr.length;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 3);
  const bulgeStrain = new Float32Array(totalVerts);
  for (let v = 0; v < totalVerts; v++) {
    colors[v * 3] = 0.85;
    colors[v * 3 + 1] = 0.2;
    colors[v * 3 + 2] = 0.3;
  }

  const geometry = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  const nrmAttr = new THREE.BufferAttribute(normals, 3);
  const colAttr = new THREE.BufferAttribute(colors, 3);
  const bulgeAttr = new THREE.BufferAttribute(bulgeStrain, 1);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  nrmAttr.setUsage(THREE.DynamicDrawUsage);
  colAttr.setUsage(THREE.DynamicDrawUsage);
  bulgeAttr.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', posAttr);
  geometry.setAttribute('normal', nrmAttr);
  geometry.setAttribute('aColor', colAttr);
  geometry.setAttribute('aBulgeStrain', bulgeAttr);
  geometry.setIndex(indices);

  const build: VesselTreeBuild = {
    geometry,
    edgeList,
    nodeIndex,
    restLps,
    edgeParentIdx: Int32Array.from(eParent),
    edgeChildIdx: Int32Array.from(eChild),
    chains,
    chainInitU: Float32Array.from(chainInitUArr),
    totalRings,
    ringBaseVert: Int32Array.from(ringBaseVertArr),
    ringCtrl0: Int32Array.from(ringCtrl0Arr),
    ringCtrl1: Int32Array.from(ringCtrl1Arr),
    ringCtrl2: Int32Array.from(ringCtrl2Arr),
    ringCtrl3: Int32Array.from(ringCtrl3Arr),
    ringW0: Float32Array.from(ringW0Arr),
    ringW1: Float32Array.from(ringW1Arr),
    ringW2: Float32Array.from(ringW2Arr),
    ringW3: Float32Array.from(ringW3Arr),
    ringT: Float32Array.from(ringTArr),
    ringRad1: Float32Array.from(ringRad1Arr),
    ringRad2: Float32Array.from(ringRad2Arr),
    scratchCenter: new Float32Array(totalRings * 3),
    scratchRadius: new Float32Array(totalRings),
    scratchTangent: new Float32Array(totalRings * 3),
    scratchU: new Float32Array(totalRings * 3),
    scratchV: new Float32Array(totalRings * 3),
    scratchBulged: new Uint8Array(totalRings),
    scratchContacts: new Float32Array(MAX_WALL_CONTACTS * 9),
    hadWallBulge: false,
  };

  // Populate initial rest-pose positions & smooth normals immediately
  applyTreeDeformation(build, restLps, 1, null, null);
  geometry.computeBoundingSphere();
  return build;
}

/**
 * Tight, allocation-free (< 1.5 ms) rewrite of the seamless welded vessel tree from
 * live deformed node positions (LPS mm), systolic pulsation, vasospasm pinch, AND
 * live directional wall tenting/bulging from `simState.deformation.wallContacts`.
 */
function applyTreeDeformation(
  build: VesselTreeBuild,
  src: Float32Array,
  radiusScale: number,
  nodeRadiusMul?: Float32Array | null,
  wallContacts?: WallBulgeContact[] | null
): void {
  const posAttr = build.geometry.getAttribute('position') as THREE.BufferAttribute;
  const nrmAttr = build.geometry.getAttribute('normal') as THREE.BufferAttribute;
  const bulgeAttr = build.geometry.getAttribute('aBulgeStrain') as THREE.BufferAttribute;
  const P = posAttr.array as Float32Array;
  const Nn = nrmAttr.array as Float32Array;
  const B = bulgeAttr.array as Float32Array;

  // 1. Update edgeList endpoints in place for centerlines & synthetic tracers
  const edges = build.edgeList;
  const eParent = build.edgeParentIdx;
  const eChild = build.edgeChildIdx;
  for (let e = 0; e < edges.length; e++) {
    const pi = eParent[e] * 3;
    const ci = eChild[e] * 3;
    const edge = edges[e];
    edge.a.set(src[pi], src[pi + 2], -src[pi + 1]);
    edge.b.set(src[ci], src[ci + 2], -src[ci + 1]);
  }

  // 2. Pack active wall contacts into Three-space flat scratch array (zero allocation)
  const sc = build.scratchContacts;
  let contactCount = 0;
  if (wallContacts && wallContacts.length > 0) {
    for (let k = 0; k < wallContacts.length && contactCount < MAX_WALL_CONTACTS; k++) {
      const wc = wallContacts[k];
      if (!wc || !(wc.bulgeMm > 0.005) || !(wc.radiusOfInfluenceMm > 0.2)) continue;
      const p = wc.position;
      const n = wc.normal;
      if (!p || !n || !Number.isFinite(p.x) || !Number.isFinite(n.x)) continue;
      // LPS -> Three (x, z, -y)
      let nx = n.x;
      let ny = n.z;
      let nz = -n.y;
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
      if (nl < 1e-4) continue;
      nx /= nl;
      ny /= nl;
      nz /= nl;
      const o = contactCount * 9;
      sc[o] = p.x;
      sc[o + 1] = p.z;
      sc[o + 2] = -p.y;
      sc[o + 3] = nx;
      sc[o + 4] = ny;
      sc[o + 5] = nz;
      sc[o + 6] = wc.bulgeMm;
      sc[o + 7] = wc.radiusOfInfluenceMm;
      sc[o + 8] = clamp(wc.strain ?? 0.5, 0, 1);
      contactCount++;
    }
  }

  const C = build.scratchCenter;
  const R = build.scratchRadius;
  const T = build.scratchTangent;
  const U = build.scratchU;
  const V = build.scratchV;
  const bulged = build.scratchBulged;

  const rBase = build.ringBaseVert;
  const c0 = build.ringCtrl0;
  const c1 = build.ringCtrl1;
  const c2 = build.ringCtrl2;
  const c3 = build.ringCtrl3;
  const w0 = build.ringW0;
  const w1 = build.ringW1;
  const w2 = build.ringW2;
  const w3 = build.ringW3;
  const rT = build.ringT;
  const rad1 = build.ringRad1;
  const rad2 = build.ringRad2;
  const initU = build.chainInitU;

  // Clear bulge strain buffer when clearing previous bulges or applying fresh contacts
  if (contactCount > 0 || build.hadWallBulge) {
    B.fill(0);
    bulged.fill(0);
  }

  // 3. Evaluate subdivided Catmull-Rom rings + continuous parallel-transport Bishop frames
  const chains = build.chains;
  for (let ci = 0; ci < chains.length; ci++) {
    const ch = chains[ci];
    const start = ch.ringStart;
    const count = ch.ringCount;
    const end = start + count - 1;

    // 3a. Ring centers (Catmull-Rom in Three space) & radii
    for (let r = start; r <= end; r++) {
      const i0 = c0[r] * 3;
      const i1 = c1[r] * 3;
      const i2 = c2[r] * 3;
      const i3 = c3[r] * 3;
      const a0 = w0[r];
      const a1 = w1[r];
      const a2 = w2[r];
      const a3 = w3[r];
      const r3 = r * 3;
      // LPS -> Three: (x, z, -y)
      C[r3] = src[i0] * a0 + src[i1] * a1 + src[i2] * a2 + src[i3] * a3;
      C[r3 + 1] = src[i0 + 2] * a0 + src[i1 + 2] * a1 + src[i2 + 2] * a2 + src[i3 + 2] * a3;
      C[r3 + 2] = -(src[i0 + 1] * a0 + src[i1 + 1] * a1 + src[i2 + 1] * a2 + src[i3 + 1] * a3);

      const t = rT[r];
      const m1 = nodeRadiusMul ? nodeRadiusMul[c1[r]] : 1;
      const m2 = nodeRadiusMul ? nodeRadiusMul[c2[r]] : 1;
      R[r] = (rad1[r] * m1 * (1 - t) + rad2[r] * m2 * t) * radiusScale;
    }

    // 3b. Smooth central-difference unit tangents along the chain
    let prevTx = 0;
    let prevTy = 1;
    let prevTz = 0;
    for (let r = start; r <= end; r++) {
      const rPrev = r > start ? r - 1 : r;
      const rNext = r < end ? r + 1 : r;
      const p3 = rPrev * 3;
      const n3 = rNext * 3;
      let tx = C[n3] - C[p3];
      let ty = C[n3 + 1] - C[p3 + 1];
      let tz = C[n3 + 2] - C[p3 + 2];
      const tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
      if (tl > 1e-5) {
        tx /= tl;
        ty /= tl;
        tz /= tl;
        prevTx = tx;
        prevTy = ty;
        prevTz = tz;
      } else {
        tx = prevTx;
        ty = prevTy;
        tz = prevTz;
      }
      const r3 = r * 3;
      T[r3] = tx;
      T[r3 + 1] = ty;
      T[r3 + 2] = tz;
    }

    // 3c. Parallel-transported Bishop frame (U, V = T × U) along chain
    const iu3 = ci * 3;
    let ux = initU[iu3];
    let uy = initU[iu3 + 1];
    let uz = initU[iu3 + 2];
    for (let r = start; r <= end; r++) {
      const r3 = r * 3;
      const tx = T[r3];
      const ty = T[r3 + 1];
      const tz = T[r3 + 2];
      if (r > start) {
        // Minimal-rotation Rodrigues transport from T[r-1] to T[r]
        const p3 = r3 - 3;
        const ptx = T[p3];
        const pty = T[p3 + 1];
        const ptz = T[p3 + 2];
        const bx = pty * tz - ptz * ty;
        const by = ptz * tx - ptx * tz;
        const bz = ptx * ty - pty * tx;
        const bl = Math.sqrt(bx * bx + by * by + bz * bz);
        if (bl > 1e-5) {
          const ax = bx / bl;
          const ay = by / bl;
          const az = bz / bl;
          const cosA = clamp(ptx * tx + pty * ty + ptz * tz, -1, 1);
          const sinA = bl;
          const dotAU = ax * ux + ay * uy + az * uz;
          const cx = ay * uz - az * uy;
          const cy = az * ux - ax * uz;
          const cz = ax * uy - ay * ux;
          ux = ux * cosA + cx * sinA + ax * dotAU * (1 - cosA);
          uy = uy * cosA + cy * sinA + ay * dotAU * (1 - cosA);
          uz = uz * cosA + cz * sinA + az * dotAU * (1 - cosA);
        }
      }
      // Gram-Schmidt orthogonalize U against T
      const dotTU = ux * tx + uy * ty + uz * tz;
      ux -= tx * dotTU;
      uy -= ty * dotTU;
      uz -= tz * dotTU;
      let ul = Math.sqrt(ux * ux + uy * uy + uz * uz);
      if (ul < 1e-4) {
        if (Math.abs(ty) < 0.9) {
          ux = -tz;
          uy = 0;
          uz = tx;
        } else {
          ux = 0;
          uy = tz;
          uz = -ty;
        }
        ul = Math.sqrt(ux * ux + uy * uy + uz * uz) || 1;
      }
      ux /= ul;
      uy /= ul;
      uz /= ul;
      if (r === start) {
        initU[iu3] = ux;
        initU[iu3 + 1] = uy;
        initU[iu3 + 2] = uz;
      }
      U[r3] = ux;
      U[r3 + 1] = uy;
      U[r3 + 2] = uz;
      // V = T × U (right-handed (U, V, T) with U × V = +T)
      V[r3] = ty * uz - tz * uy;
      V[r3 + 1] = tz * ux - tx * uz;
      V[r3 + 2] = tx * uy - ty * ux;
    }

    // 3d. Write ring vertex positions & smooth taper-adjusted outward normals
    for (let r = start; r <= end; r++) {
      const r3 = r * 3;
      const cx = C[r3];
      const cy = C[r3 + 1];
      const cz = C[r3 + 2];
      const rad = R[r];
      const tx = T[r3];
      const ty = T[r3 + 1];
      const tz = T[r3 + 2];
      const rux = U[r3];
      const ruy = U[r3 + 1];
      const ruz = U[r3 + 2];
      const rvx = V[r3];
      const rvy = V[r3 + 1];
      const rvz = V[r3 + 2];

      // Subtle taper slope dr/ds so tapered trunks & vasospasm pinches shade like smooth glass
      const rPrev = r > start ? r - 1 : r;
      const rNext = r < end ? r + 1 : r;
      const ds = Math.hypot(
        C[rNext * 3] - C[rPrev * 3],
        C[rNext * 3 + 1] - C[rPrev * 3 + 1],
        C[rNext * 3 + 2] - C[rPrev * 3 + 2]
      );
      const slope = ds > 0.05 ? clamp((R[rNext] - R[rPrev]) / ds, -0.45, 0.45) : 0;

      let v3 = rBase[r] * 3;
      for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
        const ca = RING_COS[s];
        const sa = RING_SIN[s];
        const rx = rux * ca + rvx * sa;
        const ry = ruy * ca + rvy * sa;
        const rz = ruz * ca + rvz * sa;
        P[v3] = cx + rx * rad;
        P[v3 + 1] = cy + ry * rad;
        P[v3 + 2] = cz + rz * rad;

        let nx = rx - tx * slope;
        let ny = ry - ty * slope;
        let nz = rz - tz * slope;
        const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        Nn[v3] = nx / nl;
        Nn[v3 + 1] = ny / nl;
        Nn[v3 + 2] = nz / nl;
        v3 += 3;
      }
    }

    // 3e. Update terminal leaf hemisphere dome cap
    if (ch.tipCapBaseVert >= 0) {
      const r3 = end * 3;
      const cx = C[r3];
      const cy = C[r3 + 1];
      const cz = C[r3 + 2];
      const rad = R[end];
      const tx = T[r3];
      const ty = T[r3 + 1];
      const tz = T[r3 + 2];
      const rux = U[r3];
      const ruy = U[r3 + 1];
      const ruz = U[r3 + 2];
      const rvx = V[r3];
      const rvy = V[r3 + 1];
      const rvz = V[r3 + 2];
      let v3 = ch.tipCapBaseVert * 3;
      for (let lat = 0; lat < CAP_LAT_RINGS; lat++) {
        const cp = CAP_PHI_COS[lat];
        const sp = CAP_PHI_SIN[lat];
        for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
          const ca = RING_COS[s];
          const sa = RING_SIN[s];
          const nx = (rux * ca + rvx * sa) * cp + tx * sp;
          const ny = (ruy * ca + rvy * sa) * cp + ty * sp;
          const nz = (ruz * ca + rvz * sa) * cp + tz * sp;
          P[v3] = cx + nx * rad;
          P[v3 + 1] = cy + ny * rad;
          P[v3 + 2] = cz + nz * rad;
          Nn[v3] = nx;
          Nn[v3 + 1] = ny;
          Nn[v3 + 2] = nz;
          v3 += 3;
        }
      }
      P[v3] = cx + tx * rad;
      P[v3 + 1] = cy + ty * rad;
      P[v3 + 2] = cz + tz * rad;
      Nn[v3] = tx;
      Nn[v3 + 1] = ty;
      Nn[v3 + 2] = tz;
    }

    // 3f. Update proximal root dome cap
    if (ch.rootCapBaseVert >= 0) {
      const r3 = start * 3;
      const cx = C[r3];
      const cy = C[r3 + 1];
      const cz = C[r3 + 2];
      const rad = R[start];
      const tx = -T[r3];
      const ty = -T[r3 + 1];
      const tz = -T[r3 + 2];
      const rux = U[r3];
      const ruy = U[r3 + 1];
      const ruz = U[r3 + 2];
      const rvx = V[r3];
      const rvy = V[r3 + 1];
      const rvz = V[r3 + 2];
      let v3 = ch.rootCapBaseVert * 3;
      for (let lat = 0; lat < CAP_LAT_RINGS; lat++) {
        const cp = CAP_PHI_COS[lat];
        const sp = CAP_PHI_SIN[lat];
        for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
          const ca = RING_COS[s];
          const sa = RING_SIN[s];
          const nx = (rux * ca + rvx * sa) * cp + tx * sp;
          const ny = (ruy * ca + rvy * sa) * cp + ty * sp;
          const nz = (ruz * ca + rvz * sa) * cp + tz * sp;
          P[v3] = cx + nx * rad;
          P[v3 + 1] = cy + ny * rad;
          P[v3 + 2] = cz + nz * rad;
          Nn[v3] = nx;
          Nn[v3 + 1] = ny;
          Nn[v3 + 2] = nz;
          v3 += 3;
        }
      }
      P[v3] = cx + tx * rad;
      P[v3 + 1] = cy + ty * rad;
      P[v3 + 2] = cz + tz * rad;
      Nn[v3] = tx;
      Nn[v3 + 1] = ty;
      Nn[v3 + 2] = tz;
    }
  }

  // 4. Live Directional Endothelial Wall Tenting / Bulging from wallContacts
  if (contactCount > 0) {
    for (let ci = 0; ci < chains.length; ci++) {
      const ch = chains[ci];
      const start = ch.ringStart;
      const end = start + ch.ringCount - 1;
      for (let r = start; r <= end; r++) {
        const r3 = r * 3;
        const cx = C[r3];
        const cy = C[r3 + 1];
        const cz = C[r3 + 2];
        const rad = R[r];
        const rux = U[r3];
        const ruy = U[r3 + 1];
        const ruz = U[r3 + 2];
        const rvx = V[r3];
        const rvy = V[r3 + 1];
        const rvz = V[r3 + 2];
        const baseVert = rBase[r];

        let ringHit = false;
        for (let k = 0; k < contactCount; k++) {
          const o = k * 9;
          const cpx = sc[o];
          const cpy = sc[o + 1];
          const cpz = sc[o + 2];
          const rInf = sc[o + 7];
          const bound = rInf + rad + 0.8;
          const dcx = cx - cpx;
          const dcy = cy - cpy;
          const dcz = cz - cpz;
          if (dcx * dcx + dcy * dcy + dcz * dcz > bound * bound) continue;

          const cnx = sc[o + 3];
          const cny = sc[o + 4];
          const cnz = sc[o + 5];
          const bulgeMm = sc[o + 6];
          const strainVal = sc[o + 8];
          const invRInf = 1 / rInf;

          for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
            const ca = RING_COS[s];
            const sa = RING_SIN[s];
            const rx = rux * ca + rvx * sa;
            const ry = ruy * ca + rvy * sa;
            const rz = ruz * ca + rvz * sa;
            const nd = rx * cnx + ry * cny + rz * cnz;
            if (nd <= 0) continue;

            const v = baseVert + s;
            const v3 = v * 3;
            const dx = P[v3] - cpx;
            const dy = P[v3 + 1] - cpy;
            const dz = P[v3 + 2] - cpz;
            const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (dist >= rInf) continue;

            // w_spatial = smoothstep(1, 0, dist / R_inf)^2
            const u = 1 - dist * invRInf;
            const sm = u * u * (3 - 2 * u);
            const wSpatial = sm * sm;
            // w_dir = pow(max(0, dot(ringRadialDir, contact.normal)), 1.25)
            const wDir = Math.pow(nd, 1.25);
            const w = wSpatial * wDir;
            if (w < 1e-4) continue;

            const disp = bulgeMm * w;
            P[v3] += cnx * disp;
            P[v3 + 1] += cny * disp;
            P[v3 + 2] += cnz * disp;
            const nextStrain = B[v] + strainVal * w;
            B[v] = nextStrain > 1 ? 1 : nextStrain;
            ringHit = true;
          }
        }

        if (ringHit) {
          bulged[r] = 1;
          if (r > start) bulged[r - 1] = 1;
          if (r < end) bulged[r + 1] = 1;
        }
      }
    }

    // 4b. Recompute smooth vertex normals across bulged rings + 1-ring axial neighbors
    for (let ci = 0; ci < chains.length; ci++) {
      const ch = chains[ci];
      const start = ch.ringStart;
      const end = start + ch.ringCount - 1;
      for (let r = start; r <= end; r++) {
        if (!bulged[r]) continue;
        const rPrev = r > start ? r - 1 : r;
        const rNext = r < end ? r + 1 : r;
        const bCur = rBase[r];
        const bPrev = rBase[rPrev];
        const bNext = rBase[rNext];
        for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
          const sPrev = (s + TREE_RADIAL_SEGS - 1) % TREE_RADIAL_SEGS;
          const sNext = (s + 1) % TREE_RADIAL_SEGS;
          const vp3 = (bCur + sPrev) * 3;
          const vn3 = (bCur + sNext) * 3;
          const ap3 = (bPrev + s) * 3;
          const an3 = (bNext + s) * 3;
          // tCirc = P(r, sNext) - P(r, sPrev), tAx = P(rNext, s) - P(rPrev, s)
          const tcx = P[vn3] - P[vp3];
          const tcy = P[vn3 + 1] - P[vp3 + 1];
          const tcz = P[vn3 + 2] - P[vp3 + 2];
          const tax = P[an3] - P[ap3];
          const tay = P[an3 + 1] - P[ap3 + 1];
          const taz = P[an3 + 2] - P[ap3 + 2];
          // Outward normal = normalize(tCirc × tAx)
          const nx = tcy * taz - tcz * tay;
          const ny = tcz * tax - tcx * taz;
          const nz = tcx * tay - tcy * tax;
          const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
          if (nl > 1e-6) {
            const v3 = (bCur + s) * 3;
            Nn[v3] = nx / nl;
            Nn[v3 + 1] = ny / nl;
            Nn[v3 + 2] = nz / nl;
          }
        }
      }
    }
    build.hadWallBulge = true;
    bulgeAttr.needsUpdate = true;
  } else if (build.hadWallBulge) {
    build.hadWallBulge = false;
    bulgeAttr.needsUpdate = true;
  }

  posAttr.needsUpdate = true;
  nrmAttr.needsUpdate = true;
}

/**
 * Pass 1 depth-prepass shader (identical vertex transform to Pass 2 Fresnel glass so
 * front outer wall depth matches with zero Z-fighting across all GPUs & SwiftShader).
 */
const VESSEL_DEPTH_VERT = /* glsl */ `
void main() {
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPos;
}
`;

const VESSEL_DEPTH_FRAG = /* glsl */ `
void main() {
  gl_FragColor = vec4(0.0);
}
`;

/**
 * Pass 2 Medical Fresnel Glass Endothelium Shader (Siemens syngo 3DRA / Philips VesselNavigator).
 * Crystal-clear lumen interior with luminous Fresnel silhouette, dual-key glossy specular sheen,
 * and localized golden-amber endothelial tenting glow when devices push the wall.
 */
const VESSEL_GLASS_VERT = /* glsl */ `
attribute vec3 aColor;
attribute float aBulgeStrain;
varying vec3 vNormalView;
varying vec3 vViewDir;
varying vec3 vColor;
varying float vBulge;
void main() {
  vColor = aColor;
  vBulge = aBulgeStrain;
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vNormalView = normalize(normalMatrix * normal);
  vViewDir = normalize(-mvPos.xyz);
  gl_Position = projectionMatrix * mvPos;
}
`;

const VESSEL_GLASS_FRAG = /* glsl */ `
uniform float uInteriorAlpha;
uniform float uRimAlpha;
varying vec3 vNormalView;
varying vec3 vViewDir;
varying vec3 vColor;
varying float vBulge;
void main() {
  vec3 N = normalize(vNormalView);
  vec3 V = normalize(vViewDir);
  float ndv = clamp(dot(N, V), 0.0, 1.0);

  // View-dependent Fresnel glass rim (pow 2.25)
  float fresnel = pow(1.0 - ndv, 2.25);
  float coreWrap = 0.44 + 0.56 * ndv;

  // Dual-key medical studio lighting anchored in view space
  vec3 L1 = normalize(vec3(0.46, 0.72, 0.52));
  vec3 L2 = normalize(vec3(-0.58, -0.30, 0.76));
  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);

  vec3 H1 = normalize(L1 + V);
  vec3 H2 = normalize(L2 + V);
  float spec1 = pow(max(dot(N, H1), 0.0), 64.0) * 0.64;
  float spec2 = pow(max(dot(N, H2), 0.0), 32.0) * 0.24;

  vec3 baseCol = vColor;
  vec3 rimTint = mix(baseCol * 1.24 + vec3(0.08, 0.06, 0.07), vec3(0.92, 0.92, 0.91), 0.26);

  // Warm golden-amber endothelial tenting glow at active wall-bulge contacts
  float b = clamp(vBulge, 0.0, 1.0);
  vec3 bulgeAmber = vec3(0.96, 0.68, 0.18);
  baseCol = mix(baseCol, bulgeAmber, b * 0.58);
  rimTint = mix(rimTint, vec3(1.0, 0.80, 0.34), b * 0.72);

  vec3 lit = baseCol * (0.44 + 0.54 * diff1 + 0.22 * diff2) * coreWrap;
  lit = mix(lit, rimTint, fresnel * 0.74);
  lit += vec3(0.97, 0.97, 0.96) * spec1 + vec3(0.86, 0.87, 0.86) * spec2;
  lit += bulgeAmber * (b * (0.28 + 0.38 * fresnel));

  float alpha = mix(uInteriorAlpha, uRimAlpha, fresnel);
  alpha = clamp(alpha + spec1 * 0.34 + b * 0.22, 0.0, 0.96);

  gl_FragColor = vec4(min(lit, vec3(1.0)), alpha);
}
`;

/**
 * Normalized systolic pressure pulse 0..1 from cardiac phase 0..1
 * (sharp systolic upstroke peaking ~18% of cycle + small dicrotic rebound).
 */
function systolicPulse(phase: number): number {
  const p = phase - Math.floor(phase);
  const s = (p - 0.18) / 0.085;
  const d = (p - 0.44) / 0.06;
  return Math.min(1, Math.exp(-s * s) + 0.22 * Math.exp(-d * d));
}

/**
 * Build translucent dural venous sinus / cortical vein tubes (Three space).
 */
function buildVenousSinusGroup(graph: VascularGraph, material: THREE.Material): THREE.Group {
  const group = new THREE.Group();
  const sinuses = graph.venousSinuses;
  if (!sinuses || sinuses.length === 0) return group;
  for (const s of sinuses) {
    if (!s || !Array.isArray(s.points) || s.points.length < 2) continue;
    const vecs: THREE.Vector3[] = [];
    for (const p of s.points) {
      if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) continue;
      const v = lpsToThree(p);
      if (vecs.length === 0 || vecs[vecs.length - 1].distanceToSquared(v) > 0.04) vecs.push(v);
    }
    if (vecs.length < 2) continue;
    let rSum = 0;
    let rCount = 0;
    if (Array.isArray(s.radii)) {
      for (const r of s.radii) {
        if (Number.isFinite(r) && r > 0) {
          rSum += r;
          rCount++;
        }
      }
    }
    const meanR = clamp(rCount > 0 ? rSum / rCount : 2.4, 0.6, 7);
    const curve = new THREE.CatmullRomCurve3(vecs, false, 'centripetal', 0.3);
    const geo = new THREE.TubeGeometry(curve, clamp(vecs.length * 3, 8, 140), meanR, 8, false);
    const mesh = new THREE.Mesh(geo, material);
    mesh.renderOrder = 1;
    mesh.name = s.name || s.id;
    group.add(mesh);
  }
  return group;
}

/** Sleek micro-flow GPU particle sprite shader (crisp pinpoint streamlines, never blotchy). */
const PARTICLE_VERT = /* glsl */ `
attribute vec4 aColor;
attribute float aSize;
attribute float aGlow;
uniform float uScale;
varying vec4 vColor;
varying float vGlow;
void main() {
  vColor = aColor;
  vGlow = aGlow;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = clamp(aSize * uScale / max(1.0, -mv.z), 1.4, 9.5);
  gl_Position = projectionMatrix * mv;
}
`;

const PARTICLE_FRAG = /* glsl */ `
varying vec4 vColor;
varying float vGlow;
void main() {
  vec2 c = gl_PointCoord - vec2(0.5);
  float d2 = dot(c, c) * 4.0;
  if (d2 > 1.0) discard;
  float falloff = exp(-d2 * 3.4);
  float core = exp(-d2 * 9.5);
  vec3 col = vColor.rgb + vec3(core * vGlow);
  gl_FragColor = vec4(min(col, vec3(1.0)), vColor.a * falloff);
}
`;

interface CraniumGhostOptions {
  /** Vault center in LPS mm */
  center: Vec3;
  /** Vault semi-axes in LPS mm (x = L-R, y = A-P, z = S-I) */
  radii: Vec3;
  /** Multiplier on shell/ring opacity (e.g. softer for TOF-MRA real scans) */
  opacityScale: number;
}

const DEFAULT_CRANIUM: CraniumGhostOptions = {
  center: { x: 0, y: 8, z: 22 },
  radii: { x: 72, y: 88, z: 74 },
  opacityScale: 1,
};

/**
 * Fit the cranium ghost so it gently encloses every intracranial vessel node of the graph
 * (real TopCoW anatomies can sit off the synthetic template), never clipping real arteries.
 */
function fitCraniumToGraph(graph: VascularGraph, isRealData: boolean, isMra: boolean): CraniumGhostOptions {
  const c = DEFAULT_CRANIUM.center;
  let rx = DEFAULT_CRANIUM.radii.x;
  let ry = DEFAULT_CRANIUM.radii.y;
  let rz = DEFAULT_CRANIUM.radii.z;
  if (isRealData) {
    for (const id of graph.orderedNodeIds) {
      const p = graph.nodes[id]?.position;
      if (!p || p.z < -40) continue; // intracranial nodes only (skip cervical access trunk)
      rx = Math.max(rx, Math.abs(p.x - c.x) * 1.15 + 8);
      ry = Math.max(ry, Math.abs(p.y - c.y) * 1.15 + 8);
      rz = Math.max(rz, Math.abs(p.z - c.z) * 1.15 + 8);
    }
  }
  return {
    center: c,
    radii: { x: Math.min(rx, 130), y: Math.min(ry, 150), z: Math.min(rz, 130) },
    opacityScale: isRealData ? (isMra ? 0.5 : 0.75) : 1,
  };
}

/**
 * Build translucent anatomical cranial ghost silhouette (cranium vault + face contour + subtle reference rings)
 * aligned to exact DICOM LPS millimeters.
 */
function buildCraniumGhostGroup(opts: CraniumGhostOptions = DEFAULT_CRANIUM): THREE.Group {
  const group = new THREE.Group();
  const { center, radii, opacityScale } = opts;
  // LPS -> Three: (x, z, -y)
  const tcx = center.x;
  const tcy = center.z;
  const tcz = -center.y;

  const shellMat = new THREE.MeshPhongMaterial({
    color: CHROME.ghostShell,
    emissive: CHROME.ghostShellEmissive,
    transparent: true,
    opacity: 0.075 * opacityScale,
    depthWrite: false,
    side: THREE.FrontSide,
    shininess: 35,
  });

  // Cranial vault ellipsoid (Three axes: x = L-R, y = S-I, z = A-P)
  const vaultGeo = new THREE.SphereGeometry(1, 28, 20);
  vaultGeo.scale(radii.x, radii.z, radii.y);
  const vaultMesh = new THREE.Mesh(vaultGeo, shellMat);
  vaultMesh.position.set(tcx, tcy, tcz);
  group.add(vaultMesh);

  // Subtle wireframe axial/sagittal neuro-navigation rings around cranium
  const ringMat = new THREE.LineBasicMaterial({
    color: CHROME.ghostLines,
    transparent: true,
    opacity: 0.14 * opacityScale,
  });

  // Axial equator ring slightly below vault center
  const axialPts: THREE.Vector3[] = [];
  for (let i = 0; i <= 64; i++) {
    const a = (i / 64) * Math.PI * 2;
    axialPts.push(
      new THREE.Vector3(tcx + Math.cos(a) * radii.x, tcy - 8, tcz + Math.sin(a) * radii.y)
    );
  }
  group.add(
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(axialPts), ringMat)
  );

  // Mid-sagittal cranial profile arc
  const sagPts: THREE.Vector3[] = [];
  for (let i = 0; i <= 64; i++) {
    const a = (i / 64) * Math.PI * 2;
    sagPts.push(
      new THREE.Vector3(tcx, tcy + Math.sin(a) * radii.z, tcz + Math.cos(a) * radii.y)
    );
  }
  group.add(
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(sagPts), ringMat)
  );

  // Subtle anterior nose indicator chevron just in front of the vault
  const noseZ = tcz + radii.y;
  const noseY = tcy - 34;
  const nosePts = [
    new THREE.Vector3(tcx - 8, noseY + 6, noseZ),
    new THREE.Vector3(tcx, noseY, noseZ + 12),
    new THREE.Vector3(tcx + 8, noseY + 6, noseZ),
  ];
  const noseMat = new THREE.LineBasicMaterial({
    color: CHROME.ghostNose,
    transparent: true,
    opacity: 0.28 * opacityScale,
  });
  group.add(
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(nosePts), noseMat)
  );

  // Subtle neck / upper-spine ghost cylinder down toward aortic arch
  const neckGeo = new THREE.CylinderGeometry(42, 54, 140, 20, 1, true);
  const neckMat = new THREE.MeshBasicMaterial({
    color: CHROME.ghostNeck,
    transparent: true,
    opacity: 0.045 * opacityScale,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const neckMesh = new THREE.Mesh(neckGeo, neckMat);
  neckMesh.position.set(tcx, tcy - radii.z - 56, tcz - 2);
  group.add(neckMesh);

  return group;
}

/**
 * Build a visual 3D C-Arm X-ray beam frustum indicator (focal spot cone -> detector rectangle)
 * scaled into the 3D scene around the head so operators see exact 3D-to-2D projection mapping.
 */
function buildCArmFrustumGroup(colorHex: number): {
  group: THREE.Group;
  updateFromAngles: (angles: CArmAngles) => void;
} {
  const group = new THREE.Group();

  // Beam materials skip tone mapping: the filmic curve bleaches these light colours to the same
  // grey-white, and the two beams must stay tellable apart (frontal blue, lateral violet).
  const lineMat = new THREE.LineBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.52,
    toneMapped: false,
  });
  const beamCenterMat = new THREE.LineDashedMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.45,
    dashSize: 6,
    gapSize: 5,
    toneMapped: false,
  });
  // Detector plate: kept very faint. It often fills the whole view from the front, and the
  // background has to stay the darkest thing on screen even with the beams switched on.
  const plateMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.045,
    side: THREE.DoubleSide,
    depthWrite: false,
    toneMapped: false,
  });
  const sourceMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.85,
    toneMapped: false,
  });

  // Wireframe pyramid edges (8 segments = 16 vertices)
  const frustumGeo = new THREE.BufferGeometry();
  frustumGeo.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(new Float32Array(16 * 3), 3)
  );
  const frustumLines = new THREE.LineSegments(frustumGeo, lineMat);
  group.add(frustumLines);

  // Central X-ray beam axis
  const axisGeo = new THREE.BufferGeometry();
  axisGeo.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(new Float32Array(6), 3)
  );
  const axisLine = new THREE.Line(axisGeo, beamCenterMat);
  group.add(axisLine);

  // Flat-panel detector plate quad
  const plateGeo = new THREE.BufferGeometry();
  plateGeo.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(new Float32Array(12), 3)
  );
  plateGeo.setIndex([0, 1, 2, 0, 2, 3]);
  const plateMesh = new THREE.Mesh(plateGeo, plateMat);
  group.add(plateMesh);

  // X-ray tube focal spot marker
  const sourceMesh = new THREE.Mesh(new THREE.OctahedronGeometry(4.5, 0), sourceMat);
  group.add(sourceMesh);

  const updateFromAngles = (angles: CArmAngles) => {
    const cam = createCArmCamera(angles, 512, 512);
    // Compact visual distances around the cranium (exact beam direction & FOV cone!)
    const visSrcDist = 185;
    const visDetDist = 148;
    const halfDet = clamp((angles.fovCm * 10) * 0.48, 36, 118);

    const iso = cam.isocenter;
    const srcLPS: Vec3 = {
      x: iso.x - cam.beamDir.x * visSrcDist,
      y: iso.y - cam.beamDir.y * visSrcDist,
      z: iso.z - cam.beamDir.z * visSrcDist,
    };
    const detLPS: Vec3 = {
      x: iso.x + cam.beamDir.x * visDetDist,
      y: iso.y + cam.beamDir.y * visDetDist,
      z: iso.z + cam.beamDir.z * visDetDist,
    };

    const src = lpsToThree(srcLPS);
    const det = lpsToThree(detLPS);
    const u3 = lpsToThree(cam.u);
    const v3 = lpsToThree(cam.v);

    const c0 = det.clone().addScaledVector(u3, -halfDet).addScaledVector(v3, -halfDet);
    const c1 = det.clone().addScaledVector(u3, halfDet).addScaledVector(v3, -halfDet);
    const c2 = det.clone().addScaledVector(u3, halfDet).addScaledVector(v3, halfDet);
    const c3 = det.clone().addScaledVector(u3, -halfDet).addScaledVector(v3, halfDet);

    sourceMesh.position.copy(src);

    // 4 rays from source to corners + 4 detector perimeter edges
    const posAttr = frustumGeo.getAttribute('position') as THREE.BufferAttribute;
    const pts = [src, c0, src, c1, src, c2, src, c3, c0, c1, c1, c2, c2, c3, c3, c0];
    for (let i = 0; i < pts.length; i++) {
      posAttr.setXYZ(i, pts[i].x, pts[i].y, pts[i].z);
    }
    posAttr.needsUpdate = true;

    const axisAttr = axisGeo.getAttribute('position') as THREE.BufferAttribute;
    axisAttr.setXYZ(0, src.x, src.y, src.z);
    axisAttr.setXYZ(1, det.x, det.y, det.z);
    axisAttr.needsUpdate = true;
    axisLine.computeLineDistances();

    const plateAttr = plateGeo.getAttribute('position') as THREE.BufferAttribute;
    plateAttr.setXYZ(0, c0.x, c0.y, c0.z);
    plateAttr.setXYZ(1, c1.x, c1.y, c1.z);
    plateAttr.setXYZ(2, c2.x, c2.y, c2.z);
    plateAttr.setXYZ(3, c3.x, c3.y, c3.z);
    plateAttr.needsUpdate = true;
  };

  return { group, updateFromAngles };
}

/**
 * Helper to create a smooth rounded-end organic capsule tube along `pts` (used for the thrombus plug
 * so both proximal & distal clot menisci look rounded and anatomical even at 10x macro zoom).
 */
function buildRoundedClotTubeGeometry(
  pts: Vec3[],
  radiusMm: number,
  radialSegments = 16
): THREE.BufferGeometry | null {
  if (pts.length < 2) return null;
  const vecs: THREE.Vector3[] = [];
  for (let i = 0; i < pts.length; i++) {
    const v = lpsToThree(pts[i]);
    if (vecs.length === 0 || vecs[vecs.length - 1].distanceToSquared(v) > 0.02) {
      vecs.push(v);
    }
  }
  if (vecs.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(vecs, false, 'centripetal', 0.35);
  const tubularSegs = clamp(vecs.length * 4, 16, 64);
  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const pt = new THREE.Vector3();

  // Build smooth hemisphere dome caps at both ends + subtly undulating organic body rings
  const capRings = 5;
  const ringData: Array<{ cx: number; cy: number; cz: number; nx: number[]; ny: number[]; nz: number[]; r: number }> = [];

  const pushRing = (
    center: THREE.Vector3,
    N: THREE.Vector3,
    B: THREE.Vector3,
    T: THREE.Vector3,
    rad: number,
    axialNormalBias: number
  ) => {
    const base = positions.length / 3;
    for (let s = 0; s < radialSegments; s++) {
      const a = (s / radialSegments) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const rdx = N.x * ca + B.x * sa;
      const rdy = N.y * ca + B.y * sa;
      const rdz = N.z * ca + B.z * sa;
      positions.push(center.x + rdx * rad, center.y + rdy * rad, center.z + rdz * rad);
      let nnx = rdx * Math.sqrt(Math.max(0, 1 - axialNormalBias * axialNormalBias)) + T.x * axialNormalBias;
      let nny = rdy * Math.sqrt(Math.max(0, 1 - axialNormalBias * axialNormalBias)) + T.y * axialNormalBias;
      let nnz = rdz * Math.sqrt(Math.max(0, 1 - axialNormalBias * axialNormalBias)) + T.z * axialNormalBias;
      const nl = Math.hypot(nnx, nny, nnz) || 1;
      normals.push(nnx / nl, nny / nl, nnz / nl);
    }
    return base;
  };
  void ringData;

  const ringBases: number[] = [];
  const pStart = curve.getPointAt(0, new THREE.Vector3());
  const T0 = frames.tangents[0];
  const N0 = frames.normals[0];
  const B0 = frames.binormals[0];
  for (let c = capRings; c >= 1; c--) {
    const phi = (c / capRings) * (Math.PI * 0.5);
    const ringC = pStart.clone().addScaledVector(T0, -Math.sin(phi) * radiusMm * 0.72);
    ringBases.push(pushRing(ringC, N0, B0, T0, Math.max(0.04, Math.cos(phi) * radiusMm), -Math.sin(phi)));
  }

  for (let i = 0; i <= tubularSegs; i++) {
    const u = i / tubularSegs;
    curve.getPointAt(u, pt);
    // Subtle organic fibrin lobulation along clot body
    const organicMul = 1.0 + 0.055 * Math.sin(u * Math.PI * 3.0);
    ringBases.push(pushRing(pt, frames.normals[i], frames.binormals[i], frames.tangents[i], radiusMm * organicMul, 0));
  }

  const pEnd = curve.getPointAt(1, new THREE.Vector3());
  const T1 = frames.tangents[tubularSegs];
  const N1 = frames.normals[tubularSegs];
  const B1 = frames.binormals[tubularSegs];
  for (let c = 1; c <= capRings; c++) {
    const phi = (c / capRings) * (Math.PI * 0.5);
    const ringC = pEnd.clone().addScaledVector(T1, Math.sin(phi) * radiusMm * 0.72);
    ringBases.push(pushRing(ringC, N1, B1, T1, Math.max(0.04, Math.cos(phi) * radiusMm), Math.sin(phi)));
  }

  for (let r = 0; r < ringBases.length - 1; r++) {
    const b0 = ringBases[r];
    const b1 = ringBases[r + 1];
    for (let s = 0; s < radialSegments; s++) {
      const sNext = (s + 1) % radialSegments;
      indices.push(b0 + s, b0 + sNext, b1 + s, b0 + sNext, b1 + sNext, b1 + s);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setIndex(indices);
  return geo;
}

/**
 * Build ONE single seamless 12-sided welded Catmull-Rom wire tube spanning the full shaft AND
 * the tapered platinum-gold J-tip (zero seam/V-notch at the shaft-to-J-tip junction!).
 */
function buildContinuousWireGeometry(
  shaftPts: Vec3[],
  jTipPts: Vec3[],
  shaftRadiusMm = 0.35,
  tipRadiusMm = 0.23,
  radialSegments = 12
): THREE.BufferGeometry | null {
  const vecs: THREE.Vector3[] = [];
  const pushClean = (p: Vec3, minDistSq: number) => {
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) return;
    const v = lpsToThree(p);
    if (vecs.length === 0 || vecs[vecs.length - 1].distanceToSquared(v) > minDistSq) {
      vecs.push(v);
    }
  };
  for (let i = 0; i < shaftPts.length; i++) pushClean(shaftPts[i], 0.02);
  const shaftEndIdx = Math.max(0, vecs.length - 1);
  for (let i = 1; i < jTipPts.length; i++) pushClean(jTipPts[i], 0.0025);
  if (vecs.length < 2) return null;

  const curve = new THREE.CatmullRomCurve3(vecs, false, 'centripetal', 0.25);
  const tubularSegs = clamp(vecs.length * 3, 28, 190);
  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const taperStartU = clamp((shaftEndIdx / Math.max(1, vecs.length - 1)) * 0.96, 0.5, 0.96);

  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const pt = new THREE.Vector3();

  for (let i = 0; i <= tubularSegs; i++) {
    const u = i / tubularSegs;
    curve.getPointAt(u, pt);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    const jU = u > taperStartU ? clamp((u - taperStartU) / Math.max(1e-4, 1 - taperStartU), 0, 1) : 0;
    const rad = shaftRadiusMm + (tipRadiusMm - shaftRadiusMm) * (jU * jU);
    for (let s = 0; s < radialSegments; s++) {
      const a = (s / radialSegments) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const nx = N.x * ca + B.x * sa;
      const ny = N.y * ca + B.y * sa;
      const nz = N.z * ca + B.z * sa;
      positions.push(pt.x + nx * rad, pt.y + ny * rad, pt.z + nz * rad);
      normals.push(nx, ny, nz);
    }
  }

  for (let i = 0; i < tubularSegs; i++) {
    const b0 = i * radialSegments;
    const b1 = (i + 1) * radialSegments;
    for (let s = 0; s < radialSegments; s++) {
      const sNext = (s + 1) % radialSegments;
      indices.push(b0 + s, b0 + sNext, b1 + s, b0 + sNext, b1 + sNext, b1 + s);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setIndex(indices);
  return geo;
}

/**
 * Helper to create a smooth 12-sided Catmull-Rom 3D tube geometry along a device's `curvePoints`.
 */
function buildDeviceTubeGeometry(
  pts: Vec3[],
  radiusMm: number,
  radialSegments = 12
): THREE.BufferGeometry | null {
  if (pts.length < 2) return null;
  const vecs: THREE.Vector3[] = [];
  for (let i = 0; i < pts.length; i++) {
    const v = lpsToThree(pts[i]);
    if (vecs.length === 0 || vecs[vecs.length - 1].distanceToSquared(v) > 0.02) {
      vecs.push(v);
    }
  }
  if (vecs.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(vecs, false, 'centripetal', 0.25);
  const tubularSegs = clamp(vecs.length * 3, 18, 160);
  return new THREE.TubeGeometry(curve, tubularSegs, radiusMm, radialSegments, false);
}

/**
 * Build a smooth 12-sided tapered platinum-gold J-tip tube along `pts` (from `wire.jTipPoints`),
 * smoothly tapering from `baseRadiusMm` at the wire junction down to `tipRadiusMm` at the atraumatic tip.
 */
function buildTaperedJTipGeometry(
  pts: Vec3[],
  baseRadiusMm = 0.36,
  tipRadiusMm = 0.24,
  radialSegments = 12
): THREE.BufferGeometry | null {
  if (pts.length < 2) return null;
  const vecs: THREE.Vector3[] = [];
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) continue;
    const v = lpsToThree(p);
    if (vecs.length === 0 || vecs[vecs.length - 1].distanceToSquared(v) > 0.0025) {
      vecs.push(v);
    }
  }
  if (vecs.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(vecs, false, 'centripetal', 0.3);
  const tubularSegs = 18;
  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const pt = new THREE.Vector3();

  for (let i = 0; i <= tubularSegs; i++) {
    const u = i / tubularSegs;
    curve.getPointAt(u, pt);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    const rad = baseRadiusMm + (tipRadiusMm - baseRadiusMm) * (u * u);
    for (let s = 0; s < radialSegments; s++) {
      const a = (s / radialSegments) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const nx = N.x * ca + B.x * sa;
      const ny = N.y * ca + B.y * sa;
      const nz = N.z * ca + B.z * sa;
      positions.push(pt.x + nx * rad, pt.y + ny * rad, pt.z + nz * rad);
      normals.push(nx, ny, nz);
    }
  }

  for (let i = 0; i < tubularSegs; i++) {
    const b0 = i * radialSegments;
    const b1 = (i + 1) * radialSegments;
    for (let s = 0; s < radialSegments; s++) {
      const sNext = (s + 1) % radialSegments;
      indices.push(b0 + s, b0 + sNext, b1 + s, b0 + sNext, b1 + sNext, b1 + s);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setIndex(indices);
  return geo;
}

/**
 * Build an open 35° obliquely beveled distal platinum cuff for the 6F SOFIA Plus aspiration catheter.
 * Local +Y = catheter axis (distal tip direction), +X = bevel leading edge (rotated by torqueDeg).
 */
function buildBevelCuffGeometry(
  radiusMm = 1.12,
  lengthMm = 2.6,
  bevelDeg = 35
): THREE.BufferGeometry {
  const segs = 20;
  const tanB = Math.tan((bevelDeg * Math.PI) / 180);
  const positions: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const x = ca * radiusMm;
    const z = sa * radiusMm;
    const yBase = -lengthMm * 0.55;
    const yTop = lengthMm * 0.45 + ca * radiusMm * tanB;
    positions.push(x, yBase, z, x, yTop, z);
  }
  for (let i = 0; i < segs; i++) {
    const b0 = i * 2;
    const t0 = b0 + 1;
    const b1 = (i + 1) * 2;
    const t1 = b1 + 1;
    indices.push(b0, b1, t0, t0, b1, t1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

const MAX_MICRO_CFD_WAKE = 512;

const MICRO_CFD_VERT = `
attribute float aSpeed;
attribute float aAlpha;
uniform float uPixelRatio;
varying float vSpeed;
varying float vAlpha;
void main() {
  vSpeed = aSpeed;
  vAlpha = aAlpha;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float dist = max(20.0, -mv.z);
  float basePx = mix(2.2, 4.2, clamp(aSpeed, 0.0, 1.0));
  gl_PointSize = clamp(basePx * uPixelRatio * (190.0 / dist), 2.2, 4.6 * uPixelRatio);
  gl_Position = projectionMatrix * mv;
}
`;

const MICRO_CFD_FRAG = `
varying float vSpeed;
varying float vAlpha;
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if (r2 > 1.0) discard;
  float soft = exp(-2.9 * r2) * (1.0 - r2);
  float s = clamp(vSpeed, 0.0, 1.0);
  // Calm clinical ramp: ice-cyan (laminar) -> clinical turquoise (sink) -> luminous amber (peak suction/vortex)
  vec3 cLow  = vec3(0.49, 0.83, 0.99);
  vec3 cMid  = vec3(0.18, 0.84, 0.76);
  vec3 cHigh = vec3(0.98, 0.75, 0.16);
  vec3 col = s < 0.55
    ? mix(cLow, cMid, s / 0.55)
    : mix(cMid, cHigh, (s - 0.55) / 0.45);
  gl_FragColor = vec4(col, soft * vAlpha * 0.88);
}
`;

/**
 * Build a true 3D helical diamond-cell Stentriever mesh geometry along the distal deployed span.
 */
function buildStentrieverMeshGeometry(
  curvePoints: DeviceState['curvePoints'],
  deployedFraction: number,
  pushFluff = false
): THREE.BufferGeometry | null {
  if (curvePoints.length < 2 || deployedFraction <= 0.04) return null;
  const deployedLenMm = 4 + deployedFraction * 20;
  const fluffScale = pushFluff ? 1.18 : 1.0;

  // Walk backward from tip collecting centerline points covering deployedLenMm
  const slicePts: { pos: THREE.Vector3; rad: number }[] = [];
  let accum = 0;
  for (let i = curvePoints.length - 1; i >= 0; i--) {
    const cp = curvePoints[i];
    slicePts.push({
      pos: lpsToThree(cp.position),
      rad: Math.min(2.15, Math.max(1.1, cp.radiusMm * 0.92)) * deployedFraction * fluffScale,
    });
    if (i > 0) {
      const prev = curvePoints[i - 1].position;
      accum += Math.hypot(
        cp.position.x - prev.x,
        cp.position.y - prev.y,
        cp.position.z - prev.z
      );
      if (accum >= deployedLenMm) break;
    }
  }
  if (slicePts.length < 2) return null;
  slicePts.reverse();

  const curve = new THREE.CatmullRomCurve3(
    slicePts.map((s) => s.pos),
    false,
    'centripetal',
    0.2
  );
  const rings = 18;
  const strands = 6;
  const linePositions: number[] = [];

  const framePts = curve.getPoints(rings);
  const tangents: THREE.Vector3[] = [];
  const uList: THREE.Vector3[] = [];
  const vList: THREE.Vector3[] = [];

  for (let i = 0; i <= rings; i++) {
    const t = curve.getTangent(i / rings).normalize();
    tangents.push(t);
    const ref = Math.abs(t.y) < 0.88 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const u = new THREE.Vector3().crossVectors(t, ref).normalize();
    const v = new THREE.Vector3().crossVectors(t, u).normalize();
    uList.push(u);
    vList.push(v);
  }

  const avgRad =
    slicePts.reduce((acc, s) => acc + s.rad, 0) / Math.max(1, slicePts.length);

  const ringPoint = (i: number, angle: number) => {
    const frac = i / rings;
    const taper =
      frac < 0.16 ? frac / 0.16 : frac > 0.84 ? (1 - frac) / 0.16 : 1.0;
    const r = avgRad * (0.25 + 0.75 * taper);
    const p = framePts[i];
    const u = uList[i];
    const v = vList[i];
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);
    return new THREE.Vector3(
      p.x + (u.x * ca + v.x * sa) * r,
      p.y + (u.y * ca + v.y * sa) * r,
      p.z + (u.z * ca + v.z * sa) * r
    );
  };

  // Clockwise + counter-clockwise helical nitinol struts forming unmistakable diamond cells
  for (let s = 0; s < strands; s++) {
    const baseA = (s / strands) * Math.PI * 2;
    for (let i = 0; i < rings; i++) {
      const a0CW = baseA + i * 0.42;
      const a1CW = baseA + (i + 1) * 0.42;
      const p0 = ringPoint(i, a0CW);
      const p1 = ringPoint(i + 1, a1CW);
      linePositions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);

      const a0CCW = baseA - i * 0.42;
      const a1CCW = baseA - (i + 1) * 0.42;
      const q0 = ringPoint(i, a0CCW);
      const q1 = ringPoint(i + 1, a1CCW);
      linePositions.push(q0.x, q0.y, q0.z, q1.x, q1.y, q1.z);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));
  return geo;
}

/**
 * Recursively dispose all geometries & materials inside a Three.js Object3D hierarchy.
 */
function disposeObject3D(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.geometry) {
      mesh.geometry.dispose();
    }
    if (mesh.material) {
      if (Array.isArray(mesh.material)) {
        mesh.material.forEach((m) => m.dispose());
      } else {
        mesh.material.dispose();
      }
    }
  });
}

// ============================================================================
// Component
// ============================================================================

export const VascularTwin3D: React.FC<VascularTwin3DProps> = ({
  clinicalCase,
  simState,
  clotNodeId,
  clotLengthMm,
  onSelectVesselNode,
  showCArmRays = false,
  showFlow = true,
  highlightThresholdHu,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoveredInfo, setHoveredInfo] = useState<{
    name: string;
    diameterMm: number;
    x: number;
    y: number;
  } | null>(null);
  // Which preset the camera is sitting on; 'free' once the user rotates by hand.
  const [viewSelection, setViewSelection] = useState<ViewSelection>('free');
  const viewSelectionRef = useRef<ViewSelection>('free');
  viewSelectionRef.current = viewSelection;
  // Tile size, only used to keep the overlays from colliding in narrow layouts.
  const [tileSize, setTileSize] = useState({ w: 0, h: 0 });

  // Synced refs for animation loop & pointer handlers without rebuilding WebGL context
  const simRef = useRef(simState);
  const clotNodeIdRef = useRef(clotNodeId);
  const clotLengthRef = useRef(clotLengthMm);
  const onSelectNodeRef = useRef(onSelectVesselNode);
  const showRaysRef = useRef(showCArmRays);
  const thresholdRef = useRef(highlightThresholdHu);
  const showFlowRef = useRef(showFlow);

  simRef.current = simState;
  clotNodeIdRef.current = clotNodeId;
  clotLengthRef.current = clotLengthMm;
  onSelectNodeRef.current = onSelectVesselNode;
  showRaysRef.current = showCArmRays;
  thresholdRef.current = highlightThresholdHu;
  showFlowRef.current = showFlow;

  // Spherical orbit camera state ref (accessible to reset button too)
  const orbitRef = useRef({
    theta: 0.24, // azimuth around Y
    phi: 1.38, // polar angle from +Y
    radius: 250,
    target: new THREE.Vector3(0, 18, 0),
    desiredTheta: 0.24,
    desiredPhi: 1.38,
    desiredRadius: 250,
    desiredTarget: new THREE.Vector3(0, 18, 0),
    defaultTheta: 0.24,
    defaultPhi: 1.38,
    defaultRadius: 250,
    defaultTarget: new THREE.Vector3(0, 18, 0),
    minRadius: 65,
    maxRadius: 580,
  });

  const handleResetView = () => {
    const o = orbitRef.current;
    o.desiredTheta = o.defaultTheta;
    o.desiredPhi = o.defaultPhi;
    o.desiredRadius = o.defaultRadius;
    o.desiredTarget.copy(o.defaultTarget);
    setViewSelection('free');
  };

  const handleQuickView = (view: ViewSelection) => {
    if (view === 'free') return;
    const o = orbitRef.current;
    o.desiredTarget.copy(o.defaultTarget);
    o.desiredRadius = o.defaultRadius;
    if (view === 'front') {
      o.desiredTheta = 0;
      o.desiredPhi = Math.PI * 0.5;
    } else if (view === 'side') {
      o.desiredTheta = Math.PI * 0.5;
      o.desiredPhi = Math.PI * 0.5;
    } else {
      o.desiredTheta = 0;
      o.desiredPhi = 0.2;
    }
    setViewSelection(view);
  };

  // Overlay layout only (the WebGL canvas has its own ResizeObserver inside the scene effect).
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const measure = () => setTileSize({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const graph = clinicalCase.graph;

    // -------------------------------------------------------------------------
    // 1. WebGLRenderer, Scene, Lights & Camera
    // -------------------------------------------------------------------------
    const width = Math.max(160, container.clientWidth);
    const height = Math.max(160, container.clientHeight);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(width, height);
    renderer.setClearColor(CHROME.background, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.28;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(CHROME.background, 0.00085);

    const camera = new THREE.PerspectiveCamera(40, width / height, 2, 2200);

    // Neutral 3-point studio lighting: no colour cast, so the only colour in the scene is meaning
    scene.add(new THREE.AmbientLight(CHROME.ambient, 1.08));
    const keyLight = new THREE.DirectionalLight(CHROME.key, 1.65);
    keyLight.position.set(160, 220, 260);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(CHROME.rim, 0.95);
    rimLight.position.set(-220, 110, -180);
    scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(CHROME.fill, 0.62);
    fillLight.position.set(0, -160, 160);
    scene.add(fillLight);

    // -------------------------------------------------------------------------
    // 2. Auto-Frame Camera to the Vascular Graph Bounds (real CoW or arch-to-cortex)
    // -------------------------------------------------------------------------
    // Recompute bounds from the nodes themselves (robust for imported / real graphs)
    let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
    let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
    for (const id of graph.orderedNodeIds) {
      const n = graph.nodes[id];
      if (!n) continue;
      const p = n.position;
      const r = n.radius;
      if (p.x - r < bMinX) bMinX = p.x - r;
      if (p.y - r < bMinY) bMinY = p.y - r;
      if (p.z - r < bMinZ) bMinZ = p.z - r;
      if (p.x + r > bMaxX) bMaxX = p.x + r;
      if (p.y + r > bMaxY) bMaxY = p.y + r;
      if (p.z + r > bMaxZ) bMaxZ = p.z + r;
    }
    if (!Number.isFinite(bMinX)) {
      bMinX = graph.boundsMin.x; bMinY = graph.boundsMin.y; bMinZ = graph.boundsMin.z;
      bMaxX = graph.boundsMax.x; bMaxY = graph.boundsMax.y; bMaxZ = graph.boundsMax.z;
    }
    const lpsCenter: Vec3 = {
      x: (bMinX + bMaxX) * 0.5,
      y: (bMinY + bMaxY) * 0.5,
      z: (bMinZ + bMaxZ) * 0.5,
    };
    const center = lpsToThree(lpsCenter);
    // Three-space half extents: width = L-R (x), height = S-I (z), depth = A-P (y)
    const halfW = Math.max(20, (bMaxX - bMinX) * 0.5);
    const halfH = Math.max(20, (bMaxZ - bMinZ) * 0.5);
    const halfD = Math.max(20, (bMaxY - bMinY) * 0.5);
    const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
    const aspect = Math.max(0.3, width / height);
    const fitDist =
      Math.max(halfH / tanHalfFov, halfW / (tanHalfFov * aspect)) * 1.12 + halfD;
    // Frame closer in Case Prep (!simState) so cerebral vasculature + aortic arch command the viewport
    const casePrepZoom = simRef.current ? 1.0 : 0.78;
    const defaultRad = clamp(fitDist * casePrepZoom, 72, 900);

    const orb = orbitRef.current;
    orb.defaultTarget.copy(center);
    orb.defaultRadius = defaultRad;
    orb.defaultTheta = 0.22;
    orb.defaultPhi = 1.36;
    orb.minRadius = Math.min(65, defaultRad * 0.3);
    orb.maxRadius = Math.max(580, defaultRad * 2.2);
    // Snap camera immediately on case/graph change so frame 1 is always perfectly centered
    orb.target.copy(center);
    orb.radius = defaultRad;
    orb.theta = orb.defaultTheta;
    orb.phi = orb.defaultPhi;
    orb.desiredTarget.copy(center);
    orb.desiredRadius = defaultRad;
    orb.desiredTheta = orb.defaultTheta;
    orb.desiredPhi = orb.defaultPhi;
    setViewSelection('free');

    // -------------------------------------------------------------------------
    // 3. Translucent Anatomical Cranium Ghost (fitted around real-scan anatomy)
    // -------------------------------------------------------------------------
    const isRealCase = Boolean(clinicalCase.isRealData || clinicalCase.volume?.isRealScan);
    const craniumGroup = buildCraniumGhostGroup(
      fitCraniumToGraph(graph, isRealCase, clinicalCase.volume?.modality === 'TOF-MRA')
    );
    scene.add(craniumGroup);

    // -------------------------------------------------------------------------
    // 4. Two-Pass Depth-Prepass Medical Fresnel Glass Vascular Tree
    //    Pass 1 (renderOrder 11): writes closest front outer wall depth ONLY
    //    Pass 2 (renderOrder 12): renders Fresnel glass endothelium (LessEqualDepth)
    //    Internal devices, clot & flow streamlines render at renderOrder 1..10 so
    //    catheters/J-tip/clot shine crystal-clear inside zero-artifact glass walls!
    // -------------------------------------------------------------------------
    const treeBuild = buildVascularTreeGeometry(graph);
    const hasSim = Boolean(simRef.current);

    const vesselDepthMaterial = new THREE.ShaderMaterial({
      vertexShader: VESSEL_DEPTH_VERT,
      fragmentShader: VESSEL_DEPTH_FRAG,
      colorWrite: false,
      depthWrite: true,
      depthTest: true,
      side: THREE.FrontSide,
      polygonOffset: true,
      polygonOffsetFactor: 0.25,
      polygonOffsetUnits: 1.0,
    });
    const vesselDepthMesh = new THREE.Mesh(treeBuild.geometry, vesselDepthMaterial);
    vesselDepthMesh.renderOrder = 11;
    vesselDepthMesh.frustumCulled = false;
    scene.add(vesselDepthMesh);

    const vesselMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uInteriorAlpha: { value: hasSim ? 0.19 : 0.52 },
        uRimAlpha: { value: hasSim ? 0.80 : 0.94 },
      },
      vertexShader: VESSEL_GLASS_VERT,
      fragmentShader: VESSEL_GLASS_FRAG,
      transparent: true,
      depthTest: true,
      depthFunc: THREE.LessEqualDepth,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    const vesselMesh = new THREE.Mesh(treeBuild.geometry, vesselMaterial);
    vesselMesh.renderOrder = 12;
    // Live deformation moves vertices every frame; skip stale bounding-sphere culling
    vesselMesh.frustumCulled = false;
    scene.add(vesselMesh);

    // Subtle glowing vascular centerline inside the translucent lumen
    const centerLinePos: number[] = [];
    for (let i = 0; i < treeBuild.edgeList.length; i++) {
      const e = treeBuild.edgeList[i];
      centerLinePos.push(e.a.x, e.a.y, e.a.z, e.b.x, e.b.y, e.b.z);
    }
    const centerLineGeo = new THREE.BufferGeometry();
    centerLineGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(centerLinePos, 3)
    );
    const centerLineMat = new THREE.LineBasicMaterial({
      color: CHROME.accent,
      transparent: true,
      opacity: 0.16,
    });
    const centerLines = new THREE.LineSegments(centerLineGeo, centerLineMat);
    centerLines.frustumCulled = false;
    scene.add(centerLines);
    (centerLineGeo.getAttribute('position') as THREE.BufferAttribute).setUsage(
      THREE.DynamicDrawUsage
    );

    const updateCenterLines = () => {
      const attr = centerLineGeo.getAttribute('position') as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      const edges = treeBuild.edgeList;
      for (let i = 0, k = 0; i < edges.length; i++, k += 6) {
        const e = edges[i];
        arr[k] = e.a.x;
        arr[k + 1] = e.a.y;
        arr[k + 2] = e.a.z;
        arr[k + 3] = e.b.x;
        arr[k + 4] = e.b.y;
        arr[k + 5] = e.b.z;
      }
      attr.needsUpdate = true;
    };

    // Instanced invisible picker spheres for accurate node raycasting in Case Studio
    const nodeIds = graph.orderedNodeIds;
    const pickerGeo = new THREE.SphereGeometry(1, 8, 6);
    const pickerMat = new THREE.MeshBasicMaterial({
      visible: false,
    });
    const pickerMesh = new THREE.InstancedMesh(pickerGeo, pickerMat, nodeIds.length);
    const tmpMat4 = new THREE.Matrix4();
    const tmpPos = new THREE.Vector3();
    const tmpScale = new THREE.Vector3();
    const tmpQuat = new THREE.Quaternion();
    const pickerRadius = new Float32Array(nodeIds.length);
    for (let i = 0; i < nodeIds.length; i++) {
      const node = graph.nodes[nodeIds[i]];
      if (!node) continue;
      lpsToThree(node.position, tmpPos);
      const r = Math.max(3.2, node.radius * 1.9);
      pickerRadius[i] = r;
      tmpScale.set(r, r, r);
      tmpMat4.compose(tmpPos, tmpQuat, tmpScale);
      pickerMesh.setMatrixAt(i, tmpMat4);
    }
    pickerMesh.instanceMatrix.needsUpdate = true;
    scene.add(pickerMesh);

    /** Re-seat invisible picker spheres on the current (possibly deformed) node positions */
    const updatePickerFrom = (src: Float32Array) => {
      for (let i = 0; i < nodeIds.length; i++) {
        if (pickerRadius[i] <= 0) continue;
        const r = pickerRadius[i];
        tmpMat4.makeScale(r, r, r);
        tmpMat4.setPosition(src[i * 3], src[i * 3 + 2], -src[i * 3 + 1]);
        pickerMesh.setMatrixAt(i, tmpMat4);
      }
      pickerMesh.instanceMatrix.needsUpdate = true;
      pickerMesh.computeBoundingSphere();
    };

    // -------------------------------------------------------------------------
    // 4b. Live Deformable Artery State (v2 XPBD / Cosserat coupling)
    // -------------------------------------------------------------------------
    const nodeCount = nodeIds.length;
    /** Non-null while the tree is rendered from simState.deformation positions */
    let activeDeformSrc: Float32Array | null = null;
    let lastDeformSig = NaN;
    let deformEpoch = 0; // increments on every applied deformation
    let deformSlowEpoch = 0; // throttled epoch (~12 Hz) for clot/emboli/picker rebuilds
    let lastDeformSlowMs = 0;
    let lastPickerEpoch = 0;
    const deformSampleStride = Math.max(1, Math.floor(nodeCount / 48));
    const spasmRadiusMul = new Float32Array(Math.max(1, nodeCount)).fill(1);
    let lastSpasmGeoKey = '';
    const colorSpasmAmber = new THREE.Color(VESSEL.stretched);

    // v8: Soft pulsing crimson 3D SAH extravasation cloud at perforation site
    const sahCloudGroup = new THREE.Group();
    sahCloudGroup.visible = false;
    const sahCoreMat = new THREE.MeshPhongMaterial({
      color: VESSEL.bleed,
      emissive: VESSEL.bleedEmissive,
      emissiveIntensity: 0.65,
      transparent: true,
      opacity: 0.58,
      depthWrite: false,
      shininess: 30,
    });
    const sahHaloMat = new THREE.MeshBasicMaterial({
      color: VESSEL.bleedHalo,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    });
    const sahUnitSphereGeo = new THREE.SphereGeometry(1, 16, 12);
    const sahCoreMesh = new THREE.Mesh(sahUnitSphereGeo, sahCoreMat);
    sahCoreMesh.scale.setScalar(0.66);
    sahCoreMesh.renderOrder = 8;
    sahCloudGroup.add(sahCoreMesh);
    const sahLobeOffsets: Array<[number, number, number, number]> = [
      [0.42, 0.22, 0.18, 0.58],
      [-0.38, 0.26, -0.22, 0.54],
      [0.16, -0.34, 0.32, 0.52],
      [-0.28, -0.24, 0.28, 0.48],
    ];
    for (const [ox, oy, oz, sc] of sahLobeOffsets) {
      const puff = new THREE.Mesh(sahUnitSphereGeo, sahHaloMat);
      puff.position.set(ox, oy, oz);
      puff.scale.setScalar(sc);
      puff.renderOrder = 8;
      sahCloudGroup.add(puff);
    }
    scene.add(sahCloudGroup);

    /** Current Three-space position of a node (deformed when live deformation is active) */
    const nodeThreePos = (nid: string, target: THREE.Vector3): THREE.Vector3 | null => {
      const idx = treeBuild.nodeIndex.get(nid);
      if (activeDeformSrc && idx !== undefined) {
        const k = idx * 3;
        return target.set(activeDeformSrc[k], activeDeformSrc[k + 2], -activeDeformSrc[k + 1]);
      }
      const n = graph.nodes[nid];
      return n ? lpsToThree(n.position, target) : null;
    };
    /** Current LPS position of a node (deformed when live deformation is active) */
    const nodeLps = (nid: string): Vec3 | undefined => {
      const idx = treeBuild.nodeIndex.get(nid);
      if (activeDeformSrc && idx !== undefined) {
        const k = idx * 3;
        return { x: activeDeformSrc[k], y: activeDeformSrc[k + 1], z: activeDeformSrc[k + 2] };
      }
      return graph.nodes[nid]?.position;
    };

    // Hover indicator ring for Case Studio node selection
    const hoverRingGeo = new THREE.RingGeometry(2.8, 4.2, 24);
    // Drawn exactly in the accent colour (no tone mapping or fog), like every other "selected" cue
    const hoverRingMat = new THREE.MeshBasicMaterial({
      color: CHROME.accent,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      depthTest: false,
      toneMapped: false,
      fog: false,
    });
    const hoverRing = new THREE.Mesh(hoverRingGeo, hoverRingMat);
    hoverRing.visible = false;
    hoverRing.renderOrder = 20;
    scene.add(hoverRing);

    // -------------------------------------------------------------------------
    // 5. Dynamic 3D Thrombus + Distal Emboli Group
    // -------------------------------------------------------------------------
    const clotGroup = new THREE.Group();
    scene.add(clotGroup);

    const clotMat = new THREE.MeshPhongMaterial({
      color: VESSEL.clot,
      emissive: VESSEL.clotGlow,
      emissiveIntensity: 0.45,
      shininess: 30,
      transparent: true,
      opacity: 0.96,
    });
    const clotMesh = new THREE.Mesh(new THREE.SphereGeometry(2.6, 16, 14), clotMat);
    clotMesh.renderOrder = 6;
    clotGroup.add(clotMesh);

    // Outer pulsing target aura around clot
    const clotHaloMat = new THREE.MeshBasicMaterial({
      color: VESSEL.clotHalo,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    const clotHalo = new THREE.Mesh(new THREE.SphereGeometry(4.6, 16, 12), clotHaloMat);
    clotGroup.add(clotHalo);

    const emboliGroup = new THREE.Group();
    scene.add(emboliGroup);
    const emboliMat = new THREE.MeshPhongMaterial({
      color: VESSEL.fragments,
      emissive: VESSEL.fragmentsGlow,
      emissiveIntensity: 0.55,
    });
    const emboliSphereGeo = new THREE.SphereGeometry(1.7, 10, 8);

    // -------------------------------------------------------------------------
    // 6. Live 3D Coaxial Devices Group (BGC + Balloon, Aspiration, Micro, Wire + J-Tip, Stentriever)
    // -------------------------------------------------------------------------
    // Device materials skip tone mapping: the filmic curve washes these light identity colours
    // out toward white, and they must read as the same colour as the device's dot in the dock.
    const devicesGroup = new THREE.Group();
    scene.add(devicesGroup);

    const bgcMat = new THREE.MeshPhongMaterial({
      color: DEVICE.balloonGuide,
      emissive: shade(DEVICE.balloonGuide, 0.6),
      emissiveIntensity: 0.25,
      shininess: 80,
      toneMapped: false,
    });
    const bgcMesh = new THREE.Mesh(new THREE.BufferGeometry(), bgcMat);
    bgcMesh.renderOrder = 5;
    devicesGroup.add(bgcMesh);

    const bgcBalloonMat = new THREE.MeshPhongMaterial({
      color: tint(DEVICE.balloonGuide, 0.35),
      emissive: shade(DEVICE.balloonGuide, 0.6),
      emissiveIntensity: 0.35,
      toneMapped: false,
      transparent: true,
      opacity: 0.55,
      shininess: 110,
    });
    const bgcBalloonMesh = new THREE.Mesh(
      new THREE.SphereGeometry(4.2, 20, 16),
      bgcBalloonMat
    );
    bgcBalloonMesh.visible = false;
    bgcBalloonMesh.renderOrder = 7;
    devicesGroup.add(bgcBalloonMesh);

    const aspMat = new THREE.MeshPhongMaterial({
      color: DEVICE.aspiration,
      emissive: shade(DEVICE.aspiration, 0.6),
      emissiveIntensity: 0.3,
      toneMapped: false,
      shininess: 85,
    });
    const aspMesh = new THREE.Mesh(new THREE.BufferGeometry(), aspMat);
    aspMesh.renderOrder = 5;
    devicesGroup.add(aspMesh);

    const aspSuctionRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.6, 0.35, 8, 20),
      new THREE.MeshBasicMaterial({
        color: tint(DEVICE.aspiration, 0.3),
        transparent: true,
        opacity: 0.85,
      })
    );
    aspSuctionRing.visible = false;
    devicesGroup.add(aspSuctionRing);

    // 35° angled distal bevel cuff on 6F SOFIA Plus (rotates visibly with aspiration.torqueDeg)
    const aspBevelMat = new THREE.MeshPhongMaterial({
      color: tint(DEVICE.aspiration, 0.7),
      emissive: DEVICE.aspiration,
      emissiveIntensity: 0.42,
      toneMapped: false,
      shininess: 130,
      side: THREE.DoubleSide,
    });
    const aspBevelMesh = new THREE.Mesh(buildBevelCuffGeometry(1.12, 2.6, 35), aspBevelMat);
    aspBevelMesh.visible = false;
    aspBevelMesh.renderOrder = 6;
    devicesGroup.add(aspBevelMesh);
    const bevelBasisMat = new THREE.Matrix4();
    const bevelAxisX = new THREE.Vector3();
    const bevelAxisY = new THREE.Vector3();
    const bevelAxisZ = new THREE.Vector3();

    const mcMat = new THREE.MeshPhongMaterial({
      color: DEVICE.microcatheter,
      emissive: shade(DEVICE.microcatheter, 0.6),
      emissiveIntensity: 0.38,
      toneMapped: false,
      shininess: 90,
    });
    const mcMesh = new THREE.Mesh(new THREE.BufferGeometry(), mcMat);
    mcMesh.renderOrder = 6;
    devicesGroup.add(mcMesh);

    const wireMat = new THREE.MeshPhongMaterial({
      color: DEVICE.wire,
      emissive: shade(DEVICE.wire, 0.7),
      emissiveIntensity: 0.55,
      toneMapped: false,
      shininess: 120,
    });
    const wireMesh = new THREE.Mesh(new THREE.BufferGeometry(), wireMat);
    wireMesh.renderOrder = 7;
    devicesGroup.add(wireMesh);

    const wireJTipMat = new THREE.MeshPhongMaterial({
      color: tint(DEVICE.wire, 0.2),
      emissive: shade(DEVICE.wire, 0.7),
      emissiveIntensity: 0.45,
      toneMapped: false,
      shininess: 145,
    });
    const wireJTipMesh = new THREE.Mesh(new THREE.BufferGeometry(), wireJTipMat);
    wireJTipMesh.renderOrder = 8;
    devicesGroup.add(wireJTipMesh);

    const wireJTipCapMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.28, 12, 10),
      wireJTipMat
    );
    wireJTipCapMesh.visible = false;
    wireJTipCapMesh.renderOrder = 8;
    devicesGroup.add(wireJTipCapMesh);

    const stentLineMat = new THREE.LineBasicMaterial({
      color: DEVICE.stent,
      transparent: true,
      opacity: 0.94,
    });
    const stentMesh = new THREE.LineSegments(new THREE.BufferGeometry(), stentLineMat);
    stentMesh.visible = false;
    stentMesh.renderOrder = 9;
    devicesGroup.add(stentMesh);

    // -------------------------------------------------------------------------
    // 7. Animated Blood-Flow / Contrast Particles Along Perfused Arteries
    // -------------------------------------------------------------------------
    const PARTICLE_COUNT = Math.min(200, Math.max(60, treeBuild.edgeList.length * 2));
    const particlePositions = new Float32Array(PARTICLE_COUNT * 3);
    const particleColors = new Float32Array(PARTICLE_COUNT * 3);
    const particleState = Array.from({ length: PARTICLE_COUNT }, (_, idx) => ({
      edgeIdx: idx % Math.max(1, treeBuild.edgeList.length),
      t: (idx * 0.37) % 1,
      speed: 0.55 + (idx % 7) * 0.08,
    }));

    const particleGeo = new THREE.BufferGeometry();
    particleGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(particlePositions, 3)
    );
    particleGeo.setAttribute(
      'color',
      new THREE.BufferAttribute(particleColors, 3)
    );
    const particleMat = new THREE.PointsMaterial({
      size: 1.35,
      vertexColors: true,
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const flowParticles = new THREE.Points(particleGeo, particleMat);
    flowParticles.renderOrder = 4;
    scene.add(flowParticles);

    // -------------------------------------------------------------------------
    // 7b. v2 Live Lagrangian GPU Particle Stream (RBC / Iodine Contrast / Micro-Emboli)
    // -------------------------------------------------------------------------
    // Per-kind display colors (RGB), world-space sprite size (mm) and luminous core strength
    const KIND_RGB = [
      0.80, 0.30, 0.36, // 0 RBC — sleek micro-streamline crimson
      0.86, 0.94, 1.0, // 1 Contrast — crisp luminous white-blue
      1.0, 0.52, 0.22, // 2 Embolus — glowing amber-red
    ];
    const KIND_SIZE = [0.58, 0.72, 1.55];
    const KIND_GLOW = [0.0, 0.30, 0.42];

    let liveCapacity = 0;
    const liveGeo = new THREE.BufferGeometry();
    const liveMat = new THREE.ShaderMaterial({
      uniforms: { uScale: { value: 400 } },
      vertexShader: PARTICLE_VERT,
      fragmentShader: PARTICLE_FRAG,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
    });
    const liveParticles = new THREE.Points(liveGeo, liveMat);
    liveParticles.frustumCulled = false;
    liveParticles.renderOrder = 4;
    liveParticles.visible = false;
    scene.add(liveParticles);

    // -------------------------------------------------------------------------
    // 7c. Tier 4 (#16): GPU 3D Clot-Face Micro-CFD Wake Shader (zero per-frame alloc)
    // -------------------------------------------------------------------------
    const wakePosArr = new Float32Array(MAX_MICRO_CFD_WAKE * 3);
    const wakeSpeedArr = new Float32Array(MAX_MICRO_CFD_WAKE);
    const wakeAlphaArr = new Float32Array(MAX_MICRO_CFD_WAKE);
    const wakePosAttr = new THREE.BufferAttribute(wakePosArr, 3);
    const wakeSpeedAttr = new THREE.BufferAttribute(wakeSpeedArr, 1);
    const wakeAlphaAttr = new THREE.BufferAttribute(wakeAlphaArr, 1);
    wakePosAttr.setUsage(THREE.DynamicDrawUsage);
    wakeSpeedAttr.setUsage(THREE.DynamicDrawUsage);
    wakeAlphaAttr.setUsage(THREE.DynamicDrawUsage);
    const microCfdGeo = new THREE.BufferGeometry();
    microCfdGeo.setAttribute('position', wakePosAttr);
    microCfdGeo.setAttribute('aSpeed', wakeSpeedAttr);
    microCfdGeo.setAttribute('aAlpha', wakeAlphaAttr);
    microCfdGeo.setDrawRange(0, 0);
    const microCfdMat = new THREE.ShaderMaterial({
      uniforms: { uPixelRatio: { value: renderer.getPixelRatio() } },
      vertexShader: MICRO_CFD_VERT,
      fragmentShader: MICRO_CFD_FRAG,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const microCfdPoints = new THREE.Points(microCfdGeo, microCfdMat);
    microCfdPoints.frustumCulled = false;
    microCfdPoints.renderOrder = 10;
    microCfdPoints.visible = false;
    scene.add(microCfdPoints);

    const ensureLiveCapacity = (needed: number) => {
      if (needed <= liveCapacity) return;
      let cap = Math.max(1024, liveCapacity);
      while (cap < needed) cap *= 2;
      liveCapacity = cap;
      const pos = new THREE.BufferAttribute(new Float32Array(cap * 3), 3);
      const col = new THREE.BufferAttribute(new Float32Array(cap * 4), 4);
      const size = new THREE.BufferAttribute(new Float32Array(cap), 1);
      const glow = new THREE.BufferAttribute(new Float32Array(cap), 1);
      pos.setUsage(THREE.DynamicDrawUsage);
      col.setUsage(THREE.DynamicDrawUsage);
      size.setUsage(THREE.DynamicDrawUsage);
      glow.setUsage(THREE.DynamicDrawUsage);
      // Release the old GPU buffers before attaching larger ones
      liveGeo.dispose();
      liveGeo.setAttribute('position', pos);
      liveGeo.setAttribute('aColor', col);
      liveGeo.setAttribute('aSize', size);
      liveGeo.setAttribute('aGlow', glow);
    };

    const updateParticleScale = (h: number) => {
      const pr = renderer.getPixelRatio();
      liveMat.uniforms.uScale.value =
        (h * pr) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
    };
    updateParticleScale(height);

    /** Copy simState.particles into the preallocated GPU buffers; returns true when drawn */
    const updateLiveParticles = (sim: SimulationState | undefined): boolean => {
      const buf = sim?.particles;
      if (!buf || !buf.data || !(buf.count > 0)) return false;
      const count = Math.min(Math.floor(buf.count), Math.floor(buf.data.length / 6));
      if (count <= 0) return false;
      ensureLiveCapacity(count);
      const pos = (liveGeo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
      const col = (liveGeo.getAttribute('aColor') as THREE.BufferAttribute).array as Float32Array;
      const size = (liveGeo.getAttribute('aSize') as THREE.BufferAttribute).array as Float32Array;
      const glow = (liveGeo.getAttribute('aGlow') as THREE.BufferAttribute).array as Float32Array;
      const d = buf.data;
      for (let i = 0, s = 0; i < count; i++, s += 6) {
        // LPS -> Three: (x, z, -y)
        pos[i * 3] = d[s];
        pos[i * 3 + 1] = d[s + 2];
        pos[i * 3 + 2] = -d[s + 1];
        const kRaw = d[s + 3];
        const kind = kRaw >= 1.5 ? 2 : kRaw >= 0.5 ? 1 : 0;
        const a = d[s + 4];
        const aClamped = a > 0 ? (a < 1 ? a : 1) : 0;
        col[i * 4] = KIND_RGB[kind * 3];
        col[i * 4 + 1] = KIND_RGB[kind * 3 + 1];
        col[i * 4 + 2] = KIND_RGB[kind * 3 + 2];
        col[i * 4 + 3] = kind === 0 ? aClamped * 0.58 : aClamped * 0.88;
        size[i] = KIND_SIZE[kind];
        glow[i] = KIND_GLOW[kind];
      }
      const names = ['position', 'aColor', 'aSize', 'aGlow'];
      for (let n = 0; n < names.length; n++) {
        const attr = liveGeo.getAttribute(names[n]) as THREE.BufferAttribute;
        attr.needsUpdate = true;
      }
      liveGeo.setDrawRange(0, count);
      return true;
    };

    // -------------------------------------------------------------------------
    // 7c. Dural Venous Sinuses (translucent, fade in during the venous DSA phase)
    // -------------------------------------------------------------------------
    const sinusMat = new THREE.MeshPhongMaterial({
      color: VESSEL.veins,
      emissive: VESSEL.veinsEmissive,
      emissiveIntensity: 0.6,
      shininess: 24,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    const sinusGroup = buildVenousSinusGroup(graph, sinusMat);
    sinusGroup.visible = false;
    scene.add(sinusGroup);
    const hasSinuses = sinusGroup.children.length > 0;
    let sinusOpacity = 0;

    // -------------------------------------------------------------------------
    // 8. Plane A & Plane B C-Arm X-Ray Frustum Indicators
    // -------------------------------------------------------------------------
    const frustumA = buildCArmFrustumGroup(CHROME.beamFrontal); // Frontal X-ray beam
    const frustumB = buildCArmFrustumGroup(CHROME.beamLateral); // Lateral X-ray beam
    frustumA.group.visible = false;
    frustumB.group.visible = false;
    scene.add(frustumA.group);
    scene.add(frustumB.group);

    // -------------------------------------------------------------------------
    // 9. Pointer Controls (Orbit / Pan / Zoom) + Raycast Node Picking
    // -------------------------------------------------------------------------
    const raycaster = new THREE.Raycaster();
    const pointerNDC = new THREE.Vector2();
    let dragMode: 'none' | 'orbit' | 'pan' = 'none';
    let downX = 0;
    let downY = 0;
    let lastX = 0;
    let lastY = 0;
    let movedPx = 0;

    const dom = renderer.domElement;

    const onPointerDown = (e: PointerEvent) => {
      dom.setPointerCapture(e.pointerId);
      downX = e.clientX;
      downY = e.clientY;
      lastX = e.clientX;
      lastY = e.clientY;
      movedPx = 0;
      dragMode = e.button === 2 || e.shiftKey ? 'pan' : 'orbit';
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = dom.getBoundingClientRect();

      if (dragMode !== 'none') {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        movedPx += Math.hypot(dx, dy);

        const o = orbitRef.current;
        if (dragMode === 'orbit') {
          o.desiredTheta -= dx * 0.0085;
          o.desiredPhi = clamp(o.desiredPhi - dy * 0.0085, 0.14, Math.PI - 0.14);
          if (movedPx >= 5 && viewSelectionRef.current !== 'free') setViewSelection('free');
        } else {
          const panScale = o.radius * 0.0014;
          const right = new THREE.Vector3();
          const up = new THREE.Vector3();
          camera.matrix.extractBasis(right, up, new THREE.Vector3());
          o.desiredTarget.addScaledVector(right, -dx * panScale);
          o.desiredTarget.addScaledVector(up, dy * panScale);
        }
        return;
      }

      // Hover raycasting only when node selection callback is enabled
      if (!onSelectNodeRef.current) {
        hoverRing.visible = false;
        return;
      }

      pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNDC, camera);
      const hits = raycaster.intersectObject(pickerMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        const nid = nodeIds[hits[0].instanceId];
        const node = graph.nodes[nid];
        if (node && nodeThreePos(nid, hoverRing.position)) {
          hoverRing.lookAt(camera.position);
          hoverRing.visible = true;
          setHoveredInfo({
            name: node.segmentName,
            diameterMm: +(node.radius * 2).toFixed(1),
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
          });
          dom.style.cursor = 'pointer';
          return;
        }
      }
      hoverRing.visible = false;
      setHoveredInfo(null);
      dom.style.cursor = 'grab';
    };

    const onPointerUp = (e: PointerEvent) => {
      const wasClick = movedPx < 5 && e.button === 0;
      dragMode = 'none';
      try {
        dom.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }

      if (wasClick && onSelectNodeRef.current) {
        const rect = dom.getBoundingClientRect();
        pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointerNDC, camera);
        const hits = raycaster.intersectObject(pickerMesh, false);
        if (hits.length > 0 && hits[0].instanceId !== undefined) {
          const nid = nodeIds[hits[0].instanceId];
          if (nid && graph.nodes[nid]) {
            onSelectNodeRef.current(nid);
          }
        }
      }
    };

    const onPointerLeave = () => {
      hoverRing.visible = false;
      setHoveredInfo(null);
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const o = orbitRef.current;
      const factor = e.deltaY > 0 ? 1.1 : 0.91;
      o.desiredRadius = clamp(o.desiredRadius * factor, o.minRadius, o.maxRadius);
    };

    const onContextMenu = (e: MouseEvent) => e.preventDefault();

    dom.addEventListener('pointerdown', onPointerDown);
    dom.addEventListener('pointermove', onPointerMove);
    dom.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('pointerleave', onPointerLeave);
    dom.addEventListener('wheel', onWheel, { passive: false });
    dom.addEventListener('contextmenu', onContextMenu);

    // ResizeObserver for crisp WebGL canvas resizing
    const ro = new ResizeObserver(() => {
      const w = Math.max(120, container.clientWidth);
      const h = Math.max(120, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      updateParticleScale(h);
    });
    ro.observe(container);

    // -------------------------------------------------------------------------
    // 10. Dirty-Checked Dynamic Device & Clot Update Loop (60 FPS)
    // -------------------------------------------------------------------------
    let lastBgcHash = '';
    let lastAspHash = '';
    let lastMcHash = '';
    let lastWireHash = '';
    let lastStentHash = '';
    let lastClotHash = '';
    let lastEmboliHash = '';
    let lastColorHash = '';
    let lastColorUpdateMs = 0;
    let cachedPreviewClotId = '';
    let cachedPreviewDownstream: Set<string> = new Set();
    let lastTime = performance.now();
    let rafId = 0;

    // Sample stride for fast contrast-change signature across the vascular tree
    const sampleNodeIds: string[] = [];
    const sampleStep = Math.max(1, Math.floor(graph.orderedNodeIds.length / 24));
    for (let i = 0; i < graph.orderedNodeIds.length; i += sampleStep) {
      sampleNodeIds.push(graph.orderedNodeIds[i]);
    }

    const tmpColor = new THREE.Color();
    const colorPerfused = new THREE.Color(VESSEL.flowing);
    const colorEca = new THREE.Color(VESSEL.flowingExternal);
    const colorHypo = new THREE.Color(VESSEL.blocked);
    const colorContrast = new THREE.Color(VESSEL.contrast);
    const colorThresholdGlow = new THREE.Color(VESSEL.detectionTint);
    // Wall-tension tint: amber (moderate traction) -> crimson (high strain), only above ~0.15
    const colorStrainAmber = new THREE.Color(VESSEL.stretched);
    const colorStrainCrimson = new THREE.Color(VESSEL.stretchedHigh);
    const tmpStrainColor = new THREE.Color();
    const STRAIN_ONSET = STRAIN_VISIBLE_FROM;
    // Preallocated per-node RGB buffer for smooth per-ring linear color interpolation across subdivided rings
    const nodeColorBuf = new Float32Array(Math.max(1, nodeCount) * 3);
    const nodeIsEca = new Uint8Array(Math.max(1, nodeCount));
    for (let i = 0; i < nodeCount; i++) {
      const terr = graph.nodes[nodeIds[i]]?.territory;
      nodeIsEca[i] = terr === 'right_eca' || terr === 'left_eca' ? 1 : 0;
    }

    const ptHash = (p: Vec3 | undefined): string =>
      p ? `${p.x.toFixed(1)},${p.y.toFixed(1)},${p.z.toFixed(1)}` : '';

    const swapGeometry = (
      mesh: THREE.Mesh | THREE.LineSegments,
      nextGeo: THREE.BufferGeometry | null
    ) => {
      if (mesh.geometry) mesh.geometry.dispose();
      if (nextGeo) {
        mesh.geometry = nextGeo;
        mesh.visible = true;
      } else {
        mesh.geometry = new THREE.BufferGeometry();
        mesh.visible = false;
      }
    };

    const animate = (nowMs: number) => {
      rafId = window.requestAnimationFrame(animate);
      const dt = Math.min(0.05, (nowMs - lastTime) * 0.001);
      lastTime = nowMs;

      // Smooth damped orbit camera
      const o = orbitRef.current;
      const damp = 1 - Math.exp(-12 * dt);
      o.theta += (o.desiredTheta - o.theta) * damp;
      o.phi += (o.desiredPhi - o.phi) * damp;
      o.radius += (o.desiredRadius - o.radius) * damp;
      o.target.lerp(o.desiredTarget, damp);

      camera.position.set(
        o.target.x + o.radius * Math.sin(o.phi) * Math.sin(o.theta),
        o.target.y + o.radius * Math.cos(o.phi),
        o.target.z + o.radius * Math.sin(o.phi) * Math.cos(o.theta)
      );
      camera.lookAt(o.target);

      const sim = simRef.current;

      // Adjust Fresnel glass interior/rim opacity depending on live Angio Suite vs Case Studio mode
      const targetIntAlpha = sim ? 0.19 : 0.52;
      const targetRimAlpha = sim ? 0.80 : 0.94;
      if (Math.abs(vesselMaterial.uniforms.uInteriorAlpha.value - targetIntAlpha) > 0.005) {
        vesselMaterial.uniforms.uInteriorAlpha.value = targetIntAlpha;
        vesselMaterial.uniforms.uRimAlpha.value = targetRimAlpha;
      }

      // -----------------------------------------------------------------------
      // Live Deformable Arteries + Dynamic Vasospasm Constriction + Wall Bulges
      // -----------------------------------------------------------------------
      const spasm = sim?.vasospasm;
      const hasSpasm = Boolean(
        spasm && spasm.active && spasm.severity > 0.02 && spasm.affectedNodeIds.length > 0
      );
      const spasmGeoKey = hasSpasm
        ? `${Math.round(spasm!.severity * 100)}|${spasm!.affectedNodeIds.length}|${spasm!.affectedNodeIds[0] ?? ''}`
        : '';
      const spasmChanged = spasmGeoKey !== lastSpasmGeoKey;
      if (spasmChanged) {
        lastSpasmGeoKey = spasmGeoKey;
        spasmRadiusMul.fill(1);
        if (hasSpasm) {
          const sev = clamp(spasm!.severity, 0, 0.92);
          const coreMul = Math.max(0.24, 1 - sev * 0.72);
          const nbrMul = Math.max(0.48, 1 - sev * 0.36);
          for (let k = 0; k < spasm!.affectedNodeIds.length; k++) {
            const nid = spasm!.affectedNodeIds[k];
            const idx = treeBuild.nodeIndex.get(nid);
            if (idx === undefined) continue;
            spasmRadiusMul[idx] = coreMul;
            const node = graph.nodes[nid];
            if (node?.parentId) {
              const pi = treeBuild.nodeIndex.get(node.parentId);
              if (pi !== undefined && spasmRadiusMul[pi] > nbrMul) spasmRadiusMul[pi] = nbrMul;
            }
            if (node?.childrenIds) {
              for (let c = 0; c < node.childrenIds.length; c++) {
                const ci = treeBuild.nodeIndex.get(node.childrenIds[c]);
                if (ci !== undefined && spasmRadiusMul[ci] > nbrMul) spasmRadiusMul[ci] = nbrMul;
              }
            }
          }
        }
      }

      const deform = sim?.deformation;
      const deformValid = Boolean(
        deform &&
          deform.positions &&
          deform.positions.length === nodeCount * 3 &&
          nodeCount > 0
      );
      const wallContacts = deform?.wallContacts;
      if (deform && deformValid) {
        const dp = deform.positions;
        const phase = Number.isFinite(deform.cardiacPhase) ? deform.cardiacPhase : 0;
        let sig =
          phase * 7919.0 +
          (Number.isFinite(deform.maxShiftMm) ? deform.maxShiftMm : 0) * 131.0 +
          (Number.isFinite(deform.maxWallBulgeMm) ? deform.maxWallBulgeMm! : 0) * 997.0;
        for (let i = 0; i < nodeCount; i += deformSampleStride) {
          const k = i * 3;
          sig += dp[k] * 1.13 + dp[k + 1] * 2.71 + dp[k + 2] * 3.37;
        }
        if (wallContacts && wallContacts.length > 0) {
          sig += wallContacts.length * 419.0;
          for (let k = 0; k < wallContacts.length; k++) {
            const wc = wallContacts[k];
            if (!wc) continue;
            sig +=
              (wc.position.x * 1.7 + wc.position.y * 2.3 + wc.position.z * 3.1) * 5.0 +
              wc.bulgeMm * 521.0 +
              wc.strain * 89.0;
          }
        }
        if (!Number.isFinite(sig)) sig = 0;
        if (spasmChanged || activeDeformSrc !== dp || Math.abs(sig - lastDeformSig) > 1e-4) {
          lastDeformSig = sig;
          activeDeformSrc = dp;
          const radiusScale = 1 + 0.045 * systolicPulse(phase);
          applyTreeDeformation(
            treeBuild,
            dp,
            radiusScale,
            hasSpasm ? spasmRadiusMul : null,
            wallContacts
          );
          updateCenterLines();
          deformEpoch++;
        }
      } else if (activeDeformSrc || spasmChanged || (wallContacts && wallContacts.length > 0)) {
        // Deformation disappeared or vasospasm/contacts changed on static rest-pose graph
        activeDeformSrc = null;
        lastDeformSig = NaN;
        applyTreeDeformation(
          treeBuild,
          treeBuild.restLps,
          1,
          hasSpasm ? spasmRadiusMul : null,
          wallContacts
        );
        updateCenterLines();
        updatePickerFrom(treeBuild.restLps);
        deformEpoch++;
        deformSlowEpoch = deformEpoch;
        lastPickerEpoch = deformSlowEpoch;
      }
      // Throttled (~12 Hz) epoch so clot/emboli/picker follow without per-frame rebuilds
      if (deformEpoch !== deformSlowEpoch && nowMs - lastDeformSlowMs > 80) {
        lastDeformSlowMs = nowMs;
        deformSlowEpoch = deformEpoch;
      }
      if (activeDeformSrc && deformSlowEpoch !== lastPickerEpoch) {
        lastPickerEpoch = deformSlowEpoch;
        updatePickerFrom(activeDeformSrc);
      }
      const strainArr =
        deformValid && deform?.wallStrain && deform.wallStrain.length === nodeCount
          ? deform.wallStrain
          : null;

      // -----------------------------------------------------------------------
      // Dirty-Checked Smooth Per-Ring Perfusion, Contrast, Strain & Vasospasm Color Update
      // -----------------------------------------------------------------------
      const previewClotId = clotNodeIdRef.current ?? clinicalCase.initialClotNodeId;
      const threshVal = thresholdRef.current;

      if (!sim && previewClotId !== cachedPreviewClotId) {
        cachedPreviewClotId = previewClotId;
        cachedPreviewDownstream = collectDownstreamSet(graph, previewClotId);
      }

      let colorHash = '';
      if (sim) {
        let concSum = 0;
        let flowSum = 0;
        for (let i = 0; i < sampleNodeIds.length; i++) {
          const id = sampleNodeIds[i];
          concSum += sim.contrast.nodeConcentration[id] ?? 0;
          flowSum += sim.contrast.nodeFlowFactor[id] ?? 1;
        }
        let strainSig = 0;
        if (strainArr) {
          for (let i = 0; i < nodeCount; i += deformSampleStride) {
            const sv = strainArr[i];
            if (sv > STRAIN_ONSET) strainSig += sv * (1 + (i % 5));
          }
        }
        colorHash = `sim|${sim.thrombus.status}|${sim.coaxial.bgcBalloonInflated ? 1 : 0}|${Math.round(
          sim.metrics.reperfusionPercent
        )}|${sim.thrombus.distalEmboliNodeIds.length}|${Math.round(concSum * 20)}|${Math.round(
          flowSum * 10
        )}|${strainArr ? Math.round(strainSig * 40) : 'ns'}|${spasmGeoKey}`;
      } else {
        colorHash = `studio|${previewClotId}|${threshVal ?? 'none'}`;
      }

      const colorChanged =
        colorHash !== lastColorHash && (!sim || nowMs - lastColorUpdateMs > 45 || lastColorHash === '');

      if (colorChanged) {
        lastColorHash = colorHash;
        lastColorUpdateMs = nowMs;
        const colAttr = treeBuild.geometry.getAttribute('aColor') as THREE.BufferAttribute;
        const colArr = colAttr.array as Float32Array;
        const threshTint =
          threshVal !== undefined ? clamp((450 - threshVal) / 350, 0, 0.32) : 0;

        // 1. Compute target RGB for each vascular graph node
        for (let idx = 0; idx < nodeCount; idx++) {
          const nid = nodeIds[idx];
          const baseArterial = nodeIsEca[idx] ? colorEca : colorPerfused;
          if (sim) {
            const flow = sim.contrast.nodeFlowFactor[nid] ?? 1;
            const conc = sim.contrast.nodeConcentration[nid] ?? 0;
            tmpColor.copy(colorHypo).lerp(baseArterial, clamp(flow, 0, 1));
            if (conc > 0.05) {
              tmpColor.lerp(colorContrast, clamp(conc * 0.85, 0, 0.85));
            }
            if (strainArr) {
              const sv = strainArr[idx];
              if (sv > STRAIN_ONSET) {
                const t = clamp((sv - STRAIN_ONSET) / 0.6, 0, 1);
                tmpStrainColor.copy(colorStrainAmber).lerp(colorStrainCrimson, t);
                tmpColor.lerp(tmpStrainColor, 0.18 + 0.4 * t);
              }
            }
            if (hasSpasm && spasmRadiusMul[idx] < 0.96) {
              const spAmt = clamp((1 - spasmRadiusMul[idx]) / 0.5, 0, 1);
              tmpColor.lerp(colorSpasmAmber, 0.38 + 0.36 * spAmt);
            }
          } else {
            const isOccluded = cachedPreviewDownstream.has(nid);
            tmpColor.copy(isOccluded ? colorHypo : baseArterial);
            if (!isOccluded && threshTint > 0.02) {
              tmpColor.lerp(colorThresholdGlow, threshTint);
            }
          }
          const k3 = idx * 3;
          nodeColorBuf[k3] = tmpColor.r;
          nodeColorBuf[k3 + 1] = tmpColor.g;
          nodeColorBuf[k3 + 2] = tmpColor.b;
        }

        // 2. Smoothly interpolate per-ring RGB across all subdivided rings & terminal caps
        const c1Arr = treeBuild.ringCtrl1;
        const c2Arr = treeBuild.ringCtrl2;
        const tArr = treeBuild.ringT;
        const rBaseArr = treeBuild.ringBaseVert;
        for (let r = 0; r < treeBuild.totalRings; r++) {
          const a3 = c1Arr[r] * 3;
          const b3 = c2Arr[r] * 3;
          const t = tArr[r];
          const omt = 1 - t;
          const cr = nodeColorBuf[a3] * omt + nodeColorBuf[b3] * t;
          const cg = nodeColorBuf[a3 + 1] * omt + nodeColorBuf[b3 + 1] * t;
          const cb = nodeColorBuf[a3 + 2] * omt + nodeColorBuf[b3 + 2] * t;
          let v3 = rBaseArr[r] * 3;
          for (let s = 0; s < TREE_RADIAL_SEGS; s++) {
            colArr[v3] = cr;
            colArr[v3 + 1] = cg;
            colArr[v3 + 2] = cb;
            v3 += 3;
          }
        }
        const capVertCount = CAP_LAT_RINGS * TREE_RADIAL_SEGS + 1;
        for (let ci = 0; ci < treeBuild.chains.length; ci++) {
          const ch = treeBuild.chains[ci];
          if (ch.tipCapBaseVert >= 0) {
            const src3 = rBaseArr[ch.ringStart + ch.ringCount - 1] * 3;
            const cr = colArr[src3];
            const cg = colArr[src3 + 1];
            const cb = colArr[src3 + 2];
            let v3 = ch.tipCapBaseVert * 3;
            for (let q = 0; q < capVertCount; q++) {
              colArr[v3] = cr;
              colArr[v3 + 1] = cg;
              colArr[v3 + 2] = cb;
              v3 += 3;
            }
          }
          if (ch.rootCapBaseVert >= 0) {
            const src3 = rBaseArr[ch.ringStart] * 3;
            const cr = colArr[src3];
            const cg = colArr[src3 + 1];
            const cb = colArr[src3 + 2];
            let v3 = ch.rootCapBaseVert * 3;
            for (let q = 0; q < capVertCount; q++) {
              colArr[v3] = cr;
              colArr[v3 + 1] = cg;
              colArr[v3 + 2] = cb;
              v3 += 3;
            }
          }
        }
        colAttr.needsUpdate = true;
      }

      // -----------------------------------------------------------------------
      // v8: 3D Pulsing Crimson SAH Extravasation Cloud at Perforation Site
      // -----------------------------------------------------------------------
      const perf = sim?.perforation;
      if (perf && perf.position && (perf.active || perf.extravasationMl > 0.15)) {
        lpsToThree(perf.position, sahCloudGroup.position);
        const phase = deform && Number.isFinite(deform.cardiacPhase) ? deform.cardiacPhase : (nowMs * 0.0012) % 1;
        const beat = perf.sealed ? 0 : systolicPulse(phase);
        const radiusMm = clamp(2.2 + perf.extravasationMl * 1.45, 2.2, 13.5) * (1 + 0.16 * beat);
        sahCloudGroup.scale.setScalar(radiusMm);
        sahCoreMat.opacity = perf.sealed ? 0.28 : 0.5 + 0.2 * beat;
        sahHaloMat.opacity = perf.sealed ? 0.12 : 0.2 + 0.12 * beat;
        sahCloudGroup.visible = true;
      } else {
        sahCloudGroup.visible = false;
      }

      const previewDownstream = sim ? null : cachedPreviewDownstream;

      // -----------------------------------------------------------------------
      // Update 3D Thrombus Mesh & Emboli
      // -----------------------------------------------------------------------
      const pulse = 1 + 0.09 * Math.sin(nowMs * 0.0055);
      clotMat.emissiveIntensity = 0.35 + 0.28 * (0.5 + 0.5 * Math.sin(nowMs * 0.0055));

      if (sim) {
        const clot = sim.thrombus;
        if (clot.status === 'extracted') {
          clotGroup.visible = false;
        } else {
          clotGroup.visible = true;
          const clotHash =
            clot.status === 'retrieving' || clot.status === 'engaged'
              ? `drag|${clot.currentPosition.x.toFixed(1)},${clot.currentPosition.y.toFixed(1)},${clot.currentPosition.z.toFixed(1)}|${clot.extractionProgress.toFixed(2)}`
              : `static|${clot.anchorNodeId}|${clot.coveredNodeIds.length}|${
                  activeDeformSrc ? deformSlowEpoch : 0
                }`;

          if (clotHash !== lastClotHash) {
            lastClotHash = clotHash;
            if (clot.status === 'retrieving' || clot.status === 'engaged') {
              const p3 = lpsToThree(clot.currentPosition);
              const shrink = clamp(1 - clot.extractionProgress * 0.45, 0.45, 1);
              clotMesh.position.copy(p3);
              clotMesh.scale.set(1.1 * shrink, 1.35 * shrink, 1.1 * shrink);
              clotHalo.position.copy(p3);
              swapGeometry(clotMesh, new THREE.SphereGeometry(2.3, 16, 12));
            } else {
              const pts = clot.coveredNodeIds
                .map((id) => nodeLps(id))
                .filter((p): p is Vec3 => Boolean(p));
              const anchorNode = graph.nodes[clot.anchorNodeId];
              const rad = Math.max(1.8, (anchorNode?.radius ?? 1.5) * 1.28);
              if (pts.length >= 2) {
                clotMesh.position.set(0, 0, 0);
                clotMesh.scale.set(1, 1, 1);
                swapGeometry(clotMesh, buildRoundedClotTubeGeometry(pts, rad, 16));
                const mid = pts[Math.floor(pts.length / 2)];
                lpsToThree(mid, clotHalo.position);
              } else if (anchorNode) {
                nodeThreePos(anchorNode.id, clotMesh.position);
                clotMesh.scale.set(1, 1, 1);
                swapGeometry(clotMesh, new THREE.SphereGeometry(rad * 1.3, 16, 12));
                clotHalo.position.copy(clotMesh.position);
              }
            }
          }
          clotHalo.scale.setScalar(pulse);
        }

        // Distal emboli
        const embHash = `${clot.distalEmboliNodeIds.join(',')}|${
          activeDeformSrc ? deformSlowEpoch : 0
        }`;
        if (embHash !== lastEmboliHash) {
          lastEmboliHash = embHash;
          while (emboliGroup.children.length > 0) {
            emboliGroup.remove(emboliGroup.children[0]);
          }
          for (const eid of clot.distalEmboliNodeIds) {
            const n = graph.nodes[eid];
            if (!n) continue;
            const m = new THREE.Mesh(emboliSphereGeo, emboliMat);
            nodeThreePos(eid, m.position);
            emboliGroup.add(m);
          }
        }
      } else {
        // Case Studio mode: render clot along clotNodeId + clotLengthMm
        const cid = clotNodeIdRef.current ?? clinicalCase.initialClotNodeId;
        const cLen = clotLengthRef.current ?? clinicalCase.initialClotLengthMm;
        const clotHash = `studio|${cid}|${cLen}`;
        clotGroup.visible = Boolean(cid && graph.nodes[cid]);
        if (clotHash !== lastClotHash && cid && graph.nodes[cid]) {
          lastClotHash = clotHash;
          const spanNodes = collectClotSpanNodes(graph, cid, cLen);
          const pts = spanNodes.map((n) => n.position);
          const rad = Math.max(1.8, (graph.nodes[cid]?.radius ?? 1.5) * 1.32);
          if (pts.length >= 2) {
            clotMesh.position.set(0, 0, 0);
            clotMesh.scale.set(1, 1, 1);
            swapGeometry(clotMesh, buildRoundedClotTubeGeometry(pts, rad, 16));
            lpsToThree(pts[Math.floor(pts.length / 2)], clotHalo.position);
          } else {
            lpsToThree(graph.nodes[cid].position, clotMesh.position);
            clotMesh.scale.set(1, 1, 1);
            swapGeometry(clotMesh, new THREE.SphereGeometry(rad * 1.35, 16, 12));
            clotHalo.position.copy(clotMesh.position);
          }
        }
        clotHalo.scale.setScalar(pulse);
      }

      // -----------------------------------------------------------------------
      // Update Live 3D Coaxial Devices (when simState is provided)
      // -----------------------------------------------------------------------
      if (sim) {
        devicesGroup.visible = true;
        const {
          devices,
          bgcBalloonInflated,
          aspirationPumpOn,
          stentrieverDeployed,
        } = sim.coaxial;

        // 1. BGC + Balloon
        const bgc = devices.bgc;
        const bgcHash =
          bgc && bgc.inserted
            ? `${bgc.insertionMm.toFixed(1)}|${bgc.curvePoints.length}|${ptHash(bgc.tipPosition)}|${bgcBalloonInflated}`
            : 'off';
        if (bgcHash !== lastBgcHash) {
          lastBgcHash = bgcHash;
          if (bgc && bgc.inserted && bgc.curvePoints.length >= 2) {
            swapGeometry(
              bgcMesh,
              buildDeviceTubeGeometry(
                bgc.curvePoints.map((c) => c.position),
                Math.max(1.15, bgc.outerDiameterMm * 0.45),
                12
              )
            );
            if (bgcBalloonInflated) {
              const idx = Math.max(0, bgc.curvePoints.length - 3);
              lpsToThree(bgc.curvePoints[idx].position, bgcBalloonMesh.position);
              bgcBalloonMesh.visible = true;
            } else {
              bgcBalloonMesh.visible = false;
            }
          } else {
            swapGeometry(bgcMesh, null);
            bgcBalloonMesh.visible = false;
          }
        }

        // 2. Aspiration Catheter + Suction Indicator
        const asp = devices.aspiration;
        const aspHash =
          asp && asp.inserted
            ? `${asp.insertionMm.toFixed(1)}|${asp.curvePoints.length}|${ptHash(asp.tipPosition)}`
            : 'off';
        if (aspHash !== lastAspHash) {
          lastAspHash = aspHash;
          if (asp && asp.inserted && asp.curvePoints.length >= 2) {
            swapGeometry(
              aspMesh,
              buildDeviceTubeGeometry(
                asp.curvePoints.map((c) => c.position),
                Math.max(0.85, asp.outerDiameterMm * 0.44),
                12
              )
            );
          } else {
            swapGeometry(aspMesh, null);
          }
        }
        if (asp && asp.inserted && asp.curvePoints.length >= 2) {
          const cp = asp.curvePoints;
          const tip = cp[cp.length - 1].position;
          const prev = cp[cp.length - 2].position;
          const tLps = normalize3({
            x: tip.x - prev.x,
            y: tip.y - prev.y,
            z: tip.z - prev.z,
          });
          const refVec: Vec3 =
            Math.abs(tLps.y) < 0.88 ? { x: 0, y: -1, z: 0 } : { x: 1, y: 0, z: 0 };
          const n1 = normalize3(cross3(refVec, tLps));
          const n2 = normalize3(cross3(tLps, n1));
          const rad = (asp.torqueDeg * Math.PI) / 180;
          const bDir: Vec3 = {
            x: n1.x * Math.cos(rad) + n2.x * Math.sin(rad),
            y: n1.y * Math.cos(rad) + n2.y * Math.sin(rad),
            z: n1.z * Math.cos(rad) + n2.z * Math.sin(rad),
          };
          const bPerp = normalize3(cross3(tLps, bDir));
          // LPS -> Three (x, z, -y) basis: +Y = catheter axis, +X = 35° bevel leading edge
          bevelAxisX.set(bDir.x, bDir.z, -bDir.y).normalize();
          bevelAxisY.set(tLps.x, tLps.z, -tLps.y).normalize();
          bevelAxisZ.set(bPerp.x, bPerp.z, -bPerp.y).normalize();
          bevelBasisMat.makeBasis(bevelAxisX, bevelAxisY, bevelAxisZ);
          lpsToThree(tip, aspBevelMesh.position);
          aspBevelMesh.quaternion.setFromRotationMatrix(bevelBasisMat);
          aspBevelMesh.visible = true;
        } else {
          aspBevelMesh.visible = false;
        }
        if (asp && asp.inserted && aspirationPumpOn) {
          lpsToThree(asp.tipPosition, aspSuctionRing.position);
          aspSuctionRing.lookAt(camera.position);
          const sScale = 0.75 + 0.5 * ((nowMs * 0.004) % 1);
          aspSuctionRing.scale.setScalar(1.4 - sScale * 0.55);
          aspSuctionRing.visible = true;
        } else {
          aspSuctionRing.visible = false;
        }

        // 3. Microcatheter
        const mc = devices.microcatheter;
        const mcHash =
          mc && mc.inserted
            ? `${mc.insertionMm.toFixed(1)}|${mc.curvePoints.length}|${ptHash(mc.tipPosition)}`
            : 'off';
        if (mcHash !== lastMcHash) {
          lastMcHash = mcHash;
          if (mc && mc.inserted && mc.curvePoints.length >= 2) {
            swapGeometry(
              mcMesh,
              buildDeviceTubeGeometry(
                mc.curvePoints.map((c) => c.position),
                Math.max(0.55, mc.outerDiameterMm * 0.52),
                12
              )
            );
          } else {
            swapGeometry(mcMesh, null);
          }
        }

        // 4. Microwire + Unified Lumen-Safe Tapered 3D Torqued J-Tip + Atraumatic Ball Cap
        const wire = devices.microwire;
        const jTipLast =
          wire?.jTipPoints && wire.jTipPoints.length > 0
            ? wire.jTipPoints[wire.jTipPoints.length - 1]
            : undefined;
        const wireHash =
          wire && wire.inserted
            ? `${wire.insertionMm.toFixed(1)}|${wire.torqueDeg.toFixed(1)}|${(
                wire.distalTorqueDeg ?? wire.torqueDeg
              ).toFixed(1)}|${(wire.jTipWallContact ?? 0).toFixed(2)}|${wire.curvePoints.length}|${
                wire.jTipPoints?.length ?? 0
              }|${ptHash(wire.tipPosition)}|${ptHash(jTipLast)}`
            : 'off';
        if (wireHash !== lastWireHash) {
          lastWireHash = wireHash;
          if (wire && wire.inserted && wire.curvePoints.length >= 2) {
            let jPts: Vec3[];
            if (wire.jTipPoints && wire.jTipPoints.length >= 2) {
              jPts = wire.jTipPoints;
            } else {
              // Tight lumen-clamped fallback when physics jTipPoints are absent
              const cp = wire.curvePoints;
              const tip = cp[cp.length - 1].position;
              const prev = cp[cp.length - 2].position;
              const t = normalize3({
                x: tip.x - prev.x,
                y: tip.y - prev.y,
                z: tip.z - prev.z,
              });
              const refVec: Vec3 =
                Math.abs(t.y) < 0.88 ? { x: 0, y: -1, z: 0 } : { x: 1, y: 0, z: 0 };
              const n1 = normalize3(cross3(refVec, t));
              const n2 = normalize3(cross3(t, n1));
              const rad = ((wire.distalTorqueDeg ?? wire.torqueDeg) * Math.PI) / 180;
              const bendDir: Vec3 = {
                x: n1.x * Math.cos(rad) + n2.x * Math.sin(rad),
                y: n1.y * Math.cos(rad) + n2.y * Math.sin(rad),
                z: n1.z * Math.cos(rad) + n2.z * Math.sin(rad),
              };
              const tipLumenR = Math.max(0.55, graph.nodes[wire.tipNodeId]?.radius ?? 1.4);
              const maxLat = Math.min(1.05, tipLumenR * 0.65);
              jPts = [];
              for (let k = 0; k <= 6; k++) {
                const u = k / 6;
                const fwd = 2.8 * (u - 0.14 * u * u * u);
                const lat = maxLat * u * u;
                jPts.push({
                  x: tip.x + t.x * fwd + bendDir.x * lat,
                  y: tip.y + t.y * fwd + bendDir.y * lat,
                  z: tip.z + t.z * fwd + bendDir.z * lat,
                });
              }
            }
            // Single seamless welded wire + tapered J-tip tube (ZERO seam/V-notch at 10x macro zoom!)
            swapGeometry(
              wireMesh,
              buildContinuousWireGeometry(
                wire.curvePoints.map((c) => c.position),
                jPts,
                0.35,
                0.23,
                12
              )
            );
            swapGeometry(wireJTipMesh, null);
            const tipEnd = jPts[jPts.length - 1];
            if (tipEnd && Number.isFinite(tipEnd.x)) {
              lpsToThree(tipEnd, wireJTipCapMesh.position);
              wireJTipCapMesh.visible = true;
            } else {
              wireJTipCapMesh.visible = false;
            }
          } else {
            swapGeometry(wireMesh, null);
            swapGeometry(wireJTipMesh, null);
            wireJTipCapMesh.visible = false;
          }
        }

        // 5. Stentriever Metallic Diamond-Cell Mesh (flares ×1.18 radially under active Push-and-Fluff)
        const stent = devices.stentriever;
        const stentPushFluff = Boolean(sim.coaxial.stentPushFluff);
        const stentHash =
          stent && stent.inserted && stentrieverDeployed > 0.04
            ? `${stent.insertionMm.toFixed(1)}|${stentrieverDeployed.toFixed(2)}|${
                stentPushFluff ? 1 : 0
              }|${stent.curvePoints.length}|${ptHash(stent.tipPosition)}`
            : 'off';
        if (stentHash !== lastStentHash) {
          lastStentHash = stentHash;
          if (
            stent &&
            stent.inserted &&
            stentrieverDeployed > 0.04 &&
            stent.curvePoints.length >= 2
          ) {
            swapGeometry(
              stentMesh,
              buildStentrieverMeshGeometry(stent.curvePoints, stentrieverDeployed, stentPushFluff)
            );
          } else {
            swapGeometry(stentMesh, null);
          }
        }
      } else {
        devicesGroup.visible = false;
      }

      // -----------------------------------------------------------------------
      // v2 Live GPU Particle Stream (gated by the `showFlow` prop)
      // -----------------------------------------------------------------------
      const flowEnabled = showFlowRef.current;
      const liveDrawn = flowEnabled ? updateLiveParticles(sim) : false;
      liveParticles.visible = flowEnabled && liveDrawn;
      flowParticles.visible = flowEnabled && !liveDrawn;

      // -----------------------------------------------------------------------
      // Tier 4 (#16): GPU 3D Clot-Face Micro-CFD Wake Tracers
      // -----------------------------------------------------------------------
      const cfd = sim?.microCfd;
      if (cfd && cfd.active && cfd.wakeData && cfd.wakeCount > 0) {
        const wCount = Math.min(
          MAX_MICRO_CFD_WAKE,
          Math.floor(cfd.wakeCount),
          Math.floor(cfd.wakeData.length / 7)
        );
        const wd = cfd.wakeData;
        for (let i = 0, s = 0; i < wCount; i++, s += 7) {
          // LPS -> Three (x, z, -y)
          wakePosArr[i * 3] = wd[s];
          wakePosArr[i * 3 + 1] = wd[s + 2];
          wakePosArr[i * 3 + 2] = -wd[s + 1];
          const spd = clamp(wd[s + 6], 0, 1);
          wakeSpeedArr[i] = spd;
          wakeAlphaArr[i] = 0.45 + 0.55 * spd;
        }
        wakePosAttr.needsUpdate = true;
        wakeSpeedAttr.needsUpdate = true;
        wakeAlphaAttr.needsUpdate = true;
        microCfdGeo.setDrawRange(0, wCount);
        microCfdMat.uniforms.uPixelRatio.value = renderer.getPixelRatio();
        microCfdPoints.visible = wCount > 0;
      } else {
        microCfdPoints.visible = false;
      }

      // -----------------------------------------------------------------------
      // Venous Sinus Fade (gated strictly to late capillary/venous DSA t >= 3.4s; hidden in Case Studio)
      // -----------------------------------------------------------------------
      if (hasSinuses) {
        let venousTarget = 0;
        const vp = sim?.contrast?.venousPhaseByTerritory;
        const dsaSec = sim?.contrast?.dsaElapsedSec ?? 0;
        if (sim && vp && dsaSec >= 3.4) {
          let maxV = 0;
          for (const key in vp) {
            const val = vp[key as keyof typeof vp];
            if (Number.isFinite(val) && val > maxV) maxV = val;
          }
          const ramp = clamp((dsaSec - 3.4) / 1.4, 0, 1);
          venousTarget = clamp(maxV * ramp, 0, 1) * 0.26;
        }
        sinusOpacity += (venousTarget - sinusOpacity) * (1 - Math.exp(-5 * dt));
        if (!sim) sinusOpacity = 0;
        const sinusVisible = sinusOpacity > 0.004;
        sinusGroup.visible = sinusVisible;
        if (sinusVisible) sinusMat.opacity = sinusOpacity;
      }

      // -----------------------------------------------------------------------
      // Update Animated Blood-Flow & Contrast Tracer Particles (synthetic fallback)
      // -----------------------------------------------------------------------
      if (flowEnabled && !liveDrawn && treeBuild.edgeList.length > 0) {
        const pPos = particleGeo.getAttribute('position') as THREE.BufferAttribute;
        const pCol = particleGeo.getAttribute('color') as THREE.BufferAttribute;
        for (let i = 0; i < particleState.length; i++) {
          const ps = particleState[i];
          const edge = treeBuild.edgeList[ps.edgeIdx];
          const flow = sim
            ? sim.contrast.nodeFlowFactor[edge.childId] ?? 1
            : previewDownstream?.has(edge.childId)
            ? 0.04
            : 1;
          const conc = sim ? sim.contrast.nodeConcentration[edge.childId] ?? 0 : 0;

          ps.t += dt * ps.speed * (0.08 + flow * 1.45);
          if (ps.t >= 1) {
            ps.t -= 1;
            ps.edgeIdx = (ps.edgeIdx + 17) % treeBuild.edgeList.length;
          }

          const curEdge = treeBuild.edgeList[ps.edgeIdx];
          const px = curEdge.a.x + (curEdge.b.x - curEdge.a.x) * ps.t;
          const py = curEdge.a.y + (curEdge.b.y - curEdge.a.y) * ps.t;
          const pz = curEdge.a.z + (curEdge.b.z - curEdge.a.z) * ps.t;
          pPos.setXYZ(i, px, py, pz);

          if (conc > 0.12) {
            pCol.setXYZ(i, 0.25, 0.9, 1.0);
          } else if (flow < 0.3) {
            pCol.setXYZ(i, 0.22, 0.35, 0.55);
          } else {
            pCol.setXYZ(i, 1.0, 0.45, 0.55);
          }
        }
        pPos.needsUpdate = true;
        pCol.needsUpdate = true;
      }

      // -----------------------------------------------------------------------
      // Update Plane A & Plane B C-Arm X-Ray Frustum Indicators
      // -----------------------------------------------------------------------
      const showRays = Boolean(showRaysRef.current && sim);
      frustumA.group.visible = showRays;
      frustumB.group.visible = showRays;
      if (showRays && sim) {
        frustumA.updateFromAngles(sim.planeA);
        frustumB.updateFromAngles(sim.planeB);
      }

      renderer.render(scene, camera);
    };

    rafId = window.requestAnimationFrame(animate);

    // Full WebGL Cleanup on Unmount or Case Change
    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      dom.removeEventListener('pointerdown', onPointerDown);
      dom.removeEventListener('pointermove', onPointerMove);
      dom.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('pointerleave', onPointerLeave);
      dom.removeEventListener('wheel', onWheel);
      dom.removeEventListener('contextmenu', onContextMenu);

      emboliSphereGeo.dispose();
      emboliMat.dispose();
      disposeObject3D(scene);
      renderer.dispose();
      if (dom.parentElement === container) {
        container.removeChild(dom);
      }
    };
  }, [clinicalCase.id, clinicalCase.graph]);

  // Legend entries beyond the three basics appear only while the thing they explain is on screen.
  const deformation = simState?.deformation;
  // "Stretched wall" means the amber is plainly visible: a device is tenting the wall right now, or
  // a real length of artery is tinted. The few nodes the parked guide catheter always straightens
  // in the aortic arch do not count, or the entry would sit in the legend from the first second.
  let wallIsStretched = false;
  if (deformation) {
    wallIsStretched = Boolean(deformation.wallContacts?.some((c) => c && c.strain > 0.25));
    const strain = deformation.wallStrain;
    if (!wallIsStretched && strain) {
      const needed = Math.max(16, Math.round(strain.length * 0.02));
      let tinted = 0;
      for (let i = 0; i < strain.length && tinted < needed; i++) {
        if (strain[i] > STRAIN_VISIBLE_FROM) tinted++;
      }
      wallIsStretched = tinted >= needed;
    }
  }
  const inSpasm = Boolean(simState?.vasospasm?.active && simState.vasospasm.severity > 0.02);
  const contrastInVessels = Boolean(
    simState && (simState.contrast.injecting || simState.contrast.dsaActive)
  );
  const veinsShowing = Boolean(
    simState &&
      clinicalCase.graph.venousSinuses?.length &&
      simState.contrast.dsaActive &&
      simState.contrast.dsaElapsedSec >= 3.4
  );
  const fragmentsLoose = Boolean(simState && simState.thrombus.distalEmboliNodeIds.length > 0);
  const bleeding = Boolean(
    simState?.perforation?.position &&
      (simState.perforation.active || simState.perforation.extravasationMl > 0.15)
  );

  const pickerMode = Boolean(onSelectVesselNode);
  // The top row holds the label (left) and the view presets (right). The picker hint sits between
  // them when there is room and drops to its own row when the tile is narrow.
  const hintFitsTopRow = tileSize.w >= 620;
  const tooltipBelowCursor = hoveredInfo ? hoveredInfo.y < 56 : false;
  const tooltipSlide = hoveredInfo && tileSize.w > 0 ? clamp(hoveredInfo.x / tileSize.w, 0, 1) : 0;

  const legend: Array<{ label: string; title: string; swatch: string; ring?: boolean }> = [
    {
      label: 'Flowing',
      title: 'Blood is flowing through these arteries (perfused)',
      swatch: vesselSwatch(VESSEL.flowing),
    },
    {
      label: 'Blocked',
      title: 'No blood is reaching these arteries beyond the clot (ischaemic territory)',
      swatch: vesselSwatch(VESSEL.blocked),
    },
    {
      label: 'Clot',
      title: 'The blood clot (thrombus)',
      swatch: glowSwatch(VESSEL.clot, VESSEL.clotGlow, 0.75),
      ring: true,
    },
  ];
  if (wallIsStretched) {
    legend.push({
      label: 'Stretched wall',
      title: 'A device is pushing on or straightening the artery wall here (wall strain)',
      swatch: vesselSwatch(VESSEL.stretched),
    });
  }
  if (inSpasm && !wallIsStretched) {
    legend.push({
      label: 'Spasm',
      title: 'The artery has clamped down around the device (vasospasm)',
      swatch: vesselSwatch(VESSEL.stretched),
    });
  }
  if (bleeding) {
    legend.push({
      label: 'Bleeding',
      title: 'Blood is leaking out of the artery (perforation, subarachnoid haemorrhage)',
      swatch: materialSwatch(VESSEL.bleed),
    });
  }
  if (fragmentsLoose) {
    legend.push({
      label: 'Loose fragments',
      title: 'Pieces of clot that broke off and travelled further up (distal emboli)',
      swatch: materialSwatch(VESSEL.fragments),
    });
  }
  if (contrastInVessels) {
    legend.push({
      label: 'Contrast',
      title: 'X-ray dye travelling through the arteries',
      swatch: vesselSwatch(VESSEL.contrast),
    });
  }
  if (veinsShowing) {
    legend.push({
      label: 'Veins',
      title: 'Large veins draining the brain (dural venous sinuses), seen late in the angiogram',
      swatch: materialSwatch(VESSEL.veins),
    });
  }

  return (
    <div
      ref={containerRef}
      className={cx(
        'relative h-full w-full min-h-[200px] select-none overflow-hidden rounded-panel bg-well',
        className
      )}
    >
      {/* Top-left: what this monitor is. A plain label on the same quiet plate the X-ray monitors use. */}
      <div className={cx('nv-hud absolute left-2 top-2 z-10 text-ink-1', PLATE)}>3D view</div>

      {/* Top-right: camera presets and reset (the canvas owns the pointer listeners, so these are safe on top) */}
      <div className="absolute right-2 top-2 z-10 flex items-center gap-1">
        <Segmented<ViewSelection>
          size="sm"
          ariaLabel="Viewing direction"
          value={viewSelection}
          options={QUICK_VIEW_OPTIONS}
          onChange={handleQuickView}
          className="!bg-surface-1/90 [&>button]:!h-7"
        />
        <IconButton
          label="Reset the 3D view"
          size="sm"
          onClick={handleResetView}
          className="!h-8 !w-8 !bg-surface-1/90 hover:!bg-surface-2 hover:!text-ink-1"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </IconButton>
      </div>

      {/* Picker mode: say what a click does */}
      {pickerMode && (
        <div
          className={cx(
            'pointer-events-none absolute inset-x-0 z-10 mx-auto flex h-7 w-fit items-center whitespace-nowrap rounded-full bg-surface-1/90 px-3 text-12 text-ink-1',
            hintFitsTopRow ? 'top-2' : 'top-12'
          )}
        >
          Click an artery to place the clot
        </div>
      )}

      {/* Picker mode: which artery is under the cursor. Slides with the cursor so it never leaves the tile. */}
      {hoveredInfo && (
        <div
          style={{
            left: hoveredInfo.x,
            top: tooltipBelowCursor ? hoveredInfo.y + 20 : hoveredInfo.y - 12,
            transform: `translate(${-tooltipSlide * 100}%, ${tooltipBelowCursor ? '0' : '-100%'})`,
          }}
          className="nv-popover pointer-events-none absolute z-20 w-max max-w-[calc(100%-16px)] px-2.5 py-1.5 text-12 text-ink-2"
        >
          <span className="font-medium text-ink-1">{hoveredInfo.name}</span>
          {' · '}
          {hoveredInfo.diameterMm.toFixed(1)} mm wide · click to place the clot
        </div>
      )}

      {/* Bottom: colour legend (left) and how to move the camera (right). Wraps upward in narrow tiles. */}
      <div className="pointer-events-none absolute inset-x-2 bottom-2 z-10 flex flex-wrap-reverse items-end justify-between gap-x-4 gap-y-1">
        <ul
          className={cx('m-0 flex list-none flex-wrap items-center gap-x-3 gap-y-1 text-12 text-ink-2', PLATE)}
        >
          {legend.map((item) => (
            <li
              key={item.label}
              title={item.title}
              className="pointer-events-auto inline-flex cursor-default items-center gap-1.5 whitespace-nowrap"
            >
              <span
                aria-hidden="true"
                className={cx('h-2 w-2 rounded-full', item.ring && 'ring-1 ring-danger/70')}
                style={{ backgroundColor: item.swatch }}
              />
              {item.label}
            </li>
          ))}
        </ul>
        <div className={cx('ml-auto whitespace-nowrap text-12 text-ink-3', PLATE)}>
          Drag to rotate · scroll to zoom
        </div>
      </div>
    </div>
  );
};
