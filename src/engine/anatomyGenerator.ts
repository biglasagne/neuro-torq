import type {
  CArmAngles,
  ClinicalCase,
  ImagingModality,
  MedicalVolume,
  ThrombusFirmness,
  VascularGraph,
  VenousSinusPath,
  Vec3,
  VesselNode,
  VesselTerritory,
} from '../types/simulation';

export type BuiltInCaseKey = 'rm1' | 'lm2_tortuous' | 'basilar_top' | 'carotid_t';

// ---------------------------------------------------------------------------
// 3D Vector & Catmull-Rom Spline Utilities
// ---------------------------------------------------------------------------

function add3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function scale3(a: Vec3, s: number): Vec3 {
  return { x: a.x * s, y: a.y * s, z: a.z * s };
}

function len3(a: Vec3): number {
  return Math.hypot(a.x, a.y, a.z);
}

function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function norm3(a: Vec3): Vec3 {
  const l = len3(a);
  if (l < 1e-6) return { x: 0, y: 0, z: 1 };
  return { x: a.x / l, y: a.y / l, z: a.z / l };
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function catmullRomPoint(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: number): Vec3 {
  const t2 = t * t;
  const t3 = t2 * t;
  return {
    x:
      0.5 *
      (2 * p1.x +
        (-p0.x + p2.x) * t +
        (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 +
        (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3),
    y:
      0.5 *
      (2 * p1.y +
        (-p0.y + p2.y) * t +
        (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 +
        (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3),
    z:
      0.5 *
      (2 * p1.z +
        (-p0.z + p2.z) * t +
        (2 * p0.z - 5 * p1.z + 4 * p2.z - p3.z) * t2 +
        (-p0.z + 3 * p1.z - 3 * p2.z + p3.z) * t3),
  };
}

interface ControlPoint {
  p: Vec3;
  r: number;
  segmentName: string;
  calcification?: number;
}

interface SampledPoint {
  p: Vec3;
  r: number;
  segmentName: string;
  calcification: number;
}

/**
 * Resamples a piecewise control polyline along a Catmull-Rom spline with
 * uniform ~2.4 mm spacing for smooth catheter & fluoroscopy rendering.
 */
function sampleSplinePolyline(controls: ControlPoint[], stepMm = 2.4): SampledPoint[] {
  if (controls.length === 0) return [];
  if (controls.length === 1) {
    return [
      {
        p: { ...controls[0].p },
        r: controls[0].r,
        segmentName: controls[0].segmentName,
        calcification: controls[0].calcification ?? 0,
      },
    ];
  }

  // First oversample densely so arc-length parameterization is exact
  const dense: SampledPoint[] = [];
  const n = controls.length;
  for (let i = 0; i < n - 1; i++) {
    const c0 = controls[Math.max(0, i - 1)];
    const c1 = controls[i];
    const c2 = controls[i + 1];
    const c3 = controls[Math.min(n - 1, i + 2)];
    const segLen = dist3(c1.p, c2.p);
    const subSteps = Math.max(6, Math.ceil(segLen / 0.5));
    for (let s = 0; s < subSteps; s++) {
      const t = s / subSteps;
      dense.push({
        p: catmullRomPoint(c0.p, c1.p, c2.p, c3.p, t),
        r: lerp(c1.r, c2.r, t),
        segmentName: t < 0.5 ? c1.segmentName : c2.segmentName,
        calcification: lerp(c1.calcification ?? 0, c2.calcification ?? 0, t),
      });
    }
  }
  const last = controls[n - 1];
  dense.push({
    p: { ...last.p },
    r: last.r,
    segmentName: last.segmentName,
    calcification: last.calcification ?? 0,
  });

  // Resample by arc length
  const result: SampledPoint[] = [dense[0]];
  let accum = 0;
  for (let i = 1; i < dense.length; i++) {
    const d = dist3(dense[i - 1].p, dense[i].p);
    accum += d;
    if (accum >= stepMm) {
      result.push(dense[i]);
      accum = 0;
    }
  }
  const endPt = dense[dense.length - 1];
  if (dist3(result[result.length - 1].p, endPt.p) > stepMm * 0.35) {
    result.push(endPt);
  } else {
    result[result.length - 1] = endPt;
  }
  return result;
}

// ---------------------------------------------------------------------------
// Graph Builder Helper
// ---------------------------------------------------------------------------

class TreeGraphBuilder {
  private nodes: Record<string, VesselNode> = {};
  private rootNodeId = '';
  private seq = 0;

  private nextId(prefix: string): string {
    this.seq += 1;
    return `${prefix}_${this.seq}`;
  }

  public addRoot(
    id: string,
    position: Vec3,
    radius: number,
    segmentName: string,
    territory: VesselTerritory
  ): string {
    this.rootNodeId = id;
    this.nodes[id] = {
      id,
      position: { ...position },
      radius,
      parentId: null,
      childrenIds: [],
      segmentName,
      territory,
      arcLengthFromRoot: 0,
      tangent: { x: 0, y: 0, z: 1 },
      curvature: 0,
      isTargetTerritory: false,
      calcification: 0,
    };
    return id;
  }

  /**
   * Attaches a spline branch starting at `parentId` (whose position is prepended
   * automatically as the first control point). Returns all newly created node IDs
   * in proximal-to-distal order.
   */
  public addBranch(
    parentId: string,
    prefix: string,
    territory: VesselTerritory,
    controls: ControlPoint[],
    stepMm = 2.4
  ): string[] {
    const parent = this.nodes[parentId];
    if (!parent) {
      throw new Error(`Parent node "${parentId}" not found when building branch "${prefix}"`);
    }
    const fullControls: ControlPoint[] = [
      {
        p: { ...parent.position },
        r: Math.min(parent.radius, controls[0]?.r ?? parent.radius),
        segmentName: controls[0]?.segmentName ?? parent.segmentName,
        calcification: controls[0]?.calcification ?? 0,
      },
      ...controls,
    ];
    const sampled = sampleSplinePolyline(fullControls, stepMm);
    const createdIds: string[] = [];
    let currentParentId = parentId;

    // Skip index 0 because it coincides with parent.position
    for (let i = 1; i < sampled.length; i++) {
      const sp = sampled[i];
      const prevNode = this.nodes[currentParentId];
      const segDist = dist3(prevNode.position, sp.p);
      if (segDist < 0.25) continue;
      const id = this.nextId(prefix);
      const node: VesselNode = {
        id,
        position: sp.p,
        radius: Math.max(0.3, sp.r),
        parentId: currentParentId,
        childrenIds: [],
        segmentName: sp.segmentName,
        territory,
        arcLengthFromRoot: prevNode.arcLengthFromRoot + segDist,
        tangent: { x: 0, y: 0, z: 1 },
        curvature: 0,
        isTargetTerritory: false,
        calcification: clamp(sp.calcification, 0, 1),
      };
      this.nodes[id] = node;
      prevNode.childrenIds.push(id);
      createdIds.push(id);
      currentParentId = id;
    }

    return createdIds;
  }

  public getNode(id: string): VesselNode {
    return this.nodes[id];
  }

  public finalize(
    id: string,
    recommendedAccessNodeId: string,
    archType: VascularGraph['archType']
  ): VascularGraph {
    return finalizeVascularGraph(
      id,
      this.rootNodeId,
      this.nodes,
      recommendedAccessNodeId,
      archType
    );
  }
}

/**
 * Computes topological BFS order, unit forward tangents, discrete curvature (1/mm),
 * cumulative arc lengths, and 3D bounding box for any rooted tree of VesselNodes.
 */
export function finalizeVascularGraph(
  id: string,
  rootNodeId: string,
  nodes: Record<string, VesselNode>,
  recommendedAccessNodeId: string,
  archType: VascularGraph['archType']
): VascularGraph {
  const orderedNodeIds: string[] = [];
  const visited = new Set<string>();
  const queue: string[] = [rootNodeId];

  if (nodes[rootNodeId]) {
    nodes[rootNodeId].arcLengthFromRoot = 0;
  }

  while (queue.length > 0) {
    const curId = queue.shift()!;
    if (visited.has(curId)) continue;
    const node = nodes[curId];
    if (!node) continue;
    visited.add(curId);
    orderedNodeIds.push(curId);

    for (const childId of node.childrenIds) {
      const child = nodes[childId];
      if (!child || visited.has(childId)) continue;
      child.arcLengthFromRoot = node.arcLengthFromRoot + dist3(node.position, child.position);
      queue.push(childId);
    }
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (const nodeId of orderedNodeIds) {
    const node = nodes[nodeId];
    const p = node.position;
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.z < minZ) minZ = p.z;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
    if (p.z > maxZ) maxZ = p.z;

    const parent = node.parentId ? nodes[node.parentId] : null;
    // Choose primary child (largest radius) for smooth forward tangent
    let primaryChild: VesselNode | null = null;
    for (const cid of node.childrenIds) {
      const c = nodes[cid];
      if (!c) continue;
      if (!primaryChild || c.radius > primaryChild.radius) {
        primaryChild = c;
      }
    }

    if (parent && primaryChild) {
      const vIn = norm3(sub3(node.position, parent.position));
      const vOut = norm3(sub3(primaryChild.position, node.position));
      node.tangent = norm3(add3(vIn, vOut));
      const dot = clamp(vIn.x * vOut.x + vIn.y * vOut.y + vIn.z * vOut.z, -1, 1);
      const angle = Math.acos(dot);
      const ds = 0.5 * (dist3(parent.position, node.position) + dist3(node.position, primaryChild.position));
      node.curvature = ds > 1e-4 ? angle / ds : 0;
    } else if (primaryChild) {
      node.tangent = norm3(sub3(primaryChild.position, node.position));
      node.curvature = 0;
    } else if (parent) {
      node.tangent = norm3(sub3(node.position, parent.position));
      node.curvature = 0;
    }
  }

  return {
    id,
    rootNodeId,
    nodes,
    orderedNodeIds,
    boundsMin: {
      x: Number.isFinite(minX) ? minX : -80,
      y: Number.isFinite(minY) ? minY : -80,
      z: Number.isFinite(minZ) ? minZ : -180,
    },
    boundsMax: {
      x: Number.isFinite(maxX) ? maxX : 80,
      y: Number.isFinite(maxY) ? maxY : 80,
      z: Number.isFinite(maxZ) ? maxZ : 90,
    },
    recommendedAccessNodeId: nodes[recommendedAccessNodeId] ? recommendedAccessNodeId : rootNodeId,
    archType,
  };
}

// ---------------------------------------------------------------------------
// Exported Graph Query Helpers
// ---------------------------------------------------------------------------

/**
 * Returns all descendant node IDs strictly downstream of `nodeId` (not including `nodeId` itself)
 * in BFS order.
 */
export function getDescendants(graph: VascularGraph, nodeId: string): string[] {
  const start = graph.nodes[nodeId];
  if (!start) return [];
  const result: string[] = [];
  const visited = new Set<string>([nodeId]);
  const queue = [...start.childrenIds];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (visited.has(cur)) continue;
    const node = graph.nodes[cur];
    if (!node) continue;
    visited.add(cur);
    result.push(cur);
    for (const childId of node.childrenIds) {
      if (!visited.has(childId)) queue.push(childId);
    }
  }
  return result;
}

/**
 * Finds the vessel node closest in 3D Euclidean distance (LPS mm) to `point`.
 */
export function findClosestVesselNode(graph: VascularGraph, point: Vec3): VesselNode {
  let bestNode = graph.nodes[graph.rootNodeId];
  let bestDistSq = Infinity;
  for (const id of graph.orderedNodeIds) {
    const node = graph.nodes[id];
    const dx = node.position.x - point.x;
    const dy = node.position.y - point.y;
    const dz = node.position.z - point.z;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      bestNode = node;
    }
  }
  return bestNode;
}

/**
 * Collects a contiguous chain of vessel node IDs starting at `anchorNodeId` and
 * extending distally for `lengthMm` along the primary arterial trunk.
 * If the anchor is near a terminal bifurcation (e.g., Carotid-T or Basilar Tip),
 * including the bifurcation node automatically blocks both sibling branches while
 * continuing down the primary target trunk for catheter crossing.
 */
export function collectNodesForClot(
  graph: VascularGraph,
  anchorNodeId: string,
  lengthMm: number
): string[] {
  const anchor = graph.nodes[anchorNodeId];
  if (!anchor) return [];

  const collected: string[] = [anchorNodeId];
  let accumMm = 0;
  let current = anchor;

  while (accumMm < lengthMm && current.childrenIds.length > 0) {
    // Pick child: prefer isTargetTerritory, then larger radius, then larger subtree
    let bestChild: VesselNode | null = null;
    let bestScore = -Infinity;

    for (const cid of current.childrenIds) {
      const c = graph.nodes[cid];
      if (!c) continue;
      const targetBonus = c.isTargetTerritory ? 100 : 0;
      const score = targetBonus + c.radius * 10 + c.childrenIds.length * 0.5;
      if (score > bestScore) {
        bestScore = score;
        bestChild = c;
      }
    }

    if (!bestChild) break;
    accumMm += dist3(current.position, bestChild.position);
    collected.push(bestChild.id);
    current = bestChild;
  }

  return collected;
}

// ---------------------------------------------------------------------------
// Complete 3D Neurovascular Arterial Tree Constructor
// ---------------------------------------------------------------------------

interface TreeBuildOptions {
  caseKey: BuiltInCaseKey;
  archType: VascularGraph['archType'];
  bovineArch: boolean;
  leftCervicalLoop: boolean;
  rightCervicalStenosis: boolean;
}

interface BuiltTreeAnchors {
  graph: VascularGraph;
  rProximalIcaId: string;
  lProximalIcaId: string;
  rDistalCcaId: string;
  lVertebralV2Id: string;
  rM1MidId: string;
  lM2SupProxId: string;
  basilarDistalId: string;
  rIcaSupraclinoidPreTermId: string;
  rIcaTerminusId: string;
  basilarTipId: string;
}

function pickAtFraction(ids: string[], fraction: number): string {
  if (ids.length === 0) return '';
  const idx = clamp(Math.round((ids.length - 1) * fraction), 0, ids.length - 1);
  return ids[idx];
}

function buildNeurovascularTree(opts: TreeBuildOptions): BuiltTreeAnchors {
  const b = new TreeGraphBuilder();

  // 1. Aortic Arch (Ascending -> Arch -> Descending)
  const rootId = b.addRoot(
    'aorta_root',
    { x: -12, y: -14, z: -194 },
    13.0,
    'Ascending Aorta',
    'aorta'
  );

  let brachioTakeoffId: string;
  let lCcaTakeoffId: string;
  let lSubclavianTakeoffId: string;

  if (opts.bovineArch) {
    // Steep Type III Bovine Aortic Arch: high steep apex, low innominate takeoff,
    // L-CCA arises directly off the proximal brachiocephalic trunk
    const archSeg1 = b.addBranch(
      rootId,
      'arch_asc',
      'aorta',
      [
        { p: { x: -14, y: -13, z: -178 }, r: 12.8, segmentName: 'Aortic Arch (Type III)' },
        { p: { x: -13, y: -11, z: -166 }, r: 12.5, segmentName: 'Aortic Arch (Type III)' },
      ],
      3.0
    );
    brachioTakeoffId = archSeg1[archSeg1.length - 1];

    const archSeg2 = b.addBranch(
      brachioTakeoffId,
      'arch_mid',
      'aorta',
      [
        { p: { x: -2, y: -6, z: -147 }, r: 12.0, segmentName: 'Aortic Arch Apex (Type III)' },
        { p: { x: 16, y: 5, z: -152 }, r: 11.6, segmentName: 'Distal Aortic Arch' },
      ],
      3.0
    );
    lSubclavianTakeoffId = archSeg2[archSeg2.length - 1];

    b.addBranch(
      lSubclavianTakeoffId,
      'arch_desc',
      'aorta',
      [
        { p: { x: 25, y: 16, z: -168 }, r: 11.4, segmentName: 'Descending Thoracic Aorta' },
        { p: { x: 26, y: 22, z: -192 }, r: 11.2, segmentName: 'Descending Thoracic Aorta' },
      ],
      3.5
    );

    // Brachiocephalic with Bovine L-CCA origin
    const brachioProx = b.addBranch(
      brachioTakeoffId,
      'brachio_prox',
      'aorta',
      [{ p: { x: -15, y: -10, z: -154 }, r: 6.2, segmentName: 'Brachiocephalic Trunk (Bovine)' }],
      2.6
    );
    lCcaTakeoffId = brachioProx[brachioProx.length - 1];

    const brachioDist = b.addBranch(
      lCcaTakeoffId,
      'brachio_dist',
      'aorta',
      [{ p: { x: -22, y: -7, z: -140 }, r: 5.5, segmentName: 'Brachiocephalic Trunk' }],
      2.6
    );
    brachioTakeoffId = brachioDist[brachioDist.length - 1];
  } else {
    // Type I / Type II Aortic Arch
    const archDrop = opts.archType === 'Type II' ? 6 : 0;
    const archSeg1 = b.addBranch(
      rootId,
      'arch_asc',
      'aorta',
      [
        { p: { x: -13, y: -12, z: -176 - archDrop * 0.4 }, r: 12.8, segmentName: `Aortic Arch (${opts.archType})` },
        { p: { x: -11, y: -9, z: -164 - archDrop * 0.6 }, r: 12.4, segmentName: `Aortic Arch (${opts.archType})` },
      ],
      3.0
    );
    const innominateOriginId = archSeg1[archSeg1.length - 1];

    const archSeg2 = b.addBranch(
      innominateOriginId,
      'arch_mid',
      'aorta',
      [{ p: { x: 3, y: -3, z: -156 - archDrop * 0.2 }, r: 12.0, segmentName: `Aortic Arch (${opts.archType})` }],
      3.0
    );
    lCcaTakeoffId = archSeg2[archSeg2.length - 1];

    const archSeg3 = b.addBranch(
      lCcaTakeoffId,
      'arch_dist',
      'aorta',
      [{ p: { x: 18, y: 6, z: -160 }, r: 11.6, segmentName: 'Distal Aortic Arch' }],
      3.0
    );
    lSubclavianTakeoffId = archSeg3[archSeg3.length - 1];

    b.addBranch(
      lSubclavianTakeoffId,
      'arch_desc',
      'aorta',
      [
        { p: { x: 25, y: 16, z: -174 }, r: 11.4, segmentName: 'Descending Thoracic Aorta' },
        { p: { x: 26, y: 22, z: -194 }, r: 11.2, segmentName: 'Descending Thoracic Aorta' },
      ],
      3.5
    );

    const brachio = b.addBranch(
      innominateOriginId,
      'brachio',
      'aorta',
      [
        { p: { x: -17, y: -9, z: -152 }, r: 5.8, segmentName: 'Brachiocephalic Trunk' },
        { p: { x: -22, y: -7, z: -140 }, r: 5.4, segmentName: 'Brachiocephalic Trunk' },
      ],
      2.6
    );
    brachioTakeoffId = brachio[brachio.length - 1];
  }

  // 2. Bilateral Carotid & Anterior Circulation Builder
  const buildAnteriorSide = (side: -1 | 1, ccaOriginId: string) => {
    const tag = side === -1 ? 'R' : 'L';
    const prefix = side === -1 ? 'r' : 'l';
    const icaTerr: VesselTerritory = side === -1 ? 'right_ica' : 'left_ica';
    const ecaTerr: VesselTerritory = side === -1 ? 'right_eca' : 'left_eca';
    const mcaTerr: VesselTerritory = side === -1 ? 'right_mca' : 'left_mca';
    const acaTerr: VesselTerritory = side === -1 ? 'right_aca' : 'left_aca';

    // Common Carotid Artery (CCA)
    const ccaControls: ControlPoint[] =
      side === 1 && opts.bovineArch
        ? [
            { p: { x: -4, y: -8, z: -144 }, r: 3.6, segmentName: 'L-CCA Bovine Origin' },
            { p: { x: 14, y: -6, z: -130 }, r: 3.5, segmentName: 'L-CCA Proximal' },
            { p: { x: 26, y: -4, z: -108 }, r: 3.4, segmentName: 'L-CCA Mid' },
            { p: { x: 30, y: 0, z: -82 }, r: 3.5, segmentName: 'L-Carotid Bifurcation' },
          ]
        : [
            { p: { x: side * 25, y: -6, z: -124 }, r: 3.6, segmentName: `${tag}-CCA Proximal` },
            { p: { x: side * 28, y: -3, z: -104 }, r: 3.5, segmentName: `${tag}-CCA Mid` },
            { p: { x: side * 30, y: 0, z: -82 }, r: 3.5, segmentName: `${tag}-Carotid Bifurcation` },
          ];

    const ccaIds = b.addBranch(ccaOriginId, `${prefix}_cca`, icaTerr, ccaControls, 2.6);
    const carotidBifId = ccaIds[ccaIds.length - 1];
    const distalCcaId = ccaIds[Math.max(0, ccaIds.length - 3)];

    // External Carotid Artery (ECA) + Facial & Superficial Temporal branches
    const ecaTrunkIds = b.addBranch(
      carotidBifId,
      `${prefix}_eca`,
      ecaTerr,
      [
        { p: { x: side * 32, y: -10, z: -66 }, r: 2.3, segmentName: `${tag}-ECA Proximal` },
        { p: { x: side * 36, y: -15, z: -48 }, r: 2.0, segmentName: `${tag}-ECA Trunk` },
      ],
      2.6
    );
    const ecaMidId = ecaTrunkIds[ecaTrunkIds.length - 1];

    // ECA Maxillary/Facial branch
    b.addBranch(
      ecaMidId,
      `${prefix}_eca_max`,
      ecaTerr,
      [
        { p: { x: side * 38, y: -26, z: -36 }, r: 1.35, segmentName: `${tag}-ECA Internal Maxillary` },
        { p: { x: side * 32, y: -44, z: -26 }, r: 0.65, segmentName: `${tag}-ECA Internal Maxillary` },
      ],
      4.0
    );

    // ECA Occipital branch
    b.addBranch(
      ecaMidId,
      `${prefix}_eca_occ`,
      ecaTerr,
      [
        { p: { x: side * 38, y: 4, z: -42 }, r: 1.15, segmentName: `${tag}-ECA Occipital` },
        { p: { x: side * 44, y: 24, z: -30 }, r: 0.8, segmentName: `${tag}-ECA Occipital` },
        { p: { x: side * 40, y: 40, z: -16 }, r: 0.52, segmentName: `${tag}-ECA Occipital` },
      ],
      4.2
    );

    // ECA Superficial Temporal branch
    b.addBranch(
      ecaMidId,
      `${prefix}_eca_sta`,
      ecaTerr,
      [
        { p: { x: side * 46, y: -10, z: -24 }, r: 1.25, segmentName: `${tag}-ECA Superficial Temporal` },
        { p: { x: side * 52, y: -4, z: 2 }, r: 0.85, segmentName: `${tag}-ECA Superficial Temporal` },
        { p: { x: side * 50, y: 4, z: 24 }, r: 0.55, segmentName: `${tag}-ECA Superficial Temporal` },
      ],
      4.2
    );

    // Cervical ICA (C1) — with optional 360° loop or focal calcified stenosis
    let cervControls: ControlPoint[];
    if (side === 1 && opts.leftCervicalLoop) {
      cervControls = [
        { p: { x: 31, y: 5, z: -72 }, r: 2.75, segmentName: 'L-ICA Cervical (Proximal)' },
        { p: { x: 37, y: 11, z: -65 }, r: 2.6, segmentName: 'L-ICA Cervical 360° Loop' },
        { p: { x: 43, y: 6, z: -57 }, r: 2.55, segmentName: 'L-ICA Cervical 360° Loop' },
        { p: { x: 39, y: -3, z: -53 }, r: 2.5, segmentName: 'L-ICA Cervical 360° Loop' },
        { p: { x: 29, y: -2, z: -56 }, r: 2.5, segmentName: 'L-ICA Cervical 360° Loop' },
        { p: { x: 25, y: 7, z: -52 }, r: 2.5, segmentName: 'L-ICA Cervical 360° Loop' },
        { p: { x: 28, y: 12, z: -42 }, r: 2.55, segmentName: 'L-ICA Cervical Distal' },
        { p: { x: 27, y: 9, z: -32 }, r: 2.45, segmentName: 'L-ICA Cervical Distal' },
      ];
    } else if (side === -1 && opts.rightCervicalStenosis) {
      cervControls = [
        { p: { x: -31, y: 4, z: -75 }, r: 2.55, segmentName: 'R-ICA Bulb', calcification: 0.45 },
        { p: { x: -31.5, y: 6, z: -69 }, r: 1.55, segmentName: 'R-ICA Calcified Stenosis', calcification: 0.88 },
        { p: { x: -31, y: 8, z: -62 }, r: 1.65, segmentName: 'R-ICA Calcified Stenosis', calcification: 0.82 },
        { p: { x: -30, y: 10, z: -53 }, r: 2.55, segmentName: 'R-ICA Cervical Mid', calcification: 0.25 },
        { p: { x: -28, y: 10, z: -42 }, r: 2.5, segmentName: 'R-ICA Cervical Distal', calcification: 0.1 },
        { p: { x: -27, y: 9, z: -32 }, r: 2.45, segmentName: 'R-ICA Cervical Distal', calcification: 0.1 },
      ];
    } else {
      cervControls = [
        { p: { x: side * 31, y: 5, z: -70 }, r: 2.8, segmentName: `${tag}-ICA Cervical Proximal` },
        { p: { x: side * 30, y: 9, z: -54 }, r: 2.65, segmentName: `${tag}-ICA Cervical Mid` },
        { p: { x: side * 27, y: 9, z: -32 }, r: 2.45, segmentName: `${tag}-ICA Cervical Distal` },
      ];
    }

    const cervIds = b.addBranch(carotidBifId, `${prefix}_ica_cerv`, icaTerr, cervControls, 2.4);
    const proximalIcaId = cervIds[Math.min(2, cervIds.length - 1)];
    const skullBaseIcaId = cervIds[cervIds.length - 1];

    // Petrous (C2) + Cavernous Siphon (C3-C5)
    const siphonIds = b.addBranch(
      skullBaseIcaId,
      `${prefix}_ica_siphon`,
      icaTerr,
      [
        { p: { x: side * 25, y: 7, z: -23 }, r: 2.35, segmentName: `${tag}-ICA Petrous Vertical` },
        { p: { x: side * 17, y: 1, z: -19 }, r: 2.3, segmentName: `${tag}-ICA Petrous Horizontal` },
        { p: { x: side * 12, y: -1, z: -15 }, r: 2.25, segmentName: `${tag}-ICA Lacerum` },
        { p: { x: side * 11, y: -4, z: -8 }, r: 2.2, segmentName: `${tag}-ICA Cavernous Posterior Genu` },
        { p: { x: side * 11, y: -13, z: -6 }, r: 2.15, segmentName: `${tag}-ICA Cavernous Horizontal` },
        { p: { x: side * 10, y: -18, z: -1 }, r: 2.1, segmentName: `${tag}-ICA Cavernous Anterior Genu` },
        { p: { x: side * 9, y: -14, z: 4 }, r: 2.0, segmentName: `${tag}-ICA Ophthalmic Segment` },
      ],
      2.2
    );
    const ophthalmicOriginId = siphonIds[siphonIds.length - 1];

    // Ophthalmic Artery (delicate curving orbital branch, r = 0.50 -> 0.32 mm)
    b.addBranch(
      ophthalmicOriginId,
      `${prefix}_ophth`,
      icaTerr,
      [
        { p: { x: side * 14, y: -27, z: 5.2 }, r: 0.5, segmentName: `${tag}-Ophthalmic Artery` },
        { p: { x: side * 20, y: -42, z: 6.2 }, r: 0.4, segmentName: `${tag}-Ophthalmic Artery` },
        { p: { x: side * 24, y: -56, z: 7.4 }, r: 0.32, segmentName: `${tag}-Ophthalmic Artery` },
      ],
      4.0
    );

    // Supraclinoid ICA (C6-C7) -> ICA Terminus
    const supraclinoidIds = b.addBranch(
      ophthalmicOriginId,
      `${prefix}_ica_supra`,
      icaTerr,
      [
        { p: { x: side * 9.5, y: -7, z: 8.5 }, r: 1.95, segmentName: `${tag}-ICA Supraclinoid` },
        { p: { x: side * 11.2, y: -4.5, z: 12.5 }, r: 1.9, segmentName: `${tag}-ICA Communicating` },
        { p: { x: side * 13.0, y: -4.0, z: 17.0 }, r: 1.85, segmentName: `${tag}-ICA Terminus` },
      ],
      2.2
    );
    const pcomOriginId = pickAtFraction(supraclinoidIds, 0.35);
    const preTermId = supraclinoidIds[Math.max(0, supraclinoidIds.length - 3)];
    const terminusId = supraclinoidIds[supraclinoidIds.length - 1];

    // Posterior Communicating Artery (PCom) stub (stops 2mm before PCA P1 to keep tree acyclic)
    b.addBranch(
      pcomOriginId,
      `${prefix}_pcom`,
      icaTerr,
      [
        { p: { x: side * 9.5, y: 1, z: 9.5 }, r: 0.78, segmentName: `${tag}-PCom Artery` },
        { p: { x: side * 8.5, y: 6.5, z: 10.5 }, r: 0.72, segmentName: `${tag}-PCom Artery` },
      ],
      2.4
    );

    // Anterior Cerebral Artery (ACA): A1 -> A2 Pericallosal + Callosomarginal
    const a1Ids = b.addBranch(
      terminusId,
      `${prefix}_aca_a1`,
      acaTerr,
      [
        { p: { x: side * 7.5, y: -8.5, z: 18.0 }, r: 1.25, segmentName: `${tag}-ACA A1` },
        { p: { x: side * 2.2, y: -13.0, z: 19.2 }, r: 1.2, segmentName: `${tag}-ACA A1/ACom Junction` },
      ],
      2.2
    );
    const acomJunctionId = a1Ids[a1Ids.length - 1];

    // Add single ACom bridge stub from Right A1 reaching toward Left A1 (acyclic)
    if (side === -1) {
      b.addBranch(
        acomJunctionId,
        'acom',
        acaTerr,
        [{ p: { x: 0.8, y: -13.3, z: 19.3 }, r: 0.85, segmentName: 'Anterior Communicating Artery (ACom)' }],
        2.0
      );
    }

    const vp = (u: number, v: number, w: number, shell: number): Vec3 => {
      const k = shell / Math.max(1e-6, Math.hypot(u, v, w));
      const { center: vc, semiAxes: va } = SYNTHETIC_CRANIAL_VAULT;
      return {
        x: vc.x + u * k * va.x,
        y: vc.y + v * k * va.y,
        z: vc.z + w * k * va.z,
      };
    };

    const a2ProxIds = b.addBranch(
      acomJunctionId,
      `${prefix}_aca_a2`,
      acaTerr,
      [
        { p: { x: side * 2.2, y: -23, z: 24 }, r: 1.12, segmentName: `${tag}-ACA A2` },
        { p: { x: side * 2.6, y: -32, z: 35 }, r: 1.04, segmentName: `${tag}-ACA A2 Genu` },
      ],
      3.0
    );
    const a2BifId = a2ProxIds[a2ProxIds.length - 1];

    // ACA Frontopolar & Anterior Internal Frontal cortical twigs off A2 genu
    b.addBranch(
      a2BifId,
      `${prefix}_aca_fp`,
      acaTerr,
      [
        { p: vp(side * 0.08, -0.68, 0.16, 0.78), r: 0.68, segmentName: `${tag}-ACA Frontopolar` },
        { p: vp(side * 0.09, -0.84, 0.14, 0.87), r: 0.42, segmentName: `${tag}-ACA Frontopolar` },
      ],
      4.4
    );

    // ACA Pericallosal A3 sweeping smoothly over corpus callosum
    const periMidIds = b.addBranch(
      a2BifId,
      `${prefix}_aca_peri`,
      acaTerr,
      [
        { p: vp(side * 0.06, -0.34, 0.48, 0.72), r: 0.88, segmentName: `${tag}-ACA A3 Pericallosal` },
        { p: vp(side * 0.06, -0.06, 0.62, 0.74), r: 0.78, segmentName: `${tag}-ACA A3 Pericallosal` },
      ],
      4.0
    );
    const periMidId = periMidIds[periMidIds.length - 1];

    const periPostIds = b.addBranch(
      periMidId,
      `${prefix}_aca_peri_post`,
      acaTerr,
      [
        { p: vp(side * 0.06, 0.24, 0.64, 0.74), r: 0.68, segmentName: `${tag}-ACA A3 Pericallosal` },
        { p: vp(side * 0.07, 0.50, 0.44, 0.78), r: 0.44, segmentName: `${tag}-ACA A3 Pericallosal` },
      ],
      4.2
    );
    const periPostMidId = periPostIds[Math.floor(periPostIds.length / 2)] ?? periMidId;

    // ACA Callosomarginal trunk bifurcating into Anterior/Middle Internal Frontal & Paracentral twigs
    const callosoIds = b.addBranch(
      a2BifId,
      `${prefix}_aca_calloso`,
      acaTerr,
      [
        { p: vp(side * 0.09, -0.56, 0.50, 0.82), r: 0.82, segmentName: `${tag}-ACA Callosomarginal` },
        { p: vp(side * 0.10, -0.38, 0.74, 0.85), r: 0.70, segmentName: `${tag}-ACA Callosomarginal` },
      ],
      4.2
    );
    const callosoMidId = callosoIds[Math.floor(callosoIds.length / 2)] ?? a2BifId;
    const callosoTipId = callosoIds[callosoIds.length - 1] ?? a2BifId;

    b.addBranch(
      callosoMidId,
      `${prefix}_aca_aif`,
      acaTerr,
      [{ p: vp(side * 0.10, -0.68, 0.56, 0.88), r: 0.42, segmentName: `${tag}-ACA Ant Internal Frontal` }],
      4.4
    );
    b.addBranch(
      callosoTipId,
      `${prefix}_aca_mif`,
      acaTerr,
      [{ p: vp(side * 0.10, -0.26, 0.86, 0.89), r: 0.42, segmentName: `${tag}-ACA Mid Internal Frontal` }],
      4.4
    );
    b.addBranch(
      periMidId,
      `${prefix}_aca_para`,
      acaTerr,
      [
        { p: vp(side * 0.09, 0.02, 0.78, 0.84), r: 0.64, segmentName: `${tag}-ACA Paracentral` },
        { p: vp(side * 0.10, 0.08, 0.89, 0.89), r: 0.42, segmentName: `${tag}-ACA Paracentral` },
      ],
      4.4
    );
    b.addBranch(
      periPostMidId,
      `${prefix}_aca_prec`,
      acaTerr,
      [{ p: vp(side * 0.09, 0.44, 0.74, 0.88), r: 0.42, segmentName: `${tag}-ACA Precuneal` }],
      4.4
    );

    // Middle Cerebral Artery (MCA): M1 Horizontal (~29 mm)
    const m1Ids = b.addBranch(
      terminusId,
      `${prefix}_mca_m1`,
      mcaTerr,
      [
        { p: { x: side * 20.5, y: -6.0, z: 17.5 }, r: 1.62, segmentName: `${tag}-MCA M1 Proximal` },
        { p: { x: side * 29.0, y: -7.2, z: 18.4 }, r: 1.56, segmentName: `${tag}-MCA M1 Mid` },
        { p: { x: side * 37.5, y: -6.2, z: 19.8 }, r: 1.5, segmentName: `${tag}-MCA M1 Distal` },
        { p: { x: side * 43.5, y: -4.0, z: 22.0 }, r: 1.44, segmentName: `${tag}-MCA M1/M2 Bifurcation` },
      ],
      2.2
    );
    const m1MidId = pickAtFraction(m1Ids, 0.34);
    const m1BifId = m1Ids[m1Ids.length - 1];

    // Anterior Temporal Branch off mid-M1
    b.addBranch(
      pickAtFraction(m1Ids, 0.55),
      `${prefix}_mca_ant_temp`,
      mcaTerr,
      [
        { p: { x: side * 36, y: -15, z: 14 }, r: 0.76, segmentName: `${tag}-MCA Anterior Temporal` },
        { p: { x: side * 45, y: -20, z: 10 }, r: 0.44, segmentName: `${tag}-MCA Anterior Temporal` },
      ],
      4.0
    );

    // M2 Superior Insular Division -> dichotomous M3/M4 Frontal & Precentral candelabra (5 twigs)
    const m2SupIds = b.addBranch(
      m1BifId,
      `${prefix}_mca_m2_sup`,
      mcaTerr,
      [
        { p: { x: side * 47.5, y: -8.5, z: 28.5 }, r: 1.24, segmentName: `${tag}-MCA M2 Superior` },
        { p: { x: side * 49.0, y: -11.0, z: 38.5 }, r: 1.12, segmentName: `${tag}-MCA M2 Superior` },
        { p: { x: side * 48.0, y: -7.5, z: 47.5 }, r: 0.96, segmentName: `${tag}-MCA M2 Superior Distal` },
      ],
      2.6
    );
    const m2SupProxId = m2SupIds[Math.min(1, m2SupIds.length - 1)];
    const m2SupMidId = m2SupIds[Math.floor(m2SupIds.length / 2)] ?? m2SupProxId;
    const m2SupEndId = m2SupIds[m2SupIds.length - 1];

    // Prefrontal M3 stem -> Orbitofrontal + Prefrontal Ant/Post M4 twigs
    const m3PrefIds = b.addBranch(
      m2SupMidId,
      `${prefix}_mca_m3_pref`,
      mcaTerr,
      [{ p: vp(side * 0.76, -0.36, 0.28, 0.84), r: 0.78, segmentName: `${tag}-MCA M3 Prefrontal` }],
      4.2
    );
    const m3PrefTip = m3PrefIds[m3PrefIds.length - 1] ?? m2SupMidId;
    b.addBranch(
      m3PrefTip,
      `${prefix}_mca_m4_orb`,
      mcaTerr,
      [{ p: vp(side * 0.74, -0.66, 0.08, 0.88), r: 0.42, segmentName: `${tag}-MCA M4 Orbitofrontal` }],
      4.4
    );
    b.addBranch(
      m3PrefTip,
      `${prefix}_mca_m4_pfa`,
      mcaTerr,
      [{ p: vp(side * 0.70, -0.54, 0.44, 0.89), r: 0.43, segmentName: `${tag}-MCA M4 Prefrontal Ant` }],
      4.4
    );
    b.addBranch(
      m3PrefTip,
      `${prefix}_mca_m4_pfp`,
      mcaTerr,
      [{ p: vp(side * 0.64, -0.32, 0.68, 0.90), r: 0.43, segmentName: `${tag}-MCA M4 Prefrontal Post` }],
      4.4
    );

    // Precentral M3 stem -> Precentral Ant & Sup M4 twigs
    const m3PrecIds = b.addBranch(
      m2SupEndId,
      `${prefix}_mca_m3_prec`,
      mcaTerr,
      [{ p: vp(side * 0.74, -0.10, 0.56, 0.86), r: 0.76, segmentName: `${tag}-MCA M3 Precentral` }],
      4.2
    );
    const m3PrecTip = m3PrecIds[m3PrecIds.length - 1] ?? m2SupEndId;
    b.addBranch(
      m3PrecTip,
      `${prefix}_mca_m4_pca`,
      mcaTerr,
      [{ p: vp(side * 0.58, -0.14, 0.79, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Precentral Ant` }],
      4.4
    );
    b.addBranch(
      m3PrecTip,
      `${prefix}_mca_m4_pcs`,
      mcaTerr,
      [{ p: vp(side * 0.50, 0.04, 0.85, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Precentral Sup` }],
      4.4
    );

    // M2 Middle / Central Insular Division -> Rolandic & Anterior Parietal M4 twigs (4 twigs)
    const m2MidIds = b.addBranch(
      m1BifId,
      `${prefix}_mca_m2_mid`,
      mcaTerr,
      [
        { p: { x: side * 49.0, y: 1.5, z: 29.0 }, r: 1.10, segmentName: `${tag}-MCA M2 Central` },
        { p: vp(side * 0.76, 0.14, 0.42, 0.83), r: 0.86, segmentName: `${tag}-MCA M3 Rolandic` },
      ],
      3.4
    );
    const m2MidTip = m2MidIds[m2MidIds.length - 1] ?? m1BifId;
    const m3RolIds = b.addBranch(
      m2MidTip,
      `${prefix}_mca_m3_rol`,
      mcaTerr,
      [{ p: vp(side * 0.68, 0.20, 0.64, 0.87), r: 0.70, segmentName: `${tag}-MCA M3 Rolandic` }],
      4.2
    );
    const m3RolTip = m3RolIds[m3RolIds.length - 1] ?? m2MidTip;
    b.addBranch(
      m3RolTip,
      `${prefix}_mca_m4_rol`,
      mcaTerr,
      [{ p: vp(side * 0.54, 0.18, 0.81, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Central Rolandic` }],
      4.4
    );
    b.addBranch(
      m3RolTip,
      `${prefix}_mca_m4_postc`,
      mcaTerr,
      [{ p: vp(side * 0.54, 0.34, 0.76, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Postcentral` }],
      4.4
    );
    const m3ParIds = b.addBranch(
      m2MidTip,
      `${prefix}_mca_m3_par`,
      mcaTerr,
      [{ p: vp(side * 0.74, 0.36, 0.52, 0.87), r: 0.70, segmentName: `${tag}-MCA M3 Anterior Parietal` }],
      4.2
    );
    const m3ParTip = m3ParIds[m3ParIds.length - 1] ?? m2MidTip;
    b.addBranch(
      m3ParTip,
      `${prefix}_mca_m4_ap`,
      mcaTerr,
      [{ p: vp(side * 0.50, 0.50, 0.68, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Anterior Parietal` }],
      4.4
    );
    b.addBranch(
      m3ParTip,
      `${prefix}_mca_m4_smg`,
      mcaTerr,
      [{ p: vp(side * 0.72, 0.48, 0.44, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Supramarginal` }],
      4.4
    );

    // M2 Inferior Insular Division -> Angular & Temporal M4 candelabra (5 twigs)
    const m2InfIds = b.addBranch(
      m1BifId,
      `${prefix}_mca_m2_inf`,
      mcaTerr,
      [
        { p: { x: side * 49.0, y: 6.5, z: 25.0 }, r: 1.2, segmentName: `${tag}-MCA M2 Inferior` },
        { p: { x: side * 52.5, y: 17.0, z: 30.0 }, r: 1.06, segmentName: `${tag}-MCA M2 Inferior` },
        { p: { x: side * 53.5, y: 27.5, z: 36.0 }, r: 0.92, segmentName: `${tag}-MCA M2 Inferior Distal` },
      ],
      2.8
    );
    const m2InfMidId = m2InfIds[Math.floor(m2InfIds.length / 2)] ?? m1BifId;
    const m2InfEndId = m2InfIds[m2InfIds.length - 1];

    const m3AngIds = b.addBranch(
      m2InfEndId,
      `${prefix}_mca_m3_ang`,
      mcaTerr,
      [{ p: vp(side * 0.72, 0.56, 0.34, 0.87), r: 0.72, segmentName: `${tag}-MCA M3 Angular` }],
      4.2
    );
    const m3AngTip = m3AngIds[m3AngIds.length - 1] ?? m2InfEndId;
    b.addBranch(
      m3AngTip,
      `${prefix}_mca_m4_pp`,
      mcaTerr,
      [{ p: vp(side * 0.56, 0.64, 0.50, 0.90), r: 0.42, segmentName: `${tag}-MCA M4 Posterior Parietal` }],
      4.4
    );
    b.addBranch(
      m3AngTip,
      `${prefix}_mca_m4_angs`,
      mcaTerr,
      [{ p: vp(side * 0.62, 0.72, 0.28, 0.90), r: 0.43, segmentName: `${tag}-MCA M4 Angular Superior` }],
      4.4
    );
    b.addBranch(
      m3AngTip,
      `${prefix}_mca_m4_angi`,
      mcaTerr,
      [{ p: vp(side * 0.68, 0.74, 0.08, 0.89), r: 0.42, segmentName: `${tag}-MCA M4 Angular Inferior` }],
      4.4
    );

    const m3TempIds = b.addBranch(
      m2InfMidId,
      `${prefix}_mca_m3_temp`,
      mcaTerr,
      [{ p: vp(side * 0.84, 0.34, -0.02, 0.86), r: 0.72, segmentName: `${tag}-MCA M3 Posterior Temporal` }],
      4.2
    );
    const m3TempTip = m3TempIds[m3TempIds.length - 1] ?? m2InfMidId;
    b.addBranch(
      m3TempTip,
      `${prefix}_mca_m4_pt`,
      mcaTerr,
      [{ p: vp(side * 0.78, 0.58, -0.10, 0.88), r: 0.42, segmentName: `${tag}-MCA M4 Posterior Temporal` }],
      4.4
    );
    b.addBranch(
      m3TempTip,
      `${prefix}_mca_m4_mt`,
      mcaTerr,
      [{ p: vp(side * 0.86, 0.26, -0.20, 0.87), r: 0.42, segmentName: `${tag}-MCA M4 Middle Temporal` }],
      4.4
    );

    return {
      distalCcaId,
      proximalIcaId,
      preTermId,
      terminusId,
      m1MidId,
      m2SupProxId,
    };
  };

  const rightAnt = buildAnteriorSide(-1, brachioTakeoffId);
  const leftAnt = buildAnteriorSide(1, lCcaTakeoffId);

  // 3. Posterior Circulation (Subclavians -> Bilateral Vertebrals -> Basilar -> SCA -> Bilateral PCAs)

  // Right Subclavian + Right Vertebral (terminates just proximal to VBJ to keep tree acyclic)
  const rSubclavianIds = b.addBranch(
    brachioTakeoffId,
    'r_subclav',
    'posterior',
    [{ p: { x: -35, y: -4, z: -143 }, r: 4.3, segmentName: 'R-Subclavian Artery' }],
    3.0
  );
  const rVertOriginId = rSubclavianIds[rSubclavianIds.length - 1];
  b.addBranch(
    rVertOriginId,
    'r_subclav_dist',
    'posterior',
    [{ p: { x: -55, y: 2, z: -146 }, r: 3.8, segmentName: 'R-Subclavian Distal' }],
    3.5
  );
  b.addBranch(
    rVertOriginId,
    'r_va',
    'posterior',
    [
      { p: { x: -23, y: 9, z: -124 }, r: 1.9, segmentName: 'R-Vertebral V1' },
      { p: { x: -18, y: 16, z: -96 }, r: 1.85, segmentName: 'R-Vertebral V2' },
      { p: { x: -17, y: 17, z: -68 }, r: 1.8, segmentName: 'R-Vertebral V2' },
      { p: { x: -17, y: 18, z: -48 }, r: 1.75, segmentName: 'R-Vertebral V2' },
      { p: { x: -22, y: 23, z: -41 }, r: 1.7, segmentName: 'R-Vertebral V3 Loop' },
      { p: { x: -15, y: 25, z: -35 }, r: 1.65, segmentName: 'R-Vertebral V3' },
      { p: { x: -8, y: 18, z: -28 }, r: 1.6, segmentName: 'R-Vertebral V4' },
      { p: { x: -2.2, y: 13.0, z: -21.5 }, r: 1.55, segmentName: 'R-Vertebral V4 (VBJ)' },
    ],
    2.6
  );

  // Left Subclavian + Dominant Left Vertebral (continuous into Basilar Trunk!)
  const lSubclavianIds = b.addBranch(
    lSubclavianTakeoffId,
    'l_subclav',
    'posterior',
    [{ p: { x: 31, y: 8, z: -146 }, r: 4.4, segmentName: 'L-Subclavian Artery' }],
    3.0
  );
  const lVertOriginId = lSubclavianIds[lSubclavianIds.length - 1];
  b.addBranch(
    lVertOriginId,
    'l_subclav_dist',
    'posterior',
    [{ p: { x: 52, y: 10, z: -148 }, r: 3.8, segmentName: 'L-Subclavian Distal' }],
    3.5
  );

  const lVaIds = b.addBranch(
    lVertOriginId,
    'l_va',
    'posterior',
    [
      { p: { x: 21, y: 12, z: -124 }, r: 2.15, segmentName: 'L-Vertebral V1' },
      { p: { x: 18, y: 16.5, z: -96 }, r: 2.1, segmentName: 'L-Vertebral V2' },
      { p: { x: 17, y: 17.5, z: -70 }, r: 2.05, segmentName: 'L-Vertebral V2' },
      { p: { x: 17, y: 18.0, z: -48 }, r: 2.0, segmentName: 'L-Vertebral V2' },
      { p: { x: 21.5, y: 23.0, z: -41 }, r: 1.9, segmentName: 'L-Vertebral V3 Loop' },
      { p: { x: 15, y: 25.0, z: -35 }, r: 1.85, segmentName: 'L-Vertebral V3' },
      { p: { x: 7.5, y: 18.0, z: -28 }, r: 1.8, segmentName: 'L-Vertebral V4' },
      { p: { x: 0, y: 12.0, z: -20 }, r: 1.85, segmentName: 'Vertebrobasilar Junction' },
    ],
    2.4
  );
  const lVertebralV2Id = pickAtFraction(lVaIds, 0.48);
  const vbjId = lVaIds[lVaIds.length - 1];

  // Basilar Artery Trunk -> Basilar Tip
  const basilarIds = b.addBranch(
    vbjId,
    'basilar',
    'posterior',
    [
      { p: { x: 0, y: 9.5, z: -10 }, r: 1.9, segmentName: 'Basilar Artery Proximal' },
      { p: { x: 0, y: 7.5, z: -1 }, r: 1.88, segmentName: 'Basilar Artery Mid' },
      { p: { x: 0, y: 6.2, z: 6.5 }, r: 1.85, segmentName: 'Basilar Artery Distal' },
      { p: { x: 0, y: 5.5, z: 11.5 }, r: 1.82, segmentName: 'Basilar Artery Tip' },
    ],
    2.2
  );
  const scaOriginId = basilarIds[Math.max(0, basilarIds.length - 3)];
  const basilarDistalId = basilarIds[Math.max(0, basilarIds.length - 3)];
  const basilarTipId = basilarIds[basilarIds.length - 1];

  // Bilateral SCA + PCA (P1, P2, P3 Calcarine & Parieto-Occipital)
  for (const side of [-1, 1] as const) {
    const tag = side === -1 ? 'R' : 'L';
    const prefix = side === -1 ? 'r' : 'l';

    b.addBranch(
      scaOriginId,
      `${prefix}_sca`,
      'posterior',
      [
        { p: { x: side * 11, y: 9, z: 6 }, r: 0.82, segmentName: `${tag}-SCA` },
        { p: { x: side * 22, y: 20, z: 4 }, r: 0.74, segmentName: `${tag}-SCA` },
        { p: { x: side * 26, y: 34, z: 2 }, r: 0.65, segmentName: `${tag}-SCA` },
      ],
      2.6
    );

    const pcaTrunkIds = b.addBranch(
      basilarTipId,
      `${prefix}_pca`,
      'posterior',
      [
        { p: { x: side * 7.0, y: 7.0, z: 12.2 }, r: 1.25, segmentName: `${tag}-PCA P1` },
        { p: { x: side * 13.5, y: 12.0, z: 13.2 }, r: 1.18, segmentName: `${tag}-PCA P1/P2` },
        { p: { x: side * 17.5, y: 22.5, z: 14.2 }, r: 1.08, segmentName: `${tag}-PCA P2 Ambient` },
        { p: { x: side * 18.0, y: 34.5, z: 16.0 }, r: 0.98, segmentName: `${tag}-PCA P2/P3` },
      ],
      2.3
    );
    const pcaP3OriginId = pcaTrunkIds[pcaTrunkIds.length - 1];

    const vpPca = (u: number, v: number, w: number, shell: number): Vec3 => {
      const k = shell / Math.max(1e-6, Math.hypot(u, v, w));
      const { center: vc, semiAxes: va } = SYNTHETIC_CRANIAL_VAULT;
      return {
        x: vc.x + u * k * va.x,
        y: vc.y + v * k * va.y,
        z: vc.z + w * k * va.z,
      };
    };

    // P3 Calcarine & Posterior Temporal occipital twigs
    b.addBranch(
      pcaP3OriginId,
      `${prefix}_pca_calc`,
      'posterior',
      [
        { p: vpPca(side * 0.22, 0.64, 0.02, 0.76), r: 0.74, segmentName: `${tag}-PCA P3 Calcarine` },
        { p: vpPca(side * 0.14, 0.88, 0.02, 0.88), r: 0.42, segmentName: `${tag}-PCA P3 Calcarine` },
      ],
      4.2
    );
    b.addBranch(
      pcaP3OriginId,
      `${prefix}_pca_ptemp`,
      'posterior',
      [
        { p: vpPca(side * 0.44, 0.56, -0.14, 0.78), r: 0.68, segmentName: `${tag}-PCA P3 Posterior Temporal` },
        { p: vpPca(side * 0.46, 0.66, -0.18, 0.86), r: 0.42, segmentName: `${tag}-PCA P3 Posterior Temporal` },
      ],
      4.2
    );

    // P3 Parieto-Occipital trunk -> Superior & Lateral occipital twigs
    const poIds = b.addBranch(
      pcaP3OriginId,
      `${prefix}_pca_po`,
      'posterior',
      [{ p: vpPca(side * 0.26, 0.60, 0.24, 0.78), r: 0.75, segmentName: `${tag}-PCA P3 Parieto-Occipital` }],
      4.0
    );
    const poTip = poIds[poIds.length - 1] ?? pcaP3OriginId;
    b.addBranch(
      poTip,
      `${prefix}_pca_pos`,
      'posterior',
      [{ p: vpPca(side * 0.16, 0.76, 0.44, 0.88), r: 0.42, segmentName: `${tag}-PCA P3 Parieto-Occipital Sup` }],
      4.2
    );
    b.addBranch(
      poTip,
      `${prefix}_pca_pol`,
      'posterior',
      [{ p: vpPca(side * 0.38, 0.74, 0.24, 0.88), r: 0.42, segmentName: `${tag}-PCA P3 Parieto-Occipital Lat` }],
      4.2
    );
  }

  let recommendedAccess = rightAnt.proximalIcaId;
  if (opts.caseKey === 'lm2_tortuous') recommendedAccess = leftAnt.proximalIcaId;
  else if (opts.caseKey === 'basilar_top') recommendedAccess = lVertebralV2Id;
  else if (opts.caseKey === 'carotid_t') recommendedAccess = rightAnt.distalCcaId;

  const graph = b.finalize(`graph_${opts.caseKey}`, recommendedAccess, opts.archType);

  return {
    graph,
    rProximalIcaId: rightAnt.proximalIcaId,
    lProximalIcaId: leftAnt.proximalIcaId,
    rDistalCcaId: rightAnt.distalCcaId,
    lVertebralV2Id,
    rM1MidId: rightAnt.m1MidId,
    lM2SupProxId: leftAnt.m2SupProxId,
    basilarDistalId,
    rIcaSupraclinoidPreTermId: rightAnt.preTermId,
    rIcaTerminusId: rightAnt.terminusId,
    basilarTipId,
  };
}

// ---------------------------------------------------------------------------
// Synthetic 3D CTA / TOF-MRA Medical Volume Generator (88 × 96 × 96 Int16Array)
// ---------------------------------------------------------------------------

/**
 * Generates an anatomically faithful 3D Hounsfield Unit CTA or TOF-MRA voxel volume
 * (88×96×96, ~2.1 mm spacing) covering the cranium, skull base, orbits, petrous ridges,
 * sella turcica, C1–C4 cervical vertebrae, brain parenchyma, ventricles, contrast-enhanced
 * arteries, hyperdense thrombus sign, and distal vessel cutoff.
 */
export function buildSyntheticVolumeForGraph(
  graph: VascularGraph,
  clotNodeId: string,
  clotLengthMm: number,
  modality: ImagingModality,
  patientLabel: string
): MedicalVolume {
  const nx = 88;
  const ny = 96;
  const nz = 96;
  const dx = 2.1;
  const dy = 2.1;
  const dz = 2.2;
  const origin: Vec3 = {
    x: -((nx - 1) * dx) * 0.5, // ≈ -91.35 .. +91.35 mm
    y: -95.0, // -95.0 .. +104.5 mm
    z: -108.0, // -108.0 .. +101.0 mm
  };

  const totalVoxels = nx * ny * nz;
  const data = new Int16Array(totalVoxels);
  const isMra = modality === 'TOF-MRA';

  // Fast deterministic hash for subtle parenchymal/bone micro-texture
  const sliceStride = nx * ny;

  // Step 1: Fill cranium, brain parenchyma, CSF ventricles, skull base, petrous ridges,
  // orbital rims, sella turcica, sinuses, neck soft tissue, and C1-C4 cervical vertebrae.
  for (let iz = 0; iz < nz; iz++) {
    const z = origin.z + iz * dz;
    const zSliceOff = iz * sliceStride;

    // Precompute Z terms for cranial vault centered at (0, 8, 22)
    const dzVault = (z - 22) / 73;
    const dzVault2 = dzVault * dzVault;
    const dzInner = (z - 22) / 66;
    const dzInner2 = dzInner * dzInner;
    const dzScalp = (z - 22) / 77.5;
    const dzScalp2 = dzScalp * dzScalp;

    // Cervical vertebrae C1..C4 centers at z = -45, -62, -79, -96
    const inCspineZ = z <= -38 && z >= -104;
    let cVertBand = 0;
    if (inCspineZ) {
      const modZ = (((-z - 38) % 17) + 17) % 17;
      // 11.5 mm bony body, 5.5 mm intervertebral disc
      cVertBand = modZ <= 11.5 ? 1 : 0;
    }

    for (let iy = 0; iy < ny; iy++) {
      const y = origin.y + iy * dy;
      const yRowOff = zSliceOff + iy * nx;

      const dyVault = (y - 8) / 88;
      const dyVault2 = dyVault * dyVault;
      const dyInner = (y - 8) / 80;
      const dyInner2 = dyInner * dyInner;
      const dyScalp = (y - 8) / 93;
      const dyScalp2 = dyScalp * dyScalp;

      for (let ix = 0; ix < nx; ix++) {
        const x = origin.x + ix * dx;
        const absX = x < 0 ? -x : x;

        let hu = isMra ? 0 : -1000; // air background

        // Subtle deterministic grain (-2..+2)
        const noise = (((ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)) & 7) - 3;

        const r2Scalp = (x / 76.5) * (x / 76.5) + dyScalp2 + dzScalp2;
        const r2Vault = (x / 71.5) * (x / 71.5) + dyVault2 + dzVault2;
        const r2Inner = (x / 64.5) * (x / 64.5) + dyInner2 + dzInner2;

        if (z >= -28 && r2Scalp <= 1.0) {
          if (r2Inner <= 1.0 && z >= -24) {
            // Brain parenchyma
            hu = isMra ? 105 + noise : 34 + (noise >> 1);

            // Paired lateral ventricles (CSF)
            if (z >= 14 && z <= 35 && y >= -22 && y <= 34 && absX >= 2.5 && absX <= 19) {
              const vx = (absX - 9.5) / 7.5;
              const vy = (y - 5) / 24;
              const vz = (z - 24) / 9.5;
              if (vx * vx + vy * vy + vz * vz <= 1.0) {
                hu = isMra ? 42 : 8;
              }
            }
            // Third ventricle & suprasellar CSF cistern
            if (z >= -4 && z <= 14 && y >= -12 && y <= 14 && absX <= 5.5) {
              const c2 = (absX / 5.2) ** 2 + ((y - 1) / 11) ** 2 + ((z - 5) / 8) ** 2;
              if (c2 <= 1.0) {
                hu = isMra ? 40 : 9;
              }
            }
            // Interhemispheric fissure (subtle dark midline line superiorly)
            if (z >= 36 && absX < 1.5 && y > -48 && y < 62) {
              hu = isMra ? 55 : 14;
            }
          } else if (r2Vault <= 1.0) {
            // Cranial vault bone (cortical outer/inner + diploe)
            const diploe = r2Vault > 0.87 && r2Vault < 0.94;
            hu = isMra ? 22 : (diploe ? 860 : 1180) + noise * 12;
          } else {
            // Scalp / subcutaneous tissue
            hu = isMra ? 65 : 42 + noise * 2;
          }
        }

        // Skull base floor (-32 <= z <= -18)
        if (z >= -32 && z <= -18) {
          const baseR2 = (x / 65) * (x / 65) + ((y - 6) / 76) * ((y - 6) / 76);
          if (baseR2 <= 1.0 && baseR2 >= 0.04) {
            // Leave foramen magnum open centrally posteriorly
            const fmR2 = (x / 16) * (x / 16) + ((y - 20) / 18) * ((y - 20) / 18);
            if (fmR2 > 1.0) {
              hu = isMra ? 20 : 1080 + noise * 15;
            } else {
              hu = isMra ? 78 : 30; // brainstem / medulla
            }
          }
        }

        // Petrous temporal ridges (dense diagonal pyramids flanking skull base)
        if (z >= -26 && z <= -6 && absX >= 14 && absX <= 58) {
          const ridgeY = 2 + (absX - 14) * 0.48;
          const ridgeZ = -16 - (absX - 14) * 0.14;
          const dRidge = ((y - ridgeY) / 9.5) ** 2 + ((z - ridgeZ) / 7.5) ** 2;
          if (dRidge <= 1.0) {
            hu = isMra ? 18 : 1310 + noise * 14;
          }
        }

        // Sella turcica, dorsum sellae & clivus
        if (absX <= 12 && y >= 5 && y <= 22 && z >= -36 && z <= 3) {
          const clivusY = 9 + (-z) * 0.25;
          if (Math.abs(y - clivusY) <= 4.2) {
            hu = isMra ? 20 : 1120 + noise * 12;
          }
        }
        // Sphenoid sinus (air directly anterior/inferior to sella)
        if (absX <= 11 && y >= -17 && y <= -2 && z >= -20 && z <= -5) {
          hu = isMra ? 4 : -910;
        }

        // Facial skeleton & Orbits (y < -28, z in [-66, 22])
        if (y <= -24 && z >= -66 && z <= 24) {
          const faceR2 = (x / 62) * (x / 62) + ((y + 38) / 48) * ((y + 38) / 48) + ((z + 18) / 46) * ((z + 18) / 46);
          if (faceR2 <= 1.0 && hu < -500) {
            hu = isMra ? 62 : 44 + noise;
          }

          // Paired Orbits centered at (±28, -62, 5)
          if (z >= -15 && z <= 23 && y <= -38 && y >= -84 && absX >= 7 && absX <= 50) {
            const ox = (absX - 28) / 16.5;
            const oy = (y + 62) / 18;
            const oz = (z - 5) / 15.5;
            const o2 = ox * ox + oy * oy + oz * oz;
            if (o2 <= 0.72) {
              // Globe / retrobulbar fat
              const globe2 = ((absX - 28) / 11) ** 2 + ((y + 68) / 11) ** 2 + ((z - 5) / 11) ** 2;
              hu = isMra ? (globe2 <= 1 ? 85 : 50) : globe2 <= 1 ? 16 : -62;
            } else if (o2 <= 1.05 && y <= -50) {
              // Bony orbital rim
              hu = isMra ? 20 : 1060 + noise * 12;
            }
          }

          // Maxillary sinuses + nasal airway
          if (z >= -38 && z <= -12 && y <= -40 && y >= -74) {
            if (absX <= 9) {
              hu = isMra ? 5 : -880;
            } else if (absX >= 14 && absX <= 34 && y <= -44 && y >= -68) {
              hu = isMra ? 5 : -890;
            }
          }

          // Mandible horseshoe (-64 <= z <= -34)
          if (z >= -64 && z <= -36 && y <= -24 && y >= -78) {
            const jawR = Math.hypot(x / 48, (y + 22) / 52);
            if (jawR >= 0.84 && jawR <= 1.0 && z <= -44 + (y + 72) * 0.28) {
              hu = isMra ? 22 : 1140 + noise * 12;
            }
          }
        }

        // Neck Soft Tissue, Airway, and C1–C4 Cervical Vertebrae (z < -28)
        if (z < -28) {
          const neckR2 = (x / 54) * (x / 54) + ((y - 6) / 56) * ((y - 6) / 56);
          if (neckR2 <= 1.0) {
            if (hu < -500 || isMra) {
              hu = isMra ? 58 + noise : 44 + noise;
            }

            // Pharynx / Trachea Airway
            const airR2 = (x / 8.5) * (x / 8.5) + ((y + 10) / 8.5) * ((y + 10) / 8.5);
            if (airR2 <= 1.0) {
              hu = isMra ? 4 : -920;
            }

            // C1–C4 Cervical Vertebral Column
            if (inCspineZ) {
              // Vertebral body centered at (0, 14)
              const vbR2 = (x / 14.5) * (x / 14.5) + ((y - 14) / 11.5) ** 2;
              if (vbR2 <= 1.0) {
                if (cVertBand === 1) {
                  hu = isMra ? 24 : (vbR2 > 0.65 ? 1040 : 480) + noise * 10;
                } else {
                  hu = isMra ? 55 : 85; // intervertebral disc
                }
              }
              // Spinal canal (CSF / cord) at (0, 26)
              const canalR2 = (x / 8.5) * (x / 8.5) + ((y - 26) / 7.5) ** 2;
              if (canalR2 <= 1.0) {
                hu = isMra ? 68 : 24;
              } else {
                // Posterior neural arch & spinous process
                const archR2 = (x / 15.5) * (x / 15.5) + ((y - 28) / 11.5) ** 2;
                const spinous = absX <= 4.0 && y >= 33 && y <= 46 && cVertBand === 1;
                if ((archR2 <= 1.0 && cVertBand === 1) || spinous) {
                  hu = isMra ? 20 : 980 + noise * 12;
                }
              }
              // Transverse processes flanking V2 vertebral canal
              if (absX >= 14 && absX <= 24 && y >= 13 && y <= 23 && cVertBand === 1) {
                const tpDist = Math.hypot(absX - 18, y - 17.5);
                if (tpDist >= 3.2 && tpDist <= 6.2) {
                  hu = isMra ? 20 : 940;
                }
              }
            }
          }
        }

        data[yRowOff + ix] = hu;
      }
    }
  }

  // Step 2: Classify vessel nodes into opacified, clot (hyperdense), or occluded downstream
  const clotNodeIds = collectNodesForClot(graph, clotNodeId, clotLengthMm);
  const clotSet = new Set<string>(clotNodeIds);
  const downstreamOccludedSet = new Set<string>();
  for (const cid of clotNodeIds) {
    for (const d of getDescendants(graph, cid)) {
      if (!clotSet.has(d)) downstreamOccludedSet.add(d);
    }
  }

  // Step 3: Rasterize every vessel segment capsule tightly into the 3D volume
  const invDx = 1 / dx;
  const invDy = 1 / dy;
  const invDz = 1 / dz;

  for (const nodeId of graph.orderedNodeIds) {
    const node = graph.nodes[nodeId];
    if (!node.parentId) continue;
    const parent = graph.nodes[node.parentId];
    if (!parent) continue;

    const a = parent.position;
    const b = node.position;
    const rMax = Math.max(parent.radius, node.radius);
    const pad = rMax + 2.4;

    const ix0 = clamp(Math.floor((Math.min(a.x, b.x) - pad - origin.x) * invDx), 0, nx - 1);
    const ix1 = clamp(Math.ceil((Math.max(a.x, b.x) + pad - origin.x) * invDx), 0, nx - 1);
    const iy0 = clamp(Math.floor((Math.min(a.y, b.y) - pad - origin.y) * invDy), 0, ny - 1);
    const iy1 = clamp(Math.ceil((Math.max(a.y, b.y) + pad - origin.y) * invDy), 0, ny - 1);
    const iz0 = clamp(Math.floor((Math.min(a.z, b.z) - pad - origin.z) * invDz), 0, nz - 1);
    const iz1 = clamp(Math.ceil((Math.max(a.z, b.z) + pad - origin.z) * invDz), 0, nz - 1);

    // Skip vessels entirely outside the head/upper-neck CTA slab
    if (ix0 > ix1 || iy0 > iy1 || iz0 > iz1) continue;
    if (Math.max(a.z, b.z) + pad < origin.z || Math.min(a.z, b.z) - pad > origin.z + (nz - 1) * dz) {
      continue;
    }

    const abx = b.x - a.x;
    const aby = b.y - a.y;
    const abz = b.z - a.z;
    const abLenSq = abx * abx + aby * aby + abz * abz;

    const isClot = clotSet.has(nodeId) || clotSet.has(parent.id);
    const isDownstreamBlocked =
      !isClot && (downstreamOccludedSet.has(nodeId) || downstreamOccludedSet.has(parent.id));
    const isCalcified = (node.calcification ?? 0) > 0.5;

    // Target core intensity
    let coreIntensity: number;
    if (isMra) {
      if (isClot) coreIntensity = 34; // TOF flow void
      else if (isDownstreamBlocked) coreIntensity = 52; // severe flow dropout
      else coreIntensity = Math.round(clamp(410 + rMax * 85, 420, 640));
    } else {
      if (isClot) coreIntensity = 79; // Classic hyperdense artery / thrombus sign (72–85 HU)
      else if (isDownstreamBlocked) coreIntensity = 62; // Faint collateral / unopacified lumen
      else coreIntensity = Math.round(clamp(325 + rMax * 55, 340, 480));
    }

    // Ensure fine distal arteries remain cleanly visible across ~2.1mm voxels
    const effRadiusScale = rMax < 1.2 ? 1.25 : 1.05;

    for (let iz = iz0; iz <= iz1; iz++) {
      const vz = origin.z + iz * dz;
      const zOff = iz * sliceStride;
      for (let iy = iy0; iy <= iy1; iy++) {
        const vy = origin.y + iy * dy;
        const yOff = zOff + iy * nx;
        for (let ix = ix0; ix <= ix1; ix++) {
          const vx = origin.x + ix * dx;
          let t = 0;
          if (abLenSq > 1e-6) {
            t = clamp(((vx - a.x) * abx + (vy - a.y) * aby + (vz - a.z) * abz) / abLenSq, 0, 1);
          }
          const cx = a.x + abx * t;
          const cy = a.y + aby * t;
          const cz = a.z + abz * t;
          const d = Math.hypot(vx - cx, vy - cy, vz - cz);
          const localR = lerp(parent.radius, node.radius, t) * effRadiusScale;

          // Calcified wall ring around stenotic plaque
          if (!isMra && isCalcified && d >= localR * 0.85 && d <= localR + 1.8) {
            const idx = yOff + ix;
            if (data[idx] < 920) data[idx] = 980;
            continue;
          }

          if (d <= localR + 1.1) {
            const idx = yOff + ix;
            const prev = data[idx];
            if (d <= localR) {
              // Inside lumen core — always write contrast/clot (carves clean canal in petrous bone too)
              if (isClot || isDownstreamBlocked) {
                if (prev < 650) data[idx] = coreIntensity;
              } else {
                // Opacified vessel
                if (prev < 650 || d <= localR * 0.85) {
                  data[idx] = Math.max(prev < 650 ? prev : 0, coreIntensity);
                }
              }
            } else {
              // Partial-volume antialiasing shell
              const alpha = clamp(1 - (d - localR) / 1.1, 0, 1);
              if (prev < 650) {
                const blended = Math.round(prev * (1 - alpha) + coreIntensity * alpha);
                data[idx] = isClot || isDownstreamBlocked ? blended : Math.max(prev, blended);
              }
            }
          }
        }
      }
    }
  }

  let minVal = 32767;
  let maxVal = -32768;
  for (let i = 0; i < totalVoxels; i++) {
    const v = data[i];
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  return {
    id: `vol_${graph.id}_${modality.toLowerCase()}`,
    modality,
    patientLabel,
    dims: [nx, ny, nz],
    spacing: [dx, dy, dz],
    origin,
    data,
    minVal,
    maxVal,
    defaultWindow: isMra ? 540 : 680,
    defaultLevel: isMra ? 260 : 190,
    vesselThresholdDefault: isMra ? 260 : 210,
  };
}

// ---------------------------------------------------------------------------
// Clinical Case Builder
// ---------------------------------------------------------------------------

interface CaseConfig {
  key: BuiltInCaseKey;
  title: string;
  subtitle: string;
  patientLabel: string;
  patientAge: number;
  patientSex: 'M' | 'F';
  nihss: number;
  onsetMinutes: number;
  aspectsScore: number;
  occlusionLabel: string;
  archType: VascularGraph['archType'];
  difficulty: ClinicalCase['difficulty'];
  modality: ImagingModality;
  clinicalSummary: string;
  bovineArch: boolean;
  leftCervicalLoop: boolean;
  rightCervicalStenosis: boolean;
  clotLengthMm: number;
  clotFirmness: ThrombusFirmness;
  recommendedPlaneA: CArmAngles;
  recommendedPlaneB: CArmAngles;
}

export const BUILT_IN_CASE_CONFIGS: Record<BuiltInCaseKey, CaseConfig> = {
  rm1: {
    key: 'rm1',
    title: 'Right M1 MCA Occlusion',
    subtitle: 'Proximal Right M1 Segment • Type I Arch • CTA',
    patientLabel: 'CASE-01 // 68M R-M1 CTA',
    patientAge: 68,
    patientSex: 'M',
    nihss: 16,
    onsetMinutes: 145,
    aspectsScore: 9,
    occlusionLabel: 'R-MCA M1 (Proximal)',
    archType: 'Type I',
    difficulty: 'Standard',
    modality: 'CTA',
    clinicalSummary:
      '68-year-old male presenting with sudden-onset left hemiplegia, left facial droop, and right gaze preference. CTA demonstrates an abrupt right M1 MCA cutoff with hyperdense thrombus sign and preserved ASPECTS 9 parenchyma. Favorable Type I aortic arch.',
    bovineArch: false,
    leftCervicalLoop: false,
    rightCervicalStenosis: false,
    clotLengthMm: 14,
    clotFirmness: 'mixed',
    recommendedPlaneA: {
      laoRao: 0,
      cranCaud: 8,
      fovCm: 22,
      panX: -18,
      panY: 22,
      collimationX: 0.08,
      collimationY: 0.06,
    },
    recommendedPlaneB: {
      laoRao: 90,
      cranCaud: 0,
      fovCm: 22,
      panX: 0,
      panY: 22,
      collimationX: 0.08,
      collimationY: 0.06,
    },
  },
  lm2_tortuous: {
    key: 'lm2_tortuous',
    title: 'Left M2 Superior Division — Tortuous Type III Arch',
    subtitle: 'Distal Left M2 Superior Trunk • Bovine Type III Arch & 360° ICA Loop • CTA',
    patientLabel: 'CASE-02 // 79F L-M2 CTA',
    patientAge: 79,
    patientSex: 'F',
    nihss: 11,
    onsetMinutes: 190,
    aspectsScore: 10,
    occlusionLabel: 'L-MCA M2 Superior Division',
    archType: 'Type III',
    difficulty: 'Challenging',
    modality: 'CTA',
    clinicalSummary:
      '79-year-old female with atrial fibrillation presenting with expressive aphasia and right arm paresis. CTA shows a left M2 superior division occlusion complicated by a steep Type III bovine arch and a complete 360° cervical ICA loop requiring gentle triaxial navigation.',
    bovineArch: true,
    leftCervicalLoop: true,
    rightCervicalStenosis: false,
    clotLengthMm: 11,
    clotFirmness: 'soft',
    recommendedPlaneA: {
      laoRao: -12,
      cranCaud: 10,
      fovCm: 22,
      panX: 20,
      panY: 26,
      collimationX: 0.08,
      collimationY: 0.06,
    },
    recommendedPlaneB: {
      laoRao: 90,
      cranCaud: 0,
      fovCm: 22,
      panX: 0,
      panY: 26,
      collimationX: 0.08,
      collimationY: 0.06,
    },
  },
  basilar_top: {
    key: 'basilar_top',
    title: 'Basilar Artery Tip Saddle Occlusion',
    subtitle: 'Distal Basilar Apex Embolus • Dominant Left VA • TOF-MRA',
    patientLabel: 'CASE-03 // 62M BASILAR MRA',
    patientAge: 62,
    patientSex: 'M',
    nihss: 22,
    onsetMinutes: 115,
    aspectsScore: 8,
    occlusionLabel: 'Basilar Artery Tip (Bilateral P1)',
    archType: 'Type I',
    difficulty: 'Challenging',
    modality: 'TOF-MRA',
    clinicalSummary:
      '62-year-old male with acute obtundation, quadriparesis, and vertical gaze palsy. Emergent 3D TOF-MRA reveals a basilar apex saddle occlusion cutting off bilateral P1 PCA origins. Dominant left vertebral artery provides direct posterior access.',
    bovineArch: false,
    leftCervicalLoop: false,
    rightCervicalStenosis: false,
    clotLengthMm: 12,
    clotFirmness: 'mixed',
    recommendedPlaneA: {
      laoRao: 0,
      cranCaud: -22,
      fovCm: 22,
      panX: 0,
      panY: 12,
      collimationX: 0.1,
      collimationY: 0.08,
    },
    recommendedPlaneB: {
      laoRao: 90,
      cranCaud: 0,
      fovCm: 22,
      panX: 12,
      panY: 12,
      collimationX: 0.1,
      collimationY: 0.08,
    },
  },
  carotid_t: {
    key: 'carotid_t',
    title: 'Right Carotid-T Tandem Occlusion',
    subtitle: 'Right ICA Terminus T-Occlusion + Calcified Cervical Stenosis • CTA',
    patientLabel: 'CASE-04 // 74M CAROTID-T CTA',
    patientAge: 74,
    patientSex: 'M',
    nihss: 19,
    onsetMinutes: 165,
    aspectsScore: 8,
    occlusionLabel: 'R-ICA Terminus (Carotid-T) + Cervical Stenosis',
    archType: 'Type II',
    difficulty: 'Complex',
    modality: 'CTA',
    clinicalSummary:
      '74-year-old male with dense left-sided weakness and hemineglect. CTA reveals a heavy firm calcified clot spanning the right ICA terminus into M1 and A1 (Carotid-T), combined with a high-grade calcified proximal right cervical ICA stenosis.',
    bovineArch: false,
    leftCervicalLoop: false,
    rightCervicalStenosis: true,
    clotLengthMm: 18,
    clotFirmness: 'firm_calcified',
    recommendedPlaneA: {
      laoRao: 10,
      cranCaud: 8,
      fovCm: 22,
      panX: -14,
      panY: 18,
      collimationX: 0.08,
      collimationY: 0.06,
    },
    recommendedPlaneB: {
      laoRao: 90,
      cranCaud: 0,
      fovCm: 22,
      panX: -4,
      panY: 18,
      collimationX: 0.08,
      collimationY: 0.06,
    },
  },
};

export function buildClinicalCase(caseKey: BuiltInCaseKey): ClinicalCase {
  const cfg = BUILT_IN_CASE_CONFIGS[caseKey];
  const anchors = buildNeurovascularTree({
    caseKey: cfg.key,
    archType: cfg.archType,
    bovineArch: cfg.bovineArch,
    leftCervicalLoop: cfg.leftCervicalLoop,
    rightCervicalStenosis: cfg.rightCervicalStenosis,
  });

  const { graph } = anchors;

  // Select clot anchor node & mark accurate downstream target territory for mTICI grading
  let initialClotNodeId: string;
  let territoryRoots: string[];

  switch (caseKey) {
    case 'rm1':
      initialClotNodeId = anchors.rM1MidId;
      territoryRoots = [anchors.rM1MidId];
      break;
    case 'lm2_tortuous':
      initialClotNodeId = anchors.lM2SupProxId;
      territoryRoots = [anchors.lM2SupProxId];
      break;
    case 'basilar_top':
      initialClotNodeId = anchors.basilarDistalId;
      territoryRoots = [anchors.basilarTipId];
      break;
    case 'carotid_t':
      initialClotNodeId = anchors.rIcaSupraclinoidPreTermId;
      territoryRoots = [anchors.rIcaTerminusId];
      break;
  }

  for (const root of territoryRoots) {
    if (graph.nodes[root]) {
      graph.nodes[root].isTargetTerritory = true;
    }
    for (const descId of getDescendants(graph, root)) {
      graph.nodes[descId].isTargetTerritory = true;
    }
  }

  graph.venousSinuses = buildVenousSinusAtlas(SYNTHETIC_CRANIAL_VAULT);

  const volume = buildSyntheticVolumeForGraph(
    graph,
    initialClotNodeId,
    cfg.clotLengthMm,
    cfg.modality,
    cfg.patientLabel
  );

  return {
    id: cfg.key,
    title: cfg.title,
    subtitle: cfg.subtitle,
    patientAge: cfg.patientAge,
    patientSex: cfg.patientSex,
    nihss: cfg.nihss,
    onsetMinutes: cfg.onsetMinutes,
    aspectsScore: cfg.aspectsScore,
    occlusionLabel: cfg.occlusionLabel,
    archType: cfg.archType,
    difficulty: cfg.difficulty,
    clinicalSummary: cfg.clinicalSummary,
    modality: cfg.modality,
    recommendedPlaneA: { ...cfg.recommendedPlaneA },
    recommendedPlaneB: { ...cfg.recommendedPlaneB },
    initialClotNodeId,
    initialClotLengthMm: cfg.clotLengthMm,
    initialClotFirmness: cfg.clotFirmness,
    graph,
    volume,
    isCustomImport: false,
  };
}

// ---------------------------------------------------------------------------
// 3D Cerebral Venous Sinus & Cortical Vein Atlas
// ---------------------------------------------------------------------------

/**
 * Axis-aligned ellipsoid approximating the inner table of the cranial vault (LPS mm).
 * `center` is the vault centre, `semiAxes` the half-widths along X (L-R), Y (A-P) and Z (S-I).
 */
export interface CranialVault {
  center: Vec3;
  semiAxes: Vec3;
}

/** Inner-table ellipsoid of the synthetic head phantom used by `buildSyntheticVolumeForGraph`. */
export const SYNTHETIC_CRANIAL_VAULT: CranialVault = {
  center: { x: 0, y: 8, z: 22 },
  semiAxes: { x: 64.5, y: 80, z: 66 },
};

/**
 * Normalised venous atlas control point in the vault frame: u = (x-cx)/ax, v = (y-cy)/ay, w = (z-cz)/az.
 * When `s` is set, the direction (u, v, w) is projected onto the inner-table ellipsoid and scaled by `s`
 * (dural sinuses & cortical veins hug the inner table); otherwise (u, v, w) is used as-is (deep veins).
 *
 * NOTE: `scripts/process_topcow_real_cases.py` contains a 1:1 port of this table (VENOUS_ATLAS) so real
 * TopCoW cases serialise identical geometry; `realTopCoWCases.test.ts` checks both stay in sync.
 */
interface VenousAtlasPoint {
  u: number;
  v: number;
  w: number;
  r: number;
  s?: number;
}

interface VenousAtlasEntry {
  id: string;
  name: string;
  territory: VesselTerritory;
  points: VenousAtlasPoint[];
  /** Optional multi-frequency gyral tortuosity tangent to the cranial vault surface */
  waveAmpMm?: number;
  waveFreq1?: number;
  waveFreq2?: number;
  wavePhase?: number;
  /** Clamp displaced points inside this vault shell fraction (surface cortical veins) */
  vaultClamp?: number;
}

function venousAtlasTable(): VenousAtlasEntry[] {
  const entries: VenousAtlasEntry[] = [];
  const torcula: VenousAtlasPoint = { u: 0.015, v: 0.94, w: -0.33, r: 4.8, s: 0.95 };
  const galen: VenousAtlasPoint = { u: 0, v: 0.2, w: -0.06, r: 2.5 };

  // --- Dural Sinuses (midline) ---
  // Superior Sagittal Sinus: gentle physiological midline undulation arching frontal -> vertex -> torcula
  const sssT = [0.08, 0.35, 0.7, 1.0, 1.35, 1.75, 2.15, 2.55, 2.9, 3.2];
  entries.push({
    id: 'sss',
    name: 'Superior Sagittal Sinus',
    territory: 'right_aca',
    points: [
      ...sssT.map((t) => ({
        u: 0.012 * Math.sin(t * 2.1) + 0.005 * (t / 3.2),
        v: -Math.cos(t),
        w: Math.sin(t) + 0.01 * Math.sin(t * 3.0),
        r: 1.3 + 3.3 * Math.pow(t / 3.42, 1.3),
        s: 0.95,
      })),
      torcula,
    ],
  });

  // --- Deep Venous System (midline + paired) ---
  // Inferior Sagittal Sinus along inferior free margin of falx cerebri -> Straight Sinus / Galen junction
  entries.push({
    id: 'iss',
    name: 'Inferior Sagittal Sinus',
    territory: 'right_aca',
    points: [
      { u: 0.0, v: -0.44, w: 0.42, r: 0.55 },
      { u: 0.004, v: -0.22, w: 0.5, r: 0.8 },
      { u: -0.004, v: 0.02, w: 0.44, r: 1.05 },
      { u: 0.003, v: 0.16, w: 0.24, r: 1.28 },
      { u: 0.0, v: 0.2, w: -0.06, r: 1.45 },
    ],
  });

  for (const side of [-1, 1] as const) {
    const tag = side < 0 ? 'R' : 'L';
    const pOff = side < 0 ? 0.3 : 2.1;

    // Internal Cerebral Vein (foramen of Monro -> velum interpositum -> Vein of Galen)
    entries.push({
      id: `deep_icv_${tag.toLowerCase()}`,
      name: `${tag}-Internal Cerebral Vein`,
      territory: 'posterior',
      points: [
        { u: side * 0.052, v: -0.34, w: 0.04, r: 0.68 },
        { u: side * 0.045, v: -0.16, w: 0.06, r: 0.98 },
        { u: side * 0.028, v: 0.01, w: 0.02, r: 1.24 },
        { u: side * 0.01, v: 0.12, w: -0.02, r: 1.48 },
      ],
      waveAmpMm: 0.7,
      waveFreq1: 2.0,
      waveFreq2: 4.5,
      wavePhase: pOff,
    });

    // Basal Vein of Rosenthal (anterior perforated substance -> around cerebral peduncle -> Galen)
    entries.push({
      id: `deep_rosenthal_${tag.toLowerCase()}`,
      name: `${tag}-Basal Vein of Rosenthal`,
      territory: 'posterior',
      points: [
        { u: side * 0.2, v: -0.26, w: -0.22, r: 0.52 },
        { u: side * 0.22, v: -0.1, w: -0.18, r: 0.78 },
        { u: side * 0.16, v: 0.04, w: -0.13, r: 1.04 },
        { u: side * 0.06, v: 0.14, w: -0.08, r: 1.24 },
        { u: 0.0, v: 0.2, w: -0.06, r: 1.32 },
      ],
      waveAmpMm: 0.9,
      waveFreq1: 2.2,
      waveFreq2: 4.8,
      wavePhase: pOff + 1.1,
    });
  }

  entries.push({
    id: 'galen',
    name: 'Vein of Galen',
    territory: 'posterior',
    points: [
      { u: 0, v: 0.12, w: -0.02, r: 2.0 },
      { u: 0, v: 0.16, w: -0.03, r: 2.25 },
      galen,
    ],
  });

  entries.push({
    id: 'straight_sinus',
    name: 'Straight Sinus',
    territory: 'posterior',
    points: [
      galen,
      { u: 0.006, v: 0.42, w: -0.13, r: 2.8 },
      { u: 0.01, v: 0.68, w: -0.24, r: 3.2 },
      torcula,
    ],
  });

  // --- Bilateral Dural Sinuses, Jugular Outflow & Dense Organic Cortical Venous Arborization ---
  for (const side of [-1, 1] as const) {
    const tag = side < 0 ? 'R' : 'L';
    const sl = tag.toLowerCase();
    const terr: VesselTerritory = side < 0 ? 'right_mca' : 'left_mca';
    const acaTerr: VesselTerritory = side < 0 ? 'right_aca' : 'left_aca';
    const pOff = side < 0 ? 0.5 : 2.7;
    // Slight natural right transverse/sigmoid dominance
    const dom = side < 0 ? 1.04 : 0.92;
    const transverseAt = (a: number, w: number, r: number): VenousAtlasPoint => ({
      u: side * Math.sin(a),
      v: Math.cos(a),
      w,
      r,
      s: 0.95,
    });

    // Transverse Sinus: torcula -> lateral occipital tentorial groove
    entries.push({
      id: `transverse_${sl}`,
      name: `${tag}-Transverse Sinus`,
      territory: terr,
      points: [
        { ...torcula, r: 4.7 * dom },
        transverseAt(0.3, -0.34, 4.5 * dom),
        transverseAt(0.62, -0.39, 4.3 * dom),
        transverseAt(0.95, -0.39, 4.2 * dom),
        transverseAt(1.25, -0.43, 4.0 * dom),
      ],
    });

    // Sigmoid Sinus: transverse-sigmoid junction -> jugular bulb
    entries.push({
      id: `sigmoid_${sl}`,
      name: `${tag}-Sigmoid Sinus`,
      territory: terr,
      points: [
        transverseAt(1.25, -0.43, 4.0 * dom),
        { u: side * 0.92, v: 0.25, w: -0.58, r: 4.2 * dom, s: 0.93 },
        { u: side * 0.66, v: 0.17, w: -0.78, r: 4.5 * dom },
        { u: side * 0.5, v: 0.08, w: -0.92, r: 4.8 * dom },
      ],
    });

    // Internal Jugular Vein: jugular bulb -> upper cervical outflow
    entries.push({
      id: `ijv_${sl}`,
      name: `${tag}-Internal Jugular Vein`,
      territory: terr,
      points: [
        { u: side * 0.5, v: 0.08, w: -0.92, r: 4.8 * dom },
        { u: side * 0.51, v: 0.04, w: -1.14, r: 5.0 * dom },
        { u: side * 0.5, v: 0.01, w: -1.36, r: 5.2 * dom },
        { u: side * 0.49, v: -0.02, w: -1.56, r: 5.3 * dom },
      ],
    });

    // 1. Anterior Frontal Cortical Vein (pial origin -> anterior SSS)
    entries.push({
      id: `cort_front_${sl}`,
      name: `${tag}-Frontal Cortical Vein`,
      territory: acaTerr,
      points: [
        { u: side * 0.64, v: -0.68, w: 0.22, r: 0.42, s: 0.93 },
        { u: side * 0.54, v: -0.64, w: 0.5, r: 0.68, s: 0.93 },
        { u: side * 0.34, v: -0.58, w: 0.72, r: 0.96, s: 0.94 },
        { u: side * 0.03, v: -0.56, w: 0.82, r: 1.24, s: 0.94 },
      ],
      waveAmpMm: 2.3,
      waveFreq1: 2.6,
      waveFreq2: 6.2,
      wavePhase: pOff + 0.2,
      vaultClamp: 0.95,
    });

    // 2. Precentral Cortical Vein (premotor convexity -> anterior-mid SSS)
    entries.push({
      id: `cort_precentral_${sl}`,
      name: `${tag}-Precentral Cortical Vein`,
      territory: terr,
      points: [
        { u: side * 0.84, v: -0.44, w: 0.24, r: 0.44, s: 0.93 },
        { u: side * 0.68, v: -0.36, w: 0.6, r: 0.72, s: 0.93 },
        { u: side * 0.4, v: -0.28, w: 0.84, r: 1.02, s: 0.94 },
        { u: side * 0.03, v: -0.28, w: 0.95, r: 1.3, s: 0.94 },
      ],
      waveAmpMm: 2.5,
      waveFreq1: 3.1,
      waveFreq2: 7.0,
      wavePhase: pOff + 1.4,
      vaultClamp: 0.95,
    });

    // 3. Vein of Trolard (prominent undulating superior anastomotic vein)
    entries.push({
      id: `trolard_${sl}`,
      name: `${tag}-Vein of Trolard`,
      territory: terr,
      points: [
        { u: side * 0.92, v: -0.16, w: 0.14, r: 0.88, s: 0.93 },
        { u: side * 0.78, v: -0.1, w: 0.5, r: 1.08, s: 0.94 },
        { u: side * 0.54, v: -0.12, w: 0.78, r: 1.24, s: 0.94 },
        { u: side * 0.28, v: -0.02, w: 0.94, r: 1.38, s: 0.94 },
        { u: side * 0.03, v: -0.04, w: 0.99, r: 1.5, s: 0.94 },
      ],
      waveAmpMm: 2.6,
      waveFreq1: 2.8,
      waveFreq2: 6.4,
      wavePhase: pOff + 2.3,
      vaultClamp: 0.95,
    });

    // 4. Rolandic Cortical Tributary (postcentral convexity -> upper Trolard / mid-SSS)
    entries.push({
      id: `cort_rolandic_${sl}`,
      name: `${tag}-Rolandic Cortical Vein`,
      territory: terr,
      points: [
        { u: side * 0.88, v: 0.14, w: 0.36, r: 0.42, s: 0.93 },
        { u: side * 0.72, v: 0.18, w: 0.64, r: 0.68, s: 0.93 },
        { u: side * 0.44, v: 0.14, w: 0.86, r: 0.94, s: 0.94 },
        { u: side * 0.04, v: 0.12, w: 0.98, r: 1.18, s: 0.94 },
      ],
      waveAmpMm: 2.4,
      waveFreq1: 3.3,
      waveFreq2: 7.4,
      wavePhase: pOff + 3.1,
      vaultClamp: 0.95,
    });

    // 5. Parietal Cortical Vein (parietal convexity -> posterior-mid SSS)
    entries.push({
      id: `cort_parietal_${sl}`,
      name: `${tag}-Parietal Cortical Vein`,
      territory: terr,
      points: [
        { u: side * 0.82, v: 0.4, w: 0.38, r: 0.44, s: 0.93 },
        { u: side * 0.62, v: 0.48, w: 0.62, r: 0.76, s: 0.94 },
        { u: side * 0.34, v: 0.52, w: 0.78, r: 1.06, s: 0.94 },
        { u: side * 0.03, v: 0.5, w: 0.85, r: 1.32, s: 0.94 },
      ],
      waveAmpMm: 2.5,
      waveFreq1: 2.9,
      waveFreq2: 6.8,
      wavePhase: pOff + 4.0,
      vaultClamp: 0.95,
    });

    // 6. Occipital Cortical Vein (parieto-occipital cortex -> posterior SSS above torcula)
    entries.push({
      id: `cort_occip_${sl}`,
      name: `${tag}-Occipital Cortical Vein`,
      territory: 'posterior',
      points: [
        { u: side * 0.64, v: 0.68, w: 0.24, r: 0.42, s: 0.93 },
        { u: side * 0.46, v: 0.78, w: 0.34, r: 0.68, s: 0.93 },
        { u: side * 0.24, v: 0.84, w: 0.4, r: 0.94, s: 0.94 },
        { u: side * 0.03, v: 0.82, w: 0.46, r: 1.18, s: 0.94 },
      ],
      waveAmpMm: 2.1,
      waveFreq1: 2.7,
      waveFreq2: 6.1,
      wavePhase: pOff + 4.9,
      vaultClamp: 0.95,
    });

    // 7. Superficial Sylvian Vein — Superior Limb (operculum -> sphenoparietal/cavernous)
    entries.push({
      id: `sylvian_sup_${sl}`,
      name: `${tag}-Superficial Sylvian Vein (Sup)`,
      territory: terr,
      points: [
        { u: side * 0.9, v: 0.14, w: 0.18, r: 0.5, s: 0.93 },
        { u: side * 0.94, v: -0.06, w: 0.12, r: 0.78, s: 0.93 },
        { u: side * 0.86, v: -0.28, w: 0.01, r: 1.04, s: 0.93 },
        { u: side * 0.68, v: -0.44, w: -0.1, r: 1.24, s: 0.92 },
      ],
      waveAmpMm: 1.9,
      waveFreq1: 2.5,
      waveFreq2: 5.8,
      wavePhase: pOff + 5.6,
      vaultClamp: 0.94,
    });

    // 8. Superficial Sylvian Vein — Inferior Limb (temporal operculum -> Labbé / Sylvian junction)
    entries.push({
      id: `sylvian_inf_${sl}`,
      name: `${tag}-Superficial Sylvian Vein (Inf)`,
      territory: terr,
      points: [
        { u: side * 0.74, v: -0.36, w: -0.16, r: 0.46, s: 0.92 },
        { u: side * 0.9, v: -0.18, w: -0.06, r: 0.74, s: 0.93 },
        { u: side * 0.95, v: 0.02, w: 0.01, r: 0.98, s: 0.93 },
        { u: side * 0.91, v: 0.22, w: 0.02, r: 1.2, s: 0.93 },
      ],
      waveAmpMm: 1.8,
      waveFreq1: 2.7,
      waveFreq2: 6.0,
      wavePhase: pOff + 0.9,
      vaultClamp: 0.94,
    });

    // 9. Vein of Labbé (prominent undulating inferior anastomotic vein -> Transverse Sinus)
    entries.push({
      id: `labbe_${sl}`,
      name: `${tag}-Vein of Labbé`,
      territory: terr,
      points: [
        { u: side * 0.94, v: -0.12, w: 0.04, r: 0.84, s: 0.93 },
        { u: side * 0.96, v: 0.06, w: -0.11, r: 1.06, s: 0.93 },
        { u: side * 0.92, v: 0.24, w: -0.24, r: 1.26, s: 0.93 },
        { u: side * 0.84, v: 0.42, w: -0.35, r: 1.4, s: 0.94 },
        transverseAt(0.95, -0.39, 1.52),
      ],
      waveAmpMm: 2.3,
      waveFreq1: 2.6,
      waveFreq2: 6.2,
      wavePhase: pOff + 1.9,
      vaultClamp: 0.95,
    });

    // 10. Posterior Temporal Cortical Vein (inferior temporal convexity -> mid Transverse Sinus)
    entries.push({
      id: `cort_temp_${sl}`,
      name: `${tag}-Posterior Temporal Vein`,
      territory: terr,
      points: [
        { u: side * 0.84, v: 0.26, w: -0.1, r: 0.42, s: 0.93 },
        { u: side * 0.78, v: 0.48, w: -0.22, r: 0.66, s: 0.93 },
        { u: side * 0.68, v: 0.64, w: -0.32, r: 0.88, s: 0.94 },
        transverseAt(0.62, -0.39, 1.08),
      ],
      waveAmpMm: 1.9,
      waveFreq1: 2.8,
      waveFreq2: 6.5,
      wavePhase: pOff + 2.8,
      vaultClamp: 0.95,
    });
  }

  return entries;
}

function venousAtlasPointToWorld(p: VenousAtlasPoint, vault: CranialVault): Vec3 {
  let { u, v, w } = p;
  if (p.s !== undefined) {
    const k = p.s / Math.max(1e-6, Math.hypot(u, v, w));
    u *= k;
    v *= k;
    w *= k;
  }
  return {
    x: vault.center.x + u * vault.semiAxes.x,
    y: vault.center.y + v * vault.semiAxes.y,
    z: vault.center.z + w * vault.semiAxes.z,
  };
}

/**
 * Applies multi-frequency gyral tortuosity purely tangent to the cranial vault surface,
 * keeping endpoints locked on their pial origins and dural sinus junctions.
 */
function applyGyralTortuosity(
  points: Vec3[],
  vault: CranialVault,
  ampMm: number,
  freq1: number,
  freq2: number,
  phase: number,
  vaultClamp?: number
): Vec3[] {
  const n = points.length;
  if (n < 4 || ampMm <= 0) return points;
  const { center: vc, semiAxes: va } = vault;
  const out: Vec3[] = [{ ...points[0] }];
  for (let i = 1; i < n - 1; i++) {
    const t = i / (n - 1);
    const p = points[i];
    const tan = norm3(sub3(points[i + 1], points[i - 1]));
    const surfNorm = norm3({
      x: (p.x - vc.x) / va.x,
      y: (p.y - vc.y) / va.y,
      z: (p.z - vc.z) / va.z,
    });
    // Cross product tangent x outward normal stays purely tangent to the cortical convexity
    const bx = tan.y * surfNorm.z - tan.z * surfNorm.y;
    const by = tan.z * surfNorm.x - tan.x * surfNorm.z;
    const bz = tan.x * surfNorm.y - tan.y * surfNorm.x;
    const bLen = Math.hypot(bx, by, bz);
    const env = Math.sin(Math.PI * t);
    const wave =
      ampMm *
      env *
      (0.65 * Math.sin(freq1 * Math.PI * t + phase) +
        0.35 * Math.sin(freq2 * Math.PI * t + phase * 1.7));
    let nx = p.x + (bLen > 1e-5 ? (bx / bLen) * wave : 0);
    let ny = p.y + (bLen > 1e-5 ? (by / bLen) * wave : 0);
    let nz = p.z + (bLen > 1e-5 ? (bz / bLen) * wave : 0);
    if (vaultClamp !== undefined) {
      const rx = (nx - vc.x) / va.x;
      const ry = (ny - vc.y) / va.y;
      const rz = (nz - vc.z) / va.z;
      const rNorm = Math.hypot(rx, ry, rz);
      if (rNorm > vaultClamp) {
        const s = vaultClamp / rNorm;
        nx = vc.x + rx * s * va.x;
        ny = vc.y + ry * s * va.y;
        nz = vc.z + rz * s * va.z;
      }
    }
    out.push({ x: nx, y: ny, z: nz });
  }
  out.push({ ...points[n - 1] });
  return out;
}

/**
 * Builds 34 anatomically arranged 3D LPS cerebral venous sinus & organically undulating cortical/deep
 * vein centrelines (`sss`, `iss`, `straight_sinus`, `galen`, `deep_icv`, `deep_rosenthal`,
 * `transverse`, `sigmoid`, `ijv`, `trolard`, `labbe`, `sylvian_sup/inf`, and frontal/precentral/
 * rolandic/parietal/occipital/temporal cortical veins), fitted to the patient's cranial vault ellipsoid.
 */
export function buildVenousSinusAtlas(vault: CranialVault, stepMm = 2.8): VenousSinusPath[] {
  return venousAtlasTable().map((entry) => {
    const controls: ControlPoint[] = entry.points.map((pt) => ({
      p: venousAtlasPointToWorld(pt, vault),
      r: pt.r,
      segmentName: entry.name,
    }));
    const localStep = entry.waveAmpMm ? Math.min(stepMm, 2.6) : stepMm;
    const sampled = sampleSplinePolyline(controls, localStep);
    const rawPts = sampled.map((sp) => ({ x: sp.p.x, y: sp.p.y, z: sp.p.z }));
    const pts = entry.waveAmpMm
      ? applyGyralTortuosity(
          rawPts,
          vault,
          entry.waveAmpMm,
          entry.waveFreq1 ?? 2.8,
          entry.waveFreq2 ?? 6.2,
          entry.wavePhase ?? 0,
          entry.vaultClamp
        )
      : rawPts;
    return {
      id: entry.id,
      name: entry.name,
      territory: entry.territory,
      points: pts,
      radii: sampled.map((sp) => sp.r),
    };
  });
}
