import type {
  CoaxialSystemState,
  ContrastInjectionState,
  MTICIGrade,
  SimulationState,
  ThrombusState,
  VascularGraph,
  Vec3,
  VesselNode,
  VesselTerritory,
} from '../types/simulation';

// ============================================================================
// Pure 3D Vector & Vascular Graph Geometry Helpers (zero external coupling)
// ============================================================================

export function vec3Add(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function vec3Scale(v: Vec3, s: number): Vec3 {
  return { x: v.x * s, y: v.y * s, z: v.z * s };
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

export function vec3Len(v: Vec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

export function vec3Dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

export function vec3Norm(v: Vec3, fallback: Vec3 = { x: 0, y: 0, z: 1 }): Vec3 {
  const l = Math.hypot(v.x, v.y, v.z);
  if (l < 1e-6) return { ...fallback };
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

export function vec3Lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  const c = Math.max(0, Math.min(1, t));
  return {
    x: a.x + (b.x - a.x) * c,
    y: a.y + (b.y - a.y) * c,
    z: a.z + (b.z - a.z) * c,
  };
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function normalizeAngleDeg(deg: number): number {
  const m = deg % 360;
  return m < 0 ? m + 360 : m;
}

export function shortestAngleDeltaDeg(fromDeg: number, toDeg: number): number {
  let d = normalizeAngleDeg(toDeg) - normalizeAngleDeg(fromDeg);
  if (d > 180) d -= 360;
  if (d < -180) d += 360;
  return d;
}

/**
 * Self-contained BFS collection of all descendant node IDs strictly downstream of `nodeId`.
 */
export function getGraphDescendants(graph: VascularGraph, nodeId: string): string[] {
  const start = graph.nodes[nodeId];
  if (!start) return [];
  const result: string[] = [];
  const visited = new Set<string>([nodeId]);
  const queue: string[] = [];
  for (const childId of start.childrenIds) {
    if (!visited.has(childId)) {
      visited.add(childId);
      queue.push(childId);
    }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    const node = graph.nodes[id];
    if (!node) continue;
    result.push(id);
    for (const childId of node.childrenIds) {
      if (!visited.has(childId)) {
        visited.add(childId);
        queue.push(childId);
      }
    }
  }
  return result;
}

/**
 * Returns the ordered node ID path from `graph.rootNodeId` to `targetNodeId` (inclusive).
 */
export function getPathFromRoot(graph: VascularGraph, targetNodeId: string): string[] {
  const path: string[] = [];
  const visited = new Set<string>();
  let curr: VesselNode | undefined = graph.nodes[targetNodeId];
  while (curr && !visited.has(curr.id)) {
    visited.add(curr.id);
    path.push(curr.id);
    curr = curr.parentId ? graph.nodes[curr.parentId] : undefined;
  }
  path.reverse();
  return path;
}

/**
 * Self-contained clot node collector matching `anatomyGenerator.collectNodesForClot`.
 * Walks distally from `anchorNodeId` along the primary target/widest child path until `lengthMm` is spanned.
 */
export function collectClotNodes(
  graph: VascularGraph,
  anchorNodeId: string,
  lengthMm: number
): string[] {
  const anchor = graph.nodes[anchorNodeId];
  if (!anchor) return [];
  const collected: string[] = [anchor.id];
  const visited = new Set<string>([anchor.id]);
  let curr = anchor;
  let accLength = 0;

  while (accLength < Math.max(2, lengthMm) && curr.childrenIds.length > 0) {
    // Prefer target territory branch first, then widest lumen radius
    const candidates = curr.childrenIds
      .map((cid) => graph.nodes[cid])
      .filter((n): n is VesselNode => Boolean(n) && !visited.has(n.id));
    if (candidates.length === 0) break;

    candidates.sort((a, b) => {
      const targetDiff = (b.isTargetTerritory ? 1 : 0) - (a.isTargetTerritory ? 1 : 0);
      if (targetDiff !== 0) return targetDiff;
      return b.radius - a.radius;
    });

    const next = candidates[0];
    const segLen = Math.max(0.5, vec3Dist(curr.position, next.position));
    collected.push(next.id);
    visited.add(next.id);
    accLength += segLen;
    curr = next;
  }

  return collected;
}

/**
 * Consistent right-handed orthonormal frame (tangent, binormal1, binormal2) in DICOM LPS.
 * Used identically by J-tip torque branch selection and autopilot steering.
 */
export function getVesselOrthonormalFrame(tangent: Vec3): {
  tangent: Vec3;
  binormal1: Vec3;
  binormal2: Vec3;
} {
  const t = vec3Norm(tangent, { x: 0, y: 0, z: 1 });
  // Choose Anterior (-Y) reference unless tangent is nearly parallel to Y, then use Patient Left (+X)
  const ref: Vec3 = Math.abs(t.y) < 0.88 ? { x: 0, y: -1, z: 0 } : { x: 1, y: 0, z: 0 };
  const b1 = vec3Norm(vec3Cross(ref, t), { x: 1, y: 0, z: 0 });
  const b2 = vec3Norm(vec3Cross(t, b1), { x: 0, y: -1, z: 0 });
  return { tangent: t, binormal1: b1, binormal2: b2 };
}

/**
 * Computes the unit 3D direction of the shaped microwire J-tip at `torqueDeg`.
 * Shaped to ~81° radial hook off the vessel tangent so rotating 0..360° cleanly selects
 * shallow, symmetric, 90° T-junction, and acute side branches alike.
 */
export function computeJTipDirection(tangent: Vec3, torqueDeg: number): Vec3 {
  const { tangent: t, binormal1: b1, binormal2: b2 } = getVesselOrthonormalFrame(tangent);
  const rad = (normalizeAngleDeg(torqueDeg) * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const radial: Vec3 = {
    x: b1.x * cos + b2.x * sin,
    y: b1.y * cos + b2.y * sin,
    z: b1.z * cos + b2.z * sin,
  };
  return vec3Norm(vec3Add(vec3Scale(t, 0.15), vec3Scale(radial, 0.9887)), t);
}

/**
 * Estimates the anatomical exit direction of a child branch from `parentNode`,
 * looking ~6 mm down the branch to avoid single-segment discretization noise.
 */
export function getBranchExitDirection(
  graph: VascularGraph,
  parentNode: VesselNode,
  childId: string
): Vec3 {
  const child = graph.nodes[childId];
  if (!child) return parentNode.tangent;
  let lookNode = child;
  let dist = vec3Dist(parentNode.position, child.position);
  let steps = 0;
  while (dist < 6.0 && lookNode.childrenIds.length === 1 && steps < 4) {
    const next = graph.nodes[lookNode.childrenIds[0]];
    if (!next) break;
    dist += vec3Dist(lookNode.position, next.position);
    lookNode = next;
    steps++;
  }
  return vec3Norm(vec3Sub(lookNode.position, parentNode.position), child.tangent);
}

/**
 * Selects which child branch of `bifNode` the J-tip at `torqueDeg` enters.
 */
export function selectBifurcationChild(
  graph: VascularGraph,
  bifNode: VesselNode,
  torqueDeg: number
): {
  selectedChild: VesselNode;
  alternativeChild: VesselNode;
  alignmentScore: number;
} | null {
  const children = bifNode.childrenIds
    .map((id) => graph.nodes[id])
    .filter((n): n is VesselNode => Boolean(n));
  if (children.length < 2) return null;

  const jDir = computeJTipDirection(bifNode.tangent, torqueDeg);

  const scored = children.map((child) => {
    const dir = getBranchExitDirection(graph, bifNode, child.id);
    const alignment = vec3Dot(jDir, dir);
    return { child, alignment };
  });

  scored.sort((a, b) => b.alignment - a.alignment);
  return {
    selectedChild: scored[0].child,
    alternativeChild: scored[1].child,
    alignmentScore: clamp(scored[0].alignment, -1, 1),
  };
}

/**
 * Finds the exact J-tip torque angle (0..360°) that maximizes steering margin into `desiredChildId`.
 */
export function computeOptimalTorqueForBranch(
  graph: VascularGraph,
  bifNode: VesselNode,
  desiredChildId: string
): number {
  const children = bifNode.childrenIds
    .map((id) => graph.nodes[id])
    .filter((n): n is VesselNode => Boolean(n));
  if (children.length < 2) return 0;

  const branchDirs = children.map((c) => ({
    id: c.id,
    dir: getBranchExitDirection(graph, bifNode, c.id),
  }));
  const desired = branchDirs.find((b) => b.id === desiredChildId);
  if (!desired) return 0;

  let bestAngle = 0;
  let bestMargin = -Infinity;

  // Sweep 72 candidate angles (5° resolution) to guarantee global optimum even for asymmetric bifurcations
  for (let deg = 0; deg < 360; deg += 5) {
    const jDir = computeJTipDirection(bifNode.tangent, deg);
    const desiredScore = vec3Dot(jDir, desired.dir);
    let maxOtherScore = -Infinity;
    for (const b of branchDirs) {
      if (b.id === desiredChildId) continue;
      const s = vec3Dot(jDir, b.dir);
      if (s > maxOtherScore) maxOtherScore = s;
    }
    const margin = desiredScore - maxOtherScore;
    if (margin > bestMargin) {
      bestMargin = margin;
      bestAngle = deg;
    }
  }
  return bestAngle;
}

// ============================================================================
// Hemodynamics, Perfusion Flow Factors & Contrast Bolus Advection
// ============================================================================

const ALL_TERRITORIES: VesselTerritory[] = [
  'aorta',
  'right_ica',
  'left_ica',
  'right_eca',
  'left_eca',
  'right_mca',
  'left_mca',
  'right_aca',
  'left_aca',
  'posterior',
];

function createZeroBlushMap(): Record<VesselTerritory, number> {
  const blush = {} as Record<VesselTerritory, number>;
  for (const t of ALL_TERRITORIES) blush[t] = 0;
  return blush;
}

/**
 * Identifies the set of nodes blocked by primary thrombus or secondary distal emboli,
 * plus distance downstream of each blockage for realistic pial collateral trickle.
 */
function buildOcclusionMaps(
  graph: VascularGraph,
  thrombus: ThrombusState
): {
  primaryBlocked: Set<string>;
  clotCoreNodes: Set<string>;
  emboliBlocked: Set<string>;
  downstreamDistMm: Record<string, number>;
} {
  const primaryBlocked = new Set<string>();
  const clotCoreNodes = new Set<string>();
  const emboliBlocked = new Set<string>();
  const downstreamDistMm: Record<string, number> = {};

  const primaryActive =
    thrombus.status === 'occluding' ||
    thrombus.status === 'engaged' ||
    thrombus.status === 'retrieving' ||
    (thrombus.status === 'fragmented' && thrombus.extractionProgress < 0.98);

  if (primaryActive) {
    const seedIds: string[] = [];
    if (thrombus.status === 'retrieving' && graph.nodes[thrombus.currentNodeId]) {
      seedIds.push(thrombus.currentNodeId);
      clotCoreNodes.add(thrombus.currentNodeId);
    } else {
      for (const id of thrombus.coveredNodeIds) {
        if (graph.nodes[id]) {
          seedIds.push(id);
          clotCoreNodes.add(id);
        }
      }
      if (seedIds.length === 0 && graph.nodes[thrombus.anchorNodeId]) {
        seedIds.push(thrombus.anchorNodeId);
        clotCoreNodes.add(thrombus.anchorNodeId);
      }
    }

    const anchorArc =
      graph.nodes[seedIds[0]]?.arcLengthFromRoot ??
      graph.nodes[thrombus.anchorNodeId]?.arcLengthFromRoot ??
      0;

    for (const seedId of seedIds) {
      primaryBlocked.add(seedId);
      downstreamDistMm[seedId] = Math.max(
        0,
        (graph.nodes[seedId]?.arcLengthFromRoot ?? anchorArc) - anchorArc
      );
      for (const descId of getGraphDescendants(graph, seedId)) {
        primaryBlocked.add(descId);
        const dist = Math.max(
          0,
          (graph.nodes[descId]?.arcLengthFromRoot ?? anchorArc) - anchorArc
        );
        downstreamDistMm[descId] =
          downstreamDistMm[descId] !== undefined
            ? Math.min(downstreamDistMm[descId], dist)
            : dist;
      }
    }
  }

  for (const embolusId of thrombus.distalEmboliNodeIds) {
    const eNode = graph.nodes[embolusId];
    if (!eNode) continue;
    emboliBlocked.add(embolusId);
    downstreamDistMm[embolusId] = 0;
    for (const descId of getGraphDescendants(graph, embolusId)) {
      emboliBlocked.add(descId);
      downstreamDistMm[descId] = Math.max(
        0,
        (graph.nodes[descId]?.arcLengthFromRoot ?? eNode.arcLengthFromRoot) -
          eNode.arcLengthFromRoot
      );
    }
  }

  return { primaryBlocked, clotCoreNodes, emboliBlocked, downstreamDistMm };
}

/**
 * Computes per-node blood flow velocity factor (0..1):
 * - 1.0 in patent unobstructed vessels (slightly attenuated by severe stenotic plaque)
 * - Sharp cutoff at occluding thrombus with realistic faint 0.06–0.12 pial collateral trickle to distal cortical tips
 * - Proximal antegrade flow arrest when BGC balloon is inflated (0.04–0.06, or 0.02 with vacuum aspiration)
 * - Downstream occlusion on any secondary distal emboli branches
 */
export function computeNodeFlowFactors(
  graph: VascularGraph,
  thrombus: ThrombusState,
  bgcInflated: boolean,
  bgcTipNodeId: string,
  aspirationOn: boolean
): Record<string, number> {
  const flow: Record<string, number> = {};
  const { primaryBlocked, clotCoreNodes, emboliBlocked, downstreamDistMm } = buildOcclusionMaps(
    graph,
    thrombus
  );

  // Determine BGC flow-arrested subtree
  const bgcArrested = new Set<string>();
  if (bgcInflated && graph.nodes[bgcTipNodeId]) {
    bgcArrested.add(bgcTipNodeId);
    for (const d of getGraphDescendants(graph, bgcTipNodeId)) {
      bgcArrested.add(d);
    }
  }

  // Compute maximum downstream distance for smooth pial collateral gradient
  let maxDownDist = 1;
  for (const d of Object.values(downstreamDistMm)) {
    if (d > maxDownDist) maxDownDist = d;
  }

  for (const nodeId of graph.orderedNodeIds) {
    const node = graph.nodes[nodeId];
    if (!node) continue;

    // 1. Primary thrombus or secondary distal embolus blockage
    if (primaryBlocked.has(nodeId) || emboliBlocked.has(nodeId)) {
      if (clotCoreNodes.has(nodeId) || thrombus.distalEmboliNodeIds.includes(nodeId)) {
        // Immediate clot interface: virtually zero antegrade flow (sharp cutoff!)
        flow[nodeId] = 0.015;
      } else {
        // Distal occluded territory: faint retrograde pial collateral trickle (0.06..0.12 at cortical tips)
        const distNorm = clamp((downstreamDistMm[nodeId] ?? 0) / Math.max(25, maxDownDist), 0, 1);
        const isDistalLeaf = node.childrenIds.length === 0;
        const pialCollateral = isDistalLeaf
          ? 0.09 + 0.03 * distNorm
          : 0.02 + 0.075 * distNorm;
        flow[nodeId] = clamp(pialCollateral, 0.02, 0.12);
      }
      continue;
    }

    // 2. Proximal BGC Balloon Flow Arrest
    if (bgcArrested.has(nodeId)) {
      flow[nodeId] = aspirationOn ? 0.02 : 0.05;
      continue;
    }

    // 3. Normal patent antegrade blood flow (mild damping across heavy calcified stenosis)
    const stenosisDrag = node.calcification ? clamp(1 - node.calcification * 0.22, 0.72, 1.0) : 1.0;
    flow[nodeId] = stenosisDrag;
  }

  return flow;
}

// ============================================================================
// Ford et al. (2005) 7-Harmonic 72 BPM Pulsatile Cerebral Blood Flow Waveform
// ============================================================================

const FORD_A = [-0.152001, -0.111619, 0.043304, 0.028871, 0.002098, -0.027237, -0.000557];
const FORD_B = [0.129013, -0.031435, -0.086106, 0.028263, 0.010177, 0.01216, 0.004821];

/**
 * Evaluates the exact Ford et al. (2005) 7-harmonic 72 BPM ICA volumetric flow waveform:
 * diastole ~0.653, systolic peak ~1.661 at phase 0.27, dicrotic notch ~0.995 at phase 0.50, mean 1.000.
 */
export function evalFord2005Waveform(
  timeSec: number,
  heartRateBpm = 72
): { phase: number; flowFactor: number } {
  const period = 60 / clamp(heartRateBpm, 40, 140);
  const raw = timeSec % period;
  const phase = (raw < 0 ? raw + period : raw) / period;
  let sum = 0;
  const twoPiTau = Math.PI * 2 * phase;
  for (let k = 0; k < 7; k++) {
    const ang = (k + 1) * twoPiTau;
    sum += FORD_A[k] * Math.cos(ang) + FORD_B[k] * Math.sin(ang);
  }
  return {
    phase,
    flowFactor: clamp(1 + 1.6 * sum, 0.45, 2.0),
  };
}

/**
 * Clinical DSA post-processing control helper: updates Pixel-Shift registration (-4..+4 px)
 * and anatomical bone Landmarking mix (0..0.25) cleanly on SimulationState.
 */
export function setDsaPostProcessing(
  state: SimulationState,
  patch: { pixelShiftX?: number; pixelShiftY?: number; landmarkMix?: number }
): SimulationState {
  const prev = state.contrast;
  return {
    ...state,
    contrast: {
      ...prev,
      pixelShiftX:
        patch.pixelShiftX !== undefined ? clamp(patch.pixelShiftX, -4, 4) : (prev.pixelShiftX ?? 0),
      pixelShiftY:
        patch.pixelShiftY !== undefined ? clamp(patch.pixelShiftY, -4, 4) : (prev.pixelShiftY ?? 0),
      landmarkMix:
        patch.landmarkMix !== undefined ? clamp(patch.landmarkMix, 0, 0.25) : (prev.landmarkMix ?? 0.08),
    },
  };
}

/**
 * Initializes clean hemodynamic & contrast state for a new simulation case.
 */
export function createInitialContrastState(
  graph: VascularGraph,
  thrombus: ThrombusState
): ContrastInjectionState {
  const n = graph.orderedNodeIds.length;
  const nodeConcentration: Record<string, number> = {};
  const roadmapConcentrations: Record<string, number> = {};
  for (const nodeId of graph.orderedNodeIds) {
    nodeConcentration[nodeId] = 0;
    roadmapConcentrations[nodeId] = 0;
  }

  const nodeFlowFactor = computeNodeFlowFactors(
    graph,
    thrombus,
    false,
    graph.recommendedAccessNodeId,
    false
  );

  return {
    injecting: false,
    rateMlPerSec: 5.5,
    sourceDevice: 'bgc',
    nodeConcentration,
    nodeFlowFactor,
    capillaryBlush: createZeroBlushMap(),
    roadmapConcentrations,
    roadmapCaptured: false,
    dsaElapsedSec: 0,
    dsaActive: false,
    peakNodeConcentration: {},
    nodeCoreConcentration: new Float32Array(n),
    nodeWallConcentration: new Float32Array(n),
    venousPhaseByTerritory: createZeroBlushMap(),
    refluxIntensity: 0,
    angiographicPhase: 'idle',
    pixelShiftX: 0,
    pixelShiftY: 0,
    landmarkMix: 0.08,
  };
}

/**
 * Selects the active hollow catheter tip node for iodine contrast injection.
 * Uses `contrast.sourceDevice` if inserted; if the operator actively has a hollow catheter selected
 * (e.g., microcatheter for a superselective puff or aspiration catheter), supports it smoothly
 * while defaulting to BGC/aspiration for full-hemisphere diagnostic DSA runs.
 */
function resolveInjectionTipNodeId(
  contrast: ContrastInjectionState,
  coaxial: CoaxialSystemState,
  graph: VascularGraph
): { deviceId: 'bgc' | 'aspiration' | 'microcatheter'; nodeId: string } {
  const preferred = contrast.sourceDevice;
  const preferredDev = coaxial.devices[preferred];
  if (preferredDev && preferredDev.inserted && graph.nodes[preferredDev.tipNodeId]) {
    return { deviceId: preferred, nodeId: preferredDev.tipNodeId };
  }

  // Fallback: most distal inserted hollow catheter
  const hollowOrder: Array<'microcatheter' | 'aspiration' | 'bgc'> = [
    'microcatheter',
    'aspiration',
    'bgc',
  ];
  let best: { deviceId: 'bgc' | 'aspiration' | 'microcatheter'; nodeId: string; ins: number } | null =
    null;
  for (const id of hollowOrder) {
    const dev = coaxial.devices[id];
    if (dev && dev.inserted && graph.nodes[dev.tipNodeId]) {
      if (!best || dev.insertionMm > best.ins) {
        best = { deviceId: id, nodeId: dev.tipNodeId, ins: dev.insertionMm };
      }
    }
  }

  if (best) {
    return { deviceId: best.deviceId, nodeId: best.nodeId };
  }
  return { deviceId: 'bgc', nodeId: graph.recommendedAccessNodeId || graph.rootNodeId };
}

/**
 * Steps real-time iodine contrast bolus advection, cutoff sign, capillary parenchymal blush,
 * and physiological blood washout.
 */
export function stepHemodynamics(
  contrast: ContrastInjectionState,
  graph: VascularGraph,
  coaxial: CoaxialSystemState,
  thrombus: ThrombusState,
  dtSec: number
): ContrastInjectionState {
  const dt = clamp(dtSec, 0.001, 0.1);
  const bgcTipNodeId = coaxial.devices.bgc?.tipNodeId || graph.recommendedAccessNodeId;

  const nodeFlowFactor = computeNodeFlowFactors(
    graph,
    thrombus,
    coaxial.bgcBalloonInflated,
    bgcTipNodeId,
    coaxial.aspirationPumpOn
  );

  const { primaryBlocked, clotCoreNodes, emboliBlocked, downstreamDistMm } = buildOcclusionMaps(
    graph,
    thrombus
  );
  const { deviceId: resolvedSource, nodeId: injNodeId } = resolveInjectionTipNodeId(
    contrast,
    coaxial,
    graph
  );

  // Identify blind-ending proximal occlusion stump (<= 22 mm upstream of active clot on occluded branch)
  const stumpProximal = new Set<string>();
  const clotActive =
    thrombus.status === 'occluding' ||
    thrombus.status === 'engaged' ||
    thrombus.status === 'retrieving';
  if (clotActive && thrombus.coveredNodeIds.length > 0) {
    let curId = thrombus.coveredNodeIds[0];
    let distUp = 0;
    for (let step = 0; step < 14; step++) {
      const curNode = graph.nodes[curId];
      if (!curNode?.parentId) break;
      const parNode = graph.nodes[curNode.parentId];
      if (!parNode) break;
      distUp += Math.max(0.5, vec3Dist(curNode.position, parNode.position));
      if (distUp > 22) break;
      const allChildrenBlocked = parNode.childrenIds.every(
        (cid) => primaryBlocked.has(cid) || stumpProximal.has(cid)
      );
      if (!allChildrenBlocked) {
        if (distUp <= 4) stumpProximal.add(parNode.id);
        break;
      }
      stumpProximal.add(parNode.id);
      curId = parNode.id;
    }
  }

  let maxDownMm = 0;
  for (const d of Object.values(downstreamDistMm)) {
    if (d > maxDownMm) maxDownMm = d;
  }
  const colThreshMm = maxDownMm >= 42 ? 36 : Math.max(16, maxDownMm * 0.62);

  // Copy concentrations for sub-stepped stable advection
  const conc: Record<string, number> = {};
  for (const id of graph.orderedNodeIds) {
    conc[id] = contrast.nodeConcentration[id] ?? 0;
  }

  // Determine effective advection flow (syringe pressure overcomes BGC arrest proximal to clot!)
  const injDescendants = new Set<string>([injNodeId, ...getGraphDescendants(graph, injNodeId)]);
  const bgcArrested = new Set<string>();
  if (coaxial.bgcBalloonInflated && graph.nodes[bgcTipNodeId]) {
    bgcArrested.add(bgcTipNodeId);
    for (const d of getGraphDescendants(graph, bgcTipNodeId)) bgcArrested.add(d);
  }
  const effectiveFlow: Record<string, number> = {};
  for (const id of graph.orderedNodeIds) {
    let f = nodeFlowFactor[id] ?? 1.0;
    const blocked = primaryBlocked.has(id) || emboliBlocked.has(id);
    if (contrast.injecting && !blocked && injDescendants.has(id)) {
      const syringeDrive = clamp(0.45 + contrast.rateMlPerSec * 0.08, 0.55, 1.05);
      f = Math.max(f, syringeDrive);
    }
    effectiveFlow[id] = f;
  }

  // True pulsatile systolic-diastolic contrast mixing ratio ("beading") using Ford (2005) 72 BPM waveform
  const bolusAgeSec = contrast.dsaActive ? contrast.dsaElapsedSec + dt : 0;
  const { flowFactor: cardiacPhi } = evalFord2005Waveform(bolusAgeSec, 72);
  const pulseNorm = clamp((cardiacPhi - 0.65) / 1.01, 0, 1);

  const subSteps = Math.max(2, Math.ceil((260 * dt) / 1.8));
  const subDt = dt / subSteps;
  const targetInjConc = contrast.injecting
    ? (() => {
        const qInj = clamp(contrast.rateMlPerSec, 0.5, 10) * 1e-6;
        const bgcScale = coaxial.bgcBalloonInflated ? 0.08 : 1.0;
        const qBlood = 4.4e-6 * cardiacPhi * (0.34 + 0.92 * pulseNorm) * bgcScale;
        return clamp(qInj / Math.max(1e-9, qInj + 0.55 * qBlood), 0.35, 0.98);
      })()
    : 0;

  const aspTipId = coaxial.devices.aspiration?.inserted ? coaxial.devices.aspiration.tipNodeId : '';
  const aspVacFrac =
    coaxial.aspirationPumpOn && coaxial.vacuumInHg < -10
      ? clamp((-coaxial.vacuumInHg - 10) / 18.5, 0.15, 1)
      : 0;
  const smoothstep = (e0: number, e1: number, x: number): number => {
    const t = clamp((x - e0) / Math.max(1e-5, e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  const injNode = graph.nodes[injNodeId];

  for (let s = 0; s < subSteps; s++) {
    // 1. Apply active syringe bolus at catheter tip (+ retrograde cervical ICA reflux into ipsilateral ECA!)
    if (contrast.injecting && injNode) {
      conc[injNodeId] = conc[injNodeId] + (targetInjConc - conc[injNodeId]) * clamp(18 * subDt, 0, 1);
      if (contrast.rateMlPerSec >= 3.5) {
        const injT = injNode.territory;
        const targetEcaT: VesselTerritory | null =
          injT === 'right_ica' || injT === 'right_mca' || injT === 'right_aca'
            ? 'right_eca'
            : injT === 'left_ica' || injT === 'left_mca' || injT === 'left_aca'
              ? 'left_eca'
              : null;
        let curId = injNodeId;
        let distBack = 0;
        const refluxScale = clamp((contrast.rateMlPerSec - 2.8) * 0.16, 0.14, 0.72);
        for (let hop = 0; hop < 14; hop++) {
          const curNode = graph.nodes[curId];
          if (!curNode?.parentId) break;
          const parNode = graph.nodes[curNode.parentId];
          if (!parNode) break;
          distBack += Math.max(0.8, vec3Dist(curNode.position, parNode.position));
          if (distBack > 46) break;
          const atten = Math.exp(-distBack / 28);
          const cap = hop < 2 ? 0.68 : 0.48;
          const rTarget = Math.min(cap, targetInjConc * refluxScale * atten);
          if (rTarget < 0.05) break;
          if (rTarget > conc[parNode.id]) {
            conc[parNode.id] = conc[parNode.id] + (rTarget - conc[parNode.id]) * clamp(10 * subDt, 0, 1);
          }
          if (targetEcaT) {
            for (const sibId of parNode.childrenIds) {
              if (sibId !== curId && graph.nodes[sibId]?.territory === targetEcaT) {
                const ecaTarget = Math.min(0.46, rTarget * 0.85);
                if (ecaTarget > conc[sibId]) {
                  conc[sibId] = conc[sibId] + (ecaTarget - conc[sibId]) * clamp(10 * subDt, 0, 1);
                }
              }
            }
          }
          curId = parNode.id;
        }
      }
    }

    // 2. Advect downstream in topological order
    const nextConc: Record<string, number> = { ...conc };

    for (const id of graph.orderedNodeIds) {
      const node = graph.nodes[id];
      if (!node) continue;

      if (contrast.injecting && id === injNodeId) {
        continue;
      }

      const parentId = node.parentId;
      const f = effectiveFlow[id] ?? 0;

      // Sharp cutoff at clot core / distal emboli face with 72 BPM meniscus pendulum
      if (clotCoreNodes.has(id) || thrombus.distalEmboliNodeIds.includes(id)) {
        const pConc = parentId ? conc[parentId] ?? 0 : 0;
        const meniscus = Math.min(0.15, pConc * (0.08 + 0.1 * pulseNorm));
        nextConc[id] = conc[id] + (meniscus - conc[id]) * clamp(5.5 * subDt, 0, 1);
        continue;
      }

      // Occluded distal territory: ASITN Grade 2-3 delayed retrograde pial leptomeningeal collaterals
      if (primaryBlocked.has(id) || emboliBlocked.has(id)) {
        const downMm = downstreamDistMm[id] ?? 0;
        const isPialTwig = primaryBlocked.has(id) && maxDownMm >= 20 && downMm >= colThreshMm;
        if (isPialTwig && contrast.dsaActive && bolusAgeSec >= 2.1) {
          const periphDepth = clamp((downMm - colThreshMm) / Math.max(8, maxDownMm - colThreshMm), 0, 1);
          const tOnset = 2.1 + (1 - periphDepth) * 1.05;
          const rise = smoothstep(tOnset, tOnset + 1.45, bolusAgeSec);
          const fall = 1 - smoothstep(4.8, 7.6, bolusAgeSec);
          const colTarget = (0.18 + 0.14 * periphDepth) * rise * fall;
          const rate = colTarget > conc[id] ? 1.4 : 0.55;
          nextConc[id] = conc[id] + (colTarget - conc[id]) * clamp(rate * subDt, 0, 1);
        } else {
          nextConc[id] = Math.max(0, conc[id] - conc[id] * 0.9 * subDt);
        }
        continue;
      }

      // Patent vessel segment: realistic velocity scaled by vessel lumen, blood flow & organic ±14% dispersion
      const parent = parentId ? graph.nodes[parentId] : undefined;
      if (!parent) {
        nextConc[id] = Math.max(0, conc[id] * Math.exp(-3.2 * subDt));
        continue;
      }

      const ds = Math.max(1.2, vec3Dist(parent.position, node.position));
      const radiusFactor = clamp(0.65 + (node.radius / 2.2) * 0.55, 0.55, 1.35);
      let hash = 0;
      for (let ci = 0; ci < id.length; ci++) hash = (hash * 31 + id.charCodeAt(ci)) & 0xffff;
      const disp = 0.86 + ((hash % 1000) / 1000) * 0.28;
      const velocityMmPerSec = 175 * radiusFactor * f * disp;

      const cUp = conc[parentId!] ?? 0;
      let alpha = clamp((velocityMmPerSec * subDt) / ds, 0, 0.82);

      const isStump = stumpProximal.has(id);
      const isBgcStag = bgcArrested.has(id) && !contrast.injecting && aspVacFrac <= 0;
      if (isStump && !contrast.injecting && cUp < conc[id]) {
        alpha *= 0.28;
      }

      let washoutDecay = isBgcStag ? 0.035 : f < 0.15 ? 0.16 : 0.32 * f;
      if (isStump && !contrast.injecting) {
        washoutDecay /= 3.2;
      }
      let updated = conc[id] + alpha * (cUp - conc[id]) - washoutDecay * conc[id] * subDt;

      if (aspVacFrac > 0 && id === aspTipId && !contrast.injecting) {
        updated *= Math.exp(-3.5 * aspVacFrac * subDt);
      }

      if (!contrast.injecting && !isBgcStag && cUp < 0.02 && f >= 0.4) {
        const clearRate = isStump ? 1.15 / 3.2 : 1.15;
        updated *= Math.exp(-clearRate * f * subDt);
      }

      nextConc[id] = clamp(updated, 0, 1);
    }

    for (const id of graph.orderedNodeIds) {
      conc[id] = nextConc[id] < 0.002 ? 0 : nextConc[id];
    }
  }

  // 3. Update 2-layer parabolic core/wall profiles, retrograde reflux, capillary blush & venous drainage
  const n = graph.orderedNodeIds.length;
  const nodeCoreConcentration = new Float32Array(n);
  const nodeWallConcentration = new Float32Array(n);
  const prevWall = contrast.nodeWallConcentration;
  let peakArterial = 0;

  for (let i = 0; i < n; i++) {
    const id = graph.orderedNodeIds[i];
    const c = conc[id] ?? 0;
    if (c > peakArterial) peakArterial = c;
    const prevW = prevWall && prevWall.length === n ? prevWall[i] : c * 0.85;
    // Fast parabolic core leads bolus; slow endothelial wall layer trails & washes out gently
    const wallVal = clamp(prevW + (c - prevW) * clamp(dt * (c > prevW ? 3.2 : 1.15), 0, 1), 0, 1);
    const coreVal = clamp(c * 1.12 - wallVal * 0.12, 0, 1);
    nodeCoreConcentration[i] = coreVal < 0.002 ? 0 : coreVal;
    nodeWallConcentration[i] = wallVal < 0.002 ? 0 : wallVal;
  }

  const prevReflux = contrast.refluxIntensity ?? 0;
  const targetReflux =
    contrast.injecting && contrast.rateMlPerSec >= 3.8
      ? clamp(((contrast.rateMlPerSec - 3.4) / 4.2) * (thrombus.status === 'occluding' ? 1.15 : 0.72), 0.12, 0.95)
      : 0;
  const refluxIntensity = clamp(
    prevReflux + (targetReflux - prevReflux) * clamp(dt * 6.5, 0, 1),
    0,
    1
  );

  const territorySum: Record<VesselTerritory, number> = createZeroBlushMap();
  const territoryCount: Record<VesselTerritory, number> = createZeroBlushMap();

  for (const id of graph.orderedNodeIds) {
    const node = graph.nodes[id];
    if (!node) continue;
    if (node.radius <= 1.45 || node.childrenIds.length === 0) {
      const f = nodeFlowFactor[id] ?? 0;
      const perfusedConc = f > 0.2 ? conc[id] * f : 0;
      territorySum[node.territory] += perfusedConc;
      territoryCount[node.territory] += 1;
    }
  }

  const capillaryBlush = createZeroBlushMap();
  const venousPhaseByTerritory = createZeroBlushMap();
  const prevVenous = contrast.venousPhaseByTerritory ?? createZeroBlushMap();
  const injTerritory = graph.nodes[injNodeId]?.territory ?? 'right_ica';
  const injIsRight =
    injTerritory === 'right_ica' ||
    injTerritory === 'right_mca' ||
    injTerritory === 'right_aca' ||
    injTerritory === 'right_eca';
  const injIsLeft =
    injTerritory === 'left_ica' ||
    injTerritory === 'left_mca' ||
    injTerritory === 'left_aca' ||
    injTerritory === 'left_eca';
  const injIsPost = injTerritory === 'posterior';

  // Strict physiological microvascular transit timing: venous phase stays 0.0 during Arterial Phase (< 3.45s)
  const bolusT = contrast.dsaActive ? contrast.dsaElapsedSec + dt : 0;
  const capGate = contrast.dsaActive ? smoothstep(1.3, 2.3, bolusT) : 1.0;
  const venGate = contrast.dsaActive
    ? bolusT >= 3.45
      ? smoothstep(3.45, 4.35, bolusT)
      : 0
    : 0;

  let maxCap = 0;
  let maxVen = 0;
  let ipsiVenPeak = 0;

  for (const terr of ALL_TERRITORIES) {
    const prevCap = contrast.capillaryBlush[terr] ?? 0;
    const arterialDrive = territoryCount[terr] > 0 ? territorySum[terr] / territoryCount[terr] : 0;
    const capRate = arterialDrive > prevCap ? 1.05 : 0.38;
    const rawCap = prevCap + (arterialDrive - prevCap) * clamp(capRate * dt, 0, 1);
    const nextCap = rawCap * capGate;
    capillaryBlush[terr] = nextCap < 0.002 ? 0 : clamp(nextCap, 0, 0.95);
    if (capillaryBlush[terr] > maxCap) maxCap = capillaryBlush[terr];

    if (venGate <= 0) {
      venousPhaseByTerritory[terr] = 0;
    } else {
      const isRightT =
        terr === 'right_ica' || terr === 'right_mca' || terr === 'right_aca' || terr === 'right_eca';
      const isLeftT =
        terr === 'left_ica' || terr === 'left_mca' || terr === 'left_aca' || terr === 'left_eca';
      const hemiWeight = injIsRight
        ? isRightT
          ? 1.0
          : terr === 'posterior'
            ? 0.25
            : 0.18
        : injIsLeft
          ? isLeftT
            ? 1.0
            : terr === 'posterior'
              ? 0.25
              : 0.18
          : injIsPost
            ? terr === 'posterior'
              ? 1.0
              : 0.3
            : 1.0;
      const pv = prevVenous[terr] ?? 0;
      const venDrive = capillaryBlush[terr] * 1.25 * venGate * hemiWeight;
      const venRate = venDrive > pv ? 0.85 : 0.26;
      const nextVen = pv + (venDrive - pv) * clamp(venRate * dt, 0, 1);
      venousPhaseByTerritory[terr] = nextVen < 0.002 ? 0 : clamp(nextVen, 0, 0.92);
      if (
        (injIsRight && isRightT) ||
        (injIsLeft && isLeftT) ||
        (injIsPost && terr === 'posterior') ||
        (!injIsRight && !injIsLeft && !injIsPost)
      ) {
        if (venousPhaseByTerritory[terr] > ipsiVenPeak) ipsiVenPeak = venousPhaseByTerritory[terr];
      }
    }
  }

  for (const terr of ALL_TERRITORIES) {
    const isContra =
      (injIsRight &&
        (terr === 'left_ica' || terr === 'left_mca' || terr === 'left_aca' || terr === 'left_eca')) ||
      (injIsLeft &&
        (terr === 'right_ica' || terr === 'right_mca' || terr === 'right_aca' || terr === 'right_eca'));
    if (isContra) {
      venousPhaseByTerritory[terr] = Math.min(venousPhaseByTerritory[terr], ipsiVenPeak * 0.22);
    }
    if (venousPhaseByTerritory[terr] > maxVen) maxVen = venousPhaseByTerritory[terr];
  }

  const angiographicPhase: 'idle' | 'arterial' | 'capillary' | 'venous' =
    peakArterial > 0.22 && (contrast.injecting || bolusT < 2.6 || peakArterial >= maxCap * 0.95)
      ? 'arterial'
      : maxVen >= 0.08 && bolusT >= 4.0 && maxVen >= maxCap * 0.75
        ? 'venous'
        : maxCap >= 0.08
          ? 'capillary'
          : maxVen >= 0.05
            ? 'venous'
            : peakArterial > 0.05
              ? 'arterial'
              : 'idle';

  // 4. Advance DSA acquisition timer if active
  let dsaActive = contrast.dsaActive;
  let dsaElapsedSec = contrast.dsaElapsedSec;
  if (dsaActive) {
    dsaElapsedSec += dt;
    if (!contrast.injecting && dsaElapsedSec > 8.5 && peakArterial < 0.05 && maxVen < 0.05) {
      dsaActive = false;
    }
  }

  // Update Siemens Peak Opacification (Max-Hold) across patent arterial vessels & proximal stump
  const peakNodeConcentration: Record<string, number> = {
    ...(contrast.peakNodeConcentration ?? {}),
  };
  for (const id of graph.orderedNodeIds) {
    const c = conc[id] ?? 0;
    if (c > 0.02 && (!primaryBlocked.has(id) || c > 0.4)) {
      const prevP = peakNodeConcentration[id] ?? 0;
      if (c > prevP) peakNodeConcentration[id] = c;
    }
  }

  return {
    ...contrast,
    sourceDevice: resolvedSource,
    nodeConcentration: conc,
    peakNodeConcentration,
    nodeFlowFactor,
    capillaryBlush,
    nodeCoreConcentration,
    nodeWallConcentration,
    venousPhaseByTerritory,
    refluxIntensity,
    angiographicPhase,
    dsaActive,
    dsaElapsedSec,
  };
}

/**
 * Captures Peak Opacification (Max-Hold) arterial snapshot for ClearRoadmap mode.
 * Reads from `peakNodeConcentration` (falling back to instantaneous `nodeConcentration` only if empty
 * or < 0.15 peak, and finally patent `nodeFlowFactor` if no contrast has been injected yet) so pressing
 * Roadmap (`R`) at ANY point during or after a DSA run preserves the complete ICA -> Siphon -> M1 tree!
 */
export function captureRoadmapMask(contrast: ContrastInjectionState): ContrastInjectionState {
  const peakMap = contrast.peakNodeConcentration ?? {};
  let maxPeakConc = 0;
  for (const val of Object.values(peakMap)) {
    if (val > maxPeakConc) maxPeakConc = val;
  }

  let maxLiveConc = 0;
  for (const val of Object.values(contrast.nodeConcentration)) {
    if (val > maxLiveConc) maxLiveConc = val;
  }

  const roadmapConcentrations: Record<string, number> = {};

  if (maxPeakConc >= 0.15) {
    const keys = new Set([
      ...Object.keys(contrast.nodeConcentration),
      ...Object.keys(peakMap),
    ]);
    for (const nodeId of keys) {
      const held = Math.max(peakMap[nodeId] ?? 0, contrast.nodeConcentration[nodeId] ?? 0);
      roadmapConcentrations[nodeId] = clamp(held * 1.15, 0, 1);
    }
  } else if (maxLiveConc >= 0.16) {
    for (const [nodeId, liveVal] of Object.entries(contrast.nodeConcentration)) {
      const prev = contrast.roadmapConcentrations[nodeId] ?? 0;
      roadmapConcentrations[nodeId] = clamp(Math.max(prev * 0.5, liveVal * 1.18), 0, 1);
    }
  } else {
    // Graceful pre-clot fallback roadmap from patent vessels
    for (const [nodeId, flow] of Object.entries(contrast.nodeFlowFactor)) {
      roadmapConcentrations[nodeId] = flow >= 0.35 ? 0.8 : 0;
    }
  }

  return {
    ...contrast,
    roadmapConcentrations,
    roadmapCaptured: true,
  };
}

/**
 * Computes target-territory reperfusion percentage (0..100%) and accurate modified TICI grade:
 * - '0'  (< 5%)
 * - '1'  (5–14%)
 * - '2a' (15–49%)
 * - '2b' (50–89%)
 * - '2c' (90–98%)
 * - '3'  (≥ 99%)
 */
export function computeReperfusionAndMTICI(
  graph: VascularGraph,
  thrombus: ThrombusState,
  nodeFlowFactor: Record<string, number>
): { reperfusionPercent: number; mticiGrade: MTICIGrade } {
  let targetNodeIds: string[] = [];

  for (const nodeId of graph.orderedNodeIds) {
    if (graph.nodes[nodeId]?.isTargetTerritory) {
      targetNodeIds.push(nodeId);
    }
  }

  // Fallback for custom imported graphs without explicit isTargetTerritory flags
  if (targetNodeIds.length === 0) {
    const fallbackSet = new Set<string>();
    for (const id of thrombus.coveredNodeIds) {
      if (graph.nodes[id]) fallbackSet.add(id);
    }
    if (graph.nodes[thrombus.anchorNodeId]) {
      fallbackSet.add(thrombus.anchorNodeId);
      for (const d of getGraphDescendants(graph, thrombus.anchorNodeId)) {
        fallbackSet.add(d);
      }
    }
    targetNodeIds = Array.from(fallbackSet);
  }

  if (targetNodeIds.length === 0) {
    const extracted = thrombus.status === 'extracted';
    return {
      reperfusionPercent: extracted ? 100 : 0,
      mticiGrade: extracted ? '3' : '0',
    };
  }

  let perfusedSum = 0;
  for (const id of targetNodeIds) {
    const flow = nodeFlowFactor[id] ?? 0;
    // Faint <= 0.14 pial collateral trickle does NOT count as antegrade reperfusion
    if (flow > 0.15) {
      perfusedSum += clamp((flow - 0.15) / 0.7, 0, 1);
    }
  }

  let rawPercent = (perfusedSum / targetNodeIds.length) * 100;

  // Partial antegrade penetration past proximal clot when engaged/retrieving (mTICI 1)
  if (rawPercent < 5 && (thrombus.status === 'engaged' || thrombus.status === 'retrieving')) {
    if (thrombus.engagement >= 0.85 || thrombus.extractionProgress >= 0.25) {
      rawPercent = Math.max(rawPercent, 6 + thrombus.extractionProgress * 8);
    }
  }

  const reperfusionPercent = clamp(Math.round(rawPercent), 0, 100);

  let mticiGrade: MTICIGrade;
  if (reperfusionPercent >= 99) {
    mticiGrade = '3';
  } else if (reperfusionPercent >= 90) {
    mticiGrade = '2c';
  } else if (reperfusionPercent >= 50) {
    mticiGrade = '2b';
  } else if (reperfusionPercent >= 15) {
    mticiGrade = '2a';
  } else if (reperfusionPercent >= 5) {
    mticiGrade = '1';
  } else {
    mticiGrade = '0';
  }

  return { reperfusionPercent, mticiGrade };
}
