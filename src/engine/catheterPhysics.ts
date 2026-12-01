import type {
  ArterialDeformationState,
  ClinicalCase,
  CoaxialSystemState,
  DeviceCurvePoint,
  DeviceId,
  DeviceState,
  PerforationState,
  SafetyWarning,
  SimulationState,
  ThrombusState,
  VascularGraph,
  VasospasmState,
  Vec3,
  VesselNode,
  WallBulgeContact,
} from '../types/simulation';
import {
  clamp,
  collectClotNodes,
  getGraphDescendants,
  getPathFromRoot,
  getVesselOrthonormalFrame,
  normalizeAngleDeg,
  selectBifurcationChild,
  shortestAngleDeltaDeg,
  vec3Add,
  vec3Dist,
  vec3Dot,
  vec3Len,
  vec3Lerp,
  vec3Norm,
  vec3Scale,
  vec3Sub,
} from './hemodynamics';
import { stepThrombectomyInteraction } from './thrombectomyEngine';
import { updateProcedureMetrics } from './metricsEngine';
import { stepCoupledPhysicsBridge, type WallContactPushInput } from './wasmPhysicsBridge';

export interface SimulationInputs {
  advanceSpeedMmPerSec: number;
  torqueSpeedDegPerSec: number;
  injectingContrast: boolean;
  contrastRateMlPerSec: number;
  fluoroPedalDown: boolean;
  dsaTriggered?: boolean;
}

export interface PhysicsEvent {
  severity: 'info' | 'warning' | 'critical';
  code: string;
  message: string;
}

const STENT_WORKING_LENGTH_MM = 20;

const DEVICE_SPECS: Record<
  DeviceId,
  {
    name: string;
    shortName: string;
    modelName: string;
    outerDiameterMm: number;
    color: string;
    capstanMu: number;
    baseFrictionN: number;
  }
> = {
  bgc: {
    name: 'Balloon Guide Catheter',
    shortName: 'BGC 8F',
    modelName: 'FlowGate2 8F BGC',
    outerDiameterMm: 2.7,
    color: '#38bdf8',
    capstanMu: 0.3,
    baseFrictionN: 1.4,
  },
  aspiration: {
    name: 'Aspiration Catheter',
    shortName: 'ASP 6F',
    modelName: 'SOFIA Plus 6F',
    outerDiameterMm: 2.1,
    color: '#818cf8',
    capstanMu: 0.24,
    baseFrictionN: 1.0,
  },
  microcatheter: {
    name: 'Microcatheter',
    shortName: 'MC 0.021"',
    modelName: 'Phenom 21',
    outerDiameterMm: 0.85,
    color: '#34d399',
    capstanMu: 0.16,
    baseFrictionN: 0.55,
  },
  microwire: {
    name: 'Microguidewire',
    shortName: 'Wire 0.014"',
    modelName: 'Synchro-2 0.014"',
    outerDiameterMm: 0.36,
    color: '#fbbf24',
    capstanMu: 0.11,
    baseFrictionN: 0.3,
  },
  stentriever: {
    name: 'Stent Retriever',
    shortName: 'Stent 4×20',
    modelName: 'Solitaire X 4×20mm',
    outerDiameterMm: 0.45,
    color: '#f472b6',
    capstanMu: 0.14,
    baseFrictionN: 0.45,
  },
};

// ============================================================================
// Internal Geometry, Live Deformed Lumen & v9 Elastic J-Tip Helpers
// ============================================================================

const R_WIRE_MM = 0.26; // Synchro-2 0.014" (0.18 mm radius) + 0.08 mm endothelial clearance cushion
const graphIndexCache = new WeakMap<VascularGraph, Map<string, number>>();

function getGraphNodeIndexMap(graph: VascularGraph): Map<string, number> {
  let map = graphIndexCache.get(graph);
  if (!map || map.size !== graph.orderedNodeIds.length) {
    map = new Map<string, number>();
    for (let i = 0; i < graph.orderedNodeIds.length; i++) {
      map.set(graph.orderedNodeIds[i], i);
    }
    graphIndexCache.set(graph, map);
  }
  return map;
}

function getLiveNodePosition(
  graph: VascularGraph,
  idxMap: Map<string, number>,
  deformedPositions: Float32Array | undefined,
  nodeId: string
): Vec3 {
  const node = graph.nodes[nodeId];
  if (!node) return { x: 0, y: 0, z: 0 };
  if (deformedPositions && deformedPositions.length === graph.orderedNodeIds.length * 3) {
    const idx = idxMap.get(nodeId);
    if (idx !== undefined) {
      return {
        x: deformedPositions[idx * 3],
        y: deformedPositions[idx * 3 + 1],
        z: deformedPositions[idx * 3 + 2],
      };
    }
  }
  return { ...node.position };
}

function buildVasospasmRadiusMultipliers(
  graph: VascularGraph,
  vasospasm: VasospasmState | undefined
): Map<string, number> | null {
  if (!vasospasm?.active || vasospasm.severity <= 0.02 || vasospasm.affectedNodeIds.length === 0) {
    return null;
  }
  const map = new Map<string, number>();
  const primaryMul = clamp(1 - vasospasm.severity * 0.72, 0.28, 1);
  const neighborMul = clamp(1 - vasospasm.severity * 0.36, 0.5, 1);
  for (const id of vasospasm.affectedNodeIds) {
    map.set(id, primaryMul);
  }
  for (const id of vasospasm.affectedNodeIds) {
    const node = graph.nodes[id];
    if (!node) continue;
    if (node.parentId && !map.has(node.parentId)) map.set(node.parentId, neighborMul);
    for (const cid of node.childrenIds) {
      if (!map.has(cid)) map.set(cid, neighborMul);
    }
  }
  return map;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Exact directional radial wall bulge evaluator matching `VascularTwin3D.tsx` & `webglAngioRenderer.ts`.
 */
export function evalDirectionalWallBulgeMm(
  pointOnCenterline: Vec3,
  radialDir: Vec3,
  wallContacts: WallBulgeContact[] | undefined
): number {
  if (!wallContacts || wallContacts.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < wallContacts.length; i++) {
    const c = wallContacts[i];
    if (c.bulgeMm <= 1e-4) continue;
    const dist = vec3Dist(pointOnCenterline, c.position);
    const rInf = Math.max(1.0, c.radiusOfInfluenceMm);
    if (dist >= rInf) continue;
    const wSpatial = smoothstep(1, 0, dist / rInf);
    const align = Math.max(0, vec3Dot(radialDir, c.normal));
    if (align <= 0) continue;
    total += c.bulgeMm * (wSpatial * wSpatial) * Math.pow(align, 1.25);
  }
  return total;
}

export interface LiveDeviceGeometryContext {
  positions?: Float32Array;
  vasospasm?: VasospasmState;
  wallContacts?: WallBulgeContact[];
  deviceId?: DeviceId;
}

/**
 * Computes monotonic cumulative arc lengths along a node path, aligning with `arcLengthFromRoot`
 * while staying safe even if a custom segmented graph has tiny arcLength rounding gaps.
 */
function computePathArcs(graph: VascularGraph, pathNodeIds: string[]): number[] {
  const arcs: number[] = [];
  for (let i = 0; i < pathNodeIds.length; i++) {
    const node = graph.nodes[pathNodeIds[i]];
    if (!node) {
      arcs.push(i === 0 ? 0 : arcs[i - 1] + 1);
      continue;
    }
    if (i === 0) {
      arcs.push(node.arcLengthFromRoot);
    } else {
      const prevNode = graph.nodes[pathNodeIds[i - 1]];
      const segDist = prevNode ? Math.max(0.25, vec3Dist(prevNode.position, node.position)) : 1.0;
      const expected = arcs[i - 1] + segDist;
      // Trust node.arcLengthFromRoot when strictly increasing, otherwise accumulate geometrically
      arcs.push(node.arcLengthFromRoot > arcs[i - 1] + 0.05 ? node.arcLengthFromRoot : expected);
    }
  }
  return arcs;
}

/**
 * Trims/samples a device along `rawPathNodeIds` to exact `insertionMm` and constructs smooth 3D
 * `curvePoints` directly on live deformed lumen coordinates (with strict mathematical zero-escape
 * radial clamping against live vessel radius + directional wall bulge).
 */
export function buildDeviceGeometry(
  graph: VascularGraph,
  rawPathNodeIds: string[],
  insertionMm: number,
  outerDiameterMm: number,
  buckling: boolean,
  liveCtx?: LiveDeviceGeometryContext
): {
  pathNodeIds: string[];
  insertionMm: number;
  tipNodeId: string;
  tipSubT: number;
  tipPosition: Vec3;
  curvePoints: DeviceCurvePoint[];
  maxWallContact: number;
  cumulativeTurningRad: number;
  peakBendContact: WallContactPushInput | null;
} {
  const validPath = rawPathNodeIds.filter((id) => Boolean(graph.nodes[id]));
  if (validPath.length === 0) {
    const root = graph.nodes[graph.rootNodeId] ?? Object.values(graph.nodes)[0];
    return {
      pathNodeIds: root ? [root.id] : [],
      insertionMm: 0,
      tipNodeId: root?.id ?? '',
      tipSubT: 0,
      tipPosition: root ? { ...root.position } : { x: 0, y: 0, z: 0 },
      curvePoints: root
        ? [{ position: { ...root.position }, nodeId: root.id, radiusMm: root.radius, wallContact: 0 }]
        : [],
      maxWallContact: 0,
      cumulativeTurningRad: 0,
      peakBendContact: null,
    };
  }

  const idxMap = getGraphNodeIndexMap(graph);
  const livePos = liveCtx?.positions;
  const spasmMulMap = buildVasospasmRadiusMultipliers(graph, liveCtx?.vasospasm);
  const wallContacts = liveCtx?.wallContacts;

  const nodePos = (id: string): Vec3 => getLiveNodePosition(graph, idxMap, livePos, id);
  const nodeRad = (id: string): number => {
    const r = graph.nodes[id]?.radius ?? 1.0;
    return spasmMulMap ? r * (spasmMulMap.get(id) ?? 1) : r;
  };

  const arcs = computePathArcs(graph, validPath);
  const minArc = arcs[0];
  const maxArc = arcs[arcs.length - 1];
  const clampedIns = clamp(insertionMm, minArc, maxArc);

  // Locate segment [segIdx, segIdx + 1] containing clampedIns
  let segIdx = 0;
  for (let i = 0; i < arcs.length - 1; i++) {
    if (clampedIns >= arcs[i] - 1e-4) {
      segIdx = i;
    } else {
      break;
    }
  }

  let trimmedPath: string[];
  let tipNodeId: string;
  let tipSubT: number;
  let tipPosition: Vec3;

  if (validPath.length === 1 || clampedIns <= arcs[0] + 1e-4) {
    trimmedPath = [validPath[0]];
    tipNodeId = validPath[0];
    tipSubT = 0;
    tipPosition = nodePos(tipNodeId);
  } else {
    const a0 = arcs[segIdx];
    const a1 = arcs[segIdx + 1];
    const span = Math.max(1e-4, a1 - a0);
    const t = clamp((clampedIns - a0) / span, 0, 1);

    if (t >= 0.999) {
      trimmedPath = validPath.slice(0, segIdx + 2);
      tipNodeId = validPath[segIdx + 1];
      tipSubT = 0;
      tipPosition = nodePos(tipNodeId);
    } else if (t <= 0.001) {
      trimmedPath = validPath.slice(0, segIdx + 1);
      tipNodeId = validPath[segIdx];
      tipSubT = 0;
      tipPosition = nodePos(tipNodeId);
    } else {
      trimmedPath = validPath.slice(0, segIdx + 2);
      tipNodeId = validPath[segIdx];
      tipSubT = t;
      tipPosition = vec3Lerp(nodePos(validPath[segIdx]), nodePos(validPath[segIdx + 1]), t);
    }
  }

  // Assemble live deformed centerline stations from root up to tipPosition
  interface Station {
    pos: Vec3;
    nodeId: string;
    radius: number;
    arc: number;
    calcification: number;
    curvature: number;
  }

  const stations: Station[] = [];
  const fullNodesCount = tipSubT > 0 ? trimmedPath.length - 1 : trimmedPath.length;
  for (let i = 0; i < fullNodesCount; i++) {
    const id = trimmedPath[i];
    const n = graph.nodes[id];
    stations.push({
      pos: nodePos(id),
      nodeId: id,
      radius: nodeRad(id),
      arc: arcs[i],
      calcification: n.calcification ?? 0,
      curvature: n.curvature,
    });
  }

  if (tipSubT > 0) {
    const idA = trimmedPath[trimmedPath.length - 2];
    const idB = trimmedPath[trimmedPath.length - 1];
    const nA = graph.nodes[idA];
    const nB = graph.nodes[idB];
    const rA = nodeRad(idA);
    const rB = nodeRad(idB);
    stations.push({
      pos: tipPosition,
      nodeId: tipSubT >= 0.5 ? idB : idA,
      radius: rA + (rB - rA) * tipSubT,
      arc: clampedIns,
      calcification: (nA.calcification ?? 0) * (1 - tipSubT) + (nB.calcification ?? 0) * tipSubT,
      curvature: nA.curvature * (1 - tipSubT) + nB.curvature * tipSubT,
    });
  }

  // Compute strictly lumen-clamped outer-curve eccentricity, Capstan turning angle & peak bend contact
  const curvePoints: DeviceCurvePoint[] = [];
  let maxWallContact = 0;
  let cumulativeTurningRad = 0;
  let peakBendContact: WallContactPushInput | null = null;
  let peakBendDemand = 0;

  for (let i = 0; i < stations.length; i++) {
    const st = stations[i];
    let latVec: Vec3 = { x: 0, y: 0, z: 0 };
    let wallContact = clamp((outerDiameterMm / Math.max(0.3, st.radius * 2)) * 0.45, 0, 1);

    const rDevEff =
      liveCtx?.deviceId === 'microwire'
        ? R_WIRE_MM
        : Math.min(outerDiameterMm * 0.5, st.radius * 0.78);

    // Local centerline tangent for strict orthogonal radial projection
    const tLocal =
      i > 0 && i < stations.length - 1
        ? vec3Norm(vec3Sub(stations[i + 1].pos, stations[i - 1].pos))
        : i > 0
          ? vec3Norm(vec3Sub(st.pos, stations[i - 1].pos))
          : stations.length > 1
            ? vec3Norm(vec3Sub(stations[1].pos, st.pos))
            : graph.nodes[st.nodeId]?.tangent ?? { x: 0, y: 0, z: 1 };

    if (i > 0 && i < stations.length - 1) {
      const tIn = vec3Norm(vec3Sub(st.pos, stations[i - 1].pos));
      const tOut = vec3Norm(vec3Sub(stations[i + 1].pos, st.pos));
      const dot = clamp(vec3Dot(tIn, tOut), -1, 1);
      const turnAngle = Math.acos(dot);
      cumulativeTurningRad += turnAngle;

      // Vector pointing toward the OUTER wall of the curve: tIn - tOut
      const outerRaw = vec3Sub(tIn, tOut);
      const bendMag = vec3Len(outerRaw);
      if (bendMag > 0.015) {
        const outerDir = vec3Scale(outerRaw, 1 / bendMag);
        const clearance = Math.max(0.02, st.radius - rDevEff);
        const stiffnessGain = 1.15 + outerDiameterMm * 0.55;
        const eccentricFrac = clamp(bendMag * stiffnessGain + st.curvature * 1.4, 0, 0.85);
        const offsetMm = clearance * eccentricFrac * 0.72;
        latVec = vec3Add(latVec, vec3Scale(outerDir, offsetMm));
        wallContact = clamp(
          Math.max(wallContact, eccentricFrac * 0.85 + st.calcification * 0.35),
          0,
          1
        );

        // Emit subtle outer-bend catheter contact for stiff catheters at tight bends
        if (
          liveCtx?.deviceId &&
          (liveCtx.deviceId === 'aspiration' || liveCtx.deviceId === 'microcatheter') &&
          wallContact > 0.72 &&
          bendMag > 0.12
        ) {
          const demand = (wallContact - 0.62) * (liveCtx.deviceId === 'aspiration' ? 1.15 : 0.65);
          if (demand > peakBendDemand) {
            peakBendDemand = demand;
            const orthOuter = vec3Norm(
              vec3Sub(outerDir, vec3Scale(tLocal, vec3Dot(outerDir, tLocal))),
              outerDir
            );
            peakBendContact = {
              deviceId: liveCtx.deviceId,
              nodeId: st.nodeId,
              position: { ...st.pos },
              normal: orthOuter,
              bulgeDemandMm: demand,
              advanceSpeedMmPerSec: 0,
              radiusMm: st.radius,
              radiusOfInfluenceMm: clamp(st.radius * 3.6, 5.0, 8.5),
              allowLateralShift: false,
            };
          }
        }
      }

      // Subtle visible sinusoidal lateral prolapse wave near distal 16 mm when buckling
      if (buckling && clampedIns - st.arc < 16) {
        const distalFrac = 1 - clamp((clampedIns - st.arc) / 16, 0, 1);
        const sideDir = vec3Norm(
          Math.abs(tIn.y) < 0.88
            ? { x: -tIn.z, y: 0, z: tIn.x }
            : { x: 0, y: -tIn.z, z: tIn.y }
        );
        const wave = Math.sin(st.arc * 1.1) * Math.min(0.9, st.radius * 0.45) * distalFrac;
        latVec = vec3Add(latVec, vec3Scale(sideDir, wave));
        wallContact = Math.max(wallContact, 0.75 + 0.25 * distalFrac);
      }
    } else if (i === stations.length - 1 && stations.length >= 3) {
      // Carry smooth proximal outer-bend eccentricity seamlessly to the distal shaft tip
      const prevPt = curvePoints[curvePoints.length - 1];
      const prevOff = vec3Sub(prevPt.position, stations[i - 1].pos);
      latVec = vec3Scale(prevOff, 0.82);
    }

    // Strictly orthogonalize lateral offset against local centerline tangent & clamp inside live lumen!
    latVec = vec3Sub(latVec, vec3Scale(tLocal, vec3Dot(latVec, tLocal)));
    const latLen = vec3Len(latVec);
    let pos = { ...st.pos };
    if (latLen > 1e-5) {
      const latDir = vec3Scale(latVec, 1 / latLen);
      const dirBulge = evalDirectionalWallBulgeMm(st.pos, latDir, wallContacts);
      const maxClear = Math.max(0.02, st.radius + dirBulge - rDevEff);
      const clampedLat = Math.min(latLen, maxClear);
      pos = vec3Add(st.pos, vec3Scale(latDir, clampedLat));
    }

    if (wallContact > maxWallContact) maxWallContact = wallContact;

    curvePoints.push({
      position: pos,
      nodeId: st.nodeId,
      radiusMm: st.radius,
      wallContact,
    });
  }

  // Ensure tipPosition reflects final lumen-clamped point accurately
  if (curvePoints.length > 0) {
    tipPosition = { ...curvePoints[curvePoints.length - 1].position };
  }

  return {
    pathNodeIds: trimmedPath,
    insertionMm: clampedIns,
    tipNodeId,
    tipSubT,
    tipPosition,
    curvePoints,
    maxWallContact,
    cumulativeTurningRad,
    peakBendContact,
  };
}

/**
 * v9: Single-source-of-truth lumen-constrained elastic J-tip solver for the 0.014" Synchro-2 microwire.
 * Operates directly on live deformed vessel coordinates + live vasospasm radii + live directional wall
 * bulge contacts, returning 10 smooth LPS points guaranteed to stay inside the inner arterial endothelium
 * (`radialDist <= r_live + directionalBulge - R_WIRE_MM`), folding elastically into an atraumatic
 * protective J-knuckle on wall contact, and outputting the coupled wall-push contact demand.
 */
export function solveEndoluminalJTip(
  graph: VascularGraph,
  wire: DeviceState,
  thrombus: ThrombusState,
  opts?: {
    deformedPositions?: Float32Array;
    vasospasm?: VasospasmState;
    wallContacts?: WallBulgeContact[];
    perforation?: PerforationState;
    advanceSpeedMmPerSec?: number;
    distalTorqueDeg?: number;
  }
): {
  jTipPoints: Vec3[];
  jTipWallContact: number;
  jTipDeflection: number;
  wirePushInput: WallContactPushInput | null;
} {
  if (!wire.inserted || wire.pathNodeIds.length === 0) {
    return { jTipPoints: [], jTipWallContact: 0, jTipDeflection: 0, wirePushInput: null };
  }

  const idxMap = getGraphNodeIndexMap(graph);
  const livePos = opts?.deformedPositions;
  const spasmMulMap = buildVasospasmRadiusMultipliers(graph, opts?.vasospasm);
  const wallContacts = opts?.wallContacts;
  const advSpeed = opts?.advanceSpeedMmPerSec ?? 0;
  const distalTorqueDeg = normalizeAngleDeg(opts?.distalTorqueDeg ?? wire.distalTorqueDeg ?? wire.torqueDeg);

  const nodePos = (id: string): Vec3 => getLiveNodePosition(graph, idxMap, livePos, id);
  const nodeRad = (id: string): number => {
    const r = graph.nodes[id]?.radius ?? 1.0;
    return spasmMulMap ? r * (spasmMulMap.get(id) ?? 1) : r;
  };

  // 1. Build live deformed centerline polyline extending ~4.4 mm ahead of the wire's distal shaft tip
  interface CenterStation {
    pos: Vec3;
    radius: number;
    arc: number;
    nodeId: string;
  }

  const stations: CenterStation[] = [];
  const path = wire.pathNodeIds;
  let startCenter: Vec3;
  let startRadius: number;
  let startNodeId: string;
  let nextForwardNodeId: string | null = null;
  let prevShaftCenter: Vec3 | null = null;

  if (wire.tipSubT > 0.001 && path.length >= 2) {
    const idA = path[path.length - 2];
    const idB = path[path.length - 1];
    const pA = nodePos(idA);
    const pB = nodePos(idB);
    startCenter = vec3Lerp(pA, pB, wire.tipSubT);
    startRadius = nodeRad(idA) * (1 - wire.tipSubT) + nodeRad(idB) * wire.tipSubT;
    startNodeId = wire.tipSubT >= 0.5 ? idB : idA;
    prevShaftCenter = pA;
    nextForwardNodeId = idB;
  } else {
    const tipId = path[path.length - 1];
    startCenter = nodePos(tipId);
    startRadius = nodeRad(tipId);
    startNodeId = tipId;
    if (path.length >= 2) {
      prevShaftCenter = nodePos(path[path.length - 2]);
    }
    const tipNode = graph.nodes[tipId];
    if (tipNode && tipNode.childrenIds.length > 0) {
      if (tipNode.childrenIds.length === 1) {
        nextForwardNodeId = tipNode.childrenIds[0];
      } else {
        const sel = selectBifurcationChild(graph, tipNode, wire.torqueDeg);
        nextForwardNodeId = sel ? sel.selectedChild.id : tipNode.childrenIds[0];
      }
    }
  }

  stations.push({ pos: startCenter, radius: startRadius, arc: 0, nodeId: startNodeId });

  let accArc = 0;
  let curId = nextForwardNodeId;
  let guard = 0;
  while (curId && accArc < 4.6 && guard < 8) {
    guard++;
    const n = graph.nodes[curId];
    if (!n) break;
    const p = nodePos(curId);
    const seg = vec3Dist(stations[stations.length - 1].pos, p);
    if (seg > 0.05) {
      accArc += seg;
      stations.push({ pos: p, radius: nodeRad(curId), arc: accArc, nodeId: curId });
    }
    if (n.childrenIds.length === 0) break;
    if (n.childrenIds.length === 1) {
      curId = n.childrenIds[0];
    } else {
      const sel = selectBifurcationChild(graph, n, wire.torqueDeg);
      curId = sel ? sel.selectedChild.id : n.childrenIds[0];
    }
  }

  const maxForwardArcMm = stations[stations.length - 1].arc;
  const fallbackTangent =
    stations.length >= 2 && vec3Dist(stations[1].pos, stations[0].pos) > 0.05
      ? vec3Norm(vec3Sub(stations[1].pos, stations[0].pos))
      : prevShaftCenter && vec3Dist(startCenter, prevShaftCenter) > 0.05
        ? vec3Norm(vec3Sub(startCenter, prevShaftCenter))
        : graph.nodes[startNodeId]?.tangent ?? { x: 0, y: 0, z: 1 };

  const sampleCenterline = (
    sMm: number
  ): { pos: Vec3; radius: number; tangent: Vec3; nodeId: string } => {
    if (stations.length === 1 || sMm <= 0) {
      return {
        pos: stations[0].pos,
        radius: stations[0].radius,
        tangent: fallbackTangent,
        nodeId: stations[0].nodeId,
      };
    }
    const clampedS = clamp(sMm, 0, maxForwardArcMm);
    let idx = 0;
    for (let i = 0; i < stations.length - 1; i++) {
      if (clampedS >= stations[i].arc - 1e-5) idx = i;
      else break;
    }
    const a = stations[idx];
    const b = stations[Math.min(stations.length - 1, idx + 1)];
    const span = Math.max(1e-5, b.arc - a.arc);
    const t = clamp((clampedS - a.arc) / span, 0, 1);
    return {
      pos: vec3Lerp(a.pos, b.pos, t),
      radius: Math.min(a.radius + (b.radius - a.radius) * t, Math.min(a.radius, b.radius) + 0.04),
      tangent: vec3Norm(vec3Sub(b.pos, a.pos), fallbackTangent),
      nodeId: t >= 0.5 ? b.nodeId : a.nodeId,
    };
  };

  // 2. Compute J-tip radial orientation in exact canonical Bishop frame rotated by distalTorqueDeg
  const { binormal1: b1, binormal2: b2 } = getVesselOrthonormalFrame(fallbackTangent);
  const rad = (distalTorqueDeg * Math.PI) / 180;
  const jDir = vec3Norm(
    vec3Add(vec3Scale(b1, Math.cos(rad)), vec3Scale(b2, Math.sin(rad))),
    b1
  );

  // Exact live radial eccentricity of wire shaft tip relative to live deformed centerline
  const rawShaftOffset = vec3Sub(wire.tipPosition, startCenter);
  const shaftOffsetVec = vec3Sub(
    rawShaftOffset,
    vec3Scale(fallbackTangent, vec3Dot(rawShaftOffset, fallbackTangent))
  );

  // Natural shaped Synchro-2 nitinol J-tip sweep:
  // - Relaxes gently when retracting (axial tension straightens soft nitinol hook -> clean recoil!)
  // - Presses cleanly into targeted wall when rotating or advancing forward so focal wall tenting is tangible
  const retractScale = advSpeed < -0.5 ? 0.58 : 1.0;
  const forwardPushFlare = advSpeed > 0.3 ? clamp(advSpeed / 8, 0, 1.0) * 0.78 : 0;
  const naturalArcMm = 3.5;
  const clearStart = Math.max(0.42, startRadius - R_WIRE_MM);
  const naturalSweepMm = Math.min(1.65, clearStart * 0.92) * retractScale + forwardPushFlare;

  // C1-smooth tangential departure from wire shaft (d/du = 0 at u = 0, zero miter kink!)
  const jSweepProfile = (u: number): number => {
    const smoothRamp = u * u * (3 - 2 * u);
    return clamp((smoothRamp * Math.sin(Math.pow(u, 0.72) * Math.PI * 0.88)) / 0.68, 0, 1);
  };

  // 3. Evaluate peak endothelial contact penetration demand along the J-tip arc
  let peakPenMm = 0;
  let peakCenterPos: Vec3 = startCenter;
  let peakNormal: Vec3 = jDir;
  let peakNodeId = startNodeId;
  let peakRadius = startRadius;

  const NUM_PTS = 10;
  for (let k = 1; k < NUM_PTS; k++) {
    const u = k / (NUM_PTS - 1);
    const sRaw = Math.min(maxForwardArcMm, naturalArcMm * (u * 1.12 - 0.14 * u * u * u));
    const st = sampleCenterline(sRaw);
    const jPerpRaw = vec3Sub(jDir, vec3Scale(st.tangent, vec3Dot(jDir, st.tangent)));
    const jPerp = vec3Len(jPerpRaw) > 1e-4 ? vec3Norm(jPerpRaw) : jDir;
    const shPerp = vec3Sub(shaftOffsetVec, vec3Scale(st.tangent, vec3Dot(shaftOffsetVec, st.tangent)));
    const sweepFrac = jSweepProfile(u);
    const rawLatVec = vec3Add(
      vec3Scale(shPerp, 1 - 0.25 * u),
      vec3Scale(jPerp, naturalSweepMm * sweepFrac)
    );
    const rawLatLen = vec3Len(rawLatVec);
    const clearRest = Math.max(0.06, st.radius - R_WIRE_MM);
    let pen = Math.max(0, rawLatLen - clearRest);

    // Dead-end forward press also induces focal dome tenting
    if (maxForwardArcMm < 1.2 && advSpeed > 0.5 && k >= NUM_PTS - 2) {
      pen = Math.max(pen, clamp(advSpeed / 16, 0.2, 0.8));
    }

    if (pen > peakPenMm) {
      peakPenMm = pen;
      peakCenterPos = st.pos;
      peakNormal = rawLatLen > 1e-4 ? vec3Scale(rawLatVec, 1 / rawLatLen) : jPerp;
      peakNodeId = st.nodeId;
      peakRadius = st.radius;
    }
  }

  // Amplify contact subtly if pushing against firm active clot face
  const clotNodeSet = new Set(thrombus.coveredNodeIds);
  if (
    advSpeed > 0.5 &&
    thrombus.status === 'occluding' &&
    clotNodeSet.has(startNodeId)
  ) {
    peakPenMm = Math.max(peakPenMm, 0.28);
  }

  const jTipWallContact = clamp(peakPenMm / 0.82, 0, 1);
  const jTipDeflection = clamp(peakPenMm / 0.68, 0, 1);

  // 4. Generate 10 lumen-constrained, elastically deflected J-tip points (0.000 mm shaft seam, ZERO escape!)
  const unsealedRentHere =
    Boolean(opts?.perforation?.active && !opts?.perforation?.sealed) &&
    opts?.perforation?.nodeId === startNodeId;

  const jTipPoints: Vec3[] = [{ ...wire.tipPosition }];
  for (let k = 1; k < NUM_PTS; k++) {
    const u = k / (NUM_PTS - 1);
    // Elastic tangential glide along inner endothelium as protective J-knuckle folds
    const sFolded = Math.min(
      maxForwardArcMm,
      naturalArcMm * (u * (1.08 + 0.14 * jTipDeflection) - 0.14 * u * u * u)
    );
    const st = sampleCenterline(sFolded);
    const jPerpRaw = vec3Sub(jDir, vec3Scale(st.tangent, vec3Dot(jDir, st.tangent)));
    const jPerp = vec3Len(jPerpRaw) > 1e-4 ? vec3Norm(jPerpRaw) : jDir;
    const shPerp = vec3Sub(shaftOffsetVec, vec3Scale(st.tangent, vec3Dot(shaftOffsetVec, st.tangent)));
    const sweepFrac = jSweepProfile(u);

    let latVec = vec3Add(
      vec3Scale(shPerp, 1 - 0.25 * u),
      vec3Scale(jPerp, naturalSweepMm * sweepFrac)
    );
    // Strictly orthogonal to local centerline tangent
    latVec = vec3Sub(latVec, vec3Scale(st.tangent, vec3Dot(latVec, st.tangent)));
    const latLen = vec3Len(latVec);

    if (latLen > 1e-5) {
      const latDir = vec3Scale(latVec, 1 / latLen);
      const dirBulge = evalDirectionalWallBulgeMm(st.pos, latDir, wallContacts);
      let maxAllowed = Math.max(0.05, st.radius + dirBulge - R_WIRE_MM);
      if (unsealedRentHere && k >= NUM_PTS - 2) {
        maxAllowed += 0.65;
      } else if (jTipDeflection > 0.22 && k >= NUM_PTS - 2) {
        // Protective atraumatic J-knuckle inward curl at distal ball tip so it glides tangent to wall
        const curlTuck = k === NUM_PTS - 1 ? 0.22 : 0.09;
        maxAllowed = Math.max(0.05, maxAllowed * (1 - curlTuck * jTipDeflection));
      }
      const clampedLat = Math.min(latLen, maxAllowed);
      latVec = vec3Scale(latDir, clampedLat);
    }

    jTipPoints.push(vec3Add(st.pos, latVec));
  }

  const wirePushInput: WallContactPushInput | null =
    peakPenMm > 0.015
      ? {
          deviceId: 'microwire',
          nodeId: peakNodeId,
          position: { ...peakCenterPos },
          normal: { ...peakNormal },
          bulgeDemandMm: peakPenMm,
          advanceSpeedMmPerSec: advSpeed,
          radiusMm: peakRadius,
          radiusOfInfluenceMm: clamp(peakRadius * 3.8, 4.5, 8.2),
          allowLateralShift: true,
        }
      : null;

  return {
    jTipPoints,
    jTipWallContact,
    jTipDeflection,
    wirePushInput,
  };
}

/**
 * Checks if `activeDevice` is within ~18 mm of a vascular bifurcation and returns live
 * J-tip steering feedback for the fluoroscopy HUD and torque wheel.
 */
export function computeUpcomingBifurcation(
  graph: VascularGraph,
  device: DeviceState
): CoaxialSystemState['upcomingBifurcation'] {
  if (!device.inserted || device.pathNodeIds.length === 0) return null;

  // Start checking from the current distal node
  const lastIdx = device.pathNodeIds.length - 1;
  let curr: VesselNode | undefined = graph.nodes[device.pathNodeIds[lastIdx]];
  if (!curr) return null;

  // If currently interpolating toward a child, distance to `curr` is remaining segment length
  let lookAheadMm = Math.max(0, curr.arcLengthFromRoot - device.insertionMm);
  let steps = 0;

  while (curr && lookAheadMm <= 18.5 && steps < 12) {
    if (curr.childrenIds.length >= 2) {
      const sel = selectBifurcationChild(graph, curr, device.torqueDeg);
      if (sel) {
        return {
          parentName: curr.segmentName,
          selectedBranchName: sel.selectedChild.segmentName,
          alternativeBranchName: sel.alternativeChild.segmentName,
          alignmentScore: sel.alignmentScore,
        };
      }
    }
    if (curr.childrenIds.length !== 1) break;
    const nextNode: VesselNode | undefined = graph.nodes[curr.childrenIds[0]];
    if (!nextNode) break;
    lookAheadMm += Math.max(0.5, vec3Dist(curr.position, nextNode.position));
    curr = nextNode;
    steps++;
  }

  return null;
}

/**
 * Checks whether a catheter of `deviceId` can safely enter `targetNode` given vessel lumen diameter
 * and anatomical limits (e.g., 8F BGC stays proximal to supraclinoid ICA / M1; 6F aspiration cannot jam into tiny M3 twigs).
 */
function canDeviceEnterNode(
  deviceId: DeviceId,
  outerDiameterMm: number,
  targetNode: VesselNode
): { allowed: boolean; tightFit: boolean; reason?: string } {
  const lumenDiameter = targetNode.radius * 2;

  if (deviceId === 'bgc') {
    // 8F BGC (2.7mm OD) cannot pass past cavernous ICA into tiny supraclinoid / intracranial branches
    const isDistalIntracranial =
      /\b(M1|M2|M3|A1|A2|A3|P1|P2|P3|Supraclinoid|Terminus|Communicating|Ophthalmic|SCA|AICA|PICA)\b/i.test(
        targetNode.segmentName
      );
    if (isDistalIntracranial || lumenDiameter < outerDiameterMm * 1.08) {
      return {
        allowed: false,
        tightFit: true,
        reason: `8F BGC cannot advance into ${targetNode.segmentName} (lumen ${lumenDiameter.toFixed(1)}mm too narrow).`,
      };
    }
    return { allowed: true, tightFit: lumenDiameter < outerDiameterMm * 1.35 };
  }

  if (deviceId === 'aspiration') {
    // SOFIA Plus 6F (2.1mm OD): node.radius * 2 >= outerDiameter * 0.72 (~1.51mm lumen)
    if (lumenDiameter < outerDiameterMm * 0.72) {
      return {
        allowed: false,
        tightFit: true,
        reason: `6F Aspiration catheter blocked at ${targetNode.segmentName} (lumen ${lumenDiameter.toFixed(1)}mm < min safe clearance).`,
      };
    }
    return { allowed: true, tightFit: lumenDiameter < outerDiameterMm * 0.98 };
  }

  if (deviceId === 'microcatheter') {
    if (lumenDiameter < outerDiameterMm * 0.7) {
      return {
        allowed: false,
        tightFit: true,
        reason: `Microcatheter reached vessel lumen limit in ${targetNode.segmentName}.`,
      };
    }
    return { allowed: true, tightFit: lumenDiameter < outerDiameterMm * 1.05 };
  }

  // Microwire and Stentriever delivery wire can navigate all distal intracranial vessels
  return { allowed: true, tightFit: lumenDiameter < outerDiameterMm * 1.5 };
}

/**
 * Picks the next child node when advancing past `currNode`.
 * - Coaxial catheters follow their inner guide device's recorded `pathNodeIds` seamlessly.
 * - Microwire uses true 3D J-tip torque steering (`selectBifurcationChild`).
 * - Solo catheters without a wire ahead naturally follow the straightest/widest main trunk.
 */
function chooseNextChildNode(
  graph: VascularGraph,
  currNode: VesselNode,
  device: DeviceState,
  coaxial: CoaxialSystemState
): VesselNode | null {
  const children = currNode.childrenIds
    .map((id) => graph.nodes[id])
    .filter((n): n is VesselNode => Boolean(n));
  if (children.length === 0) return null;
  if (children.length === 1) return children[0];

  // 1. Check inner coaxial guide rails for catheters (Microcatheter -> Wire; Aspiration -> Microcatheter/Wire; BGC -> Aspiration/Microcatheter/Wire)
  const guideOrder: Partial<Record<DeviceId, DeviceId[]>> = {
    microcatheter: ['microwire'],
    aspiration: ['microcatheter', 'microwire'],
    bgc: ['aspiration', 'microcatheter', 'microwire'],
    stentriever: ['microcatheter'],
  };

  const guides = guideOrder[device.id] ?? [];
  for (const guideId of guides) {
    const guide = coaxial.devices[guideId];
    if (!guide || !guide.inserted) continue;
    const idx = guide.pathNodeIds.indexOf(currNode.id);
    if (idx >= 0 && idx + 1 < guide.pathNodeIds.length) {
      const guidedChildId = guide.pathNodeIds[idx + 1];
      const guidedChild = children.find((c) => c.id === guidedChildId);
      if (guidedChild) return guidedChild;
    }
  }

  // 2. Active J-tip torque branch selection for microwire
  if (device.id === 'microwire') {
    const sel = selectBifurcationChild(graph, currNode, device.torqueDeg);
    if (sel) return sel.selectedChild;
  }

  // 3. Fallback for solo catheter (no guidewire ahead): straightest & widest trunk
  let best = children[0];
  let bestScore = -Infinity;
  for (const c of children) {
    const dir = vec3Norm(vec3Sub(c.position, currNode.position), c.tangent);
    const straightness = vec3Dot(currNode.tangent, dir);
    const score = straightness * 0.7 + clamp(c.radius / 2.5, 0, 1) * 0.45;
    if (score > bestScore) {
      bestScore = score;
      best = c;
    }
  }
  return best;
}

// ============================================================================
// Initial State Constructors
// ============================================================================

export function createInitialVasospasmState(): VasospasmState {
  return {
    active: false,
    severity: 0,
    segmentName: '',
    affectedNodeIds: [],
    verapamilActiveSec: 0,
    verapamilDoseMg: 0,
  };
}

export function createInitialPerforationState(): PerforationState {
  return {
    active: false,
    sealed: false,
    position: null,
    nodeId: null,
    segmentName: '',
    extravasationMl: 0,
    plumeIntensity: 0,
    icpMmHg: 12,
    tamponadeProgress: 0,
    heartRateBpm: 72,
    systolicBp: 138,
    diastolicBp: 76,
  };
}

/**
 * Collects 5-7 contiguous vessel node IDs centered around `centerNodeId` for focal vasospasm modeling.
 */
export function collectVasospasmNeighborhood(
  graph: VascularGraph,
  centerNodeId: string
): string[] {
  const center = graph.nodes[centerNodeId];
  if (!center) return [];
  const ids: string[] = [];
  const seen = new Set<string>();
  const add = (id: string | null | undefined) => {
    if (id && graph.nodes[id] && !seen.has(id)) {
      seen.add(id);
      ids.push(id);
    }
  };

  // Up to 2 proximal parents
  const p1 = center.parentId ? graph.nodes[center.parentId] : undefined;
  const p2 = p1?.parentId ? graph.nodes[p1.parentId] : undefined;
  add(p2?.id);
  add(p1?.id);
  add(center.id);

  // Up to 3 distal primary children
  let cur: VesselNode | undefined = center;
  for (let step = 0; step < 3 && cur && cur.childrenIds.length > 0; step++) {
    const nexts: VesselNode[] = cur.childrenIds
      .map((cid) => graph.nodes[cid])
      .filter((n): n is VesselNode => Boolean(n));
    if (nexts.length === 0) break;
    nexts.sort((a, b) => b.radius - a.radius);
    add(nexts[0].id);
    cur = nexts[0];
  }
  return ids;
}

/**
 * Detects whether a node lies in the high-curvature ophthalmic/supraclinoid siphon ledge zone
 * where an unbridged large-bore 6F aspiration catheter commonly snags on the ophthalmic ostium.
 */
function isOphthalmicLedgeNode(
  graph: VascularGraph,
  node: VesselNode | undefined,
  thrombus: ThrombusState
): boolean {
  if (!node) return false;
  if (/(ophthalmic|supraclinoid|siphon)/i.test(node.segmentName)) {
    return true;
  }
  // Real TopCoW scans with concise labels ("R-ICA", "L-ICA"): curved distal ICA ~55-82% along access-to-clot arc
  if (node.territory === 'right_ica' || node.territory === 'left_ica') {
    const clotArc = graph.nodes[thrombus.anchorNodeId]?.arcLengthFromRoot ?? 0;
    const accessArc = graph.nodes[graph.recommendedAccessNodeId]?.arcLengthFromRoot ?? 0;
    const span = Math.max(20, clotArc - accessArc);
    const frac = (node.arcLengthFromRoot - accessArc) / span;
    if (frac >= 0.52 && frac <= 0.84 && node.curvature >= 0.045) {
      return true;
    }
  }
  return false;
}

export function createInitialThrombusState(clinicalCase: ClinicalCase): ThrombusState {
  const { graph, initialClotNodeId, initialClotLengthMm, initialClotFirmness } = clinicalCase;
  const anchorNode =
    graph.nodes[initialClotNodeId] ??
    graph.nodes[graph.orderedNodeIds[Math.floor(graph.orderedNodeIds.length * 0.6)]] ??
    Object.values(graph.nodes)[0];

  const anchorId = anchorNode?.id ?? initialClotNodeId;
  const coveredNodeIds = collectClotNodes(graph, anchorId, initialClotLengthMm);

  return {
    id: `thrombus_${clinicalCase.id}`,
    anchorNodeId: anchorId,
    coveredNodeIds: coveredNodeIds.length > 0 ? coveredNodeIds : [anchorId],
    lengthMm: initialClotLengthMm,
    firmness: initialClotFirmness,
    extractionProgress: 0,
    engagement: 0,
    currentPosition: anchorNode ? { ...anchorNode.position } : { x: 0, y: 0, z: 0 },
    currentNodeId: anchorId,
    status: 'occluding',
    distalEmboliNodeIds: [],
  };
}

export function createInitialCoaxialState(clinicalCase: ClinicalCase): CoaxialSystemState {
  const { graph, initialClotNodeId } = clinicalCase;

  // Build path to clot so initial coaxial stack sits cleanly in the access artery proximal to intracranial bifurcations
  const clotPath = getPathFromRoot(graph, initialClotNodeId);
  const accessNodeId = graph.nodes[graph.recommendedAccessNodeId]
    ? graph.recommendedAccessNodeId
    : clotPath[Math.max(0, Math.floor(clotPath.length * 0.25))] ?? graph.rootNodeId;
  const accessPath = getPathFromRoot(graph, accessNodeId);

  // Use clotPath if recommendedAccessNodeId lies along it (standard), else accessPath
  const basePath = clotPath.includes(accessNodeId) ? clotPath : accessPath;
  const arcs = computePathArcs(graph, basePath);
  const accessArc = graph.nodes[accessNodeId]?.arcLengthFromRoot ?? arcs[Math.floor(arcs.length * 0.3)] ?? 0;
  const clotArc = graph.nodes[initialClotNodeId]?.arcLengthFromRoot ?? arcs[arcs.length - 1] ?? accessArc + 60;
  const maxSafeStartArc = Math.max(accessArc + 14, clotArc - 26);

  // Position devices realistically for immediate intracranial navigation:
  // BGC at proximal cervical ICA/VA -> Aspiration just inside/at BGC -> Microcatheter distal cervical/petrous -> Wire 12mm ahead
  const bgcArc = clamp(accessArc, arcs[0] ?? 0, Math.max(arcs[0] ?? 0, clotArc - 44));
  const aspArc = clamp(bgcArc + 5, bgcArc, Math.max(bgcArc, clotArc - 36));
  const microArc = clamp(bgcArc + 22, aspArc + 4, Math.max(aspArc + 4, maxSafeStartArc - 12));
  const wireArc = clamp(microArc + 12, microArc + 4, Math.max(microArc + 4, maxSafeStartArc));

  const makeDevice = (id: DeviceId, insertionMm: number, inserted: boolean): DeviceState => {
    const spec = DEVICE_SPECS[id];
    const geom = inserted
      ? buildDeviceGeometry(graph, basePath, insertionMm, spec.outerDiameterMm, false, { deviceId: id })
      : buildDeviceGeometry(graph, [graph.rootNodeId], 0, spec.outerDiameterMm, false, { deviceId: id });

    return {
      id,
      name: spec.name,
      shortName: spec.shortName,
      modelName: spec.modelName,
      outerDiameterMm: spec.outerDiameterMm,
      color: spec.color,
      insertionMm: inserted ? geom.insertionMm : 0,
      pathNodeIds: inserted ? geom.pathNodeIds : [],
      tipPosition: geom.tipPosition,
      tipNodeId: geom.tipNodeId,
      tipSubT: geom.tipSubT,
      curvePoints: inserted ? geom.curvePoints : [],
      torqueDeg: 0,
      distalTorqueDeg: 0,
      jTipPoints: [],
      jTipWallContact: 0,
      jTipDeflection: 0,
      inserted,
      tipForceN: inserted ? spec.baseFrictionN : 0,
      buckling: false,
    };
  };

  const devices: Record<DeviceId, DeviceState> = {
    bgc: makeDevice('bgc', bgcArc, true),
    aspiration: makeDevice('aspiration', aspArc, true),
    microcatheter: makeDevice('microcatheter', microArc, true),
    microwire: makeDevice('microwire', wireArc, true),
    stentriever: makeDevice('stentriever', 0, false),
  };

  // Seed initial lumen-constrained 10-point J-tip geometry for Frame 0
  const initThrombus = createInitialThrombusState(clinicalCase);
  const initJTip = solveEndoluminalJTip(graph, devices.microwire, initThrombus, {
    advanceSpeedMmPerSec: 0,
    distalTorqueDeg: 0,
  });
  devices.microwire = {
    ...devices.microwire,
    jTipPoints: initJTip.jTipPoints,
    jTipWallContact: initJTip.jTipWallContact,
    jTipDeflection: initJTip.jTipDeflection,
  };

  const upcomingBifurcation = computeUpcomingBifurcation(graph, devices.microwire);

  return {
    activeDevice: 'microwire',
    devices,
    bgcBalloonInflated: false,
    aspirationPumpOn: false,
    aspirationMode: 'static',
    vacuumInHg: 0,
    clotIngestionFrac: 0,
    aspirationRimLocked: false,
    aspirationBevelAlign: 0.84,
    ophthalmicLedgeSnagged: false,
    stentrieverDeployed: 0,
    stentIntegration: 0,
    stentPushFluff: false,
    stentRadialBoost: 1.0,
    microwireWithdrawnForStent: false,
    hapticForceN: devices.microwire.tipForceN,
    maxWallStress: 0.12,
    upcomingBifurcation,
  };
}

// ============================================================================
// Discrete Device Actions
// ============================================================================

export function setActiveDevice(state: SimulationState, deviceId: DeviceId): SimulationState {
  const { coaxial } = state;
  const devices = { ...coaxial.devices };
  let microwireWithdrawnForStent = coaxial.microwireWithdrawnForStent;

  // Selecting Stentriever loads it coaxially inside the Microcatheter (withdrawing wire)
  if (deviceId === 'stentriever' && !devices.stentriever.inserted) {
    const mc = devices.microcatheter;
    if (mc.inserted && mc.pathNodeIds.length > 0) {
      devices.stentriever = {
        ...devices.stentriever,
        inserted: true,
        insertionMm: mc.insertionMm,
        pathNodeIds: [...mc.pathNodeIds],
        tipNodeId: mc.tipNodeId,
        tipSubT: mc.tipSubT,
        tipPosition: { ...mc.tipPosition },
        curvePoints: mc.curvePoints.map((p) => ({ ...p })),
      };
      // Withdraw microwire out of microcatheter lumen so stentriever can occupy it
      devices.microwire = {
        ...devices.microwire,
        inserted: false,
        curvePoints: [],
        jTipPoints: [],
        jTipWallContact: 0,
        jTipDeflection: 0,
        buckling: false,
        tipForceN: 0,
      };
      microwireWithdrawnForStent = true;
    }
  }

  // Re-selecting Microwire when stentriever is resheathed reloads the wire at the microcatheter tip
  if (deviceId === 'microwire' && !devices.microwire.inserted && coaxial.stentrieverDeployed < 0.05) {
    const mc = devices.microcatheter;
    devices.microwire = {
      ...devices.microwire,
      inserted: true,
      insertionMm: mc.insertionMm,
      pathNodeIds: [...mc.pathNodeIds],
      tipNodeId: mc.tipNodeId,
      tipSubT: mc.tipSubT,
      tipPosition: { ...mc.tipPosition },
      curvePoints: mc.curvePoints.map((p) => ({ ...p })),
    };
    devices.stentriever = {
      ...devices.stentriever,
      inserted: false,
      curvePoints: [],
      buckling: false,
      tipForceN: 0,
    };
    microwireWithdrawnForStent = false;
  }

  const nextCoaxial: CoaxialSystemState = {
    ...coaxial,
    activeDevice: deviceId,
    devices,
    microwireWithdrawnForStent,
    hapticForceN: devices[deviceId].tipForceN,
  };

  return {
    ...state,
    coaxial: nextCoaxial,
  };
}

export function toggleBgcBalloon(state: SimulationState): SimulationState {
  const nextInflated = !state.coaxial.bgcBalloonInflated;
  return {
    ...state,
    coaxial: {
      ...state.coaxial,
      bgcBalloonInflated: nextInflated,
    },
  };
}

export function toggleAspirationPump(state: SimulationState): SimulationState {
  const nextOn = !state.coaxial.aspirationPumpOn;
  return {
    ...state,
    coaxial: {
      ...state.coaxial,
      aspirationPumpOn: nextOn,
      vacuumInHg: nextOn ? Math.min(state.coaxial.vacuumInHg, -8) : 0,
      aspirationRimLocked: nextOn ? Boolean(state.coaxial.aspirationRimLocked) : false,
    },
  };
}

/**
 * Tier 4 (#16): Computes the 35° angled-bevel orientation alignment (`0.35 .. 1.0`) of the
 * 6F SOFIA Plus aspiration catheter relative to the eccentric clot-face axis.
 * Matches the exact azimuth convention in `crates/neurovist-physics/src/micro_cfd.rs`.
 */
export function computeAspirationBevelAlignment(
  graph: VascularGraph,
  aspiration: DeviceState,
  thrombus: ThrombusState
): number {
  const clotNode = graph.nodes[thrombus.currentNodeId] ?? graph.nodes[thrombus.anchorNodeId];
  const tipNode = graph.nodes[aspiration.tipNodeId];
  // Deterministic optimal bevel azimuth (~58 deg modulated subtly by local vessel curvature)
  const curvSign = clotNode && clotNode.position.x < 0 ? 1 : -1;
  const curvOffsetDeg = clamp((tipNode?.curvature ?? 0.04) * 140, 0, 20) * curvSign;
  const optimalDeg = normalizeAngleDeg(58 + curvOffsetDeg);
  const deltaRad = ((aspiration.torqueDeg - optimalDeg) * Math.PI) / 180;
  const cosAlign = Math.cos(deltaRad);
  return clamp(0.35 + 0.65 * (0.5 + 0.5 * cosAlign), 0.35, 1.0);
}

/**
 * Tier 4 (#15): Toggles 6F Aspiration vacuum mode between Steady Static (-28 inHg)
 * and Cyclic 2 Hz RapidPulse/ALGO (-18 ↔ -28.6 inHg) for porous viscoelastic creep ingestion
 * and unlocking rim-locked firm/calcified thrombi.
 */
export function toggleAspirationMode(state: SimulationState): SimulationState {
  const prevMode = state.coaxial.aspirationMode ?? 'static';
  const nextMode: 'static' | 'cyclic' = prevMode === 'static' ? 'cyclic' : 'static';

  const nextWarnings = [...state.metrics.warnings];
  if (nextMode === 'cyclic') {
    const recentlyLogged = nextWarnings.some(
      (w) =>
        w.code === 'CYCLIC_ASPIRATION' &&
        state.metrics.procedureElapsedSec - w.timestampSec < 4.5
    );
    if (!recentlyLogged) {
      nextWarnings.push({
        id: `CYCLIC_ASPIRATION_${Math.round(state.metrics.procedureElapsedSec * 100)}_${nextWarnings.length}`,
        timestampSec: state.metrics.procedureElapsedSec,
        severity: 'info',
        code: 'CYCLIC_ASPIRATION',
        message:
          'Cyclic 2 Hz RapidPulse aspiration active (-18 ↔ -28.6 inHg) — promotes viscoelastic creep & unlocks rim-locked clots.',
      });
    }
  }

  return {
    ...state,
    coaxial: {
      ...state.coaxial,
      aspirationMode: nextMode,
    },
    metrics: {
      ...state.metrics,
      warnings: nextWarnings.length > 30 ? nextWarnings.slice(nextWarnings.length - 30) : nextWarnings,
    },
  };
}

/**
 * v8: Infuses 5 mg intra-arterial Verapamil vasodilator to smoothly relax mechanical vasospasm (~6s).
 */
export function infuseIntraArterialVerapamil(
  state: SimulationState
): { state: SimulationState; event: Omit<SafetyWarning, 'id' | 'timestampSec'> } {
  const prev = state.vasospasm ?? createInitialVasospasmState();
  const nextDoseMg = prev.verapamilDoseMg + 5;
  const nextVasospasm: VasospasmState = {
    ...prev,
    verapamilActiveSec: 7.0,
    verapamilDoseMg: nextDoseMg,
  };

  const event: Omit<SafetyWarning, 'id' | 'timestampSec'> = {
    severity: 'info',
    code: 'VERAPAMIL_INFUSED',
    message: `IA Verapamil 5 mg infused (total ${nextDoseMg} mg) — smooth muscle relaxation resolving mechanical vasospasm.`,
  };

  const nextWarnings = [...state.metrics.warnings];
  nextWarnings.push({
    id: `VERAPAMIL_INFUSED_${Math.round(state.metrics.procedureElapsedSec * 100)}_${nextWarnings.length}`,
    timestampSec: state.metrics.procedureElapsedSec,
    severity: event.severity,
    code: event.code,
    message: event.message,
  });

  return {
    state: {
      ...state,
      vasospasm: nextVasospasm,
      metrics: {
        ...state.metrics,
        warnings: nextWarnings.length > 30 ? nextWarnings.slice(nextWarnings.length - 30) : nextWarnings,
      },
    },
    event,
  };
}

/**
 * Tier 1: Toggles Active "Push-and-Fluff" stentriever axial compression technique.
 * Allowed when the stentriever is deployed (> 50%) and thrombus has not been extracted.
 * Increases effective Nitinol radial flare (+35%, stentRadialBoost = 1.35) to accelerate
 * firm-clot strut integration and guard against sharp-bend clot shear-off at modest (+18%) wall strain.
 */
export function toggleStentPushFluff(state: SimulationState): SimulationState {
  const { coaxial, thrombus } = state;
  const clotDone =
    thrombus.status === 'extracted' ||
    (thrombus.status === 'fragmented' && thrombus.extractionProgress >= 0.98);

  if (coaxial.stentPushFluff) {
    return {
      ...state,
      coaxial: {
        ...coaxial,
        stentPushFluff: false,
        stentRadialBoost: 1.0,
      },
    };
  }

  if (coaxial.stentrieverDeployed <= 0.5 || clotDone || !coaxial.devices.stentriever.inserted) {
    return state;
  }

  const boostedWallStress = clamp(
    Math.max(coaxial.maxWallStress * 1.18, coaxial.maxWallStress + 0.12),
    0,
    1
  );

  const nextWarnings = [...state.metrics.warnings];
  const alreadyLogged = nextWarnings.some((w) => w.code === 'PUSH_AND_FLUFF');
  if (!alreadyLogged) {
    nextWarnings.push({
      id: `PUSH_AND_FLUFF_${Math.round(state.metrics.procedureElapsedSec * 100)}_${nextWarnings.length}`,
      timestampSec: state.metrics.procedureElapsedSec,
      severity: 'info',
      code: 'PUSH_AND_FLUFF',
      message:
        'Active Push-and-Fluff engaged — +35% Nitinol radial flare across thrombus (+18% vessel wall strain).',
    });
  }

  return {
    ...state,
    coaxial: {
      ...coaxial,
      stentPushFluff: true,
      stentRadialBoost: 1.35,
      maxWallStress: boostedWallStress,
    },
    metrics: {
      ...state.metrics,
      warnings: nextWarnings.length > 30 ? nextWarnings.slice(nextWarnings.length - 30) : nextWarnings,
    },
  };
}

export function rotateActiveDeviceTorque(
  state: SimulationState,
  graph: VascularGraph,
  deltaDeg: number
): SimulationState {
  const activeId = state.coaxial.activeDevice;
  const targetId: DeviceId =
    state.coaxial.devices[activeId]?.inserted ? activeId : 'microwire';
  const dev = state.coaxial.devices[targetId];
  if (!dev) return state;

  const nextTorqueDeg = normalizeAngleDeg(dev.torqueDeg + deltaDeg);
  const prevDistal = dev.distalTorqueDeg ?? dev.torqueDeg;
  // Capstan torsional transmission: crisp immediate response with mild bend lag resolved smoothly per tick
  const turnProxy = Math.min(4.5, Math.max(0, (dev.pathNodeIds.length - 12) * 0.06));
  const immediateGain = clamp(0.92 * Math.exp(-0.08 * turnProxy), 0.65, 0.94);
  const nextDistalTorqueDeg = normalizeAngleDeg(
    prevDistal + shortestAngleDeltaDeg(prevDistal, nextTorqueDeg) * immediateGain
  );

  let updatedDev: DeviceState = {
    ...dev,
    torqueDeg: nextTorqueDeg,
    distalTorqueDeg: nextDistalTorqueDeg,
  };

  if (targetId === 'microwire' && updatedDev.inserted) {
    const jRes = solveEndoluminalJTip(graph, updatedDev, state.thrombus, {
      deformedPositions: state.deformation?.positions,
      vasospasm: state.vasospasm,
      wallContacts: state.deformation?.wallContacts,
      perforation: state.perforation,
      advanceSpeedMmPerSec: 0,
      distalTorqueDeg: nextDistalTorqueDeg,
    });
    updatedDev = {
      ...updatedDev,
      jTipPoints: jRes.jTipPoints,
      jTipWallContact: jRes.jTipWallContact,
      jTipDeflection: jRes.jTipDeflection,
    };
  }

  const nextDevices = {
    ...state.coaxial.devices,
    [targetId]: updatedDev,
  };

  const upcomingBifurcation = computeUpcomingBifurcation(
    graph,
    nextDevices[state.coaxial.activeDevice]
  );

  const aspirationBevelAlign =
    targetId === 'aspiration'
      ? computeAspirationBevelAlignment(graph, nextDevices.aspiration, state.thrombus)
      : (state.coaxial.aspirationBevelAlign ??
          computeAspirationBevelAlignment(graph, nextDevices.aspiration, state.thrombus));

  const ophthalmicLedgeSnagged =
    aspirationBevelAlign >= 0.78 ? false : Boolean(state.coaxial.ophthalmicLedgeSnagged);

  return {
    ...state,
    coaxial: {
      ...state.coaxial,
      devices: nextDevices,
      aspirationBevelAlign,
      ophthalmicLedgeSnagged,
      upcomingBifurcation,
    },
  };
}

/**
 * Pin-and-pull stentriever deployment/resheathing (0 = sheathed inside microcatheter, 1 = fully unsheathed 20mm).
 * Unsheathing pins the Solitaire X distal tip while smoothly retracting the Phenom 21 microcatheter proximally!
 */
export function deployOrRetractStentriever(
  state: SimulationState,
  graph: VascularGraph,
  targetDeploy: number
): SimulationState {
  const clampedTarget = clamp(targetDeploy, 0, 1);
  let working = state;

  // Auto-load stentriever coaxially through microcatheter if deploying for the first time
  if (clampedTarget > 0 && !working.coaxial.devices.stentriever.inserted) {
    working = setActiveDevice(working, 'stentriever');
  }

  const { coaxial } = working;
  const stent = coaxial.devices.stentriever;
  const mc = coaxial.devices.microcatheter;
  const bgc = coaxial.devices.bgc;

  if (!stent.inserted || stent.pathNodeIds.length === 0) {
    return working;
  }

  const prevDeploy = coaxial.stentrieverDeployed;
  const deltaDeploy = clampedTarget - prevDeploy;

  // Pin stentriever tip; retract microcatheter by deltaDeploy * 20mm during unsheathing (or re-advance when resheathing)
  const desiredMcArc = clamp(
    mc.insertionMm - deltaDeploy * STENT_WORKING_LENGTH_MM,
    Math.min(bgc.insertionMm, stent.insertionMm),
    stent.insertionMm
  );

  const mcGeom = buildDeviceGeometry(
    graph,
    stent.pathNodeIds,
    desiredMcArc,
    mc.outerDiameterMm,
    false
  );

  const stentGeom = buildDeviceGeometry(
    graph,
    stent.pathNodeIds,
    stent.insertionMm,
    stent.outerDiameterMm,
    false
  );

  const nextDevices: Record<DeviceId, DeviceState> = {
    ...coaxial.devices,
    microcatheter: {
      ...mc,
      insertionMm: mcGeom.insertionMm,
      pathNodeIds: mcGeom.pathNodeIds,
      tipNodeId: mcGeom.tipNodeId,
      tipSubT: mcGeom.tipSubT,
      tipPosition: mcGeom.tipPosition,
      curvePoints: mcGeom.curvePoints,
    },
    stentriever: {
      ...stent,
      insertionMm: stentGeom.insertionMm,
      pathNodeIds: stentGeom.pathNodeIds,
      tipNodeId: stentGeom.tipNodeId,
      tipSubT: stentGeom.tipSubT,
      tipPosition: stentGeom.tipPosition,
      curvePoints: stentGeom.curvePoints,
    },
  };

  return {
    ...working,
    coaxial: {
      ...coaxial,
      activeDevice: clampedTarget > 0 ? 'stentriever' : coaxial.activeDevice,
      devices: nextDevices,
      stentrieverDeployed: clampedTarget,
      stentIntegration: clampedTarget < 0.25 ? 0 : coaxial.stentIntegration,
      stentPushFluff: clampedTarget < 0.25 ? false : Boolean(coaxial.stentPushFluff),
      stentRadialBoost: clampedTarget < 0.25 ? 1.0 : (coaxial.stentRadialBoost ?? 1.0),
      ophthalmicLedgeSnagged: clampedTarget >= 0.3 ? false : Boolean(coaxial.ophthalmicLedgeSnagged),
    },
  };
}

// ============================================================================
// Core Endovascular Advancement, Capstan Friction & Coaxial Mechanics
// ============================================================================

function advanceActiveDeviceInternal(
  state: SimulationState,
  graph: VascularGraph,
  deltaMm: number,
  dtSec: number
): { state: SimulationState; events: PhysicsEvent[] } {
  const events: PhysicsEvent[] = [];
  const dt = clamp(dtSec, 0.001, 0.1);
  const { coaxial, thrombus } = state;
  const activeId = coaxial.activeDevice;
  const dev = coaxial.devices[activeId];

  if (!dev || !dev.inserted) {
    return { state, events };
  }

  const spec = DEVICE_SPECS[activeId];
  const speedMmPerSec = Math.abs(deltaMm) / dt;

  // Hard clinical safety interlocks:
  // 1. Moving BGC while balloon is inflated
  if (activeId === 'bgc' && coaxial.bgcBalloonInflated && Math.abs(deltaMm) > 0.01) {
    const nextDev: DeviceState = {
      ...dev,
      tipForceN: clamp(dev.tipForceN + 12 * dt, 14, 22),
      buckling: true,
    };
    events.push({
      severity: 'critical',
      code: 'BGC_MOVED_INFLATED',
      message: 'Deflate FlowGate2 BGC balloon before moving guide catheter to avoid carotid dissection!',
    });
    return {
      state: {
        ...state,
        coaxial: {
          ...coaxial,
          devices: { ...coaxial.devices, bgc: nextDev },
          hapticForceN: nextDev.tipForceN,
          maxWallStress: Math.max(coaxial.maxWallStress, 0.94),
        },
      },
      events,
    };
  }

  // 2. Pushing an unsheathed stentriever forward:
  //    - Gentle forward axial push (<= 12 mm/s) while deployed (> 50%) across an active thrombus
  //      engages Active "Push-and-Fluff" radial flare (+35%) without advancing the distal stent tip!
  //    - Aggressive forward push (> 12 mm/s), pushing away from thrombus, or pushing once fluffed
  //      remains blocked with STENT_PUSHED_DEPLOYED critical safety interlock.
  if (activeId === 'stentriever' && coaxial.stentrieverDeployed > 0.1 && deltaMm > 0.02) {
    const clotActiveForFluff =
      thrombus.status === 'occluding' || thrombus.status === 'engaged';
    const stentOnClotForFluff =
      dev.pathNodeIds.includes(thrombus.anchorNodeId) ||
      dev.pathNodeIds.some((id) => thrombus.coveredNodeIds.includes(id));

    if (
      clotActiveForFluff &&
      stentOnClotForFluff &&
      coaxial.stentrieverDeployed > 0.5 &&
      !coaxial.stentPushFluff &&
      speedMmPerSec <= 12.0
    ) {
      const flaredForce = clamp(dev.tipForceN + 2.2, 2.5, 11.5);
      const nextDev: DeviceState = {
        ...dev,
        tipForceN: flaredForce,
        buckling: false,
      };
      events.push({
        severity: 'info',
        code: 'PUSH_AND_FLUFF',
        message:
          'Active Push-and-Fluff engaged — +35% Nitinol radial flare across thrombus (+18% vessel wall strain).',
      });
      return {
        state: {
          ...state,
          coaxial: {
            ...coaxial,
            devices: { ...coaxial.devices, stentriever: nextDev },
            stentPushFluff: true,
            stentRadialBoost: 1.35,
            hapticForceN: flaredForce,
            maxWallStress: clamp(
              Math.max(coaxial.maxWallStress * 1.18, coaxial.maxWallStress + 0.12),
              0,
              1
            ),
          },
        },
        events,
      };
    }

    const nextDev: DeviceState = {
      ...dev,
      tipForceN: clamp(16 + speedMmPerSec * 0.4, 16, 24),
      buckling: true,
    };
    events.push({
      severity: 'critical',
      code: 'STENT_PUSHED_DEPLOYED',
      message: 'Cannot advance an unsheathed Solitaire stentriever — resheathe or retract to retrieve clot.',
    });
    return {
      state: {
        ...state,
        coaxial: {
          ...coaxial,
          devices: { ...coaxial.devices, stentriever: nextDev },
          hapticForceN: nextDev.tipForceN,
          maxWallStress: Math.max(coaxial.maxWallStress, 0.92),
        },
      },
      events,
    };
  }

  // Clone working path and compute current cumulative geometry
  const path = dev.pathNodeIds.length > 0 ? [...dev.pathNodeIds] : [graph.rootNodeId];
  let arcs = computePathArcs(graph, path);
  let targetInsertion = Math.max(arcs[0] ?? 0, dev.insertionMm + deltaMm);

  let blocked = false;
  let buckling = false;
  let extraResistanceN = 0;
  let ophthalmicLedgeSnagged = Boolean(coaxial.ophthalmicLedgeSnagged);

  const clotActive = thrombus.status === 'occluding' || thrombus.status === 'engaged';
  const clotSet = new Set(thrombus.coveredNodeIds);

  // v8: Ophthalmic Artery Ledge Snag & Bridging Clearance for large-bore 6F Aspiration catheter
  if (activeId === 'aspiration') {
    const curAspNode = graph.nodes[dev.tipNodeId];
    const nextAspNode =
      curAspNode && curAspNode.childrenIds.length > 0
        ? graph.nodes[curAspNode.childrenIds[0]]
        : undefined;
    const atLedge =
      isOphthalmicLedgeNode(graph, curAspNode, thrombus) ||
      isOphthalmicLedgeNode(graph, nextAspNode, thrombus);
    const microBridging =
      coaxial.devices.microcatheter.inserted &&
      coaxial.devices.microcatheter.insertionMm >= dev.insertionMm + 4.0;
    const stentAnchored = coaxial.stentrieverDeployed >= 0.3;
    const bevelAligned = (coaxial.aspirationBevelAlign ?? 0.84) >= 0.78;

    if (
      deltaMm > 0 &&
      !state.autopilotActive &&
      atLedge &&
      !microBridging &&
      !stentAnchored &&
      !bevelAligned
    ) {
      ophthalmicLedgeSnagged = true;
      targetInsertion = dev.insertionMm + deltaMm * 0.08;
      extraResistanceN += 2.2;
      events.push({
        severity: 'warning',
        code: 'OPHTHALMIC_LEDGE',
        message:
          '6F caught on ophthalmic ledge — advance Microcatheter (3) ahead, align 35° bevel, or anchor with stentriever.',
      });
    } else if (deltaMm < 0 || microBridging || stentAnchored || bevelAligned || !atLedge) {
      ophthalmicLedgeSnagged = false;
    }
  } else if (activeId === 'microcatheter') {
    const aspDev = coaxial.devices.aspiration;
    if (aspDev.inserted && targetInsertion >= aspDev.insertionMm + 4.0) {
      ophthalmicLedgeSnagged = false;
    }
  }

  // v8: Mechanical vasospasm focal tracking resistance (+40% drag across constricted arterial lumen)
  const activeVasospasm = state.vasospasm;
  const inVasospasm =
    Boolean(activeVasospasm?.active) &&
    (activeVasospasm?.severity ?? 0) > 0.04 &&
    Boolean(activeVasospasm?.affectedNodeIds.includes(dev.tipNodeId));
  if (inVasospasm && Math.abs(deltaMm) > 0.002) {
    extraResistanceN += (2.4 + spec.outerDiameterMm * 1.4) * (activeVasospasm?.severity ?? 0);
  }

  // Coaxial microcatheter support check (>4mm ahead of microwire tip)
  if (
    activeId === 'microcatheter' &&
    deltaMm > 0 &&
    coaxial.devices.microwire.inserted &&
    targetInsertion > coaxial.devices.microwire.insertionMm + 4.0
  ) {
    extraResistanceN += 4.2;
    // Cap unsupported microcatheter push at +10mm beyond microwire
    const maxUnsupported = coaxial.devices.microwire.insertionMm + 10.0;
    if (targetInsertion > maxUnsupported) {
      targetInsertion = maxUnsupported;
      blocked = true;
      buckling = true;
    }
    events.push({
      severity: 'warning',
      code: 'UNSUPPORTED_MICROCATHETER',
      message: 'Microcatheter advanced >4mm beyond Synchro-2 microwire tip — advance wire first for support.',
    });
  }

  // Firmness resistance when crossing active thrombus
  if (deltaMm > 0 && clotActive && clotSet.has(dev.tipNodeId)) {
    const clotFactor =
      thrombus.firmness === 'firm_calcified'
        ? { dragN: 6.2, speedMult: 0.42 }
        : thrombus.firmness === 'mixed'
          ? { dragN: 3.6, speedMult: 0.62 }
          : { dragN: 1.8, speedMult: 0.8 };

    extraResistanceN += clotFactor.dragN;

    if (activeId === 'aspiration') {
      // 6F Aspiration catheter parks at the proximal clot face (ideal for ADAPT corking!)
      const anchorArc = graph.nodes[thrombus.anchorNodeId]?.arcLengthFromRoot ?? targetInsertion;
      if (targetInsertion > anchorArc + 1.5) {
        targetInsertion = Math.min(targetInsertion, anchorArc + 1.5);
        extraResistanceN += 4.5;
      }
    } else {
      // Scale wire/microcatheter progress through firm thrombus
      targetInsertion = dev.insertionMm + deltaMm * clotFactor.speedMult;
      if (thrombus.firmness === 'firm_calcified' && speedMmPerSec > 16) {
        extraResistanceN += 5.5;
        buckling = true;
        events.push({
          severity: 'warning',
          code: 'FIRM_CLOT_BUCKLING',
          message: 'High resistance crossing calcified thrombus — advance steadily with gentle torque.',
        });
      }
    }
  }

  // Extend path forward when targetInsertion exceeds current path tip
  if (deltaMm > 0) {
    let guard = 0;
    while (targetInsertion > arcs[arcs.length - 1] + 1e-4 && guard < 24) {
      guard++;
      const tipNode = graph.nodes[path[path.length - 1]];
      if (!tipNode) break;

      const nextChild = chooseNextChildNode(graph, tipNode, dev, coaxial);
      if (!nextChild) {
        // Distal vessel dead-end
        targetInsertion = arcs[arcs.length - 1];
        blocked = true;
        buckling = true;
        extraResistanceN += 13.5;
        events.push({
          severity: 'critical',
          code: 'WIRE_PERFORATION_RISK',
          message: `Distal vessel tip reached in ${tipNode.segmentName} — stop advancing to prevent perforation!`,
        });
        break;
      }

      // Check vessel lumen / anatomical compatibility
      const compat = canDeviceEnterNode(activeId, spec.outerDiameterMm, nextChild);
      if (!compat.allowed) {
        targetInsertion = arcs[arcs.length - 1];
        blocked = true;
        buckling = true;
        extraResistanceN += 11.5;
        if (compat.reason) {
          events.push({
            severity: 'warning',
            code: 'VESSEL_SIZE_MISMATCH',
            message: compat.reason,
          });
        }
        break;
      }

      if (compat.tightFit) {
        extraResistanceN += 2.6;
      }

      // Stop 6F aspiration right at proximal thrombus face
      if (activeId === 'aspiration' && clotActive && clotSet.has(nextChild.id)) {
        const nextArc =
          nextChild.arcLengthFromRoot > arcs[arcs.length - 1] + 0.05
            ? nextChild.arcLengthFromRoot
            : arcs[arcs.length - 1] + Math.max(0.25, vec3Dist(tipNode.position, nextChild.position));
        path.push(nextChild.id);
        arcs.push(nextArc);
        const clotFaceArc = graph.nodes[thrombus.anchorNodeId]?.arcLengthFromRoot ?? nextArc;
        targetInsertion = Math.min(targetInsertion, clotFaceArc + 1.0);
        extraResistanceN += 3.2;
        break;
      }

      const nextArc =
        nextChild.arcLengthFromRoot > arcs[arcs.length - 1] + 0.05
          ? nextChild.arcLengthFromRoot
          : arcs[arcs.length - 1] + Math.max(0.25, vec3Dist(tipNode.position, nextChild.position));
      path.push(nextChild.id);
      arcs.push(nextArc);
    }
  }

  // Build updated smooth 3D geometry & Capstan turning angle directly on live deformed lumen
  const liveCtx: LiveDeviceGeometryContext = {
    positions: state.deformation?.positions,
    vasospasm: state.vasospasm,
    wallContacts: state.deformation?.wallContacts,
    deviceId: activeId,
  };
  const geom = buildDeviceGeometry(
    graph,
    path,
    targetInsertion,
    spec.outerDiameterMm,
    buckling,
    liveCtx
  );

  // v9: Evaluate microwire J-tip wall contact for realistic tactile force (+0.6..2.4 N) & gentle springback
  let jTipPoints = dev.jTipPoints;
  let jTipWallContact = dev.jTipWallContact ?? 0;
  let jTipDeflection = dev.jTipDeflection ?? 0;
  let jTipWallForceN = 0;

  if (activeId === 'microwire') {
    const probeWire: DeviceState = {
      ...dev,
      insertionMm: geom.insertionMm,
      pathNodeIds: geom.pathNodeIds,
      tipNodeId: geom.tipNodeId,
      tipSubT: geom.tipSubT,
      tipPosition: geom.tipPosition,
      curvePoints: geom.curvePoints,
    };
    const jRes = solveEndoluminalJTip(graph, probeWire, thrombus, {
      deformedPositions: state.deformation?.positions,
      vasospasm: state.vasospasm,
      wallContacts: state.deformation?.wallContacts,
      perforation: state.perforation,
      advanceSpeedMmPerSec: deltaMm / dt,
      distalTorqueDeg: dev.distalTorqueDeg ?? dev.torqueDeg,
    });
    jTipPoints = jRes.jTipPoints;
    jTipWallContact = jRes.jTipWallContact;
    jTipDeflection = jRes.jTipDeflection;
    if (jTipWallContact > 0.08 && deltaMm > 0) {
      jTipWallForceN = 0.6 + jTipWallContact * 1.8;
    } else if (jTipWallContact > 0.15) {
      jTipWallForceN = 0.4 + jTipWallContact * 0.9;
    }
  }

  // Capstan curvature friction + stenotic plaque + thrombus drag + J-tip wall-contact force
  const tipNode = graph.nodes[geom.tipNodeId];
  const calcResistance = (tipNode?.calcification ?? 0) * 4.2;
  const capstanBase = spec.baseFrictionN * Math.exp(spec.capstanMu * Math.min(geom.cumulativeTurningRad, 6.5));
  const vasospasmDragMult = inVasospasm ? 1 + 0.4 * (activeVasospasm?.severity ?? 0.5) : 1;
  const capstanForce = capstanBase * vasospasmDragMult;
  const motionDrag = Math.abs(deltaMm) > 0.001 ? 0.35 + Math.min(2.2, speedMmPerSec * 0.06) : 0;

  // Additional drag when actively pulling an engaged clot
  let clotPullDrag = 0;
  if (
    deltaMm < -0.005 &&
    (thrombus.status === 'engaged' || thrombus.status === 'retrieving') &&
    (activeId === 'stentriever' || (activeId === 'aspiration' && coaxial.aspirationPumpOn))
  ) {
    clotPullDrag =
      thrombus.firmness === 'firm_calcified' ? 4.8 : thrombus.firmness === 'mixed' ? 3.2 : 2.1;
  }

  const rawForceN = clamp(
    capstanForce + motionDrag + calcResistance + extraResistanceN + clotPullDrag + jTipWallForceN,
    0.2,
    25
  );

  // Smooth haptic response filter (fast attack on spikes, gentle release when stopped)
  const blend = rawForceN > dev.tipForceN ? clamp(dt * 12, 0.25, 1) : clamp(dt * 6, 0.15, 1);
  const smoothedForceN = clamp(dev.tipForceN + (rawForceN - dev.tipForceN) * blend, 0, 25);

  if (smoothedForceN > 14.5 && Math.abs(deltaMm) > 0.01 && !blocked) {
    events.push({
      severity: 'warning',
      code: 'WALL_STRESS_HIGH',
      message: `Elevated catheter force (${smoothedForceN.toFixed(1)} N) in ${tipNode?.segmentName ?? 'vessel'} — ease forward pressure.`,
    });
  }

  const updatedActive: DeviceState = {
    ...dev,
    insertionMm: geom.insertionMm,
    pathNodeIds: geom.pathNodeIds,
    tipNodeId: geom.tipNodeId,
    tipSubT: geom.tipSubT,
    tipPosition: geom.tipPosition,
    curvePoints: geom.curvePoints,
    jTipPoints,
    jTipWallContact,
    jTipDeflection,
    tipForceN: smoothedForceN,
    buckling,
  };

  const nextDevices: Record<DeviceId, DeviceState> = {
    ...coaxial.devices,
    [activeId]: updatedActive,
  };

  let nextStentDeployed = coaxial.stentrieverDeployed;

  // Keep microcatheter synchronized when retracting an unsheathed stentriever (pin-and-pull unit retrieval)
  if (activeId === 'stentriever' && deltaMm < 0 && nextStentDeployed > 0.05) {
    const mc = nextDevices.microcatheter;
    const stentProximalArc = Math.max(
      0,
      updatedActive.insertionMm - STENT_WORKING_LENGTH_MM * nextStentDeployed
    );
    if (mc.inserted && mc.insertionMm > stentProximalArc) {
      const mcGeom = buildDeviceGeometry(
        graph,
        updatedActive.pathNodeIds,
        stentProximalArc,
        mc.outerDiameterMm,
        false
      );
      nextDevices.microcatheter = {
        ...mc,
        insertionMm: mcGeom.insertionMm,
        pathNodeIds: mcGeom.pathNodeIds,
        tipNodeId: mcGeom.tipNodeId,
        tipSubT: mcGeom.tipSubT,
        tipPosition: mcGeom.tipPosition,
        curvePoints: mcGeom.curvePoints,
      };
    }

    // If stentriever is pulled all the way back into aspiration/BGC after clot extraction, fold it smoothly
    const sheathArc = Math.max(
      nextDevices.aspiration.inserted ? nextDevices.aspiration.insertionMm : 0,
      nextDevices.bgc.inserted ? nextDevices.bgc.insertionMm : 0
    );
    if (
      updatedActive.insertionMm <= sheathArc + 2 &&
      (thrombus.status === 'extracted' || thrombus.status === 'fragmented')
    ) {
      nextStentDeployed = 0;
    }
  }

  const nextStentPushFluff = nextStentDeployed < 0.25 ? false : Boolean(coaxial.stentPushFluff);
  const nextStentRadialBoost = nextStentPushFluff ? (coaxial.stentRadialBoost ?? 1.35) : 1.0;

  // Compute global max wall stress across all inserted devices
  let maxWallStress = 0;
  for (const d of Object.values(nextDevices)) {
    if (!d.inserted) continue;
    let devWall = 0;
    for (const pt of d.curvePoints) {
      if (pt.wallContact > devWall) devWall = pt.wallContact;
    }
    const forceNorm = clamp(d.tipForceN / 18, 0, 1);
    const stress = d.buckling ? Math.max(0.9, devWall) : clamp(devWall * 0.65 + forceNorm * 0.45, 0, 1);
    if (stress > maxWallStress) maxWallStress = stress;
  }

  const upcomingBifurcation = computeUpcomingBifurcation(graph, updatedActive);

  return {
    state: {
      ...state,
      coaxial: {
        ...coaxial,
        devices: nextDevices,
        stentrieverDeployed: nextStentDeployed,
        stentPushFluff: nextStentPushFluff,
        stentRadialBoost: nextStentRadialBoost,
        ophthalmicLedgeSnagged,
        hapticForceN: smoothedForceN,
        maxWallStress,
        upcomingBifurcation,
      },
    },
    events,
  };
}

/**
 * Public single-step device advancement helper (safe to call directly from UI controls or tests).
 */
export function advanceActiveDevice(
  state: SimulationState,
  graph: VascularGraph,
  deltaMm: number,
  dtSec: number
): SimulationState {
  const { state: nextState, events } = advanceActiveDeviceInternal(state, graph, deltaMm, dtSec);
  if (events.length === 0) return nextState;
  const metrics = updateProcedureMetrics(nextState, graph, 0, events);
  return { ...nextState, metrics };
}

/**
 * Collects live wall-push contact demands from the microwire J-tip and high-contact catheter outer bends
 * so the coupled deformable artery solver can apply Holzapfel directional wall tenting and whole-segment lateral shift.
 */
function collectWallContactPushInputs(
  state: SimulationState,
  graph: VascularGraph,
  advanceSpeedMmPerSec: number
): WallContactPushInput[] {
  const inputs: WallContactPushInput[] = [];
  const livePos = state.deformation?.positions;
  const wallContacts = state.deformation?.wallContacts;

  // 1. Microwire J-tip wall push demand
  const wire = state.coaxial.devices.microwire;
  if (wire?.inserted && wire.pathNodeIds.length > 0) {
    const wireAdv = state.coaxial.activeDevice === 'microwire' ? advanceSpeedMmPerSec : 0;
    const jRes = solveEndoluminalJTip(graph, wire, state.thrombus, {
      deformedPositions: livePos,
      vasospasm: state.vasospasm,
      wallContacts,
      perforation: state.perforation,
      advanceSpeedMmPerSec: wireAdv,
      distalTorqueDeg: wire.distalTorqueDeg ?? wire.torqueDeg,
    });
    if (jRes.wirePushInput) {
      inputs.push(jRes.wirePushInput);
    }
  }

  // 2. High-contact outer-bend elbows for stiff catheters (SOFIA 6F / Phenom 21)
  for (const id of ['aspiration', 'microcatheter'] as const) {
    const dev = state.coaxial.devices[id];
    if (!dev?.inserted || dev.pathNodeIds.length < 3) continue;
    const g = buildDeviceGeometry(graph, dev.pathNodeIds, dev.insertionMm, dev.outerDiameterMm, dev.buckling, {
      positions: livePos,
      vasospasm: state.vasospasm,
      wallContacts,
      deviceId: id,
    });
    if (g.peakBendContact) {
      inputs.push({
        ...g.peakBendContact,
        advanceSpeedMmPerSec: state.coaxial.activeDevice === id ? advanceSpeedMmPerSec : 0,
      });
    }
  }

  return inputs;
}

/**
 * v9: Lockstep synchronization of ALL inserted coaxial devices, microwire J-tip & thrombus onto the
 * EXACT final live deformed arterial coordinates (`deformation.positions`, `deformation.wallContacts`,
 * and live `vasospasm` radii), guaranteeing zero geometric lag and zero unphysical wall escape.
 */
function syncDevicesAndThrombusToLiveDeformation(
  state: SimulationState,
  graph: VascularGraph,
  deformation: ArterialDeformationState,
  advanceSpeedMmPerSec: number,
  dtSec: number
): SimulationState {
  const deformedPositions = deformation.positions;
  const n = graph.orderedNodeIds.length;
  if (deformedPositions.length !== n * 3) return state;

  const idxMap = getGraphNodeIndexMap(graph);

  const getDelta = (nodeId: string): Vec3 => {
    const idx = idxMap.get(nodeId);
    const node = graph.nodes[nodeId];
    if (idx === undefined || !node) return { x: 0, y: 0, z: 0 };
    return {
      x: deformedPositions[idx * 3] - node.position.x,
      y: deformedPositions[idx * 3 + 1] - node.position.y,
      z: deformedPositions[idx * 3 + 2] - node.position.z,
    };
  };

  const nextDevices = { ...state.coaxial.devices };
  const deviceIds: DeviceId[] = ['bgc', 'aspiration', 'microcatheter', 'microwire', 'stentriever'];
  let wireTurnRad = 0;

  for (const id of deviceIds) {
    const dev = state.coaxial.devices[id];
    if (!dev || !dev.inserted || dev.pathNodeIds.length === 0) {
      if (id === 'microwire' && dev && (!dev.inserted || dev.pathNodeIds.length === 0)) {
        nextDevices.microwire = {
          ...dev,
          jTipPoints: [],
          jTipWallContact: 0,
          jTipDeflection: 0,
        };
      }
      continue;
    }

    // Build device curve points directly on live deformed centerline with strict endoluminal clamping!
    const liveGeom = buildDeviceGeometry(
      graph,
      dev.pathNodeIds,
      dev.insertionMm,
      dev.outerDiameterMm,
      dev.buckling,
      {
        positions: deformedPositions,
        vasospasm: state.vasospasm,
        wallContacts: deformation.wallContacts,
        deviceId: id,
      }
    );

    if (id === 'microwire') {
      wireTurnRad = liveGeom.cumulativeTurningRad;
    }

    nextDevices[id] = {
      ...dev,
      curvePoints: liveGeom.curvePoints,
      tipPosition: liveGeom.tipPosition,
      tipNodeId: liveGeom.tipNodeId,
      tipSubT: liveGeom.tipSubT,
    };
  }

  // Solve final lumen-clamped 10-point elastic J-tip & smooth Capstan distalTorqueDeg on exact final positions!
  let hapticForceN = state.coaxial.hapticForceN;
  const wire = nextDevices.microwire;
  if (wire?.inserted && wire.pathNodeIds.length > 0) {
    const prevDistal = wire.distalTorqueDeg ?? wire.torqueDeg;
    const lagRate = clamp(15.0 * Math.exp(-0.2 * Math.min(wireTurnRad, 5.5)), 5.0, 16.0);
    const nextDistalTorqueDeg = normalizeAngleDeg(
      prevDistal + shortestAngleDeltaDeg(prevDistal, wire.torqueDeg) * clamp(dtSec * lagRate, 0, 1)
    );
    const wireAdv = state.coaxial.activeDevice === 'microwire' ? advanceSpeedMmPerSec : 0;
    const jRes = solveEndoluminalJTip(graph, wire, state.thrombus, {
      deformedPositions,
      vasospasm: state.vasospasm,
      wallContacts: deformation.wallContacts,
      perforation: state.perforation,
      advanceSpeedMmPerSec: wireAdv,
      distalTorqueDeg: nextDistalTorqueDeg,
    });

    // Subtle tactile wall-contact force baseline even when holding torque against endothelium
    const wallForceFloor =
      jRes.jTipWallContact > 0.1
        ? DEVICE_SPECS.microwire.baseFrictionN + 0.55 + jRes.jTipWallContact * 1.45
        : DEVICE_SPECS.microwire.baseFrictionN;
    const nextWireForce = clamp(Math.max(wire.tipForceN, wallForceFloor), 0, 25);

    nextDevices.microwire = {
      ...wire,
      distalTorqueDeg: nextDistalTorqueDeg,
      jTipPoints: jRes.jTipPoints,
      jTipWallContact: jRes.jTipWallContact,
      jTipDeflection: jRes.jTipDeflection,
      tipForceN: nextWireForce,
    };
    if (state.coaxial.activeDevice === 'microwire') {
      hapticForceN = nextWireForce;
    }
  }

  // Keep thrombus center position riding inside the deformed artery lumen
  let nextThrombus = state.thrombus;
  const clotNode = graph.nodes[state.thrombus.currentNodeId];
  if (clotNode && state.thrombus.status !== 'extracted') {
    const d = getDelta(clotNode.id);
    if (state.thrombus.status === 'occluding' || state.thrombus.status === 'engaged') {
      nextThrombus = {
        ...state.thrombus,
        currentPosition: {
          x: clotNode.position.x + d.x,
          y: clotNode.position.y + d.y,
          z: clotNode.position.z + d.z,
        },
      };
    } else if (state.thrombus.status === 'retrieving') {
      nextThrombus = {
        ...state.thrombus,
        currentPosition: {
          x: state.thrombus.currentPosition.x + d.x,
          y: state.thrombus.currentPosition.y + d.y,
          z: state.thrombus.currentPosition.z + d.z,
        },
      };
    }
  }

  return {
    ...state,
    coaxial: {
      ...state.coaxial,
      devices: nextDevices,
      hapticForceN,
    },
    thrombus: nextThrombus,
  };
}

/**
 * Master real-time simulation step (60 FPS safe):
 * 1. Applies J-tip torque & coaxial device advancement/retraction
 * 2. Runs thrombectomy extraction mechanics (Stentriever/Solumbra + ADAPT Vacuum)
 * 3. Steps coupled Rust/WASM XPBD deformable arteries, Ford pulsatile hemodynamics, 2-layer TVD contrast & particles
 * 4. Syncs live coaxial devices & thrombus onto the deformed arterial lumen
 * 5. Updates clinical proficiency metrics, radiation dose, proctor steps, and mTICI grade
 */
export function stepSimulationPhysics(
  state: SimulationState,
  graph: VascularGraph,
  dtSec: number,
  inputs: SimulationInputs
): SimulationState {
  const dt = clamp(dtSec, 0.001, 0.1);
  let next = state;
  const allEvents: PhysicsEvent[] = [];

  // 1. Apply imaging / contrast triggers
  let fluoroMode = next.fluoroMode;
  let contrast = {
    ...next.contrast,
    injecting: inputs.injectingContrast,
    rateMlPerSec: clamp(inputs.contrastRateMlPerSec || next.contrast.rateMlPerSec || 5.5, 1.5, 9),
  };

  if (inputs.dsaTriggered) {
    fluoroMode = 'dsa';
    const zeroTerr = {
      aorta: 0,
      right_ica: 0,
      left_ica: 0,
      right_eca: 0,
      left_eca: 0,
      right_mca: 0,
      left_mca: 0,
      right_aca: 0,
      left_aca: 0,
      posterior: 0,
    };
    contrast = {
      ...contrast,
      injecting: true,
      dsaActive: true,
      dsaElapsedSec: 0,
      peakNodeConcentration: {},
      capillaryBlush: { ...zeroTerr },
      venousPhaseByTerritory: { ...zeroTerr },
      angiographicPhase: 'arterial',
    };
  } else if (fluoroMode === 'dsa' && inputs.injectingContrast && !contrast.dsaActive) {
    const zeroTerr = {
      aorta: 0,
      right_ica: 0,
      left_ica: 0,
      right_eca: 0,
      left_eca: 0,
      right_mca: 0,
      left_mca: 0,
      right_aca: 0,
      left_aca: 0,
      posterior: 0,
    };
    contrast = {
      ...contrast,
      dsaActive: true,
      dsaElapsedSec: 0,
      peakNodeConcentration: {},
      capillaryBlush: { ...zeroTerr },
      venousPhaseByTerritory: { ...zeroTerr },
    };
  }

  next = {
    ...next,
    fluoroMode,
    fluoroPedalDown: inputs.fluoroPedalDown,
    contrast,
  };

  // 2. Apply wire/device J-tip torque rotation
  if (Math.abs(inputs.torqueSpeedDegPerSec) > 0.01) {
    next = rotateActiveDeviceTorque(next, graph, inputs.torqueSpeedDegPerSec * dt);
  }

  // 3. Apply device push/pull or gentle haptic relaxation when stationary
  const deltaMm = inputs.advanceSpeedMmPerSec * dt;
  if (Math.abs(deltaMm) > 1e-5) {
    const adv = advanceActiveDeviceInternal(next, graph, deltaMm, dt);
    next = adv.state;
    allEvents.push(...adv.events);
  } else {
    // Relax transient buckling & peak force back toward resting capstan baseline
    const activeId = next.coaxial.activeDevice;
    const dev = next.coaxial.devices[activeId];
    if (dev && dev.inserted) {
      const restForce = DEVICE_SPECS[activeId].baseFrictionN;
      const relaxedForce = dev.tipForceN + (restForce - dev.tipForceN) * clamp(dt * 4, 0, 1);
      const updatedDev: DeviceState = {
        ...dev,
        tipForceN: relaxedForce,
        buckling: false,
      };
      next = {
        ...next,
        coaxial: {
          ...next.coaxial,
          devices: { ...next.coaxial.devices, [activeId]: updatedDev },
          hapticForceN: relaxedForce,
          upcomingBifurcation: computeUpcomingBifurcation(graph, updatedDev),
        },
      };
    }
  }

  // 4. Thrombectomy mechanics (Stentriever integration/retrieval & ADAPT porous vacuum ingestion/retrieval)
  const thromb = stepThrombectomyInteraction(
    next.coaxial,
    next.thrombus,
    graph,
    dt,
    inputs.advanceSpeedMmPerSec,
    { elapsedSec: next.metrics.procedureElapsedSec, microCfd: next.microCfd }
  );
  next = {
    ...next,
    coaxial: thromb.coaxial,
    thrombus: thromb.thrombus,
    metrics: thromb.passIncremented
      ? { ...next.metrics, passesAttempted: next.metrics.passesAttempted + 1 }
      : next.metrics,
  };
  allEvents.push(...thromb.events);

  // 5. Coupled Rust/WASM (or TS mirror) XPBD Deformable Arteries + Pulsatile Poiseuille Hemodynamics + Particles + 3D Micro-CFD + v9 Wall Tenting
  const pullSpeedMmPerSec =
    inputs.advanceSpeedMmPerSec < 0 &&
    (next.coaxial.activeDevice === 'stentriever' || next.coaxial.activeDevice === 'aspiration')
      ? Math.abs(inputs.advanceSpeedMmPerSec)
      : 0;

  const wallPushInputs = collectWallContactPushInputs(next, graph, inputs.advanceSpeedMmPerSec);
  const coupled = stepCoupledPhysicsBridge(next, graph, dt, pullSpeedMmPerSec, wallPushInputs);
  next = {
    ...next,
    coaxial: {
      ...next.coaxial,
      aspirationBevelAlign: coupled.bevelAlign,
    },
    contrast: coupled.contrast,
    deformation: coupled.deformation,
    particles: coupled.particles,
    microCfd: coupled.microCfd,
  };

  // Sync live coaxial devices, lumen-constrained J-tip & thrombus cleanly onto exact final deformed arterial lumen
  next = syncDevicesAndThrombusToLiveDeformation(
    next,
    graph,
    coupled.deformation,
    inputs.advanceSpeedMmPerSec,
    dt
  );

  if (coupled.deformation.maxShiftMm > 4.6 && next.thrombus.status === 'retrieving') {
    allEvents.push({
      severity: 'warning',
      code: 'PERFORATOR_STRETCH',
      message:
        'Excessive M1 traction — lenticulostriate perforator stretch risk; maintain steady slow pull with BGC flow arrest',
    });
  }

  // 5b. v8: Dynamic Clinical Complications — Mechanical Vasospasm, IA Verapamil, Perforation, Cushing Reflex & BGC Tamponade
  const prevVasospasm = next.vasospasm ?? createInitialVasospasmState();
  const nextVasospasm: VasospasmState = {
    ...prevVasospasm,
    affectedNodeIds: [...prevVasospasm.affectedNodeIds],
  };

  const activeIdAfter = next.coaxial.activeDevice;
  const activeDevAfter = next.coaxial.devices[activeIdAfter];
  const bgcIns = next.coaxial.devices.bgc?.insertionMm ?? 0;
  const isIntracranialTraumaSite =
    Boolean(activeDevAfter?.inserted) &&
    activeIdAfter !== 'bgc' &&
    activeDevAfter.insertionMm > bgcIns + 16;

  // IA Verapamil active smooth-muscle relaxation (~6s)
  if (nextVasospasm.verapamilActiveSec > 0) {
    nextVasospasm.verapamilActiveSec = Math.max(0, nextVasospasm.verapamilActiveSec - dt);
    const wasActive = nextVasospasm.active;
    nextVasospasm.severity = Math.max(0, nextVasospasm.severity - dt * 0.115);
    if (nextVasospasm.severity < 0.05) {
      nextVasospasm.severity = 0;
      nextVasospasm.active = false;
      nextVasospasm.affectedNodeIds = [];
      if (wasActive) {
        allEvents.push({
          severity: 'info',
          code: 'VASOSPASM_RESOLVED',
          message:
            'Mechanical vasospasm resolved following IA Verapamil — normal arterial caliber and antegrade flow restored.',
        });
      }
    }
  } else if (
    !next.autopilotActive &&
    isIntracranialTraumaSite &&
    (activeDevAfter.tipForceN > 11.2 ||
      (activeDevAfter.tipForceN > 9.2 &&
        (activeDevAfter.buckling || Math.abs(inputs.advanceSpeedMmPerSec) > 12.5)) ||
      coupled.deformation.maxShiftMm > 5.2)
  ) {
    // Sustained aggressive/traumatic intracranial manipulation triggers mechanical vasospasm
    const rate = activeDevAfter.tipForceN > 12.5 || activeDevAfter.buckling ? 0.34 : 0.22;
    const targetSev = clamp(0.42 + Math.max(0, activeDevAfter.tipForceN - 9.2) * 0.035, 0.42, 0.58);
    if (nextVasospasm.severity < targetSev) {
      nextVasospasm.severity = Math.min(targetSev, nextVasospasm.severity + dt * rate);
    }
    if (nextVasospasm.severity >= 0.14) {
      const wasInactive = !nextVasospasm.active;
      nextVasospasm.active = true;
      if (nextVasospasm.affectedNodeIds.length === 0) {
        const siteNode = graph.nodes[activeDevAfter.tipNodeId] ?? graph.nodes[next.thrombus.anchorNodeId];
        if (siteNode) {
          nextVasospasm.segmentName = siteNode.segmentName;
          nextVasospasm.affectedNodeIds = collectVasospasmNeighborhood(graph, siteNode.id);
        }
      }
      if (wasInactive || nextVasospasm.severity > 0.32) {
        allEvents.push({
          severity: 'warning',
          code: 'VASOSPASM',
          message: `Mechanical vasospasm in ${nextVasospasm.segmentName || 'intracranial artery'} (-${Math.round(nextVasospasm.severity * 100)}% caliber) — ease pressure and infuse IA Verapamil.`,
        });
      }
    }
  } else if (nextVasospasm.active && nextVasospasm.severity > 0) {
    // Very slow natural recovery without vasodilator
    nextVasospasm.severity = Math.max(0.08, nextVasospasm.severity - dt * 0.006);
  }

  // Apply Poiseuille (1 - severity)^2.6 hemodynamic flow reduction along constricted vessels & descendants
  if (nextVasospasm.active && nextVasospasm.severity > 0.02 && nextVasospasm.affectedNodeIds.length > 0) {
    const spasmFlowFactor = Math.pow(clamp(1 - nextVasospasm.severity, 0.25, 1), 2.6);
    const affectedAndDownstream = new Set<string>(nextVasospasm.affectedNodeIds);
    const bfsQueue = [...nextVasospasm.affectedNodeIds];
    let head = 0;
    while (head < bfsQueue.length) {
      const nid = bfsQueue[head++];
      const node = graph.nodes[nid];
      if (!node) continue;
      for (const cid of node.childrenIds) {
        if (!affectedAndDownstream.has(cid)) {
          affectedAndDownstream.add(cid);
          bfsQueue.push(cid);
        }
      }
    }
    // Build fresh map in a single O(N) pass (avoids V8 997-key SMI->Double hidden-class map deprecation cliff!)
    const prevFlow = next.contrast.nodeFlowFactor;
    const updatedFlowFactor: Record<string, number> = Object.create(null);
    for (let i = 0; i < graph.orderedNodeIds.length; i++) {
      const id = graph.orderedNodeIds[i];
      const f = prevFlow[id];
      if (f !== undefined) {
        updatedFlowFactor[id] = affectedAndDownstream.has(id)
          ? clamp(f * spasmFlowFactor, 0.04, 1)
          : f;
      }
    }
    next = {
      ...next,
      contrast: {
        ...next.contrast,
        nodeFlowFactor: updatedFlowFactor,
      },
    };
  }

  // Vessel perforation, SAH extravasation, Cushing reflex vitals & emergency BGC balloon tamponade
  const prevPerf = next.perforation ?? createInitialPerforationState();
  const nextPerf: PerforationState = {
    ...prevPerf,
    position: prevPerf.position ? { ...prevPerf.position } : null,
  };

  // Organic perforation trigger under severe unrestrained intracranial wall trauma (NEVER in Autopilot!)
  if (
    !next.autopilotActive &&
    !nextPerf.active &&
    isIntracranialTraumaSite &&
    ((activeDevAfter.tipForceN > 14.2 && activeDevAfter.buckling) ||
      (coupled.deformation.maxShiftMm > 6.4 && activeDevAfter.tipForceN > 10.5))
  ) {
    const perfNode = graph.nodes[activeDevAfter.tipNodeId] ?? graph.nodes[next.thrombus.anchorNodeId];
    nextPerf.active = true;
    nextPerf.sealed = false;
    nextPerf.nodeId = perfNode?.id ?? activeDevAfter.tipNodeId;
    nextPerf.segmentName = perfNode?.segmentName ?? 'Intracranial Artery';
    nextPerf.position = { ...activeDevAfter.tipPosition };
    nextPerf.extravasationMl = 0.35;
    nextPerf.plumeIntensity = 0.84;
    nextPerf.icpMmHg = 16;
    nextPerf.tamponadeProgress = 0;
    nextPerf.heartRateBpm = 68;
    nextPerf.systolicBp = 148;
    nextPerf.diastolicBp = 82;
    allEvents.push({
      severity: 'critical',
      code: 'VESSEL_PERFORATION',
      message: `CRITICAL: Vessel perforation & SAH contrast extravasation in ${nextPerf.segmentName}! Inflate BGC (B) immediately for balloon tamponade!`,
    });
  }

  if (nextPerf.active && !nextPerf.sealed) {
    const bgcArrest = next.coaxial.bgcBalloonInflated;
    const cardiacFlow = coupled.deformation.cardiacFlowFactor || 1.0;
    const bleedRateMlPerSec = bgcArrest ? 0.55 * 0.15 : 0.55;
    nextPerf.extravasationMl = clamp(nextPerf.extravasationMl + bleedRateMlPerSec * dt, 0, 28);

    const pulseNorm = clamp((cardiacFlow - 0.6) / 1.05, 0, 1);
    if (bgcArrest) {
      nextPerf.tamponadeProgress = clamp(nextPerf.tamponadeProgress + dt / 5.5, 0, 1);
      nextPerf.plumeIntensity = clamp(
        (0.18 + 0.1 * pulseNorm) * (1 - nextPerf.tamponadeProgress),
        0.02,
        0.28
      );
    } else {
      nextPerf.tamponadeProgress = Math.max(0, nextPerf.tamponadeProgress - dt * 0.18);
      nextPerf.plumeIntensity = clamp(0.45 + 0.5 * pulseNorm, 0.35, 1.0);
    }

    // ICP rises smoothly from 12 -> 42 mmHg with subarachnoid blood volume, driving Cushing reflex vitals
    const targetIcp = clamp(12 + nextPerf.extravasationMl * 7.2, 12, 42);
    nextPerf.icpMmHg = clamp(nextPerf.icpMmHg + (targetIcp - nextPerf.icpMmHg) * clamp(dt * 1.8, 0, 1), 12, 42);
    const cushingFrac = clamp((nextPerf.icpMmHg - 12) / 30, 0, 1);
    nextPerf.heartRateBpm = Math.round(72 - 24 * cushingFrac); // 72 -> 48 BPM bradycardia
    nextPerf.systolicBp = Math.round(138 + 50 * cushingFrac);  // 138 -> 188 mmHg hypertension
    nextPerf.diastolicBp = Math.round(76 + 28 * cushingFrac);  // 76 -> 104 mmHg

    if (nextPerf.tamponadeProgress >= 1.0) {
      nextPerf.sealed = true;
      nextPerf.tamponadeProgress = 1.0;
      nextPerf.plumeIntensity = 0;
      allEvents.push({
        severity: 'info',
        code: 'PERFORATION_SEALED',
        message:
          'Arterial rent sealed via BGC tamponade — perform Table-Side DynaCT to evaluate SAH.',
      });
    }
  } else if (nextPerf.active && nextPerf.sealed) {
    nextPerf.plumeIntensity = 0;
    nextPerf.icpMmHg = Math.max(15, nextPerf.icpMmHg - dt * 2.4);
    const remFrac = clamp((nextPerf.icpMmHg - 12) / 30, 0, 1);
    nextPerf.heartRateBpm = Math.round(72 - 24 * remFrac);
    nextPerf.systolicBp = Math.round(138 + 50 * remFrac);
    nextPerf.diastolicBp = Math.round(76 + 28 * remFrac);
  }

  next = {
    ...next,
    vasospasm: nextVasospasm,
    perforation: nextPerf,
  };

  // 6. Clinical metrics, radiation DAP, proctor checklist, and mTICI reperfusion grading
  const updatedMetrics = updateProcedureMetrics(next, graph, dt, allEvents);

  return {
    ...next,
    metrics: updatedMetrics,
  };
}
