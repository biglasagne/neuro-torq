/**
 * NeuroVIST v8 — Pre-Op Patient-Specific Vascular Twin Anatomy Planner
 *
 * Derives quantitative neurointerventional access metrics directly from each patient's
 * 3D LPS `VascularGraph`:
 *   - Aortic Arch Type (Type I / II / III)
 *   - ICA Siphon (or Vertebrobasilar) Tortuosity Index & Grade I–IV
 *   - Target Thrombus Vessel Caliber (mm) & Distance to Nearest Proximal Bifurcation (mm)
 *   - Optimal Unwrapped Working Angle (Plane A LAO/RAO & CRAN/CAUD) via 3D bifurcation-plane normal
 *   - Evidence-based First-Line Thrombectomy Strategy (ADAPT vs Solumbra vs SAVE + Push-and-Fluff)
 */
import type {
  ClinicalCase,
  PreOpAnatomySummary,
  ThrombusState,
  VascularGraph,
  Vec3,
  VesselNode,
} from '../types/simulation';
import { collectNodesForClot } from './anatomyGenerator';

const RAD2DEG = 180 / Math.PI;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function len3(v: Vec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function norm3(v: Vec3, fallback: Vec3 = { x: 0, y: -1, z: 0 }): Vec3 {
  const l = len3(v);
  if (l < 1e-6) return { ...fallback };
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function getPathFromRoot(graph: VascularGraph, targetId: string): VesselNode[] {
  const path: VesselNode[] = [];
  const seen = new Set<string>();
  let cur: VesselNode | undefined = graph.nodes[targetId];
  while (cur && !seen.has(cur.id)) {
    seen.add(cur.id);
    path.push(cur);
    cur = cur.parentId ? graph.nodes[cur.parentId] : undefined;
  }
  path.reverse();
  return path;
}

function formatCArmLabel(laoRaoDeg: number, cranCaudDeg: number): string {
  const h =
    laoRaoDeg === 0
      ? 'AP 0°'
      : laoRaoDeg > 0
        ? `LAO ${laoRaoDeg}°`
        : `RAO ${Math.abs(laoRaoDeg)}°`;
  const v =
    cranCaudDeg === 0
      ? '0°'
      : cranCaudDeg > 0
        ? `CRAN ${cranCaudDeg}°`
        : `CAUD ${Math.abs(cranCaudDeg)}°`;
  return `${h} · ${v}`;
}

/**
 * Walks distally along `startNode` for ~`targetDistMm` along its primary child to obtain
 * a noise-free chord direction vector.
 */
function distalChordDirection(
  graph: VascularGraph,
  startNode: VesselNode,
  targetDistMm = 10
): Vec3 {
  let cur = startNode;
  let accum = 0;
  for (let step = 0; step < 12 && accum < targetDistMm; step++) {
    if (cur.childrenIds.length === 0) break;
    let best = graph.nodes[cur.childrenIds[0]];
    for (const cid of cur.childrenIds) {
      const c = graph.nodes[cid];
      if (c && (!best || c.radius > best.radius)) best = c;
    }
    if (!best) break;
    accum += dist3(cur.position, best.position);
    cur = best;
  }
  if (cur.id === startNode.id) return norm3(startNode.tangent, { x: 1, y: 0, z: 0 });
  return norm3(sub3(cur.position, startNode.position), startNode.tangent);
}

/**
 * Computes the optimal frontal Plane A C-arm working angle `(laoRaoDeg, cranCaudDeg)`
 * that looks orthogonal to the local occlusion & bifurcation plane so both the parent
 * trunk and daughter branches unwrap with minimal foreshortening.
 *
 * Uses the exact inverse of `drrProjection.ts`:
 *   beamDir = (cos(phi)*sin(theta), -cos(phi)*cos(theta), sin(phi))
 *   theta = atan2(beamDir.x, -beamDir.y) -> laoRaoDeg
 *   phi   = asin(beamDir.z)              -> cranCaudDeg
 */
export function computeOptimalWorkingAngle(
  graph: VascularGraph,
  thrombus: ThrombusState
): { laoRaoDeg: number; cranCaudDeg: number; label: string } {
  const anchor =
    graph.nodes[thrombus.anchorNodeId] ??
    graph.nodes[thrombus.coveredNodeIds[0]] ??
    graph.nodes[graph.recommendedAccessNodeId] ??
    graph.nodes[graph.rootNodeId];

  if (!anchor) {
    return { laoRaoDeg: 0, cranCaudDeg: 8, label: formatCArmLabel(0, 8) };
  }

  // 1. Primary occlusion axis vector (v1) spanning the clot segment
  const coveredNodes = thrombus.coveredNodeIds
    .map((id) => graph.nodes[id])
    .filter((n): n is VesselNode => Boolean(n));
  const lastClotNode = coveredNodes.length >= 2 ? coveredNodes[coveredNodes.length - 1] : null;
  const v1 =
    lastClotNode && dist3(anchor.position, lastClotNode.position) > 2.5
      ? norm3(sub3(lastClotNode.position, anchor.position), anchor.tangent)
      : distalChordDirection(graph, anchor, 12);

  // 2. Locate nearest bifurcation (either inside clot like Basilar Tip / Carotid-T, or within 22 mm proximally)
  let bifNode: VesselNode | null = null;
  for (const n of coveredNodes) {
    if (n.childrenIds.length >= 2) {
      bifNode = n;
      break;
    }
  }
  if (!bifNode) {
    let walk: VesselNode | undefined = anchor;
    let distBack = 0;
    for (let i = 0; i < 14 && walk && distBack <= 24; i++) {
      if (walk.childrenIds.length >= 2) {
        bifNode = walk;
        break;
      }
      const p: VesselNode | undefined = walk.parentId ? graph.nodes[walk.parentId] : undefined;
      if (!p) break;
      distBack += dist3(walk.position, p.position);
      walk = p;
    }
  }

  // 3. Construct secondary plane vector (v2) from sibling daughter branch or proximal parent chord
  let v2: Vec3 | null = null;
  const clotSet = new Set(thrombus.coveredNodeIds);
  if (bifNode && bifNode.childrenIds.length >= 2) {
    const children = bifNode.childrenIds
      .map((cid) => graph.nodes[cid])
      .filter((c): c is VesselNode => Boolean(c));
    const secondary =
      children.find((c) => !clotSet.has(c.id)) ??
      children.slice().sort((a, b) => a.radius - b.radius)[0];
    if (secondary) {
      v2 = distalChordDirection(graph, secondary, 10);
    }
  }
  if (!v2) {
    // Use proximal parent chord (e.g. supraclinoid ICA entering M1) to define the bend plane
    let prox = anchor;
    let accum = 0;
    for (let i = 0; i < 10 && accum < 12 && prox.parentId; i++) {
      const p = graph.nodes[prox.parentId];
      if (!p) break;
      accum += dist3(prox.position, p.position);
      prox = p;
    }
    if (accum > 2.5) {
      v2 = norm3(sub3(anchor.position, prox.position), { x: 0, y: 0, z: 1 });
    }
  }

  // 4. Compute orthogonal viewing direction (beam normal) in the AP frontal hemisphere
  const apVec: Vec3 = { x: 0, y: -1, z: 0 };
  let normal: Vec3;
  if (v2) {
    const rawCross = cross3(v1, v2);
    if (len3(rawCross) >= 0.16) {
      normal = norm3(rawCross, apVec);
    } else {
      // Nearly collinear: project AP vector orthogonal to v1
      const proj = dot3(apVec, v1);
      normal = norm3(
        { x: apVec.x - proj * v1.x, y: apVec.y - proj * v1.y, z: apVec.z - proj * v1.z },
        apVec
      );
    }
  } else {
    const proj = dot3(apVec, v1);
    normal = norm3(
      { x: apVec.x - proj * v1.x, y: apVec.y - proj * v1.y, z: apVec.z - proj * v1.z },
      apVec
    );
  }

  // Orient beam into frontal AP hemisphere (y < 0 = posterior source -> anterior detector)
  if (normal.y > 0) {
    normal = { x: -normal.x, y: -normal.y, z: -normal.z };
  }

  // If the bifurcation plane happens to be nearly sagittal (|normal.y| very small, near lateral),
  // blend smoothly with the orthogonal-to-v1 AP direction so Plane A remains an ergonomic frontal working view.
  if (Math.abs(normal.y) < 0.45) {
    const proj = dot3(apVec, v1);
    const orthoAp = norm3(
      { x: apVec.x - proj * v1.x, y: apVec.y - proj * v1.y, z: apVec.z - proj * v1.z },
      apVec
    );
    const w = clamp((0.45 - Math.abs(normal.y)) / 0.45, 0, 0.85);
    normal = norm3(
      {
        x: normal.x * (1 - w) + orthoAp.x * w,
        y: normal.y * (1 - w) + orthoAp.y * w,
        z: normal.z * (1 - w) + orthoAp.z * w,
      },
      apVec
    );
    if (normal.y > 0) {
      normal = { x: -normal.x, y: -normal.y, z: -normal.z };
    }
  }

  const rawLaoRao = Math.atan2(normal.x, -normal.y) * RAD2DEG;
  const rawCranCaud = Math.asin(clamp(normal.z, -1, 1)) * RAD2DEG;

  const laoRaoDeg = Math.round(clamp(rawLaoRao, -55, 55));
  const cranCaudDeg = Math.round(clamp(rawCranCaud, -25, 35));

  return {
    laoRaoDeg,
    cranCaudDeg,
    label: formatCArmLabel(laoRaoDeg, cranCaudDeg),
  };
}

function deriveArchType(clinicalCase: ClinicalCase): 'Type I' | 'Type II' | 'Type III' {
  const explicit = clinicalCase.archType || clinicalCase.graph.archType;
  if (explicit === 'Type I' || explicit === 'Type II' || explicit === 'Type III') {
    return explicit;
  }
  if (explicit === 'Bovine') {
    return 'Type III';
  }

  // Infer from aortic arch apex vs brachiocephalic origin vertical drop (in CCA diameters ≈ 7 mm)
  const nodes = Object.values(clinicalCase.graph.nodes);
  const aortaNodes = nodes.filter((n) => n.territory === 'aorta');
  if (aortaNodes.length < 3) return 'Type I';

  let apexZ = -Infinity;
  let brachioTakeoffZ: number | null = null;
  for (const n of aortaNodes) {
    if (n.segmentName.toLowerCase().includes('arch') && n.position.z > apexZ) {
      apexZ = n.position.z;
    }
    if (n.childrenIds.length >= 2 && n.segmentName.toLowerCase().includes('arch')) {
      const hasBrachioChild = n.childrenIds.some((cid) =>
        (clinicalCase.graph.nodes[cid]?.segmentName ?? '').toLowerCase().includes('brachio')
      );
      if (hasBrachioChild) brachioTakeoffZ = n.position.z;
    }
  }
  if (!Number.isFinite(apexZ) || brachioTakeoffZ === null) return 'Type I';
  const dropCcaDiameters = (apexZ - brachioTakeoffZ) / 7.0;
  if (dropCcaDiameters >= 2.0) return 'Type III';
  if (dropCcaDiameters >= 1.15) return 'Type II';
  return 'Type I';
}

function computeSiphonTortuosity(
  graph: VascularGraph,
  clotNodeId: string
): {
  grade: PreOpAnatomySummary['siphonTortuosityGrade'];
  index: number;
  maxCalcification: number;
  hasCervicalLoop: boolean;
} {
  const path = getPathFromRoot(graph, clotNodeId);
  if (path.length < 4) {
    return { grade: 'Grade I', index: 1.15, maxCalcification: 0, hasCervicalLoop: false };
  }

  const isPosterior = (graph.nodes[clotNodeId]?.territory ?? '') === 'posterior';
  const hasCervicalLoop = path.some((n) => /360°\s*loop/i.test(n.segmentName));

  // Isolate intracranial/cervical-siphon access segment along the path
  const seg = path.filter((n) => {
    if (isPosterior) {
      return /(Vertebral V3|Vertebral V4|Vertebrobasilar|Basilar)/i.test(n.segmentName);
    }
    return /(Cervical|Loop|Stenosis|Petrous|Lacerum|Cavernous|Ophthalmic|Supraclinoid|Communicating|Terminus)/i.test(
      n.segmentName
    );
  });

  const activeSeg = seg.length >= 4 ? seg : path.slice(Math.floor(path.length * 0.35));
  let arcMm = 0;
  let totalTurnRad = 0;
  let maxCalc = 0;

  for (let i = 0; i < activeSeg.length; i++) {
    maxCalc = Math.max(maxCalc, activeSeg[i].calcification ?? 0);
    if (i > 0) {
      arcMm += dist3(activeSeg[i - 1].position, activeSeg[i].position);
    }
    if (i > 0 && i + 1 < activeSeg.length) {
      const vIn = norm3(sub3(activeSeg[i].position, activeSeg[i - 1].position));
      const vOut = norm3(sub3(activeSeg[i + 1].position, activeSeg[i].position));
      totalTurnRad += Math.acos(clamp(dot3(vIn, vOut), -1, 1));
    }
  }

  const chordMm = Math.max(8, dist3(activeSeg[0].position, activeSeg[activeSeg.length - 1].position));
  const arcToChord = arcMm / chordMm;
  // Combine arc-to-chord elongation + cumulative angular deflection + plaque rigidity penalty
  const index = round2(arcToChord + 0.14 * totalTurnRad + (hasCervicalLoop ? 0.55 : 0) + maxCalc * 0.35);

  let grade: PreOpAnatomySummary['siphonTortuosityGrade'];
  if (index >= 2.85 || hasCervicalLoop) grade = 'Grade IV';
  else if (index >= 2.25) grade = 'Grade III';
  else if (index >= 1.65) grade = 'Grade II';
  else grade = 'Grade I';

  return { grade, index, maxCalcification: maxCalc, hasCervicalLoop };
}

function computeClotToBifurcationMm(graph: VascularGraph, anchorNodeId: string): number {
  const anchor = graph.nodes[anchorNodeId];
  if (!anchor) return 0;
  if (anchor.childrenIds.length >= 2) return 0;

  let walk: VesselNode | undefined = anchor;
  let distMm = 0;
  const visited = new Set<string>();
  while (walk && !visited.has(walk.id)) {
    visited.add(walk.id);
    if (walk.id !== anchor.id && walk.childrenIds.length >= 2) {
      return round1(distMm);
    }
    const parent: VesselNode | undefined = walk.parentId ? graph.nodes[walk.parentId] : undefined;
    if (!parent) break;
    distMm += dist3(walk.position, parent.position);
    walk = parent;
    if (distMm > 45) break;
  }
  return round1(Math.min(distMm, 25));
}

/**
 * Computes a complete pre-operative clinical anatomy summary for any built-in synthetic,
 * real TopCoW 2024, or user-imported clinical case.
 */
export function computePreOpAnatomySummary(clinicalCase: ClinicalCase): PreOpAnatomySummary {
  const { graph, initialClotNodeId, initialClotLengthMm, initialClotFirmness } = clinicalCase;
  const coveredNodeIds = collectNodesForClot(graph, initialClotNodeId, initialClotLengthMm);
  const clotNodes = coveredNodeIds
    .map((id) => graph.nodes[id])
    .filter((n): n is VesselNode => Boolean(n));

  const targetCaliberMm =
    clotNodes.length > 0
      ? round1(clotNodes.reduce((sum, n) => sum + n.radius * 2, 0) / clotNodes.length)
      : 2.6;

  const clotToBifurcationMm = computeClotToBifurcationMm(graph, initialClotNodeId);
  const archType = deriveArchType(clinicalCase);
  const siphon = computeSiphonTortuosity(graph, initialClotNodeId);

  const syntheticThrombus: ThrombusState = {
    id: `preop_${clinicalCase.id}`,
    anchorNodeId: initialClotNodeId,
    coveredNodeIds: coveredNodeIds.length > 0 ? coveredNodeIds : [initialClotNodeId],
    lengthMm: initialClotLengthMm,
    firmness: initialClotFirmness,
    extractionProgress: 0,
    engagement: 0,
    currentPosition: clotNodes[0]?.position ?? { x: 0, y: 0, z: 0 },
    currentNodeId: initialClotNodeId,
    status: 'occluding',
    distalEmboliNodeIds: [],
  };
  const recommendedPlaneA = computeOptimalWorkingAngle(graph, syntheticThrombus);

  let recommendedStrategy: PreOpAnatomySummary['recommendedStrategy'];
  if (
    initialClotFirmness === 'firm_calcified' ||
    siphon.grade === 'Grade III' ||
    siphon.grade === 'Grade IV'
  ) {
    recommendedStrategy = 'SAVE + Push-and-Fluff';
  } else if (
    targetCaliberMm >= 2.5 &&
    (initialClotFirmness === 'soft' || initialClotFirmness === 'mixed') &&
    (siphon.grade === 'Grade I' || siphon.grade === 'Grade II')
  ) {
    recommendedStrategy = 'ADAPT Direct Aspiration';
  } else {
    recommendedStrategy = 'Solumbra (Stentriever + 6F Asp)';
  }

  let difficultyNote: string;
  if (siphon.hasCervicalLoop) {
    difficultyNote =
      '360° cervical ICA loop & steep arch — advance 6F over microcatheter rail to avoid kink.';
  } else if (siphon.maxCalcification >= 0.6 || initialClotFirmness === 'firm_calcified') {
    difficultyNote =
      'Firm/calcified tandem occlusion — use SAVE + Push-and-Fluff or Cyclic 2Hz aspiration with BGC arrest.';
  } else if (siphon.grade === 'Grade III' || siphon.grade === 'Grade IV') {
    difficultyNote = `High siphon tortuosity (${siphon.grade}) — track 6F carefully past ophthalmic ledge over Phenom 21.`;
  } else if (targetCaliberMm < 2.2) {
    difficultyNote = `Distal ${targetCaliberMm.toFixed(1)} mm caliber — gentle Solumbra retrieval prevents perforator traction.`;
  } else {
    difficultyNote = `Favorable ${archType} access & ${targetCaliberMm.toFixed(1)} mm lumen — suited for ${recommendedStrategy}.`;
  }

  return {
    archType,
    siphonTortuosityGrade: siphon.grade,
    siphonTortuosityIndex: siphon.index,
    targetCaliberMm,
    clotToBifurcationMm,
    recommendedPlaneA,
    recommendedStrategy,
    difficultyNote,
  };
}
