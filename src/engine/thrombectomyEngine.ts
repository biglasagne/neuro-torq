import type {
  CoaxialSystemState,
  MicroCfdState,
  SimulationState,
  ThrombusState,
  VascularGraph,
  Vec3,
  VesselNode,
} from '../types/simulation';
import {
  captureRoadmapMask,
  clamp,
  collectClotNodes,
  computeOptimalTorqueForBranch,
  getGraphDescendants,
  getPathFromRoot,
  shortestAngleDeltaDeg,
  vec3Dist,
  vec3Dot,
  vec3Lerp,
  vec3Norm,
  vec3Sub,
} from './hemodynamics';
import {
  collectVasospasmNeighborhood,
  createInitialPerforationState,
  createInitialVasospasmState,
  deployOrRetractStentriever,
  setActiveDevice,
  type PhysicsEvent,
  type SimulationInputs,
} from './catheterPhysics';

const STENT_WORKING_LENGTH_MM = 20;

// ============================================================================
// Internal Path Interpolation & Distal Embolus Selection Helpers
// ============================================================================

function samplePositionAlongPath(
  graph: VascularGraph,
  pathNodeIds: string[],
  targetArcMm: number
): { nodeId: string; position: Vec3; arcMm: number } {
  const valid = pathNodeIds.filter((id) => Boolean(graph.nodes[id]));
  if (valid.length === 0) {
    const root = graph.nodes[graph.rootNodeId];
    return {
      nodeId: root?.id ?? '',
      position: root ? { ...root.position } : { x: 0, y: 0, z: 0 },
      arcMm: 0,
    };
  }

  const arcs: number[] = [];
  for (let i = 0; i < valid.length; i++) {
    const n = graph.nodes[valid[i]];
    if (i === 0) {
      arcs.push(n.arcLengthFromRoot);
    } else {
      const prev = graph.nodes[valid[i - 1]];
      const seg = Math.max(0.25, vec3Dist(prev.position, n.position));
      arcs.push(n.arcLengthFromRoot > arcs[i - 1] + 0.05 ? n.arcLengthFromRoot : arcs[i - 1] + seg);
    }
  }

  const clamped = clamp(targetArcMm, arcs[0], arcs[arcs.length - 1]);
  let idx = 0;
  for (let i = 0; i < arcs.length - 1; i++) {
    if (clamped >= arcs[i] - 1e-4) idx = i;
    else break;
  }

  if (valid.length === 1 || idx >= valid.length - 1) {
    const n = graph.nodes[valid[valid.length - 1]];
    return { nodeId: n.id, position: { ...n.position }, arcMm: arcs[arcs.length - 1] };
  }

  const span = Math.max(1e-4, arcs[idx + 1] - arcs[idx]);
  const t = clamp((clamped - arcs[idx]) / span, 0, 1);
  const nA = graph.nodes[valid[idx]];
  const nB = graph.nodes[valid[idx + 1]];
  return {
    nodeId: t >= 0.5 ? nB.id : nA.id,
    position: vec3Lerp(nA.position, nB.position, t),
    arcMm: clamped,
  };
}

/**
 * Selects a realistic secondary distal cortical branch node for an embolus shower if clot fragments.
 * Prefers a child branch of the first bifurcation downstream of the occlusion so mTICI drops realistically
 * to 2b/2a rather than re-occluding the entire proximal trunk.
 */
function pickDistalEmbolusNodeId(graph: VascularGraph, thrombus: ThrombusState): string | null {
  const anchor = graph.nodes[thrombus.anchorNodeId];
  if (!anchor) return null;

  const descendants = getGraphDescendants(graph, anchor.id);
  if (descendants.length === 0) return null;

  // Look for a bifurcation downstream of the clot and shower one of its daughter branches
  const clotSet = new Set(thrombus.coveredNodeIds);
  for (const id of [anchor.id, ...descendants]) {
    const node = graph.nodes[id];
    if (!node || node.childrenIds.length < 2) continue;
    const validChildren = node.childrenIds
      .map((cid) => graph.nodes[cid])
      .filter((n): n is VesselNode => Boolean(n));
    if (validChildren.length < 2) continue;

    // Pick the smaller/secondary daughter branch (realistic cortical distal embolus)
    validChildren.sort((a, b) => a.radius - b.radius);
    const chosen = validChildren[0];
    // Step 1–2 nodes into that daughter branch if possible
    const stepChild =
      chosen.childrenIds.length > 0 && graph.nodes[chosen.childrenIds[0]]
        ? graph.nodes[chosen.childrenIds[0]]
        : chosen;
    if (!clotSet.has(stepChild.id)) return stepChild.id;
    return chosen.id;
  }

  // Fallback: mid-distal descendant node
  return descendants[Math.min(descendants.length - 1, Math.floor(descendants.length * 0.55))];
}

/**
 * Computes maximum discrete path curvature (rad/mm) across the swept arc window along a device's path,
 * capturing sharp turns at ICA-T, M1/M2 bifurcations, basilar top, and cavernous siphon even on secondary branches.
 */
function computeWindowPathCurvature(
  graph: VascularGraph,
  pathNodeIds: string[],
  lowArcMm: number,
  highArcMm: number,
  fallbackNodeId: string
): { maxCurvature: number; bendNode: VesselNode | undefined } {
  let maxCurvature = graph.nodes[fallbackNodeId]?.curvature ?? 0;
  let bendNode: VesselNode | undefined = graph.nodes[fallbackNodeId];

  for (let i = 1; i < pathNodeIds.length - 1; i++) {
    const c = graph.nodes[pathNodeIds[i]];
    if (!c) continue;
    if (c.arcLengthFromRoot < lowArcMm - 1.5 || c.arcLengthFromRoot > highArcMm + 1.5) continue;

    let curv = c.curvature;
    const p = graph.nodes[pathNodeIds[i - 1]];
    const n = graph.nodes[pathNodeIds[i + 1]];
    if (p && n) {
      const vIn = vec3Norm(vec3Sub(c.position, p.position));
      const vOut = vec3Norm(vec3Sub(n.position, c.position));
      const angle = Math.acos(clamp(vec3Dot(vIn, vOut), -1, 1));
      const ds = 0.5 * (vec3Dist(p.position, c.position) + vec3Dist(c.position, n.position));
      if (ds > 1e-4) {
        curv = Math.max(curv, angle / ds);
      }
    }

    if (curv > maxCurvature) {
      maxCurvature = curv;
      bendNode = c;
    }
  }

  return { maxCurvature, bendNode };
}

// ============================================================================
// Thrombectomy Mechanics: Stentriever / Solumbra + ADAPT Direct Aspiration
// ============================================================================

export function stepThrombectomyInteraction(
  coaxial: CoaxialSystemState,
  thrombus: ThrombusState,
  graph: VascularGraph,
  dtSec: number,
  advanceSpeedMmPerSec: number,
  opts?: { elapsedSec?: number; microCfd?: MicroCfdState }
): {
  coaxial: CoaxialSystemState;
  thrombus: ThrombusState;
  events: PhysicsEvent[];
  passIncremented: boolean;
} {
  const dt = clamp(dtSec, 0.001, 0.1);
  const events: PhysicsEvent[] = [];
  let passIncremented = false;

  const bgc = coaxial.devices.bgc;
  const aspiration = coaxial.devices.aspiration;
  const stent = coaxial.devices.stentriever;

  let nextCoaxial: CoaxialSystemState = { ...coaxial };
  let nextThrombus: ThrombusState = {
    ...thrombus,
    coveredNodeIds: [...thrombus.coveredNodeIds],
    distalEmboliNodeIds: [...thrombus.distalEmboliNodeIds],
    currentPosition: { ...thrombus.currentPosition },
  };

  const primaryFinished =
    nextThrombus.status === 'extracted' ||
    (nextThrombus.status === 'fragmented' && nextThrombus.extractionProgress >= 0.98);

  // Compute clot proximal & distal arc bounds
  const firstClotNode =
    graph.nodes[nextThrombus.coveredNodeIds[0]] ?? graph.nodes[nextThrombus.anchorNodeId];
  const lastClotNode =
    graph.nodes[nextThrombus.coveredNodeIds[nextThrombus.coveredNodeIds.length - 1]] ??
    firstClotNode;
  const clotProxArc = firstClotNode?.arcLengthFromRoot ?? 0;
  const clotDistArc = Math.max(clotProxArc + 4, lastClotNode?.arcLengthFromRoot ?? clotProxArc + 10);
  const currentClotArc =
    graph.nodes[nextThrombus.currentNodeId]?.arcLengthFromRoot ?? clotProxArc;

  const clotPath = getPathFromRoot(graph, nextThrombus.anchorNodeId);
  const clotPathSet = new Set([...clotPath, ...nextThrombus.coveredNodeIds]);

  // --------------------------------------------------------------------------
  // 1. Vacuum Pump Dynamics & ADAPT Clot-Face Corking Detection
  // --------------------------------------------------------------------------
  const aspOnClotBranch =
    aspiration.inserted &&
    (clotPathSet.has(aspiration.tipNodeId) ||
      aspiration.pathNodeIds.some((id) => nextThrombus.coveredNodeIds.includes(id)) ||
      (aspiration.pathNodeIds.length > 0 &&
        clotPathSet.has(aspiration.pathNodeIds[aspiration.pathNodeIds.length - 1])));

  const distAspToClotFace = clotProxArc - aspiration.insertionMm;
  const aspAtClotFace =
    !primaryFinished &&
    aspOnClotBranch &&
    distAspToClotFace >= -5.0 &&
    distAspToClotFace <= 6.5;

  const aspMode = nextCoaxial.aspirationMode ?? 'static';
  const isCyclic = aspMode === 'cyclic';
  const elapsedSec = (opts?.elapsedSec ?? 0) + dt;

  let nextVacuum = nextCoaxial.vacuumInHg;
  if (nextCoaxial.aspirationPumpOn) {
    const corked =
      aspAtClotFace ||
      (!primaryFinished &&
        nextCoaxial.stentrieverDeployed < 0.3 &&
        (nextThrombus.status === 'engaged' || nextThrombus.status === 'retrieving'));

    if (isCyclic) {
      // Tier 4 (#15): RapidPulse / ALGO 2.0 Hz cyclic vacuum oscillation (-18.0 <-> -28.6 inHg corked)
      const wave = 0.5 * (1 - Math.cos(Math.PI * 2 * 2.0 * elapsedSec));
      const targetVac = corked ? -18.0 - 10.6 * wave : -14.5 - 6.5 * wave;
      nextVacuum = nextVacuum + (targetVac - nextVacuum) * clamp(dt * 18.0, 0, 1);
    } else {
      const targetVac = corked ? -28.6 : -17.5;
      nextVacuum = nextVacuum + (targetVac - nextVacuum) * clamp(dt * 3.8, 0, 1);
      if (Math.abs(nextVacuum - targetVac) < 0.15) nextVacuum = targetVac;
    }
  } else {
    nextVacuum = nextVacuum + (0 - nextVacuum) * clamp(dt * 6.0, 0, 1);
    if (Math.abs(nextVacuum) < 0.1) nextVacuum = 0;
  }
  nextCoaxial.vacuumInHg = clamp(nextVacuum, -29, 0);

  if (primaryFinished) {
    nextCoaxial.stentPushFluff = false;
    nextCoaxial.stentRadialBoost = 1.0;
    nextCoaxial.clotIngestionFrac = 0;
    nextCoaxial.aspirationRimLocked = false;
    return {
      coaxial: nextCoaxial,
      thrombus: nextThrombus,
      events,
      passIncremented,
    };
  }

  // --------------------------------------------------------------------------
  // 2. Pathway A: Stentriever / Solumbra Clot Integration (4s timer; +35% faster with Push-and-Fluff)
  // --------------------------------------------------------------------------
  const stentProxArc = stent.insertionMm - STENT_WORKING_LENGTH_MM * nextCoaxial.stentrieverDeployed;
  const stentOnClotBranch =
    stent.inserted &&
    (stent.pathNodeIds.includes(nextThrombus.anchorNodeId) ||
      stent.pathNodeIds.some((id) => nextThrombus.coveredNodeIds.includes(id)));

  const stentOverlapsClot =
    stentOnClotBranch &&
    nextCoaxial.stentrieverDeployed >= 0.65 &&
    stent.insertionMm >= clotProxArc + 3 &&
    stentProxArc <= clotDistArc + 3;

  if (
    stentOverlapsClot &&
    (nextThrombus.status === 'occluding' || nextThrombus.status === 'engaged')
  ) {
    const integrationDurationSec =
      nextThrombus.firmness === 'firm_calcified'
        ? 4.4
        : nextThrombus.firmness === 'soft'
          ? 3.4
          : 4.0;
    const radialBoost = nextCoaxial.stentPushFluff
      ? clamp(nextCoaxial.stentRadialBoost ?? 1.35, 1.0, 1.6)
      : 1.0;
    const prevInt = nextCoaxial.stentIntegration;
    const nextInt = clamp(prevInt + (dt * radialBoost) / integrationDurationSec, 0, 1);
    nextCoaxial.stentIntegration = nextInt;
    nextThrombus.engagement = Math.max(nextThrombus.engagement, nextInt);

    if (nextInt >= 0.65 && nextThrombus.status === 'occluding') {
      nextThrombus.status = 'engaged';
      events.push({
        severity: 'info',
        code: 'CLOT_INTEGRATED',
        message:
          'Solitaire X mesh integrated into thrombus — inflate BGC (B), turn Aspiration ON (V), and retract slowly (<10 mm/s).',
      });
    }
  } else if (nextCoaxial.stentrieverDeployed < 0.25) {
    nextCoaxial.stentIntegration = 0;
    nextCoaxial.stentPushFluff = false;
    nextCoaxial.stentRadialBoost = 1.0;
  }

  // --------------------------------------------------------------------------
  // 3. Pathway B: ADAPT Direct Aspiration Porous Viscoelastic Ingestion & Corking
  //    Coupled to Tier 4 (#15 Static vs Cyclic 2 Hz) and (#16 3D Micro-CFD Capture)
  // --------------------------------------------------------------------------
  const vacSufficientForAdapt = isCyclic
    ? nextCoaxial.vacuumInHg <= -17.0
    : nextCoaxial.vacuumInHg <= -23.5;

  if (
    nextCoaxial.aspirationPumpOn &&
    aspAtClotFace &&
    vacSufficientForAdapt &&
    nextCoaxial.stentrieverDeployed < 0.3 &&
    (nextThrombus.status === 'occluding' || nextThrombus.status === 'engaged')
  ) {
    const gapMm = Math.max(0.25, Math.abs(distAspToClotFace));
    const fallbackGapCap = 1 / (1 + Math.pow(gapMm / 3.45, 3.4));
    const bevelAlign = nextCoaxial.aspirationBevelAlign ?? 0.84;
    const captureEff =
      opts?.microCfd?.active ? opts.microCfd.captureEfficiency : clamp(fallbackGapCap * bevelAlign, 0.1, 1);
    // Closing the last 2 mm & aligning the 35° bevel dramatically boosts ingestion speed!
    const microCfdBoost = clamp(0.55 + 0.85 * captureEff, 0.48, 1.38);

    const prevIng = nextCoaxial.clotIngestionFrac ?? 0;

    if (nextThrombus.firmness === 'firm_calcified' && !isCyclic) {
      // Static -28 inHg stalls firm fibrin thrombus at the 6F catheter rim (~0.42 ingestion)
      const staticCap = clamp(0.40 + 0.05 * captureEff, 0.38, 0.46);
      const nextIng = Math.min(staticCap, prevIng + dt * 0.34 * microCfdBoost);
      nextCoaxial.clotIngestionFrac = nextIng;
      nextThrombus.engagement = Math.min(0.48, Math.max(nextThrombus.engagement, nextIng));
      const locked = nextIng >= 0.36;
      nextCoaxial.aspirationRimLocked = locked;
      if (locked) {
        events.push({
          severity: 'warning',
          code: 'RIM_LOCKED',
          message:
            'Firm clot stalled at 6F rim — switch to Cyclic 2Hz (Shift+V).',
        });
      }
    } else {
      // Soft/Mixed under Static OR ANY clot (including firm_calcified!) under Cyclic 2 Hz RapidPulse!
      const baseDurationSec =
        nextThrombus.firmness === 'firm_calcified'
          ? 2.25
          : nextThrombus.firmness === 'soft'
            ? 1.65
            : isCyclic
              ? 1.7
              : 2.2;
      const nextIng = clamp(prevIng + (dt * microCfdBoost) / baseDurationSec, 0, 1);
      nextCoaxial.clotIngestionFrac = nextIng;
      if (nextIng > 0.48 || !isCyclic) {
        nextCoaxial.aspirationRimLocked = false;
      }
      const nextEng = clamp(Math.max(nextThrombus.engagement + (dt * microCfdBoost) / baseDurationSec, nextIng), 0, 1);
      nextThrombus.engagement = nextEng;

      if (nextEng >= 0.7 && nextThrombus.status === 'occluding') {
        nextThrombus.status = 'engaged';
        nextCoaxial.aspirationRimLocked = false;
        events.push({
          severity: 'info',
          code: 'ADAPT_CORKED',
          message: isCyclic
            ? 'Cyclic 2 Hz aspiration unlocked & corked thrombus! Maintain suction and retract 6F catheter steadily.'
            : 'ADAPT full vacuum corking achieved (-28 inHg)! Maintain suction and slowly retract 6F aspiration catheter.',
        });
      }
    }
  } else if (!nextCoaxial.aspirationPumpOn || (!aspAtClotFace && nextThrombus.status !== 'retrieving')) {
    nextCoaxial.aspirationRimLocked = false;
    const prevIng = nextCoaxial.clotIngestionFrac ?? 0;
    if (prevIng > 0 && nextThrombus.status !== 'retrieving') {
      const decayed = prevIng * Math.exp(-1.8 * dt);
      nextCoaxial.clotIngestionFrac = decayed < 0.01 ? 0 : decayed;
    }
  }

  // --------------------------------------------------------------------------
  // 4. Active Clot Retrieval (Stentriever/Solumbra OR ADAPT Aspiration)
  // --------------------------------------------------------------------------
  const stentEngaged =
    stent.inserted &&
    nextCoaxial.stentrieverDeployed >= 0.45 &&
    nextCoaxial.stentIntegration >= 0.55;

  const adaptEngaged =
    !stentEngaged &&
    aspiration.inserted &&
    nextCoaxial.aspirationPumpOn &&
    nextThrombus.engagement >= 0.65;

  // Handle loss of vacuum during active ADAPT retrieval
  if (
    !stentEngaged &&
    nextThrombus.status === 'retrieving' &&
    !nextCoaxial.aspirationPumpOn
  ) {
    nextThrombus.status = 'occluding';
    nextThrombus.engagement = 0;
    events.push({
      severity: 'critical',
      code: 'VACUUM_LOST',
      message: 'Aspiration vacuum turned OFF during ADAPT retrieval — thrombus detached!',
    });
    return { coaxial: nextCoaxial, thrombus: nextThrombus, events, passIncremented };
  }

  // Stentriever retrieval pull
  if (
    stentEngaged &&
    (nextThrombus.status === 'engaged' || nextThrombus.status === 'retrieving')
  ) {
    const retractSpeed =
      nextCoaxial.activeDevice === 'stentriever' ? Math.max(0, -advanceSpeedMmPerSec) : 0;
    const desiredClotArc = Math.min(clotProxArc, stent.insertionMm - 5);
    const isPulling = retractSpeed > 0.25 || desiredClotArc < currentClotArc - 0.5;

    if (isPulling) {
      nextThrombus.status = 'retrieving';
      const nextArc = Math.min(currentClotArc, desiredClotArc);
      const sampled = samplePositionAlongPath(graph, stent.pathNodeIds, nextArc);
      nextThrombus.currentNodeId = sampled.nodeId;
      nextThrombus.currentPosition = sampled.position;

      // Capture zone: inside aspirating 6F catheter (Solumbra) OR into 8F BGC
      const aspAheadOfBgc =
        aspiration.inserted &&
        nextCoaxial.aspirationPumpOn &&
        aspiration.insertionMm > bgc.insertionMm + 4;
      const captureArc = aspAheadOfBgc
        ? Math.min(clotProxArc - 10, aspiration.insertionMm - 2)
        : Math.min(clotProxArc - 14, bgc.insertionMm + 5);

      const pullSpan = Math.max(10, clotProxArc - captureArc);
      nextThrombus.extractionProgress = clamp((clotProxArc - sampled.arcMm) / pullSpan, 0, 1);

      // Tier 1: Sharp-Bend Clot "Shear-Off" (teaches SAVE distal aspiration docking & Push-and-Fluff!)
      // Triggers when dragging an unshielded bare stentriever (>22 mm ahead of 6F aspiration mouth)
      // across a tight vascular bend (curvature >= 0.085 rad/mm) too rapidly (>13 mm/s) or with a
      // firm/calcified thrombus (>6 mm/s) without SAVE distal aspiration OR Push-and-Fluff radial retention.
      const aspGapProximalMm = sampled.arcMm - (aspiration.inserted ? aspiration.insertionMm : 0);
      const saveProtected =
        aspiration.inserted && nextCoaxial.aspirationPumpOn && aspGapProximalMm <= 20;
      const fluffProtected = Boolean(nextCoaxial.stentPushFluff) && retractSpeed <= 12.0;

      if (!saveProtected && !fluffProtected && aspGapProximalMm > 22 && nextThrombus.extractionProgress > 0.06) {
        const { maxCurvature, bendNode } = computeWindowPathCurvature(
          graph,
          stent.pathNodeIds,
          sampled.arcMm,
          currentClotArc,
          sampled.nodeId
        );
        const speedExceedsHold =
          retractSpeed > 13.0 ||
          (nextThrombus.firmness === 'firm_calcified' && retractSpeed > 6.0);

        if (maxCurvature >= 0.085 && speedExceedsHold) {
          const lodgeNode = bendNode ?? graph.nodes[sampled.nodeId];
          const lodgeId = lodgeNode?.id ?? sampled.nodeId;
          nextThrombus.status = 'occluding';
          nextThrombus.anchorNodeId = lodgeId;
          nextThrombus.currentNodeId = lodgeId;
          nextThrombus.currentPosition = lodgeNode ? { ...lodgeNode.position } : { ...sampled.position };
          nextThrombus.coveredNodeIds = collectClotNodes(graph, lodgeId, nextThrombus.lengthMm);
          nextThrombus.engagement = 0.15;
          nextThrombus.extractionProgress = 0;
          nextCoaxial.stentIntegration = 0.15;
          nextCoaxial.stentPushFluff = false;
          nextCoaxial.stentRadialBoost = 1.0;
          passIncremented = true;
          events.push({
            severity: 'warning',
            code: 'BEND_SHEAR_OFF',
            message: `Clot sheared off at sharp ${lodgeNode?.segmentName ?? 'ICA/M1'} bend — advance 6F Aspiration to the clot face (SAVE) or apply Push-and-Fluff!`,
          });
          return {
            coaxial: nextCoaxial,
            thrombus: nextThrombus,
            events,
            passIncremented,
          };
        }
      }

      // Clinical safety & fragmentation evaluation
      if (retractSpeed > 12) {
        events.push({
          severity: 'warning',
          code: 'FAST_RETRIEVAL',
          message: `Retrieval speed (${retractSpeed.toFixed(1)} mm/s) exceeds 12 mm/s limit — slow down to avoid clot shear!`,
        });
      }
      if (!nextCoaxial.bgcBalloonInflated) {
        events.push({
          severity: 'warning',
          code: 'NO_FLOW_ARREST',
          message: 'Retrieving thrombus without BGC flow arrest — inflate FlowGate2 BGC (B) to prevent emboli!',
        });
      }
      if (!nextCoaxial.aspirationPumpOn) {
        events.push({
          severity: 'warning',
          code: 'NO_ASPIRATION',
          message: 'Aspiration pump OFF during retrieval — activate SOFIA vacuum (V) for Solumbra protection.',
        });
      }

      // Deterministic clinically grounded fragmentation trigger
      const recklessSpeed = retractSpeed > 14.5;
      const fastAndUnprotected =
        retractSpeed > 12.0 && (!nextCoaxial.bgcBalloonInflated || !nextCoaxial.aspirationPumpOn);
      const completelyUnprotected =
        !nextCoaxial.bgcBalloonInflated &&
        !nextCoaxial.aspirationPumpOn &&
        nextThrombus.extractionProgress > 0.42;

      if (
        nextThrombus.distalEmboliNodeIds.length === 0 &&
        nextThrombus.extractionProgress > 0.22 &&
        (recklessSpeed || fastAndUnprotected || completelyUnprotected)
      ) {
        const embNodeId = pickDistalEmbolusNodeId(graph, nextThrombus);
        if (embNodeId) {
          nextThrombus.distalEmboliNodeIds.push(embNodeId);
          events.push({
            severity: 'critical',
            code: 'DISTAL_EMBOLIZATION',
            message: `Clot fragmentation! Distal embolus showered into ${graph.nodes[embNodeId]?.segmentName ?? 'cortical branch'}.`,
          });
        }
      }

      // Extraction completion when thrombus enters aspiration catheter or BGC lumen
      if (sampled.arcMm <= captureArc + 0.5 || nextThrombus.extractionProgress >= 0.99) {
        nextThrombus.extractionProgress = 1;
        nextThrombus.status =
          nextThrombus.distalEmboliNodeIds.length > 0 ? 'fragmented' : 'extracted';
        nextCoaxial.stentPushFluff = false;
        nextCoaxial.stentRadialBoost = 1.0;
        nextCoaxial.clotIngestionFrac = 0;
        nextCoaxial.aspirationRimLocked = false;
        passIncremented = true;
        // Restore antegrade perfusion cleanly once clot is captured into BGC/aspiration
        if (nextCoaxial.bgcBalloonInflated) {
          nextCoaxial.bgcBalloonInflated = false;
        }
        events.push({
          severity: 'info',
          code: 'CLOT_EXTRACTED',
          message:
            nextThrombus.distalEmboliNodeIds.length > 0
              ? 'Primary thrombus retrieved with residual distal embolus — perform Control DSA (X) to assess mTICI.'
              : 'Complete thrombus extracted! BGC deflated — perform Control DSA (X) to confirm mTICI 3 reperfusion.',
        });
      }
    }
  } else if (
    adaptEngaged &&
    (nextThrombus.status === 'engaged' || nextThrombus.status === 'retrieving')
  ) {
    // ADAPT direct aspiration catheter pull
    const retractSpeed =
      nextCoaxial.activeDevice === 'aspiration' ? Math.max(0, -advanceSpeedMmPerSec) : 0;
    const desiredClotArc = Math.min(clotProxArc, aspiration.insertionMm + 1.5);
    const isPulling = retractSpeed > 0.25 || desiredClotArc < currentClotArc - 0.5;

    if (isPulling) {
      nextThrombus.status = 'retrieving';
      const nextArc = Math.min(currentClotArc, desiredClotArc);
      const sampled = samplePositionAlongPath(graph, aspiration.pathNodeIds, nextArc);
      nextThrombus.currentNodeId = sampled.nodeId;
      nextThrombus.currentPosition = sampled.position;

      // Capture once pulled into BGC tip OR retracted >= 28mm proximal to occlusion under full vacuum
      const captureArc = Math.max(bgc.insertionMm + 6, clotProxArc - 28);
      const pullSpan = Math.max(10, clotProxArc - captureArc);
      nextThrombus.extractionProgress = clamp((clotProxArc - sampled.arcMm) / pullSpan, 0, 1);

      if (retractSpeed > 12) {
        events.push({
          severity: 'warning',
          code: 'FAST_RETRIEVAL',
          message: `ADAPT withdrawal speed (${retractSpeed.toFixed(1)} mm/s) >12 mm/s — pull gently to avoid losing cork!`,
        });
      }

      // Cyclic 2 Hz RapidPulse porous ingestion grants +35% pull retention & lower fragmentation risk!
      const adaptFragSpeedLimit = isCyclic ? 19.5 : 14.5;
      if (
        nextThrombus.distalEmboliNodeIds.length === 0 &&
        nextThrombus.extractionProgress > 0.25 &&
        retractSpeed > adaptFragSpeedLimit
      ) {
        const embNodeId = pickDistalEmbolusNodeId(graph, nextThrombus);
        if (embNodeId) {
          nextThrombus.distalEmboliNodeIds.push(embNodeId);
          events.push({
            severity: 'critical',
            code: 'DISTAL_EMBOLIZATION',
            message: `Clot sheared during rapid ADAPT pull — distal embolus in ${graph.nodes[embNodeId]?.segmentName ?? 'distal branch'}.`,
          });
        }
      }

      if (sampled.arcMm <= captureArc + 0.5 || nextThrombus.extractionProgress >= 0.99) {
        nextThrombus.extractionProgress = 1;
        nextThrombus.status =
          nextThrombus.distalEmboliNodeIds.length > 0 ? 'fragmented' : 'extracted';
        nextCoaxial.stentPushFluff = false;
        nextCoaxial.stentRadialBoost = 1.0;
        nextCoaxial.clotIngestionFrac = 0;
        nextCoaxial.aspirationRimLocked = false;
        passIncremented = true;
        if (nextCoaxial.bgcBalloonInflated) {
          nextCoaxial.bgcBalloonInflated = false;
        }
        events.push({
          severity: 'info',
          code: 'CLOT_EXTRACTED',
          message:
            'ADAPT direct aspiration extraction complete! Perform Control DSA (X) to verify mTICI reperfusion.',
        });
      }
    }
  }

  return {
    coaxial: nextCoaxial,
    thrombus: nextThrombus,
    events,
    passIncremented,
  };
}

// ============================================================================
// Stateless Live Clinical Autopilot Demo (Works on ALL 4 Preset + Custom Cases)
// ============================================================================

/**
 * Builds the complete target navigation path from root through the occlusion and ~12–16 mm distal to it.
 */
function buildAutopilotTargetPath(graph: VascularGraph, thrombus: ThrombusState): {
  fullTargetPath: string[];
  clotProxArc: number;
  targetCrossArc: number;
} {
  const clotPath = getPathFromRoot(graph, thrombus.anchorNodeId);
  const fullTargetPath = [...clotPath];
  const visited = new Set(fullTargetPath);

  // Follow covered clot nodes first
  for (const cid of thrombus.coveredNodeIds) {
    if (graph.nodes[cid] && !visited.has(cid)) {
      fullTargetPath.push(cid);
      visited.add(cid);
    }
  }

  // Continue ~12 mm past the distal end of the thrombus along the primary/widest target branch
  let curr = graph.nodes[fullTargetPath[fullTargetPath.length - 1]];
  let extraMm = 0;
  while (curr && extraMm < 12 && curr.childrenIds.length > 0) {
    const nexts = curr.childrenIds
      .map((id) => graph.nodes[id])
      .filter((n): n is VesselNode => Boolean(n) && !visited.has(n.id));
    if (nexts.length === 0) break;
    nexts.sort((a, b) => {
      const tDiff = (b.isTargetTerritory ? 1 : 0) - (a.isTargetTerritory ? 1 : 0);
      if (tDiff !== 0) return tDiff;
      return b.radius - a.radius;
    });
    const chosen = nexts[0];
    extraMm += Math.max(0.5, vec3Dist(curr.position, chosen.position));
    fullTargetPath.push(chosen.id);
    visited.add(chosen.id);
    curr = chosen;
  }

  const clotProxArc =
    graph.nodes[thrombus.coveredNodeIds[0]]?.arcLengthFromRoot ??
    graph.nodes[thrombus.anchorNodeId]?.arcLengthFromRoot ??
    0;
  const targetCrossArc =
    graph.nodes[fullTargetPath[fullTargetPath.length - 1]]?.arcLengthFromRoot ?? clotProxArc + 14;

  return { fullTargetPath, clotProxArc, targetCrossArc };
}

/**
 * Textbook clinical thrombectomy autopilot:
 * 1. Baseline DSA -> 2. Capture Roadmap -> 3. Torque-steer Microwire across Clot ->
 * 4. Track Microcatheter across Clot -> 5. Advance 6F Aspiration Catheter ->
 * 6. Unsheathe Solitaire X Stentriever & 4s Clot Integration ->
 * 7. Inflate BGC + Vacuum Aspiration + Controlled Retrieval ->
 * 8. Control DSA confirming mTICI 3 reperfusion!
 */
export function stepAutopilotThrombectomy(
  state: SimulationState,
  graph: VascularGraph,
  dtSec: number
): {
  inputs: SimulationInputs;
  statePatch?: Partial<SimulationState>;
  phaseLabel: string;
  done: boolean;
} {
  const dt = clamp(dtSec, 0.001, 0.1);
  const idleInputs: SimulationInputs = {
    advanceSpeedMmPerSec: 0,
    torqueSpeedDegPerSec: 0,
    injectingContrast: false,
    contrastRateMlPerSec: 6.0,
    fluoroPedalDown: false,
    dsaTriggered: false,
  };

  const { coaxial, thrombus, contrast, metrics } = state;
  const { fullTargetPath, clotProxArc, targetCrossArc } = buildAutopilotTargetPath(graph, thrombus);
  const wire = coaxial.devices.microwire;
  const mc = coaxial.devices.microcatheter;
  const asp = coaxial.devices.aspiration;
  const stent = coaxial.devices.stentriever;

  const extracted =
    thrombus.status === 'extracted' ||
    (thrombus.status === 'fragmented' && thrombus.extractionProgress >= 0.98);

  // --------------------------------------------------------------------------
  // Phase 8: Control DSA & Completion (post-extraction)
  // --------------------------------------------------------------------------
  if (extracted) {
    const phaseLabel = `8/8 Control DSA — Confirming mTICI ${metrics.mticiGrade}`;

    // Wait ~2.0s into post-extraction Control DSA so full recanalized territory opacifies beautifully
    if (metrics.controlDsaPerformed && contrast.dsaElapsedSec >= 2.0) {
      const doneLabel = `Complete — mTICI ${metrics.mticiGrade} (${Math.round(metrics.reperfusionPercent)}%)`;
      return {
        inputs: idleInputs,
        statePatch: {
          autopilotActive: false,
          autopilotPhase: doneLabel,
          contrast: { ...contrast, injecting: false },
        },
        phaseLabel: doneLabel,
        done: true,
      };
    }

    const needTrigger = !metrics.controlDsaPerformed && (!contrast.dsaActive || state.fluoroMode !== 'dsa');
    const needPatch =
      coaxial.bgcBalloonInflated ||
      coaxial.aspirationPumpOn ||
      state.fluoroMode !== 'dsa' ||
      contrast.sourceDevice !== 'bgc' ||
      state.autopilotPhase !== phaseLabel;

    return {
      inputs: {
        ...idleInputs,
        injectingContrast: true,
        contrastRateMlPerSec: 6.5,
        fluoroPedalDown: true,
        dsaTriggered: needTrigger,
      },
      statePatch: needPatch
        ? {
            fluoroMode: 'dsa',
            autopilotPhase: phaseLabel,
            coaxial: {
              ...coaxial,
              bgcBalloonInflated: false,
              aspirationPumpOn: false,
            },
            contrast: {
              ...contrast,
              sourceDevice: 'bgc',
            },
          }
        : undefined,
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 1: Baseline Diagnostic DSA (identify arterial cutoff sign)
  // --------------------------------------------------------------------------
  if (!contrast.roadmapCaptured && (metrics.dsaRunsCount === 0 || contrast.dsaElapsedSec < 1.5)) {
    const phaseLabel = '1/8 Baseline DSA — Localizing Occlusion Cutoff';
    const needTrigger = !contrast.dsaActive || state.fluoroMode !== 'dsa';
    return {
      inputs: {
        ...idleInputs,
        injectingContrast: true,
        contrastRateMlPerSec: 6.0,
        fluoroPedalDown: true,
        dsaTriggered: needTrigger,
      },
      statePatch:
        state.fluoroMode !== 'dsa' ||
        contrast.sourceDevice !== 'bgc' ||
        state.autopilotPhase !== phaseLabel
          ? {
              fluoroMode: 'dsa',
              autopilotPhase: phaseLabel,
              contrast: { ...contrast, sourceDevice: 'bgc' },
            }
          : undefined,
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 2: Capture Peak Arterial Roadmap Mask
  // --------------------------------------------------------------------------
  if (!contrast.roadmapCaptured) {
    const phaseLabel = '2/8 Capturing Arterial Roadmap Mask';
    const captured = captureRoadmapMask(contrast);
    return {
      inputs: idleInputs,
      statePatch: {
        fluoroMode: 'roadmap',
        autopilotPhase: phaseLabel,
        contrast: {
          ...captured,
          injecting: false,
          dsaActive: false,
        },
      },
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 3: Navigate Synchro-2 Microwire Across Clot with Real 3D J-Tip Torque
  // --------------------------------------------------------------------------
  const commonPrefixLen = (() => {
    let k = 0;
    while (
      k < wire.pathNodeIds.length &&
      k < fullTargetPath.length &&
      wire.pathNodeIds[k] === fullTargetPath[k]
    ) {
      k++;
    }
    return k;
  })();
  const wireDiverged = wire.inserted && wire.pathNodeIds.length > commonPrefixLen;

  if (
    thrombus.status === 'occluding' &&
    !stent.inserted &&
    (wireDiverged || wire.insertionMm < targetCrossArc - 1.8)
  ) {
    const phaseLabel = wireDiverged
      ? '3/8 Repositioning Microwire at Bifurcation'
      : '3/8 Steering Synchro-2 Microwire Across Thrombus';

    let patchCoaxial: CoaxialSystemState | undefined;
    if (coaxial.activeDevice !== 'microwire' || !wire.inserted) {
      patchCoaxial = setActiveDevice(state, 'microwire').coaxial;
    }

    if (wireDiverged) {
      return {
        inputs: {
          ...idleInputs,
          advanceSpeedMmPerSec: -24,
          fluoroPedalDown: true,
        },
        statePatch: {
          ...(patchCoaxial ? { coaxial: patchCoaxial } : {}),
          fluoroMode: 'roadmap',
          autopilotPhase: phaseLabel,
        },
        phaseLabel,
        done: false,
      };
    }

    // Look ahead along fullTargetPath for any upcoming bifurcation within 22 mm
    let torqueSpeed = 0;
    let advanceSpeed = 26;

    for (let i = Math.max(0, commonPrefixLen - 1); i < fullTargetPath.length - 1; i++) {
      const node = graph.nodes[fullTargetPath[i]];
      if (!node) continue;
      const distAhead = node.arcLengthFromRoot - wire.insertionMm;
      if (distAhead < -0.5) continue;
      if (distAhead > 22) break;

      if (node.childrenIds.length >= 2) {
        const desiredChildId = fullTargetPath[i + 1];
        const optimalDeg = computeOptimalTorqueForBranch(graph, node, desiredChildId);
        const angleErr = shortestAngleDeltaDeg(wire.torqueDeg, optimalDeg);
        if (Math.abs(angleErr) > 6) {
          torqueSpeed = clamp(angleErr * 7.5, -260, 260);
          // Pause forward advance right before junction until J-tip aligns cleanly into target branch
          advanceSpeed = distAhead <= 5.5 ? 0 : 14;
        }
        break;
      }
    }

    // Gentle steady crossing speed through clot zone
    if (advanceSpeed > 0 && wire.insertionMm >= clotProxArc - 4) {
      advanceSpeed = thrombus.firmness === 'firm_calcified' ? 14 : 20;
    }

    return {
      inputs: {
        ...idleInputs,
        advanceSpeedMmPerSec: advanceSpeed,
        torqueSpeedDegPerSec: torqueSpeed,
        fluoroPedalDown: true,
      },
      statePatch:
        patchCoaxial || state.fluoroMode !== 'roadmap' || state.autopilotPhase !== phaseLabel
          ? {
              ...(patchCoaxial ? { coaxial: patchCoaxial } : {}),
              fluoroMode: 'roadmap',
              autopilotPhase: phaseLabel,
            }
          : undefined,
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 4: Track Phenom 21 Microcatheter Coaxially Across Clot
  // --------------------------------------------------------------------------
  const desiredMcArc = Math.min(targetCrossArc - 1.5, wire.insertionMm - 0.5);
  if (
    thrombus.status === 'occluding' &&
    !stent.inserted &&
    mc.insertionMm < desiredMcArc - 1.5
  ) {
    const phaseLabel = '4/8 Tracking Phenom 21 Microcatheter Across Clot';
    const patchCoaxial =
      coaxial.activeDevice !== 'microcatheter'
        ? setActiveDevice(state, 'microcatheter').coaxial
        : undefined;

    // Slow gently when crossing a firm/calcified thrombus (e.g. Carotid-T) to avoid buckling
    const nearOrInClot = mc.insertionMm >= clotProxArc - 6;
    const mcSpeed =
      nearOrInClot && thrombus.firmness === 'firm_calcified'
        ? 12
        : nearOrInClot
          ? 18
          : 26;

    return {
      inputs: {
        ...idleInputs,
        advanceSpeedMmPerSec: mcSpeed,
        fluoroPedalDown: true,
      },
      statePatch:
        patchCoaxial || state.autopilotPhase !== phaseLabel
          ? {
              ...(patchCoaxial ? { coaxial: patchCoaxial } : {}),
              autopilotPhase: phaseLabel,
            }
          : undefined,
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 5: Advance SOFIA Plus 6F Aspiration Catheter to Distal Support Zone
  // --------------------------------------------------------------------------
  let desiredAspArc = asp.insertionMm;
  for (const nodeId of fullTargetPath) {
    const n = graph.nodes[nodeId];
    if (!n) continue;
    if (n.arcLengthFromRoot > clotProxArc - 4.5) break;
    if (n.radius * 2 < asp.outerDiameterMm * 0.78) break;
    desiredAspArc = n.arcLengthFromRoot;
  }

  if (
    thrombus.status === 'occluding' &&
    !stent.inserted &&
    asp.insertionMm < desiredAspArc - 4.0 &&
    !asp.buckling &&
    asp.tipForceN < 11.5
  ) {
    const phaseLabel = '5/8 Advancing SOFIA Plus 6F Aspiration Catheter';
    const patchCoaxial =
      coaxial.activeDevice !== 'aspiration'
        ? setActiveDevice(state, 'aspiration').coaxial
        : undefined;

    return {
      inputs: {
        ...idleInputs,
        advanceSpeedMmPerSec: 24,
        fluoroPedalDown: true,
      },
      statePatch:
        patchCoaxial || state.autopilotPhase !== phaseLabel
          ? {
              ...(patchCoaxial ? { coaxial: patchCoaxial } : {}),
              autopilotPhase: phaseLabel,
            }
          : undefined,
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 6: Unsheathe Solitaire X Stentriever & Wait for 4s Clot Integration
  // --------------------------------------------------------------------------
  if (
    (thrombus.status === 'occluding' || thrombus.status === 'engaged') &&
    (coaxial.stentrieverDeployed < 0.99 || coaxial.stentIntegration < 0.98)
  ) {
    if (coaxial.stentrieverDeployed < 0.99) {
      const phaseLabel = '6/8 Unsheathing Solitaire X Stentriever Across Clot';
      const nextDeploy = clamp(coaxial.stentrieverDeployed + dt / 1.35, 0, 1);
      const deployedState = deployOrRetractStentriever(state, graph, nextDeploy);
      return {
        inputs: {
          ...idleInputs,
          fluoroPedalDown: true,
        },
        statePatch: {
          coaxial: deployedState.coaxial,
          autopilotPhase: phaseLabel,
        },
        phaseLabel,
        done: false,
      };
    }

    // Stentriever fully deployed: ALARA pause (pedal OFF) while clot integrates into nitinol mesh
    const pct = Math.round(coaxial.stentIntegration * 100);
    const phaseLabel = `6/8 Clot Integration into Stent Mesh (${pct}%)`;
    return {
      inputs: {
        ...idleInputs,
        fluoroPedalDown: false,
      },
      statePatch: state.autopilotPhase !== phaseLabel ? { autopilotPhase: phaseLabel } : undefined,
      phaseLabel,
      done: false,
    };
  }

  // --------------------------------------------------------------------------
  // Phase 7: Inflate BGC + Vacuum Aspiration + Controlled Solumbra Retrieval
  // --------------------------------------------------------------------------
  const phaseLabel = '7/8 Flow-Arrested Solumbra Clot Extraction';
  const needControlPatch =
    !coaxial.bgcBalloonInflated ||
    !coaxial.aspirationPumpOn ||
    coaxial.activeDevice !== 'stentriever' ||
    state.autopilotPhase !== phaseLabel;

  return {
    inputs: {
      ...idleInputs,
      advanceSpeedMmPerSec: -8.5, // Textbook controlled speed (<12 mm/s) -> zero fragmentation
      fluoroPedalDown: true,
    },
    statePatch: needControlPatch
      ? {
          autopilotPhase: phaseLabel,
          coaxial: {
            ...coaxial,
            activeDevice: 'stentriever',
            bgcBalloonInflated: true,
            aspirationPumpOn: true,
          },
        }
      : undefined,
    phaseLabel,
    done: false,
  };
}

// ============================================================================
// v8: On-Demand Clinical Complication Training Drills (Vasospasm & Perforation)
// ============================================================================

/**
 * Triggers a realistic, clinically grounded Mechanical Vasospasm or Vessel Perforation crisis drill
 * at the active intracranial site (or target occlusion segment if devices are still proximal).
 */
export function triggerComplicationDrill(
  state: SimulationState,
  graph: VascularGraph,
  kind: 'vasospasm' | 'perforation'
): SimulationState {
  // Choose realistic intracranial site: prefer active intracranial device tip, else target occlusion trunk
  const bgcIns = state.coaxial.devices.bgc?.insertionMm ?? 0;
  const candidateOrder: Array<'microcatheter' | 'microwire' | 'aspiration' | 'stentriever'> = [
    'microcatheter',
    'aspiration',
    'microwire',
    'stentriever',
  ];
  let siteNode: VesselNode | undefined;
  let sitePos: Vec3 | undefined;

  const isIntracranialNode = (n: VesselNode): boolean =>
    !/arch|aorta|cca|subclav|cervical|brachio|common/i.test(n.segmentName) && n.position.z >= -12;

  for (const id of candidateOrder) {
    const dev = state.coaxial.devices[id];
    const node = dev?.inserted ? graph.nodes[dev.tipNodeId] : undefined;
    if (dev?.inserted && dev.insertionMm > bgcIns + 18 && node && isIntracranialNode(node)) {
      siteNode = node;
      sitePos = { ...dev.tipPosition };
      break;
    }
  }

  if (!siteNode) {
    const anchor = graph.nodes[state.thrombus.anchorNodeId];
    const proxParent = anchor?.parentId ? graph.nodes[anchor.parentId] : undefined;
    siteNode =
      (proxParent && isIntracranialNode(proxParent) ? proxParent : undefined) ??
      anchor ??
      graph.nodes[graph.orderedNodeIds[Math.floor(graph.orderedNodeIds.length * 0.5)]];
    if (siteNode) {
      const idx = graph.orderedNodeIds.indexOf(siteNode.id);
      const defPos = state.deformation?.positions;
      if (idx >= 0 && defPos && defPos.length >= (idx + 1) * 3) {
        sitePos = { x: defPos[idx * 3], y: defPos[idx * 3 + 1], z: defPos[idx * 3 + 2] };
      } else {
        sitePos = { ...siteNode.position };
      }
    }
  }

  if (!siteNode) return state;

  const nextWarnings = [...state.metrics.warnings];

  if (kind === 'vasospasm') {
    const prevV = state.vasospasm ?? createInitialVasospasmState();
    const affectedNodeIds = collectVasospasmNeighborhood(graph, siteNode.id);
    const nextVasospasm = {
      ...prevV,
      active: true,
      severity: 0.48,
      segmentName: siteNode.segmentName,
      affectedNodeIds,
      verapamilActiveSec: 0,
    };
    nextWarnings.push({
      id: `VASOSPASM_${Math.round(state.metrics.procedureElapsedSec * 100)}_${nextWarnings.length}`,
      timestampSec: state.metrics.procedureElapsedSec,
      severity: 'warning',
      code: 'VASOSPASM',
      message: `Vasospasm (${siteNode.segmentName}, -48%) — infuse IA Verapamil.`,
    });
    return {
      ...state,
      vasospasm: nextVasospasm,
      metrics: {
        ...state.metrics,
        warnings: nextWarnings.length > 30 ? nextWarnings.slice(nextWarnings.length - 30) : nextWarnings,
      },
    };
  }

  // kind === 'perforation'
  const prevP = state.perforation ?? createInitialPerforationState();
  const nextPerforation = {
    ...prevP,
    active: true,
    sealed: false,
    position: sitePos ? { ...sitePos } : { ...siteNode.position },
    nodeId: siteNode.id,
    segmentName: siteNode.segmentName,
    extravasationMl: Math.max(prevP.extravasationMl, 0.45),
    plumeIntensity: 0.85,
    icpMmHg: Math.max(prevP.icpMmHg, 18),
    tamponadeProgress: 0,
    heartRateBpm: 66,
    systolicBp: 150,
    diastolicBp: 84,
  };
  nextWarnings.push({
    id: `VESSEL_PERFORATION_${Math.round(state.metrics.procedureElapsedSec * 100)}_${nextWarnings.length}`,
    timestampSec: state.metrics.procedureElapsedSec,
    severity: 'critical',
    code: 'VESSEL_PERFORATION',
    message: `PERFORATION & SAH (${siteNode.segmentName}) — inflate BGC (B)!`,
  });
  return {
    ...state,
    perforation: nextPerforation,
    metrics: {
      ...state.metrics,
      wallTraumaEvents: state.metrics.wallTraumaEvents + 1,
      warnings: nextWarnings.length > 30 ? nextWarnings.slice(nextWarnings.length - 30) : nextWarnings,
    },
  };
}
