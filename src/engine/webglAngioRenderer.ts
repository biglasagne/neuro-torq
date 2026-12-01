import type {
  CArmAngles,
  ClinicalCase,
  DeviceState,
  FluoroMode,
  SimulationState,
  VascularGraph,
  Vec3,
  VesselTerritory,
} from '../types/simulation';
import { createCArmCamera, type CArmProjectionCamera } from './drrProjection';
import {
  acquireGpuSkullPrimary,
  onGpuDrrDispose,
  type GpuSkullPrimaryHandle,
} from './webglDrrEngine';

/**
 * NeuroVIST v7 Unified WebGL2 Polychromatic X-Ray Angiography Renderer.
 *
 * Pipeline (shares WebGL2 context & cached Pass-1 skull FBOs from webglDrrEngine.ts):
 *   Pass 1 (cached in webglDrrEngine):
 *     Per-angle skull primary optical depth texture (R=T_skull, G=Ls/200mm, B=Lb/120mm)
 *     + quarter-res Compton scatter / veiling glare texture. Zero raymarch when stationary!
 *   Pass 2 (Instanced Additive Optical-Depth FBO, GL_FUNC_ADD, ~0.85× focal-spot MTF resolution):
 *     Hardware-instanced 3D capsule/cloud shader projecting live deformed arteries, 34 staggered
 *     physiological veins, gyral parenchymal capillary blush, coaxial Pt/NiTi devices, AND live
 *     angle-tracking 3D Roadmap directly from the live CArmProjectionCamera:
 *       R: L_iodine (arterial mm·conc, 2-layer cylindrical chord + 1+0.55*dot² foreshortening)
 *       G: L_venous_blush (staggered 4-stage venous ribbons + gyral capillary parenchymal stain)
 *       B: L_metal (Pt/NiTi catheter & marker optical depth)
 *       A: L_roadmap (live 3D-projected roadmap mask tracking ANY C-arm angle without re-injection!)
 *     Partition-of-unity axial end-taper (0.5 + 0.5 = 1.0) eliminates vertex join beads completely
 *     while allowing crossing vessels to physically add optical path lengths.
 *   Pass 3 (Unified 6-Bin NIST Polychromatic Beer-Lambert Compositor):
 *     Evaluates Skull (Ls, Lb) + Iodine (33.17 keV K-edge) + Metal (78.39 keV Pt K-edge) inside
 *     ONE 6-bin polychromatic integral (31/38/47/56/66/80 keV) with true beam-hardening coupling,
 *     logarithmic DSA bone-edge dipole ghosts, 3D Roadmap projection, GPU two-scale signal-dependent
 *     CsI quantum mottle (σ ∝ 1/√I), anode heel falloff, and 5.5px soft collimation shutter penumbra.
 */

// ============================================================================
// NIST 6-Bin Polychromatic Constants (31 / 38 / 47 / 56 / 66 / 80 keV)
// ============================================================================

export const NIST_ENERGY_KEV = [31, 38, 47, 56, 66, 80] as const;

/** Water/soft-tissue linear attenuation μ_s(E_k) in 1/mm (matches webglDrrEngine.ts). */
export const MU_SOFT_6BIN = [0.0385, 0.0301, 0.025, 0.0225, 0.0207, 0.0193] as const;

/** Cortical bone linear attenuation μ_b(E_k) in 1/mm (matches webglDrrEngine.ts). */
export const MU_BONE_6BIN = [0.238, 0.146, 0.092, 0.068, 0.053, 0.0428] as const;

/**
 * Clinical 300 mgI/mL iodinated contrast linear attenuation μ_I(E_k) in 1/mm.
 * Captures the unmistakable 3.66× NIST Iodine K-edge jump across 33.17 keV (31 -> 38 keV)!
 */
export const MU_IODINE_6BIN = [0.228, 0.834, 0.474, 0.294, 0.189, 0.114] as const;

/**
 * Effective Pt-Ir / braided NiTi linear attenuation μ_m(E_k) in 1/mm.
 * Captures Platinum's 78.39 keV K-edge jump from 66 -> 80 keV.
 */
export const MU_METAL_6BIN = [2.4, 1.55, 0.98, 0.68, 0.48, 1.32] as const;

/** Full-scale normalization ceilings (mm·conc) for Pass-2 RGBA additive FBO channels. */
export const PASS2_CHANNEL_SCALES = [14.0, 10.0, 6.0, 12.0] as const;

/** Per-instance float stride (4 × vec4 attributes = 16 floats). */
export const CAPSULE_STRIDE_FLOATS = 16;
const MAX_CAPSULES = 4096;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Exact 6-bin polychromatic Beer-Lambert transmitted intensity (Node-testable reference matching GLSL).
 */
export function evaluatePolychromaticIntensity(
  lsMm: number,
  lbMm: number,
  lIodineMm: number,
  lMetalMm: number,
  weights: readonly number[]
): number {
  let I = 0;
  for (let k = 0; k < 6; k++) {
    const tau =
      MU_SOFT_6BIN[k] * lsMm +
      MU_BONE_6BIN[k] * lbMm +
      MU_IODINE_6BIN[k] * lIodineMm +
      MU_METAL_6BIN[k] * lMetalMm;
    I += (weights[k] ?? 0) * Math.exp(-tau);
  }
  return I;
}

/**
 * Polychromatic logarithmic DSA optical signal `-ln(I_live / I_mask_skull)` demonstrating
 * genuine beam-hardening coupling (thick bone hardens the beam and reduces iodine contrast).
 */
export function evaluatePolychromaticDsaLog(
  lsMm: number,
  lbMm: number,
  lIodineMm: number,
  lMetalMm: number,
  weights: readonly number[]
): number {
  const iSkull = Math.max(1e-30, evaluatePolychromaticIntensity(lsMm, lbMm, 0, 0, weights));
  const iLive = Math.max(
    1e-30,
    evaluatePolychromaticIntensity(lsMm, lbMm, lIodineMm, lMetalMm, weights)
  );
  return -Math.log(iLive / iSkull);
}

// ============================================================================
// Graph topology helper cache (shared lightweight index/variation arrays)
// ============================================================================

interface AngioTopo {
  n: number;
  ids: string[];
  index: Map<string, number>;
  parent: Int32Array;
  childCount: Uint16Array;
  radius: Float32Array;
  territory: VesselTerritory[];
  distal: Uint8Array;
  baseX: Float32Array;
  baseY: Float32Array;
  baseZ: Float32Array;
  organicVar: Float32Array;
  gyralMottle: Float32Array;
}

const angioTopoCache = new WeakMap<VascularGraph, AngioTopo>();

function getAngioTopo(graph: VascularGraph): AngioTopo {
  const hit = angioTopoCache.get(graph);
  if (hit) return hit;
  const ids = graph.orderedNodeIds.filter((id) => !!graph.nodes[id]);
  const n = ids.length;
  const index = new Map<string, number>();
  ids.forEach((id, i) => index.set(id, i));
  const parent = new Int32Array(n).fill(-1);
  const childCount = new Uint16Array(n);
  const radius = new Float32Array(n);
  const distal = new Uint8Array(n);
  const baseX = new Float32Array(n);
  const baseY = new Float32Array(n);
  const baseZ = new Float32Array(n);
  const organicVar = new Float32Array(n);
  const gyralMottle = new Float32Array(n);
  const territory: VesselTerritory[] = new Array(n);

  for (let i = 0; i < n; i++) {
    const node = graph.nodes[ids[i]];
    const pIdx = node.parentId ? index.get(node.parentId) ?? -1 : -1;
    parent[i] = pIdx;
    if (pIdx >= 0) childCount[pIdx]++;
    radius[i] = node.radius;
    territory[i] = node.territory;
    baseX[i] = node.position.x;
    baseY[i] = node.position.y;
    baseZ[i] = node.position.z;
    distal[i] = node.radius <= 1.45 && node.position.z > -30 ? 1 : 0;

    const px = node.position.x;
    const py = node.position.y;
    const pz = node.position.z;
    const wave =
      Math.sin(px * 0.27 + py * 0.19 + pz * 0.31) * 0.6 +
      Math.cos(px * 0.43 - py * 0.37 + i * 0.65) * 0.4;
    const amp = node.radius < 0.9 ? 0.16 : node.radius < 1.5 ? 0.11 : 0.05;
    organicVar[i] = clamp(1 + wave * amp, 0.8, 1.2);

    const gyral =
      Math.sin(px * 0.14 + pz * 0.12) * Math.cos(py * 0.15 - px * 0.09) +
      0.5 * Math.sin(py * 0.23 + pz * 0.21);
    gyralMottle[i] = clamp(0.95 + gyral * 0.32, 0.52, 1.38);
  }

  const topo: AngioTopo = {
    n,
    ids,
    index,
    parent,
    childCount,
    radius,
    territory,
    distal,
    baseX,
    baseY,
    baseZ,
    organicVar,
    gyralMottle,
  };
  angioTopoCache.set(graph, topo);
  return topo;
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

// ============================================================================
// Pure Instanced Capsule Packer (Node-testable, zero per-frame heap allocation)
// ============================================================================

export interface PackAngioCapsulesResult {
  count: number;
  arterialCount: number;
  venousCount: number;
  blushCount: number;
  roadmapCount: number;
  deviceCount: number;
  extravasationCount: number;
}

const sharedRefluxScratch = new Float32Array(2048);
const sharedSpasmScratch = new Float32Array(2048);
const MAX_PACKED_WALL_CONTACTS = 32;
const sharedWallContactScratch = new Float32Array(MAX_PACKED_WALL_CONTACTS * 8);

// 8 deterministic 3D golden-angle directions for multi-lobe SAH contrast extravasation plumes
const SAH_LOBE_DIRS: ReadonlyArray<readonly [number, number, number, number, number]> = [
  // [dx, dy, dz, radiusMul, weight]
  [0.0, 0.0, 0.0, 0.72, 1.0],
  [0.62, 0.35, 0.25, 0.62, 0.72],
  [-0.55, 0.42, 0.3, 0.58, 0.68],
  [0.24, -0.68, 0.22, 0.6, 0.64],
  [-0.38, -0.46, -0.35, 0.54, 0.58],
  [0.48, -0.22, 0.58, 0.52, 0.54],
  [-0.64, -0.15, 0.44, 0.5, 0.52],
  [0.12, 0.58, -0.48, 0.56, 0.56],
];

/**
 * Packs all live 3D arterial segments, blunt clot meniscus, 34 staggered venous segments,
 * gyral parenchymal capillary blush clouds, coaxial device shafts/markers, AND live 3D Roadmap
 * segments into a flat Float32Array (stride 16 floats = 4 × vec4 per instance).
 */
export function packAngioCapsules(
  graph: VascularGraph,
  sim: SimulationState,
  camera: CArmProjectionCamera,
  outBuffer: Float32Array
): PackAngioCapsulesResult {
  const topo = getAngioTopo(graph);
  const n = topo.n;
  const maxInst = Math.floor(outBuffer.length / CAPSULE_STRIDE_FLOATS);
  const mode = sim.fluoroMode;
  const contrast = sim.contrast;
  const clot = sim.thrombus;
  const devs = sim.coaxial.devices;
  const def = sim.deformation;
  const hasDeform = !!def && def.positions.length === n * 3;
  const defPos = hasDeform ? def!.positions : null;

  let count = 0;
  let arterialCount = 0;
  let venousCount = 0;
  let blushCount = 0;
  let roadmapCount = 0;
  let deviceCount = 0;
  let extravasationCount = 0;

  const pushInst = (
    x0: number,
    y0: number,
    z0: number,
    r0: number,
    x1: number,
    y1: number,
    z1: number,
    r1: number,
    artCore: number,
    artWall: number,
    venBlush: number,
    roadmap: number,
    metal: number,
    penumbraScale: number,
    shapeKind: number,
    capMask: number
  ) => {
    if (count >= maxInst) return;
    const o = count * CAPSULE_STRIDE_FLOATS;
    outBuffer[o] = x0;
    outBuffer[o + 1] = y0;
    outBuffer[o + 2] = z0;
    outBuffer[o + 3] = r0;
    outBuffer[o + 4] = x1;
    outBuffer[o + 5] = y1;
    outBuffer[o + 6] = z1;
    outBuffer[o + 7] = r1;
    outBuffer[o + 8] = artCore;
    outBuffer[o + 9] = artWall;
    outBuffer[o + 10] = venBlush;
    outBuffer[o + 11] = roadmap;
    outBuffer[o + 12] = metal;
    outBuffer[o + 13] = penumbraScale;
    outBuffer[o + 14] = shapeKind;
    outBuffer[o + 15] = capMask;
    count++;
  };

  // Compute retrograde reflux boost near contrast-injecting catheter tip
  const reflux = contrast.refluxIntensity ?? 0;
  let hasReflux = false;
  const refluxBuf =
    n <= sharedRefluxScratch.length ? sharedRefluxScratch : new Float32Array(n);
  if (reflux > 0.02) {
    refluxBuf.fill(0, 0, n);
    const srcDev = devs[contrast.sourceDevice];
    if (srcDev && srcDev.inserted && srcDev.pathNodeIds.length > 1) {
      const path = srcDev.pathNodeIds;
      let tipIdx = path.lastIndexOf(srcDev.tipNodeId);
      if (tipIdx < 0) tipIdx = path.length - 1;
      let dist = 0;
      for (let k = tipIdx; k >= 0; k--) {
        const gi = topo.index.get(path[k]);
        if (gi === undefined) continue;
        if (k < tipIdx) {
          const gj = topo.index.get(path[k + 1]);
          if (gj !== undefined) {
            dist += Math.hypot(
              topo.baseX[gi] - topo.baseX[gj],
              topo.baseY[gi] - topo.baseY[gj],
              topo.baseZ[gi] - topo.baseZ[gj]
            );
          }
        }
        if (dist > 45) break;
        refluxBuf[gi] = reflux * 0.75 * (1 - dist / 45);
        hasReflux = true;
      }
    }
  }

  const core = contrast.nodeCoreConcentration;
  const wall = contrast.nodeWallConcentration;
  let twoLayer = !!core && !!wall && core.length === n && wall.length === n;
  if (twoLayer) {
    let anyLayer = false;
    for (let i = 0; i < n; i++) {
      if (core![i] > 0.005 || wall![i] > 0.005) {
        anyLayer = true;
        break;
      }
    }
    if (!anyLayer) twoLayer = false;
  }

  const concAt = (i: number): number => {
    const c = contrast.nodeConcentration[topo.ids[i]] ?? 0;
    return hasReflux ? Math.max(c, refluxBuf[i]) : c;
  };
  const coreAt = twoLayer
    ? (i: number) => Math.max(core![i], hasReflux ? refluxBuf[i] : 0)
    : concAt;
  const wallAt = twoLayer
    ? (i: number) => Math.max(wall![i], hasReflux ? refluxBuf[i] * 0.8 : 0)
    : (i: number) => concAt(i) * 0.85;

  // Subtle systolic arterial micro-pulsation (1 + 0.032 * (cardiacFlowFactor - 1))
  const cardiacFlow = def?.cardiacFlowFactor ?? 1.0;
  const cardiacPhase = def?.cardiacPhase ?? 0;
  const pulseScale = 1 + 0.032 * clamp(cardiacFlow - 1.0, -0.5, 0.9);

  // Live dynamic vasospasm constriction lookup (core affected nodes + 50% falloff on adjacent neighbors)
  const spasm = sim.vasospasm;
  const hasSpasm = Boolean(
    spasm && spasm.active && spasm.severity > 0.02 && spasm.affectedNodeIds.length > 0
  );
  const spasmBuf =
    n <= sharedSpasmScratch.length ? sharedSpasmScratch : new Float32Array(n);
  if (hasSpasm) {
    spasmBuf.fill(1, 0, n);
    const sev = clamp(spasm!.severity, 0, 0.92);
    const coreMul = Math.max(0.22, 1 - sev * 0.72);
    const neighborMul = Math.max(0.45, 1 - sev * 0.36);
    for (let k = 0; k < spasm!.affectedNodeIds.length; k++) {
      const idx = topo.index.get(spasm!.affectedNodeIds[k]);
      if (idx === undefined) continue;
      spasmBuf[idx] = coreMul;
      const pIdx = topo.parent[idx];
      if (pIdx >= 0 && spasmBuf[pIdx] > neighborMul) {
        spasmBuf[pIdx] = neighborMul;
      }
    }
    // Gentle 50% falloff on immediate children of constricted nodes
    for (let i = 0; i < n; i++) {
      const pIdx = topo.parent[i];
      if (pIdx >= 0 && spasmBuf[pIdx] <= coreMul + 1e-4 && spasmBuf[i] > neighborMul) {
        spasmBuf[i] = neighborMul;
      }
    }
  }

  // Pack active local wall-tenting contacts (zero per-frame heap allocation)
  const rawContacts = def?.wallContacts;
  let wcCount = 0;
  if (rawContacts && rawContacts.length > 0) {
    for (let k = 0; k < rawContacts.length && wcCount < MAX_PACKED_WALL_CONTACTS; k++) {
      const wc = rawContacts[k];
      if (!wc || !(wc.bulgeMm > 0.01) || !(wc.radiusOfInfluenceMm > 0.2)) continue;
      const p = wc.position;
      const nr = wc.normal;
      if (!p || !nr || !Number.isFinite(p.x) || !Number.isFinite(nr.x)) continue;
      const nl = Math.hypot(nr.x, nr.y, nr.z);
      if (nl < 1e-4) continue;
      const o = wcCount * 8;
      sharedWallContactScratch[o] = p.x;
      sharedWallContactScratch[o + 1] = p.y;
      sharedWallContactScratch[o + 2] = p.z;
      sharedWallContactScratch[o + 3] = nr.x / nl;
      sharedWallContactScratch[o + 4] = nr.y / nl;
      sharedWallContactScratch[o + 5] = nr.z / nl;
      sharedWallContactScratch[o + 6] = wc.bulgeMm;
      sharedWallContactScratch[o + 7] = wc.radiusOfInfluenceMm;
      wcCount++;
    }
  }

  // Reusable 4-float endpoint output scratch for wall-contact offset + radial tenting
  let outX = 0;
  let outY = 0;
  let outZ = 0;
  let outR = 0;
  const applyWallContacts = (x: number, y: number, z: number, r: number): void => {
    outX = x;
    outY = y;
    outZ = z;
    outR = r;
    if (wcCount === 0) return;
    for (let k = 0; k < wcCount; k++) {
      const o = k * 8;
      const rInf = sharedWallContactScratch[o + 7];
      const dx = x - sharedWallContactScratch[o];
      const dy = y - sharedWallContactScratch[o + 1];
      const dz = z - sharedWallContactScratch[o + 2];
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq >= rInf * rInf) continue;
      const u = 1 - Math.sqrt(distSq) / rInf;
      const sm = u * u * (3 - 2 * u);
      const w = sm * sm;
      if (w < 1e-4) continue;
      const b = sharedWallContactScratch[o + 6] * w;
      outX += sharedWallContactScratch[o + 3] * (b * 0.45);
      outY += sharedWallContactScratch[o + 4] * (b * 0.45);
      outZ += sharedWallContactScratch[o + 5] * (b * 0.45);
      outR += b * 0.55;
    }
  };

  // 1. Live deformed arterial segments (Channel R)
  for (let i = 0; i < n; i++) {
    const p = topo.parent[i];
    if (p < 0) continue;
    const cCore = (coreAt(i) + coreAt(p)) * 0.5;
    const cWall = (wallAt(i) + wallAt(p)) * 0.5;
    if (cCore <= 0.018 && cWall <= 0.018) continue;

    const org = (topo.organicVar[i] + topo.organicVar[p]) * 0.5;
    let x0 = defPos ? defPos[p * 3] : topo.baseX[p];
    let y0 = defPos ? defPos[p * 3 + 1] : topo.baseY[p];
    let z0 = defPos ? defPos[p * 3 + 2] : topo.baseZ[p];
    let x1 = defPos ? defPos[i * 3] : topo.baseX[i];
    let y1 = defPos ? defPos[i * 3 + 1] : topo.baseY[i];
    let z1 = defPos ? defPos[i * 3 + 2] : topo.baseZ[i];

    let r0 = Math.max(0.18, topo.radius[p] * pulseScale * (hasSpasm ? spasmBuf[p] : 1));
    let r1 = Math.max(0.18, topo.radius[i] * pulseScale * (hasSpasm ? spasmBuf[i] : 1));
    if (wcCount > 0) {
      applyWallContacts(x0, y0, z0, r0);
      x0 = outX;
      y0 = outY;
      z0 = outZ;
      r0 = outR;
      applyWallContacts(x1, y1, z1, r1);
      x1 = outX;
      y1 = outY;
      z1 = outZ;
      r1 = outR;
    }

    // Cap bitmask: bit 0 = start cap (root), bit 1 = end cap (leaf tip)
    const capMask = (topo.parent[p] < 0 ? 1 : 0) + (topo.childCount[i] === 0 ? 2 : 0);
    pushInst(
      x0,
      y0,
      z0,
      r0,
      x1,
      y1,
      z1,
      r1,
      cCore * org,
      cWall * org,
      0,
      0,
      0,
      1.28,
      0,
      capMask
    );
    arterialCount++;
  }

  // 1b. Blunt arterial meniscus cutoff at proximal clot face
  const ai = topo.index.get(clot.anchorNodeId);
  if (clot.status !== 'extracted' && ai !== undefined) {
    const cMen = concAt(ai);
    if (cMen > 0.12) {
      const mx = defPos ? defPos[ai * 3] : topo.baseX[ai];
      const my = defPos ? defPos[ai * 3 + 1] : topo.baseY[ai];
      const mz = defPos ? defPos[ai * 3 + 2] : topo.baseZ[ai];
      const mr = Math.max(0.9, topo.radius[ai] * 1.12 * pulseScale * (hasSpasm ? spasmBuf[ai] : 1));
      pushInst(mx, my, mz, mr, mx, my, mz, mr, cMen * 0.9, cMen * 0.7, 0, 0, 0, 1.2, 2, 3);
      arterialCount++;
    }
  }

  // 1c. Pulsatile Subarachnoid Contrast Extravasation Plume (Channel R -> true 6-bin NIST 33.17 keV Iodine!)
  const perf = sim.perforation;
  if (
    perf &&
    perf.position &&
    (perf.plumeIntensity > 0.02 || perf.extravasationMl > 0.15)
  ) {
    const baseR = clamp(2.5 + perf.extravasationMl * 1.45, 2.5, 14.0);
    const beatPulse =
      1 + 0.16 * clamp(cardiacFlow - 1.0, -0.4, 0.85) * (perf.sealed ? 0.12 : 1.0);
    const driftAng = cardiacPhase * Math.PI * 2;
    const plumeStrength = clamp(
      Math.max(perf.plumeIntensity * 0.95, Math.min(0.68, perf.extravasationMl * 0.14)) *
        (perf.sealed ? 0.62 : 1.0),
      0.04,
      1.0
    );
    const px = perf.position.x;
    const py = perf.position.y;
    const pz = perf.position.z;

    for (let l = 0; l < SAH_LOBE_DIRS.length; l++) {
      const [dx, dy, dz, rMul, wgt] = SAH_LOBE_DIRS[l];
      const billow = l === 0 ? 1 : 0.9 + 0.14 * Math.sin(driftAng + l * 1.1);
      const off = baseR * 0.56 * billow;
      const lx = px + dx * off;
      const ly = py + dy * off;
      const lz = pz + dz * off;
      const lr = clamp(baseR * rMul * beatPulse * billow, 1.8, 15.0);
      const dens = plumeStrength * wgt * (mode === 'dsa' ? 0.88 : 0.72);
      pushInst(lx, ly, lz, lr, lx, ly, lz, lr, dens, 0, 0, 0, 0, 1.0, 1, 3);
      extravasationCount++;
    }
  }

  // 2. Live Angle-Tracking 3D Roadmap (Channel A — anchored on BASELINE 3D anatomy + live vasospasm & wall tenting!)
  if (mode === 'roadmap') {
    const rmSrc = contrast.roadmapCaptured
      ? contrast.roadmapConcentrations
      : contrast.nodeConcentration;
    for (let i = 0; i < n; i++) {
      const p = topo.parent[i];
      if (p < 0) continue;
      const rc = ((rmSrc[topo.ids[i]] ?? 0) + (rmSrc[topo.ids[p]] ?? 0)) * 0.5;
      if (rc <= 0.04) continue;
      const capMask = (topo.parent[p] < 0 ? 1 : 0) + (topo.childCount[i] === 0 ? 2 : 0);
      let rx0 = topo.baseX[p];
      let ry0 = topo.baseY[p];
      let rz0 = topo.baseZ[p];
      let rmR0 = Math.max(0.2, topo.radius[p] * 1.04 * (hasSpasm ? spasmBuf[p] : 1));
      let rx1 = topo.baseX[i];
      let ry1 = topo.baseY[i];
      let rz1 = topo.baseZ[i];
      let rmR1 = Math.max(0.2, topo.radius[i] * 1.04 * (hasSpasm ? spasmBuf[i] : 1));
      if (wcCount > 0) {
        applyWallContacts(rx0, ry0, rz0, rmR0);
        rx0 = outX;
        ry0 = outY;
        rz0 = outZ;
        rmR0 = outR;
        applyWallContacts(rx1, ry1, rz1, rmR1);
        rx1 = outX;
        ry1 = outY;
        rz1 = outZ;
        rmR1 = outR;
      }
      pushInst(
        rx0,
        ry0,
        rz0,
        rmR0,
        rx1,
        ry1,
        rz1,
        rmR1,
        0,
        0,
        0,
        rc,
        0,
        1.32,
        0,
        capMask
      );
      roadmapCount++;
    }
  }

  // 3. Staggered 4-Stage Physiological Venous Drainage (Channel G, DSA t >= 3.25 s)
  let venousMax = 0;
  if (contrast.venousPhaseByTerritory) {
    for (const v of Object.values(contrast.venousPhaseByTerritory)) {
      venousMax = Math.max(venousMax, v ?? 0);
    }
  }
  if (mode === 'dsa' && venousMax > 0.04 && contrast.dsaElapsedSec >= 3.25) {
    const vp = contrast.venousPhaseByTerritory!;
    const tElapsed = contrast.dsaElapsedSec;
    const envCort = venousStageEnvelope('early_cortical', tElapsed);
    const envDeep = venousStageEnvelope('deep_venous', tElapsed);
    const envSinus = venousStageEnvelope('dural_sinus', tElapsed);
    const envJug = venousStageEnvelope('jugular_outflow', tElapsed);
    const apEndOn = Math.abs(camera.beamDir.y) > 0.65;

    for (const vs of graph.venousSinuses ?? []) {
      const m = vs.points.length;
      if (m < 2) continue;
      const cls = classifyVenousPath(vs.id);
      const stageEnv =
        cls.stage === 'early_cortical'
          ? envCort
          : cls.stage === 'deep_venous'
          ? envDeep
          : cls.stage === 'dural_sinus'
          ? envSinus
          : envJug;
      if (stageEnv <= 0.02) continue;

      const rawTerr = cls.midline ? venousMax : vp[vs.territory] ?? 0;
      const hemiWeight = cls.midline || rawTerr >= venousMax * 0.55 ? 1.0 : 0.32;
      const vLevel = rawTerr * hemiWeight * stageEnv;
      if (vLevel <= 0.03) continue;

      const isSss = vs.id === 'sss';
      const sssSoft = isSss && apEndOn ? 0.68 : 1.0;
      const venScale = (cls.fine ? 0.34 : 0.42) * sssSoft;

      for (let j = 0; j < m - 1; j++) {
        const p0 = vs.points[j];
        const p1 = vs.points[j + 1];
        const f0 = m > 1 ? j / (m - 1) : 0;
        const f1 = m > 1 ? (j + 1) / (m - 1) : 1;
        const r0Raw = vs.radii[j] ?? 1.8;
        const r1Raw = vs.radii[j + 1] ?? 1.8;
        const r0 = isSss
          ? 1.55 + f0 * 1.95
          : cls.fine
          ? Math.min(1.22, r0Raw * 0.74)
          : Math.min(2.9, r0Raw * 0.78);
        const r1 = isSss
          ? 1.55 + f1 * 1.95
          : cls.fine
          ? Math.min(1.22, r1Raw * 0.74)
          : Math.min(2.9, r1Raw * 0.78);

        const capMask = (j === 0 ? 1 : 0) + (j === m - 2 ? 2 : 0);
        pushInst(
          p0.x,
          p0.y,
          p0.z,
          Math.max(0.38, r0),
          p1.x,
          p1.y,
          p1.z,
          Math.max(0.38, r1),
          0,
          0,
          vLevel * venScale,
          0,
          0,
          isSss && apEndOn ? 1.65 : 1.48,
          0,
          capMask
        );
        venousCount++;
      }
    }
  }

  // 4. Gyral Parenchymal Capillary Blush Clouds (Channel G, spatially deduplicated)
  let blushDigest = 0;
  for (const v of Object.values(contrast.capillaryBlush)) blushDigest += v ?? 0;
  if ((mode === 'dsa' || contrast.injecting) && blushDigest > 0.03) {
    // 3D voxel-grid deduplication (14 mm cells) prevents unnatural over-stacking across view angles
    const seenCells = new Set<number>();
    const flowMap = contrast.nodeFlowFactor;
    const concMap = contrast.nodeConcentration;
    const blushGain = mode === 'dsa' ? 0.072 : 0.028;

    for (let i = 0; i < n; i++) {
      if (!topo.distal[i]) continue;
      const terr = topo.territory[i];
      const terrBlush = contrast.capillaryBlush[terr] ?? 0;
      if (terrBlush <= 0.03) continue;
      const nid = topo.ids[i];
      const patency = clamp(Math.max(flowMap[nid] ?? 0, (concMap[nid] ?? 0) * 1.15), 0, 1);
      const stain = terrBlush * patency;
      if (stain <= 0.035) continue;

      const bx = topo.baseX[i];
      const by = topo.baseY[i];
      const bz = topo.baseZ[i];
      const gx = Math.round(bx / 14) + 32;
      const gy = Math.round(by / 14) + 32;
      const gz = Math.round(bz / 14) + 32;
      const key = (gx & 63) | ((gy & 63) << 6) | ((gz & 63) << 12);
      if (seenCells.has(key)) continue;
      seenCells.add(key);

      const mottle = topo.gyralMottle[i];
      const cloudR = 11.5 + 5.5 * mottle;
      pushInst(
        bx,
        by,
        bz,
        cloudR,
        bx,
        by,
        bz,
        cloudR,
        0,
        0,
        stain * mottle * blushGain,
        0,
        0,
        1.0,
        1,
        3
      );
      blushCount++;
    }
  }

  // 5. Coaxial Device Radiopaque Metal Optical Depth (Channel B — couples with 6-bin Pt/NiTi beam hardening)
  const packDeviceShaft = (dev: DeviceState | undefined, metalDensity: number, radScale: number) => {
    if (!dev || !dev.inserted || dev.curvePoints.length < 2) return;
    const pts = dev.curvePoints;
    const rMm = Math.max(0.22, dev.outerDiameterMm * 0.5 * radScale);
    const step = pts.length > 90 ? 2 : 1;
    for (let i = 0; i < pts.length - 1; i += step) {
      const next = Math.min(pts.length - 1, i + step);
      const p0 = pts[i].position;
      const p1 = pts[next].position;
      const capMask = (i === 0 ? 1 : 0) + (next === pts.length - 1 ? 2 : 0);
      pushInst(
        p0.x,
        p0.y,
        p0.z,
        rMm,
        p1.x,
        p1.y,
        p1.z,
        rMm,
        0,
        0,
        0,
        0,
        metalDensity,
        1.15,
        0,
        capMask
      );
      deviceCount++;
    }
    // High-Z Platinum distal marker band with subtle realistic radiopaque halo
    const tip = pts[pts.length - 1].position;
    pushInst(
      tip.x,
      tip.y,
      tip.z,
      Math.max(0.46, rMm * 1.28),
      tip.x,
      tip.y,
      tip.z,
      Math.max(0.46, rMm * 1.28),
      0,
      0,
      0,
      0,
      metalDensity * 4.6,
      1.32,
      2,
      3
    );
    deviceCount++;
  };

  // Subtle braided shaft attenuation on GPU (razor-sharp hollow tram-tracks, Pt triads & J-tip drawn by hybrid pass)
  packDeviceShaft(devs.bgc, 0.14, 0.92);
  packDeviceShaft(devs.aspiration, 0.12, 0.92);
  packDeviceShaft(devs.microcatheter, 0.08, 0.9);
  packDeviceShaft(devs.microwire, 0.16, 0.95);

  return {
    count,
    arterialCount,
    venousCount,
    blushCount,
    roadmapCount,
    deviceCount,
    extravasationCount,
  };
}

// ============================================================================
// WebGL2 Shaders: Pass-2 Instanced Capsule Optical-Depth + Pass-3 6-Bin Compositor
// ============================================================================

const VS_QUAD = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const VS_CAPSULE = `#version 300 es
precision highp float;

// Unit quad corner in [-1, 1] x [-1, 1] (x = along axis, y = across axis)
layout(location = 0) in vec2 aCorner;
// Per-instance packed attributes (stride 16 floats)
layout(location = 1) in vec4 aP0R0;     // xyz = p0 (LPS mm), w = r0 (mm)
layout(location = 2) in vec4 aP1R1;     // xyz = p1 (LPS mm), w = r1 (mm)
layout(location = 3) in vec4 aDensity;  // x = artCore, y = artWall, z = venBlush, w = roadmap
layout(location = 4) in vec4 aMeta;     // x = metal, y = penumbraScale, z = shapeKind, w = capMask

uniform vec3 uSrc;
uniform vec3 uAxU;
uniform vec3 uAxV;
uniform vec3 uBeamDir;
uniform float uSod;
uniform float uPxPerMmAtIso;
uniform vec2 uViewSize;

out vec2 vLocalPx;     // x = axial px from p0, y = signed transverse px
out float vSegLenPx;
out float vR0Px;
out float vR1Px;
out float vR0Mm;
out float vR1Mm;
out float vForeshorten;
out vec4 vDensity;
out vec4 vMeta;

vec3 projectPx(vec3 p) {
  vec3 r = p - uSrc;
  float depth = dot(r, uBeamDir);
  if (depth <= 40.0) return vec3(-1e5, -1e5, -1.0);
  float scale = (uSod / depth) * uPxPerMmAtIso;
  float x = uViewSize.x * 0.5 + dot(r, uAxU) * scale;
  // WebGL y-up matches FS_RAY offV (+v = Superior up)
  float y = uViewSize.y * 0.5 + dot(r, uAxV) * scale;
  return vec3(x, y, scale);
}

void main() {
  vec3 q0 = projectPx(aP0R0.xyz);
  vec3 q1 = projectPx(aP1R1.xyz);
  if (q0.z <= 0.0 || q1.z <= 0.0) {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
    return;
  }

  float shapeKind = aMeta.z;
  float penScale = max(1.0, aMeta.y);
  float minRadPx = shapeKind > 0.5 ? 1.5 : 0.72;
  float r0Px = max(minRadPx, aP0R0.w * q0.z);
  float r1Px = max(minRadPx, aP1R1.w * q1.z);
  float maxRPx = max(r0Px, r1Px) * penScale + 1.25;

  vec2 d2 = q1.xy - q0.xy;
  float segLen = length(d2);
  vec2 dir = segLen > 1e-3 ? (d2 / segLen) : vec2(1.0, 0.0);
  vec2 perp = vec2(-dir.y, dir.x);

  // Expand oriented bounding quad cleanly over [ -maxRPx .. segLen + maxRPx ] x [ -maxRPx .. +maxRPx ]
  float axial = mix(-maxRPx, segLen + maxRPx, aCorner.x * 0.5 + 0.5);
  float trans = aCorner.y * maxRPx;
  vec2 posPx = q0.xy + dir * axial + perp * trans;

  // 3D X-ray beam alignment foreshortening boost (1 + 0.55 * dot²) for vessel capsules
  float foreshorten = 1.0;
  if (shapeKind < 0.5) {
    vec3 e3 = aP1R1.xyz - aP0R0.xyz;
    float len3 = length(e3);
    if (len3 > 1e-3) {
      float align = abs(dot(e3 / len3, uBeamDir));
      foreshorten = 1.0 + 0.55 * align * align;
    }
  }

  vLocalPx = vec2(axial, trans);
  vSegLenPx = segLen;
  vR0Px = r0Px;
  vR1Px = r1Px;
  vR0Mm = aP0R0.w;
  vR1Mm = aP1R1.w;
  vForeshorten = foreshorten;
  vDensity = aDensity;
  vMeta = aMeta;

  vec2 ndc = (posPx / uViewSize) * 2.0 - 1.0;
  gl_Position = vec4(ndc, 0.0, 1.0);
}`;

const FS_CAPSULE = `#version 300 es
precision highp float;

in vec2 vLocalPx;
in float vSegLenPx;
in float vR0Px;
in float vR1Px;
in float vR0Mm;
in float vR1Mm;
in float vForeshorten;
in vec4 vDensity;
in vec4 vMeta;

// Normalization ceilings matching PASS2_CHANNEL_SCALES = [14, 10, 6, 12]
const vec4 INV_SCALE = vec4(1.0 / 14.0, 1.0 / 10.0, 1.0 / 6.0, 1.0 / 12.0);

out vec4 o;

void main() {
  float shapeKind = vMeta.z;
  float penScale = max(1.0, vMeta.y);

  // ---- Shape 1: Soft gyral capillary blush (G) & SAH contrast extravasation plume (R) ----
  if (shapeKind > 0.5 && shapeKind < 1.5) {
    float rPx = max(2.0, vR0Px);
    float d2 = dot(vLocalPx, vLocalPx) / (rPx * rPx);
    if (d2 >= 1.0) discard;
    float w = exp(-2.8 * d2) * (1.0 - d2);
    // R = SAH iodinated extravasation optical depth (6-bin NIST 33.17 keV); G = capillary blush
    float lExtrav = vDensity.x * w * 2.4;
    float lBlush = vDensity.z * w * 2.2;
    o = vec4(lExtrav, lBlush, 0.0, 0.0) * INV_SCALE;
    return;
  }

  // ---- Shape 2: Spherical meniscus / Pt marker disc ----
  if (shapeKind >= 1.5) {
    float rPx = max(1.0, vR0Px) * penScale;
    float u2 = dot(vLocalPx, vLocalPx) / (rPx * rPx);
    if (u2 >= 1.0) discard;
    float chord = sqrt(max(0.0, 1.0 - u2));
    float lArt = 2.0 * vR0Mm * chord * (0.45 * vDensity.y + 0.55 * vDensity.x);
    float lMet = 2.0 * vR0Mm * chord * vMeta.x;
    o = vec4(lArt, 0.0, lMet, 0.0) * INV_SCALE;
    return;
  }

  // ---- Shape 0: Analytical cylindrical vessel / vein / 3D-roadmap capsule ----
  float t = vSegLenPx > 1e-3 ? clamp(vLocalPx.x / vSegLenPx, 0.0, 1.0) : 0.0;
  float rPx = mix(vR0Px, vR1Px, t);
  float rMm = mix(vR0Mm, vR1Mm, t);

  // Partition-of-unity axial taper at shared internal vertices (0.5 + 0.5 = 1.0 -> zero join beads!)
  float capMask = vMeta.w;
  bool startCap = mod(floor(capMask + 0.5), 2.0) >= 0.5;
  bool endCap = floor(capMask * 0.5 + 0.25) >= 0.5;
  float blendHalf = clamp(rPx * 0.28, 0.45, 2.2);

  float axialWeight = 1.0;
  float uRad = 0.0;

  if (vLocalPx.x < 0.0) {
    if (startCap) {
      float dist = length(vLocalPx);
      uRad = dist / max(0.5, rPx);
    } else {
      axialWeight *= smoothstep(-blendHalf, blendHalf, vLocalPx.x);
      uRad = abs(vLocalPx.y) / max(0.5, rPx);
    }
  } else if (vLocalPx.x > vSegLenPx) {
    if (endCap) {
      float dist = length(vec2(vLocalPx.x - vSegLenPx, vLocalPx.y));
      uRad = dist / max(0.5, rPx);
    } else {
      axialWeight *= smoothstep(vSegLenPx + blendHalf, vSegLenPx - blendHalf, vLocalPx.x);
      uRad = abs(vLocalPx.y) / max(0.5, rPx);
    }
  } else {
    if (!startCap) axialWeight *= smoothstep(-blendHalf, blendHalf, vLocalPx.x);
    if (!endCap) axialWeight *= smoothstep(vSegLenPx + blendHalf, vSegLenPx - blendHalf, vLocalPx.x);
    uRad = abs(vLocalPx.y) / max(0.5, rPx);
  }

  if (axialWeight <= 0.002 || uRad >= penScale) discard;

  // Analytical cylindrical chord L(u) = 2 * R * sqrt(1 - u^2) + focal-spot penumbra skirt
  float uCore = uRad / 0.72;
  float chordWall = sqrt(max(0.0, 1.0 - min(1.0, uRad * uRad)));
  float chordCore = sqrt(max(0.0, 1.0 - min(1.0, uCore * uCore)));
  float penSkirt = (1.0 - smoothstep(0.75, penScale, uRad)) * 0.28;

  // Sub-pixel thin cortical twigs preserve visibility cleanly via area-conserving coverage boost
  float thinBoost = rPx < 1.1 ? (1.1 / max(0.55, rPx)) : 1.0;
  float baseChordMm = 2.0 * rMm * vForeshorten * axialWeight * thinBoost;

  // 2-layer parabolic iodine bolus (dense core + slower wall + soft penumbra)
  float lArt = baseChordMm * (
    vDensity.x * (0.64 * chordCore + 0.16 * chordWall) +
    vDensity.y * (0.34 * chordWall + 0.18 * penSkirt)
  );

  // Soft cylindrical venous chord
  float lVen = baseChordMm * vDensity.z * (0.68 * chordWall + 0.32 * penSkirt);

  // Metallic shaft optical depth
  float lMet = baseChordMm * vMeta.x * (0.72 * chordWall + 0.16 * penSkirt);

  // Live 3D-projected Roadmap silhouette chord
  float lRm = baseChordMm * vDensity.w * (0.70 * chordWall + 0.34 * penSkirt);

  o = vec4(lArt, lVen, lMet, lRm) * INV_SCALE;
}`;

const FS_ANGIO_COMP = `#version 300 es
precision highp float;

uniform sampler2D uPrim;      // R=T_skull, G=Ls/200mm, B=Lb/120mm
uniform sampler2D uScat;      // R=scatter, G=glare
uniform sampler2D uVessel;    // R=L_art/14, G=L_venBlush/10, B=L_met/6, A=L_rm/12
uniform sampler2D uGrain;     // 256x256 two-scale CsI quantum mottle (R=fine+corr)
uniform vec2 uOutSize;
uniform vec2 uPrimTexel;
uniform vec2 uMaskShiftUv;
uniform vec2 uNoiseOff;
uniform vec2 uCollimFrac;     // collimationX, collimationY (0..0.44)
uniform float uW[6];
uniform float uSpr;
uniform float uGlare;
uniform float uLandmarkMix;
uniform float uDsaMode;       // 0 = Fluoro, 1 = DSA, 2 = 3D Roadmap

const float MU_S[6] = float[6](0.0385, 0.0301, 0.0250, 0.0225, 0.0207, 0.0193);
const float MU_B[6] = float[6](0.2380, 0.1460, 0.0920, 0.0680, 0.0530, 0.0428);
const float MU_I[6] = float[6](0.2280, 0.8340, 0.4740, 0.2940, 0.1890, 0.1140);
const float MU_M[6] = float[6](2.4000, 1.5500, 0.9800, 0.6800, 0.4800, 1.3200);

out vec4 o;

float detT(vec2 uv) {
  float T = texture(uPrim, clamp(uv, vec2(0.001), vec2(0.999))).r;
  vec2 sg = texture(uScat, clamp(uv, vec2(0.001), vec2(0.999))).rg;
  return ((1.0 - uGlare) * T + uSpr * sg.r + uGlare * sg.g) / (1.0 + uSpr);
}

float sig(float D) { return 1.0 / (1.0 + exp(1.92 * (D - 0.65))); }

float toneVal(float T) {
  float Tc = clamp(T, 1e-5, 1.0);
  float D = -log(Tc);
  float cpuCurve = pow(Tc, 0.88);
  float sCurve = sig(D) / sig(0.0);
  return 34.0 + 206.0 * mix(cpuCurve, sCurve, 0.56);
}

float sharpSkullLum(vec2 uv) {
  float c = toneVal(detT(uv));
  vec2 d1 = uPrimTexel * 1.15;
  float avgFine = 0.25 * (
    toneVal(detT(uv + vec2(d1.x, 0.0))) + toneVal(detT(uv - vec2(d1.x, 0.0))) +
    toneVal(detT(uv + vec2(0.0, d1.y))) + toneVal(detT(uv - vec2(0.0, d1.y)))
  );
  vec2 d2 = uPrimTexel * 2.4;
  float avgMed = 0.25 * (
    toneVal(detT(uv + vec2(d2.x, d2.y))) + toneVal(detT(uv - vec2(d2.x, d2.y))) +
    toneVal(detT(uv + vec2(d2.x, -d2.y))) + toneVal(detT(uv - vec2(d2.x, -d2.y)))
  );
  return clamp(c + (c - avgFine) * 0.78 + (c - avgMed) * 0.24, 16.0, 244.0);
}

void main() {
  vec2 uv = gl_FragCoord.xy / uOutSize;
  vec2 n = (gl_FragCoord.xy - 0.5) * (2.0 / uOutSize) - 1.0;
  float r2 = dot(n, n);

  // Sample Pass-1 skull optical depths (Ls, Lb) & Pass-2 additive vessel/device/roadmap FBO
  vec4 prim = texture(uPrim, uv);
  float Ls = prim.g * 200.0;
  float Lb = prim.b * 120.0;

  vec4 od = texture(uVessel, uv);
  float L_art = od.r * 14.0;
  float L_ven = od.g * 10.0;
  float L_met = od.b * 6.0;
  float L_rm  = od.a * 12.0;

  // Unified 6-bin NIST polychromatic integral (33.17 keV Iodine K-edge + 78.39 keV Pt K-edge)
  float I_skull = 0.0;
  float I_live  = 0.0;
  float L_iod   = L_art + L_ven;
  for (int k = 0; k < 6; k++) {
    float tauSkull = MU_S[k] * Ls + MU_B[k] * Lb;
    float w = uW[k];
    I_skull += w * exp(-tauSkull);
    I_live  += w * exp(-(tauSkull + MU_I[k] * L_iod + MU_M[k] * L_met));
  }
  float polyAtten = clamp(I_live / max(I_skull, 1e-6), 0.015, 1.0);
  // Subtle bone-hardening-preserved visual calibration for fine cortical twigs + dense ICA trunks
  float logPoly = log(polyAtten);

  float skullLum = sharpSkullLum(uv);
  float skullNorm = skullLum / 255.0;

  // Two-scale signal-dependent CsI quantum grain (σ ∝ 1/√I: grainier behind petrous bone/skull base)
  vec2 gUv = (gl_FragCoord.xy + uNoiseOff) / 256.0;
  float grainRaw = (texture(uGrain, gUv).r - 0.5) * 2.0;
  float sigmaW = clamp(0.42 + 0.68 * (sqrt(0.95 / max(0.10, skullNorm)) - 1.0), 0.36, 1.0);

  vec3 rgb;

  if (uDsaMode > 0.5 && uDsaMode < 1.5) {
    // ---- MODE 1: LOGARITHMIC POLYCHROMATIC DSA ----
    float maskNorm = sharpSkullLum(uv + uMaskShiftUv) / 255.0;
    float sBone = log(skullNorm + 0.02) - log(maskNorm + 0.02);
    float dipole = tanh(sBone * 1.65) * 0.36;

    // Physical anode heel tilt + subtle inhomogeneous scatter veil
    float heel = (uv.y - 0.52) * 0.036;
    float scatterVeil = (skullNorm - 0.56) * 0.044 +
      0.011 * sin(uv.x * 3.2 + (1.0 - uv.y) * 1.8) * cos((1.0 - uv.y) * 2.5 - uv.x * 1.4);
    float bg = 0.79 + heel + scatterVeil + dipole;
    if (uLandmarkMix > 0.001) {
      bg = mix(bg, 0.34 + skullNorm * 0.62, clamp(uLandmarkMix, 0.0, 0.25));
    }

    // Polychromatic Beer-Lambert vessel/blush/vein transmission multiplies the subtracted field
    float dsaTrans = exp(logPoly * 0.96);
    float v = bg * dsaTrans + grainRaw * sigmaW * 0.095;
    float vig = 1.0 - max(0.0, r2 - 0.54) * 0.18;
    v = clamp(v * vig, 0.025, 0.98);
    rgb = vec3(v * 0.988, v, min(1.0, v * 1.012));
  } else if (uDsaMode >= 1.5) {
    // ---- MODE 2: LIVE ANGLE-TRACKING 3D ROADMAP (Siemens ClearRoadmap) ----
    float baseLum = skullLum * (1.0 + 0.028 * n.y) * (1.0 - max(0.0, r2 - 0.52) * 0.16);
    // Bone-compressed dark-slate radiograph
    float v = (baseLum / 255.0) * 0.56;
    // Live contrast injection darkens inside the roadmap via polychromatic Beer-Lambert
    v *= exp(logPoly * 0.52);
    // Live 3D-projected arterial mask (Channel A) tracks ANY C-arm angle without re-injection!
    float rmMask = clamp(1.0 - exp(-L_rm * 0.44), 0.0, 0.78);
    vec3 rmCol = vec3(0.87, 0.90, 0.94);
    vec3 baseCol = vec3(v * 0.972, v, min(1.0, v * 1.016));
    rgb = mix(baseCol, rmCol, rmMask * 0.78);
    // Live fluoroscopic CsI quantum grain
    rgb += vec3(grainRaw * sigmaW * 0.115);
  } else {
    // ---- MODE 0: NATIVE POLYCHROMATIC FLUOROSCOPY ----
    float baseLum = skullLum * (1.0 + 0.028 * n.y) * (1.0 - max(0.0, r2 - 0.52) * 0.16);
    float v = (baseLum / 255.0) * exp(logPoly * 0.82);
    v += grainRaw * sigmaW * 0.135;
    v = clamp(v, 0.02, 0.97);
    rgb = vec3(v * 0.972, v, min(1.0, v * 1.016));
  }

  // Soft radial flat-panel edge falloff
  float edgeVig = 1.0 - smoothstep(0.68, 1.38, sqrt(r2)) * 0.42;
  rgb *= edgeVig;

  // Lead collimation shutters with realistic 5.5px X-ray focal-spot penumbra
  float colX = clamp(uCollimFrac.x, 0.0, 0.44) * uOutSize.x;
  float colY = clamp(uCollimFrac.y, 0.0, 0.44) * uOutSize.y;
  float shutter = 1.0;
  if (colX > 0.5) {
    float dx = min(gl_FragCoord.x, uOutSize.x - gl_FragCoord.x);
    shutter *= smoothstep(colX, colX + 5.5, dx);
  }
  if (colY > 0.5) {
    float dy = min(gl_FragCoord.y, uOutSize.y - gl_FragCoord.y);
    shutter *= smoothstep(colY, colY + 5.5, dy);
  }
  vec3 leadCol = vec3(0.02, 0.027, 0.039);
  rgb = mix(leadCol, clamp(rgb, 0.0, 1.0), shutter);

  o = vec4(rgb, 1.0);
}`;

// ============================================================================
// Shared WebGL2 Pass-2 / Pass-3 Renderer State
// ============================================================================

interface AngioProg {
  p: WebGLProgram;
  u: Record<string, WebGLUniformLocation | null>;
}

interface AngioRT {
  tex: WebGLTexture;
  fbo: WebGLFramebuffer;
  w: number;
  h: number;
}

interface AngioGlState {
  gl: WebGL2RenderingContext;
  capsuleProg: AngioProg;
  compProg: AngioProg;
  capsuleVao: WebGLVertexArrayObject;
  quadVbo: WebGLBuffer;
  instVbo: WebGLBuffer;
  compVao: WebGLVertexArrayObject;
  grainTex: WebGLTexture;
  vesselRt: AngioRT | null;
  instBuf: Float32Array;
  floatRT: boolean;
}

let angioState: AngioGlState | null = null;
let angioInitFailed = false;
let angioRenderedOnce = false;

onGpuDrrDispose(() => {
  disposeGpuAngio();
});

function compileAngioProg(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
  uniforms: string[]
): AngioProg {
  const mk = (type: number, src: string) => {
    const s = gl.createShader(type);
    if (!s) throw new Error('createShader failed');
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error(`GPU Angio shader compile error: ${log}`);
    }
    return s;
  };
  const vs = mk(gl.VERTEX_SHADER, vsSrc);
  const fs = mk(gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  if (!p) throw new Error('createProgram failed');
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(`GPU Angio program link error: ${gl.getProgramInfoLog(p)}`);
  }
  const u: Record<string, WebGLUniformLocation | null> = {};
  for (const name of uniforms) u[name] = gl.getUniformLocation(p, name);
  return { p, u };
}

function buildCsIGrainTexture(gl: WebGL2RenderingContext): WebGLTexture {
  const sz = 256;
  const fine = new Float32Array(sz * sz);
  let seed = 0x9e3779b9;
  const nextRand = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return ((seed >>> 0) & 0xffff) / 65535;
  };
  for (let i = 0; i < fine.length; i++) {
    fine[i] = (nextRand() + nextRand() + nextRand() - 1.5) * 0.92;
  }
  const texData = new Uint8Array(sz * sz);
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
      texData[yMid + x] = clamp(Math.round((0.5 + combined * 0.48) * 255), 0, 255);
    }
  }

  const tex = gl.createTexture();
  if (!tex) throw new Error('grain texture alloc failed');
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, sz, sz, 0, gl.RED, gl.UNSIGNED_BYTE, texData);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return tex;
}

function ensureAngioState(handle: GpuSkullPrimaryHandle): AngioGlState | null {
  const gl = handle.gl;
  if (angioState && angioState.gl === gl) return angioState;
  if (angioState && angioState.gl !== gl) {
    disposeGpuAngio();
  }
  if (angioInitFailed) return null;
  try {
    const capsuleProg = compileAngioProg(gl, VS_CAPSULE, FS_CAPSULE, [
      'uSrc',
      'uAxU',
      'uAxV',
      'uBeamDir',
      'uSod',
      'uPxPerMmAtIso',
      'uViewSize',
    ]);
    const compProg = compileAngioProg(gl, VS_QUAD, FS_ANGIO_COMP, [
      'uPrim',
      'uScat',
      'uVessel',
      'uGrain',
      'uOutSize',
      'uPrimTexel',
      'uMaskShiftUv',
      'uNoiseOff',
      'uCollimFrac',
      'uW',
      'uSpr',
      'uGlare',
      'uLandmarkMix',
      'uDsaMode',
    ]);

    const capsuleVao = gl.createVertexArray();
    const compVao = gl.createVertexArray();
    const quadVbo = gl.createBuffer();
    const instVbo = gl.createBuffer();
    if (!capsuleVao || !compVao || !quadVbo || !instVbo) {
      throw new Error('Angio GL buffer alloc failed');
    }

    const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    gl.bindVertexArray(capsuleVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    const instBuf = new Float32Array(MAX_CAPSULES * CAPSULE_STRIDE_FLOATS);
    gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
    gl.bufferData(gl.ARRAY_BUFFER, instBuf.byteLength, gl.DYNAMIC_DRAW);
    const strideBytes = CAPSULE_STRIDE_FLOATS * 4;
    for (let loc = 1; loc <= 4; loc++) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, strideBytes, (loc - 1) * 16);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);

    const grainTex = buildCsIGrainTexture(gl);
    if (gl.getError() !== gl.NO_ERROR || gl.isContextLost()) {
      throw new Error('Angio GL init error');
    }

    angioState = {
      gl,
      capsuleProg,
      compProg,
      capsuleVao,
      quadVbo,
      instVbo,
      compVao,
      grainTex,
      vesselRt: null,
      instBuf,
      floatRT: handle.floatRT,
    };
    return angioState;
  } catch {
    angioInitFailed = true;
    return null;
  }
}

function ensureVesselRt(st: AngioGlState, w: number, h: number): AngioRT {
  const gl = st.gl;
  if (st.vesselRt && st.vesselRt.w === w && st.vesselRt.h === h) return st.vesselRt;
  if (st.vesselRt) {
    gl.deleteTexture(st.vesselRt.tex);
    gl.deleteFramebuffer(st.vesselRt.fbo);
  }
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) throw new Error('vessel RT alloc failed');
  gl.bindTexture(gl.TEXTURE_2D, tex);
  // Note: Blending on RGBA16F requires EXT_float_blend in strict WebGL2; RGBA8 additive is
  // guaranteed blendable on 100% of WebGL2 devices & SwiftShader and holds exact scaled mm·conc!
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteTexture(tex);
    gl.deleteFramebuffer(fbo);
    throw new Error('Incomplete vessel FBO');
  }
  st.vesselRt = { tex, fbo, w, h };
  return st.vesselRt;
}

// ============================================================================
// Public API
// ============================================================================

export interface GpuAngioRenderParams {
  clinicalCase: ClinicalCase;
  simState: SimulationState;
  angles: CArmAngles;
  widthCss: number;
  heightCss: number;
  dpr: number;
  motionT: number;
  noiseOffX: number;
  noiseOffY: number;
}

export interface GpuAngioFrameResult {
  kVp: number;
  mA: number;
  meanTransmission: number;
  gpuMs: number;
  capsuleCount: number;
  skullCacheHit: boolean;
}

/** True once the unified WebGL2 polychromatic angio pipeline has compiled and rendered a frame. */
export function isGpuAngioActive(): boolean {
  return !!angioState && !angioState.gl.isContextLost() && angioRenderedOnce;
}

/**
 * Renders the unified 3-pass WebGL2 polychromatic X-ray frame (Skull DRR + Instanced Additive
 * Vessels/Veins/Blush/3D-Roadmap + 6-bin NIST Iodine/Pt K-edge Compositor + Quantum Mottle + Shutters)
 * and blits it onto `target` in one `drawImage` call. Returns `null` on failure (clean Canvas2D fallback).
 */
export function renderGpuAngioFrameToContext(
  params: GpuAngioRenderParams,
  target: CanvasRenderingContext2D
): GpuAngioFrameResult | null {
  try {
    const {
      clinicalCase,
      simState,
      angles,
      widthCss,
      heightCss,
      dpr,
      motionT,
      noiseOffX,
      noiseOffY,
    } = params;

    // 2D image-backed custom cases fall back to Canvas2D DRR blender cleanly
    if (clinicalCase.volume.source2DImageUrl && clinicalCase.volume.dims[2] <= 3) {
      return null;
    }

    const W = Math.max(64, Math.round(widthCss));
    const H = Math.max(64, Math.round(heightCss));
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

    // Pass 1 (cached per-angle in webglDrrEngine): skull primary (T, Ls, Lb) + scatter
    const skull = acquireGpuSkullPrimary(clinicalCase.volume, angles, W, H);
    if (!skull) return null;

    const st = ensureAngioState(skull);
    if (!st) return null;

    const gl = st.gl;
    const mode: FluoroMode = simState.fluoroMode;
    const contrast = simState.contrast;

    // Focal-spot MTF Pass-2 vessel FBO (~0.82× display resolution -> hardware bilinear penumbra!)
    const maxVDim = skull.software ? 384 : 540;
    const vScale = Math.min(0.84, maxVDim / Math.max(W, H));
    const vw = Math.max(64, Math.round(W * vScale));
    const vh = Math.max(64, Math.round(H * vScale));
    const vesselRt = ensureVesselRt(st, vw, vh);

    // Output framebuffer size (crisp display resolution, capped smartly on software GL)
    const maxOutDim = skull.software ? 512 : 768;
    const outScale = Math.min(dpr, maxOutDim / Math.max(W, H));
    const outW = Math.max(64, Math.round(W * outScale));
    const outH = Math.max(64, Math.round(H * outScale));

    // Pack all live 3D instances using exact Pass-2 viewport camera
    const camV = createCArmCamera(angles, vw, vh);
    const packed = packAngioCapsules(clinicalCase.graph, simState, camV, st.instBuf);

    // ---- Pass 2: Instanced Additive Optical-Depth FBO (GL_FUNC_ADD) ----
    gl.bindFramebuffer(gl.FRAMEBUFFER, vesselRt.fbo);
    gl.viewport(0, 0, vw, vh);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (packed.count > 0) {
      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE);

      gl.useProgram(st.capsuleProg.p);
      const cu = st.capsuleProg.u;
      gl.uniform3f(cu.uSrc, camV.sourcePos.x, camV.sourcePos.y, camV.sourcePos.z);
      gl.uniform3f(cu.uAxU, camV.u.x, camV.u.y, camV.u.z);
      gl.uniform3f(cu.uAxV, camV.v.x, camV.v.y, camV.v.z);
      gl.uniform3f(cu.uBeamDir, camV.beamDir.x, camV.beamDir.y, camV.beamDir.z);
      gl.uniform1f(cu.uSod, camV.sod);
      gl.uniform1f(cu.uPxPerMmAtIso, camV.pxPerMmAtIso);
      gl.uniform2f(cu.uViewSize, vw, vh);

      gl.bindVertexArray(st.capsuleVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, st.instVbo);
      gl.bufferSubData(
        gl.ARRAY_BUFFER,
        0,
        st.instBuf.subarray(0, packed.count * CAPSULE_STRIDE_FLOATS)
      );
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, packed.count);
      gl.disable(gl.BLEND);
    }

    // ---- Pass 3: Unified 6-Bin NIST Polychromatic Beer-Lambert Compositor ----
    const glCanvas = skull.canvas;
    if (glCanvas.width !== outW) glCanvas.width = outW;
    if (glCanvas.height !== outH) glCanvas.height = outH;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, outW, outH);
    gl.disable(gl.BLEND);
    gl.useProgram(st.compProg.p);
    gl.bindVertexArray(st.compVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, skull.primTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, skull.scatTex);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, vesselRt.tex);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, st.grainTex);

    // Physiological mask-vs-live skull micro-motion (0.45..1.15 display px) minus operator Pixel-Shift
    const natDx =
      0.62 + 0.3 * Math.sin(2 * Math.PI * 1.15 * motionT) + 0.18 * Math.sin(0.31 * motionT);
    const natDy =
      0.56 +
      0.34 * Math.sin(2 * Math.PI * 0.24 * motionT + 0.7) +
      0.14 * Math.cos(2 * Math.PI * 1.15 * motionT);
    const shiftUvX = (natDx - (contrast.pixelShiftX ?? 0)) / W;
    // Flip Y sign because WebGL uv.y increases upward while pixelShiftY increases downward
    const shiftUvY = -(natDy - (contrast.pixelShiftY ?? 0)) / H;

    const pu = st.compProg.u;
    gl.uniform1i(pu.uPrim, 0);
    gl.uniform1i(pu.uScat, 1);
    gl.uniform1i(pu.uVessel, 2);
    gl.uniform1i(pu.uGrain, 3);
    gl.uniform2f(pu.uOutSize, outW, outH);
    gl.uniform2f(pu.uPrimTexel, 1 / skull.rw, 1 / skull.rh);
    gl.uniform2f(pu.uMaskShiftUv, shiftUvX, shiftUvY);
    gl.uniform2f(pu.uNoiseOff, noiseOffX, noiseOffY);
    gl.uniform2f(pu.uCollimFrac, clamp(angles.collimationX, 0, 0.44), clamp(angles.collimationY, 0, 0.44));
    gl.uniform1fv(pu.uW, new Float32Array(skull.exposure.weights));
    gl.uniform1f(pu.uSpr, skull.exposure.spr);
    gl.uniform1f(pu.uGlare, skull.exposure.glare);
    gl.uniform1f(pu.uLandmarkMix, clamp(contrast.landmarkMix ?? 0.08, 0, 0.25));
    gl.uniform1f(pu.uDsaMode, mode === 'dsa' ? 1 : mode === 'roadmap' ? 2 : 0);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);

    if (gl.isContextLost()) return null;

    // Blit unified GPU frame onto the 2D display canvas in ONE drawImage call
    target.save();
    target.setTransform(dpr, 0, 0, dpr, 0, 0);
    target.globalAlpha = 1;
    target.globalCompositeOperation = 'source-over';
    target.imageSmoothingEnabled = true;
    target.drawImage(glCanvas as CanvasImageSource, 0, 0, widthCss, heightCss);
    target.restore();

    angioRenderedOnce = true;
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      kVp: Math.round(skull.exposure.kVp * 10) / 10,
      mA: Math.round(skull.exposure.mA * 100) / 100,
      meanTransmission: skull.exposure.meanTransmission,
      gpuMs: t1 - t0,
      capsuleCount: packed.count,
      skullCacheHit: skull.cacheHit,
    };
  } catch {
    return null;
  }
}

/** Dispose Pass-2/Pass-3 GPU resources cleanly. Safe to call repeatedly. */
export function disposeGpuAngio(): void {
  const st = angioState;
  angioState = null;
  angioRenderedOnce = false;
  angioInitFailed = false;
  if (!st) return;
  try {
    const gl = st.gl;
    if (!gl.isContextLost()) {
      if (st.vesselRt) {
        gl.deleteTexture(st.vesselRt.tex);
        gl.deleteFramebuffer(st.vesselRt.fbo);
      }
      gl.deleteTexture(st.grainTex);
      gl.deleteBuffer(st.quadVbo);
      gl.deleteBuffer(st.instVbo);
      gl.deleteVertexArray(st.capsuleVao);
      gl.deleteVertexArray(st.compVao);
      gl.deleteProgram(st.capsuleProg.p);
      gl.deleteProgram(st.compProg.p);
    }
  } catch {
    /* ignore */
  }
}
