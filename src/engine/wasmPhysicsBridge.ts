/**
 * NeuroVIST v2 Rust/WASM Coupled Physics & Hemodynamics Bridge
 *
 * Loads and manages the compiled `crates/neurovist-physics` WebAssembly kernel (`< 1 ms/frame` @ 60 Hz):
 * - Coupled XPBD Cosserat Elastic Rods + Deformable Cerebral Arteries (siphon straightening, M1/M2 traction & snap-back)
 * - Ford (2005) 7-harmonic 72 BPM pulsatile O(N) Hagen-Poiseuille tree solver + diastolic retrograde reflux
 * - 2-layer parabolic TVD contrast transport + 3-phase Arterial/Capillary/Venous angiography
 * - Up to 3,072 Lagrangian RBC / Contrast / Micro-Emboli particles on live deformed centerlines
 *
 * Transparently mirrors all v2 outputs in pure TypeScript if WASM has not been initialized yet (e.g., synchronous unit tests).
 */

import type {
  ArterialDeformationState,
  ContrastInjectionState,
  DeviceId,
  FluidParticleBuffer,
  MicroCfdState,
  SimulationState,
  VascularGraph,
  Vec3,
  VesselNode,
  VesselTerritory,
  WallBulgeContact,
} from '../types/simulation';
import initWasm, {
  initSync,
  NeuroVistKernel,
  wasm_memory,
} from '../wasm/neurovist_physics/neurovist_physics';
import {
  clamp,
  computeNodeFlowFactors,
  evalFord2005Waveform,
  getGraphDescendants,
  stepHemodynamics,
  vec3Dist,
} from './hemodynamics';

export const TERRITORY_ORDER: VesselTerritory[] = [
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

const TERRITORY_TO_IDX: Record<VesselTerritory, number> = {
  aorta: 0,
  right_ica: 1,
  left_ica: 2,
  right_eca: 3,
  left_eca: 4,
  right_mca: 5,
  left_mca: 6,
  right_aca: 7,
  left_aca: 8,
  posterior: 9,
};

const DEVICE_ORDER: DeviceId[] = ['bgc', 'aspiration', 'microcatheter', 'microwire', 'stentriever'];
const PARTICLE_STRIDE = 6;
const MAX_TS_PARTICLES = 1800;
const MICRO_CFD_WAKE_COUNT = 512;
const MICRO_CFD_WAKE_STRIDE = 7;
const SOFIA_6F_R_ID_MM = 0.889;

let wasmReady = false;
let wasmInitPromise: Promise<boolean> | null = null;

/**
 * Initializes the Rust/WASM physics module once. Safe to call multiple times from React startup or tests.
 * Resolves `true` if WASM kernel is live, or `false` if falling back to the TS v2 mirror.
 */
export async function initPhysicsWasm(): Promise<boolean> {
  if (wasmReady) return true;
  if (wasmInitPromise) return wasmInitPromise;

  wasmInitPromise = (async () => {
    try {
      // Browser / Vite path: fetch bundled neurovist_physics_bg.wasm via import.meta.url
      if (typeof window !== 'undefined' && typeof fetch === 'function') {
        await initWasm();
        wasmReady = true;
        return true;
      }

      // Node / Vitest path: read compiled .wasm binary directly when running outside a browser
      const proc = (globalThis as unknown as { process?: { versions?: { node?: string } } }).process;
      if (proc?.versions?.node) {
        const fsModName = 'node:fs/promises';
        const fs = (await import(/* @vite-ignore */ fsModName)) as {
          readFile: (u: URL) => Promise<Uint8Array>;
        };
        const url = new URL('../wasm/neurovist_physics/neurovist_physics_bg.wasm', import.meta.url);
        const bytes = await fs.readFile(url);
        initSync({ module: bytes });
        wasmReady = true;
        return true;
      }

      await initWasm();
      wasmReady = true;
      return true;
    } catch {
      wasmReady = false;
      return false;
    }
  })();

  return wasmInitPromise;
}

/**
 * Synchronous status flag reporting whether the compiled Rust/WASM kernel is active.
 */
export function isPhysicsWasmReady(): boolean {
  return wasmReady;
}

/**
 * Classifies each VesselNode into one of 8 anatomical biomechanical tethering zones:
 * 0=Aorta/CCA, 1=Cervical ICA, 2=Petrous ICA (bony canal), 3=Cavernous Siphon,
 * 4=Supraclinoid ICA, 5=MCA M1, 6=MCA M2/M3, 7=ACA/Posterior.
 */
export function classifyVesselZone(node: VesselNode): number {
  const name = node.segmentName || '';
  if (node.territory === 'aorta' || /aorta|arch|cca|brachio|subclav/i.test(name)) return 0;
  if (/petrous/i.test(name)) return 2;
  if (/cavernous|siphon|genu/i.test(name)) return 3;
  if (/supraclinoid|terminus|ophthalmic|communicating|pcom/i.test(name)) return 4;
  if (/\bM1\b/i.test(name)) return 5;
  if (/\b(M2|M3|M4|insular|cortical)\b/i.test(name)) return 6;
  if (/cervical|vertebral|\bVA\b|eca/i.test(name)) return 1;

  // Fallback for real TopCoW scans whose segment labels may be concise (e.g. "R-ICA", "R-MCA")
  if (node.territory === 'right_ica' || node.territory === 'left_ica') {
    if (node.position.z < -58) return 1; // Cervical
    if (node.position.z < -40) return 2; // Petrous bony canal
    if (node.position.z < -12 || node.curvature > 0.045) return 3; // Cavernous siphon
    return 4; // Supraclinoid / Terminus
  }
  if (node.territory === 'right_mca' || node.territory === 'left_mca') {
    return node.radius >= 1.1 ? 5 : 6;
  }
  if (node.territory === 'right_eca' || node.territory === 'left_eca') return 1;
  return 7; // ACA / Basilar / PCA
}

/**
 * v9: Zone-dependent Holzapfel wall compliance & mobility parameters:
 * - Petrous ICA (zone 2, encased in temporal bone): near-rigid (compliance 0.06, mobility 0.02, cap 0.06 mm)
 * - Cavernous siphon (zone 3, dural sinus): moderate (compliance 0.42, mobility 0.35, cap 0.45 mm)
 * - CSF-suspended Supraclinoid/M1/M2/ACA (zones 4-7): compliant & mobile (compliance 0.88-0.92, cap 0.95 mm)
 */
export function getZoneWallBiomechanics(zone: number): {
  compliance: number;
  mobility: number;
  maxBulgeCapMm: number;
} {
  switch (zone) {
    case 2:
      return { compliance: 0.06, mobility: 0.02, maxBulgeCapMm: 0.06 };
    case 3:
      return { compliance: 0.42, mobility: 0.35, maxBulgeCapMm: 0.45 };
    case 0:
      return { compliance: 0.5, mobility: 0.25, maxBulgeCapMm: 0.55 };
    case 1:
      return { compliance: 0.65, mobility: 0.8, maxBulgeCapMm: 0.7 };
    case 4:
      return { compliance: 0.92, mobility: 0.9, maxBulgeCapMm: 0.95 };
    case 5:
      return { compliance: 0.92, mobility: 0.95, maxBulgeCapMm: 0.95 };
    case 6:
      return { compliance: 0.88, mobility: 1.0, maxBulgeCapMm: 0.95 };
    default:
      return { compliance: 0.88, mobility: 0.9, maxBulgeCapMm: 0.95 };
  }
}

/** v9: Raw wall-contact demand emitted by microwire J-tip or high-contact catheter outer bends */
export interface WallContactPushInput {
  deviceId: DeviceId;
  nodeId: string;
  position: Vec3;
  normal: Vec3;
  bulgeDemandMm: number;
  advanceSpeedMmPerSec: number;
  radiusMm: number;
  radiusOfInfluenceMm: number;
  allowLateralShift: boolean;
}

function mapClotPhenotypeCode(firmness: SimulationState['thrombus']['firmness']): number {
  if (firmness === 'soft') return 0;
  if (firmness === 'mixed') return 1;
  return 2;
}

function decodeAngioPhase(code: number): 'idle' | 'arterial' | 'capillary' | 'venous' {
  switch (code) {
    case 1:
      return 'arterial';
    case 2:
      return 'capillary';
    case 3:
      return 'venous';
    default:
      return 'idle';
  }
}

// ============================================================================
// Pure TypeScript Mirror (identical v2 biomechanics & particles when WASM is off)
// ============================================================================

interface TsMirrorSession {
  cardiacTime: number;
  n: number;
  restPos: Float32Array;
  pos: Float32Array;
  vel: Float32Array;
  wallStrain: Float32Array;
  parents: Int32Array;
  zones: Uint8Array;
  tetherK: Float64Array;
  restEdgeLen: Float64Array;
  bendTriplets: Array<[number, number, number, number, number, number]>; // a,b,c, lap0x,lap0y,lap0z
  particleCount: number;
  pEdge: Uint16Array;
  pT: Float32Array;
  pRho: Float32Array;
  pTheta: Float32Array;
  pKind: Uint8Array;
  pAge: Float32Array;
  pData: Float32Array;
  nonRootEdges: Uint16Array;
  rootChildren: Uint16Array;
  rngState: number;
  lastEmboliCount: number;
  // Tier 4 (#16) TS micro-CFD wake mirror
  wakeS: Float32Array;
  wakeR: Float32Array;
  wakeTh: Float32Array;
  wakeAge: Float32Array;
  wakeData: Float32Array;
}

function tsRand(s: TsMirrorSession): number {
  let x = s.rngState | 0;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  s.rngState = x;
  return ((x >>> 0) % 100000) / 100000;
}

function createTsMirror(graph: VascularGraph, nodeIndexMap: Map<string, number>): TsMirrorSession {
  const n = graph.orderedNodeIds.length;
  const restPos = new Float32Array(n * 3);
  const pos = new Float32Array(n * 3);
  const vel = new Float32Array(n * 3);
  const wallStrain = new Float32Array(n);
  const parents = new Int32Array(n);
  const zones = new Uint8Array(n);
  const tetherK = new Float64Array(n);
  const restEdgeLen = new Float64Array(n);

  const nonRoots: number[] = [];
  const rootCh: number[] = [];

  for (let i = 0; i < n; i++) {
    const node = graph.nodes[graph.orderedNodeIds[i]];
    restPos[i * 3] = node.position.x;
    restPos[i * 3 + 1] = node.position.y;
    restPos[i * 3 + 2] = node.position.z;
    pos[i * 3] = node.position.x;
    pos[i * 3 + 1] = node.position.y;
    pos[i * 3 + 2] = node.position.z;

    const pIdx = node.parentId ? (nodeIndexMap.get(node.parentId) ?? -1) : -1;
    parents[i] = pIdx;
    if (pIdx >= 0) {
      nonRoots.push(i);
      const pNode = graph.nodes[graph.orderedNodeIds[pIdx]];
      restEdgeLen[i] = Math.max(0.5, vec3Dist(pNode.position, node.position));
      if (!pNode.parentId) rootCh.push(i);
    } else {
      restEdgeLen[i] = 2.5;
    }

    const z = classifyVesselZone(node);
    zones[i] = z;
    const baseK =
      z === 2 ? 8000 : z === 3 ? 175 : z === 0 ? 120 : z === 4 ? 82 : z === 5 ? 46 : z === 6 ? 28 : z === 1 ? 40 : 54;
    tetherK[i] = baseK * (1 + 3 * (node.calcification ?? 0));
  }

  const bendTriplets: Array<[number, number, number, number, number, number]> = [];
  for (let i = 0; i < n; i++) {
    const a = parents[i];
    if (a < 0) continue;
    const node = graph.nodes[graph.orderedNodeIds[i]];
    if (node.childrenIds.length === 0) continue;
    let bestC = -1;
    let bestR = -1;
    for (const cid of node.childrenIds) {
      const ci = nodeIndexMap.get(cid);
      if (ci !== undefined) {
        const cr = graph.nodes[cid].radius;
        if (cr > bestR) {
          bestR = cr;
          bestC = ci;
        }
      }
    }
    if (bestC < 0) continue;
    const ax = restPos[a * 3], ay = restPos[a * 3 + 1], az = restPos[a * 3 + 2];
    const bx = restPos[i * 3], by = restPos[i * 3 + 1], bz = restPos[i * 3 + 2];
    const cx = restPos[bestC * 3], cy = restPos[bestC * 3 + 1], cz = restPos[bestC * 3 + 2];
    const lab = Math.max(0.5, Math.hypot(ax - bx, ay - by, az - bz));
    const lbc = Math.max(0.5, Math.hypot(cx - bx, cy - by, cz - bz));
    const lx = (ax - bx) / lab + (cx - bx) / lbc;
    const ly = (ay - by) / lab + (cy - by) / lbc;
    const lz = (az - bz) / lab + (cz - bz) / lbc;
    bendTriplets.push([a, i, bestC, lx, ly, lz]);
  }

  const nonRootEdges = Uint16Array.from(nonRoots);
  const rootChildren = Uint16Array.from(rootCh.length > 0 ? rootCh : nonRoots.slice(0, 1));
  const pCount = Math.min(1100, nonRootEdges.length > 0 ? MAX_TS_PARTICLES : 0);

  const session: TsMirrorSession = {
    cardiacTime: 0,
    n,
    restPos,
    pos,
    vel,
    wallStrain,
    parents,
    zones,
    tetherK,
    restEdgeLen,
    bendTriplets,
    particleCount: pCount,
    pEdge: new Uint16Array(MAX_TS_PARTICLES),
    pT: new Float32Array(MAX_TS_PARTICLES),
    pRho: new Float32Array(MAX_TS_PARTICLES),
    pTheta: new Float32Array(MAX_TS_PARTICLES),
    pKind: new Uint8Array(MAX_TS_PARTICLES),
    pAge: new Float32Array(MAX_TS_PARTICLES),
    pData: new Float32Array(MAX_TS_PARTICLES * PARTICLE_STRIDE),
    nonRootEdges,
    rootChildren,
    rngState: 0x13579bdf,
    lastEmboliCount: 0,
    wakeS: new Float32Array(MICRO_CFD_WAKE_COUNT),
    wakeR: new Float32Array(MICRO_CFD_WAKE_COUNT),
    wakeTh: new Float32Array(MICRO_CFD_WAKE_COUNT),
    wakeAge: new Float32Array(MICRO_CFD_WAKE_COUNT),
    wakeData: new Float32Array(MICRO_CFD_WAKE_COUNT * MICRO_CFD_WAKE_STRIDE),
  };

  for (let i = 0; i < MICRO_CFD_WAKE_COUNT; i++) {
    session.wakeS[i] = -5 + tsRand(session) * 12;
    session.wakeR[i] = 0.08 + Math.sqrt(tsRand(session)) * 0.84;
    session.wakeTh[i] = tsRand(session) * Math.PI * 2;
    session.wakeAge[i] = tsRand(session) * 1.2;
  }

  for (let i = 0; i < pCount; i++) {
    session.pEdge[i] = nonRootEdges[Math.floor(tsRand(session) * nonRootEdges.length)];
    session.pT[i] = tsRand(session);
    session.pRho[i] = Math.sqrt(tsRand(session)) * 0.88;
    session.pTheta[i] = tsRand(session) * Math.PI * 2;
    session.pKind[i] = 0;
    session.pAge[i] = tsRand(session) * 2.5;
  }

  packTsParticles(session, graph, null);
  return session;
}

function packTsParticles(
  s: TsMirrorSession,
  graph: VascularGraph,
  flowFactor: Record<string, number> | null
): void {
  const n = s.n;
  for (let i = 0; i < s.particleCount; i++) {
    const u = Math.min(s.pEdge[i], n - 1);
    const a = s.parents[u] >= 0 ? s.parents[u] : u;
    const t = s.pT[i];
    const ax = s.pos[a * 3], ay = s.pos[a * 3 + 1], az = s.pos[a * 3 + 2];
    const bx = s.pos[u * 3], by = s.pos[u * 3 + 1], bz = s.pos[u * 3 + 2];
    const cx = ax + (bx - ax) * t;
    const cy = ay + (by - ay) * t;
    const cz = az + (bz - az) * t;

    const tx = bx - ax, ty = by - ay, tz = bz - az;
    const tl = Math.hypot(tx, ty, tz) || 1;
    const ux = tx / tl, uy = ty / tl, uz = tz / tl;
    const refX = Math.abs(uy) < 0.88 ? 0 : 1;
    const refY = Math.abs(uy) < 0.88 ? -1 : 0;
    let nx = refY * uz - 0 * uy;
    let ny = 0 * ux - refX * uz;
    let nz = refX * uy - refY * ux;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    const bbx = uy * nz - uz * ny;
    const bby = uz * nx - ux * nz;
    const bbz = ux * ny - uy * nx;

    const node = graph.nodes[graph.orderedNodeIds[u]];
    const rad = s.pRho[i] * (node?.radius ?? 1.2) * 0.82;
    const th = s.pTheta[i];
    const c = Math.cos(th), sn = Math.sin(th);

    const base = i * PARTICLE_STRIDE;
    s.pData[base] = cx + (nx * c + bbx * sn) * rad;
    s.pData[base + 1] = cy + (ny * c + bby * sn) * rad;
    s.pData[base + 2] = cz + (nz * c + bbz * sn) * rad;
    s.pData[base + 3] = s.pKind[i];
    const f = flowFactor ? (flowFactor[graph.orderedNodeIds[u]] ?? 1) : 1;
    s.pData[base + 4] = s.pKind[i] === 2 ? 0.98 : s.pKind[i] === 1 ? clamp(1 - s.pAge[i] / 3.5, 0.2, 0.98) : clamp(0.28 + 0.52 * f, 0.15, 0.85);
    s.pData[base + 5] = f * 260;
  }
}

function stepTsMirror(
  s: TsMirrorSession,
  state: SimulationState,
  graph: VascularGraph,
  nodeIndexMap: Map<string, number>,
  dtSec: number,
  pullSpeedMmPerSec: number
): {
  deformation: ArterialDeformationState;
  particles: FluidParticleBuffer;
  contrast: ContrastInjectionState;
  microCfd: MicroCfdState;
  bevelAlign: number;
} {
  const dt = clamp(dtSec, 0.001, 0.05);
  s.cardiacTime += dt;
  const { phase, flowFactor: cardiacFlow } = evalFord2005Waveform(s.cardiacTime, 72);

  // 1. Compute catheter straightening EI per node (SOFIA 6F >> Phenom 21 >> Synchro-2)
  const eiPerNode = new Float64Array(s.n);
  const eiTable: Record<DeviceId, number> = {
    bgc: 1.6e-3,
    aspiration: 3.4e-4,
    microcatheter: 1.8e-5,
    microwire: 1.2e-6,
    stentriever: 1.5e-5,
  };
  for (const id of DEVICE_ORDER) {
    const dev = state.coaxial.devices[id];
    if (!dev || !dev.inserted || dev.pathNodeIds.length < 2) continue;
    const ei = eiTable[id];
    for (let k = 0; k < dev.pathNodeIds.length; k++) {
      const idx = nodeIndexMap.get(dev.pathNodeIds[k]);
      if (idx !== undefined) {
        const distFromTipFrac = clamp((dev.pathNodeIds.length - 1 - k) / 4, 0.25, 1.0);
        eiPerNode[idx] += ei * distFromTipFrac;
      }
    }
  }

  // 2. Compute stentriever / clot retrieval traction force vector on M1/M2
  const retrieving = state.thrombus.status === 'retrieving' && Math.abs(pullSpeedMmPerSec) > 0.3;
  const anchorIdx = nodeIndexMap.get(state.thrombus.currentNodeId) ?? nodeIndexMap.get(state.thrombus.anchorNodeId) ?? -1;
  const firmMult =
    state.thrombus.firmness === 'firm_calcified' ? 1.65 : state.thrombus.firmness === 'mixed' ? 1.35 : 0.92;
  const tractionN = retrieving ? clamp(firmMult * (0.72 + Math.abs(pullSpeedMmPerSec) * 0.042), 0.65, 2.55) : 0;

  // 3. Substepped deformable artery XPBD update (in mm, matching Rust equilibrium & ~0.15s recoil)
  const nSub = 4;
  const h = dt / nSub;
  const h2 = h * h;
  const mNode = 0.012; // kg

  for (let sub = 0; sub < nSub; sub++) {
    for (let i = 0; i < s.n; i++) {
      if (s.parents[i] < 0) continue;
      const omega0 = Math.sqrt(s.tetherK[i] / mNode);
      const damp = Math.exp(-2.9 * omega0 * h);
      s.vel[i * 3] *= damp;
      s.vel[i * 3 + 1] *= damp;
      s.vel[i * 3 + 2] *= damp;
      s.pos[i * 3] += s.vel[i * 3] * h;
      s.pos[i * 3 + 1] += s.vel[i * 3 + 1] * h;
      s.pos[i * 3 + 2] += s.vel[i * 3 + 2] * h;
    }

    // Apply clot traction load
    if (retrieving && tractionN > 0 && anchorIdx >= 0) {
      const pIdx = s.parents[anchorIdx];
      let px = 0, py = 0, pz = -1;
      if (pIdx >= 0) {
        const dx = s.restPos[pIdx * 3] - s.restPos[anchorIdx * 3];
        const dy = s.restPos[pIdx * 3 + 1] - s.restPos[anchorIdx * 3 + 1];
        const dz = s.restPos[pIdx * 3 + 2] - s.restPos[anchorIdx * 3 + 2];
        const dl = Math.hypot(dx, dy, dz) || 1;
        px = dx / dl; py = dy / dl; pz = dz / dl;
      }
      const axSign = s.restPos[anchorIdx * 3] >= 0 ? -1 : 1;
      const dx = px * 0.72 + axSign * 0.22;
      const dy = py * 0.72;
      const dz = pz * 0.72 - 0.22;
      const dl = Math.hypot(dx, dy, dz) || 1;
      const fx = (dx / dl) * tractionN;
      const fy = (dy / dl) * tractionN;
      const fz = (dz / dl) * tractionN;

      const targets: Array<[number, number]> = [[anchorIdx, 0.36]];
      if (pIdx >= 0) {
        targets.push([pIdx, 0.24]);
        if (s.parents[pIdx] >= 0) targets.push([s.parents[pIdx], 0.14]);
      }
      const ch = graph.nodes[graph.orderedNodeIds[anchorIdx]]?.childrenIds ?? [];
      if (ch.length > 0) {
        const c1 = nodeIndexMap.get(ch[0]);
        if (c1 !== undefined) targets.push([c1, 0.22]);
      }
      for (const [ti, w] of targets) {
        if (s.parents[ti] < 0) continue;
        // Convert N / kg * s^2 (m) -> mm (* 1000)
        const scaleMm = (w / mNode) * h2 * 1000;
        s.pos[ti * 3] += fx * scaleMm;
        s.pos[ti * 3 + 1] += fy * scaleMm;
        s.pos[ti * 3 + 2] += fz * scaleMm;
      }
    }

    // Apply coupled catheter straightening force at curved bends (in mm)
    for (let t = 0; t < s.bendTriplets.length; t++) {
      const [a, b, c, lap0x, lap0y, lap0z] = s.bendTriplets[t];
      const eiCat = eiPerNode[b];
      if (eiCat < 1e-7 || s.parents[b] < 0) continue;
      const ax = s.pos[a * 3], ay = s.pos[a * 3 + 1], az = s.pos[a * 3 + 2];
      const bx = s.pos[b * 3], by = s.pos[b * 3 + 1], bz = s.pos[b * 3 + 2];
      const cx = s.pos[c * 3], cy = s.pos[c * 3 + 1], cz = s.pos[c * 3 + 2];
      const lab = Math.max(0.5, Math.hypot(ax - bx, ay - by, az - bz));
      const lbc = Math.max(0.5, Math.hypot(cx - bx, cy - by, cz - bz));
      const lx = (ax - bx) / lab + (cx - bx) / lbc;
      const ly = (ay - by) / lab + (cy - by) / lbc;
      const lz = (az - bz) / lab + (cz - bz) / lbc;
      // Straightening force proportional to EI_cat * live_curvature, clamped gently against rest curvature
      const eiV = 8.0e-6;
      const targetScale = eiV / (eiV + eiCat);
      const errX = lx - lap0x * targetScale;
      const errY = ly - lap0y * targetScale;
      const errZ = lz - lap0z * targetScale;
      const gain = clamp((eiCat / (eiCat + 8.5e-5)) * 0.42, 0, 0.42);
      s.pos[b * 3] += errX * gain;
      s.pos[b * 3 + 1] += errY * gain;
      s.pos[b * 3 + 2] += errZ * gain;
    }

    // Tether spring projection + velocity update
    for (let i = 0; i < s.n; i++) {
      if (s.parents[i] < 0) continue;
      const prevX = s.pos[i * 3] - s.vel[i * 3] * h;
      const prevY = s.pos[i * 3 + 1] - s.vel[i * 3 + 1] * h;
      const prevZ = s.pos[i * 3 + 2] - s.vel[i * 3 + 2] * h;
      const dx = s.pos[i * 3] - s.restPos[i * 3];
      const dy = s.pos[i * 3 + 1] - s.restPos[i * 3 + 1];
      const dz = s.pos[i * 3 + 2] - s.restPos[i * 3 + 2];
      const dLenMm = Math.hypot(dx, dy, dz);
      const ratio = dLenMm / 4.5;
      const kEff = s.tetherK[i] * (1 + ratio * ratio);
      const alpha = 1 / (kEff * h2);
      const wm = 1 / mNode;
      const proj = wm / (wm + alpha);
      s.pos[i * 3] -= dx * proj;
      s.pos[i * 3 + 1] -= dy * proj;
      s.pos[i * 3 + 2] -= dz * proj;

      const ndx = s.pos[i * 3] - s.restPos[i * 3];
      const ndy = s.pos[i * 3 + 1] - s.restPos[i * 3 + 1];
      const ndz = s.pos[i * 3 + 2] - s.restPos[i * 3 + 2];
      const ndLen = Math.hypot(ndx, ndy, ndz);
      if (ndLen > 12) {
        const sc = 12 / ndLen;
        s.pos[i * 3] = s.restPos[i * 3] + ndx * sc;
        s.pos[i * 3 + 1] = s.restPos[i * 3 + 1] + ndy * sc;
        s.pos[i * 3 + 2] = s.restPos[i * 3 + 2] + ndz * sc;
      }

      s.vel[i * 3] = (s.pos[i * 3] - prevX) / h;
      s.vel[i * 3 + 1] = (s.pos[i * 3 + 1] - prevY) / h;
      s.vel[i * 3 + 2] = (s.pos[i * 3 + 2] - prevZ) / h;
    }
  }

  let maxShiftMm = 0;
  let straighteningMm = 0;
  for (let i = 0; i < s.n; i++) {
    const dMm = Math.hypot(
      s.pos[i * 3] - s.restPos[i * 3],
      s.pos[i * 3 + 1] - s.restPos[i * 3 + 1],
      s.pos[i * 3 + 2] - s.restPos[i * 3 + 2]
    );
    if (dMm > maxShiftMm) maxShiftMm = dMm;
    if ((s.zones[i] === 1 || s.zones[i] === 3 || s.zones[i] === 4) && dMm > straighteningMm) {
      straighteningMm = dMm;
    }
    s.wallStrain[i] = clamp(dMm / 6.5, 0, 1);
  }

  // Tier 1: Mirror Active Push-and-Fluff local radial hoop wall strain (+18%) in TS fallback
  const radialBoost = state.coaxial.stentPushFluff
    ? clamp(state.coaxial.stentRadialBoost ?? 1.35, 1.0, 1.6)
    : 1.0;
  if (
    state.coaxial.stentrieverDeployed > 0.5 &&
    radialBoost > 1.05 &&
    state.thrombus.status !== 'extracted'
  ) {
    const fluffFrac = clamp((radialBoost - 1.0) / 0.35, 0, 1.2);
    const clotIds =
      state.thrombus.coveredNodeIds.length > 0
        ? state.thrombus.coveredNodeIds
        : [state.thrombus.anchorNodeId];
    for (const cid of clotIds) {
      const idx = nodeIndexMap.get(cid);
      if (idx !== undefined) {
        s.wallStrain[idx] = clamp(
          s.wallStrain[idx] * (1 + 0.18 * fluffFrac) + 0.16 * fluffFrac,
          0,
          1
        );
      }
    }
  }

  // 4. Step TS v2 hemodynamics (2-layer contrast + reflux + 3-phase arterial/capillary/venous)
  const nextContrast = stepHemodynamics(state.contrast, graph, state.coaxial, state.thrombus, dt);

  // 5. Advect TS particles along live deformed vessels
  if (state.thrombus.distalEmboliNodeIds.length > s.lastEmboliCount) {
    for (let k = s.lastEmboliCount; k < state.thrombus.distalEmboliNodeIds.length; k++) {
      const eIdx = nodeIndexMap.get(state.thrombus.distalEmboliNodeIds[k]);
      if (eIdx !== undefined) {
        for (let m = 0; m < 8; m++) {
          const slot = s.particleCount < MAX_TS_PARTICLES ? s.particleCount++ : Math.floor(tsRand(s) * MAX_TS_PARTICLES);
          s.pEdge[slot] = eIdx;
          s.pT[slot] = 0.2 + tsRand(s) * 0.6;
          s.pRho[slot] = tsRand(s) * 0.4;
          s.pKind[slot] = 2;
          s.pAge[slot] = 0;
        }
      }
    }
  }
  s.lastEmboliCount = state.thrombus.distalEmboliNodeIds.length;

  if (nextContrast.injecting && s.nonRootEdges.length > 0) {
    const srcDev = state.coaxial.devices[nextContrast.sourceDevice];
    const injIdx = srcDev ? (nodeIndexMap.get(srcDev.tipNodeId) ?? s.nonRootEdges[0]) : s.nonRootEdges[0];
    const spawnCount = clamp(Math.round(nextContrast.rateMlPerSec * 14 * dt), 3, 24);
    for (let k = 0; k < spawnCount; k++) {
      const slot = s.particleCount < MAX_TS_PARTICLES ? s.particleCount++ : Math.floor(tsRand(s) * MAX_TS_PARTICLES);
      if (s.pKind[slot] === 2) continue;
      s.pEdge[slot] = injIdx;
      s.pT[slot] = 0.7 + tsRand(s) * 0.3;
      s.pRho[slot] = Math.sqrt(tsRand(s)) * 0.85;
      s.pKind[slot] = 1;
      s.pAge[slot] = 0;
    }
  }

  const aspActive = state.coaxial.aspirationPumpOn && state.coaxial.vacuumInHg < -10;
  const aspTipIdx = aspActive ? (nodeIndexMap.get(state.coaxial.devices.aspiration?.tipNodeId ?? '') ?? -1) : -1;
  const aspVacFrac = aspActive ? clamp((-state.coaxial.vacuumInHg - 10) / 18.5, 0.15, 1) : 0;

  for (let i = 0; i < s.particleCount; i++) {
    s.pAge[i] += dt;
    if (s.pKind[i] === 1 && s.pAge[i] > 3.5) {
      s.pKind[i] = 0;
      s.pAge[i] = 0;
      s.pEdge[i] = s.nonRootEdges[Math.floor(tsRand(s) * s.nonRootEdges.length)];
      s.pT[i] = tsRand(s);
      continue;
    }
    let u = s.pEdge[i];
    const nid = graph.orderedNodeIds[u];
    const f = nextContrast.nodeFlowFactor[nid] ?? 0.5;
    let uBarMm = 230 * f * cardiacFlow;
    if (aspActive && aspTipIdx >= 0 && (u === aspTipIdx || s.parents[u] === aspTipIdx)) {
      uBarMm = -240 * aspVacFrac;
    }
    const vp = 2 * uBarMm * (1 - s.pRho[i] * s.pRho[i]);
    let t = s.pT[i] + (vp * dt) / Math.max(0.8, s.restEdgeLen[u]);
    if (t < 0) {
      if (u === aspTipIdx) {
        u = s.rootChildren[Math.floor(tsRand(s) * s.rootChildren.length)];
        t = tsRand(s) * 0.25;
      } else if (s.parents[u] >= 0) {
        u = s.parents[u];
        t = 0.95;
      } else {
        t = 0.05;
      }
    } else if (t > 1) {
      const ch = graph.nodes[nid]?.childrenIds ?? [];
      if (ch.length > 0) {
        const pickId = ch[Math.floor(tsRand(s) * ch.length)];
        const ci = nodeIndexMap.get(pickId);
        if (ci !== undefined) {
          u = ci;
          t = t - 1;
        } else {
          t = 0.95;
        }
      } else if (s.pKind[i] === 2) {
        t = 0.95;
      } else {
        u = s.rootChildren[Math.floor(tsRand(s) * s.rootChildren.length)];
        t = tsRand(s) * 0.25;
      }
    }
    s.pEdge[i] = u;
    s.pT[i] = clamp(t, 0, 1);
  }

  packTsParticles(s, graph, nextContrast.nodeFlowFactor);

  // 6. Tier 4 (#16): Local 3D Clot-Face Micro-CFD Wake TS fallback mirror
  const asp = state.coaxial.devices.aspiration;
  const clotActiveTs =
    state.thrombus.status === 'occluding' ||
    state.thrombus.status === 'engaged' ||
    state.thrombus.status === 'retrieving';
  const tipToClotMm =
    clotActiveTs && asp?.inserted
      ? vec3Dist(asp.tipPosition, state.thrombus.currentPosition)
      : 99;
  const clotNodeTs =
    graph.nodes[state.thrombus.currentNodeId] ?? graph.nodes[state.thrombus.anchorNodeId];
  const tipNodeTs = asp?.inserted ? graph.nodes[asp.tipNodeId] : undefined;
  const curvSign = clotNodeTs && clotNodeTs.position.x < 0 ? 1 : -1;
  const curvOffsetDeg = clamp((tipNodeTs?.curvature ?? 0.04) * 140, 0, 20) * curvSign;
  const optimalDeg = (((58 + curvOffsetDeg) % 360) + 360) % 360;
  const bevelAlign = clamp(
    0.35 + 0.65 * (0.5 + 0.5 * Math.cos((((asp?.torqueDeg ?? 0) - optimalDeg) * Math.PI) / 180)),
    0.35,
    1.0
  );
  const dClamped = Math.max(0.25, tipToClotMm);
  const gapCapture = 1 / (1 + Math.pow(dClamped / 3.45, 3.4));
  const captureEfficiency = clotActiveTs && asp?.inserted ? clamp(gapCapture * bevelAlign, 0, 1) : 0;
  const gapOpen = clamp(dClamped / 3.5, 0.15, 1);
  const wallBypassFrac =
    clotActiveTs && asp?.inserted
      ? clamp((1 - bevelAlign) * (0.45 + 0.55 * gapOpen) + (1 - gapCapture) * 0.35, 0, 1)
      : 0;
  const deltaPPa = state.coaxial.aspirationPumpOn
    ? clamp(Math.abs(state.coaxial.vacuumInHg), 0, 29.5) * 3386.389
    : 0;
  const areaM2 = Math.PI * (SOFIA_6F_R_ID_MM * 1e-3) * (SOFIA_6F_R_ID_MM * 1e-3);
  const suctionForceN = clamp(deltaPPa * areaM2 * captureEfficiency, 0, 0.28);
  const vortexIntensity = clotActiveTs && asp?.inserted
    ? clamp(
        (state.coaxial.bgcBalloonInflated ? 0.07 : 0.28 + 0.18 * cardiacFlow) +
          (state.coaxial.aspirationPumpOn ? 0.26 * wallBypassFrac + 0.16 * captureEfficiency : 0),
        0,
        1
      )
    : 0;

  const microActive = clotActiveTs && Boolean(asp?.inserted) && tipToClotMm <= 22;
  let wakeDataOut: Float32Array;
  if (microActive && clotNodeTs) {
    const cx = state.thrombus.currentPosition.x;
    const cy = state.thrombus.currentPosition.y;
    const cz = state.thrombus.currentPosition.z;
    let tx = cx - asp.tipPosition.x;
    let ty = cy - asp.tipPosition.y;
    let tz = cz - asp.tipPosition.z;
    const tl = Math.hypot(tx, ty, tz);
    if (tl > 0.35) {
      tx /= tl; ty /= tl; tz /= tl;
    } else {
      tx = clotNodeTs.tangent.x; ty = clotNodeTs.tangent.y; tz = clotNodeTs.tangent.z;
    }
    const rUpX = Math.abs(ty) < 0.88 ? 0 : 1;
    const rUpY = Math.abs(ty) < 0.88 ? 1 : 0;
    let ux = rUpY * tz;
    let uy = -rUpX * tz;
    let uz = rUpX * ty - rUpY * tx;
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;
    const vx = ty * uz - tz * uy;
    const vy = tz * ux - tx * uz;
    const vz = tx * uy - ty * ux;

    const spanGap = clamp(tipToClotMm, 0.35, 11.5);
    const ox = cx - tx * spanGap;
    const oy = cy - ty * spanGap;
    const oz = cz - tz * spanGap;
    const lumR = clamp(clotNodeTs.radius, 1.05, 3.0);
    const sMin = -5.5;
    const sClot = Math.max(1.2, spanGap);
    const sSpan = Math.max(4.0, sClot - sMin);
    const qVac = state.coaxial.aspirationPumpOn
      ? clamp(Math.abs(state.coaxial.vacuumInHg) / 28, 0, 1.15) * 4750
      : 0;
    const rId2 = SOFIA_6F_R_ID_MM * SOFIA_6F_R_ID_MM;

    for (let i = 0; i < MICRO_CFD_WAKE_COUNT; i++) {
      let sPos = s.wakeS[i];
      let rn = s.wakeR[i];
      let th = s.wakeTh[i];
      let ag = s.wakeAge[i] + dt;
      if (sPos < sMin || sPos > sClot + 0.25 || ag > 1.35) {
        sPos = sMin + tsRand(s) * sSpan;
        rn = 0.08 + Math.sqrt(tsRand(s)) * 0.84;
        th = tsRand(s) * Math.PI * 2;
        ag = tsRand(s) * 0.3;
      }
      const rMm = rn * lumR;
      const pu = rMm * Math.cos(th);
      const pv = rMm * Math.sin(th);
      let vs = (state.coaxial.bgcBalloonInflated ? 18 : 110 * cardiacFlow) * (1 - rn * rn) * clamp((sClot - sPos) / 2.2, 0, 1);
      let vu = 0;
      let vv = 0;
      if (qVac > 1) {
        const d2 = sPos * sPos + pu * pu + pv * pv;
        const dl = Math.max(0.18, Math.sqrt(d2));
        const vm = Math.min(520, qVac / (2 * Math.PI * (d2 + rId2)));
        vs += (-sPos / dl) * vm;
        vu += (-pu / dl) * vm;
        vv += (-pv / dl) * vm;
      }
      sPos += vs * dt;
      const npu = pu + vu * dt;
      const npv = pv + vv * dt;
      const nr = Math.min(lumR * 0.94, Math.hypot(npu, npv));
      const nth = Math.atan2(npv, npu);
      if ((qVac > 1 && Math.abs(sPos) < 0.55 && nr < SOFIA_6F_R_ID_MM) || sPos < sMin || sPos > sClot + 0.1) {
        sPos = sMin + (0.35 + 0.63 * tsRand(s)) * sSpan;
        rn = 0.1 + Math.sqrt(tsRand(s)) * 0.82;
        th = tsRand(s) * Math.PI * 2;
        ag = 0;
      } else {
        rn = clamp(nr / lumR, 0.04, 0.94);
        th = nth;
      }
      s.wakeS[i] = sPos;
      s.wakeR[i] = rn;
      s.wakeTh[i] = th;
      s.wakeAge[i] = ag;

      const rr = rn * lumR;
      const cTh = Math.cos(th);
      const sTh = Math.sin(th);
      const base = i * MICRO_CFD_WAKE_STRIDE;
      s.wakeData[base] = ox + tx * sPos + ux * rr * cTh + vx * rr * sTh;
      s.wakeData[base + 1] = oy + ty * sPos + uy * rr * cTh + vy * rr * sTh;
      s.wakeData[base + 2] = oz + tz * sPos + uz * rr * cTh + vz * rr * sTh;
      const wvx = tx * vs + ux * vu + vx * vv;
      const wvy = ty * vs + uy * vu + vy * vv;
      const wvz = tz * vs + uz * vu + vz * vv;
      s.wakeData[base + 3] = wvx;
      s.wakeData[base + 4] = wvy;
      s.wakeData[base + 5] = wvz;
      s.wakeData[base + 6] = clamp(Math.hypot(wvx, wvy, wvz) / 380, 0, 1);
    }
    wakeDataOut = s.wakeData.slice();
  } else {
    wakeDataOut = new Float32Array(0);
  }

  return {
    deformation: {
      positions: s.pos.slice(),
      wallStrain: s.wallStrain.slice(),
      maxShiftMm,
      straighteningMm,
      cardiacPhase: phase,
      cardiacFlowFactor: cardiacFlow,
      wasmActive: false,
    },
    particles: {
      count: s.particleCount,
      data: s.pData.slice(0, s.particleCount * PARTICLE_STRIDE),
    },
    contrast: nextContrast,
    microCfd: {
      active: microActive,
      tipToClotMm,
      captureEfficiency,
      suctionForceN,
      wallBypassFrac,
      vortexIntensity,
      wakeCount: microActive ? MICRO_CFD_WAKE_COUNT : 0,
      wakeData: wakeDataOut,
    },
    bevelAlign,
  };
}

// ============================================================================
// Session Manager (WASM Kernel + TS Mirror)
// ============================================================================

interface PhysicsSession {
  key: string;
  nodeIndexMap: Map<string, number>;
  wasmKernel: NeuroVistKernel | null;
  tsMirror: TsMirrorSession;
  /** v9: Persistent smooth viscoelastic lateral shift from wire J-tip / catheter wall push (N*3 mm) */
  contactDispMm: Float32Array;
  /** v9: Precomputed per-node zone mobility (0.02 Petrous .. 1.0 M2) */
  nodeMobility: Float32Array;
  /** v9: Precomputed per-node rest positions in LPS mm (N*3) */
  restPosMm: Float32Array;
  /** v9: Temporally smoothed wall-bulge contacts (tau ~= 0.16s recoil) */
  smoothedContacts: Map<DeviceId, WallBulgeContact>;
}

const sessions = new Map<string, PhysicsSession>();

function getOrCreateSession(
  graph: VascularGraph,
  clotFirmness: SimulationState['thrombus']['firmness'],
  clotLengthMm: number
): PhysicsSession {
  const n = graph.orderedNodeIds.length;
  const key = `${graph.id}:${n}`;
  let sess = sessions.get(key);

  if (sess) {
    // Upgrade session to WASM seamlessly if WASM finished initializing after initial state creation!
    if (wasmReady && !sess.wasmKernel) {
      sess.wasmKernel = buildWasmKernel(graph, sess.nodeIndexMap, clotFirmness, clotLengthMm);
    }
    return sess;
  }

  const nodeIndexMap = new Map<string, number>();
  const nodeMobility = new Float32Array(n);
  const restPosMm = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const id = graph.orderedNodeIds[i];
    nodeIndexMap.set(id, i);
    const node = graph.nodes[id];
    const z = classifyVesselZone(node);
    const calcStiff = 1 / (1 + 2.2 * (node.calcification ?? 0));
    nodeMobility[i] = getZoneWallBiomechanics(z).mobility * calcStiff;
    restPosMm[i * 3] = node.position.x;
    restPosMm[i * 3 + 1] = node.position.y;
    restPosMm[i * 3 + 2] = node.position.z;
  }

  const tsMirror = createTsMirror(graph, nodeIndexMap);
  const wasmKernel = wasmReady
    ? buildWasmKernel(graph, nodeIndexMap, clotFirmness, clotLengthMm)
    : null;

  sess = {
    key,
    nodeIndexMap,
    wasmKernel,
    tsMirror,
    contactDispMm: new Float32Array(n * 3),
    nodeMobility,
    restPosMm,
    smoothedContacts: new Map<DeviceId, WallBulgeContact>(),
  };
  // Keep memory bounded (max 4 cached sessions)
  if (sessions.size >= 4) {
    const oldestKey = sessions.keys().next().value;
    if (oldestKey) {
      const old = sessions.get(oldestKey);
      old?.wasmKernel?.free();
      sessions.delete(oldestKey);
    }
  }
  sessions.set(key, sess);
  return sess;
}

function buildWasmKernel(
  graph: VascularGraph,
  nodeIndexMap: Map<string, number>,
  clotFirmness: SimulationState['thrombus']['firmness'],
  clotLengthMm: number
): NeuroVistKernel | null {
  try {
    const n = graph.orderedNodeIds.length;
    const positionsMm = new Float32Array(n * 3);
    const radiiMm = new Float32Array(n);
    const parents = new Int32Array(n);
    const zones = new Uint8Array(n);
    const calcifications = new Float32Array(n);
    const territories = new Uint8Array(n);
    const isTarget = new Uint8Array(n);

    for (let i = 0; i < n; i++) {
      const node = graph.nodes[graph.orderedNodeIds[i]];
      positionsMm[i * 3] = node.position.x;
      positionsMm[i * 3 + 1] = node.position.y;
      positionsMm[i * 3 + 2] = node.position.z;
      radiiMm[i] = node.radius;
      parents[i] = node.parentId ? (nodeIndexMap.get(node.parentId) ?? -1) : -1;
      zones[i] = classifyVesselZone(node);
      calcifications[i] = node.calcification ?? 0;
      territories[i] = TERRITORY_TO_IDX[node.territory] ?? 9;
      isTarget[i] = node.isTargetTerritory ? 1 : 0;
    }

    return new NeuroVistKernel(
      positionsMm,
      radiiMm,
      parents,
      zones,
      calcifications,
      territories,
      isTarget,
      mapClotPhenotypeCode(clotFirmness),
      clotLengthMm
    );
  } catch {
    return null;
  }
}

/**
 * v9: Evolves localized Holzapfel directional wall tenting/bulging (`wallContacts`) and coupled
 * whole-segment lateral vessel shift (`contactDispMm`, Gaussian falloff sigma = 10.5 mm weighted by
 * zone mobility) with smooth viscoelastic rise & recoil (`tau = 0.16 s`).
 */
function applyCoupledWallContactsAndLateralShift(
  sess: PhysicsSession,
  graph: VascularGraph,
  positions: Float32Array,
  wallStrain: Float32Array,
  pushInputs: WallContactPushInput[] | undefined,
  dtSec: number,
  baseMaxShiftMm: number
): {
  wallContacts: WallBulgeContact[];
  maxWallBulgeMm: number;
  maxShiftMm: number;
} {
  const dt = clamp(dtSec, 0.001, 0.05);
  const tau = 0.16;
  const alpha = 1 - Math.exp(-dt / tau);
  const n = graph.orderedNodeIds.length;

  const seenDevices = new Set<DeviceId>();
  const activeShiftSources: Array<{
    cx: number;
    cy: number;
    cz: number;
    fx: number;
    fy: number;
    fz: number;
    territory: VesselTerritory;
    sideX: number;
  }> = [];

  if (pushInputs && pushInputs.length > 0) {
    for (let k = 0; k < pushInputs.length; k++) {
      const inp = pushInputs[k];
      const node = graph.nodes[inp.nodeId];
      if (!node) continue;

      const zone = classifyVesselZone(node);
      const bio = getZoneWallBiomechanics(zone);
      const calcStiff = 1 / (1 + 2.2 * (node.calcification ?? 0));
      const maxBulge = Math.min(bio.maxBulgeCapMm, 0.42 * Math.max(0.4, inp.radiusMm)) * calcStiff;

      const pushGain =
        inp.advanceSpeedMmPerSec > 0.5
          ? 1 + clamp(inp.advanceSpeedMmPerSec / 14, 0, 1.2) * 0.75
          : inp.advanceSpeedMmPerSec < -0.5
            ? 0.22
            : 1.0;

      const targetBulgeMm =
        inp.bulgeDemandMm > 0.015
          ? maxBulge * (1 - Math.exp(-1.75 * inp.bulgeDemandMm * pushGain * bio.compliance))
          : 0;

      const nLen = Math.hypot(inp.normal.x, inp.normal.y, inp.normal.z) || 1;
      const nx = inp.normal.x / nLen;
      const ny = inp.normal.y / nLen;
      const nz = inp.normal.z / nLen;

      if (targetBulgeMm > 0.008) {
        seenDevices.add(inp.deviceId);
        const prev = sess.smoothedContacts.get(inp.deviceId);
        if (prev) {
          const nextBulge = prev.bulgeMm + (targetBulgeMm - prev.bulgeMm) * alpha;
          // Smoothly rotate normal and slide contact position along vessel
          const nBlend = clamp(alpha * 1.45, 0.15, 0.85);
          let rnx = prev.normal.x + (nx - prev.normal.x) * nBlend;
          let rny = prev.normal.y + (ny - prev.normal.y) * nBlend;
          let rnz = prev.normal.z + (nz - prev.normal.z) * nBlend;
          const rnl = Math.hypot(rnx, rny, rnz) || 1;
          rnx /= rnl;
          rny /= rnl;
          rnz /= rnl;

          sess.smoothedContacts.set(inp.deviceId, {
            position: {
              x: prev.position.x + (inp.position.x - prev.position.x) * nBlend,
              y: prev.position.y + (inp.position.y - prev.position.y) * nBlend,
              z: prev.position.z + (inp.position.z - prev.position.z) * nBlend,
            },
            normal: { x: rnx, y: rny, z: rnz },
            bulgeMm: nextBulge,
            radiusOfInfluenceMm: inp.radiusOfInfluenceMm,
            strain: clamp(nextBulge / Math.max(0.22, maxBulge * 0.92), 0, 1),
            nodeId: inp.nodeId,
            deviceId: inp.deviceId,
          });
        } else {
          const initBulge = targetBulgeMm * Math.min(1, alpha * 1.35);
          sess.smoothedContacts.set(inp.deviceId, {
            position: { ...inp.position },
            normal: { x: nx, y: ny, z: nz },
            bulgeMm: initBulge,
            radiusOfInfluenceMm: inp.radiusOfInfluenceMm,
            strain: clamp(initBulge / Math.max(0.22, maxBulge * 0.92), 0, 1),
            nodeId: inp.nodeId,
            deviceId: inp.deviceId,
          });
        }

        // Queue coupled whole-segment lateral arterial push when device pushes strongly into mobile wall
        if (inp.allowLateralShift && inp.bulgeDemandMm > 0.02) {
          const shiftPushGain = 1.25 + clamp(Math.max(0, inp.advanceSpeedMmPerSec) / 12, 0, 1.4) * 0.95;
          const pushAmp = clamp(
            inp.bulgeDemandMm * shiftPushGain * bio.mobility * calcStiff,
            0,
            2.35
          );
          if (pushAmp > 0.01) {
            activeShiftSources.push({
              cx: inp.position.x,
              cy: inp.position.y,
              cz: inp.position.z,
              fx: nx * pushAmp,
              fy: ny * pushAmp,
              fz: nz * pushAmp,
              territory: node.territory,
              sideX: node.position.x,
            });
          }
        }
      }
    }
  }

  // Smooth elastic recoil for any contacts no longer being pushed
  for (const [devId, prev] of sess.smoothedContacts.entries()) {
    if (seenDevices.has(devId)) continue;
    const decayed = prev.bulgeMm * (1 - alpha);
    if (decayed < 0.008) {
      sess.smoothedContacts.delete(devId);
    } else {
      sess.smoothedContacts.set(devId, {
        ...prev,
        bulgeMm: decayed,
        strain: prev.strain * (1 - alpha),
      });
    }
  }

  // Evolve whole-segment lateral vessel shift with Gaussian spatial falloff (sigma = 10.5 mm)
  const disp = sess.contactDispMm;
  const invTwoSigma2 = 1 / (2 * 10.5 * 10.5);
  const hasSources = activeShiftSources.length > 0;
  let anyDispNonZero = false;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let tx = 0;
    let ty = 0;
    let tz = 0;
    const mob = sess.nodeMobility[i];

    if (hasSources && mob > 0.005) {
      const px = positions[i3];
      const py = positions[i3 + 1];
      const pz = positions[i3 + 2];
      for (let s = 0; s < activeShiftSources.length; s++) {
        const src = activeShiftSources[s];
        const dx = px - src.cx;
        const dy = py - src.cy;
        const dz = pz - src.cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 28 * 28) continue;
        // Avoid pushing contralateral hemisphere vessels across midline
        if (src.sideX * sess.restPosMm[i3] < -25) continue;
        const w = Math.exp(-d2 * invTwoSigma2) * mob;
        tx += src.fx * w;
        ty += src.fy * w;
        tz += src.fz * w;
      }
    }

    const nx = disp[i3] + (tx - disp[i3]) * alpha;
    const ny = disp[i3 + 1] + (ty - disp[i3 + 1]) * alpha;
    const nz = disp[i3 + 2] + (tz - disp[i3 + 2]) * alpha;

    if (Math.abs(nx) + Math.abs(ny) + Math.abs(nz) < 1e-4) {
      disp[i3] = 0;
      disp[i3 + 1] = 0;
      disp[i3 + 2] = 0;
    } else {
      disp[i3] = nx;
      disp[i3 + 1] = ny;
      disp[i3 + 2] = nz;
      anyDispNonZero = true;
    }
  }

  let maxShiftMm = baseMaxShiftMm;
  if (anyDispNonZero) {
    maxShiftMm = 0;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      let px = positions[i3] + disp[i3];
      let py = positions[i3 + 1] + disp[i3 + 1];
      let pz = positions[i3 + 2] + disp[i3 + 2];
      const rx = sess.restPosMm[i3];
      const ry = sess.restPosMm[i3 + 1];
      const rz = sess.restPosMm[i3 + 2];
      const dx = px - rx;
      const dy = py - ry;
      const dz = pz - rz;
      const dLen = Math.hypot(dx, dy, dz);
      if (dLen > 12) {
        const sc = 12 / dLen;
        px = rx + dx * sc;
        py = ry + dy * sc;
        pz = rz + dz * sc;
      }
      positions[i3] = px;
      positions[i3 + 1] = py;
      positions[i3 + 2] = pz;
      const clampedLen = Math.min(12, dLen);
      if (clampedLen > maxShiftMm) maxShiftMm = clampedLen;
      const dispStrain = clamp(clampedLen / 6.5, 0, 1);
      if (dispStrain > wallStrain[i]) wallStrain[i] = dispStrain;
    }
  }

  // Finalize immutable WallBulgeContact array aligned with the exact shifted positions
  const wallContacts: WallBulgeContact[] = [];
  let maxWallBulgeMm = 0;
  for (const c of sess.smoothedContacts.values()) {
    const idx = sess.nodeIndexMap.get(c.nodeId);
    const shiftedPos =
      idx !== undefined
        ? {
            x: c.position.x + disp[idx * 3],
            y: c.position.y + disp[idx * 3 + 1],
            z: c.position.z + disp[idx * 3 + 2],
          }
        : { ...c.position };

    if (idx !== undefined) {
      const tentStrain = clamp(c.strain * 0.85, 0, 1);
      if (tentStrain > wallStrain[idx]) wallStrain[idx] = tentStrain;
    }
    if (c.bulgeMm > maxWallBulgeMm) maxWallBulgeMm = c.bulgeMm;
    wallContacts.push({
      ...c,
      position: shiftedPos,
      normal: { ...c.normal },
    });
  }

  return { wallContacts, maxWallBulgeMm, maxShiftMm };
}

/**
 * Resets cached WASM & TS deformation/hemodynamic session state (called when resetting or switching cases).
 */
export function resetPhysicsSession(graphId?: string): void {
  if (!graphId) {
    for (const s of sessions.values()) {
      s.wasmKernel?.free();
    }
    sessions.clear();
    return;
  }
  for (const [k, s] of sessions.entries()) {
    if (k.startsWith(`${graphId}:`)) {
      s.wasmKernel?.free();
      sessions.delete(k);
    }
  }
}

/**
 * Builds clean initial `deformation` and `particles` buffers aligned with `graph.orderedNodeIds` for Frame 1.
 */
export function createInitialDeformationAndParticles(
  graph: VascularGraph,
  clotFirmness: SimulationState['thrombus']['firmness'] = 'mixed',
  clotLengthMm = 14
): {
  deformation: ArterialDeformationState;
  particles: FluidParticleBuffer;
  microCfd: MicroCfdState;
} {
  resetPhysicsSession(graph.id);
  const sess = getOrCreateSession(graph, clotFirmness, clotLengthMm);
  const n = graph.orderedNodeIds.length;
  const emptyMicroCfd: MicroCfdState = {
    active: false,
    tipToClotMm: 99,
    captureEfficiency: 0,
    suctionForceN: 0,
    wallBypassFrac: 0,
    vortexIntensity: 0,
    wakeCount: 0,
    wakeData: new Float32Array(0),
  };

  if (sess.wasmKernel) {
    const mem = (wasm_memory() as WebAssembly.Memory).buffer;
    const posView = new Float32Array(mem, sess.wasmKernel.vessel_positions_ptr(), n * 3);
    const strainView = new Float32Array(mem, sess.wasmKernel.wall_strain_ptr(), n);
    const pCount = sess.wasmKernel.particle_count();
    const pView = new Float32Array(mem, sess.wasmKernel.particles_ptr(), pCount * PARTICLE_STRIDE);

    return {
      deformation: {
        positions: posView.slice(),
        wallStrain: strainView.slice(),
        maxShiftMm: 0,
        straighteningMm: 0,
        cardiacPhase: 0,
        cardiacFlowFactor: 1,
        wasmActive: true,
        wallContacts: [],
        maxWallBulgeMm: 0,
      },
      particles: {
        count: pCount,
        data: pView.slice(),
      },
      microCfd: emptyMicroCfd,
    };
  }

  return {
    deformation: {
      positions: sess.tsMirror.pos.slice(),
      wallStrain: sess.tsMirror.wallStrain.slice(),
      maxShiftMm: 0,
      straighteningMm: 0,
      cardiacPhase: 0,
      cardiacFlowFactor: 1,
      wasmActive: false,
      wallContacts: [],
      maxWallBulgeMm: 0,
    },
    particles: {
      count: sess.tsMirror.particleCount,
      data: sess.tsMirror.pData.slice(0, sess.tsMirror.particleCount * PARTICLE_STRIDE),
    },
    microCfd: emptyMicroCfd,
  };
}

/**
 * Steps the unified coupled Rust/WASM biomechanics + pulsatile Poiseuille hemodynamics + particle + 3D micro-CFD solver
 * (automatically falling back to the faithful TS mirror if WASM isn't loaded).
 */
export function stepCoupledPhysicsBridge(
  state: SimulationState,
  graph: VascularGraph,
  dtSec: number,
  pullSpeedMmPerSec: number,
  wallPushInputs?: WallContactPushInput[]
): {
  deformation: ArterialDeformationState;
  particles: FluidParticleBuffer;
  contrast: ContrastInjectionState;
  microCfd: MicroCfdState;
  bevelAlign: number;
  wasmIngestionFrac?: number;
  wasmRimLocked?: boolean;
} {
  const sess = getOrCreateSession(graph, state.thrombus.firmness, state.thrombus.lengthMm);

  if (!sess.wasmKernel) {
    const mirror = stepTsMirror(
      sess.tsMirror,
      state,
      graph,
      sess.nodeIndexMap,
      dtSec,
      pullSpeedMmPerSec
    );
    const bulgeRes = applyCoupledWallContactsAndLateralShift(
      sess,
      graph,
      mirror.deformation.positions,
      mirror.deformation.wallStrain,
      wallPushInputs,
      dtSec,
      mirror.deformation.maxShiftMm
    );
    return {
      ...mirror,
      deformation: {
        ...mirror.deformation,
        maxShiftMm: bulgeRes.maxShiftMm,
        wallContacts: bulgeRes.wallContacts,
        maxWallBulgeMm: bulgeRes.maxWallBulgeMm,
      },
    };
  }

  const kernel = sess.wasmKernel;
  const idxMap = sess.nodeIndexMap;
  const n = graph.orderedNodeIds.length;
  const dt = clamp(dtSec, 0.001, 0.05);

  // Ensure every fresh DSA run starts with strictly zero capillary/venous compartments
  if (state.contrast.dsaActive && state.contrast.dsaElapsedSec === 0) {
    kernel.reset_contrast_run();
  }

  // 1. Sync all 5 coaxial devices into Rust Cosserat rods
  for (let d = 0; d < 5; d++) {
    const dev = state.coaxial.devices[DEVICE_ORDER[d]];
    if (!dev || !dev.inserted || dev.pathNodeIds.length < 2) {
      kernel.set_device_path(d, false, new Uint16Array(0), 0);
      continue;
    }
    const indices = new Uint16Array(dev.pathNodeIds.length);
    let len = 0;
    for (let k = 0; k < dev.pathNodeIds.length; k++) {
      const ni = idxMap.get(dev.pathNodeIds[k]);
      if (ni !== undefined) indices[len++] = ni;
    }
    kernel.set_device_path(d, len >= 2, indices.subarray(0, len), dev.torqueDeg);
  }

  // 2. Pack active thrombus & distal emboli node indices
  const primaryActive =
    state.thrombus.status === 'occluding' ||
    state.thrombus.status === 'engaged' ||
    state.thrombus.status === 'retrieving' ||
    (state.thrombus.status === 'fragmented' && state.thrombus.extractionProgress < 0.98);

  const clotNodesRaw =
    state.thrombus.status === 'retrieving'
      ? [state.thrombus.currentNodeId]
      : state.thrombus.coveredNodeIds.length > 0
        ? state.thrombus.coveredNodeIds
        : [state.thrombus.anchorNodeId];
  const clotIndices = new Uint16Array(clotNodesRaw.length);
  let clotLen = 0;
  for (const cid of clotNodesRaw) {
    const ni = idxMap.get(cid);
    if (ni !== undefined) clotIndices[clotLen++] = ni;
  }

  const emboliIndices = new Uint16Array(state.thrombus.distalEmboliNodeIds.length);
  let embLen = 0;
  for (const eid of state.thrombus.distalEmboliNodeIds) {
    const ni = idxMap.get(eid);
    if (ni !== undefined) emboliIndices[embLen++] = ni;
  }

  const clotAnchorIdx =
    idxMap.get(state.thrombus.currentNodeId) ??
    idxMap.get(state.thrombus.anchorNodeId) ??
    0;

  // Resolve active contrast injection catheter tip
  const preferredDev = state.coaxial.devices[state.contrast.sourceDevice];
  let resolvedSource = state.contrast.sourceDevice;
  let injNodeId = preferredDev?.inserted ? preferredDev.tipNodeId : '';
  if (!injNodeId || !graph.nodes[injNodeId]) {
    for (const id of ['microcatheter', 'aspiration', 'bgc'] as const) {
      const d = state.coaxial.devices[id];
      if (d?.inserted && graph.nodes[d.tipNodeId]) {
        resolvedSource = id;
        injNodeId = d.tipNodeId;
        break;
      }
    }
  }
  const injIdx = idxMap.get(injNodeId) ?? idxMap.get(graph.recommendedAccessNodeId) ?? 0;
  const bgcTipIdx =
    idxMap.get(state.coaxial.devices.bgc?.tipNodeId ?? '') ??
    idxMap.get(graph.recommendedAccessNodeId) ??
    0;
  const aspTipIdx = idxMap.get(state.coaxial.devices.aspiration?.tipNodeId ?? '') ?? bgcTipIdx;

  const clotRetrieving =
    state.thrombus.status === 'retrieving' && Math.abs(pullSpeedMmPerSec) > 0.25;
  const corkingFrac =
    state.coaxial.aspirationPumpOn && state.coaxial.vacuumInHg <= -23
      ? clamp((-state.coaxial.vacuumInHg - 18) / 10.5, 0, 0.96)
      : 0;

  // Compute exact continuous tip-to-clot Euclidean gap (mm) for sub-mm 3D micro-CFD sink decay
  const aspDev = state.coaxial.devices.aspiration;
  const tipToClotHintMm =
    primaryActive && aspDev?.inserted
      ? vec3Dist(aspDev.tipPosition, state.thrombus.currentPosition)
      : -1.0;

  // 3. Execute single unified Rust/WASM physics + fluid + particle + 3D micro-CFD frame (< 1 ms!)
  kernel.step(
    dt,
    clotIndices.subarray(0, clotLen),
    primaryActive,
    clotAnchorIdx,
    clotRetrieving,
    Math.abs(pullSpeedMmPerSec),
    emboliIndices.subarray(0, embLen),
    state.contrast.injecting,
    injIdx,
    state.contrast.rateMlPerSec,
    state.coaxial.bgcBalloonInflated,
    bgcTipIdx,
    state.coaxial.aspirationPumpOn,
    aspTipIdx,
    state.coaxial.vacuumInHg,
    corkingFrac,
    state.coaxial.stentrieverDeployed,
    state.coaxial.stentPushFluff ? (state.coaxial.stentRadialBoost ?? 1.35) : 1.0,
    state.coaxial.aspirationMode === 'cyclic',
    aspDev?.torqueDeg ?? 0,
    tipToClotHintMm
  );

  // 4. Read zero-copy linear memory slices out into immutable React-safe buffers
  const mem = (wasm_memory() as WebAssembly.Memory).buffer;
  const positions = new Float32Array(mem, kernel.vessel_positions_ptr(), n * 3).slice();
  const wallStrain = new Float32Array(mem, kernel.wall_strain_ptr(), n).slice();
  const nodeCoreConcentration = new Float32Array(mem, kernel.core_conc_ptr(), n).slice();
  const nodeWallConcentration = new Float32Array(mem, kernel.wall_conc_ptr(), n).slice();
  const totalConcView = new Float32Array(mem, kernel.total_conc_ptr(), n);
  const flowView = new Float32Array(mem, kernel.flow_factor_ptr(), n);
  const capBlushView = new Float32Array(mem, kernel.cap_blush_ptr(), TERRITORY_ORDER.length);
  const venView = new Float32Array(mem, kernel.venous_phase_ptr(), TERRITORY_ORDER.length);
  const pCount = kernel.particle_count();
  const particleData = new Float32Array(mem, kernel.particles_ptr(), pCount * PARTICLE_STRIDE).slice();
  const wakeActive = kernel.micro_cfd_active();
  const wakeCount = wakeActive ? kernel.micro_cfd_wake_count() : 0;
  const wakeData =
    wakeCount > 0
      ? new Float32Array(mem, kernel.micro_cfd_wake_ptr(), wakeCount * MICRO_CFD_WAKE_STRIDE).slice()
      : new Float32Array(0);

  const nodeConcentration: Record<string, number> = {};
  const nodeFlowFactor: Record<string, number> = {};
  let peakConc = 0;
  for (let i = 0; i < n; i++) {
    const id = graph.orderedNodeIds[i];
    const c = totalConcView[i];
    nodeConcentration[id] = c;
    nodeFlowFactor[id] = flowView[i];
    if (c > peakConc) peakConc = c;
  }

  // Keep exact flow factor consistency with computeNodeFlowFactors for mTICI & downstream checks
  const exactFlowFactor = computeNodeFlowFactors(
    graph,
    state.thrombus,
    state.coaxial.bgcBalloonInflated,
    state.coaxial.devices.bgc?.tipNodeId || graph.recommendedAccessNodeId,
    state.coaxial.aspirationPumpOn
  );
  for (let i = 0; i < n; i++) {
    const id = graph.orderedNodeIds[i];
    if (exactFlowFactor[id] !== undefined) {
      nodeFlowFactor[id] = exactFlowFactor[id];
    }
  }

  // Siemens Peak Opacification (Max-Hold) across patent arterial vessels & proximal M1 stump:
  // Cleared on fresh DSA run (dsaElapsedSec === 0) and updated monotonically during each run.
  const isFreshDsaRun = state.contrast.dsaActive && state.contrast.dsaElapsedSec === 0;
  const peakNodeConcentration: Record<string, number> = isFreshDsaRun
    ? {}
    : { ...(state.contrast.peakNodeConcentration ?? {}) };
  for (let i = 0; i < n; i++) {
    const id = graph.orderedNodeIds[i];
    const c = totalConcView[i];
    if (c > 0.02 && ((nodeFlowFactor[id] ?? 1) > 0.14 || c > 0.4)) {
      const prevP = peakNodeConcentration[id] ?? 0;
      if (c > prevP) peakNodeConcentration[id] = c;
    }
  }

  const capillaryBlush = {} as Record<VesselTerritory, number>;
  const venousPhaseByTerritory = {} as Record<VesselTerritory, number>;
  for (let t = 0; t < TERRITORY_ORDER.length; t++) {
    const terr = TERRITORY_ORDER[t];
    capillaryBlush[terr] = capBlushView[t];
    venousPhaseByTerritory[terr] = venView[t];
  }

  // Advance DSA timer cleanly
  let dsaActive = state.contrast.dsaActive;
  let dsaElapsedSec = state.contrast.dsaElapsedSec;
  if (dsaActive) {
    dsaElapsedSec += dt;
    const maxVen = Math.max(...Object.values(venousPhaseByTerritory));
    if (!state.contrast.injecting && dsaElapsedSec > 8.5 && peakConc < 0.05 && maxVen < 0.05) {
      dsaActive = false;
    }
  }

  // Keep helper unused-import warning free while ensuring graph traversal consistency
  void getGraphDescendants;

  const bulgeRes = applyCoupledWallContactsAndLateralShift(
    sess,
    graph,
    positions,
    wallStrain,
    wallPushInputs,
    dt,
    kernel.max_shift_mm()
  );

  return {
    deformation: {
      positions,
      wallStrain,
      maxShiftMm: bulgeRes.maxShiftMm,
      straighteningMm: kernel.straightening_mm(),
      cardiacPhase: kernel.cardiac_phase(),
      cardiacFlowFactor: kernel.cardiac_flow_factor(),
      wasmActive: true,
      wallContacts: bulgeRes.wallContacts,
      maxWallBulgeMm: bulgeRes.maxWallBulgeMm,
    },
    particles: {
      count: pCount,
      data: particleData,
    },
    contrast: {
      ...state.contrast,
      sourceDevice: resolvedSource,
      nodeConcentration,
      peakNodeConcentration,
      nodeFlowFactor,
      capillaryBlush,
      nodeCoreConcentration,
      nodeWallConcentration,
      venousPhaseByTerritory,
      refluxIntensity: kernel.reflux_intensity(),
      angiographicPhase: decodeAngioPhase(kernel.angiographic_phase_code()),
      dsaActive,
      dsaElapsedSec,
    },
    microCfd: {
      active: wakeActive,
      tipToClotMm: kernel.tip_to_clot_mm(),
      captureEfficiency: kernel.capture_efficiency(),
      suctionForceN: kernel.suction_force_n(),
      wallBypassFrac: kernel.wall_bypass_frac(),
      vortexIntensity: kernel.vortex_intensity(),
      wakeCount,
      wakeData,
    },
    bevelAlign: kernel.bevel_align(),
    wasmIngestionFrac: kernel.clot_ingestion_frac(),
    wasmRimLocked: kernel.rim_locked(),
  };
}
