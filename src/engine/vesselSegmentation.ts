import type {
  ClinicalCase,
  MedicalVolume,
  SegmentationSettings,
  VascularGraph,
  Vec3,
  VesselNode,
  VesselTerritory,
} from '../types/simulation';
import {
  buildClinicalCase,
  finalizeVascularGraph,
  getDescendants,
} from './anatomyGenerator';

export interface VesselSegmentationResult {
  graph: VascularGraph;
  vesselVoxelCount: number;
  suggestedClotNodeId: string;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function norm3(a: Vec3): Vec3 {
  const l = Math.hypot(a.x, a.y, a.z);
  if (l < 1e-6) return { x: 0, y: 0, z: 1 };
  return { x: a.x / l, y: a.y / l, z: a.z / l };
}

function inferAnatomyLabel(p: Vec3): { segmentName: string; territory: VesselTerritory } {
  const sideTag = p.x < 0 ? 'R' : 'L';
  if (p.z < -120) {
    return { segmentName: 'Aortic / Access Trunk', territory: 'aorta' };
  }
  if (p.y > 10 && Math.abs(p.x) < 22 && p.z < 20) {
    if (p.z < -22) return { segmentName: `${sideTag}-Vertebral Artery`, territory: 'posterior' };
    return { segmentName: 'Basilar Artery', territory: 'posterior' };
  }
  if (p.y > 16 && p.z >= 10) {
    return { segmentName: `${sideTag}-PCA Segment`, territory: 'posterior' };
  }
  if (p.z < -30) {
    return {
      segmentName: `${sideTag}-ICA Cervical`,
      territory: p.x < 0 ? 'right_ica' : 'left_ica',
    };
  }
  if (p.z < 12 && Math.abs(p.x) < 28) {
    return {
      segmentName: p.z < -10 ? `${sideTag}-ICA Petrous` : `${sideTag}-ICA Cavernous/Supraclinoid`,
      territory: p.x < 0 ? 'right_ica' : 'left_ica',
    };
  }
  if (Math.abs(p.x) < 12 && p.z >= 12) {
    return {
      segmentName: p.z > 32 ? `${sideTag}-ACA Pericallosal` : `${sideTag}-ACA A1/A2`,
      territory: p.x < 0 ? 'right_aca' : 'left_aca',
    };
  }
  if (Math.abs(p.x) < 38) {
    return {
      segmentName: `${sideTag}-MCA M1`,
      territory: p.x < 0 ? 'right_mca' : 'left_mca',
    };
  }
  if (p.z < 46) {
    return {
      segmentName: `${sideTag}-MCA M2`,
      territory: p.x < 0 ? 'right_mca' : 'left_mca',
    };
  }
  return {
    segmentName: `${sideTag}-MCA M3 Cortical`,
    territory: p.x < 0 ? 'right_mca' : 'left_mca',
  };
}

// ---------------------------------------------------------------------------
// Min-Heap Priority Queue for Geodesic Dijkstra Centerline Tracing
// ---------------------------------------------------------------------------

class MinHeap {
  private keys: number[] = [];
  private vals: number[] = [];

  public get size(): number {
    return this.keys.length;
  }

  public push(key: number, val: number): void {
    this.keys.push(key);
    this.vals.push(val);
    let i = this.keys.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.keys[parent] <= this.keys[i]) break;
      const tk = this.keys[parent];
      const tv = this.vals[parent];
      this.keys[parent] = this.keys[i];
      this.vals[parent] = this.vals[i];
      this.keys[i] = tk;
      this.vals[i] = tv;
      i = parent;
    }
  }

  public pop(): { key: number; val: number } {
    const key = this.keys[0];
    const val = this.vals[0];
    const lastK = this.keys.pop()!;
    const lastV = this.vals.pop()!;
    if (this.keys.length > 0) {
      this.keys[0] = lastK;
      this.vals[0] = lastV;
      let i = 0;
      const n = this.keys.length;
      while (true) {
        const l = i * 2 + 1;
        const r = l + 1;
        let smallest = i;
        if (l < n && this.keys[l] < this.keys[smallest]) smallest = l;
        if (r < n && this.keys[r] < this.keys[smallest]) smallest = r;
        if (smallest === i) break;
        const tk = this.keys[i];
        const tv = this.vals[i];
        this.keys[i] = this.keys[smallest];
        this.vals[i] = this.vals[smallest];
        this.keys[smallest] = tk;
        this.vals[smallest] = tv;
        i = smallest;
      }
    }
    return { key, val };
  }
}

// ---------------------------------------------------------------------------
// Core 3D / 2D Vessel Masking, Skull Stripping & Geodesic Reeb Centerlines
// ---------------------------------------------------------------------------

interface RawClusterNode {
  id: string;
  position: Vec3;
  radius: number;
  parentId: string | null;
  childrenIds: string[];
}

function buildVesselMask(
  volume: MedicalVolume,
  settings: SegmentationSettings
): { mask: Uint8Array; vesselVoxelCount: number; is2DSlab: boolean } {
  const [nx, ny, nz] = volume.dims;
  const total = nx * ny * nz;
  const mask = new Uint8Array(total);
  const data = volume.data;
  const sliceStride = nx * ny;
  const is2DSlab = volume.modality === '2D-ANGIO' || ny <= 9 || nz <= 9;
  const isCtaLike = volume.modality === 'CTA' || volume.modality === '3DRA';

  if (is2DSlab) {
    // Trace on the crisp center plane of the 2D slab
    const useYCenter = ny <= 9 && nz > 9;
    const midY = Math.floor(ny / 2);
    const midZ = Math.floor(nz / 2);
    let count = 0;

    if (useYCenter) {
      for (let iz = 0; iz < nz; iz++) {
        const base = iz * sliceStride + midY * nx;
        for (let ix = 0; ix < nx; ix++) {
          if (data[base + ix] >= settings.thresholdHu) {
            mask[base + ix] = 1;
            count += 1;
          }
        }
      }
    } else {
      const baseZ = midZ * sliceStride;
      for (let iy = 0; iy < ny; iy++) {
        const base = baseZ + iy * nx;
        for (let ix = 0; ix < nx; ix++) {
          if (data[base + ix] >= settings.thresholdHu) {
            mask[base + ix] = 1;
            count += 1;
          }
        }
      }
    }
    return { mask, vesselVoxelCount: count, is2DSlab: true };
  }

  // 3D CTA / MRA segmentation
  let boneShell: Uint8Array | null = null;
  const boneCutoffHu = 520;
  if (settings.skullStripEnabled && isCtaLike) {
    // Identify cortical/trabecular bone (>= 520 HU) and dilate 2 voxels in 3D
    // to cleanly remove the partial-volume inner/outer skull table on real clinical CTAs.
    const boneSeed = new Uint8Array(total);
    let boneCount = 0;
    for (let i = 0; i < total; i++) {
      if (data[i] >= boneCutoffHu) {
        boneSeed[i] = 1;
        boneCount += 1;
      }
    }

    if (boneCount > 0) {
      // Pass 1: 26-connected dilation (~1.5-2.5 mm)
      const pass1 = new Uint8Array(boneSeed);
      for (let iz = 1; iz < nz - 1; iz++) {
        const zOff = iz * sliceStride;
        for (let iy = 1; iy < ny - 1; iy++) {
          const yOff = zOff + iy * nx;
          for (let ix = 1; ix < nx - 1; ix++) {
            const idx = yOff + ix;
            if (!boneSeed[idx]) continue;
            for (let dz = -1; dz <= 1; dz++) {
              const zN = idx + dz * sliceStride;
              for (let dy = -1; dy <= 1; dy++) {
                const yN = zN + dy * nx;
                pass1[yN - 1] = 1;
                pass1[yN] = 1;
                pass1[yN + 1] = 1;
              }
            }
          }
        }
      }

      // Pass 2: 6-connected dilation to eliminate remaining soft inner-table rim
      // (skip 2nd pass on very tiny synthetic test volumes where dim < 48)
      if (Math.min(nx, ny, nz) >= 48) {
        boneShell = new Uint8Array(pass1);
        for (let iz = 1; iz < nz - 1; iz++) {
          const zOff = iz * sliceStride;
          for (let iy = 1; iy < ny - 1; iy++) {
            const yOff = zOff + iy * nx;
            for (let ix = 1; ix < nx - 1; ix++) {
              const idx = yOff + ix;
              if (!pass1[idx]) continue;
              boneShell[idx - 1] = 1;
              boneShell[idx + 1] = 1;
              boneShell[idx - nx] = 1;
              boneShell[idx + nx] = 1;
              boneShell[idx - sliceStride] = 1;
              boneShell[idx + sliceStride] = 1;
            }
          }
        }
      } else {
        boneShell = pass1;
      }
    }
  }

  let vesselVoxelCount = 0;

  for (let iz = 0; iz < nz; iz++) {
    const zOff = iz * sliceStride;
    for (let iy = 0; iy < ny; iy++) {
      const yOff = zOff + iy * nx;
      for (let ix = 0; ix < nx; ix++) {
        const idx = yOff + ix;
        const val = data[idx];
        if (val < settings.thresholdHu) continue;

        if (settings.skullStripEnabled && isCtaLike) {
          if (val >= boneCutoffHu) continue;
          // Suppress partial-volume bone margin directly bordering skull/petrous bone
          if (boneShell && boneShell[idx] === 1) continue;
        }

        mask[idx] = 1;
        vesselVoxelCount += 1;
      }
    }
  }

  return { mask, vesselVoxelCount, is2DSlab: false };
}

/**
 * Extracts a smooth, navigable, rooted VascularGraph directly from any 3D CTA/MRA
 * or 2D Angio MedicalVolume via threshold masking, optional skull stripping,
 * connected-component filtering, geodesic Reeb-graph centerline clustering,
 * spur pruning, and Laplacian smoothing.
 */
export function extractVascularGraphFromVolume(
  volume: MedicalVolume,
  settings: SegmentationSettings,
  fallbackTemplate?: VascularGraph
): VesselSegmentationResult {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;
  const sliceStride = nx * ny;
  const total = nx * ny * nz;

  const { mask, vesselVoxelCount, is2DSlab } = buildVesselMask(volume, settings);

  // Compute approximate medial distance transform (0..6 voxel steps from boundary)
  const medial = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (mask[i]) medial[i] = 1;
  }
  const maxDtIter = is2DSlab ? 3 : 4;
  for (let iter = 2; iter <= maxDtIter; iter++) {
    for (let iz = 1; iz < nz - 1; iz++) {
      const zOff = iz * sliceStride;
      for (let iy = 1; iy < ny - 1; iy++) {
        const yOff = zOff + iy * nx;
        for (let ix = 1; ix < nx - 1; ix++) {
          const idx = yOff + ix;
          if (medial[idx] !== iter - 1) continue;
          if (is2DSlab) {
            if (ny <= 9) {
              if (
                medial[idx - 1] >= iter - 1 &&
                medial[idx + 1] >= iter - 1 &&
                medial[idx - sliceStride] >= iter - 1 &&
                medial[idx + sliceStride] >= iter - 1
              ) {
                medial[idx] = iter;
              }
            } else if (
              medial[idx - 1] >= iter - 1 &&
              medial[idx + 1] >= iter - 1 &&
              medial[idx - nx] >= iter - 1 &&
              medial[idx + nx] >= iter - 1
            ) {
              medial[idx] = iter;
            }
          } else if (
            medial[idx - 1] >= iter - 1 &&
            medial[idx + 1] >= iter - 1 &&
            medial[idx - nx] >= iter - 1 &&
            medial[idx + nx] >= iter - 1 &&
            medial[idx - sliceStride] >= iter - 1 &&
            medial[idx + sliceStride] >= iter - 1
          ) {
            medial[idx] = iter;
          }
        }
      }
    }
  }

  // Find connected components (26-connected in 3D, 8-connected in 2D plane)
  const visited = new Uint8Array(total);
  const components: number[][] = [];
  const queue = new Int32Array(Math.min(total, Math.max(64, vesselVoxelCount + 8)));

  const neighborOffsets: number[] = [];
  const neighborStepsMm: number[] = [];
  for (let oz = -1; oz <= 1; oz++) {
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        if (ox === 0 && oy === 0 && oz === 0) continue;
        if (is2DSlab && ny <= 9 && oy !== 0) continue;
        if (is2DSlab && ny > 9 && oz !== 0) continue;
        neighborOffsets.push(oz * sliceStride + oy * nx + ox);
        neighborStepsMm.push(Math.hypot(ox * dx, oy * dy, oz * dz));
      }
    }
  }

  for (let i = 0; i < total; i++) {
    if (!mask[i] || visited[i]) continue;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;
    visited[i] = 1;
    const comp: number[] = [];

    while (qHead < qTail) {
      const cur = queue[qHead++];
      comp.push(cur);

      const iz = Math.floor(cur / sliceStride);
      const rem = cur - iz * sliceStride;
      const iy = Math.floor(rem / nx);
      const ix = rem - iy * nx;

      for (let n = 0; n < neighborOffsets.length; n++) {
        const nxt = cur + neighborOffsets[n];
        if (nxt < 0 || nxt >= total || !mask[nxt] || visited[nxt]) continue;
        // Guard against wrap-around across row/slice boundaries
        const niz = Math.floor(nxt / sliceStride);
        const nrem = nxt - niz * sliceStride;
        const niy = Math.floor(nrem / nx);
        const nix = nrem - niy * nx;
        if (Math.abs(nix - ix) > 1 || Math.abs(niy - iy) > 1 || Math.abs(niz - iz) > 1) continue;
        visited[nxt] = 1;
        queue[qTail++] = nxt;
      }
    }

    if (comp.length >= (is2DSlab ? 10 : 8)) {
      components.push(comp);
    }
  }

  // Sort components largest-first and take up to top 4 arterial trees
  components.sort((a, b) => b.length - a.length);
  const keptComponents = components.slice(0, 4);

  const rawNodes: Record<string, RawClusterNode> = {};
  const componentRoots: Array<{ rootId: string; voxelCount: number; rootPos: Vec3 }> = [];
  let nodeSeq = 0;

  const voxelToPos = (idx: number): Vec3 => {
    const iz = Math.floor(idx / sliceStride);
    const rem = idx - iz * sliceStride;
    const iy = Math.floor(rem / nx);
    const ix = rem - iy * nx;
    const x = volume.origin.x + ix * dx;
    let y = volume.origin.y + iy * dy;
    const z = volume.origin.z + iz * dz;
    // Add subtle physiological anterior-posterior depth curvature for 2D angiograms
    if (is2DSlab && ny <= 9) {
      y = -8 + Math.sin((z + 40) * 0.035) * 9 - Math.abs(x) * 0.08;
    }
    return { x, y, z };
  };

  const shellWidthMm = is2DSlab ? 4.2 : 3.4;
  const distMap = new Float32Array(total);
  const predMap = new Int32Array(total);
  const inComp = new Uint8Array(total);
  const voxelClusterMap = new Map<number, string>();

  for (const comp of keptComponents) {
    // Pick most inferior (lowest Z) proximal seed voxel closest to midline
    let seedIdx = comp[0];
    let bestSeedScore = Infinity;
    for (const idx of comp) {
      const p = voxelToPos(idx);
      const score = p.z * 3.0 + Math.abs(p.x) * 0.35;
      if (score < bestSeedScore) {
        bestSeedScore = score;
        seedIdx = idx;
      }
    }

    // Initialize distances only for voxels in this component
    for (const idx of comp) {
      inComp[idx] = 1;
      distMap[idx] = Infinity;
      predMap[idx] = -1;
    }

    // Geodesic Dijkstra biased gently toward medial centerline voxels
    const heap = new MinHeap();
    distMap[seedIdx] = 0;
    heap.push(0, seedIdx);

    while (heap.size > 0) {
      const { key: dCur, val: cur } = heap.pop();
      if (dCur > distMap[cur] + 1e-4) continue;

      const iz = Math.floor(cur / sliceStride);
      const rem = cur - iz * sliceStride;
      const iy = Math.floor(rem / nx);
      const ix = rem - iy * nx;

      for (let n = 0; n < neighborOffsets.length; n++) {
        const nxt = cur + neighborOffsets[n];
        if (nxt < 0 || nxt >= total || !inComp[nxt]) continue;
        const niz = Math.floor(nxt / sliceStride);
        const nrem = nxt - niz * sliceStride;
        const niy = Math.floor(nrem / nx);
        const nix = nrem - niy * nx;
        if (Math.abs(nix - ix) > 1 || Math.abs(niy - iy) > 1 || Math.abs(niz - iz) > 1) continue;

        const medialWeight = 1 / (1 + 0.12 * medial[nxt]);
        const nd = dCur + neighborStepsMm[n] * medialWeight;
        if (nd < distMap[nxt]) {
          distMap[nxt] = nd;
          predMap[nxt] = cur;
          heap.push(nd, nxt);
        }
      }
    }

    for (const idx of comp) {
      inComp[idx] = 0;
    }

    // Bucket voxels by geodesic distance shell
    const shells = new Map<number, number[]>();
    let maxShell = 0;
    for (const idx of comp) {
      const d = distMap[idx];
      if (!Number.isFinite(d)) continue;
      const s = Math.floor(d / shellWidthMm);
      if (s > maxShell) maxShell = s;
      let arr = shells.get(s);
      if (!arr) {
        arr = [];
        shells.set(s, arr);
      }
      arr.push(idx);
    }

    // Cluster connected cross-sections within each shell to automatically uncover bifurcations!
    const shellClusterIds = new Map<number, string[]>();
    const shellSet = new Set<number>();
    const shellVisited = new Set<number>();
    let compRootId: string | null = null;

    for (let s = 0; s <= maxShell; s++) {
      const voxels = shells.get(s);
      if (!voxels || voxels.length === 0) continue;

      shellSet.clear();
      shellVisited.clear();
      for (const v of voxels) shellSet.add(v);

      const createdHere: string[] = [];

      for (const startV of voxels) {
        if (shellVisited.has(startV)) continue;
        const cluster: number[] = [];
        const cQueue: number[] = [startV];
        shellVisited.add(startV);

        while (cQueue.length > 0) {
          const cur = cQueue.pop()!;
          cluster.push(cur);
          const iz = Math.floor(cur / sliceStride);
          const rem = cur - iz * sliceStride;
          const iy = Math.floor(rem / nx);
          const ix = rem - iy * nx;

          for (let n = 0; n < neighborOffsets.length; n++) {
            const nxt = cur + neighborOffsets[n];
            if (!shellSet.has(nxt) || shellVisited.has(nxt)) continue;
            const niz = Math.floor(nxt / sliceStride);
            const nrem = nxt - niz * sliceStride;
            const niy = Math.floor(nrem / nx);
            const nix = nrem - niy * nx;
            if (Math.abs(nix - ix) > 1 || Math.abs(niy - iy) > 1 || Math.abs(niz - iz) > 1) continue;
            shellVisited.add(nxt);
            cQueue.push(nxt);
          }
        }

        // Weighted centroid + physical lumen radius estimate
        let wx = 0;
        let wy = 0;
        let wz = 0;
        let wSum = 0;
        let maxMedial = 1;
        for (const v of cluster) {
          const p = voxelToPos(v);
          const w = medial[v] * medial[v] + 0.5;
          wx += p.x * w;
          wy += p.y * w;
          wz += p.z * w;
          wSum += w;
          if (medial[v] > maxMedial) maxMedial = medial[v];
        }
        const centroid: Vec3 = { x: wx / wSum, y: wy / wSum, z: wz / wSum };
        const avgVoxel = (dx + dz) * 0.5;
        const estRadius = is2DSlab
          ? clamp((cluster.length * avgVoxel) / (2 * Math.max(1.5, shellWidthMm / avgVoxel)), 0.75, 3.2)
          : clamp(
              Math.max(
                maxMedial * avgVoxel * 0.72,
                Math.sqrt((cluster.length * dx * dy * dz) / (Math.PI * shellWidthMm))
              ),
              Math.max(0.65, settings.minBranchRadiusMm),
              3.8
            );

        // Determine parent cluster by walking Dijkstra predecessors back to an earlier shell
        let parentId: string | null = null;
        if (s > 0) {
          const parentVotes = new Map<string, number>();
          for (const v of cluster) {
            let walk = predMap[v];
            let hops = 0;
            while (walk >= 0 && hops < 12) {
              const cid = voxelClusterMap.get(walk);
              if (cid) {
                parentVotes.set(cid, (parentVotes.get(cid) ?? 0) + 1);
                break;
              }
              walk = predMap[walk];
              hops += 1;
            }
          }
          let bestVotes = 0;
          for (const [cid, votes] of parentVotes.entries()) {
            if (votes > bestVotes) {
              bestVotes = votes;
              parentId = cid;
            }
          }
          // Fallback to closest cluster in previous shell
          if (!parentId) {
            const prevIds = shellClusterIds.get(s - 1) ?? [];
            let bestDist = Infinity;
            for (const pid of prevIds) {
              const d = dist3(centroid, rawNodes[pid].position);
              if (d < bestDist) {
                bestDist = d;
                parentId = pid;
              }
            }
          }
        }

        if (s > 0 && !parentId) continue;

        const cid = `seg_${++nodeSeq}`;
        rawNodes[cid] = {
          id: cid,
          position: centroid,
          radius: estRadius,
          parentId,
          childrenIds: [],
        };
        if (parentId && rawNodes[parentId]) {
          rawNodes[parentId].childrenIds.push(cid);
        } else if (!compRootId) {
          compRootId = cid;
        }
        for (const v of cluster) voxelClusterMap.set(v, cid);
        createdHere.push(cid);
      }

      if (createdHere.length > 0) {
        shellClusterIds.set(s, createdHere);
      }
    }

    if (compRootId) {
      componentRoots.push({
        rootId: compRootId,
        voxelCount: comp.length,
        rootPos: rawNodes[compRootId].position,
      });
    }
  }

  // Prune tiny spurious leaf branches (< minBranchLengthMm)
  const minSpurMm = Math.max(7.0, settings.minBranchRadiusMm * 6.5);
  let pruned = true;
  while (pruned) {
    pruned = false;
    const allIds = Object.keys(rawNodes);
    for (const id of allIds) {
      const node = rawNodes[id];
      if (!node || !node.parentId || node.childrenIds.length > 0) continue;
      // Measure leaf chain back to nearest bifurcation or root
      const chain: string[] = [id];
      let lenMm = 0;
      let cur = node;
      while (cur.parentId) {
        const p = rawNodes[cur.parentId];
        if (!p) break;
        lenMm += dist3(cur.position, p.position);
        if (p.childrenIds.length > 1 || !p.parentId) break;
        chain.push(p.id);
        cur = p;
      }
      const parentOfChain = cur.parentId ? rawNodes[cur.parentId] : null;
      if (parentOfChain && parentOfChain.childrenIds.length > 1 && lenMm < minSpurMm) {
        parentOfChain.childrenIds = parentOfChain.childrenIds.filter((c) => c !== chain[chain.length - 1]);
        for (const rm of chain) delete rawNodes[rm];
        pruned = true;
      }
    }
  }

  const survivingCount = Object.keys(rawNodes).length;

  // Fallback gracefully if volume had virtually no extractable vessels at this threshold
  if (survivingCount < 10 || componentRoots.length === 0) {
    const template = fallbackTemplate ?? buildClinicalCase('rm1').graph;
    const suggested = pickSuggestedClotNode(template);
    return {
      graph: template,
      vesselVoxelCount,
      suggestedClotNodeId: suggested,
    };
  }

  // Connect all extracted component roots under a single unified proximal access trunk
  let lowestZ = Infinity;
  for (const cr of componentRoots) {
    if (cr.rootPos.z < lowestZ) lowestZ = cr.rootPos.z;
  }

  const unifiedRootId = 'seg_access_root';
  const rootPos: Vec3 = {
    x: 0,
    y: -6,
    z: Math.min(lowestZ - 32, -135),
  };

  rawNodes[unifiedRootId] = {
    id: unifiedRootId,
    position: rootPos,
    radius: 5.2,
    parentId: null,
    childrenIds: [],
  };

  let primaryAccessNodeId = componentRoots[0].rootId;

  for (let cIdx = 0; cIdx < componentRoots.length; cIdx++) {
    const cr = componentRoots[cIdx];
    const targetNode = rawNodes[cr.rootId];
    if (!targetNode) continue;

    // Create smooth connecting access trunk from unifiedRootId to cr.rootId
    const totalDist = dist3(rootPos, targetNode.position);
    const steps = Math.max(2, Math.ceil(totalDist / 5.0));
    let prevId = unifiedRootId;

    for (let s = 1; s < steps; s++) {
      const t = s / steps;
      const interpPos: Vec3 = {
        x: rootPos.x + (targetNode.position.x - rootPos.x) * t,
        y: rootPos.y + (targetNode.position.y - rootPos.y) * t,
        z: rootPos.z + (targetNode.position.z - rootPos.z) * t,
      };
      const tid = `seg_trunk_${cIdx}_${s}`;
      rawNodes[tid] = {
        id: tid,
        position: interpPos,
        radius: clamp(4.2 * (1 - t) + Math.max(2.2, targetNode.radius) * t, 2.0, 4.5),
        parentId: prevId,
        childrenIds: [],
      };
      rawNodes[prevId].childrenIds.push(tid);
      prevId = tid;
    }

    targetNode.parentId = prevId;
    rawNodes[prevId].childrenIds.push(cr.rootId);
    if (cIdx === 0) {
      primaryAccessNodeId = cr.rootId;
    }
  }

  // Laplacian centerline smoothing (preserves root & keeps bifurcations steady)
  const smoothIters = clamp(Math.round(settings.smoothingIterations), 0, 6);
  for (let iter = 0; iter < smoothIters; iter++) {
    const nextPositions = new Map<string, Vec3>();
    for (const id of Object.keys(rawNodes)) {
      const n = rawNodes[id];
      if (!n.parentId || n.childrenIds.length === 0) continue;
      const parent = rawNodes[n.parentId];
      if (!parent) continue;
      let ax = parent.position.x;
      let ay = parent.position.y;
      let az = parent.position.z;
      let cnt = 1;
      for (const cid of n.childrenIds) {
        const ch = rawNodes[cid];
        if (!ch) continue;
        ax += ch.position.x;
        ay += ch.position.y;
        az += ch.position.z;
        cnt += 1;
      }
      const alpha = n.childrenIds.length > 1 ? 0.25 : 0.48;
      nextPositions.set(id, {
        x: n.position.x * (1 - alpha) + (ax / cnt) * alpha,
        y: n.position.y * (1 - alpha) + (ay / cnt) * alpha,
        z: n.position.z * (1 - alpha) + (az / cnt) * alpha,
      });
    }
    for (const [id, p] of nextPositions.entries()) {
      rawNodes[id].position = p;
    }
  }

  // Subdivide any long edges (> 3.2 mm) so fluoroscopy & catheter curves remain silky smooth
  const finalNodes: Record<string, VesselNode> = {};
  let subSeq = 0;

  const ensureNode = (rn: RawClusterNode): VesselNode => {
    const label = inferAnatomyLabel(rn.position);
    return {
      id: rn.id,
      position: { ...rn.position },
      radius: rn.radius,
      parentId: rn.parentId,
      childrenIds: [],
      segmentName: label.segmentName,
      territory: label.territory,
      arcLengthFromRoot: 0,
      tangent: { x: 0, y: 0, z: 1 },
      curvature: 0,
      isTargetTerritory: false,
      calcification: 0,
    };
  };

  for (const id of Object.keys(rawNodes)) {
    finalNodes[id] = ensureNode(rawNodes[id]);
  }

  for (const id of Object.keys(rawNodes)) {
    const rn = rawNodes[id];
    if (!rn.parentId || !finalNodes[rn.parentId]) continue;
    const pNode = finalNodes[rn.parentId];
    const cNode = finalNodes[id];
    const d = dist3(pNode.position, cNode.position);

    if (d <= 3.3) {
      pNode.childrenIds.push(id);
    } else {
      const segs = Math.ceil(d / 2.6);
      let prevId = rn.parentId;
      for (let k = 1; k < segs; k++) {
        const t = k / segs;
        const pos: Vec3 = {
          x: pNode.position.x + (cNode.position.x - pNode.position.x) * t,
          y: pNode.position.y + (cNode.position.y - pNode.position.y) * t,
          z: pNode.position.z + (cNode.position.z - pNode.position.z) * t,
        };
        const sid = `seg_sub_${++subSeq}`;
        const label = inferAnatomyLabel(pos);
        finalNodes[sid] = {
          id: sid,
          position: pos,
          radius: pNode.radius * (1 - t) + cNode.radius * t,
          parentId: prevId,
          childrenIds: [],
          segmentName: label.segmentName,
          territory: label.territory,
          arcLengthFromRoot: 0,
          tangent: { x: 0, y: 0, z: 1 },
          curvature: 0,
          isTargetTerritory: false,
          calcification: 0,
        };
        finalNodes[prevId].childrenIds.push(sid);
        prevId = sid;
      }
      cNode.parentId = prevId;
      finalNodes[prevId].childrenIds.push(id);
    }
  }

  let graph = finalizeVascularGraph(
    `seg_graph_${volume.id}`,
    unifiedRootId,
    finalNodes,
    primaryAccessNodeId,
    'Custom'
  );

  // Pick a clinically meaningful intracranial clot anchor node
  const suggestedClotNodeId = pickSuggestedClotNode(graph);

  // If the selected clot anchor is at an abrupt vessel cutoff (< 7 distal nodes — common on real occluded CTA!),
  // synthesize a realistic unopacified distal bifurcation continuation so the case is 100% navigable end-to-end.
  const existingDesc = getDescendants(graph, suggestedClotNodeId);
  if (existingDesc.length < 7 && graph.nodes[suggestedClotNodeId]) {
    appendUnopacifiedDistalContinuation(graph, suggestedClotNodeId);
    graph = finalizeVascularGraph(
      graph.id,
      graph.rootNodeId,
      graph.nodes,
      graph.recommendedAccessNodeId,
      graph.archType
    );
  }

  // Mark target territory for accurate mTICI reperfusion grading
  if (graph.nodes[suggestedClotNodeId]) {
    graph.nodes[suggestedClotNodeId].isTargetTerritory = true;
    for (const dId of getDescendants(graph, suggestedClotNodeId)) {
      graph.nodes[dId].isTargetTerritory = true;
    }
  }

  return {
    graph,
    vesselVoxelCount,
    suggestedClotNodeId,
  };
}

function pickSuggestedClotNode(graph: VascularGraph): string {
  let bestId = graph.rootNodeId;
  let bestScore = -Infinity;

  for (const id of graph.orderedNodeIds) {
    const n = graph.nodes[id];
    if (!n.parentId || n.arcLengthFromRoot < 30) continue;
    const descCount = getDescendants(graph, id).length;

    let score = 0;
    // Prefer intracranial M1 / M2 / Supraclinoid / Basilar zone
    if (n.position.z >= 4 && n.position.z <= 48) score += 45;
    else if (n.position.z >= -12) score += 20;

    if (Math.abs(n.position.x) >= 12 && Math.abs(n.position.x) <= 46) score += 30;
    if (n.radius >= 0.9 && n.radius <= 2.3) score += 25;

    // Prefer mid-tree nodes with meaningful distal arborization (or prominent intracranial cutoffs)
    if (descCount >= 8 && descCount <= 90) score += 35;
    else if (descCount >= 2) score += 15;

    if (score > bestScore) {
      bestScore = score;
      bestId = id;
    }
  }

  return bestId;
}

function appendUnopacifiedDistalContinuation(graph: VascularGraph, anchorId: string): void {
  const anchor = graph.nodes[anchorId];
  if (!anchor) return;

  // Walk to distal tip of anchor's short branch
  let tip = anchor;
  while (tip.childrenIds.length > 0) {
    tip = graph.nodes[tip.childrenIds[0]];
  }

  const fwd = norm3(tip.tangent);
  // Build orthonormal basis perpendicular to forward tangent
  const upRef: Vec3 = Math.abs(fwd.z) < 0.85 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 };
  const sideA = norm3({
    x: fwd.y * upRef.z - fwd.z * upRef.y,
    y: fwd.z * upRef.x - fwd.x * upRef.z,
    z: fwd.x * upRef.y - fwd.y * upRef.x,
  });

  // Main distal trunk extension (14 mm)
  let prev = tip;
  for (let i = 1; i <= 5; i++) {
    const nid = `${anchorId}_dist_${i}`;
    const pos: Vec3 = {
      x: prev.position.x + fwd.x * 2.6,
      y: prev.position.y + fwd.y * 2.6,
      z: prev.position.z + fwd.z * 2.6,
    };
    const label = inferAnatomyLabel(pos);
    graph.nodes[nid] = {
      id: nid,
      position: pos,
      radius: Math.max(0.95, prev.radius * 0.96),
      parentId: prev.id,
      childrenIds: [],
      segmentName: `${label.segmentName} (Distal)`,
      territory: label.territory,
      arcLengthFromRoot: prev.arcLengthFromRoot + 2.6,
      tangent: fwd,
      curvature: 0,
      isTargetTerritory: true,
      calcification: 0,
    };
    prev.childrenIds.push(nid);
    prev = graph.nodes[nid];
  }

  // Bifurcate into two cortical branches (+sideA and -sideA)
  for (const dirSign of [-1, 1] as const) {
    let bPrev = prev;
    const bDir = norm3({
      x: fwd.x * 0.72 + sideA.x * 0.55 * dirSign,
      y: fwd.y * 0.72 + sideA.y * 0.55 * dirSign,
      z: fwd.z * 0.72 + sideA.z * 0.55 * dirSign + 0.35,
    });
    for (let k = 1; k <= 6; k++) {
      const nid = `${anchorId}_br_${dirSign > 0 ? 'sup' : 'inf'}_${k}`;
      const pos: Vec3 = {
        x: bPrev.position.x + bDir.x * 2.8,
        y: bPrev.position.y + bDir.y * 2.8,
        z: bPrev.position.z + bDir.z * 2.8,
      };
      const label = inferAnatomyLabel(pos);
      graph.nodes[nid] = {
        id: nid,
        position: pos,
        radius: Math.max(0.68, bPrev.radius * 0.94),
        parentId: bPrev.id,
        childrenIds: [],
        segmentName: `${label.segmentName} Branch`,
        territory: label.territory,
        arcLengthFromRoot: bPrev.arcLengthFromRoot + 2.8,
        tangent: bDir,
        curvature: 0,
        isTargetTerritory: true,
        calcification: 0,
      };
      bPrev.childrenIds.push(nid);
      bPrev = graph.nodes[nid];
    }
  }
}

// ---------------------------------------------------------------------------
// Custom Case Factory from Imported Patient Scan
// ---------------------------------------------------------------------------

export function createCustomCaseFromImport(
  volume: MedicalVolume,
  settings: SegmentationSettings,
  detectedFormat: 'NIFTI' | 'DICOM' | 'IMAGE_2D',
  caseName?: string
): ClinicalCase {
  const { graph, vesselVoxelCount, suggestedClotNodeId } = extractVascularGraphFromVolume(
    volume,
    settings
  );

  const clotNode = graph.nodes[suggestedClotNodeId] ?? graph.nodes[graph.rootNodeId];
  const center = clotNode.position;
  const title = caseName?.trim() || `Patient Twin — ${volume.patientLabel}`;
  const formatLabel =
    detectedFormat === 'NIFTI'
      ? 'NIfTI-1 3D'
      : detectedFormat === 'DICOM'
        ? 'DICOM Series'
        : '2D Angiogram';

  return {
    id: `custom_${Date.now()}`,
    title,
    subtitle: `Imported ${formatLabel} • ${volume.modality} • ${graph.orderedNodeIds.length} Centerline Nodes`,
    patientAge: 65,
    patientSex: 'M',
    nihss: 15,
    onsetMinutes: 150,
    aspectsScore: 9,
    occlusionLabel: `${clotNode.segmentName} (Target Occlusion)`,
    archType: 'Custom',
    difficulty: 'Challenging',
    clinicalSummary: `Custom patient-specific Vascular Twin® reconstructed from imported ${formatLabel} (${volume.dims.join('×')} voxels, ${vesselVoxelCount.toLocaleString()} segmented vessel voxels). Click any artery in Case Studio to reposition the target thrombus before launching the Biplane Angio Suite.`,
    modality: volume.modality,
    recommendedPlaneA: {
      laoRao: 0,
      cranCaud: 6,
      fovCm: 22,
      panX: clamp(center.x * 0.6, -40, 40),
      panY: clamp(center.z * 0.6, -40, 40),
      collimationX: 0.06,
      collimationY: 0.06,
    },
    recommendedPlaneB: {
      laoRao: 90,
      cranCaud: 0,
      fovCm: 22,
      panX: clamp(center.y * 0.5, -40, 40),
      panY: clamp(center.z * 0.6, -40, 40),
      collimationX: 0.06,
      collimationY: 0.06,
    },
    initialClotNodeId: suggestedClotNodeId,
    initialClotLengthMm: 14,
    initialClotFirmness: 'mixed',
    graph,
    volume,
    isCustomImport: true,
  };
}
