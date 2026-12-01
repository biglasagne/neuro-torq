import { describe, expect, it } from 'vitest';
import {
  buildClinicalCase,
  collectNodesForClot,
  findClosestVesselNode,
  getDescendants,
  SYNTHETIC_CRANIAL_VAULT,
  type BuiltInCaseKey,
} from '../anatomyGenerator';
import {
  PRESET_CASE_SUMMARIES,
  getBuiltInCaseById,
  getBuiltInCases,
} from '../../data/cases';
import {
  parseDicomBuffers,
  parseMedicalFiles,
  parseNiftiBuffer,
} from '../volumeParser';
import {
  createCustomCaseFromImport,
  extractVascularGraphFromVolume,
} from '../vesselSegmentation';
import type { MedicalVolume, VascularGraph } from '../../types/simulation';

// ---------------------------------------------------------------------------
// Test Helpers: Minimal Valid NIfTI-1 & DICOM Binary Encoders
// ---------------------------------------------------------------------------

function createNifti1Buffer(opts: {
  dims: [number, number, number];
  spacing: [number, number, number];
  datatype: 4 | 16; // INT16 or FLOAT32
  slope?: number;
  intercept?: number;
  fillVoxel: (x: number, y: number, z: number) => number;
}): ArrayBuffer {
  const [nx, ny, nz] = opts.dims;
  const count = nx * ny * nz;
  const voxOffset = 352;
  const bpp = opts.datatype === 16 ? 4 : 2;
  const buf = new ArrayBuffer(voxOffset + count * bpp);
  const view = new DataView(buf);

  view.setInt32(0, 348, true); // sizeof_hdr
  view.setInt16(40, 3, true); // ndim
  view.setInt16(42, nx, true);
  view.setInt16(44, ny, true);
  view.setInt16(46, nz, true);
  view.setInt16(70, opts.datatype, true);
  view.setInt16(72, bpp * 8, true);
  view.setFloat32(80, opts.spacing[0], true);
  view.setFloat32(84, opts.spacing[1], true);
  view.setFloat32(88, opts.spacing[2], true);
  view.setFloat32(108, voxOffset, true);
  view.setFloat32(112, opts.slope ?? 1, true);
  view.setFloat32(116, opts.intercept ?? 0, true);
  // magic "n+1\0"
  view.setUint8(344, 0x6e);
  view.setUint8(345, 0x2b);
  view.setUint8(346, 0x31);
  view.setUint8(347, 0x00);

  let pos = voxOffset;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const v = opts.fillVoxel(x, y, z);
        if (opts.datatype === 16) {
          view.setFloat32(pos, v, true);
          pos += 4;
        } else {
          view.setInt16(pos, Math.round(v), true);
          pos += 2;
        }
      }
    }
  }
  return buf;
}

function createMinimalDicomBuffer(opts: {
  rows: number;
  cols: number;
  zPos: number;
  sliceLoc: number;
  pixelSpacing: [number, number];
  slope: number;
  intercept: number;
  modality: string;
  patientName: string;
  implicitVR?: boolean;
  pixels: Uint16Array;
}): ArrayBuffer {
  const chunks: Uint8Array[] = [];

  const pushBytes = (arr: Uint8Array) => chunks.push(arr);

  const pushTag = (
    grp: number,
    elem: number,
    vr: string,
    payload: Uint8Array,
    forceExplicit = false
  ) => {
    const padded =
      payload.length % 2 === 1
        ? new Uint8Array([...payload, vr === 'UI' || vr === 'OB' || vr === 'OW' ? 0x00 : 0x20])
        : payload;
    const explicit = forceExplicit || !opts.implicitVR || grp === 0x0002;
    const isLong =
      explicit &&
      ['OB', 'OD', 'OF', 'OL', 'OW', 'SQ', 'UC', 'UN', 'UR', 'UT'].includes(vr);
    const hdrSize = explicit ? (isLong ? 12 : 8) : 8;
    const hdr = new ArrayBuffer(hdrSize);
    const dv = new DataView(hdr);
    dv.setUint16(0, grp, true);
    dv.setUint16(2, elem, true);
    if (explicit) {
      dv.setUint8(4, vr.charCodeAt(0));
      dv.setUint8(5, vr.charCodeAt(1));
      if (isLong) {
        dv.setUint16(6, 0, true);
        dv.setUint32(8, padded.length, true);
      } else {
        dv.setUint16(6, padded.length, true);
      }
    } else {
      dv.setUint32(4, padded.length, true);
    }
    pushBytes(new Uint8Array(hdr));
    pushBytes(padded);
  };

  const strBytes = (s: string) => new TextEncoder().encode(s);
  const u16Bytes = (v: number) => {
    const b = new ArrayBuffer(2);
    new DataView(b).setUint16(0, v, true);
    return new Uint8Array(b);
  };

  // 128-byte preamble + DICM
  const preamble = new Uint8Array(132);
  preamble[128] = 0x44; // D
  preamble[129] = 0x49; // I
  preamble[130] = 0x43; // C
  preamble[131] = 0x4d; // M
  pushBytes(preamble);

  // Transfer Syntax UID (0002,0010)
  pushTag(
    0x0002,
    0x0010,
    'UI',
    strBytes(opts.implicitVR ? '1.2.840.10008.1.2' : '1.2.840.10008.1.2.1'),
    true
  );
  pushTag(0x0008, 0x0060, 'CS', strBytes(opts.modality));
  pushTag(0x0010, 0x0010, 'PN', strBytes(opts.patientName));
  pushTag(0x0020, 0x0032, 'DS', strBytes(`0\\0\\${opts.zPos.toFixed(2)}`));
  pushTag(0x0020, 0x1041, 'DS', strBytes(opts.sliceLoc.toFixed(2)));
  pushTag(0x0028, 0x0010, 'US', u16Bytes(opts.rows));
  pushTag(0x0028, 0x0011, 'US', u16Bytes(opts.cols));
  pushTag(0x0028, 0x0030, 'DS', strBytes(`${opts.pixelSpacing[1]}\\${opts.pixelSpacing[0]}`));
  pushTag(0x0028, 0x0100, 'US', u16Bytes(16));
  pushTag(0x0028, 0x0103, 'US', u16Bytes(0)); // unsigned
  pushTag(0x0028, 0x1052, 'DS', strBytes(String(opts.intercept)));
  pushTag(0x0028, 0x1053, 'DS', strBytes(String(opts.slope)));

  const pixBytes = new Uint8Array(opts.pixels.buffer, opts.pixels.byteOffset, opts.pixels.byteLength);
  pushTag(0x7fe0, 0x0010, 'OW', pixBytes);

  const totalLen = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const out = new Uint8Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out.buffer;
}

function sampleVolumeAtWorld(volume: MedicalVolume, x: number, y: number, z: number): number {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;
  const ix = Math.max(0, Math.min(nx - 1, Math.round((x - volume.origin.x) / dx)));
  const iy = Math.max(0, Math.min(ny - 1, Math.round((y - volume.origin.y) / dy)));
  const iz = Math.max(0, Math.min(nz - 1, Math.round((z - volume.origin.z) / dz)));
  return volume.data[iz * nx * ny + iy * nx + ix];
}

function assertValidRootedTree(graph: VascularGraph) {
  const nodeKeys = Object.keys(graph.nodes);
  expect(nodeKeys.length).toBeGreaterThan(20);
  expect(graph.orderedNodeIds.length).toBe(nodeKeys.length);
  expect(graph.orderedNodeIds[0]).toBe(graph.rootNodeId);
  expect(graph.nodes[graph.rootNodeId].parentId).toBeNull();
  expect(graph.nodes[graph.recommendedAccessNodeId]).toBeDefined();

  const seen = new Set<string>();
  for (const id of graph.orderedNodeIds) {
    expect(seen.has(id)).toBe(false);
    seen.add(id);
    const n = graph.nodes[id];
    expect(n.radius).toBeGreaterThan(0.25);
    const tLen = Math.hypot(n.tangent.x, n.tangent.y, n.tangent.z);
    expect(tLen).toBeCloseTo(1.0, 2);

    if (n.parentId) {
      const parent = graph.nodes[n.parentId];
      expect(parent).toBeDefined();
      expect(parent.childrenIds).toContain(id);
      expect(n.arcLengthFromRoot).toBeGreaterThan(parent.arcLengthFromRoot);
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Cerebrovascular Anatomy & Synthetic 3D CTA/MRA Volumes
// ---------------------------------------------------------------------------

describe('Cerebrovascular Anatomy & Preset Clinical Cases', () => {
  it('exports all 4 preset summaries and memoizes getBuiltInCases()', () => {
    expect(PRESET_CASE_SUMMARIES).toHaveLength(4);
    expect(PRESET_CASE_SUMMARIES.map((c) => c.id)).toEqual([
      'rm1',
      'lm2_tortuous',
      'basilar_top',
      'carotid_t',
    ]);

    const firstCall = getBuiltInCases();
    const secondCall = getBuiltInCases();
    expect(firstCall).toBe(secondCall);
    expect(firstCall).toHaveLength(4);
    expect(getBuiltInCaseById('carotid_t')).toBe(firstCall[3]);
  });

  const caseKeys: BuiltInCaseKey[] = ['rm1', 'lm2_tortuous', 'basilar_top', 'carotid_t'];

  for (const key of caseKeys) {
    it(`builds anatomically valid connected graph and 88x96x96 volume for case "${key}"`, () => {
      const c = buildClinicalCase(key);
      assertValidRootedTree(c.graph);

      // Rich fine-grained arterial tree (> 500 nodes)
      expect(c.graph.orderedNodeIds.length).toBeGreaterThan(500);

      // Target territory marked for mTICI grading
      const targetNodes = c.graph.orderedNodeIds
        .map((id) => c.graph.nodes[id])
        .filter((n) => n.isTargetTerritory);
      expect(targetNodes.length).toBeGreaterThanOrEqual(20);

      // Clot chain and closest-node lookup work cleanly
      const clotNodes = collectNodesForClot(
        c.graph,
        c.initialClotNodeId,
        c.initialClotLengthMm
      );
      expect(clotNodes.length).toBeGreaterThanOrEqual(4);
      expect(clotNodes[0]).toBe(c.initialClotNodeId);

      const clotAnchor = c.graph.nodes[c.initialClotNodeId];
      const closest = findClosestVesselNode(c.graph, clotAnchor.position);
      expect(closest.id).toBe(c.initialClotNodeId);

      // Synthetic 3D volume dimensions & intensity sanity
      expect(c.volume.dims).toEqual([88, 96, 96]);
      expect(c.volume.data.length).toBe(88 * 96 * 96);

      if (c.modality === 'CTA') {
        expect(c.volume.minVal).toBeLessThanOrEqual(-900);
        expect(c.volume.maxVal).toBeGreaterThanOrEqual(1100);
        // Hyperdense clot sign at anchor (72–95 HU) vs bright proximal vessel (> 300 HU)
        const clotHu = sampleVolumeAtWorld(
          c.volume,
          clotAnchor.position.x,
          clotAnchor.position.y,
          clotAnchor.position.z
        );
        expect(clotHu).toBeGreaterThanOrEqual(60);
        expect(clotHu).toBeLessThanOrEqual(140);

        const accessNode = c.graph.nodes[c.graph.recommendedAccessNodeId];
        const proxHu = sampleVolumeAtWorld(
          c.volume,
          accessNode.position.x,
          accessNode.position.y,
          accessNode.position.z
        );
        expect(proxHu).toBeGreaterThanOrEqual(280);
      } else {
        // TOF-MRA (basilar_top)
        expect(c.volume.minVal).toBe(0);
        expect(c.volume.maxVal).toBeGreaterThanOrEqual(450);
        const clotSig = sampleVolumeAtWorld(
          c.volume,
          clotAnchor.position.x,
          clotAnchor.position.y,
          clotAnchor.position.z
        );
        expect(clotSig).toBeLessThan(120);
      }
    });
  }

  it('attaches a 34-path organic cerebral venous sinus & cortical/deep vein atlas inside the synthetic cranial vault', () => {
    const c = getBuiltInCaseById('rm1');
    const vs = c.graph.venousSinuses ?? [];
    expect(vs.length).toBe(34);
    const { center, semiAxes } = SYNTHETIC_CRANIAL_VAULT;
    for (const path of vs) {
      expect(path.points.length).toBe(path.radii.length);
      if (path.id.startsWith('sigmoid') || path.id.startsWith('ijv')) continue; // descends through skull base into neck
      for (const p of path.points) {
        const q = ((p.x - center.x) / semiAxes.x) ** 2 + ((p.y - center.y) / semiAxes.y) ** 2 + ((p.z - center.z) / semiAxes.z) ** 2;
        expect(q).toBeLessThanOrEqual(1.0);
      }
    }
    const sss = vs.find((p) => p.id === 'sss')!;
    expect(Math.max(...sss.points.map((p) => p.z))).toBeGreaterThan(75);
    expect(sss.points.every((p) => Math.abs(p.x) < 2.2)).toBe(true);
    for (const want of [
      'sss', 'iss', 'galen', 'straight_sinus',
      'deep_icv_r', 'deep_icv_l', 'deep_rosenthal_r', 'deep_rosenthal_l',
      'transverse_r', 'transverse_l', 'sigmoid_r', 'sigmoid_l', 'ijv_r', 'ijv_l',
      'cort_front_r', 'cort_precentral_r', 'trolard_r', 'cort_rolandic_r',
      'cort_parietal_r', 'cort_occip_r', 'sylvian_sup_r', 'sylvian_inf_r', 'labbe_r', 'cort_temp_r',
    ]) {
      expect(vs.some((p) => p.id === want)).toBe(true);
    }
    // Verify fine pial cortical vein origins (<= 0.50 mm) tapering smoothly into larger sinus junctions (>= 1.05 mm)
    const cortFront = vs.find((p) => p.id === 'cort_front_r')!;
    expect(cortFront.radii[0]).toBeLessThanOrEqual(0.5);
    expect(cortFront.radii[cortFront.radii.length - 1]).toBeGreaterThanOrEqual(1.1);
    // Verify lush Sylvian M4 cortical arborization + ophthalmic + ECA occipital branches
    const allNodes = Object.values(c.graph.nodes);
    expect(allNodes.filter((n) => n.segmentName.includes('R-MCA M4')).length).toBeGreaterThanOrEqual(14);
    expect(allNodes.filter((n) => n.segmentName.includes('L-MCA M4')).length).toBeGreaterThanOrEqual(14);
    expect(allNodes.some((n) => n.segmentName.includes('R-ECA Occipital'))).toBe(true);
    expect(allNodes.some((n) => n.segmentName.includes('Ophthalmic') && n.radius <= 0.5)).toBe(true);
    for (const key of ['lm2_tortuous', 'basilar_top', 'carotid_t']) {
      expect(getBuiltInCaseById(key).graph.venousSinuses?.length).toBe(34);
    }
  });

  it('encodes case-specific anatomical pathologies (360° loop, calcified stenosis, bilateral PCA saddle, Carotid-T)', () => {
    const tortuous = getBuiltInCaseById('lm2_tortuous');
    expect(tortuous.archType).toBe('Type III');
    expect(
      Object.values(tortuous.graph.nodes).some((n) => n.segmentName.includes('360° Loop'))
    ).toBe(true);

    const carotidT = getBuiltInCaseById('carotid_t');
    expect(
      Object.values(carotidT.graph.nodes).some((n) => (n.calcification ?? 0) >= 0.75)
    ).toBe(true);
    const carotidTargets = Object.values(carotidT.graph.nodes).filter((n) => n.isTargetTerritory);
    expect(carotidTargets.some((n) => n.territory === 'right_mca')).toBe(true);
    expect(carotidTargets.some((n) => n.territory === 'right_aca')).toBe(true);

    const basilar = getBuiltInCaseById('basilar_top');
    const basilarTargets = Object.values(basilar.graph.nodes).filter((n) => n.isTargetTerritory);
    expect(basilarTargets.some((n) => n.position.x < -12)).toBe(true);
    expect(basilarTargets.some((n) => n.position.x > 12)).toBe(true);
    // Access node in dominant L-VA reaches basilar clot continuously
    const vaDesc = new Set(getDescendants(basilar.graph, basilar.graph.recommendedAccessNodeId));
    expect(vaDesc.has(basilar.initialClotNodeId)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 2. Real NIfTI-1 (.nii / .nii.gz) & DICOM (.dcm) Binary Parsers
// ---------------------------------------------------------------------------

describe('Medical Volume Parsers (NIfTI-1 & DICOM)', () => {
  it('parses uncompressed INT16 CTA NIfTI-1 binary buffer with slope/intercept & pixdim', async () => {
    const buf = createNifti1Buffer({
      dims: [24, 24, 20],
      spacing: [1.5, 1.5, 2.0],
      datatype: 4,
      slope: 1,
      intercept: -1000,
      fillVoxel: (x, y, z) => {
        const dist = Math.hypot(x - 12, y - 12);
        if (dist <= 2) return 1420; // -> +420 HU vessel
        if (dist <= 8 && z > 2 && z < 18) return 1035; // -> +35 HU brain
        return 0; // -> -1000 HU air
      },
    });

    const vol = await parseNiftiBuffer(buf, 'patient_cta.nii');
    expect(vol.dims).toEqual([24, 24, 20]);
    expect(vol.spacing[0]).toBeCloseTo(1.5, 3);
    expect(vol.spacing[2]).toBeCloseTo(2.0, 3);
    expect(vol.modality).toBe('CTA');
    expect(vol.minVal).toBe(-1000);
    expect(vol.maxVal).toBe(420);
  });

  it('parses gzip-compressed FLOAT32 MRA .nii.gz via parseMedicalFiles()', async () => {
    const rawBuf = createNifti1Buffer({
      dims: [20, 20, 16],
      spacing: [1.2, 1.2, 1.2],
      datatype: 16,
      fillVoxel: (x, y) => (Math.hypot(x - 10, y - 10) <= 2 ? 0.95 : 0.05),
    });

    const gzStream = new Blob([rawBuf])
      .stream()
      .pipeThrough(new CompressionStream('gzip'));
    const gzBytes = await new Response(gzStream).arrayBuffer();
    const gzFile = new File([gzBytes], 'tof_mra_brain.nii.gz', {
      type: 'application/gzip',
    });

    const parsed = await parseMedicalFiles([gzFile]);
    expect(parsed.detectedFormat).toBe('NIFTI');
    expect(parsed.volume.modality).toBe('TOF-MRA');
    expect(parsed.volume.dims).toEqual([20, 20, 16]);
    expect(parsed.volume.maxVal).toBeGreaterThanOrEqual(900);
  });

  it('parses multi-slice Explicit VR DICOM series out-of-order and sorts by ImagePositionPatient Z', async () => {
    const makeSlice = (zPos: number, vesselHu: number) => {
      const pixels = new Uint16Array(32 * 32);
      for (let r = 0; r < 32; r++) {
        for (let c = 0; c < 32; c++) {
          const d = Math.hypot(c - 16, r - 16);
          // stored = HU + 1024
          pixels[r * 32 + c] = d <= 2.2 ? vesselHu + 1024 : 24; // 24 - 1024 = -1000 HU
        }
      }
      return createMinimalDicomBuffer({
        rows: 32,
        cols: 32,
        zPos,
        sliceLoc: zPos,
        pixelSpacing: [1.25, 1.25],
        slope: 1,
        intercept: -1024,
        modality: 'CT',
        patientName: 'STROKE^TEST',
        pixels,
      });
    };

    // Intentionally pass slices in scrambled Z order
    const files = [
      new File([makeSlice(10, 410)], 'slice_03.dcm'),
      new File([makeSlice(0, 360)], 'slice_01.dcm'),
      new File([makeSlice(5, 385)], 'slice_02.dcm'),
      new File([makeSlice(15, 440)], 'slice_04.dcm'),
    ];

    const parsed = await parseMedicalFiles(files);
    expect(parsed.detectedFormat).toBe('DICOM');
    expect(parsed.volume.dims).toEqual([32, 32, 4]);
    expect(parsed.volume.spacing[0]).toBeCloseTo(1.25, 3);
    expect(parsed.volume.spacing[2]).toBeCloseTo(5.0, 3);
    expect(parsed.volume.patientLabel).toContain('STROKE TEST');
    expect(parsed.volume.minVal).toBe(-1000);
    expect(parsed.volume.maxVal).toBe(440);

    // Confirm Z=0 has 360 HU and Z=3 has 440 HU (sorted ascending!)
    const centerIdx0 = 0 * 32 * 32 + 16 * 32 + 16;
    const centerIdx3 = 3 * 32 * 32 + 16 * 32 + 16;
    expect(parsed.volume.data[centerIdx0]).toBe(360);
    expect(parsed.volume.data[centerIdx3]).toBe(440);
  });

  it('parses Implicit VR Little-Endian DICOM buffer cleanly', () => {
    const pixels = new Uint16Array(16 * 16).fill(1060);
    pixels[8 * 16 + 8] = 1450;
    const buf = createMinimalDicomBuffer({
      rows: 16,
      cols: 16,
      zPos: 0,
      sliceLoc: 0,
      pixelSpacing: [1.0, 1.0],
      slope: 1,
      intercept: -1024,
      modality: 'CT',
      patientName: 'IMPLICIT^VR',
      implicitVR: true,
      pixels,
    });

    const vol = parseDicomBuffers([{ name: 'implicit.dcm', buffer: buf }]);
    expect(vol.dims[0]).toBe(16);
    expect(vol.dims[1]).toBe(16);
    expect(vol.maxVal).toBe(426);
  });
});

// ---------------------------------------------------------------------------
// 3. Live 3D / 2D Vessel Segmentation & Custom Case Reconstruction
// ---------------------------------------------------------------------------

describe('Live Vessel Segmentation & Custom Vascular Twin Builder', () => {
  it('extracts a connected bifurcating vascular tree directly from a 3D CTA volume', () => {
    const rm1 = getBuiltInCaseById('rm1');
    const result = extractVascularGraphFromVolume(rm1.volume, {
      thresholdHu: 220,
      skullStripEnabled: true,
      minBranchRadiusMm: 0.75,
      smoothingIterations: 2,
    });

    expect(result.vesselVoxelCount).toBeGreaterThan(500);
    assertValidRootedTree(result.graph);
    expect(result.graph.orderedNodeIds.length).toBeGreaterThan(80);
    expect(result.graph.nodes[result.suggestedClotNodeId]).toBeDefined();

    // Must contain genuine arterial bifurcations
    const bifurcationCount = Object.values(result.graph.nodes).filter(
      (n) => n.childrenIds.length >= 2
    ).length;
    expect(bifurcationCount).toBeGreaterThanOrEqual(2);
  });

  it('recovers centerline and bifurcation of a synthetic Y-branch vessel phantom & builds custom case', () => {
    const nx = 44;
    const ny = 44;
    const nz = 48;
    const data = new Int16Array(nx * ny * nz).fill(-1000);
    const origin = { x: -44, y: -44, z: -48 };
    const spacing: [number, number, number] = [2, 2, 2];

    const stampTube = (
      ax: number, ay: number, az: number,
      bx: number, by: number, bz: number,
      rMm: number, hu: number
    ) => {
      for (let iz = 0; iz < nz; iz++) {
        const z = origin.z + iz * 2;
        for (let iy = 0; iy < ny; iy++) {
          const y = origin.y + iy * 2;
          for (let ix = 0; ix < nx; ix++) {
            const x = origin.x + ix * 2;
            const abx = bx - ax;
            const aby = by - ay;
            const abz = bz - az;
            const len2 = abx * abx + aby * aby + abz * abz;
            const t = Math.max(0, Math.min(1, ((x - ax) * abx + (y - ay) * aby + (z - az) * abz) / len2));
            const d = Math.hypot(x - (ax + abx * t), y - (ay + aby * t), z - (az + abz * t));
            if (d <= rMm) {
              data[iz * nx * ny + iy * nx + ix] = hu;
            }
          }
        }
      }
    };

    // Vertical carotid trunk bifurcating into two angled intracranial branches
    stampTube(-18, 0, -40, -18, 0, 8, 3.2, 420);
    stampTube(-18, 0, 8, -36, -6, 30, 2.4, 390);
    stampTube(-18, 0, 8, -4, -10, 34, 2.2, 390);

    const phantomVol: MedicalVolume = {
      id: 'phantom_y',
      modality: 'CTA',
      patientLabel: 'PHANTOM Y-BRANCH',
      dims: [nx, ny, nz],
      spacing,
      origin,
      data,
      minVal: -1000,
      maxVal: 420,
      defaultWindow: 700,
      defaultLevel: 200,
      vesselThresholdDefault: 200,
    };

    const customCase = createCustomCaseFromImport(
      phantomVol,
      {
        thresholdHu: 200,
        skullStripEnabled: true,
        minBranchRadiusMm: 0.8,
        smoothingIterations: 2,
      },
      'NIFTI',
      'Phantom Y-Branch Case'
    );

    expect(customCase.isCustomImport).toBe(true);
    expect(customCase.title).toBe('Phantom Y-Branch Case');
    assertValidRootedTree(customCase.graph);
    expect(customCase.graph.nodes[customCase.initialClotNodeId]).toBeDefined();

    const targetCount = Object.values(customCase.graph.nodes).filter(
      (n) => n.isTargetTerritory
    ).length;
    expect(targetCount).toBeGreaterThanOrEqual(6);
  });
});
