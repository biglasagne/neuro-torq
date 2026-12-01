import type { ImagingModality, MedicalVolume, Vec3 } from '../types/simulation';

export type DetectedImportFormat = 'NIFTI' | 'DICOM' | 'IMAGE_2D';

export interface ParsedMedicalResult {
  volume: MedicalVolume;
  detectedFormat: DetectedImportFormat;
  summary: string;
}

const MAX_DIM = 128;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampInt16(v: number): number {
  const r = Math.round(v);
  if (r < -32768) return -32768;
  if (r > 32767) return 32767;
  return r;
}

/**
 * Vessel-preserving volume downsampler: keeps any axis <= MAX_DIM so real-time
 * MPR and DRR ray-marching stay responsive while preserving thin bright arteries.
 */
function downsampleVolumeIfNeeded(
  src: Int16Array,
  dims: [number, number, number],
  spacing: [number, number, number],
  isCta: boolean
): { data: Int16Array; dims: [number, number, number]; spacing: [number, number, number] } {
  const [nx, ny, nz] = dims;
  const fx = Math.max(1, Math.ceil(nx / MAX_DIM));
  const fy = Math.max(1, Math.ceil(ny / MAX_DIM));
  const fz = Math.max(1, Math.ceil(nz / MAX_DIM));

  if (fx === 1 && fy === 1 && fz === 1) {
    return { data: src, dims, spacing };
  }

  const outX = Math.max(1, Math.floor(nx / fx));
  const outY = Math.max(1, Math.floor(ny / fy));
  const outZ = Math.max(1, Math.floor(nz / fz));
  const out = new Int16Array(outX * outY * outZ);
  const srcSlice = nx * ny;
  const outSlice = outX * outY;

  for (let oz = 0; oz < outZ; oz++) {
    const z0 = oz * fz;
    const z1 = Math.min(nz, z0 + fz);
    for (let oy = 0; oy < outY; oy++) {
      const y0 = oy * fy;
      const y1 = Math.min(ny, y0 + fy);
      for (let ox = 0; ox < outX; ox++) {
        const x0 = ox * fx;
        const x1 = Math.min(nx, x0 + fx);
        let sum = 0;
        let count = 0;
        let blockMax = -32768;
        let vesselMax = -32768;

        for (let z = z0; z < z1; z++) {
          const zOff = z * srcSlice;
          for (let y = y0; y < y1; y++) {
            const yOff = zOff + y * nx;
            for (let x = x0; x < x1; x++) {
              const v = src[yOff + x];
              sum += v;
              count += 1;
              if (v > blockMax) blockMax = v;
              if (isCta && v >= 200 && v <= 620 && v > vesselMax) {
                vesselMax = v;
              }
            }
          }
        }

        const mean = count > 0 ? sum / count : 0;
        // Preserve thin bright vessels against partial-volume blurring
        let chosen = mean;
        if (isCta && vesselMax > 200 && mean < 620) {
          chosen = 0.7 * vesselMax + 0.3 * mean;
        } else if (!isCta && blockMax > mean * 1.45) {
          chosen = 0.65 * blockMax + 0.35 * mean;
        }
        out[oz * outSlice + oy * outX + ox] = clampInt16(chosen);
      }
    }
  }

  return {
    data: out,
    dims: [outX, outY, outZ],
    spacing: [spacing[0] * fx, spacing[1] * fy, spacing[2] * fz],
  };
}

function computeMinMax(data: Int16Array): { minVal: number; maxVal: number } {
  let minVal = 32767;
  let maxVal = -32768;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }
  if (minVal > maxVal) return { minVal: 0, maxVal: 0 };
  return { minVal, maxVal };
}

function buildVolumeStatsAndDefaults(
  data: Int16Array,
  modalityHint?: ImagingModality,
  explicitWindow?: number,
  explicitLevel?: number
): {
  modality: ImagingModality;
  minVal: number;
  maxVal: number;
  defaultWindow: number;
  defaultLevel: number;
  vesselThresholdDefault: number;
} {
  const { minVal, maxVal } = computeMinMax(data);
  const looksLikeCt = minVal <= -350;
  const modality: ImagingModality = modalityHint ?? (looksLikeCt ? 'CTA' : 'TOF-MRA');

  if (modality === 'CTA' || modality === '3DRA') {
    return {
      modality,
      minVal,
      maxVal,
      defaultWindow: explicitWindow && explicitWindow > 20 ? explicitWindow : 700,
      defaultLevel: explicitLevel !== undefined && Number.isFinite(explicitLevel) ? explicitLevel : 200,
      vesselThresholdDefault: 210,
    };
  }

  const span = Math.max(100, maxVal - minVal);
  return {
    modality,
    minVal,
    maxVal,
    defaultWindow: explicitWindow && explicitWindow > 20 ? explicitWindow : Math.round(span * 0.8),
    defaultLevel:
      explicitLevel !== undefined && Number.isFinite(explicitLevel)
        ? explicitLevel
        : Math.round(minVal + span * 0.42),
    vesselThresholdDefault: Math.round(minVal + span * 0.46),
  };
}

// ---------------------------------------------------------------------------
// 1. Real Browser-Native NIfTI-1 (.nii / .nii.gz) Parser
// ---------------------------------------------------------------------------

async function gunzipIfNeeded(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const bytes = new Uint8Array(buffer);
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Gzip decompression (DecompressionStream) is unavailable in this runtime.');
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return await new Response(stream).arrayBuffer();
  }
  return buffer;
}

export async function parseNiftiBuffer(
  rawBuffer: ArrayBuffer,
  fileName = 'scan.nii'
): Promise<MedicalVolume> {
  const buffer = await gunzipIfNeeded(rawBuffer);
  if (buffer.byteLength < 348) {
    throw new Error(`Invalid NIfTI file "${fileName}": file smaller than 348-byte header.`);
  }

  const view = new DataView(buffer);
  const hdrLE = view.getInt32(0, true);
  const hdrBE = view.getInt32(0, false);

  let littleEndian: boolean;
  if (hdrLE === 348) {
    littleEndian = true;
  } else if (hdrBE === 348) {
    littleEndian = false;
  } else {
    throw new Error(
      `Unsupported NIfTI header size (${hdrLE}/${hdrBE}). Expected NIfTI-1 (348 bytes).`
    );
  }

  const nx = Math.max(1, view.getInt16(42, littleEndian));
  const ny = Math.max(1, view.getInt16(44, littleEndian));
  const nz = Math.max(1, view.getInt16(46, littleEndian));

  const datatype = view.getInt16(70, littleEndian);
  const dxRaw = Math.abs(view.getFloat32(80, littleEndian));
  const dyRaw = Math.abs(view.getFloat32(84, littleEndian));
  const dzRaw = Math.abs(view.getFloat32(88, littleEndian));
  const dx = Number.isFinite(dxRaw) && dxRaw > 0.05 && dxRaw < 25 ? dxRaw : 1.0;
  const dy = Number.isFinite(dyRaw) && dyRaw > 0.05 && dyRaw < 25 ? dyRaw : 1.0;
  const dz = Number.isFinite(dzRaw) && dzRaw > 0.05 && dzRaw < 25 ? dzRaw : 1.0;

  const voxOffsetRaw = view.getFloat32(108, littleEndian);
  const voxOffset =
    Number.isFinite(voxOffsetRaw) && voxOffsetRaw >= 348 ? Math.floor(voxOffsetRaw) : 352;

  const sclSlopeRaw = view.getFloat32(112, littleEndian);
  const sclInterRaw = view.getFloat32(116, littleEndian);
  const slope = Number.isFinite(sclSlopeRaw) && sclSlopeRaw !== 0 ? sclSlopeRaw : 1.0;
  const inter = Number.isFinite(sclInterRaw) ? sclInterRaw : 0.0;

  const voxelCount = nx * ny * nz;
  const bytesPerVoxel =
    datatype === 2 || datatype === 256
      ? 1
      : datatype === 4 || datatype === 512
        ? 2
        : datatype === 8 || datatype === 16
          ? 4
          : datatype === 64
            ? 8
            : 2;

  if (voxOffset + voxelCount * bytesPerVoxel > buffer.byteLength) {
    throw new Error(
      `NIfTI voxel payload truncated: expected ${voxelCount * bytesPerVoxel} bytes at offset ${voxOffset}, got ${buffer.byteLength - voxOffset}.`
    );
  }

  const rawFloat = new Float32Array(voxelCount);
  let rawMin = Infinity;
  let rawMax = -Infinity;

  let offset = voxOffset;
  for (let i = 0; i < voxelCount; i++) {
    let val = 0;
    switch (datatype) {
      case 2: // UINT8
        val = view.getUint8(offset);
        offset += 1;
        break;
      case 256: // INT8
        val = view.getInt8(offset);
        offset += 1;
        break;
      case 4: // INT16
        val = view.getInt16(offset, littleEndian);
        offset += 2;
        break;
      case 512: // UINT16
        val = view.getUint16(offset, littleEndian);
        offset += 2;
        break;
      case 8: // INT32
        val = view.getInt32(offset, littleEndian);
        offset += 4;
        break;
      case 16: // FLOAT32
        val = view.getFloat32(offset, littleEndian);
        offset += 4;
        break;
      case 64: // FLOAT64
        val = view.getFloat64(offset, littleEndian);
        offset += 8;
        break;
      default:
        val = view.getInt16(offset, littleEndian);
        offset += 2;
        break;
    }
    const scaled = Number.isFinite(val) ? val * slope + inter : 0;
    rawFloat[i] = scaled;
    if (scaled < rawMin) rawMin = scaled;
    if (scaled > rawMax) rawMax = scaled;
  }

  // Normalize floating-point [0..1] volumes up to [0..1000] so Int16 retains full precision
  const needsUnitScale =
    (datatype === 16 || datatype === 64) && rawMax - rawMin > 0 && rawMax - rawMin <= 5.0;
  const scaleToInt16 = needsUnitScale ? 1000 / (rawMax - rawMin) : 1;
  const shiftToInt16 = needsUnitScale ? -rawMin : 0;

  const fullData = new Int16Array(voxelCount);
  for (let i = 0; i < voxelCount; i++) {
    fullData[i] = clampInt16((rawFloat[i] + shiftToInt16) * scaleToInt16);
  }

  const isCta = rawMin <= -350;
  const down = downsampleVolumeIfNeeded(fullData, [nx, ny, nz], [dx, dy, dz], isCta);
  const stats = buildVolumeStatsAndDefaults(down.data);

  const origin: Vec3 = {
    x: -((down.dims[0] - 1) * down.spacing[0]) * 0.5,
    y: -((down.dims[1] - 1) * down.spacing[1]) * 0.5,
    z: -((down.dims[2] - 1) * down.spacing[2]) * 0.5,
  };

  const cleanLabel = fileName.replace(/\.(nii\.gz|nii)$/i, '');

  return {
    id: `nifti_${cleanLabel}_${Date.now()}`,
    modality: stats.modality,
    patientLabel: cleanLabel.toUpperCase().slice(0, 32),
    dims: down.dims,
    spacing: down.spacing,
    origin,
    data: down.data,
    minVal: stats.minVal,
    maxVal: stats.maxVal,
    defaultWindow: stats.defaultWindow,
    defaultLevel: stats.defaultLevel,
    vesselThresholdDefault: stats.vesselThresholdDefault,
  };
}

// ---------------------------------------------------------------------------
// 2. Real Browser-Native DICOM (.dcm) Single & Multi-Slice Series Parser
// ---------------------------------------------------------------------------

const LONG_EXPLICIT_VRS = new Set([
  'OB',
  'OD',
  'OF',
  'OL',
  'OW',
  'SQ',
  'UC',
  'UN',
  'UR',
  'UT',
]);

const KNOWN_EXPLICIT_VRS = new Set([
  'AE', 'AS', 'AT', 'CS', 'DA', 'DS', 'DT', 'FL', 'FD', 'IS', 'LO', 'LT',
  'OB', 'OD', 'OF', 'OL', 'OW', 'PN', 'SH', 'SL', 'SQ', 'SS', 'ST', 'TM',
  'UC', 'UI', 'UL', 'UN', 'UR', 'US', 'UT',
]);

interface ParsedDicomSlice {
  name: string;
  rows: number;
  cols: number;
  bitsAllocated: number;
  pixelRepresentation: number;
  rescaleSlope: number;
  rescaleIntercept: number;
  sliceLocation: number | null;
  imagePositionZ: number | null;
  instanceNumber: number | null;
  pixelSpacing: [number, number];
  sliceThickness: number | null;
  spacingBetweenSlices: number | null;
  windowCenter?: number;
  windowWidth?: number;
  modalityCode: string;
  patientName: string;
  frames: Int16Array[];
}

function readAscii(bytes: Uint8Array, offset: number, length: number): string {
  const end = Math.min(bytes.length, offset + length);
  let out = '';
  for (let i = offset; i < end; i++) {
    const ch = bytes[i];
    if (ch === 0) break;
    out += String.fromCharCode(ch);
  }
  return out.trim();
}

function parseNumberList(s: string): number[] {
  return s
    .split('\\')
    .map((part) => Number.parseFloat(part.trim()))
    .filter((n) => Number.isFinite(n));
}

function parseSingleDicomSlice(buffer: ArrayBuffer, name: string): ParsedDicomSlice {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);

  let pos = 0;
  let hasDicmPreamble = false;
  if (bytes.length > 132 && readAscii(bytes, 128, 4) === 'DICM') {
    pos = 132;
    hasDicmPreamble = true;
  }

  let explicitVR = hasDicmPreamble;
  let littleEndian = true;
  let transferSyntax = '';

  let rows = 0;
  let cols = 0;
  let bitsAllocated = 16;
  let pixelRepresentation = 0;
  let rescaleSlope = 1;
  let rescaleIntercept = 0;
  let sliceLocation: number | null = null;
  let imagePositionZ: number | null = null;
  let instanceNumber: number | null = null;
  let pixelSpacing: [number, number] = [0.8, 0.8];
  let sliceThickness: number | null = null;
  let spacingBetweenSlices: number | null = null;
  let windowCenter: number | undefined;
  let windowWidth: number | undefined;
  let modalityCode = 'CT';
  let patientName = '';
  let numberOfFrames = 1;
  let samplesPerPixel = 1;

  let pixelDataOffset = -1;
  let pixelDataLength = 0;

  while (pos + 8 <= bytes.length) {
    const group = view.getUint16(pos, group0002LE(pos, bytes, view, littleEndian));
    const isMeta = group === 0x0002;
    const tagLE = isMeta ? true : littleEndian;
    const grp = view.getUint16(pos, tagLE);
    const elem = view.getUint16(pos + 2, tagLE);
    pos += 4;

    // Handle sequence / item delimiter tags safely
    if (grp === 0xfffe) {
      if (pos + 4 > bytes.length) break;
      const itemLen = view.getUint32(pos, tagLE);
      pos += 4;
      if (elem === 0xe000 && itemLen !== 0xffffffff && itemLen < bytes.length - pos) {
        // Enter or skip item; for top-level parsing just continue
      }
      continue;
    }

    // Determine whether this element uses Explicit VR or Implicit VR
    let useExplicit = isMeta || explicitVR;
    let vr = '';
    if (useExplicit && pos + 2 <= bytes.length) {
      const candidateVr = String.fromCharCode(bytes[pos], bytes[pos + 1]);
      if (KNOWN_EXPLICIT_VRS.has(candidateVr)) {
        vr = candidateVr;
      } else {
        useExplicit = false;
      }
    }

    let valLen = 0;
    if (useExplicit) {
      pos += 2;
      if (LONG_EXPLICIT_VRS.has(vr)) {
        pos += 2; // reserved 2 bytes
        if (pos + 4 > bytes.length) break;
        valLen = view.getUint32(pos, tagLE);
        pos += 4;
      } else {
        if (pos + 2 > bytes.length) break;
        valLen = view.getUint16(pos, tagLE);
        pos += 2;
      }
    } else {
      if (pos + 4 > bytes.length) break;
      valLen = view.getUint32(pos, tagLE);
      pos += 4;
    }

    // Undefined length (0xFFFFFFFF): skip sequence or read encapsulated pixel data
    if (valLen === 0xffffffff) {
      if (grp === 0x7fe0 && elem === 0x0010) {
        // Encapsulated pixel data: find first non-empty item (FFFE,E000)
        pixelDataOffset = pos;
        pixelDataLength = bytes.length - pos;
        break;
      }
      // Skip until Sequence Delimitation Item (FFFE,E0DD)
      let depth = 1;
      while (pos + 8 <= bytes.length && depth > 0) {
        const g2 = view.getUint16(pos, tagLE);
        const e2 = view.getUint16(pos + 2, tagLE);
        if (g2 === 0xfffe && e2 === 0xe0dd) {
          pos += 8;
          depth -= 1;
        } else if (g2 === 0xfffe && e2 === 0xe000) {
          const l2 = view.getUint32(pos + 4, tagLE);
          pos += 8;
          if (l2 !== 0xffffffff) pos += l2;
        } else if (g2 === 0xfffe && e2 === 0xe00d) {
          pos += 8;
        } else {
          pos += 2;
        }
      }
      continue;
    }

    if (pos + valLen > bytes.length) {
      // Allow truncated trailing pixel data to be partially read
      if (grp === 0x7fe0 && elem === 0x0010) {
        pixelDataOffset = pos;
        pixelDataLength = bytes.length - pos;
      }
      break;
    }

    const tag = (grp << 16) | elem;

    switch (tag) {
      case 0x00020010: {
        transferSyntax = readAscii(bytes, pos, valLen);
        if (transferSyntax === '1.2.840.10008.1.2') {
          explicitVR = false;
          littleEndian = true;
        } else if (transferSyntax === '1.2.840.10008.1.2.2') {
          explicitVR = true;
          littleEndian = false;
        } else {
          explicitVR = true;
          littleEndian = true;
        }
        break;
      }
      case 0x00080060:
        modalityCode = readAscii(bytes, pos, valLen).toUpperCase() || 'CT';
        break;
      case 0x00100010:
        patientName = readAscii(bytes, pos, valLen).replace(/\^+/g, ' ').trim();
        break;
      case 0x00180050: {
        const v = Number.parseFloat(readAscii(bytes, pos, valLen));
        if (Number.isFinite(v) && v > 0) sliceThickness = v;
        break;
      }
      case 0x00180088: {
        const v = Number.parseFloat(readAscii(bytes, pos, valLen));
        if (Number.isFinite(v) && v > 0) spacingBetweenSlices = Math.abs(v);
        break;
      }
      case 0x00200013: {
        const v = Number.parseInt(readAscii(bytes, pos, valLen), 10);
        if (Number.isFinite(v)) instanceNumber = v;
        break;
      }
      case 0x00200032: {
        const nums = parseNumberList(readAscii(bytes, pos, valLen));
        if (nums.length >= 3) imagePositionZ = nums[2];
        break;
      }
      case 0x00201041: {
        const v = Number.parseFloat(readAscii(bytes, pos, valLen));
        if (Number.isFinite(v)) sliceLocation = v;
        break;
      }
      case 0x00280002:
        if (valLen >= 2) samplesPerPixel = view.getUint16(pos, tagLE);
        break;
      case 0x00280008: {
        const v = Number.parseInt(readAscii(bytes, pos, valLen), 10);
        if (Number.isFinite(v) && v > 0) numberOfFrames = v;
        break;
      }
      case 0x00280010:
        if (valLen >= 2) rows = view.getUint16(pos, tagLE);
        break;
      case 0x00280011:
        if (valLen >= 2) cols = view.getUint16(pos, tagLE);
        break;
      case 0x00280030: {
        const nums = parseNumberList(readAscii(bytes, pos, valLen));
        if (nums.length >= 2 && nums[0] > 0 && nums[1] > 0) {
          pixelSpacing = [nums[1], nums[0]]; // [dx (col), dy (row)]
        }
        break;
      }
      case 0x00280100:
        if (valLen >= 2) bitsAllocated = view.getUint16(pos, tagLE);
        break;
      case 0x00280103:
        if (valLen >= 2) pixelRepresentation = view.getUint16(pos, tagLE);
        break;
      case 0x00281050: {
        const nums = parseNumberList(readAscii(bytes, pos, valLen));
        if (nums.length >= 1) windowCenter = nums[0];
        break;
      }
      case 0x00281051: {
        const nums = parseNumberList(readAscii(bytes, pos, valLen));
        if (nums.length >= 1) windowWidth = nums[0];
        break;
      }
      case 0x00281052: {
        const v = Number.parseFloat(readAscii(bytes, pos, valLen));
        if (Number.isFinite(v)) rescaleIntercept = v;
        break;
      }
      case 0x00281053: {
        const v = Number.parseFloat(readAscii(bytes, pos, valLen));
        if (Number.isFinite(v) && v !== 0) rescaleSlope = v;
        break;
      }
      case 0x7fe00010:
        pixelDataOffset = pos;
        pixelDataLength = valLen;
        break;
      default:
        break;
    }

    pos += valLen;
    if (pixelDataOffset >= 0) break;
  }

  if (rows <= 0 || cols <= 0 || pixelDataOffset < 0) {
    throw new Error(`DICOM file "${name}" is missing required image dimensions or PixelData.`);
  }

  const pixelsPerFrame = rows * cols;
  const bytesPerSample = bitsAllocated <= 8 ? 1 : 2;
  const strideBytes = bytesPerSample * Math.max(1, samplesPerPixel);
  const availFrames = Math.max(
    1,
    Math.min(numberOfFrames, Math.floor(pixelDataLength / (pixelsPerFrame * strideBytes)) || 1)
  );

  const frames: Int16Array[] = [];
  for (let f = 0; f < availFrames; f++) {
    const frameOut = new Int16Array(pixelsPerFrame);
    const frameBase = pixelDataOffset + f * pixelsPerFrame * strideBytes;
    for (let i = 0; i < pixelsPerFrame; i++) {
      const pOff = frameBase + i * strideBytes;
      if (pOff + bytesPerSample > bytes.length) break;
      let raw = 0;
      if (bytesPerSample === 1) {
        raw = pixelRepresentation === 1 ? view.getInt8(pOff) : view.getUint8(pOff);
      } else {
        raw =
          pixelRepresentation === 1
            ? view.getInt16(pOff, littleEndian)
            : view.getUint16(pOff, littleEndian);
      }
      frameOut[i] = clampInt16(raw * rescaleSlope + rescaleIntercept);
    }
    frames.push(frameOut);
  }

  return {
    name,
    rows,
    cols,
    bitsAllocated,
    pixelRepresentation,
    rescaleSlope,
    rescaleIntercept,
    sliceLocation,
    imagePositionZ,
    instanceNumber,
    pixelSpacing,
    sliceThickness,
    spacingBetweenSlices,
    windowCenter,
    windowWidth,
    modalityCode,
    patientName,
    frames,
  };
}

function group0002LE(pos: number, bytes: Uint8Array, view: DataView, fallbackLE: boolean): boolean {
  if (pos + 2 > bytes.length) return fallbackLE;
  if (view.getUint16(pos, true) === 0x0002) return true;
  return fallbackLE;
}

export function parseDicomBuffers(
  inputs: Array<{ name: string; buffer: ArrayBuffer }>
): MedicalVolume {
  if (inputs.length === 0) {
    throw new Error('No DICOM files provided.');
  }

  const slices = inputs.map((item) => parseSingleDicomSlice(item.buffer, item.name));

  // Sort slices cleanly by spatial Z position, then SliceLocation, InstanceNumber, or filename
  slices.sort((a, b) => {
    if (a.imagePositionZ !== null && b.imagePositionZ !== null && a.imagePositionZ !== b.imagePositionZ) {
      return a.imagePositionZ - b.imagePositionZ;
    }
    if (a.sliceLocation !== null && b.sliceLocation !== null && a.sliceLocation !== b.sliceLocation) {
      return a.sliceLocation - b.sliceLocation;
    }
    if (a.instanceNumber !== null && b.instanceNumber !== null && a.instanceNumber !== b.instanceNumber) {
      return a.instanceNumber - b.instanceNumber;
    }
    return a.name.localeCompare(b.name, undefined, { numeric: true });
  });

  const first = slices[0];
  const nx = first.cols;
  const ny = first.rows;

  // Flatten multi-frame or multi-file slices
  const allFrames: Int16Array[] = [];
  for (const s of slices) {
    if (s.cols !== nx || s.rows !== ny) continue;
    for (const f of s.frames) allFrames.push(f);
  }

  // If single 2D DICOM slice, pad softly to 5 slices so MPR/3D views work cleanly
  let nz = allFrames.length;
  let flatData: Int16Array;
  const sliceSize = nx * ny;
  if (nz === 1) {
    nz = 5;
    flatData = new Int16Array(sliceSize * nz);
    for (let z = 0; z < nz; z++) {
      const weight = 1 - Math.abs(z - 2) * 0.12;
      const dstOff = z * sliceSize;
      for (let i = 0; i < sliceSize; i++) {
        flatData[dstOff + i] = clampInt16(allFrames[0][i] * weight);
      }
    }
  } else {
    flatData = new Int16Array(sliceSize * nz);
    for (let z = 0; z < nz; z++) {
      flatData.set(allFrames[z], z * sliceSize);
    }
  }

  // Determine Z spacing from slice positions or thickness tags
  let dz = first.spacingBetweenSlices ?? first.sliceThickness ?? 1.5;
  if (slices.length >= 2) {
    const diffs: number[] = [];
    for (let i = 1; i < slices.length; i++) {
      const z0 = slices[i - 1].imagePositionZ ?? slices[i - 1].sliceLocation;
      const z1 = slices[i].imagePositionZ ?? slices[i].sliceLocation;
      if (z0 !== null && z1 !== null) {
        const d = Math.abs(z1 - z0);
        if (d > 0.05 && d < 25) diffs.push(d);
      }
    }
    if (diffs.length > 0) {
      diffs.sort((a, b) => a - b);
      dz = diffs[Math.floor(diffs.length / 2)];
    }
  }

  const dx = clamp(first.pixelSpacing[0], 0.15, 10);
  const dy = clamp(first.pixelSpacing[1], 0.15, 10);

  let modalityHint: ImagingModality = 'CTA';
  if (first.modalityCode === 'MR' || first.modalityCode === 'MRA') modalityHint = 'TOF-MRA';
  else if (first.modalityCode === 'XA' || first.modalityCode === 'RF') modalityHint = '2D-ANGIO';
  else if (first.modalityCode === '3DRA') modalityHint = '3DRA';

  const down = downsampleVolumeIfNeeded(
    flatData,
    [nx, ny, nz],
    [dx, dy, dz],
    modalityHint === 'CTA' || modalityHint === '3DRA'
  );
  const stats = buildVolumeStatsAndDefaults(
    down.data,
    modalityHint,
    first.windowWidth,
    first.windowCenter
  );

  const origin: Vec3 = {
    x: -((down.dims[0] - 1) * down.spacing[0]) * 0.5,
    y: -((down.dims[1] - 1) * down.spacing[1]) * 0.5,
    z: -((down.dims[2] - 1) * down.spacing[2]) * 0.5,
  };

  const label =
    first.patientName ||
    first.name.replace(/\.dcm$/i, '').toUpperCase().slice(0, 28) ||
    'DICOM IMPORT';

  return {
    id: `dicom_${Date.now()}`,
    modality: stats.modality,
    patientLabel: label,
    dims: down.dims,
    spacing: down.spacing,
    origin,
    data: down.data,
    minVal: stats.minVal,
    maxVal: stats.maxVal,
    defaultWindow: stats.defaultWindow,
    defaultLevel: stats.defaultLevel,
    vesselThresholdDefault: stats.vesselThresholdDefault,
  };
}

// ---------------------------------------------------------------------------
// 3. Real 2D CTA / MIP / Angiogram (.png, .jpg, .jpeg, .webp) Importer
// ---------------------------------------------------------------------------

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(new Error(`Failed to read image file "${file.name}".`));
    reader.readAsDataURL(file);
  });
}

function loadImageElement(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode 2D angiogram/CTA image.'));
    img.src = dataUrl;
  });
}

async function parse2DImageFile(file: File): Promise<MedicalVolume> {
  const dataUrl = await readFileAsDataUrl(file);
  const img = await loadImageElement(dataUrl);

  const maxSide = 128;
  const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 128, img.naturalHeight || 128));
  const w = Math.max(16, Math.round((img.naturalWidth || 128) * scale));
  const h = Math.max(16, Math.round((img.naturalHeight || 128) * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Unable to acquire 2D canvas context for image import.');
  ctx.drawImage(img, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;

  // Compute grayscale luminance 0..255 and detect dark-on-light DSA vs bright-on-dark MIP
  const lum = new Float32Array(w * h);
  let borderSum = 0;
  let borderCount = 0;
  let minLum = 255;
  let maxLum = 0;

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const idx = (r * w + c) * 4;
      const g = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
      lum[r * w + c] = g;
      if (g < minLum) minLum = g;
      if (g > maxLum) maxLum = g;
      if (r < 3 || r >= h - 3 || c < 3 || c >= w - 3) {
        borderSum += g;
        borderCount += 1;
      }
    }
  }

  const borderMean = borderCount > 0 ? borderSum / borderCount : 128;
  const isDarkOnLightDsa = borderMean > 135 && minLum < borderMean - 30;
  const range = Math.max(20, maxLum - minLum);

  // Store 2D coronal/AP image as a thin LPS slab: dims = [nx=w, ny=7, nz=h]
  // Row 0 (top of image) maps to iz = h - 1 (Superior +Z), so coronal MPR is upright!
  const ny = 7;
  const nx = w;
  const nz = h;
  const data = new Int16Array(nx * ny * nz);
  const sliceStride = nx * ny;
  const yCenter = Math.floor(ny / 2);

  for (let r = 0; r < h; r++) {
    const iz = nz - 1 - r;
    const zOff = iz * sliceStride;
    for (let c = 0; c < w; c++) {
      const rawG = lum[r * w + c];
      const norm = isDarkOnLightDsa
        ? clamp((borderMean - rawG) / Math.max(30, borderMean - minLum), 0, 1)
        : clamp((rawG - minLum) / range, 0, 1);
      const peakVal = norm * 620;

      for (let iy = 0; iy < ny; iy++) {
        const dyDist = Math.abs(iy - yCenter);
        const depthAtten = Math.exp(-(dyDist * dyDist) / 4.5);
        data[zOff + iy * nx + c] = clampInt16(peakVal * depthAtten);
      }
    }
  }

  const pxMm = 170 / Math.max(nx, nz);
  const spacing: [number, number, number] = [pxMm, 2.4, pxMm];
  const origin: Vec3 = {
    x: -((nx - 1) * spacing[0]) * 0.5,
    y: -((ny - 1) * spacing[1]) * 0.5,
    z: -((nz - 1) * spacing[2]) * 0.5 + 10,
  };

  const { minVal, maxVal } = computeMinMax(data);
  const label = file.name.replace(/\.(png|jpe?g|webp)$/i, '').toUpperCase().slice(0, 28);

  return {
    id: `img2d_${Date.now()}`,
    modality: '2D-ANGIO',
    patientLabel: label || '2D ANGIO IMPORT',
    dims: [nx, ny, nz],
    spacing,
    origin,
    data,
    minVal,
    maxVal,
    defaultWindow: 520,
    defaultLevel: 240,
    vesselThresholdDefault: 235,
    source2DImageUrl: dataUrl,
  };
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

function isNiftiName(name: string): boolean {
  return /\.(nii|nii\.gz)$/i.test(name);
}

function isImage2DName(name: string, type: string): boolean {
  return /\.(png|jpe?g|webp|bmp)$/i.test(name) || type.startsWith('image/');
}

function isDicomName(name: string, type: string): boolean {
  return /\.(dcm|dicom|ima)$/i.test(name) || type === 'application/dicom';
}

export async function parseMedicalFiles(files: File[]): Promise<ParsedMedicalResult> {
  if (!files || files.length === 0) {
    throw new Error('No medical imaging files selected.');
  }

  // 1. Check for NIfTI (.nii / .nii.gz)
  const niftiFile = files.find((f) => isNiftiName(f.name));
  if (niftiFile) {
    const buffer = await niftiFile.arrayBuffer();
    const volume = await parseNiftiBuffer(buffer, niftiFile.name);
    const [nx, ny, nz] = volume.dims;
    return {
      volume,
      detectedFormat: 'NIFTI',
      summary: `Loaded NIfTI-1 ${volume.modality} volume (${nx}×${ny}×${nz}, ${volume.spacing[0].toFixed(1)}×${volume.spacing[1].toFixed(1)}×${volume.spacing[2].toFixed(1)} mm) from ${niftiFile.name}.`,
    };
  }

  // 2. Check for 2D Angiogram / CTA MIP image
  const imgFile = files.find((f) => isImage2DName(f.name, f.type));
  if (imgFile && !files.some((f) => isDicomName(f.name, f.type))) {
    const volume = await parse2DImageFile(imgFile);
    return {
      volume,
      detectedFormat: 'IMAGE_2D',
      summary: `Loaded 2D Angio/MIP image (${volume.dims[0]}×${volume.dims[2]} slab) from ${imgFile.name}.`,
    };
  }

  // 3. Otherwise treat as DICOM series (single or multi-slice .dcm / extensionless DICOM)
  const dicomFiles = files.filter((f) => isDicomName(f.name, f.type));
  const targetFiles = dicomFiles.length > 0 ? dicomFiles : files;
  const loaded = await Promise.all(
    targetFiles.map(async (f) => ({
      name: f.name,
      buffer: await f.arrayBuffer(),
    }))
  );

  // Verify magic bytes in case an extensionless NIfTI was uploaded
  if (loaded.length === 1 && loaded[0].buffer.byteLength >= 348) {
    const bytes = new Uint8Array(loaded[0].buffer);
    const view = new DataView(loaded[0].buffer);
    const isGzip = bytes[0] === 0x1f && bytes[1] === 0x8b;
    const isNiftiHdr = view.getInt32(0, true) === 348 || view.getInt32(0, false) === 348;
    if (isGzip || isNiftiHdr) {
      const volume = await parseNiftiBuffer(loaded[0].buffer, loaded[0].name);
      return {
        volume,
        detectedFormat: 'NIFTI',
        summary: `Loaded NIfTI-1 ${volume.modality} volume (${volume.dims.join('×')}) from ${loaded[0].name}.`,
      };
    }
  }

  const volume = parseDicomBuffers(loaded);
  return {
    volume,
    detectedFormat: 'DICOM',
    summary: `Loaded DICOM ${volume.modality} series (${loaded.length} file${loaded.length === 1 ? '' : 's'} → ${volume.dims.join('×')} volume, ${volume.spacing[0].toFixed(1)}×${volume.spacing[1].toFixed(1)}×${volume.spacing[2].toFixed(1)} mm).`,
  };
}
