import type { CArmAngles, MedicalVolume, Vec3 } from '../types/simulation';

/**
 * Perspective C-Arm X-ray camera geometry in DICOM LPS coordinates (mm).
 *
 * Coordinate convention:
 *   +X = Patient Left   (viewer right at AP 0°)
 *   +Y = Patient Post.  (viewer right at Left Lateral LAO +90°)
 *   +Z = Patient Sup.   (viewer up on AP & Lateral)
 *
 * Beam geometry:
 *   Under-table X-ray focal spot (sourcePos) -> Patient Isocenter -> Flat-panel Detector (detectorCenter)
 *   SOD = 750 mm, SID = 1150 mm (authentic Siemens Artis / Philips Azurion neuro biplane geometry).
 */
export interface CArmProjectionCamera {
  angles: CArmAngles;
  width: number;
  height: number;
  sod: number;
  sid: number;
  fovMm: number;
  pxPerMmAtIso: number;
  pxPerDetMm: number;
  isocenter: Vec3;
  sourcePos: Vec3;
  detectorCenter: Vec3;
  /** Unit vector pointing toward screen right (+canvas X) */
  u: Vec3;
  /** Unit vector pointing toward screen up (-canvas Y) */
  v: Vec3;
  /** Unit vector along X-ray beam from focal spot toward flat-panel detector */
  beamDir: Vec3;
}

export interface ProjectedPoint2D {
  x: number;
  y: number;
  depth: number;
  scalePxPerMm: number;
  visible: boolean;
}

const DEFAULT_SOD_MM = 750;
const DEFAULT_SID_MM = 1150;
const DEG2RAD = Math.PI / 180;

export function createCArmCamera(
  angles: CArmAngles,
  width: number,
  height: number
): CArmProjectionCamera {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const sod = DEFAULT_SOD_MM;
  const sid = DEFAULT_SID_MM;

  const theta = angles.laoRao * DEG2RAD;
  const phi = angles.cranCaud * DEG2RAD;

  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);
  const cosP = Math.cos(phi);
  const sinP = Math.sin(phi);

  // Horizontal screen-right axis u:
  // AP (0°): (+1, 0, 0) = +X (Patient Left -> viewer right)
  // LAO (+90°): (0, +1, 0) = +Y (Patient Posterior -> viewer right)
  const u: Vec3 = { x: cosT, y: sinT, z: 0 };

  // Horizontal beam direction before cranial/caudal tilt:
  // AP (0°): (0, -1, 0) (source posterior +Y, detector anterior -Y)
  // LAO (+90°): (+1, 0, 0) (source right -X, detector left +X)
  const bx0 = sinT;
  const by0 = -cosT;

  // Cranial (+phi) tilts detector superiorly (+Z) and tube inferiorly (-Z)
  const beamDir: Vec3 = {
    x: cosP * bx0,
    y: cosP * by0,
    z: sinP,
  };

  // Screen-up axis v orthogonal to u and beamDir (u x v = beamDir)
  const v: Vec3 = {
    x: -sinP * bx0,
    y: -sinP * by0,
    z: cosP,
  };

  // Pan shifts the effective viewing center in detector plane coordinates so positive panX
  // shifts anatomy right (+canvas X) and positive panY shifts anatomy down (+canvas Y).
  const isocenter: Vec3 = {
    x: -angles.panX * u.x + angles.panY * v.x,
    y: -angles.panX * u.y + angles.panY * v.y,
    z: -angles.panX * u.z + angles.panY * v.z,
  };

  const sourcePos: Vec3 = {
    x: isocenter.x - beamDir.x * sod,
    y: isocenter.y - beamDir.y * sod,
    z: isocenter.z - beamDir.z * sod,
  };

  const isoToDet = sid - sod;
  const detectorCenter: Vec3 = {
    x: isocenter.x + beamDir.x * isoToDet,
    y: isocenter.y + beamDir.y * isoToDet,
    z: isocenter.z + beamDir.z * isoToDet,
  };

  const fovMm = Math.max(40, angles.fovCm * 10);
  const minDim = Math.min(safeW, safeH);
  const pxPerMmAtIso = minDim / fovMm;
  const pxPerDetMm = pxPerMmAtIso * (sod / sid);

  return {
    angles,
    width: safeW,
    height: safeH,
    sod,
    sid,
    fovMm,
    pxPerMmAtIso,
    pxPerDetMm,
    isocenter,
    sourcePos,
    detectorCenter,
    u,
    v,
    beamDir,
  };
}

export function projectPoint3DTo2D(
  point: Vec3,
  camera: CArmProjectionCamera
): ProjectedPoint2D {
  const rx = point.x - camera.sourcePos.x;
  const ry = point.y - camera.sourcePos.y;
  const rz = point.z - camera.sourcePos.z;

  const depth =
    rx * camera.beamDir.x + ry * camera.beamDir.y + rz * camera.beamDir.z;

  if (depth <= 40) {
    return { x: -9999, y: -9999, depth, scalePxPerMm: 0, visible: false };
  }

  const pu = rx * camera.u.x + ry * camera.u.y + rz * camera.u.z;
  const pv = rx * camera.v.x + ry * camera.v.y + rz * camera.v.z;

  const scalePxPerMm = (camera.sod / depth) * camera.pxPerMmAtIso;
  const x = camera.width * 0.5 + pu * scalePxPerMm;
  const y = camera.height * 0.5 - pv * scalePxPerMm;

  const margin = 120;
  const visible =
    x >= -margin &&
    x <= camera.width + margin &&
    y >= -margin &&
    y <= camera.height + margin;

  return { x, y, depth, scalePxPerMm, visible };
}

// ============================================================================
// LRU Cache for DRR Buffers
// ============================================================================

const DRR_CACHE_MAX = 48;
const drrCache = new Map<string, ImageData>();

function makeCacheKey(
  volume: MedicalVolume | null,
  angles: CArmAngles,
  width: number,
  height: number
): string {
  const volId = volume ? volume.id : 'none';
  const qLao = Math.round(angles.laoRao * 2) / 2;
  const qCran = Math.round(angles.cranCaud * 2) / 2;
  const qFov = Math.round(angles.fovCm * 4) / 4;
  const qPanX = Math.round(angles.panX);
  const qPanY = Math.round(angles.panY);
  return `${volId}|${qLao}|${qCran}|${qFov}|${qPanX}|${qPanY}|${width}x${height}`;
}

function getCachedDRR(key: string): ImageData | undefined {
  const hit = drrCache.get(key);
  if (hit) {
    // Refresh LRU order
    drrCache.delete(key);
    drrCache.set(key, hit);
  }
  return hit;
}

function setCachedDRR(key: string, img: ImageData): void {
  if (drrCache.size >= DRR_CACHE_MAX) {
    const oldestKey = drrCache.keys().next().value;
    if (oldestKey !== undefined) {
      drrCache.delete(oldestKey);
    }
  }
  drrCache.set(key, img);
}

// ============================================================================
// Fast Ray-Box Intersection & Volume Trilinear Sampling
// ============================================================================

function intersectRayAABB(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number
): [number, number] | null {
  let tmin = 0;
  let tmax = 1e9;

  if (Math.abs(dx) < 1e-7) {
    if (ox < minX || ox > maxX) return null;
  } else {
    const inv = 1 / dx;
    let t1 = (minX - ox) * inv;
    let t2 = (maxX - ox) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  }

  if (Math.abs(dy) < 1e-7) {
    if (oy < minY || oy > maxY) return null;
  } else {
    const inv = 1 / dy;
    let t1 = (minY - oy) * inv;
    let t2 = (maxY - oy) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  }

  if (Math.abs(dz) < 1e-7) {
    if (oz < minZ || oz > maxZ) return null;
  } else {
    const inv = 1 / dz;
    let t1 = (minZ - oz) * inv;
    let t2 = (maxZ - oz) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  }

  return [tmin, tmax];
}

/**
 * Evaluate analytical cranial & upper-cervical anatomical linear attenuation μ (1/mm)
 * at a 3D LPS coordinate (x, y, z) in mm.
 *
 * Models authentic radiographic cranial landmarks in LPS mm centered around Sella Turcica (0, 0, 0):
 * - Cranial vault (outer/inner cortical tables + diploë)
 * - Orbital rims, orbital floor, & radiolucent orbital cavities
 * - Petrous pyramids (dense temporal bone ridges sloping anteromedially toward sella)
 * - Sella turcica, dorsum sellae, & clivus
 * - Sphenoid, ethmoid, frontal & maxillary air sinuses (radiolucent!)
 * - Zygomatic arches & facial maxilla
 * - Mandibular body, angle, & ascending rami
 * - C1 Atlas, C2 Odontoid/Axis, C3–C6 cervical vertebrae with intervertebral disc spaces & tracheal air column
 * - Upper shoulder / clavicular base soft tissue silhouette at aortic-arch level
 */
function sampleAnatomicalSkullMu(x: number, y: number, z: number): number {
  const ax = x < 0 ? -x : x;
  let mu = 0;

  // 1. Cranial neurocranium & brain soft tissue (z > -62)
  if (z > -62 && z < 104 && ax < 80 && y > -86 && y < 102) {
    const cx = x * (1 / 72);
    const cy = (y - 8) * (1 / 88);
    const cz = (z - 22) * (1 / 74);
    const cranR2 = cx * cx + cy * cy + cz * cz;

    if (cranR2 < 1.04) {
      if (cranR2 < 0.96) {
        mu += 0.0022;
      }
      // Only pay sqrt inside the thin calvarial cortical bone shell
      if (z > -26 && cranR2 >= 0.74 && cranR2 <= 1.02) {
        const cranR = Math.sqrt(cranR2);
        const shellProfile = 1.0 - Math.abs(cranR - 0.94) * (1 / 0.075);
        if (shellProfile > 0) {
          const thicknessBoost = y > 55 || y < -55 ? 1.25 : 1.0;
          mu += 0.016 * shellProfile * thicknessBoost;
        }
      }
    }
  }

  // 2. Skull base floor & Petrous Pyramids (-36 <= z <= 6)
  if (z >= -36 && z <= 6) {
    if (ax < 68 && y > -72 && y < 88) {
      const baseR2 = x * x * (1 / 4900) + (y - 10) * (y - 10) * (1 / 6400);
      if (baseR2 < 0.95) {
        const floorBand = 1.0 - Math.abs(z + 18) * (1 / 14);
        if (floorBand > 0) {
          mu += 0.0095 * floorBand;
        }
      }
    }

    // 3. Petrous Pyramids (iconic dense diagonal X-ray ridges in AP & Townes views!)
    if (ax >= 10 && ax <= 68 && y >= -8 && y <= 46 && z >= -32 && z <= 4) {
      const t = (ax - 12) * (1 / 48);
      const tc = t < 0 ? 0 : t > 1 ? 1 : t;
      const py = 2 + tc * 26;
      const pz = -10 - tc * 9;
      const dy = (y - py) / (10 + tc * 6);
      const dz = (z - pz) / (8 + tc * 5);
      const d2 = dy * dy + dz * dz;
      if (d2 < 1.0) {
        mu += 0.025 * (1 - d2);
        if (ax > 46 && y > 22 && d2 < 0.32) {
          mu -= 0.007;
        }
      }
    }
  }

  // 4. Sella Turcica, Clivus & Dorsum Sellae (crucial lateral landmark!)
  if (ax < 14 && y > -14 && y < 34 && z > -46 && z < 10) {
    const clivusT = (-4 - z) * (1 / 36);
    const ct = clivusT < 0 ? 0 : clivusT > 1 ? 1 : clivusT;
    const clivusY = 6 + ct * 18;
    const dClivus = Math.abs(y - clivusY);
    if (dClivus < 5.5 && ax < 11) {
      mu += 0.017 * (1 - dClivus * (1 / 5.5));
    }
    if (z < -2 && ax < 9) {
      const sy = (y + 2) * (1 / 9);
      const sz = (z + 6) * (1 / 7);
      const sr2 = sy * sy + sz * sz;
      if (sr2 > 0.42 && sr2 < 1.32) {
        mu += 0.015;
      }
    }
    if (ax > 7 && ax < 14 && Math.abs(y + 12) < 6 && Math.abs(z + 2) < 4) {
      mu += 0.013;
    }
  }

  // 5. Orbital Rims, Facial Skeleton, Nasal Septum & Radiolucent Sinuses (anterior face y < -20)
  if (y < -20 && y > -94 && z >= -64 && z <= 36 && ax < 67) {
    // Orbits & sphenoid ridge
    if (z > -24 && z < 34 && y < -28 && ax < 64) {
      const ox = (ax - 32) * (1 / 18);
      const oz = (z - 4) * (1 / 15);
      const oR2 = ox * ox + oz * oz;
      if (y < -56 && y > -86 && oR2 >= 0.6 && oR2 <= 1.39) {
        const oR = Math.sqrt(oR2);
        const rim = 1.0 - Math.abs(oR - 0.98) * (1 / 0.22);
        const depthFade = 1.0 - Math.abs(y + 70) * (1 / 16);
        if (rim > 0 && depthFade > 0) {
          mu += 0.022 * rim * depthFade;
        }
      }
      if (y > -58 && y < -28 && oR2 < 1.32 && Math.abs(z - (10 - (ax - 14) * 0.14)) < 3.5) {
        mu += 0.013;
      }
    }

    if (y > -88 && z <= 22 && ax < 62) {
      const fx = ax * (1 / 58);
      const fy = (y + 52) * (1 / 36);
      const fz = (z + 22) * (1 / 44);
      if (fx * fx + fy * fy + fz * fz < 1.0) {
        mu += 0.0018;
      }

      if (ax < 2.6 && y < -42 && y > -82 && z > -38 && z < 16) {
        mu += 0.015;
      }
      if (ax > 50 && y > -64 && y < -14 && Math.abs(z + 18) < 7) {
        mu += 0.014 * (1 - Math.abs(z + 18) * (1 / 7));
      }
      if (Math.abs(z + 46) < 4.5 && y < -34 && y > -78 && ax < 36) {
        mu += 0.014;
      }

      // Maxillary sinuses (bilateral radiolucent air pockets)
      const msx = (ax - 24) * (1 / 14);
      const msy = (y + 58) * (1 / 14);
      const msz = (z + 28) * (1 / 13);
      if (msx * msx + msy * msy + msz * msz < 1.0) {
        mu *= 0.22;
      }
    }

    // Frontal sinus
    if (z > 18 && z < 38 && y < -66 && ax < 18) {
      const fsx = ax * (1 / 18);
      const fsy = (y + 74) * (1 / 8);
      const fsz = (z - 28) * (1 / 10);
      if (fsx * fsx + fsy * fsy + fsz * fsz < 1.0) {
        mu *= 0.35;
      }
    }
  }

  // Sphenoid sinus (air pocket right below sella turcica)
  if (ax < 11 && y > -25 && y < -3 && z > -27 && z < -9) {
    const ssx = ax * (1 / 11);
    const ssy = (y + 14) * (1 / 11);
    const ssz = (z + 18) * (1 / 9);
    if (ssx * ssx + ssy * ssy + ssz * ssz < 1.0) {
      mu *= 0.18;
    }
  }

  // 6. Mandible (-98 <= z <= -18)
  if (z >= -98 && z <= -18 && y >= -86 && y <= 10 && ax < 62) {
    if (ax < 52) {
      const mandY = -72 + ax * ax * (1 / 55);
      const dyM = (y - mandY) * 0.9;
      const dzM = (z + 74 - ax * 0.22) * 1.15;
      const dist2 = dyM * dyM + dzM * dzM;
      if (dist2 < 72.25) {
        mu += 0.0165 * (1 - Math.sqrt(dist2) * (1 / 8.5));
      }
    }
    if (ax >= 44 && ax <= 57 && z >= -68) {
      const ramusY = -24 + (z + 68) * (18 / 50);
      const dRam = Math.abs(y - ramusY);
      if (dRam < 8.5) {
        mu += 0.013 * (1 - dRam * (1 / 8.5));
      }
    }
    if (ax < 28 && z > -60 && z < -48 && Math.abs(y - (-74 + ax * ax * (1 / 48))) < 5.5) {
      mu += 0.019;
    }
  }

  // 7. Neck Soft Tissue, Cervical Spine (C1–C7) & Tracheal Air Column (z < -26)
  if (z < -26 && z > -240) {
    const shoulderSpread = z < -145 ? (-145 - z) * 1.15 : 0;
    const neckRx = 56 + shoulderSpread;
    const neckRy = 58 + shoulderSpread * 0.35;
    const nrx = x / neckRx;
    const nry = (y - 10) / neckRy;
    if (nrx * nrx + nry * nry < 1.0) {
      mu += 0.0021;
    }

    if (ax < 34 && y > -4 && y < 68) {
      const spineZ = -42 - z;
      if (spineZ >= -8 && spineZ <= 195) {
        const levelFloat = spineZ * (1 / 19.5);
        const levelFrac = levelFloat - Math.floor(levelFloat);
        const isBoneLevel = levelFrac > 0.14 && levelFrac < 0.88;
        if (isBoneLevel) {
          const lordosisY = 20 + Math.sin(levelFloat * 0.42) * 5;
          const vbx = ax * (1 / 16);
          const vby = (y - lordosisY) * (1 / 13);
          const vbR2 = vbx * vbx + vby * vby;
          if (vbR2 < 1.0) {
            const endplateBoost = levelFrac < 0.25 || levelFrac > 0.78 ? 1.45 : 0.9;
            mu += 0.0155 * (1 - vbR2 * 0.55) * endplateBoost;
          }
          if (ax >= 13 && ax <= 27 && Math.abs(y - (lordosisY + 8)) < 8) {
            mu += 0.0125;
          }
          if (ax < 5.5 && y > lordosisY + 18 && y < lordosisY + 42) {
            mu += 0.0135;
          }
        }
        if (z > -52 && z < -32 && ax < 6.5 && Math.abs(y - 18) < 6.5) {
          mu += 0.016;
        }
      }
    }

    // Trachea radiolucency
    if (z < -68 && z > -210 && ax < 9.5 && y > -26 && y < -6) {
      const tx = ax * (1 / 9.5);
      const ty = (y + 16) * (1 / 9.5);
      if (tx * tx + ty * ty < 1.0) {
        mu *= 0.25;
      }
    }

    // Clavicles / upper ribs for wide 32 cm aortic arch views
    if (z < -165 && z > -225 && ax > 16 && ax < 125) {
      const clavZ = -182 + (ax - 16) * 0.08;
      const clavY = -28 + (ax - 16) * 0.24;
      const dzC = z - clavZ;
      const dyC = (y - clavY) * 0.7;
      const dc2 = dzC * dzC + dyC * dyC;
      if (dc2 < 56.25) {
        mu += 0.015 * (1 - Math.sqrt(dc2) * (1 / 7.5));
      }
    }
  }

  return mu;
}

/**
 * Sample 3D MedicalVolume linear attenuation μ (1/mm) using fast trilinear interpolation.
 * Maps CTA Hounsfield Units to native fluoroscopy X-ray attenuation (bone + soft tissue),
 * excluding pre-injected CTA vascular contrast so native fluoro stays radiographically honest.
 */
function sampleVolumeMu(
  volume: MedicalVolume,
  wx: number,
  wy: number,
  wz: number
): number {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;
  const fx = (wx - volume.origin.x) / dx;
  const fy = (wy - volume.origin.y) / dy;
  const fz = (wz - volume.origin.z) / dz;

  if (fx < 0 || fy < 0 || fz < 0 || fx >= nx - 1 || fy >= ny - 1 || fz >= nz - 1) {
    return 0;
  }

  const x0 = fx | 0;
  const y0 = fy | 0;
  const z0 = fz | 0;
  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;

  const strideY = nx;
  const strideZ = nx * ny;
  const base = x0 + y0 * strideY + z0 * strideZ;
  const d = volume.data;

  const c000 = d[base];
  const c100 = d[base + 1];
  const c010 = d[base + strideY];
  const c110 = d[base + strideY + 1];
  const c001 = d[base + strideZ];
  const c101 = d[base + strideZ + 1];
  const c011 = d[base + strideZ + strideY];
  const c111 = d[base + strideZ + strideY + 1];

  const c00 = c000 + (c100 - c000) * tx;
  const c10 = c010 + (c110 - c010) * tx;
  const c01 = c001 + (c101 - c001) * tx;
  const c11 = c011 + (c111 - c011) * tx;

  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;
  const val = c0 + (c1 - c0) * tz;

  if (volume.modality === 'TOF-MRA') {
    // MRA has dark bone & bright flow; map soft-tissue signal gently
    if (val <= 30) return 0;
    const norm = Math.min(1, val / Math.max(150, volume.maxVal));
    return norm * 0.0022;
  }

  // CTA / 3DRA Hounsfield Unit -> linear attenuation μ (1/mm)
  if (val < -650) return 0;
  if (val < 180) {
    // Air -> fat -> brain parenchyma soft tissue
    const soft = Math.max(0, (val + 650) / 720);
    return Math.min(1, soft) * 0.0022;
  }
  if (val < 560) {
    // In CTA, 220..520 HU is mostly iodinated vessels (which are unopacified during native fluoro).
    // Treat gently as soft tissue + minimal trabecular bone so bone skull projects cleanly without ghost vessels.
    const t = (val - 180) / 380;
    return 0.0022 + t * 0.0014;
  }
  // Cortical & cancellous bone (560..1600+ HU)
  const bone = Math.min(1.5, (val - 560) / 680);
  return 0.0036 + bone * 0.0175;
}

/**
 * Shared trilinear sampler for real clinical volumes. Returns the interpolated raw value plus
 * a soft border feather weight (0..1) so the hard edges of a cropped clinical scan fade out
 * instead of producing artificial rectangular steps in the radiograph.
 */
function sampleRealVolumeRaw(
  volume: MedicalVolume,
  wx: number,
  wy: number,
  wz: number,
  out: { val: number; feather: number; maskCls: number }
): boolean {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;
  const fx = (wx - volume.origin.x) / dx;
  const fy = (wy - volume.origin.y) / dy;
  const fz = (wz - volume.origin.z) / dz;

  if (fx < 0 || fy < 0 || fz < 0 || fx >= nx - 1 || fy >= ny - 1 || fz >= nz - 1) {
    return false;
  }

  const x0 = fx | 0;
  const y0 = fy | 0;
  const z0 = fz | 0;
  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;

  const strideY = nx;
  const strideZ = nx * ny;
  const base = x0 + y0 * strideY + z0 * strideZ;
  const d = volume.data;

  const c00 = d[base] + (d[base + 1] - d[base]) * tx;
  const c10 = d[base + strideY] + (d[base + strideY + 1] - d[base + strideY]) * tx;
  const c01 = d[base + strideZ] + (d[base + strideZ + 1] - d[base + strideZ]) * tx;
  const c11 =
    d[base + strideZ + strideY] +
    (d[base + strideZ + strideY + 1] - d[base + strideZ + strideY]) * tx;
  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;
  out.val = c0 + (c1 - c0) * tz;

  // Distance to nearest volume face in mm -> feather ramp (8 mm laterally, 18 mm on the
  // superior/inferior crop faces where clinical head scans usually cut through the face/neck)
  const edgeXY = Math.min(fx * dx, (nx - 1 - fx) * dx, fy * dy, (ny - 1 - fy) * dy);
  const edgeZ = Math.min(fz * dz, (nz - 1 - fz) * dz);
  const fXY = edgeXY >= 8 ? 1 : edgeXY / 8;
  const fZ = edgeZ >= 18 ? 1 : edgeZ / 18;
  out.feather = fXY < fZ ? fXY : fZ;

  const mask = volume.segmentationMask;
  if (mask) {
    const mi = Math.round(fx) + Math.round(fy) * strideY + Math.round(fz) * strideZ;
    out.maskCls = mi >= 0 && mi < mask.length ? mask[mi] : 0;
  } else {
    out.maskCls = 0;
  }
  return true;
}

/**
 * Real patient CTA Hounsfield Units -> X-ray linear attenuation μ (1/mm).
 * air -1000 → 0, fat/brain/soft tissue → water-equivalent, cortical skull/petrous/spine → strong bone.
 * Iodinated arteries (expert-mask voxels or 150..300 HU) are flattened to soft tissue so native fluoro
 * never shows "pre-opacified" ghost vessels.
 */
function realCtaHuToMu(hu: number, maskCls: number): number {
  if (maskCls > 0) return 0.0023; // contrast-filled lumen -> unopacified blood in native fluoro
  if (hu < -950) return 0;
  if (hu < 150) {
    const w = (hu + 1000) * 0.001;
    return (w > 1.15 ? 1.15 : w) * 0.0022;
  }
  if (hu < 300) return 0.0024;
  const bone = (hu - 300) / 900;
  return 0.0024 + (bone > 1.6 ? 1.6 : bone) * 0.0185;
}

/** Real TOF-MRA signal -> soft tissue presence (MRI has no bone HU, so skull is a faint reference). */
function realMraSignalToMu(val: number, maxVal: number): number {
  const norm = val / Math.max(1, maxVal);
  if (norm <= 0.04) return 0;
  if (norm >= 0.14) return 0.0022;
  const t = (norm - 0.04) / 0.1;
  return t * t * (3 - 2 * t) * 0.0022;
}

/** Per-volume adaptive Beer-Lambert gain so real scans get a stable, clinically readable dynamic range. */
const realGainCache = new Map<string, number>();

// ============================================================================
// Shared DRR attenuation model (used by the CPU ray-marcher AND baked by the WebGL2 GPU engine)
// ============================================================================

export type DrrProfileKind = 'synthetic' | 'customCT' | 'realCTA' | 'realMRA';

export interface DrrSamplingProfile {
  kind: DrrProfileKind;
  /** Weight on the volume-derived attenuation */
  volWeight: number;
  /** Weight on the analytical skull/face/spine landmark model (0 for real CTA) */
  anaWeight: number;
  /** LPS mm box the rays march through (volume ∪ analytical head/neck, or volume only for real CTA) */
  boundsMin: Vec3;
  boundsMax: Vec3;
}

/** Decide how a volume is rendered as an X-ray: blend weights + ray-march bounds. */
export function getDrrSamplingProfile(volume: MedicalVolume | null): DrrSamplingProfile {
  const has3D =
    volume !== null && volume.dims[0] >= 16 && volume.dims[1] >= 16 && volume.dims[2] >= 16;
  const v = volume;

  let boundsMin: Vec3 = { x: -115, y: -115, z: -235 };
  let boundsMax: Vec3 = { x: 115, y: 125, z: 135 };
  if (!has3D || !v) {
    return { kind: 'synthetic', volWeight: 0, anaWeight: 1, boundsMin, boundsMax };
  }

  const b0: Vec3 = { x: v.origin.x, y: v.origin.y, z: v.origin.z };
  const b1: Vec3 = {
    x: v.origin.x + (v.dims[0] - 1) * v.spacing[0],
    y: v.origin.y + (v.dims[1] - 1) * v.spacing[1],
    z: v.origin.z + (v.dims[2] - 1) * v.spacing[2],
  };
  const union = () => {
    boundsMin = {
      x: Math.min(boundsMin.x, b0.x),
      y: Math.min(boundsMin.y, b0.y),
      z: Math.min(boundsMin.z, b0.z),
    };
    boundsMax = {
      x: Math.max(boundsMax.x, b1.x),
      y: Math.max(boundsMax.y, b1.y),
      z: Math.max(boundsMax.z, b1.z),
    };
  };

  if (v.isRealScan === true && v.modality !== 'TOF-MRA') {
    // Pure real-patient DRR: march only through the real scan, never blend synthetic skull
    return { kind: 'realCTA', volWeight: 1, anaWeight: 0, boundsMin: b0, boundsMax: b1 };
  }
  union();
  if (v.isRealScan === true) {
    // MR tissue + faint cranial reference (MRI carries no bone attenuation)
    return { kind: 'realMRA', volWeight: 0.8, anaWeight: 0.42, boundsMin, boundsMax };
  }

  const isCTA = v.modality !== 'TOF-MRA' && v.maxVal > 500;
  const isCustomUpload =
    !v.id.startsWith('synth') && !v.id.startsWith('vol_') && !v.id.startsWith('vol-');
  if (isCTA && isCustomUpload) {
    return { kind: 'customCT', volWeight: 0.92, anaWeight: 0.14, boundsMin, boundsMax };
  }
  return {
    kind: 'synthetic',
    volWeight: isCTA ? 0.42 : 0.25,
    anaWeight: isCTA ? 0.72 : 1.0,
    boundsMin,
    boundsMax,
  };
}

/**
 * Total X-ray linear attenuation μ (1/mm) at LPS point (x, y, z) for a profile.
 * `scratch` may be passed to avoid per-call allocation in hot loops.
 */
export function sampleDrrMu(
  volume: MedicalVolume | null,
  profile: DrrSamplingProfile,
  x: number,
  y: number,
  z: number,
  scratch: { val: number; feather: number; maskCls: number } = { val: 0, feather: 0, maskCls: 0 }
): number {
  let mu = 0;
  if (volume && profile.volWeight > 0) {
    if (profile.kind === 'realCTA' || profile.kind === 'realMRA') {
      if (sampleRealVolumeRaw(volume, x, y, z, scratch)) {
        const m =
          profile.kind === 'realCTA'
            ? realCtaHuToMu(scratch.val, scratch.maskCls)
            : realMraSignalToMu(scratch.val, volume.maxVal);
        mu += profile.volWeight * m * scratch.feather;
      }
    } else {
      mu += profile.volWeight * sampleVolumeMu(volume, x, y, z);
    }
  }
  if (profile.anaWeight > 0) {
    mu += profile.anaWeight * sampleAnatomicalSkullMu(x, y, z);
  }
  return mu;
}

/** μ split point between soft tissue and bone (1/mm); soft tissue saturates ≈ water. */
export const DRR_SOFT_TISSUE_MU_MAX = 0.0024;

/**
 * Generates an authentic Beer-Lambert X-ray radiograph DRR ImageData buffer
 * for the given 3D volume, C-arm angles, and viewport dimensions.
 *
 * Uses half-resolution ray marching + smooth bilinear upscaling + internal LRU caching
 * so live interactive C-arm rotation remains silky 60 FPS.
 */
export function renderSkullDRRBuffer(
  volume: MedicalVolume | null,
  angles: CArmAngles,
  width: number,
  height: number
): ImageData {
  const safeW = Math.max(8, Math.round(width));
  const safeH = Math.max(8, Math.round(height));

  const cacheKey = makeCacheKey(volume, angles, safeW, safeH);
  const cached = getCachedDRR(cacheKey);
  if (cached) {
    return cached;
  }

  // Adaptive internal ray-march grid (fast 60fps C-arm orbiting + crisp bilinear upscaling)
  const scale = safeW > 300 || safeH > 300 ? 0.36 : 0.52;
  const rw = Math.max(88, Math.min(168, Math.round(safeW * scale)));
  const rh = Math.max(88, Math.min(168, Math.round(safeH * scale)));

  const cam = createCArmCamera(angles, rw, rh);

  const profile = getDrrSamplingProfile(volume);
  const isRealCTA = profile.kind === 'realCTA';
  const isReal = profile.kind === 'realCTA' || profile.kind === 'realMRA';
  const vMinX = profile.boundsMin.x;
  const vMinY = profile.boundsMin.y;
  const vMinZ = profile.boundsMin.z;
  const vMaxX = profile.boundsMax.x;
  const vMaxY = profile.boundsMax.y;
  const vMaxZ = profile.boundsMax.z;

  // Line-integral buffer (converted to luminance after dynamic-range normalization)
  const lineBuf = new Float32Array(rw * rh);
  const lowLum = new Float32Array(rw * rh);

  const halfW = rw * 0.5;
  const halfH = rh * 0.5;
  const invPxDet = 1 / cam.pxPerDetMm;

  const sx = cam.sourcePos.x;
  const sy = cam.sourcePos.y;
  const sz = cam.sourcePos.z;
  const dcx = cam.detectorCenter.x;
  const dcy = cam.detectorCenter.y;
  const dcz = cam.detectorCenter.z;
  const ux = cam.u.x;
  const uy = cam.u.y;
  const uz = cam.u.z;
  const vx = cam.v.x;
  const vy = cam.v.y;
  const vz = cam.v.z;

  const numSteps = 34;
  const realSample = { val: 0, feather: 0, maskCls: 0 };

  for (let py = 0; py < rh; py++) {
    const vOff = (halfH - py) * invPxDet;
    const rowBaseX = dcx + vOff * vx - sx;
    const rowBaseY = dcy + vOff * vy - sy;
    const rowBaseZ = dcz + vOff * vz - sz;
    const rowIdx = py * rw;

    for (let px = 0; px < rw; px++) {
      const uOff = (px - halfW) * invPxDet;
      let rdx = rowBaseX + uOff * ux;
      let rdy = rowBaseY + uOff * uy;
      let rdz = rowBaseZ + uOff * uz;
      const invLen = 1 / Math.sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
      rdx *= invLen;
      rdy *= invLen;
      rdz *= invLen;

      const hit = intersectRayAABB(
        sx,
        sy,
        sz,
        rdx,
        rdy,
        rdz,
        vMinX,
        vMinY,
        vMinZ,
        vMaxX,
        vMaxY,
        vMaxZ
      );

      let lineIntegral = 0;

      if (hit) {
        const tStart = hit[0];
        const tEnd = hit[1];
        const span = tEnd - tStart;
        if (span > 1) {
          // Real scans: ~2.6 mm steps (thin cortical bone) + per-pixel jitter to kill banding
          let steps = numSteps;
          let jitter = 0.5;
          if (isReal) {
            steps = isRealCTA
              ? Math.min(84, Math.max(24, Math.ceil(span / 2.6)))
              : Math.min(44, Math.max(20, Math.ceil(span / 4.2)));
            jitter = (((px * 73856093) ^ (py * 19349663)) & 1023) / 1024;
          }
          const dt = span / steps;
          let t = tStart + dt * jitter;
          for (let s = 0; s < steps; s++) {
            const wx = sx + rdx * t;
            const wy = sy + rdy * t;
            const wz = sz + rdz * t;
            lineIntegral += sampleDrrMu(volume, profile, wx, wy, wz, realSample) * dt;
            t += dt;
          }
        }
      }
      lineBuf[rowIdx + px] = lineIntegral;
    }
  }

  // Beer-Lambert gain: fixed for synthetic anatomy, adaptive (cached per volume) for real CTA so the
  // densest ~3% of rays (petrous ridges / skull base) land near 16% transmission.
  let gain = 0.92;
  if (isRealCTA && volume) {
    const cachedGain = realGainCache.get(volume.id);
    if (cachedGain !== undefined) {
      gain = cachedGain;
    } else {
      const samples: number[] = [];
      for (let i = 0; i < lineBuf.length; i += 3) {
        if (lineBuf[i] > 0.02) samples.push(lineBuf[i]);
      }
      if (samples.length > 32) {
        samples.sort((a, b) => a - b);
        const l97 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.97))];
        gain = l97 > 1e-4 ? Math.log(1 / 0.1) / l97 : 0.92;
        gain = gain < 0.3 ? 0.3 : gain > 3.0 ? 3.0 : gain;
      }
      realGainCache.set(volume.id, gain);
    }
  }

  for (let i = 0; i < lineBuf.length; i++) {
    // Beer-Lambert transmission: I = I0 * exp(-∫μ ds)
    // Tone-mapped to Siemens Artis / Philips Azurion clinical fluoroscopy response curve:
    // air crisp light-gray (~234), dense petrous/calvarial bone readable (~58-115),
    // intracranial brain field clean mid-bright for catheter contrast.
    const transmitted = Math.exp(-lineBuf[i] * gain);
    const shaped = Math.pow(transmitted, 0.86);
    lowLum[i] = 46 + shaped * 188;
  }

  // Subtle unsharp-mask edge enhancement on the low-res DRR (replicates flat-panel bone edge clarity)
  const sharpened = new Float32Array(rw * rh);
  for (let py = 0; py < rh; py++) {
    const yUp = py > 0 ? py - 1 : 0;
    const yDn = py < rh - 1 ? py + 1 : rh - 1;
    const r = py * rw;
    const rUp = yUp * rw;
    const rDn = yDn * rw;
    for (let px = 0; px < rw; px++) {
      const xL = px > 0 ? px - 1 : 0;
      const xR = px < rw - 1 ? px + 1 : rw - 1;
      const center = lowLum[r + px];
      const avg =
        (lowLum[rUp + px] +
          lowLum[rDn + px] +
          lowLum[r + xL] +
          lowLum[r + xR]) *
        0.25;
      const val = center + (center - avg) * 0.55;
      sharpened[r + px] = val < 24 ? 24 : val > 240 ? 240 : val;
    }
  }

  // Bilinear upscale to full (safeW, safeH) ImageData with subtle flat-panel radial falloff
  const out = new ImageData(safeW, safeH);
  const pixels = out.data;

  const scaleX = (rw - 1) / Math.max(1, safeW - 1);
  const scaleY = (rh - 1) / Math.max(1, safeH - 1);
  const invHalfW = 2 / safeW;
  const invHalfH = 2 / safeH;

  for (let y = 0; y < safeH; y++) {
    const fy = y * scaleY;
    const y0 = fy | 0;
    const y1 = y0 < rh - 1 ? y0 + 1 : rh - 1;
    const ty = fy - y0;
    const ny = y * invHalfH - 1;
    const ny2 = ny * ny;
    const row0 = y0 * rw;
    const row1 = y1 * rw;
    let outIdx = y * safeW * 4;

    for (let x = 0; x < safeW; x++) {
      const fx = x * scaleX;
      const x0 = fx | 0;
      const x1 = x0 < rw - 1 ? x0 + 1 : rw - 1;
      const tx = fx - x0;

      const v00 = sharpened[row0 + x0];
      const v10 = sharpened[row0 + x1];
      const v01 = sharpened[row1 + x0];
      const v11 = sharpened[row1 + x1];

      const top = v00 + (v10 - v00) * tx;
      const bot = v01 + (v11 - v01) * tx;
      let lum = top + (bot - top) * ty;

      // Subtle flat-panel X-ray heel effect & peripheral vignetting
      const nx = x * invHalfW - 1;
      const r2 = nx * nx + ny2;
      const vig = 1 - Math.max(0, r2 - 0.55) * 0.14;
      lum *= vig;

      // Slight cool medical phosphor tint (real Siemens Artis monochrome look)
      const g = Math.max(12, Math.min(242, Math.round(lum)));
      const rCh = Math.max(10, Math.min(238, Math.round(lum * 0.975)));
      const bCh = Math.max(14, Math.min(246, Math.round(lum * 1.015)));

      pixels[outIdx] = rCh;
      pixels[outIdx + 1] = g;
      pixels[outIdx + 2] = bCh;
      pixels[outIdx + 3] = 255;
      outIdx += 4;
    }
  }

  setCachedDRR(cacheKey, out);
  return out;
}
