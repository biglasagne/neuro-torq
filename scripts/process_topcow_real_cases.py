#!/usr/bin/env python3
"""
NeuroVIST — TopCoW 2024 real clinical case processing pipeline.

Downloads 3 real human Head CTA / 3T TOF-MRA scans + expert Circle of Willis (CoW) masks from the
TopCoW 2024 MICCAI challenge (University Hospital Zurich, CC BY-NC-SA 4.0,
https://topcow24.grand-challenge.org/, mirrored at huggingface.co/datasets/MedOtter/TopCoW24),
and converts each into browser-ready NeuroVIST assets in `public/real-cases/`:

  <id>.case.json   case metadata + compact patient-specific VascularGraph + volume header
  <id>.vol.gz      gzipped little-endian Int16 voxels (LPS grid, idx = x + y*nx + z*nx*ny)
  <id>.mask.gz     gzipped Uint8 TopCoW class mask on the exact same grid
  sample_topcow_ct_004.nii.gz  standard NIfTI-1 of the resampled CT #004 (live importer test)

Coordinate system (matches src/types/simulation.ts): DICOM LPS millimetres,
+X = patient Left, +Y = Posterior, +Z = Superior, origin (0,0,0) = CoW centroid of the patient.

Centerlines are extracted from the expert mask (plus contrast-enhanced distal cortical voxels that are
connected to it) with a TEASAR-style penalised geodesic skeleton: exact lumen radii come from the
Euclidean distance transform. A smooth synthetic cervical access trunk (Z ~ -130..-30 mm) is added below
the real intracranial anatomy so guide/aspiration catheters have an authentic runway.

Usage:  /tmp/neurovist-py/bin/python scripts/process_topcow_real_cases.py
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'public' / 'real-cases'
RAW_DIR = Path(os.environ.get('TOPCOW_RAW_DIR', '/tmp/topcow_raw'))
HF_BASE = 'https://huggingface.co/datasets/MedOtter/TopCoW24/resolve/main/'

DATASET_SOURCE = 'TopCoW 2024 · University Hospital Zurich'
DATASET_LICENSE = 'CC BY-NC-SA 4.0'
DATASET_URL = 'https://topcow24.grand-challenge.org/'

NODE_SPACING_MM = 2.2
EXTRACT_GRID_MM = 0.6
TARGET_DIMS = (144, 176, 136)  # ~1.0-1.15 mm isotropic browser grid (WebGL2 sampler3D DRR / MPR)

# TopCoW labels
BA, RPCA, LPCA, RICA, RMCA, LICA, LMCA, RPCOM, LPCOM, ACOM, RACA, LACA, A2_3RD = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15
LABEL_NAMES = {
    BA: 'BA', RPCA: 'R-PCA', LPCA: 'L-PCA', RICA: 'R-ICA', RMCA: 'R-MCA', LICA: 'L-ICA', LMCA: 'L-MCA',
    RPCOM: 'R-PCom', LPCOM: 'L-PCom', ACOM: 'ACom', RACA: 'R-ACA', LACA: 'L-ACA', A2_3RD: '3rd-A2',
}
DISTAL_LABELS = {RPCA, LPCA, RMCA, LMCA, RACA, LACA, A2_3RD}
SUBTREES = {
    'right': {RICA, RMCA, RACA, RPCOM, ACOM, A2_3RD},
    'left': {LICA, LMCA, LACA, LPCOM},
    'posterior': {BA, RPCA, LPCA},
}
TERRITORY = {
    BA: 'posterior', RPCA: 'posterior', LPCA: 'posterior',
    RICA: 'right_ica', RPCOM: 'right_ica', LICA: 'left_ica', LPCOM: 'left_ica',
    RMCA: 'right_mca', LMCA: 'left_mca',
    RACA: 'right_aca', ACOM: 'right_aca', A2_3RD: 'right_aca', LACA: 'left_aca',
}

CASES = [
    {
        'id': 'topcow_ct_004',
        'modality': 'CTA',
        'target': 'R-MCA',
        'title': 'Real Head CTA — Right M1 MCA Occlusion',
        'subtitle': 'TopCoW CT #004 · 0.41 mm Head CTA · Simulated R-M1 Thrombus',
        'patientLabel': 'TOPCOW CT-004 // REAL HEAD CTA',
        'patientAge': 67, 'patientSex': 'M', 'nihss': 17, 'onsetMinutes': 140, 'aspectsScore': 9,
        'occlusionLabel': 'R-MCA M1 (Proximal)',
        'difficulty': 'Standard',
        'clotLengthMm': 12, 'clotFirmness': 'mixed',
        'variantNote': 'Absent left PCom (incomplete posterior Circle of Willis)',
        'summary': (
            'Real anonymized human head CT angiogram (TopCoW 2024 CT #004, 0.41 × 0.41 × 0.70 mm) with expert '
            'Circle of Willis segmentation. A proximal right M1 MCA thrombus is SIMULATED on this real patient '
            'anatomy for thrombectomy training (left hemiplegia, right gaze deviation vignette). '
            'Note the absent left PCom.'
        ),
    },
    {
        'id': 'topcow_ct_003',
        'modality': 'CTA',
        'target': 'BA-TIP',
        'title': 'Real Head CTA — Basilar Tip Occlusion',
        'subtitle': 'TopCoW CT #003 · 0.50 mm Head CTA · Simulated Basilar Apex Thrombus',
        'patientLabel': 'TOPCOW CT-003 // REAL HEAD CTA',
        'patientAge': 63, 'patientSex': 'M', 'nihss': 23, 'onsetMinutes': 120, 'aspectsScore': 8,
        'occlusionLabel': 'Basilar Artery Tip (Bilateral P1)',
        'difficulty': 'Challenging',
        'clotLengthMm': 12, 'clotFirmness': 'mixed',
        'variantNote': 'All 12 CoW vessel classes annotated · left ACA fills via the ACom (discontinuous left A1)',
        'summary': (
            'Real anonymized human head CT angiogram (TopCoW 2024 CT #003, 0.50 × 0.50 × 0.75 mm) with a complete '
            '12-vessel Circle of Willis annotation (the left ACA fills via the ACom). A basilar apex saddle thrombus cutting off both P1 segments is SIMULATED '
            'on this real anatomy (obtundation, quadriparesis vignette); access via the left vertebral artery.'
        ),
    },
    {
        'id': 'topcow_mr_008',
        'modality': 'TOF-MRA',
        'target': 'L-MCA',
        'title': 'Real 3T TOF-MRA — Left M1 MCA Occlusion',
        'subtitle': 'TopCoW MR #008 · 0.30 mm 3T TOF-MRA · Simulated L-M1 Thrombus',
        'patientLabel': 'TOPCOW MR-008 // REAL 3T TOF-MRA',
        'patientAge': 58, 'patientSex': 'F', 'nihss': 14, 'onsetMinutes': 175, 'aspectsScore': 9,
        'occlusionLabel': 'L-MCA M1 (Proximal)',
        'difficulty': 'Challenging',
        'clotLengthMm': 12, 'clotFirmness': 'soft',
        'variantNote': 'Rare 3rd A2 (median callosal artery) arising from the ACom',
        'summary': (
            'Real anonymized human 3T time-of-flight MR angiogram (TopCoW 2024 MR #008, 0.30 × 0.30 × 0.60 mm) '
            'with expert segmentation including a rare third A2 (median callosal artery). A proximal left M1 MCA '
            'thrombus is SIMULATED on this real anatomy (global aphasia, right hemiparesis vignette).'
        ),
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Download & geometry helpers
# ---------------------------------------------------------------------------

def ensure_download(case_id: str) -> tuple[Path, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    img_path = RAW_DIR / f'{case_id}_0000.nii.gz'
    seg_path = RAW_DIR / f'{case_id}_seg.nii.gz'
    for path, rel in ((img_path, f'imagesTr/{case_id}_0000.nii.gz'), (seg_path, f'cow_seg_labelsTr/{case_id}.nii.gz')):
        if not path.exists() or path.stat().st_size < 1000:
            log(f'  downloading {rel} ...')
            urllib.request.urlretrieve(HF_BASE + rel, path)
    return img_path, seg_path


class WorldMap:
    """Voxel <-> recentred LPS world (mm) mapping for a NIfTI volume."""

    def __init__(self, affine_ras: np.ndarray, center_lps: np.ndarray):
        self.L = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_ras  # voxel -> LPS
        self.c = center_lps
        Linv = np.linalg.inv(self.L)
        self.M = Linv[:3, :3]
        self.t = Linv[:3, 3] + self.M @ center_lps  # src_vox = M @ w + t

    def vox2world(self, ijk: np.ndarray) -> np.ndarray:
        return (self.L[:3, :3] @ ijk.T).T + self.L[:3, 3] - self.c


def resample(src: np.ndarray, wm: WorldMap, origin, spacing, dims, order: int, cval: float,
             src_offset=(0, 0, 0)) -> np.ndarray:
    """Samples `src` on an axis-aligned recentred-LPS grid (x fastest axis 0)."""
    out = np.empty(dims, dtype=np.float32)
    ii, jj = np.meshgrid(np.arange(dims[0]), np.arange(dims[1]), indexing='ij')
    wx = origin[0] + ii * spacing[0]
    wy = origin[1] + jj * spacing[1]
    off = np.asarray(src_offset, dtype=np.float64)[:, None]
    for k in range(dims[2]):
        wz = origin[2] + k * spacing[2]
        W = np.stack([wx.ravel(), wy.ravel(), np.full(wx.size, wz)], 0)
        S = wm.M @ W + wm.t[:, None] - off
        out[:, :, k] = ndi.map_coordinates(src, S, order=order, cval=cval, prefilter=False).reshape(dims[0], dims[1])
    return out


def world_bbox_of_volume(shape, wm: WorldMap) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[i, j, k] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)], float)
    w = wm.vox2world(corners)
    return w.min(0), w.max(0)


def gzip_bytes(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


# ---------------------------------------------------------------------------
# TEASAR-style penalised geodesic skeleton
# ---------------------------------------------------------------------------

OFFSETS13 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]


def teasar(region: np.ndarray, dbf: np.ndarray, seed: tuple[int, int, int], g: float,
           min_branch_mm: float, scale: float = 2.0, const: float = 1.4):
    coords = np.argwhere(region)
    n = len(coords)
    index = -np.ones(region.shape, dtype=np.int64)
    index[tuple(coords.T)] = np.arange(n)
    dvals = dbf[tuple(coords.T)].astype(np.float64)
    maxd = max(1e-3, float(dvals.max()))
    pdrf = 5000.0 * (1.0 - np.clip(dvals / maxd, 0, 1)) ** 16 + 1.0

    rows, cols, w_e, w_p = [], [], [], []
    shape = np.array(region.shape)
    for off in OFFSETS13:
        nb = coords + np.array(off)
        valid = np.all((nb >= 0) & (nb < shape), axis=1)
        nb_idx = index[tuple(nb[valid].T)]
        ok = nb_idx >= 0
        a = np.nonzero(valid)[0][ok]
        b = nb_idx[ok]
        step = g * math.sqrt(off[0] ** 2 + off[1] ** 2 + off[2] ** 2)
        rows.append(a)
        cols.append(b)
        w_e.append(np.full(len(a), step))
        w_p.append(step * 0.5 * (pdrf[a] + pdrf[b]))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    GE = coo_matrix((np.concatenate(w_e), (rows, cols)), shape=(n, n)).tocsr()
    GP = coo_matrix((np.concatenate(w_p), (rows, cols)), shape=(n, n)).tocsr()

    seed_i = int(index[seed])
    assert seed_i >= 0, 'seed outside region'
    DE = dijkstra(GE, directed=False, indices=seed_i)
    _, pred = dijkstra(GP, directed=False, indices=seed_i, return_predecessors=True)

    pos = coords * g
    kd = cKDTree(pos)
    covered = ~np.isfinite(DE)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[seed_i] = True
    paths: list[list[int]] = [[seed_i]]
    first = True
    while True:
        cand = np.nonzero(~covered)[0]
        if len(cand) == 0:
            break
        far = int(cand[np.argmax(DE[cand])])
        chain = [far]
        cur = far
        while not in_tree[cur]:
            cur = int(pred[cur])
            if cur < 0:
                break
            chain.append(cur)
        chain.reverse()  # junction -> far endpoint
        seg = pos[chain]
        length = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(chain) > 1 else 0.0
        radii = scale * dvals[chain] + const
        for idx_list in kd.query_ball_point(pos[chain], radii):
            covered[idx_list] = True
        covered[chain] = True
        if length >= min_branch_mm or first:
            in_tree[chain] = True
            if first:
                paths[0] = chain
                first = False
            else:
                paths.append(chain)
    return coords, dvals, paths


# ---------------------------------------------------------------------------
# Per-case processing
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Cerebral venous sinus atlas — 1:1 port of `buildVenousSinusAtlas` in src/engine/anatomyGenerator.ts
# ---------------------------------------------------------------------------

def venous_atlas_table():
    torcula = dict(u=0.015, v=0.94, w=-0.33, r=4.8, s=0.95)
    galen = dict(u=0.0, v=0.20, w=-0.06, r=2.5)
    entries = []
    # --- Dural Sinuses (midline) ---
    sss_t = [0.08, 0.35, 0.7, 1.0, 1.35, 1.75, 2.15, 2.55, 2.9, 3.2]
    entries.append(dict(
        id='sss',
        name='Superior Sagittal Sinus',
        territory='right_aca',
        points=[
            dict(
                u=0.012 * math.sin(t * 2.1) + 0.005 * (t / 3.2),
                v=-math.cos(t),
                w=math.sin(t) + 0.01 * math.sin(t * 3.0),
                r=1.3 + 3.3 * (t / 3.42) ** 1.3,
                s=0.95,
            )
            for t in sss_t
        ] + [torcula],
    ))

    # --- Deep Venous System ---
    entries.append(dict(
        id='iss',
        name='Inferior Sagittal Sinus',
        territory='right_aca',
        points=[
            dict(u=0.0, v=-0.44, w=0.42, r=0.55),
            dict(u=0.004, v=-0.22, w=0.50, r=0.80),
            dict(u=-0.004, v=0.02, w=0.44, r=1.05),
            dict(u=0.003, v=0.16, w=0.24, r=1.28),
            dict(u=0.0, v=0.20, w=-0.06, r=1.45),
        ],
    ))

    for side in (-1, 1):
        tag = 'R' if side < 0 else 'L'
        sl = tag.lower()
        p_off = 0.3 if side < 0 else 2.1
        entries.append(dict(
            id=f'deep_icv_{sl}',
            name=f'{tag}-Internal Cerebral Vein',
            territory='posterior',
            points=[
                dict(u=side * 0.052, v=-0.34, w=0.04, r=0.68),
                dict(u=side * 0.045, v=-0.16, w=0.06, r=0.98),
                dict(u=side * 0.028, v=0.01, w=0.02, r=1.24),
                dict(u=side * 0.010, v=0.12, w=-0.02, r=1.48),
            ],
            wave_amp=0.7, wave_f1=2.0, wave_f2=4.5, wave_phase=p_off,
        ))
        entries.append(dict(
            id=f'deep_rosenthal_{sl}',
            name=f'{tag}-Basal Vein of Rosenthal',
            territory='posterior',
            points=[
                dict(u=side * 0.20, v=-0.26, w=-0.22, r=0.52),
                dict(u=side * 0.22, v=-0.10, w=-0.18, r=0.78),
                dict(u=side * 0.16, v=0.04, w=-0.13, r=1.04),
                dict(u=side * 0.06, v=0.14, w=-0.08, r=1.24),
                dict(u=0.0, v=0.20, w=-0.06, r=1.32),
            ],
            wave_amp=0.9, wave_f1=2.2, wave_f2=4.8, wave_phase=p_off + 1.1,
        ))

    entries.append(dict(
        id='galen',
        name='Vein of Galen',
        territory='posterior',
        points=[dict(u=0, v=0.12, w=-0.02, r=2.0), dict(u=0, v=0.16, w=-0.03, r=2.25), galen],
    ))
    entries.append(dict(
        id='straight_sinus',
        name='Straight Sinus',
        territory='posterior',
        points=[
            galen,
            dict(u=0.006, v=0.42, w=-0.13, r=2.8),
            dict(u=0.010, v=0.68, w=-0.24, r=3.2),
            torcula,
        ],
    ))

    # --- Bilateral Dural Sinuses, Jugular Outflow & Dense Organic Cortical Venous Arborization ---
    for side in (-1, 1):
        tag = 'R' if side < 0 else 'L'
        sl = tag.lower()
        terr = 'right_mca' if side < 0 else 'left_mca'
        aca_terr = 'right_aca' if side < 0 else 'left_aca'
        p_off = 0.5 if side < 0 else 2.7
        dom = 1.04 if side < 0 else 0.92
        tr = lambda a, w, r, side=side: dict(u=side * math.sin(a), v=math.cos(a), w=w, r=r, s=0.95)

        entries.append(dict(
            id=f'transverse_{sl}',
            name=f'{tag}-Transverse Sinus',
            territory=terr,
            points=[
                {**torcula, 'r': 4.7 * dom},
                tr(0.30, -0.34, 4.5 * dom),
                tr(0.62, -0.39, 4.3 * dom),
                tr(0.95, -0.39, 4.2 * dom),
                tr(1.25, -0.43, 4.0 * dom),
            ],
        ))
        entries.append(dict(
            id=f'sigmoid_{sl}',
            name=f'{tag}-Sigmoid Sinus',
            territory=terr,
            points=[
                tr(1.25, -0.43, 4.0 * dom),
                dict(u=side * 0.92, v=0.25, w=-0.58, r=4.2 * dom, s=0.93),
                dict(u=side * 0.66, v=0.17, w=-0.78, r=4.5 * dom),
                dict(u=side * 0.50, v=0.08, w=-0.92, r=4.8 * dom),
            ],
        ))
        entries.append(dict(
            id=f'ijv_{sl}',
            name=f'{tag}-Internal Jugular Vein',
            territory=terr,
            points=[
                dict(u=side * 0.50, v=0.08, w=-0.92, r=4.8 * dom),
                dict(u=side * 0.51, v=0.04, w=-1.14, r=5.0 * dom),
                dict(u=side * 0.50, v=0.01, w=-1.36, r=5.2 * dom),
                dict(u=side * 0.49, v=-0.02, w=-1.56, r=5.3 * dom),
            ],
        ))

        entries.append(dict(
            id=f'cort_front_{sl}',
            name=f'{tag}-Frontal Cortical Vein',
            territory=aca_terr,
            points=[
                dict(u=side * 0.64, v=-0.68, w=0.22, r=0.42, s=0.93),
                dict(u=side * 0.54, v=-0.64, w=0.50, r=0.68, s=0.93),
                dict(u=side * 0.34, v=-0.58, w=0.72, r=0.96, s=0.94),
                dict(u=side * 0.03, v=-0.56, w=0.82, r=1.24, s=0.94),
            ],
            wave_amp=2.3, wave_f1=2.6, wave_f2=6.2, wave_phase=p_off + 0.2, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'cort_precentral_{sl}',
            name=f'{tag}-Precentral Cortical Vein',
            territory=terr,
            points=[
                dict(u=side * 0.84, v=-0.44, w=0.24, r=0.44, s=0.93),
                dict(u=side * 0.68, v=-0.36, w=0.60, r=0.72, s=0.93),
                dict(u=side * 0.40, v=-0.28, w=0.84, r=1.02, s=0.94),
                dict(u=side * 0.03, v=-0.28, w=0.95, r=1.30, s=0.94),
            ],
            wave_amp=2.5, wave_f1=3.1, wave_f2=7.0, wave_phase=p_off + 1.4, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'trolard_{sl}',
            name=f'{tag}-Vein of Trolard',
            territory=terr,
            points=[
                dict(u=side * 0.92, v=-0.16, w=0.14, r=0.88, s=0.93),
                dict(u=side * 0.78, v=-0.10, w=0.50, r=1.08, s=0.94),
                dict(u=side * 0.54, v=-0.12, w=0.78, r=1.24, s=0.94),
                dict(u=side * 0.28, v=-0.02, w=0.94, r=1.38, s=0.94),
                dict(u=side * 0.03, v=-0.04, w=0.99, r=1.50, s=0.94),
            ],
            wave_amp=2.6, wave_f1=2.8, wave_f2=6.4, wave_phase=p_off + 2.3, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'cort_rolandic_{sl}',
            name=f'{tag}-Rolandic Cortical Vein',
            territory=terr,
            points=[
                dict(u=side * 0.88, v=0.14, w=0.36, r=0.42, s=0.93),
                dict(u=side * 0.72, v=0.18, w=0.64, r=0.68, s=0.93),
                dict(u=side * 0.44, v=0.14, w=0.86, r=0.94, s=0.94),
                dict(u=side * 0.04, v=0.12, w=0.98, r=1.18, s=0.94),
            ],
            wave_amp=2.4, wave_f1=3.3, wave_f2=7.4, wave_phase=p_off + 3.1, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'cort_parietal_{sl}',
            name=f'{tag}-Parietal Cortical Vein',
            territory=terr,
            points=[
                dict(u=side * 0.82, v=0.40, w=0.38, r=0.44, s=0.93),
                dict(u=side * 0.62, v=0.48, w=0.62, r=0.76, s=0.94),
                dict(u=side * 0.34, v=0.52, w=0.78, r=1.06, s=0.94),
                dict(u=side * 0.03, v=0.50, w=0.85, r=1.32, s=0.94),
            ],
            wave_amp=2.5, wave_f1=2.9, wave_f2=6.8, wave_phase=p_off + 4.0, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'cort_occip_{sl}',
            name=f'{tag}-Occipital Cortical Vein',
            territory='posterior',
            points=[
                dict(u=side * 0.64, v=0.68, w=0.24, r=0.42, s=0.93),
                dict(u=side * 0.46, v=0.78, w=0.34, r=0.68, s=0.93),
                dict(u=side * 0.24, v=0.84, w=0.40, r=0.94, s=0.94),
                dict(u=side * 0.03, v=0.82, w=0.46, r=1.18, s=0.94),
            ],
            wave_amp=2.1, wave_f1=2.7, wave_f2=6.1, wave_phase=p_off + 4.9, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'sylvian_sup_{sl}',
            name=f'{tag}-Superficial Sylvian Vein (Sup)',
            territory=terr,
            points=[
                dict(u=side * 0.90, v=0.14, w=0.18, r=0.50, s=0.93),
                dict(u=side * 0.94, v=-0.06, w=0.12, r=0.78, s=0.93),
                dict(u=side * 0.86, v=-0.28, w=0.01, r=1.04, s=0.93),
                dict(u=side * 0.68, v=-0.44, w=-0.10, r=1.24, s=0.92),
            ],
            wave_amp=1.9, wave_f1=2.5, wave_f2=5.8, wave_phase=p_off + 5.6, vault_clamp=0.94,
        ))
        entries.append(dict(
            id=f'sylvian_inf_{sl}',
            name=f'{tag}-Superficial Sylvian Vein (Inf)',
            territory=terr,
            points=[
                dict(u=side * 0.74, v=-0.36, w=-0.16, r=0.46, s=0.92),
                dict(u=side * 0.90, v=-0.18, w=-0.06, r=0.74, s=0.93),
                dict(u=side * 0.95, v=0.02, w=0.01, r=0.98, s=0.93),
                dict(u=side * 0.91, v=0.22, w=0.02, r=1.20, s=0.93),
            ],
            wave_amp=1.8, wave_f1=2.7, wave_f2=6.0, wave_phase=p_off + 0.9, vault_clamp=0.94,
        ))
        entries.append(dict(
            id=f'labbe_{sl}',
            name=f'{tag}-Vein of Labbé',
            territory=terr,
            points=[
                dict(u=side * 0.94, v=-0.12, w=0.04, r=0.84, s=0.93),
                dict(u=side * 0.96, v=0.06, w=-0.11, r=1.06, s=0.93),
                dict(u=side * 0.92, v=0.24, w=-0.24, r=1.26, s=0.93),
                dict(u=side * 0.84, v=0.42, w=-0.35, r=1.40, s=0.94),
                tr(0.95, -0.39, 1.52),
            ],
            wave_amp=2.3, wave_f1=2.6, wave_f2=6.2, wave_phase=p_off + 1.9, vault_clamp=0.95,
        ))
        entries.append(dict(
            id=f'cort_temp_{sl}',
            name=f'{tag}-Posterior Temporal Vein',
            territory=terr,
            points=[
                dict(u=side * 0.84, v=0.26, w=-0.10, r=0.42, s=0.93),
                dict(u=side * 0.78, v=0.48, w=-0.22, r=0.66, s=0.93),
                dict(u=side * 0.68, v=0.64, w=-0.32, r=0.88, s=0.94),
                tr(0.62, -0.39, 1.08),
            ],
            wave_amp=1.9, wave_f1=2.8, wave_f2=6.5, wave_phase=p_off + 2.8, vault_clamp=0.95,
        ))
    return entries


def vault_point(center, semi, u: float, v: float, w: float, shell: float) -> np.ndarray:
    k = shell / max(1e-6, math.sqrt(u * u + v * v + w * w))
    return np.array([center[0] + u * k * semi[0], center[1] + v * k * semi[1], center[2] + w * k * semi[2]], float)


def apply_gyral_tortuosity(pts, center, semi, amp_mm, f1, f2, phase, vault_clamp=None):
    n = len(pts)
    if n < 4 or amp_mm <= 0:
        return pts
    vc = np.asarray(center, float)
    va = np.asarray(semi, float)
    out = [pts[0].copy()]
    for i in range(1, n - 1):
        t = i / (n - 1)
        p = pts[i]
        tan = pts[i + 1] - pts[i - 1]
        tlen = float(np.linalg.norm(tan))
        tan = tan / tlen if tlen > 1e-6 else np.array([0.0, 0.0, 1.0])
        sn = (p - vc) / va
        snlen = float(np.linalg.norm(sn))
        sn = sn / snlen if snlen > 1e-6 else np.array([0.0, 0.0, 1.0])
        b = np.cross(tan, sn)
        blen = float(np.linalg.norm(b))
        env = math.sin(math.pi * t)
        wave = amp_mm * env * (0.65 * math.sin(f1 * math.pi * t + phase) + 0.35 * math.sin(f2 * math.pi * t + phase * 1.7))
        np_pt = p + (b / blen) * wave if blen > 1e-5 else p.copy()
        if vault_clamp is not None:
            rel = (np_pt - vc) / va
            rn = float(np.linalg.norm(rel))
            if rn > vault_clamp:
                np_pt = vc + (rel * (vault_clamp / rn)) * va
        out.append(np_pt)
    out.append(pts[-1].copy())
    return out


def _catmull(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def sample_spline(ctrl_p, ctrl_r, step, merge_frac=0.22):
    """Port of sampleSplinePolyline (uniform Catmull-Rom, dense 0.5 mm oversampling, arc-length pick)."""
    n = len(ctrl_p)
    dense = []
    for i in range(n - 1):
        c0, c1, c2, c3 = ctrl_p[max(0, i - 1)], ctrl_p[i], ctrl_p[i + 1], ctrl_p[min(n - 1, i + 2)]
        sub = max(6, math.ceil(float(np.linalg.norm(c2 - c1)) / 0.5))
        for k in range(sub):
            t = k / sub
            dense.append((_catmull(c0, c1, c2, c3, t), ctrl_r[i] + (ctrl_r[i + 1] - ctrl_r[i]) * t))
    dense.append((ctrl_p[-1].copy(), ctrl_r[-1]))
    out = [dense[0]]
    acc = 0.0
    for i in range(1, len(dense)):
        acc += float(np.linalg.norm(dense[i][0] - dense[i - 1][0]))
        if acc >= step:
            out.append(dense[i])
            acc = 0.0
    if float(np.linalg.norm(out[-1][0] - dense[-1][0])) > step * merge_frac:
        out.append(dense[-1])
    else:
        out[-1] = dense[-1]
    return out


def build_venous_atlas(center, semi, step=2.8):
    paths = []
    for entry in venous_atlas_table():
        cp, cr = [], []
        for pt in entry['points']:
            u, v, w = pt['u'], pt['v'], pt['w']
            if 's' in pt:
                k = pt['s'] / max(1e-6, math.sqrt(u * u + v * v + w * w))
                u, v, w = u * k, v * k, w * k
            cp.append(np.array([center[0] + u * semi[0], center[1] + v * semi[1], center[2] + w * semi[2]], float))
            cr.append(pt['r'])
        amp = entry.get('wave_amp', 0.0)
        local_step = min(step, 2.6) if amp > 0 else step
        smp = sample_spline(cp, cr, local_step, merge_frac=0.35)
        raw_pts = [p for p, _ in smp]
        pts = (
            apply_gyral_tortuosity(
                raw_pts, center, semi, amp,
                entry.get('wave_f1', 2.8), entry.get('wave_f2', 6.2),
                entry.get('wave_phase', 0.0), entry.get('vault_clamp'),
            )
            if amp > 0
            else raw_pts
        )
        paths.append({
            'id': entry['id'],
            'name': entry['name'],
            'territory': entry['territory'],
            'points': [[round(float(c), 2) for c in p] for p in pts],
            'radii': [round(float(r), 2) for _, r in smp],
        })
    return paths


def fit_cranial_vault(vol: np.ndarray, origin, s: float, is_cta: bool, cz0: float = 15.0):
    """Fits an axis-aligned inner-table ellipsoid to the real scan by ray casting from the brain centre.
    CTA: first dense-bone sample (> 400 HU) along each ray. MRA (no bone signal): outer head surface minus
    ~9 mm of scalp + calvarium."""
    origin = np.asarray(origin, float)
    shape = np.array(vol.shape)
    start = np.array([0.0, 5.0, cz0])
    radii = np.arange(25.0, 115.0, 0.5)
    if not is_cta:
        cidx = np.clip(np.round((start - origin) / s).astype(int), 1, shape - 2)
        brain = float(np.median(vol[cidx[0] - 8:cidx[0] + 8, cidx[1] - 8:cidx[1] + 8, cidx[2] - 4:cidx[2] + 4]))
        head_thr = 0.45 * brain

    def cast(direction):
        pts = start[None, :] + radii[:, None] * direction[None, :]
        idx = (pts - origin) / s
        inside = np.all((idx >= 0) & (idx <= shape - 1), axis=1)
        vals = ndi.map_coordinates(vol, idx.T, order=1, mode='nearest')
        if is_cta:
            hit = np.nonzero((vals > 400) & inside)[0]
            if len(hit) == 0 or not inside[:hit[0] + 1].all():
                return None
            return pts[hit[0]]
        above = np.nonzero((vals > head_thr) & inside)[0]
        last_inside = np.nonzero(inside)[0]
        # the head surface must be crossed inside the scan (>= 2 mm of air sampled beyond it)
        if len(above) == 0 or len(last_inside) == 0 or last_inside[-1] < above[-1] + 4:
            return None
        r_inner = radii[above[-1]] - 9.0
        return start + r_inner * direction

    hor = []
    for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        p = cast(np.array([math.cos(a), math.sin(a), 0.0]))
        if p is not None:
            hor.append(p)
    hor = np.array(hor)
    if len(hor) < 12:
        raise RuntimeError('cranial vault fit failed: too few inner-table hits')
    for _ in range(2):
        A = np.stack([hor[:, 0] ** 2, hor[:, 1] ** 2, hor[:, 0], hor[:, 1]], 1)
        coef, *_ = np.linalg.lstsq(A, np.ones(len(hor)), rcond=None)
        a_, b_, d_, e_ = coef
        cx, cy = -d_ / (2 * a_), -e_ / (2 * b_)
        k = 1 + a_ * cx * cx + b_ * cy * cy
        ax, ay = math.sqrt(k / a_), math.sqrt(k / b_)
        res = np.abs(((hor[:, 0] - cx) / ax) ** 2 + ((hor[:, 1] - cy) / ay) ** 2 - 1)
        keep = res < max(0.06, 2.5 * np.median(res))
        if keep.all():
            break
        hor = hor[keep]
    az_est = []
    for el in (90, 70, 55, 40):
        for az_dir in (0, 90, 180, 270):
            e, a = math.radians(el), math.radians(az_dir)
            d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
            p = cast(d)
            if p is None:
                continue
            q = 1 - ((p[0] - cx) / ax) ** 2 - ((p[1] - cy) / ay) ** 2
            if q > 0.05 and p[2] > cz0 + 5:
                az_est.append((p[2] - cz0) / math.sqrt(q))
    az = float(np.median(az_est)) if len(az_est) >= 2 else 0.93 * ax
    ax, ay, az = float(np.clip(ax, 55, 76)), float(np.clip(ay, 68, 96)), float(np.clip(az, 50, 76))
    return {'center': [round(float(cx), 2), round(float(cy), 2), cz0], 'semiAxes': [round(ax, 2), round(ay, 2), round(az, 2)],
            'hits': int(len(hor)), 'azSamples': int(len(az_est))}


def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def resample_polyline(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    total = arc[-1]
    if total < 1e-6:
        return pts[:1]
    targets = list(np.arange(0, total, step))
    if total - targets[-1] > step * 0.45:
        targets.append(total)
    else:
        targets[-1] = total
    out = np.stack([np.interp(targets, arc, pts[:, d]) for d in range(3)], 1)
    return out



def trace_proximal_real(img, wm: WorldMap, seed_world: np.ndarray, side: str, thr: float, wmin, wmax, bg: float):
    """Follows the real bright-lumen artery (TOF inflow signal) proximally/inferiorly from the CoW entry
    point down to the bottom of the scan. Returns (points bottom->seed, radii) or None."""
    g2 = 0.7
    lo = np.maximum(seed_world + np.array([-30.0, -30.0, -80.0]), wmin + 1.0)
    hi = np.minimum(seed_world + np.array([30.0, 30.0, 2.0]), wmax - 1.0)
    dims2 = tuple(int(math.floor((hi[a] - lo[a]) / g2)) + 1 for a in range(3))
    if min(dims2) < 8:
        return None
    sub = resample(img, wm, lo, (g2, g2, g2), dims2, order=1, cval=bg)
    cand = sub > thr
    xs = lo[0] + np.arange(dims2[0]) * g2
    if side == 'right':
        cand &= (xs < -3.0)[:, None, None]
    elif side == 'left':
        cand &= (xs > 3.0)[:, None, None]
    sidx = np.round((seed_world - lo) / g2).astype(int)
    sidx = np.clip(sidx, 0, np.array(dims2) - 1)
    pts_c = np.argwhere(cand)
    if len(pts_c) == 0:
        return None
    dseed = np.linalg.norm(pts_c - sidx, axis=1) * g2
    if dseed.min() > 3.0:
        return None
    seed = tuple(pts_c[np.argmin(dseed)])
    cc, _ = ndi.label(cand, structure=np.ones((3, 3, 3)))
    region = cc == cc[seed]
    dbf2 = ndi.distance_transform_edt(region, sampling=(g2, g2, g2)).astype(np.float32)
    coords, _, paths = None, None, None
    coords = np.argwhere(region)
    zw = lo[2] + coords[:, 2] * g2
    if zw.min() > seed_world[2] - 15.0:
        return None
    # pick a centred voxel at the most inferior reachable level
    low = np.nonzero(zw <= zw.min() + 1.0)[0]
    end = coords[low[np.argmax(dbf2[tuple(coords[low].T)])]]
    n = len(coords)
    index = -np.ones(region.shape, dtype=np.int64)
    index[tuple(coords.T)] = np.arange(n)
    dvals = dbf2[tuple(coords.T)].astype(np.float64)
    pdrf = 5000.0 * (1.0 - np.clip(dvals / max(1e-3, dvals.max()), 0, 1)) ** 16 + 1.0
    rows, cols, w = [], [], []
    shape = np.array(region.shape)
    for off in OFFSETS13:
        nb = coords + np.array(off)
        valid = np.all((nb >= 0) & (nb < shape), axis=1)
        nb_idx = index[tuple(nb[valid].T)]
        ok = nb_idx >= 0
        a = np.nonzero(valid)[0][ok]
        b = nb_idx[ok]
        step = g2 * math.sqrt(off[0] ** 2 + off[1] ** 2 + off[2] ** 2)
        rows.append(a); cols.append(b); w.append(step * 0.5 * (pdrf[a] + pdrf[b]))
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    s_i = int(index[seed]); e_i = int(index[tuple(end)])
    _, pred = dijkstra(G, directed=False, indices=s_i, return_predecessors=True)
    chain = [e_i]
    while chain[-1] != s_i:
        nxt = int(pred[chain[-1]])
        if nxt < 0:
            return None
        chain.append(nxt)
    pts = lo + coords[chain] * g2  # bottom -> seed
    rad = dvals[chain] + 0.35
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    drop = float(pts[-1, 2] - pts[0, 2])
    med_r = float(np.median(rad))
    if drop < 15.0 or length > 3.2 * drop or not (0.9 <= med_r <= 4.0):
        return None
    pts = ndi.uniform_filter1d(pts, size=7, axis=0, mode='nearest')
    pts[-1] = seed_world
    rad = ndi.median_filter(rad, size=7, mode='nearest')
    return pts, rad


def process_case(cfg: dict) -> dict:
    cid = cfg['id']
    log(f'\n=== {cid} ({cfg["modality"]}) ===')
    img_path, seg_path = ensure_download(cid)
    img_nii = nib.load(str(img_path))
    seg_nii = nib.load(str(seg_path))
    assert np.allclose(img_nii.affine, seg_nii.affine, atol=1e-3), 'image/mask affine mismatch'
    img = np.asarray(img_nii.dataobj).astype(np.float32)
    seg = np.asarray(seg_nii.dataobj).astype(np.uint8)
    zooms = np.array(img_nii.header.get_zooms()[:3], float)
    log(f'  original dims {img.shape}, spacing {np.round(zooms, 4)}, axcodes {nib.aff2axcodes(img_nii.affine)}')

    # --- recentre on CoW centroid (LPS) ---
    wm0 = WorldMap(img_nii.affine, np.zeros(3))
    seg_vox = np.argwhere(seg > 0).astype(float)
    center = wm0.vox2world(seg_vox).mean(0)
    wm = WorldMap(img_nii.affine, center)

    # --- LPS anatomical orientation assertions on the expert mask ---
    label_stats = {}
    for lab in np.unique(seg):
        if lab == 0:
            continue
        w = wm.vox2world(np.argwhere(seg == lab).astype(float))
        label_stats[int(lab)] = {'mean': w.mean(0), 'min': w.min(0), 'max': w.max(0), 'count': len(w)}
    m = lambda lab: label_stats[lab]['mean']
    assert m(RICA)[0] < 0 and m(RMCA)[0] < 0, 'R-ICA/R-MCA must have mean X < 0 (patient right)'
    assert m(LICA)[0] > 0 and m(LMCA)[0] > 0, 'L-ICA/L-MCA must have mean X > 0 (patient left)'
    assert m(RACA)[1] < m(BA)[1] and m(LACA)[1] < m(BA)[1], 'ACAs must be anterior (lower Y) to the basilar artery'
    assert m(RMCA)[2] > label_stats[RICA]['min'][2] and m(LMCA)[2] > label_stats[LICA]['min'][2], 'MCA superior to proximal ICA'
    assert m(RPCA)[2] > label_stats[BA]['min'][2] and m(LPCA)[2] > label_stats[BA]['min'][2], 'PCA superior to proximal BA'
    assert m(RACA)[2] > label_stats[RICA]['min'][2], 'ACA superior to proximal ICA'
    log('  LPS orientation assertions passed: ' + ', '.join(
        f'{LABEL_NAMES[k]} x̄={v["mean"][0]:+.1f}' for k, v in label_stats.items() if k in (RICA, RMCA, LICA, LMCA)))

    is_cta = cfg['modality'] == 'CTA'
    bg = -1024.0 if is_cta else 0.0

    # ======================= 1. Browser volume grid =======================
    wmin, wmax = world_bbox_of_volume(img.shape, wm)
    ext = wmax - wmin
    s = float(np.max(ext / np.array(TARGET_DIMS)))
    s = math.ceil(s * 100) / 100
    dims = tuple(int(min(TARGET_DIMS[a], math.floor(ext[a] / s) + 1)) for a in range(3))
    origin = wmin + (ext - (np.array(dims) - 1) * s) / 2.0
    spacing = (s, s, s)
    log(f'  browser grid dims {dims}, spacing {s:.2f} mm, origin {np.round(origin, 2)}')

    sigma = np.maximum(0.0, 0.3 * (s / zooms) - 0.2)
    img_smooth = ndi.gaussian_filter(img, sigma=sigma) if np.any(sigma > 0) else img
    vol = resample(img_smooth, wm, origin, spacing, dims, order=1, cval=bg)
    del img_smooth

    if is_cta:
        vol = np.clip(vol, -1024, 3071)
        vol[vol < -950] = -1024  # flatten air noise outside the head (lossless for DRR, ~25% smaller gzip)
    else:
        hi = float(np.percentile(img[img > 0], 99.99)) if np.any(img > 0) else 1000.0
        vol = np.clip(vol, 0, hi)
    vol_i16 = np.round(vol).astype('<i2')

    # Mask: partial-volume vote (nearest-neighbour consistent, preserves thin PCom/ACom)
    nzc = np.argwhere(seg > 0)
    lo = np.maximum(nzc.min(0) - 8, 0)
    hi_b = np.minimum(nzc.max(0) + 9, np.array(seg.shape))
    seg_crop = seg[lo[0]:hi_b[0], lo[1]:hi_b[1], lo[2]:hi_b[2]]
    best_frac = np.zeros(dims, np.float32)
    mask_grid = np.zeros(dims, np.uint8)
    msig = np.maximum(0.0, 0.33 * (s / zooms))
    for lab in label_stats:
        frac = ndi.gaussian_filter((seg_crop == lab).astype(np.float32), sigma=msig)
        r = resample(frac, wm, origin, spacing, dims, order=1, cval=0.0, src_offset=lo)
        upd = (r > best_frac) & (r >= 0.22)
        mask_grid[upd] = lab
        best_frac = np.maximum(best_frac, np.where(r >= 0.22, r, 0))
    # Also guarantee nearest-neighbour hits are kept
    nn = resample(seg_crop.astype(np.float32), wm, origin, spacing, dims, order=0, cval=0.0, src_offset=lo).astype(np.uint8)
    mask_grid[(mask_grid == 0) & (nn > 0)] = nn[(mask_grid == 0) & (nn > 0)]

    # Vessel intensity statistics for defaults
    vessel_vals = vol[mask_grid > 0]
    if is_cta:
        tissue_vals = vol[(vol > -100) & (vol < 120)]
        core_vals = vol[ndi.binary_erosion(mask_grid > 0)] if np.any(ndi.binary_erosion(mask_grid > 0)) else vessel_vals
        thr_default = int(round(np.clip(0.5 * (np.median(core_vals) + np.median(tissue_vals)), 130, 250)))
        win, lev = 700, 200
    else:
        tissue_vals = vol[(vol > np.percentile(vol, 40)) & (mask_grid == 0)]
        v_med = float(np.median(vessel_vals))
        t_med = float(np.median(tissue_vals))
        thr_default = int(round(0.5 * (v_med + t_med)))
        win = int(round(max(200.0, 1.6 * (v_med - t_med))))
        lev = int(round(0.5 * (v_med + t_med)))
    log(f'  vessel median {np.median(vessel_vals):.0f}, tissue median {np.median(tissue_vals):.0f}, threshold {thr_default}')

    # ======================= 2. Extraction grid =======================
    g = EXTRACT_GRID_MM
    seg_w = wm.vox2world(nzc.astype(float))
    e_min = np.maximum(seg_w.min(0) - 30.0, wmin)
    e_max = np.minimum(seg_w.max(0) + 30.0, wmax)
    e_dims = tuple(int(math.floor((e_max[a] - e_min[a]) / g)) + 1 for a in range(3))
    e_origin = e_min
    lab_e = resample(seg_crop.astype(np.float32), wm, e_origin, (g, g, g), e_dims, order=0, cval=0.0, src_offset=lo).astype(np.uint8)
    img_e = resample(img, wm, e_origin, (g, g, g), e_dims, order=1, cval=bg)
    log(f'  extraction grid {e_dims} @ {g} mm')

    # Distal contrast-enhanced cortical extension candidates
    lab_vals = img_e[lab_e > 0]
    v_med_e = float(np.median(lab_vals))
    if is_cta:
        core_med = float(np.median(img_e[ndi.binary_erosion(lab_e > 0)])) if np.any(ndi.binary_erosion(lab_e > 0)) else v_med_e
        thr_v = max(125.0, 0.45 * core_med)
        cand = (img_e > thr_v) & (img_e < 650)
        bone = ndi.binary_dilation(img_e > 750, iterations=3)
        cand &= ~bone
    else:
        brain_med = float(np.median(img_e[(lab_e == 0) & (img_e > np.percentile(img_e, 50))]))
        thr_v = brain_med + 0.38 * (v_med_e - brain_med)
        cand = img_e > thr_v
    dist_lab, near_idx = ndi.distance_transform_edt(lab_e == 0, sampling=(g, g, g), return_indices=True)
    near_lab = lab_e[tuple(near_idx)]
    del near_idx
    ext_mask = cand & (lab_e == 0) & (dist_lab <= 32.0) & np.isin(near_lab, list(DISTAL_LABELS))
    # keep only extension voxels connected to distal labelled arteries
    union = ext_mask | np.isin(lab_e, list(DISTAL_LABELS))
    cc, _ = ndi.label(union, structure=np.ones((3, 3, 3)))
    good_cc = np.unique(cc[np.isin(lab_e, list(DISTAL_LABELS))])
    good_cc = good_cc[good_cc > 0]
    ext_mask &= np.isin(cc, good_cc)
    del cc, union, cand
    full_label = lab_e.copy()
    full_label[ext_mask] = near_lab[ext_mask]
    is_ext = ext_mask
    vessel_all = full_label > 0
    dbf = ndi.distance_transform_edt(vessel_all, sampling=(g, g, g)).astype(np.float32)
    log(f'  labelled voxels {(lab_e > 0).sum()}, distal extension voxels {ext_mask.sum()} (thr {thr_v:.0f})')

    def e_world(idx3: np.ndarray) -> np.ndarray:
        return e_origin + idx3 * g

    # ======================= 3. Subtree skeletons =======================
    # Partition the vessel tree into three disjoint inflow subtrees (R-ICA, L-ICA, vertebrobasilar). The CoW
    # ring (ACom / PComs) is cut at the label boundary so every subtree stays acyclic. Vessel segments that are
    # not connected to their own inflow (e.g. an A2 filled only via the ACom because the ipsilateral A1 is
    # absent) are re-attached to whichever subtree actually supplies them.
    regions: dict[str, np.ndarray] = {}
    seeds: dict[str, tuple] = {}
    for name, labs in SUBTREES.items():
        region = np.isin(full_label, list(labs))
        prox_lab = {'right': RICA, 'left': LICA, 'posterior': BA}[name]
        cc, ncc = ndi.label(region, structure=np.ones((3, 3, 3)))
        prox_vox = np.argwhere(lab_e == prox_lab)
        if len(prox_vox) == 0:
            raise RuntimeError(f'{cid}: missing proximal label {prox_lab}')
        zw = e_world(prox_vox)[:, 2]
        band = prox_vox[zw <= zw.min() + 1.6]
        centroid = band.mean(0)
        seed_vox = tuple(band[np.argmin(np.linalg.norm(band - centroid, axis=1) - 2.0 * dbf[tuple(band.T)])])
        regions[name] = cc == cc[seed_vox]
        seeds[name] = seed_vox
    reassigned = []
    for _ in range(6):
        assigned = regions['right'] | regions['left'] | regions['posterior']
        leftover = vessel_all & ~assigned
        if not leftover.any():
            break
        lcc, nl = ndi.label(leftover, structure=np.ones((3, 3, 3)))
        changed = False
        for k in range(1, nl + 1):
            comp = lcc == k
            # only re-attach expert-labelled segments; orphaned distal-extension fragments are discarded
            if comp.sum() < 12 or not (comp & ~is_ext).any():
                continue
            touch = ndi.binary_dilation(comp, structure=np.ones((3, 3, 3)))
            for name in ('right', 'left', 'posterior'):
                if (touch & regions[name]).any():
                    regions[name] |= comp
                    labs_in = sorted({LABEL_NAMES.get(int(l), str(l)) for l in np.unique(full_label[comp]) if l})
                    reassigned.append(f'{"+".join(labs_in)} -> {name} subtree')
                    changed = True
                    break
        if not changed:
            break
    if reassigned:
        log('  re-attached disconnected segments: ' + '; '.join(reassigned))

    subtrees = {}
    for name in SUBTREES:
        coords, dvals, paths = teasar(regions[name], dbf, seeds[name], g, min_branch_mm=5.0)
        subtrees[name] = (coords, dvals, paths)
        log(f'  subtree {name}: {regions[name].sum()} voxels, {len(paths)} centerline branches')

    # ======================= 4. Build tree nodes =======================
    nodes: list[dict] = []
    node_by_id: dict[str, dict] = {}
    seq = [0]

    def new_node(p, r, parent, label, ext=False, seg_name=None, territory=None):
        seq[0] += 1
        nid = f'rc_{seq[0]}'
        nd = {'id': nid, 'p': [float(p[0]), float(p[1]), float(p[2])], 'r': float(r), 'pa': parent,
              'lab': int(label), 'ext': bool(ext), 's': seg_name, 't': territory, 'children': []}
        nodes.append(nd)
        node_by_id[nid] = nd
        if parent:
            node_by_id[parent]['children'].append(nid)
        return nid

    root_id = new_node((-10.0, -10.0, -162.0), 10.5, None, 0, seg_name='Ascending Aorta', territory='aorta')

    def add_polyline(parent_id, pts, radii, names, terr, label=0):
        """Adds resampled synthetic nodes; returns created ids."""
        ids = []
        prev = parent_id
        for p, r, nm in zip(pts, radii, names):
            prev = new_node(p, r, prev, label, seg_name=nm, territory=terr)
            ids.append(prev)
        return ids

    def add_spline_branch(parent_id, ctrl_pts, ctrl_r, seg_names, terr, label=0, step=3.6, ext=False):
        """Catmull-Rom resampled branch anchored cleanly at `parent_id`."""
        p0 = np.array(node_by_id[parent_id]['p'], float)
        r0 = min(float(node_by_id[parent_id]['r']), float(ctrl_r[0]))
        full_p = [p0] + [np.asarray(p, float) for p in ctrl_pts]
        full_r = [r0] + [float(r) for r in ctrl_r]
        smp = sample_spline(full_p, full_r, step)
        ids = []
        prev = parent_id
        n_out = max(1, len(smp) - 1)
        for i, (pt, rad) in enumerate(smp[1:]):
            if float(np.linalg.norm(pt - np.array(node_by_id[prev]['p'], float))) < 0.3:
                continue
            nm = seg_names[min(len(seg_names) - 1, int((i / n_out) * len(seg_names)))] if isinstance(seg_names, (list, tuple)) else seg_names
            prev = new_node(pt, rad, prev, label, ext=ext, seg_name=nm, territory=terr)
            ids.append(prev)
        return ids

    # --- Anatomical Type I Aortic Arch + Great Vessel Origins ---
    arch_seg1 = add_spline_branch(
        root_id,
        [[-12.0, -9.0, -152.0], [-12.0, -8.0, -144.0]],
        [10.2, 9.8],
        ['Aortic Arch'],
        'aorta',
        step=4.2,
    )
    brachio_origin_id = arch_seg1[-1]

    arch_seg2 = add_spline_branch(
        brachio_origin_id,
        [[-4.0, -5.0, -138.0], [3.0, -2.0, -137.0]],
        [9.6, 9.4],
        ['Aortic Arch'],
        'aorta',
        step=4.2,
    )
    l_cca_origin_id = arch_seg2[-1]

    arch_seg3 = add_spline_branch(
        l_cca_origin_id,
        [[11.0, 2.0, -139.0], [17.0, 6.0, -143.0]],
        [9.2, 9.0],
        ['Distal Aortic Arch'],
        'aorta',
        step=4.2,
    )
    l_subclav_origin_id = arch_seg3[-1]

    add_spline_branch(
        l_subclav_origin_id,
        [[23.0, 14.0, -152.0], [25.0, 20.0, -165.0]],
        [8.8, 8.6],
        ['Descending Thoracic Aorta'],
        'aorta',
        step=4.8,
    )

    brachio_ids = add_spline_branch(
        brachio_origin_id,
        [[-16.5, -7.0, -134.0], [-21.0, -5.0, -124.0]],
        [5.8, 5.4],
        ['Brachiocephalic Trunk'],
        'aorta',
        step=3.8,
    )
    brachio_bif_id = brachio_ids[-1]

    r_subclav_ids = add_spline_branch(
        brachio_bif_id,
        [[-34.0, -2.0, -126.0]],
        [4.2],
        ['R-Subclavian Artery'],
        'posterior',
        step=4.2,
    )
    r_vert_origin_id = r_subclav_ids[-1]
    add_spline_branch(r_vert_origin_id, [[-48.0, 2.0, -130.0]], [3.6], ['R-Subclavian Distal'], 'posterior', step=4.8)

    l_subclav_ids = add_spline_branch(
        l_subclav_origin_id,
        [[28.0, 9.0, -128.0]],
        [4.2],
        ['L-Subclavian Artery'],
        'posterior',
        step=4.2,
    )
    l_vert_origin_id = l_subclav_ids[-1]
    add_spline_branch(l_vert_origin_id, [[45.0, 12.0, -132.0]], [3.6], ['L-Subclavian Distal'], 'posterior', step=4.8)

    def build_cervical_access(side: str, seed_world: np.ndarray, seed_dir: np.ndarray, real_prox=None):
        """Anatomical CCA -> Carotid Bifurcation (+ ECA branches) -> Cervical ICA, or Dominant L-VA -> BA."""
        real_pts, real_r = (real_prox if real_prox is not None else (None, None))
        if real_pts is not None:
            k5 = min(len(real_pts) - 1, 8)
            rdir = real_pts[k5] - real_pts[0]
            rdir = rdir / (np.linalg.norm(rdir) + 1e-9)
            if rdir[2] < 0.25:
                rdir = rdir + np.array([0.0, 0.0, 0.7])
                rdir /= np.linalg.norm(rdir)
            seed_world, seed_dir = real_pts[0], rdir

        if side == 'posterior':
            terr = 'posterior'
            start_id = l_vert_origin_id
            ctrl = [np.array([20.0, 14.0, -110.0]), np.array([17.0, 17.0, -82.0])]
            rads = [2.25, 2.1]
            names = ['L-Vertebral V1', 'L-Vertebral V2']
            tag = 'L'
        else:
            sgn = -1.0 if side == 'right' else 1.0
            tag = 'R' if side == 'right' else 'L'
            terr = 'right_ica' if side == 'right' else 'left_ica'
            start_id = brachio_bif_id if side == 'right' else l_cca_origin_id
            if side == 'right':
                ctrl = [np.array([-25.0, -2.0, -104.0]), np.array([-27.0, 2.0, -82.0])]
                rads = [3.5, 3.4]
                names = ['R-CCA', 'R-Carotid Bifurcation']
            else:
                ctrl = [np.array([16.0, -1.0, -118.0]), np.array([25.0, 0.5, -100.0]), np.array([27.0, 2.0, -82.0])]
                rads = [3.6, 3.5, 3.4]
                names = ['L-CCA Proximal', 'L-CCA', 'L-Carotid Bifurcation']

        # Build proximal trunk up to Carotid Bifurcation (or L-VA V2)
        prox_ids = add_spline_branch(start_id, ctrl, rads, names, terr, step=3.2)
        bif_id = prox_ids[-1]
        bif_pos = np.array(node_by_id[bif_id]['p'], float)

        # Attach anatomical External Carotid Artery (ECA) + Facial/Maxillary, Occipital & STA branches
        if side != 'posterior':
            sgn = -1.0 if side == 'right' else 1.0
            eca_terr = 'right_eca' if side == 'right' else 'left_eca'
            eca_trunk = add_spline_branch(
                bif_id,
                [[sgn * 29.0, -8.5, -66.0], [sgn * 33.0, -12.5, -48.0]],
                [2.15, 1.75],
                [f'{tag}-ECA Proximal', f'{tag}-ECA Trunk'],
                eca_terr,
                step=4.0,
            )
            eca_mid = eca_trunk[-1]
            # Internal Maxillary / Facial branch
            add_spline_branch(
                eca_mid,
                [[sgn * 34.0, -25.0, -37.0], [sgn * 29.0, -43.0, -28.0]],
                [1.25, 0.60],
                [f'{tag}-ECA Internal Maxillary'],
                eca_terr,
                step=4.2,
            )
            # Occipital branch
            add_spline_branch(
                eca_mid,
                [[sgn * 36.0, 4.0, -44.0], [sgn * 42.0, 22.0, -32.0], [sgn * 38.0, 38.0, -18.0]],
                [1.15, 0.80, 0.50],
                [f'{tag}-ECA Occipital'],
                eca_terr,
                step=4.4,
            )
            # Superficial Temporal Artery (STA)
            add_spline_branch(
                eca_mid,
                [[sgn * 45.0, -8.0, -24.0], [sgn * 53.0, -3.0, 0.0], [sgn * 51.0, 5.0, 22.0]],
                [1.15, 0.80, 0.50],
                [f'{tag}-ECA Superficial Temporal'],
                eca_terr,
                step=4.4,
            )

        # Smooth cubic Bezier from Carotid Bifurcation / V2 up into the real artery entry
        p0 = bif_pos
        p3 = seed_world
        L = float(np.linalg.norm(p3 - p0))
        up = np.array([0.0, 0.14, 1.0]) / np.linalg.norm([0.0, 0.14, 1.0])
        bz = bezier(p0, p0 + up * 0.36 * L, p3 - seed_dir * 0.36 * L, p3, 140)
        seed_r = build_cervical_access.seed_radius
        end_r = max(seed_r, 2.0) if side != 'posterior' else max(seed_r, 1.75)
        if real_pts is not None:
            end_r = max(float(real_r[0]), 1.75 if side == 'posterior' else 2.0)
        vtag = tag
        if side == 'posterior' and real_pts is not None:
            vtag = 'R' if real_pts[0][0] < 0 else 'L'

        def name_at(p):
            if side == 'posterior':
                return f'{vtag}-Vertebral V3' if p[2] < -45 else f'{vtag}-Vertebral V4'
            return f'{tag}-ICA Cervical' if p[2] < -42 else f'{tag}-ICA Petrous'

        dense_p, dense_r, dense_n = [], [], []
        for k, p in enumerate(bz):
            f = k / (len(bz) - 1)
            dense_p.append(p)
            dense_r.append(rads[-1] * (1 - f) + end_r * f)
            dense_n.append(name_at(p))
        if real_pts is not None:
            for p, r in zip(real_pts[1:], real_r[1:]):
                dense_p.append(p)
                dense_r.append(float(np.clip(r, 1.25, 3.6)))
                dense_n.append(name_at(p))
        dense_p = np.array(dense_p)
        arc_dense = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense_p, axis=0), axis=1))])
        tgt = cfg['target']
        is_target_access = (
            (tgt == 'R-MCA' and side == 'right')
            or (tgt == 'L-MCA' and side == 'left')
            or (tgt == 'BA-TIP' and side == 'posterior')
        )
        poly = resample_polyline(dense_p, 2.5 if is_target_access else 3.2)
        arc_poly = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        out_r, out_n = [], []
        for a, p in zip(arc_poly, poly):
            k = int(np.clip(np.searchsorted(arc_dense, a), 0, len(dense_p) - 1))
            r = float(dense_r[k])
            is_real = real_pts is not None and p[2] > real_pts[0][2] + 0.5
            if not is_real:
                if side != 'posterior' and p[2] < -40:
                    r = max(r, 2.35)  # cervical runway for the 8F BGC / 6F aspiration catheter
                elif side == 'posterior':
                    r = max(r, 1.85)
            out_r.append(r)
            out_n.append(dense_n[k])
        dist_ids = add_polyline(bif_id, poly[1:-1], out_r[1:-1], out_n[1:-1], terr)
        return prox_ids + dist_ids, bif_id

    build_cervical_access.seed_radius = 2.0
    access_ids = {}
    subtree_entry = {}
    for name in ('right', 'left', 'posterior'):
        coords, dvals, paths = subtrees[name]
        first = paths[0]
        fw = e_world(coords[first])
        k6 = min(len(fw) - 1, max(1, int(6.0 / g)))
        d0 = fw[k6] - fw[0]
        d0 = d0 / (np.linalg.norm(d0) + 1e-9)
        if d0[2] < 0.2:
            d0 = d0 + np.array([0.0, 0.0, 0.6])
            d0 /= np.linalg.norm(d0)
        build_cervical_access.seed_radius = float(dvals[first[0]] + 0.3)
        real_prox = None
        if not is_cta:
            real_prox = trace_proximal_real(img, wm, fw[0], name, thr_v, wmin, wmax, bg)
            if real_prox is not None:
                log(f'  traced real {name} inflow artery {real_prox[0][-1][2] - real_prox[0][0][2]:.0f} mm down to z={real_prox[0][0][2]:.0f} mm '
                    f'(median r {np.median(real_prox[1]):.2f} mm)')
        ids, _ = build_cervical_access(name, fw[0], d0, real_prox)
        access_ids[name] = ids
        subtree_entry[name] = ids[-1]
        # Add contralateral Right Vertebral V1-V4 stopping just short of VBJ (acyclic, completes posterior arch!)
        if name == 'posterior':
            vbj_p = fw[0]
            add_spline_branch(
                r_vert_origin_id,
                [
                    [-21.0, 12.0, -108.0],
                    [-17.0, 17.0, -78.0],
                    [-17.0, 18.0, -48.0],
                    [-20.0, 22.0, -38.0],
                    [vbj_p[0] - 4.5, vbj_p[1] + 2.5, min(vbj_p[2] - 4.0, -24.0)],
                ],
                [1.9, 1.85, 1.75, 1.65, 1.5],
                ['R-Vertebral V1', 'R-Vertebral V2', 'R-Vertebral V2', 'R-Vertebral V3', 'R-Vertebral V4'],
                'posterior',
                step=4.2,
            )

    # Real centerline branches -> nodes
    for name in ('right', 'left', 'posterior'):
        coords, dvals, paths = subtrees[name]
        vox_to_path: dict[int, tuple[int, int]] = {}
        path_nodes: list[list[tuple[float, str]]] = []  # per path: [(arc, node_id)]
        kept_voxels: set[int] = set()
        for pi, path in enumerate(paths):
            pts = e_world(coords[path])
            labels = full_label[tuple(coords[path].T)]
            exts = is_ext[tuple(coords[path].T)]
            rad = dvals[path] + 0.5 * g
            # Truncate distal extensions: cap length, reject venous-calibre leaks
            ext_start = int(np.argmax(exts)) if exts.any() else len(path)
            if ext_start < len(path):
                ext_r = rad[ext_start:]
                ext_pts = pts[ext_start:]
                ext_len = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ext_pts, axis=0), axis=1))])
                if float(np.mean(ext_r)) > 1.9:
                    cut = ext_start
                else:
                    max_ext_mm = 18.0 if is_cta else 12.0
                    cut = ext_start + int(np.searchsorted(ext_len, max_ext_mm))
                cut = max(1, min(len(path), cut))
                path = path[:cut]
                pts, labels, exts, rad = pts[:cut], labels[:cut], exts[:cut], rad[:cut]
            if pi == 0:
                parent_id = subtree_entry[name]
            else:
                j = path[0]
                if j not in vox_to_path:
                    path_nodes.append([])
                    continue  # junction lies on a dropped portion
                ppi, ppos = vox_to_path[j]
                parent_arcs = path_nodes[ppi]
                if not parent_arcs:
                    path_nodes.append([])
                    continue
                parent_pts = e_world(coords[paths[ppi][:ppos + 1]])
                if len(parent_pts) > 1:
                    pts_s = ndi.uniform_filter1d(parent_pts, size=5, axis=0, mode='nearest')
                    s_j = float(np.linalg.norm(np.diff(pts_s, axis=0), axis=1).sum())
                else:
                    s_j = 0.0
                arcs = np.array([a for a, _ in parent_arcs])
                parent_id = parent_arcs[int(np.argmin(np.abs(arcs - s_j)))][1]
            # Smooth + resample
            total_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
            if len(pts) < 3 or total_len < 2.0:
                path_nodes.append([(0.0, parent_id)])
                for k, v in enumerate(path):
                    vox_to_path[v] = (pi, k)
                continue
            sm = ndi.uniform_filter1d(pts, size=5, axis=0, mode='nearest')
            sm[0] = pts[0]
            sm = np.vstack([np.array(node_by_id[parent_id]['p'])[None], sm[1:]]) if pi > 0 else sm
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))])
            rs = resample_polyline(sm, NODE_SPACING_MM)
            arcs_out = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rs, axis=0), axis=1))])
            rad_med = ndi.median_filter(rad, size=5, mode='nearest')
            entries = [(0.0, parent_id)]
            prev = parent_id
            for a, p in zip(arcs_out[1:], rs[1:]):
                k = int(np.clip(np.searchsorted(arc, a), 0, len(path) - 1))
                lab = int(labels[k])
                r = float(np.clip(rad_med[k], 0.55, 4.5))
                prev = new_node(p, r, prev, lab, ext=bool(exts[k]))
                entries.append((float(a), prev))
            path_nodes.append(entries)
            for k, v in enumerate(path):
                vox_to_path[v] = (pi, k)
                kept_voxels.add(v)

    # ======================= 5. Clean-up: drop tiny spurs =======================
    def subtree_len(nid):
        tot = 0.0
        stack = [nid]
        while stack:
            cur = stack.pop()
            for ch in node_by_id[cur]['children']:
                tot += float(np.linalg.norm(np.array(node_by_id[ch]['p']) - np.array(node_by_id[cur]['p'])))
                stack.append(ch)
        return tot

    removed = set()

    def remove_subtree(nid):
        stack = [nid]
        while stack:
            cur = stack.pop()
            removed.add(cur)
            stack.extend(node_by_id[cur]['children'])

    for nd in list(nodes):
        if nd['id'] in removed or len(nd['children']) < 2:
            continue
        for ch in list(nd['children']):
            if subtree_len(ch) + float(np.linalg.norm(np.array(node_by_id[ch]['p']) - np.array(nd['p']))) < 4.0:
                nd['children'].remove(ch)
                remove_subtree(ch)
    nodes = [n for n in nodes if n['id'] not in removed]
    node_by_id = {n['id']: n for n in nodes}

    # ======================= 6. Anatomical naming =======================
    def path_to_root(nid):
        out = []
        while nid:
            out.append(nid)
            nid = node_by_id[nid]['pa']
        return out[::-1]

    def deepest(pred):
        best, best_len = None, -1.0
        for n in nodes:
            if pred(n):
                L = len(path_to_root(n['id']))
                if L > best_len:
                    best, best_len = n['id'], L
        return best

    def lca(a, b):
        pa = path_to_root(a)
        pb = set(path_to_root(b))
        last = None
        for x in pa:
            if x in pb:
                last = x
        return last

    def arc_from(a, b):
        """arc length along tree path from ancestor a to descendant b"""
        path = path_to_root(b)
        idx = path.index(a)
        tot = 0.0
        for i in range(idx, len(path) - 1):
            tot += float(np.linalg.norm(np.array(node_by_id[path[i + 1]]['p']) - np.array(node_by_id[path[i]]['p'])))
        return tot

    def descendants(nid):
        out = []
        stack = list(node_by_id[nid]['children'])
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack.extend(node_by_id[cur]['children'])
        return out

    names_side = {'right': 'R', 'left': 'L'}
    anchors = {}
    for side, (ica, mca, aca, pcom) in {'right': (RICA, RMCA, RACA, RPCOM), 'left': (LICA, LMCA, LACA, LPCOM)}.items():
        tag = names_side[side]
        mca_deep = deepest(lambda n, mca=mca: n['lab'] == mca)
        aca_deep = deepest(lambda n, aca=aca: n['lab'] in (aca,))
        mca_path = path_to_root(mca_deep)
        m0 = next(x for x in mca_path if node_by_id[x]['lab'] == mca)
        term = lca(mca_deep, aca_deep) if (mca_deep and aca_deep) else None
        if term is None or node_by_id[term]['lab'] != ica:
            # ipsilateral ACA not supplied by this ICA (e.g. absent A1): terminus = MCA origin's parent
            term = node_by_id[m0]['pa']
        # M1/M2 bifurcation: first node on MCA path (after m0) with >=2 substantial children
        m_bif = None
        for x in mca_path[mca_path.index(m0):]:
            ch = [c for c in node_by_id[x]['children'] if subtree_len(c) > 8.0]
            if len(ch) >= 2 and arc_from(m0, x) >= 8.0:
                m_bif = x
                break
            if arc_from(m0, x) > 30.0:
                m_bif = x
                break
        if m_bif is None:
            m_bif = mca_path[-1]
        anchors[side] = {'term': term, 'm0': m0, 'm_bif': m_bif, 'mca_deep': mca_deep}
        m1_set = set(mca_path[mca_path.index(m0):mca_path.index(m_bif) + 1])
        bif_children = node_by_id[m_bif]['children']
        sup_child = None
        if len(bif_children) >= 2:
            zmeans = {c: np.mean([node_by_id[d]['p'][2] for d in [c] + descendants(c)]) for c in bif_children}
            sup_child = max(zmeans, key=zmeans.get)
        sup_set = set([sup_child] + descendants(sup_child)) if sup_child else set()
        term_z = node_by_id[term]['p'][2] if term else 0.0
        term_path = set(path_to_root(term)) if term else set()
        for n in nodes:
            lab = n['lab']
            if lab == ica:
                if n['id'] == term:
                    n['s'] = f'{tag}-ICA Terminus'
                elif n['p'][2] < term_z - 9.0:
                    n['s'] = f'{tag}-ICA Cavernous'
                else:
                    n['s'] = f'{tag}-ICA Supraclinoid'
            elif lab == mca:
                if n['id'] in m1_set:
                    n['s'] = f'{tag}-MCA M1/M2 Bifurcation' if n['id'] == m_bif else f'{tag}-MCA M1'
                elif n['ext']:
                    n['s'] = f'{tag}-MCA M3 Cortical'
                else:
                    n['s'] = f'{tag}-MCA M2 Superior' if n['id'] in sup_set else f'{tag}-MCA M2 Inferior'
            elif lab == aca:
                # A1 until ~14 mm from the ACA origin
                p = path_to_root(n['id'])
                a0 = next((x for x in p if node_by_id[x]['lab'] == aca), n['id'])
                d = arc_from(a0, n['id'])
                a0_parent = node_by_id[a0]['pa']
                via_acom = a0_parent is not None and node_by_id[a0_parent]['lab'] in (ACOM, RACA, LACA, A2_3RD)
                if n['ext']:
                    n['s'] = f'{tag}-ACA A3 Pericallosal'
                elif via_acom or d >= 13.0:
                    n['s'] = f'{tag}-ACA A2'
                else:
                    n['s'] = f'{tag}-ACA A1'
            elif lab == pcom:
                n['s'] = f'{tag}-PCom Artery'
    for n in nodes:
        lab = n['lab']
        if lab == ACOM:
            n['s'] = 'Anterior Communicating Artery (ACom)'
        elif lab == A2_3RD:
            n['s'] = 'Median Callosal Artery (3rd A2)'
        elif lab in (RPCA, LPCA):
            tag = 'R' if lab == RPCA else 'L'
            p = path_to_root(n['id'])
            p0 = next((x for x in p if node_by_id[x]['lab'] == lab), n['id'])
            d = arc_from(p0, n['id'])
            n['s'] = f'{tag}-PCA P3 Cortical' if n['ext'] else (f'{tag}-PCA P1' if d < 7.5 else f'{tag}-PCA P2')
        if lab != 0:
            n['t'] = TERRITORY.get(lab, 'posterior')
    # Basilar naming
    rp = deepest(lambda n: n['lab'] == RPCA)
    lp = deepest(lambda n: n['lab'] == LPCA)
    ba_tip = lca(rp, lp)
    for n in nodes:
        if n['lab'] == BA:
            n['s'] = 'Basilar Artery'
    ba_path = path_to_root(ba_tip)
    ba_nodes = [x for x in ba_path if node_by_id[x]['lab'] == BA]
    for i, x in enumerate(ba_nodes):
        dist_to_tip = arc_from(x, ba_tip)
        if x == ba_tip or dist_to_tip <= 5.0:
            node_by_id[x]['s'] = 'Basilar Artery Tip'
        elif i < len(ba_nodes) * 0.35:
            node_by_id[x]['s'] = 'Basilar Artery Proximal'
    if node_by_id[ba_tip]['lab'] != BA:
        node_by_id[ba_tip]['s'] = 'Basilar Artery Tip'
    for n in nodes:
        if not n['s']:
            n['s'] = LABEL_NAMES.get(n['lab'], 'Artery')
        if not n['t']:
            n['t'] = 'posterior'

    # ======================= 7. Clot anchor, cranial vault fit & lush cortical arborization =======================
    target = cfg['target']
    if target in ('R-MCA', 'L-MCA'):
        side = 'right' if target == 'R-MCA' else 'left'
        a = anchors[side]
        mpath = path_to_root(a['mca_deep'])
        i0 = mpath.index(a['m0'])
        clot = mpath[i0]
        for x in mpath[i0:]:
            if arc_from(a['m0'], x) >= 3.0:
                clot = x
                break
        territory_root = clot
        access = next(x for x in access_ids[side] if node_by_id[x]['p'][2] >= -72.0)
    else:
        bpath = path_to_root(ba_tip)
        it = bpath.index(ba_tip)
        clot = bpath[max(0, it - 2)]
        territory_root = ba_tip
        access = next(x for x in access_ids['posterior'] if node_by_id[x]['p'][2] >= -76.0)

    # Fit cranial vault inner-table ellipsoid so cortical arteries & venous sinuses conform to this exact patient
    vault = fit_cranial_vault(vol, origin, s, is_cta)
    vc, va = vault['center'], vault['semiAxes']

    def vp(u: float, v: float, w: float, shell: float) -> np.ndarray:
        return vault_point(vc, va, u, v, w, shell)

    def add_cortical_twig(parent_id: str, waypoints: list[np.ndarray], r_start: float, r_end: float,
                          seg_name: str, terr: str, lab: int, step: float = 4.2, wave_seed: float = 0.0):
        """Organic, gently undulating cortical twig anchored with tangent continuity onto `parent_id`."""
        p0 = np.array(node_by_id[parent_id]['p'], float)
        pa_id = node_by_id[parent_id]['pa']
        in_dir = (p0 - np.array(node_by_id[pa_id]['p'], float)) if pa_id else np.array([0.0, 0.0, 1.0])
        in_dir = in_dir / (np.linalg.norm(in_dir) + 1e-9)
        ctrl = [p0]
        prev = p0
        vc_arr = np.array(vc, float)
        va_arr = np.array(va, float)

        def clamp_vault(pt: np.ndarray, max_shell: float = 0.91) -> np.ndarray:
            rel = (pt - vc_arr) / va_arr
            rnorm = float(np.linalg.norm(rel))
            return vc_arr + (rel / rnorm) * max_shell * va_arr if rnorm > max_shell else pt

        for idx_w, wp in enumerate(waypoints):
            d = wp - prev
            dist = float(np.linalg.norm(d))
            if dist < 2.0:
                continue
            uvec = d / dist
            ref = np.array([0.0, 0.0, 1.0]) if abs(uvec[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            perp1 = np.cross(uvec, ref)
            perp1 /= (np.linalg.norm(perp1) + 1e-9)
            perp2 = np.cross(uvec, perp1)
            # Insert two soft S-curved gyral waypoints so branches sweep organically instead of straight chevrons
            if dist > 16.0:
                w1 = prev + 0.33 * d + (2.6 * in_dir if idx_w == 0 else np.zeros(3)) + perp1 * (2.1 * math.sin(wave_seed + idx_w * 1.9)) + perp2 * (1.2 * math.cos(wave_seed))
                w2 = prev + 0.68 * d - perp1 * (1.8 * math.sin(wave_seed + idx_w * 1.9 + 0.6)) + perp2 * (1.1 * math.sin(wave_seed + 1.2))
                ctrl.append(clamp_vault(w1, 0.90))
                ctrl.append(clamp_vault(w2, 0.90))
            elif dist > 9.0:
                mid = prev + 0.50 * d + (1.8 * in_dir if idx_w == 0 else np.zeros(3)) + perp1 * (1.5 * math.sin(wave_seed + idx_w * 1.7))
                ctrl.append(clamp_vault(mid, 0.90))
            ctrl.append(wp)
            prev = wp
        if len(ctrl) < 2:
            return []
        radii = np.linspace(r_start, r_end, len(ctrl)).tolist()
        smp = sample_spline(ctrl, radii, step)
        created = []
        cur_p = parent_id
        for pt, rad in smp[1:]:
            if float(np.linalg.norm(pt - np.array(node_by_id[cur_p]['p'], float))) < 0.35:
                continue
            cur_p = new_node(pt, float(max(0.32, rad)), cur_p, lab, ext=True, seg_name=seg_name, territory=terr)
            created.append(cur_p)
        return created

    def nearest_anchor(candidates: list[str], target_pt: np.ndarray) -> str:
        return min(candidates, key=lambda nid: float(np.linalg.norm(np.array(node_by_id[nid]['p']) - target_pt)))

    # --- 7A. Bilateral Ophthalmic Arteries (anterior-most clinoid ICA bend -> orbit) ---
    for side_idx, (side_name, ica_lab) in enumerate((('right', RICA), ('left', LICA))):
        sgn = -1.0 if side_name == 'right' else 1.0
        tag = 'R' if side_name == 'right' else 'L'
        terr = 'right_ica' if side_name == 'right' else 'left_ica'
        term_id = anchors[side_name]['term']
        ica_path = [x for x in path_to_root(term_id) if node_by_id[x]['lab'] == ica_lab and x != term_id]
        if ica_path:
            upper = ica_path[len(ica_path) // 3:] or ica_path
            oph_parent = min(upper, key=lambda x: node_by_id[x]['p'][1])
            op = np.array(node_by_id[oph_parent]['p'], float)
            add_cortical_twig(
                oph_parent,
                [
                    op + np.array([sgn * 5.0, -13.0, 1.2]),
                    op + np.array([sgn * 11.0, -26.0, 2.4]),
                    op + np.array([sgn * 14.0, -35.0, 4.5]),
                ],
                0.50, 0.32, f'{tag}-Ophthalmic Artery', terr, ica_lab, step=4.2, wave_seed=0.4 + side_idx,
            )

    # --- 7B. Bilateral Sylvian MCA Candelabra (dichotomous M2 -> M3 -> 12 organic vault-conformal M4 branches) ---
    twig_step_mca = 4.3
    for side_idx, (side_name, mca_lab) in enumerate((('right', RMCA), ('left', LMCA))):
        sgn = -1.0 if side_name == 'right' else 1.0
        tag = 'R' if side_name == 'right' else 'L'
        terr = 'right_mca' if side_name == 'right' else 'left_mca'
        a = anchors[side_name]
        is_occluded_mca = (target == 'R-MCA' and side_name == 'right') or (target == 'L-MCA' and side_name == 'left')
        base_root = clot if is_occluded_mca else a['m0']
        pool = [x for x in descendants(base_root) if node_by_id[x]['lab'] == mca_lab]
        dist_pool = [x for x in pool if arc_from(base_root, x) >= (8.0 if is_occluded_mca else 12.0)] or pool or [a['m_bif']]
        leaf_pool = [x for x in dist_pool if len(node_by_id[x]['children']) == 0] or dist_pool

        sup_hub = vp(sgn * 0.72, -0.18, 0.30, 0.80)
        mid_hub = vp(sgn * 0.75, 0.14, 0.32, 0.82)
        inf_hub = vp(sgn * 0.78, 0.28, 0.14, 0.83)

        sup_anchor = nearest_anchor(leaf_pool, sup_hub)
        mid_anchor = nearest_anchor(leaf_pool, mid_hub)
        inf_anchor = nearest_anchor(leaf_pool, inf_hub)

        # Superior division -> Prefrontal M3 stem (3 M4 twigs) + Precentral M3 stem (2 M4 twigs)
        sup_stem = add_cortical_twig(sup_anchor, [sup_hub], 0.90, 0.80, f'{tag}-MCA M2 Superior', terr, mca_lab, step=4.0, wave_seed=1.1 + side_idx)
        sup_tip = sup_stem[-1] if sup_stem else sup_anchor

        pref_stem = add_cortical_twig(sup_tip, [vp(sgn * 0.76, -0.36, 0.28, 0.85)], 0.78, 0.68, f'{tag}-MCA M3 Prefrontal', terr, mca_lab, step=twig_step_mca, wave_seed=1.7 + side_idx)
        pref_tip = pref_stem[-1] if pref_stem else sup_tip
        for bi, (bname, u, v_c, w, sh) in enumerate([
            ('M4 Orbitofrontal', sgn * 0.76, -0.66, 0.06, 0.88),
            ('M4 Prefrontal Ant', sgn * 0.70, -0.54, 0.44, 0.89),
            ('M4 Prefrontal Post', sgn * 0.64, -0.32, 0.68, 0.90),
        ]):
            add_cortical_twig(pref_tip, [vp(u, v_c, w, sh)], 0.66, 0.42, f'{tag}-MCA {bname}', terr, mca_lab, step=twig_step_mca, wave_seed=2.0 + bi + side_idx * 3.1)

        prec_stem = add_cortical_twig(sup_tip, [vp(sgn * 0.74, -0.10, 0.56, 0.86)], 0.76, 0.66, f'{tag}-MCA M3 Precentral', terr, mca_lab, step=twig_step_mca, wave_seed=3.4 + side_idx)
        prec_tip = prec_stem[-1] if prec_stem else sup_tip
        for bi, (bname, u, v_c, w, sh) in enumerate([
            ('M4 Precentral Ant', sgn * 0.58, -0.14, 0.79, 0.90),
            ('M4 Precentral Sup', sgn * 0.50, 0.04, 0.85, 0.90),
        ]):
            add_cortical_twig(prec_tip, [vp(u, v_c, w, sh)], 0.64, 0.42, f'{tag}-MCA {bname}', terr, mca_lab, step=twig_step_mca, wave_seed=4.5 + bi + side_idx * 2.1)

        # Middle division -> Rolandic/Parietal M3 stem (3 M4 twigs)
        mid_stem = add_cortical_twig(mid_anchor, [mid_hub], 0.88, 0.78, f'{tag}-MCA M2 Central', terr, mca_lab, step=4.0, wave_seed=5.2 + side_idx)
        mid_tip = mid_stem[-1] if mid_stem else mid_anchor

        rol_stem = add_cortical_twig(mid_tip, [vp(sgn * 0.68, 0.24, 0.60, 0.87)], 0.74, 0.64, f'{tag}-MCA M3 Rolandic', terr, mca_lab, step=twig_step_mca, wave_seed=6.1 + side_idx)
        rol_tip = rol_stem[-1] if rol_stem else mid_tip
        for bi, (bname, u, v_c, w, sh) in enumerate([
            ('M4 Central Rolandic', sgn * 0.54, 0.18, 0.81, 0.90),
            ('M4 Postcentral', sgn * 0.54, 0.34, 0.76, 0.90),
            ('M4 Anterior Parietal', sgn * 0.52, 0.52, 0.66, 0.90),
        ]):
            add_cortical_twig(rol_tip, [vp(u, v_c, w, sh)], 0.62, 0.42, f'{tag}-MCA {bname}', terr, mca_lab, step=twig_step_mca, wave_seed=7.1 + bi + side_idx * 2.7)

        # Inferior division -> Angular M3 stem (2 M4 twigs) + Temporal M3 stem (2 M4 twigs)
        inf_stem = add_cortical_twig(inf_anchor, [inf_hub], 0.88, 0.76, f'{tag}-MCA M2 Inferior', terr, mca_lab, step=4.0, wave_seed=9.3 + side_idx)
        inf_tip = inf_stem[-1] if inf_stem else inf_anchor

        ang_stem = add_cortical_twig(inf_tip, [vp(sgn * 0.72, 0.56, 0.34, 0.87)], 0.74, 0.64, f'{tag}-MCA M3 Angular', terr, mca_lab, step=twig_step_mca, wave_seed=10.2 + side_idx)
        ang_tip = ang_stem[-1] if ang_stem else inf_tip
        for bi, (bname, u, v_c, w, sh) in enumerate([
            ('M4 Posterior Parietal', sgn * 0.56, 0.66, 0.48, 0.90),
            ('M4 Angular', sgn * 0.64, 0.74, 0.18, 0.89),
        ]):
            add_cortical_twig(ang_tip, [vp(u, v_c, w, sh)], 0.62, 0.42, f'{tag}-MCA {bname}', terr, mca_lab, step=twig_step_mca, wave_seed=11.5 + bi + side_idx * 2.3)

        temp_stem = add_cortical_twig(inf_tip, [vp(sgn * 0.84, 0.34, -0.02, 0.86)], 0.72, 0.62, f'{tag}-MCA M3 Posterior Temporal', terr, mca_lab, step=twig_step_mca, wave_seed=12.9 + side_idx)
        temp_tip = temp_stem[-1] if temp_stem else inf_tip
        for bi, (bname, u, v_c, w, sh) in enumerate([
            ('M4 Posterior Temporal', sgn * 0.78, 0.58, -0.10, 0.88),
            ('M4 Middle Temporal', sgn * 0.86, 0.26, -0.20, 0.87),
        ]):
            add_cortical_twig(temp_tip, [vp(u, v_c, w, sh)], 0.60, 0.42, f'{tag}-MCA {bname}', terr, mca_lab, step=twig_step_mca, wave_seed=13.8 + bi + side_idx * 1.9)

    # --- 7C. Bilateral ACA Pericallosal & Callosomarginal Cortical Fans (4 twigs/side) ---
    twig_step_aca = 4.3
    for side_idx, (side_name, aca_lab) in enumerate((('right', RACA), ('left', LACA))):
        sgn = -1.0 if side_name == 'right' else 1.0
        tag = 'R' if side_name == 'right' else 'L'
        terr = 'right_aca' if side_name == 'right' else 'left_aca'
        aca_nodes = [n['id'] for n in nodes if n['lab'] == aca_lab]
        if not aca_nodes:
            continue
        aca_tip = max(aca_nodes, key=lambda x: node_by_id[x]['p'][2])
        peri_1 = add_cortical_twig(
            aca_tip,
            [vp(sgn * 0.07, -0.34, 0.48, 0.72), vp(sgn * 0.07, -0.04, 0.62, 0.74)],
            0.82, 0.66, f'{tag}-ACA A3 Pericallosal', terr, aca_lab, step=twig_step_aca, wave_seed=15.0 + side_idx,
        )
        mid_peri = peri_1[-1] if peri_1 else aca_tip
        add_cortical_twig(
            mid_peri,
            [vp(sgn * 0.07, 0.28, 0.66, 0.78), vp(sgn * 0.08, 0.50, 0.52, 0.84)],
            0.64, 0.42, f'{tag}-ACA A3 Pericallosal', terr, aca_lab, step=twig_step_aca, wave_seed=16.5 + side_idx,
        )
        calloso = add_cortical_twig(
            aca_tip,
            [vp(sgn * 0.09, -0.56, 0.50, 0.82), vp(sgn * 0.10, -0.38, 0.74, 0.85)],
            0.76, 0.60, f'{tag}-ACA Callosomarginal', terr, aca_lab, step=twig_step_aca, wave_seed=17.4 + side_idx,
        )
        cal_mid = calloso[len(calloso) // 2] if calloso else aca_tip
        cal_tip = calloso[-1] if calloso else aca_tip

        add_cortical_twig(aca_tip, [vp(sgn * 0.09, -0.78, 0.18, 0.85)], 0.66, 0.42, f'{tag}-ACA Frontopolar', terr, aca_lab, step=twig_step_aca, wave_seed=18.0 + side_idx)
        add_cortical_twig(cal_mid, [vp(sgn * 0.10, -0.64, 0.58, 0.88)], 0.60, 0.42, f'{tag}-ACA Ant Internal Frontal', terr, aca_lab, step=twig_step_aca, wave_seed=19.2 + side_idx)
        add_cortical_twig(cal_tip, [vp(sgn * 0.10, -0.24, 0.86, 0.89)], 0.58, 0.42, f'{tag}-ACA Mid Internal Frontal', terr, aca_lab, step=twig_step_aca, wave_seed=20.4 + side_idx)
        add_cortical_twig(mid_peri, [vp(sgn * 0.10, 0.10, 0.89, 0.89)], 0.60, 0.42, f'{tag}-ACA Paracentral', terr, aca_lab, step=twig_step_aca, wave_seed=21.6 + side_idx)

    # --- 7D. Bilateral PCA P2/P3 Calcarine, Parieto-Occipital & Temporal Cortical Fans ---
    twig_step_pca = 4.3
    for side_idx, (side_name, pca_lab) in enumerate((('right', RPCA), ('left', LPCA))):
        sgn = -1.0 if side_name == 'right' else 1.0
        tag = 'R' if side_name == 'right' else 'L'
        pca_pool = [x for x in descendants(ba_tip) if node_by_id[x]['lab'] == pca_lab]
        if not pca_pool:
            continue
        pca_tip = max(pca_pool, key=lambda x: node_by_id[x]['p'][1])
        po_stem = add_cortical_twig(pca_tip, [vp(sgn * 0.24, 0.60, 0.24, 0.78)], 0.74, 0.62, f'{tag}-PCA P3 Parieto-Occipital', 'posterior', pca_lab, step=twig_step_pca, wave_seed=24.0 + side_idx)
        po_tip = po_stem[-1] if po_stem else pca_tip
        add_cortical_twig(po_tip, [vp(sgn * 0.16, 0.78, 0.44, 0.88)], 0.60, 0.42, f'{tag}-PCA P3 Parieto-Occipital Sup', 'posterior', pca_lab, step=twig_step_pca, wave_seed=25.0 + side_idx)
        add_cortical_twig(po_tip, [vp(sgn * 0.38, 0.74, 0.22, 0.88)], 0.60, 0.42, f'{tag}-PCA P3 Parieto-Occipital Lat', 'posterior', pca_lab, step=twig_step_pca, wave_seed=26.1 + side_idx)
        add_cortical_twig(pca_tip, [vp(sgn * 0.14, 0.88, 0.02, 0.88)], 0.70, 0.42, f'{tag}-PCA P3 Calcarine', 'posterior', pca_lab, step=twig_step_pca, wave_seed=27.2 + side_idx)
        add_cortical_twig(pca_tip, [vp(sgn * 0.46, 0.66, -0.18, 0.86)], 0.66, 0.42, f'{tag}-PCA P3 Posterior Temporal', 'posterior', pca_lab, step=twig_step_pca, wave_seed=28.3 + side_idx)

    # Propagate target territory AFTER cortical fans are attached so 100% of distal branches are tagged!
    target_ids = [territory_root] + descendants(territory_root)
    for x in target_ids:
        node_by_id[x]['tt'] = 1
    log(f'  clot anchor {clot} ({node_by_id[clot]["s"]}), {len(target_ids)} target-territory nodes, access {node_by_id[access]["s"]}')

    # ======================= 8. Validation =======================
    ids = {n['id'] for n in nodes}
    roots = [n for n in nodes if n['pa'] is None]
    assert len(roots) == 1, 'graph must have exactly one root'
    seen = set()
    order = [root_id]
    while order:
        cur = order.pop()
        assert cur not in seen, 'cycle detected'
        seen.add(cur)
        order.extend(node_by_id[cur]['children'])
    assert seen == ids, 'graph must be a single connected tree'
    for n in nodes:
        if n['pa']:
            d = float(np.linalg.norm(np.array(n['p']) - np.array(node_by_id[n['pa']]['p'])))
            assert 0.2 < d < 6.5, f'bad edge length {d:.2f} at {n["id"]} ({n["s"]}, parent={node_by_id[n["pa"]]["s"]})'
    assert len(target_ids) >= 20, f'only {len(target_ids)} target territory nodes'
    for side in ('right', 'left'):
        mx = [n['p'][0] for n in nodes if n['lab'] == (RMCA if side == 'right' else LMCA)]
        assert (np.mean(mx) < 0) == (side == 'right'), 'graph MCA laterality mismatch'

    # BFS order for JSON
    bfs = []
    q = [root_id]
    while q:
        cur = q.pop(0)
        bfs.append(cur)
        q.extend(node_by_id[cur]['children'])
    json_nodes = []
    for nid in bfs:
        n = node_by_id[nid]
        jn = {'id': nid, 'p': [round(v, 2) for v in n['p']], 'r': round(n['r'], 2), 'pa': n['pa'], 's': n['s'], 't': n['t']}
        if n.get('tt'):
            jn['tt'] = 1
        json_nodes.append(jn)

    clot_p = node_by_id[clot]['p']
    planes = {
        'R-MCA': ({'laoRao': 0, 'cranCaud': 8}, {'laoRao': 90, 'cranCaud': 0}),
        'L-MCA': ({'laoRao': -12, 'cranCaud': 10}, {'laoRao': 90, 'cranCaud': 0}),
        'BA-TIP': ({'laoRao': 0, 'cranCaud': -22}, {'laoRao': 90, 'cranCaud': 0}),
    }[target]
    plane_a = {**planes[0], 'fovCm': 22, 'panX': round(clot_p[0] * 0.7, 1), 'panY': round(clot_p[2] + 6, 1), 'collimationX': 0.08, 'collimationY': 0.06}
    plane_b = {**planes[1], 'fovCm': 22, 'panX': round(clot_p[1] * 0.8, 1), 'panY': round(clot_p[2] + 6, 1), 'collimationX': 0.08, 'collimationY': 0.06}

    # ======================= 9. Venous sinus atlas fitted to the real cranial vault =======================
    venous = build_venous_atlas(vault['center'], vault['semiAxes'])
    log(f'  cranial vault fit: centre {vault["center"]}, semi-axes {vault["semiAxes"]} '
        f'({vault["hits"]} rim hits, {vault["azSamples"]} vertex samples) -> {len(venous)} venous paths')

    # ======================= 10. Write assets =======================
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vol_bytes = np.asfortranarray(vol_i16).ravel(order='F').astype('<i2').tobytes()
    mask_bytes = np.asfortranarray(mask_grid).ravel(order='F').astype(np.uint8).tobytes()
    vol_file, mask_file = f'{cid}.vol.gz', f'{cid}.mask.gz'
    (OUT_DIR / vol_file).write_bytes(gzip_bytes(vol_bytes))
    (OUT_DIR / mask_file).write_bytes(gzip_bytes(mask_bytes))

    case_json = {
        'formatVersion': 2,
        'id': cid,
        'title': cfg['title'],
        'subtitle': cfg['subtitle'],
        'patientAge': cfg['patientAge'],
        'patientSex': cfg['patientSex'],
        'nihss': cfg['nihss'],
        'onsetMinutes': cfg['onsetMinutes'],
        'aspectsScore': cfg['aspectsScore'],
        'occlusionLabel': cfg['occlusionLabel'],
        'archType': 'Custom',
        'difficulty': cfg['difficulty'],
        'clinicalSummary': cfg['summary'],
        'modality': cfg['modality'],
        'recommendedPlaneA': plane_a,
        'recommendedPlaneB': plane_b,
        'initialClotNodeId': clot,
        'initialClotLengthMm': cfg['clotLengthMm'],
        'initialClotFirmness': cfg['clotFirmness'],
        'datasetSource': DATASET_SOURCE,
        'datasetLicense': DATASET_LICENSE,
        'datasetUrl': DATASET_URL,
        'anatomyVariantNote': cfg['variantNote'],
        'graph': {
            'id': f'graph_{cid}',
            'rootNodeId': root_id,
            'recommendedAccessNodeId': access,
            'archType': 'Custom',
            'nodes': json_nodes,
            'cranialVault': {'center': vault['center'], 'semiAxes': vault['semiAxes']},
            'venousSinuses': venous,
        },
        'volume': {
            'id': f'vol_{cid}',
            'modality': cfg['modality'],
            'patientLabel': cfg['patientLabel'],
            'dims': list(dims),
            'spacing': [round(v, 4) for v in spacing],
            'origin': {'x': round(float(origin[0]), 3), 'y': round(float(origin[1]), 3), 'z': round(float(origin[2]), 3)},
            'minVal': int(vol_i16.min()),
            'maxVal': int(vol_i16.max()),
            'defaultWindow': int(win),
            'defaultLevel': int(lev),
            'vesselThresholdDefault': int(thr_default),
            'originalDims': [int(v) for v in seg.shape],
            'originalSpacing': [round(float(v), 5) for v in zooms],
            'volFile': vol_file,
            'maskFile': mask_file,
        },
    }
    (OUT_DIR / f'{cid}.case.json').write_text(json.dumps(case_json, separators=(',', ':')))
    log(f'  wrote {cid}.case.json ({len(json_nodes)} nodes), {vol_file} ({(OUT_DIR / vol_file).stat().st_size / 1e6:.2f} MB), '
        f'{mask_file} ({(OUT_DIR / mask_file).stat().st_size / 1e3:.1f} KB)')

    if cid == 'topcow_ct_004':
        # Standard NIfTI-1 of the resampled real CTA for the live browser importer.
        aff = np.array([[-s, 0, 0, -origin[0]], [0, -s, 0, -origin[1]], [0, 0, s, origin[2]], [0, 0, 0, 1]], float)
        nii = nib.Nifti1Image(np.asarray(vol_i16, dtype=np.int16), aff)
        nii.header.set_xyzt_units('mm')
        nii.header['descrip'] = b'TopCoW2024 CT004 resampled LPS (CC BY-NC-SA 4.0)'
        tmp = OUT_DIR / 'sample_topcow_ct_004.nii'
        nib.save(nii, str(tmp))
        (OUT_DIR / 'sample_topcow_ct_004.nii.gz').write_bytes(gzip_bytes(tmp.read_bytes()))
        tmp.unlink()
        log(f'  wrote sample_topcow_ct_004.nii.gz ({(OUT_DIR / "sample_topcow_ct_004.nii.gz").stat().st_size / 1e6:.2f} MB)')

    return {'id': cid, 'nodes': len(json_nodes), 'targets': len(target_ids), 'dims': dims}


def main() -> int:
    only = set(sys.argv[1:])
    results = []
    for cfg in CASES:
        if only and cfg['id'] not in only:
            continue
        results.append(process_case(cfg))
    log('\nSummary: ' + json.dumps(results))
    attribution = (
        'Real clinical cases derived from the TopCoW 2024 MICCAI challenge dataset\n'
        '(University Hospital Zurich; https://topcow24.grand-challenge.org/), licensed CC BY-NC-SA 4.0.\n'
        'Volumes were resampled to a browser grid and re-oriented to DICOM LPS; centerline graphs were derived\n'
        'from the expert Circle of Willis masks. Occlusion scenarios are simulated for education only.\n'
    )
    (OUT_DIR / 'ATTRIBUTION.txt').write_text(attribution)
    return 0


if __name__ == '__main__':
    sys.exit(main())
