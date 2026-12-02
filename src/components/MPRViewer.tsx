import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair } from 'lucide-react';
import { MedicalVolume, VascularGraph, Vec3 } from '../types/simulation';
import { Button, Chip, cx } from './ui';

export interface MPRViewerProps {
  volume: MedicalVolume;
  graph: VascularGraph;
  clotNodeId: string;
  thresholdHu: number;
  windowWidth: number;
  windowLevel: number;
  showSegmentationOverlay: boolean;
  showMip: boolean;
  onSelectClotPoint?: (worldPos: Vec3) => void;
}

type PlaneType = 'axial' | 'coronal' | 'sagittal';

/** TopCoW 2024 13-class Circle of Willis labels */
const TOPCOW_CLASS_NAMES: Record<number, string> = {
  1: 'BA',
  2: 'R-PCA',
  3: 'L-PCA',
  4: 'R-ICA',
  5: 'R-MCA',
  6: 'L-ICA',
  7: 'L-MCA',
  8: 'R-Pcom',
  9: 'L-Pcom',
  10: 'Acom',
  11: 'R-ACA',
  12: 'L-ACA',
  15: '3rd-A2',
};

// Vessel class colours painted into the slices. The legend under the planes is built from
// these same constants, so the swatches can never drift from what is drawn.
const COLOR_ICA_MCA: [number, number, number] = [34, 211, 238];
const COLOR_ACA: [number, number, number] = [245, 158, 11];
const COLOR_POSTERIOR: [number, number, number] = [167, 139, 250];

const VESSEL_LEGEND: Array<{ label: string; title: string; color: [number, number, number] }> = [
  { label: 'ICA / MCA', title: 'Internal carotid and middle cerebral arteries', color: COLOR_ICA_MCA },
  { label: 'ACA', title: 'Anterior cerebral and anterior communicating arteries', color: COLOR_ACA },
  {
    label: 'Basilar / PCA',
    title: 'Basilar, posterior cerebral and posterior communicating arteries',
    color: COLOR_POSTERIOR,
  },
];

// Overlay colours drawn on the canvas (TORQ M1 Vulcanite & Glacier tokens, see src/index.css)
const RGB_ACCENT = '91, 182, 223';
const RGB_DANGER = '224, 88, 82';
const RGB_INFO = '127, 200, 232';
const RGB_INK = '238, 243, 246';

/** Quiet backing plate so corner read-outs stay legible over bright bone. */
const HUD_PLATE = 'rounded bg-well/60 px-1.5 py-0.5';

/** ICA/MCA = cyan, ACA/ACom/3rd-A2 = amber, BA/PCA/PCom = violet */
function topCowClassColor(cls: number): [number, number, number] {
  if (cls === 4 || cls === 5 || cls === 6 || cls === 7) return COLOR_ICA_MCA;
  if (cls === 10 || cls === 11 || cls === 12 || cls === 15) return COLOR_ACA;
  if (cls === 1 || cls === 2 || cls === 3 || cls === 8 || cls === 9) return COLOR_POSTERIOR;
  return COLOR_ICA_MCA;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function worldToVoxel(p: Vec3, volume: MedicalVolume): [number, number, number] {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;
  const vx = clamp(Math.round((p.x - volume.origin.x) / Math.max(1e-4, dx)), 0, Math.max(0, nx - 1));
  const vy = clamp(Math.round((p.y - volume.origin.y) / Math.max(1e-4, dy)), 0, Math.max(0, ny - 1));
  const vz = clamp(Math.round((p.z - volume.origin.z) / Math.max(1e-4, dz)), 0, Math.max(0, nz - 1));
  return [vx, vy, vz];
}

function voxelToWorld(vx: number, vy: number, vz: number, volume: MedicalVolume): Vec3 {
  const [dx, dy, dz] = volume.spacing;
  return {
    x: volume.origin.x + vx * dx,
    y: volume.origin.y + vy * dy,
    z: volume.origin.z + vz * dz,
  };
}

interface PlaneConfig {
  plane: PlaneType;
  title: string;
  top: string;
  bottom: string;
  left: string;
  right: string;
}

const PLANES: PlaneConfig[] = [
  { plane: 'axial', title: 'Axial', top: 'A', bottom: 'P', left: 'R', right: 'L' },
  { plane: 'coronal', title: 'Coronal', top: 'S', bottom: 'I', left: 'R', right: 'L' },
  { plane: 'sagittal', title: 'Sagittal', top: 'S', bottom: 'I', left: 'A', right: 'P' },
];

export const MPRViewer: React.FC<MPRViewerProps> = ({
  volume,
  graph,
  clotNodeId,
  thresholdHu,
  windowWidth,
  windowLevel,
  showSegmentationOverlay,
  showMip,
  onSelectClotPoint,
}) => {
  const [nx, ny, nz] = volume.dims;
  const [dx, dy, dz] = volume.spacing;

  // Voxel coordinates of the active clot node
  const clotVoxel = useMemo<[number, number, number]>(() => {
    const node = graph.nodes[clotNodeId];
    if (node) return worldToVoxel(node.position, volume);
    return [Math.floor(nx / 2), Math.floor(ny / 2), Math.floor(nz / 2)];
  }, [graph, clotNodeId, volume, nx, ny, nz]);

  // Synchronized 3D crosshair voxel index [x, y, z]
  const [slices, setSlices] = useState<[number, number, number]>(clotVoxel);
  const [resizeTick, setResizeTick] = useState(0);
  const [cursorHu, setCursorHu] = useState<{
    plane: PlaneType;
    value: number;
    world: Vec3;
    maskLabel: string | null;
  } | null>(null);

  // Auto-sync crosshairs whenever volume or selected clot changes
  useEffect(() => {
    setSlices(clotVoxel);
  }, [volume.id, clotNodeId, clotVoxel]);

  const gridRef = useRef<HTMLDivElement>(null);
  const axialCanvasRef = useRef<HTMLCanvasElement>(null);
  const coronalCanvasRef = useRef<HTMLCanvasElement>(null);
  const sagittalCanvasRef = useRef<HTMLCanvasElement>(null);

  const canvasMap: Record<PlaneType, React.RefObject<HTMLCanvasElement>> = {
    axial: axialCanvasRef,
    coronal: coronalCanvasRef,
    sagittal: sagittalCanvasRef,
  };

  // Re-render canvases crisply whenever pane size changes
  useEffect(() => {
    const el = gridRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => {
      setResizeTick((t) => t + 1);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Render a single MPR canvas slice directly from volume.data Int16Array preserving exact physical mm aspect ratio
  const drawPlane = useCallback(
    (plane: PlaneType, canvas: HTMLCanvasElement | null) => {
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const [sx, sy, sz] = slices;
      const imgW = plane === 'sagittal' ? ny : nx;
      const imgH = plane === 'axial' ? ny : nz;
      if (imgW <= 0 || imgH <= 0) return;

      const dpr = Math.min(1.5, window.devicePixelRatio || 1);
      const cssW = canvas.clientWidth || 300;
      const cssH = canvas.clientHeight || 220;
      const canvasW = Math.max(160, Math.round(cssW * dpr));
      const canvasH = Math.max(120, Math.round(cssH * dpr));

      if (canvas.width !== canvasW || canvas.height !== canvasH) {
        canvas.width = canvasW;
        canvas.height = canvasH;
      }

      const off = document.createElement('canvas');
      off.width = imgW;
      off.height = imgH;
      const offCtx = off.getContext('2d');
      if (!offCtx) return;

      const imgData = offCtx.createImageData(imgW, imgH);
      const px = imgData.data;
      const data = volume.data;
      const strideY = nx;
      const strideZ = nx * ny;

      const winMin = windowLevel - windowWidth * 0.5;
      const invWin = 1 / Math.max(1, windowWidth);
      const isMra = volume.modality === 'TOF-MRA';
      const mipHalfSlab = showMip ? 5 : 0;

      // Upper bound for CTA vessel highlight (excludes ultra-dense cortical bone > 680 HU)
      const ctaBoneCutoff = Math.max(thresholdHu + 280, 660);

      // Expert multi-class Circle of Willis mask (TopCoW) — only when aligned to the volume grid
      const mask =
        volume.segmentationMask && volume.segmentationMask.length === data.length
          ? volume.segmentationMask
          : null;
      const useMaskOverlay = showSegmentationOverlay && mask !== null;

      // Slab axis (perpendicular to the plane) for single-slice or MIP sampling
      const slabStride = plane === 'axial' ? strideZ : plane === 'coronal' ? strideY : 1;
      const slabCenter = plane === 'axial' ? sz : plane === 'coronal' ? sy : sx;
      const slabMax = plane === 'axial' ? nz - 1 : plane === 'coronal' ? ny - 1 : nx - 1;
      const s0 = Math.max(0, slabCenter - mipHalfSlab);
      const s1 = Math.min(slabMax, slabCenter + mipHalfSlab);

      for (let py = 0; py < imgH; py++) {
        for (let pxIdx = 0; pxIdx < imgW; pxIdx++) {
          let base: number;
          if (plane === 'axial') {
            base = pxIdx + py * strideY;
          } else if (plane === 'coronal') {
            base = pxIdx + (nz - 1 - py) * strideZ;
          } else {
            base = pxIdx * strideY + (nz - 1 - py) * strideZ;
          }

          let val = -32768;
          let cls = 0;
          for (let s = s0; s <= s1; s++) {
            const idx = base + s * slabStride;
            const v = data[idx];
            if (v > val) val = v;
            if (useMaskOverlay && cls === 0) {
              const c = mask![idx];
              if (c !== 0) cls = c;
            }
          }

          const norm = clamp((val - winMin) * invWin, 0, 1);
          let r = (norm * 255) | 0;
          let g = r;
          let b = r;

          if (useMaskOverlay && cls !== 0) {
            const c = topCowClassColor(cls);
            r = Math.round(r * 0.32 + c[0] * 0.68);
            g = Math.round(g * 0.32 + c[1] * 0.68);
            b = Math.round(b * 0.32 + c[2] * 0.68);
          } else if (showSegmentationOverlay && val >= thresholdHu) {
            const k = useMaskOverlay ? 0.3 : 1;
            if (isMra || val < ctaBoneCutoff) {
              r = Math.round(r + (r * 0.4 + 49 - r) * k);
              g = Math.round(g + (g * 0.4 + 92 - g) * k);
              b = Math.round(b + (b * 0.4 + 127 - b) * k);
            } else if (!useMaskOverlay) {
              r = Math.min(255, Math.round(r * 0.96 + 10));
              g = Math.round(g * 0.92);
              b = Math.round(b * 0.84);
            }
          }

          const out = (py * imgW + pxIdx) * 4;
          px[out] = r;
          px[out + 1] = g;
          px[out + 2] = b;
          px[out + 3] = 255;
        }
      }

      offCtx.putImageData(imgData, 0, 0);

      // Compute aspect-preserving physical mm fit rectangle inside the full pane canvas
      const physW = plane === 'sagittal' ? ny * dy : nx * dx;
      const physH = plane === 'axial' ? ny * dy : nz * dz;
      const fitScale = Math.min(canvasW / Math.max(1, physW), canvasH / Math.max(1, physH));
      const drawW = physW * fitScale;
      const drawH = physH * fitScale;
      const offX = (canvasW - drawW) * 0.5;
      const offY = (canvasH - drawH) * 0.5;

      // Letterbox is pure black so the plane melts into its image well
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, canvasW, canvasH);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(off, offX, offY, drawW, drawH);

      const voxToCanvas = (vx: number, vy: number, vz: number): [number, number] => {
        if (plane === 'axial') {
          return [
            offX + ((vx + 0.5) / Math.max(1, nx)) * drawW,
            offY + ((vy + 0.5) / Math.max(1, ny)) * drawH,
          ];
        }
        if (plane === 'coronal') {
          return [
            offX + ((vx + 0.5) / Math.max(1, nx)) * drawW,
            offY + ((nz - 0.5 - vz) / Math.max(1, nz)) * drawH,
          ];
        }
        return [
          offX + ((vy + 0.5) / Math.max(1, ny)) * drawW,
          offY + ((nz - 0.5 - vz) / Math.max(1, nz)) * drawH,
        ];
      };

      // Optional vascular centerline graph overlay within slab thickness
      if (showSegmentationOverlay) {
        const slabSlices = showMip ? 6.5 : 2.2;
        ctx.save();
        for (let i = 0; i < graph.orderedNodeIds.length; i++) {
          const node = graph.nodes[graph.orderedNodeIds[i]];
          if (!node) continue;
          // Vessels that run outside the scanned block (neck, chest) have no place on a slice;
          // without this check they would pile up as stray dots along the picture's edge.
          const rawX = (node.position.x - volume.origin.x) / Math.max(1e-4, dx);
          const rawY = (node.position.y - volume.origin.y) / Math.max(1e-4, dy);
          const rawZ = (node.position.z - volume.origin.z) / Math.max(1e-4, dz);
          if (
            rawX < -0.5 || rawX > nx - 0.5 ||
            rawY < -0.5 || rawY > ny - 0.5 ||
            rawZ < -0.5 || rawZ > nz - 0.5
          ) {
            continue;
          }
          const [nvx, nvy, nvz] = worldToVoxel(node.position, volume);
          const distSlices =
            plane === 'axial'
              ? Math.abs(nvz - sz)
              : plane === 'coronal'
                ? Math.abs(nvy - sy)
                : Math.abs(nvx - sx);
          if (distSlices > slabSlices) continue;

          const [dotX, dotY] = voxToCanvas(nvx, nvy, nvz);
          const alpha =
            clamp(1 - distSlices / (slabSlices + 0.5), 0.18, 0.85) * (useMaskOverlay ? 0.5 : 1);
          ctx.fillStyle = useMaskOverlay
            ? `rgba(${RGB_INK}, ${alpha.toFixed(2)})`
            : `rgba(${RGB_INFO}, ${alpha.toFixed(2)})`;
          const radPx = useMaskOverlay
            ? Math.max(1.2, node.radius * fitScale * 0.35)
            : Math.max(1.5, node.radius * fitScale * 0.72);
          ctx.beginPath();
          ctx.arc(dotX, dotY, radPx, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Synchronized crosshairs at [sx, sy, sz] (accent)
      const [crossX, crossY] = voxToCanvas(sx, sy, sz);
      ctx.save();
      ctx.strokeStyle = `rgba(${RGB_ACCENT}, 0.6)`;
      ctx.lineWidth = Math.max(1, dpr);
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.moveTo(offX, crossY);
      ctx.lineTo(offX + drawW, crossY);
      ctx.moveTo(crossX, offY);
      ctx.lineTo(crossX, offY + drawH);
      ctx.stroke();
      ctx.restore();

      // Red clot target reticle
      const [cvx, cvy, cvz] = clotVoxel;
      const [clotX, clotY] = voxToCanvas(cvx, cvy, cvz);
      const clotDist =
        plane === 'axial'
          ? Math.abs(cvz - sz)
          : plane === 'coronal'
            ? Math.abs(cvy - sy)
            : Math.abs(cvx - sx);

      ctx.save();
      const onSlice = clotDist <= (showMip ? 6 : 2.5);
      ctx.strokeStyle = onSlice ? `rgba(${RGB_DANGER}, 0.95)` : `rgba(${RGB_DANGER}, 0.5)`;
      ctx.lineWidth = (onSlice ? 1.8 : 1.1) * dpr;
      if (!onSlice) ctx.setLineDash([3 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.arc(clotX, clotY, (onSlice ? 8.5 : 6.5) * dpr, 0, Math.PI * 2);
      ctx.stroke();

      if (onSlice) {
        ctx.fillStyle = `rgba(${RGB_DANGER}, 0.92)`;
        ctx.beginPath();
        ctx.arc(clotX, clotY, 2.2 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    },
    [
      slices,
      volume,
      nx,
      ny,
      nz,
      dx,
      dy,
      dz,
      windowWidth,
      windowLevel,
      thresholdHu,
      showSegmentationOverlay,
      showMip,
      graph,
      clotVoxel,
      resizeTick,
    ]
  );

  useEffect(() => {
    drawPlane('axial', axialCanvasRef.current);
    drawPlane('coronal', coronalCanvasRef.current);
    drawPlane('sagittal', sagittalCanvasRef.current);
  }, [drawPlane]);

  // Convert pointer event on a plane canvas into exact voxel [vx, vy, vz]
  const eventToVoxel = (
    plane: PlaneType,
    e: React.MouseEvent<HTMLCanvasElement>
  ): [number, number, number] | null => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const physW = plane === 'sagittal' ? ny * dy : nx * dx;
    const physH = plane === 'axial' ? ny * dy : nz * dz;
    const fitScale = Math.min(rect.width / Math.max(1, physW), rect.height / Math.max(1, physH));
    const drawW = physW * fitScale;
    const drawH = physH * fitScale;
    const offX = (rect.width - drawW) * 0.5;
    const offY = (rect.height - drawH) * 0.5;

    const localU = clamp((e.clientX - rect.left - offX) / Math.max(1e-4, drawW), 0, 1);
    const localV = clamp((e.clientY - rect.top - offY) / Math.max(1e-4, drawH), 0, 1);

    const [sx, sy, sz] = slices;
    if (plane === 'axial') {
      const vx = clamp(Math.floor(localU * nx), 0, Math.max(0, nx - 1));
      const vy = clamp(Math.floor(localV * ny), 0, Math.max(0, ny - 1));
      return [vx, vy, sz];
    }
    if (plane === 'coronal') {
      const vx = clamp(Math.floor(localU * nx), 0, Math.max(0, nx - 1));
      const vz = clamp(Math.floor((1 - localV) * nz), 0, Math.max(0, nz - 1));
      return [vx, sy, vz];
    }
    const vy = clamp(Math.floor(localU * ny), 0, Math.max(0, ny - 1));
    const vz = clamp(Math.floor((1 - localV) * nz), 0, Math.max(0, nz - 1));
    return [sx, vy, vz];
  };

  const handleCanvasClick = (plane: PlaneType, e: React.MouseEvent<HTMLCanvasElement>) => {
    const vox = eventToVoxel(plane, e);
    if (!vox) return;
    setSlices(vox);
    if (onSelectClotPoint) {
      onSelectClotPoint(voxelToWorld(vox[0], vox[1], vox[2], volume));
    }
  };

  const handleCanvasMouseMove = (plane: PlaneType, e: React.MouseEvent<HTMLCanvasElement>) => {
    const vox = eventToVoxel(plane, e);
    if (!vox) return;
    const [vx, vy, vz] = vox;
    const idx = vx + vy * nx + vz * nx * ny;
    const value = idx >= 0 && idx < volume.data.length ? volume.data[idx] : 0;
    const m = volume.segmentationMask;
    const cls = m && idx >= 0 && idx < m.length ? m[idx] : 0;
    setCursorHu({
      plane,
      value,
      world: voxelToWorld(vx, vy, vz, volume),
      maskLabel: cls ? TOPCOW_CLASS_NAMES[cls] ?? `class ${cls}` : null,
    });
  };

  // Wheel scrubs slices. React registers wheel listeners as passive, so preventDefault() would be
  // ignored there; native non-passive listeners keep the wheel from ever scrolling a parent.
  useEffect(() => {
    const targets: Array<[PlaneType, HTMLCanvasElement | null]> = [
      ['axial', axialCanvasRef.current],
      ['coronal', coronalCanvasRef.current],
      ['sagittal', sagittalCanvasRef.current],
    ];
    const cleanups: Array<() => void> = [];
    for (const [plane, canvas] of targets) {
      if (!canvas) continue;
      const onWheel = (e: WheelEvent) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 1 : -1;
        setSlices(([sx, sy, sz]) => {
          if (plane === 'axial') return [sx, sy, clamp(sz - delta, 0, Math.max(0, nz - 1))];
          if (plane === 'coronal') return [sx, clamp(sy + delta, 0, Math.max(0, ny - 1)), sz];
          return [clamp(sx + delta, 0, Math.max(0, nx - 1)), sy, sz];
        });
      };
      canvas.addEventListener('wheel', onWheel, { passive: false });
      cleanups.push(() => canvas.removeEventListener('wheel', onWheel));
    }
    return () => cleanups.forEach((fn) => fn());
  }, [nx, ny, nz]);

  const getSliceMeta = (plane: PlaneType) => {
    const [sx, sy, sz] = slices;
    if (plane === 'axial') {
      return {
        index: sz,
        max: Math.max(0, nz - 1),
        mm: (volume.origin.z + sz * dz).toFixed(1),
        axis: 'Z',
      };
    }
    if (plane === 'coronal') {
      return {
        index: sy,
        max: Math.max(0, ny - 1),
        mm: (volume.origin.y + sy * dy).toFixed(1),
        axis: 'Y',
      };
    }
    return {
      index: sx,
      max: Math.max(0, nx - 1),
      mm: (volume.origin.x + sx * dx).toFixed(1),
      axis: 'X',
    };
  };

  const setPlaneSlice = (plane: PlaneType, nextIdx: number) => {
    setSlices(([sx, sy, sz]) => {
      if (plane === 'axial') return [sx, sy, clamp(nextIdx, 0, Math.max(0, nz - 1))];
      if (plane === 'coronal') return [sx, clamp(nextIdx, 0, Math.max(0, ny - 1)), sz];
      return [clamp(nextIdx, 0, Math.max(0, nx - 1)), sy, sz];
    });
  };

  const unitLabel = volume.modality === 'TOF-MRA' ? 'SI' : 'HU';
  const hasMask =
    !!volume.segmentationMask && volume.segmentationMask.length === volume.data.length;
  const showLegend = hasMask && showSegmentationOverlay;

  return (
    <div className="flex h-full min-h-0 w-full select-none flex-col gap-2">
      {/* Three linked planes. Each one is an image well: picture, corner read-outs, slice slider. */}
      <div ref={gridRef} className="grid min-h-0 flex-1 grid-cols-3 gap-2">
        {PLANES.map((cfg) => {
          const meta = getSliceMeta(cfg.plane);
          const hover = cursorHu && cursorHu.plane === cfg.plane ? cursorHu : null;
          return (
            <div key={cfg.plane} className="nv-well flex min-h-0 flex-col">
              <div className="relative min-h-0 w-full flex-1 overflow-hidden">
                <canvas
                  ref={canvasMap[cfg.plane]}
                  onClick={(e) => handleCanvasClick(cfg.plane, e)}
                  onMouseMove={(e) => handleCanvasMouseMove(cfg.plane, e)}
                  onMouseLeave={() => setCursorHu(null)}
                  className="absolute inset-0 block h-full w-full cursor-crosshair"
                />

                {/* Top-left: plane name and slice position */}
                <div className={cx('nv-hud absolute left-2 top-2', HUD_PLATE)}>
                  <div>{cfg.title}</div>
                  <div className="nv-hud-dim">
                    {meta.index + 1} / {meta.max + 1}
                  </div>
                </div>

                {/* Orientation letters (R/L, A/P, S/I), dim */}
                <span className={cx('nv-hud nv-hud-dim absolute inset-x-0 top-2 mx-auto w-fit', HUD_PLATE)}>
                  {cfg.top}
                </span>
                <span className={cx('nv-hud nv-hud-dim absolute inset-x-0 bottom-1 mx-auto w-fit', HUD_PLATE)}>
                  {cfg.bottom}
                </span>
                <span className={cx('nv-hud nv-hud-dim absolute inset-y-0 left-2 my-auto h-fit', HUD_PLATE)}>
                  {cfg.left}
                </span>
                <span className={cx('nv-hud nv-hud-dim absolute inset-y-0 right-2 my-auto h-fit', HUD_PLATE)}>
                  {cfg.right}
                </span>

                {/* Bottom-left: what is under the pointer */}
                {hover ? (
                  <div className={cx('nv-hud absolute bottom-1 left-2 max-w-[46%]', HUD_PLATE)}>
                    {hover.maskLabel ? <div className="text-accent">{hover.maskLabel}</div> : null}
                    <div>
                      {hover.value} {unitLabel}
                    </div>
                    <div className="nv-hud-dim">
                      {hover.world.x.toFixed(0)}, {hover.world.y.toFixed(0)}, {hover.world.z.toFixed(0)} mm
                    </div>
                  </div>
                ) : null}
              </div>

              {/* Slice slider */}
              <div className="flex h-7 shrink-0 items-center px-3">
                <input
                  type="range"
                  min={0}
                  max={meta.max}
                  value={meta.index}
                  onChange={(e) => setPlaneSlice(cfg.plane, Number(e.target.value))}
                  onPointerUp={(e) => e.currentTarget.blur()}
                  aria-label={`${cfg.title} slice`}
                  title={`${cfg.title} slice ${meta.index + 1} of ${meta.max + 1} (${meta.axis} ${meta.mm} mm). Scroll over the picture to move through slices.`}
                  className="nv-slider"
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* One quiet line under the planes: what the colours mean, and a way back to the clot */}
      <div className="flex h-7 shrink-0 items-center justify-between gap-3 pl-1">
        <div className="flex min-w-0 items-center gap-3 overflow-hidden text-12 text-ink-2">
          {showLegend ? (
            VESSEL_LEGEND.map((item) => (
              <span key={item.label} title={item.title} className="inline-flex shrink-0 items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: `rgb(${item.color.join(', ')})` }}
                />
                {item.label}
              </span>
            ))
          ) : (
            <span className="truncate text-ink-3">
              {showSegmentationOverlay ? 'Detected vessels are tinted blue' : 'Vessel colours are hidden'}
            </span>
          )}
          <span className="inline-flex shrink-0 items-center gap-1.5">
            <span
              aria-hidden="true"
              className="h-2 w-2 rounded-full ring-1 ring-danger"
            />
            Clot
          </span>
          {showMip ? (
            <Chip title="Each picture blends 11 neighbouring slices (maximum intensity projection)">
              Thick slab
            </Chip>
          ) : null}
        </div>

        <Button
          variant="ghost"
          size="sm"
          className="shrink-0"
          icon={<Crosshair className="h-3.5 w-3.5" />}
          onClick={() => setSlices(clotVoxel)}
          title="Bring all three planes back to the clot"
        >
          Centre on clot
        </Button>
      </div>
    </div>
  );
};
