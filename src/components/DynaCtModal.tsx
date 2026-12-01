import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Scan, X } from 'lucide-react';
import type { ClinicalCase, PerforationState } from '../types/simulation';
import { renderDynaCtSlice, type DynaCtSliceImage } from '../engine/dynaCtReconstructor';

export interface DynaCtModalProps {
  open: boolean;
  clinicalCase: ClinicalCase;
  perforation?: PerforationState;
  wallTraumaEvents: number;
  contrastUsedMl: number;
  onClose: () => void;
}

const SliceCanvas: React.FC<{
  image: DynaCtSliceImage;
  planeTitle: string;
  sliceFrac: number;
  onChangeSlice: (next: number) => void;
}> = ({ image, planeTitle, sliceFrac, onChangeSlice }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== image.width || canvas.height !== image.height) {
      canvas.width = image.width;
      canvas.height = image.height;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const pixels = new Uint8ClampedArray(image.rgba);
    ctx.putImageData(new ImageData(pixels, image.width, image.height), 0, 0);
  }, [image]);

  return (
    <div className="rounded-md bg-[#0b0f15] border border-[#252f3f] p-2 flex flex-col gap-2">
      <div className="flex items-center justify-between text-[11px] font-mono tabular-nums">
        <span className="font-sans font-semibold text-slate-200">{planeTitle}</span>
        <span className={image.sahDetected ? 'text-[#fca5a5] font-semibold' : 'text-slate-400'}>
          Peak +{Math.round(image.peakHyperdensityHu)} HU
        </span>
      </div>

      <div className="relative rounded bg-black border border-[#1f2937] flex items-center justify-center overflow-hidden">
        <canvas
          ref={canvasRef}
          width={224}
          height={224}
          className="w-[224px] h-[224px] block"
        />
        <div className="pointer-events-none absolute top-1.5 left-2 text-[9.5px] font-mono text-slate-400/90">
          W:90 L:40 HU
        </div>
        <div className="pointer-events-none absolute top-1.5 right-2 text-[9.5px] font-mono text-slate-400/90 tabular-nums">
          {Math.round(sliceFrac * 100)}%
        </div>
      </div>

      <div className="flex items-center gap-2">
        <span className="text-[10px] font-mono text-slate-500 shrink-0">Slice</span>
        <input
          type="range"
          min={0.12}
          max={0.88}
          step={0.02}
          value={sliceFrac}
          onChange={(e) => onChangeSlice(Number(e.target.value))}
          aria-label={`${planeTitle} slice position`}
          className="cath-slider flex-1"
        />
      </div>
    </div>
  );
};

export const DynaCtModal: React.FC<DynaCtModalProps> = ({
  open,
  clinicalCase,
  perforation,
  wallTraumaEvents,
  contrastUsedMl,
  onClose,
}) => {
  const [axialFrac, setAxialFrac] = useState<number>(0.5);
  const [coronalFrac, setCoronalFrac] = useState<number>(0.5);

  // Recenter slices dead-center on any active perforation site (matching dynaCtReconstructor bounds)
  useEffect(() => {
    if (!open) return;
    if (perforation?.position) {
      let zMin = -28;
      let zMax = 76;
      let yMin = -66;
      let yMax = 78;
      const vol = clinicalCase.volume;
      const isCt = Boolean(vol && (vol.modality === 'CTA' || vol.modality === '3DRA'));
      if (isCt && vol) {
        const [, ny, nz] = vol.dims;
        const [, dy, dz] = vol.spacing;
        const vyMin = vol.origin.y;
        const vyMax = vyMin + (ny - 1) * dy;
        const vzMin = vol.origin.z;
        const vzMax = vzMin + (nz - 1) * dz;
        zMin = Math.max(vzMin + 4, -32);
        zMax = Math.min(vzMax - 4, 78);
        if (zMax - zMin < 25) {
          zMin = vzMin;
          zMax = vzMax;
        }
        yMin = Math.max(vyMin + 4, -72);
        yMax = Math.min(vyMax - 4, 82);
        if (yMax - yMin < 25) {
          yMin = vyMin;
          yMax = vyMax;
        }
      }
      const zFrac = Math.max(0.12, Math.min(0.88, (perforation.position.z - zMin) / Math.max(1, zMax - zMin)));
      const yFrac = Math.max(0.12, Math.min(0.88, (perforation.position.y - yMin) / Math.max(1, yMax - yMin)));
      setAxialFrac(Number.isFinite(zFrac) ? Number(zFrac.toFixed(2)) : 0.5);
      setCoronalFrac(Number.isFinite(yFrac) ? Number(yFrac.toFixed(2)) : 0.5);
    } else {
      setAxialFrac(0.5);
      setCoronalFrac(0.5);
    }
  }, [open, perforation?.position, clinicalCase.volume]);

  // Esc key closes DynaCT viewer cleanly
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [open, onClose]);

  const axialImg = useMemo(
    () =>
      open
        ? renderDynaCtSlice(
            clinicalCase.volume,
            'axial',
            axialFrac,
            perforation,
            wallTraumaEvents,
            contrastUsedMl
          )
        : null,
    [open, clinicalCase.volume, axialFrac, perforation, wallTraumaEvents, contrastUsedMl]
  );

  const coronalImg = useMemo(
    () =>
      open
        ? renderDynaCtSlice(
            clinicalCase.volume,
            'coronal',
            coronalFrac,
            perforation,
            wallTraumaEvents,
            contrastUsedMl
          )
        : null,
    [open, clinicalCase.volume, coronalFrac, perforation, wallTraumaEvents, contrastUsedMl]
  );

  if (!open || !axialImg || !coronalImg) return null;

  const sahDetected =
    axialImg.sahDetected ||
    coronalImg.sahDetected ||
    Boolean(perforation && (perforation.active || perforation.extravasationMl > 0.12));
  const peakHu = Math.round(Math.max(axialImg.peakHyperdensityHu, coronalImg.peakHyperdensityHu));

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-3"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Table-Side syngo DynaCT Cone-Beam CT"
        className="w-full max-w-[660px] max-h-[92vh] flex flex-col rounded-lg bg-[#11161f] border border-[#324156] shadow-[0_20px_60px_rgba(0,0,0,0.75)] overflow-hidden select-none"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-2.5 border-b border-[#252f3f] flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Scan className="w-4 h-4 text-[#8cc0ea] shrink-0" />
            <div className="min-w-0">
              <h2 className="text-[14px] font-semibold text-slate-50 leading-tight truncate">
                Table-Side syngo DynaCT · Hemorrhage Check
              </h2>
              <p className="text-[11px] text-slate-400 truncate">
                200° Flat-Panel Cone-Beam CT · Brain Window (W:90 L:40 HU) · {clinicalCase.occlusionLabel}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-7 h-7 rounded-md flex items-center justify-center text-slate-400 hover:text-slate-100 hover:bg-[#1b2230] shrink-0"
            title="Close (Esc)"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-3.5 space-y-3 overflow-y-auto">
          {/* Clinical Verdict Banner */}
          <div
            className={`rounded-md border px-3 py-2 flex items-start gap-2.5 ${
              sahDetected
                ? 'bg-[#281215] border-[#cf4a4a]/65 text-[#fca5a5]'
                : 'bg-[#0e2119] border-[#2d936c]/60 text-[#86efac]'
            }`}
          >
            {sahDetected ? (
              <AlertTriangle className="w-4 h-4 text-[#ef4444] shrink-0 mt-0.5" />
            ) : (
              <CheckCircle2 className="w-4 h-4 text-[#2d936c] shrink-0 mt-0.5" />
            )}
            <div className="min-w-0">
              <div className="font-mono text-[12px] font-bold tracking-wide">
                {sahDetected
                  ? `HYPERDENSE SAH / CONTRAST EXTRAVASATION DETECTED (+${peakHu} HU)`
                  : `NO INTRACRANIAL HEMORRHAGE (Peak +${peakHu} HU)`}
              </div>
              <div className="text-[11.5px] opacity-90 leading-snug mt-0.5">
                {sahDetected
                  ? `${axialImg.summaryText} Extravasation ${(perforation?.extravasationMl ?? 0).toFixed(1)} mL · ${
                      perforation?.sealed
                        ? 'Arterial rent sealed via BGC tamponade — notify neuro-ICU & reverse heparin.'
                        : 'Active bleed — maintain BGC flow arrest until hemostasis.'
                    }`
                  : axialImg.summaryText}
              </div>
            </div>
          </div>

          {/* Axial & Coronal Brain-Window Canvases */}
          <div className="grid grid-cols-2 gap-3">
            <SliceCanvas
              image={axialImg}
              planeTitle="Axial Brain Window"
              sliceFrac={axialFrac}
              onChangeSlice={setAxialFrac}
            />
            <SliceCanvas
              image={coronalImg}
              planeTitle="Coronal Brain Window"
              sliceFrac={coronalFrac}
              onChangeSlice={setCoronalFrac}
            />
          </div>
        </div>

        {/* Footer */}
        <div className="px-4 py-2 border-t border-[#252f3f] flex items-center justify-between gap-2 shrink-0">
          <span className="text-[11px] font-mono text-slate-400 tabular-nums">
            Contrast administered: {contrastUsedMl.toFixed(1)} mL · Wall events: {wallTraumaEvents}
          </span>
          <button
            type="button"
            onClick={onClose}
            className="hosp-btn hosp-btn-primary h-8 px-4 text-[12px]"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
