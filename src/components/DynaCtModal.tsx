import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, TriangleAlert } from 'lucide-react';
import type { ClinicalCase, PerforationState } from '../types/simulation';
import { renderDynaCtSlice, type DynaCtSliceImage } from '../engine/dynaCtReconstructor';
import { caseDisplayName } from '../data/glossary';
import { Button, Dialog, SliderRow, cx } from './ui';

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
  planeHint: string;
  sliceFrac: number;
  onChangeSlice: (next: number) => void;
}> = ({ image, planeTitle, planeHint, sliceFrac, onChangeSlice }) => {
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
    <div className="flex min-w-0 flex-col gap-3">
      <div className="nv-well aspect-square w-full">
        <canvas ref={canvasRef} width={224} height={224} className="block h-full w-full" />
        <div className="nv-hud absolute left-3 top-2.5">{planeTitle}</div>
        <div className="nv-hud nv-hud-dim absolute right-3 top-2.5">{Math.round(sliceFrac * 100)}%</div>
      </div>
      <SliderRow
        label={planeHint}
        valueLabel={
          image.sahDetected ? (
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-danger">
              <TriangleAlert className="h-3.5 w-3.5" />
              Bleeding · +{Math.round(image.peakHyperdensityHu)} HU
            </span>
          ) : (
            <span className="whitespace-nowrap font-normal text-ink-3" title="Brightest point in this slice, in Hounsfield units">
              Brightest +{Math.round(image.peakHyperdensityHu)} HU
            </span>
          )
        }
        min={0.12}
        max={0.88}
        step={0.02}
        value={sliceFrac}
        onChange={onChangeSlice}
      />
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

  // Centre both slices on the puncture site, if there is one (same bounds as dynaCtReconstructor)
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

  // Escape closes only this dialog: capture phase + stopPropagation, so whatever opened it
  // (Results or the procedure screen) does not also react to the key.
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

  const bleed = perforation?.extravasationMl ?? 0;
  const irritated = !sahDetected && wallTraumaEvents >= 2;
  const nextStep = sahDetected
    ? perforation?.sealed
      ? 'The leak is sealed. Stop here: in a real case you would now call the intensive care team and reverse the blood thinner.'
      : 'Keep the balloon inflated to pause blood flow until the bleeding stops.'
    : irritated
      ? 'It is safe to continue, but go gently: the artery wall has been irritated.'
      : 'It is safe to continue.';
  const clinicalLine = sahDetected
    ? `${axialImg.summaryText} ${
        perforation?.sealed
          ? 'Arterial tear sealed by balloon tamponade.'
          : `Active bleed${bleed > 0 ? `, ${bleed.toFixed(1)} mL so far` : ''}.`
      }`
    : `${axialImg.summaryText} Brightest point +${peakHu} HU.`;

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="CT check for bleeding"
      subtitle={
        <span title="Cone-beam CT (DynaCT) from a 200° spin of the X-ray arm · brain window, W 90 / L 40 HU">
          {caseDisplayName(clinicalCase.occlusionLabel)} · scan taken on the table
        </span>
      }
      widthClass="max-w-2xl"
      zClass="z-[60]"
      closeOnEscape={false}
      footer={
        <>
          <span className="text-12 text-ink-3">
            Contrast used {contrastUsedMl.toFixed(1)} mL · {wallTraumaEvents} wall{' '}
            {wallTraumaEvents === 1 ? 'alert' : 'alerts'}
          </span>
          <Button variant="primary" onClick={onClose} shortcut="Esc">
            Done
          </Button>
        </>
      }
    >
      <div className="flex select-none flex-col gap-4 pt-1">
        {/* Verdict */}
        <div
          role="status"
          className={cx('flex items-start gap-3 rounded-panel p-4', sahDetected ? 'bg-danger/10' : 'bg-accent/10')}
        >
          <span
            className={cx(
              'mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full',
              sahDetected ? 'bg-danger/20 text-danger' : 'bg-accent/20 text-accent'
            )}
          >
            {sahDetected ? <TriangleAlert className="h-3.5 w-3.5" /> : <Check className="h-3.5 w-3.5" />}
          </span>
          <div className="min-w-0">
            <div className="nv-title">{sahDetected ? 'Bleeding detected' : 'No bleeding seen'}</div>
            <p className="m-0 mt-1 text-14 text-ink-1">{nextStep}</p>
            <p className="m-0 mt-2 text-12 text-ink-2">{clinicalLine}</p>
          </div>
        </div>

        {/* Two views of the brain */}
        <div className="grid grid-cols-2 gap-4">
          <SliceCanvas
            image={axialImg}
            planeTitle="Axial"
            planeHint="Seen from above"
            sliceFrac={axialFrac}
            onChangeSlice={setAxialFrac}
          />
          <SliceCanvas
            image={coronalImg}
            planeTitle="Coronal"
            planeHint="Seen from the front"
            sliceFrac={coronalFrac}
            onChangeSlice={setCoronalFrac}
          />
        </div>
      </div>
    </Dialog>
  );
};
