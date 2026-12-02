/**
 * TORQ M1 shared UI primitives (Wetzlar Vulcanite & Glacier / Wetzlar Red).
 *
 * Every screen composes these so the product reads as one system. Styling lives in
 * src/index.css (`nv-*` classes) and the Tailwind tokens in tailwind.config.js
 * (bg-canvas, bg-surface-1..3, text-ink-1..3, border-line, accent, warn, danger, info).
 * Do not use raw hex colours in component class names.
 */
import React, { useEffect, useRef } from 'react';
import { Check, X } from 'lucide-react';
import { BRANDS, BRAND_ORDER, useBrand, type BrandId } from '../state/brand';

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(' ');
}

/* -------------------------------------------------------------------------- */
/* Button                                                                      */
/* -------------------------------------------------------------------------- */

export type ButtonVariant =
  | 'secondary' // default: quiet filled button
  | 'primary' // the ONE accent action on a screen
  | 'ghost' // text-only, for tertiary actions and top-bar items
  | 'on' // a toggle that is currently on / a selected item
  | 'warn' // X-ray beam on, flow arrest
  | 'danger' // destructive, quiet
  | 'danger-solid'; // destructive confirm

export type ButtonSize = 'sm' | 'md' | 'lg';

const VARIANT_CLASS: Record<ButtonVariant, string> = {
  secondary: '',
  primary: 'nv-btn-primary',
  ghost: 'nv-btn-ghost',
  on: 'nv-btn-on',
  warn: 'nv-btn-warn',
  danger: 'nv-btn-danger',
  'danger-solid': 'nv-btn-danger-solid',
};

const SIZE_CLASS: Record<ButtonSize, string> = {
  sm: 'nv-btn-sm',
  md: '',
  lg: 'nv-btn-lg',
};

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  /** Leading icon element (lucide icon at 16px for md/lg, 14px for sm). */
  icon?: React.ReactNode;
  /** Keyboard shortcut shown as a key cap after the label, e.g. "X". */
  shortcut?: string;
  /** Coach highlight: marks this control as the thing to press next. */
  next?: boolean;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'secondary', size = 'md', icon, shortcut, next, className, children, type, ...rest },
  ref
) {
  return (
    <button
      ref={ref}
      type={type ?? 'button'}
      className={cx('nv-btn', VARIANT_CLASS[variant], SIZE_CLASS[size], next && 'nv-next', className)}
      {...rest}
    >
      {icon}
      {children}
      {shortcut ? <Kbd>{shortcut}</Kbd> : null}
    </button>
  );
});

export interface IconButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  /** Accessible name; also used as the tooltip. */
  label: string;
  variant?: ButtonVariant;
  size?: ButtonSize;
}

export function IconButton({
  label,
  variant = 'ghost',
  size = 'md',
  className,
  children,
  type,
  ...rest
}: IconButtonProps) {
  const dim = size === 'sm' ? 'w-7' : size === 'lg' ? 'w-11' : 'w-9';
  return (
    <button
      type={type ?? 'button'}
      aria-label={label}
      title={label}
      className={cx('nv-btn !px-0', dim, VARIANT_CLASS[variant], SIZE_CLASS[size], className)}
      {...rest}
    >
      {children}
    </button>
  );
}

/* -------------------------------------------------------------------------- */
/* Small parts                                                                 */
/* -------------------------------------------------------------------------- */

export function Kbd({ children, className }: { children: React.ReactNode; className?: string }) {
  return <kbd className={cx('nv-kbd', className)}>{children}</kbd>;
}

/**
 * Renders coach / help copy that contains key caps written as [W], [Space], [Shift+V].
 * Example: <RichHint text="Hold [W] to advance. Tap [A] [D] to steer." />
 */
export function RichHint({ text, className }: { text: string; className?: string }) {
  const parts = text.split(/(\[[^\]]{1,12}\])/g);
  return (
    <span className={className}>
      {parts.map((part, i) =>
        /^\[[^\]]{1,12}\]$/.test(part) ? (
          <Kbd key={i} className="mx-0.5">
            {part.slice(1, -1)}
          </Kbd>
        ) : (
          <React.Fragment key={i}>{part}</React.Fragment>
        )
      )}
    </span>
  );
}

export type ChipTone = 'neutral' | 'accent' | 'warn' | 'danger' | 'info';

const CHIP_CLASS: Record<ChipTone, string> = {
  neutral: '',
  accent: 'nv-chip-accent',
  warn: 'nv-chip-warn',
  danger: 'nv-chip-danger',
  info: 'nv-chip-info',
};

/** Read-only status pill. Never clickable; always pair colour with an icon or a word. */
export function Chip({
  tone = 'neutral',
  icon,
  className,
  children,
  title,
}: {
  tone?: ChipTone;
  icon?: React.ReactNode;
  className?: string;
  children: React.ReactNode;
  title?: string;
}) {
  return (
    <span className={cx('nv-chip', CHIP_CLASS[tone], className)} title={title}>
      {icon}
      {children}
    </span>
  );
}

export function SectionLabel({
  children,
  className,
  right,
}: {
  children: React.ReactNode;
  className?: string;
  right?: React.ReactNode;
}) {
  if (right === undefined) return <div className={cx('nv-label', className)}>{children}</div>;
  return (
    <div className={cx('flex items-center justify-between gap-3', className)}>
      <span className="nv-label">{children}</span>
      <span className="nv-label min-w-0 truncate text-right">{right}</span>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Segmented control                                                           */
/* -------------------------------------------------------------------------- */

export interface SegmentedOption<T extends string> {
  value: T;
  label: React.ReactNode;
  title?: string;
  disabled?: boolean;
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  className,
  size = 'md',
  ariaLabel,
  fullWidth,
}: {
  value: T;
  options: ReadonlyArray<SegmentedOption<T>>;
  onChange: (value: T) => void;
  className?: string;
  size?: 'sm' | 'md';
  ariaLabel?: string;
  fullWidth?: boolean;
}) {
  return (
    <div role="group" aria-label={ariaLabel} className={cx('nv-seg', fullWidth && 'flex w-full', className)}>
      {options.map((opt) => (
        <button
          key={opt.value}
          type="button"
          title={opt.title}
          disabled={opt.disabled}
          aria-pressed={opt.value === value}
          onClick={() => onChange(opt.value)}
          className={cx(
            'nv-seg-item',
            size === 'sm' && '!h-[26px] !px-2.5 !text-12',
            fullWidth && 'flex-1'
          )}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Switch row & slider row (used in the More panel and setup screens)          */
/* -------------------------------------------------------------------------- */

export function Switch({
  checked,
  onChange,
  disabled,
  label,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className="nv-switch"
    />
  );
}

/** A labelled setting with an optional one-line explanation and a switch on the right. */
export function SwitchRow({
  label,
  hint,
  checked,
  onChange,
  disabled,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-2">
      <div className="min-w-0">
        <div className={cx('text-13 font-medium', disabled ? 'text-ink-3' : 'text-ink-1')}>{label}</div>
        {hint ? <div className="text-12 text-ink-3">{hint}</div> : null}
      </div>
      <Switch checked={checked} onChange={onChange} disabled={disabled} label={label} />
    </div>
  );
}

/**
 * Range slider with label and live value. Blurs itself after the user lets go so the
 * global keyboard shortcuts (W/S/A/D/Space…) keep working — a focused <input> swallows them.
 */
export function SliderRow({
  label,
  valueLabel,
  value,
  min,
  max,
  step,
  onChange,
  disabled,
  className,
}: {
  label: string;
  valueLabel?: React.ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <label className={cx('block', className)}>
      <span className="mb-2 flex items-center justify-between gap-3">
        <span className="text-13 text-ink-2">{label}</span>
        {valueLabel !== undefined ? (
          <span className="text-13 font-medium text-ink-1">{valueLabel}</span>
        ) : null}
      </span>
      <input
        type="range"
        className="nv-slider"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        onPointerUp={(e) => e.currentTarget.blur()}
        onKeyUp={(e) => {
          if (e.key === 'Escape') e.currentTarget.blur();
        }}
      />
    </label>
  );
}

/* -------------------------------------------------------------------------- */
/* Dialog                                                                      */
/* -------------------------------------------------------------------------- */

export interface DialogProps {
  open: boolean;
  onClose: () => void;
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  /** Tailwind max-width class, e.g. "max-w-2xl". */
  widthClass?: string;
  /** Content pinned under the scrolling body (action buttons). */
  footer?: React.ReactNode;
  /** Extra content on the right of the header, left of the close button. */
  headerRight?: React.ReactNode;
  children: React.ReactNode;
  /** Set false when a parent already handles Escape. Default true. */
  closeOnEscape?: boolean;
  zClass?: string;
}

/**
 * Centred modal. Scrim click and Escape close it. The body scrolls; header and footer stay put.
 */
export function Dialog({
  open,
  onClose,
  title,
  subtitle,
  widthClass = 'max-w-2xl',
  footer,
  headerRight,
  children,
  closeOnEscape = true,
  zClass = 'z-50',
}: DialogProps) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    if (!open || !closeOnEscape) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        closeRef.current();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [open, closeOnEscape]);

  if (!open) return null;

  return (
    <div
      className={cx('nv-scrim fixed inset-0 flex items-center justify-center p-4 nv-fade', zClass)}
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        className={cx('nv-popover nv-rise flex max-h-[92vh] w-full flex-col overflow-hidden', widthClass)}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex shrink-0 items-start justify-between gap-4 px-6 pb-3 pt-5">
          <div className="min-w-0">
            <h2 className="nv-title text-20">{title}</h2>
            {subtitle ? <p className="mt-0.5 text-13 text-ink-2">{subtitle}</p> : null}
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {headerRight}
            <IconButton label="Close" onClick={onClose}>
              <X className="h-4 w-4" />
            </IconButton>
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-5">{children}</div>
        {footer ? (
          <div className="flex shrink-0 items-center justify-between gap-3 border-t border-line px-6 py-4">
            {footer}
          </div>
        ) : null}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Brand                                                                       */
/* -------------------------------------------------------------------------- */

/** TORQ Wetzlar Octagonal Circle-of-Willis + Precision Center Calibration Dot. */
export function BrandMark({
  size = 24,
  dotColor,
}: {
  size?: number;
  dotColor?: string;
}) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" fill="none" aria-hidden="true" className="shrink-0">
      <polygon
        points="17,8 31,8 40,17 40,31 31,40 17,40 8,31 8,17"
        className="stroke-ink-1"
        strokeWidth="2.8"
        strokeLinejoin="miter"
      />
      <line x1="24" y1="3" x2="24" y2="8" className="stroke-ink-1" strokeWidth="2.6" />
      <line x1="24" y1="40" x2="24" y2="45" className="stroke-ink-1" strokeWidth="2.6" />
      <circle cx="24" cy="24" r="4.8" fill={dotColor ?? 'rgb(var(--c-accent))'} />
    </svg>
  );
}

export function Wordmark({ className, showTagline = false }: { className?: string; showTagline?: boolean }) {
  const [brand] = useBrand();

  return (
    <span className={cx('inline-flex items-center gap-2.5 select-none', className)}>
      <BrandMark size={24} dotColor={brand.dotHex} />
      <span className="inline-flex items-center gap-2">
        <span className="text-[17px] font-medium tracking-[0.26em] text-ink-1">{brand.wordmark}</span>
        <span className="rounded-control border border-line bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] font-medium leading-none tracking-[0.08em] text-ink-2">
          {brand.modelBadge}
        </span>
      </span>
      {showTagline ? (
        <span className="hidden border-l border-line pl-2.5 text-12 text-ink-3 lg:inline">
          {brand.tagline}
        </span>
      ) : null}
    </span>
  );
}

/** Two-option TORQ M1 theme selector used inside More → Settings and Case Studio Settings menu. */
export function BrandPickerList({
  onSelect,
  inMenu = false,
}: {
  onSelect?: (id: BrandId) => void;
  inMenu?: boolean;
} = {}) {
  const [brand, setBrand] = useBrand();
  return (
    <div
      className="space-y-1.5"
      role={inMenu ? undefined : 'radiogroup'}
      aria-label={inMenu ? undefined : 'TORQ M1 theme'}
    >
      {BRAND_ORDER.map((id) => {
        const def = BRANDS[id];
        const active = id === brand.id;
        return (
          <button
            key={id}
            type="button"
            role={inMenu ? 'menuitemradio' : 'radio'}
            aria-checked={active}
            title={def.menuName}
            onClick={() => {
              setBrand(id);
              onSelect?.(id);
            }}
            className={cx(
              'flex w-full cursor-pointer items-center gap-2.5 rounded-control border-0 px-2.5 py-2 text-left transition-colors',
              active
                ? 'bg-surface-3 text-ink-1 ring-[1.5px] ring-inset ring-accent/90'
                : 'bg-surface-2 text-ink-2 hover:bg-surface-3 hover:text-ink-1'
            )}
          >
            <span className="flex shrink-0 items-center gap-0.5" aria-hidden="true">
              {def.swatches.map((hex, i) => (
                <span
                  key={i}
                  className="h-4 w-2.5 border border-black/25 first:rounded-l-[2px] last:rounded-r-[2px]"
                  style={{ backgroundColor: hex }}
                />
              ))}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-12 font-medium text-ink-1">{def.shortLabel}</span>
              <span className="block truncate text-11 text-ink-3">{def.menuHint}</span>
            </span>
            {active ? <Check className="h-3.5 w-3.5 shrink-0 text-accent" aria-hidden="true" /> : null}
          </button>
        );
      })}
    </div>
  );
}
