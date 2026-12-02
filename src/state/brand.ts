/**
 * Theme Store for TORQ M1 (Torq Instruments).
 *
 * Ships two precision Wetzlar dark-console themes:
 *   - `torq-glacier` (default): Vulcanite & Glacier (#121316 / #eef3f6 / #5bb6df)
 *   - `torq-red`:               Wetzlar Red        (#121316 / #f5f6f7 / #c81e1e)
 *
 * Both share Barlow + IBM Plex Mono typography and sharp German-instrument geometry.
 */
import { useCallback, useSyncExternalStore } from 'react';

export type BrandId = 'torq-glacier' | 'torq-red';

export interface BrandDefinition {
  id: BrandId;
  /** Concise theme label shown in the 2-option Settings selector. */
  shortLabel: string;
  /** Full name including product prefix. */
  menuName: string;
  /** One-line finish summary shown under the theme label. */
  menuHint: string;
  /** Product display name ("TORQ M1"). */
  productName: string;
  /** Company / studio attribution ("Torq Instruments"). */
  companyName: string;
  /** Primary wordmark text. */
  wordmark: string;
  /** Model badge beside wordmark ("M1"). */
  modelBadge: string;
  /** Short tagline used in welcome banner & exported reports. */
  tagline: string;
  /** Secondary voice line. */
  voiceLine: string;
  /** Module labels aligned to the TORQ naming system. */
  modules: {
    cases: string;
    exam: string;
    bench: string;
    kiosk: string;
  };
  /** Precision calibration dot colour for the octagonal TORQ mark. */
  dotHex: string;
  /** Swatches for the theme picker preview chips [chassis, ink, accent dot]. */
  swatches: [string, string, string];
  /** Font pairing label shown in the picker. */
  fontSummary: string;
  /** Browser theme-color meta value. */
  themeColor: string;
  /** Document title. */
  documentTitle: string;
  /** Export filename prefix. */
  exportPrefix: string;
  /** Dynamic SVG favicon data URL. */
  faviconHref: string;
}

function encodeSvgDataUrl(svg: string): string {
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

const TORQ_OCTAGON_FAVICON = (bg: string, stroke: string, dot: string) =>
  encodeSvgDataUrl(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="4" fill="${bg}"/><polygon points="11.5,5 20.5,5 27,11.5 27,20.5 20.5,27 11.5,27 5,20.5 5,11.5" fill="none" stroke="${stroke}" stroke-width="2"/><line x1="16" y1="2" x2="16" y2="5" stroke="${stroke}" stroke-width="1.8"/><line x1="16" y1="27" x2="16" y2="30" stroke="${stroke}" stroke-width="1.8"/><circle cx="16" cy="16" r="3.2" fill="${dot}"/></svg>`
  );

export const BRAND_ORDER: ReadonlyArray<BrandId> = ['torq-glacier', 'torq-red'];

const TORQ_MODULES = {
  cases: 'Torq Cases',
  exam: 'Torq Exam',
  bench: 'Torq Bench',
  kiosk: 'Torq Kiosk',
} as const;

export const BRANDS: Record<BrandId, BrandDefinition> = {
  'torq-glacier': {
    id: 'torq-glacier',
    shortLabel: 'Vulcanite & Glacier',
    menuName: 'TORQ M1 — Vulcanite & Glacier',
    menuHint: 'Vulcanite dark · Glacier Blue dot',
    productName: 'TORQ M1',
    companyName: 'Torq Instruments',
    wordmark: 'TORQ',
    modelBadge: 'M1',
    tagline: 'Calm is a skill. Practise it.',
    voiceLine: 'Quiet hands. Clear vessels.',
    modules: TORQ_MODULES,
    dotHex: '#5bb6df',
    swatches: ['#121316', '#eef3f6', '#5bb6df'],
    fontSummary: 'Barlow + IBM Plex Mono',
    themeColor: '#121316',
    documentTitle: 'TORQ M1 — Neurointerventional Thrombectomy Simulator',
    exportPrefix: 'TORQ_M1',
    faviconHref: TORQ_OCTAGON_FAVICON('#121316', '#eef3f6', '#5bb6df'),
  },
  'torq-red': {
    id: 'torq-red',
    shortLabel: 'Wetzlar Red',
    menuName: 'TORQ M1 — Wetzlar Red',
    menuHint: 'Vulcanite dark · Wetzlar Red dot',
    productName: 'TORQ M1',
    companyName: 'Torq Instruments',
    wordmark: 'TORQ',
    modelBadge: 'M1',
    tagline: 'Calm is a skill. Practise it.',
    voiceLine: 'Quiet hands. Clear vessels.',
    modules: TORQ_MODULES,
    dotHex: '#c81e1e',
    swatches: ['#121316', '#f5f6f7', '#c81e1e'],
    fontSummary: 'Barlow + IBM Plex Mono',
    themeColor: '#121316',
    documentTitle: 'TORQ M1 — Neurointerventional Thrombectomy Simulator',
    exportPrefix: 'TORQ_M1',
    faviconHref: TORQ_OCTAGON_FAVICON('#121316', '#f5f6f7', '#c81e1e'),
  },
};

export const DEFAULT_BRAND_ID: BrandId = 'torq-glacier';
const STORAGE_KEY = 'torq.brand.v1';

function isBrandId(value: unknown): value is BrandId {
  return value === 'torq-glacier' || value === 'torq-red';
}

function loadBrandId(): BrandId {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (isBrandId(raw)) return raw;
    if (raw !== null) {
      // Gracefully migrate removed legacy themes back to the locked default
      window.localStorage.setItem(STORAGE_KEY, DEFAULT_BRAND_ID);
    }
  } catch {
    // Storage unavailable
  }
  return DEFAULT_BRAND_ID;
}

let currentBrandId: BrandId = typeof window === 'undefined' ? DEFAULT_BRAND_ID : loadBrandId();
const listeners = new Set<() => void>();

/** Sync DOM attribute, <title>, <meta name="theme-color">, and favicon with the selected theme. */
export function applyBrandToDocument(brandId: BrandId): void {
  if (typeof document === 'undefined') return;
  const def = BRANDS[brandId];
  document.documentElement.setAttribute('data-brand', brandId);
  document.title = def.documentTitle;

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', def.themeColor);

  let link = document.querySelector('link[rel="icon"]') as HTMLLinkElement | null;
  if (!link) {
    link = document.createElement('link');
    link.rel = 'icon';
    link.type = 'image/svg+xml';
    document.head.appendChild(link);
  }
  link.href = def.faviconHref;
}

if (typeof document !== 'undefined') {
  applyBrandToDocument(currentBrandId);
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getBrandId(): BrandId {
  return currentBrandId;
}

export function getBrand(): BrandDefinition {
  return BRANDS[currentBrandId];
}

export function setBrandId(next: BrandId): void {
  if (!isBrandId(next) || next === currentBrandId) return;
  currentBrandId = next;
  applyBrandToDocument(next);
  try {
    window.localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Private browsing / disabled storage
  }
  listeners.forEach((l) => l());
}

/** React hook: `const [brand, setBrand] = useBrand();` */
export function useBrand(): [BrandDefinition, (id: BrandId) => void] {
  const id = useSyncExternalStore(subscribe, getBrandId, () => DEFAULT_BRAND_ID);
  const update = useCallback((nextId: BrandId) => setBrandId(nextId), []);
  return [BRANDS[id], update];
}
