/**
 * Small persisted user preferences (localStorage) shared across screens.
 *
 * These are the "complexity on demand" switches: a newcomer never has to touch them,
 * and everything defaults to the simplest useful setup.
 */
import { useCallback, useSyncExternalStore } from 'react';
import type { SuiteLayout } from '../components/procedureTypes';

export interface Prefs {
  /** True once the user has started their first case (hides the first-run welcome). */
  welcomed: boolean;
  /** Monitor layout on the procedure screen. */
  layout: SuiteLayout;
  /** Show full technical read-outs on the X-ray monitors (kV/mA, field of view, frame rate…). */
  detailedHud: boolean;
  /** Show precision controls in the dock (speed lever, ±step buttons, manual X-ray pedal). */
  precisionControls: boolean;
  /** Animate blood-flow particles in the 3D view. */
  showFlow: boolean;
  /** Draw the two X-ray beams inside the 3D view. */
  showCArmBeams: boolean;
}

export const DEFAULT_PREFS: Prefs = {
  welcomed: false,
  layout: 'single-3d',
  detailedHud: false,
  precisionControls: false,
  showFlow: true,
  showCArmBeams: false,
};

const STORAGE_KEY = 'neurovist.prefs.v10';

function load(): Prefs {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<Prefs>;
    const layout: SuiteLayout =
      parsed.layout === 'biplane' || parsed.layout === 'biplane-3d' || parsed.layout === 'single-3d'
        ? parsed.layout
        : DEFAULT_PREFS.layout;
    return {
      welcomed: Boolean(parsed.welcomed),
      layout,
      detailedHud: Boolean(parsed.detailedHud),
      precisionControls: Boolean(parsed.precisionControls),
      showFlow: parsed.showFlow === undefined ? DEFAULT_PREFS.showFlow : Boolean(parsed.showFlow),
      showCArmBeams: Boolean(parsed.showCArmBeams),
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

let current: Prefs = typeof window === 'undefined' ? DEFAULT_PREFS : load();
const listeners = new Set<() => void>();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): Prefs {
  return current;
}

export function getPrefs(): Prefs {
  return current;
}

export function setPrefs(patch: Partial<Prefs>): void {
  current = { ...current, ...patch };
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(current));
  } catch {
    // Private mode / storage disabled: preferences simply last for this session.
  }
  listeners.forEach((l) => l());
}

/** React hook: `const [prefs, updatePrefs] = usePrefs();` */
export function usePrefs(): [Prefs, (patch: Partial<Prefs>) => void] {
  const prefs = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const update = useCallback((patch: Partial<Prefs>) => setPrefs(patch), []);
  return [prefs, update];
}
