import React, { useEffect, useRef, useState } from 'react';
import { Settings } from 'lucide-react';
import { useBrand } from '../state/brand';
import { BrandPickerList, Button, IconButton, Wordmark } from './ui';

export type AppStage = 'studio' | 'angio';

export interface HeaderBarProps {
  onOpenHelp: () => void;
}

/**
 * Top bar of the Cases screen: TORQ M1 wordmark on the left, Manual, Help, and a quiet
 * Settings menu button (containing the 2-option Theme toggle) on the right.
 * The procedure screen draws its own top bar, so this is not rendered there.
 */
export const HeaderBar: React.FC<HeaderBarProps> = ({ onOpenHelp }) => {
  const [brand] = useBrand();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!settingsOpen) return;
    const onDown = (e: PointerEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setSettingsOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        setSettingsOpen(false);
      }
    };
    window.addEventListener('pointerdown', onDown, true);
    window.addEventListener('keydown', onKey, true);
    return () => {
      window.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('keydown', onKey, true);
    };
  }, [settingsOpen]);

  return (
    <header className="flex h-[52px] shrink-0 items-center justify-between border-b border-line/70 bg-canvas pl-4 pr-3">
      <Wordmark showTagline />
      <nav aria-label="Manual, Help and Settings" className="flex items-center gap-1">
        <a
          href="./docs/"
          target="_blank"
          rel="noopener noreferrer"
          className="nv-btn nv-btn-ghost"
          title="Open the user manual in a new tab"
        >
          Manual
        </a>
        <Button variant="ghost" shortcut="?" onClick={onOpenHelp} title="Controls, shortcuts and glossary">
          Help
        </Button>
        <div ref={menuRef} className="relative">
          <IconButton
            label="Settings"
            variant={settingsOpen ? 'on' : 'ghost'}
            aria-haspopup="menu"
            aria-expanded={settingsOpen}
            onClick={() => setSettingsOpen((v) => !v)}
          >
            <Settings className="h-4 w-4" aria-hidden="true" />
          </IconButton>

          {settingsOpen ? (
            <div
              role="menu"
              aria-label="Settings"
              className="nv-popover nv-rise absolute right-0 top-full z-50 mt-1.5 w-[276px] p-2.5"
            >
              <div className="mb-2 flex items-center justify-between px-0.5 font-mono text-11 uppercase tracking-wider text-ink-3">
                <span>Theme</span>
                <span>{brand.fontSummary}</span>
              </div>
              <BrandPickerList inMenu onSelect={() => setSettingsOpen(false)} />
            </div>
          ) : null}
        </div>
      </nav>
    </header>
  );
};
