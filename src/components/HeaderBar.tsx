import React from 'react';
import { Button, Wordmark } from './ui';

export type AppStage = 'studio' | 'angio';

export interface HeaderBarProps {
  onOpenHelp: () => void;
}

/**
 * Top bar of the Cases screen: the wordmark and the two ways to get help.
 * The procedure screen draws its own top bar, so this is not rendered there.
 */
export const HeaderBar: React.FC<HeaderBarProps> = ({ onOpenHelp }) => {
  return (
    <header className="flex h-[52px] shrink-0 items-center justify-between bg-canvas pl-4 pr-3">
      <Wordmark />
      <nav aria-label="Help" className="flex items-center gap-1">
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
      </nav>
    </header>
  );
};
