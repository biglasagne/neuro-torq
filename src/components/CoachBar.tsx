/**
 * The guidance bar: THE single "what do I do now" surface on the procedure screen.
 *
 * It only renders a `CoachState` (computed by `src/engine/coach.ts`): a short leading label,
 * a one-line title over one or two lines of instruction, and at most one mint primary button
 * that performs the next correct step. When a step needs a held key instead of a click there is
 * no button: the matching dock control is highlighted and the bar points down at it.
 */
import React from 'react';
import { AlertTriangle, ArrowDown, Check, EyeOff, Info, Play, X } from 'lucide-react';
import type { CoachActionId, CoachState, CoachTone } from './procedureTypes';
import { Button, IconButton, RichHint, cx } from './ui';

export interface CoachBarProps {
  coach: CoachState;
  /** Runs a one-click coach action (the executor lives in AngioSuite). */
  onAction: (id: CoachActionId) => void;
  /** Clears a transient notice. Only used while `coach.dismissible` is true. */
  onDismiss?: () => void;
  className?: string;
}

/** The small label in front of the title. Colour is always paired with a word. */
function Leading({ coach }: { coach: CoachState }) {
  const { tone, stepIndex, stepCount } = coach;
  const isAlert = tone === 'alarm' || tone === 'caution' || tone === 'success';

  if (!isAlert && tone !== 'exam' && stepIndex !== null) {
    return (
      <span className="whitespace-nowrap text-12 font-medium text-accent">
        Step {stepIndex + 1} of {stepCount}
      </span>
    );
  }

  const parts: Record<CoachTone, { icon: React.ReactNode; word: string; className: string }> = {
    alarm: {
      icon: <AlertTriangle className="h-4 w-4" aria-hidden="true" />,
      word: 'Urgent',
      className: 'text-danger nv-alarm',
    },
    caution: {
      icon: <AlertTriangle className="h-4 w-4" aria-hidden="true" />,
      word: 'Careful',
      className: 'text-warn',
    },
    success: {
      icon: <Check className="h-4 w-4" aria-hidden="true" />,
      word: 'Done',
      className: 'text-accent',
    },
    demo: {
      icon: <Play className="h-4 w-4" aria-hidden="true" />,
      word: 'Demo',
      className: 'text-accent',
    },
    exam: {
      icon: <EyeOff className="h-4 w-4" aria-hidden="true" />,
      word: 'Exam',
      className: 'text-ink-2',
    },
    working: {
      icon: null,
      word: 'In progress',
      className: 'text-accent',
    },
    guide: {
      icon: <Info className="h-4 w-4" aria-hidden="true" />,
      word: 'Note',
      className: 'text-ink-2',
    },
  };
  const part = parts[tone];
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1.5 whitespace-nowrap text-12 font-medium',
        part.className
      )}
    >
      {part.icon}
      {part.word}
    </span>
  );
}

export function CoachBar({ coach, onAction, onDismiss, className }: CoachBarProps) {
  const { tone, title, body, action, secondaryAction, highlight, progress, dismissible } = coach;
  const hasProgress = typeof progress === 'number';
  const pct = hasProgress ? Math.round(Math.min(1, Math.max(0, progress)) * 100) : 0;
  const pointsAtDock = !action && highlight.length > 0;

  return (
    <section
      aria-label="Guidance"
      className={cx(
        'nv-card relative flex h-[64px] shrink-0 select-none items-center gap-4 overflow-hidden pl-[18px] pr-3',
        className
      )}
      // A click on the bar must never leave a focused button behind: Space and Enter belong to
      // the simulator, and the same button shows a different action a moment later.
      onMouseDown={(e) => e.preventDefault()}
    >
      {tone === 'alarm' ? (
        <span aria-hidden="true" className="pointer-events-none absolute inset-0 bg-danger/10" />
      ) : null}

      <div className="relative w-[84px] shrink-0">
        <Leading coach={coach} />
      </div>

      <div className="relative min-w-0 flex-1" aria-live="polite" aria-atomic="true">
        <div key={title} className="nv-fade">
          <h2 className="truncate text-16 font-semibold tracking-[-0.01em] text-ink-1" title={title}>
            {title}
          </h2>
          {body ? (
            <p className="line-clamp-2 text-13 text-ink-2">
              <RichHint text={body} />
            </p>
          ) : null}
        </div>
      </div>

      <div className="relative flex shrink-0 items-center gap-2">
        {tone === 'working' && hasProgress ? (
          <span className="px-1 text-14 font-medium text-ink-2" aria-hidden="true">
            {pct}%
          </span>
        ) : null}

        {pointsAtDock ? (
          <span className="inline-flex items-center gap-1.5 px-1 text-12 text-ink-3">
            <ArrowDown className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
            Highlighted below
          </span>
        ) : null}

        {/* Before the buttons, so the primary button never moves when a notice comes or goes. */}
        {dismissible && onDismiss ? (
          <IconButton label="Dismiss" onClick={onDismiss}>
            <X className="h-4 w-4" aria-hidden="true" />
          </IconButton>
        ) : null}

        {secondaryAction ? (
          <Button
            variant="ghost"
            shortcut={secondaryAction.shortcut}
            onClick={() => onAction(secondaryAction.id)}
          >
            {secondaryAction.label}
          </Button>
        ) : null}

        {action ? (
          <Button
            variant="primary"
            size="lg"
            shortcut={action.shortcut}
            onClick={() => onAction(action.id)}
          >
            {action.label}
          </Button>
        ) : null}
      </div>

      {tone === 'working' || hasProgress ? (
        <span aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 h-0.5 bg-surface-3">
          <span
            className={cx(
              'block h-full transition-[width] duration-150 ease-linear',
              tone === 'alarm' ? 'bg-danger' : tone === 'caution' ? 'bg-warn' : 'bg-accent',
              !hasProgress && 'nv-pulse'
            )}
            style={{ width: hasProgress ? `${pct}%` : '100%' }}
          />
        </span>
      ) : null}
    </section>
  );
}
