/**
 * The one help surface for the whole app: opened with ? or H on any screen.
 *
 * Three levels of detail, simplest first: the handful of keys a newcomer needs,
 * the complete shortcut list, and a glossary of the clinical words the app uses.
 */
import React, { useEffect, useRef, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { ACTION_META, DEVICE_META, DEVICE_ORDER, GLOSSARY } from '../data/glossary';
import { Button, Dialog, RichHint, Segmented, cx, type SegmentedOption } from './ui';

export interface HelpDialogProps {
  open: boolean;
  onClose: () => void;
}

type HelpTab = 'essentials' | 'shortcuts' | 'glossary';

const TABS: ReadonlyArray<SegmentedOption<HelpTab>> = [
  { value: 'essentials', label: 'Essentials' },
  { value: 'shortcuts', label: 'All shortcuts' },
  { value: 'glossary', label: 'Glossary' },
];

const DEVICE_LIST = DEVICE_ORDER.map((id) => `${DEVICE_META[id].key} ${DEVICE_META[id].name}`).join(' · ');

/* -------------------------------------------------------------------------- */
/* Essentials                                                                  */
/* -------------------------------------------------------------------------- */

/** A key cap large enough to read at a glance. Local to the help dialog. */
function BigKey({ children }: { children: React.ReactNode }) {
  return <kbd className="nv-kbd !h-8 !min-w-[32px] !rounded-control !px-2.5 !text-13">{children}</kbd>;
}

/** One key and the single word that says what it does. */
function KeyWord({ k, word, title }: { k: string; word: string; title?: string }) {
  return (
    <span className="inline-flex items-center gap-2" title={title}>
      <BigKey>{k}</BigKey>
      <span className="text-13 text-ink-1">{word}</span>
    </span>
  );
}

function EssentialRow({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[148px_minmax(0,1fr)] items-center gap-4 border-t border-line py-5 first:border-t-0">
      <div className="text-14 font-medium text-ink-1">{title}</div>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">{children}</div>
    </div>
  );
}

function Essentials() {
  const aside = 'text-13 text-ink-2';
  return (
    <div>
      <EssentialRow title="Pick a device">
        <span className="inline-flex items-center gap-2" title={DEVICE_LIST}>
          <BigKey>1</BigKey>
          <span className={aside}>to</span>
          <BigKey>5</BigKey>
        </span>
        <span className={aside}>one key for each device in the dock</span>
      </EssentialRow>

      <EssentialRow title="Move it">
        <KeyWord k="W" word="forward" title={ACTION_META.advance.hint} />
        <KeyWord k="S" word="back" title={ACTION_META.retract.hint} />
        <span className="inline-flex items-center gap-2">
          <span className={aside}>hold</span>
          <BigKey>Shift</BigKey>
          <span className={aside}>for fine control</span>
        </span>
      </EssentialRow>

      <EssentialRow title="Steer the wire">
        <span className="inline-flex items-center gap-2" title={ACTION_META.steerLeft.hint}>
          <BigKey>A</BigKey>
          <BigKey>D</BigKey>
        </span>
        <span className={aside}>turn the wire tip to choose a branch</span>
      </EssentialRow>

      <EssentialRow title="Take pictures">
        <KeyWord k="X" word="angiogram" title={ACTION_META.angiogram.hint} />
        <KeyWord k="R" word="roadmap" title={ACTION_META.roadmap.hint} />
      </EssentialRow>

      <EssentialRow title="Treat">
        <KeyWord k="U" word="stent" title={ACTION_META.stent.hint} />
        <KeyWord k="V" word="suction" title={ACTION_META.suction.hint} />
        <KeyWord k="B" word="balloon" title={ACTION_META.balloon.hint} />
      </EssentialRow>

      <p className="mt-4 text-13 text-ink-3">
        Not sure what to do? The guidance bar under the X-ray always shows the next step.
      </p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* All shortcuts                                                               */
/* -------------------------------------------------------------------------- */

interface ShortcutItem {
  /** What it does, in plain words. */
  label: string;
  /** Keys are written in brackets ("[Shift] + [V]"); mouse gestures as plain words. */
  combo: string;
  /** Longer explanation for the tooltip. */
  hint?: string;
}

interface ShortcutGroup {
  title: string;
  /** Optional sub-heading before a run of items, keyed by the index it precedes. */
  subheads?: Record<number, string>;
  items: ShortcutItem[];
}

const MOVE: ShortcutGroup = {
  title: 'Move',
  items: [
    { label: 'Pick a device', combo: '[1] to [5]', hint: DEVICE_LIST },
    { label: 'Advance (hold)', combo: '[W] or [↑]', hint: ACTION_META.advance.hint },
    { label: 'Retract (hold)', combo: '[S] or [↓]', hint: ACTION_META.retract.hint },
    { label: 'Steer left', combo: '[A] or [←]', hint: ACTION_META.steerLeft.hint },
    { label: 'Steer right', combo: '[D] or [→]', hint: ACTION_META.steerRight.hint },
    { label: 'Fine control (hold)', combo: '[Shift]', hint: 'Hold while moving or steering for small, slow movements.' },
  ],
};

const IMAGING: ShortcutGroup = {
  title: 'Imaging',
  items: [
    { label: 'X-ray (hold)', combo: '[Space]', hint: ACTION_META.xray.hint },
    { label: 'Contrast puff (hold)', combo: '[C]', hint: ACTION_META.contrast.hint },
    { label: 'Run angiogram', combo: '[X]', hint: ACTION_META.angiogram.hint },
    { label: 'Capture roadmap', combo: '[R]', hint: `${ACTION_META.roadmap.hint} Press again to hide it.` },
  ],
};

const TREATMENT: ShortcutGroup = {
  title: 'Treatment',
  items: [
    { label: 'Balloon', combo: '[B]', hint: ACTION_META.balloon.hint },
    { label: 'Suction', combo: '[V]', hint: ACTION_META.suction.hint },
    { label: 'Pulsed suction', combo: '[Shift] + [V]', hint: ACTION_META.suctionPulsed.hint },
    { label: 'Deploy or resheath stent', combo: '[U]', hint: ACTION_META.stent.hint },
    { label: 'Firm grip', combo: '[Shift] + [U]', hint: ACTION_META.stentBoost.hint },
  ],
};

const VIEW: ShortcutGroup = {
  title: 'View & mouse',
  subheads: { 0: 'On the X-ray', 4: 'On the 3D view' },
  items: [
    { label: 'Tilt the X-ray arm', combo: 'Drag' },
    { label: 'Move the table', combo: '[Shift] + drag' },
    { label: 'Zoom', combo: 'Scroll' },
    { label: 'Recentre', combo: 'Double-click' },
    { label: 'Rotate', combo: 'Drag' },
    { label: 'Zoom', combo: 'Scroll' },
  ],
};

const GENERAL: ShortcutGroup = {
  title: 'General',
  items: [
    { label: 'Start or stop the demo', combo: '[P]' },
    { label: 'Open More', combo: '[M]', hint: 'Views, imaging tools, training and settings.' },
    { label: 'Open this help', combo: '[?] or [H]' },
    { label: 'Close what is open', combo: '[Esc]', hint: 'Closes this help, the More panel, Results or the angiogram replay.' },
  ],
};

// Three columns so every shortcut is visible at once, without scrolling.
const SHORTCUT_COLUMNS: ShortcutGroup[][] = [
  [MOVE, GENERAL],
  [IMAGING, TREATMENT],
  [VIEW],
];

function ShortcutGroupList({ group }: { group: ShortcutGroup }) {
  return (
    <section>
      <h3 className="mb-1 text-13 font-semibold text-ink-1">{group.title}</h3>
      <ul className="m-0 list-none p-0">
        {group.items.map((item, i) => (
          <React.Fragment key={`${item.label}-${i}`}>
            {group.subheads?.[i] ? (
              <li className={cx('nv-label pb-0.5', i > 0 ? 'pt-3' : 'pt-1')}>{group.subheads[i]}</li>
            ) : null}
            <li className="flex min-h-[30px] items-center justify-between gap-3" title={item.hint}>
              <span className="text-13 text-ink-2">{item.label}</span>
              <RichHint text={item.combo} className="shrink-0 whitespace-nowrap text-12 text-ink-2" />
            </li>
          </React.Fragment>
        ))}
      </ul>
    </section>
  );
}

function AllShortcuts() {
  return (
    <div className="grid grid-cols-3 gap-x-8">
      {SHORTCUT_COLUMNS.map((groups, i) => (
        <div key={i} className="flex flex-col gap-5">
          {groups.map((g) => (
            <ShortcutGroupList key={g.title} group={g} />
          ))}
        </div>
      ))}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Glossary                                                                    */
/* -------------------------------------------------------------------------- */

function Glossary() {
  return (
    <dl className="m-0">
      {GLOSSARY.map((entry) => (
        <div
          key={entry.term}
          className="grid grid-cols-[168px_minmax(0,1fr)] gap-4 border-t border-line py-2.5 first:border-t-0 first:pt-0"
        >
          <dt className="text-13 font-medium text-ink-1">{entry.term}</dt>
          <dd className="m-0 text-13 text-ink-2">{entry.meaning}</dd>
        </div>
      ))}
    </dl>
  );
}

/* -------------------------------------------------------------------------- */
/* Dialog                                                                      */
/* -------------------------------------------------------------------------- */

export const HelpDialog: React.FC<HelpDialogProps> = ({ open, onClose }) => {
  const [tab, setTab] = useState<HelpTab>('essentials');
  const doneRef = useRef<HTMLButtonElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  // Always reopen on the simplest tab.
  useEffect(() => {
    if (!open) setTab('essentials');
  }, [open]);

  // Move focus into the dialog while it is open, and hand it back afterwards.
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    doneRef.current?.focus({ preventScroll: true });
    return () => {
      if (previous && previous.isConnected) previous.focus({ preventScroll: true });
    };
  }, [open]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: 0 });
  }, [tab]);

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Controls"
      widthClass="max-w-3xl"
      zClass="z-[60]"
      closeOnEscape={false}
      footer={
        <>
          <a
            href="./docs/"
            target="_blank"
            rel="noopener noreferrer"
            className="nv-btn nv-btn-ghost -ml-3.5"
            title="Opens in a new tab"
          >
            Open the full manual
            <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
          </a>
          <Button ref={doneRef} variant="primary" onClick={onClose}>
            Got it
          </Button>
        </>
      }
    >
      <div className="flex h-[min(428px,58vh)] flex-col">
        <Segmented
          ariaLabel="Help sections"
          value={tab}
          options={TABS}
          onChange={setTab}
          className="shrink-0 self-start"
        />
        <div ref={scrollRef} className="-mr-3 mt-4 min-h-0 flex-1 overflow-y-auto pr-3">
          {tab === 'essentials' ? <Essentials /> : tab === 'shortcuts' ? <AllShortcuts /> : <Glossary />}
        </div>
      </div>
    </Dialog>
  );
};
