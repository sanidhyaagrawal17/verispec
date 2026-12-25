import { useEffect, useId, useRef, useState } from 'react';
import { Player, type PlayerRef } from '@remotion/player';
import { ArrowRight, X } from 'lucide-react';
import { VeriSpecWalkthroughVideo } from './RemotionGuideComposition';

export interface GuideModalProps {
  open: boolean;
  onClose: () => void;
  onTrySamplePr: () => void;
}

const CHAPTERS = [
  { id: 'lie', label: '1. PR Lie', frame: 0 },
  { id: 'catch', label: '2. <1ms Catch', frame: 110 },
  { id: 'slice', label: '3. 2-Hop Slice', frame: 225 },
  { id: 'fix', label: '4. Local Auto-Fix', frame: 335 },
] as const;

export function GuideModal({ open, onClose, onTrySamplePr }: GuideModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const playerRef = useRef<PlayerRef | null>(null);
  const titleId = useId();
  const [activeChapter, setActiveChapter] = useState(0);
  const [isDark, setIsDark] = useState(() =>
    typeof document !== 'undefined' && document.documentElement.classList.contains('dark'),
  );

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      setIsDark(document.documentElement.classList.contains('dark'));
      setActiveChapter(0);
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Keep native dialog state synchronized via close/cancel events + Safari light-dismiss fallback
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => onClose();
    const handleCancel = (e: Event) => {
      e.preventDefault();
      dialog.close();
    };
    dialog.addEventListener('close', handleClose);
    dialog.addEventListener('cancel', handleCancel);

    const needsFallback =
      typeof HTMLDialogElement !== 'undefined' && !('closedBy' in HTMLDialogElement.prototype);

    const handleOutsideClick = (e: MouseEvent) => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom;
      if (!inside) dialog.close();
    };

    if (needsFallback) {
      dialog.addEventListener('click', handleOutsideClick);
    }

    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('cancel', handleCancel);
      if (needsFallback) {
        dialog.removeEventListener('click', handleOutsideClick);
      }
    };
  }, [onClose]);

  const handleSeek = (idx: number, frame: number) => {
    setActiveChapter(idx);
    const player = playerRef.current;
    if (player) {
      player.seekTo(frame);
      player.play();
    }
  };

  const handleTrySample = () => {
    dialogRef.current?.close();
    onTrySamplePr();
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: 'any' } as Record<string, unknown>)}
      aria-labelledby={titleId}
      className="verispec-dialog w-[min(920px,calc(100vw-2rem))] overflow-hidden"
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[var(--vs-border)] px-6 py-4">
          <div>
            <h2
              id={titleId}
              className="text-[15px] font-semibold tracking-tight text-[var(--vs-ink)]"
            >
              How VeriSpec Works
            </h2>
            <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
              15-second walkthrough: symbolic catch, 2-hop context slicing, and bounded local repair.
            </p>
          </div>
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            aria-label="Close guide"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Chapter Pills */}
        <div className="flex flex-wrap items-center gap-2 border-b border-[var(--vs-border)] bg-[var(--vs-canvas)] px-6 py-3">
          {CHAPTERS.map((chapter, idx) => {
            const active = activeChapter === idx;
            return (
              <button
                key={chapter.id}
                type="button"
                onClick={() => handleSeek(idx, chapter.frame)}
                className={`rounded-md border px-2.5 py-1 font-mono text-[11px] font-medium transition-colors ${
                  active
                    ? 'border-[var(--vs-accent)] bg-[var(--vs-accent)] text-[var(--vs-accent-ink)]'
                    : 'border-[var(--vs-border)] bg-[var(--vs-surface)] text-[var(--vs-muted)] hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]'
                }`}
              >
                {chapter.label}
              </button>
            );
          })}
        </div>

        {/* Responsive 16:9 Remotion Player */}
        <div className="bg-[var(--vs-canvas)] px-6 py-5">
          <div className="overflow-hidden rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)]">
            <Player
              ref={playerRef}
              component={VeriSpecWalkthroughVideo}
              inputProps={{ theme: isDark ? 'dark' : 'light' }}
              durationInFrames={450}
              compositionWidth={960}
              compositionHeight={540}
              fps={30}
              controls
              loop
              autoPlay={open}
              style={{ width: '100%', aspectRatio: '16 / 9' }}
            />
          </div>
        </div>

        {/* Footer CTA */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--vs-border)] bg-[var(--vs-surface)] px-6 py-3.5">
          <span className="font-mono text-[11px] text-[var(--vs-subtle)]">
            Click any chapter above to jump · press Esc to close
          </span>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              className="rounded-md border border-[var(--vs-border)] bg-transparent px-3.5 py-1.5 text-[12.5px] font-medium text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            >
              Close
            </button>
            <button
              type="button"
              onClick={handleTrySample}
              className="inline-flex items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-4 py-1.5 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
            >
              <span>Try PR #418 in Review</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
