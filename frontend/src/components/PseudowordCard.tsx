import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";

interface PseudowordCardProps {
  instanceKey: number;
  resetSignal: number;
  lureId: string;
  word: string;
  isFlipped: boolean;
  disabled: boolean;
  onFlip: () => void;
  onSubmit: (fooled: boolean) => void;
}

const COMMIT_THRESHOLD = 104;
const FLICK_MIN_DISTANCE = 42;
const FLICK_VELOCITY_THRESHOLD = 0.55;
const DRAG_DEADZONE = 7;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function PseudowordCard({
  instanceKey,
  resetSignal,
  lureId,
  word,
  isFlipped,
  disabled,
  onFlip,
  onSubmit,
}: PseudowordCardProps) {
  const [drag, setDrag] = useState({ active: false, dx: 0, dy: 0, grabY: 0 });
  const [exiting, setExiting] = useState<{
    fooled: boolean;
    dx: number;
    dy: number;
    rotZ: number;
    rotX: number;
    rotY: number;
  } | null>(null);

  const exitTimerRef = useRef<number | null>(null);
  const pointerRef = useRef<{
    id: number;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    lastTime: number;
    vx: number;
    vy: number;
    grabY: number;
    dragging: boolean;
  } | null>(null);

  const clearExitTimer = useCallback(() => {
    if (exitTimerRef.current !== null) {
      window.clearTimeout(exitTimerRef.current);
      exitTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    clearExitTimer();
    setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
    setExiting(null);
    pointerRef.current = null;
    return clearExitTimer;
  }, [lureId, instanceKey, resetSignal, clearExitTimer]);

  useEffect(() => {
    if (!isFlipped) {
      clearExitTimer();
      setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
      setExiting(null);
      pointerRef.current = null;
    }
  }, [isFlipped, clearExitTimer]);

  const commit = useCallback(
    (fooled: boolean, velocity?: { vx: number; vy: number }) => {
      if (disabled || exiting) return;
      clearExitTimer();
      const vxBoost = velocity ? clamp(velocity.vx * 180, -240, 240) : 0;
      const vyBoost = velocity ? clamp(velocity.vy * 140, -160, 160) : 0;
      setExiting({
        fooled,
        dx: fooled ? 620 + Math.max(0, vxBoost) : -620 + Math.min(0, vxBoost),
        dy: 30 + vyBoost * 0.35,
        rotZ: fooled ? 20 : -20,
        rotY: fooled ? 18 : -18,
        rotX: clamp(-vyBoost * 0.03, -6, 6),
      });
      setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
      exitTimerRef.current = window.setTimeout(() => {
        exitTimerRef.current = null;
        onSubmit(fooled);
      }, 250);
    },
    [disabled, exiting, onSubmit, clearExitTimer]
  );

  useEffect(() => {
    if (!isFlipped || disabled) return;

    const handleKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }

      const key = e.key.toLowerCase();
      if (e.key === "ArrowLeft" || key === "1" || key === "j") {
        e.preventDefault();
        commit(false);
      } else if (e.key === "ArrowRight" || key === "3" || key === "l") {
        e.preventDefault();
        commit(true);
      }
    };

    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [isFlipped, disabled, commit]);

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!isFlipped || disabled || exiting) return;
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("button, a, input")) return;

    const rect = e.currentTarget.getBoundingClientRect();
    const grabY =
      rect.height > 0
        ? Math.max(-1, Math.min(1, ((e.clientY - rect.top) / rect.height) * 2 - 1))
        : 0;
    const now = performance.now();
    pointerRef.current = {
      id: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      lastTime: now,
      vx: 0,
      vy: 0,
      grabY,
      dragging: false,
    };
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const state = pointerRef.current;
    if (!state || state.id !== e.pointerId) return;

    const now = performance.now();
    const dt = Math.max(1, now - state.lastTime);
    state.vx = state.vx * 0.4 + ((e.clientX - state.lastX) / dt) * 0.6;
    state.vy = state.vy * 0.4 + ((e.clientY - state.lastY) / dt) * 0.6;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    state.lastTime = now;

    const dx = e.clientX - state.startX;
    const dy = e.clientY - state.startY;
    if (!state.dragging) {
      if (Math.hypot(dx, dy) < DRAG_DEADZONE) return;
      state.dragging = true;
      window.getSelection()?.removeAllRanges();
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // ignore
      }
    }
    setDrag({ active: true, dx, dy: dy * 0.32, grabY: state.grabY });
  };

  const handlePointerEnd = (e: ReactPointerEvent<HTMLDivElement>) => {
    const state = pointerRef.current;
    if (!state || state.id !== e.pointerId) return;
    pointerRef.current = null;
    if (!state.dragging) return;

    const dx = e.clientX - state.startX;
    const absDx = Math.abs(dx);
    const flickCommitted =
      absDx >= FLICK_MIN_DISTANCE && Math.abs(state.vx) >= FLICK_VELOCITY_THRESHOLD;

    if (absDx >= COMMIT_THRESHOLD || flickCommitted) {
      commit(dx > 0, { vx: state.vx, vy: state.vy });
    } else {
      setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
    }
  };

  const tx = exiting ? exiting.dx : drag.dx;
  const ty = exiting ? exiting.dy : drag.dy;
  const tz = exiting ? -24 : drag.active ? 18 : 0;
  const tiltZ = exiting
    ? exiting.rotZ
    : clamp(tx * (0.052 - drag.grabY * 0.014), -16, 16);
  const tiltY = exiting ? exiting.rotY : clamp(tx * 0.055, -13, 13);
  const tiltX = exiting ? exiting.rotX : clamp(-ty * 0.08, -15, 15);
  const dragScale = exiting ? 0.94 : 1;
  const progress = exiting
    ? 1
    : Math.min(1, Math.abs(drag.dx) / COMMIT_THRESHOLD);
  const swipeFooled = exiting ? exiting.fooled : drag.dx > 0;

  return (
    <div className="card-viewport">
      <div className="card-perspective">
        <div className="card-deck-underlay" aria-hidden="true" />
        <div
          key={`${lureId}:${instanceKey}`}
          className="card-enter-stage"
        >
          <div
            className={[
              "card-draggable",
              isFlipped ? "is-flipped" : "is-front",
              drag.active ? "is-dragging" : exiting ? "exit-anim" : "spring-back",
            ].join(" ")}
            style={{
              transform: `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, ${tz}px) rotateX(${tiltX.toFixed(2)}deg) rotateY(${tiltY.toFixed(2)}deg) rotateZ(${tiltZ.toFixed(2)}deg) scale(${dragScale})`,
              opacity: exiting ? 0 : 1,
            }}
            role={!isFlipped ? "button" : undefined}
            tabIndex={!isFlipped ? 0 : undefined}
            aria-label={!isFlipped ? `Check word ${word}` : undefined}
            onDragStart={(e) => e.preventDefault()}
            onClick={() => {
              if (!isFlipped && !disabled) {
                onFlip();
              }
            }}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerEnd}
            onPointerCancel={handlePointerEnd}
          >
            <div className={`card-flipper ${isFlipped ? "is-flipped" : ""}`}>
              <div className="card-face card-face-front">
                <div className="card-front">
                  <div className="card-front-reveal">
                    <h1 className="card-front-word">{word}</h1>
                  </div>
                </div>
              </div>

              <div
                className="card-face card-face-back"
                style={{
                  borderColor:
                    isFlipped && progress > 0.25
                      ? swipeFooled
                        ? "var(--grade-again)"
                        : "var(--grade-good)"
                      : undefined,
                }}
              >
                <div className="pseudo-back">
                  <span className="pseudo-badge">Made-up word</span>
                  <h1 className="pseudo-word">{word}</h1>
                  <div className="pseudo-divider" />
                  <p className="pseudo-prompt">
                    This isn&rsquo;t a real English word. Did you think you knew
                    it?
                  </p>
                  <p className="pseudo-note">
                    Honest answers keep your level estimate accurate.
                  </p>
                </div>

                {isFlipped && progress > 0.1 && (
                  <div
                    className="drag-wash"
                    style={{
                      background: swipeFooled
                        ? "var(--grade-again-wash)"
                        : "var(--grade-good-wash)",
                      opacity: Math.min(1, progress * 1.15),
                      color: swipeFooled
                        ? "var(--grade-again)"
                        : "var(--grade-good)",
                    }}
                  >
                    <div className="drag-badge">
                      <span className="drag-badge-label">
                        {swipeFooled ? "Fooled me" : "Didn't fool me"}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {isFlipped && (
        <div
          className={`grade-bar ${exiting ? "is-exiting" : ""}`}
          role="group"
          aria-label="Respond to made-up word"
        >
          <button
            type="button"
            className="grade-btn tone-good"
            disabled={disabled || Boolean(exiting)}
            onClick={() => commit(false)}
          >
            <span className="grade-btn-top">
              <span>Didn&apos;t fool me</span>
              <span className="grade-btn-key">1 · J</span>
            </span>
          </button>
          <button
            type="button"
            className="grade-btn tone-again"
            disabled={disabled || Boolean(exiting)}
            onClick={() => commit(true)}
          >
            <span className="grade-btn-top">
              <span>Fooled me</span>
              <span className="grade-btn-key">3 · L</span>
            </span>
          </button>
        </div>
      )}
    </div>
  );
}
