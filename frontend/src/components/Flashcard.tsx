import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import type {
  CardFrontOut,
  CardOut,
  GradingMode,
  IntervalPreviewOut,
  Rating,
} from "../types/api";
import { CardBack } from "./CardBack";

interface FlashcardProps {
  instanceKey: number;
  resetSignal: number;
  card: CardOut;
  front: CardFrontOut;
  gradingMode: GradingMode;
  intervalPreviews: Record<string, IntervalPreviewOut>;
  isPlacement?: boolean;
  isFlipped: boolean;
  disabled: boolean;
  onFlip: () => void;
  onGrade: (rating: Rating) => void;
}

interface DragState {
  active: boolean;
  dx: number;
  dy: number;
  grabY: number;
}

const COMMIT_THRESHOLD = 104;
const FLICK_MIN_DISTANCE = 42;
const FLICK_VELOCITY_THRESHOLD = 0.55; // px per ms
const DRAG_DEADZONE = 7;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

interface GradeMeta {
  rating: Rating;
  label: string;
  keyHint: string;
  wash: string;
  color: string;
  toneClass: string;
}

const STUDY_GRADE_META: Record<Rating, GradeMeta> = {
  again: {
    rating: "again",
    label: "Again",
    keyHint: "1 · J",
    wash: "var(--grade-again-wash)",
    color: "var(--grade-again)",
    toneClass: "tone-again",
  },
  hard: {
    rating: "hard",
    label: "Hard",
    keyHint: "2 · K",
    wash: "var(--grade-hard-wash)",
    color: "var(--grade-hard)",
    toneClass: "tone-hard",
  },
  good: {
    rating: "good",
    label: "Good",
    keyHint: "3 · L",
    wash: "var(--grade-good-wash)",
    color: "var(--grade-good)",
    toneClass: "tone-good",
  },
  easy: {
    rating: "easy",
    label: "Easy",
    keyHint: "4 · ;",
    wash: "var(--grade-easy-wash)",
    color: "var(--grade-easy)",
    toneClass: "tone-easy",
  },
};

const PLACEMENT_GRADE_META: Record<Rating, GradeMeta> = {
  ...STUDY_GRADE_META,
  again: {
    ...STUDY_GRADE_META.again,
    label: "No idea",
  },
  good: {
    ...STUDY_GRADE_META.good,
    label: "Knew it",
  },
};

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderHighlightedSentence(sentence: string, targetWord: string): ReactNode {
  const cleanWord = targetWord.trim();
  if (!cleanWord) return sentence;

  // Try exact word boundary match first, then common inflections
  const exactRe = new RegExp(`(\\b${escapeRegExp(cleanWord)}\\b)`, "i");
  const stem =
    cleanWord.length > 4 && cleanWord.endsWith("e")
      ? cleanWord.slice(0, -1)
      : cleanWord.length > 4 && cleanWord.endsWith("y")
        ? cleanWord.slice(0, -1)
        : cleanWord;
  const inflectedRe = new RegExp(
    `(\\b${escapeRegExp(stem)}[a-z']{0,5}\\b)`,
    "i"
  );

  const match = sentence.match(exactRe) ?? sentence.match(inflectedRe);
  if (!match || match.index === undefined) {
    return sentence;
  }

  const start = match.index;
  const end = start + match[0].length;
  return (
    <>
      {sentence.slice(0, start)}
      <span className="target-highlight">{sentence.slice(start, end)}</span>
      {sentence.slice(end)}
    </>
  );
}

function resolveSwipeRating(
  dx: number,
  dy: number,
  mode: GradingMode
): { rating: Rating | null; distance: number } {
  const absX = Math.abs(dx);
  const absY = Math.abs(dy);

  if (absX < 8 && absY < 8) {
    return { rating: null, distance: 0 };
  }

  const allowUp = mode === "3btn" || mode === "4btn";
  const allowDown = mode === "4btn";

  if (absX >= absY) {
    return {
      rating: dx < 0 ? "again" : "good",
      distance: absX,
    };
  }

  if (dy < 0 && allowUp) {
    return { rating: "easy", distance: absY };
  }
  if (dy > 0 && allowDown) {
    return { rating: "hard", distance: absY };
  }

  // Fallback to horizontal if vertical direction isn't enabled in this mode
  if (absX > 16) {
    return { rating: dx < 0 ? "again" : "good", distance: absX };
  }

  return { rating: null, distance: 0 };
}

export function Flashcard({
  instanceKey,
  resetSignal,
  card,
  front,
  gradingMode,
  intervalPreviews,
  isPlacement = false,
  isFlipped,
  disabled,
  onFlip,
  onGrade,
}: FlashcardProps) {
  // Lock calibration cards to 2-button left/right grading regardless of study gradingMode
  const effectiveGradingMode: GradingMode = isPlacement ? "2btn" : gradingMode;
  const gradeMetaMap = isPlacement ? PLACEMENT_GRADE_META : STUDY_GRADE_META;

  const [drag, setDrag] = useState<DragState>({
    active: false,
    dx: 0,
    dy: 0,
    grabY: 0,
  });
  const [exiting, setExiting] = useState<{
    rating: Rating;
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
    startedInScroll: boolean;
    scrollEl: HTMLElement | null;
    dragging: boolean;
  } | null>(null);

  const clearExitTimer = useCallback(() => {
    if (exitTimerRef.current !== null) {
      window.clearTimeout(exitTimerRef.current);
      exitTimerRef.current = null;
    }
  }, []);

  // Reset exit/drag state whenever card instance changes, unflipped, or grade fails
  useEffect(() => {
    clearExitTimer();
    setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
    setExiting(null);
    pointerRef.current = null;
    return clearExitTimer;
  }, [card.card_id, instanceKey, resetSignal, clearExitTimer]);

  useEffect(() => {
    if (!isFlipped) {
      clearExitTimer();
      setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
      setExiting(null);
      pointerRef.current = null;
    }
  }, [isFlipped, clearExitTimer]);

  const commitGradeWithMotion = useCallback(
    (rating: Rating, velocity?: { vx: number; vy: number }) => {
      if (disabled || exiting) return;
      clearExitTimer();
      const vxBoost = velocity ? clamp(velocity.vx * 180, -240, 240) : 0;
      const vyBoost = velocity ? clamp(velocity.vy * 160, -200, 200) : 0;
      const vector =
        rating === "again"
          ? {
              dx: -620 + Math.min(0, vxBoost),
              dy: 30 + vyBoost * 0.35,
              rotZ: -20,
              rotY: -18,
              rotX: clamp(-vyBoost * 0.03, -6, 6),
            }
          : rating === "good"
            ? {
                dx: 620 + Math.max(0, vxBoost),
                dy: 30 + vyBoost * 0.35,
                rotZ: 20,
                rotY: 18,
                rotX: clamp(-vyBoost * 0.03, -6, 6),
              }
            : rating === "easy"
              ? {
                  dx: vxBoost * 0.4,
                  dy: -520 + Math.min(0, vyBoost),
                  rotZ: clamp(vxBoost * 0.035, -8, 8),
                  rotY: clamp(vxBoost * 0.035, -8, 8),
                  rotX: 20,
                }
              : {
                  dx: vxBoost * 0.4,
                  dy: 520 + Math.max(0, vyBoost),
                  rotZ: clamp(-vxBoost * 0.025, -8, 8),
                  rotY: clamp(vxBoost * 0.025, -8, 8),
                  rotX: -20,
                };
      setExiting({ rating, ...vector });
      setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
      exitTimerRef.current = window.setTimeout(() => {
        exitTimerRef.current = null;
        onGrade(rating);
      }, 250);
    },
    [disabled, exiting, onGrade, clearExitTimer]
  );

  // Keyboard grading when flipped: Arrows, 1/2/3/4, and j/k/l/;
  useEffect(() => {
    if (!isFlipped || disabled) return;

    const handleKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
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
        commitGradeWithMotion("again");
      } else if (
        (e.key === "ArrowDown" || key === "2" || key === "k") &&
        effectiveGradingMode === "4btn"
      ) {
        e.preventDefault();
        commitGradeWithMotion("hard");
      } else if (e.key === "ArrowRight" || key === "3" || key === "l") {
        e.preventDefault();
        commitGradeWithMotion("good");
      } else if (
        (e.key === "ArrowUp" || key === "4" || key === ";") &&
        (effectiveGradingMode === "3btn" || effectiveGradingMode === "4btn")
      ) {
        e.preventDefault();
        commitGradeWithMotion("easy");
      }
    };

    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [isFlipped, disabled, effectiveGradingMode, commitGradeWithMotion]);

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
    const scrollEl = target?.closest(".dict-scroll") as HTMLElement | null;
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
      startedInScroll: Boolean(scrollEl),
      scrollEl,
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
    const dist = Math.hypot(dx, dy);

    if (!state.dragging) {
      if (dist < DRAG_DEADZONE) return;

      // Preserve vertical scrolling inside dense definitions when overflow exists
      if (state.startedInScroll && state.scrollEl) {
        const el = state.scrollEl;
        const canScroll = el.scrollHeight > el.clientHeight + 2;
        if (canScroll && Math.abs(dy) > Math.abs(dx)) {
          const scrollingDown = dy < 0 && el.scrollTop + el.clientHeight < el.scrollHeight - 2;
          const scrollingUp = dy > 0 && el.scrollTop > 2;
          if (scrollingDown || scrollingUp) {
            pointerRef.current = null;
            return;
          }
        }
      }

      state.dragging = true;
      window.getSelection()?.removeAllRanges();
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // ignore if pointer capture isn't supported
      }
    }

    setDrag({ active: true, dx, dy, grabY: state.grabY });
  };

  const handlePointerEnd = (e: ReactPointerEvent<HTMLDivElement>) => {
    const state = pointerRef.current;
    if (!state || state.id !== e.pointerId) return;
    pointerRef.current = null;

    if (!state.dragging) return;

    const dx = e.clientX - state.startX;
    const dy = e.clientY - state.startY;
    const { rating, distance } = resolveSwipeRating(
      dx,
      dy,
      effectiveGradingMode
    );
    const speed = Math.hypot(state.vx, state.vy);
    const flickCommitted =
      distance >= FLICK_MIN_DISTANCE && speed >= FLICK_VELOCITY_THRESHOLD;

    if (rating && (distance >= COMMIT_THRESHOLD || flickCommitted)) {
      commitGradeWithMotion(rating, { vx: state.vx, vy: state.vy });
    } else {
      setDrag({ active: false, dx: 0, dy: 0, grabY: 0 });
    }
  };

  const activeSwipe = useMemo(() => {
    if (exiting) {
      return { rating: exiting.rating, progress: 1 };
    }
    if (!drag.active) {
      return { rating: null as Rating | null, progress: 0 };
    }
    const { rating, distance } = resolveSwipeRating(
      drag.dx,
      drag.dy,
      effectiveGradingMode
    );
    const progress = Math.min(1, distance / COMMIT_THRESHOLD);
    return { rating, progress };
  }, [drag, exiting, effectiveGradingMode]);

  const allowUp =
    effectiveGradingMode === "3btn" || effectiveGradingMode === "4btn";
  const allowDown = effectiveGradingMode === "4btn";
  const visualDragDy =
    drag.dy < 0
      ? allowUp
        ? drag.dy
        : drag.dy * 0.34
      : allowDown
        ? drag.dy
        : drag.dy * 0.34;

  const tx = exiting ? exiting.dx : drag.dx;
  const ty = exiting ? exiting.dy : visualDragDy;
  const tz = exiting ? -24 : drag.active ? 18 : 0;
  const tiltZ = exiting
    ? exiting.rotZ
    : clamp(tx * (0.052 - drag.grabY * 0.014), -16, 16);
  const tiltY = exiting ? exiting.rotY : clamp(tx * 0.055, -13, 13);
  const tiltX = exiting ? exiting.rotX : clamp(-ty * 0.08, -15, 15);
  const dragScale = exiting ? 0.94 : 1;

  const visibleButtons: GradeMeta[] = useMemo(() => {
    if (effectiveGradingMode === "2btn") {
      return [gradeMetaMap.again, gradeMetaMap.good];
    }
    if (effectiveGradingMode === "3btn") {
      return [gradeMetaMap.again, gradeMetaMap.good, gradeMetaMap.easy];
    }
    return [
      gradeMetaMap.again,
      gradeMetaMap.hard,
      gradeMetaMap.good,
      gradeMetaMap.easy,
    ];
  }, [effectiveGradingMode, gradeMetaMap]);

  const activeMeta = activeSwipe.rating
    ? gradeMetaMap[activeSwipe.rating]
    : null;
  const activePreview = activeSwipe.rating
    ? intervalPreviews[activeSwipe.rating]
    : undefined;

  const frontWord = front.word || card.display_word || card.lemma;

  return (
    <div className="card-viewport">
      <div className="card-perspective">
        <div className="card-deck-underlay" aria-hidden="true" />
        <div
          key={`${card.card_id}:${instanceKey}`}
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
            aria-label={!isFlipped ? `Reveal definition for ${frontWord}` : undefined}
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
                    {front.mode === "sentence" && front.sentence ? (
                      <p className="card-front-sentence">
                        {renderHighlightedSentence(front.sentence, frontWord)}
                      </p>
                    ) : (
                      <>
                        <h1 className="card-front-word">{frontWord}</h1>
                        {front.pos_hint && (
                          <span className="card-front-pos">{front.pos_hint}</span>
                        )}
                      </>
                    )}
                  </div>
                </div>
              </div>

              <div
                className="card-face card-face-back"
                style={{
                  borderColor:
                    activeMeta && activeSwipe.progress > 0.25
                      ? activeMeta.color
                      : undefined,
                }}
              >
                <CardBack
                  card={card}
                  isFlipped={isFlipped}
                  isDragging={drag.active || Boolean(exiting)}
                />

                {/* Drag / Swipe Directional Wash + Label + FSRS Interval Preview */}
                {isFlipped && activeMeta && activeSwipe.progress > 0.08 && (
                  <div
                    className="drag-wash"
                    style={{
                      background: activeMeta.wash,
                      opacity: Math.min(1, activeSwipe.progress * 1.15),
                      color: activeMeta.color,
                    }}
                  >
                    <div className="drag-badge">
                      <span className="drag-badge-label">{activeMeta.label}</span>
                      {!isPlacement && activePreview?.label && (
                        <span className="drag-badge-interval">
                          {activePreview.label}
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Subtle accessible grade controls below flipped card */}
      {isFlipped && (
        <div
          className={`grade-bar ${exiting ? "is-exiting" : ""}`}
          role="group"
          aria-label="Grade recall"
        >
          {visibleButtons.map((btn) => {
            const preview = intervalPreviews[btn.rating];
            return (
              <button
                key={btn.rating}
                type="button"
                className={`grade-btn ${btn.toneClass}`}
                disabled={disabled || Boolean(exiting)}
                onClick={() => commitGradeWithMotion(btn.rating)}
              >
                <span className="grade-btn-top">
                  <span>{btn.label}</span>
                  <span className="grade-btn-key">{btn.keyHint}</span>
                </span>
                {!isPlacement && (
                  <span className="grade-btn-interval">
                    {preview?.label ?? "\u00A0"}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
