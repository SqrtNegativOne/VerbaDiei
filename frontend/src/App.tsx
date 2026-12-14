import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchCardImages,
  fetchNextCard,
  submitGrade,
  submitPlacementPrior,
  undoLastReview,
  redoLastReview,
} from "./api/client";
import { DoneScreen } from "./components/DoneScreen";
import { Flashcard } from "./components/Flashcard";
import { BookImportIcon, RedoIcon, SettingsIcon, UndoIcon } from "./components/Icons";
import { ImportDrawer } from "./components/ImportDrawer";
import { OnboardingSlider } from "./components/OnboardingSlider";
import { PlacementTutorial } from "./components/PlacementTutorial";
import { PostPlacementSetup } from "./components/PostPlacementSetup";
import { PseudowordCard } from "./components/PseudowordCard";
import { SettingsDrawer } from "./components/SettingsDrawer";
import type { NextCardResponse, Rating, SettingsOut } from "./types/api";

type ActiveDrawer = "none" | "settings" | "import";

interface ToastState {
  id: number;
  message: string;
  isError: boolean;
}

export default function App() {
  const [nextCard, setNextCard] = useState<NextCardResponse | null>(null);
  const [isFlipped, setIsFlipped] = useState(false);
  const [cardImages, setCardImages] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [extraSession, setExtraSession] = useState(false);
  const [drawer, setDrawer] = useState<ActiveDrawer>("none");
  const [toast, setToast] = useState<ToastState | null>(null);
  const [cardInstanceKey, setCardInstanceKey] = useState(0);
  const [gradeResetSignal, setGradeResetSignal] = useState(0);
  const [pendingPriorGuess, setPendingPriorGuess] = useState<
    number | null | undefined
  >(undefined);
  const [lastPriorGuess, setLastPriorGuess] = useState<
    number | null | undefined
  >(undefined);

  const presentedAtRef = useRef<number>(performance.now());
  const toastTimerRef = useRef<number | null>(null);
  const imageAbortRef = useRef<AbortController | null>(null);
  const currentCardIdRef = useRef<string | null>(null);

  const notify = useCallback((message: string, isError = false) => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    setToast({ id: Date.now(), message, isError });
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 2600);
  }, []);

  const preloadImagesForCard = useCallback((data: NextCardResponse) => {
    imageAbortRef.current?.abort();
    imageAbortRef.current = null;

    if (data.status !== "card" || !data.card) {
      setCardImages([]);
      return;
    }

    const initialUrls = data.image_urls ?? [];
    setCardImages(initialUrls);

    if (initialUrls.length === 0 && data.images_endpoint) {
      const controller = new AbortController();
      imageAbortRef.current = controller;
      const endpoint = data.images_endpoint;
      const cardId = data.card.card_id;

      fetchCardImages(endpoint, controller.signal)
        .then((res) => {
          if (controller.signal.aborted) return;
          if (res.card_id === cardId && res.images.length > 0) {
            setCardImages(res.images.map((img) => img.url));
          }
        })
        .catch(() => {
          // Gracefully fall back to atmospheric gradient on offline/miss
        });
    }
  }, []);

  const loadNextCard = useCallback(
    async (extra = false, options?: { keepFlipIfSame?: boolean }) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchNextCard(extra);
        const nextId = data.status === "card" ? (data.card?.card_id ?? null) : null;
        const sameCard =
          Boolean(options?.keepFlipIfSame) &&
          nextId !== null &&
          currentCardIdRef.current === nextId;
        currentCardIdRef.current = nextId;
        setNextCard(data);
        if (!sameCard) {
          setIsFlipped(false);
          setCardInstanceKey((k) => k + 1);
          presentedAtRef.current = performance.now();
        }
        preloadImagesForCard(data);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not reach VerbaDiei backend"
        );
      } finally {
        setLoading(false);
      }
    },
    [preloadImagesForCard]
  );

  useEffect(() => {
    void loadNextCard(false);
    return () => {
      imageAbortRef.current?.abort();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, [loadNextCard]);

  const handleGradeCard = useCallback(
    async (rating: Rating) => {
      if (!nextCard || nextCard.status !== "card" || !nextCard.card || submitting) {
        return;
      }
      const durationMs = Math.max(
        0,
        Math.round(performance.now() - presentedAtRef.current)
      );
      setSubmitting(true);
      try {
        await submitGrade({
          kind: "card",
          card_id: nextCard.card.card_id,
          rating,
          duration_ms: durationMs,
          context: nextCard.context,
        });
        await loadNextCard(extraSession);
      } catch (err) {
        setGradeResetSignal((n) => n + 1);
        notify(
          err instanceof Error ? err.message : "Failed to save review",
          true
        );
      } finally {
        setSubmitting(false);
      }
    },
    [nextCard, submitting, extraSession, loadNextCard, notify]
  );

  const handleGradePseudoword = useCallback(
    async (fooled: boolean) => {
      if (
        !nextCard ||
        nextCard.status !== "pseudoword" ||
        !nextCard.lure_id ||
        submitting
      ) {
        return;
      }
      const durationMs = Math.max(
        0,
        Math.round(performance.now() - presentedAtRef.current)
      );
      setSubmitting(true);
      try {
        await submitGrade({
          kind: "pseudoword",
          lure_id: nextCard.lure_id,
          fooled,
          duration_ms: durationMs,
        });
        await loadNextCard(extraSession);
      } catch (err) {
        setGradeResetSignal((n) => n + 1);
        notify(
          err instanceof Error ? err.message : "Failed to record response",
          true
        );
      } finally {
        setSubmitting(false);
      }
    },
    [nextCard, submitting, extraSession, loadNextCard, notify]
  );

  const handleUndo = useCallback(async () => {
    if (submitting) return;
    setSubmitting(true);
    try {
      const res = await undoLastReview();
      if (res.undone) {
        notify("Undid last swipe");
        await loadNextCard(extraSession);
      } else {
        notify("Nothing to undo");
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : "Could not undo", true);
    } finally {
      setSubmitting(false);
    }
  }, [submitting, extraSession, loadNextCard, notify]);

  const handleRedo = useCallback(async () => {
    if (submitting) return;
    setSubmitting(true);
    try {
      const res = await redoLastReview();
      if (res.redone) {
        notify("Redid last swipe");
        await loadNextCard(extraSession);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : "Could not redo", true);
    } finally {
      setSubmitting(false);
    }
  }, [submitting, extraSession, loadNextCard, notify]);

  const handleKeepStudying = useCallback(async () => {
    setExtraSession(true);
    await loadNextCard(true);
  }, [loadNextCard]);

  const handleSettingsChanged = useCallback(
    (updated: SettingsOut) => {
      setNextCard((prev) =>
        prev ? { ...prev, grading_mode: updated.grading_mode } : prev
      );
      // Refresh previews / budget eligibility while preserving current card flip
      void loadNextCard(extraSession, { keepFlipIfSame: true });
    },
    [extraSession, loadNextCard]
  );

  const handleResetSession = useCallback(() => {
    setExtraSession(false);
    setPendingPriorGuess(undefined);
    setLastPriorGuess(undefined);
    void loadNextCard(false);
  }, [loadNextCard]);

  const handleQueueChanged = useCallback(() => {
    void loadNextCard(extraSession, { keepFlipIfSame: true });
  }, [extraSession, loadNextCard]);

  const handleSetPlacementPrior = useCallback(
    async (thetaGuess: number | null) => {
      if (submitting) return;
      setSubmitting(true);
      try {
        await submitPlacementPrior(thetaGuess);
        setPendingPriorGuess(undefined);
        await loadNextCard(false);
      } catch (err) {
        notify(
          err instanceof Error ? err.message : "Could not start calibration",
          true
        );
      } finally {
        setSubmitting(false);
      }
    },
    [submitting, loadNextCard, notify]
  );

  const handlePostPlacementComplete = useCallback(
    (updated: SettingsOut) => {
      setNextCard((prev) =>
        prev
          ? {
              ...prev,
              grading_mode: updated.grading_mode,
              needs_post_placement_setup: false,
            }
          : prev
      );
      void loadNextCard(false);
    },
    [loadNextCard]
  );

  const showPriorOnboarding = Boolean(
    nextCard?.context === "placement" &&
      nextCard.placement_progress?.needs_prior_setup
  );
  const showPlacementTutorial =
    showPriorOnboarding && pendingPriorGuess !== undefined;
  const showPostPlacementSetup = Boolean(
    !showPriorOnboarding && nextCard?.needs_post_placement_setup
  );
  const inOnboardingFlow = showPriorOnboarding || showPostPlacementSetup;

  // Global keyboard shortcuts (Space/Enter flip, Z undo, I import, , settings, Esc close drawer)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const canUndoNow = Boolean(nextCard?.can_undo) && !inOnboardingFlow;
      const canRedoNow = Boolean(nextCard?.can_redo) && !inOnboardingFlow;

      if (e.key === "Escape" && drawer !== "none") {
        e.preventDefault();
        setDrawer("none");
        return;
      }

      const target = e.target as HTMLElement | null;
      const inEditable = Boolean(
        target &&
          (target.tagName === "INPUT" ||
            target.tagName === "TEXTAREA" ||
            target.tagName === "SELECT" ||
            target.isContentEditable)
      );
      if (inEditable) return;

      // Do not fire global shortcuts while inside PlacementTutorial or PostPlacementSetup
      if (showPlacementTutorial || showPostPlacementSetup) return;

      if (e.key === ",") {
        e.preventDefault();
        setDrawer((prev) => (prev === "settings" ? "none" : "settings"));
        return;
      }

      if (e.key === "i" || e.key === "I") {
        e.preventDefault();
        setDrawer((prev) => (prev === "import" ? "none" : "import"));
        return;
      }

      if (drawer !== "none") return;

      if (e.key === "z" || e.key === "Z") {
        e.preventDefault();
        if (canUndoNow) void handleUndo();
        return;
      }

      if (e.key === "y" || e.key === "Y") {
        e.preventDefault();
        if (canRedoNow) void handleRedo();
        return;
      }

      if (
        (e.key === " " || e.key === "Enter") &&
        !isFlipped &&
        !loading &&
        !submitting &&
        !inOnboardingFlow &&
        (nextCard?.status === "card" || nextCard?.status === "pseudoword")
      ) {
        // Avoid double-triggering if a corner button is focused on Enter/Space
        if (target?.closest(".corner-bar")) return;
        e.preventDefault();
        setIsFlipped(true);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    drawer,
    isFlipped,
    loading,
    submitting,
    inOnboardingFlow,
    showPlacementTutorial,
    showPostPlacementSetup,
    nextCard?.status,
    nextCard?.can_undo,
    nextCard?.can_redo,
    handleUndo,
    handleRedo,
  ]);

  const cardInteractionDisabled = submitting || drawer !== "none";

  return (
    <main className="app-stage">
      {/* Subtle floating corner controls */}
      <nav className="corner-bar" aria-label="Controls">
        <div className="corner-group">
          {nextCard?.can_undo && !inOnboardingFlow && (
            <button
              type="button"
              className="icon-btn tooltip-left"
              aria-label="Undo last swipe"
              data-tooltip="Undo (Z)"
              disabled={submitting}
              onClick={() => void handleUndo()}
            >
              <UndoIcon />
            </button>
          )}
          {nextCard?.can_redo && !inOnboardingFlow && (
            <button
              type="button"
              className="icon-btn tooltip-left"
              aria-label="Redo last undone swipe"
              data-tooltip="Redo (Y)"
              disabled={submitting}
              onClick={() => void handleRedo()}
            >
              <RedoIcon />
            </button>
          )}
        </div>

        <div className="corner-group">
          <button
            type="button"
            className="icon-btn tooltip-right"
            aria-label="Import book, PDF, or domain"
            data-tooltip="Import (I)"
            onClick={() =>
              setDrawer((prev) => (prev === "import" ? "none" : "import"))
            }
          >
            <BookImportIcon />
          </button>
          <button
            type="button"
            className="icon-btn tooltip-right"
            aria-label="Settings"
            data-tooltip="Settings (,)"
            onClick={() =>
              setDrawer((prev) => (prev === "settings" ? "none" : "settings"))
            }
          >
            <SettingsIcon />
          </button>
        </div>
      </nav>

      {/* Main Card Surface */}
      {loading && !nextCard ? (
        <div className="calm-center" aria-live="polite" aria-label="Loading">
          <div className="loading-dot" />
        </div>
      ) : error && !nextCard ? (
        <div className="calm-center">
          <p className="error-text">{error}</p>
          <button
            type="button"
            className="subtle-btn"
            onClick={() => void loadNextCard(extraSession)}
          >
            Retry
          </button>
        </div>
      ) : showPostPlacementSetup ? (
        <PostPlacementSetup
          onComplete={handlePostPlacementComplete}
          onNotify={notify}
        />
      ) : nextCard?.status === "done_for_today" ? (
        <DoneScreen
          canKeepStudying={nextCard.can_keep_studying}
          loading={loading}
          onKeepStudying={() => void handleKeepStudying()}
        />
      ) : showPlacementTutorial ? (
        <PlacementTutorial
          submitting={submitting}
          disabled={drawer !== "none"}
          onBegin={() => void handleSetPlacementPrior(pendingPriorGuess)}
          onBack={() => setPendingPriorGuess(undefined)}
        />
      ) : showPriorOnboarding ? (
        <OnboardingSlider
          submitting={submitting}
          initialGuess={lastPriorGuess}
          onStart={(guess) => {
            setLastPriorGuess(guess);
            setPendingPriorGuess(guess);
          }}
        />
      ) : nextCard?.status === "pseudoword" &&
        nextCard.lure_id &&
        nextCard.word ? (
        <PseudowordCard
          instanceKey={cardInstanceKey}
          resetSignal={gradeResetSignal}
          lureId={nextCard.lure_id}
          word={nextCard.word}
          isFlipped={isFlipped}
          disabled={cardInteractionDisabled}
          onFlip={() => setIsFlipped(true)}
          onSubmit={(fooled) => void handleGradePseudoword(fooled)}
        />
      ) : nextCard?.status === "card" && nextCard.card && nextCard.front ? (
        <Flashcard
          instanceKey={cardInstanceKey}
          resetSignal={gradeResetSignal}
          card={nextCard.card}
          front={nextCard.front}
          gradingMode={nextCard.grading_mode}
          intervalPreviews={nextCard.interval_previews}
          imageUrls={cardImages}
          isFlipped={isFlipped}
          disabled={cardInteractionDisabled}
          onFlip={() => setIsFlipped(true)}
          onGrade={(rating) => void handleGradeCard(rating)}
        />
      ) : (
        <div className="calm-center">
          <div className="loading-dot" />
        </div>
      )}

      {/* Drawers */}
      <SettingsDrawer
        open={drawer === "settings"}
        onClose={() => setDrawer("none")}
        onSettingsChanged={handleSettingsChanged}
        onPlacementReset={handleResetSession}
        onBackupRestored={handleResetSession}
        onNotify={notify}
      />

      <ImportDrawer
        open={drawer === "import"}
        onClose={() => setDrawer("none")}
        onQueueChanged={handleQueueChanged}
        onNotify={notify}
      />

      {/* Quiet Progress Indicator (bottom-right) */}
      {nextCard && nextCard.status !== "done_for_today" && !inOnboardingFlow && (() => {
        if (nextCard.context === "placement" && nextCard.placement_progress) {
          const pp = nextCard.placement_progress;
          const pct = Math.round(Math.max(0, Math.min(1, pp.progress_fraction)) * 100);
          return (
            <div
              className="session-hud"
              aria-live="polite"
              title={`Calibration: ${pp.items_seen} answered, ~${pp.estimated_remaining} remaining (${pct}%)`}
            >
              <div className="session-hud-row">
                <span className="session-hud-label">Calibrating</span>
                <span className="session-hud-dot" aria-hidden="true">·</span>
                <span className="session-hud-value">
                  ~{pp.estimated_remaining} left
                </span>
              </div>
              <div className="session-hud-bar" aria-hidden="true">
                <div
                  className="session-hud-fill"
                  style={{ width: `${Math.max(4, pct)}%` }}
                />
              </div>
            </div>
          );
        }
        if (nextCard.context === "study" && nextCard.study_progress) {
          const sp = nextCard.study_progress;
          let label = "";
          let detail = "";
          if (sp.extra_session) {
            label = sp.due_remaining > 0 ? `Extra · ${sp.due_remaining} due` : `Extra · ${sp.done_today} done`;
            detail = `Extra study · ${sp.done_today} done today`;
          } else if (sp.budget_mode === "minutes_per_day") {
            const mins = Math.max(1, Math.ceil(sp.minutes_remaining ?? 0));
            label = `~${mins}m left`;
            detail = `~${sp.cards_remaining ?? 0} cards left · ${sp.done_today} done today`;
          } else if (sp.budget_mode === "total_per_day") {
            label = `${sp.cards_remaining ?? 0} left · ${sp.done_today}/${sp.budget_target}`;
            detail = `${sp.due_remaining} due · ${sp.new_remaining ?? 0} new`;
          } else {
            const due = sp.due_remaining;
            const nw = sp.new_remaining ?? 0;
            if (due > 0 && nw > 0) {
              label = `${due} due · ${nw} new`;
            } else if (due > 0) {
              label = `${due} due left`;
            } else {
              label = `${nw} new left`;
            }
            detail = `${sp.done_today} done today (${sp.new_done_today}/${sp.budget_target} new)`;
          }
          return (
            <div className="session-hud" aria-live="polite" title={detail}>
              <div className="session-hud-row">
                <span className="session-hud-value">{label}</span>
              </div>
            </div>
          );
        }
        return null;
      })()}

      {/* Quiet Toast */}
      {toast && (
        <div
          key={toast.id}
          className={`toast ${toast.isError ? "is-error" : ""}`}
          role="status"
          aria-live="polite"
        >
          {toast.message}
        </div>
      )}
    </main>
  );
}
