import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchCardImages,
  fetchNextCard,
  fetchProfiles,
  redoLastReview,
  setActiveProfileId,
  submitGrade,
  submitPlacementPrior,
  undoLastReview,
} from "./api/client";
import { DoneScreen } from "./components/DoneScreen";
import { Flashcard } from "./components/Flashcard";
import { HelpModal } from "./components/HelpModal";
import {
  BookImportIcon,
  HelpIcon,
  RedoIcon,
  SettingsIcon,
  UndoIcon,
  UserIcon,
} from "./components/Icons";
import { ImportDrawer } from "./components/ImportDrawer";
import { OnboardingSlider } from "./components/OnboardingSlider";
import { PlacementTutorial } from "./components/PlacementTutorial";
import { PostPlacementSetup } from "./components/PostPlacementSetup";
import { ProfileSelector } from "./components/ProfileSelector";
import { PseudowordCard } from "./components/PseudowordCard";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { StageBackgroundCollage } from "./components/StageBackgroundCollage";
import { WelcomeCard } from "./components/WelcomeCard";
import type {
  NextCardResponse,
  ProfileOut,
  Rating,
  SettingsOut,
} from "./types/api";
import { preloadCardImages } from "./utils/imagePreblur";

type ActiveDrawer = "none" | "settings" | "import";

interface ToastState {
  id: number;
  message: string;
  isError: boolean;
}

export default function App() {
  // Multi-user profile state
  const [profiles, setProfiles] = useState<ProfileOut[]>([]);
  const [activeProfile, setActiveProfile] = useState<ProfileOut | null>(null);
  const [profilesReady, setProfilesReady] = useState(false);
  const [showingProfilePicker, setShowingProfilePicker] = useState(false);

  // Study / card state
  const [nextCard, setNextCard] = useState<NextCardResponse | null>(null);
  const [isFlipped, setIsFlipped] = useState(false);
  const [cardImages, setCardImages] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [extraSession, setExtraSession] = useState(false);
  const [drawer, setDrawer] = useState<ActiveDrawer>("none");
  const [helpOpen, setHelpOpen] = useState(false);
  const [toast, setToast] = useState<ToastState | null>(null);
  const [cardInstanceKey, setCardInstanceKey] = useState(0);
  const [gradeResetSignal, setGradeResetSignal] = useState(0);
  const [welcomeDismissed, setWelcomeDismissed] = useState(false);
  const [pendingPriorGuess, setPendingPriorGuess] = useState<
    number | null | undefined
  >(undefined);
  const [lastPriorGuess, setLastPriorGuess] = useState<
    number | null | undefined
  >(undefined);

  const presentedAtRef = useRef<number>(performance.now());
  const toastTimerRef = useRef<number | null>(null);
  const imageAbortRef = useRef<AbortController | null>(null);
  const imageTimerRef = useRef<number | null>(null);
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
    if (imageTimerRef.current !== null) {
      window.clearTimeout(imageTimerRef.current);
      imageTimerRef.current = null;
    }
    imageAbortRef.current?.abort();
    imageAbortRef.current = null;

    if (data.status !== "card" || !data.card) {
      setCardImages([]);
      return;
    }

    const initialUrls = data.image_urls ?? [];
    setCardImages(initialUrls);

    if (initialUrls.length > 0) {
      // Pre-decode & pre-blur off-DOM while the front face is showing (strictly invisible until flip)
      preloadCardImages(initialUrls);
      return;
    }

    if (data.images_endpoint) {
      const controller = new AbortController();
      imageAbortRef.current = controller;
      const endpoint = data.images_endpoint;
      const cardId = data.card.card_id;

      // Defer background fetch slightly so card emergence & text reveal run completely unimpeded
      imageTimerRef.current = window.setTimeout(() => {
        imageTimerRef.current = null;
        if (controller.signal.aborted || currentCardIdRef.current !== cardId) {
          return;
        }
        fetchCardImages(endpoint, controller.signal)
          .then((res) => {
            if (controller.signal.aborted || currentCardIdRef.current !== cardId) {
              return;
            }
            if (res.card_id === cardId && res.images.length > 0) {
              const urls = res.images.map((img) => img.url);
              preloadCardImages(urls);
              setCardImages(urls);
            }
          })
          .catch(() => {
            // Gracefully fall back to calm stage backdrop on offline/miss
          });
      }, 180);
    }
  }, []);

  const loadNextCard = useCallback(
    async (extra = false, options?: { keepFlipIfSame?: boolean }) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchNextCard(extra);
        const nextId =
          data.status === "card" ? (data.card?.card_id ?? null) : null;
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

  const activateProfile = useCallback(
    async (profile: ProfileOut) => {
      setActiveProfileId(profile.profile_id);
      setActiveProfile(profile);
      setShowingProfilePicker(false);
      setDrawer("none");
      setHelpOpen(false);
      setExtraSession(false);
      // Show Welcome only for brand-new profiles with no reviews / placement yet
      const isBrandNew =
        profile.review_count === 0 && !profile.placement_complete;
      setWelcomeDismissed(!isBrandNew);
      setPendingPriorGuess(undefined);
      setLastPriorGuess(undefined);
      setNextCard(null);
      setCardImages([]);
      setIsFlipped(false);
      currentCardIdRef.current = null;
      await loadNextCard(false);
    },
    [loadNextCard]
  );

  const bootstrapProfiles = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchProfiles();
      setProfiles(res.profiles);
      setProfilesReady(true);
      if (res.profiles.length === 1) {
        await activateProfile(res.profiles[0]);
      } else {
        setShowingProfilePicker(true);
        setLoading(false);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not reach VerbaDiei backend"
      );
      setLoading(false);
    }
  }, [activateProfile]);

  useEffect(() => {
    void bootstrapProfiles();
    return () => {
      if (imageTimerRef.current !== null) {
        window.clearTimeout(imageTimerRef.current);
      }
      imageAbortRef.current?.abort();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, [bootstrapProfiles]);

  const refreshProfilesList = useCallback(async (preferredId?: string) => {
    try {
      const res = await fetchProfiles();
      setProfiles(res.profiles);
      setActiveProfile((prev) => {
        const targetId = preferredId ?? prev?.profile_id;
        if (!targetId) return prev;
        return res.profiles.find((p) => p.profile_id === targetId) ?? prev;
      });
    } catch {
      // Non-fatal background metadata refresh
    }
  }, []);

  const handleOpenProfileSwitcher = useCallback(async () => {
    setDrawer("none");
    setHelpOpen(false);
    setIsFlipped(false);
    setCardImages([]);
    try {
      const res = await fetchProfiles();
      setProfiles(res.profiles);
    } catch {
      // keep existing list
    }
    setShowingProfilePicker(true);
  }, []);

  const handleProfileCreatedFromPicker = useCallback(
    async (created: ProfileOut) => {
      await refreshProfilesList(created.profile_id);
      await activateProfile(created);
    },
    [refreshProfilesList, activateProfile]
  );

  const handleProfilesChanged = useCallback(
    (updatedList: ProfileOut[], nextActiveId?: string) => {
      setProfiles(updatedList);
      if (nextActiveId) {
        const match = updatedList.find((p) => p.profile_id === nextActiveId);
        if (match) {
          setActiveProfile(match);
        }
      }
    },
    []
  );

  const handleGradeCard = useCallback(
    async (rating: Rating) => {
      if (
        !nextCard ||
        nextCard.status !== "card" ||
        !nextCard.card ||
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

  const handleResetSession = useCallback(
    (skipWelcome: boolean) => {
      setExtraSession(false);
      setWelcomeDismissed(skipWelcome);
      setPendingPriorGuess(undefined);
      setLastPriorGuess(undefined);
      currentCardIdRef.current = null;
      void refreshProfilesList();
      void loadNextCard(false);
    },
    [loadNextCard, refreshProfilesList]
  );

  const handleQueueChanged = useCallback(() => {
    void loadNextCard(extraSession, { keepFlipIfSame: true });
  }, [extraSession, loadNextCard]);

  const handleSetPlacementPrior = useCallback(
    async (thetaGuess: number | null) => {
      if (submitting) return;
      setSubmitting(true);
      try {
        await submitPlacementPrior(thetaGuess);
        // Wait for the first calibration card to arrive BEFORE clearing pendingPriorGuess
        // so PlacementTutorial stays on "Starting…" and never flashes OnboardingSlider
        await loadNextCard(false);
        setPendingPriorGuess(undefined);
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
      notify("Daily study started");
      void loadNextCard(false);
    },
    [loadNextCard, notify]
  );

  const showPriorOnboarding = Boolean(
    !showingProfilePicker &&
      nextCard?.context === "placement" &&
      nextCard.placement_progress?.needs_prior_setup
  );
  const showWelcome =
    showPriorOnboarding && !welcomeDismissed && pendingPriorGuess === undefined;
  const showPlacementTutorial =
    showPriorOnboarding && pendingPriorGuess !== undefined;
  const showPostPlacementSetup = Boolean(
    !showingProfilePicker &&
      !showPriorOnboarding &&
      nextCard?.needs_post_placement_setup
  );
  const inOnboardingFlow =
    showingProfilePicker || showPriorOnboarding || showPostPlacementSetup;

  // Global keyboard shortcuts (Space/Enter flip, Z undo, Y redo, I import, , settings, ? help, Esc close)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const canUndoNow = Boolean(nextCard?.can_undo) && !inOnboardingFlow;
      const canRedoNow = Boolean(nextCard?.can_redo) && !inOnboardingFlow;

      if (e.key === "Escape") {
        if (helpOpen) {
          e.preventDefault();
          setHelpOpen(false);
          return;
        }
        if (drawer !== "none") {
          e.preventDefault();
          setDrawer("none");
          return;
        }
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

      if (showingProfilePicker) return;

      if (e.key === "?") {
        e.preventDefault();
        setDrawer("none");
        setHelpOpen((prev) => !prev);
        return;
      }

      if (helpOpen) return;

      // Do not fire drawer/study shortcuts while in guided setup screens
      if (showWelcome || showPlacementTutorial || showPostPlacementSetup) {
        return;
      }

      if (e.key === ",") {
        e.preventDefault();
        setHelpOpen(false);
        setDrawer((prev) => (prev === "settings" ? "none" : "settings"));
        return;
      }

      if (e.key === "i" || e.key === "I") {
        e.preventDefault();
        setHelpOpen(false);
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
    helpOpen,
    isFlipped,
    loading,
    submitting,
    inOnboardingFlow,
    showingProfilePicker,
    showWelcome,
    showPlacementTutorial,
    showPostPlacementSetup,
    nextCard?.status,
    nextCard?.can_undo,
    nextCard?.can_redo,
    handleUndo,
    handleRedo,
  ]);

  const cardInteractionDisabled = submitting || drawer !== "none" || helpOpen;
  const showStageCollage = Boolean(
    !showingProfilePicker &&
      !inOnboardingFlow &&
      isFlipped &&
      nextCard?.status === "card" &&
      nextCard.card &&
      cardImages.length > 0
  );

  // Top-center session phase & progress HUD (distinct Calibration vs. Study)
  const sessionHud = (() => {
    if (
      !nextCard ||
      nextCard.status === "done_for_today" ||
      inOnboardingFlow
    ) {
      return null;
    }

    if (nextCard.context === "placement" && nextCard.placement_progress) {
      const pp = nextCard.placement_progress;
      const pct = Math.round(
        Math.max(0, Math.min(1, pp.progress_fraction)) * 100
      );
      return (
        <div
          className="session-hud is-calibration"
          aria-live="polite"
          title={`Calibration: ${pp.items_seen} answered, ~${pp.estimated_remaining} remaining (${pct}%)`}
        >
          <div className="session-hud-row">
            <span className="session-phase-dot is-calibration" aria-hidden="true" />
            <span className="session-hud-phase">Calibrating</span>
            <span className="session-hud-dot" aria-hidden="true">
              ·
            </span>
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
      let phaseLabel = "Study";
      let metricLabel = "";
      let detail = "";
      if (sp.extra_session) {
        phaseLabel = "Extra";
        metricLabel =
          sp.due_remaining > 0
            ? `${sp.due_remaining} due`
            : `${sp.done_today} done`;
        detail = `Extra study · ${sp.done_today} done today`;
      } else if (sp.budget_mode === "minutes_per_day") {
        const mins = Math.max(1, Math.ceil(sp.minutes_remaining ?? 0));
        metricLabel = `~${mins}m left`;
        detail = `~${sp.cards_remaining ?? 0} cards left · ${sp.done_today} done today`;
      } else if (sp.budget_mode === "total_per_day") {
        metricLabel = `${sp.cards_remaining ?? 0} left · ${sp.done_today}/${sp.budget_target}`;
        detail = `${sp.due_remaining} due · ${sp.new_remaining ?? 0} new`;
      } else {
        const due = sp.due_remaining;
        const nw = sp.new_remaining ?? 0;
        if (due > 0 && nw > 0) {
          metricLabel = `${due} due · ${nw} new`;
        } else if (due > 0) {
          metricLabel = `${due} due`;
        } else {
          metricLabel = `${nw} new`;
        }
        detail = `${sp.done_today} done today (${sp.new_done_today}/${sp.budget_target} new)`;
      }
      return (
        <div
          className="session-hud is-study"
          aria-live="polite"
          title={detail}
        >
          <div className="session-hud-row">
            <span className="session-phase-dot is-study" aria-hidden="true" />
            <span className="session-hud-phase">{phaseLabel}</span>
            <span className="session-hud-dot" aria-hidden="true">
              ·
            </span>
            <span className="session-hud-value">{metricLabel}</span>
          </div>
        </div>
      );
    }

    return null;
  })();

  return (
    <main className="app-stage">
      {/* Flip-only pre-blurred ambient stage collage behind the flashcard */}
      <StageBackgroundCollage
        cardKey={`${nextCard?.card?.card_id ?? "none"}:${cardInstanceKey}`}
        imageUrls={showStageCollage ? cardImages : []}
        visible={showStageCollage}
      />

      {/* Top 3-column chrome bar: left actions, center phase HUD, right drawers & help */}
      {!showingProfilePicker && profilesReady && (
        <nav className="corner-bar" aria-label="Controls">
          <div className="corner-group corner-left">
            {profiles.length > 1 && activeProfile && (
              <button
                type="button"
                className="profile-corner-pill"
                aria-label={`Switch profile (active: ${activeProfile.name})`}
                title="Switch profile"
                onClick={() => void handleOpenProfileSwitcher()}
              >
                <UserIcon />
                <span>{activeProfile.name}</span>
              </button>
            )}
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

          <div className="corner-center">{sessionHud}</div>

          <div className="corner-group corner-right">
            <button
              type="button"
              className="icon-btn tooltip-right"
              aria-label="Import book, PDF, or domain"
              data-tooltip="Import (I)"
              onClick={() => {
                setHelpOpen(false);
                setDrawer((prev) => (prev === "import" ? "none" : "import"));
              }}
            >
              <BookImportIcon />
            </button>
            <button
              type="button"
              className="icon-btn tooltip-right"
              aria-label="Settings"
              data-tooltip="Settings (,)"
              onClick={() => {
                setHelpOpen(false);
                setDrawer((prev) =>
                  prev === "settings" ? "none" : "settings"
                );
              }}
            >
              <SettingsIcon />
            </button>
            <button
              type="button"
              className="icon-btn tooltip-right"
              aria-label="Help and shortcuts"
              data-tooltip="Help (?)"
              onClick={() => {
                setDrawer("none");
                setHelpOpen((prev) => !prev);
              }}
            >
              <HelpIcon />
            </button>
          </div>
        </nav>
      )}

      {/* Main Stage Surface */}
      {showingProfilePicker ? (
        <ProfileSelector
          profiles={profiles}
          onSelect={(prof) => void activateProfile(prof)}
          onProfileCreated={(prof) => void handleProfileCreatedFromPicker(prof)}
          onNotify={notify}
        />
      ) : loading && !nextCard ? (
        <div className="calm-center" aria-live="polite" aria-label="Loading">
          <div className="loading-dot" />
        </div>
      ) : error && !nextCard ? (
        <div className="calm-center">
          <p className="error-text">{error}</p>
          <button
            type="button"
            className="subtle-btn"
            onClick={() =>
              profilesReady
                ? void loadNextCard(extraSession)
                : void bootstrapProfiles()
            }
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
          disabled={drawer !== "none" || helpOpen}
          onBegin={() => void handleSetPlacementPrior(pendingPriorGuess)}
          onBack={() => setPendingPriorGuess(undefined)}
        />
      ) : showWelcome ? (
        <WelcomeCard
          disabled={drawer !== "none" || helpOpen}
          onStart={() => setWelcomeDismissed(true)}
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
          key={`pseudo:${nextCard.lure_id}:${cardInstanceKey}`}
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
          key={`card:${nextCard.card.card_id}:${cardInstanceKey}`}
          instanceKey={cardInstanceKey}
          resetSignal={gradeResetSignal}
          card={nextCard.card}
          front={nextCard.front}
          gradingMode={nextCard.grading_mode}
          intervalPreviews={nextCard.interval_previews}
          isPlacement={nextCard.context === "placement"}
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

      {/* Drawers & Modals */}
      <SettingsDrawer
        open={drawer === "settings"}
        profiles={profiles}
        activeProfile={activeProfile}
        onClose={() => setDrawer("none")}
        onSettingsChanged={handleSettingsChanged}
        onPlacementReset={() => handleResetSession(true)}
        onBackupRestored={() => handleResetSession(true)}
        onDataCleared={() => handleResetSession(false)}
        onSelectProfile={(prof) => void activateProfile(prof)}
        onOpenProfileSwitcher={() => void handleOpenProfileSwitcher()}
        onProfilesChanged={handleProfilesChanged}
        onNotify={notify}
      />

      <ImportDrawer
        open={drawer === "import"}
        onClose={() => setDrawer("none")}
        onQueueChanged={handleQueueChanged}
        onNotify={notify}
      />

      <HelpModal open={helpOpen} onClose={() => setHelpOpen(false)} />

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
