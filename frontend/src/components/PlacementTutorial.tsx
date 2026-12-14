import { useEffect } from "react";

interface PlacementTutorialProps {
  submitting: boolean;
  disabled?: boolean;
  onBegin: () => void;
  onBack: () => void;
}

export function PlacementTutorial({
  submitting,
  disabled = false,
  onBegin,
  onBack,
}: PlacementTutorialProps) {
  useEffect(() => {
    if (submitting || disabled) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key !== "Enter" && e.key !== " ") return;

      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "BUTTON" ||
          target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable ||
          target.closest(".corner-bar"))
      ) {
        return;
      }

      e.preventDefault();
      onBegin();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [submitting, disabled, onBegin]);

  return (
    <section
      className="tutorial-card card-enter"
      aria-label="Calibration instructions"
    >
      <p className="onboarding-eyebrow">Quick Calibration</p>
      <h1 className="onboarding-title">Three things to know</h1>

      <ol className="tutorial-list">
        <li className="tutorial-step">
          <span className="tutorial-step-num" aria-hidden="true">
            1
          </span>
          <p className="tutorial-step-text">
            <strong>Flip first</strong> — Tap the card or press{" "}
            <kbd className="kbd-chip">Space</kbd> to reveal the meaning.
          </p>
        </li>
        <li className="tutorial-step">
          <span className="tutorial-step-num" aria-hidden="true">
            2
          </span>
          <p className="tutorial-step-text">
            <strong>Grade honestly</strong> — Swipe or tap whether you truly
            knew it; no penalty for misses.
          </p>
        </li>
        <li className="tutorial-step">
          <span className="tutorial-step-num" aria-hidden="true">
            3
          </span>
          <p className="tutorial-step-text">
            <strong>Watch for decoys</strong> — A few made-up words are mixed in
            to keep your estimate sharp.
          </p>
        </li>
      </ol>

      <div className="onboarding-actions">
        <button
          type="button"
          className="primary-btn"
          disabled={submitting}
          onClick={onBegin}
        >
          {submitting ? "Starting…" : "Begin calibration"}
        </button>
        <button
          type="button"
          className="ghost-link-btn"
          disabled={submitting}
          onClick={onBack}
        >
          Back
        </button>
      </div>
    </section>
  );
}
