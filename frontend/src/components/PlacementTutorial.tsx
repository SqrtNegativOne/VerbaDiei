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
      <h1 className="onboarding-title">How calibration works</h1>

      <ol className="tutorial-list">
        <li className="tutorial-step">
          <span className="tutorial-step-num" aria-hidden="true">
            1
          </span>
          <p className="tutorial-step-text">
            <strong>
              Tap or press <kbd className="kbd-chip">Space</kbd>
            </strong>{" "}
            to flip each word.
          </p>
        </li>
        <li className="tutorial-step">
          <span className="tutorial-step-num" aria-hidden="true">
            2
          </span>
          <p className="tutorial-step-text">
            <strong>Be honest</strong> — pick <strong>Knew it</strong> or{" "}
            <strong>No idea</strong> (guessing skews your level).
          </p>
        </li>
        <li className="tutorial-step">
          <span className="tutorial-step-num" aria-hidden="true">
            3
          </span>
          <p className="tutorial-step-text">
            <strong>Watch for fake words</strong> — a few made-up words are
            mixed in to check guessing.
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
