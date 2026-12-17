import { useEffect } from "react";

interface WelcomeCardProps {
  disabled?: boolean;
  onStart: () => void;
}

export function WelcomeCard({ disabled = false, onStart }: WelcomeCardProps) {
  useEffect(() => {
    if (disabled) return;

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
      onStart();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [disabled, onStart]);

  return (
    <section
      className="welcome-card card-enter"
      aria-label="Welcome to VerbaDiei"
    >
      <h1 className="welcome-wordmark">VerbaDiei</h1>
      <div className="welcome-rule" aria-hidden="true" />
      <p className="welcome-pitch">
        Expand your English right at the edge of what you know. A quick
        calibration maps your vocabulary, then daily spaced repetition grows it
        at your pace.
      </p>
      <div className="onboarding-actions">
        <button
          type="button"
          className="primary-btn welcome-cta"
          onClick={onStart}
        >
          Get started
        </button>
      </div>
    </section>
  );
}
