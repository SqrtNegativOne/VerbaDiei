import { useEffect } from "react";
import { CloseIcon } from "./Icons";

interface HelpModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS: { keys: string[]; desc: string }[] = [
  { keys: ["Space", "Enter"], desc: "Flip card" },
  { keys: ["←", "1", "J"], desc: "No idea / Again" },
  { keys: ["↓", "2", "K"], desc: "Hard (4-button study)" },
  { keys: ["→", "3", "L"], desc: "Knew it / Good" },
  { keys: ["↑", "4", ";"], desc: "Easy (3/4-button study)" },
  { keys: ["Z", "Y"], desc: "Undo / Redo last swipe" },
  { keys: ["I"], desc: "Import PDF, EPUB, or topic" },
  { keys: [","], desc: "Settings" },
  { keys: ["?"], desc: "Open or close help" },
];

export function HelpModal({ open, onClose }: HelpModalProps) {
  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown, true);
    return () => window.removeEventListener("keydown", handleKeyDown, true);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="help-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="help-modal">
        <header className="help-modal-header">
          <h2 id="help-modal-title" className="help-modal-title">
            How VerbaDiei works
          </h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close help"
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </header>

        <div className="help-modal-body">
          <section className="help-section">
            <h3 className="help-section-heading">Calibration vs. Daily Study</h3>
            <p className="help-text">
              <strong>Calibration</strong> pinpoints your vocabulary frontier
              using quick <em>Knew it</em> / <em>No idea</em> checks, plus a few
              made-up words to account for guessing. Once complete,{" "}
              <strong>Daily Study</strong> introduces new words right at your
              edge and schedules reviews automatically.
            </p>
          </section>

          <section className="help-section">
            <h3 className="help-section-heading">
              Spaced repetition &amp; inline definitions
            </h3>
            <p className="help-text">
              VerbaDiei uses <strong>FSRS</strong> spaced repetition: missed
              words return soon while remembered words stretch to days, weeks,
              and months. On any flipped card, <strong>hover or tap any word</strong>{" "}
              inside a definition or example to look it up instantly (rarer words
              carry a subtle dotted underline).
            </p>
          </section>

          <section className="help-section">
            <h3 className="help-section-heading">Swipes &amp; keyboard shortcuts</h3>
            <p className="help-text help-swipe-note">
              After flipping a card, drag it left/right (or up/down in 3- or
              4-button study mode), click a button below, or use the keyboard:
            </p>
            <div className="shortcut-list" role="list">
              {SHORTCUTS.map((row) => (
                <div key={row.desc} className="shortcut-row" role="listitem">
                  <span className="shortcut-keys">
                    {row.keys.map((k) => (
                      <kbd key={k} className="kbd-chip">
                        {k}
                      </kbd>
                    ))}
                  </span>
                  <span className="shortcut-desc">{row.desc}</span>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
