import { useEffect, useState } from "react";
import {
  fetchLevelProfile,
  fetchSettings,
  updateSettings,
} from "../api/client";
import type {
  BudgetMode,
  GradingMode,
  SettingsOut,
  TechnicalDomainOptionOut,
  UserLevelProfileOut,
} from "../types/api";

interface PostPlacementSetupProps {
  onComplete: (updated: SettingsOut) => void;
  onNotify: (message: string, isError?: boolean) => void;
}

const BUDGET_OPTIONS: { value: BudgetMode; label: string; unit: string }[] = [
  { value: "new_per_day", label: "New / day", unit: "new words" },
  { value: "total_per_day", label: "Total / day", unit: "cards" },
  { value: "minutes_per_day", label: "Minutes / day", unit: "minutes" },
];

const GRADING_OPTIONS: { value: GradingMode; label: string; desc: string }[] = [
  { value: "2btn", label: "2-button", desc: "← Again · → Good" },
  { value: "3btn", label: "3-button", desc: "← Again · → Good · ↑ Easy" },
  {
    value: "4btn",
    label: "4-button",
    desc: "← Again · ↓ Hard · → Good · ↑ Easy",
  },
];

export function PostPlacementSetup({
  onComplete,
  onNotify,
}: PostPlacementSetupProps) {
  const [step, setStep] = useState<1 | 2>(1);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [level, setLevel] = useState<UserLevelProfileOut | null>(null);

  const [budgetMode, setBudgetMode] = useState<BudgetMode>("new_per_day");
  const [targetInput, setTargetInput] = useState<string>("10");
  const [gradingMode, setGradingMode] = useState<GradingMode>("2btn");
  const [availableDomains, setAvailableDomains] = useState<
    TechnicalDomainOptionOut[]
  >([]);
  const [selectedDomains, setSelectedDomains] = useState<string[]>([]);
  const [domainsOpen, setDomainsOpen] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.allSettled([fetchLevelProfile(), fetchSettings()])
      .then(([levelRes, settingsRes]) => {
        if (!active) return;

        let resolvedLevel: UserLevelProfileOut | null = null;
        if (levelRes.status === "fulfilled") {
          resolvedLevel = levelRes.value;
        }

        if (settingsRes.status === "fulfilled") {
          const s = settingsRes.value;
          setBudgetMode(s.budget_mode);
          setTargetInput(String(s.budget_target));
          setGradingMode(s.grading_mode);
          setAvailableDomains(s.available_technical_domains ?? []);
          setSelectedDomains(s.allowed_technical_domains ?? []);
          if (!resolvedLevel && s.level_profile) {
            resolvedLevel = s.level_profile;
          }
        }

        setLevel(resolvedLevel);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const toggleDomain = (domainId: string) => {
    setSelectedDomains((prev) =>
      prev.includes(domainId)
        ? prev.filter((id) => id !== domainId)
        : [...prev, domainId]
    );
  };

  const handleStartStudying = async () => {
    if (saving) return;
    const parsedTarget = Number.parseInt(targetInput, 10);
    const budgetTarget =
      Number.isFinite(parsedTarget) && parsedTarget >= 1
        ? Math.min(500, parsedTarget)
        : 10;

    setSaving(true);
    try {
      const updated = await updateSettings({
        budget_mode: budgetMode,
        budget_target: budgetTarget,
        grading_mode: gradingMode,
        allowed_technical_domains: selectedDomains,
        post_placement_setup_done: true,
      });
      onComplete(updated);
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Could not save study preferences",
        true
      );
      setSaving(false);
    }
  };

  const activeBudgetMeta = BUDGET_OPTIONS.find((b) => b.value === budgetMode);
  const activeGradingMeta = GRADING_OPTIONS.find(
    (g) => g.value === gradingMode
  );

  if (loading) {
    return (
      <div
        className="calm-center"
        aria-live="polite"
        aria-label="Loading calibration results"
      >
        <div className="loading-dot" />
      </div>
    );
  }

  if (step === 1) {
    return (
      <section
        key="setup-step-1"
        className="setup-card setup-card-reveal card-enter"
        aria-label="Calibration complete"
      >
        <div className="setup-section setup-reveal">
          <span className="setup-complete-pill">Calibration complete</span>
          {level ? (
            <>
              <div className="level-badge-row">
                <span className="tier-pill">{level.tier_short}</span>
                <h1 className="setup-level-title">{level.tier_title}</h1>
              </div>
              <div className="setup-vocab-stat">
                <span className="setup-vocab-num">
                  ~{level.estimated_vocab_size.toLocaleString()}
                </span>
                <span className="setup-vocab-unit">estimated words</span>
              </div>
              <p className="setup-comparison">{level.comparison_headline}</p>
              {level.tier_certs && (
                <p className="setup-certs">{level.tier_certs}</p>
              )}
            </>
          ) : (
            <h1 className="setup-level-title">Your frontier is calibrated</h1>
          )}
        </div>

        <div className="setup-footer">
          <button
            type="button"
            className="primary-btn setup-cta"
            onClick={() => setStep(2)}
          >
            Continue
          </button>
        </div>
      </section>
    );
  }

  return (
    <section
      key="setup-step-2"
      className="setup-card card-enter"
      aria-label="Set up daily study"
    >
      <div className="setup-section">
        <h1 className="setup-level-title">Set up daily study</h1>
        <ul className="setup-bullets">
          <li>
            <strong>Spaced repetition</strong> — Missed words return soon;
            remembered words stretch to weeks and months.
          </li>
          <li>
            <strong>Adaptive frontier</strong> — New words are picked right at
            the edge of your vocabulary.
          </li>
          <li>
            <strong>Study what you read</strong> — Import any PDF, EPUB, or
            topic anytime from the top-right drawer.
          </li>
        </ul>
      </div>

      <div className="setup-divider" />

      <div className="setup-section setup-controls">
        <div className="field-group">
          <span className="field-label">Daily budget</span>
          <div
            className="segmented"
            role="radiogroup"
            aria-label="Daily budget mode"
          >
            {BUDGET_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`segmented-btn ${budgetMode === opt.value ? "is-active" : ""}`}
                disabled={saving}
                onClick={() => setBudgetMode(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <div className="number-row">
            <input
              type="number"
              min={1}
              max={500}
              className="text-input narrow"
              value={targetInput}
              disabled={saving}
              aria-label="Daily budget target"
              onChange={(e) => setTargetInput(e.target.value)}
              onBlur={() => {
                const parsed = Number.parseInt(targetInput, 10);
                if (!Number.isFinite(parsed) || parsed < 1) {
                  setTargetInput("10");
                }
              }}
            />
            <span className="field-hint">
              {activeBudgetMeta?.unit ?? "per day"}
            </span>
          </div>
        </div>

        <div className="field-group">
          <span className="field-label">Grading style</span>
          <div
            className="segmented"
            role="radiogroup"
            aria-label="Grading style"
          >
            {GRADING_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`segmented-btn ${gradingMode === opt.value ? "is-active" : ""}`}
                disabled={saving}
                onClick={() => setGradingMode(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>
          {activeGradingMeta && (
            <p className="field-hint">{activeGradingMeta.desc}</p>
          )}
        </div>

        {availableDomains.length > 0 && (
          <div className="setup-domains-box">
            <button
              type="button"
              className="setup-domains-toggle"
              aria-expanded={domainsOpen}
              disabled={saving}
              onClick={() => setDomainsOpen((prev) => !prev)}
            >
              <span className="setup-domains-toggle-left">
                <span className="field-label">
                  Technical &amp; Specialized Domains
                </span>
                <span className="setup-domains-summary">
                  {selectedDomains.length === 0
                    ? "General English only"
                    : `${selectedDomains.length} included`}
                </span>
              </span>
              <span
                className={`setup-chevron ${domainsOpen ? "is-open" : ""}`}
                aria-hidden="true"
              >
                ▾
              </span>
            </button>

            {domainsOpen && (
              <div className="setup-domains-body">
                <p className="field-hint">
                  Optionally include specialized vocabulary in your general
                  study queue.
                </p>
                <div className="domain-checklist compact">
                  {availableDomains.map((dom) => {
                    const checked = selectedDomains.includes(dom.id);
                    return (
                      <label
                        key={dom.id}
                        className={`domain-option ${checked ? "is-checked" : ""}`}
                        title={dom.description}
                      >
                        <input
                          type="checkbox"
                          className="domain-checkbox"
                          checked={checked}
                          disabled={saving}
                          onChange={() => toggleDomain(dom.id)}
                        />
                        <span className="domain-option-main">
                          <span className="domain-option-top">
                            <span className="domain-option-label">
                              {dom.label}
                            </span>
                            <span className="domain-option-count">
                              {dom.card_count.toLocaleString()}
                            </span>
                          </span>
                          {dom.description && (
                            <span className="domain-option-desc">
                              {dom.description}
                            </span>
                          )}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="setup-footer setup-footer-stack">
        <button
          type="button"
          className="primary-btn setup-cta"
          disabled={saving}
          onClick={() => void handleStartStudying()}
        >
          {saving ? "Starting…" : "Start studying"}
        </button>
        <button
          type="button"
          className="ghost-link-btn"
          disabled={saving}
          onClick={() => setStep(1)}
        >
          Back
        </button>
      </div>
    </section>
  );
}
