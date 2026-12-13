import { useEffect, useRef, useState, type ChangeEvent } from "react";
import {
  exportUserData,
  fetchSettings,
  importUserData,
  retakePlacement,
  updateSettings,
} from "../api/client";
import type {
  BudgetMode,
  GradingMode,
  SettingsOut,
  SettingsPatchRequest,
} from "../types/api";
import { CloseIcon, DownloadIcon, RefreshIcon, UploadIcon } from "./Icons";

interface SettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  onSettingsChanged: (settings: SettingsOut) => void;
  onPlacementReset: () => void;
  onBackupRestored: () => void;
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

export function SettingsDrawer({
  open,
  onClose,
  onSettingsChanged,
  onPlacementReset,
  onBackupRestored,
  onNotify,
}: SettingsDrawerProps) {
  const [settings, setSettings] = useState<SettingsOut | null>(null);
  const [targetInput, setTargetInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [confirmRetake, setConfirmRetake] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) {
      setConfirmRetake(false);
      return;
    }
    let cancelled = false;
    setLoading(true);
    fetchSettings()
      .then((data) => {
        if (cancelled) return;
        setSettings(data);
        setTargetInput(String(data.budget_target));
      })
      .catch((err) => {
        if (!cancelled) {
          onNotify(err instanceof Error ? err.message : "Failed to load settings", true);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, onNotify]);

  if (!open) return null;

  const applyPatch = async (patch: SettingsPatchRequest) => {
    if (!settings) return;
    const optimistic = { ...settings, ...patch };
    setSettings(optimistic);
    try {
      const saved = await updateSettings(patch);
      setSettings(saved);
      setTargetInput(String(saved.budget_target));
      onSettingsChanged(saved);
    } catch (err) {
      setSettings(settings);
      setTargetInput(String(settings.budget_target));
      onNotify(
        err instanceof Error ? err.message : "Could not save setting",
        true
      );
    }
  };

  const handleTargetBlur = () => {
    if (!settings) return;
    const parsed = Number.parseInt(targetInput, 10);
    if (!Number.isFinite(parsed) || parsed < 1) {
      setTargetInput(String(settings.budget_target));
      return;
    }
    if (parsed !== settings.budget_target) {
      void applyPatch({ budget_target: parsed });
    }
  };

  const handleRetakePlacement = async () => {
    setBusyAction("retake");
    try {
      await retakePlacement();
      setConfirmRetake(false);
      onNotify("Placement test restarted");
      onPlacementReset();
      onClose();
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Could not restart placement",
        true
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleExport = async () => {
    setBusyAction("export");
    try {
      const data = await exportUserData();
      const blob = new Blob([JSON.stringify(data, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const dateStr = new Date().toISOString().slice(0, 10);
      a.href = url;
      a.download = `verbadiei-backup-${dateStr}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      onNotify("Backup exported");
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Failed to export backup",
        true
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleImportFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setBusyAction("import");
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      await importUserData(parsed);
      const refreshed = await fetchSettings();
      setSettings(refreshed);
      setTargetInput(String(refreshed.budget_target));
      onNotify("Backup restored");
      onBackupRestored();
      onClose();
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Failed to import backup JSON",
        true
      );
    } finally {
      setBusyAction(null);
    }
  };

  const activeBudgetMeta = BUDGET_OPTIONS.find(
    (b) => b.value === settings?.budget_mode
  );
  const activeGradingMeta = GRADING_OPTIONS.find(
    (g) => g.value === settings?.grading_mode
  );

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Settings"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside className="drawer-panel">
        <div className="drawer-header">
          <h2 className="drawer-title">Settings</h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close settings"
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </div>

        <div className="drawer-body">
          {loading || !settings ? (
            <div className="calm-center">
              <div className="loading-dot" />
            </div>
          ) : (
            <>
              {/* Daily Budget Mode & Target */}
              <div className="field-group">
                <span className="field-label">Daily budget</span>
                <div className="segmented" role="radiogroup" aria-label="Daily budget mode">
                  {BUDGET_OPTIONS.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`segmented-btn ${settings.budget_mode === opt.value ? "is-active" : ""}`}
                      onClick={() => void applyPatch({ budget_mode: opt.value })}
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
                    aria-label="Daily budget target"
                    onChange={(e) => setTargetInput(e.target.value)}
                    onBlur={handleTargetBlur}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") handleTargetBlur();
                    }}
                  />
                  <span className="field-hint">
                    {activeBudgetMeta?.unit ?? "per day"}
                  </span>
                </div>
                {settings.budget_mode === "new_per_day" && (
                  <p className="field-hint">
                    Steady-state daily reviews settle at several times the
                    new-card count.
                  </p>
                )}
              </div>

              {/* Desired Retention */}
              <div className="field-group">
                <div className="field-label-row">
                  <label className="field-label" htmlFor="retention-slider">
                    Desired retention
                  </label>
                  <span className="field-value">
                    {Math.round(settings.desired_retention * 100)}%
                  </span>
                </div>
                <input
                  id="retention-slider"
                  type="range"
                  min={0.7}
                  max={0.97}
                  step={0.01}
                  className="range-slider"
                  value={settings.desired_retention}
                  onChange={(e) => {
                    const val = Number.parseFloat(e.target.value);
                    setSettings({ ...settings, desired_retention: val });
                  }}
                  onMouseUp={(e) => {
                    const val = Number.parseFloat(
                      (e.target as HTMLInputElement).value
                    );
                    void applyPatch({ desired_retention: val });
                  }}
                  onTouchEnd={(e) => {
                    const val = Number.parseFloat(
                      (e.target as HTMLInputElement).value
                    );
                    void applyPatch({ desired_retention: val });
                  }}
                  onKeyUp={(e) => {
                    const val = Number.parseFloat(
                      (e.target as HTMLInputElement).value
                    );
                    void applyPatch({ desired_retention: val });
                  }}
                />
                <p className="field-hint">
                  Higher retention schedules reviews more frequently (default
                  90%).
                </p>
              </div>

              {/* Grading Mode */}
              <div className="field-group">
                <span className="field-label">Grading controls</span>
                <div className="segmented" role="radiogroup" aria-label="Grading mode">
                  {GRADING_OPTIONS.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`segmented-btn ${settings.grading_mode === opt.value ? "is-active" : ""}`}
                      onClick={() => void applyPatch({ grading_mode: opt.value })}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {activeGradingMeta && (
                  <p className="field-hint">{activeGradingMeta.desc}</p>
                )}
              </div>

              {/* Placement Pseudowords Toggle */}
              <div className="field-group">
                <div className="toggle-row">
                  <div>
                    <div className="field-label">Placement pseudowords</div>
                    <p className="field-hint">
                      Mix plausible non-words into placement to calibrate
                      guessing.
                    </p>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.placement_pseudowords}
                    aria-label="Toggle placement pseudowords"
                    className={`toggle-switch ${settings.placement_pseudowords ? "is-on" : ""}`}
                    onClick={() =>
                      void applyPatch({
                        placement_pseudowords: !settings.placement_pseudowords,
                      })
                    }
                  >
                    <span className="toggle-knob" />
                  </button>
                </div>
              </div>

              <div className="drawer-divider" />

              {/* Actions */}
              <div className="field-group">
                <span className="field-label">Data &amp; Placement</span>
                <div className="action-stack">
                  {!confirmRetake ? (
                    <button
                      type="button"
                      className="action-btn"
                      disabled={busyAction !== null}
                      onClick={() => setConfirmRetake(true)}
                    >
                      <span>Retake placement test</span>
                      <RefreshIcon />
                    </button>
                  ) : (
                    <div className="confirm-box">
                      <p className="field-hint">
                        Restart the adaptive placement test to re-estimate your
                        vocabulary frontier? Your FSRS review history stays
                        intact.
                      </p>
                      <div className="confirm-actions">
                        <button
                          type="button"
                          className="action-btn danger"
                          disabled={busyAction !== null}
                          onClick={() => void handleRetakePlacement()}
                        >
                          <span>
                            {busyAction === "retake"
                              ? "Restarting…"
                              : "Confirm retake"}
                          </span>
                        </button>
                        <button
                          type="button"
                          className="action-btn"
                          disabled={busyAction !== null}
                          onClick={() => setConfirmRetake(false)}
                        >
                          <span>Cancel</span>
                        </button>
                      </div>
                    </div>
                  )}

                  <button
                    type="button"
                    className="action-btn"
                    disabled={busyAction !== null}
                    onClick={() => void handleExport()}
                  >
                    <span>
                      {busyAction === "export"
                        ? "Exporting…"
                        : "Export user data (JSON)"}
                    </span>
                    <DownloadIcon />
                  </button>

                  <button
                    type="button"
                    className="action-btn"
                    disabled={busyAction !== null}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <span>
                      {busyAction === "import"
                        ? "Importing…"
                        : "Import user data (JSON)"}
                    </span>
                    <UploadIcon />
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="application/json,.json"
                    style={{ display: "none" }}
                    onChange={(e) => void handleImportFile(e)}
                  />
                </div>
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}
