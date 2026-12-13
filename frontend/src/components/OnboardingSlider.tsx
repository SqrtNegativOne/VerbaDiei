import { useEffect, useMemo, useState } from "react";
import { fetchPriorSamples } from "../api/client";
import type { PriorSampleBandOut } from "../types/api";

interface OnboardingSliderProps {
  submitting: boolean;
  onStart: (thetaGuess: number | null) => void;
}

interface Landmark {
  theta: number;
  short: string;
  full: string;
}

const SLIDER_MIN = -2.3;
const SLIDER_MAX = 0.5;

const LANDMARKS: Landmark[] = [
  { theta: -2.2, short: "A1–A2", full: "Elementary (A1–A2 · KET)" },
  { theta: -1.75, short: "B1", full: "Intermediate (B1 · PET)" },
  { theta: -1.35, short: "B2", full: "Upper-Intermediate (B2 · FCE)" },
  { theta: -0.9, short: "C1", full: "Advanced (C1 · CAE)" },
  { theta: -0.45, short: "Native", full: "Everyday Native / C2" },
  { theta: 0.0, short: "Well-read", full: "Well-read / Academic" },
  { theta: 0.4, short: "Word nerd", full: "Avid Reader / Rare Vocab" },
];

function describePosition(theta: number): string {
  // Close to a landmark -> "Around <landmark>"
  let closest = LANDMARKS[0];
  let bestDist = Math.abs(theta - closest.theta);
  for (const lm of LANDMARKS) {
    const d = Math.abs(theta - lm.theta);
    if (d < bestDist) {
      bestDist = d;
      closest = lm;
    }
  }
  if (bestDist <= 0.08) {
    return closest.full;
  }

  // Strictly below first or above last landmark
  if (theta < LANDMARKS[0].theta) {
    return `Below ${LANDMARKS[0].short}`;
  }
  if (theta > LANDMARKS[LANDMARKS.length - 1].theta) {
    return `Beyond ${LANDMARKS[LANDMARKS.length - 1].short}`;
  }

  // Strictly between two landmarks
  for (let i = 0; i < LANDMARKS.length - 1; i++) {
    const left = LANDMARKS[i];
    const right = LANDMARKS[i + 1];
    if (theta >= left.theta && theta <= right.theta) {
      return `Between ${left.short} and ${right.short}`;
    }
  }
  return closest.full;
}

function toPercent(theta: number): number {
  return ((theta - SLIDER_MIN) / (SLIDER_MAX - SLIDER_MIN)) * 100;
}

export function OnboardingSlider({ submitting, onStart }: OnboardingSliderProps) {
  const [theta, setTheta] = useState<number>(-0.55);
  const [bands, setBands] = useState<PriorSampleBandOut[]>([]);

  useEffect(() => {
    let active = true;
    fetchPriorSamples()
      .then((res) => {
        if (active) setBands(res.bands);
      })
      .catch(() => {
        // Optional preview — slider still works smoothly without sample words
      });
    return () => {
      active = false;
    };
  }, []);

  const previewWords = useMemo(() => {
    if (bands.length === 0) return [];
    let nearest = bands[0];
    let best = Math.abs(theta - nearest.theta);
    for (const band of bands) {
      const dist = Math.abs(theta - band.theta);
      if (dist < best) {
        best = dist;
        nearest = band;
      }
    }
    return nearest.words;
  }, [bands, theta]);

  const positionLabel = useMemo(() => describePosition(theta), [theta]);
  const fillPct = Math.max(0, Math.min(100, toPercent(theta)));

  return (
    <section
      className="onboarding-card card-enter"
      aria-label="Initial English level estimate"
    >
      <p className="onboarding-eyebrow">Quick Calibration</p>
      <h1 className="onboarding-title">Where would you place your English?</h1>
      <p className="onboarding-sub">
        Drag anywhere along the scale — including between landmarks. We&apos;ll
        test from there and adapt quickly if your actual level is higher or lower.
      </p>

      <div className="onboarding-readout">{positionLabel}</div>

      <div className="level-slider-wrap">
        <input
          type="range"
          className="level-slider"
          aria-label="Estimated English vocabulary level"
          min={SLIDER_MIN}
          max={SLIDER_MAX}
          step={0.01}
          value={theta}
          disabled={submitting}
          style={{
            background: `linear-gradient(to right, var(--accent-gold) 0%, var(--accent-gold) ${fillPct}%, rgba(255,245,228,0.12) ${fillPct}%, rgba(255,245,228,0.12) 100%)`,
          }}
          onChange={(e) => setTheta(parseFloat(e.target.value))}
        />

        <div className="slider-landmarks" aria-hidden="false">
          {LANDMARKS.map((lm) => {
            const pct = toPercent(lm.theta);
            const isNear = Math.abs(theta - lm.theta) <= 0.14;
            return (
              <button
                key={lm.short}
                type="button"
                className={`slider-landmark ${isNear ? "is-active" : ""}`}
                style={{ left: `${pct}%` }}
                disabled={submitting}
                title={lm.full}
                onClick={() => setTheta(lm.theta)}
              >
                <span className="slider-tick" />
                <span className="slider-landmark-label">{lm.short}</span>
              </button>
            );
          })}
        </div>
      </div>

      {previewWords.length > 0 && (
        <div className="sample-words-box">
          <span className="sample-words-caption">
            Words around your ~50% frontier here
          </span>
          <div className="sample-words-list">
            {previewWords.map((w) => (
              <span key={w} className="sample-word-chip">
                {w}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="onboarding-actions">
        <button
          type="button"
          className="primary-btn"
          disabled={submitting}
          onClick={() => onStart(Number(theta.toFixed(2)))}
        >
          {submitting ? "Starting…" : "Start calibration"}
        </button>
        <button
          type="button"
          className="ghost-link-btn"
          disabled={submitting}
          onClick={() => onStart(null)}
        >
          Skip — let the test figure it out
        </button>
      </div>
    </section>
  );
}
