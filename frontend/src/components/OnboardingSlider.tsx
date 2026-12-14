import { useEffect, useMemo, useState } from "react";
import { fetchPriorSamples } from "../api/client";
import type { PriorSampleBandOut } from "../types/api";

interface OnboardingSliderProps {
  submitting: boolean;
  initialGuess?: number | null;
  onStart: (thetaGuess: number | null) => void;
}

interface Landmark {
  pos: number; // Normalized 0..1 position along the visual slider
  theta: number; // Empirically calibrated Ghent difficulty frontier (-prevalence_z)
  short: string;
  full: string;
  certs: string;
}

const LANDMARKS: Landmark[] = [
  {
    pos: 0.0,
    theta: -2.5,
    short: "A1–A2",
    full: "Elementary (CEFR A1–A2)",
    certs: "Cambridge KET · IELTS < 4.5 · TOEFL < 42",
  },
  {
    pos: 0.14,
    theta: -2.36,
    short: "B1",
    full: "Intermediate (CEFR B1)",
    certs: "Cambridge PET · IELTS 4.5–5.5 · TOEFL 42–71",
  },
  {
    pos: 0.28,
    theta: -2.16,
    short: "B2",
    full: "Upper-Intermediate (CEFR B2)",
    certs: "Cambridge FCE · IELTS 5.5–6.5 · TOEFL 72–94",
  },
  {
    pos: 0.42,
    theta: -1.9,
    short: "C1",
    full: "Advanced (CEFR C1)",
    certs: "Cambridge CAE · IELTS 7.0–8.0 · TOEFL 95–113",
  },
  {
    pos: 0.56,
    theta: -1.55,
    short: "C2",
    full: "Proficient (CEFR C2)",
    certs: "Cambridge CPE · IELTS 8.5–9.0 · TOEFL 114+",
  },
  {
    pos: 0.71,
    theta: -1.1,
    short: "Native",
    full: "Everyday Native",
    certs: "General adult native · ~25k–30k words",
  },
  {
    pos: 0.86,
    theta: -0.5,
    short: "Well-read",
    full: "Well-read / Academic",
    certs: "University · SAT / GRE Verbal · ~35k–42k words",
  },
  {
    pos: 1.0,
    theta: 0.25,
    short: "Word nerd",
    full: "Avid Reader / Literary",
    certs: "Rare, technical & literary vocabulary · 45k+ words",
  },
];

function posToTheta(pos: number): number {
  const clamped = Math.max(0, Math.min(1, pos));
  for (let i = 0; i < LANDMARKS.length - 1; i++) {
    const a = LANDMARKS[i];
    const b = LANDMARKS[i + 1];
    if (clamped >= a.pos && clamped <= b.pos) {
      const t = (clamped - a.pos) / Math.max(b.pos - a.pos, 1e-6);
      return a.theta + t * (b.theta - a.theta);
    }
  }
  return LANDMARKS[LANDMARKS.length - 1].theta;
}

function describePosition(pos: number): { title: string; certs: string } {
  let closest = LANDMARKS[0];
  let bestDist = Math.abs(pos - closest.pos);
  for (const lm of LANDMARKS) {
    const d = Math.abs(pos - lm.pos);
    if (d < bestDist) {
      bestDist = d;
      closest = lm;
    }
  }
  if (bestDist <= 0.032) {
    return { title: closest.full, certs: closest.certs };
  }

  for (let i = 0; i < LANDMARKS.length - 1; i++) {
    const left = LANDMARKS[i];
    const right = LANDMARKS[i + 1];
    if (pos >= left.pos && pos <= right.pos) {
      return {
        title: `Between ${left.short} and ${right.short}`,
        certs: `${left.certs}  ↔  ${right.certs}`,
      };
    }
  }
  return { title: closest.full, certs: closest.certs };
}

function thetaToPos(theta: number): number {
  if (theta <= LANDMARKS[0].theta) return LANDMARKS[0].pos;
  for (let i = 0; i < LANDMARKS.length - 1; i++) {
    const a = LANDMARKS[i];
    const b = LANDMARKS[i + 1];
    if (theta >= a.theta && theta <= b.theta) {
      const t = (theta - a.theta) / Math.max(b.theta - a.theta, 1e-6);
      return a.pos + t * (b.pos - a.pos);
    }
  }
  return LANDMARKS[LANDMARKS.length - 1].pos;
}

export function OnboardingSlider({
  submitting,
  initialGuess,
  onStart,
}: OnboardingSliderProps) {
  // Default around C2 / Native boundary, or restore prior selection when returning
  const [sliderPos, setSliderPos] = useState<number>(() =>
    typeof initialGuess === "number" ? thetaToPos(initialGuess) : 0.64
  );
  const [bands, setBands] = useState<PriorSampleBandOut[]>([]);

  useEffect(() => {
    let active = true;
    fetchPriorSamples()
      .then((res) => {
        if (active) setBands(res.bands);
      })
      .catch(() => {
        // Slider still works smoothly without sample words
      });
    return () => {
      active = false;
    };
  }, []);

  const theta = useMemo(() => posToTheta(sliderPos), [sliderPos]);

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

  const { title: positionTitle, certs: positionCerts } = useMemo(
    () => describePosition(sliderPos),
    [sliderPos]
  );
  const fillPct = Math.max(0, Math.min(100, sliderPos * 100));

  return (
    <section
      className="onboarding-card card-enter"
      aria-label="Initial English level estimate"
    >
      <p className="onboarding-eyebrow">Quick Calibration</p>
      <h1 className="onboarding-title">Where would you place your English?</h1>

      <div className="onboarding-readout-block">
        <div className="onboarding-readout">{positionTitle}</div>
        <div className="onboarding-certs">{positionCerts}</div>
      </div>

      <div className="level-slider-wrap">
        <input
          type="range"
          className="level-slider"
          aria-label="Estimated English vocabulary level"
          min={0}
          max={1}
          step={0.002}
          value={sliderPos}
          disabled={submitting}
          style={{
            background: `linear-gradient(to right, var(--accent-gold) 0%, var(--accent-gold) ${fillPct}%, rgba(255,245,228,0.12) ${fillPct}%, rgba(255,245,228,0.12) 100%)`,
          }}
          onChange={(e) => setSliderPos(parseFloat(e.target.value))}
        />

        <div className="slider-landmarks">
          {LANDMARKS.map((lm) => {
            const pct = lm.pos * 100;
            const isNear = Math.abs(sliderPos - lm.pos) <= 0.045;
            return (
              <button
                key={lm.short}
                type="button"
                className={`slider-landmark ${isNear ? "is-active" : ""}`}
                style={{ left: `${pct}%` }}
                disabled={submitting}
                title={`${lm.full} — ${lm.certs}`}
                onClick={() => setSliderPos(lm.pos)}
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
            Typical words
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
          Skip: let the test figure it out
        </button>
      </div>
    </section>
  );
}
