import { useEffect, useId, useMemo, useState } from "react";
import { fetchSessionSummary } from "../api/client";
import type {
  DailyHistoryPointOut,
  SessionSummaryResponse,
} from "../types/api";

interface DoneScreenProps {
  canKeepStudying: boolean;
  loading: boolean;
  onKeepStudying: () => void;
}

const MONTH_NAMES = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

function formatStudyTime(totalSeconds: number): string {
  const s = Math.max(0, Math.round(totalSeconds));
  if (s === 0) return "0m";
  if (s < 60) return `${s}s`;
  const hours = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const remSec = s % 60;
  if (hours > 0) {
    return mins > 0 ? `${hours}h ${mins}m` : `${hours}h`;
  }
  if (mins < 10 && remSec >= 10) {
    return `${mins}m ${remSec}s`;
  }
  return `${mins}m`;
}

function formatSignedWords(delta: number): string {
  const rounded = Math.round(delta);
  const unit = Math.abs(rounded) === 1 ? "word" : "words";
  if (rounded > 0) return `+${rounded.toLocaleString()} ${unit}`;
  if (rounded < 0) return `${rounded.toLocaleString()} ${unit}`;
  return `0 words`;
}

function formatSignedTheta(delta: number | null): string | null {
  if (delta === null || !Number.isFinite(delta) || Math.abs(delta) < 0.005) {
    return null;
  }
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(2)} θ`;
}

function formatCompactVocab(value: number): string {
  if (value >= 1000) {
    const k = value / 1000;
    return `${k >= 100 ? Math.round(k) : k.toFixed(1)}k`;
  }
  return String(Math.round(value));
}

function formatShortDate(isoDate: string): string {
  const parts = isoDate.slice(0, 10).split("-");
  if (parts.length !== 3) return isoDate;
  const monthIdx = Number.parseInt(parts[1], 10) - 1;
  const day = Number.parseInt(parts[2], 10);
  if (monthIdx < 0 || monthIdx > 11 || !Number.isFinite(day)) return isoDate;
  return `${MONTH_NAMES[monthIdx]} ${day}`;
}

function buildSmoothCurve(points: { x: number; y: number }[]): string {
  if (points.length === 0) return "";
  if (points.length === 1) {
    return `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  }
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i];
    const p1 = points[i + 1];
    const midX = ((p0.x + p1.x) / 2).toFixed(1);
    d += ` C ${midX} ${p0.y.toFixed(1)}, ${midX} ${p1.y.toFixed(1)}, ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`;
  }
  return d;
}

function DailyActivityChart({ history }: { history: DailyHistoryPointOut[] }) {
  const width = 280;
  const height = 112;
  const padLeft = 6;
  const padRight = 6;
  const padTop = 14;
  const padBottom = 22;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxReviews = Math.max(
    1,
    ...history.map((pt) => Math.max(pt.reviews, pt.new_words))
  );
  const step = plotW / history.length;
  const barW = Math.max(3, Math.min(18, step * 0.64));

  const firstDate = formatShortDate(history[0].date);
  const lastDate = formatShortDate(history[history.length - 1].date);

  return (
    <div className="summary-chart-card">
      <div className="summary-chart-header">
        <span className="summary-chart-title">Daily activity</span>
        <span className="summary-chart-legend">
          <span className="legend-dot total" /> Reviews
          <span className="legend-dot new" /> New
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="summary-svg"
        role="img"
        aria-label={`Daily reviews and new words over ${history.length} days`}
      >
        {/* Top gridline + max label */}
        <line
          x1={padLeft}
          y1={padTop}
          x2={width - padRight}
          y2={padTop}
          className="chart-gridline"
        />
        <line
          x1={padLeft}
          y1={padTop + plotH}
          x2={width - padRight}
          y2={padTop + plotH}
          className="chart-baseline"
        />
        <text x={padLeft} y={padTop - 4} className="chart-axis-text">
          {maxReviews}
        </text>

        {history.map((pt, i) => {
          const cx = padLeft + i * step + step / 2;
          const x = cx - barW / 2;
          const totalH = (pt.reviews / maxReviews) * plotH;
          const newH = (Math.min(pt.new_words, pt.reviews) / maxReviews) * plotH;
          const baseY = padTop + plotH;

          return (
            <g key={pt.date}>
              <title>
                {`${formatShortDate(pt.date)}: ${pt.reviews} reviews, ${pt.new_words} new`}
              </title>
              {totalH > 0 && (
                <rect
                  x={x}
                  y={baseY - totalH}
                  width={barW}
                  height={Math.max(2, totalH)}
                  rx={Math.min(3, barW / 2)}
                  className="chart-bar-total"
                />
              )}
              {newH > 0 && (
                <rect
                  x={x}
                  y={baseY - newH}
                  width={barW}
                  height={Math.max(2, newH)}
                  rx={Math.min(3, barW / 2)}
                  className="chart-bar-new"
                />
              )}
            </g>
          );
        })}

        <text x={padLeft} y={height - 5} className="chart-axis-text">
          {firstDate}
        </text>
        <text
          x={width - padRight}
          y={height - 5}
          textAnchor="end"
          className="chart-axis-text"
        >
          {lastDate}
        </text>
      </svg>
    </div>
  );
}

function VocabGrowthChart({ history }: { history: DailyHistoryPointOut[] }) {
  const gradId = useId();
  const width = 280;
  const height = 112;
  const padLeft = 36;
  const padRight = 10;
  const padTop = 14;
  const padBottom = 22;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const rawMin = Math.min(...history.map((pt) => pt.estimated_vocab_size));
  const rawMax = Math.max(...history.map((pt) => pt.estimated_vocab_size));
  const span = rawMax - rawMin;
  const domainPad = span > 0 ? Math.max(25, span * 0.14) : 100;
  const minVal = Math.max(0, rawMin - domainPad);
  const maxVal = rawMax + domainPad;
  const range = Math.max(1, maxVal - minVal);

  const points = history.map((pt, idx) => {
    const x =
      padLeft +
      (history.length > 1 ? (idx / (history.length - 1)) * plotW : plotW / 2);
    const y = padTop + plotH - ((pt.estimated_vocab_size - minVal) / range) * plotH;
    return { x, y, pt };
  });

  const linePath = buildSmoothCurve(points);
  const baseY = padTop + plotH;
  const areaPath =
    points.length >= 2
      ? `${linePath} L ${points[points.length - 1].x.toFixed(1)} ${baseY.toFixed(1)} L ${points[0].x.toFixed(1)} ${baseY.toFixed(1)} Z`
      : "";

  const firstDate = formatShortDate(history[0].date);
  const lastDate = formatShortDate(history[history.length - 1].date);
  const lastPt = points[points.length - 1];

  return (
    <div className="summary-chart-card">
      <div className="summary-chart-header">
        <span className="summary-chart-title">Estimated vocabulary</span>
        <span className="summary-chart-value">
          ~{history[history.length - 1].estimated_vocab_size.toLocaleString()}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="summary-svg"
        role="img"
        aria-label={`Estimated vocabulary size trend over ${history.length} days`}
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--accent-gold)" stopOpacity="0.28" />
            <stop offset="100%" stopColor="var(--accent-gold)" stopOpacity="0.0" />
          </linearGradient>
        </defs>

        <line
          x1={padLeft}
          y1={padTop}
          x2={width - padRight}
          y2={padTop}
          className="chart-gridline"
        />
        <line
          x1={padLeft}
          y1={baseY}
          x2={width - padRight}
          y2={baseY}
          className="chart-baseline"
        />

        <text
          x={padLeft - 5}
          y={padTop + 3}
          textAnchor="end"
          className="chart-axis-text"
        >
          {formatCompactVocab(rawMax)}
        </text>
        <text
          x={padLeft - 5}
          y={baseY}
          textAnchor="end"
          className="chart-axis-text"
        >
          {formatCompactVocab(rawMin)}
        </text>

        {areaPath && <path d={areaPath} fill={`url(#${gradId})`} />}
        {linePath && <path d={linePath} className="chart-sparkline" />}

        {points.map(({ x, y, pt }, idx) => (
          <circle
            key={pt.date}
            cx={x}
            cy={y}
            r={idx === points.length - 1 ? 3.2 : 2.2}
            className={
              idx === points.length - 1 ? "chart-dot-active" : "chart-dot-hover"
            }
          >
            <title>
              {`${formatShortDate(pt.date)}: ~${pt.estimated_vocab_size.toLocaleString()} words`}
            </title>
          </circle>
        ))}

        {lastPt && (
          <circle
            cx={lastPt.x}
            cy={lastPt.y}
            r={6.5}
            className="chart-dot-halo"
          />
        )}

        <text x={padLeft} y={height - 5} className="chart-axis-text">
          {firstDate}
        </text>
        <text
          x={width - padRight}
          y={height - 5}
          textAnchor="end"
          className="chart-axis-text"
        >
          {lastDate}
        </text>
      </svg>
    </div>
  );
}

export function DoneScreen({
  canKeepStudying,
  loading,
  onKeepStudying,
}: DoneScreenProps) {
  const [summary, setSummary] = useState<SessionSummaryResponse | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(true);
  const [summaryFailed, setSummaryFailed] = useState(false);

  useEffect(() => {
    let active = true;
    setSummaryLoading(true);
    setSummaryFailed(false);
    fetchSessionSummary()
      .then((data) => {
        if (active) setSummary(data);
      })
      .catch(() => {
        if (active) setSummaryFailed(true);
      })
      .finally(() => {
        if (active) setSummaryLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const recentHistory = useMemo(
    () => (summary?.history ?? []).slice(-30),
    [summary]
  );

  if (summaryLoading) {
    return (
      <div className="calm-center" aria-live="polite" aria-label="Loading session summary">
        <div className="loading-dot" />
      </div>
    );
  }

  const hasRichData =
    !summaryFailed &&
    summary !== null &&
    (summary.today_reviews > 0 ||
      summary.days_active > 0 ||
      summary.history.length > 0 ||
      summary.level.placement_complete);

  if (!hasRichData || !summary) {
    return (
      <div className="calm-center">
        <h1 className="done-title">Done for today</h1>
        <div className="done-rule" />
        {canKeepStudying && (
          <button
            type="button"
            className="subtle-btn"
            disabled={loading}
            onClick={onKeepStudying}
          >
            {loading ? "Loading…" : "Keep studying"}
          </button>
        )}
      </div>
    );
  }

  const accuracyPct =
    summary.today_reviews > 0
      ? `${Math.round(
          summary.today_accuracy > 1
            ? summary.today_accuracy
            : summary.today_accuracy * 100
        )}%`
      : "—";

  const growthItems: {
    key: string;
    label: string;
    vocabDelta: number;
    thetaDelta: number | null;
  }[] = [
    {
      key: "today",
      label: "Today",
      vocabDelta: summary.vocab_gain_today,
      thetaDelta: summary.theta_gain_today,
    },
  ];
  if (summary.vocab_gain_week !== null) {
    growthItems.push({
      key: "week",
      label: "This week",
      vocabDelta: summary.vocab_gain_week,
      thetaDelta: summary.theta_gain_week,
    });
  }
  if (summary.vocab_gain_month !== null) {
    growthItems.push({
      key: "month",
      label: "This month",
      vocabDelta: summary.vocab_gain_month,
      thetaDelta: summary.theta_gain_month,
    });
  }

  const dayOnePoint = recentHistory.length === 1 ? recentHistory[0] : null;

  return (
    <section
      className="summary-card card-enter"
      aria-label="Session complete summary"
    >
      {/* Header */}
      <header className="summary-header">
        <div>
          <p className="onboarding-eyebrow">Daily Study</p>
          <h1 className="summary-title">Session complete</h1>
        </div>
        {summary.streak_days >= 1 && (
          <div className="streak-badge" aria-label={`${summary.streak_days}-day study streak`}>
            <span className="streak-dot" aria-hidden="true" />
            <span>
              {summary.streak_days}-day streak
            </span>
          </div>
        )}
      </header>

      {/* Today's Stats Strip */}
      <div className="summary-stats-strip" role="list" aria-label="Today's statistics">
        <div className="summary-stat-tile" role="listitem">
          <span className="summary-stat-value">
            {summary.today_reviews.toLocaleString()}
          </span>
          <span className="summary-stat-label">Reviewed</span>
        </div>
        <div className="summary-stat-tile" role="listitem">
          <span className="summary-stat-value">
            {summary.today_new_words.toLocaleString()}
          </span>
          <span className="summary-stat-label">New words</span>
        </div>
        <div className="summary-stat-tile" role="listitem">
          <span className="summary-stat-value">{accuracyPct}</span>
          <span className="summary-stat-label">Accuracy</span>
        </div>
        <div className="summary-stat-tile" role="listitem">
          <span className="summary-stat-value">
            {formatStudyTime(summary.today_study_seconds)}
          </span>
          <span className="summary-stat-label">Study time</span>
        </div>
      </div>

      {/* Vocabulary Growth Cards */}
      <div className="summary-growth-grid">
        {growthItems.map((item) => {
          const thetaLabel = formatSignedTheta(item.thetaDelta);
          const toneClass =
            item.vocabDelta > 0
              ? "is-positive"
              : item.vocabDelta < 0
                ? "is-negative"
                : "";
          return (
            <div key={item.key} className="summary-growth-card">
              <span className="summary-growth-label">{item.label}</span>
              <span className={`summary-growth-value ${toneClass}`}>
                {formatSignedWords(item.vocabDelta)}
              </span>
              {thetaLabel && (
                <span className="summary-growth-sub">{thetaLabel}</span>
              )}
            </div>
          );
        })}
      </div>

      {/* Level & Comparison Banner */}
      <div className="summary-level-banner">
        <div className="summary-level-top">
          <div className="summary-level-tier">
            <span className="tier-pill small">{summary.level.tier_short}</span>
            <span className="summary-level-title">
              {summary.level.tier_title}
            </span>
          </div>
          <span className="summary-level-size">
            ~{summary.level.estimated_vocab_size.toLocaleString()} words
          </span>
        </div>
        <p className="summary-level-headline">
          {summary.level.comparison_headline}
        </p>
      </div>

      {/* Rarest Word Callout (conditional) */}
      {summary.rarest_word_today && (
        <div className="summary-rare-card">
          <span className="summary-rare-eyebrow">Rarest word today</span>
          <p className="summary-rare-headline">
            {summary.rarest_word_today.headline}
          </p>
          <div className="summary-rare-def">
            <span className="summary-rare-word">
              {summary.rarest_word_today.word}
            </span>
            {summary.rarest_word_today.pos && (
              <span className="summary-rare-pos">
                {summary.rarest_word_today.pos}
              </span>
            )}
            <span className="summary-rare-gloss">
              {summary.rarest_word_today.gloss}
            </span>
          </div>
        </div>
      )}

      {/* Minimal SVG Progress Charts */}
      {recentHistory.length >= 2 ? (
        <div className="summary-charts-grid">
          <DailyActivityChart history={recentHistory} />
          <VocabGrowthChart history={recentHistory} />
        </div>
      ) : dayOnePoint ? (
        <div className="summary-day-one-pill">
          <div className="summary-day-one-top">
            <span className="summary-day-one-label">
              Day 1 · {formatShortDate(dayOnePoint.date)}
            </span>
            <span className="summary-day-one-meta">
              {dayOnePoint.reviews} reviews · {dayOnePoint.new_words} new · ~
              {dayOnePoint.estimated_vocab_size.toLocaleString()} words
            </span>
          </div>
          <div className="summary-day-one-track" aria-hidden="true">
            <div className="summary-day-one-fill" />
          </div>
        </div>
      ) : null}

      {/* Keep Studying CTA */}
      {canKeepStudying && (
        <div className="summary-footer">
          <button
            type="button"
            className="primary-btn"
            disabled={loading}
            onClick={onKeepStudying}
          >
            {loading ? "Loading…" : "Keep studying"}
          </button>
        </div>
      )}
    </section>
  );
}
