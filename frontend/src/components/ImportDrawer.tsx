import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from "react";
import {
  commitImport,
  deleteImportSource,
  fetchImportSources,
  fetchImportTopics,
  previewDocumentImport,
  previewTopicImport,
} from "../api/client";
import type {
  ImportPreviewResponse,
  ImportSourceOut,
  RankingMode,
  TopicSummaryOut,
} from "../types/api";
import { CloseIcon } from "./Icons";

interface ImportDrawerProps {
  open: boolean;
  onClose: () => void;
  onQueueChanged: () => void;
  onNotify: (message: string, isError?: boolean) => void;
}

type ImportTab = "document" | "domains";
type LimitMode = "coverage" | "count";

export function ImportDrawer({
  open,
  onClose,
  onQueueChanged,
  onNotify,
}: ImportDrawerProps) {
  const [tab, setTab] = useState<ImportTab>("document");

  // Document state
  const [file, setFile] = useState<File | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [ranking, setRanking] = useState<RankingMode>("frequency");
  const [limitMode, setLimitMode] = useState<LimitMode>("coverage");
  const [targetCoveragePct, setTargetCoveragePct] = useState(97);
  const [docMaxWords, setDocMaxWords] = useState("150");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Domain state
  const [topics, setTopics] = useState<TopicSummaryOut[]>([]);
  const [topicFilter, setTopicFilter] = useState("");
  const [selectedTopic, setSelectedTopic] = useState<string | null>(null);
  const [topicMaxWords, setTopicMaxWords] = useState("100");
  const [topicsLoading, setTopicsLoading] = useState(false);

  // Shared preview + selection state
  const [preview, setPreview] = useState<ImportPreviewResponse | null>(null);
  const [excludedIds, setExcludedIds] = useState<Record<string, boolean>>({});
  const [previewLoading, setPreviewLoading] = useState(false);
  const [committing, setCommitting] = useState(false);

  // Active staged sources
  const [sources, setSources] = useState<ImportSourceOut[]>([]);
  const [removingId, setRemovingId] = useState<string | null>(null);

  const loadSources = useCallback(async () => {
    try {
      const res = await fetchImportSources();
      setSources(res.sources);
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Failed to load staged sources",
        true
      );
    }
  }, [onNotify]);

  useEffect(() => {
    if (!open) return;
    void loadSources();
    setTopicsLoading(true);
    fetchImportTopics()
      .then((res) => setTopics(res.topics))
      .catch(() => {
        // non-fatal if catalog has no topics yet
      })
      .finally(() => setTopicsLoading(false));
  }, [open, loadSources]);

  const runDocPreview = useCallback(
    async (
      targetFile: File,
      nextRanking: RankingMode,
      nextLimitMode: LimitMode,
      nextCovPct: number,
      nextMaxWords: string
    ) => {
      setPreviewLoading(true);
      try {
        const parsedMax = Number.parseInt(nextMaxWords, 10);
        const res = await previewDocumentImport({
          file: targetFile,
          ranking: nextRanking,
          targetCoverage:
            nextLimitMode === "coverage" ? nextCovPct / 100 : undefined,
          maxWords:
            nextLimitMode === "count" && Number.isFinite(parsedMax) && parsedMax > 0
              ? parsedMax
              : undefined,
        });
        setPreview(res);
        setExcludedIds({});
      } catch (err) {
        onNotify(
          err instanceof Error ? err.message : "Failed to analyze document",
          true
        );
      } finally {
        setPreviewLoading(false);
      }
    },
    [onNotify]
  );

  const runTopicPreview = useCallback(
    async (topicName: string, maxWordsStr: string) => {
      setPreviewLoading(true);
      try {
        const parsedMax = Number.parseInt(maxWordsStr, 10);
        const res = await previewTopicImport({
          topic: topicName,
          maxWords:
            Number.isFinite(parsedMax) && parsedMax > 0 ? parsedMax : 100,
        });
        setPreview(res);
        setExcludedIds({});
      } catch (err) {
        onNotify(
          err instanceof Error ? err.message : "Failed to preview domain",
          true
        );
      } finally {
        setPreviewLoading(false);
      }
    },
    [onNotify]
  );

  const selectedCandidates = useMemo(() => {
    if (!preview) return [];
    return preview.candidates.filter((c) => !excludedIds[c.card_id]);
  }, [preview, excludedIds]);

  const filteredTopics = useMemo(() => {
    const q = topicFilter.trim().toLowerCase();
    if (!q) return topics;
    return topics.filter((t) => t.topic.toLowerCase().includes(q));
  }, [topics, topicFilter]);

  if (!open) return null;

  const handleFileChosen = (chosen: File) => {
    setFile(chosen);
    void runDocPreview(
      chosen,
      ranking,
      limitMode,
      targetCoveragePct,
      docMaxWords
    );
  };

  const handleFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    const chosen = e.target.files?.[0];
    e.target.value = "";
    if (chosen) handleFileChosen(chosen);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const chosen = e.dataTransfer.files?.[0];
    if (chosen) handleFileChosen(chosen);
  };

  const handleCommit = async () => {
    if (!preview || selectedCandidates.length === 0) return;
    setCommitting(true);
    try {
      const res = await commitImport({
        name: preview.source_name,
        source_type: preview.source_type,
        items: selectedCandidates.map((c) => ({
          card_id: c.card_id,
          rank_score: c.score,
        })),
        stats: {
          current_coverage: preview.current_coverage,
          projected_coverage: preview.projected_coverage,
          total_running_words: preview.total_running_words,
        },
      });
      onNotify(
        `Added ${res.queued_count} ${res.queued_count === 1 ? "word" : "words"} from ${res.name}`
      );
      setPreview(null);
      setFile(null);
      setSelectedTopic(null);
      await loadSources();
      onQueueChanged();
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Failed to add words to queue",
        true
      );
    } finally {
      setCommitting(false);
    }
  };

  const handleRemoveSource = async (sourceId: string, name: string) => {
    setRemovingId(sourceId);
    try {
      await deleteImportSource(sourceId);
      onNotify(`Cleared queued words for ${name}`);
      await loadSources();
      onQueueChanged();
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Failed to remove source",
        true
      );
    } finally {
      setRemovingId(null);
    }
  };

  const activeSources = sources.filter(
    (s) => s.queued_count > 0 || s.introduced_count > 0
  );

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Import words"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside className="drawer-panel wide">
        <div className="drawer-header">
          <h2 className="drawer-title">Import</h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close import drawer"
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </div>

        <div className="drawer-body">
          {/* Tabs: Document vs Domains */}
          <div className="segmented" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "document"}
              className={`segmented-btn ${tab === "document" ? "is-active" : ""}`}
              onClick={() => {
                setTab("document");
                setPreview(null);
              }}
            >
              Document (PDF / EPUB / TXT)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "domains"}
              className={`segmented-btn ${tab === "domains" ? "is-active" : ""}`}
              onClick={() => {
                setTab("domains");
                setPreview(null);
              }}
            >
              Domains (Wiktionary)
            </button>
          </div>

          {tab === "document" ? (
            <>
              {/* Dropzone */}
              <div
                className={`dropzone ${isDragOver ? "is-dragover" : ""}`}
                role="button"
                tabIndex={0}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleDrop}
              >
                <p className="dropzone-title">
                  {file ? file.name : "Drop a PDF, EPUB, or TXT file here"}
                </p>
                <p className="dropzone-sub">
                  {file
                    ? "Click or drop another file to replace"
                    : "Parsed locally — nothing leaves your machine"}
                </p>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.epub,.txt,text/plain,application/pdf,application/epub+zip"
                  style={{ display: "none" }}
                  onChange={handleFileInput}
                />
              </div>

              {/* Ranking Selector */}
              <div className="field-group">
                <span className="field-label">Ranking</span>
                <div className="segmented">
                  <button
                    type="button"
                    className={`segmented-btn ${ranking === "frequency" ? "is-active" : ""}`}
                    onClick={() => {
                      setRanking("frequency");
                      if (file) {
                        void runDocPreview(
                          file,
                          "frequency",
                          limitMode,
                          targetCoveragePct,
                          docMaxWords
                        );
                      }
                    }}
                  >
                    count × unknown
                  </button>
                  <button
                    type="button"
                    className={`segmented-btn ${ranking === "keyness" ? "is-active" : ""}`}
                    onClick={() => {
                      setRanking("keyness");
                      if (file) {
                        void runDocPreview(
                          file,
                          "keyness",
                          limitMode,
                          targetCoveragePct,
                          docMaxWords
                        );
                      }
                    }}
                  >
                    Keyness
                  </button>
                </div>
              </div>

              {/* Coverage % vs Word Count */}
              <div className="field-group">
                <div className="field-label-row">
                  <span className="field-label">Selection target</span>
                  {limitMode === "coverage" && (
                    <span className="field-value">{targetCoveragePct}%</span>
                  )}
                </div>
                <div className="segmented">
                  <button
                    type="button"
                    className={`segmented-btn ${limitMode === "coverage" ? "is-active" : ""}`}
                    onClick={() => {
                      setLimitMode("coverage");
                      if (file) {
                        void runDocPreview(
                          file,
                          ranking,
                          "coverage",
                          targetCoveragePct,
                          docMaxWords
                        );
                      }
                    }}
                  >
                    Target coverage %
                  </button>
                  <button
                    type="button"
                    className={`segmented-btn ${limitMode === "count" ? "is-active" : ""}`}
                    onClick={() => {
                      setLimitMode("count");
                      if (file) {
                        void runDocPreview(
                          file,
                          ranking,
                          "count",
                          targetCoveragePct,
                          docMaxWords
                        );
                      }
                    }}
                  >
                    Word count
                  </button>
                </div>

                {limitMode === "coverage" ? (
                  <input
                    type="range"
                    min={85}
                    max={99}
                    step={1}
                    className="range-slider"
                    value={targetCoveragePct}
                    aria-label="Target text coverage percentage"
                    onChange={(e) =>
                      setTargetCoveragePct(Number.parseInt(e.target.value, 10))
                    }
                    onMouseUp={() => {
                      if (file) {
                        void runDocPreview(
                          file,
                          ranking,
                          "coverage",
                          targetCoveragePct,
                          docMaxWords
                        );
                      }
                    }}
                    onTouchEnd={() => {
                      if (file) {
                        void runDocPreview(
                          file,
                          ranking,
                          "coverage",
                          targetCoveragePct,
                          docMaxWords
                        );
                      }
                    }}
                  />
                ) : (
                  <div className="number-row">
                    <input
                      type="number"
                      min={1}
                      max={2000}
                      className="text-input narrow"
                      value={docMaxWords}
                      aria-label="Number of words to import"
                      onChange={(e) => setDocMaxWords(e.target.value)}
                    />
                    {file && (
                      <button
                        type="button"
                        className="subtle-btn"
                        disabled={previewLoading}
                        onClick={() =>
                          void runDocPreview(
                            file,
                            ranking,
                            "count",
                            targetCoveragePct,
                            docMaxWords
                          )
                        }
                      >
                        Update preview
                      </button>
                    )}
                  </div>
                )}
              </div>
            </>
          ) : (
            /* Domains Tab */
            <div className="field-group">
              <div className="field-label-row">
                <label className="field-label" htmlFor="topic-search">
                  Wiktionary topics
                </label>
                <span className="field-hint">{topics.length} domains</span>
              </div>
              <input
                id="topic-search"
                type="text"
                className="text-input"
                placeholder="Filter domains (e.g., law, medicine, philosophy)…"
                value={topicFilter}
                onChange={(e) => setTopicFilter(e.target.value)}
              />
              {topicsLoading ? (
                <p className="field-hint">Loading topics…</p>
              ) : filteredTopics.length === 0 ? (
                <p className="field-hint">No matching topics found.</p>
              ) : (
                <div className="topic-grid">
                  {filteredTopics.slice(0, 80).map((t) => (
                    <button
                      key={t.topic}
                      type="button"
                      className={`topic-chip ${selectedTopic === t.topic ? "is-selected" : ""}`}
                      onClick={() => {
                        setSelectedTopic(t.topic);
                        void runTopicPreview(t.topic, topicMaxWords);
                      }}
                    >
                      <span>{t.topic}</span>
                      <span className="topic-count">{t.card_count}</span>
                    </button>
                  ))}
                </div>
              )}

              <div className="number-row">
                <span className="field-hint">Max unknown words:</span>
                <input
                  type="number"
                  min={1}
                  max={1000}
                  className="text-input narrow"
                  value={topicMaxWords}
                  aria-label="Maximum domain words"
                  onChange={(e) => setTopicMaxWords(e.target.value)}
                />
                {selectedTopic && (
                  <button
                    type="button"
                    className="subtle-btn"
                    disabled={previewLoading}
                    onClick={() =>
                      void runTopicPreview(selectedTopic, topicMaxWords)
                    }
                  >
                    Refresh
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Preview Results */}
          {previewLoading && (
            <p className="field-hint">Analyzing vocabulary…</p>
          )}

          {!previewLoading && preview && (
            <div className="field-group">
              {preview.source_type !== "topic" ? (
                <div className="coverage-banner">
                  You know ~{Math.round(preview.current_coverage * 100)}% of
                  this text&apos;s running words; adding these{" "}
                  <strong>{selectedCandidates.length}</strong>{" "}
                  {selectedCandidates.length === 1 ? "word" : "words"} brings
                  you to ~{Math.round(preview.projected_coverage * 100)}%.
                </div>
              ) : (
                <div className="coverage-banner">
                  Found <strong>{preview.candidates.length}</strong> unknown
                  words in <strong>{preview.source_name}</strong> (
                  {selectedCandidates.length} selected).
                </div>
              )}

              {preview.candidates.length > 0 ? (
                <>
                  <div className="candidate-list">
                    {preview.candidates.map((c) => {
                      const checked = !excludedIds[c.card_id];
                      return (
                        <label key={c.card_id} className="candidate-row">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() =>
                              setExcludedIds((prev) => ({
                                ...prev,
                                [c.card_id]: checked,
                              }))
                            }
                          />
                          <div className="candidate-main">
                            <div className="candidate-top">
                              <span>
                                <span className="candidate-lemma">
                                  {c.lemma}
                                </span>
                                <span className="candidate-pos">{c.pos}</span>
                              </span>
                              <span className="candidate-stat">
                                {preview.source_type !== "topic" &&
                                c.count_in_text > 0
                                  ? `${c.count_in_text}×`
                                  : `p≈${Math.round(c.p_know * 100)}%`}
                              </span>
                            </div>
                            <p className="candidate-gloss">{c.gloss}</p>
                          </div>
                        </label>
                      );
                    })}
                  </div>

                  <button
                    type="button"
                    className="action-btn primary"
                    disabled={committing || selectedCandidates.length === 0}
                    onClick={() => void handleCommit()}
                  >
                    {committing
                      ? "Adding to queue…"
                      : `Add ${selectedCandidates.length} ${selectedCandidates.length === 1 ? "word" : "words"} to queue`}
                  </button>
                </>
              ) : (
                <p className="field-hint">
                  No new unknown words found for this selection.
                </p>
              )}
            </div>
          )}

          <div className="drawer-divider" />

          {/* Active Staged Sources */}
          <div className="field-group">
            <span className="field-label">Staged queue</span>
            {activeSources.length === 0 ? (
              <p className="field-hint">
                No books or domains currently queued. Imported words are drawn
                before general English cards.
              </p>
            ) : (
              <div className="source-list">
                {activeSources.map((src) => (
                  <div key={src.source_id} className="source-item">
                    <div className="source-info">
                      <div className="source-name">{src.name}</div>
                      <div className="source-meta">
                        {src.queued_count} queued
                        {src.introduced_count > 0
                          ? ` · ${src.introduced_count} introduced`
                          : ""}
                      </div>
                    </div>
                    {src.queued_count > 0 && (
                      <button
                        type="button"
                        className="source-clear-btn"
                        disabled={removingId === src.source_id}
                        onClick={() =>
                          void handleRemoveSource(src.source_id, src.name)
                        }
                      >
                        {removingId === src.source_id ? "Clearing…" : "Remove"}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
