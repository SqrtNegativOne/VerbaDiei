import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { lookupGlossWords } from "../api/client";
import type { CardOut, LookupWordOut, SenseOut } from "../types/api";
import { GlossText } from "./GlossText";
import {
  WordLookupPopover,
  type PopoverStackItem,
} from "./WordLookupPopover";

interface CardBackProps {
  card: CardOut;
  isFlipped: boolean;
  isDragging?: boolean;
}

interface SenseGroup {
  key: string;
  parentGloss: string | null;
  items: SenseOut[];
}

interface ActivePopoverState {
  rootSurface: string;
  anchorRect: DOMRect;
  stack: PopoverStackItem[];
}

const DEFAULT_EXPANDED_SENSES = 4;
const HOVER_DWELL_MS = 260;
const HOVER_SWITCH_MS = 110;
const LEAVE_GRACE_MS = 180;

function groupSenses(senses: SenseOut[]): SenseGroup[] {
  const sorted = [...senses].sort((a, b) => a.sense_order - b.sense_order);
  const groups: SenseGroup[] = [];

  for (const sense of sorted) {
    const parent = sense.parent_gloss?.trim() || null;
    if (parent) {
      const existing = groups.find((g) => g.parentGloss === parent);
      if (existing) {
        existing.items.push(sense);
      } else {
        groups.push({
          key: `parent:${sense.sense_id}`,
          parentGloss: parent,
          items: [sense],
        });
      }
    } else {
      groups.push({
        key: sense.sense_id,
        parentGloss: null,
        items: [sense],
      });
    }
  }
  return groups;
}

export function CardBack({
  card,
  isFlipped,
  isDragging = false,
}: CardBackProps) {
  const [expanded, setExpanded] = useState(false);
  const [lookupMap, setLookupMap] = useState<Record<string, LookupWordOut>>({});
  const [popover, setPopover] = useState<ActivePopoverState | null>(null);

  const openTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const popoverOpenRef = useRef<boolean>(false);
  popoverOpenRef.current = popover !== null;

  const clearTimers = useCallback(() => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const closePopover = useCallback(() => {
    clearTimers();
    setPopover(null);
  }, [clearTimers]);

  // Reset expanded state & popover whenever card changes
  useEffect(() => {
    setExpanded(false);
    setLookupMap({});
    closePopover();
  }, [card.card_id, closePopover]);

  // Immediately dismiss popover when unflipped or dragging begins
  useEffect(() => {
    if (!isFlipped || isDragging) {
      closePopover();
    }
  }, [isFlipped, isDragging, closePopover]);

  // Clean up timers on unmount
  useEffect(() => clearTimers, [clearTimers]);

  // Dismiss popover on outside click/tap
  useEffect(() => {
    if (!popover) return;
    const handleOutsidePointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest(".word-lookup-popover")) return;
      if (target?.closest(".gloss-word")) return;
      closePopover();
    };
    window.addEventListener("pointerdown", handleOutsidePointerDown, true);
    return () =>
      window.removeEventListener("pointerdown", handleOutsidePointerDown, true);
  }, [popover, closePopover]);

  const sortedSenses = useMemo(
    () => [...card.senses].sort((a, b) => a.sense_order - b.sense_order),
    [card.senses]
  );

  const totalSenses = sortedSenses.length;
  const hiddenCount = Math.max(0, totalSenses - DEFAULT_EXPANDED_SENSES);
  const displayedSenses = expanded
    ? sortedSenses
    : sortedSenses.slice(0, DEFAULT_EXPANDED_SENSES);

  const groups = useMemo(() => groupSenses(displayedSenses), [displayedSenses]);

  // Collect all visible definition + example strings for backend rarity analysis
  const visibleTexts = useMemo(() => {
    const texts: string[] = [];
    const seen = new Set<string>();
    for (const sense of displayedSenses) {
      const parent = sense.parent_gloss?.trim();
      if (parent && !seen.has(parent)) {
        seen.add(parent);
        texts.push(parent);
      }
      const gloss = sense.gloss?.trim();
      if (gloss && !seen.has(gloss)) {
        seen.add(gloss);
        texts.push(gloss);
      }
      const ex = sense.example_sentence?.trim();
      if (ex && !seen.has(ex)) {
        seen.add(ex);
        texts.push(ex);
      }
    }
    return texts;
  }, [displayedSenses]);

  // Fetch unique-enough word definitions once the card is flipped
  useEffect(() => {
    if (!isFlipped || visibleTexts.length === 0) {
      return;
    }
    const controller = new AbortController();
    lookupGlossWords(visibleTexts, card.lemma, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setLookupMap(res.words);
        }
      })
      .catch(() => {
        // Non-fatal: definitions still render cleanly without hover popovers
      });
    return () => controller.abort();
  }, [isFlipped, card.card_id, card.lemma, visibleTexts]);

  const openForElement = useCallback(
    (surfaceKey: string, entry: LookupWordOut, targetEl: HTMLElement) => {
      const rect = targetEl.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) return;
      setPopover({
        rootSurface: surfaceKey,
        anchorRect: rect,
        stack: [{ surface: surfaceKey, entry }],
      });
    },
    []
  );

  const handleWordEnter = useCallback(
    (surfaceKey: string, entry: LookupWordOut, targetEl: HTMLElement) => {
      if (!isFlipped || isDragging) return;
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
        closeTimerRef.current = null;
      }
      if (openTimerRef.current !== null) {
        window.clearTimeout(openTimerRef.current);
        openTimerRef.current = null;
      }

      const delay = popoverOpenRef.current ? HOVER_SWITCH_MS : HOVER_DWELL_MS;
      openTimerRef.current = window.setTimeout(() => {
        openTimerRef.current = null;
        openForElement(surfaceKey, entry, targetEl);
      }, delay);
    },
    [isFlipped, isDragging, openForElement]
  );

  const scheduleClose = useCallback(() => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setPopover(null);
    }, LEAVE_GRACE_MS);
  }, []);

  const handleWordLeave = useCallback(() => {
    scheduleClose();
  }, [scheduleClose]);

  const handleWordClick = useCallback(
    (surfaceKey: string, entry: LookupWordOut, targetEl: HTMLElement) => {
      if (!isFlipped || isDragging) return;
      clearTimers();
      openForElement(surfaceKey, entry, targetEl);
    },
    [isFlipped, isDragging, clearTimers, openForElement]
  );

  const handlePopoverEnter = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const handlePopoverLeave = useCallback(() => {
    scheduleClose();
  }, [scheduleClose]);

  const handleDrillWord = useCallback(
    (surface: string, entry: LookupWordOut) => {
      setPopover((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          stack: [...prev.stack, { surface, entry }],
        };
      });
    },
    []
  );

  const handlePopoverBack = useCallback(() => {
    setPopover((prev) => {
      if (!prev || prev.stack.length <= 1) return prev;
      return {
        ...prev,
        stack: prev.stack.slice(0, -1),
      };
    });
  }, []);

  const activeWordKey = popover?.rootSurface ?? null;

  return (
    <div className="card-back">
      {/* Dense, crisp dictionary entry */}
      <div className="card-back-content">
        <header className="dict-header">
          <div className="dict-header-main">
            <h1 className="dict-lemma">{card.display_word || card.lemma}</h1>
            <div className="dict-meta">
              {card.pos && <span className="dict-pos">{card.pos}</span>}
              {card.ipa && <span className="dict-ipa">{card.ipa}</span>}
            </div>
          </div>

          {((card.notable_forms && card.notable_forms.length > 0) ||
            (card.alt_spellings && card.alt_spellings.length > 0)) && (
            <div className="dict-forms-row">
              {card.notable_forms && card.notable_forms.length > 0 && (
                <span className="dict-forms-item">
                  <span className="dict-forms-label">Forms:</span>{" "}
                  <span className="dict-forms-values">
                    {card.notable_forms.join(" · ")}
                  </span>
                </span>
              )}
              {card.alt_spellings && card.alt_spellings.length > 0 && (
                <span className="dict-forms-item">
                  <span className="dict-forms-label">Also:</span>{" "}
                  <span className="dict-forms-values">
                    {card.alt_spellings.join(" · ")}
                  </span>
                </span>
              )}
            </div>
          )}
        </header>

        <div className="dict-scroll" onScroll={closePopover}>
          <ol className="sense-list">
            {groups.map((group, groupIdx) => {
              const isNested =
                group.parentGloss !== null &&
                (group.items.length > 1 ||
                  group.items[0]?.gloss.trim() !== group.parentGloss);

              if (!isNested) {
                const sense = group.items[0];
                return (
                  <li key={group.key} className="sense-item">
                    <span className="sense-num">{groupIdx + 1}.</span>
                    <div className="sense-body">
                      <div className="sense-gloss">
                        {sense.tags.length > 0 && (
                          <span className="sense-tags">
                            {sense.tags.slice(0, 3).map((tag) => (
                              <span key={tag} className="sense-tag">
                                {tag}
                              </span>
                            ))}
                          </span>
                        )}
                        <GlossText
                          text={sense.gloss}
                          lookupMap={lookupMap}
                          activeKey={activeWordKey}
                          onWordEnter={handleWordEnter}
                          onWordLeave={handleWordLeave}
                          onWordClick={handleWordClick}
                        />
                      </div>
                      {sense.example_sentence && (
                        <blockquote className="sense-example">
                          <GlossText
                            text={sense.example_sentence}
                            lookupMap={lookupMap}
                            activeKey={activeWordKey}
                            onWordEnter={handleWordEnter}
                            onWordLeave={handleWordLeave}
                            onWordClick={handleWordClick}
                          />
                        </blockquote>
                      )}
                    </div>
                  </li>
                );
              }

              return (
                <li key={group.key} className="sense-group">
                  <div className="sense-item">
                    <span className="sense-num">{groupIdx + 1}.</span>
                    <div className="sense-parent-gloss">
                      <GlossText
                        text={group.parentGloss ?? ""}
                        lookupMap={lookupMap}
                        activeKey={activeWordKey}
                        onWordEnter={handleWordEnter}
                        onWordLeave={handleWordLeave}
                        onWordClick={handleWordClick}
                      />
                    </div>
                  </div>
                  <ul className="subsense-list">
                    {group.items.map((sub) => (
                      <li key={sub.sense_id} className="subsense-item">
                        <div className="subsense-gloss">
                          {sub.tags.length > 0 && (
                            <span className="sense-tags">
                              {sub.tags.slice(0, 3).map((tag) => (
                                <span key={tag} className="sense-tag">
                                  {tag}
                                </span>
                              ))}
                            </span>
                          )}
                          <GlossText
                            text={sub.gloss}
                            lookupMap={lookupMap}
                            activeKey={activeWordKey}
                            onWordEnter={handleWordEnter}
                            onWordLeave={handleWordLeave}
                            onWordClick={handleWordClick}
                          />
                        </div>
                        {sub.example_sentence && (
                          <blockquote className="sense-example">
                            <GlossText
                              text={sub.example_sentence}
                              lookupMap={lookupMap}
                              activeKey={activeWordKey}
                              onWordEnter={handleWordEnter}
                              onWordLeave={handleWordLeave}
                              onWordClick={handleWordClick}
                            />
                          </blockquote>
                        )}
                      </li>
                    ))}
                  </ul>
                </li>
              );
            })}
          </ol>

          {hiddenCount > 0 && (
            <button
              type="button"
              className="senses-toggle-btn"
              onClick={(e) => {
                e.stopPropagation();
                setExpanded((v) => !v);
              }}
            >
              {expanded
                ? "Show fewer senses"
                : `Show ${hiddenCount} more ${hiddenCount === 1 ? "sense" : "senses"}`}
            </button>
          )}
        </div>
      </div>

      {popover && isFlipped && !isDragging && (
        <WordLookupPopover
          anchorRect={popover.anchorRect}
          stack={popover.stack}
          onBack={handlePopoverBack}
          onDrillWord={handleDrillWord}
          onPopoverEnter={handlePopoverEnter}
          onPopoverLeave={handlePopoverLeave}
          onClose={closePopover}
        />
      )}
    </div>
  );
}
