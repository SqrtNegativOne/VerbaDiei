import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import { lookupGlossWords } from "../api/client";
import type { LookupWordOut } from "../types/api";
import {
  fetchWordLookupCached,
  getCachedWordLookup,
  seedWordLookupCache,
} from "../utils/wordLookup";
import { GlossText } from "./GlossText";

export interface PopoverStackItem {
  surface: string;
  entry: LookupWordOut;
}

interface WordLookupPopoverProps {
  anchorRect: DOMRect;
  stack: PopoverStackItem[];
  onBack: () => void;
  onDrillWord: (surface: string, entry: LookupWordOut) => void;
  onPopoverEnter: () => void;
  onPopoverLeave: () => void;
  onClose: () => void;
}

const NESTED_DWELL_MS = 220;
const MAX_CHAIN_DEPTH = 5;
const VIEWPORT_MARGIN = 14;
const ANCHOR_GAP = 10;

// Lightweight in-memory cache of nested gloss lookups keyed by lemma
const nestedLookupCache = new Map<string, Record<string, LookupWordOut>>();

export function WordLookupPopover({
  anchorRect,
  stack,
  onBack,
  onDrillWord,
  onPopoverEnter,
  onPopoverLeave,
  onClose,
}: WordLookupPopoverProps) {
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const nestedDwellTimerRef = useRef<number | null>(null);
  const nestedSeqRef = useRef<number>(0);

  const current = stack[stack.length - 1];
  const previous = stack.length > 1 ? stack[stack.length - 2] : null;
  const canDrill = stack.length < MAX_CHAIN_DEPTH;

  const [nestedMap, setNestedMap] = useState<Record<string, LookupWordOut>>({});
  const [hoveredNestedKey, setHoveredNestedKey] = useState<string | null>(null);
  const [coords, setCoords] = useState<{
    left: number;
    top: number;
    arrowLeft: number;
    placement: "above" | "below";
    ready: boolean;
  }>({
    left: anchorRect.left,
    top: anchorRect.top,
    arrowLeft: 24,
    placement: "above",
    ready: false,
  });

  const visitedLemmas = useMemo(
    () => new Set(stack.map((item) => item.entry.lemma)),
    [stack]
  );

  const clearNestedTimer = useCallback(() => {
    nestedSeqRef.current += 1;
    if (nestedDwellTimerRef.current !== null) {
      window.clearTimeout(nestedDwellTimerRef.current);
      nestedDwellTimerRef.current = null;
    }
  }, []);

  // Fetch lookup candidates for the popover's own glosses to enable chained hover
  useEffect(() => {
    clearNestedTimer();
    setHoveredNestedKey(null);

    if (!current || !canDrill) {
      setNestedMap({});
      return;
    }

    const lemmaKey = current.entry.lemma;
    const cached = nestedLookupCache.get(lemmaKey);
    if (cached) {
      setNestedMap(cached);
      return;
    }

    const texts = current.entry.entries.flatMap((g) =>
      g.senses.map((s) => s.gloss)
    );
    if (texts.length === 0) {
      setNestedMap({});
      return;
    }

    const controller = new AbortController();
    lookupGlossWords(texts, current.entry.lemma, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        seedWordLookupCache(res.words);
        nestedLookupCache.set(lemmaKey, res.words);
        setNestedMap(res.words);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setNestedMap({});
        }
      });

    return () => {
      controller.abort();
      clearNestedTimer();
    };
  }, [current, canDrill, clearNestedTimer]);

  // Measure and clamp popover inside viewport above (or below) the hovered word
  const reposition = useCallback(() => {
    const el = popoverRef.current;
    if (!el) return;

    const popW = el.offsetWidth;
    const popH = el.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const anchorCenterX = anchorRect.left + anchorRect.width / 2;
    const rawLeft = anchorCenterX - popW / 2;
    const left = Math.max(
      VIEWPORT_MARGIN,
      Math.min(rawLeft, vw - popW - VIEWPORT_MARGIN)
    );

    const spaceAbove = anchorRect.top - ANCHOR_GAP - VIEWPORT_MARGIN;
    const spaceBelow = vh - anchorRect.bottom - ANCHOR_GAP - VIEWPORT_MARGIN;
    const placeAbove = spaceAbove >= popH || spaceAbove >= spaceBelow;

    const top = placeAbove
      ? Math.max(VIEWPORT_MARGIN, anchorRect.top - ANCHOR_GAP - popH)
      : Math.min(
          vh - popH - VIEWPORT_MARGIN,
          anchorRect.bottom + ANCHOR_GAP
        );

    const arrowLeft = Math.max(
      18,
      Math.min(popW - 18, anchorCenterX - left)
    );

    setCoords({
      left,
      top,
      arrowLeft,
      placement: placeAbove ? "above" : "below",
      ready: true,
    });
  }, [anchorRect]);

  useLayoutEffect(() => {
    reposition();
  }, [reposition, current?.entry.lemma, stack.length]);

  // Close on Escape
  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKey, true);
    return () => window.removeEventListener("keydown", handleKey, true);
  }, [onClose]);

  const resolveAndDrill = useCallback(
    (surfaceKey: string, preloaded: LookupWordOut | null, seq: number) => {
      if (!canDrill) return;

      const finish = (entry: LookupWordOut | null) => {
        if (!entry || nestedSeqRef.current !== seq) return;
        if (visitedLemmas.has(entry.lemma)) return;
        onDrillWord(surfaceKey, entry);
      };

      if (preloaded) {
        finish(preloaded);
        return;
      }

      const cached = getCachedWordLookup(surfaceKey);
      if (cached !== undefined) {
        finish(cached);
        return;
      }

      void fetchWordLookupCached(surfaceKey).then(finish);
    },
    [canDrill, visitedLemmas, onDrillWord]
  );

  const handleNestedWordEnter = useCallback(
    (surfaceKey: string, entry: LookupWordOut | null) => {
      if (!canDrill) return;
      clearNestedTimer();
      const seq = ++nestedSeqRef.current;
      setHoveredNestedKey(surfaceKey);
      nestedDwellTimerRef.current = window.setTimeout(() => {
        nestedDwellTimerRef.current = null;
        resolveAndDrill(surfaceKey, entry, seq);
      }, NESTED_DWELL_MS);
    },
    [canDrill, clearNestedTimer, resolveAndDrill]
  );

  const handleNestedWordLeave = useCallback(() => {
    clearNestedTimer();
    setHoveredNestedKey(null);
  }, [clearNestedTimer]);

  const handleNestedWordClick = useCallback(
    (surfaceKey: string, entry: LookupWordOut | null) => {
      if (!canDrill) return;
      clearNestedTimer();
      const seq = ++nestedSeqRef.current;
      resolveAndDrill(surfaceKey, entry, seq);
    },
    [canDrill, clearNestedTimer, resolveAndDrill]
  );

  const filteredNestedMap = useMemo(() => {
    if (!canDrill || !current) return {};
    const filtered: Record<string, LookupWordOut> = {};
    for (const [k, v] of Object.entries(nestedMap)) {
      if (!visitedLemmas.has(v.lemma)) {
        filtered[k] = v;
      }
    }
    return filtered;
  }, [canDrill, current, nestedMap, visitedLemmas]);

  if (!current) return null;

  const { entry, surface } = current;
  const showSurfaceHint =
    surface.toLowerCase() !== entry.lemma.toLowerCase() &&
    surface.toLowerCase() !== entry.display_word.toLowerCase();

  return createPortal(
    <div
      ref={popoverRef}
      className={`word-lookup-popover is-${coords.placement}${coords.ready ? " is-ready" : ""}`}
      role="tooltip"
      style={{
        left: `${coords.left}px`,
        top: `${coords.top}px`,
        ["--popover-arrow-x" as string]: `${coords.arrowLeft}px`,
      }}
      onPointerEnter={onPopoverEnter}
      onPointerLeave={onPopoverLeave}
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => e.stopPropagation()}
    >
      {previous && (
        <button
          type="button"
          className="word-lookup-back"
          onClick={(e) => {
            e.stopPropagation();
            onBack();
          }}
        >
          ← {previous.entry.display_word || previous.entry.lemma}
        </button>
      )}

      <div className="word-lookup-header">
        <span className="word-lookup-lemma">
          {entry.display_word || entry.lemma}
        </span>
        {entry.ipa && <span className="word-lookup-ipa">{entry.ipa}</span>}
        {showSurfaceHint && (
          <span className="word-lookup-surface">from “{surface}”</span>
        )}
      </div>

      <div className="word-lookup-body">
        {entry.entries.map((group, gIdx) => (
          <div key={`${group.pos}-${gIdx}`} className="word-lookup-group">
            <div className="word-lookup-pos">{group.pos}</div>
            <ol className="word-lookup-senses">
              {group.senses.map((sense, sIdx) => (
                <li key={sIdx} className="word-lookup-sense">
                  {sense.tags.length > 0 && (
                    <span className="word-lookup-tags">
                      {sense.tags.slice(0, 2).map((tag) => (
                        <span key={tag} className="word-lookup-tag">
                          {tag}
                        </span>
                      ))}
                    </span>
                  )}
                  <GlossText
                    text={sense.gloss}
                    lookupMap={filteredNestedMap}
                    excludeLemma={entry.lemma}
                    activeKey={hoveredNestedKey}
                    onWordEnter={handleNestedWordEnter}
                    onWordLeave={handleNestedWordLeave}
                    onWordClick={handleNestedWordClick}
                  />
                </li>
              ))}
            </ol>
          </div>
        ))}
      </div>
    </div>,
    document.body
  );
}
