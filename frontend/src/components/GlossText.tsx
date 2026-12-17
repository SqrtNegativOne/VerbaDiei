import { Fragment, useMemo, type MouseEvent, type PointerEvent } from "react";
import type { LookupWordOut } from "../types/api";
import { isInteractiveGlossToken } from "../utils/wordLookup";

const TOKEN_RE = /[A-Za-z]+(?:['’-][A-Za-z]+)*/g;

const NON_POSSESSIVE_S = new Set([
  "it's",
  "that's",
  "what's",
  "who's",
  "he's",
  "she's",
  "there's",
  "here's",
  "where's",
  "let's",
  "how's",
]);

function normalizeToken(raw: string): string {
  const lower = raw.replace(/’/g, "'").toLowerCase();
  if (lower.endsWith("'s") && !NON_POSSESSIVE_S.has(lower) && lower.length > 3) {
    return lower.slice(0, -2);
  }
  return lower;
}

interface TextSegment {
  text: string;
  lookupKey: string | null;
  entry: LookupWordOut | null;
  notable: boolean;
}

function segmentText(
  text: string,
  lookupMap: Record<string, LookupWordOut>,
  excludeLemma?: string | null
): TextSegment[] {
  if (!text) {
    return [{ text, lookupKey: null, entry: null, notable: false }];
  }

  const segments: TextSegment[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(TOKEN_RE)) {
    const start = match.index ?? 0;
    const raw = match[0];

    if (start > lastIndex) {
      segments.push({
        text: text.slice(lastIndex, start),
        lookupKey: null,
        entry: null,
        notable: false,
      });
    }

    const fullKey = normalizeToken(raw);
    const directEntry = lookupMap[fullKey];
    if (directEntry) {
      segments.push({
        text: raw,
        lookupKey: fullKey,
        entry: directEntry,
        notable: true,
      });
    } else if (raw.includes("-")) {
      const parts = raw.split(/(-)/);
      for (const part of parts) {
        if (!part) continue;
        if (part === "-") {
          segments.push({
            text: part,
            lookupKey: null,
            entry: null,
            notable: false,
          });
          continue;
        }
        const partKey = normalizeToken(part);
        const partEntry = lookupMap[partKey];
        if (partEntry) {
          segments.push({
            text: part,
            lookupKey: partKey,
            entry: partEntry,
            notable: true,
          });
        } else if (isInteractiveGlossToken(partKey, excludeLemma)) {
          segments.push({
            text: part,
            lookupKey: partKey,
            entry: null,
            notable: false,
          });
        } else {
          segments.push({
            text: part,
            lookupKey: null,
            entry: null,
            notable: false,
          });
        }
      }
    } else if (isInteractiveGlossToken(fullKey, excludeLemma)) {
      segments.push({
        text: raw,
        lookupKey: fullKey,
        entry: null,
        notable: false,
      });
    } else {
      segments.push({
        text: raw,
        lookupKey: null,
        entry: null,
        notable: false,
      });
    }

    lastIndex = start + raw.length;
  }

  if (lastIndex < text.length) {
    segments.push({
      text: text.slice(lastIndex),
      lookupKey: null,
      entry: null,
      notable: false,
    });
  }

  return segments;
}

export interface GlossTextProps {
  text: string;
  lookupMap: Record<string, LookupWordOut>;
  excludeLemma?: string | null;
  activeKey?: string | null;
  onWordEnter: (
    surfaceKey: string,
    entry: LookupWordOut | null,
    targetEl: HTMLElement
  ) => void;
  onWordLeave: (surfaceKey: string) => void;
  onWordClick?: (
    surfaceKey: string,
    entry: LookupWordOut | null,
    targetEl: HTMLElement
  ) => void;
}

export function GlossText({
  text,
  lookupMap,
  excludeLemma,
  activeKey,
  onWordEnter,
  onWordLeave,
  onWordClick,
}: GlossTextProps) {
  const segments = useMemo(
    () => segmentText(text, lookupMap, excludeLemma),
    [text, lookupMap, excludeLemma]
  );

  return (
    <>
      {segments.map((seg, idx) => {
        if (!seg.lookupKey) {
          return <Fragment key={idx}>{seg.text}</Fragment>;
        }

        const key = seg.lookupKey;
        const entry = seg.entry;
        const isActive = activeKey === key;

        const handlePointerEnter = (e: PointerEvent<HTMLSpanElement>) => {
          if (e.pointerType === "touch") return;
          onWordEnter(key, entry, e.currentTarget);
        };

        const handlePointerLeave = (e: PointerEvent<HTMLSpanElement>) => {
          if (e.pointerType === "touch") return;
          onWordLeave(key);
        };

        const handleClick = (e: MouseEvent<HTMLSpanElement>) => {
          if (!onWordClick) return;
          e.stopPropagation();
          onWordClick(key, entry, e.currentTarget);
        };

        return (
          <span
            key={idx}
            className={`gloss-word ${seg.notable ? "is-notable" : "is-any"}${isActive ? " is-active" : ""}`}
            data-lookup-word={key}
            onPointerEnter={handlePointerEnter}
            onPointerLeave={handlePointerLeave}
            onClick={handleClick}
          >
            {seg.text}
          </span>
        );
      })}
    </>
  );
}
