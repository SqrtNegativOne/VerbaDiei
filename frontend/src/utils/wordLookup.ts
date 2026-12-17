import { lookupSingleWord } from "../api/client";
import type { LookupWordOut } from "../types/api";

/**
 * Basic English function stopwords that should not open hover popovers on
 * demand inside definitions & examples. Meaningful content words (length >= 3)
 * outside this set can all be hovered or clicked to look up on demand.
 */
export const BASIC_STOPWORDS: ReadonlySet<string> = new Set([
  "the",
  "and",
  "for",
  "with",
  "that",
  "this",
  "from",
  "into",
  "onto",
  "upon",
  "about",
  "above",
  "across",
  "after",
  "again",
  "against",
  "all",
  "almost",
  "along",
  "already",
  "also",
  "although",
  "always",
  "among",
  "amongst",
  "another",
  "any",
  "anybody",
  "anyone",
  "anything",
  "anywhere",
  "are",
  "aren't",
  "around",
  "away",
  "because",
  "been",
  "before",
  "behind",
  "being",
  "below",
  "beneath",
  "beside",
  "besides",
  "between",
  "beyond",
  "both",
  "but",
  "can",
  "can't",
  "cannot",
  "could",
  "couldn't",
  "did",
  "didn't",
  "does",
  "doesn't",
  "doing",
  "don't",
  "done",
  "down",
  "during",
  "each",
  "either",
  "else",
  "enough",
  "etc",
  "even",
  "ever",
  "every",
  "everybody",
  "everyone",
  "everything",
  "everywhere",
  "except",
  "few",
  "had",
  "hadn't",
  "has",
  "hasn't",
  "have",
  "haven't",
  "having",
  "he'd",
  "he'll",
  "he's",
  "her",
  "here",
  "here's",
  "hers",
  "herself",
  "him",
  "himself",
  "his",
  "how",
  "how's",
  "however",
  "i'd",
  "i'll",
  "i'm",
  "i've",
  "indeed",
  "inside",
  "instead",
  "isn't",
  "it's",
  "its",
  "itself",
  "just",
  "let",
  "let's",
  "may",
  "maybe",
  "might",
  "mine",
  "more",
  "most",
  "mostly",
  "much",
  "must",
  "mustn't",
  "myself",
  "near",
  "neither",
  "never",
  "nobody",
  "none",
  "nor",
  "not",
  "nothing",
  "now",
  "off",
  "often",
  "once",
  "one",
  "ones",
  "only",
  "other",
  "others",
  "otherwise",
  "our",
  "ours",
  "ourselves",
  "out",
  "outside",
  "over",
  "own",
  "perhaps",
  "quite",
  "rather",
  "really",
  "same",
  "self",
  "several",
  "shall",
  "she",
  "she'd",
  "she'll",
  "she's",
  "should",
  "shouldn't",
  "since",
  "some",
  "somebody",
  "someone",
  "something",
  "sometimes",
  "somewhere",
  "soon",
  "still",
  "such",
  "than",
  "that's",
  "their",
  "theirs",
  "them",
  "themselves",
  "then",
  "there",
  "there's",
  "therefore",
  "these",
  "they",
  "they'd",
  "they'll",
  "they're",
  "they've",
  "those",
  "though",
  "three",
  "through",
  "throughout",
  "thus",
  "together",
  "too",
  "toward",
  "towards",
  "two",
  "under",
  "unless",
  "until",
  "very",
  "was",
  "wasn't",
  "we'd",
  "we'll",
  "we're",
  "we've",
  "well",
  "were",
  "weren't",
  "what",
  "what's",
  "whatever",
  "when",
  "whenever",
  "where",
  "where's",
  "whereas",
  "wherever",
  "whether",
  "which",
  "while",
  "who",
  "who's",
  "whoever",
  "whom",
  "whose",
  "why",
  "will",
  "within",
  "without",
  "won't",
  "would",
  "wouldn't",
  "yet",
  "you",
  "you'd",
  "you'll",
  "you're",
  "you've",
  "your",
  "yours",
  "yourself",
  "yourselves",
]);

function isSimpleInflectionOf(surface: string, base: string): boolean {
  if (surface === base) return true;
  if (
    surface === `${base}s` ||
    surface === `${base}es` ||
    surface === `${base}ed` ||
    surface === `${base}d` ||
    surface === `${base}ing` ||
    surface === `${base}er` ||
    surface === `${base}est`
  ) {
    return true;
  }
  if (base.endsWith("e") && base.length > 2) {
    const stem = base.slice(0, -1);
    if (surface === `${stem}ing` || surface === `${base}d`) return true;
  }
  if (base.endsWith("y") && base.length > 2) {
    const stem = base.slice(0, -1);
    if (
      surface === `${stem}ies` ||
      surface === `${stem}ied` ||
      surface === `${stem}ier` ||
      surface === `${stem}iest`
    ) {
      return true;
    }
  }
  return false;
}

export function isInteractiveGlossToken(
  normalized: string,
  excludeLemma?: string | null
): boolean {
  if (normalized.length < 3) return false;
  if (normalized.includes("'")) return false;
  if (!/^[a-z]+(?:-[a-z]+)*$/.test(normalized)) return false;
  if (BASIC_STOPWORDS.has(normalized)) return false;
  if (excludeLemma) {
    const root = excludeLemma.trim().toLowerCase();
    if (root && isSimpleInflectionOf(normalized, root)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Shared client-side in-memory cache for GET /api/lookup?word=...
// ---------------------------------------------------------------------------

const MAX_WORD_CACHE_SIZE = 500;
const singleWordCache = new Map<string, LookupWordOut | null>();
const inFlightLookups = new Map<string, Promise<LookupWordOut | null>>();

function storeCache(key: string, value: LookupWordOut | null): void {
  if (singleWordCache.has(key)) {
    singleWordCache.delete(key);
  }
  singleWordCache.set(key, value);
  while (singleWordCache.size > MAX_WORD_CACHE_SIZE) {
    const oldest = singleWordCache.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    singleWordCache.delete(oldest);
  }
}

export function seedWordLookupCache(
  words: Record<string, LookupWordOut>
): void {
  for (const [k, entry] of Object.entries(words)) {
    storeCache(k.toLowerCase(), entry);
  }
}

export function getCachedWordLookup(
  word: string
): LookupWordOut | null | undefined {
  const key = word.toLowerCase();
  if (!singleWordCache.has(key)) return undefined;
  return singleWordCache.get(key) ?? null;
}

export function fetchWordLookupCached(
  word: string
): Promise<LookupWordOut | null> {
  const key = word.toLowerCase();
  if (singleWordCache.has(key)) {
    return Promise.resolve(singleWordCache.get(key) ?? null);
  }

  const pending = inFlightLookups.get(key);
  if (pending) {
    return pending;
  }

  const promise = lookupSingleWord(key)
    .then((res) => {
      const entry = res.found && res.word ? res.word : null;
      storeCache(key, entry);
      return entry;
    })
    .catch(() => null)
    .finally(() => {
      inFlightLookups.delete(key);
    });

  inFlightLookups.set(key, promise);
  return promise;
}
