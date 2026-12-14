"""Inline dictionary lookup for unfamiliar/unique words inside Wiktionary definitions.

Given definition or example-sentence texts from a card back, this service:
  1. Extracts candidate alphabetic/hyphenated surface tokens (preserving contractions).
  2. Batch-resolves tokens against `CatalogDB` (`cards.lemma` + `inflections` +
     lightweight regular-inflection fallback).
  3. Filters out stopwords, common dictionary meta-words, regular inflections of
     common base lemmas, the card's own lemma, and everyday high-frequency words,
     combining Ghent prevalence, wordfreq Zipf, and the user's personalized Bayesian
     IRT `P(know)` estimate.
  4. Returns concise multi-POS dictionary entries ready for instant hover popovers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re

from verbadiei.db.catalog_schema import CardRecord, CatalogDB, SenseRecord
from verbadiei.engine.irt import IRTConfig, IRTState, expected_p_know_batch

# Keep contractions/possessives attached so "don't" doesn't split into "don"
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")

_STUB_GLOSS_RE = re.compile(
    r"^(?:alternative|archaic|obsolete|dated|uk|us|british|american|nonstandard|"
    r"standard|misspelling|eye dialect|pronunciation)\s+(?:spelling|form|capitalization|"
    r"case form|letter-case form)\s+of\b",
    re.IGNORECASE,
)

# Common English function words + frequent dictionary meta-vocabulary that should
# never auto-trigger a hover definition popover.
_EXCLUDED_COMMON_WORDS: frozenset[str] = frozenset(
    {
        # Function words & pronouns
        "a", "about", "above", "across", "after", "again", "against", "all",
        "almost", "alone", "along", "already", "also", "although", "always",
        "am", "among", "amongst", "an", "and", "another", "any", "anybody",
        "anyone", "anything", "anywhere", "are", "aren't", "around", "as",
        "at", "away", "back", "be", "became", "because", "become", "becomes",
        "becoming", "been", "before", "behind", "being", "below", "beneath",
        "beside", "besides", "between", "beyond", "both", "but", "by", "can",
        "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
        "doesn't", "doing", "don't", "done", "down", "during", "each", "either",
        "else", "enough", "etc", "even", "ever", "every", "everybody", "everyone",
        "everything", "everywhere", "except", "few", "first", "for", "from",
        "further", "get", "gets", "getting", "give", "given", "gives", "giving",
        "go", "goes", "going", "gone", "good", "got", "had", "hadn't", "has",
        "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's",
        "her", "here", "here's", "hers", "herself", "him", "himself", "his",
        "how", "however", "i", "i'd", "i'll", "i'm", "i've", "if", "in",
        "indeed", "inside", "instead", "into", "is", "isn't", "it", "it's",
        "its", "itself", "just", "keep", "kept", "know", "known", "knows",
        "last", "least", "less", "let", "let's", "like", "likely", "little",
        "long", "look", "made", "make", "makes", "making", "many", "may",
        "maybe", "me", "might", "mine", "more", "most", "mostly", "much",
        "must", "mustn't", "my", "myself", "near", "neither", "never", "new",
        "next", "no", "nobody", "none", "nor", "not", "nothing", "now", "of",
        "off", "often", "old", "on", "once", "one", "ones", "only", "onto",
        "or", "other", "others", "otherwise", "our", "ours", "ourselves", "out",
        "outside", "over", "own", "perhaps", "put", "quite", "rather", "really",
        "same", "say", "saying", "says", "second", "see", "seem", "seemed",
        "seems", "seen", "self", "several", "shall", "she", "she'd", "she'll",
        "she's", "should", "shouldn't", "show", "shown", "shows", "since", "so",
        "some", "somebody", "someone", "something", "sometimes", "somewhere",
        "soon", "still", "such", "take", "taken", "takes", "taking", "tell",
        "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
        "then", "there", "there's", "therefore", "these", "they", "they'd",
        "they'll", "they're", "they've", "thing", "things", "think", "third",
        "this", "those", "though", "three", "through", "throughout", "thus",
        "to", "together", "too", "toward", "towards", "two", "under", "unless",
        "until", "up", "upon", "us", "use", "used", "using", "usually", "very",
        "want", "was", "wasn't", "way", "ways", "we", "we'd", "we'll", "we're",
        "we've", "well", "went", "were", "weren't", "what", "what's", "whatever",
        "when", "whenever", "where", "where's", "whereas", "wherever", "whether",
        "which", "while", "who", "who's", "whoever", "whom", "whose", "why",
        "will", "with", "within", "without", "won't", "work", "would",
        "wouldn't", "yet", "you", "you'd", "you'll", "you're", "you've", "your",
        "yours", "yourself", "yourselves",
        # Frequent Wiktionary definition meta-words & basic everyday vocabulary
        "act", "action", "actions", "activity", "alternative", "amount", "animal",
        "area", "back", "bad", "base", "basic", "become", "beginning", "big",
        "body", "book", "bring", "build", "call", "called", "capable", "case",
        "cause", "caused", "causes", "causing", "certain", "change", "changed",
        "character", "characterized", "child", "children", "city", "class",
        "clear", "close", "color", "colour", "come", "comes", "coming", "common",
        "commonly", "complete", "condition", "connected", "consisting", "contain",
        "containing", "contains", "control", "country", "course", "cover",
        "covered", "create", "created", "cut", "dark", "data", "day", "days",
        "dead", "deep", "degree", "denoting", "described", "describing",
        "design", "different", "difficult", "direct", "direction", "distance",
        "draw", "drink", "drive", "early", "earth", "easy", "eat", "edge",
        "effect", "end", "english", "enter", "equal", "especially", "event",
        "example", "exist", "existing", "express", "expressing", "eye", "eyes",
        "face", "fact", "fall", "family", "far", "fast", "feel", "feeling",
        "female", "field", "figure", "fill", "filled", "final", "find", "fine",
        "fire", "fixed", "flat", "floor", "flow", "follow", "following", "food",
        "foot", "force", "form", "formed", "forms", "found", "four", "free",
        "front", "full", "function", "future", "game", "general", "generally",
        "glass", "great", "green", "ground", "group", "grow", "growing", "half",
        "hand", "hands", "happen", "happening", "hard", "head", "hear", "heart",
        "heat", "heavy", "help", "high", "higher", "highest", "history", "hold",
        "holding", "hole", "home", "hot", "hour", "house", "human", "idea",
        "image", "important", "include", "including", "increase", "indicating",
        "individual", "information", "inside", "instance", "interest", "item",
        "join", "joined", "kind", "kinds", "land", "language", "large", "larger",
        "largest", "late", "later", "law", "lay", "lead", "leading", "learn",
        "leave", "left", "leg", "length", "letter", "level", "life", "light",
        "line", "lines", "list", "live", "living", "local", "location", "longer",
        "loose", "lose", "loss", "loud", "love", "low", "lower", "lowest",
        "machine", "main", "major", "male", "man", "manner", "mark", "marked",
        "mass", "material", "matter", "mean", "meaning", "means", "measure",
        "member", "men", "metal", "method", "middle", "mind", "minute", "modern",
        "moment", "money", "month", "morning", "mother", "motion", "mouth",
        "move", "moved", "movement", "moving", "music", "name", "named",
        "narrow", "natural", "nature", "necessary", "neck", "need", "night",
        "noise", "normal", "normally", "north", "note", "noun", "number",
        "object", "obtain", "occur", "occurring", "open", "opening", "opposite",
        "order", "ordinary", "original", "originally", "other", "outer", "page",
        "pain", "pair", "paper", "parent", "part", "participle", "particular",
        "particularly", "parts", "pass", "passing", "past", "path", "pattern",
        "pay", "people", "period", "person", "personal", "persons", "pertaining",
        "physical", "pick", "picture", "piece", "place", "placed", "plain",
        "plan", "plant", "plants", "play", "playing", "plural", "point",
        "pointed", "points", "poor", "popular", "position", "possible", "power",
        "practice", "present", "press", "pressure", "prevent", "price", "private",
        "problem", "process", "produce", "produced", "producing", "product",
        "proper", "property", "protect", "provide", "public", "pull", "purpose",
        "push", "quality", "quantity", "question", "quick", "quickly", "quiet",
        "raise", "range", "rate", "reach", "read", "ready", "real", "reason",
        "receive", "recent", "record", "red", "reduce", "refer", "reference",
        "referring", "regard", "region", "regular", "related", "relating",
        "relation", "release", "remain", "remaining", "remove", "removed",
        "repeat", "repeated", "replace", "report", "represent", "representing",
        "require", "required", "resembling", "rest", "result", "resulting",
        "return", "rich", "right", "ring", "rise", "river", "road", "rock",
        "role", "roll", "room", "root", "rough", "round", "row", "rule", "run",
        "running", "safe", "salt", "sand", "scale", "school", "science", "sea",
        "search", "season", "seat", "section", "send", "sense", "sentence",
        "separate", "series", "serious", "serve", "service", "set", "setting",
        "seven", "shape", "shaped", "share", "sharp", "sheet", "shell", "shift",
        "ship", "short", "shot", "shoulder", "side", "sides", "sight", "sign",
        "signal", "similar", "simple", "simply", "single", "singular", "sit",
        "site", "situation", "six", "size", "skin", "sky", "sleep", "slightly",
        "slip", "slow", "slowly", "small", "smaller", "smallest", "smell",
        "smooth", "snow", "social", "society", "soft", "soil", "solid", "solve",
        "song", "sort", "sound", "sounds", "source", "south", "space", "speak",
        "speaking", "special", "specific", "specifically", "speech", "speed",
        "spell", "spelling", "spend", "spirit", "split", "spoken", "sport",
        "spot", "spread", "spring", "square", "stage", "stand", "standard",
        "standing", "star", "start", "state", "statement", "station", "stay",
        "steam", "steel", "step", "stick", "stone", "stop", "store", "storm",
        "story", "straight", "strange", "stream", "street", "strength", "stretch",
        "strike", "string", "strong", "structure", "student", "study", "style",
        "subject", "substance", "success", "sudden", "suddenly", "suffer",
        "sugar", "suggest", "suit", "summer", "sun", "supply", "support", "sure",
        "surface", "surround", "sweet", "swim", "symbol", "system", "table",
        "tail", "talk", "tall", "taste", "tax", "teach", "team", "tear", "teeth",
        "temperature", "ten", "tend", "term", "terms", "test", "text", "thick",
        "thin", "thought", "thousand", "thread", "throw", "tie", "tight", "time",
        "times", "tiny", "tip", "title", "today", "toe", "tone", "tongue",
        "tool", "tooth", "top", "total", "touch", "town", "track", "trade",
        "tradition", "traditional", "train", "travel", "treat", "tree", "trees",
        "trial", "trip", "trouble", "true", "trust", "truth", "try", "tube",
        "turn", "turned", "turning", "type", "types", "typical", "typically",
        "understand", "unit", "united", "upper", "urban", "usage", "useful",
        "user", "usual", "valley", "value", "various", "verb", "version", "view",
        "village", "visit", "voice", "volume", "wait", "walk", "wall", "war",
        "warm", "wash", "waste", "watch", "water", "wave", "weak", "wear",
        "weather", "web", "week", "weight", "west", "wet", "wheel", "white",
        "whole", "wide", "wife", "wild", "wind", "window", "wine", "wing",
        "winter", "wire", "wise", "wish", "woman", "women", "wood", "wooden",
        "word", "words", "worker", "working", "world", "worth", "write",
        "writing", "written", "wrong", "yard", "year", "years", "yellow", "young",
        "zero",
    }
)

# Contractions whose trailing "'s" is NOT a noun possessive
_NON_POSSESSIVE_S = frozenset(
    {
        "it's", "that's", "what's", "who's", "he's", "she's",
        "there's", "here's", "where's", "let's", "how's",
    }
)

# Rarity / uniqueness thresholds calibrated against the 125k Ghent+Kaikki catalog:
#   - Words with zipf >= 4.50 are always everyday core English (excluded).
#   - Words with zipf < 3.80 are eligible if prevalence_z <= 2.15 or zipf <= 3.30.
#   - Personalized IRT override: if the user's E[P(know | w, theta)] < 0.85 and
#     zipf < 4.50, also unlock the word so learners at lower theta get help on
#     unfamiliar intermediate words.
_HARD_COMMON_ZIPF = 4.50
_CORE_COMMON_ZIPF = 3.80
_DISTINCTIVE_ZIPF = 3.30
_DISTINCTIVE_PREV_Z = 2.15
_PERSONALIZED_PKNOW_MAX = 0.85

# 3-letter words are only eligible if genuinely rare (e.g., "awl", "fen", "ire", "wry")
_SHORT_WORD_MAX_Z = 1.20
_SHORT_WORD_MAX_ZIPF = 2.80

_MAX_POS_GROUPS = 2
_MAX_SENSES_PER_POS = 3
_MAX_TOTAL_SENSES = 4
_MAX_TOKENS_PER_REQUEST = 400


@dataclass(frozen=True)
class LookupSenseSummary:
    """Concise dictionary sense returned inside a hover popover."""

    gloss: str
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LookupPosGroup:
    """Part-of-speech grouping inside a hover definition entry."""

    pos: str
    ipa: str | None
    senses: list[LookupSenseSummary] = field(default_factory=list)


@dataclass(frozen=True)
class LookupWordEntry:
    """Concise dictionary definition payload for a single hovered word."""

    lemma: str
    display_word: str
    ipa: str | None
    prevalence_z: float
    entries: list[LookupPosGroup] = field(default_factory=list)


def _normalize_apostrophe(token: str) -> str:
    return token.replace("’", "'").strip().lower()


def _strip_possessive(token: str) -> str:
    if token.endswith("'s") and token not in _NON_POSSESSIVE_S and len(token) > 3:
        return token[:-2]
    return token


def _extract_candidate_tokens(texts: Sequence[str]) -> list[str]:
    """Extract unique normalized lookup keys (including hyphen-split components)."""
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(raw: str) -> None:
        tok = _strip_possessive(_normalize_apostrophe(raw))
        if not tok or len(tok) < 3 or tok in seen:
            return
        seen.add(tok)
        ordered.append(tok)

    for text in texts:
        if not text:
            continue
        for match in _TOKEN_RE.finditer(text):
            raw = match.group(0)
            _add(raw)
            if "-" in raw:
                for part in raw.split("-"):
                    if part:
                        _add(part)
            if len(ordered) >= _MAX_TOKENS_PER_REQUEST:
                return ordered
    return ordered


def _regular_stem_candidates(token: str) -> list[str]:
    """Lightweight English regular-inflection stem candidates as fallback."""
    if not token.isalpha() or len(token) < 4:
        return []
    cands: list[str] = []

    def _push(stem: str) -> None:
        if len(stem) >= 3 and stem != token and stem not in cands:
            cands.append(stem)

    if token.endswith("ies") and len(token) > 4:
        _push(token[:-3] + "y")
    if token.endswith("ied") and len(token) > 4:
        _push(token[:-3] + "y")
    if token.endswith("es") and len(token) > 4:
        _push(token[:-2])
        _push(token[:-1])
    elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        _push(token[:-1])
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        _push(stem)
        _push(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            _push(stem[:-1])
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        _push(stem)
        _push(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            _push(stem[:-1])
    if token.endswith("er") and len(token) > 4:
        stem = token[:-2]
        _push(stem)
        _push(stem + "e")
        if stem.endswith("i"):
            _push(stem[:-1] + "y")
    if token.endswith("est") and len(token) > 5:
        stem = token[:-3]
        _push(stem)
        _push(stem + "e")
        if stem.endswith("i"):
            _push(stem[:-1] + "y")
    return cands


def _is_regular_inflection_of(surface: str, base: str) -> bool:
    """Return True if `surface` is a transparent regular inflection of `base`."""
    if surface == base or not surface.isalpha() or not base.isalpha():
        return False
    if surface in {
        f"{base}s",
        f"{base}es",
        f"{base}ed",
        f"{base}d",
        f"{base}ing",
        f"{base}er",
        f"{base}est",
    }:
        return True
    if base.endswith("e") and len(base) > 2:
        if surface in {f"{base[:-1]}ing", f"{base}d", f"{base}r", f"{base}st"}:
            return True
    if base.endswith("y") and len(base) > 2:
        if surface in {
            f"{base[:-1]}ies",
            f"{base[:-1]}ied",
            f"{base[:-1]}ier",
            f"{base[:-1]}iest",
        }:
            return True
    if len(base) >= 3:
        doubled = base + base[-1]
        if surface in {f"{doubled}ed", f"{doubled}ing", f"{doubled}er", f"{doubled}est"}:
            return True
    return False


def _lemma_stats(cards: Sequence[CardRecord]) -> tuple[float, float, float]:
    """Return `(max_prevalence_z, max_zipf, max_importance)` across a lemma's cards."""
    max_z = max(c.prevalence_z for c in cards)
    max_zipf = max(c.zipf for c in cards)
    max_imp = max(c.importance for c in cards)
    return max_z, max_zipf, max_imp


def _is_unique_enough(
    *,
    surface: str,
    lemma: str,
    prevalence_z: float,
    zipf: float,
    p_know: float | None,
) -> bool:
    """Decide whether a word is distinctive/unfamiliar enough for auto hover-lookup."""
    if surface in _EXCLUDED_COMMON_WORDS or lemma in _EXCLUDED_COMMON_WORDS:
        return False
    if "'" in surface or "'" in lemma:
        return False
    if len(surface) < 3 or len(lemma) < 3:
        return False

    # Very short 3-letter words only trigger if genuinely rare (e.g., "awl", "fen", "ire")
    if len(surface) == 3 or len(lemma) == 3:
        if prevalence_z > _SHORT_WORD_MAX_Z:
            return False
        if zipf > 0.0 and zipf > _SHORT_WORD_MAX_ZIPF:
            return False
        return True

    # Everyday high-frequency core vocabulary never auto-triggers
    if zipf >= _HARD_COMMON_ZIPF:
        return False

    # Distinctive by prevalence or corpus frequency
    if zipf < _CORE_COMMON_ZIPF:
        if prevalence_z <= _DISTINCTIVE_PREV_Z:
            return True
        if 0.0 < zipf <= _DISTINCTIVE_ZIPF:
            return True

    # Personalized IRT check: lower-vocab users also get help on words they're less likely to know
    if p_know is not None and p_know < _PERSONALIZED_PKNOW_MAX:
        return True

    return False


def _pick_best_lemma(
    surface: str,
    candidate_lemmas: Sequence[str],
    cards_by_lemma: dict[str, list[CardRecord]],
) -> str | None:
    """Choose the most appropriate catalog lemma for `surface`.

    Guards against regular plurals/inflections colliding with obscure lexicalized
    plural cards (e.g. "parts" -> prefer standard lemma "part" over obscure "parts",
    "cords" -> prefer "cord" over "cords"), while preserving genuinely distinct
    irregular/lexicalized forms (e.g. "wrought" stays "wrought", not "work").
    """
    available = [lem for lem in candidate_lemmas if lem in cards_by_lemma]
    if not available:
        return None
    if len(available) == 1:
        return available[0]

    exact = surface if surface in cards_by_lemma else None
    if exact is not None:
        exact_z, exact_zipf, exact_imp = _lemma_stats(cards_by_lemma[exact])
        # Check whether `surface` is a regular inflection of a substantially more standard base
        for other in available:
            if other == exact:
                continue
            if _is_regular_inflection_of(surface, other):
                other_z, other_zipf, other_imp = _lemma_stats(cards_by_lemma[other])
                if other in _EXCLUDED_COMMON_WORDS or (
                    other_z >= exact_z + 0.35
                    or other_zipf >= exact_zipf + 0.5
                    or other_imp > exact_imp * 1.4
                ):
                    return other
        return exact

    # No exact match: pick the most standard/common base lemma
    return max(
        available,
        key=lambda lem: (
            _lemma_stats(cards_by_lemma[lem])[2],
            _lemma_stats(cards_by_lemma[lem])[0],
            -len(lem),
        ),
    )


_POS_PRIORITY: dict[str, int] = {
    "noun": 0,
    "verb": 1,
    "adj": 2,
    "adv": 3,
}


def _build_entry_for_lemma(
    lemma: str,
    cards: Sequence[CardRecord],
    senses_by_card: dict[str, list[SenseRecord]],
    *,
    allow_stub_fallback: bool = False,
) -> LookupWordEntry | None:
    """Build a compact multi-POS dictionary summary for `lemma`."""
    if not cards:
        return None

    # Sort cards: primary clusters first, then lowest etymology/cluster, highest importance
    ordered_cards = sorted(
        cards,
        key=lambda c: (
            1 if c.unlock_after_card_id is not None else 0,
            c.etymology_num,
            c.cluster_idx,
            -c.importance,
            _POS_PRIORITY.get(c.pos, 9),
            c.card_id,
        ),
    )

    best_ipa: str | None = None
    best_display: str = ordered_cards[0].display_text
    max_z = max(c.prevalence_z for c in ordered_cards)

    # Group cards by POS and gather substantive senses per POS
    cards_by_pos: dict[str, list[CardRecord]] = {}
    for card in ordered_cards:
        if card.ipa and best_ipa is None:
            best_ipa = card.ipa
        cards_by_pos.setdefault(card.pos, []).append(card)

    pos_candidates: list[tuple[tuple[int, int, int], LookupPosGroup]] = []
    for pos, pos_cards in cards_by_pos.items():
        pos_ipa = next((c.ipa for c in pos_cards if c.ipa), None)
        substantive: list[LookupSenseSummary] = []
        fallback_stubs: list[LookupSenseSummary] = []
        seen_glosses: set[str] = set()

        for card in pos_cards:
            for sense in senses_by_card.get(card.card_id, ()):
                gloss_clean = sense.gloss.strip()
                if not gloss_clean:
                    continue
                gloss_key = gloss_clean.lower()
                if gloss_key in seen_glosses:
                    continue
                seen_glosses.add(gloss_key)
                summary = LookupSenseSummary(
                    gloss=gloss_clean,
                    tags=list(sense.tags[:3]),
                )
                if _STUB_GLOSS_RE.match(gloss_clean):
                    fallback_stubs.append(summary)
                else:
                    substantive.append(summary)

        chosen = substantive if substantive else (fallback_stubs if allow_stub_fallback else [])
        if not chosen:
            continue

        # Rank POS groups with substantive definitions & richer primary senses first
        has_primary = 0 if any(c.unlock_after_card_id is None for c in pos_cards) else 1
        sort_key = (
            has_primary,
            0 if substantive else 1,
            -min(len(chosen), 4),
            _POS_PRIORITY.get(pos, 9),
        )
        pos_candidates.append(
            (sort_key, LookupPosGroup(pos=pos, ipa=pos_ipa, senses=chosen))
        )

    if not pos_candidates:
        return None

    pos_candidates.sort(key=lambda item: item[0])

    pos_groups: list[LookupPosGroup] = []
    total_senses = 0
    for _, group in pos_candidates:
        if len(pos_groups) >= _MAX_POS_GROUPS or total_senses >= _MAX_TOTAL_SENSES:
            break
        remaining = _MAX_TOTAL_SENSES - total_senses
        limit = min(_MAX_SENSES_PER_POS, remaining)
        selected = group.senses[:limit]
        if not selected:
            continue
        pos_groups.append(LookupPosGroup(pos=group.pos, ipa=group.ipa, senses=selected))
        total_senses += len(selected)

    if not pos_groups:
        return None

    return LookupWordEntry(
        lemma=lemma,
        display_word=best_display,
        ipa=best_ipa,
        prevalence_z=round(max_z, 4),
        entries=pos_groups,
    )


def analyze_gloss_words(
    catalog_db: CatalogDB,
    texts: Sequence[str],
    *,
    exclude_lemma: str | None = None,
    irt_state: IRTState | None = None,
    irt_config: IRTConfig | None = None,
) -> dict[str, LookupWordEntry]:
    """Identify unique-enough words in `texts` and return concise definitions.

    Returns a dict keyed by lowercase normalized surface token (e.g., ``"constituents"``
    or ``"larynx"``) mapped to its resolved `LookupWordEntry`.
    """
    tokens = _extract_candidate_tokens(texts)
    if not tokens:
        return {}

    excluded_root = exclude_lemma.strip().lower() if exclude_lemma else None

    # Pre-filter obvious stopwords before hitting SQLite
    candidate_tokens = [
        tok
        for tok in tokens
        if tok not in _EXCLUDED_COMMON_WORDS
        and (excluded_root is None or tok != excluded_root)
    ]
    if not candidate_tokens:
        return {}

    # 1. Batch resolve via CatalogDB (cards.lemma + inflections table)
    lemma_map = catalog_db.lookup_lemmas(candidate_tokens)

    # 2. Regular-inflection fallback for tokens not found in `inflections`
    unresolved = [tok for tok in candidate_tokens if tok not in lemma_map]
    if unresolved:
        stem_to_tokens: dict[str, list[str]] = {}
        for tok in unresolved:
            for stem in _regular_stem_candidates(tok):
                stem_to_tokens.setdefault(stem, []).append(tok)
        if stem_to_tokens:
            fallback_hits = catalog_db.lookup_lemmas(stem_to_tokens.keys())
            for tok in unresolved:
                for stem in _regular_stem_candidates(tok):
                    matched = fallback_hits.get(stem)
                    if matched:
                        lemma_map[tok] = matched
                        break

    if not lemma_map:
        return {}

    # 3. Batch load all candidate cards
    all_lemmas = list(
        dict.fromkeys(lem for lems in lemma_map.values() for lem in lems)
    )
    cards = catalog_db.get_cards_by_lemmas(all_lemmas)
    cards_by_lemma: dict[str, list[CardRecord]] = {}
    for card in cards:
        cards_by_lemma.setdefault(card.lemma, []).append(card)

    # 4. Pick best lemma for each surface token
    token_to_lemma: dict[str, str] = {}
    for tok in candidate_tokens:
        matched_lemmas = lemma_map.get(tok)
        if not matched_lemmas:
            continue
        best = _pick_best_lemma(tok, matched_lemmas, cards_by_lemma)
        if best is None:
            continue
        if excluded_root is not None and (
            best == excluded_root or _is_regular_inflection_of(tok, excluded_root)
        ):
            continue
        token_to_lemma[tok] = best

    if not token_to_lemma:
        return {}

    # 5. Compute personalized E[P(know | w, theta)] once per distinct lemma if IRT state available
    unique_lemmas = list(dict.fromkeys(token_to_lemma.values()))
    lemma_p_know: dict[str, float] = {}
    if irt_state is not None:
        cfg = irt_config if irt_config is not None else IRTConfig()
        zs = [_lemma_stats(cards_by_lemma[lem])[0] for lem in unique_lemmas]
        probs = expected_p_know_batch(irt_state, zs, cfg)
        lemma_p_know = {lem: float(p) for lem, p in zip(unique_lemmas, probs)}

    # 6. Keep only words that are "unique enough"
    notable_tokens: dict[str, str] = {}
    for tok, lem in token_to_lemma.items():
        max_z, max_zipf, _ = _lemma_stats(cards_by_lemma[lem])
        if _is_unique_enough(
            surface=tok,
            lemma=lem,
            prevalence_z=max_z,
            zipf=max_zipf,
            p_know=lemma_p_know.get(lem),
        ):
            notable_tokens[tok] = lem

    if not notable_tokens:
        return {}

    # 7. Batch load senses for the surviving lemmas only
    needed_card_ids = [
        card.card_id
        for lem in dict.fromkeys(notable_tokens.values())
        for card in cards_by_lemma[lem]
    ]
    senses_by_card = catalog_db.get_senses_for_cards(needed_card_ids)

    entry_by_lemma: dict[str, LookupWordEntry] = {}
    for lem in dict.fromkeys(notable_tokens.values()):
        built = _build_entry_for_lemma(lem, cards_by_lemma[lem], senses_by_card)
        if built is not None:
            entry_by_lemma[lem] = built

    return {
        tok: entry_by_lemma[lem]
        for tok, lem in notable_tokens.items()
        if lem in entry_by_lemma
    }


def lookup_single_word(
    catalog_db: CatalogDB,
    word: str,
) -> LookupWordEntry | None:
    """Directly look up a single word (regardless of rarity threshold)."""
    cleaned = _strip_possessive(_normalize_apostrophe(word))
    if not cleaned:
        return None

    lemma_map = catalog_db.lookup_lemmas([cleaned])
    matched = lemma_map.get(cleaned)
    if not matched:
        stems = _regular_stem_candidates(cleaned)
        if stems:
            hits = catalog_db.lookup_lemmas(stems)
            for stem in stems:
                if stem in hits:
                    matched = hits[stem]
                    break
    if not matched:
        return None

    cards = catalog_db.get_cards_by_lemmas(matched)
    cards_by_lemma: dict[str, list[CardRecord]] = {}
    for card in cards:
        cards_by_lemma.setdefault(card.lemma, []).append(card)

    best = _pick_best_lemma(cleaned, matched, cards_by_lemma)
    if best is None:
        return None

    senses_by_card = catalog_db.get_senses_for_cards(
        [c.card_id for c in cards_by_lemma[best]]
    )
    return _build_entry_for_lemma(
        best, cards_by_lemma[best], senses_by_card, allow_stub_fallback=True
    )
