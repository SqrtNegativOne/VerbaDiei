"""Book, PDF, EPUB, TXT, and Wiktionary Topic import service (SPEC.md §6.3)."""

from __future__ import annotations

import io
import math
import posixpath
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote
from uuid import uuid4

from verbadiei.db.catalog_schema import CardRecord, CatalogDB, TopicSummary
from verbadiei.db.user_schema import UserDB

SourceType = Literal["pdf", "epub", "txt", "topic"]
RankingMode = Literal["frequency", "keyness"]

_WORD_SCAN_RE = re.compile(
    r"(?P<abbrev>\b(?:[A-Za-z]\.){2,}|\b(?:Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|Rev|Hon|Gen|Col|Capt|Lt|Sgt|Gov|Sen|Rep|Pres|vs|etc|Fig|No|Vol)\.)"
    r"|(?P<sent>[.!?…]+|\r?\n\s*\r?\n)"
    r"|(?P<word>[A-Za-z]+(?:['’\-][A-Za-z]+)*)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
_ALPHA_WORD_RE = re.compile(r"^[A-Za-z]+(?:['\-][A-Za-z]+)*$")
_SENTENCE_END_RE = re.compile(r"^[.!?…]+$")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z]{2,})-\s*\r?\n\s*([a-z]{2,})")

_TITLE_ABBREVS: frozenset[str] = frozenset(
    {
        "dr", "mr", "mrs", "ms", "prof", "rev", "hon", "gen", "col",
        "capt", "lt", "sgt", "gov", "sen", "rep", "pres",
    }
)
_NON_SENTENCE_ABBREVS: frozenset[str] = _TITLE_ABBREVS | frozenset(
    {"st", "sr", "jr", "vs", "etc", "fig", "no", "vol", "u.s", "u.k", "e.g", "i.e"}
)
_PROPN_ENTITY_TYPES: frozenset[str] = frozenset(
    {"PERSON", "GPE", "LOC", "ORG", "FAC", "NORP", "WORK_OF_ART"}
)
_LEMMINFLECT_UPOS: frozenset[str] = frozenset({"NOUN", "VERB", "ADJ", "ADV"})
_UPOS_TO_CATALOG_POS: dict[str, str] = {
    "NOUN": "noun",
    "VERB": "verb",
    "ADJ": "adj",
    "ADV": "adv",
}

_SPACY_LOCK = threading.Lock()
_SPACY_LOAD_ATTEMPTED = False
_SPACY_NLP: Any | None = None
_SPACY_CHUNK_MAX_CHARS = 12_000


def _get_spacy_nlp() -> Any | None:
    """Thread-safe lazy loader for spaCy `en_core_web_sm` (tagger + lemmatizer + ner)."""
    global _SPACY_LOAD_ATTEMPTED, _SPACY_NLP
    if _SPACY_LOAD_ATTEMPTED:
        return _SPACY_NLP
    with _SPACY_LOCK:
        if _SPACY_LOAD_ATTEMPTED:
            return _SPACY_NLP
        _SPACY_LOAD_ATTEMPTED = True
        try:
            import spacy

            _SPACY_NLP = spacy.load("en_core_web_sm", disable=["parser"])
        except Exception:
            _SPACY_NLP = None
        return _SPACY_NLP


def _lemminflect_candidates(word: str, upos: str) -> tuple[str, ...]:
    """Return lowercase lemminflect lemma candidates for `(word, upos)`."""
    if upos not in _LEMMINFLECT_UPOS:
        return ()
    try:
        from lemminflect import getLemma

        raw_lemmas = getLemma(word, upos=upos)
    except Exception:
        return ()
    out: list[str] = []
    for lem in raw_lemmas:
        low = lem.strip().lower()
        if low and low not in out:
            out.append(low)
    return tuple(out)


def _chunk_text_for_spacy(text: str, max_chars: int = _SPACY_CHUNK_MAX_CHARS) -> list[str]:
    """Split text along paragraph boundaries so `nlp.pipe` stays fast and bounded."""
    if len(text) <= max_chars:
        return [text] if text.strip() else []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for para in re.split(r"(\r?\n\s*\r?\n)", text):
        if not para:
            continue
        if len(para) > max_chars:
            if current_parts:
                chunks.append("".join(current_parts))
                current_parts = []
                current_len = 0
            start = 0
            while start < len(para):
                end = min(start + max_chars, len(para))
                if end < len(para):
                    ws = para.rfind(" ", start, end)
                    if ws > start + max_chars // 2:
                        end = ws + 1
                piece = para[start:end]
                if piece.strip():
                    chunks.append(piece)
                start = end
            continue

        if current_len + len(para) > max_chars and current_parts:
            chunks.append("".join(current_parts))
            current_parts = [para]
            current_len = len(para)
        else:
            current_parts.append(para)
            current_len += len(para)

    if current_parts:
        joined = "".join(current_parts)
        if joined.strip():
            chunks.append(joined)
    return chunks

_COMMON_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "although",
        "am", "among", "an", "and", "any", "are", "aren't", "around", "as",
        "at", "back", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "can't", "cannot", "come",
        "could", "couldn't", "day", "did", "didn't", "do", "does", "doesn't",
        "don't", "done", "down", "during", "each", "even", "few", "first",
        "for", "from", "further", "get", "give", "go", "good", "had", "hadn't",
        "has", "hasn't", "have", "haven't", "he", "he'd", "he'll", "he's",
        "her", "here", "him", "his", "how", "i", "i'd", "i'll", "i'm", "i've",
        "if", "in", "into", "is", "isn't", "it", "it's", "its", "just", "know",
        "let's", "like", "look", "make", "many", "may", "me", "might", "more",
        "most", "much", "must", "my", "new", "no", "nor", "not", "now", "of",
        "off", "on", "once", "one", "only", "or", "other", "our", "out", "over",
        "own", "same", "say", "see", "shall", "she", "she'd", "she'll", "she's",
        "should", "shouldn't", "since", "so", "some", "still", "such", "take",
        "than", "that", "that's", "the", "their", "them", "then", "there",
        "there's", "these", "they", "they'd", "they'll", "they're", "they've",
        "think", "this", "those", "though", "through", "time", "to", "too",
        "two", "under", "until", "up", "upon", "us", "use", "very", "want",
        "was", "wasn't", "way", "we", "we'd", "we'll", "we're", "we've", "well",
        "were", "weren't", "what", "what's", "when", "where", "whether", "which",
        "while", "who", "who's", "whom", "whose", "will", "with", "within",
        "without", "won't", "work", "would", "wouldn't", "year", "yet", "you",
        "you'd", "you'll", "you're", "you've", "your",
    }
)


@dataclass(frozen=True)
class CoveragePoint:
    """Single point on the running-word coverage preview curve."""

    word_count: int
    coverage: float


@dataclass(frozen=True)
class ImportCandidate:
    """Ranked unknown vocabulary candidate from a document or domain."""

    card_id: str
    lemma: str
    pos: str
    gloss: str
    prevalence_z: float
    p_know: float
    count_in_text: int
    keyness: float
    score: float


@dataclass(frozen=True)
class ImportPreviewResult:
    """Preview payload for a Book/PDF/EPUB/TXT upload or built-in topic."""

    source_name: str
    source_type: SourceType
    current_coverage: float
    projected_coverage: float
    total_running_words: int
    unique_unknown_count: int
    coverage_curve: list[CoveragePoint]
    candidates: list[ImportCandidate]


@dataclass(frozen=True)
class ImportCommitResult:
    """Result of committing selected candidates to `staged_queue`."""

    source_id: str
    name: str
    source_type: str
    queued_count: int


@dataclass(frozen=True)
class ImportSourceSummary:
    """Summary of an imported source and its remaining staged queue counts."""

    source_id: str
    name: str
    source_type: str
    created_at: str
    stats: dict[str, Any]
    queued_count: int
    introduced_count: int
    removed_count: int


# ---------------------------------------------------------------------------
# Modular document text extractors
# ---------------------------------------------------------------------------


class _HTMLTextExtractor(HTMLParser):
    """Extract visible text from XHTML/HTML, skipping script/style/head blocks."""

    _SKIP_TAGS = frozenset({"script", "style", "head", "noscript"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "tr", "blockquote"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_stack.append(low)

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            if self._skip_stack and self._skip_stack[-1] == low:
                self._skip_stack.pop()
            elif low in self._skip_stack:
                self._skip_stack.remove(low)
        elif not self._skip_stack and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_stack:
            self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(self._parts)


def extract_text_from_txt(content: bytes) -> str:
    """Decode plain-text bytes with UTF-8 (BOM-safe), cp1252, and Latin-1 fallback."""
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return content.decode("cp1252")
    except UnicodeDecodeError:
        return content.decode("latin-1", errors="replace")


def extract_text_from_pdf(content: bytes) -> str:
    """Extract text page-by-page from PDF bytes using PyMuPDF.

    Rejoins hyphenated line-breaks (e.g. ``vocabu-\\nlary`` -> ``vocabulary``).
    Raises ``ValueError`` if the bytes are not a valid PDF document.
    """
    if not content:
        raise ValueError("Empty PDF document.")
    import pymupdf

    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            pages: list[str] = []
            for page in doc:
                raw_page = page.get_text("text")
                if raw_page:
                    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", raw_page)
                    pages.append(cleaned)
            return "\n\n".join(pages)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted PDF document: {exc}") from exc


def _xml_local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _epub_spine_paths(zf: zipfile.ZipFile) -> list[str]:
    """Resolve ordered XHTML/HTML spine document paths via container.xml + OPF."""
    names = set(zf.namelist())
    if "META-INF/container.xml" not in names:
        return []

    try:
        container_root = ET.fromstring(zf.read("META-INF/container.xml"))
    except ET.ParseError:
        return []

    opf_path: str | None = None
    for elem in container_root.iter():
        if _xml_local_name(elem.tag) == "rootfile":
            candidate = elem.attrib.get("full-path")
            if candidate:
                opf_path = unquote(candidate).lstrip("/")
                break

    if not opf_path or opf_path not in names:
        return []

    try:
        opf_root = ET.fromstring(zf.read(opf_path))
    except ET.ParseError:
        return []

    opf_dir = posixpath.dirname(opf_path)
    manifest: dict[str, tuple[str, str]] = {}
    spine_ids: list[str] = []

    for elem in opf_root.iter():
        local = _xml_local_name(elem.tag)
        if local == "item":
            item_id = elem.attrib.get("id")
            href = elem.attrib.get("href")
            media_type = (elem.attrib.get("media-type") or "").lower()
            if item_id and href:
                resolved = posixpath.normpath(posixpath.join(opf_dir, unquote(href))).lstrip("/")
                manifest[item_id] = (resolved, media_type)
        elif local == "itemref":
            idref = elem.attrib.get("idref")
            if idref:
                spine_ids.append(idref)

    ordered: list[str] = []
    seen: set[str] = set()
    for idref in spine_ids:
        entry = manifest.get(idref)
        if entry is None:
            continue
        path, media_type = entry
        if path in seen or path not in names:
            continue
        is_html = (
            "html" in media_type
            or path.lower().endswith((".xhtml", ".html", ".htm"))
        )
        if is_html:
            ordered.append(path)
            seen.add(path)
    return ordered


def extract_text_from_epub(content: bytes) -> str:
    """Extract readable text in spine order from an EPUB archive.

    Parses ``META-INF/container.xml`` -> OPF manifest/spine using Python stdlib,
    falling back to sorted ``.xhtml``/``.html`` entries if OPF is non-standard.
    Raises ``ValueError`` on invalid zip/EPUB archives.
    """
    if not content:
        raise ValueError("Empty EPUB archive.")
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"Invalid or corrupted EPUB archive: {exc}") from exc

    with zf:
        spine_paths = _epub_spine_paths(zf)
        if not spine_paths:
            spine_paths = [
                name
                for name in sorted(zf.namelist())
                if name.lower().endswith((".xhtml", ".html", ".htm"))
                and not name.startswith("__MACOSX/")
            ]
        if not spine_paths:
            raise ValueError("EPUB archive contains no readable HTML/XHTML documents.")

        chunks: list[str] = []
        for path in spine_paths:
            raw = zf.read(path)
            parser = _HTMLTextExtractor()
            parser.feed(extract_text_from_txt(raw))
            parser.close()
            text = parser.get_text().strip()
            if text:
                chunks.append(text)
        return "\n\n".join(chunks)


def detect_source_type(filename: str) -> Literal["pdf", "epub", "txt"]:
    """Infer document source type from filename extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".epub":
        return "epub"
    if ext in {".txt", ".md", ".text"}:
        return "txt"
    raise ValueError(f"Unsupported document file type: {ext or filename!r}")


def tokenize_words(text: str) -> list[str]:
    """Tokenize text into lowercase alphabetic tokens (length >= 2)."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0).replace("’", "'").strip("'-").lower()
        if len(tok) >= 2:
            tokens.append(tok)
    return tokens


@dataclass
class _TokenStats:
    total_count: int = 0
    lowercase_count: int = 0
    non_initial_cap_count: int = 0
    after_title_cap_count: int = 0


def _scan_tokens_with_casing(text: str) -> tuple[list[str], dict[str, _TokenStats]]:
    """Fallback tokenizer tracking mid-sentence capitalization and title abbreviations."""
    ordered_lower: list[str] = []
    stats: dict[str, _TokenStats] = {}
    at_sentence_start = True
    after_title = False

    for match in _WORD_SCAN_RE.finditer(text):
        abbrev = match.group("abbrev")
        if abbrev is not None:
            abbrev_stem = abbrev.rstrip(".").lower()
            at_sentence_start = False
            after_title = abbrev_stem in _TITLE_ABBREVS
            continue

        if match.group("sent") is not None:
            at_sentence_start = True
            after_title = False
            continue

        raw = match.group("word").replace("’", "'").strip("'-")
        if not raw:
            after_title = False
            continue
        lower = raw.lower()
        if len(lower) < 2 and lower not in ("a", "i"):
            at_sentence_start = False
            after_title = False
            continue

        entry = stats.get(lower)
        if entry is None:
            entry = _TokenStats()
            stats[lower] = entry
        entry.total_count += 1

        is_capitalized = raw[0].isupper() and (
            len(raw) == 1 or any(ch.islower() for ch in raw[1:])
        )
        if raw.islower():
            entry.lowercase_count += 1
        elif is_capitalized:
            if after_title:
                entry.after_title_cap_count += 1
                entry.non_initial_cap_count += 1
            elif not at_sentence_start:
                entry.non_initial_cap_count += 1

        ordered_lower.append(lower)
        at_sentence_start = False
        after_title = False

    return ordered_lower, stats


@dataclass(frozen=True)
class _SpacyExtractedToken:
    raw: str
    lower: str
    pos: str
    ent_type: str
    spacy_lemma: str
    at_sentence_start: bool
    after_title: bool


def _analyze_with_spacy(
    text: str,
    catalog_db: CatalogDB,
    nlp: Any,
) -> tuple[int, Counter[str], dict[str, Counter[str]]]:
    """Run spaCy POS+NER + lemminflect disambiguation and tally catalog lemma counts."""
    chunks = _chunk_text_for_spacy(text)
    if not chunks:
        return 0, Counter(), {}

    extracted: list[_SpacyExtractedToken] = []
    lowercase_seen: set[str] = set()
    candidate_forms: set[str] = set()
    preferred_cache: dict[tuple[str, str, str], tuple[str, ...]] = {}

    for doc in nlp.pipe(chunks, batch_size=32):
        at_sentence_start = True
        after_title = False
        for tok in doc:
            tok_text = tok.text
            if tok.is_space:
                if "\n\n" in tok_text or "\r\n\r\n" in tok_text:
                    at_sentence_start = True
                    after_title = False
                continue

            if _SENTENCE_END_RE.match(tok_text):
                at_sentence_start = True
                after_title = False
                continue

            if tok_text.endswith("."):
                stem = tok_text.rstrip(".").lower()
                if stem in _NON_SENTENCE_ABBREVS or (
                    len(stem) >= 3 and "." in stem and stem.replace(".", "").isalpha()
                ):
                    at_sentence_start = False
                    after_title = stem in _TITLE_ABBREVS
                    continue

            raw = tok_text.replace("’", "'").strip("'-")
            if not raw or not _ALPHA_WORD_RE.match(raw):
                after_title = False
                continue

            lower = raw.lower()
            if len(lower) < 2 and lower not in ("a", "i"):
                at_sentence_start = False
                after_title = False
                continue

            if raw.islower():
                lowercase_seen.add(lower)

            pos = tok.pos_
            ent_type = tok.ent_type_
            spacy_lemma = (tok.lemma_ or "").strip().lower()

            extracted.append(
                _SpacyExtractedToken(
                    raw=raw,
                    lower=lower,
                    pos=pos,
                    ent_type=ent_type,
                    spacy_lemma=spacy_lemma,
                    at_sentence_start=at_sentence_start,
                    after_title=after_title,
                )
            )

            base = _strip_possessive(lower)
            candidate_forms.add(lower)
            candidate_forms.add(base)
            if "-" in base:
                for part in base.split("-"):
                    if len(part) >= 2:
                        candidate_forms.add(part)

            cache_key = (raw, pos, spacy_lemma)
            prefs = preferred_cache.get(cache_key)
            if prefs is None:
                pref_list: list[str] = []
                if pos in _LEMMINFLECT_UPOS:
                    for lem in _lemminflect_candidates(raw, pos):
                        if lem not in pref_list:
                            pref_list.append(lem)
                if (
                    pos != "PROPN"
                    and spacy_lemma
                    and _ALPHA_WORD_RE.match(spacy_lemma)
                    and spacy_lemma not in pref_list
                ):
                    pref_list.append(spacy_lemma)
                prefs = tuple(pref_list)
                preferred_cache[cache_key] = prefs

            for p in prefs:
                candidate_forms.add(p)

            at_sentence_start = False
            after_title = False

    if not extracted:
        return 0, Counter(), {}

    form_to_lemmas = catalog_db.lookup_lemmas(candidate_forms)

    total_running = 0
    lemma_counts: Counter[str] = Counter()
    lemma_pos_counts: dict[str, Counter[str]] = {}

    for item in extracted:
        raw = item.raw
        lower = item.lower
        base = _strip_possessive(lower)

        # Proper-noun / NER filtering: never skip all-lowercase common words
        if not raw.islower():
            if item.ent_type in _PROPN_ENTITY_TYPES:
                continue
            if item.after_title:
                continue
            if item.pos == "PROPN":
                if not item.at_sentence_start:
                    if lower not in lowercase_seen:
                        continue
                else:
                    if (
                        lower not in form_to_lemmas
                        and base not in form_to_lemmas
                        and lower not in _COMMON_STOPWORDS
                    ):
                        continue
            elif (
                not item.at_sentence_start
                and raw[0].isupper()
                and any(ch.islower() for ch in raw[1:])
                and lower not in lowercase_seen
                and lower not in form_to_lemmas
                and base not in form_to_lemmas
                and lower not in _COMMON_STOPWORDS
            ):
                continue

        # POS-disambiguated lemma matching against catalog
        prefs = preferred_cache.get((raw, item.pos, item.spacy_lemma), ())
        form_matches = form_to_lemmas.get(lower) or form_to_lemmas.get(base) or []

        chosen_lemma: str | None = None
        for pref in prefs:
            if pref in form_matches:
                chosen_lemma = pref
                break
        if chosen_lemma is None:
            for pref in prefs:
                pref_hits = form_to_lemmas.get(pref)
                if pref_hits and pref in pref_hits:
                    chosen_lemma = pref
                    break
        if chosen_lemma is None and form_matches:
            chosen_lemma = form_matches[0]

        if chosen_lemma is not None:
            total_running += 1
            lemma_counts[chosen_lemma] += 1
            cat_pos = _UPOS_TO_CATALOG_POS.get(item.pos)
            if cat_pos:
                pos_ctr = lemma_pos_counts.get(chosen_lemma)
                if pos_ctr is None:
                    pos_ctr = Counter()
                    lemma_pos_counts[chosen_lemma] = pos_ctr
                pos_ctr[cat_pos] += 1
            continue

        if "-" in base:
            parts = [p for p in base.split("-") if len(p) >= 2]
            if parts:
                total_running += len(parts)
                for part in parts:
                    part_match = form_to_lemmas.get(part)
                    if part_match:
                        lemma_counts[part_match[0]] += 1
                continue

        total_running += 1

    return total_running, lemma_counts, lemma_pos_counts


def _strip_possessive(token: str) -> str:
    if token.endswith("'s") and len(token) > 3:
        return token[:-2]
    return token


def _normalize_target_coverage(target_coverage: float | None) -> float | None:
    if target_coverage is None:
        return None
    val = float(target_coverage)
    if val > 1.0:
        if val <= 100.0:
            val = val / 100.0
        else:
            raise ValueError(
                f"target_coverage must be in [0, 1] or (1, 100], got {target_coverage!r}"
            )
    if val < 0.0:
        raise ValueError(f"target_coverage must be non-negative, got {target_coverage!r}")
    return val


def _build_coverage_curve(
    current_coverage: float,
    total_weight: float,
    gains: Sequence[float],
    *,
    max_points: int = 25,
) -> list[CoveragePoint]:
    if total_weight <= 0.0:
        return [CoveragePoint(word_count=0, coverage=1.0)]

    n = len(gains)
    if n == 0:
        return [CoveragePoint(word_count=0, coverage=round(min(1.0, current_coverage), 4))]

    cumulative: list[float] = []
    running = current_coverage * total_weight
    for g in gains:
        running += g
        cumulative.append(min(1.0, running / total_weight))

    if n <= max_points:
        indices = list(range(1, n + 1))
    else:
        step = max(1, n // (max_points - 1))
        indices = list(range(step, n, step))
        if indices[-1] != n:
            indices.append(n)

    curve = [CoveragePoint(word_count=0, coverage=round(min(1.0, current_coverage), 4))]
    for count in indices:
        curve.append(CoveragePoint(word_count=count, coverage=round(cumulative[count - 1], 4)))
    return curve


class ImportService:
    """Coordinates Book/PDF/EPUB/TXT and Wiktionary Topic previews & staged queue commits."""

    def __init__(self, catalog_db: CatalogDB, user_db: UserDB) -> None:
        self.catalog_db = catalog_db
        self.user_db = user_db

    def list_topics(self) -> list[TopicSummary]:
        """List all built-in Wiktionary topic domains in the catalog."""
        return self.catalog_db.get_topics_summary()

    def _studied_card_ids(self) -> set[str]:
        return {r.card_id for r in self.user_db.get_all_reviews()}

    def _primary_gloss_map(self, card_ids: Sequence[str]) -> dict[str, str]:
        senses_map = self.catalog_db.get_senses_for_cards(card_ids)
        return {
            cid: (senses[0].gloss if senses else "")
            for cid, senses in senses_map.items()
        }

    def preview_topic(
        self,
        topic: str,
        *,
        p_know_fn: Callable[[Sequence[CardRecord]], dict[str, float]],
        max_words: int | None = None,
    ) -> ImportPreviewResult:
        """Preview unknown vocabulary candidates for a built-in Wiktionary topic."""
        norm_topic = topic.strip().lower()
        topic_cards = self.catalog_db.get_cards_by_topic(norm_topic)
        if not topic_cards:
            raise ValueError(f"Unknown or empty topic: {topic!r}")

        studied = self._studied_card_ids()
        primary_cards = [c for c in topic_cards if c.unlock_after_card_id is None]
        if not primary_cards:
            primary_cards = list(topic_cards)

        unknown_cards = [c for c in primary_cards if c.card_id not in studied]
        p_know_map = p_know_fn(unknown_cards) if unknown_cards else {}
        gloss_map = self._primary_gloss_map([c.card_id for c in unknown_cards])

        total_count = len(primary_cards)
        known_sum = float(total_count - len(unknown_cards))
        for card in unknown_cards:
            known_sum += p_know_map.get(card.card_id, 0.0)
        current_cov = known_sum / total_count if total_count > 0 else 1.0

        ranked: list[ImportCandidate] = []
        for card in unknown_cards:
            pk = float(p_know_map.get(card.card_id, 0.0))
            score = float(card.importance) * (1.0 - pk)
            ranked.append(
                ImportCandidate(
                    card_id=card.card_id,
                    lemma=card.lemma,
                    pos=card.pos,
                    gloss=gloss_map.get(card.card_id, ""),
                    prevalence_z=card.prevalence_z,
                    p_know=round(pk, 4),
                    count_in_text=1,
                    keyness=1.0,
                    score=round(score, 6),
                )
            )
        ranked.sort(key=lambda c: (-c.score, c.card_id))

        gains = [1.0 - c.p_know for c in ranked]
        curve = _build_coverage_curve(current_cov, float(total_count), gains)

        selected = ranked[:max_words] if (max_words is not None and max_words >= 0) else ranked
        projected_cov = (
            min(1.0, current_cov + sum(1.0 - c.p_know for c in selected) / total_count)
            if total_count > 0
            else 1.0
        )

        return ImportPreviewResult(
            source_name=norm_topic,
            source_type="topic",
            current_coverage=round(current_cov, 4),
            projected_coverage=round(projected_cov, 4),
            total_running_words=total_count,
            unique_unknown_count=len(ranked),
            coverage_curve=curve,
            candidates=selected,
        )

    def preview_document(
        self,
        filename: str,
        content: bytes,
        *,
        p_know_fn: Callable[[Sequence[CardRecord]], dict[str, float]],
        ranking: RankingMode = "frequency",
        target_coverage: float | None = None,
        max_words: int | None = None,
    ) -> ImportPreviewResult:
        """Extract text, filter proper nouns, lemmatize, and rank unknown candidates."""
        if ranking not in ("frequency", "keyness"):
            raise ValueError(f"Invalid ranking mode: {ranking!r}")

        norm_target_cov = _normalize_target_coverage(target_coverage)

        source_type = detect_source_type(filename)
        if source_type == "pdf":
            text = extract_text_from_pdf(content)
        elif source_type == "epub":
            text = extract_text_from_epub(content)
        else:
            text = extract_text_from_txt(content)

        nlp = _get_spacy_nlp()
        lemma_pos_counts: dict[str, Counter[str]] = {}
        if nlp is not None:
            total_running, lemma_counts, lemma_pos_counts = _analyze_with_spacy(
                text, self.catalog_db, nlp
            )
        else:
            raw_tokens, token_stats = _scan_tokens_with_casing(text)
            if not raw_tokens:
                return ImportPreviewResult(
                    source_name=filename,
                    source_type=source_type,
                    current_coverage=1.0,
                    projected_coverage=1.0,
                    total_running_words=0,
                    unique_unknown_count=0,
                    coverage_curve=[CoveragePoint(word_count=0, coverage=1.0)],
                    candidates=[],
                )

            # Build candidate surface forms (including possessive-stripped and hyphen parts)
            candidate_forms: set[str] = set()
            for tok in token_stats:
                base = _strip_possessive(tok)
                candidate_forms.add(tok)
                candidate_forms.add(base)
                if "-" in base:
                    for part in base.split("-"):
                        if len(part) >= 2:
                            candidate_forms.add(part)

            form_to_lemmas = self.catalog_db.lookup_lemmas(candidate_forms)

            # Detect and drop probable proper nouns: tokens appearing ONLY capitalized
            # after title abbreviations or mid-sentence without a lowercase common usage.
            probable_proper_nouns: set[str] = set()
            for tok, st in token_stats.items():
                if st.lowercase_count > 0:
                    continue
                if st.after_title_cap_count > 0:
                    probable_proper_nouns.add(tok)
                    continue
                if st.non_initial_cap_count > 0:
                    base = _strip_possessive(tok)
                    if (
                        tok not in form_to_lemmas
                        and base not in form_to_lemmas
                        and tok not in _COMMON_STOPWORDS
                    ):
                        probable_proper_nouns.add(tok)

            # Tally valid running tokens and resolve lemmas
            total_running = 0
            lemma_counts = Counter()
            for tok in raw_tokens:
                if tok in probable_proper_nouns:
                    continue
                base = _strip_possessive(tok)

                matched = form_to_lemmas.get(tok) or form_to_lemmas.get(base)
                if matched:
                    total_running += 1
                    lemma_counts[matched[0]] += 1
                    continue

                if "-" in base:
                    parts = [p for p in base.split("-") if len(p) >= 2]
                    if parts:
                        total_running += len(parts)
                        for part in parts:
                            part_match = form_to_lemmas.get(part)
                            if part_match:
                                lemma_counts[part_match[0]] += 1
                        continue

                total_running += 1

        if total_running == 0:
            return ImportPreviewResult(
                source_name=filename,
                source_type=source_type,
                current_coverage=1.0,
                projected_coverage=1.0,
                total_running_words=0,
                unique_unknown_count=0,
                coverage_curve=[CoveragePoint(word_count=0, coverage=1.0)],
                candidates=[],
            )

        matched_cards = self.catalog_db.get_cards_by_lemmas(list(lemma_counts.keys()))
        # Pick primary eligible card per lemma (preferring dominant POS when spaCy observed it)
        lemma_to_card: dict[str, CardRecord] = {}
        for card in matched_cards:
            if card.unlock_after_card_id is not None:
                continue
            pos_ctr = lemma_pos_counts.get(card.lemma)
            pos_match_rank = 0 if (pos_ctr and pos_ctr.get(card.pos, 0) > 0) else 1
            pos_freq_rank = -(pos_ctr.get(card.pos, 0) if pos_ctr else 0)
            card_key = (
                pos_match_rank,
                pos_freq_rank,
                card.cluster_idx,
                -card.importance,
                card.card_id,
            )
            existing = lemma_to_card.get(card.lemma)
            if existing is None:
                lemma_to_card[card.lemma] = card
            else:
                ex_match_rank = (
                    0 if (pos_ctr and pos_ctr.get(existing.pos, 0) > 0) else 1
                )
                ex_freq_rank = -(pos_ctr.get(existing.pos, 0) if pos_ctr else 0)
                ex_key = (
                    ex_match_rank,
                    ex_freq_rank,
                    existing.cluster_idx,
                    -existing.importance,
                    existing.card_id,
                )
                if card_key < ex_key:
                    lemma_to_card[card.lemma] = card

        studied = self._studied_card_ids()
        unknown_cards = [
            card for card in lemma_to_card.values() if card.card_id not in studied
        ]
        p_know_map = p_know_fn(unknown_cards) if unknown_cards else {}
        gloss_map = self._primary_gloss_map([c.card_id for c in unknown_cards])

        # Running-word coverage: studied cards, stopwords, and non-catalog words
        # contribute known=1.0; unstudied catalog cards contribute p_know.
        expected_unknown_tokens = sum(
            lemma_counts[c.lemma] * (1.0 - float(p_know_map.get(c.card_id, 0.0)))
            for c in unknown_cards
        )
        current_cov = max(0.0, min(1.0, 1.0 - expected_unknown_tokens / total_running))

        ranked: list[ImportCandidate] = []
        for card in unknown_cards:
            count_in_text = int(lemma_counts[card.lemma])
            pk = float(p_know_map.get(card.card_id, 0.0))
            text_rel = count_in_text / total_running
            bg_rel = max(10.0 ** (card.zipf - 9.0), 1e-9)
            keyness = max(0.0, math.log2((text_rel + 1e-7) / (bg_rel + 1e-7)))
            if ranking == "keyness":
                score = keyness * (1.0 - pk)
            else:
                score = count_in_text * (1.0 - pk)

            ranked.append(
                ImportCandidate(
                    card_id=card.card_id,
                    lemma=card.lemma,
                    pos=card.pos,
                    gloss=gloss_map.get(card.card_id, ""),
                    prevalence_z=card.prevalence_z,
                    p_know=round(pk, 4),
                    count_in_text=count_in_text,
                    keyness=round(keyness, 4),
                    score=round(score, 6),
                )
            )
        ranked.sort(key=lambda c: (-c.score, -c.count_in_text, c.card_id))

        gains = [c.count_in_text * (1.0 - c.p_know) for c in ranked]
        curve = _build_coverage_curve(current_cov, float(total_running), gains)

        if norm_target_cov is not None:
            selected_count = 0
            running_cov = current_cov
            for gain in gains:
                if running_cov >= norm_target_cov - 1e-9:
                    break
                running_cov = min(1.0, running_cov + gain / total_running)
                selected_count += 1
            selected = ranked[:selected_count]
        else:
            selected = list(ranked)

        if max_words is not None and max_words >= 0:
            selected = selected[:max_words]

        selected_gain = sum(c.count_in_text * (1.0 - c.p_know) for c in selected)
        projected_cov = min(1.0, current_cov + selected_gain / total_running)

        return ImportPreviewResult(
            source_name=filename,
            source_type=source_type,
            current_coverage=round(current_cov, 4),
            projected_coverage=round(projected_cov, 4),
            total_running_words=total_running,
            unique_unknown_count=len(ranked),
            coverage_curve=curve,
            candidates=selected,
        )

    def commit_import(
        self,
        name: str,
        source_type: str,
        items: Sequence[tuple[str, float]],
        stats: dict[str, Any] | None = None,
    ) -> ImportCommitResult:
        """Create an import source record and enqueue selected `(card_id, rank_score)` items."""
        source_id = f"{source_type}_{uuid4().hex[:12]}"
        self.user_db.create_import_source(
            source_id=source_id,
            name=name,
            source_type=source_type,
            stats=stats,
        )
        enqueued = self.user_db.enqueue_staged_cards(source_id, items)
        return ImportCommitResult(
            source_id=source_id,
            name=name,
            source_type=source_type,
            queued_count=len(enqueued),
        )

    def list_sources(self) -> list[ImportSourceSummary]:
        """List all import sources alongside their queued/introduced/removed counts."""
        sources = self.user_db.list_import_sources()
        counts = self.user_db.get_import_source_counts()
        summaries: list[ImportSourceSummary] = []
        for src in sources:
            c = counts.get(src.source_id, {})
            summaries.append(
                ImportSourceSummary(
                    source_id=src.source_id,
                    name=src.name,
                    source_type=src.source_type,
                    created_at=src.created_at,
                    stats=src.stats,
                    queued_count=int(c.get("queued", 0)),
                    introduced_count=int(c.get("introduced", 0)),
                    removed_count=int(c.get("removed", 0)),
                )
            )
        return summaries

    def clear_source(self, source_id: str) -> int:
        """Clear remaining queued items for `source_id`; delete source if none introduced.

        Raises KeyError if `source_id` does not exist.
        Returns the number of queued items removed.
        """
        if self.user_db.get_import_source(source_id) is None:
            raise KeyError(f"Unknown import source: {source_id!r}")

        counts = self.user_db.get_import_source_counts().get(source_id, {})
        introduced = int(counts.get("introduced", 0))
        removed = self.user_db.remove_import_source_queued(source_id)
        if introduced == 0:
            self.user_db.delete_import_source(source_id)
        return removed
