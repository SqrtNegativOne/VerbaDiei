"""Read-only catalog SQLite schema and repository (SPEC.md §8.1)."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SQLITE_CHUNK_SIZE = 500

CATALOG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cards (
    card_id TEXT PRIMARY KEY,
    lemma TEXT NOT NULL,
    display_word TEXT,
    pos TEXT NOT NULL,
    etymology_num INTEGER NOT NULL DEFAULT 1,
    cluster_idx INTEGER NOT NULL DEFAULT 1,
    prevalence_z REAL NOT NULL,
    zipf REAL NOT NULL,
    importance REAL NOT NULL,
    ipa TEXT,
    unlock_after_card_id TEXT,
    is_imputed INTEGER NOT NULL DEFAULT 0,
    is_technical INTEGER NOT NULL DEFAULT 0,
    technical_domains_json TEXT NOT NULL DEFAULT '[]',
    subtlex_cd REAL,
    l2_prevalence REAL,
    concreteness REAL,
    notable_forms_json TEXT NOT NULL DEFAULT '[]',
    alt_spellings_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_cards_lemma ON cards(lemma);
CREATE INDEX IF NOT EXISTS idx_cards_prevalence_z ON cards(prevalence_z);
CREATE INDEX IF NOT EXISTS idx_cards_unlock_after ON cards(unlock_after_card_id);
CREATE INDEX IF NOT EXISTS idx_cards_technical ON cards(is_technical);
CREATE INDEX IF NOT EXISTS idx_cards_imputed ON cards(is_imputed);

CREATE TABLE IF NOT EXISTS senses (
    sense_id TEXT PRIMARY KEY,
    card_id TEXT NOT NULL,
    sense_order INTEGER NOT NULL,
    parent_gloss TEXT,
    gloss TEXT NOT NULL,
    example_sentence TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (card_id) REFERENCES cards(card_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_senses_card_id ON senses(card_id, sense_order);

CREATE TABLE IF NOT EXISTS card_topics (
    card_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    PRIMARY KEY (card_id, topic),
    FOREIGN KEY (card_id) REFERENCES cards(card_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_card_topics_topic ON card_topics(topic);
CREATE INDEX IF NOT EXISTS idx_card_topics_card_id ON card_topics(card_id);

CREATE TABLE IF NOT EXISTS neighbors (
    card_id TEXT NOT NULL,
    neighbor_card_id TEXT NOT NULL,
    similarity REAL NOT NULL,
    is_wiktionary_syn INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (card_id, neighbor_card_id),
    FOREIGN KEY (card_id) REFERENCES cards(card_id) ON DELETE CASCADE,
    FOREIGN KEY (neighbor_card_id) REFERENCES cards(card_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_neighbors_card_id ON neighbors(card_id);

CREATE TABLE IF NOT EXISTS inflections (
    form TEXT NOT NULL,
    lemma TEXT NOT NULL,
    PRIMARY KEY (form, lemma)
);

CREATE INDEX IF NOT EXISTS idx_inflections_form ON inflections(form);

CREATE TABLE IF NOT EXISTS pseudowords (
    lure_id TEXT PRIMARY KEY,
    word TEXT NOT NULL UNIQUE,
    source_lemma TEXT NOT NULL,
    prevalence_z REAL NOT NULL,
    false_alarm_rate REAL
);

CREATE INDEX IF NOT EXISTS idx_pseudowords_prevalence_z ON pseudowords(prevalence_z);

CREATE TABLE IF NOT EXISTS catalog_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class CardRecord:
    """Single studyable card (one lemma + pos + etymology + sense cluster)."""

    card_id: str
    lemma: str
    pos: str
    etymology_num: int
    cluster_idx: int
    prevalence_z: float
    zipf: float
    importance: float
    ipa: str | None = None
    unlock_after_card_id: str | None = None
    display_word: str | None = None
    is_imputed: bool = False
    is_technical: bool = False
    technical_domains: tuple[str, ...] = ()
    subtlex_cd: float | None = None
    l2_prevalence: float | None = None
    concreteness: float | None = None
    notable_forms: tuple[str, ...] = ()
    alt_spellings: tuple[str, ...] = ()

    @property
    def display_text(self) -> str:
        """Canonical surface spelling preserving proper capitalization when set."""
        return self.display_word or self.lemma


@dataclass(frozen=True)
class SenseRecord:
    """Single dictionary sense belonging to a card."""

    sense_id: str
    card_id: str
    sense_order: int
    parent_gloss: str | None
    gloss: str
    example_sentence: str | None
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class NeighborRecord:
    """Directed edge in the near-synonym / interference neighbor graph."""

    card_id: str
    neighbor_card_id: str
    similarity: float
    is_wiktionary_syn: bool


@dataclass(frozen=True)
class PseudowordRecord:
    """Level-matched pseudoword lure for placement testing."""

    lure_id: str
    word: str
    source_lemma: str
    prevalence_z: float
    false_alarm_rate: float | None = None


@dataclass(frozen=True)
class TopicSummary:
    """Built-in Wiktionary topic domain and its card count."""

    topic: str
    card_count: int


def init_catalog_schema(conn: sqlite3.Connection) -> None:
    """Create all catalog.sqlite tables and indexes idempotently."""
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(CATALOG_SCHEMA_SQL)
    conn.commit()


def _optional_col(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def _parse_json_tuple(raw: Any) -> tuple[str, ...]:
    if not raw or raw == "[]":
        return ()
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(parsed, list):
            return tuple(str(x) for x in parsed if isinstance(x, str) and x)
    except (TypeError, ValueError):
        pass
    return ()


def _bulk_rows_to_cards(
    col_names: Sequence[str], rows: Sequence[tuple[Any, ...]]
) -> list[CardRecord]:
    """Fast tuple-based CardRecord decoder for large catalog scans."""
    if not rows:
        return []
    col_idx = {name: i for i, name in enumerate(col_names)}
    i_card_id = col_idx["card_id"]
    i_lemma = col_idx["lemma"]
    i_pos = col_idx["pos"]
    i_etym = col_idx["etymology_num"]
    i_cluster = col_idx["cluster_idx"]
    i_prev_z = col_idx["prevalence_z"]
    i_zipf = col_idx["zipf"]
    i_imp = col_idx["importance"]
    i_ipa = col_idx["ipa"]
    i_unlock = col_idx["unlock_after_card_id"]

    i_display = col_idx.get("display_word")
    i_imputed = col_idx.get("is_imputed")
    i_tech = col_idx.get("is_technical")
    i_tech_doms = col_idx.get("technical_domains_json")
    i_subtlex = col_idx.get("subtlex_cd")
    i_l2 = col_idx.get("l2_prevalence")
    i_conc = col_idx.get("concreteness")
    i_forms = col_idx.get("notable_forms_json")
    i_alts = col_idx.get("alt_spellings_json")

    parse_tuple = _parse_json_tuple
    cards: list[CardRecord] = []
    append = cards.append
    for r in rows:
        subtlex_raw = r[i_subtlex] if i_subtlex is not None else None
        l2_raw = r[i_l2] if i_l2 is not None else None
        conc_raw = r[i_conc] if i_conc is not None else None
        append(
            CardRecord(
                card_id=r[i_card_id],
                lemma=r[i_lemma],
                pos=r[i_pos],
                etymology_num=int(r[i_etym]),
                cluster_idx=int(r[i_cluster]),
                prevalence_z=float(r[i_prev_z]),
                zipf=float(r[i_zipf]),
                importance=float(r[i_imp]),
                ipa=r[i_ipa],
                unlock_after_card_id=r[i_unlock],
                display_word=r[i_display] if i_display is not None else None,
                is_imputed=bool(r[i_imputed]) if i_imputed is not None else False,
                is_technical=bool(r[i_tech]) if i_tech is not None else False,
                technical_domains=(
                    parse_tuple(r[i_tech_doms]) if i_tech_doms is not None else ()
                ),
                subtlex_cd=float(subtlex_raw) if subtlex_raw is not None else None,
                l2_prevalence=float(l2_raw) if l2_raw is not None else None,
                concreteness=float(conc_raw) if conc_raw is not None else None,
                notable_forms=(
                    parse_tuple(r[i_forms]) if i_forms is not None else ()
                ),
                alt_spellings=(
                    parse_tuple(r[i_alts]) if i_alts is not None else ()
                ),
            )
        )
    return cards


def _row_to_card(row: sqlite3.Row) -> CardRecord:
    subtlex_raw = _optional_col(row, "subtlex_cd")
    l2_raw = _optional_col(row, "l2_prevalence")
    conc_raw = _optional_col(row, "concreteness")
    return CardRecord(
        card_id=row["card_id"],
        lemma=row["lemma"],
        pos=row["pos"],
        etymology_num=int(row["etymology_num"]),
        cluster_idx=int(row["cluster_idx"]),
        prevalence_z=float(row["prevalence_z"]),
        zipf=float(row["zipf"]),
        importance=float(row["importance"]),
        ipa=row["ipa"],
        unlock_after_card_id=row["unlock_after_card_id"],
        display_word=_optional_col(row, "display_word"),
        is_imputed=bool(_optional_col(row, "is_imputed", 0)),
        is_technical=bool(_optional_col(row, "is_technical", 0)),
        technical_domains=_parse_json_tuple(
            _optional_col(row, "technical_domains_json", "[]")
        ),
        subtlex_cd=float(subtlex_raw) if subtlex_raw is not None else None,
        l2_prevalence=float(l2_raw) if l2_raw is not None else None,
        concreteness=float(conc_raw) if conc_raw is not None else None,
        notable_forms=_parse_json_tuple(
            _optional_col(row, "notable_forms_json", "[]")
        ),
        alt_spellings=_parse_json_tuple(
            _optional_col(row, "alt_spellings_json", "[]")
        ),
    )


def _row_to_sense(row: sqlite3.Row) -> SenseRecord:
    raw_tags = row["tags_json"]
    tags = json.loads(raw_tags) if raw_tags else []
    return SenseRecord(
        sense_id=row["sense_id"],
        card_id=row["card_id"],
        sense_order=int(row["sense_order"]),
        parent_gloss=row["parent_gloss"],
        gloss=row["gloss"],
        example_sentence=row["example_sentence"],
        tags=list(tags),
    )


def _row_to_neighbor(row: sqlite3.Row) -> NeighborRecord:
    return NeighborRecord(
        card_id=row["card_id"],
        neighbor_card_id=row["neighbor_card_id"],
        similarity=float(row["similarity"]),
        is_wiktionary_syn=bool(row["is_wiktionary_syn"]),
    )


def _row_to_pseudoword(row: sqlite3.Row) -> PseudowordRecord:
    fa_raw = _optional_col(row, "false_alarm_rate")
    return PseudowordRecord(
        lure_id=row["lure_id"],
        word=row["word"],
        source_lemma=row["source_lemma"],
        prevalence_z=float(row["prevalence_z"]),
        false_alarm_rate=float(fa_raw) if fa_raw is not None else None,
    )


def _chunks(items: Sequence[str], size: int = _SQLITE_CHUNK_SIZE) -> Iterable[Sequence[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class CatalogDB:
    """Thread-safe read-oriented repository over catalog.sqlite."""

    def __init__(self, db_path: str | Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self._lock = threading.RLock()
        self._column_cache: dict[tuple[str, str], bool] = {}
        self._primary_cards_cache: tuple[CardRecord, ...] | None = None
        self._multi_pos_lemmas_cache: frozenset[str] | None = None
        self._tech_domain_counts_cache: dict[str, int] | None = None
        self._tech_domain_counts_checked: bool = False
        if read_only:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")

    def __enter__(self) -> CatalogDB:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # -- Cards ---------------------------------------------------------------

    def count_cards(self) -> int:
        with self._lock:
            row = self.conn.execute("SELECT COUNT(*) AS cnt FROM cards").fetchone()
            return int(row["cnt"]) if row else 0

    def get_card(self, card_id: str) -> CardRecord | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM cards WHERE card_id = ?",
                (card_id,),
            ).fetchone()
            return _row_to_card(row) if row else None

    def get_cards_by_ids(self, card_ids: Sequence[str]) -> dict[str, CardRecord]:
        unique_ids = list(dict.fromkeys(card_ids))
        if not unique_ids:
            return {}
        result: dict[str, CardRecord] = {}
        with self._lock:
            for chunk in _chunks(unique_ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"SELECT * FROM cards WHERE card_id IN ({placeholders})",
                    tuple(chunk),
                ).fetchall()
                for row in rows:
                    card = _row_to_card(row)
                    result[card.card_id] = card
        return result

    def get_cards_by_lemma(self, lemma: str) -> list[CardRecord]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM cards
                WHERE lemma = ?
                ORDER BY etymology_num ASC, cluster_idx ASC, pos ASC, card_id ASC
                """,
                (lemma.lower(),),
            ).fetchall()
            return [_row_to_card(r) for r in rows]

    def get_cards_by_lemmas(self, lemmas: Sequence[str]) -> list[CardRecord]:
        normalized = list(dict.fromkeys(lem.lower() for lem in lemmas if lem))
        if not normalized:
            return []
        result: list[CardRecord] = []
        with self._lock:
            for chunk in _chunks(normalized):
                placeholders = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"""
                    SELECT * FROM cards
                    WHERE lemma IN ({placeholders})
                    ORDER BY lemma ASC, etymology_num ASC, cluster_idx ASC, card_id ASC
                    """,
                    tuple(chunk),
                ).fetchall()
                result.extend(_row_to_card(r) for r in rows)
        return result

    def get_all_cards(self) -> list[CardRecord]:
        with self._lock:
            cur = self.conn.cursor()
            cur.row_factory = None
            rows = cur.execute("SELECT * FROM cards").fetchall()
            col_names = [desc[0] for desc in (cur.description or ())]
        cards = _bulk_rows_to_cards(col_names, rows)
        cards.sort(key=lambda c: c.card_id)
        return cards

    def get_all_primary_cards(self) -> list[CardRecord]:
        """Return all cards that do not require unlocking after a primary cluster."""
        if self.read_only and self._primary_cards_cache is not None:
            return list(self._primary_cards_cache)

        with self._lock:
            if self.read_only and self._primary_cards_cache is not None:
                return list(self._primary_cards_cache)
            cur = self.conn.cursor()
            cur.row_factory = None
            rows = cur.execute(
                "SELECT * FROM cards WHERE +unlock_after_card_id IS NULL"
            ).fetchall()
            col_names = [desc[0] for desc in (cur.description or ())]

        cards = _bulk_rows_to_cards(col_names, rows)
        cards.sort(key=lambda c: c.card_id)
        if self.read_only:
            with self._lock:
                self._primary_cards_cache = tuple(cards)
        return cards

    def get_multi_pos_lemmas(self) -> frozenset[str]:
        """Return lemmas that have >1 distinct part-of-speech among primary cards."""
        if self.read_only and self._multi_pos_lemmas_cache is not None:
            return self._multi_pos_lemmas_cache
        with self._lock:
            if self.read_only and self._multi_pos_lemmas_cache is not None:
                return self._multi_pos_lemmas_cache
            rows = self.conn.execute(
                """
                SELECT lemma
                FROM cards
                WHERE +unlock_after_card_id IS NULL
                GROUP BY lemma
                HAVING COUNT(DISTINCT pos) > 1
                """
            ).fetchall()
            result = frozenset(str(r["lemma"]) for r in rows)
            if self.read_only:
                self._multi_pos_lemmas_cache = result
            return result

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        """Read a metadata value from ``catalog_meta`` (backward-compatible if table absent)."""
        with self._lock:
            try:
                row = self.conn.execute(
                    "SELECT value FROM catalog_meta WHERE key = ?",
                    (key,),
                ).fetchone()
            except sqlite3.OperationalError:
                return default
            return str(row["value"]) if row else default

    def get_all_meta(self) -> dict[str, str]:
        """Return all key-value pairs from ``catalog_meta`` (or empty dict on legacy DBs)."""
        with self._lock:
            try:
                rows = self.conn.execute(
                    "SELECT key, value FROM catalog_meta ORDER BY key ASC"
                ).fetchall()
            except sqlite3.OperationalError:
                return {}
            return {str(r["key"]): str(r["value"]) for r in rows}

    def get_primary_technical_domain_counts(self) -> dict[str, int] | None:
        """Fast SQL aggregation of primary technical card counts by canonical domain.

        Returns ``None`` if the catalog lacks precomputed technical columns so
        callers can fall back to topic-based classification.
        """
        if self.read_only and self._tech_domain_counts_checked:
            return (
                dict(self._tech_domain_counts_cache)
                if self._tech_domain_counts_cache is not None
                else None
            )

        if not (
            self.has_column("cards", "is_technical")
            and self.has_column("cards", "technical_domains_json")
        ):
            if self.read_only:
                with self._lock:
                    self._tech_domain_counts_cache = None
                    self._tech_domain_counts_checked = True
            return None

        with self._lock:
            if self.read_only and self._tech_domain_counts_checked:
                return (
                    dict(self._tech_domain_counts_cache)
                    if self._tech_domain_counts_cache is not None
                    else None
                )
            cur = self.conn.cursor()
            cur.row_factory = None
            rows = cur.execute(
                """
                SELECT technical_domains_json, COUNT(*)
                FROM cards
                WHERE +unlock_after_card_id IS NULL AND is_technical = 1
                GROUP BY technical_domains_json
                """
            ).fetchall()

        counts: dict[str, int] = {}
        for raw_json, cnt in rows:
            n = int(cnt)
            for dom_id in _parse_json_tuple(raw_json):
                counts[dom_id] = counts.get(dom_id, 0) + n

        if self.read_only:
            with self._lock:
                self._tech_domain_counts_cache = dict(counts)
                self._tech_domain_counts_checked = True
        return counts

    def get_unlockable_cards(self, unlocked_parent_card_ids: Iterable[str]) -> list[CardRecord]:
        """Return secondary-cluster cards whose prerequisite card is in unlocked_parent_card_ids."""
        parent_ids = list(dict.fromkeys(unlocked_parent_card_ids))
        if not parent_ids:
            return []
        result: list[CardRecord] = []
        with self._lock:
            for chunk in _chunks(parent_ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"""
                    SELECT * FROM cards
                    WHERE unlock_after_card_id IN ({placeholders})
                    ORDER BY card_id ASC
                    """,
                    tuple(chunk),
                ).fetchall()
                result.extend(_row_to_card(r) for r in rows)
        return result

    # -- Senses --------------------------------------------------------------

    def get_senses(self, card_id: str) -> list[SenseRecord]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM senses
                WHERE card_id = ?
                ORDER BY sense_order ASC, sense_id ASC
                """,
                (card_id,),
            ).fetchall()
            return [_row_to_sense(r) for r in rows]

    def get_senses_for_cards(self, card_ids: Sequence[str]) -> dict[str, list[SenseRecord]]:
        unique_ids = list(dict.fromkeys(card_ids))
        if not unique_ids:
            return {}
        result: dict[str, list[SenseRecord]] = {cid: [] for cid in unique_ids}
        with self._lock:
            for chunk in _chunks(unique_ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"""
                    SELECT * FROM senses
                    WHERE card_id IN ({placeholders})
                    ORDER BY card_id ASC, sense_order ASC, sense_id ASC
                    """,
                    tuple(chunk),
                ).fetchall()
                for row in rows:
                    sense = _row_to_sense(row)
                    result.setdefault(sense.card_id, []).append(sense)
        return result

    # -- Neighbors -----------------------------------------------------------

    def get_neighbors(self, card_id: str) -> list[NeighborRecord]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM neighbors
                WHERE card_id = ?
                ORDER BY is_wiktionary_syn DESC, similarity DESC, neighbor_card_id ASC
                """,
                (card_id,),
            ).fetchall()
            return [_row_to_neighbor(r) for r in rows]

    def get_neighbor_ids(self, card_id: str) -> set[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT neighbor_card_id FROM neighbors WHERE card_id = ?",
                (card_id,),
            ).fetchall()
            return {row["neighbor_card_id"] for row in rows}

    # -- Topics / Domains ----------------------------------------------------

    def get_topics_summary(self) -> list[TopicSummary]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT topic, COUNT(DISTINCT card_id) AS card_count
                FROM card_topics
                GROUP BY topic
                ORDER BY card_count DESC, topic ASC
                """
            ).fetchall()
            return [TopicSummary(topic=r["topic"], card_count=int(r["card_count"])) for r in rows]

    def get_topics_for_card(self, card_id: str) -> list[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT topic FROM card_topics WHERE card_id = ? ORDER BY topic ASC",
                (card_id,),
            ).fetchall()
            return [row["topic"] for row in rows]

    def get_all_card_topics(self) -> dict[str, list[str]]:
        """Load the full card_id -> [topic, ...] mapping in one query."""
        result: dict[str, list[str]] = {}
        with self._lock:
            rows = self.conn.execute(
                "SELECT card_id, topic FROM card_topics ORDER BY card_id ASC, topic ASC"
            ).fetchall()
            for row in rows:
                result.setdefault(row["card_id"], []).append(row["topic"])
        return result

    def has_column(self, table: str, column: str) -> bool:
        """Check whether a column exists on an existing catalog SQLite table."""
        cache_key = (table, column)
        if self.read_only and cache_key in self._column_cache:
            return self._column_cache[cache_key]
        with self._lock:
            if self.read_only and cache_key in self._column_cache:
                return self._column_cache[cache_key]
            rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
            exists = any(r["name"] == column for r in rows)
            if self.read_only:
                self._column_cache[cache_key] = exists
            return exists

    def get_cards_by_topic(self, topic: str) -> list[CardRecord]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT c.*
                FROM cards c
                INNER JOIN card_topics ct ON ct.card_id = c.card_id
                WHERE ct.topic = ?
                ORDER BY c.importance DESC, c.card_id ASC
                """,
                (topic.lower(),),
            ).fetchall()
            return [_row_to_card(r) for r in rows]

    # -- Inflections / Lemmatization -----------------------------------------

    def lookup_lemma(self, form: str) -> list[str]:
        """Resolve a single surface word form to matching catalog lemma(s)."""
        norm = form.strip().lower()
        if not norm:
            return []
        return self.lookup_lemmas([norm]).get(norm, [])

    def lookup_lemmas(self, forms: Iterable[str]) -> dict[str, list[str]]:
        """Batch-resolve surface word forms to matching catalog lemma(s).

        Checks both the `inflections` table and direct `cards.lemma` matches.
        Exact lemma matches are placed first when present.
        """
        normalized = list(dict.fromkeys(f.strip().lower() for f in forms if f and f.strip()))
        if not normalized:
            return {}

        direct_lemmas: set[str] = set()
        inflected: dict[str, list[str]] = {}

        with self._lock:
            for chunk in _chunks(normalized):
                placeholders = ",".join("?" for _ in chunk)

                card_rows = self.conn.execute(
                    f"SELECT DISTINCT lemma FROM cards WHERE lemma IN ({placeholders})",
                    tuple(chunk),
                ).fetchall()
                for r in card_rows:
                    direct_lemmas.add(r["lemma"])

                infl_rows = self.conn.execute(
                    f"""
                    SELECT form, lemma FROM inflections
                    WHERE form IN ({placeholders})
                    ORDER BY form ASC, lemma ASC
                    """,
                    tuple(chunk),
                ).fetchall()
                for r in infl_rows:
                    inflected.setdefault(r["form"], []).append(r["lemma"])

        result: dict[str, list[str]] = {}
        for form in normalized:
            matches: list[str] = []
            if form in direct_lemmas:
                matches.append(form)
            for lem in inflected.get(form, []):
                if lem not in matches:
                    matches.append(lem)
            if matches:
                result[form] = matches
        return result

    # -- Pseudowords ---------------------------------------------------------

    def get_pseudoword(self, lure_id: str) -> PseudowordRecord | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM pseudowords WHERE lure_id = ?",
                (lure_id,),
            ).fetchone()
            return _row_to_pseudoword(row) if row else None

    def get_pseudowords_in_band(self, z_min: float, z_max: float) -> list[PseudowordRecord]:
        lo, hi = (z_min, z_max) if z_min <= z_max else (z_max, z_min)
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM pseudowords
                WHERE prevalence_z >= ? AND prevalence_z <= ?
                ORDER BY prevalence_z ASC, lure_id ASC
                """,
                (lo, hi),
            ).fetchall()
            return [_row_to_pseudoword(r) for r in rows]

    def get_all_pseudowords(self) -> list[PseudowordRecord]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM pseudowords ORDER BY prevalence_z ASC, lure_id ASC"
            ).fetchall()
            return [_row_to_pseudoword(r) for r in rows]
