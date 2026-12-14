"""Mutable user SQLite schema and repository (SPEC.md §8.2)."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from verbadiei.domains import TECHNICAL_DOMAINS, VALID_TECHNICAL_DOMAIN_IDS

_TECHNICAL_DOMAIN_ORDER: dict[str, int] = {
    d.id: i for i, d in enumerate(TECHNICAL_DOMAINS)
}

BudgetMode = Literal["new_per_day", "total_per_day", "minutes_per_day"]
GradingMode = Literal["2btn", "3btn", "4btn"]
ReviewContext = Literal["placement", "study"]
StagedStatus = Literal["queued", "introduced", "removed"]

VALID_BUDGET_MODES: frozenset[str] = frozenset(
    {"new_per_day", "total_per_day", "minutes_per_day"}
)
VALID_GRADING_MODES: frozenset[str] = frozenset({"2btn", "3btn", "4btn"})
VALID_REVIEW_CONTEXTS: frozenset[str] = frozenset({"placement", "study"})
VALID_REVIEW_RATINGS: frozenset[str] = frozenset({"again", "hard", "good", "easy"})
VALID_STAGED_STATUSES: frozenset[str] = frozenset({"queued", "introduced", "removed"})

USER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS review_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id TEXT NOT NULL,
    reviewed_at TEXT NOT NULL,
    rating TEXT NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    context TEXT NOT NULL CHECK (context IN ('placement', 'study'))
);

CREATE INDEX IF NOT EXISTS idx_review_log_card_id ON review_log(card_id);
CREATE INDEX IF NOT EXISTS idx_review_log_reviewed_at ON review_log(reviewed_at);
CREATE INDEX IF NOT EXISTS idx_review_log_context ON review_log(context);

CREATE TABLE IF NOT EXISTS theta_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    grid_json TEXT NOT NULL,
    posterior_json TEXT NOT NULL,
    guess_g REAL NOT NULL,
    false_alarms INTEGER NOT NULL DEFAULT 0,
    pseudowords_seen INTEGER NOT NULL DEFAULT 0,
    placement_complete INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS import_sources (
    source_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    stats_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS staged_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    card_id TEXT NOT NULL,
    rank_score REAL NOT NULL,
    position INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'introduced', 'removed')),
    FOREIGN KEY (source_id) REFERENCES import_sources(source_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_staged_queue_status_pos
    ON staged_queue(status, position, id);
CREATE INDEX IF NOT EXISTS idx_staged_queue_source_id
    ON staged_queue(source_id);
CREATE INDEX IF NOT EXISTS idx_staged_queue_card_id
    ON staged_queue(card_id);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_timestamp(ts: str | datetime | None) -> str:
    if ts is None:
        return _utc_now_iso()
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        return ts.isoformat()
    return ts


@dataclass(frozen=True)
class ReviewLogEntry:
    """Append-only review record from placement or daily study."""

    id: int
    card_id: str
    reviewed_at: str
    rating: str
    duration_ms: int
    context: ReviewContext


@dataclass(frozen=True)
class ThetaStateRecord:
    """Persisted Bayesian IRT posterior state."""

    id: int
    grid: list[float]
    posterior: list[float]
    guess_g: float
    false_alarms: int
    pseudowords_seen: int
    placement_complete: bool
    updated_at: str


def _validate_technical_domains(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"allowed_technical_domains must be a list of domain IDs, got {type(raw).__name__}"
        )
    cleaned: list[str] = []
    invalid: list[Any] = []
    for item in raw:
        if not isinstance(item, str):
            invalid.append(item)
            continue
        slug = item.strip()
        if slug not in VALID_TECHNICAL_DOMAIN_IDS:
            invalid.append(item)
            continue
        cleaned.append(slug)
    if invalid:
        raise ValueError(
            f"Invalid allowed_technical_domains entry(s): {invalid!r}"
        )
    return sorted(set(cleaned), key=lambda d_id: _TECHNICAL_DOMAIN_ORDER[d_id])


@dataclass(frozen=True)
class UserSettings:
    """User-configurable runtime settings (SPEC.md §5 & §7.4)."""

    budget_mode: BudgetMode = "new_per_day"
    budget_target: int = 15
    desired_retention: float = 0.90
    grading_mode: GradingMode = "2btn"
    placement_pseudowords: bool = True
    allowed_technical_domains: list[str] = field(default_factory=list)
    post_placement_setup_done: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserSettings:
        defaults = cls()
        budget_mode = data.get("budget_mode", defaults.budget_mode)
        if budget_mode not in VALID_BUDGET_MODES:
            raise ValueError(f"Invalid budget_mode: {budget_mode!r}")

        budget_target = int(data.get("budget_target", defaults.budget_target))
        if budget_target < 1:
            raise ValueError(f"budget_target must be >= 1, got {budget_target}")

        desired_retention = float(
            data.get("desired_retention", defaults.desired_retention)
        )
        if not (0.70 <= desired_retention <= 0.99):
            raise ValueError(
                f"desired_retention must be in [0.70, 0.99], got {desired_retention}"
            )

        grading_mode = data.get("grading_mode", defaults.grading_mode)
        if grading_mode not in VALID_GRADING_MODES:
            raise ValueError(f"Invalid grading_mode: {grading_mode!r}")

        placement_pseudowords = bool(
            data.get("placement_pseudowords", defaults.placement_pseudowords)
        )

        if "allowed_technical_domains" in data:
            allowed_technical_domains = _validate_technical_domains(
                data["allowed_technical_domains"]
            )
        else:
            allowed_technical_domains = list(defaults.allowed_technical_domains)

        if "post_placement_setup_done" in data:
            raw_setup_done = data["post_placement_setup_done"]
            if not isinstance(raw_setup_done, bool):
                raise ValueError(
                    f"post_placement_setup_done must be a boolean, got {raw_setup_done!r}"
                )
            post_placement_setup_done = raw_setup_done
        else:
            post_placement_setup_done = defaults.post_placement_setup_done

        return cls(
            budget_mode=budget_mode,
            budget_target=budget_target,
            desired_retention=desired_retention,
            grading_mode=grading_mode,
            placement_pseudowords=placement_pseudowords,
            allowed_technical_domains=allowed_technical_domains,
            post_placement_setup_done=post_placement_setup_done,
        )


@dataclass(frozen=True)
class ImportSourceRecord:
    """Metadata for an imported Book/PDF/EPUB/TXT or Wiktionary domain."""

    source_id: str
    name: str
    source_type: str
    created_at: str
    stats: dict[str, Any]


@dataclass(frozen=True)
class StagedQueueItem:
    """Single enqueued candidate card from an imported source."""

    id: int
    source_id: str
    card_id: str
    rank_score: float
    position: int
    status: StagedStatus


def init_user_schema(conn: sqlite3.Connection) -> None:
    """Create all user.sqlite tables and indexes idempotently."""
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(USER_SCHEMA_SQL)
    conn.commit()


def _row_to_review(row: sqlite3.Row) -> ReviewLogEntry:
    return ReviewLogEntry(
        id=int(row["id"]),
        card_id=row["card_id"],
        reviewed_at=row["reviewed_at"],
        rating=row["rating"],
        duration_ms=int(row["duration_ms"]),
        context=row["context"],
    )


def _row_to_theta(row: sqlite3.Row) -> ThetaStateRecord:
    return ThetaStateRecord(
        id=int(row["id"]),
        grid=[float(x) for x in json.loads(row["grid_json"])],
        posterior=[float(x) for x in json.loads(row["posterior_json"])],
        guess_g=float(row["guess_g"]),
        false_alarms=int(row["false_alarms"]),
        pseudowords_seen=int(row["pseudowords_seen"]),
        placement_complete=bool(row["placement_complete"]),
        updated_at=row["updated_at"],
    )


def _row_to_source(row: sqlite3.Row) -> ImportSourceRecord:
    return ImportSourceRecord(
        source_id=row["source_id"],
        name=row["name"],
        source_type=row["source_type"],
        created_at=row["created_at"],
        stats=json.loads(row["stats_json"]) if row["stats_json"] else {},
    )


def _row_to_staged(row: sqlite3.Row) -> StagedQueueItem:
    return StagedQueueItem(
        id=int(row["id"]),
        source_id=row["source_id"],
        card_id=row["card_id"],
        rank_score=float(row["rank_score"]),
        position=int(row["position"]),
        status=row["status"],
    )


class UserDB:
    """Thread-safe mutable SQLite repository for user.sqlite (WAL mode)."""

    BACKUP_SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        init_user_schema(self.conn)

    def __enter__(self) -> UserDB:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def clear_all(self) -> None:
        """Atomically wipe all user progress, calibration, settings, and imports."""
        with self._lock:
            with self.conn:
                self.conn.execute("DELETE FROM staged_queue")
                self.conn.execute("DELETE FROM import_sources")
                self.conn.execute("DELETE FROM review_log")
                self.conn.execute("DELETE FROM theta_state")
                self.conn.execute("DELETE FROM settings")

    def get_profile_stats(self) -> dict[str, Any]:
        """Return lightweight activity metadata for profile selection cards."""
        with self._lock:
            rev_row = self.conn.execute(
                """
                SELECT COUNT(*) AS cnt, MAX(reviewed_at) AS last_reviewed_at
                FROM review_log
                """
            ).fetchone()
            theta_row = self.conn.execute(
                """
                SELECT placement_complete, updated_at
                FROM theta_state
                WHERE id = 1
                """
            ).fetchone()
        review_count = int(rev_row["cnt"]) if rev_row else 0
        last_rev = rev_row["last_reviewed_at"] if rev_row else None
        placement_complete = bool(theta_row["placement_complete"]) if theta_row else False
        theta_updated = theta_row["updated_at"] if theta_row else None
        timestamps = [ts for ts in (last_rev, theta_updated) if isinstance(ts, str) and ts]
        last_active_at = max(timestamps) if timestamps else None
        return {
            "review_count": review_count,
            "placement_complete": placement_complete,
            "last_active_at": last_active_at,
        }

    # -- review_log ----------------------------------------------------------

    def append_review(
        self,
        card_id: str,
        rating: str,
        duration_ms: int = 0,
        context: ReviewContext = "study",
        reviewed_at: str | datetime | None = None,
    ) -> ReviewLogEntry:
        if context not in VALID_REVIEW_CONTEXTS:
            raise ValueError(f"Invalid review context: {context!r}")
        ts = _normalize_timestamp(reviewed_at)
        dur = max(0, int(duration_ms))
        norm_rating = rating.strip().lower()
        if norm_rating not in VALID_REVIEW_RATINGS:
            raise ValueError(f"Invalid review rating: {rating!r}")
        with self._lock:
            with self.conn:
                cur = self.conn.execute(
                    """
                    INSERT INTO review_log (card_id, reviewed_at, rating, duration_ms, context)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (card_id, ts, norm_rating, dur, context),
                )
                entry_id = int(cur.lastrowid)
        return ReviewLogEntry(
            id=entry_id,
            card_id=card_id,
            reviewed_at=ts,
            rating=norm_rating,
            duration_ms=dur,
            context=context,
        )

    def get_all_reviews(self) -> list[ReviewLogEntry]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM review_log ORDER BY id ASC"
            ).fetchall()
            return [_row_to_review(r) for r in rows]

    def get_reviews_for_card(self, card_id: str) -> list[ReviewLogEntry]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM review_log WHERE card_id = ? ORDER BY id ASC",
                (card_id,),
            ).fetchall()
            return [_row_to_review(r) for r in rows]

    def get_reviews_since(self, since_iso: str) -> list[ReviewLogEntry]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM review_log WHERE reviewed_at >= ? ORDER BY id ASC",
                (since_iso,),
            ).fetchall()
            return [_row_to_review(r) for r in rows]

    def get_last_review(self) -> ReviewLogEntry | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM review_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return _row_to_review(row) if row else None

    def undo_last_review(self) -> ReviewLogEntry | None:
        """Atomically remove and return the most recent review_log entry."""
        with self._lock:
            with self.conn:
                row = self.conn.execute(
                    "SELECT * FROM review_log ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    return None
                entry = _row_to_review(row)
                self.conn.execute("DELETE FROM review_log WHERE id = ?", (entry.id,))
                return entry

    # -- theta_state ---------------------------------------------------------

    def get_theta_state(self) -> ThetaStateRecord | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM theta_state WHERE id = 1"
            ).fetchone()
            return _row_to_theta(row) if row else None

    def save_theta_state(
        self,
        grid: Sequence[float],
        posterior: Sequence[float],
        guess_g: float,
        false_alarms: int,
        pseudowords_seen: int,
        placement_complete: bool,
        updated_at: str | datetime | None = None,
    ) -> ThetaStateRecord:
        ts = _normalize_timestamp(updated_at)
        grid_list = [float(x) for x in grid]
        post_list = [float(x) for x in posterior]
        with self._lock:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO theta_state (
                        id, grid_json, posterior_json, guess_g,
                        false_alarms, pseudowords_seen, placement_complete, updated_at
                    )
                    VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        grid_json = excluded.grid_json,
                        posterior_json = excluded.posterior_json,
                        guess_g = excluded.guess_g,
                        false_alarms = excluded.false_alarms,
                        pseudowords_seen = excluded.pseudowords_seen,
                        placement_complete = excluded.placement_complete,
                        updated_at = excluded.updated_at
                    """,
                    (
                        json.dumps(grid_list),
                        json.dumps(post_list),
                        float(guess_g),
                        int(false_alarms),
                        int(pseudowords_seen),
                        int(bool(placement_complete)),
                        ts,
                    ),
                )
        return ThetaStateRecord(
            id=1,
            grid=grid_list,
            posterior=post_list,
            guess_g=float(guess_g),
            false_alarms=int(false_alarms),
            pseudowords_seen=int(pseudowords_seen),
            placement_complete=bool(placement_complete),
            updated_at=ts,
        )

    def reset_theta_state(self) -> None:
        """Delete stored theta_state (e.g. when retaking the placement test)."""
        with self._lock:
            with self.conn:
                self.conn.execute("DELETE FROM theta_state")

    # -- settings ------------------------------------------------------------

    def get_settings(self) -> UserSettings:
        with self._lock:
            rows = self.conn.execute("SELECT key, value_json FROM settings").fetchall()
        merged: dict[str, Any] = UserSettings().to_dict()
        for row in rows:
            if row["key"] in merged:
                merged[row["key"]] = json.loads(row["value_json"])
        return UserSettings.from_dict(merged)

    def update_settings(self, **updates: Any) -> UserSettings:
        with self._lock:
            current = self.get_settings().to_dict()
            valid_keys = set(current.keys())
            unknown = set(updates.keys()) - valid_keys
            if unknown:
                raise ValueError(f"Unknown setting key(s): {sorted(unknown)}")
            current.update({k: v for k, v in updates.items() if v is not None})
            validated = UserSettings.from_dict(current)
            val_dict = validated.to_dict()
            with self.conn:
                for key in updates:
                    if updates[key] is not None:
                        self.conn.execute(
                            """
                            INSERT INTO settings (key, value_json)
                            VALUES (?, ?)
                            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                            """,
                            (key, json.dumps(val_dict[key])),
                        )
            return validated

    def has_setting(self, key: str) -> bool:
        """Return True if `key` has been explicitly persisted in the settings table."""
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM settings WHERE key = ?",
                (key,),
            ).fetchone()
        return row is not None

    def get_setting_raw(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self.conn.execute(
                "SELECT value_json FROM settings WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        return json.loads(row["value_json"])

    def set_setting_raw(self, key: str, value: Any) -> None:
        with self._lock:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO settings (key, value_json)
                    VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                    """,
                    (key, json.dumps(value)),
                )

    # -- import_sources & staged_queue ---------------------------------------

    def create_import_source(
        self,
        source_id: str,
        name: str,
        source_type: str,
        stats: dict[str, Any] | None = None,
        created_at: str | datetime | None = None,
    ) -> ImportSourceRecord:
        ts = _normalize_timestamp(created_at)
        stats_dict = dict(stats) if stats else {}
        with self._lock:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO import_sources (source_id, name, source_type, created_at, stats_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (source_id, name, source_type, ts, json.dumps(stats_dict)),
                )
        return ImportSourceRecord(
            source_id=source_id,
            name=name,
            source_type=source_type,
            created_at=ts,
            stats=stats_dict,
        )

    def get_import_source(self, source_id: str) -> ImportSourceRecord | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM import_sources WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            return _row_to_source(row) if row else None

    def list_import_sources(self) -> list[ImportSourceRecord]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM import_sources ORDER BY created_at DESC, source_id ASC"
            ).fetchall()
            return [_row_to_source(r) for r in rows]

    def get_import_source_counts(self) -> dict[str, dict[str, int]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT source_id, status, COUNT(*) AS cnt
                FROM staged_queue
                GROUP BY source_id, status
                """
            ).fetchall()
        counts: dict[str, dict[str, int]] = {}
        for r in rows:
            sid = r["source_id"]
            counts.setdefault(sid, {"queued": 0, "introduced": 0, "removed": 0})
            counts[sid][r["status"]] = int(r["cnt"])
        return counts

    def enqueue_staged_cards(
        self,
        source_id: str,
        items: Sequence[tuple[str, float]],
    ) -> list[StagedQueueItem]:
        """Append `(card_id, rank_score)` pairs to staged_queue for `source_id`.

        Skips cards already present with status='queued' anywhere in staged_queue.
        """
        if not items:
            return []

        created: list[StagedQueueItem] = []
        with self._lock:
            with self.conn:
                existing_rows = self.conn.execute(
                    "SELECT card_id FROM staged_queue WHERE status = 'queued'"
                ).fetchall()
                already_queued = {r["card_id"] for r in existing_rows}

                pos_row = self.conn.execute(
                    "SELECT COALESCE(MAX(position), 0) AS max_pos FROM staged_queue"
                ).fetchone()
                next_pos = int(pos_row["max_pos"]) + 1

                for card_id, rank_score in items:
                    if card_id in already_queued:
                        continue
                    already_queued.add(card_id)
                    cur = self.conn.execute(
                        """
                        INSERT INTO staged_queue (source_id, card_id, rank_score, position, status)
                        VALUES (?, ?, ?, ?, 'queued')
                        """,
                        (source_id, card_id, float(rank_score), next_pos),
                    )
                    created.append(
                        StagedQueueItem(
                            id=int(cur.lastrowid),
                            source_id=source_id,
                            card_id=card_id,
                            rank_score=float(rank_score),
                            position=next_pos,
                            status="queued",
                        )
                    )
                    next_pos += 1
        return created

    def get_staged_queue(
        self,
        *,
        status: StagedStatus | None = "queued",
        source_id: str | None = None,
    ) -> list[StagedQueueItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            if status not in VALID_STAGED_STATUSES:
                raise ValueError(f"Invalid staged status: {status!r}")
            clauses.append("status = ?")
            params.append(status)
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(source_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self.conn.execute(
                f"SELECT * FROM staged_queue {where} ORDER BY position ASC, id ASC",
                tuple(params),
            ).fetchall()
            return [_row_to_staged(r) for r in rows]

    def mark_staged_card_introduced(self, card_id: str) -> int:
        with self._lock:
            with self.conn:
                cur = self.conn.execute(
                    """
                    UPDATE staged_queue
                    SET status = 'introduced'
                    WHERE card_id = ? AND status = 'queued'
                    """,
                    (card_id,),
                )
                return int(cur.rowcount)

    def revert_staged_card_queued(self, card_id: str) -> int:
        """Revert an introduced staged item back to queued (helper for Undo)."""
        with self._lock:
            with self.conn:
                cur = self.conn.execute(
                    """
                    UPDATE staged_queue
                    SET status = 'queued'
                    WHERE card_id = ? AND status = 'introduced'
                    """,
                    (card_id,),
                )
                return int(cur.rowcount)

    def remove_import_source_queued(self, source_id: str) -> int:
        """Clear all remaining queued cards for `source_id` (leaves introduced intact)."""
        with self._lock:
            with self.conn:
                cur = self.conn.execute(
                    """
                    UPDATE staged_queue
                    SET status = 'removed'
                    WHERE source_id = ? AND status = 'queued'
                    """,
                    (source_id,),
                )
                return int(cur.rowcount)

    def delete_import_source(self, source_id: str) -> bool:
        """Delete an import source and cascade-delete its staged_queue rows."""
        with self._lock:
            with self.conn:
                cur = self.conn.execute(
                    "DELETE FROM import_sources WHERE source_id = ?",
                    (source_id,),
                )
                return cur.rowcount > 0

    # -- Export / Import backup ----------------------------------------------

    def export_all(self) -> dict[str, Any]:
        """Export the full user.sqlite database as a JSON-serializable dict."""
        with self._lock:
            reviews = [asdict(r) for r in self.get_all_reviews()]
            theta = self.get_theta_state()
            theta_dict = asdict(theta) if theta is not None else None

            setting_rows = self.conn.execute(
                "SELECT key, value_json FROM settings ORDER BY key ASC"
            ).fetchall()
            settings_dict = {r["key"]: json.loads(r["value_json"]) for r in setting_rows}

            sources = [asdict(s) for s in self.list_import_sources()]
            staged = [asdict(item) for item in self.get_staged_queue(status=None)]

        return {
            "schema_version": self.BACKUP_SCHEMA_VERSION,
            "exported_at": _utc_now_iso(),
            "review_log": reviews,
            "theta_state": theta_dict,
            "settings": settings_dict,
            "import_sources": sources,
            "staged_queue": staged,
        }

    def import_all(self, payload: dict[str, Any]) -> None:
        """Atomically restore all user.sqlite tables from an export_all() payload."""
        if not isinstance(payload, dict):
            raise ValueError("Backup payload must be a JSON object")
        version = payload.get("schema_version")
        if version != self.BACKUP_SCHEMA_VERSION:
            raise ValueError(f"Unsupported backup schema_version: {version!r}")

        reviews = payload.get("review_log", [])
        theta = payload.get("theta_state")
        settings_map = payload.get("settings", {})
        sources = payload.get("import_sources", [])
        staged = payload.get("staged_queue", [])

        # Validate settings before touching DB
        known_defaults = UserSettings().to_dict()
        merged_settings = dict(known_defaults)
        for k, v in settings_map.items():
            if k in known_defaults:
                merged_settings[k] = v
        validated_settings = UserSettings.from_dict(merged_settings).to_dict()

        with self._lock:
            try:
                with self.conn:
                    self.conn.execute("DELETE FROM staged_queue")
                    self.conn.execute("DELETE FROM import_sources")
                    self.conn.execute("DELETE FROM review_log")
                    self.conn.execute("DELETE FROM theta_state")
                    self.conn.execute("DELETE FROM settings")

                    for r in reviews:
                        ctx = r["context"]
                        if ctx not in VALID_REVIEW_CONTEXTS:
                            raise ValueError(f"Invalid review context in backup: {ctx!r}")
                        norm_rating = str(r["rating"]).strip().lower()
                        if norm_rating not in VALID_REVIEW_RATINGS:
                            raise ValueError(
                                f"Invalid review rating in backup: {r['rating']!r}"
                            )
                        self.conn.execute(
                            """
                            INSERT INTO review_log (id, card_id, reviewed_at, rating, duration_ms, context)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                str(r["card_id"]),
                                str(r["reviewed_at"]),
                                norm_rating,
                                int(r.get("duration_ms", 0)),
                                ctx,
                            ),
                        )

                    if theta is not None:
                        self.conn.execute(
                            """
                            INSERT INTO theta_state (
                                id, grid_json, posterior_json, guess_g,
                                false_alarms, pseudowords_seen, placement_complete, updated_at
                            )
                            VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                json.dumps([float(x) for x in theta["grid"]]),
                                json.dumps([float(x) for x in theta["posterior"]]),
                                float(theta["guess_g"]),
                                int(theta.get("false_alarms", 0)),
                                int(theta.get("pseudowords_seen", 0)),
                                int(bool(theta.get("placement_complete", False))),
                                str(theta.get("updated_at") or _utc_now_iso()),
                            ),
                        )

                    for k, v in settings_map.items():
                        stored_val = validated_settings[k] if k in known_defaults else v
                        self.conn.execute(
                            "INSERT INTO settings (key, value_json) VALUES (?, ?)",
                            (str(k), json.dumps(stored_val)),
                        )

                    for s in sources:
                        self.conn.execute(
                            """
                            INSERT INTO import_sources (source_id, name, source_type, created_at, stats_json)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                str(s["source_id"]),
                                str(s["name"]),
                                str(s["source_type"]),
                                str(s["created_at"]),
                                json.dumps(s.get("stats", {})),
                            ),
                        )

                    for item in staged:
                        st = item.get("status", "queued")
                        if st not in VALID_STAGED_STATUSES:
                            raise ValueError(f"Invalid staged_queue status in backup: {st!r}")
                        self.conn.execute(
                            """
                            INSERT INTO staged_queue (id, source_id, card_id, rank_score, position, status)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(item["id"]),
                                str(item["source_id"]),
                                str(item["card_id"]),
                                float(item["rank_score"]),
                                int(item["position"]),
                                st,
                            ),
                        )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Backup integrity constraint violation: {exc}") from exc
