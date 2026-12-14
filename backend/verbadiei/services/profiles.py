"""Multi-user profile registry and per-profile SQLite/service lifecycle manager."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
from typing import Any

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.scheduler import StudyEngine
from verbadiei.services.importer import ImportService

_REGISTRY_SCHEMA_VERSION = 1
_DEFAULT_PROFILE_ID = "default"
_DEFAULT_PROFILE_NAME = "Default"
_MAX_PROFILE_NAME_LEN = 48
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_profile_name(name: str) -> str:
    cleaned = " ".join(name.strip().split())
    if not cleaned:
        raise ValueError("Profile name cannot be empty.")
    if len(cleaned) > _MAX_PROFILE_NAME_LEN:
        raise ValueError(
            f"Profile name must be at most {_MAX_PROFILE_NAME_LEN} characters."
        )
    return cleaned


def _slugify_name(name: str, existing_ids: set[str]) -> str:
    base = _SLUG_RE.sub("-", name.lower()).strip("-")[:32] or "user"
    if base == _DEFAULT_PROFILE_ID:
        base = "user"
    candidate = base
    suffix = 2
    while candidate in existing_ids:
        candidate = f"{base[:28]}-{suffix}"
        suffix += 1
    return candidate


@dataclass(frozen=True)
class ProfileRecord:
    """Persisted metadata and database path for a single local user profile."""

    profile_id: str
    name: str
    created_at: str
    db_path: Path


@dataclass(frozen=True)
class ProfileSummary:
    """Public profile summary including lightweight study activity telemetry."""

    profile_id: str
    name: str
    created_at: str
    review_count: int
    placement_complete: bool
    last_active_at: str | None
    is_default: bool


class ProfileManager:
    """Thread-safe registry and lazy cache for per-profile UserDB & domain services.

    The built-in ``default`` profile maps directly to ``config.user_db_path``
    (``data/user.sqlite``) so single-profile installations and existing databases
    continue working without migration. Additional profiles live under
    ``<user_db_dir>/profiles/<profile_id>.sqlite``.
    """

    def __init__(self, config: AppConfig, catalog_db: CatalogDB) -> None:
        self._config = config
        self._catalog_db = catalog_db
        self._lock = threading.RLock()

        base_dir = config.user_db_path.parent
        self._registry_path = base_dir / "profiles.json"
        self._profiles_dir = base_dir / "profiles"

        self._records: dict[str, ProfileRecord] = {}
        self._order: list[str] = []
        self._default_profile_id: str = _DEFAULT_PROFILE_ID

        self._user_dbs: dict[str, UserDB] = {}
        self._study_engines: dict[str, StudyEngine] = {}
        self._import_services: dict[str, ImportService] = {}

        self._load_or_init_registry()

    @property
    def default_profile_id(self) -> str:
        with self._lock:
            return self._default_profile_id

    def _db_path_for(self, profile_id: str) -> Path:
        if profile_id == _DEFAULT_PROFILE_ID:
            return self._config.user_db_path
        return self._profiles_dir / f"{profile_id}.sqlite"

    def _load_or_init_registry(self) -> None:
        with self._lock:
            loaded = False
            if self._registry_path.is_file():
                try:
                    raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
                    entries = raw.get("profiles", []) if isinstance(raw, dict) else []
                    records: dict[str, ProfileRecord] = {}
                    order: list[str] = []
                    for item in entries:
                        if not isinstance(item, dict):
                            continue
                        pid = str(item.get("profile_id") or "").strip()
                        name = str(item.get("name") or "").strip()
                        created_at = str(item.get("created_at") or _utc_now_iso())
                        if not pid or not name or pid in records:
                            continue
                        records[pid] = ProfileRecord(
                            profile_id=pid,
                            name=name,
                            created_at=created_at,
                            db_path=self._db_path_for(pid),
                        )
                        order.append(pid)
                    if records:
                        self._records = records
                        self._order = order
                        raw_default = str(raw.get("default_profile_id") or "")
                        self._default_profile_id = (
                            raw_default if raw_default in records else order[0]
                        )
                        loaded = True
                except (OSError, ValueError, TypeError):
                    loaded = False

            if not loaded:
                default_rec = ProfileRecord(
                    profile_id=_DEFAULT_PROFILE_ID,
                    name=_DEFAULT_PROFILE_NAME,
                    created_at=_utc_now_iso(),
                    db_path=self._config.user_db_path,
                )
                self._records = {_DEFAULT_PROFILE_ID: default_rec}
                self._order = [_DEFAULT_PROFILE_ID]
                self._default_profile_id = _DEFAULT_PROFILE_ID

    def _save_registry(self) -> None:
        payload: dict[str, Any] = {
            "schema_version": _REGISTRY_SCHEMA_VERSION,
            "default_profile_id": self._default_profile_id,
            "profiles": [
                {
                    "profile_id": self._records[pid].profile_id,
                    "name": self._records[pid].name,
                    "created_at": self._records[pid].created_at,
                }
                for pid in self._order
                if pid in self._records
            ],
        }
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._registry_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self._registry_path)

    def resolve_profile_id(self, profile_id: str | None) -> str:
        """Resolve an optional profile ID to an active registered profile ID."""
        with self._lock:
            if profile_id is None or not profile_id.strip():
                return self._default_profile_id
            pid = profile_id.strip()
            if pid not in self._records:
                raise KeyError(f"Unknown profile: {pid!r}")
            return pid

    def _build_summary(self, rec: ProfileRecord) -> ProfileSummary:
        db = self.get_user_db(rec.profile_id)
        stats = db.get_profile_stats()
        return ProfileSummary(
            profile_id=rec.profile_id,
            name=rec.name,
            created_at=rec.created_at,
            review_count=int(stats["review_count"]),
            placement_complete=bool(stats["placement_complete"]),
            last_active_at=stats["last_active_at"],
            is_default=(rec.profile_id == self._default_profile_id),
        )

    def list_profiles(self) -> list[ProfileSummary]:
        with self._lock:
            return [
                self._build_summary(self._records[pid])
                for pid in self._order
                if pid in self._records
            ]

    def get_profile_summary(self, profile_id: str) -> ProfileSummary:
        with self._lock:
            pid = self.resolve_profile_id(profile_id)
            return self._build_summary(self._records[pid])

    def create_profile(self, name: str) -> ProfileSummary:
        cleaned = _normalize_profile_name(name)
        with self._lock:
            pid = _slugify_name(cleaned, set(self._records.keys()))
            self._profiles_dir.mkdir(parents=True, exist_ok=True)
            rec = ProfileRecord(
                profile_id=pid,
                name=cleaned,
                created_at=_utc_now_iso(),
                db_path=self._db_path_for(pid),
            )
            self._records[pid] = rec
            self._order.append(pid)
            self._save_registry()
            # Initialize its SQLite schema immediately
            self.get_user_db(pid)
            return self._build_summary(rec)

    def rename_profile(self, profile_id: str, name: str) -> ProfileSummary:
        cleaned = _normalize_profile_name(name)
        with self._lock:
            pid = self.resolve_profile_id(profile_id)
            old = self._records[pid]
            updated = ProfileRecord(
                profile_id=old.profile_id,
                name=cleaned,
                created_at=old.created_at,
                db_path=old.db_path,
            )
            self._records[pid] = updated
            self._save_registry()
            return self._build_summary(updated)

    def delete_profile(self, profile_id: str) -> str:
        """Delete a profile and its SQLite database; returns the active default_profile_id."""
        with self._lock:
            pid = self.resolve_profile_id(profile_id)
            if len(self._records) <= 1:
                raise ValueError(
                    "Cannot delete the only remaining profile. Use Clear all user data instead."
                )

            rec = self._records.pop(pid)
            self._order = [x for x in self._order if x != pid]

            self._study_engines.pop(pid, None)
            self._import_services.pop(pid, None)
            db = self._user_dbs.pop(pid, None)
            if db is not None:
                db.close()

            if self._default_profile_id == pid:
                self._default_profile_id = self._order[0]

            self._save_registry()

            # Remove the profile's SQLite files cleanly on disk
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(f"{rec.db_path}{suffix}")
                if candidate.exists():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass

            return self._default_profile_id

    def get_user_db(self, profile_id: str | None = None) -> UserDB:
        with self._lock:
            pid = self.resolve_profile_id(profile_id)
            db = self._user_dbs.get(pid)
            if db is None:
                rec = self._records[pid]
                db = UserDB(rec.db_path)
                self._user_dbs[pid] = db
            return db

    def get_study_engine(self, profile_id: str | None = None) -> StudyEngine:
        with self._lock:
            pid = self.resolve_profile_id(profile_id)
            engine = self._study_engines.get(pid)
            if engine is None:
                user_db = self.get_user_db(pid)
                engine = StudyEngine(
                    catalog_db=self._catalog_db,
                    user_db=user_db,
                    config=self._config,
                )
                self._study_engines[pid] = engine
            return engine

    def get_import_service(self, profile_id: str | None = None) -> ImportService:
        with self._lock:
            pid = self.resolve_profile_id(profile_id)
            svc = self._import_services.get(pid)
            if svc is None:
                user_db = self.get_user_db(pid)
                svc = ImportService(catalog_db=self._catalog_db, user_db=user_db)
                self._import_services[pid] = svc
            return svc

    def close(self) -> None:
        with self._lock:
            for db in self._user_dbs.values():
                try:
                    db.close()
                except Exception:
                    pass
            self._user_dbs.clear()
            self._study_engines.clear()
            self._import_services.clear()
