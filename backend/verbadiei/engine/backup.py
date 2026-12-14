"""JSON backup export and atomic restore for VerbaDiei user data."""

from __future__ import annotations

from typing import Any

from verbadiei.db.user_schema import (
    VALID_REVIEW_CONTEXTS,
    VALID_REVIEW_RATINGS,
    VALID_STAGED_STATUSES,
    UserDB,
    UserSettings,
)

BACKUP_SCHEMA_VERSION = 1
APP_NAME = "VerbaDiei"


def export_user_backup(user_db: UserDB) -> dict[str, Any]:
    """Export all mutable user data as a versioned JSON-serializable dictionary."""
    data = user_db.export_all()
    return {
        "app": APP_NAME,
        "schema_version": BACKUP_SCHEMA_VERSION,
        "exported_at": data["exported_at"],
        "review_log": data["review_log"],
        "theta_state": data["theta_state"],
        "settings": data["settings"],
        "import_sources": data["import_sources"],
        "staged_queue": data["staged_queue"],
    }


def _validate_backup_payload(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Backup payload must be a JSON object.")

    app = payload.get("app")
    if app is not None and app != APP_NAME:
        raise ValueError(f"Unexpected backup app identifier: {app!r}")

    schema_version = payload.get("schema_version")
    if schema_version != BACKUP_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported backup schema_version: {schema_version!r} "
            f"(expected {BACKUP_SCHEMA_VERSION})"
        )

    for required_list_key in ("review_log", "import_sources", "staged_queue"):
        if required_list_key not in payload:
            raise ValueError(f"Missing required backup key: {required_list_key!r}")
        if not isinstance(payload[required_list_key], list):
            raise ValueError(f"Backup field {required_list_key!r} must be a list.")

    if "settings" not in payload or not isinstance(payload["settings"], dict):
        raise ValueError("Backup field 'settings' must be a JSON object.")

    known_defaults = UserSettings().to_dict()
    merged_settings = dict(known_defaults)
    for k, v in payload["settings"].items():
        if k in known_defaults:
            merged_settings[k] = v
    UserSettings.from_dict(merged_settings)

    seen_review_ids: set[int] = set()
    for idx, entry in enumerate(payload["review_log"]):
        if not isinstance(entry, dict):
            raise ValueError(f"review_log[{idx}] must be an object.")
        for field in ("id", "card_id", "reviewed_at", "rating", "context"):
            if field not in entry:
                raise ValueError(f"review_log[{idx}] missing required field {field!r}.")
        try:
            rid = int(entry["id"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"review_log[{idx}].id must be an integer.") from exc
        if rid in seen_review_ids:
            raise ValueError(f"Duplicate review_log id in backup: {rid}")
        seen_review_ids.add(rid)

        raw_rating = entry["rating"]
        if not isinstance(raw_rating, str) or raw_rating.strip().lower() not in VALID_REVIEW_RATINGS:
            raise ValueError(f"review_log[{idx}] has invalid rating: {raw_rating!r}")
        if entry["context"] not in VALID_REVIEW_CONTEXTS:
            raise ValueError(
                f"review_log[{idx}] has invalid context: {entry['context']!r}"
            )

    theta = payload.get("theta_state")
    if theta is not None:
        if not isinstance(theta, dict):
            raise ValueError("Backup field 'theta_state' must be an object or null.")
        for field in ("grid", "posterior", "guess_g"):
            if field not in theta:
                raise ValueError(f"theta_state missing required field {field!r}.")
        if not isinstance(theta["grid"], list) or not isinstance(theta["posterior"], list):
            raise ValueError("theta_state 'grid' and 'posterior' must be lists.")
        if len(theta["grid"]) != len(theta["posterior"]) or len(theta["grid"]) == 0:
            raise ValueError(
                "theta_state 'grid' and 'posterior' must be non-empty lists of equal length."
            )

    source_ids: set[str] = set()
    for idx, src in enumerate(payload["import_sources"]):
        if not isinstance(src, dict):
            raise ValueError(f"import_sources[{idx}] must be an object.")
        for field in ("source_id", "name", "source_type", "created_at"):
            if field not in src:
                raise ValueError(
                    f"import_sources[{idx}] missing required field {field!r}."
                )
        sid = str(src["source_id"])
        if sid in source_ids:
            raise ValueError(f"Duplicate import_sources source_id in backup: {sid!r}")
        source_ids.add(sid)

    seen_staged_ids: set[int] = set()
    for idx, item in enumerate(payload["staged_queue"]):
        if not isinstance(item, dict):
            raise ValueError(f"staged_queue[{idx}] must be an object.")
        for field in ("id", "source_id", "card_id", "rank_score", "position"):
            if field not in item:
                raise ValueError(
                    f"staged_queue[{idx}] missing required field {field!r}."
                )
        try:
            item_id = int(item["id"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"staged_queue[{idx}].id must be an integer.") from exc
        if item_id in seen_staged_ids:
            raise ValueError(f"Duplicate staged_queue id in backup: {item_id}")
        seen_staged_ids.add(item_id)

        sid = str(item["source_id"])
        if sid not in source_ids:
            raise ValueError(
                f"staged_queue[{idx}] references unknown import source {sid!r}."
            )
        st = item.get("status", "queued")
        if st not in VALID_STAGED_STATUSES:
            raise ValueError(f"staged_queue[{idx}] has invalid status: {st!r}")


def import_user_backup(user_db: UserDB, payload: dict[str, Any]) -> dict[str, int]:
    """Validate and atomically restore a user backup into `user_db`.

    Raises ValueError if the backup payload is malformed or incompatible.
    Returns summary counts of restored rows per table.
    """
    _validate_backup_payload(payload)
    user_db.import_all(payload)
    return {
        "review_log": len(payload["review_log"]),
        "theta_state": 1 if payload.get("theta_state") is not None else 0,
        "settings": len(payload["settings"]),
        "import_sources": len(payload["import_sources"]),
        "staged_queue": len(payload["staged_queue"]),
    }
