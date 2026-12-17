"""Optional runtime BYO dictionary API enrichment service (Merriam-Webster Collegiate).

Activated strictly when ``config.merriam_webster_api_key`` is configured in ``.env``.
Caches parsed concise senses, pronunciation strings, and attribution on disk under
``config.definition_cache_dir`` with TTL negative caching and graceful offline fallback.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import quote

import httpx

from verbadiei.config import AppConfig

MERRIAM_WEBSTER_API_URL = (
    "https://www.dictionaryapi.com/api/v3/references/collegiate/json"
)
MERRIAM_WEBSTER_ATTRIBUTION = "Merriam-Webster's Collegiate Dictionary"

_UNSAFE_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass(frozen=True)
class EnrichedDefinitionEntry:
    """Single part-of-speech definition group from an external dictionary provider."""

    pos: str
    ipa: str | None = None
    senses: list[str] = field(default_factory=list)
    source: str = "merriam_webster"
    attribution: str = MERRIAM_WEBSTER_ATTRIBUTION


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_lemma(lemma: str) -> str:
    return " ".join(lemma.strip().lower().split())


def _safe_cache_stem(lemma: str) -> str:
    cleaned = _UNSAFE_PATH_CHARS.sub("_", lemma).strip(". ")
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Invalid lemma for definition cache path: {lemma!r}")
    return cleaned


def _parse_merriam_webster_entries(
    payload: Any,
    target_lemma: str,
    *,
    max_entries: int = 4,
    max_senses_per_entry: int = 4,
) -> list[EnrichedDefinitionEntry]:
    """Parse Merriam-Webster Collegiate v3 JSON payload into concise entries."""
    if not isinstance(payload, list):
        return []

    dict_items = [item for item in payload if isinstance(item, dict)]
    if not dict_items:
        # MW returns a list of suggestion strings when the word isn't found
        return []

    exact_matches: list[dict[str, Any]] = []
    fallback_matches: list[dict[str, Any]] = []
    for item in dict_items:
        meta = item.get("meta")
        raw_id = str(meta.get("id") or "") if isinstance(meta, dict) else ""
        headword = raw_id.split(":", 1)[0].strip().lower()
        if headword == target_lemma:
            exact_matches.append(item)
        else:
            fallback_matches.append(item)

    chosen_items = exact_matches if exact_matches else fallback_matches[:1]

    entries: list[EnrichedDefinitionEntry] = []
    for item in chosen_items:
        raw_shortdef = item.get("shortdef")
        if not isinstance(raw_shortdef, list):
            continue
        senses = [
            str(s).strip()
            for s in raw_shortdef
            if isinstance(s, str) and s.strip()
        ][:max_senses_per_entry]
        if not senses:
            continue

        pos = str(item.get("fl") or "other").strip().lower() or "other"
        pron: str | None = None
        hwi = item.get("hwi")
        if isinstance(hwi, dict):
            prs = hwi.get("prs")
            if isinstance(prs, list):
                for p in prs:
                    if isinstance(p, dict) and isinstance(p.get("mw"), str) and p["mw"].strip():
                        pron = p["mw"].strip()
                        break

        entries.append(
            EnrichedDefinitionEntry(
                pos=pos,
                ipa=pron,
                senses=senses,
                source="merriam_webster",
                attribution=MERRIAM_WEBSTER_ATTRIBUTION,
            )
        )
        if len(entries) >= max_entries:
            break

    return entries


class DefinitionEnrichmentService:
    """On-demand external dictionary fetcher with local disk cache and offline fallback."""

    def __init__(
        self,
        config: AppConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        request_timeout: float = 6.0,
        empty_cache_ttl_seconds: float = 86400.0,
        error_cache_ttl_seconds: float = 600.0,
    ) -> None:
        self.config = config
        self._http_client = http_client
        self.request_timeout = float(request_timeout)
        self.empty_cache_ttl_seconds = float(empty_cache_ttl_seconds)
        self.error_cache_ttl_seconds = float(error_cache_ttl_seconds)
        self._locks: dict[str, asyncio.Lock] = {}

    @property
    def enabled(self) -> bool:
        """True only when a Merriam-Webster API key is configured."""
        return bool(self.config.merriam_webster_api_key)

    def _get_lock(self, norm_lemma: str) -> asyncio.Lock:
        lock = self._locks.get(norm_lemma)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[norm_lemma] = lock
        return lock

    def cache_file_path(self, lemma: str) -> Path:
        norm = _normalize_lemma(lemma)
        return self.config.definition_cache_dir / f"{_safe_cache_stem(norm)}.json"

    def _read_cache_raw(self, norm_lemma: str) -> dict[str, Any] | None:
        try:
            path = self.cache_file_path(norm_lemma)
        except ValueError:
            return None
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return raw if isinstance(raw, dict) else None

    def _is_negative_cache_fresh(self, norm_lemma: str) -> bool:
        raw = self._read_cache_raw(norm_lemma)
        if raw is None:
            return False
        entries = raw.get("entries")
        if not isinstance(entries, list) or len(entries) > 0:
            return False
        fetched_raw = raw.get("fetched_at")
        if not isinstance(fetched_raw, str):
            return False
        try:
            fetched_at = datetime.fromisoformat(fetched_raw)
        except ValueError:
            return False
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        age = (_utc_now() - fetched_at).total_seconds()
        status = str(raw.get("status") or "empty")
        ttl = (
            self.error_cache_ttl_seconds
            if status == "error"
            else self.empty_cache_ttl_seconds
        )
        return 0.0 <= age < ttl

    def _write_cache_atomic(
        self,
        norm_lemma: str,
        entries: list[EnrichedDefinitionEntry],
        *,
        status: str,
    ) -> None:
        try:
            final_path = self.cache_file_path(norm_lemma)
        except ValueError:
            return
        final_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "lemma": norm_lemma,
            "fetched_at": _utc_now().isoformat(),
            "status": status,
            "entries": [asdict(e) for e in entries],
        }
        tmp_path = final_path.with_suffix(
            f".{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, final_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def get_cached_definition(self, lemma: str) -> list[EnrichedDefinitionEntry] | None:
        """Fast synchronous disk cache lookup. Never performs network I/O."""
        norm = _normalize_lemma(lemma)
        if not norm:
            return None
        raw = self._read_cache_raw(norm)
        if raw is None or raw.get("status") != "ok":
            return None
        raw_entries = raw.get("entries")
        if not isinstance(raw_entries, list) or not raw_entries:
            return None

        parsed: list[EnrichedDefinitionEntry] = []
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            senses = item.get("senses")
            if not isinstance(senses, list) or not senses:
                continue
            parsed.append(
                EnrichedDefinitionEntry(
                    pos=str(item.get("pos") or "other"),
                    ipa=item.get("ipa") if isinstance(item.get("ipa"), str) else None,
                    senses=[str(s) for s in senses if isinstance(s, str) and s.strip()],
                    source=str(item.get("source") or "merriam_webster"),
                    attribution=str(
                        item.get("attribution") or MERRIAM_WEBSTER_ATTRIBUTION
                    ),
                )
            )
        return parsed if parsed else None

    async def _query_merriam_webster(
        self,
        client: httpx.AsyncClient,
        norm_lemma: str,
    ) -> tuple[list[EnrichedDefinitionEntry], bool]:
        api_key = self.config.merriam_webster_api_key
        if not api_key:
            return ([], False)
        url = f"{MERRIAM_WEBSTER_API_URL}/{quote(norm_lemma, safe='')}"
        try:
            resp = await client.get(url, params={"key": api_key})
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return ([], True)
        return (_parse_merriam_webster_entries(payload, norm_lemma), False)

    async def get_or_fetch_definition(
        self,
        lemma: str,
        *,
        force_refresh: bool = False,
    ) -> list[EnrichedDefinitionEntry] | None:
        """Return cached enriched definitions, fetching from Merriam-Webster on miss.

        Returns ``None`` immediately when disabled, not found, or offline.
        """
        if not self.enabled:
            return None
        norm = _normalize_lemma(lemma)
        if not norm:
            return None

        if not force_refresh:
            cached = await asyncio.to_thread(self.get_cached_definition, norm)
            if cached is not None:
                return cached
            if await asyncio.to_thread(self._is_negative_cache_fresh, norm):
                return None

        async with self._get_lock(norm):
            if not force_refresh:
                cached = await asyncio.to_thread(self.get_cached_definition, norm)
                if cached is not None:
                    return cached
                if await asyncio.to_thread(self._is_negative_cache_fresh, norm):
                    return None

            try:
                if self._http_client is not None:
                    entries, had_error = await self._query_merriam_webster(
                        self._http_client, norm
                    )
                else:
                    async with httpx.AsyncClient(
                        timeout=self.request_timeout,
                        follow_redirects=True,
                    ) as client:
                        entries, had_error = await self._query_merriam_webster(
                            client, norm
                        )
            except Exception:
                entries, had_error = [], True

            status = "ok" if entries else ("error" if had_error else "empty")
            await asyncio.to_thread(
                self._write_cache_atomic, norm, entries, status=status
            )
            return entries if entries else None


__all__ = [
    "DefinitionEnrichmentService",
    "EnrichedDefinitionEntry",
    "MERRIAM_WEBSTER_API_URL",
    "MERRIAM_WEBSTER_ATTRIBUTION",
]
