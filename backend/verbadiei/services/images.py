"""On-demand background image fetcher and local disk cache.

Fetches candidate thumbnails from Wikimedia Commons (default, zero API key) and
optionally Pexels / Unsplash when API keys are configured in AppConfig / `.env`.
Caches thumbnails and metadata locally under `config.image_cache_dir`, supports
per-card concurrency deduplication, TTL negative caching, and graceful offline
degradation.

In normal operation (no injected mock `http_client`), remote network calls,
SSL/TLS handshakes, image downloads, and disk cache writes are executed inside a
dedicated worker subprocess pool (`image_worker`) so FastAPI's event loop and
Python GIL remain completely responsive.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
import mimetypes
import multiprocessing
from pathlib import Path
import threading
from typing import Any

import httpx

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.services.image_worker import (
    ALLOWED_IMAGE_MIMES,
    PEXELS_API_URL,
    UNSPLASH_API_URL,
    USER_AGENT,
    WIKIMEDIA_API_URL,
    _build_image_url,
    _build_search_queries,
    _clean_html_text,
    _extract_wikimedia_attribution,
    _is_acceptable_wikimedia_file,
    _normalize_mime,
    _parse_pexels_photos,
    _parse_unsplash_results,
    _parse_wikimedia_pages,
    _safe_cache_dirname,
    _utc_now,
    _validate_download_response,
    _write_cache_files,
    fetch_and_persist_card_images_worker,
)

__all__ = [
    "ALLOWED_IMAGE_MIMES",
    "CachedImageInfo",
    "ImageService",
    "PEXELS_API_URL",
    "UNSPLASH_API_URL",
    "USER_AGENT",
    "WIKIMEDIA_API_URL",
]


@dataclass(frozen=True)
class CachedImageInfo:
    """Metadata for a single cached background image thumbnail."""

    index: int
    url: str
    path: Path
    media_type: str
    source: str
    attribution: str


class ImageService:
    """Manages on-demand remote fetching and local disk caching of card thumbnails."""

    def __init__(
        self,
        catalog_db: CatalogDB,
        config: AppConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        max_images: int = 4,
        request_timeout: float = 7.0,
        empty_cache_ttl_seconds: float = 86400.0,
        error_cache_ttl_seconds: float = 600.0,
        min_concreteness: float | None = None,
        use_process_pool: bool = True,
        max_workers: int = 2,
    ) -> None:
        self.catalog_db = catalog_db
        self.config = config
        self._http_client = http_client
        self.max_images = max(1, int(max_images))
        self.request_timeout = float(request_timeout)
        self.empty_cache_ttl_seconds = float(empty_cache_ttl_seconds)
        self.error_cache_ttl_seconds = float(error_cache_ttl_seconds)
        self.min_concreteness = float(
            min_concreteness
            if min_concreteness is not None
            else config.image_min_concreteness
        )
        self.use_process_pool = bool(use_process_pool)
        self._max_workers = max(1, int(max_workers))
        self._pool: ProcessPoolExecutor | None = None
        self._pool_lock = threading.Lock()
        self._closed = False
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_process_pool(self) -> ProcessPoolExecutor:
        with self._pool_lock:
            if self._closed:
                raise RuntimeError("ImageService has been closed")
            if self._pool is None:
                ctx = multiprocessing.get_context("spawn")
                self._pool = ProcessPoolExecutor(
                    max_workers=self._max_workers,
                    mp_context=ctx,
                )
            return self._pool

    def _reset_broken_pool(self, broken: ProcessPoolExecutor) -> None:
        with self._pool_lock:
            if self._pool is broken:
                self._pool = None
        try:
            broken.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def close(self, *, wait: bool = False) -> None:
        """Shut down the background image worker subprocess pool cleanly."""
        with self._pool_lock:
            self._closed = True
            pool = self._pool
            self._pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=wait, cancel_futures=True)
            except Exception:
                pass

    def _user_agent(self) -> str:
        return self.config.image_user_agent or USER_AGENT

    def _get_lock(self, card_id: str) -> asyncio.Lock:
        lock = self._locks.get(card_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[card_id] = lock
        return lock

    def card_cache_dir(self, card_id: str) -> Path:
        """Return the cache directory path for a card_id."""
        return self.config.image_cache_dir / _safe_cache_dirname(card_id)

    def _read_metadata_raw(self, card_id: str) -> Any | None:
        try:
            cache_dir = self.card_cache_dir(card_id)
        except ValueError:
            return None

        metadata_path = cache_dir / "metadata.json"
        if not metadata_path.is_file():
            return None
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _is_negative_cache_fresh(self, card_id: str) -> bool:
        raw = self._read_metadata_raw(card_id)
        if not isinstance(raw, dict):
            return False
        images = raw.get("images")
        if not isinstance(images, list) or len(images) > 0:
            return False
        fetched_at_raw = raw.get("fetched_at")
        if not isinstance(fetched_at_raw, str):
            return False
        try:
            fetched_at = datetime.fromisoformat(fetched_at_raw)
        except ValueError:
            return False
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)

        age_seconds = (_utc_now() - fetched_at).total_seconds()
        status = str(raw.get("status") or "empty")
        ttl = (
            self.error_cache_ttl_seconds
            if status == "error"
            else self.empty_cache_ttl_seconds
        )
        return 0.0 <= age_seconds < ttl

    def get_cached_images(self, card_id: str) -> list[CachedImageInfo]:
        """Fast, synchronous disk cache check. Never performs network I/O."""
        try:
            cache_dir = self.card_cache_dir(card_id)
        except ValueError:
            return []

        raw = self._read_metadata_raw(card_id)
        if raw is None:
            return []

        entries = raw.get("images") if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            return []

        resolved_dir = cache_dir.resolve()
        results: list[CachedImageInfo] = []
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            filename = item.get("filename") or item.get("file")
            if not isinstance(filename, str) or not filename:
                continue
            file_path = (cache_dir / filename).resolve()
            # Guard against directory traversal inside metadata.json
            if resolved_dir not in file_path.parents or not file_path.is_file():
                continue

            entry_index = int(item.get("index", idx))
            media_type = str(
                item.get("media_type")
                or mimetypes.guess_type(file_path.name)[0]
                or "image/jpeg"
            )
            results.append(
                CachedImageInfo(
                    index=entry_index,
                    url=_build_image_url(card_id, entry_index),
                    path=file_path,
                    media_type=media_type,
                    source=str(item.get("source") or "cache"),
                    attribution=str(item.get("attribution") or ""),
                )
            )

        results.sort(key=lambda info: info.index)
        return results

    def _lookup_card_fetch_spec(
        self, card_id: str
    ) -> tuple[str, str, str, Path] | None:
        """Synchronous catalog + concreteness lookup (run in worker thread)."""
        card = self.catalog_db.get_card(card_id)
        if card is None:
            return None

        # Skip abstract words when Brysbaert concreteness rating is known and low
        if (
            card.concreteness is not None
            and card.concreteness < self.min_concreteness
        ):
            return None

        senses = self.catalog_db.get_senses(card_id)
        primary_gloss = senses[0].gloss if senses else ""
        try:
            cache_dir = self.card_cache_dir(card_id)
        except ValueError:
            return None
        return (card.lemma, card.pos, primary_gloss, cache_dir)

    # -- Async in-process providers (used with injected mock http_client) ----

    async def _query_wikimedia_once(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": max(12, limit * 3),
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": 500,
            "format": "json",
        }
        try:
            resp = await client.get(
                WIKIMEDIA_API_URL,
                params=params,
                headers={"User-Agent": self._user_agent()},
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return ([], True)

        return (_parse_wikimedia_pages(data, limit), False)

    async def _search_wikimedia(
        self,
        client: httpx.AsyncClient,
        lemma: str,
        pos: str,
        gloss: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        queries = _build_search_queries(lemma, pos, gloss)
        if not queries:
            return ([], False)

        candidates, had_error = await self._query_wikimedia_once(
            client, queries[0], limit
        )
        seen_urls = {c["url"] for c in candidates}

        # Fallback to bare lemma if gloss-guided query yielded fewer than 2 hits
        if len(candidates) < 2 and len(queries) > 1:
            fb_candidates, fb_error = await self._query_wikimedia_once(
                client, queries[1], limit
            )
            had_error = had_error or fb_error
            for item in fb_candidates:
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)
                    if len(candidates) >= limit:
                        break

        return (candidates[:limit], had_error)

    async def _search_pexels(
        self,
        client: httpx.AsyncClient,
        lemma: str,
        pos: str,
        gloss: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        api_key = self.config.pexels_api_key
        if not api_key:
            return ([], False)

        queries = _build_search_queries(lemma, pos, gloss)
        query = queries[0] if queries else lemma
        try:
            resp = await client.get(
                PEXELS_API_URL,
                params={"query": query, "per_page": limit},
                headers={"Authorization": api_key, "User-Agent": self._user_agent()},
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return ([], True)

        return (_parse_pexels_photos(data, limit), False)

    async def _search_unsplash(
        self,
        client: httpx.AsyncClient,
        lemma: str,
        pos: str,
        gloss: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        access_key = self.config.unsplash_access_key
        if not access_key:
            return ([], False)

        queries = _build_search_queries(lemma, pos, gloss)
        query = queries[0] if queries else lemma
        try:
            resp = await client.get(
                UNSPLASH_API_URL,
                params={"query": query, "per_page": limit},
                headers={
                    "Authorization": f"Client-ID {access_key}",
                    "User-Agent": self._user_agent(),
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return ([], True)

        return (_parse_unsplash_results(data, limit), False)

    async def _fetch_candidates_with_client(
        self,
        client: httpx.AsyncClient,
        lemma: str,
        pos: str,
        gloss: str,
    ) -> tuple[list[dict[str, Any]], bool]:
        candidates: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        had_error = False

        # 1. Primary provider: Wikimedia Commons (zero API key)
        wm_items, wm_err = await self._search_wikimedia(
            client, lemma, pos, gloss, self.max_images
        )
        had_error = had_error or wm_err
        for item in wm_items:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                candidates.append(item)

        # 2. Optional Pexels provider
        if len(candidates) < self.max_images and self.config.pexels_api_key:
            remaining = self.max_images - len(candidates)
            px_items, px_err = await self._search_pexels(
                client, lemma, pos, gloss, remaining
            )
            had_error = had_error or px_err
            for item in px_items:
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)

        # 3. Optional Unsplash provider
        if len(candidates) < self.max_images and self.config.unsplash_access_key:
            remaining = self.max_images - len(candidates)
            un_items, un_err = await self._search_unsplash(
                client, lemma, pos, gloss, remaining
            )
            had_error = had_error or un_err
            for item in un_items:
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)

        return (candidates[: self.max_images], had_error)

    async def _fetch_remote_images(
        self,
        lemma: str,
        pos: str,
        gloss: str,
    ) -> list[dict[str, Any]]:
        """Query configured remote image providers and return candidate metadata dicts."""
        if self._http_client is not None:
            candidates, _ = await self._fetch_candidates_with_client(
                self._http_client, lemma, pos, gloss
            )
            return candidates

        async with httpx.AsyncClient(
            timeout=self.request_timeout,
            follow_redirects=True,
        ) as client:
            candidates, _ = await self._fetch_candidates_with_client(
                client, lemma, pos, gloss
            )
            return candidates

    # -- Download & cache persistence ----------------------------------------

    async def _download_single(
        self,
        client: httpx.AsyncClient,
        candidate: dict[str, Any],
    ) -> tuple[bytes, str, dict[str, Any]] | None:
        url = str(candidate.get("url") or "").strip()
        if not url:
            return None
        try:
            resp = await client.get(url, headers={"User-Agent": self._user_agent()})
            resp.raise_for_status()
        except httpx.HTTPError:
            return None

        return _validate_download_response(
            resp.content,
            resp.headers.get("content-type"),
            candidate,
        )

    async def _download_and_persist(
        self,
        card_id: str,
        candidates: Sequence[dict[str, Any]],
        *,
        had_error: bool,
        client: httpx.AsyncClient,
    ) -> None:
        cache_dir = self.card_cache_dir(card_id)
        downloaded: list[tuple[bytes, str, dict[str, Any]]] = []
        download_had_error = False

        if candidates:
            tasks = [
                self._download_single(client, cand)
                for cand in candidates[: self.max_images]
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception) or res is None:
                    download_had_error = True
                else:
                    downloaded.append(res)

        await asyncio.to_thread(
            _write_cache_files,
            cache_dir,
            card_id,
            downloaded,
            had_error=had_error,
            download_had_error=download_had_error,
        )

    async def _fetch_in_worker_process(
        self,
        *,
        card_id: str,
        lemma: str,
        pos: str,
        gloss: str,
        cache_dir: Path,
    ) -> None:
        """Execute remote search + thumbnail download + disk cache write in a child process."""
        pool = self._get_process_pool()
        loop = asyncio.get_running_loop()
        worker_call = partial(
            fetch_and_persist_card_images_worker,
            card_id=card_id,
            lemma=lemma,
            pos=pos,
            gloss=gloss,
            cache_dir=str(cache_dir),
            user_agent=self._user_agent(),
            pexels_api_key=self.config.pexels_api_key,
            unsplash_access_key=self.config.unsplash_access_key,
            max_images=self.max_images,
            request_timeout=self.request_timeout,
        )
        try:
            await loop.run_in_executor(pool, worker_call)
        except BrokenProcessPool:
            self._reset_broken_pool(pool)

    async def get_or_fetch_images(
        self,
        card_id: str,
        *,
        force_refresh: bool = False,
    ) -> list[CachedImageInfo]:
        """Return cached thumbnails, triggering on-demand remote fetch on cache miss.

        Never raises network or I/O errors; gracefully falls back to `[]`.
        """
        if not force_refresh:
            cached = await asyncio.to_thread(self.get_cached_images, card_id)
            if cached:
                return cached
            if await asyncio.to_thread(self._is_negative_cache_fresh, card_id):
                return []

        async with self._get_lock(card_id):
            if not force_refresh:
                cached = await asyncio.to_thread(self.get_cached_images, card_id)
                if cached:
                    return cached
                if await asyncio.to_thread(self._is_negative_cache_fresh, card_id):
                    return []

            spec = await asyncio.to_thread(self._lookup_card_fetch_spec, card_id)
            if spec is None:
                return []
            lemma, pos, primary_gloss, cache_dir = spec

            try:
                if self._http_client is not None:
                    candidates, had_error = await self._fetch_candidates_with_client(
                        self._http_client, lemma, pos, primary_gloss
                    )
                    await self._download_and_persist(
                        card_id,
                        candidates,
                        had_error=had_error,
                        client=self._http_client,
                    )
                elif self.use_process_pool:
                    await self._fetch_in_worker_process(
                        card_id=card_id,
                        lemma=lemma,
                        pos=pos,
                        gloss=primary_gloss,
                        cache_dir=cache_dir,
                    )
                else:
                    async with httpx.AsyncClient(
                        timeout=self.request_timeout,
                        follow_redirects=True,
                    ) as client:
                        candidates, had_error = (
                            await self._fetch_candidates_with_client(
                                client, lemma, pos, primary_gloss
                            )
                        )
                        await self._download_and_persist(
                            card_id,
                            candidates,
                            had_error=had_error,
                            client=client,
                        )
            except Exception:
                return []

            return await asyncio.to_thread(self.get_cached_images, card_id)

    def get_image_file(self, card_id: str, index: int) -> tuple[Path, str] | None:
        """Return `(path, media_type)` for a cached thumbnail index, or None."""
        for info in self.get_cached_images(card_id):
            if info.index == index:
                return (info.path, info.media_type)
        return None
