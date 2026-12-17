"""On-demand background image fetcher and local disk cache.

Fetches candidate thumbnails from Wikimedia Commons (default, zero API key) and
optionally Pexels / Unsplash when API keys are configured in AppConfig / ``.env``.
Caches thumbnails and metadata locally under ``config.image_cache_dir``, supports
per-card concurrency deduplication, TTL negative caching, and graceful offline
degradation.

Provider search logic is expressed once as a sans-I/O generator (``_search_plan``)
shared by both the synchronous worker-thread path (production) and the async
injected-client path (unit tests), eliminating duplicated provider/parser code.
"""

from __future__ import annotations

import asyncio
import atexit
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import html
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
PEXELS_API_URL = "https://api.pexels.com/v1/search"
UNSPLASH_API_URL = "https://api.unsplash.com/search/photos"
USER_AGENT = "VerbaDiei/0.1 (https://github.com/arkm/VerbaDiei)"

ALLOWED_IMAGE_MIMES: frozenset[str] = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)
_MIME_TO_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
_MAX_IMAGE_BYTES = 5 * 1024 * 1024

_UNSAFE_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[A-Za-z]{4,}")

_SKIP_FILENAME_RE = re.compile(
    r"(\.(svg|tiff?|pdf|djvu|og[gv]|webm|gif|xcf|wav|flac|mp3|midi?)$|"
    r"(^|[\s_\-.])(icon|logo|flag|emblem|symbol|diagram|chart|map|locator|"
    r"coat[_\s]of[_\s]arms|wiktionary|wikipedia|wikibooks|commons-logo|"
    r"blank|placeholder|stub|signature|autograph|wordmark)([\s_\-.]|$))",
    re.IGNORECASE,
)

_GLOSS_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "action", "after", "against", "also", "another",
        "around", "because", "become", "before", "being", "between", "cause",
        "characterized", "condition", "concerning", "denoting", "derived",
        "designed", "during", "especially", "form", "from", "general", "given",
        "having", "into", "lack", "lacking", "large", "like", "made", "make",
        "making", "manner", "more", "most", "much", "often", "only", "other",
        "over", "particular", "person", "quality", "rather", "relating",
        "showing", "small", "some", "someone", "something", "state", "such",
        "tending", "than", "that", "their", "them", "then", "there", "these",
        "they", "thing", "things", "this", "those", "through", "toward",
        "towards", "under", "used", "using", "usually", "very", "what", "when",
        "where", "which", "while", "with", "without",
    }
)


@dataclass(frozen=True)
class CachedImageInfo:
    """Metadata for a single cached background image thumbnail."""

    index: int
    url: str
    path: Path
    media_type: str
    source: str
    attribution: str


# ---------------------------------------------------------------------------
# Pure parsing, validation, and atomic disk-cache helpers
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_mime(raw_mime: str | None) -> str | None:
    if not raw_mime:
        return None
    mime = raw_mime.split(";", 1)[0].strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    return mime if mime in ALLOWED_IMAGE_MIMES else None


def _clean_html_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    stripped = _HTML_TAG_RE.sub(" ", value)
    return " ".join(html.unescape(stripped).split()).strip()


def _safe_cache_dirname(card_id: str) -> str:
    cleaned = _UNSAFE_PATH_CHARS.sub("_", card_id).strip(". ")
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Invalid card_id for cache path: {card_id!r}")
    return cleaned


def _build_image_url(card_id: str, index: int) -> str:
    return f"/api/images/{quote(card_id, safe='')}/{index}"


def _build_search_queries(lemma: str, pos: str, gloss: str) -> list[str]:
    """Build primary (gloss-guided) and fallback (bare lemma) search queries."""
    base = lemma.strip()
    if not base:
        return []
    base_lower = base.lower()
    hints: list[str] = []
    for match in _WORD_RE.finditer(gloss or ""):
        word = match.group(0).lower()
        if word == base_lower or word in _GLOSS_STOPWORDS or word in hints:
            continue
        hints.append(word)
        if len(hints) >= 2:
            break
    queries: list[str] = []
    if hints:
        queries.append(f"{base} {' '.join(hints)}")
    queries.append(base)
    return queries


def _is_acceptable_wikimedia_file(title: str, url: str) -> bool:
    clean_title = title.removeprefix("File:").removeprefix("file:")
    if _SKIP_FILENAME_RE.search(clean_title):
        return False
    if _SKIP_FILENAME_RE.search(Path(urlparse(url).path).name):
        return False
    return True


def _extract_wikimedia_attribution(extmetadata: Any) -> str:
    if not isinstance(extmetadata, dict):
        return "Wikimedia Commons"
    artist = _clean_html_text((extmetadata.get("Artist") or {}).get("value"))
    lic = _clean_html_text((extmetadata.get("LicenseShortName") or {}).get("value"))
    if artist and lic:
        return f"{artist} ({lic})"
    if artist:
        return artist
    if lic:
        return f"Wikimedia Commons ({lic})"
    return "Wikimedia Commons"


def _parse_wikimedia_pages(data: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    pages_dict = (data.get("query") or {}).get("pages") or {}
    if not isinstance(pages_dict, dict):
        return []

    sorted_pages = sorted(
        pages_dict.values(),
        key=lambda p: int(p.get("index", 9999)) if isinstance(p, dict) else 9999,
    )
    candidates: list[dict[str, Any]] = []
    for page in sorted_pages:
        if not isinstance(page, dict):
            continue
        title = str(page.get("title") or "")
        imageinfo_list = page.get("imageinfo")
        if not isinstance(imageinfo_list, list) or not imageinfo_list:
            continue
        info = imageinfo_list[0]
        if not isinstance(info, dict):
            continue
        mime = _normalize_mime(info.get("mime"))
        if mime is None:
            continue
        url = str(info.get("thumburl") or info.get("url") or "").strip()
        if not url or not _is_acceptable_wikimedia_file(title, url):
            continue
        candidates.append(
            {
                "url": url,
                "media_type": mime,
                "source": "wikimedia",
                "attribution": _extract_wikimedia_attribution(info.get("extmetadata")),
                "source_url": str(info.get("descriptionurl") or info.get("url") or ""),
            }
        )
        if len(candidates) >= limit:
            break
    return candidates


def _parse_pexels_photos(data: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("photos"), list):
        return []
    candidates: list[dict[str, Any]] = []
    for photo in data["photos"]:
        if not isinstance(photo, dict) or not isinstance(photo.get("src"), dict):
            continue
        src = photo["src"]
        url = str(src.get("medium") or src.get("large") or src.get("original") or "").strip()
        if not url:
            continue
        photographer = str(photo.get("photographer") or "").strip()
        candidates.append(
            {
                "url": url,
                "media_type": "image/jpeg",
                "source": "pexels",
                "attribution": f"Photo by {photographer} on Pexels" if photographer else "Pexels",
                "source_url": str(photo.get("url") or ""),
            }
        )
        if len(candidates) >= limit:
            break
    return candidates


def _parse_unsplash_results(data: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        return []
    candidates: list[dict[str, Any]] = []
    for photo in data["results"]:
        if not isinstance(photo, dict) or not isinstance(photo.get("urls"), dict):
            continue
        urls = photo["urls"]
        url = str(urls.get("small") or urls.get("regular") or "").strip()
        if not url:
            continue
        user = photo.get("user")
        name = str(user.get("name") or "").strip() if isinstance(user, dict) else ""
        links = photo.get("links")
        candidates.append(
            {
                "url": url,
                "media_type": "image/jpeg",
                "source": "unsplash",
                "attribution": f"Photo by {name} on Unsplash" if name else "Unsplash",
                "source_url": str(links.get("html") or "") if isinstance(links, dict) else "",
            }
        )
        if len(candidates) >= limit:
            break
    return candidates


def _validate_download_response(
    content: bytes,
    raw_content_type: str | None,
    candidate: dict[str, Any],
) -> tuple[bytes, str, dict[str, Any]] | None:
    if raw_content_type:
        ct_clean = raw_content_type.split(";", 1)[0].strip().lower()
        if ct_clean == "image/jpg":
            ct_clean = "image/jpeg"
        if ct_clean not in ALLOWED_IMAGE_MIMES:
            if ct_clean != "application/octet-stream":
                return None
            media_type = _normalize_mime(candidate.get("media_type")) or "image/jpeg"
        else:
            media_type = ct_clean
    else:
        media_type = _normalize_mime(candidate.get("media_type")) or "image/jpeg"

    if not content or len(content) > _MAX_IMAGE_BYTES:
        return None
    return (content, media_type, candidate)


def _write_cache_files(
    cache_dir: Path,
    card_id: str,
    downloaded: list[tuple[bytes, str, dict[str, Any]]],
    *,
    had_error: bool,
    download_had_error: bool,
) -> str:
    """Persist downloaded thumbnails and write metadata.json atomically."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for existing in cache_dir.iterdir():
        if (
            existing.is_file()
            and existing.name != "metadata.json"
            and not existing.name.endswith(".tmp")
        ):
            try:
                existing.unlink()
            except OSError:
                pass

    image_entries: list[dict[str, Any]] = []
    for idx, (content, media_type, cand) in enumerate(downloaded):
        ext = _MIME_TO_EXT.get(media_type, ".jpg")
        filename = f"{idx}{ext}"
        try:
            (cache_dir / filename).write_bytes(content)
        except OSError:
            continue
        image_entries.append(
            {
                "index": idx,
                "filename": filename,
                "media_type": media_type,
                "source": str(cand.get("source") or "wikimedia"),
                "attribution": str(cand.get("attribution") or ""),
                "source_url": str(cand.get("source_url") or ""),
            }
        )

    if image_entries:
        status = "ok"
    elif had_error or download_had_error:
        status = "error"
    else:
        status = "empty"

    metadata = {
        "card_id": card_id,
        "fetched_at": _utc_now().isoformat(),
        "status": status,
        "images": image_entries,
    }
    tmp_path = cache_dir / f"metadata.{os.getpid()}.{threading.get_ident()}.tmp"
    final_path = cache_dir / "metadata.json"
    try:
        tmp_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.replace(tmp_path, final_path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return status


# ---------------------------------------------------------------------------
# Unified sans-I/O search plan + sync / async drivers
# ---------------------------------------------------------------------------


def _search_plan(
    *,
    lemma: str,
    pos: str,
    gloss: str,
    user_agent: str,
    pexels_api_key: str | None,
    unsplash_access_key: str | None,
    max_images: int,
) -> Generator[
    tuple[str, dict[str, Any], dict[str, str]],
    tuple[Any, bool],
    tuple[list[dict[str, Any]], bool],
]:
    """Single source of truth for Wikimedia -> Pexels -> Unsplash candidate search."""
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    had_error = False

    def _add(items: list[dict[str, Any]]) -> None:
        for item in items:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                candidates.append(item)
                if len(candidates) >= max_images:
                    break

    queries = _build_search_queries(lemma, pos, gloss)
    if queries:
        for idx, query in enumerate(queries[:2]):
            if idx == 1 and len(candidates) >= 2:
                break
            data, err = yield (
                WIKIMEDIA_API_URL,
                {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrnamespace": 6,
                    "gsrlimit": max(12, max_images * 3),
                    "prop": "imageinfo",
                    "iiprop": "url|mime|extmetadata",
                    "iiurlwidth": 500,
                    "format": "json",
                },
                {"User-Agent": user_agent},
            )
            had_error = had_error or err
            if data is not None:
                _add(_parse_wikimedia_pages(data, max_images))

    if len(candidates) < max_images and pexels_api_key:
        rem = max_images - len(candidates)
        query = queries[0] if queries else lemma
        data, err = yield (
            PEXELS_API_URL,
            {"query": query, "per_page": rem},
            {"Authorization": pexels_api_key, "User-Agent": user_agent},
        )
        had_error = had_error or err
        if data is not None:
            _add(_parse_pexels_photos(data, rem))

    if len(candidates) < max_images and unsplash_access_key:
        rem = max_images - len(candidates)
        query = queries[0] if queries else lemma
        data, err = yield (
            UNSPLASH_API_URL,
            {"query": query, "per_page": rem},
            {
                "Authorization": f"Client-ID {unsplash_access_key}",
                "User-Agent": user_agent,
            },
        )
        had_error = had_error or err
        if data is not None:
            _add(_parse_unsplash_results(data, rem))

    return (candidates[:max_images], had_error)


def _run_search_sync(
    client: httpx.Client, **kwargs: Any
) -> tuple[list[dict[str, Any]], bool]:
    gen = _search_plan(**kwargs)
    try:
        url, params, headers = next(gen)
        while True:
            try:
                resp = client.get(url, params=params, headers=headers)
                resp.raise_for_status()
                reply: tuple[Any, bool] = (resp.json(), False)
            except (httpx.HTTPError, ValueError):
                reply = (None, True)
            url, params, headers = gen.send(reply)
    except StopIteration as done:
        return done.value


async def _run_search_async(
    client: httpx.AsyncClient, **kwargs: Any
) -> tuple[list[dict[str, Any]], bool]:
    gen = _search_plan(**kwargs)
    try:
        url, params, headers = next(gen)
        while True:
            try:
                resp = await client.get(url, params=params, headers=headers)
                resp.raise_for_status()
                reply: tuple[Any, bool] = (resp.json(), False)
            except (httpx.HTTPError, ValueError):
                reply = (None, True)
            url, params, headers = gen.send(reply)
    except StopIteration as done:
        return done.value


def _download_single_sync(
    client: httpx.Client,
    candidate: dict[str, Any],
    user_agent: str,
) -> tuple[bytes, str, dict[str, Any]] | None:
    url = str(candidate.get("url") or "").strip()
    if not url:
        return None
    try:
        resp = client.get(url, headers={"User-Agent": user_agent})
        resp.raise_for_status()
    except httpx.HTTPError:
        return None
    return _validate_download_response(
        resp.content, resp.headers.get("content-type"), candidate
    )


async def _download_single_async(
    client: httpx.AsyncClient,
    candidate: dict[str, Any],
    user_agent: str,
) -> tuple[bytes, str, dict[str, Any]] | None:
    url = str(candidate.get("url") or "").strip()
    if not url:
        return None
    try:
        resp = await client.get(url, headers={"User-Agent": user_agent})
        resp.raise_for_status()
    except httpx.HTTPError:
        return None
    return _validate_download_response(
        resp.content, resp.headers.get("content-type"), candidate
    )


# ---------------------------------------------------------------------------
# Worker-thread persistent HTTP client & synchronous entrypoint
# ---------------------------------------------------------------------------

_THREAD_LOCAL = threading.local()
_WORKER_CLIENTS_LOCK = threading.Lock()
_WORKER_CLIENTS: list[httpx.Client] = []


def _close_worker_client() -> None:
    with _WORKER_CLIENTS_LOCK:
        clients = list(_WORKER_CLIENTS)
        _WORKER_CLIENTS.clear()
    for client in clients:
        try:
            client.close()
        except Exception:
            pass
    if hasattr(_THREAD_LOCAL, "http_client"):
        _THREAD_LOCAL.http_client = None
    if hasattr(_THREAD_LOCAL, "client_timeout"):
        _THREAD_LOCAL.client_timeout = None


atexit.register(_close_worker_client)


def _get_worker_client(timeout: float) -> httpx.Client:
    """Reuse one keep-alive ``httpx.Client`` per worker thread."""
    client: httpx.Client | None = getattr(_THREAD_LOCAL, "http_client", None)
    current_timeout: float | None = getattr(_THREAD_LOCAL, "client_timeout", None)
    if client is None or current_timeout != timeout or client.is_closed:
        if client is not None and not client.is_closed:
            try:
                client.close()
            except Exception:
                pass
        client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=6),
        )
        _THREAD_LOCAL.http_client = client
        _THREAD_LOCAL.client_timeout = timeout
        with _WORKER_CLIENTS_LOCK:
            _WORKER_CLIENTS.append(client)
    return client


def fetch_and_persist_card_images_worker(
    *,
    card_id: str,
    lemma: str,
    pos: str,
    gloss: str,
    cache_dir: str,
    user_agent: str,
    pexels_api_key: str | None,
    unsplash_access_key: str | None,
    max_images: int,
    request_timeout: float,
    client: httpx.Client | None = None,
) -> str:
    """Worker entrypoint: search, download, and atomically cache card images."""
    active_client = client if client is not None else _get_worker_client(request_timeout)
    candidates, had_error = _run_search_sync(
        active_client,
        lemma=lemma,
        pos=pos,
        gloss=gloss,
        user_agent=user_agent,
        pexels_api_key=pexels_api_key,
        unsplash_access_key=unsplash_access_key,
        max_images=max_images,
    )

    downloaded: list[tuple[bytes, str, dict[str, Any]]] = []
    download_had_error = False
    selected = candidates[:max_images]
    if len(selected) == 1:
        res = _download_single_sync(active_client, selected[0], user_agent)
        if res is None:
            download_had_error = True
        else:
            downloaded.append(res)
    elif len(selected) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(selected))) as dl_pool:
            futures = [
                dl_pool.submit(_download_single_sync, active_client, cand, user_agent)
                for cand in selected
            ]
            for fut in futures:
                try:
                    res = fut.result()
                except Exception:
                    res = None
                if res is None:
                    download_had_error = True
                else:
                    downloaded.append(res)

    return _write_cache_files(
        Path(cache_dir),
        card_id,
        downloaded,
        had_error=had_error,
        download_had_error=download_had_error,
    )


# ---------------------------------------------------------------------------
# ImageService facade
# ---------------------------------------------------------------------------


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
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = threading.Lock()
        self._closed = False
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_worker_pool(self) -> ThreadPoolExecutor:
        with self._pool_lock:
            if self._closed:
                raise RuntimeError("ImageService has been closed")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="verbadiei-img",
                )
            return self._pool

    def close(self, *, wait: bool = False) -> None:
        """Shut down the background image worker thread pool cleanly."""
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
        card = self.catalog_db.get_card(card_id)
        if card is None:
            return None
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

    async def _fetch_and_persist_async(
        self,
        *,
        client: httpx.AsyncClient,
        card_id: str,
        lemma: str,
        pos: str,
        gloss: str,
        cache_dir: Path,
    ) -> None:
        ua = self._user_agent()
        candidates, had_error = await _run_search_async(
            client,
            lemma=lemma,
            pos=pos,
            gloss=gloss,
            user_agent=ua,
            pexels_api_key=self.config.pexels_api_key,
            unsplash_access_key=self.config.unsplash_access_key,
            max_images=self.max_images,
        )
        downloaded: list[tuple[bytes, str, dict[str, Any]]] = []
        download_had_error = False
        if candidates:
            tasks = [
                _download_single_async(client, cand, ua)
                for cand in candidates[: self.max_images]
            ]
            for res in await asyncio.gather(*tasks, return_exceptions=True):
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
        """Execute remote search + thumbnail download + disk cache write in a worker thread."""
        pool = self._get_worker_pool()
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
        await loop.run_in_executor(pool, worker_call)

    async def get_or_fetch_images(
        self,
        card_id: str,
        *,
        force_refresh: bool = False,
    ) -> list[CachedImageInfo]:
        """Return cached thumbnails, triggering on-demand remote fetch on cache miss.

        Never raises network or I/O errors; gracefully falls back to ``[]``.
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
                    await self._fetch_and_persist_async(
                        client=self._http_client,
                        card_id=card_id,
                        lemma=lemma,
                        pos=pos,
                        gloss=primary_gloss,
                        cache_dir=cache_dir,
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
                        await self._fetch_and_persist_async(
                            client=client,
                            card_id=card_id,
                            lemma=lemma,
                            pos=pos,
                            gloss=primary_gloss,
                            cache_dir=cache_dir,
                        )
            except Exception:
                return []

            return await asyncio.to_thread(self.get_cached_images, card_id)

    def get_image_file(self, card_id: str, index: int) -> tuple[Path, str] | None:
        """Return ``(path, media_type)`` for a cached thumbnail index, or None."""
        for info in self.get_cached_images(card_id):
            if info.index == index:
                return (info.path, info.media_type)
        return None


__all__ = [
    "ALLOWED_IMAGE_MIMES",
    "CachedImageInfo",
    "ImageService",
    "PEXELS_API_URL",
    "UNSPLASH_API_URL",
    "USER_AGENT",
    "WIKIMEDIA_API_URL",
    "fetch_and_persist_card_images_worker",
]
