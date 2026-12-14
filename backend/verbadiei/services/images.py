"""On-demand background image fetcher and local disk cache (SPEC.md §7.3).

Fetches candidate thumbnails from Wikimedia Commons (default, zero API key) and
optionally Pexels / Unsplash when API keys are configured in AppConfig / `.env`.
Caches thumbnails and metadata locally under `config.image_cache_dir`, supports
per-card concurrency deduplication, TTL negative caching, and graceful offline
degradation.
"""

from __future__ import annotations

import asyncio
import html
import json
import mimetypes
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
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
        "about",
        "above",
        "action",
        "after",
        "against",
        "also",
        "another",
        "around",
        "because",
        "become",
        "before",
        "being",
        "between",
        "cause",
        "characterized",
        "condition",
        "concerning",
        "denoting",
        "derived",
        "designed",
        "during",
        "especially",
        "form",
        "from",
        "general",
        "given",
        "having",
        "into",
        "lack",
        "lacking",
        "large",
        "like",
        "made",
        "make",
        "making",
        "manner",
        "more",
        "most",
        "much",
        "often",
        "only",
        "other",
        "over",
        "particular",
        "person",
        "quality",
        "rather",
        "relating",
        "showing",
        "small",
        "some",
        "someone",
        "something",
        "state",
        "such",
        "tending",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "this",
        "those",
        "through",
        "toward",
        "towards",
        "under",
        "used",
        "using",
        "usually",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "without",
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
    unescaped = html.unescape(stripped)
    return " ".join(unescaped.split()).strip()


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
    url_path = urlparse(url).path
    if _SKIP_FILENAME_RE.search(Path(url_path).name):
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
        self._locks: dict[str, asyncio.Lock] = {}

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

    # -- Remote providers ----------------------------------------------------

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

        pages_dict = (data.get("query") or {}).get("pages") or {}
        if not isinstance(pages_dict, dict):
            return ([], False)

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
                    "attribution": _extract_wikimedia_attribution(
                        info.get("extmetadata")
                    ),
                    "source_url": str(
                        info.get("descriptionurl") or info.get("url") or ""
                    ),
                }
            )
            if len(candidates) >= limit:
                break

        return (candidates, False)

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

        photos = data.get("photos")
        if not isinstance(photos, list):
            return ([], False)

        candidates: list[dict[str, Any]] = []
        for photo in photos:
            if not isinstance(photo, dict):
                continue
            src = photo.get("src") or {}
            if not isinstance(src, dict):
                continue
            url = str(
                src.get("medium") or src.get("large") or src.get("original") or ""
            ).strip()
            if not url:
                continue
            photographer = str(photo.get("photographer") or "").strip()
            attribution = (
                f"Photo by {photographer} on Pexels" if photographer else "Pexels"
            )
            candidates.append(
                {
                    "url": url,
                    "media_type": "image/jpeg",
                    "source": "pexels",
                    "attribution": attribution,
                    "source_url": str(photo.get("url") or ""),
                }
            )
            if len(candidates) >= limit:
                break

        return (candidates, False)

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

        results = data.get("results")
        if not isinstance(results, list):
            return ([], False)

        candidates: list[dict[str, Any]] = []
        for photo in results:
            if not isinstance(photo, dict):
                continue
            urls = photo.get("urls") or {}
            if not isinstance(urls, dict):
                continue
            url = str(urls.get("small") or urls.get("regular") or "").strip()
            if not url:
                continue
            user = photo.get("user") or {}
            name = str(user.get("name") or "").strip() if isinstance(user, dict) else ""
            attribution = f"Photo by {name} on Unsplash" if name else "Unsplash"
            links = photo.get("links") or {}
            source_url = (
                str(links.get("html") or "") if isinstance(links, dict) else ""
            )
            candidates.append(
                {
                    "url": url,
                    "media_type": "image/jpeg",
                    "source": "unsplash",
                    "attribution": attribution,
                    "source_url": source_url,
                }
            )
            if len(candidates) >= limit:
                break

        return (candidates, False)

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

        raw_ct = resp.headers.get("content-type")
        if raw_ct:
            ct_clean = raw_ct.split(";", 1)[0].strip().lower()
            if ct_clean == "image/jpg":
                ct_clean = "image/jpeg"
            if ct_clean not in ALLOWED_IMAGE_MIMES:
                # Reject HTML error pages, SVGs, or other non-raster payloads
                if ct_clean != "application/octet-stream":
                    return None
                media_type = _normalize_mime(candidate.get("media_type")) or "image/jpeg"
            else:
                media_type = ct_clean
        else:
            media_type = _normalize_mime(candidate.get("media_type")) or "image/jpeg"

        content = resp.content
        if not content or len(content) > _MAX_IMAGE_BYTES:
            return None

        return (content, media_type, candidate)

    async def _download_and_persist(
        self,
        card_id: str,
        candidates: Sequence[dict[str, Any]],
        *,
        had_error: bool,
        client: httpx.AsyncClient,
    ) -> None:
        cache_dir = self.card_cache_dir(card_id)
        cache_dir.mkdir(parents=True, exist_ok=True)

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

        # Clean old cached image files before writing fresh ones
        for existing in cache_dir.iterdir():
            if existing.is_file() and existing.name != "metadata.json":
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
        try:
            (cache_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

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
            cached = self.get_cached_images(card_id)
            if cached:
                return cached
            if self._is_negative_cache_fresh(card_id):
                return []

        async with self._get_lock(card_id):
            if not force_refresh:
                cached = self.get_cached_images(card_id)
                if cached:
                    return cached
                if self._is_negative_cache_fresh(card_id):
                    return []

            card = self.catalog_db.get_card(card_id)
            if card is None:
                return []

            # Skip abstract words when Brysbaert concreteness rating is known and low
            if (
                card.concreteness is not None
                and card.concreteness < self.min_concreteness
            ):
                return []

            senses = self.catalog_db.get_senses(card_id)
            primary_gloss = senses[0].gloss if senses else ""

            try:
                if self._http_client is not None:
                    candidates, had_error = await self._fetch_candidates_with_client(
                        self._http_client, card.lemma, card.pos, primary_gloss
                    )
                    await self._download_and_persist(
                        card_id,
                        candidates,
                        had_error=had_error,
                        client=self._http_client,
                    )
                else:
                    async with httpx.AsyncClient(
                        timeout=self.request_timeout,
                        follow_redirects=True,
                    ) as client:
                        candidates, had_error = (
                            await self._fetch_candidates_with_client(
                                client, card.lemma, card.pos, primary_gloss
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

            return self.get_cached_images(card_id)

    def get_image_file(self, card_id: str, index: int) -> tuple[Path, str] | None:
        """Return `(path, media_type)` for a cached thumbnail index, or None."""
        for info in self.get_cached_images(card_id):
            if info.index == index:
                return (info.path, info.media_type)
        return None
