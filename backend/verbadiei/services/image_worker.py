"""Isolated subprocess worker and shared helpers for background image fetching.

Running remote image search, TLS handshakes, thumbnail downloads, and disk cache
writes inside a dedicated worker process keeps FastAPI's event loop and GIL
completely free so UI study interactions never lag.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote, urlparse

import httpx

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

    return candidates


def _parse_pexels_photos(data: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    photos = data.get("photos")
    if not isinstance(photos, list):
        return []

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

    return candidates


def _parse_unsplash_results(data: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    results = data.get("results")
    if not isinstance(results, list):
        return []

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
            # Reject HTML error pages, SVGs, or other non-raster payloads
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

    # Clean old cached image files before writing fresh ones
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
    tmp_path = cache_dir / f"metadata.{os.getpid()}.tmp"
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
# Worker-process persistent HTTP client & synchronous fetch entrypoint
# ---------------------------------------------------------------------------

_WORKER_HTTP_CLIENT: httpx.Client | None = None
_WORKER_CLIENT_TIMEOUT: float | None = None


def _close_worker_client() -> None:
    global _WORKER_HTTP_CLIENT, _WORKER_CLIENT_TIMEOUT
    client = _WORKER_HTTP_CLIENT
    _WORKER_HTTP_CLIENT = None
    _WORKER_CLIENT_TIMEOUT = None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


atexit.register(_close_worker_client)


def _get_worker_client(timeout: float) -> httpx.Client:
    """Reuse one httpx.Client per worker process (avoids repeated SSL cert loads)."""
    global _WORKER_HTTP_CLIENT, _WORKER_CLIENT_TIMEOUT
    if _WORKER_HTTP_CLIENT is None or _WORKER_CLIENT_TIMEOUT != timeout:
        _close_worker_client()
        _WORKER_HTTP_CLIENT = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=6),
        )
        _WORKER_CLIENT_TIMEOUT = timeout
    return _WORKER_HTTP_CLIENT


def _query_wikimedia_sync(
    client: httpx.Client,
    query: str,
    limit: int,
    user_agent: str,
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
        resp = client.get(
            WIKIMEDIA_API_URL,
            params=params,
            headers={"User-Agent": user_agent},
        )
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return ([], True)
    return (_parse_wikimedia_pages(data, limit), False)


def _search_candidates_sync(
    client: httpx.Client,
    *,
    lemma: str,
    pos: str,
    gloss: str,
    user_agent: str,
    pexels_api_key: str | None,
    unsplash_access_key: str | None,
    max_images: int,
) -> tuple[list[dict[str, Any]], bool]:
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    had_error = False

    queries = _build_search_queries(lemma, pos, gloss)
    if queries:
        wm_items, wm_err = _query_wikimedia_sync(
            client, queries[0], max_images, user_agent
        )
        had_error = had_error or wm_err
        for item in wm_items:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                candidates.append(item)

        if len(candidates) < 2 and len(queries) > 1:
            fb_items, fb_err = _query_wikimedia_sync(
                client, queries[1], max_images, user_agent
            )
            had_error = had_error or fb_err
            for item in fb_items:
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)
                    if len(candidates) >= max_images:
                        break

    if len(candidates) < max_images and pexels_api_key:
        remaining = max_images - len(candidates)
        query = queries[0] if queries else lemma
        try:
            resp = client.get(
                PEXELS_API_URL,
                params={"query": query, "per_page": remaining},
                headers={"Authorization": pexels_api_key, "User-Agent": user_agent},
            )
            resp.raise_for_status()
            px_items = _parse_pexels_photos(resp.json(), remaining)
        except (httpx.HTTPError, ValueError):
            had_error = True
            px_items = []
        for item in px_items:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                candidates.append(item)

    if len(candidates) < max_images and unsplash_access_key:
        remaining = max_images - len(candidates)
        query = queries[0] if queries else lemma
        try:
            resp = client.get(
                UNSPLASH_API_URL,
                params={"query": query, "per_page": remaining},
                headers={
                    "Authorization": f"Client-ID {unsplash_access_key}",
                    "User-Agent": user_agent,
                },
            )
            resp.raise_for_status()
            un_items = _parse_unsplash_results(resp.json(), remaining)
        except (httpx.HTTPError, ValueError):
            had_error = True
            un_items = []
        for item in un_items:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                candidates.append(item)

    return (candidates[:max_images], had_error)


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
        resp.content,
        resp.headers.get("content-type"),
        candidate,
    )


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
) -> str:
    """Process-pool entrypoint: search, download, and atomically cache card images."""
    client = _get_worker_client(request_timeout)
    candidates, had_error = _search_candidates_sync(
        client,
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
        res = _download_single_sync(client, selected[0], user_agent)
        if res is None:
            download_had_error = True
        else:
            downloaded.append(res)
    elif len(selected) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(selected))) as dl_pool:
            futures = [
                dl_pool.submit(_download_single_sync, client, cand, user_agent)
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
