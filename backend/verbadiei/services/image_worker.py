"""Thin backwards-compatible shim re-exporting image worker helpers from ``images.py``."""

from __future__ import annotations

from typing import Any

from verbadiei.services.images import (
    ALLOWED_IMAGE_MIMES,
    PEXELS_API_URL,
    UNSPLASH_API_URL,
    USER_AGENT,
    WIKIMEDIA_API_URL,
    _build_image_url,
    _build_search_queries,
    _clean_html_text,
    _close_worker_client,
    _extract_wikimedia_attribution,
    _get_worker_client,
    _is_acceptable_wikimedia_file,
    _normalize_mime,
    _parse_pexels_photos,
    _parse_unsplash_results,
    _parse_wikimedia_pages,
    _safe_cache_dirname,
    _utc_now,
    _validate_download_response,
    _write_cache_files,
    fetch_and_persist_card_images_worker as _fetch_and_persist_impl,
)


def fetch_and_persist_card_images_worker(
    *,
    request_timeout: float,
    **kwargs: Any,
) -> str:
    """Delegate to the unified implementation using this module's ``_get_worker_client``."""
    client = kwargs.pop("client", None)
    if client is None:
        client = _get_worker_client(request_timeout)
    return _fetch_and_persist_impl(
        request_timeout=request_timeout,
        client=client,
        **kwargs,
    )


__all__ = [
    "ALLOWED_IMAGE_MIMES",
    "PEXELS_API_URL",
    "UNSPLASH_API_URL",
    "USER_AGENT",
    "WIKIMEDIA_API_URL",
    "_build_image_url",
    "_build_search_queries",
    "_clean_html_text",
    "_close_worker_client",
    "_extract_wikimedia_attribution",
    "_get_worker_client",
    "_is_acceptable_wikimedia_file",
    "_normalize_mime",
    "_parse_pexels_photos",
    "_parse_unsplash_results",
    "_parse_wikimedia_pages",
    "_safe_cache_dirname",
    "_utc_now",
    "_validate_download_response",
    "_write_cache_files",
    "fetch_and_persist_card_images_worker",
]
