"""Unit tests for the on-demand background ImageService (Wikimedia, Pexels, Unsplash, caching)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.services.images import (
    PEXELS_API_URL,
    UNSPLASH_API_URL,
    USER_AGENT,
    WIKIMEDIA_API_URL,
    ImageService,
)

FAKE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIFfake-jpeg-bytes"
FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"
FAKE_WEBP = b"RIFF\x12\x00\x00\x00WEBPfake-webp"


@pytest.fixture(scope="module")
def seeded_catalog_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("images_catalog") / "catalog.sqlite"
    build_seed_catalog(path)
    return path


def _make_config(
    tmp_path: Path,
    catalog_path: Path,
    *,
    pexels_api_key: str | None = None,
    unsplash_access_key: str | None = None,
) -> AppConfig:
    return AppConfig(
        data_dir=tmp_path,
        catalog_db_path=catalog_path,
        user_db_path=tmp_path / "user.sqlite",
        image_cache_dir=tmp_path / "image_cache",
        pexels_api_key=pexels_api_key,
        unsplash_access_key=unsplash_access_key,
    )


def _wikimedia_page(
    page_id: int,
    index: int,
    title: str,
    mime: str,
    thumburl: str,
    *,
    artist: str = "Jane Doe",
    license_name: str = "CC BY-SA 4.0",
) -> tuple[str, dict[str, Any]]:
    return (
        str(page_id),
        {
            "pageid": page_id,
            "index": index,
            "title": title,
            "imageinfo": [
                {
                    "url": thumburl,
                    "thumburl": thumburl,
                    "descriptionurl": f"https://commons.wikimedia.org/wiki/{title}",
                    "mime": mime,
                    "extmetadata": {
                        "Artist": {"value": f"<a href='#'>{artist}</a>"},
                        "LicenseShortName": {"value": license_name},
                    },
                }
            ],
        },
    )


# ---------------------------------------------------------------------------
# 1. Wikimedia Commons happy path + filtering + disk cache hit
# ---------------------------------------------------------------------------


class TestWikimediaAndCache:
    async def test_wikimedia_happy_path_filters_non_raster_and_caches(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        api_calls: list[httpx.Request] = []
        download_calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("user-agent") == USER_AGENT
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                api_calls.append(request)
                pages = dict(
                    [
                        _wikimedia_page(
                            1,
                            1,
                            "File:Desert_wildflowers.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/wildflowers.jpg",
                            artist="Alice Smith",
                        ),
                        _wikimedia_page(
                            2,
                            2,
                            "File:Diagram_vector.svg",
                            "image/svg+xml",
                            "https://upload.wikimedia.org/thumb/diagram.svg",
                        ),
                        _wikimedia_page(
                            3,
                            3,
                            "File:Wiktionary_logo_icon.png",
                            "image/png",
                            "https://upload.wikimedia.org/thumb/logo_icon.png",
                        ),
                        _wikimedia_page(
                            4,
                            4,
                            "File:Morning_dew.png",
                            "image/png",
                            "https://upload.wikimedia.org/thumb/dew.png",
                            artist="Bob Photographer",
                            license_name="CC0",
                        ),
                        _wikimedia_page(
                            5,
                            5,
                            "File:Scanned_book.pdf",
                            "application/pdf",
                            "https://upload.wikimedia.org/thumb/book.pdf",
                        ),
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})

            download_calls.append(url)
            if url.endswith("wildflowers.jpg"):
                return httpx.Response(
                    200, content=FAKE_JPEG, headers={"content-type": "image/jpeg"}
                )
            if url.endswith("dew.png"):
                return httpx.Response(
                    200, content=FAKE_PNG, headers={"content-type": "image/png"}
                )
            return httpx.Response(404)

        cfg = _make_config(tmp_path, seeded_catalog_path)
        card_id = "ephemeral#adj#e1#c1"

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)

                # Before fetch, synchronous cache check is empty
                assert svc.get_cached_images(card_id) == []

                images = await svc.get_or_fetch_images(card_id)
                assert len(images) == 2
                assert len(api_calls) == 1
                assert len(download_calls) == 2

                # URL-encoded card_id (# -> %23)
                assert images[0].index == 0
                assert images[0].url == "/api/images/ephemeral%23adj%23e1%23c1/0"
                assert images[0].media_type == "image/jpeg"
                assert images[0].source == "wikimedia"
                assert images[0].attribution == "Alice Smith (CC BY-SA 4.0)"

                assert images[1].index == 1
                assert images[1].url == "/api/images/ephemeral%23adj%23e1%23c1/1"
                assert images[1].media_type == "image/png"
                assert images[1].attribution == "Bob Photographer (CC0)"

                # SVG, PDF, and icon/logo were all skipped
                assert all("svg" not in u and "logo" not in u and "pdf" not in u for u in download_calls)

                # Local disk files and get_image_file work
                file0 = svc.get_image_file(card_id, 0)
                assert file0 is not None
                assert file0[0].read_bytes() == FAKE_JPEG
                assert file0[1] == "image/jpeg"

                file1 = svc.get_image_file(card_id, 1)
                assert file1 is not None
                assert file1[0].read_bytes() == FAKE_PNG
                assert file1[1] == "image/png"

                # Second call hits disk cache with ZERO network calls
                cached_again = await svc.get_or_fetch_images(card_id)
                assert cached_again == images
                assert len(api_calls) == 1
                assert len(download_calls) == 2

    async def test_wikimedia_fallback_to_bare_lemma_when_gloss_query_sparse(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        queries_seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                gsrsearch = request.url.params.get("gsrsearch", "")
                queries_seen.append(gsrsearch)
                if len(queries_seen) == 1:
                    # First (gloss-guided) query returns 0 hits
                    return httpx.Response(200, json={"query": {"pages": {}}})
                # Second (bare lemma) query returns a real photo
                pages = dict(
                    [
                        _wikimedia_page(
                            10,
                            1,
                            "File:Petrichor_rain.webp",
                            "image/webp",
                            "https://upload.wikimedia.org/thumb/rain.webp",
                        )
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})
            return httpx.Response(
                200, content=FAKE_WEBP, headers={"content-type": "image/webp"}
            )

        cfg = _make_config(tmp_path, seeded_catalog_path)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)
                images = await svc.get_or_fetch_images("petrichor#noun#e1#c1")
                assert len(queries_seen) == 2
                assert queries_seen[1] == "petrichor"
                assert len(images) == 1
                assert images[0].media_type == "image/webp"


# ---------------------------------------------------------------------------
# 2. Optional Pexels & Unsplash providers
# ---------------------------------------------------------------------------


class TestOptionalProviders:
    async def test_pexels_and_unsplash_fill_remaining_slots(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                return httpx.Response(200, json={"query": {"pages": {}}})
            if url.startswith(PEXELS_API_URL):
                assert request.headers.get("authorization") == "pexels-secret"
                return httpx.Response(
                    200,
                    json={
                        "photos": [
                            {
                                "url": "https://www.pexels.com/photo/1/",
                                "photographer": "Dana Pexels",
                                "src": {"medium": "https://images.pexels.com/1.jpg"},
                            },
                            {
                                "url": "https://www.pexels.com/photo/2/",
                                "photographer": "Eli Pexels",
                                "src": {"medium": "https://images.pexels.com/2.jpg"},
                            },
                        ]
                    },
                )
            if url.startswith(UNSPLASH_API_URL):
                assert request.headers.get("authorization") == "Client-ID unsplash-secret"
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "urls": {"small": "https://images.unsplash.com/3.jpg"},
                                "user": {"name": "Fay Unsplash"},
                                "links": {"html": "https://unsplash.com/photos/3"},
                            }
                        ]
                    },
                )
            return httpx.Response(
                200, content=FAKE_JPEG, headers={"content-type": "image/jpeg"}
            )

        cfg = _make_config(
            tmp_path,
            seeded_catalog_path,
            pexels_api_key="pexels-secret",
            unsplash_access_key="unsplash-secret",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client, max_images=4)
                images = await svc.get_or_fetch_images("bridge#noun#e1#c1")
                assert len(images) == 3
                sources = [img.source for img in images]
                assert sources == ["pexels", "pexels", "unsplash"]
                assert "Dana Pexels" in images[0].attribution
                assert "Fay Unsplash" in images[2].attribution


# ---------------------------------------------------------------------------
# 3. Offline / HTTP 500 / Timeout resilience & negative caching TTL
# ---------------------------------------------------------------------------


class TestOfflineResilienceAndNegativeCache:
    async def test_offline_error_returns_empty_and_writes_negative_cache(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectTimeout("simulated offline timeout")

        cfg = _make_config(tmp_path, seeded_catalog_path)
        card_id = "laconic#adj#e1#c1"

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)
                res1 = await svc.get_or_fetch_images(card_id)
                assert res1 == []
                assert calls >= 1
                calls_after_first = calls

                # Negative cache metadata written with status="error"
                meta_path = svc.card_cache_dir(card_id) / "metadata.json"
                assert meta_path.is_file()
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                assert meta["images"] == []
                assert meta["status"] == "error"

                # Immediate retry respects negative cache TTL -> zero new network calls
                res2 = await svc.get_or_fetch_images(card_id)
                assert res2 == []
                assert calls == calls_after_first

                # Expired TTL re-attempts fetch
                stale_time = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
                meta["fetched_at"] = stale_time
                meta_path.write_text(json.dumps(meta), encoding="utf-8")

                res3 = await svc.get_or_fetch_images(card_id)
                assert res3 == []
                assert calls > calls_after_first

    async def test_http_500_graceful_fallback(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="Internal Server Error")

        cfg = _make_config(tmp_path, seeded_catalog_path)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)
                assert await svc.get_or_fetch_images("water#noun#e1#c1") == []

    async def test_empty_result_writes_empty_negative_cache_and_force_refresh_overrides(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        phase = 1

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                if phase == 1:
                    return httpx.Response(200, json={"query": {"pages": {}}})
                pages = dict(
                    [
                        _wikimedia_page(
                            99,
                            1,
                            "File:Fresh_photo.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/fresh.jpg",
                        )
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})
            return httpx.Response(
                200, content=FAKE_JPEG, headers={"content-type": "image/jpeg"}
            )

        cfg = _make_config(tmp_path, seeded_catalog_path)
        card_id = "aporia#noun#e1#c1"
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)
                assert await svc.get_or_fetch_images(card_id) == []

                meta = json.loads(
                    (svc.card_cache_dir(card_id) / "metadata.json").read_text(encoding="utf-8")
                )
                assert meta["status"] == "empty"
                assert meta["images"] == []

                # Even when upstream now has images, cached empty result holds until force_refresh
                phase = 2
                assert await svc.get_or_fetch_images(card_id) == []

                refreshed = await svc.get_or_fetch_images(card_id, force_refresh=True)
                assert len(refreshed) == 1
                assert refreshed[0].media_type == "image/jpeg"

    async def test_unknown_card_and_non_image_download_rejected(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                pages = dict(
                    [
                        _wikimedia_page(
                            77,
                            1,
                            "File:Bad_response.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/bad.jpg",
                        )
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})
            # Upstream returns an HTML error page despite 200 OK
            return httpx.Response(
                200, content=b"<html>blocked</html>", headers={"content-type": "text/html"}
            )

        cfg = _make_config(tmp_path, seeded_catalog_path)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)
                # Unknown card triggers zero network calls
                assert await svc.get_or_fetch_images("does_not_exist#noun#e1#c1") == []
                assert calls == 0

                # Non-image HTML payload is rejected cleanly
                assert await svc.get_or_fetch_images("axiom#noun#e1#c1") == []
                assert calls >= 1


# ---------------------------------------------------------------------------
# 4. Concurrency deduplication & URL-encoding safety
# ---------------------------------------------------------------------------


class TestConcurrencyAndEncoding:
    async def test_concurrent_fetches_deduplicate_to_single_remote_call(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        api_calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal api_calls
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                api_calls += 1
                await asyncio.sleep(0.05)
                pages = dict(
                    [
                        _wikimedia_page(
                            21,
                            1,
                            "File:River_valley.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/river1.jpg",
                        ),
                        _wikimedia_page(
                            22,
                            2,
                            "File:River_bend.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/river2.jpg",
                        ),
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})
            return httpx.Response(
                200, content=FAKE_JPEG, headers={"content-type": "image/jpeg"}
            )

        cfg = _make_config(tmp_path, seeded_catalog_path)
        card_id = "river#noun#e1#c1"

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(seeded_catalog_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)
                results = await asyncio.gather(
                    svc.get_or_fetch_images(card_id),
                    svc.get_or_fetch_images(card_id),
                    svc.get_or_fetch_images(card_id),
                    svc.get_or_fetch_images(card_id),
                )
                assert api_calls == 1
                assert all(len(r) == 2 for r in results)
                assert results[0] == results[1] == results[2] == results[3]

    def test_url_encoding_handles_hash_and_spaces(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        cfg = _make_config(tmp_path, seeded_catalog_path)
        card_id = "ice cream#noun#e1#c1"
        with CatalogDB(seeded_catalog_path, read_only=True) as cat:
            svc = ImageService(cat, cfg)
            cdir = svc.card_cache_dir(card_id)
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "0.jpg").write_bytes(FAKE_JPEG)
            (cdir / "metadata.json").write_text(
                json.dumps(
                    {
                        "card_id": card_id,
                        "fetched_at": datetime.now(timezone.utc).isoformat(),
                        "status": "ok",
                        "images": [
                            {
                                "index": 0,
                                "filename": "0.jpg",
                                "media_type": "image/jpeg",
                                "source": "wikimedia",
                                "attribution": "CC0",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cached = svc.get_cached_images(card_id)
            assert len(cached) == 1
            assert cached[0].url == "/api/images/ice%20cream%23noun%23e1%23c1/0"


class TestConcretenessGating:
    async def test_abstract_word_skipped_with_zero_network_calls(
        self, tmp_path: Path
    ) -> None:
        import sqlite3
        from verbadiei.db.catalog_schema import init_catalog_schema

        cat_path = tmp_path / "conc_cat.sqlite"
        conn = sqlite3.connect(str(cat_path))
        init_catalog_schema(conn)
        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance, concreteness
            ) VALUES (?, ?, ?, 1, 1, 0.5, 4.0, 0.5, ?)
            """,
            [
                ("abstract#noun#e1#c1", "abstract", "noun", 2.1),
                ("concrete#noun#e1#c1", "concrete", "noun", 4.6),
                ("unrated#noun#e1#c1", "unrated", "noun", None),
            ],
        )
        conn.executemany(
            "INSERT INTO senses (sense_id, card_id, sense_order, gloss) VALUES (?, ?, 1, ?)",
            [
                ("s1", "abstract#noun#e1#c1", "A purely abstract idea."),
                ("s2", "concrete#noun#e1#c1", "A solid stone bridge."),
                ("s3", "unrated#noun#e1#c1", "A wooden barrel."),
            ],
        )
        conn.commit()
        conn.close()

        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                pages = dict(
                    [
                        _wikimedia_page(
                            101,
                            1,
                            "File:Bridge_photo.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/bridge.jpg",
                        )
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})
            return httpx.Response(
                200, content=FAKE_JPEG, headers={"content-type": "image/jpeg"}
            )

        cfg = _make_config(tmp_path, cat_path)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with CatalogDB(cat_path, read_only=True) as cat:
                svc = ImageService(cat, cfg, http_client=client)

                # Abstract word (concreteness=2.1 < 3.0) -> [] with zero network calls
                assert await svc.get_or_fetch_images("abstract#noun#e1#c1") == []
                assert calls == 0

                # Concrete word (concreteness=4.6 >= 3.0) -> fetches normally
                concrete_imgs = await svc.get_or_fetch_images("concrete#noun#e1#c1")
                assert len(concrete_imgs) == 1
                assert calls >= 1

                # Unrated word (concreteness=None) -> allowed & fetches normally
                calls_before = calls
                unrated_imgs = await svc.get_or_fetch_images("unrated#noun#e1#c1")
                assert len(unrated_imgs) == 1
                assert calls > calls_before


class TestSubprocessImageWorker:
    def test_worker_fetches_and_persists_atomically_with_mock_client(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from verbadiei.services import image_worker

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.startswith(WIKIMEDIA_API_URL):
                pages = dict(
                    [
                        _wikimedia_page(
                            201,
                            1,
                            "File:Lantern_glow.jpg",
                            "image/jpeg",
                            "https://upload.wikimedia.org/thumb/lantern.jpg",
                            artist="Carl Photo",
                        ),
                        _wikimedia_page(
                            202,
                            2,
                            "File:Lantern_night.png",
                            "image/png",
                            "https://upload.wikimedia.org/thumb/lantern2.png",
                            artist="Dana Photo",
                        ),
                    ]
                )
                return httpx.Response(200, json={"query": {"pages": pages}})
            if url.endswith(".png"):
                return httpx.Response(
                    200, content=FAKE_PNG, headers={"content-type": "image/png"}
                )
            return httpx.Response(
                200, content=FAKE_JPEG, headers={"content-type": "image/jpeg"}
            )

        mock_client = httpx.Client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(image_worker, "_get_worker_client", lambda _t: mock_client)

        cache_dir = tmp_path / "worker_cache" / "lantern_noun_e1_c1"
        try:
            status = image_worker.fetch_and_persist_card_images_worker(
                card_id="lantern#noun#e1#c1",
                lemma="lantern",
                pos="noun",
                gloss="A portable lamp with a transparent case.",
                cache_dir=str(cache_dir),
                user_agent=USER_AGENT,
                pexels_api_key=None,
                unsplash_access_key=None,
                max_images=4,
                request_timeout=5.0,
            )
        finally:
            mock_client.close()

        assert status == "ok"
        assert (cache_dir / "0.jpg").read_bytes() == FAKE_JPEG
        assert (cache_dir / "1.png").read_bytes() == FAKE_PNG
        assert not list(cache_dir.glob("*.tmp"))
        meta = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["status"] == "ok"
        assert len(meta["images"]) == 2

    async def test_image_service_dispatches_to_worker_process_when_no_mock_client(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        from verbadiei.services.image_worker import _write_cache_files

        cfg = _make_config(tmp_path, seeded_catalog_path)
        card_id = "ephemeral#adj#e1#c1"
        worker_calls: list[dict[str, Any]] = []

        with CatalogDB(seeded_catalog_path, read_only=True) as cat:
            svc = ImageService(cat, cfg, use_process_pool=True)
            try:
                async def fake_worker_dispatch(**kwargs: Any) -> None:
                    worker_calls.append(kwargs)
                    _write_cache_files(
                        kwargs["cache_dir"],
                        kwargs["card_id"],
                        [
                            (
                                FAKE_JPEG,
                                "image/jpeg",
                                {
                                    "source": "wikimedia",
                                    "attribution": "Worker Test",
                                    "source_url": "",
                                },
                            )
                        ],
                        had_error=False,
                        download_had_error=False,
                    )

                svc._fetch_in_worker_process = fake_worker_dispatch  # type: ignore[method-assign]

                images = await svc.get_or_fetch_images(card_id)
                assert len(worker_calls) == 1
                assert worker_calls[0]["card_id"] == card_id
                assert len(images) == 1
                assert images[0].attribution == "Worker Test"
                assert images[0].path.read_bytes() == FAKE_JPEG

                # Subsequent call hits disk cache with zero worker calls
                cached = await svc.get_or_fetch_images(card_id)
                assert cached == images
                assert len(worker_calls) == 1
            finally:
                svc.close()

    async def test_worker_pool_runs_in_background_thread(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        import threading

        cfg = _make_config(tmp_path, seeded_catalog_path)
        with CatalogDB(seeded_catalog_path, read_only=True) as cat:
            svc = ImageService(cat, cfg, use_process_pool=True, max_workers=1)
            try:
                pool = svc._get_worker_pool()
                loop = asyncio.get_running_loop()
                worker_tid = await loop.run_in_executor(pool, threading.get_ident)
                assert isinstance(worker_tid, int)
                assert worker_tid != threading.get_ident()
            finally:
                svc.close(wait=True)
                assert svc._pool is None
