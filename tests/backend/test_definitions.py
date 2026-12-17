"""Unit and API tests for optional Merriam-Webster DefinitionEnrichmentService."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx

from verbadiei.api.app import create_app
from verbadiei.config import AppConfig
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.services.definitions import (
    MERRIAM_WEBSTER_API_URL,
    DefinitionEnrichmentService,
)


def _make_cfg(tmp_path: Path, *, api_key: str | None = None) -> AppConfig:
    data_dir = tmp_path / "data"
    return AppConfig(
        data_dir=data_dir,
        catalog_db_path=data_dir / "catalog.sqlite",
        user_db_path=data_dir / "user.sqlite",
        image_cache_dir=tmp_path / "image_cache",
        definition_cache_dir=data_dir / "definition_cache",
        merriam_webster_api_key=api_key,
    )


async def test_disabled_service_performs_zero_network_calls(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=[])

    cfg = _make_cfg(tmp_path, api_key=None)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = DefinitionEnrichmentService(cfg, http_client=client)
        assert svc.enabled is False
        assert svc.get_cached_definition("ephemeral") is None
        assert await svc.get_or_fetch_definition("ephemeral") is None
        assert calls == 0


async def test_merriam_webster_fetch_parse_and_disk_cache(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert str(request.url).startswith(f"{MERRIAM_WEBSTER_API_URL}/ephemeral")
        assert request.url.params.get("key") == "mw-secret"
        return httpx.Response(
            200,
            json=[
                {
                    "meta": {"id": "ephemeral:1"},
                    "fl": "adjective",
                    "hwi": {"prs": [{"mw": "i-ˈfem-rəl"}]},
                    "shortdef": [
                        "lasting one day only",
                        "lasting a very short time",
                    ],
                },
                {
                    "meta": {"id": "ephemeral:2"},
                    "fl": "noun",
                    "hwi": {"prs": [{"mw": "i-ˈfem-rəl"}]},
                    "shortdef": ["something ephemeral"],
                },
            ],
        )

    cfg = _make_cfg(tmp_path, api_key="mw-secret")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = DefinitionEnrichmentService(cfg, http_client=client)
        assert svc.enabled is True
        assert svc.get_cached_definition("ephemeral") is None

        entries = await svc.get_or_fetch_definition("Ephemeral")
        assert entries is not None
        assert len(entries) == 2
        assert entries[0].pos == "adjective"
        assert entries[0].ipa == "i-ˈfem-rəl"
        assert entries[0].senses == ["lasting one day only", "lasting a very short time"]
        assert entries[0].source == "merriam_webster"
        assert "Merriam-Webster" in entries[0].attribution
        assert calls == 1

        # Sync cache hit + async cache hit make zero additional network calls
        cached_sync = svc.get_cached_definition("ephemeral")
        assert cached_sync == entries
        cached_async = await svc.get_or_fetch_definition("ephemeral")
        assert cached_async == entries
        assert calls == 1


async def test_suggestions_and_offline_error_negative_caching(tmp_path: Path) -> None:
    calls = 0
    mode = "suggestions"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if mode == "suggestions":
            return httpx.Response(200, json=["ephemera", "ephemeris"])
        raise httpx.ConnectTimeout("offline")

    cfg = _make_cfg(tmp_path, api_key="mw-secret")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = DefinitionEnrichmentService(cfg, http_client=client)

        # Spelling suggestions list -> treated as empty & negatively cached
        assert await svc.get_or_fetch_definition("notaword") is None
        assert calls == 1
        assert await svc.get_or_fetch_definition("notaword") is None
        assert calls == 1

        # Offline timeout -> graceful None + negative error cache
        mode = "offline"
        assert await svc.get_or_fetch_definition("laconic") is None
        assert calls == 2
        assert await svc.get_or_fetch_definition("laconic") is None
        assert calls == 2

        # Expired TTL retries cleanly
        cache_path = svc.cache_file_path("laconic")
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        assert raw["status"] == "error"
        raw["fetched_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        cache_path.write_text(json.dumps(raw), encoding="utf-8")

        assert await svc.get_or_fetch_definition("laconic") is None
        assert calls == 3


def test_definitions_api_endpoint_enrichment_and_catalog_fallback(tmp_path: Path) -> None:
    # 1. Disabled BYO key -> clean catalog fallback
    cfg_disabled = _make_cfg(tmp_path / "disabled", api_key=None)
    cfg_disabled.ensure_directories()
    build_seed_catalog(cfg_disabled.catalog_db_path)

    with TestClient(create_app(cfg_disabled)) as client:
        resp = client.get("/api/definitions/ephemeral")
        assert resp.status_code == 200
        body = resp.json()
        assert body["enabled"] is False
        assert body["source"] == "catalog"
        assert body["lemma"] == "ephemeral"
        assert len(body["entries"]) >= 1

        missing = client.get("/api/definitions/zxqjvnotaword")
        assert missing.status_code == 200
        assert missing.json() == {
            "enabled": False,
            "source": "none",
            "lemma": "zxqjvnotaword",
            "entries": [],
        }

    # 2. Enabled BYO key -> returns Merriam-Webster entries via mock transport
    cfg_enabled = _make_cfg(tmp_path / "enabled", api_key="mw-test-key")
    cfg_enabled.ensure_directories()
    build_seed_catalog(cfg_enabled.catalog_db_path)

    def mw_handler(request: httpx.Request) -> httpx.Response:
        if "ephemeral" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "meta": {"id": "ephemeral"},
                        "fl": "adjective",
                        "hwi": {"prs": [{"mw": "i-ˈfem-rəl"}]},
                        "shortdef": ["lasting a very short time"],
                    }
                ],
            )
        return httpx.Response(500, text="upstream down")

    app = create_app(cfg_enabled)
    with TestClient(app) as client:
        app.state.container.definition_service._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(mw_handler)
        )
        enriched = client.get("/api/definitions/ephemeral")
        assert enriched.status_code == 200
        ebody = enriched.json()
        assert ebody["enabled"] is True
        assert ebody["source"] == "merriam_webster"
        assert ebody["entries"][0]["senses"] == ["lasting a very short time"]

        # Upstream failure gracefully falls back to local catalog
        fallback = client.get("/api/definitions/water")
        assert fallback.status_code == 200
        fbody = fallback.json()
        assert fbody["enabled"] is True
        assert fbody["source"] == "catalog"
        assert fbody["lemma"] == "water"
        assert len(fbody["entries"]) >= 1
