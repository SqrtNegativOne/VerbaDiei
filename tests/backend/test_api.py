"""End-to-end REST API tests for VerbaDiei using FastAPI TestClient."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi.testclient import TestClient
import pytest

from verbadiei.api.app import create_app
from verbadiei.config import AppConfig
from verbadiei.db.seed_catalog import build_seed_catalog


def _make_test_config(tmp_path: Path, *, prebuild_catalog: bool = True) -> AppConfig:
    data_dir = tmp_path / "data"
    catalog_path = data_dir / "catalog.sqlite"
    user_path = data_dir / "user.sqlite"
    image_cache = tmp_path / "image_cache"
    cfg = AppConfig(
        data_dir=data_dir,
        catalog_db_path=catalog_path,
        user_db_path=user_path,
        image_cache_dir=image_cache,
    )
    if prebuild_catalog:
        cfg.ensure_directories()
        build_seed_catalog(catalog_path)
    return cfg


def _complete_placement(
    client: TestClient,
    *,
    miss_first_real: bool = True,
    max_steps: int = 80,
) -> dict[str, Any]:
    """Drive placement to convergence; return stats including missed card_ids and counts."""
    real_seen = 0
    pseudowords_seen = 0
    missed_card_ids: list[str] = []
    known_card_ids: list[str] = []

    for _ in range(max_steps):
        resp = client.get("/api/next-card")
        assert resp.status_code == 200
        body = resp.json()

        if body["context"] != "placement":
            return {
                "real_seen": real_seen,
                "pseudowords_seen": pseudowords_seen,
                "missed_card_ids": missed_card_ids,
                "known_card_ids": known_card_ids,
            }

        if body["status"] == "pseudoword":
            pseudowords_seen += 1
            assert body["lure_id"]
            assert body["word"]
            g = client.post(
                "/api/grade",
                json={
                    "kind": "pseudoword",
                    "lure_id": body["lure_id"],
                    "fooled": False,
                    "duration_ms": 1200,
                },
            )
            assert g.status_code == 200
            assert g.json()["kind"] == "pseudoword"
            continue

        assert body["status"] == "card"
        card = body["card"]
        card_id = card["card_id"]
        prevalence_z = card["prevalence_z"]
        real_seen += 1

        # Deterministic simulated learner near theta = 0.0 (knows z >= 0.0),
        # optionally forcing the first real card to be missed so FSRS carryover is testable.
        if miss_first_real and real_seen == 1:
            rating = "again"
        else:
            rating = "good" if prevalence_z >= 0.0 else "again"

        if rating == "again":
            missed_card_ids.append(card_id)
        else:
            known_card_ids.append(card_id)

        g = client.post(
            "/api/grade",
            json={
                "kind": "card",
                "card_id": card_id,
                "rating": rating,
                "duration_ms": 1500,
                "context": "placement",
            },
        )
        assert g.status_code == 200
        g_body = g.json()
        assert g_body["ok"] is True
        if g_body["placement_complete"]:
            return {
                "real_seen": real_seen,
                "pseudowords_seen": pseudowords_seen,
                "missed_card_ids": missed_card_ids,
                "known_card_ids": known_card_ids,
            }

    pytest.fail(f"Placement did not converge within {max_steps} steps")


# ---------------------------------------------------------------------------
# 1. Health & Auto-Seed Startup
# ---------------------------------------------------------------------------


def test_health_and_auto_seed_catalog(tmp_path: Path) -> None:
    # Do NOT prebuild catalog.sqlite — verify create_container auto-seeds it
    cfg = _make_test_config(tmp_path, prebuild_catalog=False)
    assert not cfg.catalog_db_path.exists()

    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["catalog_cards"] >= 100
        assert cfg.catalog_db_path.exists()


# ---------------------------------------------------------------------------
# 2. Placement -> Study -> Daily Budget -> Keep Studying -> Undo -> Retake
# ---------------------------------------------------------------------------


def test_full_placement_study_budget_undo_and_retake_lifecycle(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # First card must be in placement mode
        first = client.get("/api/next-card")
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["context"] == "placement"
        assert first_body["status"] == "card"
        assert first_body["card"] is not None
        assert first_body["front"]["mode"] == "word"
        assert first_body["images_endpoint"] == (
            f"/api/images/{quote(first_body['card']['card_id'], safe='')}"
        )
        assert first_body["placement_progress"] is not None
        assert first_body["placement_progress"]["converged"] is False

        # Run placement to convergence (pseudowords enabled by default)
        stats = _complete_placement(client, miss_first_real=True)
        assert stats["real_seen"] >= 5
        assert len(stats["missed_card_ids"]) >= 1

        # Backdate placement reviews by 5 minutes to verify placement misses still
        # do NOT become due FSRS reviews.
        five_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        user_conn = app.state.container.user_db.conn
        user_conn.execute(
            "UPDATE review_log SET reviewed_at = ? WHERE context = 'placement'",
            (five_min_ago,),
        )
        user_conn.commit()

        # Set tight daily budget (new_per_day = 2) to test new-card study + budget cap
        patch = client.patch(
            "/api/settings",
            json={"budget_mode": "new_per_day", "budget_target": 2},
        )
        assert patch.status_code == 200
        assert patch.json()["budget_target"] == 2

        # Next card in study mode should be a brand-new frontier card (placement misses
        # are never forced into FSRS).
        next_study = client.get("/api/next-card")
        assert next_study.status_code == 200
        study_body = next_study.json()
        assert study_body["context"] == "study"
        assert study_body["status"] == "card"
        assert study_body["is_new"] is True
        assert study_body["card"]["card_id"] not in set(stats["known_card_ids"])
        assert set(study_body["interval_previews"].keys()) == {"again", "good"}

        # Grade new cards until budget hits done_for_today
        new_cards_graded: list[str] = []
        done_seen = False
        for _ in range(10):
            r = client.get("/api/next-card")
            assert r.status_code == 200
            b = r.json()
            if b["status"] == "done_for_today":
                assert b["can_keep_studying"] is True
                done_seen = True
                break
            assert b["status"] == "card"
            cid = b["card"]["card_id"]
            if b["is_new"]:
                new_cards_graded.append(cid)
            gr = client.post(
                "/api/grade",
                json={"kind": "card", "card_id": cid, "rating": "good", "duration_ms": 2000},
            )
            assert gr.status_code == 200

        assert done_seen is True
        assert len(new_cards_graded) == 2

        # ?extra=true bypasses daily budget ("Keep studying")
        extra_resp = client.get("/api/next-card?extra=true")
        assert extra_resp.status_code == 200
        extra_body = extra_resp.json()
        assert extra_body["status"] == "card"
        assert extra_body["context"] == "study"

        # Undo reverts the last graded new card, restoring remaining budget!
        last_card_id = new_cards_graded[-1]
        undo_resp = client.post("/api/undo")
        assert undo_resp.status_code == 200
        undo_body = undo_resp.json()
        assert undo_body["ok"] is True
        assert undo_body["undone"] is True
        assert undo_body["kind"] == "card"
        assert undo_body["card_id"] == last_card_id
        assert undo_body["placement_complete"] is True

        # Because we undid one of our 2 new cards, /api/next-card should serve a card again
        after_undo = client.get("/api/next-card")
        assert after_undo.status_code == 200
        assert after_undo.json()["status"] == "card"

        # Retake placement resets placement_complete to False
        retake = client.post("/api/placement/retake")
        assert retake.status_code == 200
        assert retake.json() == {"ok": True, "placement_complete": False}

        after_retake = client.get("/api/next-card")
        assert after_retake.status_code == 200
        assert after_retake.json()["context"] == "placement"


# ---------------------------------------------------------------------------
# 3. Settings & Grading Modes (2btn / 3btn / 4btn) + Error Validation
# ---------------------------------------------------------------------------


def test_settings_patch_grading_modes_and_validation(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Default settings per SPEC.md §7.4 + v2 extensions
        initial = client.get("/api/settings")
        assert initial.status_code == 200
        initial_data = initial.json()
        assert initial_data["budget_mode"] == "new_per_day"
        assert initial_data["budget_target"] == 15
        assert initial_data["desired_retention"] == 0.9
        assert initial_data["grading_mode"] == "2btn"
        assert initial_data["placement_pseudowords"] is True
        assert initial_data["allowed_technical_domains"] == []
        assert initial_data["post_placement_setup_done"] is False
        assert len(initial_data["available_technical_domains"]) == 12
        assert initial_data["level_profile"] is not None
        assert initial_data["level_profile"]["placement_complete"] is False

        # Technical domain settings validate, deduplicate, and preserve canonical order
        p_dom = client.patch(
            "/api/settings",
            json={
                "allowed_technical_domains": [
                    "law_government",
                    "biology_medicine",
                    "law_government",
                ],
                "post_placement_setup_done": True,
            },
        )
        assert p_dom.status_code == 200
        assert p_dom.json()["allowed_technical_domains"] == [
            "biology_medicine",
            "law_government",
        ]
        assert p_dom.json()["post_placement_setup_done"] is True
        # Reset back to empty for rest of test
        client.patch(
            "/api/settings",
            json={"allowed_technical_domains": [], "post_placement_setup_done": False},
        )
        assert (
            client.patch(
                "/api/settings",
                json={"allowed_technical_domains": ["not_a_real_domain"]},
            ).status_code
            == 400
        )

        # Switch to 3btn and disable pseudowords
        p1 = client.patch(
            "/api/settings",
            json={
                "grading_mode": "3btn",
                "desired_retention": 0.85,
                "budget_mode": "total_per_day",
                "budget_target": 25,
                "placement_pseudowords": False,
            },
        )
        assert p1.status_code == 200
        assert p1.json()["grading_mode"] == "3btn"
        assert p1.json()["placement_pseudowords"] is False

        # Interval previews reflect 3btn
        nc3 = client.get("/api/next-card").json()
        assert nc3["grading_mode"] == "3btn"
        assert set(nc3["interval_previews"].keys()) == {"again", "good", "easy"}

        # Switch to 4btn
        p2 = client.patch("/api/settings", json={"grading_mode": "4btn"})
        assert p2.status_code == 200
        nc4 = client.get("/api/next-card").json()
        assert nc4["grading_mode"] == "4btn"
        assert set(nc4["interval_previews"].keys()) == {"again", "hard", "good", "easy"}

        # Invalid settings values -> 422
        assert client.patch("/api/settings", json={"desired_retention": 1.5}).status_code == 422
        assert client.patch("/api/settings", json={"desired_retention": 0.5}).status_code == 422
        assert client.patch("/api/settings", json={"grading_mode": "5btn"}).status_code == 422
        assert client.patch("/api/settings", json={"budget_target": 0}).status_code == 422

        # Unknown card / pseudoword on /api/grade -> 404
        assert (
            client.post(
                "/api/grade",
                json={"kind": "card", "card_id": "nonexistent_card", "rating": "good"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/grade",
                json={"kind": "pseudoword", "lure_id": "nonexistent_lure", "fooled": True},
            ).status_code
            == 404
        )
        # Invalid rating -> 422
        assert (
            client.post(
                "/api/grade",
                json={"kind": "card", "card_id": nc4["card"]["card_id"], "rating": "invalid"},
            ).status_code
            == 422
        )

        # Undo when no reviews exist returns undone=False cleanly
        empty_undo = client.post("/api/undo")
        assert empty_undo.status_code == 200
        assert empty_undo.json()["undone"] is False


# ---------------------------------------------------------------------------
# 4. Background Images (Cache Miss & Cache Hit File Serving)
# ---------------------------------------------------------------------------


def test_images_cache_miss_and_hit(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        import httpx

        def _offline_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        app.state.container.image_service._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_offline_handler)
        )

        first_nc = client.get("/api/next-card").json()
        card_id = first_nc["card"]["card_id"]
        images_endpoint = first_nc["images_endpoint"]
        encoded_id = quote(card_id, safe="")

        # Cache miss returns empty list gracefully
        miss = client.get(images_endpoint)
        assert miss.status_code == 200
        assert miss.json() == {"card_id": card_id, "images": []}

        # Missing cached image index -> 404
        assert client.get(f"/api/images/{encoded_id}/0").status_code == 404
        # Unknown card -> 404
        assert client.get("/api/images/nonexistent_card").status_code == 404

        # Seed a cached thumbnail on disk using ImageService's cache dir helper
        card_cache_dir = app.state.container.image_service.card_cache_dir(card_id)
        card_cache_dir.mkdir(parents=True, exist_ok=True)
        img_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
        img_file = card_cache_dir / "0.png"
        img_file.write_bytes(img_bytes)
        (card_cache_dir / "metadata.json").write_text(
            json.dumps(
                [
                    {
                        "index": 0,
                        "filename": "0.png",
                        "media_type": "image/png",
                        "source": "wikimedia",
                        "attribution": "CC BY-SA",
                    }
                ]
            ),
            encoding="utf-8",
        )

        # Now /api/images/{card_id} returns the cached entry
        hit = client.get(images_endpoint)
        assert hit.status_code == 200
        hit_data = hit.json()
        assert len(hit_data["images"]) == 1
        img_entry = hit_data["images"][0]
        assert img_entry["index"] == 0
        assert img_entry["url"] == f"/api/images/{encoded_id}/0"
        assert img_entry["source"] == "wikimedia"

        # And /api/images/{card_id}/0 serves the raw cached bytes
        file_resp = client.get(img_entry["url"])
        assert file_resp.status_code == 200
        assert file_resp.content == img_bytes
        assert file_resp.headers["content-type"].startswith("image/png")

        # Next-card also exposes image_urls immediately from cache
        nc = client.get("/api/next-card").json()
        if nc["card"] and nc["card"]["card_id"] == card_id:
            assert img_entry["url"] in nc["image_urls"]


# ---------------------------------------------------------------------------
# 5. Import: Topics, TXT Upload, Commit -> Staged Queue Priority, List & Delete
# ---------------------------------------------------------------------------


def test_import_topics_txt_preview_commit_staged_queue_and_delete(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Disable pseudowords for quick placement completion
        client.patch("/api/settings", json={"placement_pseudowords": False})
        _complete_placement(client, miss_first_real=False)

        # Drain any placement-missed due reviews so next study card will be a NEW card
        for _ in range(40):
            nc = client.get("/api/next-card?extra=true").json()
            if nc["is_new"]:
                break
            client.post(
                "/api/grade",
                json={"kind": "card", "card_id": nc["card"]["card_id"], "rating": "good"},
            )

        # 1. List built-in Wiktionary topics
        topics_resp = client.get("/api/import/topics")
        assert topics_resp.status_code == 200
        topics = topics_resp.json()["topics"]
        assert len(topics) >= 3
        chosen_topic = topics[0]["topic"]

        # 2. Preview topic via JSON body
        topic_preview_json = client.post(
            "/api/import/preview",
            json={"topic": chosen_topic, "max_words": 5},
        )
        assert topic_preview_json.status_code == 200
        tp_data = topic_preview_json.json()
        assert tp_data["source_type"] == "topic"
        assert len(tp_data["candidates"]) >= 1
        assert len(tp_data["candidates"]) <= 5

        # Also verify topic preview works via form data
        topic_preview_form = client.post(
            "/api/import/preview",
            data={"topic": chosen_topic, "max_words": "3"},
        )
        assert topic_preview_form.status_code == 200
        assert len(topic_preview_form.json()["candidates"]) <= 3

        # 3. Preview uploaded TXT file via multipart form upload
        # Use lemmas from the topic candidates so the text is guaranteed to match catalog words
        sample_words = [c["lemma"] for c in tp_data["candidates"]]
        txt_payload = (" ".join(sample_words * 3) + " the quick brown fox.").encode("utf-8")
        txt_preview = client.post(
            "/api/import/preview",
            files={"file": ("sample_book.txt", txt_payload, "text/plain")},
            data={"ranking": "frequency", "max_words": "5"},
        )
        assert txt_preview.status_code == 200
        txt_data = txt_preview.json()
        assert txt_data["source_type"] == "txt"
        assert txt_data["total_running_words"] > 0
        assert len(txt_data["candidates"]) >= 1

        # Also verify percentage target_coverage (e.g. 96) is accepted
        txt_preview_pct = client.post(
            "/api/import/preview",
            files={"file": ("sample_book.txt", txt_payload, "text/plain")},
            data={"ranking": "frequency", "target_coverage": "96"},
        )
        assert txt_preview_pct.status_code == 200

        # Error when neither file nor topic provided -> 400
        assert client.post("/api/import/preview", json={}).status_code == 400

        # 4. Commit candidates to staged_queue
        commit_items = [
            {"card_id": c["card_id"], "rank_score": c["score"]}
            for c in tp_data["candidates"]
        ]
        commit_resp = client.post(
            "/api/import/commit",
            json={
                "name": f"Domain: {chosen_topic}",
                "source_type": "topic",
                "items": commit_items,
                "stats": {"topic": chosen_topic},
            },
        )
        assert commit_resp.status_code == 200
        commit_data = commit_resp.json()
        source_id = commit_data["source_id"]
        assert commit_data["queued_count"] == len(commit_items)

        # 5. Next new study card MUST draw from the staged queue!
        queued_ids = {item["card_id"] for item in commit_items}
        next_after_commit = client.get("/api/next-card?extra=true").json()
        assert next_after_commit["status"] == "card"
        assert next_after_commit["is_new"] is True
        assert next_after_commit["card"]["card_id"] in queued_ids

        # 6. List import sources and delete the committed source
        sources_resp = client.get("/api/import/sources")
        assert sources_resp.status_code == 200
        sources = sources_resp.json()["sources"]
        assert any(s["source_id"] == source_id for s in sources)

        del_resp = client.delete(f"/api/import/sources/{source_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["ok"] is True
        assert del_resp.json()["removed_count"] == len(commit_items)

        # Deleting nonexistent source -> 404
        assert client.delete("/api/import/sources/does_not_exist").status_code == 404


# ---------------------------------------------------------------------------
# 6. Backup Export & Import Round-Trip + Malformed Rejection
# ---------------------------------------------------------------------------


def test_backup_export_import_roundtrip_and_invalid_payload(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Make some user state: custom settings + a graded card
        client.patch(
            "/api/settings",
            json={"grading_mode": "3btn", "desired_retention": 0.88, "budget_target": 20},
        )
        first_card_id = client.get("/api/next-card").json()["card"]["card_id"]
        client.post(
            "/api/grade",
            json={"kind": "card", "card_id": first_card_id, "rating": "good", "duration_ms": 900},
        )

        # Export full backup
        exported = client.get("/api/export")
        assert exported.status_code == 200
        backup_payload = exported.json()
        assert backup_payload["app"] == "VerbaDiei"
        assert backup_payload["schema_version"] == 1

        # Mutate state locally (change settings + retake placement)
        client.patch("/api/settings", json={"grading_mode": "2btn", "budget_target": 5})
        client.post("/api/placement/retake")
        assert client.get("/api/settings").json()["grading_mode"] == "2btn"

        # Restore backup -> previous settings & review log return
        restored = client.post("/api/import-backup", json=backup_payload)
        assert restored.status_code == 200
        assert restored.json()["ok"] is True
        assert restored.json()["restored"]["review_log"] >= 1

        restored_settings = client.get("/api/settings").json()
        assert restored_settings["grading_mode"] == "3btn"
        assert restored_settings["desired_retention"] == pytest.approx(0.88)
        assert restored_settings["budget_target"] == 20

        # Invalid backup payload -> 400
        bad = client.post("/api/import-backup", json={"not_a_backup": True})
        assert bad.status_code == 400


def test_placement_prior_slider_samples_and_retake(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Fresh user gets needs_prior_setup=True
        initial_nc = client.get("/api/next-card").json()
        assert initial_nc["placement_progress"]["needs_prior_setup"] is True

        # Prior samples endpoint returns bands with real catalog words
        samples = client.get("/api/placement/prior-samples")
        assert samples.status_code == 200
        bands = samples.json()["bands"]
        assert len(bands) >= 10
        assert any(len(b["words"]) > 0 for b in bands)

        # Setting an in-between continuous self-estimate shifts initial theta and clears setup flag
        prior_res = client.post("/api/placement/prior", json={"theta_guess": -1.12})
        assert prior_res.status_code == 200
        body = prior_res.json()
        assert body["ok"] is True
        assert -1.2 < body["theta_mean"] < -0.7
        assert body["theta_sd"] < 1.5

        after_nc = client.get("/api/next-card").json()
        assert after_nc["placement_progress"]["needs_prior_setup"] is False

        # Retaking placement resets needs_prior_setup back to True
        client.post("/api/placement/retake")
        retake_nc = client.get("/api/next-card").json()
        assert retake_nc["placement_progress"]["needs_prior_setup"] is True


def test_undo_redo_flags_and_roundtrip(tmp_path: Path) -> None:
    app = create_app(_make_test_config(tmp_path))
    with TestClient(app) as client:
        assert client.post("/api/placement/prior", json={"theta_guess": None}).status_code == 200
        first = client.get("/api/next-card").json()
        assert first["can_undo"] is False and first["can_redo"] is False
        assert client.post("/api/redo").json()["redone"] is False

        cid = first["card"]["card_id"]
        assert client.post(
            "/api/grade",
            json={"kind": "card", "card_id": cid, "rating": "good", "duration_ms": 900},
        ).status_code == 200
        after = client.get("/api/next-card").json()
        assert after["can_undo"] is True and after["can_redo"] is False
        engine = app.state.container.study_engine
        reviews_before = engine.user_db.get_all_reviews()

        assert client.post("/api/undo").json()["undone"] is True
        undone = client.get("/api/next-card").json()
        assert undone["can_redo"] is True and undone["can_undo"] is False
        assert undone["card"]["card_id"] == cid
        assert engine.user_db.get_all_reviews() == []

        redo = client.post("/api/redo").json()
        assert redo["redone"] is True and redo["card_id"] == cid
        redone_reviews = engine.user_db.get_all_reviews()
        assert [(r.card_id, r.rating, r.reviewed_at, r.duration_ms) for r in redone_reviews] == [
            (r.card_id, r.rating, r.reviewed_at, r.duration_ms) for r in reviews_before
        ]

        # A new grade after an undo clears the redo stack
        client.post("/api/undo")
        nxt = client.get("/api/next-card").json()
        client.post(
            "/api/grade",
            json={"kind": "card", "card_id": nxt["card"]["card_id"], "rating": "again"},
        )
        assert client.get("/api/next-card").json()["can_redo"] is False


def test_level_session_summary_and_post_placement_setup_api(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Before placement: needs_post_placement_setup is False
        nc_place = client.get("/api/next-card").json()
        assert nc_place["context"] == "placement"
        assert nc_place["needs_post_placement_setup"] is False
        assert nc_place["card"]["display_word"] == nc_place["card"]["lemma"]
        assert isinstance(nc_place["card"]["technical_domains"], list)
        assert isinstance(nc_place["card"]["notable_forms"], list)
        assert isinstance(nc_place["card"]["alt_spellings"], list)

        # Level endpoint works pre-placement
        lvl0 = client.get("/api/level")
        assert lvl0.status_code == 200
        lvl0_data = lvl0.json()
        assert lvl0_data["placement_complete"] is False
        assert 0 <= lvl0_data["estimated_vocab_size"] <= 62000

        # Complete placement
        client.patch("/api/settings", json={"placement_pseudowords": False})
        _complete_placement(client, miss_first_real=False)

        # Right after placement completes (no study reviews yet): needs_post_placement_setup is True
        nc_after = client.get("/api/next-card").json()
        assert nc_after["context"] == "study"
        assert nc_after["needs_post_placement_setup"] is True

        # Completing setup clears the flag
        patch_done = client.patch(
            "/api/settings",
            json={"post_placement_setup_done": True, "allowed_technical_domains": ["mathematics"]},
        )
        assert patch_done.status_code == 200
        assert patch_done.json()["post_placement_setup_done"] is True
        assert patch_done.json()["allowed_technical_domains"] == ["mathematics"]
        assert client.get("/api/next-card").json()["needs_post_placement_setup"] is False

        # Grade one study card and inspect /api/level & /api/stats/session-summary
        study_nc = client.get("/api/next-card").json()
        assert study_nc["status"] == "card"
        client.post(
            "/api/grade",
            json={
                "kind": "card",
                "card_id": study_nc["card"]["card_id"],
                "rating": "good",
                "duration_ms": 4200,
            },
        )

        lvl1 = client.get("/api/level").json()
        assert lvl1["placement_complete"] is True
        assert lvl1["comparison_mode"] in ("native", "non_native")
        assert "Ahead of ~" in lvl1["comparison_headline"]

        summary_resp = client.get("/api/stats/session-summary")
        assert summary_resp.status_code == 200
        summary = summary_resp.json()
        assert summary["today_reviews"] == 1
        assert summary["today_new_words"] == 1
        assert summary["today_accuracy"] == pytest.approx(1.0)
        assert summary["today_study_seconds"] == 4
        assert summary["streak_days"] == 1
        assert summary["days_active"] == 1
        assert summary["vocab_gain_week"] is None
        assert summary["vocab_gain_month"] is None
        assert len(summary["history"]) == 1

        # Retake placement resets post_placement_setup_done back to False
        client.post("/api/placement/retake")
        assert client.get("/api/settings").json()["post_placement_setup_done"] is False


# ---------------------------------------------------------------------------
# 7. Clear All User Data & Multi-User Profiles + FastAPI DI
# ---------------------------------------------------------------------------


def test_clear_all_user_data_resets_profile_cleanly(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        client.patch(
            "/api/settings",
            json={"grading_mode": "4btn", "budget_target": 42, "placement_pseudowords": False},
        )
        client.post("/api/placement/prior", json={"theta_guess": -0.5})
        nc = client.get("/api/next-card").json()
        client.post(
            "/api/grade",
            json={"kind": "card", "card_id": nc["card"]["card_id"], "rating": "good"},
        )
        assert len(app.state.container.user_db.get_all_reviews()) == 1

        res = client.post("/api/user-data/clear")
        assert res.status_code == 200
        assert res.json() == {"ok": True}

        assert app.state.container.user_db.get_all_reviews() == []
        settings_after = client.get("/api/settings").json()
        assert settings_after["grading_mode"] == "2btn"
        assert settings_after["budget_target"] == 15
        nc_after = client.get("/api/next-card").json()
        assert nc_after["context"] == "placement"
        assert nc_after["placement_progress"]["needs_prior_setup"] is True


def test_multi_user_profiles_isolation_and_crud(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Initially only the built-in default profile exists
        initial = client.get("/api/profiles")
        assert initial.status_code == 200
        data = initial.json()
        assert data["default_profile_id"] == "default"
        assert len(data["profiles"]) == 1
        assert data["profiles"][0]["profile_id"] == "default"

        # Cannot delete the only remaining profile
        assert client.delete("/api/profiles/default").status_code == 400

        # Create a second profile
        created = client.post("/api/profiles", json={"name": "Alice"})
        assert created.status_code == 200
        alice = created.json()
        assert alice["profile_id"] == "alice"
        assert alice["name"] == "Alice"
        assert alice["review_count"] == 0

        # Mutate Alice's settings & log a review using X-Profile-Id header
        alice_hdr = {"X-Profile-Id": alice["profile_id"]}
        assert (
            client.patch(
                "/api/settings",
                headers=alice_hdr,
                json={"grading_mode": "4btn", "budget_target": 33},
            ).status_code
            == 200
        )
        alice_nc = client.get("/api/next-card", headers=alice_hdr).json()
        assert (
            client.post(
                "/api/grade",
                headers=alice_hdr,
                json={
                    "kind": "card",
                    "card_id": alice_nc["card"]["card_id"],
                    "rating": "good",
                },
            ).status_code
            == 200
        )

        # Default profile must remain completely unaffected!
        default_settings = client.get("/api/settings").json()
        assert default_settings["grading_mode"] == "2btn"
        assert default_settings["budget_target"] == 15
        assert app.state.container.user_db.get_all_reviews() == []

        # Query-param ?profile=alice also resolves via DI
        alice_via_query = client.get("/api/settings?profile=alice").json()
        assert alice_via_query["grading_mode"] == "4btn"
        assert alice_via_query["budget_target"] == 33

        # Unknown profile -> 404
        assert (
            client.get("/api/settings", headers={"X-Profile-Id": "ghost"}).status_code
            == 404
        )

        # Rename Alice
        renamed = client.patch("/api/profiles/alice", json={"name": "Alice W."})
        assert renamed.status_code == 200
        assert renamed.json()["name"] == "Alice W."
        assert renamed.json()["review_count"] == 1

        # Clear Alice's user data without affecting default
        assert client.post("/api/user-data/clear", headers=alice_hdr).status_code == 200
        assert client.get("/api/settings", headers=alice_hdr).json()["budget_target"] == 15

        # Delete Alice -> back to 1 profile
        deleted = client.delete("/api/profiles/alice")
        assert deleted.status_code == 200
        assert deleted.json()["ok"] is True
        assert len(client.get("/api/profiles").json()["profiles"]) == 1
