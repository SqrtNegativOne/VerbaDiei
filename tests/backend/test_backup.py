"""Unit tests for backup engine, baseline ImageService, and ImportService."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CardRecord, CatalogDB
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.backup import (
    BACKUP_SCHEMA_VERSION,
    export_user_backup,
    import_user_backup,
)
from verbadiei.services.images import ImageService
from verbadiei.services.importer import ImportService


@pytest.fixture(scope="module")
def seeded_catalog_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("svc_catalog") / "catalog.sqlite"
    build_seed_catalog(path)
    return path


def _dummy_p_know(cards: list[CardRecord] | tuple[CardRecord, ...]) -> dict[str, float]:
    """Higher prevalence_z -> higher P(know), bounded in (0.05, 0.95)."""
    return {
        c.card_id: max(0.05, min(0.95, 0.5 + 0.25 * c.prevalence_z))
        for c in cards
    }


# ---------------------------------------------------------------------------
# Backup Engine tests
# ---------------------------------------------------------------------------


class TestBackupEngine:
    def test_export_and_import_roundtrip(self, tmp_path: Path) -> None:
        src_db = UserDB(tmp_path / "src.sqlite")
        dst_db = UserDB(tmp_path / "dst.sqlite")
        try:
            src_db.append_review("ephemeral#adj#e1#c1", "good", 1400, "placement")
            src_db.append_review("laconic#adj#e1#c1", "again", 2600, "study")
            src_db.save_theta_state(
                grid=[-2.0, 0.0, 2.0],
                posterior=[0.1, 0.7, 0.2],
                guess_g=0.05,
                false_alarms=0,
                pseudowords_seen=2,
                placement_complete=True,
            )
            src_db.update_settings(
                grading_mode="3btn",
                desired_retention=0.88,
                allowed_technical_domains=["law_government", "biology_medicine"],
                post_placement_setup_done=True,
            )
            src_db.create_import_source("src_law", "Law", "topic", {"topic": "law"})
            src_db.enqueue_staged_cards("src_law", [("estoppel#noun#e1#c1", 0.91)])

            payload = export_user_backup(src_db)
            assert payload["app"] == "VerbaDiei"
            assert payload["schema_version"] == BACKUP_SCHEMA_VERSION
            assert "exported_at" in payload

            counts = import_user_backup(dst_db, payload)
            assert counts == {
                "review_log": 2,
                "theta_state": 1,
                "settings": 4,
                "import_sources": 1,
                "staged_queue": 1,
            }
            assert len(dst_db.get_all_reviews()) == 2
            restored_settings = dst_db.get_settings()
            assert restored_settings.grading_mode == "3btn"
            assert restored_settings.allowed_technical_domains == [
                "biology_medicine",
                "law_government",
            ]
            assert restored_settings.post_placement_setup_done is True
            assert dst_db.get_theta_state() is not None
            assert dst_db.get_theta_state().placement_complete is True
        finally:
            src_db.close()
            dst_db.close()

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "not-a-dict",
            {"schema_version": 999, "review_log": [], "settings": {}, "import_sources": [], "staged_queue": []},
            {"app": "OtherApp", "schema_version": 1, "review_log": [], "settings": {}, "import_sources": [], "staged_queue": []},
            {"schema_version": 1, "settings": {}, "import_sources": [], "staged_queue": []},
            {"schema_version": 1, "review_log": [{"id": 1}], "settings": {}, "import_sources": [], "staged_queue": []},
            {
                "schema_version": 1,
                "review_log": [],
                "theta_state": {"grid": [0.0, 1.0], "posterior": [1.0], "guess_g": 0.05},
                "settings": {},
                "import_sources": [],
                "staged_queue": [],
            },
            {
                "schema_version": 1,
                "review_log": [],
                "settings": {"grading_mode": "invalid"},
                "import_sources": [],
                "staged_queue": [],
            },
            {
                "schema_version": 1,
                "review_log": [],
                "settings": {"allowed_technical_domains": ["unknown_domain"]},
                "import_sources": [],
                "staged_queue": [],
            },
            {
                "schema_version": 1,
                "review_log": [],
                "settings": {"allowed_technical_domains": "biology_medicine"},
                "import_sources": [],
                "staged_queue": [],
            },
            {
                "schema_version": 1,
                "review_log": [],
                "settings": {"post_placement_setup_done": "yes"},
                "import_sources": [],
                "staged_queue": [],
            },
            # Invalid rating value
            {
                "schema_version": 1,
                "review_log": [
                    {
                        "id": 1,
                        "card_id": "water#noun#e1#c1",
                        "reviewed_at": "2026-01-01T00:00:00+00:00",
                        "rating": "BOGUS",
                        "duration_ms": 500,
                        "context": "study",
                    }
                ],
                "settings": {},
                "import_sources": [],
                "staged_queue": [],
            },
            # Duplicate review_log id
            {
                "schema_version": 1,
                "review_log": [
                    {
                        "id": 1,
                        "card_id": "water#noun#e1#c1",
                        "reviewed_at": "2026-01-01T00:00:00+00:00",
                        "rating": "good",
                        "duration_ms": 500,
                        "context": "study",
                    },
                    {
                        "id": 1,
                        "card_id": "river#noun#e1#c1",
                        "reviewed_at": "2026-01-01T00:01:00+00:00",
                        "rating": "good",
                        "duration_ms": 500,
                        "context": "study",
                    },
                ],
                "settings": {},
                "import_sources": [],
                "staged_queue": [],
            },
            # Dangling foreign key in staged_queue.source_id
            {
                "schema_version": 1,
                "review_log": [],
                "settings": {},
                "import_sources": [],
                "staged_queue": [
                    {
                        "id": 1,
                        "source_id": "missing_source",
                        "card_id": "estoppel#noun#e1#c1",
                        "rank_score": 1.0,
                        "position": 1,
                        "status": "queued",
                    }
                ],
            },
            # Duplicate import_sources.source_id
            {
                "schema_version": 1,
                "review_log": [],
                "settings": {},
                "import_sources": [
                    {
                        "source_id": "dup_src",
                        "name": "A",
                        "source_type": "topic",
                        "created_at": "2026-01-01T00:00:00+00:00",
                    },
                    {
                        "source_id": "dup_src",
                        "name": "B",
                        "source_type": "topic",
                        "created_at": "2026-01-01T00:00:00+00:00",
                    },
                ],
                "staged_queue": [],
            },
        ],
    )
    def test_import_rejects_malformed_payload(self, tmp_path: Path, bad_payload: object) -> None:
        with UserDB(tmp_path / "user.sqlite") as db:
            db.append_review("water#noun#e1#c1", "good", 900, "study")
            with pytest.raises(ValueError):
                import_user_backup(db, bad_payload)  # type: ignore[arg-type]
            # Existing data untouched
            assert len(db.get_all_reviews()) == 1


# ---------------------------------------------------------------------------
# Baseline ImageService tests
# ---------------------------------------------------------------------------


class TestImageService:
    async def test_cache_miss_returns_empty_gracefully(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        cfg = AppConfig(
            data_dir=tmp_path,
            catalog_db_path=seeded_catalog_path,
            user_db_path=tmp_path / "user.sqlite",
            image_cache_dir=tmp_path / "image_cache",
        )
        import httpx

        def _offline_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        with CatalogDB(seeded_catalog_path, read_only=True) as cat:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_offline_handler)
            ) as client:
                svc = ImageService(cat, cfg, http_client=client)
                assert svc.get_cached_images("ephemeral#adj#e1#c1") == []
                assert await svc.get_or_fetch_images("ephemeral#adj#e1#c1") == []
                assert svc.get_image_file("ephemeral#adj#e1#c1", 0) is None

    async def test_cache_hit_reads_metadata_and_serves_file(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        img_root = tmp_path / "image_cache"
        card_id = "ephemeral#adj#e1#c1"
        card_dir = img_root / card_id
        card_dir.mkdir(parents=True)

        img_file = card_dir / "0.jpg"
        img_file.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
        (card_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "card_id": card_id,
                    "images": [
                        {
                            "index": 0,
                            "filename": "0.jpg",
                            "media_type": "image/jpeg",
                            "source": "wikimedia",
                            "attribution": "CC BY-SA 4.0",
                        },
                        {
                            "index": 1,
                            "filename": "missing.jpg",
                            "media_type": "image/jpeg",
                            "source": "wikimedia",
                            "attribution": "should be skipped",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        cfg = AppConfig(
            data_dir=tmp_path,
            catalog_db_path=seeded_catalog_path,
            user_db_path=tmp_path / "user.sqlite",
            image_cache_dir=img_root,
        )
        with CatalogDB(seeded_catalog_path, read_only=True) as cat:
            svc = ImageService(cat, cfg)
            cached = svc.get_cached_images(card_id)
            assert len(cached) == 1
            assert cached[0].index == 0
            assert cached[0].url == "/api/images/ephemeral%23adj%23e1%23c1/0"
            assert cached[0].source == "wikimedia"
            assert cached[0].attribution == "CC BY-SA 4.0"

            fetched = await svc.get_or_fetch_images(card_id)
            assert fetched == cached

            file_info = svc.get_image_file(card_id, 0)
            assert file_info == (img_file.resolve(), "image/jpeg")
            assert svc.get_image_file(card_id, 1) is None


# ---------------------------------------------------------------------------
# Baseline ImportService tests
# ---------------------------------------------------------------------------


class TestImportService:
    def test_topic_preview_commit_and_clear(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            # Mark one law card as already studied so it is excluded from preview
            user.append_review("precedent#noun#e1#c1", "good", 1200, "placement")

            svc = ImportService(cat, user)
            topics = svc.list_topics()
            assert any(t.topic == "law" for t in topics)

            preview = svc.preview_topic("law", p_know_fn=_dummy_p_know)
            assert preview.source_type == "topic"
            assert preview.source_name == "law"
            assert preview.unique_unknown_count > 0
            assert all(c.card_id != "precedent#noun#e1#c1" for c in preview.candidates)
            assert 0.0 <= preview.current_coverage <= preview.projected_coverage <= 1.0
            assert len(preview.coverage_curve) >= 2

            with pytest.raises(ValueError):
                svc.preview_topic("nonexistent_topic_xyz", p_know_fn=_dummy_p_know)

            # Commit top 3 candidates
            top3 = [(c.card_id, c.score) for c in preview.candidates[:3]]
            commit = svc.commit_import("Law Domain", "topic", top3, stats={"topic": "law"})
            assert commit.queued_count == 3

            sources = svc.list_sources()
            assert len(sources) == 1
            assert sources[0].queued_count == 3
            assert sources[0].introduced_count == 0

            # Clear source with 0 introduced deletes it completely
            removed = svc.clear_source(commit.source_id)
            assert removed == 3
            assert svc.list_sources() == []

            with pytest.raises(KeyError):
                svc.clear_source("missing_source_id")

    def test_clear_source_keeps_source_if_any_card_introduced(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            svc = ImportService(cat, user)
            commit = svc.commit_import(
                "Medicine",
                "topic",
                [("iatrogenic#adj#e1#c1", 0.9), ("idiopathic#adj#e1#c1", 0.8)],
            )
            user.mark_staged_card_introduced("iatrogenic#adj#e1#c1")

            removed = svc.clear_source(commit.source_id)
            assert removed == 1
            sources = svc.list_sources()
            assert len(sources) == 1
            assert sources[0].introduced_count == 1
            assert sources[0].queued_count == 0
            assert sources[0].removed_count == 1

    def test_txt_and_epub_document_preview(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        sample_text = (
            "The judges examined estoppel and usufruct in detail. "
            "Estates and estoppel rulings recurred while the contumacious witness "
            "refused to testify. Diagnoses and hypotheses were also corroborated. "
            "Estoppel remained central to the opinion."
        )
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            svc = ImportService(cat, user)
            preview = svc.preview_document(
                "brief.txt",
                sample_text.encode("utf-8"),
                p_know_fn=_dummy_p_know,
                ranking="frequency",
            )
            assert preview.source_type == "txt"
            assert preview.total_running_words > 20
            lemmas = [c.lemma for c in preview.candidates]
            assert "estoppel" in lemmas
            assert "usufruct" in lemmas
            assert "diagnosis" in lemmas
            assert "hypothesis" in lemmas
            # estoppel appears 3 times -> highest frequency score
            assert preview.candidates[0].lemma == "estoppel"
            assert preview.candidates[0].count_in_text == 3

            # Keyness ranking works and max_words caps result
            keyness_preview = svc.preview_document(
                "brief.txt",
                sample_text.encode("utf-8"),
                p_know_fn=_dummy_p_know,
                ranking="keyness",
                max_words=2,
            )
            assert len(keyness_preview.candidates) == 2

            # Minimal EPUB extraction works
            epub_path = tmp_path / "sample.epub"
            with zipfile.ZipFile(epub_path, "w") as zf:
                zf.writestr(
                    "OEBPS/ch1.xhtml",
                    "<html><body><p>A palimpsest of ekphrasis and chiaroscuro.</p></body></html>",
                )
            epub_preview = svc.preview_document(
                "sample.epub",
                epub_path.read_bytes(),
                p_know_fn=_dummy_p_know,
            )
            assert epub_preview.source_type == "epub"
            epub_lemmas = {c.lemma for c in epub_preview.candidates}
            assert {"palimpsest", "ekphrasis", "chiaroscuro"}.issubset(epub_lemmas)
