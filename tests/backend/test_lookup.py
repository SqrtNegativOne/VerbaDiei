"""Unit and API tests for inline Wiktionary gloss hover-to-define lookup."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from verbadiei.api.app import create_app
from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB, init_catalog_schema
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.engine.irt import IRTConfig, initial_state_with_prior
from verbadiei.services.lookup import analyze_gloss_words, lookup_single_word


def _make_mini_catalog(db_path: Path) -> CatalogDB:
    conn = sqlite3.connect(str(db_path))
    init_catalog_schema(conn)
    cards = [
        # Everyday common words that should NOT trigger auto hover-lookup
        ("water#noun#e1#c1", "water", "water", "noun", 1, 1, 2.40, 6.45, 0.72, "/ˈwɔːtər/", None),
        ("small#adj#e1#c1", "small", "small", "adj", 1, 1, 2.32, 5.51, 0.41, "/smɔːl/", None),
        ("part#noun#e1#c1", "part", "part", "noun", 1, 1, 2.24, 5.78, 0.50, "/pɑːrt/", None),
        # Lexicalized plural that shouldn't hijack regular plural "parts"
        ("parts#noun#e1#c1", "parts", "parts", "noun", 1, 1, 0.80, 5.07, 0.15, "/pɑːrts/", None),
        # Distinct / uncommon words that SHOULD trigger
        ("ephemeral#adj#e1#c1", "ephemeral", "ephemeral", "adj", 1, 1, 0.92, 2.99, 0.07, "/ɪˈfɛm.ə.ɹəl/", None),
        ("larynx#noun#e1#c1", "larynx", "larynx", "noun", 1, 1, 1.59, 2.71, 0.06, "/ˈlæɹ.ɪŋks/", None),
        ("ravenous#adj#e1#c1", "ravenous", "ravenous", "adj", 1, 1, 2.09, 2.76, 0.06, "/ˈɹæv.ə.nəs/", None),
        # Multi-POS word: noun has richer senses than adj
        ("tenor#adj#e1#c1", "tenor", "tenor", "adj", 1, 1, 1.90, 3.40, 0.09, "/ˈtɛn.ə/", None),
        ("tenor#noun#e1#c1", "tenor", "tenor", "noun", 1, 1, 1.90, 3.40, 0.09, "/ˈtɛn.ə/", None),
        # Stub-only word that should NOT trigger hover popups in glosses
        ("rundown#adj#e1#c1", "rundown", "rundown", "adj", 1, 1, 0.90, 2.10, 0.05, None, None),
        # Moderately familiar word (triggers for lower-theta learner, not advanced)
        ("renowned#adj#e1#c1", "renowned", "renowned", "adj", 1, 1, 2.22, 3.96, 0.13, "/ɹɪˈnaʊnd/", None),
        # Rare 3-letter word vs common 3-letter word
        ("awl#noun#e1#c1", "awl", "awl", "noun", 1, 1, 0.65, 1.90, 0.04, "/ɔːl/", None),
        ("dog#noun#e1#c1", "dog", "dog", "noun", 1, 1, 2.45, 5.10, 0.45, "/dɒɡ/", None),
        # Inflected target lemma
        ("constituent#noun#e1#c1", "constituent", "constituent", "noun", 1, 1, 1.94, 3.58, 0.09, "/kənˈstɪt.ju.ənt/", None),
    ]
    conn.executemany(
        """
        INSERT INTO cards (
            card_id, lemma, display_word, pos, etymology_num, cluster_idx,
            prevalence_z, zipf, importance, ipa, unlock_after_card_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        cards,
    )
    senses = [
        ("s1", "water#noun#e1#c1", 1, None, "A clear liquid essential for life.", None, "[]"),
        ("s2", "small#adj#e1#c1", 1, None, "Not large in size.", None, "[]"),
        ("s3", "part#noun#e1#c1", 1, None, "A portion or division of a whole.", None, "[]"),
        ("s4", "parts#noun#e1#c1", 1, None, "One's regional surroundings.", None, "[]"),
        ("s5", "ephemeral#adj#e1#c1", 1, None, "Lasting for a very short time.", None, json.dumps(["literary"])),
        ("s6", "larynx#noun#e1#c1", 1, None, "A hollow muscular organ of the neck holding the vocal cords.", None, "[]"),
        ("s7", "ravenous#adj#e1#c1", 1, None, "Extremely hungry; famished.", None, "[]"),
        ("s8", "tenor#adj#e1#c1", 1, None, "Pertaining to the tenor range.", None, "[]"),
        ("s9", "tenor#noun#e1#c1", 1, None, "A musical range higher than bass and lower than alto.", None, "[]"),
        ("s10", "tenor#noun#e1#c1", 2, None, "The general sense or drift of a document.", None, "[]"),
        ("s11", "rundown#adj#e1#c1", 1, None, "Alternative form of run-down.", None, "[]"),
        ("s12", "renowned#adj#e1#c1", 1, None, "Famous or widely acclaimed.", None, "[]"),
        ("s13", "awl#noun#e1#c1", 1, None, "A pointed tool for piercing small holes.", None, "[]"),
        ("s14", "dog#noun#e1#c1", 1, None, "A domesticated carnivorous mammal.", None, "[]"),
        ("s15", "constituent#noun#e1#c1", 1, None, "A component part of a whole.", None, "[]"),
    ]
    conn.executemany(
        """
        INSERT INTO senses (sense_id, card_id, sense_order, parent_gloss, gloss, example_sentence, tags_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        senses,
    )
    conn.executemany(
        "INSERT INTO inflections (form, lemma) VALUES (?, ?)",
        [
            ("parts", "part"),
            ("constituents", "constituent"),
            ("run-down", "rundown"),
            ("awls", "awl"),
        ],
    )
    conn.commit()
    conn.close()
    return CatalogDB(db_path, read_only=True)


def test_analyze_gloss_words_filters_common_and_keeps_unique(tmp_path: Path) -> None:
    db = _make_mini_catalog(tmp_path / "mini.sqlite")
    try:
        res = analyze_gloss_words(
            db,
            [
                "A small dog with a ravenous appetite and an ephemeral larynx, "
                "using parts, constituents, and an awl in a run-down room."
            ],
        )
        assert "ravenous" in res
        assert "ephemeral" in res
        assert "larynx" in res
        assert "constituents" in res
        assert res["constituents"].lemma == "constituent"
        assert "awl" in res

        # Everyday common words, regular plurals of common words, and stub-only entries excluded
        assert "small" not in res
        assert "dog" not in res
        assert "parts" not in res
        assert "run-down" not in res
        assert "water" not in res
    finally:
        db.close()


def test_analyze_gloss_words_excludes_own_lemma_and_ranks_richer_pos(tmp_path: Path) -> None:
    db = _make_mini_catalog(tmp_path / "mini.sqlite")
    try:
        res = analyze_gloss_words(
            db,
            ["Pertaining to a tenor voice or constituent constituents of an awl."],
            exclude_lemma="constituent",
        )
        assert "constituent" not in res
        assert "constituents" not in res
        assert "tenor" in res
        # Noun (2 substantive senses) should rank ahead of adj (1 sense)
        assert res["tenor"].entries[0].pos == "noun"
        assert "musical range" in res["tenor"].entries[0].senses[0].gloss.lower()
    finally:
        db.close()


def test_analyze_gloss_words_adapts_to_user_irt_level(tmp_path: Path) -> None:
    db = _make_mini_catalog(tmp_path / "mini.sqlite")
    cfg = IRTConfig()
    try:
        # High-vocab learner (theta = +0.5): P(know | renowned, z=2.22) ~ 0.996 -> skipped
        advanced_state = initial_state_with_prior(
            cfg, theta_guess=0.5, guess_sd=0.3, wide_weight=0.0
        )
        adv_res = analyze_gloss_words(
            db,
            ["A renowned figure."],
            irt_state=advanced_state,
            irt_config=cfg,
        )
        assert "renowned" not in adv_res

        # Lower-vocab learner (theta = -2.2): P(know | renowned, z=2.22) ~ 0.51 -> unlocked
        beginner_state = initial_state_with_prior(
            cfg, theta_guess=-2.2, guess_sd=0.3, wide_weight=0.0
        )
        beg_res = analyze_gloss_words(
            db,
            ["A renowned figure."],
            irt_state=beginner_state,
            irt_config=cfg,
        )
        assert "renowned" in beg_res
        assert beg_res["renowned"].entries[0].senses[0].gloss == "Famous or widely acclaimed."
    finally:
        db.close()


def test_lookup_single_word_returns_direct_entry(tmp_path: Path) -> None:
    db = _make_mini_catalog(tmp_path / "mini.sqlite")
    try:
        entry = lookup_single_word(db, "constituents")
        assert entry is not None
        assert entry.lemma == "constituent"
        assert entry.entries[0].pos == "noun"

        # Common everyday words are still resolvable via on-demand single-word lookup
        common = lookup_single_word(db, "water")
        assert common is not None
        assert common.lemma == "water"
        assert "liquid" in common.entries[0].senses[0].gloss.lower()

        small = lookup_single_word(db, "small")
        assert small is not None
        assert small.lemma == "small"

        missing = lookup_single_word(db, "zxqjvnotaword")
        assert missing is None
    finally:
        db.close()


def test_lookup_api_endpoints(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    catalog_path = data_dir / "catalog.sqlite"
    cfg = AppConfig(
        data_dir=data_dir,
        catalog_db_path=catalog_path,
        user_db_path=data_dir / "user.sqlite",
        image_cache_dir=tmp_path / "image_cache",
    )
    cfg.ensure_directories()
    build_seed_catalog(catalog_path)

    app = create_app(cfg)
    with TestClient(app) as client:
        # Seed catalog includes rare words like "ephemeral" and common words like "water"
        resp = client.post(
            "/api/lookup/gloss-words",
            json={
                "texts": ["A fleeting, ephemeral water reflection."],
                "exclude_lemma": "fleeting",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "ephemeral" in body["words"]
        assert "water" not in body["words"]
        assert body["words"]["ephemeral"]["lemma"] == "ephemeral"
        assert len(body["words"]["ephemeral"]["entries"]) >= 1

        single = client.get("/api/lookup", params={"word": "ephemeral"})
        assert single.status_code == 200
        single_body = single.json()
        assert single_body["found"] is True
        assert single_body["word"]["lemma"] == "ephemeral"

        not_found = client.get("/api/lookup", params={"word": "nonexistentwordxyz"})
        assert not_found.status_code == 200
        assert not_found.json() == {"found": False, "word": None}
