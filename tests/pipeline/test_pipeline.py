"""Unit and end-to-end integration tests for the VerbaDiei offline catalog pipeline."""

from __future__ import annotations

from collections.abc import Sequence
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.build_catalog import build_catalog
from pipeline.clustering import (
    HashingEmbedder,
    build_neighbor_graph,
    cluster_entries,
)
from pipeline.config import PipelineConfig
from pipeline.sources import (
    compute_importance,
    generate_pseudowords,
    get_zipf_scores,
    is_plausible_pseudoword,
    load_ghent_prevalence,
    stream_kaikki_jsonl,
)
from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.scheduler import StudyEngine


class _KeywordEmbedder:
    """Deterministic semantic fixture embedder mapping domains to orthogonal unit axes."""

    _AXES: tuple[tuple[str, ...], ...] = (
        ("river", "shore", "water", "stream", "slope", "edge", "channel"),
        ("financial", "money", "deposit", "loan", "credit", "vault", "currency"),
        ("quick", "swift", "fast", "rapid", "brisk", "fleet", "nimble"),
        ("curious", "puzzled", "questioning", "amused", "quizzical"),
        ("barely", "scarcely", "almost", "rarely"),
        ("solid", "firm", "rigid", "dense"),
        ("ancient", "archaic", "antique", "old"),
        ("bright", "luminous", "radiant", "shining", "glowing"),
    )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        dim = len(self._AXES) + 4
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row, text in enumerate(texts):
            low = text.lower()
            matched = False
            for axis_idx, keywords in enumerate(self._AXES):
                hits = sum(1 for kw in keywords if kw in low)
                if hits:
                    out[row, axis_idx] = float(hits)
                    matched = True
            if not matched:
                out[row, len(self._AXES) + (row % 4)] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return out / norms


def _write_fixture_sources(tmp_path: Path, *, gzip_kaikki: bool = False) -> tuple[Path, Path]:
    """Create realistic Ghent TSV and Kaikki JSONL fixtures covering all SPEC §3 rules."""
    ghent_path = tmp_path / "ghent.tsv"
    ghent_rows = [
        "Word\tPrevalence",
        "bank\t2.35",
        "swift\t1.90",
        "rapid\t2.05",
        "brisk\t1.40",
        "quizzical\t0.15",
        "quizzically\t0.05",  # transparent -ly derivative -> should be excluded
        "hard\t2.40",
        "hardly\t2.10",      # idiomatic -ly word -> MUST be kept!
        "luminous\t0.85",
        "radiant\t1.10",
        "archaic\t0.45",
        "run\t2.45",
        "Paris\t2.30",       # proper noun -> should be excluded
        "obscureword\t-1.45",  # below z_min = -1.0 -> should be excluded
        "abecedarian\t-0.85",  # passes z > -1.0 -> kept
    ]
    ghent_path.write_text("\n".join(ghent_rows) + "\n", encoding="utf-8")

    kaikki_records = [
        # 1. Homograph Etymology 1: bank (river edge) with nested sub-glosses + distant sense
        {
            "lang_code": "en",
            "word": "bank",
            "pos": "noun",
            "etymology_number": 1,
            "sounds": [{"ipa": "/bæŋk/", "tags": ["General-American"]}],
            "forms": [{"form": "banks", "tags": ["plural"]}],
            "senses": [
                {
                    "glosses": ["The edge or slope of a river or stream."],
                    "examples": [{"text": "We picnicked on the grassy river bank."}],
                    "topics": ["geography"],
                },
                {
                    # Nested sub-gloss under the same parent gloss -> Stage 2 pre-merge!
                    "glosses": [
                        "The edge or slope of a river or stream.",
                        "A raised sandy shoal or ridge of water channel.",
                    ],
                    "topics": ["geography"],
                },
                {
                    # Distant sense inside same etymology -> splits into cluster 2 with unlock_after!
                    "glosses": ["An ancient archaic ceremonial terrace."],
                    "topics": ["history"],
                },
            ],
        },
        # 2. Homograph Etymology 2: bank (financial institution) -> Stage 1 hard split!
        {
            "lang_code": "en",
            "word": "bank",
            "pos": "noun",
            "etymology_number": 2,
            "sounds": [{"ipa": "/bæŋk/"}],
            "senses": [
                {
                    "glosses": ["A financial institution that accepts money deposits and loans."],
                    "examples": [{"text": "She deposited the check at the bank."}],
                    "topics": ["finance"],
                },
                {
                    # Close financial sense -> Stage 3 embedding merge into cluster 1!
                    "glosses": ["A credit vault holding currency and financial reserves."],
                    "topics": ["finance"],
                },
            ],
        },
        # 3. Near-synonym pair via embeddings + explicit Wiktionary synonym hard edge
        {
            "lang_code": "en",
            "word": "swift",
            "pos": "adj",
            "etymology_number": 1,
            "sounds": [{"ipa": "/swɪft/"}],
            "senses": [
                {
                    "glosses": ["Moving very fast and quick."],
                    "examples": [{"text": "A swift runner crossed the line."}],
                    "synonyms": [{"word": "rapid"}],
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "rapid",
            "pos": "adj",
            "etymology_number": 1,
            "sounds": [{"ipa": "/ˈræpɪd/"}],
            "senses": [
                {
                    "glosses": ["Happening quickly with fast brisk speed."],
                    "examples": [{"text": "Rapid progress surprised the team."}],
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "brisk",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [{"glosses": ["Quick, energetic, and nimble in movement."]}],
        },
        # 4. Luminous + Radiant (embedding neighbors)
        {
            "lang_code": "en",
            "word": "luminous",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [
                {
                    "glosses": ["Bright, glowing, and shining with light."],
                    "topics": ["science"],
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "radiant",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [
                {
                    "glosses": ["Shining brightly and luminous with light."],
                    "topics": ["science"],
                }
            ],
        },
        # 5. Transparent derivative pair: quizzical (kept) vs quizzically (excluded!)
        {
            "lang_code": "en",
            "word": "quizzical",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [{"glosses": ["Puzzled, questioning, or amused."]}],
        },
        {
            "lang_code": "en",
            "word": "quizzically",
            "pos": "adv",
            "etymology_number": 1,
            "etymology_templates": [{"name": "suffix", "args": {"1": "en", "2": "quizzical", "3": "ly"}}],
            "senses": [
                {
                    "glosses": ["In a quizzical manner."],
                    "form_of": [{"word": "quizzical"}],
                }
            ],
        },
        # 6. Idiomatic -ly word: hard + hardly (BOTH must be kept!)
        {
            "lang_code": "en",
            "word": "hard",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [{"glosses": ["Solid, firm, and rigid to the touch."]}],
        },
        {
            "lang_code": "en",
            "word": "hardly",
            "pos": "adv",
            "etymology_number": 1,
            "etymology_templates": [{"name": "suffix", "args": {"1": "en", "2": "hard", "3": "ly"}}],
            "senses": [
                {
                    "glosses": ["Barely; scarcely; almost not at all."],
                    "examples": [{"text": "I could hardly believe the news."}],
                }
            ],
        },
        # 7. Verb with irregular form_of inflection in separate record ("ran" -> "run")
        {
            "lang_code": "en",
            "word": "run",
            "pos": "verb",
            "etymology_number": 1,
            "forms": [
                {"form": "runs", "tags": ["present", "third-person"]},
                {"form": "running", "tags": ["participle", "present"]},
                {"form": "table-header", "tags": ["table-tags"]},
            ],
            "senses": [{"glosses": ["To move swiftly on foot."]}],
        },
        {
            "lang_code": "en",
            "word": "ran",
            "pos": "verb",
            "senses": [
                {
                    "glosses": ["simple past of run"],
                    "form_of": [{"word": "run"}],
                    "tags": ["form-of", "past"],
                }
            ],
        },
        # 8. Rare passing word & archaic with Wiktionary synonym pointing to ancient/rare
        {
            "lang_code": "en",
            "word": "archaic",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [
                {
                    "glosses": ["Very old, antique, or belonging to an ancient era."],
                    "topics": ["history"],
                    "synonyms": [{"word": "abecedarian"}],  # explicit hard edge even with low embedding sim
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "abecedarian",
            "pos": "noun",
            "etymology_number": 1,
            "senses": [{"glosses": ["A beginner learning the alphabet or rudiments."]}],
        },
        # 9. Proper noun & non-English entries -> MUST be excluded!
        {
            "lang_code": "en",
            "word": "Paris",
            "pos": "name",
            "senses": [{"glosses": ["The capital city of France."]}],
        },
        {
            "lang_code": "fr",
            "word": "bank",
            "pos": "noun",
            "senses": [{"glosses": ["French false entry."]}],
        },
    ]

    if gzip_kaikki:
        kaikki_path = tmp_path / "kaikki.jsonl.gz"
        with gzip.open(kaikki_path, "wt", encoding="utf-8") as fh:
            for rec in kaikki_records:
                fh.write(json.dumps(rec) + "\n")
    else:
        kaikki_path = tmp_path / "kaikki.jsonl"
        kaikki_path.write_text(
            "\n".join(json.dumps(r) for r in kaikki_records) + "\n",
            encoding="utf-8",
        )
    return ghent_path, kaikki_path


# ---------------------------------------------------------------------------
# 1. Source Loading, Filtering & Inflections
# ---------------------------------------------------------------------------


def test_ghent_loader_and_kaikki_filters(tmp_path: Path) -> None:
    ghent_path, kaikki_path = _write_fixture_sources(tmp_path, gzip_kaikki=True)

    prevalence = load_ghent_prevalence(ghent_path, z_min=-1.0)
    assert "obscureword" not in prevalence
    assert "abecedarian" in prevalence
    assert prevalence["bank"] == pytest.approx(2.35)

    extracted = stream_kaikki_jsonl(kaikki_path, prevalence.keys())
    kept_lemmas = {e.lemma for e in extracted.entries}

    # Proper nouns & transparent regular derivatives excluded; idiomatic -ly retained!
    assert "paris" not in kept_lemmas
    assert "quizzically" not in kept_lemmas
    assert "quizzical" in kept_lemmas
    assert "hard" in kept_lemmas
    assert "hardly" in kept_lemmas
    assert "abecedarian" in kept_lemmas
    assert extracted.stats["skipped_proper_noun"] >= 1
    assert extracted.stats["skipped_transparent_derivative"] >= 1
    assert extracted.stats["skipped_non_english"] == 1

    # Inflections captured from BOTH `forms` array and separate `form_of` entry ("ran" -> "run")
    assert "run" in extracted.inflections["ran"]
    assert "run" in extracted.inflections["running"]
    assert "bank" in extracted.inflections["banks"]
    assert "table-header" not in extracted.inflections


def test_zipf_and_importance_monotonicity() -> None:
    fake_zipf = {"common": 6.5, "medium": 4.0, "rare": 1.5}
    scores = get_zipf_scores(fake_zipf.keys(), zipf_fn=lambda w: fake_zipf[w])
    imp_common = compute_importance(scores["common"], alpha=0.7)
    imp_medium = compute_importance(scores["medium"], alpha=0.7)
    imp_rare = compute_importance(scores["rare"], alpha=0.7)
    assert 0.0 < imp_rare < imp_medium < imp_common <= 1.0


# ---------------------------------------------------------------------------
# 2. 3-Stage Sense Clustering & Chunked Neighbor Graph
# ---------------------------------------------------------------------------


def test_three_stage_clustering_and_chunked_neighbor_graph(tmp_path: Path) -> None:
    ghent_path, kaikki_path = _write_fixture_sources(tmp_path)
    prevalence = load_ghent_prevalence(ghent_path, z_min=-1.0)
    extracted = stream_kaikki_jsonl(kaikki_path, prevalence.keys())

    cfg = PipelineConfig(
        sense_merge_threshold=0.65,
        max_senses_per_cluster=4,
        neighbor_sim_threshold=0.72,
        neighbor_top_k=5,
        neighbor_chunk_size=2,  # force multi-chunk batching!
    )
    cards, embeddings = cluster_entries(extracted.entries, _KeywordEmbedder(), cfg)
    cards_by_id = {c.card_id: c for c in cards}

    # Stage 1: Homographs bank#e1 vs bank#e2 are ALWAYS separate cards
    assert "bank#noun#e1#c1" in cards_by_id
    assert "bank#noun#e2#c1" in cards_by_id

    # Stage 2: Nested sub-glosses on bank#e1 stayed together in c1 (2 river senses)
    bank_e1_c1 = cards_by_id["bank#noun#e1#c1"]
    assert len(bank_e1_c1.senses) == 2
    assert bank_e1_c1.unlock_after_card_id is None

    # Stage 3: Distant archaic sense on bank#e1 split into c2 with unlock_after_card_id -> c1!
    assert "bank#noun#e1#c2" in cards_by_id
    bank_e1_c2 = cards_by_id["bank#noun#e1#c2"]
    assert bank_e1_c2.unlock_after_card_id == "bank#noun#e1#c1"

    # Stage 3: Similar financial senses on bank#e2 merged into single cluster c1!
    bank_e2_c1 = cards_by_id["bank#noun#e2#c1"]
    assert len(bank_e2_c1.senses) == 2
    assert "bank#noun#e2#c2" not in cards_by_id

    # Chunked neighbor graph + Wiktionary synonym hard edges
    edges = build_neighbor_graph(cards, embeddings, cfg)
    edge_map = {(e.card_id, e.neighbor_card_id): e for e in edges}

    # Embedding similarity linked luminous <-> radiant
    assert ("luminous#adj#e1#c1", "radiant#adj#e1#c1") in edge_map
    assert ("radiant#adj#e1#c1", "luminous#adj#e1#c1") in edge_map
    assert edge_map[("luminous#adj#e1#c1", "radiant#adj#e1#c1")].similarity >= 0.72

    # Wiktionary explicit synonym linked swift <-> rapid AND archaic <-> abecedarian (hard edge!)
    assert edge_map[("swift#adj#e1#c1", "rapid#adj#e1#c1")].is_wiktionary_syn is True
    assert edge_map[("rapid#adj#e1#c1", "swift#adj#e1#c1")].is_wiktionary_syn is True
    assert edge_map[("archaic#adj#e1#c1", "abecedarian#noun#e1#c1")].is_wiktionary_syn is True
    assert edge_map[("abecedarian#noun#e1#c1", "archaic#adj#e1#c1")].is_wiktionary_syn is True

    # Self-edges and same-lemma edges never appear
    for edge in edges:
        assert edge.card_id != edge.neighbor_card_id
        assert cards_by_id[edge.card_id].lemma != cards_by_id[edge.neighbor_card_id].lemma


# ---------------------------------------------------------------------------
# 3. Pseudoword Generation & Filtering
# ---------------------------------------------------------------------------


def test_pseudoword_generation_and_plausibility_filter() -> None:
    real_words = {"table", "swift", "luminous", "quizzical", "abecedarian", "archaic"}
    assert is_plausible_pseudoword("table", real_words) is False  # real word
    assert is_plausible_pseudoword("xqzzk", real_words) is False  # no vowels / forbidden
    assert is_plausible_pseudoword("baaaad", real_words) is False  # triple letter
    assert is_plausible_pseudoword("frenble", real_words) is True

    pairs = [
        ("abecedarian", -0.85),
        ("quizzical", 0.15),
        ("luminous", 0.85),
        ("radiant", 1.15),
        ("swift", 1.90),
        ("table", 2.35),
    ]
    cfg = PipelineConfig(pseudowords_per_band=2)
    lures = generate_pseudowords(pairs, real_words, cfg, rng_seed=7, use_wuggy=False)
    assert len(lures) >= 4
    lure_words = [l.word for l in lures]
    assert len(lure_words) == len(set(lure_words))
    for lure in lures:
        assert lure.word not in real_words
        assert is_plausible_pseudoword(lure.word, real_words) is True


# ---------------------------------------------------------------------------
# 4. End-to-End build_catalog -> CatalogDB & StudyEngine Compatibility
# ---------------------------------------------------------------------------


def test_build_catalog_end_to_end_works_with_catalog_db_and_study_engine(tmp_path: Path) -> None:
    ghent_path, kaikki_path = _write_fixture_sources(tmp_path)
    out_db = tmp_path / "catalog.sqlite"
    user_db_path = tmp_path / "user.sqlite"

    cfg = PipelineConfig(
        neighbor_chunk_size=3,
        pseudowords_per_band=3,
    )
    counts = build_catalog(
        ghent_path,
        kaikki_path,
        out_db,
        config=cfg,
        embedder=HashingEmbedder(dim=64),
        zipf_fn=lambda w: 4.5 if len(w) <= 6 else 2.5,
        use_wuggy=False,
    )
    assert out_db.is_file()
    assert counts["cards"] >= 10
    assert counts["senses"] >= counts["cards"]
    assert counts["inflections"] >= 5
    assert counts["pseudowords"] >= 3

    # Open with runtime CatalogDB (read-only) and verify all queries work seamlessly
    with CatalogDB(out_db, read_only=True) as catalog_db, UserDB(user_db_path) as user_db:
        assert catalog_db.count_cards() == counts["cards"]
        assert "run" in catalog_db.lookup_lemma("ran")
        assert len(catalog_db.get_topics_summary()) >= 2
        assert len(catalog_db.get_all_pseudowords()) == counts["pseudowords"]

        # Wire directly into runtime StudyEngine and run placement steps
        app_cfg = AppConfig(
            data_dir=tmp_path,
            catalog_db_path=out_db,
            user_db_path=user_db_path,
            image_cache_dir=tmp_path / "img",
        )
        engine = StudyEngine(catalog_db=catalog_db, user_db=user_db, config=app_cfg)
        nxt = engine.get_next_card()
        assert nxt.status == "card"
        assert nxt.context == "placement"
        assert nxt.card is not None
        assert len(nxt.senses) >= 1

        grade_res = engine.grade_card(nxt.card.card_id, "good", duration_ms=1000)
        assert grade_res.kind == "card"
        p_know_map = engine.get_p_know_map(catalog_db.get_all_primary_cards())
        assert len(p_know_map) >= 10
        assert all(0.0 < p < 1.0 for p in p_know_map.values())
