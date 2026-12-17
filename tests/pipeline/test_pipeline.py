"""Unit and end-to-end integration tests for the VerbaDiei offline catalog pipeline."""

from __future__ import annotations

from collections.abc import Sequence
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import sources as pipeline_sources
from pipeline.build_catalog import _build_arg_parser, build_catalog
from pipeline.calibration import (
    LemmaCalibrationFeatures,
    calibrate_prevalence_for_extra_lemmas,
    should_admit_extra_lemma,
)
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
    load_brysbaert_2025_familiarity,
    load_brysbaert_concreteness,
    load_brysbaert_l2_prevalence,
    load_ecp_pseudowords,
    load_ghent_prevalence,
    load_oewn_lexicon,
    load_subtlex_cd,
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
    lures = generate_pseudowords(
        pairs,
        real_words,
        cfg,
        rng_seed=7,
        use_wuggy=False,
        allow_synthetic_for_tests=True,
    )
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
        allow_synthetic_for_tests=True,
        use_oewn=False,
        enable_imputation=False,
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


# ---------------------------------------------------------------------------
# 5. Pipeline v2: Uppercase Preservation, Non-Lexical POS, Rich Kaikki Fields
# ---------------------------------------------------------------------------


def test_uppercase_display_word_nonlexical_pos_and_kaikki_metadata(tmp_path: Path) -> None:
    kaikki_path = tmp_path / "kaikki_v2.jsonl"
    records = [
        # Capitalized non-proper adjectives/nouns MUST be kept with display_word!
        {
            "lang_code": "en",
            "word": "Machiavellian",
            "pos": "adj",
            "etymology_number": 1,
            "categories": ["en:Political philosophy", {"name": "en:Politics"}],
            "translations": [{"lang": "fr", "word": "machiavélique"}, {"lang": "de", "word": "machiavellistisch"}],
            "senses": [{"glosses": ["Cunning, scheming, and unscrupulous in politics."]}],
        },
        {
            "lang_code": "en",
            "word": "Celsius",
            "pos": "noun",
            "etymology_number": 1,
            "categories": [{"name": "en:SI derived units", "orig": "en:SI derived units"}],
            "senses": [{"glosses": ["A metric temperature scale."], "topics": ["physics"]}],
        },
        # Both capitalized and lowercase forms for same (lemma, pos, etym) -> prefer lowercase!
        {
            "lang_code": "en",
            "word": "Boolean",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [{"glosses": ["Relating to binary algebraic logic."], "topics": ["mathematics"]}],
        },
        {
            "lang_code": "en",
            "word": "boolean",
            "pos": "adj",
            "etymology_number": 1,
            "senses": [{"glosses": ["Having two truth values, true or false."], "topics": ["computing"]}],
        },
        # Single-letter & non-lexical POS entries MUST be rejected
        {"lang_code": "en", "word": "s", "pos": "character", "senses": [{"glosses": ["The letter s."]}]},
        {"lang_code": "en", "word": "d", "pos": "noun", "senses": [{"glosses": ["Single letter noun."]}]},
        {"lang_code": "en", "word": "un", "pos": "prefix", "senses": [{"glosses": ["Not."]}]},
        {"lang_code": "en", "word": "don't", "pos": "contraction", "senses": [{"glosses": ["Do not."]}]},
        {"lang_code": "en", "word": "etc", "pos": "abbrev", "senses": [{"glosses": ["Et cetera."]}]},
        {"lang_code": "en", "word": "proverbial", "pos": "proverb", "senses": [{"glosses": ["A saying."]}]},
        # Notable forms extraction (keep irregular/comp/sup, skip regular -s/-ed/-ing & archaic)
        {
            "lang_code": "en",
            "word": "able",
            "pos": "adj",
            "forms": [
                {"form": "abler", "tags": ["comparative"]},
                {"form": "ablest", "tags": ["superlative"]},
                {"form": "more able", "tags": ["comparative"]},
                {"form": "table-header", "tags": ["table-tags"]},
            ],
            "senses": [{"glosses": ["Having the necessary power or skill."]}],
        },
        {
            "lang_code": "en",
            "word": "smite",
            "pos": "verb",
            "forms": [
                {"form": "smites", "tags": ["present", "third-person"]},
                {"form": "smiting", "tags": ["participle", "present"]},
                {"form": "smote", "tags": ["past"]},
                {"form": "smitten", "tags": ["participle", "past"]},
                {"form": "smited", "tags": ["past"]},
                {"form": "smot", "tags": ["past", "archaic"]},
            ],
            "senses": [{"glosses": ["To strike with a firm blow."]}],
        },
        # Alternate spellings: colour -> color, encyclopaedia -> encyclopedia (skip misspelling)
        {
            "lang_code": "en",
            "word": "color",
            "pos": "noun",
            "senses": [{"glosses": ["The spectral hue of light."]}],
        },
        {
            "lang_code": "en",
            "word": "colour",
            "pos": "noun",
            "senses": [{"glosses": ["UK spelling of color."], "alt_of": [{"word": "color"}], "tags": ["UK", "alt-of"]}],
        },
        {
            "lang_code": "en",
            "word": "colur",
            "pos": "noun",
            "senses": [{"glosses": ["Misspelling of color."], "alt_of": [{"word": "color"}], "tags": ["misspelling"]}],
        },
        {
            "lang_code": "en",
            "word": "encyclopedia",
            "pos": "noun",
            "senses": [{"glosses": ["A comprehensive reference work."]}],
        },
        {
            "lang_code": "en",
            "word": "encyclopaedia",
            "pos": "noun",
            "senses": [{"glosses": ["Alternative spelling of encyclopedia."], "alt_of": [{"word": "encyclopedia"}]}],
        },
    ]
    kaikki_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    allowed = {
        "machiavellian", "celsius", "boolean", "s", "d", "un", "don't",
        "etc", "proverbial", "able", "smite", "color", "encyclopedia",
    }
    res = stream_kaikki_jsonl(kaikki_path, allowed)
    by_lemma = {e.lemma: e for e in res.entries}

    # Uppercase non-proper words preserved; single-letter & non-lexical POS dropped
    assert "machiavellian" in by_lemma
    assert by_lemma["machiavellian"].display_word == "Machiavellian"
    assert by_lemma["machiavellian"].translation_count == 2
    assert "en:Politics" in by_lemma["machiavellian"].categories

    assert "celsius" in by_lemma
    assert by_lemma["celsius"].display_word == "Celsius"
    assert "en:SI derived units" in by_lemma["celsius"].categories

    for banned in ("s", "d", "un", "don't", "etc", "proverbial"):
        assert banned not in by_lemma
    assert res.stats["skipped_excluded_pos"] >= 4
    assert res.stats["skipped_short_lemma"] >= 1

    # Notable forms
    assert by_lemma["able"].notable_forms == ("abler", "ablest")
    assert by_lemma["smite"].notable_forms == ("smote", "smitten")

    # Alt spellings + inflections (archaic/misspelling skipped)
    assert res.alt_spellings["color"] == ("colour",)
    assert res.alt_spellings["encyclopedia"] == ("encyclopaedia",)
    assert "colur" not in res.alt_spellings["color"]
    assert "color" in res.inflections["colour"]
    assert "encyclopedia" in res.inflections["encyclopaedia"]

    # Clustering prefers lowercase display_word when lowercase form exists for same (lemma, pos, etym)
    cards, _ = cluster_entries(res.entries, HashingEmbedder(dim=32), PipelineConfig())
    cards_by_lemma = {c.lemma: c for c in cards}
    assert cards_by_lemma["machiavellian"].display_word == "Machiavellian"
    assert cards_by_lemma["celsius"].display_word == "Celsius"
    assert cards_by_lemma["boolean"].display_word == "boolean"


# ---------------------------------------------------------------------------
# 6. Pipeline v2: Complementary Loaders, Importance Blending, & ECP Pseudowords
# ---------------------------------------------------------------------------


def test_complementary_loaders_and_importance_blending(tmp_path: Path) -> None:
    fam_path = tmp_path / "brysbaert_2025.tsv.gz"
    with gzip.open(fam_path, "wt", encoding="utf-8") as fh:
        fh.write("Word\tGPT_Fam\tMultilex_Zipf\n")
        fh.write("Bank\t6.8\t5.9\n")
        fh.write("Abecedarian\t2.4\t1.9\n")
        fh.write("Quizzical\t4.7\t\n")
    fam = load_brysbaert_2025_familiarity(fam_path)
    assert fam["bank"] == (pytest.approx(6.8), pytest.approx(5.9))
    assert fam["abecedarian"] == (pytest.approx(2.4), pytest.approx(1.9))
    assert fam["quizzical"] == (pytest.approx(4.7), None)

    l2_path = tmp_path / "l2.csv"
    l2_path.write_text("Word,Pct_Known\nbank,98.5\nabecedarian,12.0\n", encoding="utf-8")
    l2 = load_brysbaert_l2_prevalence(l2_path)
    assert l2["bank"] == pytest.approx(0.985)
    assert l2["abecedarian"] == pytest.approx(0.12)

    subtlex_lg_path = tmp_path / "subtlex_lg.tsv"
    subtlex_lg_path.write_text("Word\tLg10CD\nbank\t3.65\nquizzical\t1.20\n", encoding="utf-8")
    cd = load_subtlex_cd(subtlex_lg_path)
    assert cd["bank"] == pytest.approx(3.65)
    assert cd["quizzical"] == pytest.approx(1.20)

    subtlex_raw_path = tmp_path / "subtlex_raw.csv"
    subtlex_raw_path.write_text("Word,CDcount\nbank,999\n", encoding="utf-8")
    cd_raw = load_subtlex_cd(subtlex_raw_path)
    assert cd_raw["bank"] == pytest.approx(3.0)

    conc_path = tmp_path / "concreteness.tsv"
    conc_path.write_text(
        "Word\tConc.M\nbank\t4.25\nquizzical\t1.85\ntwo words\t3.50\n",
        encoding="utf-8",
    )
    conc = load_brysbaert_concreteness(conc_path)
    assert conc["bank"] == pytest.approx(4.25)
    assert conc["quizzical"] == pytest.approx(1.85)
    assert "two words" not in conc

    # Importance blending: higher dispersion outranks bursty jargon at identical Zipf
    imp_plain = compute_importance(4.0, alpha=0.7)
    imp_high_cd = compute_importance(4.0, alpha=0.7, subtlex_cd=3.5)
    imp_low_cd = compute_importance(4.0, alpha=0.7, subtlex_cd=0.4)
    assert imp_low_cd < imp_plain < imp_high_cd <= 1.0


def test_ecp_pseudowords_and_no_fallback_mutate(tmp_path: Path) -> None:
    # _fallback_mutate_word MUST be deleted
    assert not hasattr(pipeline_sources, "_fallback_mutate_word")

    # Without ECP, Wuggy, or allow_synthetic_for_tests=True -> explicit RuntimeError
    with pytest.raises(RuntimeError, match="No pseudoword generator available"):
        generate_pseudowords(
            [("luminous", 0.85)],
            {"luminous"},
            PipelineConfig(pseudowords_per_band=2),
            use_wuggy=False,
        )

    # ECP human-tested nonwords with accuracy/FA filtering and monotonic band mapping
    ecp_path = tmp_path / "ecp_nonwords.tsv"
    ecp_rows = [
        "Word\tLexicality\tFalse_Alarm_Rate",
        "table\tword\t0.15",        # real word / lexicality != nonword -> skip
        "florp\tnonword\t0.01",     # FA < 0.04 -> skip
        "blisk\tnonword\t0.55",     # FA > 0.35 -> skip
        "brenth\tnonword\t0.34",    # hardest -> rarest band
        "cralen\tnonword\t0.30",
        "drelin\tnonword\t0.25",
        "frenble\tnonword\t0.20",
        "gralop\tnonword\t0.15",
        "ploren\tnonword\t0.10",
        "strelm\tnonword\t0.07",
        "traven\tnonword\t0.05",    # easiest -> easiest band
    ]
    ecp_path.write_text("\n".join(ecp_rows) + "\n", encoding="utf-8")

    lures = load_ecp_pseudowords(
        ecp_path,
        {"table", "swift"},
        PipelineConfig(pseudowords_per_band=2),
    )
    assert len(lures) == 8
    words = [l.word for l in lures]
    assert "table" not in words
    assert "florp" not in words
    assert "blisk" not in words
    assert all(l.false_alarm_rate is not None for l in lures)
    assert all(0.04 <= l.false_alarm_rate <= 0.35 for l in lures if l.false_alarm_rate is not None)

    # Higher FA rate maps to rarer (more negative) prevalence_z!
    by_word = {l.word: l for l in lures}
    assert by_word["brenth"].prevalence_z < by_word["traven"].prevalence_z
    assert by_word["cralen"].prevalence_z < by_word["strelm"].prevalence_z

    # Also test accuracy column inversion (1 - accuracy)
    ecp_acc_path = tmp_path / "ecp_acc.csv"
    ecp_acc_path.write_text(
        "Word,Accuracy\nbrenth,0.70\ntravelin,0.94\n",
        encoding="utf-8",
    )
    acc_lures = load_ecp_pseudowords(
        ecp_acc_path,
        {"table"},
        PipelineConfig(pseudowords_per_band=2),
    )
    acc_by_word = {l.word: l for l in acc_lures}
    assert acc_by_word["brenth"].false_alarm_rate == pytest.approx(0.30)
    assert acc_by_word["travelin"].false_alarm_rate == pytest.approx(0.06)
    assert acc_by_word["brenth"].prevalence_z < acc_by_word["travelin"].prevalence_z


# ---------------------------------------------------------------------------
# 7. Pipeline v2: Prevalence-Gap Derivative Override, Lexicalized Inflections & OEWN
# ---------------------------------------------------------------------------


def test_prevalence_gap_derivational_override_lexicalized_and_oewn_synsets(tmp_path: Path) -> None:
    kaikki_path = tmp_path / "deriv_oewn.jsonl"
    records = [
        {"lang_code": "en", "word": "mercy", "pos": "noun", "senses": [{"glosses": ["Compassion or forgiveness."]}]},
        # Transparent -less derivative WITH large empirical drop (2.30 - 0.90 = 1.40 >= 0.8, z < 1.2) -> KEEP!
        {
            "lang_code": "en",
            "word": "merciless",
            "pos": "adj",
            "etymology_templates": [{"name": "suffix", "args": {"1": "en", "2": "mercy", "3": "less"}}],
            "senses": [{"glosses": ["Without mercy."]}],
        },
        {"lang_code": "en", "word": "happy", "pos": "adj", "senses": [{"glosses": ["Feeling joy."]}]},
        # Transparent -ness derivative WITH tiny drop (2.40 - 2.30 = 0.10 < 0.8) -> EXCLUDE!
        {
            "lang_code": "en",
            "word": "happiness",
            "pos": "noun",
            "senses": [{"glosses": ["The state of being happy."]}],
        },
        # Lexicalized inflection with substantive standalone sense -> MUST KEEP!
        {"lang_code": "en", "word": "work", "pos": "verb", "senses": [{"glosses": ["To exert effort."]}]},
        {
            "lang_code": "en",
            "word": "wrought",
            "pos": "adj",
            "senses": [
                {"glosses": ["simple past of work"], "form_of": [{"word": "work"}], "tags": ["form-of"]},
                {"glosses": ["Shaped by beating with a hammer, especially metal."]},
            ],
        },
        {"lang_code": "en", "word": "fleet", "pos": "adj", "senses": [{"glosses": ["Moving swiftly."]}]},
        {"lang_code": "en", "word": "nimble", "pos": "adj", "senses": [{"glosses": ["Agile and light-footed."]}]},
    ]
    kaikki_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    prevalence_map = {
        "mercy": 2.30,
        "merciless": 0.90,
        "happy": 2.40,
        "happiness": 2.30,
        "work": 2.45,
        "wrought": 0.55,
        "fleet": 1.40,
        "nimble": 1.35,
    }
    oewn_derivs = {"happiness": {"happy"}, "merciless": {"mercy"}}
    res = stream_kaikki_jsonl(
        kaikki_path,
        prevalence_map.keys(),
        prevalence_map=prevalence_map,
        oewn_derivations=oewn_derivs,
    )
    kept = {e.lemma for e in res.entries}
    assert "merciless" in kept      # kept via prevalence-gap override!
    assert "happiness" not in kept  # excluded via transparent derivative + small gap!
    assert "wrought" in kept        # kept via substantive standalone sense!

    # OEWN synset edges injected as symmetric hard edges in build_neighbor_graph
    cards, emb = cluster_entries(res.entries, HashingEmbedder(dim=32), PipelineConfig())
    edges = build_neighbor_graph(
        cards,
        emb,
        PipelineConfig(neighbor_top_k=0),  # isolate OEWN synset hard edges
        oewn_synsets={"fleet": {"nimble"}},
    )
    edge_map = {(e.card_id, e.neighbor_card_id): e for e in edges}
    assert edge_map[("fleet#adj#e1#c1", "nimble#adj#e1#c1")].is_wiktionary_syn is True
    assert edge_map[("nimble#adj#e1#c1", "fleet#adj#e1#c1")].is_wiktionary_syn is True

    # load_oewn_lexicon() works gracefully in both uv (empty) and pipeline_venv (populated)
    oewn = load_oewn_lexicon()
    assert isinstance(oewn.derivations, dict)
    assert isinstance(oewn.synset_neighbors, dict)


# ---------------------------------------------------------------------------
# 8. Pipeline v2: Ghent-Calibrated Prevalence Imputation (`pipeline/calibration.py`)
# ---------------------------------------------------------------------------


def test_calibration_cv_metrics_and_clipping() -> None:
    rng = np.random.default_rng(123)
    ghent_prev: dict[str, float] = {}
    features: dict[str, LemmaCalibrationFeatures] = {}

    for i in range(40):
        lemma = f"trainword{i:02d}"
        zipf = 1.5 + (i / 39.0) * 4.5
        gpt_fam = 2.0 + (i / 39.0) * 5.0 if i % 5 != 0 else None  # test NaN handling
        cd = 0.5 + (i / 39.0) * 3.0 if i % 4 != 0 else None
        true_z = -0.8 + 0.65 * (zipf - 1.5) + float(rng.normal(0.0, 0.08))
        emb = rng.normal(0.0, 1.0, size=16).astype(np.float32)
        emb[0] += true_z
        emb /= np.linalg.norm(emb)

        ghent_prev[lemma] = true_z
        features[lemma] = LemmaCalibrationFeatures(
            lemma=lemma,
            wordfreq_zipf=zipf,
            num_senses=1 + (i % 4),
            translation_count=i * 2,
            has_technical_domain=(i < 10),
            has_rare_or_formal_tag=(i < 12),
            gpt_fam=gpt_fam,
            multilex_zipf=zipf * 0.95 if gpt_fam is not None else None,
            subtlex_cd=cd,
            base_lemma_ghent_z=None,
            embedding=emb,
        )

    # Extra Kaikki-only lemmas (one rare, one very common to verify clipping to [-1.5, +0.8])
    for name, zipf, fam in [
        ("extrarare", 1.2, 3.6),
        ("extramid", 3.5, 5.0),
        ("extracommon", 6.8, 6.9),
    ]:
        emb = np.zeros(16, dtype=np.float32)
        emb[0] = 1.0
        features[name] = LemmaCalibrationFeatures(
            lemma=name,
            wordfreq_zipf=zipf,
            num_senses=2,
            translation_count=5,
            gpt_fam=fam,
            multilex_zipf=zipf,
            subtlex_cd=2.0,
            embedding=emb,
        )

    cal = calibrate_prevalence_for_extra_lemmas(
        features,
        ghent_prev,
        extra_lemmas=["extrarare", "extramid", "extracommon"],
        n_folds=5,
        rng_seed=42,
    )
    assert cal.cv_metrics.n_train == 40
    assert cal.cv_metrics.n_imputed == 3
    assert cal.cv_metrics.r2 > 0.70
    assert cal.cv_metrics.spearman_rho > 0.85
    assert cal.cv_metrics.mae >= 0.0
    assert cal.cv_metrics.rmse >= cal.cv_metrics.mae
    assert cal.cv_metrics.tail_mae >= 0.0

    # Predictions clipped strictly to [-1.5, +2.3] (no artificial 0.8 ceiling cliff!)
    for val in cal.imputed_prevalence.values():
        assert -1.5 <= val <= 2.3
    assert cal.imputed_prevalence["extracommon"] > 0.8
    assert cal.imputed_prevalence["extrarare"] < cal.imputed_prevalence["extracommon"]

    # Admission helper rules (min_gpt_fam=2.0 with zipf>=1.0, or zipf>=1.8 fallback when absent)
    fam_map = {"goodword": (3.4, 3.0), "lowfam": (1.8, 2.5)}
    assert should_admit_extra_lemma("goodword", wordfreq_zipf=1.2, brysbaert_2025=fam_map) is True
    assert should_admit_extra_lemma("goodword", wordfreq_zipf=0.8, brysbaert_2025=fam_map) is False
    assert should_admit_extra_lemma("lowfam", wordfreq_zipf=2.5, brysbaert_2025=fam_map) is False
    assert should_admit_extra_lemma("fallbackok", wordfreq_zipf=1.9, brysbaert_2025=None) is True
    assert should_admit_extra_lemma("fallbacklow", wordfreq_zipf=1.5, brysbaert_2025=None) is False


# ---------------------------------------------------------------------------
# 9. Pipeline v2: Full End-to-End Build with All New Columns & CLI Defaults
# ---------------------------------------------------------------------------


def test_build_catalog_v2_end_to_end_all_columns_and_cli(tmp_path: Path) -> None:
    # Verify updated PipelineConfig and CLI parser defaults
    default_cfg = PipelineConfig()
    assert default_cfg.embedding_model == "BAAI/bge-base-en-v1.5"
    assert default_cfg.sense_merge_threshold == pytest.approx(0.65)
    assert default_cfg.neighbor_sim_threshold == pytest.approx(0.78)

    parser = _build_arg_parser()
    parsed = parser.parse_args(
        [
            "--ghent", "g.tsv",
            "--kaikki", "k.jsonl",
            "--brysbaert-2025", "b25.tsv",
            "--brysbaert-l2", "l2.tsv",
            "--subtlex", "sub.tsv",
            "--concreteness", "conc.tsv",
            "--ecp-nonwords", "ecp.tsv",
            "--no-oewn",
            "--no-imputation",
            "--verbose",
        ]
    )
    assert parsed.sense_merge_threshold == pytest.approx(0.65)
    assert parsed.neighbor_sim_threshold == pytest.approx(0.78)
    assert parsed.use_oewn is False
    assert parsed.enable_imputation is False
    assert parsed.ecp_nonwords == Path("ecp.tsv")

    # Build a rich v2 fixture with technical domain, uppercase word, notable/alt forms,
    # imputed Kaikki-only word, and ECP pseudowords
    ghent_path = tmp_path / "ghent.tsv"
    ghent_path.write_text(
        "\n".join(
            [
                "Word\tPrevalence",
                "bank\t2.35",
                "swift\t1.90",
                "rapid\t2.05",
                "celsius\t0.85",
                "machiavellian\t0.65",
                "color\t2.40",
                "smite\t0.45",
                "abecedarian\t-0.85",
                "obscurelow\t-1.60",  # below z_min -> must NEVER be re-imputed!
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    kaikki_records = [
        {"lang_code": "en", "word": "bank", "pos": "noun", "senses": [{"glosses": ["A financial institution."], "topics": ["finance"]}]},
        {"lang_code": "en", "word": "swift", "pos": "adj", "senses": [{"glosses": ["Moving fast."]}]},
        {"lang_code": "en", "word": "rapid", "pos": "adj", "senses": [{"glosses": ["Happening quickly."]}]},
        {
            "lang_code": "en",
            "word": "Celsius",
            "pos": "noun",
            "categories": [{"name": "en:SI derived units"}],
            "senses": [{"glosses": ["Metric unit of temperature."], "topics": ["physics"]}],
        },
        {
            "lang_code": "en",
            "word": "Machiavellian",
            "pos": "adj",
            "senses": [{"glosses": ["Cunning and scheming."]}],
        },
        {"lang_code": "en", "word": "color", "pos": "noun", "senses": [{"glosses": ["Visual hue."]}]},
        {"lang_code": "en", "word": "colour", "pos": "noun", "senses": [{"glosses": ["UK spelling of color."], "alt_of": [{"word": "color"}]}]},
        {
            "lang_code": "en",
            "word": "smite",
            "pos": "verb",
            "forms": [
                {"form": "smote", "tags": ["past"]},
                {"form": "smitten", "tags": ["participle", "past"]},
            ],
            "senses": [{"glosses": ["To strike heavily."]}],
        },
        {"lang_code": "en", "word": "abecedarian", "pos": "noun", "senses": [{"glosses": ["A beginner."]}]},
        {"lang_code": "en", "word": "obscurelow", "pos": "noun", "senses": [{"glosses": ["Below cutoff word."]}]},
        # Clean Kaikki-only word eligible for Ghent-calibrated imputation!
        {
            "lang_code": "en",
            "word": "cybersecurity",
            "pos": "noun",
            "translations": [{"lang": "fr", "word": "cybersécurité"}],
            "senses": [{"glosses": ["Protection of computer systems from digital attacks."], "topics": ["computing"]}],
        },
        # Obsolete Kaikki-only word -> MUST NOT be imputed!
        {
            "lang_code": "en",
            "word": "obsoleter",
            "pos": "noun",
            "senses": [{"glosses": ["An obsolete term."], "tags": ["obsolete"]}],
        },
    ]
    kaikki_path = tmp_path / "kaikki.jsonl"
    kaikki_path.write_text("\n".join(json.dumps(r) for r in kaikki_records) + "\n", encoding="utf-8")

    b25_path = tmp_path / "b25.tsv"
    b25_path.write_text(
        "\n".join(
            [
                "Word\tGPT_Fam\tMultilex",
                "bank\t6.8\t5.8",
                "swift\t6.0\t4.6",
                "rapid\t6.2\t4.8",
                "celsius\t5.5\t4.0",
                "machiavellian\t4.8\t3.2",
                "color\t6.9\t6.0",
                "smite\t4.5\t3.0",
                "abecedarian\t2.2\t1.5",
                "cybersecurity\t5.2\t4.1",
                "obsoleter\t4.0\t2.5",
                "obscurelow\t4.5\t3.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    l2_path = tmp_path / "l2.tsv"
    l2_path.write_text("Word\tL2_Prevalence\ncelsius\t0.82\nbank\t0.99\n", encoding="utf-8")
    subtlex_path = tmp_path / "subtlex.tsv"
    subtlex_path.write_text("Word\tLg10CD\nbank\t3.70\ncelsius\t1.10\n", encoding="utf-8")
    conc_path = tmp_path / "conc.tsv"
    conc_path.write_text("Word\tConc.M\nbank\t4.30\ncolor\t3.90\n", encoding="utf-8")
    ecp_path = tmp_path / "ecp.tsv"
    ecp_path.write_text(
        "\n".join(
            [
                "Word\tFalse_Alarm",
                "brenth\t0.32",
                "cralen\t0.25",
                "drelin\t0.18",
                "frenble\t0.12",
                "gralop\t0.08",
                "ploren\t0.06",
                "strelm\t0.05",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_db = tmp_path / "catalog_v2.sqlite"
    counts = build_catalog(
        ghent_path,
        kaikki_path,
        out_db,
        config=PipelineConfig(pseudowords_per_band=2),
        brysbaert_2025_path=b25_path,
        brysbaert_l2_path=l2_path,
        subtlex_path=subtlex_path,
        concreteness_path=conc_path,
        ecp_nonwords_path=ecp_path,
        use_oewn=False,
        enable_imputation=True,
        embedder=HashingEmbedder(dim=32),
        zipf_fn=lambda w: 4.5 if w != "abecedarian" else 1.6,
        verbose=True,
    )

    assert counts["imputed_cards"] == 1
    assert counts["technical_cards"] >= 2
    assert counts["pseudowords"] == 7

    with CatalogDB(out_db, read_only=True) as db:
        # Uppercase preserved + technical domain + complementary norms
        celsius = db.get_card("celsius#noun#e1#c1")
        assert celsius is not None
        assert celsius.display_word == "Celsius"
        assert celsius.display_text == "Celsius"
        assert celsius.is_technical is True
        assert "physics_chemistry" in celsius.technical_domains
        assert celsius.subtlex_cd == pytest.approx(1.10)
        assert celsius.l2_prevalence == pytest.approx(0.82)
        assert celsius.is_imputed is False

        # Everyday high-prevalence word is NOT flagged technical despite finance topic
        bank = db.get_card("bank#noun#e1#c1")
        assert bank is not None
        assert bank.is_technical is False
        assert bank.concreteness == pytest.approx(4.30)

        # Notable forms & alt spellings
        smite = db.get_card("smite#verb#e1#c1")
        assert smite is not None
        assert smite.notable_forms == ("smote", "smitten")

        color = db.get_card("color#noun#e1#c1")
        assert color is not None
        assert color.alt_spellings == ("colour",)
        assert "color" in db.lookup_lemma("colour")

        # Clean Kaikki-only word admitted with is_imputed=True and calibrated prevalence_z
        cyber = db.get_card("cybersecurity#noun#e1#c1")
        assert cyber is not None
        assert cyber.is_imputed is True
        assert -1.5 <= cyber.prevalence_z <= 2.3
        assert "computing_engineering" in cyber.technical_domains

        # catalog_meta stamped with schema_version, providers, config, and counts
        meta = db.get_all_meta()
        assert meta["schema_version"] == "3"
        assert meta["providers"] == "kaikki"
        assert "built_at" in meta
        assert json.loads(meta["counts_json"])["cards"] == counts["cards"]
        assert json.loads(meta["pipeline_config_json"])["sense_merge_threshold"] == pytest.approx(0.65)

        # Obsolete Kaikki-only and below-z_min Ghent words NOT imputed
        assert db.get_cards_by_lemma("obsoleter") == []
        assert db.get_cards_by_lemma("obscurelow") == []

        # ECP pseudowords persisted with false_alarm_rate
        lures = db.get_all_pseudowords()
        assert len(lures) == 7
        assert all(l.false_alarm_rate is not None for l in lures)
