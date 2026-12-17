"""Tests for modular dictionary providers, SUBTLEX-US-POS ranking, and Bug #10-#14 fixes."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import sqlite3
import zipfile

import numpy as np
import pytest

from pipeline.build_catalog import _build_arg_parser, build_catalog
from pipeline.clustering import HashingEmbedder, cluster_entries
from pipeline.config import PipelineConfig
from pipeline.providers import (
    CompositeProvider,
    KaikkiProvider,
    OEWNProvider,
    RawEntry,
    RawSense,
    YomitanZipProvider,
)
from pipeline.sources import (
    SubtlexPosInfo,
    compute_importance,
    load_subtlex_cd,
    load_subtlex_pos,
)
from verbadiei.db.catalog_schema import CatalogDB


# ---------------------------------------------------------------------------
# 1. SUBTLEX-US-POS Proper-Noun (`Name`) & Case-Dominated Importance Filtering
# ---------------------------------------------------------------------------


def test_subtlex_pos_proper_noun_and_case_filtering(tmp_path: Path) -> None:
    subtlex_path = tmp_path / "subtlex_pos.tsv"
    subtlex_path.write_text(
        "\n".join(
            [
                "Word\tFREQcount\tCDcount\tFREQlow\tCdlow\tLg10CD\tDom_PoS_SUBTLEX\tFreq_dom_PoS_SUBTLEX\tPercentage_dom_PoS\tAll_PoS_SUBTLEX\tAll_freqs_SUBTLEX",
                "hong\t924\t272\t1\t1\t2.4362\tName\t923\t0.9989\tName.Noun\t923.1",
                "al\t5306\t821\t144\t70\t2.9149\tName\t5133\t0.9714\tName.Unclassified.Adverb.Adjective\t5133.125.24.2",
                "de\t2161\t942\t1515\t752\t2.9745\tName\t1684\t0.7814\tName.Unclassified.Noun.Adjective.Adverb\t1684.332.80.33.26",
                "mr\t60098\t6159\t191\t78\t3.7896\tNoun\t10536\t1.0\tNoun\t10536",
                "book\t9026\t3244\t8226\t3075\t3.5112\tNoun\t8749\t0.9715\tNoun.Verb.Name\t8749.246.11",
                "ephemeral\t10\t8\t9\t7\t0.9542\tAdjective\t10\t1.0\tAdjective\t10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    pos_map = load_subtlex_pos(subtlex_path)
    cd_map = load_subtlex_cd(subtlex_path)

    assert pos_map["hong"].dom_pos == "Name"
    assert pos_map["hong"].name_share == pytest.approx(923 / 924, rel=1e-3)
    assert pos_map["hong"].non_name_freq == 1
    assert pos_map["hong"].pos_freqs == {"noun": 1}
    assert cd_map["hong"] == pytest.approx(np.log10(2.0), rel=1e-4)  # lowercase Cdlow!

    assert pos_map["al"].name_share > 0.95
    assert pos_map["al"].pos_freqs == {"adv": 24, "adj": 2}
    assert pos_map["book"].dom_pos == "Noun"
    assert pos_map["book"].pos_freqs == {"noun": 8749, "verb": 246}
    assert pos_map["ephemeral"].pos_freqs == {"adj": 10}

    # Even with inflated case-insensitive wordfreq (e.g. 5.5), Name-dominated words
    # ("hong", "al", "de") and uppercase-dominated ("mr") are NOT inflated above "book"!
    imp_book_noun = compute_importance(
        5.3, alpha=0.7, subtlex_pos=pos_map["book"], pos="noun", prevalence_z=2.4
    )
    imp_book_verb = compute_importance(
        5.3, alpha=0.7, subtlex_pos=pos_map["book"], pos="verb", prevalence_z=2.4
    )
    imp_hong = compute_importance(
        5.5, alpha=0.7, multilex_zipf=5.4, subtlex_pos=pos_map["hong"], pos="noun", prevalence_z=-0.2
    )
    imp_al = compute_importance(
        5.5, alpha=0.7, multilex_zipf=5.4, subtlex_pos=pos_map["al"], pos="adj", prevalence_z=-0.3
    )
    imp_de = compute_importance(
        5.5, alpha=0.7, multilex_zipf=5.4, subtlex_pos=pos_map["de"], pos="prep", prevalence_z=-0.4
    )
    imp_mr = compute_importance(
        6.1, alpha=0.7, multilex_zipf=6.0, subtlex_pos=pos_map["mr"], pos="noun", prevalence_z=2.0
    )
    imp_ephemeral = compute_importance(
        3.4, alpha=0.7, subtlex_pos=pos_map["ephemeral"], pos="adj", prevalence_z=0.5
    )

    assert imp_hong < 0.08
    assert imp_al < 0.08
    assert imp_de < 0.12
    assert imp_hong < imp_ephemeral < imp_book_verb < imp_book_noun
    assert imp_mr < imp_book_noun  # case-dominated Mr. capped to lowercase freq_low


# ---------------------------------------------------------------------------
# 2. Kaikki: Non-Lexical Sense Filtering, Inflection Exclusion, Inline Alt-Of
# ---------------------------------------------------------------------------


def test_kaikki_nonlexical_senses_inflection_exclusion_and_inline_alt_of(tmp_path: Path) -> None:
    kaikki_path = tmp_path / "kaikki_fixes.jsonl"
    records = [
        # Allowed Ghent base lemmas
        {
            "lang_code": "en",
            "word": "year",
            "pos": "noun",
            "forms": [{"form": "years", "tags": ["plural"]}],
            "senses": [{"glosses": ["The time taken by the Earth to orbit the Sun."]}],
        },
        {
            "lang_code": "en",
            "word": "play",
            "pos": "verb",
            "forms": [{"form": "playing", "tags": ["participle", "present"]}],
            "senses": [{"glosses": ["To engage in a game or recreational activity."]}],
        },
        {
            "lang_code": "en",
            "word": "hear",
            "pos": "verb",
            "forms": [{"form": "heard", "tags": ["past"]}],
            "senses": [{"glosses": ["To perceive sounds with the ear."]}],
        },
        # Extra Kaikki-only regular & irregular inflections of Ghent lemmas -> MUST NOT be imputed!
        {
            "lang_code": "en",
            "word": "years",
            "pos": "noun",
            "senses": [
                {"glosses": ["plural of year"], "form_of": [{"word": "year"}], "tags": ["form-of", "plural"]},
                {"glosses": ["A long period of time; ages."]},
            ],
        },
        {
            "lang_code": "en",
            "word": "playing",
            "pos": "noun",
            "senses": [{"glosses": ["The act of engaging in a game or sport."]}],
        },
        {
            "lang_code": "en",
            "word": "heard",
            "pos": "verb",
            "senses": [
                {"glosses": ["simple past of hear"], "form_of": [{"word": "hear"}], "tags": ["form-of"]},
                {"glosses": ["Perceived audibly."]},
            ],
        },
        # Clean non-inflected extra lemma -> MUST be admitted!
        {
            "lang_code": "en",
            "word": "fentanyl",
            "pos": "noun",
            "senses": [{"glosses": ["A potent synthetic opioid analgesic drug."], "topics": ["pharmacology"]}],
        },
        # Sense-level non-lexical tag & stub filtering (keep real sense, drop initialism/letter stubs)
        {
            "lang_code": "en",
            "word": "aa",
            "pos": "noun",
            "senses": [
                {"glosses": ["Initialism of Alcoholics Anonymous."], "tags": ["initialism"]},
                {"glosses": ["The name of the Latin-script letter A."]},
                {"glosses": ["A rough, jagged type of basaltic lava."], "topics": ["geology"]},
            ],
        },
        {
            "lang_code": "en",
            "word": "abbronly",
            "pos": "noun",
            "senses": [
                {"glosses": ["Abbreviation of something."], "tags": ["abbreviation"]},
            ],
        },
        # Alternate spelling targeting a NON-Ghent multi-word lemma ("fleapit" -> "flea pit")
        {
            "lang_code": "en",
            "word": "fleapit",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["Alternative spelling of flea pit."],
                    "alt_of": [{"word": "flea pit"}],
                    "tags": ["alt-of", "British"],
                }
            ],
        },
        # Target entry appearing AFTER "fleapit" to verify forward-reference second-pass resolution!
        {
            "lang_code": "en",
            "word": "flea pit",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["A shabby, dirty, or rundown cinema or theatre."],
                    "examples": [{"text": "We watched an old film at the local flea pit."}],
                }
            ],
        },
        # Dead-end alt_of stub whose target does NOT exist in Kaikki -> dropped!
        {
            "lang_code": "en",
            "word": "deadendword",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["Alternative spelling of nonexistenttarget."],
                    "alt_of": [{"word": "nonexistenttarget"}],
                    "tags": ["alt-of"],
                }
            ],
        },
    ]
    kaikki_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    allowed = {"year", "play", "hear", "aa", "abbronly", "fleapit", "deadendword"}
    res = KaikkiProvider(kaikki_path).extract(
        allowed,
        extra_lemma_filter=lambda _w: True,
    )
    by_lemma = {e.lemma: e for e in res.entries}

    # Regular/known inflections of Ghent words excluded from extra imputation; fentanyl kept!
    assert "years" not in by_lemma
    assert "playing" not in by_lemma
    assert "heard" not in by_lemma
    assert "fentanyl" in by_lemma
    assert "fentanyl" in res.extra_lemmas
    assert res.stats["skipped_extra_inflection"] >= 3

    # Sense-level non-lexical filtering: "aa" drops initialism & letter stub, keeps basaltic lava
    assert "aa" in by_lemma
    assert len(by_lemma["aa"].senses) == 1
    assert "basaltic lava" in by_lemma["aa"].senses[0].gloss
    assert "abbronly" not in by_lemma

    # Inline alt-spelling resolution: "fleapit" gets actual definition of "flea pit" inline!
    assert "fleapit" in by_lemma
    fp_sense = by_lemma["fleapit"].senses[0]
    assert fp_sense.parent_gloss == "Alternative spelling of flea pit."
    assert "shabby, dirty, or rundown cinema" in fp_sense.gloss
    assert fp_sense.example_sentence == "We watched an old film at the local flea pit."
    assert "flea pit" in res.alt_spellings["fleapit"]
    assert res.stats["resolved_alt_spellings"] == 1

    # Unresolvable dead-end stub dropped cleanly
    assert "deadendword" not in by_lemma
    assert res.stats["dropped_unresolved_alt_stub"] == 1


# ---------------------------------------------------------------------------
# 3. Prefix-Free Sense Clustering & Max-Senses Splitting
# ---------------------------------------------------------------------------


def test_prefix_free_clustering_and_max_senses_enforcement() -> None:
    seen_texts: list[str] = []

    class _RecordingEmbedder:
        def embed(self, texts: Sequence[str]) -> np.ndarray:
            seen_texts.extend(texts)
            vecs = np.zeros((len(texts), 3), dtype=np.float32)
            for i, t in enumerate(texts):
                low = t.lower()
                if "container" in low or "contents" in low:
                    vecs[i] = [1.0, 0.0, 0.0]
                elif "tar" in low or "bitumen" in low:
                    vecs[i] = [0.0, 1.0, 0.0]
                else:
                    vecs[i] = [0.0, 0.0, 1.0]
            return vecs

    entries = [
        RawEntry(
            lemma="bottle",
            pos="noun",
            etymology_num=1,
            ipa="/ˈbɒtəl/",
            senses=(
                RawSense(None, "A narrow-necked container for holding liquids."),
                RawSense(None, "The contents or quantity held by such a container."),
            ),
        ),
        RawEntry(
            lemma="pitch",
            pos="noun",
            etymology_num=1,
            ipa="/pɪtʃ/",
            senses=(
                RawSense(None, "A dark sticky tar or bitumen substance."),
                RawSense(None, "The perceived musical frequency of a tone."),
            ),
        ),
        # Oversized single parent group (7 sub-senses with max_senses=3) -> splits into 3+3+1
        RawEntry(
            lemma="mega",
            pos="noun",
            etymology_num=1,
            ipa=None,
            senses=tuple(
                RawSense("Shared parent gloss.", f"Sub-sense {k} describing container details.")
                for k in range(7)
            ),
        ),
    ]

    cfg = PipelineConfig(sense_merge_threshold=0.72, max_senses_per_cluster=3)
    cards, _ = cluster_entries(entries, _RecordingEmbedder(), cfg)

    # Prefix-free check: NO "lemma (pos): " prefix passed to embedder!
    assert all(not t.startswith("bottle (noun):") for t in seen_texts)
    assert all(not t.startswith("pitch (noun):") for t in seen_texts)

    by_lemma: dict[str, list] = {}
    for c in cards:
        by_lemma.setdefault(c.lemma, []).append(c)

    # Closely related senses of "bottle" merged into 1 card
    assert len(by_lemma["bottle"]) == 1
    assert len(by_lemma["bottle"][0].senses) == 2

    # Unrelated senses of "pitch" separated into 2 cards
    assert len(by_lemma["pitch"]) == 2
    assert by_lemma["pitch"][1].unlock_after_card_id == "pitch#noun#e1#c1"

    # Oversized group capped cleanly at max_senses_per_cluster=3
    assert [len(c.senses) for c in by_lemma["mega"]] == [3, 3, 1]


# ---------------------------------------------------------------------------
# 4. YomitanZipProvider, OEWNProvider & CompositeProvider
# ---------------------------------------------------------------------------


def test_yomitan_oewn_and_composite_providers(tmp_path: Path) -> None:
    # Build a minimal valid Yomitan v3 ZIP archive (both plain string & structured-content glosses)
    yom_zip = tmp_path / "en_dict.zip"
    term_bank_1 = [
        [
            "ephemeral",
            "/ɪˈfɛm.ə.ɹəl/",
            "adj",
            "",
            100,
            [
                {
                    "type": "structured-content",
                    "content": {
                        "tag": "ol",
                        "content": [
                            {
                                "tag": "li",
                                "content": [
                                    "Lasting for a very short time.",
                                    {"tag": "span", "data": {"content": "example"}, "content": "Ephemeral blossoms fade by dusk."},
                                ],
                            },
                            {"tag": "li", "content": "Transitory and fleeting."},
                        ],
                    },
                }
            ],
            1,
            "",
        ],
        [
            "bank",
            "",
            "n",
            "",
            90,
            ["A financial establishment for deposits and loans."],
            2,
            "",
        ],
        [
            "Paris",
            "",
            "propn",
            "",
            80,
            ["Capital of France."],
            3,
            "",
        ],
    ]
    with zipfile.ZipFile(yom_zip, "w") as zf:
        zf.writestr("index.json", json.dumps({"title": "TestEnDict", "format": 3}))
        zf.writestr("term_bank_1.json", json.dumps(term_bank_1))

    yom_prov = YomitanZipProvider(yom_zip)
    yom_res = yom_prov.extract({"ephemeral", "bank", "paris", "fallbackword"})
    assert yom_res.provider_name == "yomitan:TestEnDict"
    yom_by_lemma = {e.lemma: e for e in yom_res.entries}
    assert "paris" not in yom_by_lemma
    assert "ephemeral" in yom_by_lemma
    assert yom_by_lemma["ephemeral"].pos == "adj"
    assert yom_by_lemma["ephemeral"].ipa == "/ɪˈfɛm.ə.ɹəl/"
    assert len(yom_by_lemma["ephemeral"].senses) == 2
    assert yom_by_lemma["ephemeral"].senses[0].gloss == "Lasting for a very short time."
    assert yom_by_lemma["ephemeral"].senses[0].example_sentence == "Ephemeral blossoms fade by dusk."

    # Build a tiny Kaikki provider for metadata enrichment + fallback coverage
    kaikki_path = tmp_path / "kaikki_meta.jsonl"
    kaikki_records = [
        {
            "lang_code": "en",
            "word": "bank",
            "pos": "noun",
            "sounds": [{"ipa": "/bæŋk/", "tags": ["General-American"]}],
            "forms": [{"form": "banks", "tags": ["plural"]}],
            "categories": ["en:Finance"],
            "senses": [{"glosses": ["Kaikki bank gloss."]}],
        },
        {
            "lang_code": "en",
            "word": "fallbackword",
            "pos": "noun",
            "sounds": [{"ipa": "/ˈfɔːlbæk/"}],
            "senses": [{"glosses": ["A word missing from Yomitan, provided by Kaikki fallback."]}],
        },
    ]
    kaikki_path.write_text("\n".join(json.dumps(r) for r in kaikki_records) + "\n", encoding="utf-8")
    kaikki_prov = KaikkiProvider(kaikki_path)

    comp = CompositeProvider(yom_prov, fallbacks=[kaikki_prov], metadata_providers=[kaikki_prov])
    comp_res = comp.extract({"ephemeral", "bank", "fallbackword"})
    comp_by_lemma = {e.lemma: e for e in comp_res.entries}
    assert set(comp_by_lemma.keys()) == {"ephemeral", "bank", "fallbackword"}
    # "bank" keeps Yomitan glosses while gaining Kaikki IPA, categories, and inflections!
    assert comp_by_lemma["bank"].senses[0].gloss == "A financial establishment for deposits and loans."
    assert comp_by_lemma["bank"].ipa == "/bæŋk/"
    assert "en:Finance" in comp_by_lemma["bank"].categories
    assert "bank" in comp_res.inflections["banks"]
    # "fallbackword" supplied by Kaikki fallback
    assert "Kaikki fallback" in comp_by_lemma["fallbackword"].senses[0].gloss

    # Build a tiny OEWN SQLite fixture and verify OEWNProvider standalone extraction
    oewn_db = tmp_path / "wn.db"
    conn = sqlite3.connect(str(oewn_db))
    conn.executescript(
        """
        CREATE TABLE lexicons (rowid INTEGER PRIMARY KEY, specifier TEXT, id TEXT, version TEXT);
        CREATE TABLE synsets (rowid INTEGER PRIMARY KEY, lexicon_rowid INTEGER, pos TEXT);
        CREATE TABLE senses (rowid INTEGER PRIMARY KEY, lexicon_rowid INTEGER, entry_rowid INTEGER, entry_rank INTEGER, synset_rowid INTEGER);
        CREATE TABLE forms (rowid INTEGER PRIMARY KEY, lexicon_rowid INTEGER, entry_rowid INTEGER, form TEXT, rank INTEGER);
        CREATE TABLE definitions (rowid INTEGER PRIMARY KEY, lexicon_rowid INTEGER, synset_rowid INTEGER, definition TEXT);
        CREATE TABLE synset_examples (rowid INTEGER PRIMARY KEY, lexicon_rowid INTEGER, synset_rowid INTEGER, example TEXT);
        CREATE TABLE relation_types (rowid INTEGER PRIMARY KEY, type TEXT);
        CREATE TABLE sense_relations (rowid INTEGER PRIMARY KEY, lexicon_rowid INTEGER, source_rowid INTEGER, target_rowid INTEGER, type_rowid INTEGER);

        INSERT INTO lexicons VALUES (1, 'oewn:2024', 'oewn', '2024');
        INSERT INTO synsets VALUES (10, 1, 'a');
        INSERT INTO forms VALUES (100, 1, 100, 'lucid', 0), (101, 1, 101, 'pellucid', 0);
        INSERT INTO senses VALUES (200, 1, 100, 1, 10), (201, 1, 101, 1, 10);
        INSERT INTO definitions VALUES (300, 1, 10, 'Transparently clear and easily understood.');
        INSERT INTO synset_examples VALUES (400, 1, 10, 'She gave a lucid explanation.');
        """
    )
    conn.commit()
    conn.close()

    oewn_prov = OEWNProvider("oewn:2024", db_path=oewn_db)
    oewn_res = oewn_prov.extract({"lucid"})
    assert len(oewn_res.entries) == 1
    assert oewn_res.entries[0].lemma == "lucid"
    assert oewn_res.entries[0].pos == "adj"
    assert oewn_res.entries[0].senses[0].gloss == "Transparently clear and easily understood."
    assert oewn_res.entries[0].senses[0].example_sentence == "She gave a lucid explanation."
    assert "pellucid" in oewn_res.entries[0].senses[0].synonyms


# ---------------------------------------------------------------------------
# 5. End-to-End: GPT_Fam Gating, Domain Inheritance ("lobular"), Register Domains,
#    & --yomitan CLI
# ---------------------------------------------------------------------------


def test_end_to_end_gpt_fam_gating_domain_inheritance_register_domains_and_yomitan_cli(
    tmp_path: Path,
) -> None:
    parser = _build_arg_parser()
    parsed = parser.parse_args(["--ghent", "g.tsv", "--yomitan", "dict.zip"])
    assert parsed.yomitan == Path("dict.zip")
    assert parsed.kaikki is None

    ghent_path = tmp_path / "ghent.tsv"
    ghent_path.write_text(
        "\n".join(
            [
                "Word\tPrevalence",
                "lobule\t0.10",
                "lobular\t-0.15",
                "whilom\t-0.40",
                "groovy\t1.90",
                "se\t-0.50",      # non-word: gpt_fam <= 1.5 and z < 0 -> MUST be gated out!
                "fu\t-0.45",      # non-word: gpt_fam <= 1.5 and z < 0 -> MUST be gated out!
                "fleapit\t-0.20", # real rare word: gpt_fam = 2.09 -> MUST stay!
                "ephemeral\t0.65",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    b25_path = tmp_path / "b25.tsv"
    b25_path.write_text(
        "\n".join(
            [
                "Word\tGPT_Fam\tMultilex",
                "lobule\t3.2\t1.8",
                "lobular\t2.6\t1.5",
                "whilom\t2.3\t1.3",
                "groovy\t6.0\t4.2",
                "se\t1.02\t4.8",
                "fu\t1.09\t4.1",
                "fleapit\t2.09\t1.4",
                "ephemeral\t3.39\t3.1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    kaikki_records = [
        {
            "lang_code": "en",
            "word": "lobule",
            "pos": "noun",
            "senses": [{"glosses": ["A small lobe or subdivision of an organ."], "topics": ["anatomy"]}],
        },
        # "lobular" has NO direct topic/category, but gloss references "lobule"!
        {
            "lang_code": "en",
            "word": "lobular",
            "pos": "adj",
            "senses": [{"glosses": ["Of or relating to a lobule."]}],
        },
        # Archaic/obsolete word MUST be kept in catalog and tagged archaic_obsolete + is_technical=1
        {
            "lang_code": "en",
            "word": "whilom",
            "pos": "adv",
            "senses": [{"glosses": ["Formerly; at an earlier time."], "tags": ["archaic"]}],
        },
        # Slang word MUST be kept in catalog and tagged slang_informal + is_technical=1
        {
            "lang_code": "en",
            "word": "groovy",
            "pos": "adj",
            "senses": [{"glosses": ["Cool, fashionable, or exciting."], "tags": ["slang"]}],
        },
        {"lang_code": "en", "word": "se", "pos": "noun", "senses": [{"glosses": ["Noise entry."]}]},
        {"lang_code": "en", "word": "fu", "pos": "noun", "senses": [{"glosses": ["Noise entry."]}]},
        {
            "lang_code": "en",
            "word": "fleapit",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["Alternative spelling of flea pit."],
                    "alt_of": [{"word": "flea pit"}],
                    "tags": ["alt-of"],
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "flea pit",
            "pos": "noun",
            "senses": [{"glosses": ["A rundown, shabby theatre or cinema."]}],
        },
        {
            "lang_code": "en",
            "word": "ephemeral",
            "pos": "adj",
            "senses": [{"glosses": ["Lasting for a very short time."]}],
        },
    ]
    kaikki_path = tmp_path / "kaikki.jsonl"
    kaikki_path.write_text("\n".join(json.dumps(r) for r in kaikki_records) + "\n", encoding="utf-8")

    out_db = tmp_path / "catalog.sqlite"
    build_catalog(
        ghent_path,
        kaikki_path,
        out_db,
        config=PipelineConfig(pseudowords_per_band=1),
        brysbaert_2025_path=b25_path,
        use_oewn=False,
        enable_imputation=False,
        embedder=HashingEmbedder(dim=32),
        zipf_fn=lambda w: 4.0 if w in {"se", "fu", "groovy"} else 2.2,
        use_wuggy=False,
        allow_synthetic_for_tests=True,
    )

    with CatalogDB(out_db, read_only=True) as db:
        # Non-words gated out via GPT_Fam <= 1.5 and z < 0.0
        assert db.get_cards_by_lemma("se") == []
        assert db.get_cards_by_lemma("fu") == []

        # Real rare words preserved; "fleapit" has inline definition from "flea pit"
        fleapit = db.get_card("fleapit#noun#e1#c1")
        assert fleapit is not None
        assert "flea pit" in fleapit.alt_spellings
        fp_senses = db.get_senses(fleapit.card_id)
        assert fp_senses[0].parent_gloss == "Alternative spelling of flea pit."
        assert "rundown, shabby theatre" in fp_senses[0].gloss

        # Technical domain inheritance: "lobular" inherits biology_medicine from "lobule"!
        lobular = db.get_card("lobular#adj#e1#c1")
        assert lobular is not None
        assert lobular.is_technical is True
        assert "biology_medicine" in lobular.technical_domains

        # Register/era domains KEPT in catalog & flagged is_technical = True
        whilom = db.get_card("whilom#adv#e1#c1")
        assert whilom is not None
        assert whilom.is_technical is True
        assert "archaic_obsolete" in whilom.technical_domains

        groovy = db.get_card("groovy#adj#e1#c1")
        assert groovy is not None
        assert groovy.is_technical is True
        assert "slang_informal" in groovy.technical_domains

        # Everyday non-technical word remains general
        eph = db.get_card("ephemeral#adj#e1#c1")
        assert eph is not None
        assert eph.is_technical is False
        assert eph.technical_domains == ()


def test_audit_regression_proper_noun_shadows_self_redirects_and_pos_damping(
    tmp_path: Path,
) -> None:
    """Verify audit fixes:
    1. Self-redirects ('Alternative form of english') & ALL-CAPS letter-case forms
       ('Alternative letter-case form of OP', 'Alternative form of LOL') are dropped.
    2. Kaikki tracks proper_noun_lemmas ('gordon') so proper-noun shadows absent
       from lowercase SUBTLEX are excluded from extra imputation and capped in importance.
    3. POS-mismatched & Unclassified SUBTLEX words ('to' verb, 'he' intj, 'er' noun)
       do not inherit whole-word function-word or subtitle dispersion.
    4. Everyday words derived from partially-technical bases ('capricious' <- 'caprice')
       do not falsely inherit is_technical = True.
    """
    kaikki_records = [
        # Self-redirect & ALL-CAPS letter-case forms
        {
            "lang_code": "en",
            "word": "op",
            "pos": "noun",
            "senses": [{"glosses": ["Alternative letter-case form of OP."]}],
        },
        {
            "lang_code": "en",
            "word": "lol",
            "pos": "intj",
            "senses": [{"glosses": ["Alternative form of LOL."]}],
        },
        {
            "lang_code": "en",
            "word": "academe",
            "pos": "noun",
            "senses": [
                {"glosses": ["Alternative spelling of academe."]},
                {"glosses": ["The academic world or scholarly community."]},
            ],
        },
        # Proper noun shadow: 'Gordon' has pos='name' AND an obscure common noun sense
        {
            "lang_code": "en",
            "word": "Gordon",
            "pos": "name",
            "senses": [{"glosses": ["A Scottish surname and male given name."]}],
        },
        {
            "lang_code": "en",
            "word": "gordon",
            "pos": "noun",
            "senses": [{"glosses": ["A Gordon setter."]}],
        },
    ]
    kaikki_path = tmp_path / "kaikki_audit.jsonl"
    kaikki_path.write_text("\n".join(json.dumps(r) for r in kaikki_records) + "\n", encoding="utf-8")

    res = KaikkiProvider(kaikki_path).extract(
        {"op", "lol", "academe"},
        extra_lemma_filter=lambda _w: True,
    )
    by_lemma = {e.lemma: e for e in res.entries}
    assert "op" not in by_lemma
    assert "lol" not in by_lemma
    assert "academe" in by_lemma
    assert len(by_lemma["academe"].senses) == 1
    assert "academic world" in by_lemma["academe"].senses[0].gloss
    assert "gordon" in res.proper_noun_lemmas

    # Proper-noun homograph absent from lowercase SUBTLEX is capped vs normal word
    imp_gordon = compute_importance(4.4, subtlex_pos=None, pos="noun", is_proper_noun_homograph=True)
    imp_real = compute_importance(4.4, subtlex_pos=None, pos="noun", is_proper_noun_homograph=False)
    assert imp_gordon < imp_real * 0.5

    # POS-mismatched rare POS ('to' as verb) is damped far below 'to' as particle/prep
    to_info = SubtlexPosInfo(
        cd_all=3.92,
        cd_low=3.92,
        freq_all=1_156_570,
        freq_low=1_138_435,
        dom_pos="To",
        pos_freqs={"particle": 788_000, "prep": 366_834, "adv": 931},
        non_name_freq=1_155_710,
        name_share=0.0,
    )
    imp_to_prep = compute_importance(7.4, subtlex_pos=to_info, pos="prep", prevalence_z=2.07)
    imp_to_verb = compute_importance(7.4, subtlex_pos=to_info, pos="verb", prevalence_z=2.07)
    assert imp_to_prep > 0.70
    assert imp_to_verb < 0.05

    # Unclassified subtitle noise ('er' as noun) is damped cleanly
    er_info = SubtlexPosInfo(
        cd_all=2.75,
        cd_low=2.54,
        freq_all=1932,
        freq_low=836,
        dom_pos="Unclassified",
        pos_freqs={},
        non_name_freq=0,
        name_share=0.29,
    )
    imp_er_noun = compute_importance(4.2, subtlex_pos=er_info, pos="noun", prevalence_z=0.41)
    assert imp_er_noun < 0.05

    # Partially-technical base ('caprice' has general primary + musical secondary) does NOT
    # contaminate 'capricious' (z=+1.50), while purely-technical 'lobule' still tags 'lobular'.
    ghent_path = tmp_path / "ghent_inh.csv"
    ghent_path.write_text(
        "Word,Prevalence\ncaprice,1.1\ncapricious,1.5\nlobule,-0.2\nlobular,0.1\n",
        encoding="utf-8",
    )
    k_inh = tmp_path / "kaikki_inh.jsonl"
    k_inh.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "lang_code": "en",
                    "word": "caprice",
                    "pos": "noun",
                    "senses": [
                        {"glosses": ["A sudden and unaccountable change of mood or behaviour."]},
                        {"glosses": ["A lively musical composition."], "topics": ["music"]},
                    ],
                },
                {
                    "lang_code": "en",
                    "word": "capricious",
                    "pos": "adj",
                    "etymology_templates": [{"name": "suffix", "args": {"2": "caprice", "3": "ous"}}],
                    "senses": [{"glosses": ["Given to sudden and unaccountable changes of mood."]}],
                },
                {
                    "lang_code": "en",
                    "word": "lobule",
                    "pos": "noun",
                    "senses": [{"glosses": ["A small anatomical lobe."], "topics": ["anatomy"]}],
                },
                {
                    "lang_code": "en",
                    "word": "lobular",
                    "pos": "adj",
                    "senses": [{"glosses": ["Of or relating to a lobule."]}],
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_db = tmp_path / "inh.sqlite"
    build_catalog(
        ghent_path,
        k_inh,
        out_db,
        config=PipelineConfig(pseudowords_per_band=1),
        use_oewn=False,
        enable_imputation=False,
        embedder=HashingEmbedder(dim=32),
        zipf_fn=lambda _w: 2.5,
        use_wuggy=False,
        allow_synthetic_for_tests=True,
    )
    with CatalogDB(out_db, read_only=True) as db:
        capricious = db.get_card("capricious#adj#e1#c1")
        assert capricious is not None
        assert capricious.is_technical is False
        assert capricious.technical_domains == ()

        lobular = db.get_card("lobular#adj#e1#c1")
        assert lobular is not None
        assert lobular.is_technical is True
        assert "biology_medicine" in lobular.technical_domains


def test_kaikki_excludes_allcaps_acronyms_camel_brands_and_case_collision_nouns(
    tmp_path: Path,
) -> None:
    """ALL-CAPS acronyms (SCI, CC, SET), internal-caps brands/symbols (WalK, DoS, iPhone),
    and capitalized noun homographs colliding with lowercase common words (Gold, Will) are
    excluded, while Title-Case eponyms (Machiavellian, Celsius, Anglo-Saxon) and
    capitalized adjectives (Polish) are preserved."""
    records = [
        {"lang_code": "en", "word": "SCI", "pos": "noun", "senses": [{"glosses": ["Science Citation Index."]}]},
        {"lang_code": "en", "word": "CC", "pos": "noun", "senses": [{"glosses": ["Companion of the Order of Canada."]}]},
        {"lang_code": "en", "word": "DoS", "pos": "noun", "senses": [{"glosses": ["Director of Studies."]}]},
        {"lang_code": "en", "word": "iPhone", "pos": "noun", "senses": [{"glosses": ["Apple smartphone."]}]},
        {"lang_code": "en", "word": "WalK", "pos": "noun", "senses": [{"glosses": ["A histidine kinase."]}]},
        {"lang_code": "en", "word": "walk", "pos": "noun", "senses": [{"glosses": ["A journey on foot."]}]},
        {"lang_code": "en", "word": "Gold", "pos": "noun", "senses": [{"glosses": ["A member of the Goldi people."]}]},
        {"lang_code": "en", "word": "gold", "pos": "noun", "senses": [{"glosses": ["A precious yellow metal."]}]},
        {"lang_code": "en", "word": "Polish", "pos": "adj", "senses": [{"glosses": ["Of or relating to Poland."]}]},
        {"lang_code": "en", "word": "polish", "pos": "verb", "senses": [{"glosses": ["To make smooth and shiny."]}]},
        {"lang_code": "en", "word": "Celsius", "pos": "noun", "senses": [{"glosses": ["Metric temperature scale."]}]},
        {"lang_code": "en", "word": "Machiavellian", "pos": "adj", "senses": [{"glosses": ["Cunning and scheming."]}]},
        {"lang_code": "en", "word": "Anglo-Saxon", "pos": "adj", "senses": [{"glosses": ["Relating to Old English peoples."]}]},
    ]
    p = tmp_path / "case_polish.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    allowed = {"sci", "cc", "dos", "iphone", "walk", "gold", "polish", "celsius", "machiavellian", "anglo-saxon"}
    res = KaikkiProvider(p).extract(allowed)
    kept = {(e.lemma, e.pos, e.display_word) for e in res.entries}

    # Dropped acronyms, brands, and case-collision nouns
    assert not any(lem in {"sci", "cc", "dos", "iphone"} for lem, _, _ in kept)
    assert ("walk", "noun", "WalK") not in kept
    assert ("gold", "noun", "Gold") not in kept

    # Kept lowercase common words, capitalized-only eponyms, and capitalized adjectives
    assert ("walk", "noun", "walk") in kept
    assert ("gold", "noun", "gold") in kept
    assert ("polish", "verb", "polish") in kept
    assert ("polish", "adj", "Polish") in kept
    assert ("celsius", "noun", "Celsius") in kept
    assert ("machiavellian", "adj", "Machiavellian") in kept
    assert ("anglo-saxon", "adj", "Anglo-Saxon") in kept
    assert res.stats["skipped_acronym_casing"] == 5
    assert res.stats["skipped_case_collision_noun"] == 1


def test_kaikki_example_scorer_prefers_concise_modern_and_trims_paragraphs(
    tmp_path: Path,
) -> None:
    """Example extraction prefers editorial examples & modern concise quotes over
    Early Modern long-s quotes or 500-char essays, and trims single long passages."""
    long_essay = (
        "At graduation Pierre Simon Laplace faced an anguishing dilemma. "
        "His master's degree permitted him to take either the path of a secular scholar or an abbé in Paris. "
        "For months he corresponded with patrons across Normandy about stipends, patronage, and the Academy of Sciences. "
        "Ultimately he chose mathematics over the ecclesiastical life and left Caen forever."
    )
    records = [
        {
            "lang_code": "en",
            "word": "munificence",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["The quality of being very generous."],
                    "examples": [
                        {
                            "type": "quotation",
                            "ref": "1654, Anonymous",
                            "text": "Now the happy king laid the forehead of thankſgiving upon the duſt of munificence.",
                        },
                        {
                            "type": "quotation",
                            "ref": "2018, The Guardian",
                            "text": "The gallery owed its survival to the quiet munificence of local patrons.",
                        },
                        {
                            "type": "quotation",
                            "ref": "2023, Long Review",
                            "text": "A" * 350 + " munificence.",
                        },
                    ],
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "wellhead",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["The source of a spring or stream."],
                    "examples": [
                        {
                            "type": "example",
                            "text": "The valley's rivers all trace back to a single mountain wellhead.",
                        },
                        {
                            "type": "quotation",
                            "ref": "2022, Modern Novel",
                            "text": "Word " * 70 + "wellhead.",
                        },
                    ],
                }
            ],
        },
        {
            "lang_code": "en",
            "word": "abbé",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["A French Catholic clergyman or abbot."],
                    "examples": [{"type": "quotation", "ref": "1999, Biography", "text": long_essay}],
                }
            ],
        },
    ]
    p = tmp_path / "examples.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    res = KaikkiProvider(p).extract({"munificence", "wellhead", "abbé"})
    by_lemma = {e.lemma: e.senses[0].example_sentence for e in res.entries}

    # Picks modern 2018 concise quote instead of 1654 long-s quote or 360-char 2023 quote
    assert by_lemma["munificence"] == "The gallery owed its survival to the quiet munificence of local patrons."
    # Preserves crisp editorial example even though a newer 2022 long quotation is last
    assert by_lemma["wellhead"] == "The valley's rivers all trace back to a single mountain wellhead."
    # Trims 400-char paragraph cleanly to the grammatical sentence containing "abbé"
    abbe_ex = by_lemma["abbé"]
    assert abbe_ex is not None and len(abbe_ex) <= 240 and "abbé" in abbe_ex


def test_compute_importance_damps_uppercase_tokens_and_rare_zipf_anomalies() -> None:
    """Partially-capitalized tokens (ac, sp, sen) and rare foreign/brand Zipf outliers
    (lumia, ibn, bapu) rank below honest rare literary English words; Title-Case eponyms
    (Celsius) are exempt from uppercase damping."""
    ac_pos = SubtlexPosInfo(
        cd_low=0.78, cd_all=1.9, freq_low=6, freq_all=110, dom_pos="Noun", name_share=0.0,
        non_name_freq=73, pos_freqs={"noun": 73},
    )
    sp_pos = SubtlexPosInfo(
        cd_low=0.85, cd_all=1.7, freq_low=9, freq_all=67, dom_pos="Noun", name_share=0.0,
        non_name_freq=49, pos_freqs={"noun": 49},
    )
    celsius_pos = SubtlexPosInfo(
        cd_low=0.30, cd_all=1.5, freq_low=2, freq_all=45, dom_pos="Noun", name_share=0.0,
        non_name_freq=45, pos_freqs={"noun": 45},
    )
    pusillanimous_pos = SubtlexPosInfo(
        cd_low=0.48, cd_all=0.48, freq_low=2, freq_all=2, dom_pos="Adjective", name_share=0.0,
        non_name_freq=2, pos_freqs={"adj": 2},
    )

    imp_pusillanimous = compute_importance(
        1.78, alpha=0.7, multilex_zipf=1.78, subtlex_pos=pusillanimous_pos,
        pos="adj", prevalence_z=-0.03, in_oewn=True,
    )
    imp_abnegation = compute_importance(
        2.20, alpha=0.7, multilex_zipf=2.25, subtlex_pos=None,
        pos="noun", prevalence_z=-0.08, in_oewn=True,
    )
    imp_lumia = compute_importance(
        2.88, alpha=0.7, subtlex_pos=None, pos="noun", prevalence_z=-0.43, in_oewn=False,
    )
    imp_ibn = compute_importance(
        3.47, alpha=0.7, subtlex_pos=None, pos="noun", prevalence_z=-0.59, in_oewn=False,
    )
    imp_ac = compute_importance(
        4.25, alpha=0.7, multilex_zipf=3.69, subtlex_pos=ac_pos,
        pos="noun", prevalence_z=-0.33, in_oewn=True,
    )
    imp_sp = compute_importance(
        4.03, alpha=0.7, multilex_zipf=3.25, subtlex_pos=sp_pos,
        pos="noun", prevalence_z=-0.31, in_oewn=False,
    )
    imp_celsius_cap = compute_importance(
        3.6, alpha=0.7, subtlex_pos=celsius_pos, pos="noun",
        prevalence_z=1.9, is_capitalized_display=True,
    )
    imp_celsius_lower = compute_importance(
        3.6, alpha=0.7, subtlex_pos=celsius_pos, pos="noun",
        prevalence_z=1.9, is_capitalized_display=False,
    )

    assert imp_lumia < imp_pusillanimous
    assert imp_ibn < imp_pusillanimous
    assert imp_ac < imp_abnegation
    assert imp_sp < imp_abnegation
    assert imp_celsius_cap > imp_celsius_lower


def test_register_domains_route_localized_regional_tags_without_catching_us_uk() -> None:
    """Sub-national/localized regional tags (india, yorkshire) route to slang_informal
    while broad standard varieties (us, uk, australian) stay general."""
    from verbadiei.domains import classify_register_domains

    assert "slang_informal" in classify_register_domains([["india", "north"]])
    assert "slang_informal" in classify_register_domains([["yorkshire", "east-midlands"]])
    assert classify_register_domains([["us"]]) == ()
    assert classify_register_domains([["uk", "australian"]]) == ()
