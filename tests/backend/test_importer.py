"""Thorough unit tests for Book/PDF/EPUB/TXT & Wiktionary Domain importer (SPEC.md §6.3)."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import pytest

from verbadiei.db.catalog_schema import CardRecord, CatalogDB
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.db.user_schema import UserDB
from verbadiei.services.importer import (
    ImportService,
    extract_text_from_epub,
    extract_text_from_pdf,
    extract_text_from_txt,
)


@pytest.fixture(scope="module")
def seeded_catalog_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("importer_catalog") / "catalog.sqlite"
    build_seed_catalog(path)
    return path


def _p_know_from_prevalence(cards: Sequence[CardRecord]) -> dict[str, float]:
    """Realistic monotonic P(know) curve: common words ~0.95, rare words ~0.10."""
    return {
        c.card_id: max(0.08, min(0.95, 0.50 + 0.25 * c.prevalence_z))
        for c in cards
    }


def _build_pdf_bytes(pages: Sequence[str]) -> bytes:
    """Create a real multi-page PDF document in memory with PyMuPDF."""
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
        return doc.tobytes()
    finally:
        doc.close()


def _build_epub_bytes(
    chapters: Sequence[tuple[str, str]],
    *,
    include_opf: bool = True,
) -> bytes:
    """Create a valid EPUB archive in memory with container.xml, OPF spine, and XHTML."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip")
        if include_opf:
            zf.writestr(
                "META-INF/container.xml",
                """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>""",
            )
            manifest_items = "\n".join(
                f'    <item id="ch{i}" href="{href}" media-type="application/xhtml+xml"/>'
                for i, (href, _) in enumerate(chapters)
            )
            spine_refs = "\n".join(
                f'    <itemref idref="ch{i}"/>' for i in range(len(chapters))
            )
            zf.writestr(
                "OEBPS/content.opf",
                f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <manifest>
{manifest_items}
  </manifest>
  <spine>
{spine_refs}
  </spine>
</package>""",
            )
        for href, html in chapters:
            zf.writestr(f"OEBPS/{href}", html)
    return buf.getvalue()


class TestPDFExtractionAndRanking:
    def test_multipage_pdf_hyphen_linebreak_lemmatization_and_coverage(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        page1 = (
            "The appellate court examined several estoppel rulings and con-\n"
            "tumacious arguments from the witness. Diagnoses and hypotheses "
            "were carefully evaluated across the long record of the case.\n"
            "The judges repeated estoppel and estoppel again in the summary."
        )
        page2 = (
            "In a second chapter, the author discussed palimp-\n"
            "sest manuscripts alongside ekphrasis and chiaroscuro lighting. "
            "Multiple diagnoses confirmed the subtle findings."
        )
        pdf_bytes = _build_pdf_bytes([page1, page2])

        extracted = extract_text_from_pdf(pdf_bytes)
        assert "contumacious" in extracted.lower()
        assert "palimpsest" in extracted.lower()

        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            svc = ImportService(cat, user)
            preview = svc.preview_document(
                "treatise.pdf",
                pdf_bytes,
                p_know_fn=_p_know_from_prevalence,
                ranking="frequency",
            )
            assert preview.source_type == "pdf"
            assert preview.total_running_words > 40
            lemmas = {c.lemma: c for c in preview.candidates}
            assert "contumacious" in lemmas
            assert "palimpsest" in lemmas
            assert "estoppel" in lemmas
            assert "diagnosis" in lemmas  # lemmatized from "Diagnoses"
            assert "hypothesis" in lemmas  # lemmatized from "hypotheses"
            assert lemmas["estoppel"].count_in_text == 3
            assert lemmas["diagnosis"].count_in_text == 2

            # Coverage curve starts at current_coverage and rises monotonically
            assert preview.coverage_curve[0].word_count == 0
            assert preview.coverage_curve[0].coverage == pytest.approx(preview.current_coverage)
            covs = [pt.coverage for pt in preview.coverage_curve]
            assert covs == sorted(covs)
            assert preview.projected_coverage >= preview.current_coverage

            # target_coverage works identically as 0..1 float and 0..100 percentage
            mid_target = round((preview.current_coverage + preview.projected_coverage) / 2.0, 4)
            by_float = svc.preview_document(
                "treatise.pdf",
                pdf_bytes,
                p_know_fn=_p_know_from_prevalence,
                target_coverage=mid_target,
            )
            by_pct = svc.preview_document(
                "treatise.pdf",
                pdf_bytes,
                p_know_fn=_p_know_from_prevalence,
                target_coverage=mid_target * 100.0,
            )
            assert by_float.candidates == by_pct.candidates
            assert 0 < len(by_float.candidates) < preview.unique_unknown_count
            assert by_float.projected_coverage >= mid_target - 1e-3

            # max_words caps target_coverage selection
            capped = svc.preview_document(
                "treatise.pdf",
                pdf_bytes,
                p_know_fn=_p_know_from_prevalence,
                target_coverage=0.999,
                max_words=2,
            )
            assert len(capped.candidates) == 2

    def test_frequency_vs_keyness_ranking_differs(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        # Compare a common high-zipf catalog word repeated many times ("water", zipf=6.45)
        # against a rare low-zipf domain word repeated fewer times ("usufruct").
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            # Force equal P(know)=0.50 so ranking purely reflects frequency vs keyness
            equal_p_know = lambda cards: {c.card_id: 0.50 for c in cards}

            text = (
                "The report mentions water water water water water water water water "
                "and also examines usufruct and usufruct in this legal review."
            )
            pdf_bytes = _build_pdf_bytes([text])

            svc = ImportService(cat, user)
            freq_prev = svc.preview_document(
                "compare.pdf",
                pdf_bytes,
                p_know_fn=equal_p_know,
                ranking="frequency",
            )
            key_prev = svc.preview_document(
                "compare.pdf",
                pdf_bytes,
                p_know_fn=equal_p_know,
                ranking="keyness",
            )
            assert freq_prev.candidates[0].lemma == "water"
            assert key_prev.candidates[0].lemma == "usufruct"
            assert key_prev.candidates[0].keyness > key_prev.candidates[1].keyness

    def test_corrupted_pdf_raises_value_error(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError):
            extract_text_from_pdf(b"not a real pdf at all")
        with pytest.raises(ValueError):
            extract_text_from_pdf(b"")


class TestEPUBExtraction:
    def test_valid_epub_spine_order_and_skips_head_style_script(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        # Deliberately put z_intro.xhtml BEFORE a_epilogue.xhtml in spine
        # and embed catalog words inside <head>, <style>, and <script> that MUST be skipped!
        ch_first = (
            "z_intro.xhtml",
            """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head>
    <title>usufruct should be skipped</title>
    <style>body { /* estoppel should be skipped */ color: black; }</style>
  </head>
  <body>
    <script>var ignored = "contumacious";</script>
    <h1>Chapter One</h1>
    <p>An ancient palimpsest revealed ekphrasis in fine detail.</p>
  </body>
</html>""",
        )
        ch_second = (
            "a_epilogue.xhtml",
            """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <body>
    <p>Light and shadow formed chiaroscuro over the palimpsest.</p>
  </body>
</html>""",
        )
        epub_bytes = _build_epub_bytes([ch_first, ch_second], include_opf=True)
        extracted = extract_text_from_epub(epub_bytes)

        # Spine order preserved: Chapter One appears before chiaroscuro
        assert extracted.index("Chapter One") < extracted.index("chiaroscuro")
        # Skipped tags never leak into visible text
        assert "usufruct" not in extracted
        assert "estoppel" not in extracted
        assert "contumacious" not in extracted

        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            svc = ImportService(cat, user)
            preview = svc.preview_document(
                "novel.epub",
                epub_bytes,
                p_know_fn=_p_know_from_prevalence,
            )
            assert preview.source_type == "epub"
            lemmas = {c.lemma: c for c in preview.candidates}
            assert {"palimpsest", "ekphrasis", "chiaroscuro"}.issubset(lemmas.keys())
            assert "usufruct" not in lemmas
            assert "estoppel" not in lemmas
            assert "contumacious" not in lemmas
            assert lemmas["palimpsest"].count_in_text == 2

    def test_invalid_epub_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            extract_text_from_epub(b"not-a-zip")

        # Valid zip with no XHTML/HTML files
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("readme.txt", "no html here")
        with pytest.raises(ValueError):
            extract_text_from_epub(buf.getvalue())


class TestTXTProperNounsExclusionsAndLifecycle:
    def test_txt_encodings_and_proper_noun_exclusion(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        # UTF-8 with BOM
        bom_bytes = "\ufeffEstoppel and usufruct.".encode("utf-8")
        assert extract_text_from_txt(bom_bytes).startswith("Estoppel")

        # Latin-1 / cp1252 fallback (café with 0xe9)
        latin_bytes = b"Caf\xe9 discussion of chiaroscuro."
        decoded = extract_text_from_txt(latin_bytes)
        assert "chiaroscuro" in decoded

        # Proper nouns mid-sentence (Gatsby, Carraway, Westegg) should be excluded
        # from running word counts while real catalog words (even sentence-initial) stay.
        text_with_names = (
            "In Westegg, Gatsby and Carraway discussed estoppel and quasi-estoppel. "
            "Estoppel remained central to Carraway's review while Gatsby watched."
        )
        text_without_names = (
            "In town, he and she discussed estoppel and quasi-estoppel. "
            "Estoppel remained central to his review while he watched."
        )
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            svc = ImportService(cat, user)
            p_names = svc.preview_document(
                "names.txt",
                text_with_names.encode("utf-8"),
                p_know_fn=_p_know_from_prevalence,
            )
            p_plain = svc.preview_document(
                "plain.txt",
                text_without_names.encode("utf-8"),
                p_know_fn=_p_know_from_prevalence,
            )
            # 5 mid-sentence proper noun occurrences (Westegg, Gatsby x2, Carraway, Carraway's) dropped
            assert p_names.total_running_words < p_plain.total_running_words
            lemmas = {c.lemma: c for c in p_names.candidates}
            # estoppel appears directly twice + once inside "quasi-estoppel" = 3
            assert lemmas["estoppel"].count_in_text == 3

    def test_excludes_studied_and_placement_known_cards_and_commit_clear(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        text = "The notes discussed estoppel, usufruct, and contumacious conduct."
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            # Mark estoppel as placement_known and usufruct as studied
            user.append_review("estoppel#noun#e1#c1", "good", 900, "placement")
            user.append_review("usufruct#noun#e1#c1", "again", 1500, "study")

            svc = ImportService(cat, user)
            preview = svc.preview_document(
                "notes.txt",
                text.encode("utf-8"),
                p_know_fn=_p_know_from_prevalence,
            )
            candidate_lemmas = {c.lemma for c in preview.candidates}
            assert "estoppel" not in candidate_lemmas
            assert "usufruct" not in candidate_lemmas
            assert "contumacious" in candidate_lemmas

            # Commit to staged queue and clear
            items = [(c.card_id, c.score) for c in preview.candidates]
            commit = svc.commit_import("Notes", "txt", items)
            assert commit.queued_count == len(items)
            assert len(user.get_staged_queue(status="queued", source_id=commit.source_id)) == len(items)

            removed = svc.clear_source(commit.source_id)
            assert removed == len(items)
            assert svc.list_sources() == []

    def test_topic_preview_and_validation_errors(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        with (
            CatalogDB(seeded_catalog_path, read_only=True) as cat,
            UserDB(tmp_path / "user.sqlite") as user,
        ):
            svc = ImportService(cat, user)
            preview = svc.preview_topic("philosophy", p_know_fn=_p_know_from_prevalence, max_words=3)
            assert preview.source_type == "topic"
            assert len(preview.candidates) <= 3
            assert preview.unique_unknown_count >= len(preview.candidates)

            with pytest.raises(ValueError):
                svc.preview_document("file.docx", b"abc", p_know_fn=_p_know_from_prevalence)
            with pytest.raises(ValueError):
                svc.preview_document(
                    "file.txt",
                    b"hello world",
                    p_know_fn=_p_know_from_prevalence,
                    ranking="bogus",  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError):
                svc.preview_document(
                    "file.txt",
                    b"hello world",
                    p_know_fn=_p_know_from_prevalence,
                    target_coverage=150.0,
                )


class TestSpacyNERAndPOSDisambiguation:
    def _build_disambig_catalog(self, path: Path) -> None:
        import sqlite3
        from verbadiei.db.catalog_schema import init_catalog_schema

        conn = sqlite3.connect(str(path))
        init_catalog_schema(conn)
        cards = [
            ("baker#noun#e1#c1", "baker", "noun", 1, 1, 1.8, 4.5, 0.6),
            ("smith#noun#e1#c1", "smith", "noun", 1, 1, 1.6, 4.3, 0.55),
            ("leave#verb#e1#c1", "leave", "verb", 1, 1, 2.2, 5.8, 0.9),
            ("left#adj#e1#c1", "left", "adj", 1, 1, 2.1, 5.5, 0.85),
            ("rise#verb#e1#c1", "rise", "verb", 1, 1, 2.0, 5.2, 0.8),
            ("rose#noun#e1#c1", "rose", "noun", 1, 1, 1.9, 5.0, 0.75),
            ("abandon#verb#e1#c1", "abandon", "verb", 1, 1, 1.5, 4.6, 0.7),
            ("abandoned#adj#e1#c1", "abandoned", "adj", 1, 1, 1.4, 4.4, 0.65),
            ("estoppel#noun#e1#c1", "estoppel", "noun", 1, 1, -0.64, 2.1, 0.25),
        ]
        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            cards,
        )
        for cid, lem, _, _, _, _, _, _ in cards:
            conn.execute(
                "INSERT INTO senses (sense_id, card_id, sense_order, gloss) VALUES (?, ?, 1, ?)",
                (f"{cid}#s1", cid, f"Gloss for {lem}."),
            )
        conn.executemany(
            "INSERT INTO inflections (form, lemma) VALUES (?, ?)",
            [
                ("left", "leave"),
                ("left", "left"),
                ("rose", "rise"),
                ("rose", "rose"),
                ("abandoned", "abandon"),
                ("abandoned", "abandoned"),
                ("bakers", "baker"),
                ("smiths", "smith"),
            ],
        )
        conn.commit()
        conn.close()

    def test_proper_nouns_after_titles_excluded_even_when_common_lemmas(
        self, tmp_path: Path
    ) -> None:
        cat_path = tmp_path / "ner_cat.sqlite"
        self._build_disambig_catalog(cat_path)
        text = (
            "Dr. Smith met Mr. Baker in the courtroom. "
            "Dr. Smith and Mr. Baker argued about estoppel while Prof. Baker listened."
        )
        with CatalogDB(cat_path, read_only=True) as cat, UserDB(tmp_path / "user.sqlite") as user:
            svc = ImportService(cat, user)
            preview = svc.preview_document(
                "titles.txt",
                text.encode("utf-8"),
                p_know_fn=_p_know_from_prevalence,
            )
            found = {c.lemma for c in preview.candidates}
            assert "estoppel" in found
            assert "smith" not in found
            assert "baker" not in found

    def test_pos_disambiguation_for_left_rose_and_abandoned(
        self, tmp_path: Path
    ) -> None:
        cat_path = tmp_path / "pos_cat.sqlite"
        self._build_disambig_catalog(cat_path)

        with CatalogDB(cat_path, read_only=True) as cat, UserDB(tmp_path / "user.sqlite") as user:
            svc = ImportService(cat, user)

            # Verb "left" -> leave; Adj "left" -> left
            prev_leave = svc.preview_document(
                "leave.txt",
                b"He left his umbrella on the train and left the station.",
                p_know_fn=_p_know_from_prevalence,
            )
            leave_lemmas = {c.lemma: c.count_in_text for c in prev_leave.candidates}
            assert leave_lemmas.get("leave", 0) >= 2
            assert "left" not in leave_lemmas

            prev_left_adj = svc.preview_document(
                "left_adj.txt",
                b"The left side of the left road was flooded.",
                p_know_fn=_p_know_from_prevalence,
            )
            left_lemmas = {c.lemma: c.count_in_text for c in prev_left_adj.candidates}
            assert left_lemmas.get("left", 0) >= 2
            assert "leave" not in left_lemmas

            # Verb "rose" -> rise; Noun "rose" -> rose
            prev_rise = svc.preview_document(
                "rise.txt",
                b"The morning sun rose high as the tide rose swiftly.",
                p_know_fn=_p_know_from_prevalence,
            )
            rise_lemmas = {c.lemma: c.count_in_text for c in prev_rise.candidates}
            assert rise_lemmas.get("rise", 0) >= 2
            assert "rose" not in rise_lemmas

            prev_rose = svc.preview_document(
                "rose.txt",
                b"A red rose bloomed beside the white rose.",
                p_know_fn=_p_know_from_prevalence,
            )
            rose_lemmas = {c.lemma: c.count_in_text for c in prev_rose.candidates}
            assert rose_lemmas.get("rose", 0) >= 2
            assert "rise" not in rose_lemmas

            # Verb "abandoned" -> abandon
            prev_abandon = svc.preview_document(
                "abandon.txt",
                b"They abandoned the old ship in the harbor.",
                p_know_fn=_p_know_from_prevalence,
            )
            ab_lemmas = {c.lemma: c.count_in_text for c in prev_abandon.candidates}
            assert ab_lemmas.get("abandon", 0) >= 1

    def test_fallback_scanner_preserves_sentence_state_after_abbreviations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from verbadiei.services import importer as importer_mod

        cat_path = tmp_path / "fb_cat.sqlite"
        self._build_disambig_catalog(cat_path)
        monkeypatch.setattr(importer_mod, "_get_spacy_nlp", lambda: None)

        text = "Dr. Smith and Mr. Baker discussed estoppel near U.S. courts."
        with CatalogDB(cat_path, read_only=True) as cat, UserDB(tmp_path / "user.sqlite") as user:
            svc = ImportService(cat, user)
            preview = svc.preview_document(
                "fallback.txt",
                text.encode("utf-8"),
                p_know_fn=_p_know_from_prevalence,
            )
            found = {c.lemma for c in preview.candidates}
            assert "estoppel" in found
            assert "smith" not in found
            assert "baker" not in found
