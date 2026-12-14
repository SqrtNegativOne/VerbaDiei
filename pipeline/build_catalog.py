"""End-to-end offline catalog builder writing ``catalog.sqlite`` (SPEC.md §3.5).

Usage:
    uv run python -m pipeline.build_catalog \\
        --ghent data/raw/English_Word_Prevalences.xlsx \\
        --kaikki data/raw/kaikki.org-dictionary-English.jsonl.gz \\
        --output data/catalog.sqlite
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sqlite3
import sys
import time

from pipeline.calibration import (
    build_calibration_features,
    calibrate_prevalence_for_extra_lemmas,
    should_admit_extra_lemma,
)
from pipeline.clustering import (
    Embedder,
    SentenceTransformerEmbedder,
    build_neighbor_graph,
    cluster_entries,
)
from pipeline.config import (
    GHENT_PREVALENCE_URL,
    KAIKKI_ENGLISH_JSONL_URL,
    PipelineConfig,
)
from pipeline.sources import (
    OEWNLexicon,
    compute_importance,
    generate_pseudowords,
    get_zipf_scores,
    load_brysbaert_2025_familiarity,
    load_brysbaert_concreteness,
    load_brysbaert_l2_prevalence,
    load_ghent_prevalence,
    load_oewn_lexicon,
    load_subtlex_cd,
    stream_kaikki_jsonl,
)
from verbadiei.db.catalog_schema import init_catalog_schema
from verbadiei.domains import classify_technical_domains, is_card_technical


def _make_zipf_lookup(zipf_fn: Callable[[str], float] | None) -> Callable[[str], float]:
    if zipf_fn is not None:
        return lambda w: float(zipf_fn(w))
    try:
        import wordfreq  # type: ignore[import-not-found]

        return lambda w: float(wordfreq.zipf_frequency(w, "en"))
    except ImportError:
        return lambda _w: 0.0


def build_catalog(
    ghent_path: str | Path,
    kaikki_path: str | Path,
    output_db_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    brysbaert_2025_path: str | Path | None = None,
    brysbaert_l2_path: str | Path | None = None,
    subtlex_path: str | Path | None = None,
    concreteness_path: str | Path | None = None,
    ecp_nonwords_path: str | Path | None = None,
    use_oewn: bool = True,
    enable_imputation: bool = True,
    embedder: Embedder | None = None,
    zipf_fn: Callable[[str], float] | None = None,
    use_wuggy: bool = True,
    allow_synthetic_for_tests: bool = False,
    overwrite: bool = True,
    verbose: bool = False,
) -> dict[str, int]:
    """Run all offline pipeline stages and write a ready-to-use ``catalog.sqlite``.

    Returns a dictionary of row counts written per table plus imputation/domain stats.
    """
    cfg = config if config is not None else PipelineConfig()
    out_path = Path(output_db_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output catalog already exists (pass overwrite=True): {out_path}"
        )

    def _log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    t_total = time.perf_counter()

    # Step 1: Load Ghent prevalence norms & optional complementary datasets + OEWN
    t0 = time.perf_counter()
    all_ghent_prevalence = load_ghent_prevalence(ghent_path, z_min=float("-inf"))
    prevalence_map = {
        w: z for w, z in all_ghent_prevalence.items() if z > cfg.z_min
    }
    excluded_ghent_lemmas = set(all_ghent_prevalence.keys()) - set(prevalence_map.keys())
    if not prevalence_map:
        raise ValueError(
            f"No lemmas passed z > {cfg.z_min} in Ghent file: {ghent_path}"
        )

    brysbaert_2025 = (
        load_brysbaert_2025_familiarity(brysbaert_2025_path)
        if brysbaert_2025_path is not None
        else None
    )
    brysbaert_l2 = (
        load_brysbaert_l2_prevalence(brysbaert_l2_path)
        if brysbaert_l2_path is not None
        else None
    )
    subtlex_cd = (
        load_subtlex_cd(subtlex_path)
        if subtlex_path is not None
        else None
    )
    concreteness = (
        load_brysbaert_concreteness(concreteness_path)
        if concreteness_path is not None
        else None
    )
    oewn = load_oewn_lexicon() if use_oewn else OEWNLexicon()

    _log(
        f"[1/5] Ghent loaded: {len(prevalence_map)} lemmas "
        f"(excluded <= z_min: {len(excluded_ghent_lemmas)}), "
        f"brysbaert2025={len(brysbaert_2025) if brysbaert_2025 else 0}, "
        f"l2={len(brysbaert_l2) if brysbaert_l2 else 0}, "
        f"subtlex={len(subtlex_cd) if subtlex_cd else 0}, "
        f"concreteness={len(concreteness) if concreteness else 0}, "
        f"oewn_derivs={len(oewn.derivations)}, oewn_synsets={len(oewn.synset_neighbors)} "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Step 2: Stream Kaikki English JSONL for entries, filters, alt spellings & inflections
    t0 = time.perf_counter()
    zipf_lookup = _make_zipf_lookup(zipf_fn)
    extra_filter: Callable[[str], bool] | None = None
    if enable_imputation:
        zipf_cache: dict[str, float] = {}

        def _extra_filter(lem: str) -> bool:
            if brysbaert_2025 is not None:
                entry = brysbaert_2025.get(lem)
                if entry is not None and entry[0] <= 2.0:
                    return False
            z = zipf_cache.get(lem)
            if z is None:
                z = zipf_lookup(lem)
                zipf_cache[lem] = z
            return should_admit_extra_lemma(
                lem,
                wordfreq_zipf=z,
                brysbaert_2025=brysbaert_2025,
            )

        extra_filter = _extra_filter

    extracted = stream_kaikki_jsonl(
        kaikki_path,
        prevalence_map.keys(),
        prevalence_map=prevalence_map,
        oewn_derivations=oewn.derivations if use_oewn else None,
        extra_lemma_filter=extra_filter,
        excluded_extra_lemmas=excluded_ghent_lemmas,
    )
    kept_lemmas = sorted({entry.lemma for entry in extracted.entries})
    zipf_map = get_zipf_scores(kept_lemmas, zipf_fn=zipf_lookup)
    _log(
        f"[2/5] Kaikki streamed: {len(extracted.entries)} entries, "
        f"{len(kept_lemmas)} lemmas ({len(extracted.extra_lemmas)} Kaikki-only candidates), "
        f"{len(extracted.inflections)} inflections, "
        f"{len(extracted.alt_spellings)} alt-spelling targets "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Step 3a: Embed all top-level glosses once; build 3-stage sense clusters
    t0 = time.perf_counter()
    active_embedder: Embedder = (
        embedder
        if embedder is not None
        else SentenceTransformerEmbedder(
            model_name=cfg.embedding_model,
            device=cfg.device,
            batch_size=cfg.embedding_batch_size,
        )
    )
    cards, card_embeddings = cluster_entries(extracted.entries, active_embedder, cfg)
    t_cluster = time.perf_counter() - t0
    _log(f"[3a/5] Embeddings + sense clustering: {len(cards)} cards ({t_cluster:.1f}s)")

    # Step 3b: Ghent-calibrated prevalence imputation for clean Kaikki-only lemmas
    full_prevalence_map = dict(prevalence_map)
    imputed_lemmas: set[str] = set()
    if enable_imputation and extracted.extra_lemmas:
        t_cal = time.perf_counter()
        lemma_features = build_calibration_features(
            extracted.entries,
            cards,
            card_embeddings,
            zipf_map=zipf_map,
            ghent_prevalence=prevalence_map,
            brysbaert_2025=brysbaert_2025,
            subtlex_cd=subtlex_cd,
            oewn_derivations=oewn.derivations if use_oewn else None,
        )
        cal_res = calibrate_prevalence_for_extra_lemmas(
            lemma_features,
            prevalence_map,
            extracted.extra_lemmas,
        )
        full_prevalence_map.update(cal_res.imputed_prevalence)
        imputed_lemmas = set(cal_res.imputed_prevalence.keys())
        m = cal_res.cv_metrics
        _log(
            f"[3b/5] Prevalence calibration ({m.backend}): "
            f"n_train={m.n_train}, n_imputed={m.n_imputed}, "
            f"R2={m.r2:.4f}, MAE={m.mae:.4f}, RMSE={m.rmse:.4f}, "
            f"Spearman={m.spearman_rho:.4f}, TailMAE(z<0.5)={m.tail_mae:.4f} "
            f"({time.perf_counter()-t_cal:.1f}s)"
        )

    # Step 3c: Build chunked neighbor graph + Wiktionary & OEWN synset hard edges
    t0 = time.perf_counter()
    neighbors = build_neighbor_graph(
        cards,
        card_embeddings,
        cfg,
        oewn_synsets=oewn.synset_neighbors if use_oewn else None,
        oewn_synsets_by_pos=oewn.synset_neighbors_by_pos if use_oewn else None,
    )
    t_neighbors = time.perf_counter() - t0
    _log(f"[3c/5] Neighbor graph built: {len(neighbors)} edges ({t_neighbors:.1f}s) [GPU_STAGE_DONE]")

    # Step 4: Generate or load filtered pseudoword lures across prevalence bands
    t0 = time.perf_counter()
    lemma_prev_pairs = [
        (lemma, full_prevalence_map[lemma])
        for lemma in kept_lemmas
        if lemma in full_prevalence_map
    ]
    real_words = (
        set(all_ghent_prevalence.keys())
        | set(kept_lemmas)
        | set(extracted.inflections.keys())
    )
    pseudowords = generate_pseudowords(
        lemma_prev_pairs,
        real_words,
        cfg,
        ecp_nonwords_path=ecp_nonwords_path,
        use_wuggy=use_wuggy,
        allow_synthetic_for_tests=allow_synthetic_for_tests,
    )
    _log(
        f"[4/5] Pseudowords ready: {len(pseudowords)} lures "
        f"(source={'ecp' if ecp_nonwords_path else ('wuggy' if use_wuggy else 'synthetic')}) "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Step 5: Write and index catalog.sqlite atomically using locked runtime schema
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    card_rows: list[tuple] = []
    domain_counts: dict[str, int] = {}
    technical_cards = 0
    imputed_cards = 0

    for c in cards:
        prev_z = round(full_prevalence_map[c.lemma], 4)
        zipf_val = round(zipf_map.get(c.lemma, 0.0), 4)
        cd_val = subtlex_cd.get(c.lemma) if subtlex_cd else None
        l2_val = brysbaert_l2.get(c.lemma) if brysbaert_l2 else None
        conc_val = concreteness.get(c.lemma) if concreteness else None
        ml_val = (
            brysbaert_2025[c.lemma][1]
            if (brysbaert_2025 is not None and c.lemma in brysbaert_2025)
            else None
        )
        importance = compute_importance(
            zipf_val,
            alpha=cfg.importance_alpha,
            subtlex_cd=cd_val,
            multilex_zipf=ml_val,
        )
        domains = classify_technical_domains(c.topics, c.categories)
        is_tech = is_card_technical(
            prevalence_z=prev_z,
            domains=domains,
            subtlex_cd=cd_val,
            all_senses_tagged=c.all_senses_domain_tagged,
        )
        is_imp = c.lemma in imputed_lemmas
        if is_tech:
            technical_cards += 1
            for d_id in domains:
                domain_counts[d_id] = domain_counts.get(d_id, 0) + 1
        if is_imp:
            imputed_cards += 1

        card_rows.append(
            (
                c.card_id,
                c.lemma,
                c.display_word or c.lemma,
                c.pos,
                c.etymology_num,
                c.cluster_idx,
                prev_z,
                zipf_val,
                importance,
                c.ipa,
                c.unlock_after_card_id,
                1 if is_imp else 0,
                1 if is_tech else 0,
                json.dumps(list(domains)),
                round(cd_val, 4) if cd_val is not None else None,
                round(l2_val, 4) if l2_val is not None else None,
                round(conc_val, 4) if conc_val is not None else None,
                json.dumps(list(c.notable_forms[:4])),
                json.dumps(list(extracted.alt_spellings.get(c.lemma, ())[:4])),
            )
        )

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        init_catalog_schema(conn)

        with conn:
            conn.executemany(
                """
                INSERT INTO cards (
                    card_id, lemma, display_word, pos, etymology_num, cluster_idx,
                    prevalence_z, zipf, importance, ipa, unlock_after_card_id,
                    is_imputed, is_technical, technical_domains_json,
                    subtlex_cd, l2_prevalence, concreteness,
                    notable_forms_json, alt_spellings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                card_rows,
            )

            sense_rows = [
                (
                    s.sense_id,
                    c.card_id,
                    s.sense_order,
                    s.parent_gloss,
                    s.gloss,
                    s.example_sentence,
                    json.dumps(list(s.tags)),
                )
                for c in cards
                for s in c.senses
            ]
            conn.executemany(
                """
                INSERT INTO senses (
                    sense_id, card_id, sense_order, parent_gloss,
                    gloss, example_sentence, tags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                sense_rows,
            )

            topic_rows = [
                (c.card_id, topic)
                for c in cards
                for topic in c.topics
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO card_topics (card_id, topic) VALUES (?, ?)",
                topic_rows,
            )

            neighbor_rows = [
                (
                    e.card_id,
                    e.neighbor_card_id,
                    e.similarity,
                    1 if e.is_wiktionary_syn else 0,
                )
                for e in neighbors
            ]
            conn.executemany(
                """
                INSERT OR IGNORE INTO neighbors (
                    card_id, neighbor_card_id, similarity, is_wiktionary_syn
                ) VALUES (?, ?, ?, ?)
                """,
                neighbor_rows,
            )

            # Only retain inflections pointing to lemmas that actually survived into cards
            kept_lemma_set = set(kept_lemmas)
            inflection_rows = [
                (form, lemma)
                for form, targets in sorted(extracted.inflections.items())
                for lemma in sorted(targets)
                if lemma in kept_lemma_set
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO inflections (form, lemma) VALUES (?, ?)",
                inflection_rows,
            )

            pseudoword_rows = [
                (
                    p.lure_id,
                    p.word,
                    p.source_lemma,
                    p.prevalence_z,
                    p.false_alarm_rate,
                )
                for p in pseudowords
            ]
            conn.executemany(
                """
                INSERT OR IGNORE INTO pseudowords (
                    lure_id, word, source_lemma, prevalence_z, false_alarm_rate
                ) VALUES (?, ?, ?, ?, ?)
                """,
                pseudoword_rows,
            )

        conn.execute("ANALYZE;")
    finally:
        conn.close()

    if out_path.exists():
        out_path.unlink()
    tmp_path.replace(out_path)

    _log(
        f"[5/5] SQLite written & indexed in {time.perf_counter()-t0:.1f}s "
        f"(total {time.perf_counter()-t_total:.1f}s) | "
        f"cards={len(cards)}, imputed={imputed_cards}, technical={technical_cards}, "
        f"domains={json.dumps(dict(sorted(domain_counts.items())))}, "
        f"pseudowords={len(pseudoword_rows)}"
    )

    return {
        "cards": len(cards),
        "senses": len(sense_rows),
        "card_topics": len(topic_rows),
        "neighbors": len(neighbor_rows),
        "inflections": len(inflection_rows),
        "pseudowords": len(pseudoword_rows),
        "imputed_cards": imputed_cards,
        "technical_cards": technical_cards,
    }


def download_sources(dest_dir: str | Path) -> dict[str, Path]:
    """Download official Ghent prevalence and Kaikki English JSONL datasets."""
    import httpx

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "ghent": (GHENT_PREVALENCE_URL, target_dir / "English_Word_Prevalences.xlsx"),
        "kaikki": (KAIKKI_ENGLISH_JSONL_URL, target_dir / "kaikki.org-dictionary-English.jsonl.gz"),
    }
    downloaded: dict[str, Path] = {}
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        for name, (url, path) in targets.items():
            print(f"Downloading {name} from {url} -> {path} ...")
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            downloaded[name] = path
    return downloaded


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build VerbaDiei offline catalog.sqlite from Ghent + Kaikki + complementary norms."
    )
    parser.add_argument("--ghent", type=Path, help="Path to Ghent prevalence XLSX/CSV/TSV(.gz)")
    parser.add_argument("--kaikki", type=Path, help="Path to Kaikki English JSONL(.gz)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/catalog.sqlite"),
        help="Output SQLite catalog path (default: data/catalog.sqlite)",
    )
    parser.add_argument(
        "--brysbaert-2025",
        type=Path,
        default=None,
        help="Optional path to Brysbaert (2025) GPT familiarity & Multilex CSV/TSV/XLSX(.gz)",
    )
    parser.add_argument(
        "--brysbaert-l2",
        type=Path,
        default=None,
        help="Optional path to Brysbaert L2 English prevalence norms CSV/TSV/XLSX(.gz)",
    )
    parser.add_argument(
        "--subtlex",
        type=Path,
        default=None,
        help="Optional path to SUBTLEX-US contextual diversity (Lg10CD) file",
    )
    parser.add_argument(
        "--concreteness",
        type=Path,
        default=None,
        help="Optional path to Brysbaert (2014) concreteness ratings file",
    )
    parser.add_argument(
        "--ecp-nonwords",
        type=Path,
        default=None,
        help="Optional path to human-tested ECP nonwords CSV/TSV(.gz) for placement lures",
    )
    parser.add_argument(
        "--use-oewn",
        dest="use_oewn",
        action="store_true",
        default=True,
        help="Use Open English WordNet (oewn:2024) for derivations & synset edges (default: enabled)",
    )
    parser.add_argument(
        "--no-oewn",
        dest="use_oewn",
        action="store_false",
        help="Disable Open English WordNet integration",
    )
    parser.add_argument(
        "--enable-imputation",
        dest="enable_imputation",
        action="store_true",
        default=True,
        help="Enable Ghent-calibrated prevalence imputation for clean Kaikki-only lemmas (default: enabled)",
    )
    parser.add_argument(
        "--no-imputation",
        dest="enable_imputation",
        action="store_false",
        help="Disable Ghent-calibrated prevalence imputation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Embedding device: 'auto', 'cuda', or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--z-min",
        type=float,
        default=-1.0,
        help="Minimum Ghent prevalence z-score cutoff (default: -1.0)",
    )
    parser.add_argument(
        "--sense-merge-threshold",
        type=float,
        default=0.72,
        help="Cosine similarity threshold for merging senses (default: 0.72)",
    )
    parser.add_argument(
        "--neighbor-sim-threshold",
        type=float,
        default=0.78,
        help="Cosine similarity threshold for near-synonym edges (default: 0.78)",
    )
    parser.add_argument(
        "--download-sources",
        action="store_true",
        help="Download official Ghent and Kaikki source datasets into --sources-dir first.",
    )
    parser.add_argument(
        "--sources-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory used with --download-sources (default: data/raw)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose progress logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    ghent_path = args.ghent
    kaikki_path = args.kaikki

    if args.download_sources:
        paths = download_sources(args.sources_dir)
        ghent_path = ghent_path or paths["ghent"]
        kaikki_path = kaikki_path or paths["kaikki"]

    if ghent_path is None or kaikki_path is None:
        parser.error(
            "Provide both --ghent and --kaikki (or pass --download-sources).\n"
            f"Official sources:\n"
            f"  Ghent:  {GHENT_PREVALENCE_URL}\n"
            f"  Kaikki: {KAIKKI_ENGLISH_JSONL_URL}"
        )

    cfg = PipelineConfig(
        z_min=args.z_min,
        sense_merge_threshold=args.sense_merge_threshold,
        neighbor_sim_threshold=args.neighbor_sim_threshold,
        device=args.device,
    )
    counts = build_catalog(
        ghent_path,
        kaikki_path,
        args.output,
        config=cfg,
        brysbaert_2025_path=args.brysbaert_2025,
        brysbaert_l2_path=args.brysbaert_l2,
        subtlex_path=args.subtlex,
        concreteness_path=args.concreteness,
        ecp_nonwords_path=args.ecp_nonwords,
        use_oewn=args.use_oewn,
        enable_imputation=args.enable_imputation,
        verbose=True,
    )
    print(f"Built catalog at {args.output}: {json.dumps(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
