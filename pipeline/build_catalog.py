"""End-to-end offline catalog builder writing ``catalog.sqlite`` (SPEC.md §3.5).

Usage:
    uv run python -m pipeline.build_catalog \\
        --ghent data/raw/ghent_prevalence.tsv \\
        --kaikki data/raw/kaikki-english.jsonl.gz \\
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
    compute_importance,
    generate_pseudowords,
    get_zipf_scores,
    load_ghent_prevalence,
    stream_kaikki_jsonl,
)
from verbadiei.db.catalog_schema import init_catalog_schema


def build_catalog(
    ghent_path: str | Path,
    kaikki_path: str | Path,
    output_db_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    embedder: Embedder | None = None,
    zipf_fn: Callable[[str], float] | None = None,
    use_wuggy: bool = True,
    overwrite: bool = True,
    verbose: bool = False,
) -> dict[str, int]:
    """Run all 5 SPEC.md §3.5 steps and write a ready-to-use ``catalog.sqlite``.

    Returns a dictionary of row counts written per table.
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

    # Step 1: Load Ghent prevalence norms (z > z_min) and wordfreq Zipf scores
    t0 = time.perf_counter()
    prevalence_map = load_ghent_prevalence(ghent_path, z_min=cfg.z_min)
    if not prevalence_map:
        raise ValueError(
            f"No lemmas passed z > {cfg.z_min} in Ghent file: {ghent_path}"
        )
    _log(f"[1/5] Ghent prevalence loaded: {len(prevalence_map)} lemmas ({time.perf_counter()-t0:.1f}s)")

    # Step 2: Stream Kaikki English JSONL for entries, filters, and inflections
    t0 = time.perf_counter()
    extracted = stream_kaikki_jsonl(kaikki_path, prevalence_map.keys())
    kept_lemmas = sorted({entry.lemma for entry in extracted.entries})
    zipf_map = get_zipf_scores(kept_lemmas, zipf_fn=zipf_fn)
    _log(
        f"[2/5] Kaikki streamed: {len(extracted.entries)} entries, "
        f"{len(kept_lemmas)} lemmas, {len(extracted.inflections)} inflections "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Step 3: Embed all top-level glosses once; build 3-stage sense clusters & neighbor graph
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

    t0 = time.perf_counter()
    neighbors = build_neighbor_graph(cards, card_embeddings, cfg)
    t_neighbors = time.perf_counter() - t0
    _log(f"[3b/5] Neighbor graph built: {len(neighbors)} edges ({t_neighbors:.1f}s) [GPU_STAGE_DONE]")

    # Step 4: Generate filtered pseudoword lures across prevalence bands
    t0 = time.perf_counter()
    lemma_prev_pairs = [(lemma, prevalence_map[lemma]) for lemma in kept_lemmas]
    real_words = set(prevalence_map.keys()) | set(extracted.inflections.keys())
    pseudowords = generate_pseudowords(
        lemma_prev_pairs,
        real_words,
        cfg,
        use_wuggy=use_wuggy,
    )
    _log(f"[4/5] Pseudowords generated: {len(pseudowords)} lures ({time.perf_counter()-t0:.1f}s)")

    # Step 5: Write and index catalog.sqlite atomically using runtime schema
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        init_catalog_schema(conn)

        with conn:
            conn.executemany(
                """
                INSERT INTO cards (
                    card_id, lemma, pos, etymology_num, cluster_idx,
                    prevalence_z, zipf, importance, ipa, unlock_after_card_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.card_id,
                        c.lemma,
                        c.pos,
                        c.etymology_num,
                        c.cluster_idx,
                        round(prevalence_map[c.lemma], 4),
                        round(zipf_map.get(c.lemma, 0.0), 4),
                        compute_importance(
                            zipf_map.get(c.lemma, 0.0), alpha=cfg.importance_alpha
                        ),
                        c.ipa,
                        c.unlock_after_card_id,
                    )
                    for c in cards
                ],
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
                (p.lure_id, p.word, p.source_lemma, p.prevalence_z)
                for p in pseudowords
            ]
            conn.executemany(
                """
                INSERT OR IGNORE INTO pseudowords (
                    lure_id, word, source_lemma, prevalence_z
                ) VALUES (?, ?, ?, ?)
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
        f"(total {time.perf_counter()-t_total:.1f}s)"
    )

    return {
        "cards": len(cards),
        "senses": len(sense_rows),
        "card_topics": len(topic_rows),
        "neighbors": len(neighbor_rows),
        "inflections": len(inflection_rows),
        "pseudowords": len(pseudoword_rows),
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
        description="Build VerbaDiei offline catalog.sqlite from Ghent + Kaikki sources."
    )
    parser.add_argument("--ghent", type=Path, help="Path to Ghent prevalence CSV/TSV(.gz)")
    parser.add_argument("--kaikki", type=Path, help="Path to Kaikki English JSONL(.gz)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/catalog.sqlite"),
        help="Output SQLite catalog path (default: data/catalog.sqlite)",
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
        default=0.65,
        help="Cosine similarity threshold for merging senses (default: 0.65)",
    )
    parser.add_argument(
        "--neighbor-sim-threshold",
        type=float,
        default=0.72,
        help="Cosine similarity threshold for near-synonym edges (default: 0.72)",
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
        ghent_path, kaikki_path, args.output, config=cfg, verbose=True
    )
    print(f"Built catalog at {args.output}: {json.dumps(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
