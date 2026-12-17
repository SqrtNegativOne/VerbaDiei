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
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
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
from pipeline.providers import (
    CompositeProvider,
    DictionaryProvider,
    KaikkiProvider,
    OEWNLexicon,
    YomitanZipProvider,
    load_oewn_lexicon,
)
from pipeline.providers.kaikki import is_poor_example
from pipeline.sources import (
    compute_importance,
    generate_pseudowords,
    get_zipf_scores,
    load_brysbaert_2025_familiarity,
    load_brysbaert_concreteness,
    load_brysbaert_l2_prevalence,
    load_ghent_prevalence,
    load_subtlex_pos,
)
from verbadiei.db.catalog_schema import init_catalog_schema
from verbadiei.domains import (
    classify_register_domains,
    classify_technical_domains,
    is_card_technical,
    merge_domains,
)
from verbadiei.shared_config import CATALOG_SCHEMA_VERSION

_RELATING_TO_BASE_RE = re.compile(
    r"\b(?:of or )?(?:relating|pertaining) to (?:a |an |the )?([a-z]{3,})\b",
    re.IGNORECASE,
)


def _make_zipf_lookup(zipf_fn: Callable[[str], float] | None) -> Callable[[str], float]:
    if zipf_fn is not None:
        return lambda w: float(zipf_fn(w))
    try:
        import wordfreq  # type: ignore[import-not-found]

        return lambda w: float(wordfreq.zipf_frequency(w, "en"))
    except ImportError:
        return lambda _w: 0.0


def _resolve_provider(
    kaikki_path: str | Path | None,
    yomitan_path: str | Path | None,
    provider: DictionaryProvider | None,
) -> DictionaryProvider:
    if provider is not None:
        return provider
    if yomitan_path is not None and kaikki_path is not None:
        kaikki = KaikkiProvider(kaikki_path)
        return CompositeProvider(
            YomitanZipProvider(yomitan_path),
            fallbacks=[kaikki],
            metadata_providers=[kaikki],
        )
    if yomitan_path is not None:
        return YomitanZipProvider(yomitan_path)
    if kaikki_path is not None:
        return KaikkiProvider(kaikki_path)
    raise ValueError("Provide at least one dictionary source: kaikki_path, yomitan_path, or provider.")


def build_catalog(
    ghent_path: str | Path,
    kaikki_path: str | Path | None,
    output_db_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    yomitan_path: str | Path | None = None,
    provider: DictionaryProvider | None = None,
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

    brysbaert_2025 = (
        load_brysbaert_2025_familiarity(brysbaert_2025_path)
        if brysbaert_2025_path is not None
        else None
    )

    # Non-word gating via Brysbaert 2025 GPT_Fam alongside Ghent:
    # Surgically drops non-words like "se" (1.02) and "fu" (1.09) where gpt_fam <= 1.5
    # AND prevalence_z < 0.0, without touching real rare words (e.g. "fleapit"=2.09).
    gated_nonwords = 0
    if brysbaert_2025 is not None:
        to_drop = [
            lem
            for lem, z_val in prevalence_map.items()
            if z_val < 0.0 and lem in brysbaert_2025 and brysbaert_2025[lem][0] <= 1.5
        ]
        for lem in to_drop:
            del prevalence_map[lem]
            excluded_ghent_lemmas.add(lem)
        gated_nonwords = len(to_drop)

    if not prevalence_map:
        raise ValueError(
            f"No lemmas passed z > {cfg.z_min} in Ghent file: {ghent_path}"
        )

    brysbaert_l2 = (
        load_brysbaert_l2_prevalence(brysbaert_l2_path)
        if brysbaert_l2_path is not None
        else None
    )
    subtlex_pos_map = (
        load_subtlex_pos(subtlex_path)
        if subtlex_path is not None
        else None
    )
    subtlex_cd = (
        {lem: info.cd_low for lem, info in subtlex_pos_map.items()}
        if subtlex_pos_map is not None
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
        f"(excluded <= z_min: {len(excluded_ghent_lemmas)}, gpt_fam_gated: {gated_nonwords}), "
        f"brysbaert2025={len(brysbaert_2025) if brysbaert_2025 else 0}, "
        f"l2={len(brysbaert_l2) if brysbaert_l2 else 0}, "
        f"subtlex={len(subtlex_pos_map) if subtlex_pos_map else 0}, "
        f"concreteness={len(concreteness) if concreteness else 0}, "
        f"oewn_derivs={len(oewn.derivations)}, oewn_synsets={len(oewn.synset_neighbors)} "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Step 2: Extract entries, filters, alt spellings & inflections via DictionaryProvider
    t0 = time.perf_counter()
    active_provider = _resolve_provider(kaikki_path, yomitan_path, provider)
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

    extracted = active_provider.extract(
        prevalence_map.keys(),
        prevalence_map=prevalence_map,
        oewn_derivations=oewn.derivations if use_oewn else None,
        extra_lemma_filter=extra_filter,
        excluded_extra_lemmas=excluded_ghent_lemmas,
    )

    # Drop non-Ghent extra lemmas whose wordfreq signal comes from a proper noun shadow
    # (e.g. "gordon", "nina", "cody", "zimmer", "herzog") without lowercase SUBTLEX support.
    dropped_proper_extras = 0
    if extracted.extra_lemmas and extracted.proper_noun_lemmas and subtlex_pos_map is not None:
        bad_proper_extras: set[str] = set()
        for lem in extracted.extra_lemmas:
            if lem not in extracted.proper_noun_lemmas:
                continue
            st = subtlex_pos_map.get(lem)
            if st is None or st.cd_low < 0.7 or st.name_share >= 0.50:
                bad_proper_extras.add(lem)
        if bad_proper_extras:
            before = len(extracted.entries)
            extracted.entries = [e for e in extracted.entries if e.lemma not in bad_proper_extras]
            extracted.extra_lemmas -= bad_proper_extras
            dropped_proper_extras = before - len(extracted.entries)

    kept_lemmas = sorted({entry.lemma for entry in extracted.entries})
    zipf_map = get_zipf_scores(kept_lemmas, zipf_fn=zipf_lookup)
    provider_label = extracted.provider_name or active_provider.name
    _log(
        f"[2/5] Dictionary ({provider_label}) extracted: {len(extracted.entries)} entries, "
        f"{len(kept_lemmas)} lemmas ({len(extracted.extra_lemmas)} extra candidates, "
        f"dropped_proper_extras={dropped_proper_extras}), "
        f"{len(extracted.inflections)} inflections, "
        f"{len(extracted.alt_spellings)} alt-spelling targets "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Step 3a: Embed all top-level glosses once (prefix-free); build 3-stage sense clusters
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

    # Step 3b: Ghent-calibrated prevalence imputation for clean extra lemmas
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

    # Step 5: Domain classification (direct + inheritance + register/era) & SQLite write
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    # Pass 1: direct subject domains & technical-lemma lookup table for inheritance
    etym_bases_by_lemma: dict[str, set[str]] = {}
    for entry in extracted.entries:
        if entry.etym_bases:
            etym_bases_by_lemma.setdefault(entry.lemma, set()).update(entry.etym_bases)

    direct_subject_by_card: dict[str, tuple[str, ...]] = {}
    # A base lemma only qualifies as a technical donor if ALL of its primary cards
    # are technical (e.g. "lobule" -> biology_medicine, NOT "caprice" or "tacit" which
    # have everyday primary senses alongside a niche musical/legal sense).
    lemma_primary_total: dict[str, int] = {}
    lemma_primary_tech: dict[str, int] = {}
    lemma_primary_domains: dict[str, tuple[str, ...]] = {}
    for c in cards:
        prev_z = full_prevalence_map[c.lemma]
        cd_val = subtlex_cd.get(c.lemma) if subtlex_cd else None
        subj = classify_technical_domains(c.topics, c.categories)
        direct_subject_by_card[c.card_id] = subj
        if c.unlock_after_card_id is None:
            lemma_primary_total[c.lemma] = lemma_primary_total.get(c.lemma, 0) + 1
            if subj and is_card_technical(
                prevalence_z=prev_z,
                domains=subj,
                subtlex_cd=cd_val,
                all_senses_tagged=c.all_senses_domain_tagged,
            ):
                lemma_primary_tech[c.lemma] = lemma_primary_tech.get(c.lemma, 0) + 1
                existing = lemma_primary_domains.get(c.lemma, ())
                lemma_primary_domains[c.lemma] = merge_domains(existing, subj)

    lemma_subject_domains: dict[str, tuple[str, ...]] = {
        lem: doms
        for lem, doms in lemma_primary_domains.items()
        if lemma_primary_tech.get(lem, 0) == lemma_primary_total.get(lem, 0) > 0
    }

    card_rows: list[tuple] = []
    domain_counts: dict[str, int] = {}
    technical_cards = 0
    imputed_cards = 0
    inherited_domain_cards = 0
    oewn_domain_cards = 0
    oewn_examples_used = 0
    has_oewn_lemmas = bool(use_oewn and oewn.known_lemmas)

    for c in cards:
        prev_z = round(full_prevalence_map[c.lemma], 4)
        zipf_val = round(zipf_map.get(c.lemma, 0.0), 4)
        st_pos = subtlex_pos_map.get(c.lemma) if subtlex_pos_map else None
        cd_val = st_pos.cd_low if st_pos is not None else None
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
            subtlex_pos=st_pos,
            pos=c.pos,
            prevalence_z=prev_z,
            is_proper_noun_homograph=(c.lemma in extracted.proper_noun_lemmas),
            in_oewn=(c.lemma in oewn.known_lemmas) if has_oewn_lemmas else True,
            is_capitalized_display=bool(c.display_word and c.display_word[0].isupper()),
        )

        # Pass 2: subject-domain inheritance (e.g. "lobular" -> "lobule" -> biology_medicine)
        subject_domains = direct_subject_by_card[c.card_id]
        if not subject_domains and (cd_val is None or cd_val < 1.5):
            relational_bases: set[str] = set()
            for s in c.senses:
                for match in _RELATING_TO_BASE_RE.findall(s.gloss):
                    relational_bases.add(match.lower())
            relational_bases.discard(c.lemma)

            candidate_bases: set[str] = set(relational_bases)
            if prev_z < 0.7:
                if use_oewn and oewn.derivations:
                    candidate_bases.update(oewn.derivations.get(c.lemma, ()))
                candidate_bases.update(etym_bases_by_lemma.get(c.lemma, ()))
                candidate_bases.discard(c.lemma)

            inherited: list[tuple[str, ...]] = [
                lemma_subject_domains[b]
                for b in candidate_bases
                if b in lemma_subject_domains
            ]
            if inherited:
                subject_domains = merge_domains(*inherited)
                inherited_domain_cards += 1

        # Pass 2b: OEWN domain_topic & hypernym-subtree specialist classification
        # (catches untagged medical/chemical/mineral terms like "paresis", "carcinoma")
        if (
            not subject_domains
            and prev_z < 1.2
            and (cd_val is None or cd_val < 1.5)
            and use_oewn
            and oewn.lemma_pos_domains
        ):
            oewn_doms = oewn.lemma_pos_domains.get((c.lemma, c.pos))
            if oewn_doms:
                subject_domains = oewn_doms
                oewn_domain_cards += 1

        # Pass 3: register/era domains (keep archaic/obsolete/dated/slang as opt-in domains!)
        register_domains = classify_register_domains([s.tags for s in c.senses])
        domains = merge_domains(subject_domains, register_domains)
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

    sense_rows: list[tuple] = []
    for c in cards:
        oewn_exs = (
            oewn.lemma_pos_examples.get((c.lemma, c.pos), ())
            if (use_oewn and oewn.lemma_pos_examples and c.cluster_idx == 1)
            else ()
        )
        for s in c.senses:
            ex_text = s.example_sentence
            if s.sense_order == 1 and oewn_exs and is_poor_example(ex_text):
                ex_text = oewn_exs[0]
                oewn_examples_used += 1
            sense_rows.append(
                (
                    s.sense_id,
                    c.card_id,
                    s.sense_order,
                    s.parent_gloss,
                    s.gloss,
                    ex_text,
                    json.dumps(list(s.tags)),
                )
            )
    topic_rows = [(c.card_id, topic) for c in cards for topic in c.topics]
    neighbor_rows = [
        (e.card_id, e.neighbor_card_id, e.similarity, 1 if e.is_wiktionary_syn else 0)
        for e in neighbors
    ]
    kept_lemma_set = set(kept_lemmas)
    inflection_rows = [
        (form, lemma)
        for form, targets in sorted(extracted.inflections.items())
        for lemma in sorted(targets)
        if lemma in kept_lemma_set
    ]
    pseudoword_rows = [
        (p.lure_id, p.word, p.source_lemma, p.prevalence_z, p.false_alarm_rate)
        for p in pseudowords
    ]

    counts = {
        "cards": len(cards),
        "senses": len(sense_rows),
        "card_topics": len(topic_rows),
        "neighbors": len(neighbor_rows),
        "inflections": len(inflection_rows),
        "pseudowords": len(pseudoword_rows),
        "imputed_cards": imputed_cards,
        "technical_cards": technical_cards,
    }

    meta_rows = [
        ("schema_version", str(CATALOG_SCHEMA_VERSION)),
        ("built_at", datetime.now(timezone.utc).isoformat()),
        ("pipeline_config_json", json.dumps(asdict(cfg), sort_keys=True)),
        ("providers", provider_label),
        ("counts_json", json.dumps(counts, sort_keys=True)),
    ]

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
            conn.executemany(
                """
                INSERT INTO senses (
                    sense_id, card_id, sense_order, parent_gloss,
                    gloss, example_sentence, tags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                sense_rows,
            )
            conn.executemany(
                "INSERT OR IGNORE INTO card_topics (card_id, topic) VALUES (?, ?)",
                topic_rows,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO neighbors (
                    card_id, neighbor_card_id, similarity, is_wiktionary_syn
                ) VALUES (?, ?, ?, ?)
                """,
                neighbor_rows,
            )
            conn.executemany(
                "INSERT OR IGNORE INTO inflections (form, lemma) VALUES (?, ?)",
                inflection_rows,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO pseudowords (
                    lure_id, word, source_lemma, prevalence_z, false_alarm_rate
                ) VALUES (?, ?, ?, ?, ?)
                """,
                pseudoword_rows,
            )
            conn.executemany(
                "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES (?, ?)",
                meta_rows,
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
        f"cards={len(cards)}, imputed={imputed_cards}, technical={technical_cards} "
        f"(inherited={inherited_domain_cards}, oewn_domains={oewn_domain_cards}), "
        f"oewn_examples={oewn_examples_used}, "
        f"domains={json.dumps(dict(sorted(domain_counts.items())))}, "
        f"pseudowords={len(pseudoword_rows)}"
    )

    return counts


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
        description="Build VerbaDiei offline catalog.sqlite from Ghent + Kaikki/Yomitan + complementary norms."
    )
    parser.add_argument("--ghent", type=Path, help="Path to Ghent prevalence XLSX/CSV/TSV(.gz)")
    parser.add_argument("--kaikki", type=Path, default=None, help="Path to Kaikki English JSONL(.gz)")
    parser.add_argument(
        "--yomitan",
        type=Path,
        default=None,
        help="Optional path to a Yomitan .zip dictionary (primary provider; Kaikki enriches & fills fallbacks when also passed)",
    )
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
        help="Optional path to SUBTLEX-US-POS XLSX or legacy SUBTLEX-US TXT/TSV/CSV file",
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
        help="Enable Ghent-calibrated prevalence imputation for clean extra lemmas (default: enabled)",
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
        default=PipelineConfig().sense_merge_threshold,
        help="Cosine similarity threshold for merging senses (default from shared_config)",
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
    yomitan_path = args.yomitan

    if args.download_sources:
        paths = download_sources(args.sources_dir)
        ghent_path = ghent_path or paths["ghent"]
        kaikki_path = kaikki_path or paths["kaikki"]

    if ghent_path is None or (kaikki_path is None and yomitan_path is None):
        parser.error(
            "Provide --ghent and at least one of --kaikki or --yomitan (or pass --download-sources).\n"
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
        yomitan_path=yomitan_path,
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
