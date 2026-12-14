"""3-stage deterministic sense clustering and chunked near-synonym neighbor graph (SPEC.md §3.3 & §3.4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import re
from typing import Protocol

import numpy as np

from pipeline.config import PipelineConfig
from pipeline.sources import RawEntry, RawSense
from verbadiei.domains import classify_technical_domains


class Embedder(Protocol):
    """Protocol for text embedders returning L2-normalized float32 embeddings."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of strings into shape ``(len(texts), dim)`` unit vectors."""
        ...


class SentenceTransformerEmbedder:
    """GPU/CPU ``sentence-transformers`` embedder (defaults to ``BAAI/bge-base-en-v1.5``)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        *,
        device: str = "auto",
        batch_size: int = 256,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch  # type: ignore[import-not-found]

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            resolved = self._resolve_device()
            model = SentenceTransformer(self.model_name, device=resolved)
            if resolved.startswith("cuda"):
                try:
                    model.half()
                except Exception:
                    pass
            self._model = model
        return self._model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._load_model()
        vecs = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms


class HashingEmbedder:
    """Deterministic zero-dependency bag-of-words + trigram hashing embedder for CPU/tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        token_re = re.compile(r"[a-z]{2,}")
        for row_idx, text in enumerate(texts):
            tokens = token_re.findall(text.lower())
            features: list[str] = list(tokens)
            for tok in tokens:
                if len(tok) >= 3:
                    features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
                bucket = int.from_bytes(digest, "little") % self.dim
                mat[row_idx, bucket] += 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return mat / norms


@dataclass(frozen=True)
class ClusteredSense:
    """Single sense assigned to a clustered card."""

    sense_id: str
    sense_order: int
    parent_gloss: str | None
    gloss: str
    example_sentence: str | None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClusteredCard:
    """Resulting card after 3-stage deterministic sense clustering."""

    card_id: str
    lemma: str
    pos: str
    etymology_num: int
    cluster_idx: int
    ipa: str | None
    unlock_after_card_id: str | None
    senses: tuple[ClusteredSense, ...]
    topics: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    display_word: str | None = None
    categories: tuple[str, ...] = ()
    notable_forms: tuple[str, ...] = ()
    all_senses_domain_tagged: bool = False


@dataclass(frozen=True)
class NeighborEdge:
    """Directed edge in the near-synonym / interference neighbor graph."""

    card_id: str
    neighbor_card_id: str
    similarity: float
    is_wiktionary_syn: bool


@dataclass
class _SenseGroup:
    """Stage 2 atomic group of senses sharing the same parent gloss."""

    primary_gloss: str
    senses: list[RawSense] = field(default_factory=list)


def _group_by_parent_gloss(senses: Sequence[RawSense]) -> list[_SenseGroup]:
    """Stage 2: free pre-merge of nested sub-glosses sharing the same parent gloss."""
    groups: list[_SenseGroup] = []
    parent_to_idx: dict[str, int] = {}

    for sense in senses:
        parent_key = sense.parent_gloss if sense.parent_gloss is not None else sense.gloss
        existing_idx = parent_to_idx.get(parent_key)
        if existing_idx is not None:
            groups[existing_idx].senses.append(sense)
        else:
            parent_to_idx[parent_key] = len(groups)
            groups.append(_SenseGroup(primary_gloss=parent_key, senses=[sense]))
    return groups


def _agglomerative_merge_groups(
    groups: Sequence[_SenseGroup],
    group_embeddings: np.ndarray,
    *,
    threshold: float,
    max_senses: int,
) -> list[tuple[list[_SenseGroup], np.ndarray]]:
    """Stage 3: agglomeratively merge top-level sense groups above cosine threshold.

    Preserves Wiktionary primary-first ordering by always folding the later cluster
    into the earlier cluster and capping total senses per cluster at ``max_senses``.
    """
    # Each cluster tracks: (list of groups, sense count, unnormalized sum of group vectors, unit centroid)
    clusters: list[dict] = []
    for idx, grp in enumerate(groups):
        vec = group_embeddings[idx].astype(np.float64, copy=True)
        norm = float(np.linalg.norm(vec))
        unit = vec / norm if norm > 1e-12 else vec
        clusters.append(
            {
                "groups": [grp],
                "count": len(grp.senses),
                "sum_vec": unit.copy(),
                "unit": unit,
            }
        )

    while len(clusters) > 1:
        best_sim = -2.0
        best_pair: tuple[int, int] | None = None

        for i in range(len(clusters)):
            ci = clusters[i]
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                if ci["count"] + cj["count"] > max_senses:
                    continue
                sim = float(np.dot(ci["unit"], cj["unit"]))
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)

        if best_pair is None:
            break

        i, j = best_pair
        ci = clusters[i]
        cj = clusters.pop(j)
        ci["groups"].extend(cj["groups"])
        ci["count"] += cj["count"]
        ci["sum_vec"] = ci["sum_vec"] + cj["sum_vec"]
        norm = float(np.linalg.norm(ci["sum_vec"]))
        ci["unit"] = ci["sum_vec"] / norm if norm > 1e-12 else ci["sum_vec"]

    return [(c["groups"], c["unit"].astype(np.float32)) for c in clusters]


def cluster_entries(
    entries: Sequence[RawEntry],
    embedder: Embedder,
    config: PipelineConfig = PipelineConfig(),
) -> tuple[list[ClusteredCard], np.ndarray]:
    """Run 3-stage deterministic sense clustering (SPEC.md §3.3) across all entries.

    Stages:
      1. Hard split by ``(lemma, pos, etymology_num)``.
      2. Free pre-merge via nested sub-glosses sharing ``parent_gloss``.
      3. Single batched embedding pass (`"<lemma> (<pos>): <gloss>"`) + agglomerative
         merge with cosine similarity >= ``config.sense_merge_threshold`` capped at
         ``config.max_senses_per_cluster`` senses, setting ``unlock_after_card_id``
         for secondary clusters (``cluster_idx > 1``).
    """
    if not entries:
        return [], np.empty((0, 0), dtype=np.float32)

    # Stage 1: merge duplicate raw records sharing (lemma, pos, etymology_num)
    # while preserving deterministic first-seen order.
    # For display_word: prefer lowercase if any lowercase form exists, otherwise keep
    # the capitalized display_word (e.g., "Machiavellian", "Celsius", "Boolean").
    grouped_entries: dict[tuple[str, str, int], dict] = {}
    for entry in entries:
        key = (entry.lemma, entry.pos, entry.etymology_num)
        cand_display = entry.display_word or entry.lemma
        bucket = grouped_entries.get(key)
        if bucket is None:
            grouped_entries[key] = {
                "lemma": entry.lemma,
                "display_word": cand_display,
                "pos": entry.pos,
                "etymology_num": entry.etymology_num,
                "ipa": entry.ipa,
                "senses": list(entry.senses),
                "synonyms": list(entry.synonyms),
                "categories": list(entry.categories),
                "notable_forms": list(entry.notable_forms),
            }
        else:
            if cand_display == entry.lemma and bucket["display_word"] != entry.lemma:
                bucket["display_word"] = cand_display
            if bucket["ipa"] is None and entry.ipa is not None:
                bucket["ipa"] = entry.ipa
            bucket["senses"].extend(entry.senses)
            bucket["synonyms"].extend(entry.synonyms)
            bucket["categories"].extend(entry.categories)
            bucket["notable_forms"].extend(entry.notable_forms)

    # Stage 2: parent-gloss pre-merge per (lemma, pos, etymology_num)
    prepared: list[tuple[dict, list[_SenseGroup], int, int]] = []
    texts_to_embed: list[str] = []

    for bucket in grouped_entries.values():
        sense_groups = _group_by_parent_gloss(bucket["senses"])
        if not sense_groups:
            continue
        start_idx = len(texts_to_embed)
        for grp in sense_groups:
            texts_to_embed.append(
                f"{bucket['lemma']} ({bucket['pos']}): {grp.primary_gloss}"
            )
        end_idx = len(texts_to_embed)
        prepared.append((bucket, sense_groups, start_idx, end_idx))

    if not prepared:
        return [], np.empty((0, 0), dtype=np.float32)

    # Single batched embedding pass over all top-level sense groups
    all_embeddings = np.asarray(embedder.embed(texts_to_embed), dtype=np.float32)

    # Stage 3: agglomerative merge per (lemma, pos, etymology_num)
    cards: list[ClusteredCard] = []
    card_vectors: list[np.ndarray] = []

    for bucket, sense_groups, start_idx, end_idx in prepared:
        lemma = bucket["lemma"]
        pos = bucket["pos"]
        etym_num = bucket["etymology_num"]
        group_vecs = all_embeddings[start_idx:end_idx]

        merged = _agglomerative_merge_groups(
            sense_groups,
            group_vecs,
            threshold=config.sense_merge_threshold,
            max_senses=config.max_senses_per_cluster,
        )

        primary_card_id = f"{lemma}#{pos}#e{etym_num}#c1"

        for cluster_idx, (cluster_groups, card_vec) in enumerate(merged, start=1):
            card_id = f"{lemma}#{pos}#e{etym_num}#c{cluster_idx}"
            unlock_after = primary_card_id if cluster_idx > 1 else None

            flat_senses: list[ClusteredSense] = []
            topics_seen: dict[str, None] = {}
            categories_seen: dict[str, str] = {}
            for cat in bucket["categories"]:
                if cat:
                    categories_seen.setdefault(cat.lower(), cat)
            syns_seen: dict[str, None] = {
                s: None for s in bucket["synonyms"] if s and s != lemma
            }
            notable_seen: list[str] = []
            for nf in bucket["notable_forms"]:
                if nf and nf not in notable_seen and len(notable_seen) < 4:
                    notable_seen.append(nf)

            sense_order = 0
            all_senses_tagged = True
            for grp in cluster_groups:
                for raw_s in grp.senses:
                    sense_order += 1
                    flat_senses.append(
                        ClusteredSense(
                            sense_id=f"{card_id}#s{sense_order}",
                            sense_order=sense_order,
                            parent_gloss=raw_s.parent_gloss,
                            gloss=raw_s.gloss,
                            example_sentence=raw_s.example_sentence,
                            tags=raw_s.tags,
                        )
                    )
                    for topic in raw_s.topics:
                        topics_seen[topic] = None
                    for cat in raw_s.categories:
                        if cat:
                            categories_seen.setdefault(cat.lower(), cat)
                    for syn in raw_s.synonyms:
                        if syn and syn != lemma:
                            syns_seen[syn] = None
                    if not classify_technical_domains(raw_s.topics, raw_s.categories):
                        all_senses_tagged = False

            cards.append(
                ClusteredCard(
                    card_id=card_id,
                    lemma=lemma,
                    pos=pos,
                    etymology_num=etym_num,
                    cluster_idx=cluster_idx,
                    ipa=bucket["ipa"],
                    unlock_after_card_id=unlock_after,
                    senses=tuple(flat_senses),
                    topics=tuple(topics_seen.keys()),
                    synonyms=tuple(syns_seen.keys()),
                    display_word=bucket["display_word"],
                    categories=tuple(categories_seen.values()),
                    notable_forms=tuple(notable_seen),
                    all_senses_domain_tagged=bool(flat_senses) and all_senses_tagged,
                )
            )
            card_vectors.append(card_vec)

    card_emb_matrix = np.vstack(card_vectors).astype(np.float32)
    norms = np.linalg.norm(card_emb_matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    card_emb_matrix = card_emb_matrix / norms
    return cards, card_emb_matrix


def build_neighbor_graph(
    cards: Sequence[ClusteredCard],
    card_embeddings: np.ndarray,
    config: PipelineConfig = PipelineConfig(),
    *,
    oewn_synsets: Mapping[str, set[str]] | None = None,
    oewn_synsets_by_pos: Mapping[tuple[str, str], set[str]] | None = None,
) -> list[NeighborEdge]:
    """Build chunked near-synonym neighbor graph + Wiktionary & OEWN synset hard edges.

    Computes cosine similarities in batches of ``config.neighbor_chunk_size`` rows
    so the full ``N x N`` similarity matrix is never materialized in memory.
    """
    n = len(cards)
    if n <= 1:
        return []

    emb = np.asarray(card_embeddings, dtype=np.float32)
    if emb.shape[0] != n:
        raise ValueError(
            f"card_embeddings rows ({emb.shape[0]}) != number of cards ({n})"
        )

    # Normalize defensively
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    emb = emb / norms

    lemmas = [c.lemma for c in cards]
    edges: dict[tuple[str, str], tuple[float, bool]] = {}

    # 1. Chunked embedding cosine similarity (never materializing full N x N)
    top_k = config.neighbor_top_k
    threshold = config.neighbor_sim_threshold
    chunk_size = config.neighbor_chunk_size

    use_cuda = False
    if top_k > 0 and n >= 2000 and config.device != "cpu":
        try:
            import torch  # type: ignore[import-not-found]

            use_cuda = bool(torch.cuda.is_available())
        except ImportError:
            use_cuda = False

    if top_k > 0 and use_cuda:
        import torch  # type: ignore[import-not-found]

        emb_t = torch.from_numpy(emb).to(device="cuda", dtype=torch.float16)
        k_fetch = min(top_k + 12, n)
        with torch.inference_mode():
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                sims_t = emb_t[start:end] @ emb_t.T  # (chunk, N) on GPU
                top_vals_t, top_idx_t = torch.topk(sims_t, k=k_fetch, dim=1)
                top_vals = top_vals_t.float().cpu().numpy()
                top_idx = top_idx_t.cpu().numpy()

                for local_i in range(end - start):
                    row_idx = start + local_i
                    row_lemma = lemmas[row_idx]
                    src_id = cards[row_idx].card_id
                    kept = 0
                    for col_idx, sim_raw in zip(
                        top_idx[local_i].tolist(), top_vals[local_i].tolist()
                    ):
                        if sim_raw < threshold:
                            break
                        if col_idx == row_idx or lemmas[col_idx] == row_lemma:
                            continue
                        dst_id = cards[col_idx].card_id
                        sim_val = round(float(max(-1.0, min(1.0, sim_raw))), 4)
                        prev = edges.get((src_id, dst_id))
                        if prev is None or sim_val > prev[0]:
                            edges[(src_id, dst_id)] = (
                                sim_val,
                                prev[1] if prev else False,
                            )
                        kept += 1
                        if kept >= top_k:
                            break
        del emb_t
        torch.cuda.empty_cache()
    elif top_k > 0:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sims = emb[start:end] @ emb.T  # shape: (chunk, N)

            for local_i in range(end - start):
                row_idx = start + local_i
                row_sims = sims[local_i]
                row_lemma = lemmas[row_idx]
                src_id = cards[row_idx].card_id

                # Filter candidates above threshold first for speed
                above = np.flatnonzero(row_sims >= threshold)
                if above.size == 0:
                    continue

                # Exclude self and same-lemma pairs
                filtered = [
                    int(j)
                    for j in above.tolist()
                    if j != row_idx and lemmas[j] != row_lemma
                ]
                if not filtered:
                    continue

                if len(filtered) > top_k:
                    filt_arr = np.asarray(filtered, dtype=np.intp)
                    filt_sims = row_sims[filt_arr]
                    top_local = np.argpartition(-filt_sims, top_k - 1)[:top_k]
                    top_indices = filt_arr[top_local]
                    order = np.argsort(-row_sims[top_indices])
                    chosen = top_indices[order].tolist()
                else:
                    chosen = sorted(filtered, key=lambda j: float(row_sims[j]), reverse=True)

                for j in chosen:
                    dst_id = cards[j].card_id
                    sim_val = round(float(max(-1.0, min(1.0, row_sims[j]))), 4)
                    prev = edges.get((src_id, dst_id))
                    if prev is None or sim_val > prev[0]:
                        edges[(src_id, dst_id)] = (sim_val, prev[1] if prev else False)

    # 2. Union with Wiktionary explicit synonyms & OEWN synset co-members as symmetric hard edges
    # Map (lemma, pos) -> primary card index, plus fallback lemma -> primary card indices
    lemma_pos_to_idx: dict[tuple[str, str], list[int]] = {}
    lemma_to_idx: dict[str, list[int]] = {}
    for idx, card in enumerate(cards):
        if card.cluster_idx == 1:
            lemma_pos_to_idx.setdefault((card.lemma, card.pos), []).append(idx)
            lemma_to_idx.setdefault(card.lemma, []).append(idx)

    def _add_hard_syn_edge(src_idx: int, dst_idx: int) -> None:
        if dst_idx == src_idx or cards[src_idx].lemma == cards[dst_idx].lemma:
            return
        raw_sim = float(np.dot(emb[src_idx], emb[dst_idx]))
        sim_val = round(max(0.0, min(1.0, raw_sim)), 4)
        src_id = cards[src_idx].card_id
        dst_id = cards[dst_idx].card_id
        for a, b in ((src_id, dst_id), (dst_id, src_id)):
            prev = edges.get((a, b))
            best_sim = max(sim_val, prev[0]) if prev is not None else sim_val
            edges[(a, b)] = (best_sim, True)

    for src_idx, card in enumerate(cards):
        if card.synonyms:
            for syn_lemma in card.synonyms:
                if syn_lemma == card.lemma:
                    continue
                target_indices = lemma_pos_to_idx.get(
                    (syn_lemma, card.pos)
                ) or lemma_to_idx.get(syn_lemma)
                if not target_indices:
                    continue
                for dst_idx in target_indices:
                    _add_hard_syn_edge(src_idx, dst_idx)

        # OEWN synset co-member edges (prefer POS-scoped synsets when available)
        if card.cluster_idx == 1 and (oewn_synsets_by_pos or oewn_synsets):
            if oewn_synsets_by_pos:
                co_members = oewn_synsets_by_pos.get((card.lemma, card.pos), ())
                for syn_lemma in co_members:
                    if syn_lemma == card.lemma:
                        continue
                    target_indices = lemma_pos_to_idx.get((syn_lemma, card.pos))
                    if not target_indices:
                        continue
                    for dst_idx in target_indices:
                        _add_hard_syn_edge(src_idx, dst_idx)
            elif oewn_synsets:
                co_members = oewn_synsets.get(card.lemma, ())
                for syn_lemma in co_members:
                    if syn_lemma == card.lemma:
                        continue
                    target_indices = lemma_pos_to_idx.get(
                        (syn_lemma, card.pos)
                    ) or lemma_to_idx.get(syn_lemma)
                    if not target_indices:
                        continue
                    for dst_idx in target_indices:
                        _add_hard_syn_edge(src_idx, dst_idx)

    result = [
        NeighborEdge(
            card_id=src_id,
            neighbor_card_id=dst_id,
            similarity=sim,
            is_wiktionary_syn=is_syn,
        )
        for (src_id, dst_id), (sim, is_syn) in sorted(edges.items())
    ]
    return result
