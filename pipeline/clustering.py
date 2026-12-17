"""3-stage deterministic sense clustering and chunked near-synonym neighbor graph (SPEC.md §3.3 & §3.4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import re
from typing import Protocol

import numpy as np

from pipeline.config import PipelineConfig
from pipeline.providers.base import RawEntry, RawSense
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


def _format_group_embed_text(grp: _SenseGroup) -> str:
    """Build prefix-free embedding text from a sense group's gloss (no ``lemma (pos):`` prefix).

    For very short glosses (<4 words), appends the first short example sentence if
    present to give the encoder enough semantic context without cross-sense leakage.
    """
    text = grp.primary_gloss.strip()
    if len(text.split()) < 4:
        for sense in grp.senses:
            if sense.example_sentence and len(sense.example_sentence) <= 120:
                return f"{text} ({sense.example_sentence})"
    return text


def _unit_centroid(vecs: np.ndarray) -> np.ndarray:
    centroid = np.sum(vecs, axis=0, dtype=np.float64)
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-12:
        centroid = centroid / norm
    return centroid.astype(np.float32)


def _enforce_max_senses(
    member_groups: Sequence[tuple[_SenseGroup, np.ndarray]],
    max_senses: int,
) -> list[tuple[list[_SenseGroup], np.ndarray]]:
    """Pack or split groups so every emitted card cluster has ``<= max_senses`` senses."""
    atomic: list[tuple[_SenseGroup, np.ndarray]] = []
    for grp, vec in member_groups:
        if len(grp.senses) <= max_senses:
            atomic.append((grp, vec))
        else:
            for i in range(0, len(grp.senses), max_senses):
                atomic.append(
                    (_SenseGroup(primary_gloss=grp.primary_gloss, senses=grp.senses[i : i + max_senses]), vec)
                )

    chunks: list[tuple[list[_SenseGroup], np.ndarray]] = []
    cur_groups: list[_SenseGroup] = []
    cur_vecs: list[np.ndarray] = []
    cur_count = 0

    for grp, vec in atomic:
        if cur_groups and cur_count + len(grp.senses) > max_senses:
            chunks.append((cur_groups, _unit_centroid(np.vstack(cur_vecs))))
            cur_groups = []
            cur_vecs = []
            cur_count = 0
        cur_groups.append(grp)
        cur_vecs.append(vec)
        cur_count += len(grp.senses)

    if cur_groups:
        chunks.append((cur_groups, _unit_centroid(np.vstack(cur_vecs))))
    return chunks


def _agglomerative_merge_groups(
    groups: Sequence[_SenseGroup],
    group_embeddings: np.ndarray,
    *,
    threshold: float,
    max_senses: int,
) -> list[tuple[list[_SenseGroup], np.ndarray]]:
    """Stage 3: average-linkage cosine clustering with ``max_senses`` cap.

    Uses ``scipy.cluster.hierarchy`` (average linkage on cosine distance ``1 - sim``)
    when installed, with an equivalent pure-numpy average-linkage fallback otherwise.
    Preserves Wiktionary primary-first ordering by sorting clusters by earliest member.
    """
    n = len(groups)
    vecs = np.asarray(group_embeddings, dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = vecs / norms

    if n == 1:
        return _enforce_max_senses([(groups[0], unit[0])], max_senses)

    sim_mat = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(sim_mat, 1.0)

    grouped_indices: list[list[int]] = []
    try:
        from scipy.cluster.hierarchy import fcluster, linkage  # type: ignore[import-not-found]
        from scipy.spatial.distance import squareform  # type: ignore[import-not-found]

        dist_mat = np.maximum(0.0, 1.0 - sim_mat)
        np.fill_diagonal(dist_mat, 0.0)
        condensed = squareform(dist_mat, checks=False)
        Z = linkage(condensed, method="average")
        # Distance threshold = 1 - cosine_sim_threshold (+ tiny epsilon for float equality)
        labels = fcluster(Z, t=max(0.0, 1.0 - threshold) + 1e-9, criterion="distance")

        buckets: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels.tolist()):
            buckets.setdefault(int(lbl), []).append(idx)
        grouped_indices = sorted(buckets.values(), key=lambda idxs: idxs[0])
    except ImportError:
        # Pure-numpy average-linkage agglomerative clustering fallback
        clusters: list[list[int]] = [[i] for i in range(n)]
        while len(clusters) > 1:
            best_sim = -2.0
            best_pair: tuple[int, int] | None = None
            for i in range(len(clusters)):
                ci = clusters[i]
                for j in range(i + 1, len(clusters)):
                    cj = clusters[j]
                    avg_sim = float(np.mean(sim_mat[np.ix_(ci, cj)]))
                    if avg_sim >= threshold - 1e-9 and avg_sim > best_sim:
                        best_sim = avg_sim
                        best_pair = (i, j)
            if best_pair is None:
                break
            i, j = best_pair
            clusters[i] = sorted(clusters[i] + clusters.pop(j))
        grouped_indices = sorted(clusters, key=lambda idxs: idxs[0])

    result: list[tuple[list[_SenseGroup], np.ndarray]] = []
    for member_idxs in grouped_indices:
        members = [(groups[idx], unit[idx]) for idx in member_idxs]
        result.extend(_enforce_max_senses(members, max_senses))
    return result


def cluster_entries(
    entries: Sequence[RawEntry],
    embedder: Embedder,
    config: PipelineConfig = PipelineConfig(),
) -> tuple[list[ClusteredCard], np.ndarray]:
    """Run 3-stage deterministic sense clustering (SPEC.md §3.3) across all entries.

    Stages:
      1. Hard split by ``(lemma, pos, etymology_num)``.
      2. Free pre-merge via nested sub-glosses sharing ``parent_gloss``.
      3. Single batched prefix-free gloss embedding pass + average-linkage clustering
         with cosine similarity >= ``config.sense_merge_threshold`` capped at
         ``config.max_senses_per_cluster`` senses.
    """
    if not entries:
        return [], np.empty((0, 0), dtype=np.float32)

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

    prepared: list[tuple[dict, list[_SenseGroup], int, int]] = []
    texts_to_embed: list[str] = []

    for bucket in grouped_entries.values():
        sense_groups = _group_by_parent_gloss(bucket["senses"])
        if not sense_groups:
            continue
        start_idx = len(texts_to_embed)
        for grp in sense_groups:
            texts_to_embed.append(_format_group_embed_text(grp))
        end_idx = len(texts_to_embed)
        prepared.append((bucket, sense_groups, start_idx, end_idx))

    if not prepared:
        return [], np.empty((0, 0), dtype=np.float32)

    all_embeddings = np.asarray(embedder.embed(texts_to_embed), dtype=np.float32)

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


def _search_embedding_neighbors(
    cards: Sequence[ClusteredCard],
    emb: np.ndarray,
    config: PipelineConfig,
) -> dict[tuple[str, str], tuple[float, bool]]:
    """Find top-K near-synonym embedding pairs above threshold without materializing N x N."""
    n = len(cards)
    top_k = config.neighbor_top_k
    threshold = config.neighbor_sim_threshold
    chunk_size = config.neighbor_chunk_size
    edges: dict[tuple[str, str], tuple[float, bool]] = {}
    if top_k <= 0 or n <= 1:
        return edges

    lemmas = [c.lemma for c in cards]

    # Fast path via sentence_transformers.util.semantic_search on CUDA/PyTorch for larger catalogs
    if n >= 500:
        try:
            import torch  # type: ignore[import-not-found]
            from sentence_transformers.util import semantic_search  # type: ignore[import-not-found]

            use_cuda = config.device != "cpu" and torch.cuda.is_available()
            device = "cuda" if use_cuda else "cpu"
            dtype = torch.float16 if use_cuda else torch.float32
            emb_t = torch.from_numpy(emb).to(device=device, dtype=dtype)
            k_fetch = min(top_k + 12, n)
            with torch.inference_mode():
                hits = semantic_search(
                    emb_t,
                    emb_t,
                    query_chunk_size=chunk_size,
                    corpus_chunk_size=max(50_000, chunk_size),
                    top_k=k_fetch,
                )
            for row_idx, row_hits in enumerate(hits):
                row_lemma = lemmas[row_idx]
                src_id = cards[row_idx].card_id
                kept = 0
                for h in row_hits:
                    sim_raw = float(h["score"])
                    if sim_raw < threshold:
                        break
                    col_idx = int(h["corpus_id"])
                    if col_idx == row_idx or lemmas[col_idx] == row_lemma:
                        continue
                    dst_id = cards[col_idx].card_id
                    sim_val = round(max(-1.0, min(1.0, sim_raw)), 4)
                    prev = edges.get((src_id, dst_id))
                    if prev is None or sim_val > prev[0]:
                        edges[(src_id, dst_id)] = (sim_val, prev[1] if prev else False)
                    kept += 1
                    if kept >= top_k:
                        break
            del emb_t
            if use_cuda:
                torch.cuda.empty_cache()
            return edges
        except ImportError:
            pass

    # Concise chunked NumPy path (zero extra dependencies, exact for unit tests & CPU)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = emb[start:end] @ emb.T
        for local_i in range(end - start):
            row_idx = start + local_i
            row_sims = sims[local_i]
            row_lemma = lemmas[row_idx]
            src_id = cards[row_idx].card_id

            above = np.flatnonzero(row_sims >= threshold)
            if above.size == 0:
                continue
            filtered = [
                int(j)
                for j in above.tolist()
                if j != row_idx and lemmas[j] != row_lemma
            ]
            if not filtered:
                continue
            if len(filtered) > top_k:
                filt_arr = np.asarray(filtered, dtype=np.intp)
                top_local = np.argpartition(-row_sims[filt_arr], top_k - 1)[:top_k]
                top_indices = filt_arr[top_local]
                chosen = top_indices[np.argsort(-row_sims[top_indices])].tolist()
            else:
                chosen = sorted(filtered, key=lambda j: float(row_sims[j]), reverse=True)

            for j in chosen:
                dst_id = cards[j].card_id
                sim_val = round(float(max(-1.0, min(1.0, row_sims[j]))), 4)
                prev = edges.get((src_id, dst_id))
                if prev is None or sim_val > prev[0]:
                    edges[(src_id, dst_id)] = (sim_val, prev[1] if prev else False)

    return edges


def build_neighbor_graph(
    cards: Sequence[ClusteredCard],
    card_embeddings: np.ndarray,
    config: PipelineConfig = PipelineConfig(),
    *,
    oewn_synsets: Mapping[str, set[str]] | None = None,
    oewn_synsets_by_pos: Mapping[tuple[str, str], set[str]] | None = None,
) -> list[NeighborEdge]:
    """Build chunked near-synonym neighbor graph + Wiktionary & OEWN synset hard edges."""
    n = len(cards)
    if n <= 1:
        return []

    emb = np.asarray(card_embeddings, dtype=np.float32)
    if emb.shape[0] != n:
        raise ValueError(
            f"card_embeddings rows ({emb.shape[0]}) != number of cards ({n})"
        )

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    emb = emb / norms

    edges = _search_embedding_neighbors(cards, emb, config)

    # Union with Wiktionary explicit synonyms & OEWN synset co-members as symmetric hard edges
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
        for syn_lemma in card.synonyms:
            if syn_lemma == card.lemma:
                continue
            targets = lemma_pos_to_idx.get((syn_lemma, card.pos)) or lemma_to_idx.get(syn_lemma)
            if targets:
                for dst_idx in targets:
                    _add_hard_syn_edge(src_idx, dst_idx)

        if card.cluster_idx == 1 and (oewn_synsets_by_pos or oewn_synsets):
            if oewn_synsets_by_pos:
                for syn_lemma in oewn_synsets_by_pos.get((card.lemma, card.pos), ()):
                    if syn_lemma == card.lemma:
                        continue
                    for dst_idx in lemma_pos_to_idx.get((syn_lemma, card.pos), ()):
                        _add_hard_syn_edge(src_idx, dst_idx)
            elif oewn_synsets:
                for syn_lemma in oewn_synsets.get(card.lemma, ()):
                    if syn_lemma == card.lemma:
                        continue
                    targets = lemma_pos_to_idx.get((syn_lemma, card.pos)) or lemma_to_idx.get(syn_lemma)
                    if targets:
                        for dst_idx in targets:
                            _add_hard_syn_edge(src_idx, dst_idx)

    return [
        NeighborEdge(
            card_id=src_id,
            neighbor_card_id=dst_id,
            similarity=sim,
            is_wiktionary_syn=is_syn,
        )
        for (src_id, dst_id), (sim, is_syn) in sorted(edges.items())
    ]
