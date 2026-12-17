"""Composite DictionaryProvider combining primary, metadata, and fallback providers."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence

from pipeline.providers.base import (
    DictionaryExtractionResult,
    DictionaryProvider,
    RawEntry,
)


def _merge_alt_spellings(
    target: dict[str, list[str]],
    source: Mapping[str, tuple[str, ...]],
    *,
    limit: int = 4,
) -> None:
    for lemma, alts in source.items():
        bucket = target.setdefault(lemma, [])
        for alt in alts:
            if alt and alt not in bucket and len(bucket) < limit:
                bucket.append(alt)


def _merge_inflections(
    target: dict[str, set[str]],
    source: Mapping[str, set[str]],
) -> None:
    for form, lemmas in source.items():
        target.setdefault(form, set()).update(lemmas)


class CompositeProvider:
    """Combines a primary dictionary provider with metadata enrichment & fallback providers.

    Example:
        ``CompositeProvider(YomitanZipProvider(zip_path), fallbacks=[KaikkiProvider(kaikki)], metadata_providers=[KaikkiProvider(kaikki)])``
    """

    def __init__(
        self,
        primary: DictionaryProvider,
        *,
        fallbacks: Sequence[DictionaryProvider] = (),
        metadata_providers: Sequence[DictionaryProvider] = (),
    ) -> None:
        self.primary = primary
        self.fallbacks = tuple(fallbacks)
        self.metadata_providers = tuple(metadata_providers)
        names: list[str] = [primary.name]
        for prov in (*self.metadata_providers, *self.fallbacks):
            if prov.name not in names:
                names.append(prov.name)
        self.name = "+".join(names)

    def extract(
        self,
        allowed_lemmas: Collection[str],
        *,
        exclude_transparent_derivatives: bool = True,
        prevalence_map: Mapping[str, float] | None = None,
        oewn_derivations: Mapping[str, set[str]] | None = None,
        extra_lemma_filter: Callable[[str], bool] | None = None,
        excluded_extra_lemmas: Collection[str] = (),
    ) -> DictionaryExtractionResult:
        allowed_set = {w.strip().lower() for w in allowed_lemmas if w and w.strip()}

        primary_res = self.primary.extract(
            allowed_set,
            exclude_transparent_derivatives=exclude_transparent_derivatives,
            prevalence_map=prevalence_map,
            oewn_derivations=oewn_derivations,
            extra_lemma_filter=extra_lemma_filter,
            excluded_extra_lemmas=excluded_extra_lemmas,
        )

        entries: list[RawEntry] = list(primary_res.entries)
        inflections: dict[str, set[str]] = {
            k: set(v) for k, v in primary_res.inflections.items()
        }
        alt_acc: dict[str, list[str]] = {
            k: list(v) for k, v in primary_res.alt_spellings.items()
        }
        extra_lemmas: set[str] = set(primary_res.extra_lemmas)
        proper_noun_lemmas: set[str] = set(primary_res.proper_noun_lemmas)
        stats: dict[str, int] = dict(primary_res.stats)
        covered_lemmas: set[str] = {e.lemma for e in entries}

        # Cache extractions by provider id so a provider listed in both metadata & fallbacks runs once
        cached_results: dict[int, DictionaryExtractionResult] = {}

        def _run_secondary(prov: DictionaryProvider, target_lemmas: Collection[str]) -> DictionaryExtractionResult:
            pid = id(prov)
            if pid not in cached_results:
                # If also in metadata_providers, extract over full allowed_set + primary extra_lemmas
                in_meta = any(id(mp) == pid for mp in self.metadata_providers)
                query_lemmas = (allowed_set | extra_lemmas) if in_meta else target_lemmas
                cached_results[pid] = prov.extract(
                    query_lemmas,
                    exclude_transparent_derivatives=exclude_transparent_derivatives,
                    prevalence_map=prevalence_map,
                    oewn_derivations=oewn_derivations,
                    extra_lemma_filter=None,
                    excluded_extra_lemmas=excluded_extra_lemmas,
                )
            return cached_results[pid]

        # 1. Enrich primary entries from metadata providers (IPA, forms, categories, etym_bases, etc.)
        for meta_prov in self.metadata_providers:
            meta_res = _run_secondary(meta_prov, covered_lemmas)
            _merge_inflections(inflections, meta_res.inflections)
            _merge_alt_spellings(alt_acc, meta_res.alt_spellings)
            proper_noun_lemmas.update(meta_res.proper_noun_lemmas)

            by_lemma_pos: dict[tuple[str, str], RawEntry] = {}
            by_lemma: dict[str, RawEntry] = {}
            for me in meta_res.entries:
                by_lemma_pos.setdefault((me.lemma, me.pos), me)
                by_lemma.setdefault(me.lemma, me)

            enriched: list[RawEntry] = []
            for e in entries:
                src = by_lemma_pos.get((e.lemma, e.pos)) or by_lemma.get(e.lemma)
                if src is None:
                    enriched.append(e)
                    continue
                enriched.append(
                    RawEntry(
                        lemma=e.lemma,
                        pos=e.pos,
                        etymology_num=e.etymology_num,
                        ipa=e.ipa or src.ipa,
                        senses=e.senses,
                        synonyms=tuple(dict.fromkeys((*e.synonyms, *src.synonyms))),
                        display_word=e.display_word or src.display_word,
                        categories=tuple(dict.fromkeys((*e.categories, *src.categories))),
                        translation_count=max(e.translation_count, src.translation_count),
                        notable_forms=e.notable_forms or src.notable_forms,
                        etym_bases=tuple(dict.fromkeys((*e.etym_bases, *src.etym_bases))),
                    )
                )
            entries = enriched

        # 2. Fill missing allowed lemmas from fallback providers in order
        for fb_prov in self.fallbacks:
            missing = allowed_set - covered_lemmas
            if not missing:
                break
            fb_res = _run_secondary(fb_prov, missing)
            _merge_inflections(inflections, fb_res.inflections)
            _merge_alt_spellings(alt_acc, fb_res.alt_spellings)
            proper_noun_lemmas.update(fb_res.proper_noun_lemmas)
            added = 0
            for fe in fb_res.entries:
                if fe.lemma in missing:
                    entries.append(fe)
                    covered_lemmas.add(fe.lemma)
                    added += 1
            stats[f"fallback_{fb_prov.name}_entries"] = added
            stats["entries_kept"] = len(entries)

        provider_names: list[str] = [primary_res.provider_name or self.primary.name]
        for res in cached_results.values():
            pn = res.provider_name
            if pn and pn not in provider_names:
                provider_names.append(pn)

        alt_spellings = {k: tuple(v[:4]) for k, v in alt_acc.items() if v}
        return DictionaryExtractionResult(
            entries=entries,
            inflections=inflections,
            alt_spellings=alt_spellings,
            extra_lemmas=extra_lemmas,
            proper_noun_lemmas=proper_noun_lemmas,
            stats=stats,
            provider_name="+".join(provider_names),
        )
