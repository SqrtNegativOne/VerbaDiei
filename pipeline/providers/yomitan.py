"""Yomitan dictionary ZIP provider (standard ``term_bank_*.json`` v3 format)."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
import json
from pathlib import Path
import re
from typing import Any
import zipfile

from pipeline.providers.base import (
    EXCLUDED_POS,
    PROPER_POS,
    DictionaryExtractionResult,
    RawEntry,
    RawSense,
    is_all_excluded_imputation_senses,
    is_non_lexical_sense,
    is_regular_inflection_of_any,
    is_transparent_derivative_entry,
    normalize_pos,
)

_TERM_BANK_RE = re.compile(r"^term_bank_(\d+)\.json$", re.IGNORECASE)
_IPA_READING_RE = re.compile(r"^\s*[/\[].+[/\]]\s*$")


def _flatten_structured_node(node: Any) -> str:
    """Recursively flatten a Yomitan structured-content node into clean plain text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        parts = [_flatten_structured_node(item) for item in node]
        return " ".join(p.strip() for p in parts if p and p.strip())
    if isinstance(node, dict):
        if "text" in node and isinstance(node["text"], str):
            return node["text"]
        if "content" in node:
            return _flatten_structured_node(node["content"])
    return ""


def _extract_structured_glosses(
    content: Any,
) -> list[tuple[str, str | None]]:
    """Extract ``(gloss, optional_example)`` pairs from Yomitan structured-content."""
    results: list[tuple[str, str | None]] = []

    def _visit(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            cleaned = " ".join(node.split())
            if cleaned:
                results.append((cleaned, None))
            return
        if isinstance(node, list):
            # If list contains structured list containers (`ol`/`ul`/`li`), visit each
            has_block = any(
                isinstance(x, dict) and x.get("tag") in {"ol", "ul", "li", "div"}
                for x in node
            )
            if has_block:
                for item in node:
                    _visit(item)
            else:
                text = " ".join(_flatten_structured_node(node).split())
                if text:
                    results.append((text, None))
            return
        if isinstance(node, dict):
            tag = str(node.get("tag") or "").lower()
            inner = node.get("content")
            if tag in {"ol", "ul"} and isinstance(inner, list):
                for li in inner:
                    _visit(li)
                return
            if tag == "li":
                # Separate example nodes (data.content == "example" or "examples") if present
                gloss_parts: list[str] = []
                example_text: str | None = None
                children = inner if isinstance(inner, list) else [inner]
                for child in children:
                    if isinstance(child, dict):
                        data = child.get("data")
                        data_role = (
                            str(data.get("content") or "").lower()
                            if isinstance(data, dict)
                            else ""
                        )
                        if "example" in data_role:
                            ex = " ".join(_flatten_structured_node(child).split())
                            if ex and example_text is None:
                                example_text = ex
                            continue
                    txt = " ".join(_flatten_structured_node(child).split())
                    if txt:
                        gloss_parts.append(txt)
                gloss = " ".join(gloss_parts).strip()
                if gloss:
                    results.append((gloss, example_text))
                return
            if tag == "div" and isinstance(inner, list):
                has_list = any(
                    isinstance(x, dict) and x.get("tag") in {"ol", "ul", "li"}
                    for x in inner
                )
                if has_list:
                    for item in inner:
                        _visit(item)
                    return
            text = " ".join(_flatten_structured_node(node).split())
            if text:
                results.append((text, None))

    _visit(content)
    return results


def _parse_glossary_items(glossary: Any) -> list[tuple[str, str | None]]:
    """Parse Yomitan v3 glossary list (strings, text objects, structured-content)."""
    if not isinstance(glossary, list):
        return []
    out: list[tuple[str, str | None]] = []
    for item in glossary:
        if isinstance(item, str):
            cleaned = " ".join(item.split())
            if cleaned:
                out.append((cleaned, None))
        elif isinstance(item, dict):
            item_type = str(item.get("type") or "").lower()
            if item_type == "text" and isinstance(item.get("text"), str):
                cleaned = " ".join(item["text"].split())
                if cleaned:
                    out.append((cleaned, None))
            elif item_type == "structured-content" and "content" in item:
                out.extend(_extract_structured_glosses(item["content"]))
            elif "content" in item:
                out.extend(_extract_structured_glosses(item["content"]))
    return out


def _infer_pos_and_tags(
    definition_tags: Any,
    rules: Any,
    term_tags: Any,
) -> tuple[str, tuple[str, ...]]:
    """Extract normalized POS and remaining tags from Yomitan tag fields."""
    raw_tokens: list[str] = []
    for field in (definition_tags, rules, term_tags):
        if isinstance(field, str) and field.strip():
            raw_tokens.extend(tok.strip().lower() for tok in field.split() if tok.strip())
        elif isinstance(field, list):
            for tok in field:
                if isinstance(tok, str) and tok.strip():
                    raw_tokens.append(tok.strip().lower())

    pos: str | None = None
    extra_tags: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        norm = normalize_pos(tok)
        if pos is None and (
            norm in {"noun", "verb", "adj", "adv", "prep", "conj", "intj", "pron", "det", "article"}
            or norm in EXCLUDED_POS
        ):
            pos = norm
            continue
        if tok not in seen:
            seen.add(tok)
            extra_tags.append(tok)

    return pos or "noun", tuple(extra_tags)


class YomitanZipProvider:
    """DictionaryProvider reading any standard Yomitan ``.zip`` dictionary (v3 term banks)."""

    name: str = "yomitan"

    def __init__(self, zip_path: str | Path, *, title: str | None = None) -> None:
        self.zip_path = Path(zip_path)
        self.title = title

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
        """Read ``term_bank_*.json`` entries from a Yomitan ``.zip`` archive."""
        if not self.zip_path.is_file():
            raise FileNotFoundError(f"Yomitan ZIP file not found: {self.zip_path}")

        allowed_set = {w.strip().lower() for w in allowed_lemmas if w and w.strip()}
        excluded_extra_set = {
            w.strip().lower() for w in excluded_extra_lemmas if w and w.strip()
        }

        inflections: dict[str, set[str]] = {}
        extra_lemmas: set[str] = set()
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        stats = {
            "records_read": 0,
            "skipped_proper_noun": 0,
            "skipped_excluded_pos": 0,
            "skipped_short_lemma": 0,
            "skipped_not_in_ghent": 0,
            "skipped_transparent_derivative": 0,
            "skipped_non_lexical_senses": 0,
            "skipped_extra_obsolete": 0,
            "skipped_extra_inflection": 0,
            "extra_entries_kept": 0,
            "entries_kept": 0,
        }

        provider_label = self.name
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            names = zf.namelist()
            if "index.json" in names and self.title is None:
                try:
                    idx_meta = json.loads(zf.read("index.json").decode("utf-8"))
                    if isinstance(idx_meta, dict) and idx_meta.get("title"):
                        provider_label = f"yomitan:{idx_meta['title']}"
                except Exception:
                    pass
            elif self.title:
                provider_label = f"yomitan:{self.title}"

            bank_files: list[tuple[int, str]] = []
            for fname in names:
                base = Path(fname).name
                m = _TERM_BANK_RE.match(base)
                if m:
                    bank_files.append((int(m.group(1)), fname))
            bank_files.sort()

            for _, bank_name in bank_files:
                raw_rows = json.loads(zf.read(bank_name).decode("utf-8"))
                if not isinstance(raw_rows, list):
                    continue
                for row in raw_rows:
                    if not isinstance(row, list) or len(row) < 6:
                        continue
                    stats["records_read"] += 1
                    expression = row[0]
                    reading = row[1] if len(row) > 1 else ""
                    def_tags = row[2] if len(row) > 2 else ""
                    rules = row[3] if len(row) > 3 else ""
                    glossary = row[5]
                    term_tags = row[7] if len(row) > 7 else ""

                    if not isinstance(expression, str):
                        continue
                    raw_word = expression.strip()
                    lemma_lower = raw_word.lower()
                    if not lemma_lower or " " in lemma_lower or len(lemma_lower) < 2:
                        stats["skipped_short_lemma"] += 1
                        continue

                    pos, sense_tags = _infer_pos_and_tags(def_tags, rules, term_tags)
                    if pos in PROPER_POS:
                        stats["skipped_proper_noun"] += 1
                        continue
                    if pos in EXCLUDED_POS:
                        stats["skipped_excluded_pos"] += 1
                        continue

                    is_extra = False
                    if lemma_lower not in allowed_set:
                        if (
                            extra_lemma_filter is not None
                            and lemma_lower not in excluded_extra_set
                            and len(lemma_lower) <= 24
                            and lemma_lower.isalpha()
                            and extra_lemma_filter(lemma_lower)
                        ):
                            is_extra = True
                        else:
                            stats["skipped_not_in_ghent"] += 1
                            continue

                    if is_extra and is_regular_inflection_of_any(lemma_lower, allowed_set):
                        stats["skipped_extra_inflection"] += 1
                        continue

                    parsed_glosses = _parse_glossary_items(glossary)
                    if not parsed_glosses:
                        continue

                    raw_senses: list[RawSense] = []
                    for gloss, ex in parsed_glosses:
                        cand = RawSense(
                            parent_gloss=None,
                            gloss=gloss,
                            example_sentence=ex,
                            tags=sense_tags,
                        )
                        if not is_non_lexical_sense(cand):
                            raw_senses.append(cand)

                    if not raw_senses:
                        stats["skipped_non_lexical_senses"] += 1
                        continue

                    if is_extra and is_all_excluded_imputation_senses(raw_senses):
                        stats["skipped_extra_obsolete"] += 1
                        continue

                    ipa: str | None = None
                    if isinstance(reading, str) and _IPA_READING_RE.match(reading):
                        ipa = reading.strip()

                    key = (lemma_lower, pos)
                    bucket = grouped.get(key)
                    if bucket is None:
                        grouped[key] = {
                            "lemma": lemma_lower,
                            "pos": pos,
                            "display_word": raw_word,
                            "ipa": ipa,
                            "senses": list(raw_senses),
                            "is_extra": is_extra,
                        }
                    else:
                        if raw_word == lemma_lower and bucket["display_word"] != lemma_lower:
                            bucket["display_word"] = raw_word
                        if bucket["ipa"] is None and ipa is not None:
                            bucket["ipa"] = ipa
                        existing_glosses = {s.gloss for s in bucket["senses"]}
                        for rs in raw_senses:
                            if rs.gloss not in existing_glosses:
                                bucket["senses"].append(rs)
                                existing_glosses.add(rs.gloss)

        entries: list[RawEntry] = []
        for bucket in grouped.values():
            lemma_lower = bucket["lemma"]
            senses = bucket["senses"]
            if exclude_transparent_derivatives and is_transparent_derivative_entry(
                lemma_lower,
                senses,
                (),
                allowed_set,
                oewn_derivations=oewn_derivations,
                prevalence_map=prevalence_map,
            ):
                stats["skipped_transparent_derivative"] += 1
                continue

            inflections.setdefault(lemma_lower, set()).add(lemma_lower)
            entries.append(
                RawEntry(
                    lemma=lemma_lower,
                    pos=bucket["pos"],
                    etymology_num=1,
                    ipa=bucket["ipa"],
                    senses=tuple(senses),
                    display_word=bucket["display_word"],
                )
            )
            stats["entries_kept"] += 1
            if bucket["is_extra"]:
                extra_lemmas.add(lemma_lower)
                stats["extra_entries_kept"] += 1

        return DictionaryExtractionResult(
            entries=entries,
            inflections=inflections,
            alt_spellings={},
            extra_lemmas=extra_lemmas,
            stats=stats,
            provider_name=provider_label,
        )
