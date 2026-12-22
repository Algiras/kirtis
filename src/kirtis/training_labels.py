"""Alignment and quality filtering of weakly annotated Lithuanian stress labels."""

from __future__ import annotations

from typing import Any

from .phonology import stress_of, word_key

_TRUSTED_SOURCES = {"legacy", "cache", "vdu_nlp_services"}


def corpus_labels(tokens: list[str], records: list[dict[str, Any]]) -> list[str | None] | None:
    """Map marked VDU labels onto tokenizer inputs. Missing labels are unknown."""
    words = [
        record for record in records
        if record.get("is_word_token") and str(record.get("form") or "")[:1].isalpha()
    ]
    positions = [i for i, token in enumerate(tokens) if token[:1].isalpha()]
    if len(positions) != len(words):
        return None

    labels: list[str | None] = [None] * len(tokens)
    for i, record in zip(positions, words, strict=True):
        key = word_key(tokens[i])
        if key != word_key(record["form"]):
            return None
        form = record.get("stressed_form")
        if (
            record.get("stress_source") in _TRUSTED_SOURCES
            and form and stress_of(form) and word_key(form) == key
        ):
            labels[i] = form
    return labels
