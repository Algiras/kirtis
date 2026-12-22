"""Portable pronunciation records for Lithuanian TTS."""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Callable, Mapping
from typing import Any

from .liepaset import LIEPA_SOURCE, phrase_words
from .phonology import (
    ACUTE,
    GRAVE,
    TILDE,
    WORD_OR_NUM_RE,
    apply_stress,
    normalize_kirtis,
    nucleus_groups,
    stress_of,
    strip_kirtis,
    syllabify,
    word_key,
    word_to_ipa,
)

_ACCENTS = {GRAVE: "short", ACUTE: "acute", TILDE: "circumflex"}


def pronunciation_record(
    text: str,
    accented_text: str,
    *,
    source: str,
    utterance_id: str | None = None,
    original_text: str | None = None,
    reviewed_tokens: Mapping[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a JSON record. Offsets index the NFC, unaccented pronunciation input."""
    plain = unicodedata.normalize("NFC", strip_kirtis(text))
    accented = normalize_kirtis(accented_text)
    if unicodedata.normalize("NFC", strip_kirtis(accented)) != plain:
        raise ValueError("Accented text must preserve normalized input spelling and layout")

    review = dict(reviewed_tokens or {})
    tokens = []
    for span, marked in zip(
        WORD_OR_NUM_RE.finditer(plain), WORD_OR_NUM_RE.finditer(accented), strict=True
    ):
        word, form = span.group(), marked.group()
        stress = stress_of(form)
        annotation = review.pop(span.start(), {})
        status = "marked" if stress else "unknown" if word.isalpha() else "not_applicable"
        if annotation.get("stress_status") == "unstressed" and status == "unknown":
            status = "unstressed"
        elif "stress_status" in annotation and annotation["stress_status"] != status:
            raise ValueError(f"Stress status contradicts accented text at offset {span.start()}")
        alternatives = list(dict.fromkeys(normalize_kirtis(f) for f in annotation.get("alternatives", [])))
        if any(strip_kirtis(f) != word or stress_of(f) is None for f in alternatives):
            raise ValueError(f"Alternate pronunciation changes spelling or is unmarked at offset {span.start()}")
        syllables = syllabify(form) if word.isalpha() else []
        nuclei = nucleus_groups(word) if word.isalpha() else []
        tokens.append({
            "start": span.start(),
            "end": span.end(),
            "text": word,
            "accented": form,
            "syllables": [strip_kirtis(s) for s in syllables],
            "stress_syllable": next(
                (i for i, s in enumerate(syllables) if stress_of(s) is not None), None
            ),
            "stress_nucleus": next(
                (i for i, group in enumerate(nuclei) if stress and stress[0] in group), None
            ),
            "nucleus_count": len(nuclei),
            "accent": _ACCENTS.get(stress[1]) if stress else None,
            "ipa": word_to_ipa(form) if word.isalpha() else None,
            "stress_status": status,
            "alternatives": alternatives,
            "provenance": source,
        })

    if review:
        raise ValueError(f"Reviewed offsets are not token starts: {sorted(review)}")

    return {
        "schema_version": 1,
        "id": utterance_id,
        "language": "lt-LT",
        "original_text": text if original_text is None else original_text,
        "normalized_text": plain,
        "accented_text": accented,
        "tokens": tokens,
    }


def overlay_fragment(
    tokens: list[dict[str, Any]],
    start: int,
    end: int,
    stock_phonemes: str,
    mapper: Callable[[str, dict[str, Any]], str],
) -> str:
    """Map one occurrence at a time onto an engine that emits one phoneme piece per word."""
    selected = [token for token in tokens if start <= token["start"] and token["end"] <= end]
    pieces = stock_phonemes.split()
    if not pieces or len(selected) != len(pieces):
        return stock_phonemes
    return " ".join(
        mapper(piece, token) for piece, token in zip(pieces, selected, strict=True)
    )


def liepa_pronunciation_record(
    row: dict[str, Any], source_split: str, revision: str,
) -> dict[str, Any] | None:
    """Pair one LIEPA recording locator with the corpus's weak stress labels."""
    aligned = phrase_words(row)
    if aligned is None:
        return None
    plain, forms = aligned
    original = row["transcription"]
    normalized = normalize_kirtis(strip_kirtis(original))
    spans = list(WORD_OR_NUM_RE.finditer(normalized))
    word_spans = [span for span in spans if span.group().isalpha()]
    if [word_key(span.group()) for span in word_spans] != [word_key(w) for w in plain]:
        return None
    offset = 0
    pieces: list[str] = []
    for span, form in zip(word_spans, forms, strict=True):
        stress = stress_of(form)
        marked = apply_stress(span.group(), *stress) if stress else span.group()
        pieces.extend((normalized[offset:span.start()], marked))
        offset = span.end()
    pieces.append(normalized[offset:])
    filename = row["filepath"]
    group = hashlib.sha256(" ".join(word_key(w) for w in plain).encode()).hexdigest()[:20]
    bucket = int(group, 16) % 100
    recording = hashlib.sha256(filename.encode()).hexdigest()[:20]
    record = pronunciation_record(
        normalized, "".join(pieces), source="liepa-tts:variant-a:weak",
        original_text=original, utterance_id=f"liepa-{recording}",
    )
    record.update({
        "group": group,
        "split": "test" if bucket < 5 else "dev" if bucket < 10 else "train",
        "speaker": row["fullname"],
        "audio": {
            "dataset": LIEPA_SOURCE["repo"],
            "revision": revision,
            "source_split": source_split,
            "filename": filename,
            "source_id": row["id"],
            "license": "CC-BY-4.0",
        },
    })
    return record
