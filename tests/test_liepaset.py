"""LIEPA prompt reference: notation conversion, alignment and merging across speakers (synthetic rows only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kirtis.liepaset import load_liepa_phrases, phrase_words, to_standard_notation
from kirtis.phonology import stress_of


@pytest.mark.parametrize(
    ("liepa", "standard"),
    [
        ("dírba", "dìrba"),  # mixed diphthong ir: LIEPA acute, standard grave
        ("púlti", "pùlti"),
        ("píenas", "píenas"),  # ie is a real acute
        ("dúona", "dúona"),
        ("výras", "výras"),
        ("namõ", "namõ"),
        ("namo", "namo"),
    ],
)
def test_to_standard_notation(liepa: str, standard: str) -> None:
    assert to_standard_notation(liepa) == standard


def test_phrase_words_aligns_and_converts() -> None:
    row = {"transcription": "Jis dirba namo.", "text_stressed_unicode_a": "Jìs dírba namo."}
    parsed = phrase_words(row)
    assert parsed is not None
    plain, ref = parsed
    assert plain == ["Jis", "dirba", "namo"]
    assert ref == ["Jìs", "dìrba", "namo"]
    assert stress_of(ref[2]) is None  # an unmarked word stays unmarked


def test_phrase_words_rejects_different_wording() -> None:
    assert phrase_words({"transcription": "Jis dirba", "text_stressed_unicode_a": "Jìs dìrbo"}) is None
    assert phrase_words({"transcription": "Jis dirba", "text_stressed_unicode_a": "Jìs"}) is None


def test_load_merges_speakers_and_drops_conflicting_marks(tmp_path: Path) -> None:
    rows = [
        {"transcription": "Vyras eina namo", "text_stressed_unicode_a": "Výras eĩna namõ", "fullname": "A", "filename": "0.wav"},
        {"transcription": "vyras eina namo", "text_stressed_unicode_a": "výras eĩna nãmo", "fullname": "B", "filename": "0.wav"},
        {"transcription": "Kitas sakinys", "text_stressed_unicode_a": "Kìtas kitaip", "fullname": "A", "filename": "1.wav"},
    ]
    path = tmp_path / "liepa.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    phrases, stats = load_liepa_phrases(path, download=False)
    assert stats["recordings"] == 3
    assert stats["recordings_misaligned"] == 1
    assert stats["unique_phrases"] == 1
    assert stats["words_unmarked_after_speaker_conflict"] == 1
    (ph,) = phrases
    assert ph["words"] == ["Vyras", "eina", "namo"]
    assert [stress_of(f) is not None for f in ph["reference"]] == [True, True, False]


def test_missing_file_is_an_error_without_download(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_liepa_phrases(tmp_path / "nope.jsonl", download=False)
