from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from kirtis.corpus.hunspell import HunspellDictionary

TRAINING = Path(__file__).resolve().parent.parent / "training"
sys.path.insert(0, str(TRAINING))  # the script imports its sibling build_word_dataset
_SPEC = importlib.util.spec_from_file_location("find_stress_conflicts", TRAINING / "find_stress_conflicts.py")
assert _SPEC is not None and _SPEC.loader is not None
fsc = importlib.util.module_from_spec(_SPEC)
sys.modules["find_stress_conflicts"] = fsc
_SPEC.loader.exec_module(fsc)

AFF = """SET UTF-8
FLAG num
SFX 1 Y 2
SFX 1 is iu is is:Masc_Sg_Inst
SFX 1 is io is is:Masc_Sg_Gen
SFX 2 Y 1
SFX 2 us iu us is:Masc_Sg_Inst
"""
DIC = "2\nsūris/1 po:noun is:Masc_Sg_Nom\nsūrus/2 po:adjective is:Masc_Sg_Nom\n"


def _rows(*pairs: tuple[str, int]) -> list:  # type: ignore[type-arg]
    return [fsc.Form(fsc.word_key(s), s, n) for s, n in pairs]


def test_conflicting_stem_stress_is_reported_with_both_sides() -> None:
    found = fsc.stem_conflict("sūris", _rows(("sū̃rio", 100), ("sū́riui", 5), ("sū́riams", 2)))
    assert found is not None
    assert [[f.stressed for f in side] for side in found.sides] == [["sū̃rio"], ["sū́riui", "sū́riams"]]
    assert found.freq == 107


def test_stress_moving_to_the_ending_is_not_a_conflict() -> None:
    # Accent class 3: the stem forms agree, the others are stressed on the ending.
    rows = _rows(("tróškulį", 9), ("tróškulio", 5), ("troškulyjè", 1), ("troškuliaĩ", 1))
    assert fsc.stem_conflict("troškulys", rows) is None


def test_too_few_forms_are_not_judged() -> None:
    assert fsc.stem_conflict("sūris", _rows(("sū̃rio", 1), ("sū́riui", 1))) is None


def test_collisions_name_the_other_lemma() -> None:
    d = HunspellDictionary(AFF, DIC)
    assert fsc.find_collisions(d, {"sūris": {"sūriu", "sūrio"}}) == {"sūris": {"sūriu": ["sūrus (adjective)"]}}


def test_load_nouns_skips_other_parts_of_speech(tmp_path: Path) -> None:
    rows = [
        {"word": "namas", "stressed": "nãmas", "lemma": "namas", "pos": "noun", "freq": 3},
        {"word": "bėga", "stressed": "bė́ga", "lemma": "bėgti", "pos": "verb", "freq": 3},
    ]
    (tmp_path / "word_stress_train.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tmp_path / "word_stress_dev.jsonl").write_text("", encoding="utf-8")
    assert list(fsc.load_nouns(tmp_path)) == ["namas"]
    with pytest.raises(FileNotFoundError, match="build_word_dataset"):
        fsc.load_nouns(tmp_path / "missing")


def test_dictionary_forms_cover_a_noun_the_lexicon_does_not_list() -> None:
    d = HunspellDictionary(AFF, DIC)
    assert fsc.dictionary_forms(d, "sūris") == {"sūris", "sūriu", "sūrio"}
    assert fsc.dictionary_forms(d, "sūrus") == set()  # an adjective
