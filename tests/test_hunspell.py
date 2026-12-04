from __future__ import annotations

from kirtis.corpus.hunspell import HunspellDictionary

AFF = """\
SET UTF-8
FLAG num
NEEDAFFIX 99
CIRCUMFIX 98
FULLSTRIP

AF 4
AF 1,99 # 1 noun stem
AF 2,99 # 2 verb stem
AF 3,99 # 3 participle stem: needs a second suffix
AF 5,98 # 4 form that exists only with the optative prefix

AM 6
AM po:noun
AM po:verb
AM is:Sg_Nom
AM is:Sg_Gen
AM is:Part
AM is:Optative

SFX 1 Y 3
SFX 1 as as . 3
SFX 1 as o [^i]as 4
SFX 1 ias io ias 4

SFX 2 Y 3
SFX 2 ti ti . 3
SFX 2 ti tas/3 . 5
SFX 2 ti na/4 . 3

SFX 3 Y 2
SFX 3 as as . 3
SFX 3 as o . 4

PFX 5 Y 1
PFX 5 0 te/4 . 6
"""

DIC = """\
4
namas/1\t1
kelias/1\t1
eiti/2\t2
ir
"""


def _forms(hd: HunspellDictionary, lemma: str) -> set[tuple[str, tuple[str, ...]]]:
    entry = next(e for e in hd.entries if e.word == lemma)
    return {(f.form, f.tags) for f in hd.expand_entry(entry)}


def test_suffix_rules_respect_conditions_and_carry_morphology() -> None:
    hd = HunspellDictionary(AFF, DIC)
    assert _forms(hd, "namas") == {("namas", ("Sg_Nom",)), ("namo", ("Sg_Gen",))}
    # `[^i]as` must not fire on `kelias`; the `ias` rule does.
    assert _forms(hd, "kelias") == {("kelias", ("Sg_Nom",)), ("kelio", ("Sg_Gen",))}
    pos = {f.lemma: f.pos for f in hd.expand()}
    assert pos["namas"] == "noun" and pos["eiti"] == "verb"


def test_needaffix_twofold_suffixes_and_circumfix() -> None:
    hd = HunspellDictionary(AFF, DIC)
    forms = _forms(hd, "eiti")
    assert forms == {
        ("eiti", ("Sg_Nom",)),
        ("eitas", ("Part", "Sg_Nom")),  # only through the second-level suffix
        ("eito", ("Part", "Sg_Gen")),
        ("teeina", ("Sg_Nom", "Optative")),  # circumfix: never the bare `eina`
    }
    assert hd.unsupported_depth == 0


def test_entries_without_flags_are_emitted_as_they_are() -> None:
    hd = HunspellDictionary(AFF, DIC)
    assert _forms(hd, "ir") == {("ir", ())}
    assert sum(1 for _ in hd.expand()) == 2 + 2 + 4 + 1
