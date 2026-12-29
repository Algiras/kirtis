"""Spellings whose readings share their grammar (`kirtis/data/lexical_homographs.json`): reported with every reading."""

import json
from pathlib import Path

import pytest

from kirtis import KirtisEngine
from kirtis.engine import (
    LEXICAL_HOMOGRAPHS_PATH,
    OVERRIDES_PATH,
    UserLexicon,
    load_lexical_homographs,
)
from kirtis.morphology import HOMOGRAPH_PARADIGMS
from kirtis.phonology import stress_of, validate_kirtis, word_key


def _engine(tmp_path: Path, **kwargs) -> KirtisEngine:  # type: ignore[no-untyped-def]
    return KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite", **kwargs)


def _token(eng: KirtisEngine, text: str, word: str):  # type: ignore[no-untyped-def]
    return next(t for t in eng.accentuate(text).tokens if t.key == word_key(word))


def test_every_entry_is_sourced_legal_and_ambiguous() -> None:
    entries = json.loads(LEXICAL_HOMOGRAPHS_PATH.read_text(encoding="utf-8"))["entries"]
    words = [entry["word"] for entry in entries]
    assert len(words) == len(set(words)), "a spelling is listed twice"
    for entry in entries:
        assert entry["sources"] and all(str(s).strip() for s in entry["sources"]), entry
        readings = entry["readings"]
        assert len({stress_of(r["kirtis"]) for r in readings}) >= 2, entry
        assert len({r["lemma"] for r in readings}) >= 2, entry
        for r in readings:
            assert word_key(r["kirtis"]) == entry["word"], r
            assert validate_kirtis(r["kirtis"]) == [], r
            assert r["lemma"] and r["gloss"], r
    # The loader drops what it cannot use, so a typo shows up as a missing key
    assert set(load_lexical_homographs(LEXICAL_HOMOGRAPHS_PATH)) == set(words)
    # An override or a paradigm rule already decides these spellings
    assert not set(words) & set(UserLexicon(OVERRIDES_PATH).keys())
    assert not set(words) & set(HOMOGRAPH_PARADIGMS)


@pytest.mark.parametrize(
    ("text", "word", "readings"),
    [
        ("Vakare jis klausė muzikos.", "klausė", {"kláusė": "klausti", "klaũsė": "klausyti"}),
        ("Kasmet nuo šios ligos miršta tūkstančiai.", "miršta", {"mìršta": "mirti", "mir̃šta": "miršti"}),
        ("Gydytojas apžiūrėjo abiejų kelių traumas.", "kelių", {"kẽlių": "kelis", "kelių̃": "kelias"}),
        ("Rūsyje stovėjo dešimt alaus statinių.", "statinių", {"statìnių": "statinė", "statinių̃": "statinys"}),
    ],
)
def test_token_is_flagged_and_lists_every_reading(tmp_path: Path, text: str, word: str, readings: dict[str, str]) -> None:
    tok = _token(_engine(tmp_path), text, word)
    assert tok.homograph
    listed = {v["kirtis"]: v for v in tok.variants}
    for form, lemma in readings.items():
        assert listed[form]["lemma"] == lemma
        assert lemma in tok.note
    if tok.kirtis in readings:
        assert tok.lemma == readings[tok.kirtis]


def test_without_overrides_the_prediction_itself_does_not_change(tmp_path: Path) -> None:
    text = "Mokytojas klausė mokinių, ar jie suprato. Jam skauda kairiajame kelyje."
    eng = _engine(tmp_path, overrides=False)
    with_list = eng.accentuate(text)
    eng.lexical_homographs = {}
    without = eng.accentuate(text)
    assert with_list.text == without.text
    assert [t.kirtis for t in with_list.tokens] == [t.kirtis for t in without.tokens]
    assert not next(t for t in without.tokens if t.key == "klausė").homograph


def test_readings_keep_the_case_of_the_word(tmp_path: Path) -> None:
    tok = _token(_engine(tmp_path), "Klausė visi.", "klausė")
    assert {"Kláusė", "Klaũsė"} <= {v["kirtis"] for v in tok.variants}


def test_other_words_are_not_flagged(tmp_path: Path) -> None:
    tok = _token(_engine(tmp_path), "Jis klausė muzikos.", "muzikos")
    assert not tok.homograph
    assert tok.note == ""


@pytest.mark.parametrize("content", [None, "{not json", "[1, 2]"])
def test_an_unreadable_file_warns_and_flags_nothing(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "lexical.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.warns(RuntimeWarning):
        assert load_lexical_homographs(path) == {}


def test_token_is_marked_ambiguous(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    assert _token(eng, "Jis klausė mokinių.", "klausė").ambiguous
    assert not _token(eng, "Jis klausė muzikos.", "muzikos").ambiguous


@pytest.mark.parametrize(("language", "banned"), [("en", ("CORRECT", "TRAP")), ("lt", ("TEISINGA", "SPĄSTAI"))])
def test_watchlist_gives_both_readings_and_calls_neither_a_trap(tmp_path: Path, language: str, banned: tuple[str, str]) -> None:
    plan = _engine(tmp_path).build_adversarial_audit(["Mokytojas klausė mokinių, ar jie suprato."], language=language)
    # The guess is not presented as the expected pronunciation, and no TTS hint pushes towards it
    assert not any(t.key == "klausė" for t in plan.targets)
    assert "klausė" not in plan.stress_hints
    assert all("klausė" not in hints for hints in plan.sentence_stress_hints)
    (entry,) = [a for a in plan.ambiguous if a["key"] == "klausė"]
    assert {r["kirtis"]: r["lemma"] for r in entry["readings"]} == {"kláusė": "klausti", "klaũsė": "klausyti"}
    (line,) = [ln for ln in plan.adversarial_guide.splitlines() if ln.startswith("- klausė")]
    assert "kláusė" in line and "klaũsė" in line
    assert not any(word in line for word in banned)
    assert plan.to_dict()["ambiguous"] == plan.ambiguous


SAME_FORM = [
    ("Senelis klūpojo ant kelių.", "kelių", "kelių̃", "kelis", "kelỹs", "4"),
    ("Jam skauda kairiajame kelyje.", "kelyje", "kelyjè", "kelis", "kelỹs", "4"),
    ("Jis klūpojo ant grindų abiem keliais.", "keliais", "keliaĩs", "kelis", "kelỹs", "4"),
    ("Senelei skauda keliai.", "keliai", "keliaĩ", "kelis", "kelỹs", "4"),
    ("Parduotuvėje daug gražių audinių.", "audinių", "audinių̃", "audinė", "audinė̃", "3a"),
]


@pytest.mark.parametrize(("text", "word", "form", "lemma", "headword", "accent_class"), SAME_FORM)
def test_a_form_shared_with_a_variant_headword_says_so(
    tmp_path: Path, text: str, word: str, form: str, lemma: str, headword: str, accent_class: str
) -> None:
    tok = _token(_engine(tmp_path), text, word)
    listed = {v["kirtis"]: v for v in tok.variants}
    (also,) = listed[form]["also"]
    assert (also["lemma"], also["headword"], also["accent_class"]) == (lemma, headword, accent_class)
    assert also["source"] == "LKŽ" and also["note"].startswith("DŽ")
    assert f"{form} also {lemma}, as {headword} ({accent_class}) in LKŽ" in tok.note
    # Only that reading carries it, and it does not change which one is written or how sure kirtis is
    assert [v["kirtis"] for v in tok.variants if v.get("also")] == [form]


def test_a_variant_headword_does_not_change_the_choice(tmp_path: Path) -> None:
    text = "Senelis klūpojo ant kelių. Šalyje trūksta gerų kelių. Parduotuvėje daug gražių audinių."
    eng = _engine(tmp_path)
    with_also = eng.accentuate(text)
    for readings in eng.lexical_homographs.values():
        for r in readings:
            r.pop("also", None)
    without = eng.accentuate(text)
    assert with_also.text == without.text
    fields = ("kirtis", "source", "confidence", "lemma", "ambiguous")
    assert [[getattr(t, f) for f in fields] for t in with_also.tokens] == [[getattr(t, f) for f in fields] for t in without.tokens]


def test_every_variant_headword_belongs_to_another_reading() -> None:
    entries = json.loads(LEXICAL_HOMOGRAPHS_PATH.read_text(encoding="utf-8"))["entries"]
    loaded = load_lexical_homographs(LEXICAL_HOMOGRAPHS_PATH)
    found = set()
    for entry in entries:
        for raw, r in zip(entry["readings"], loaded[entry["word"]], strict=True):
            # The loader drops an item with a missing field, so a typo shows up here
            assert len(raw.get("also") or []) == len(r["also"]), raw
            for also in r["also"]:
                assert also["lemma"] in {o["lemma"] for o in entry["readings"]} - {r["lemma"]}, also
                assert validate_kirtis(also["headword"]) == [] and stress_of(also["headword"]), also
                found.add(entry["word"])
    assert found == {word for _, word, *_ in SAME_FORM}


def test_an_incomplete_variant_headword_is_dropped(tmp_path: Path) -> None:
    good = {"lemma": "kelis", "headword": "kelỹs", "accent_class": "4", "source": "LKŽ"}
    also = [good, {"lemma": "kelis"}, "kelỹs", {**good, "headword": "kelys"}, {**good, "source": " "}]
    readings = [{"kirtis": "kẽlių", "lemma": "kelis", "gloss": "knees"}, {"kirtis": "kelių̃", "lemma": "kelias", "gloss": "roads", "also": also}]
    path = tmp_path / "lexical.json"
    path.write_text(json.dumps({"entries": [{"word": "kelių", "readings": readings}]}), encoding="utf-8")
    assert [r["also"] for r in load_lexical_homographs(path)["kelių"]] == [[], [good]]


def test_watchlist_names_the_variant_headword(tmp_path: Path) -> None:
    plan = _engine(tmp_path).build_adversarial_audit(["Šalyje trūksta gerų kelių."], language="en")
    (entry,) = plan.ambiguous
    assert {r["kirtis"]: [a["headword"] for a in r.get("also", [])] for r in entry["readings"]} == {"kelių̃": ["kelỹs"], "kẽlių": []}
