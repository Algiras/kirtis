"""The bundled, human-reviewed stress overrides (`kirtis/data/overrides.json`)."""

import json
from pathlib import Path

import pytest

from kirtis import KirtisEngine
from kirtis.engine import OVERRIDES_PATH, UserLexicon
from kirtis.morphology import _upos_compatible
from kirtis.phonology import ACUTE, GRAVE, stress_of, word_key

SURIS_FORMS = [
    "sū́ris", "sū́rio", "sū́riui", "sū́rį", "sū́riu", "sū́ryje",
    "sū́riai", "sū́rių", "sū́riams", "sū́rius", "sū́riais", "sū́riuose",
]  # fmt: skip


def _engine(tmp_path: Path, **kwargs) -> KirtisEngine:  # type: ignore[no-untyped-def]
    return KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite", **kwargs)


def test_every_bundled_entry_is_sourced_and_loads() -> None:
    entries = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))["entries"]
    keys: list[str] = []
    for entry in entries:
        assert entry["lemma"] and entry["accent_class"] and entry["upos"], entry
        assert entry["sources"] and all(str(s).strip() for s in entry["sources"]), entry
        assert entry["forms"], entry
        keys.extend(word_key(w) for w in entry["forms"])
    assert len(keys) == len(set(keys)), "a word form is listed twice"
    # UserLexicon drops illegal or mismatched forms silently, so a typo shows up as a missing key.
    assert set(UserLexicon(OVERRIDES_PATH).keys()) == set(keys)


@pytest.mark.parametrize("form", SURIS_FORMS)
def test_suris_cheese_is_acute_in_every_case(tmp_path: Path, form: str) -> None:
    word = word_key(form)
    tok = _engine(tmp_path).accentuate(word).tokens[0]
    assert tok.source == "curated_override"
    assert stress_of(tok.kirtis) == (1, ACUTE)
    assert word_key(tok.kirtis) == word


def test_override_keeps_case_and_applies_without_user_lexicon(tmp_path: Path) -> None:
    res = _engine(tmp_path).accentuate("Sūrio kaina.", use_user_lexicon=False)
    assert stress_of(res.tokens[0].kirtis) == (1, ACUTE)
    assert res.tokens[0].kirtis[0] == "S"


def test_user_lexicon_beats_override(tmp_path: Path) -> None:
    tok = _engine(tmp_path, user_lexicon={"sūrio": "sū̃rio"}).accentuate("sūrio").tokens[0]
    assert tok.source == "user_lexicon"
    assert tok.kirtis != _engine(tmp_path).accentuate("sūrio").tokens[0].kirtis


def test_overrides_can_be_turned_off(tmp_path: Path) -> None:
    tok = _engine(tmp_path, overrides=False).accentuate("sūrio").tokens[0]
    assert tok.source != "curated_override"


@pytest.mark.parametrize(("tag", "source"), [("NOUN", "curated_override"), ("ADJ", "other")])
def test_override_needs_a_matching_part_of_speech(tmp_path: Path, tag: str, source: str) -> None:
    class Tagger:
        parsed_labels = [(tag, {})]

        def predict_tokens(self, tokens: list[str]) -> list[dict]:  # type: ignore[type-arg]
            row = {"pos_label": tag, "pos_conf": 1.0, "pos_probs": [1.0], "no_stress_prob": 0.0}
            return [{**row, "stress_probs": {(4, GRAVE): 1.0}} for _ in tokens]

    eng = KirtisEngine(mode="ensemble", lexicon_db=tmp_path / "none.sqlite")
    eng._litlat = eng._banano = Tagger()  # type: ignore[assignment]
    tok = eng.accentuate("sūriu").tokens[0]
    assert (tok.source == "curated_override") == (source == "curated_override")
    assert stress_of(tok.kirtis) == ((1, ACUTE) if source == "curated_override" else (4, GRAVE))


@pytest.mark.parametrize("upos", ["NOUN", "ADJ", "ADV", "VERB", "INTJ"])
def test_a_part_of_speech_matches_itself(upos: str) -> None:
    assert _upos_compatible(upos, upos)


def test_issue_4_words(tmp_path: Path) -> None:
    text = "Rudenį klieriką kankino troškulys, o troškulį numalšino vanduo. Rudeniui klierikas pasiruošė."
    res = _engine(tmp_path).accentuate(text)
    got = [t.kirtis for t in res.tokens if t.source == "curated_override"]
    assert got == ["Rùdenį", "kliẽriką", "troškulỹs", "tróškulį", "Rùdeniui", "kliẽrikas"]


def _stub_engine(tmp_path: Path, tag: str, no_stress: float, **kwargs) -> KirtisEngine:  # type: ignore[no-untyped-def]
    class Tagger:
        parsed_labels = [(tag, {})]

        def predict_tokens(self, tokens: list[str]) -> list[dict]:  # type: ignore[type-arg]
            row = {"pos_label": tag, "pos_conf": 1.0, "pos_probs": [1.0], "no_stress_prob": no_stress}
            return [{**row, "stress_probs": {(4, GRAVE): 1.0}} for _ in tokens]

    eng = KirtisEngine(mode="ensemble", lexicon_db=tmp_path / "none.sqlite", **kwargs)
    eng._litlat = eng._banano = Tagger()  # type: ignore[assignment]
    return eng


def test_override_applies_when_the_models_give_the_word_no_stress(tmp_path: Path) -> None:
    # 165 of the bundled forms are absent from the compiled lexicon, so nothing else exempts them from the skip
    tok = _stub_engine(tmp_path, "NOUN", 0.9).accentuate("sūrio").tokens[0]
    assert tok.source == "curated_override"
    assert stress_of(tok.kirtis) == (1, ACUTE)
    # an unlisted word with the same model output is still left bare
    assert _stub_engine(tmp_path, "NOUN", 0.9).accentuate("blorgas").tokens[0].source == "skip_unadapted"


def test_user_lexicon_applies_when_the_models_give_the_word_no_stress(tmp_path: Path) -> None:
    tok = _stub_engine(tmp_path, "NOUN", 0.9, user_lexicon={"blorgas": "blórgas"}).accentuate("blorgas").tokens[0]
    assert (tok.source, tok.kirtis) == ("user_lexicon", "blórgas")


def test_an_x_tag_does_not_block_an_override(tmp_path: Path) -> None:
    tok = _stub_engine(tmp_path, "X", 0.0).accentuate("sūrio").tokens[0]
    assert tok.source == "curated_override"


@pytest.mark.parametrize("form", ["aukštumas", "aukštumai", "aukštumą", "aukštumų"])
def test_spellings_shared_with_another_noun_are_not_overridden(form: str) -> None:
    # also forms of aukštùmas (2) "height"; both are nouns, so the part-of-speech check cannot separate them
    lex = UserLexicon(OVERRIDES_PATH)
    assert form not in lex
    assert "aukštumoje" in lex


@pytest.mark.parametrize("form", ["slogos", "aukštuma"])
def test_spellings_with_a_second_stress_in_another_case_are_left_to_grammar(form: str) -> None:
    # slogõs (gen. sg.) / slõgos (nom. pl.); aukštumà (nom. sg.) / áukštuma (ins. sg.)
    assert form not in UserLexicon(OVERRIDES_PATH)


def test_cli_and_helpers_can_turn_overrides_off(capsys: pytest.CaptureFixture[str]) -> None:
    from kirtis import accentuate, predict
    from kirtis.cli import main

    def cli_source(*flags: str) -> str:
        assert main(["accent", "--mode", "lexicon", "--json", *flags, "sūrio"]) == 0
        return str(json.loads(capsys.readouterr().out)["tokens"][0]["source"])

    assert cli_source() == "curated_override"
    assert cli_source("--no-overrides") != "curated_override"
    assert predict("sūrio", mode="lexicon").tokens[0].source == "curated_override"
    assert predict("sūrio", mode="lexicon", overrides=False).tokens[0].source != "curated_override"
    assert stress_of(accentuate("sūrio", mode="lexicon")) == (1, ACUTE)
    # without the layer the stress depends on the installed lexicon, so only the spelling is checked
    assert word_key(accentuate("sūrio", mode="lexicon", overrides=False)) == "sūrio"


@pytest.mark.parametrize("content", [None, "{not json", "[1, 2]"])
def test_an_unreadable_lexicon_file_warns(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "lexicon.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="lexicon.json"):
        assert len(UserLexicon(path)) == 0


def test_a_missing_bundled_overrides_file_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kirtis.engine.OVERRIDES_PATH", tmp_path / "overrides.json")
    with pytest.warns(RuntimeWarning, match="overrides.json"):
        eng = _engine(tmp_path)
    assert eng.accentuate("sūrio").tokens[0].source != "curated_override"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tą patį vakarą jis grįžo.", "pãtį"),
        ("Tą pačią dieną ji išvyko.", "pãčią"),
        ("Man pačiai įdomu.", "pãčiai"),
    ],
)
def test_pats_has_a_circumflex_on_the_stem(tmp_path: Path, text: str, expected: str) -> None:
    tok = next(t for t in _engine(tmp_path).accentuate(text).tokens if t.key == word_key(expected))
    assert (tok.kirtis, tok.source) == (expected, "curated_override")


def test_pacios_is_left_to_grammar(tmp_path: Path) -> None:
    # pačiõs (genitive singular) / pãčios (nominative plural)
    assert _engine(tmp_path).accentuate("pačios").tokens[0].source != "curated_override"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sunku prisiminti jo veidą.", "prisimiñti"),
        ("Prisiminkite šį vardą.", "Prisimiñkite"),
        ("Noriu jums priminti taisykles.", "primiñti"),
        ("Močiutė man primindavo pietus.", "primiñdavo"),
        ("Reikia atsiminti slaptažodį.", "atsimiñti"),
        ("Lengva įsiminti šį numerį.", "įsimiñti"),
        ("Nenusiminkite dėl nesėkmės.", "Nenusimiñkite"),
        ("Atminkite, kad laikas brangus.", "Atmiñkite"),
        ("Reikia ginti savo teises.", "gìnti"),
        ("Gink Dieve, pavėluosime.", "Gìnk"),
        ("Žmogus turi teisę gintis teisme.", "gìntis"),
        ("Apsiginkite patys.", "Apsigìnkite"),
    ],
)
def test_remember_and_defend_verbs(tmp_path: Path, text: str, expected: str) -> None:
    tok = next(t for t in _engine(tmp_path).accentuate(text).tokens if t.key == word_key(expected))
    assert (tok.kirtis, tok.source) == (expected, "curated_override")


@pytest.mark.parametrize("word", ["prisimintų", "primintų", "gintų", "apgintų"])
def test_conditional_that_is_also_a_participle_is_not_overridden(tmp_path: Path, word: str) -> None:
    # prisimiñtų "would remember" / prisimintų̃ įvykių "of remembered events"
    assert _engine(tmp_path).accentuate(word).tokens[0].source != "curated_override"
