"""The opt-in `lexicon` fusion profile: trust the lexicon more when the tagger agrees with its reading."""

import json
import sqlite3
from pathlib import Path

import pytest

from kirtis import KirtisEngine
from kirtis.morphology import reading_in_lexicon
from kirtis.phonology import GRAVE, TILDE, stress_of

INF = [{"form": "supràsti", "count": 5, "sigs": [["VERB", {"VerbForm": "Inf"}, 5], ["VERB", {}, 1]]}]
ADJ = [{"form": "giliám", "count": 1, "sigs": [["ADJ", {"Case": "Dat"}, 1]]}]


@pytest.mark.parametrize(
    ("variants", "upos", "feats", "expected"),
    [
        (INF, "VERB", {"VerbForm": "Inf"}, True),
        (INF, "VERB", {"VerbForm": "Part"}, False),
        (INF, "NOUN", {}, False),
        (ADJ, "ADJ", {"Case": "Nom"}, True),
        ([{"sigs": [["NOUN", {"Case": "Gen"}, 2]]}], "PROPN", {}, True),
        # No recorded part of speech, so nothing to contradict the tagger
        ([{"sigs": [["X", {}, 1]]}], "ADV", {}, True),
        ([{"sigs": [["NOUN", {}, 1]]}], "NOUN", {"Case": "Gen"}, True),
        ([], "NOUN", {}, True),
        # puoštos is stored only as puõštos, a verb without features; puoštõs is the participle
        ([{"sigs": [["VERB", {}, 2]]}], "VERB", {"VerbForm": "Part"}, False),
        ([{"sigs": [["VERB", {}, 2]]}], "VERB", {}, False),
        ([{"sigs": [["AUX", {}, 2]]}], "AUX", {}, False),
    ],
)
def test_reading_in_lexicon(variants: list, upos: str, feats: dict, expected: bool) -> None:  # type: ignore[type-arg]
    assert reading_in_lexicon(variants, upos, feats) is expected


def _lexicon(path: Path) -> Path:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE words (word TEXT PRIMARY KEY, is_homograph INTEGER, total_count INTEGER, "
        "default_form TEXT, default_lemma TEXT, variants_json TEXT)"
    )
    con.execute("CREATE TABLE lemmas (lemma TEXT, upos TEXT, accent_class TEXT, canonical_form TEXT)")
    variants = [{"form": "ramùnas", "lemma": "ramunas", "count": 2, "sigs": [["NOUN", {"Case": "Nom"}, 2]]}]
    con.execute("INSERT INTO words VALUES ('ramunas', 0, 2, 'ramùnas', 'ramunas', ?)", (json.dumps(variants),))
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize(
    ("profile", "tag", "expected"),
    [
        ("default", "NOUN", (1, TILDE)),
        ("lexicon", "NOUN", (3, GRAVE)),
        ("lexicon", "ADJ", (1, TILDE)),
    ],
)
def test_confident_model_against_lexicon(tmp_path: Path, profile: str, tag: str, expected: tuple[int, str]) -> None:
    class Model:
        parsed_labels = [(tag, {})]

        def predict_tokens(self, tokens: list[str]) -> list[dict]:  # type: ignore[type-arg]
            probs = {(1, TILDE): 0.97, (3, GRAVE): 0.03}
            row = {"pos_label": tag, "pos_conf": 1.0, "pos_probs": [1.0], "no_stress_prob": 0.0, "stress_probs": probs}
            return [dict(row) for _ in tokens]

    eng = KirtisEngine(mode="ensemble", lexicon_db=_lexicon(tmp_path / "lex.sqlite"), fusion_profile=profile)
    eng._litlat = eng._banano = Model()  # type: ignore[assignment]
    assert stress_of(eng.accentuate("ramunas").tokens[0].kirtis) == expected
