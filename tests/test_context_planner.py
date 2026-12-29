import pytest

from kirtis.context_planner import plan_sentence, planned_record
from kirtis.tts_input import piper_phonemes


class Lexicon:
    def lookup(self, word):
        if word != "aukštą":
            return None
        return {
            "variants": [
                {
                    "form": form,
                    "count": 10,
                    "sigs": [[pos, {"Case": "Acc", "Gender": "Masc", "Number": "Sing"}, 9]],
                }
                for pos, form in (("ADJ", "áukštą"), ("NOUN", "aũkštą"))
            ]
        }


def test_floor_and_height_in_one_sentence():
    text = "Į antrą aukštą, pro aukštą langą."
    words = "Į̃ añtrą áukštą prò áukštą lángą".split()
    tags = [
        (w, p, "Case=Acc|Gender=Masc|Number=Sing")
        for w, p in zip(
            "Į antrą aukštą pro aukštą langą".split(),
            "ADP ADJ ADJ ADP ADJ NOUN".split(),
            strict=True,
        )
    ]
    rec, ds = planned_record(text, words, tags, Lexicon())
    assert ds[2].marked == "aũkštą"
    assert ds[4].marked == "áukštą"
    locked, _ = planned_record(text, words, tags, Lexicon(), locked={2})
    assert piper_phonemes(rec) != piper_phonemes(locked)


def test_refuse_misaligned_tags():
    with pytest.raises(ValueError):
        plan_sentence("aukštą", ["áukštą"], [("namą", "NOUN", "")], Lexicon())


def test_ambiguous_without_context_preserves_prediction():
    assert (
        plan_sentence("aukštą", ["áukštą"], [("aukštą", "ADJ", "")], Lexicon())[0].marked
        == "áukštą"
    )
