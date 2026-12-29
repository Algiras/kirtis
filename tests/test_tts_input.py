import pytest

from kirtis.tts import pronunciation_record
from kirtis.tts_input import phone_tokens, piper_phonemes


def record(plain, marked):
    return pronunciation_record(plain, marked, source="fixture")


def test_accent_on_same_syllable_has_distinct_model_input():
    acute = record("padėjo", "padė́jo")
    circumflex = record("padėjo", "padė̃jo")
    assert acute["tokens"][0]["ipa"] == circumflex["tokens"][0]["ipa"]
    assert phone_tokens(acute) != phone_tokens(circumflex)
    assert piper_phonemes(acute) != piper_phonemes(circumflex)
    assert "<acute>" in phone_tokens(acute)
    assert "<circumflex>" in phone_tokens(circumflex)


def test_same_accent_moves_with_the_stressed_syllable():
    initial = phone_tokens(record("namo", "nãmo"))
    final = phone_tokens(record("namo", "namõ"))
    assert initial.index("<circumflex>") < initial.index("<syllable>")
    assert final.index("<circumflex>") > final.index("<syllable>")


def test_input_keeps_phone_modifiers_and_punctuation():
    result = phone_tokens(record("Padėjo, ar ne?", "Padė́jo, ar nè?"))
    assert "ʲ" in result and "ː" in result
    assert "<short>" in result
    assert "," in result and "?" == result[-1]
    assert "<syllable>" in result


def test_inconsistent_pronunciation_raises():
    row = record("padėjo", "padė́jo")
    row["tokens"][0]["accent"] = None
    with pytest.raises(ValueError, match="stress"):
        phone_tokens(row)
