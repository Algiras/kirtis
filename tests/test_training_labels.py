from kirtis.backends.banano import decode_word, stress_distribution
from kirtis.training_labels import corpus_labels


def test_corpus_labels_mask_fallback_and_unknown_marks() -> None:
    records = [
        {"form": "namas", "stressed_form": "nãmas", "stress_source": "legacy", "is_word_token": True},
        {"form": "čia", "stressed_form": "čià", "stress_source": "phonology_engine", "is_word_token": True},
        {"form": "ir", "stressed_form": "ir", "stress_source": "legacy", "is_word_token": True},
    ]
    assert corpus_labels(["namas", ",", "čia", "ir"], records) == ["nãmas", None, None, None]
    assert corpus_labels(["namo", ",", "čia", "ir"], records) is None


def test_decoder_uses_same_threshold_without_consulting_reference() -> None:
    probs = [0.4, 0.0, 0.0, 0.35, 0.0, 0.25, 0.0]
    accented, _confidence = decode_word("namas", stress_distribution("namas", probs))
    assert accented == "nãmas"
    accented, _confidence = decode_word("namas", stress_distribution("namas", [0.8, 0.0, 0.0, 0.2]))
    assert accented == "namas"
