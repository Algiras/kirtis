from kirtis.liepa3 import annotate_phon


def test_phon_annotation_transfers_stress_and_keeps_unmarked_words_unknown():
    record = annotate_phon("Gerai, padėjo.", "g' e-r a j+p a-d' Ee-j' oo")
    assert record is not None
    assert record["normalized_text"] == "Gerai, padėjo."
    assert record["accented_text"] == "Gerai, padė́jo."
    assert record["tokens"][0]["stress_status"] == "unknown"
    assert record["tokens"][1]["accent"] == "acute"


def test_phon_annotation_preserves_accent_distinctions():
    acute = annotate_phon("padėjo", "p a-d' Ee-j' oo")
    rising = annotate_phon("padėjo", "p a-d' eE-j' oo")
    assert acute is not None and rising is not None
    assert acute["tokens"][0]["stress_nucleus"] == rising["tokens"][0]["stress_nucleus"]
    assert acute["tokens"][0]["accent"] != rising["tokens"][0]["accent"]


def test_phon_annotation_rejects_unpaired_words():
    assert annotate_phon("gerai padėjo", "p a-d' Ee-j' oo") is None
