from kirtis.phonology import (
    ACUTE,
    GRAVE,
    TILDE,
    apply_stress,
    kirtis_to_tts_hint,
    mark_word,
    match_case,
    normalize_kirtis,
    nucleus_groups,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    syllabify,
    syllable_caps_cue,
    text_to_ipa,
    valid_stress_cell,
    validate_kirtis,
    word_key,
    word_to_ipa,
)


def test_normalize_strip_and_apply():
    corrupted = "Ai\u0307\u0303tvaras ypati\u0307\u0300ngoje"
    cleaned = normalize_kirtis(corrupted)
    assert "\u0307" not in cleaned
    assert strip_kirtis(cleaned) == "Aitvaras ypatingoje"
    assert word_key("Pir̃kioje") == "pirkioje"

    placed = apply_stress("namas", 3, GRAVE)
    assert placed == "namàs"
    assert stress_of(placed) == (3, GRAVE)


def test_phonological_legality_and_validation():
    # Legal words pass with 0 issues
    assert validate_kirtis("plỹtų") == []
    assert validate_kirtis("nùšvietė") == []
    assert validate_kirtis("rañkos") == []
    assert validate_kirtis("Lietuvà") == []

    # Sonorant takes tilde after short vowel closed by consonant, never acute on bare consonant
    assert not valid_stress_cell("plytų", 1, ACUTE)  # pĺytų is illegal consonant stress
    issues = validate_kirtis("pĺytų")
    assert len(issues) == 1
    assert issues[0].code == "illegal_stress_cell"

    # Long vowel cannot take grave (short) mark
    assert validate_kirtis("ū\u0300kis")[0].code == "illegal_stress_cell"
    # Multiple stress marks flagged
    assert any(i.code == "multiple_marks" for i in validate_kirtis("nãmàs"))


def test_syllabification_and_cues():
    assert syllabify("Lietuva") == ["Lie", "tu", "va"]
    assert syllabify("žãlias") == ["žã", "lias"]
    assert syllabify("rañkos") == ["rañ", "kos"]
    assert syllabify("pir̃kioje") == ["pir̃", "kio", "je"]
    assert syllabify("džiaũgsmas") == ["džiaũg", "smas"]
    # Prefix-boundary hiatus
    assert syllabify("paimti") == ["pa", "im", "ti"]
    assert syllabify("išeiti") == ["iš", "ei", "ti"]

    assert syllable_caps_cue("pir̃kioje") == "PIR-kio-je"
    assert kirtis_to_tts_hint("Kaũkas") == "Kauukas"
    assert kirtis_to_tts_hint("Mòlės") == "Moolės"


def test_ipa_phonemizer():
    ipa = word_to_ipa("Lietuvà")
    assert ipa.startswith("lʲiə.")
    assert "ˈva" in ipa or "ˈʋa" in ipa
    narrow = word_to_ipa("bė́gti", narrow=True)
    # Regressive devoicing `g` -> `k` before `t` + falling acute contour
    assert "k" in narrow and "˥˩" in narrow
    # Regressive palatalization spread across consonant onset clusters (`šv` before `e`, `tr` before `e`)
    assert word_to_ipa("šventãjai").startswith("ʃʲʋʲɛn.")
    assert word_to_ipa("Trẽčias").startswith("ˈtʲrʲɛː.")
    # Mixed diphthong with tilde on sonorant keeps short vowel (`kal̃bos`)
    assert word_to_ipa("kal̃bos") == "ˈkal.boːs"
    assert "t͡ʃ" in word_to_ipa("čìa")
    sent_ipa = text_to_ipa("nãmas, 2026")
    assert "2026" in sent_ipa and "ˈnaː" in sent_ipa


def test_skip_and_case():
    assert should_skip_stress("123")
    assert should_skip_stress("UNESCO")
    assert should_skip_stress("YouTube")
    assert not should_skip_stress("Navickas")
    assert match_case("Lietuva", "lietuvà") == "Lietuvà"
    assert mark_word("vaikai", 1, "tilde") == "vaikaĩ"
    assert len(nucleus_groups("Lietuva")) == 3
    assert valid_stress_cell("aukštas", 0, ACUTE)
    assert valid_stress_cell("aukštas", 1, TILDE)


def test_split_sentences_keeps_initials_and_abbreviations_in_their_sentence():
    from kirtis.phonology import split_sentence_spans, split_sentences

    assert split_sentences("Kalbėjo A. Kubilius. Posėdis baigtas.") == [
        "Kalbėjo A. Kubilius.",
        "Posėdis baigtas.",
    ]
    one = "Tai įvyko 2004 m. gegužės 1 d. Vilniuje."
    assert split_sentences(one) == [one]
    assert split_sentences("Pirko obuolių, kriaušių ir kt. vaisių.") == ["Pirko obuolių, kriaušių ir kt. vaisių."]
    assert split_sentences("Kreipėsi į prof. Joną ir dr. Oną.") == ["Kreipėsi į prof. Joną ir dr. Oną."]
    assert split_sentences("Ar tikrai?  Taip! Gerai… Puiku...\nBaigta.") == [
        "Ar tikrai?",
        "Taip!",
        "Gerai…",
        "Puiku...",
        "Baigta.",
    ]
    assert split_sentences("  ") == []
    text = "Pirmas sakinys.\n\nAntras sakinys."
    assert [text[a:b] for a, b in split_sentence_spans(text)] == ["Pirmas sakinys.", "Antras sakinys."]
