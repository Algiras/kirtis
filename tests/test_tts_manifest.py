from kirtis.tts import pronunciation_record


def test_manifest_keeps_offsets_and_pitch_accent() -> None:
    record = pronunciation_record("Šios kalbos.", "Šiõs kalbõs.", source="draft")
    target = record["tokens"][1]
    assert record["normalized_text"][target["start"]:target["end"]] == "kalbos"
    assert target["stress_syllable"] == 1
    assert target["accent"] == "circumflex"
    assert target["syllables"] == ["kal", "bos"]
    assert target["provenance"] == "draft"


def test_manifest_rejects_changed_spelling() -> None:
    import pytest

    with pytest.raises(ValueError, match="spelling"):
        pronunciation_record("Namas.", "Namo.", source="draft")


def test_reginute_mapping_retains_occurrences_and_falls_back_on_count_mismatch() -> None:
    from kirtis.tts import overlay_fragment

    text = "Namo langai, eik namo."
    record = pronunciation_record(text, "Nãmo langai, eik namõ.", source="draft")
    fragment = "eik namo."
    end = len(text)
    start = end - len(fragment)
    tokens = record["tokens"]
    calls = []

    def mapper(piece, token):
        calls.append((piece, token["text"], token["stress_nucleus"]))
        return piece.upper()

    assert overlay_fragment(tokens, start, end, "eik namo.", mapper) == "EIK NAMO."
    assert calls == [("eik", "eik", None), ("namo.", "namo", 1)]
    assert overlay_fragment(tokens, start, end, "unexpected", mapper) == "unexpected"


def test_liepa_links_recording_and_groups_same_prompt_across_speakers() -> None:
    from kirtis.tts import liepa_pronunciation_record

    row = {
        "transcription": "Vyras dirba.", "text_stressed_unicode_a": "Výras dírba.",
        "filepath": "corpus/SpeakerA/42.wav", "fullname": "Speaker A", "id": 42,
    }
    record = liepa_pronunciation_record(row, "train", "pinned")
    assert record is not None
    assert record["accented_text"] == "Výras dìrba."
    assert record["audio"]["filename"] == "corpus/SpeakerA/42.wav"
    assert record["audio"]["source_split"] == "train"
    other = liepa_pronunciation_record({**row, "fullname": "Speaker B"}, "test", "pinned")
    assert other is not None
    assert (record["group"], record["split"]) == (other["group"], other["split"])
    assert liepa_pronunciation_record({**row, "transcription": "Visai kitaip."}, "train", "pinned") is None


def test_liepa_preserves_transcript_case_when_reference_changes_it() -> None:
    from kirtis.tts import liepa_pronunciation_record

    row = {
        "transcription": "į vilnių", "text_stressed_unicode_a": "į Vìlnių",
        "filepath": "vilnius.wav", "fullname": "Speaker A", "id": 42,
    }
    record = liepa_pronunciation_record(row, "train", "pinned")
    assert record is not None
    assert record["accented_text"] == "į vìlnių"


def test_reviewed_variants_and_confirmed_no_stress_are_explicit() -> None:
    record = pronunciation_record(
        "Tai namo.", "Tai namõ.", source="review",
        reviewed_tokens={0: {"stress_status": "unstressed"}, 4: {"alternatives": ["nãmo"]}},
    )
    assert record["tokens"][0]["stress_status"] == "unstressed"
    assert record["tokens"][1]["stress_status"] == "marked"
    assert record["tokens"][1]["alternatives"] == ["nãmo"]
    unknown = pronunciation_record("Tai.", "Tai.", source="test")
    assert unknown["tokens"][0]["stress_status"] == "unknown"


def test_contrast_preserves_text_and_changes_only_target_stress() -> None:
    from kirtis.tts_contrast import contrast_pair

    rec = pronunciation_record("Namo langai.", "Nãmo langaĩ.", source="liepa", utterance_id="x")
    result = contrast_pair(rec, 0)
    assert result is not None
    assert result["preferred"]["accented_text"] == "Nãmo langaĩ."
    assert result["contrast"]["normalized_text"] == rec["normalized_text"]
    assert result["contrast"]["tokens"][0]["stress_nucleus"] == 1
    assert result["contrast"]["tokens"][1] == rec["tokens"][1]
    assert result["target_index"] == 0


def test_audio_gate_abstains_when_detector_cannot_verify_contrast() -> None:
    from kirtis.tts_contrast import pair_verdict

    rec = pronunciation_record("Namo langai.", "Nãmo langaĩ.", source="liepa", utterance_id="x")
    from kirtis.tts_contrast import contrast_pair

    pair = contrast_pair(rec, 0)
    assert pair is not None
    outcomes = [
        {"i": 0, "word": "Nãmo", "best_form": "nãmo", "verdict": "match", "t0": 0.1, "t1": 0.5},
        {"i": 0, "word": "Nãmo", "best_form": "namõ", "verdict": "mismatch", "kind": "stress_position", "t0": 0.1, "t1": 0.5},
    ]
    other = {"i": 1, "word": "langaĩ"}
    positive = {"words": [outcomes[0], other]}
    negative = {"words": [outcomes[1], other]}
    assert pair_verdict(pair, positive, negative) == "supported"
    assert pair_verdict(pair, positive, {"words": []}) == "unscored"
    assert pair_verdict(pair, positive, positive) == "contrast_not_realized"


def test_source_consensus_resolves_context_and_abstains_on_ambiguous_isolated_word() -> None:
    from kirtis.tts_sources import SourcePronunciations

    sources = SourcePronunciations(["Namo langai.", "Eik namo.", "Namo"])
    for plain, marked in [("Namo langai.", "Nãmo langaĩ."), ("Eik namo.", "Eĩk namõ.")]:
        sources.add(pronunciation_record(plain, marked, source="liepa"), contextual=True)
    sources.add(pronunciation_record("namo", "nãmo", source="g2p"), contextual=False)
    assert sources.resolve("Namo langai.")["accented_text"] == "Nãmo langaĩ."
    assert sources.resolve("Eik namo.")["accented_text"] == "Eĩk namõ."
    assert sources.resolve("Namo")["tokens"][0]["stress_status"] == "unknown"


def test_pitch_contrast_changes_accent_and_keeps_stressed_nucleus() -> None:
    from kirtis.tts_contrast import contrast_pair

    rec = pronunciation_record("Duona.", "Dúona.", source="liepa", utterance_id="x")
    result = contrast_pair(rec, 0, kind="pitch_accent")
    assert result is not None
    assert result["contrast"]["tokens"][0]["stress_nucleus"] == 0
    assert result["contrast"]["tokens"][0]["accent"] != rec["tokens"][0]["accent"]
    assert result["contrast"]["normalized_text"] == "Duona."


def test_source_word_candidate_abstains_on_every_known_homograph() -> None:
    from kirtis.engine import LEXICAL_HOMOGRAPHS_PATH, load_lexical_homographs
    from kirtis.tts_sources import SourcePronunciations

    readings = load_lexical_homographs(LEXICAL_HOMOGRAPHS_PATH)
    assert "kelių" in readings
    for word, options in readings.items():
        sources = SourcePronunciations([f"Ten {word}."])
        sources.add(pronunciation_record(word, options[0]["kirtis"], source="g2p"), contextual=False)
        assert sources.resolve(f"Ten {word}.")["tokens"][1]["stress_status"] == "unknown", word

    # An exact sentence match still decides
    sources = SourcePronunciations(["Daug kelių."])
    sources.add(pronunciation_record("Daug kelių.", "Daũg kelių̃.", source="liepa"), contextual=True)
    assert sources.resolve("Daug kelių.")["accented_text"] == "Daũg kelių̃."


def test_number_prompts_agree_with_their_noun() -> None:
    import json
    import re
    from pathlib import Path

    path = Path(__file__).parent.parent / "benchmarks/data/tts/lt_prompts.json"
    checked = 0
    for row in json.loads(path.read_text(encoding="utf-8")):
        match = re.search(r"(\d+) (dėž\w+|įraš\w+)", row["text"])
        if row["category"] != "number" or match is None:
            continue
        number, noun = int(match[1]), match[2]
        teen = 10 <= number % 100 <= 20
        form = 2 if teen or number % 10 == 0 else 0 if number % 10 == 1 else 1
        forms = ("dėžę", "dėžes", "dėžių") if noun.startswith("dėž") else ("įrašas", "įrašai", "įrašų")
        assert noun == forms[form], row["text"]
        checked += 1
    assert checked == 20
