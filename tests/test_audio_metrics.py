import importlib.util
import json
import math
import struct
import wave
from pathlib import Path

import pytest

from kirtis.audio.html_report import render_verify_html
from kirtis.audio.metrics import (
    align_word_mismatches,
    compute_error_rate,
    compute_weighted_word_cer,
    levenshtein_distance,
    normalize_lt_letters,
    weighted_lt_phonetic_distance,
)


def test_pure_python_phonetic_metrics():
    assert normalize_lt_letters(" <short pause> Labàs, Rytẽ! ") == "labas ryte"
    assert levenshtein_distance("namas", "namos") == 1
    assert compute_error_rate("abcd", "abce") == 0.25
    # Voicing swap b<->p costs 0.45 (< 1.0)
    assert weighted_lt_phonetic_distance("bėgti", "pėgti") == 0.45
    assert compute_weighted_word_cer("kalbos", "kalpos") < 0.2

    mis = align_word_mismatches("kalbos ir namai", "kalbos ir miškai")
    assert len(mis) == 1 and mis[0]["expected"] == "namai"


def test_render_verify_html():
    html = render_verify_html(
        {
            "audio_path": "/tmp/sample.wav",
            "alignment_method": "words_json",
            "ctc_cer": 0.04,
            "passed": False,
            "accented_text": "Sẽnos kal̃bos",
            "summary": {"total": 2, "ok": 1, "monosyllabic": 0, "suspicious": 0, "mismatch": 1},
            "words": [
                {
                    "word": "Senos",
                    "expected_kirtis": "Sẽnos",
                    "caps_cue": "SE-nos",
                    "ipa": "ˈsɛː.noːs",
                    "start": 0.0,
                    "end": 0.45,
                    "status": "ok",
                    "acoustic": {"acoustic_status": "match", "prominence_margin_db": 0.0},
                    "tts_hint": "Seenos",
                    "homograph": True,
                },
                {
                    "word": "kalbos",
                    "expected_kirtis": "kal̃bos",
                    "caps_cue": "KAL-bos",
                    "ipa": "ˈkal.boːs",
                    "start": 0.5,
                    "end": 1.0,
                    "status": "mismatch",
                    "acoustic": {"acoustic_status": "suspect", "prominence_margin_db": 4.2},
                    "judge_issue": {"heard": "kalbõs", "severity": "high"},
                    "tts_hint": "kaalbos",
                    "homograph": True,
                },
            ],
        }
    )
    assert "kirtis · Audio Stress Report" in html
    assert "kalbõs" in html and "kaalbos" in html


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="numpy optional extra not installed")
def test_verify_audio_with_synthetic_wav_and_custom_judge(tmp_path: Path):
    from kirtis.audio.verify import verify_audio
    from kirtis.engine import KirtisEngine

    wav = tmp_path / "test.wav"
    sr = 16000
    n = sr * 2
    frames = bytearray()
    for i in range(n):
        val = int(12000 * math.sin(2 * math.pi * 220 * i / sr)) if i < int(1.6 * sr) else 0
        frames += struct.pack("<h", val)
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))

    wjson = tmp_path / "test.words.json"
    wjson.write_text(json.dumps([[0.05, 0.75], [0.80, 1.55]]))

    eng = KirtisEngine(mode="lexicon")

    def fake_judge(_wav, _text, guide):
        assert "CORRECT" in guide or "TEISINGA" in guide
        return {"passed": False, "high_count": 1, "issues": [{"word": "kalbos", "heard": "kalbõs", "severity": "high"}]}

    res = verify_audio(
        "Senos kalbos",
        wav,
        engine=eng,
        words_json=wjson,
        align_mode="words_json",
        judge=fake_judge,
        language="en",
    )
    assert res.passed is False
    assert res.alignment_method == "words_json"
    assert res.summary["mismatch"] == 1


def test_gemini_judge_prompt_and_parser():
    from kirtis.audio.judge import build_gemini_stress_prompt, parse_judge_json

    prompt = build_gemini_stress_prompt("Trečias namo aukštas.", "aukštas -> aũkštas [auk-SHTAS]")
    assert "Trečias namo aukštas." in prompt
    assert "aũkštas" in prompt

    fenced = '```json\n{"passed": false, "issues": [{"word": "aukštas", "expected": "aũkštas", "heard": "áukštas", "severity": "HIGH", "note": "wrong syllable"}]}\n```'
    parsed = parse_judge_json(fenced)
    assert parsed["passed"] is False
    assert parsed["high_count"] == 1
    assert parsed["issues"][0]["severity"] == "high"

    bad = parse_judge_json("not valid json")
    assert bad["passed"] is False
    assert "parse_error" in bad
