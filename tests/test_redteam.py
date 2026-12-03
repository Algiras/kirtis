"""Adversarial / red-team regression tests covering phonology, morphology, engine, and HTML reports."""

from __future__ import annotations

import io
import json
import unicodedata
from contextlib import redirect_stdout
from pathlib import Path

from kirtis.audio.html_report import render_verify_html
from kirtis.engine import KirtisEngine, serve_stdio
from kirtis.morphology import oov_morph_prior
from kirtis.phonology import (
    strip_kirtis,
    syllabify,
    text_to_ipa,
    validate_kirtis,
    word_to_ipa,
)


def test_bare_short_u_tilde_rejected() -> None:
    # validate_kirtis returns [] when valid, non-empty list of ValidationIssue when invalid.
    assert validate_kirtis("ũžti")
    assert validate_kirtis("kũšti")
    assert validate_kirtis("úžti")
    assert validate_kirtis("ùžti") == []
    assert validate_kirtis("ū̃žti") == []
    assert validate_kirtis("aũkštas") == []
    assert validate_kirtis("pùlti") == []


def test_strip_kirtis_preserves_foreign_consonant_acutes() -> None:
    assert strip_kirtis("Cześć świecie!") == "Cześć świecie!"
    assert strip_kirtis("śledź") == "śledź"
    assert strip_kirtis("Привет мир") == "Привет мир"
    # Lithuanian stress marks on vowels and sonorants still strip cleanly, keeping ąčęėįšųūž.
    assert strip_kirtis("ą́žū̃las") == "ąžūlas"
    assert strip_kirtis("pĺytų rė́žia") == "plytų rėžia"


def test_urls_and_emails_preserved_in_engine_and_ipa(tmp_path: Path) -> None:
    engine = KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite")
    sample = "Aplankykite https://example.com/vilnius-kaunas arba www.lrt.lt ir rašykite test.user+lt@example.com šiandien."
    res = engine.accentuate(sample)
    assert "https://example.com/vilnius-kaunas" in res.text
    assert "www.lrt.lt" in res.text
    assert "test.user+lt@example.com" in res.text

    ipa = text_to_ipa("Žiūrė́kite https://example.com/vilnius ir test@example.com dabar.")
    assert "https://example.com/vilnius" in ipa
    assert "test@example.com" in ipa


def test_hyphenated_compounds_syllabify_and_ipa() -> None:
    syls = syllabify("lopšelis-darželis")
    assert all(syls)
    assert "".join(syls) == "lopšelisdarželis"
    assert syls == ["lop", "še", "lis", "dar", "že", "lis"]

    ipa = word_to_ipa("lopšẽlis-daržẽlis")
    assert "-" in ipa
    assert "ˈ" in ipa
    assert ipa == "loːp.ˈʃʲɛː.lʲɪs-dar.ˈʒʲɛː.lʲɪs"


def test_oov_morph_prior_protects_nasal_long_neut_participle() -> None:
    # Nasal long root `nusprę́sta` must not retract to `nùspręsta`.
    feats = {"Gender": "Neut", "VerbForm": "Part", "Voice": "Pass"}
    assert oov_morph_prior("nuspręsta", "VERB", feats, 0.95) is None
    assert oov_morph_prior("išpūsta", "VERB", feats, 0.95) is None
    # Non-reflexive short-root passive neuter participle still uses prefix prior (`ìškelta`).
    assert oov_morph_prior("iškelta", "VERB", feats, 0.95) == (0, "\u0300")


def test_html_report_resists_xss_and_non_numeric_fields() -> None:
    hostile = {
        "audio_path": '<img src=x onerror=alert(1)>.wav',
        "accented_text": "<script>alert(2)</script> Labas",
        "alignment_method": "<b>bad</b>",
        "ctc_cer": "0);alert(9);//",
        "passed": False,
        "summary": {"mismatch": "oops", "suspicious": None},
        "words": [
            {
                "word": "<script>alert(4)</script>",
                "kirtis": "Lãbas",
                "status": "mismatch",
                "start": "0);alert(3);//",
                "end": float("nan"),
                "acoustic": {"prominence_margin_db": "bad-float", "acoustic_status": "<u>x</u>"},
                "judge_issue": {"heard": "<svg onload=alert(5)>"},
            }
        ],
    }
    html_out = render_verify_html(hostile)
    assert "<script>alert" not in html_out
    assert "<img src=x" not in html_out
    assert "<svg onload" not in html_out
    assert "alert(3)" not in html_out
    assert "0.00s" in html_out


def test_fuzz_inputs_and_serve_stdio_resilience(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    engine = KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite")
    fuzz_cases = [
        "",
        "   \n\t  ",
        "🐺🌲✨",
        unicodedata.normalize("NFD", "žiūrė́ti į ą́žuolą"),
        "a\u0301\u0303\u0300b",
    ]
    for sample in fuzz_cases:
        res = engine.accentuate(sample)
        assert isinstance(res.text, str)
        assert isinstance(text_to_ipa(sample), str)

    stdin_data = '{"not valid json\n{"id": 42, "action": "accentuate", "text": "Laba diena"}\n'
    buf = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_data))
    with redirect_stdout(buf):
        serve_stdio(engine)
    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert lines[0]["ready"] is True
    assert "error" in lines[1]
    assert lines[2]["id"] == 42
    assert strip_kirtis(lines[2]["text"]) == "Laba diena"
