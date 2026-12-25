"""Adversarial / red-team regression tests covering phonology, morphology, engine, and HTML reports."""

from __future__ import annotations

import concurrent.futures
import io
import json
import sqlite3
import struct
import unicodedata
import wave
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from kirtis.adversarial import build_adversarial_audit, strip_tts_tags
from kirtis.audio.html_report import render_verify_html
from kirtis.audio.verify import verify_audio
from kirtis.engine import KirtisEngine, UserLexicon, serve_stdio
from kirtis.morphology import MorphLexicon, oov_morph_prior
from kirtis.phonology import (
    kirtis_to_tts_hint,
    stress_of,
    strip_kirtis,
    syllabify,
    syllable_caps_cue,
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


def test_morph_lexicon_multithread_and_uri_hash_path(tmp_path: Path) -> None:
    hash_dir = tmp_path / "dir#with#hash"
    hash_dir.mkdir(parents=True)
    db_path = hash_dir / "morph#1.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute(
        "CREATE TABLE words (word TEXT PRIMARY KEY, is_homograph INTEGER, total_count INTEGER, "
        "default_form TEXT, default_lemma TEXT, variants_json TEXT)"
    )
    conn.execute(
        "CREATE TABLE lemmas (lemma TEXT NOT NULL, upos TEXT NOT NULL, accent_class TEXT NOT NULL, "
        "canonical_form TEXT NOT NULL, PRIMARY KEY (lemma, upos))"
    )
    variants = [{"form": "nãmas", "lemma": "namas", "count": 50, "sigs": [["NOUN", {"Case": "Nom"}, 50]]}]
    conn.execute(
        "INSERT INTO words VALUES (?, ?, ?, ?, ?, ?)",
        ("namas", 0, 50, "nãmas", "namas", json.dumps(variants, ensure_ascii=False)),
    )
    conn.execute(
        "INSERT INTO lemmas VALUES (?, ?, ?, ?)",
        ("namas", "NOUN", "3", "nãmas"),
    )
    conn.commit()
    conn.close()

    with MorphLexicon(db_path) as lex:
        def _worker(_: int) -> None:
            for _ in range(50):
                row = lex.lookup("namas")
                assert row is not None and row["default_form"] == "nãmas"
                par = lex.paradigm("namas")
                assert par is not None and par["accent_classes"][0]["accent_class"] == "3"
                assert lex.lookup("neegzistuoja") is None

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_worker, i) for i in range(8)]
            for fut in futs:
                fut.result()


def test_all_caps_headline_and_acronyms_handled(tmp_path: Path) -> None:
    engine = KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "missing.sqlite")

    headline = engine.accentuate("LIETUVOS RESPUBLIKOS SEIMAS")
    assert all(t.kirtis.isupper() for t in headline.tokens)
    assert all(stress_of(t.kirtis) is not None for t in headline.tokens)

    surname = engine.accentuate("L. K. JASKELEVIČIUS.")
    by_word = {t.word: t for t in surname.tokens}
    assert by_word["L"].kirtis == "L"
    assert by_word["K"].kirtis == "K"
    assert by_word["JASKELEVIČIUS"].kirtis.isupper()
    assert stress_of(by_word["JASKELEVIČIUS"].kirtis) is not None

    mixed = engine.accentuate("LR, UAB, EUR, NATO, COVID-19 ir iPhone, ChatGPT, macOS veikia.")
    mixed_by_word = {t.word: t.kirtis for t in mixed.tokens}
    for tok in ("LR", "UAB", "EUR", "NATO", "COVID", "iPhone", "ChatGPT", "macOS"):
        assert mixed_by_word[tok] == tok


def test_validate_kirtis_sentence_compounds_and_foreign() -> None:
    assert validate_kirtis("Lãbas, rýtas!") == []
    assert validate_kirtis("lopšẽlis-daržẽlis") == []
    assert validate_kirtis("Cześć świecie!") == []
    assert validate_kirtis("Lãbas pĺytų.")[0].word == "pĺytų"
    assert validate_kirtis("k\u0301elias")[0].code == "illegal_stress_cell"
    assert validate_kirtis("pĺytų")[0].code == "illegal_stress_cell"


def test_tts_hint_and_caps_cue_compounds_and_all_caps() -> None:
    assert kirtis_to_tts_hint("lopšẽlis-daržẽlis") == "lopšeelis-daržeelis"
    assert syllable_caps_cue("lopšẽlis-daržẽlis") == "lop-ŠE-lis-dar-ŽE-lis"
    assert kirtis_to_tts_hint("LÃBAS") == "LAABAS"


def test_word_to_ipa_skips_brands_and_acronyms_keeps_uppercase_lt() -> None:
    assert word_to_ipa("iPhone") == "iPhone"
    assert word_to_ipa("ChatGPT") == "ChatGPT"
    assert word_to_ipa("COVID-19") == "COVID-19"
    assert word_to_ipa("LIETUVA") == "lʲiə.tʊ.ʋa"


def test_audio_verify_edge_cases(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    engine = KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "missing.sqlite")

    def _write_wav(name: str, samples: list[int], sr: int = 16000) -> Path:
        p = tmp_path / name
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        return p

    zero_wav = _write_wav("zero.wav", [])
    zero_rep = verify_audio("Labas rytas.", zero_wav, engine=engine, align_mode="energy")
    assert zero_rep.passed is False

    silent_wav = _write_wav("silent.wav", [0] * 16000)
    silent_rep = verify_audio("Labas rytas.", silent_wav, engine=engine, align_mode="energy")
    assert all(w.acoustic["acoustic_status"] == "silent" for w in silent_rep.words)
    assert all(w.status == "suspicious" for w in silent_rep.words)

    toned_wav = _write_wav("toned.wav", [12000 if (i // 20) % 2 == 0 else -12000 for i in range(16000)])
    good_json = tmp_path / "good_words.json"
    good_json.write_text(
        json.dumps([{"word": "Labas", "start": 0.0, "end": 0.5}, {"word": "rytas", "start": 0.5, "end": 1.0}]),
        encoding="utf-8",
    )
    good_rep = verify_audio("Labas rytas.", toned_wav, engine=engine, align_mode="words_json", words_json=good_json)
    assert good_rep.alignment_method == "words_json"

    bad_json = tmp_path / "bad_words.json"
    bad_json.write_text('[{"word": "Labas", "start": 0.8, "end": 0.2}, {"word": "rytas", "start": NaN, "end": 1.0}]', encoding="utf-8")
    fallback_rep = verify_audio("Labas rytas.", toned_wav, engine=engine, align_mode="words_json", words_json=bad_json)
    assert fallback_rep.alignment_method == "voiced_energy"


def test_strip_tts_tags_ssml_and_citations() -> None:
    s1 = '<break time="500ms"/> Labas <short pause> rytas [whisper] !'
    assert strip_tts_tags(s1) == "Labas rytas!"

    s2 = "<emphasis>Lietuva</emphasis> [1] paskelbė [pvz., 2026] nepriklausomybę [pause]."
    assert strip_tts_tags(s2) == "Lietuva [1] paskelbė [pvz., 2026] nepriklausomybę."


def test_same_sentence_dual_homograph_audit() -> None:
    class _StubAccRes:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def to_dict(self) -> dict[str, object]:
            return self._payload

    class _StubEngine:
        def accentuate(self, sent: str) -> _StubAccRes:
            return _StubAccRes(
                {
                    "text": "Trẽčias nãmo aũkštas, grį̃žome namõ.",
                    "tokens": [
                        {
                            "word": "Trečias",
                            "kirtis": "Trẽčias",
                            "key": "trečias",
                            "tts_hint": "Treečias",
                            "homograph": False,
                            "agreed": True,
                            "confidence": 0.99,
                            "source": "dual_consensus",
                            "variants": [],
                        },
                        {
                            "word": "namo",
                            "kirtis": "nãmo",
                            "key": "namo",
                            "tts_hint": "naamo",
                            "homograph": True,
                            "agreed": True,
                            "confidence": 0.99,
                            "source": "curated_morph",
                            "variants": [
                                {"kirtis": "nãmo", "meaning": "daikt.", "prob": 0.99},
                                {"kirtis": "namõ", "meaning": "priev.", "prob": 0.01},
                            ],
                        },
                        {
                            "word": "aukštas",
                            "kirtis": "aũkštas",
                            "key": "aukštas",
                            "tts_hint": "auukštas",
                            "homograph": True,
                            "agreed": True,
                            "confidence": 0.99,
                            "source": "curated_morph",
                            "variants": [
                                {"kirtis": "aũkštas", "meaning": "daikt.", "prob": 0.99},
                                {"kirtis": "áukštas", "meaning": "būdv.", "prob": 0.01},
                            ],
                        },
                        {
                            "word": "grįžome",
                            "kirtis": "grį̃žome",
                            "key": "grįžome",
                            "tts_hint": "grįįžome",
                            "homograph": False,
                            "agreed": True,
                            "confidence": 0.99,
                            "source": "dual_consensus",
                            "variants": [],
                        },
                        {
                            "word": "namo",
                            "kirtis": "namõ",
                            "key": "namo",
                            "tts_hint": "namoo",
                            "homograph": True,
                            "agreed": True,
                            "confidence": 0.99,
                            "source": "curated_morph",
                            "variants": [
                                {"kirtis": "namõ", "meaning": "priev.", "prob": 0.99},
                                {"kirtis": "nãmo", "meaning": "daikt.", "prob": 0.01},
                            ],
                        },
                    ],
                }
            )

    plan_lt = build_adversarial_audit(["Trečias namo aukštas, grįžome namo."], _StubEngine(), language="lt")  # type: ignore[arg-type]
    assert "namo" not in plan_lt.sentence_stress_hints[0]
    assert plan_lt.sentence_stress_hints[0]["aukštas"] == "auukštas"
    assert '[kontekstas: "Trẽčias nãmo aũkštas"]' in plan_lt.adversarial_guide
    assert '[kontekstas: "grį̃žome namõ"]' in plan_lt.adversarial_guide

    plan_en = build_adversarial_audit(["Trečias namo aukštas, grįžome namo."], _StubEngine(), language="en")  # type: ignore[arg-type]
    assert '[in: "Trẽčias nãmo aũkštas"]' in plan_en.adversarial_guide
    assert '[in: "grį̃žome namõ"]' in plan_en.adversarial_guide


def test_user_lexicon_and_serve_stdio_hostile_inputs(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    list_p = tmp_path / "list.json"
    list_p.write_text('["not", "a", "dict"]', encoding="utf-8")
    with pytest.warns(RuntimeWarning):
        assert len(UserLexicon(list_p)) == 0

    bad_p = tmp_path / "corrupt.json"
    bad_p.write_text("{not valid json", encoding="utf-8")
    with pytest.warns(RuntimeWarning):
        assert len(UserLexicon(bad_p)) == 0

    illegal_p = tmp_path / "illegal.json"
    illegal_p.write_text('{"plytų": "pĺytų", "užti": "ũžti", "namas": "nãmas"}', encoding="utf-8")
    ul = UserLexicon(illegal_p)
    assert len(ul) == 1
    assert ul.get("namas") is not None
    assert ul.get("plytų") is None
    assert ul.get("užti") is None

    engine = KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite")
    stdin_data = "[]\n123\nnull\n\"hello\"\n"
    buf = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_data))
    with redirect_stdout(buf):
        serve_stdio(engine)
    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert lines[0]["ready"] is True
    for resp in lines[1:]:
        assert resp["error"] == "Request must be a JSON object."


def test_verify_audio_fails_on_high_ctc_cer(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    np = pytest.importorskip("numpy")
    wav_p = tmp_path / "speech.wav"
    samples = [12000 if (i // 20) % 2 == 0 else -12000 for i in range(16000)]
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))

    def _fake_align(*_args, **_kwargs):
        return {
            "method": "wav2vec2_ctc",
            "duration_s": 1.0,
            "spans": [(0.0, 0.5), (0.5, 1.0)],
            "audio_16k": np.zeros(16000, dtype=np.float32),
            "ctc_cer": 0.85,
            "heard_text": "neteisingas garsas",
            "ctc_mismatches": [{"word": "labas", "expected": "labas", "heard": "neteisingas", "severity": "high"}],
        }

    monkeypatch.setattr("kirtis.audio.verify.align_words_to_audio", _fake_align)
    engine = KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite")
    rep = verify_audio("Labas rytas.", wav_p, engine=engine, max_ctc_cer=0.35)
    assert rep.passed is False
    assert rep.summary["ctc_cer_exceeded"] is True
    assert rep.words[0].status == "mismatch"
