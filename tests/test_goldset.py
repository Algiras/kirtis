import json
import sys
import unicodedata
from pathlib import Path

import pytest

from kirtis.goldset import (
    GOLD_SOURCE,
    clean_page_lines,
    fetch_gold_pdf,
    gold_words,
    load_gold_sentences,
    normalize_gold_text,
    sentences_from_pages,
    split_gold_sentences,
    stress_mark_count,
)
from kirtis.phonology import strip_kirtis

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"

# Sentences written for these tests; none of the reference book's text is stored in the repository.
SENT_A = "Trẽčias nãmo aũkštas šviẽtė šiltaĩ."
SENT_B = "Õ kaĩ grį̃žome namõ, bùvo vėlù."
DOT = "\u0307"


def test_normalize_gold_text_drops_typographic_dot_but_keeps_real_letters():
    nfc = unicodedata.normalize
    # i-ogonek + dot above + tilde, as the book's font writes it
    assert normalize_gold_text("gr" + "i\u0328" + DOT + "\u0303" + "žome") == nfc("NFC", "gri\u0328\u0303žome")
    assert normalize_gold_text("vi" + DOT + "\u0300sas") == nfc("NFC", "vi\u0300sas")
    # e + U+0307 is the letter ė: that dot stays
    assert normalize_gold_text("ve" + DOT + "\u0301jas") == nfc("NFC", "v\u0117\u0301jas")
    assert normalize_gold_text("van\u00addeñs") == "vandeñs"


def test_clean_page_lines_keeps_only_stressed_lines_and_joins_hyphenation():
    page = "\n".join(
        [
            "KIRČIUOTŲ TEKSTŲ CHRESTOMATIJA",
            "12",
            "JONAS PAVYZDYS (1900–1980)",
            "Trẽčias nãmo aũkštas švie-",
            "tė šiltaĩ.",
            "",
            "Pavyzdys. Rinktinė. Vilnius, Vaga, 1974.",
        ]
    )
    assert clean_page_lines(page) == ["Trẽčias nãmo aũkštas švietė šiltaĩ."]
    # A dash used as punctuation at a line end is not hyphenation
    assert clean_page_lines("Nãmas –\nir̃ vìskas.") == ["Nãmas –", "ir̃ vìskas."]


def test_split_gold_sentences_handles_accented_capitals_quotes_and_long_verse():
    assert split_gold_sentences([SENT_A + " " + SENT_B]) == [SENT_A, SENT_B]
    assert split_gold_sentences([SENT_A, "– Kàs čià?", "„Niẽkas“, – tãrė jìs."]) == [SENT_A, "– Kàs čià?", "„Niẽkas“, – tãrė jìs."]
    # No capital after the stop: an abbreviation or a verse line that continues
    assert split_gold_sentences(["Jìs gyvẽno Kaunè apiẽ t. m. vãsarą."]) == ["Jìs gyvẽno Kaunè apiẽ t. m. vãsarą."]
    verse = ["nãmas ir̃ sõdas ir̃ kẽlias"] * 5  # 25 words, no punctuation
    chunks = split_gold_sentences(verse, max_words=10)
    assert chunks == ["nãmas ir̃ sõdas ir̃ kẽlias nãmas ir̃ sõdas ir̃ kẽlias"] * 2 + ["nãmas ir̃ sõdas ir̃ kẽlias"]


def test_gold_words_align_plain_and_accented_tokens():
    plain, gold = gold_words(SENT_B)
    assert plain == ["O", "kai", "grįžome", "namo", "buvo", "vėlu"]
    assert [strip_kirtis(g) for g in gold] == plain
    assert all(stress_mark_count(g) == 1 for g in gold)
    assert stress_mark_count("namo") == 0


def test_sentences_from_pages_assigns_genre_by_page_and_skips_front_matter():
    pages = ["Pratarmė̃ bè kirčių̃ teñ."] + [SENT_A, "PROZA\n" + SENT_B + " Dù."]
    rows = sentences_from_pages(pages, first_page=2, last_page=3, prose_from=3)
    assert rows == [
        {"text": SENT_A, "page": 2, "part": "poetry"},
        {"text": SENT_B, "page": 3, "part": "prose"},  # "Dù." is under three words and dropped
    ]


def test_load_gold_sentences_reads_user_supplied_txt_and_jsonl(tmp_path):
    txt = tmp_path / "mine.txt"
    txt.write_text(f"# part: news\n{SENT_A}\n\n# a comment\n# part: fiction\n{SENT_B}\n", encoding="utf-8")
    rows, source = load_gold_sentences(txt)
    assert [(r["text"], r["part"]) for r in rows] == [(SENT_A, "news"), (SENT_B, "fiction")]
    assert source["supplied_by_user"] is True and source["id"] == "mine"

    jl = tmp_path / "mine.jsonl"
    jl.write_text(json.dumps({"text": SENT_A, "page": 7, "part": "prose"}, ensure_ascii=False) + "\n\n", encoding="utf-8")
    rows, _source = load_gold_sentences(jl)
    assert rows == [{"text": SENT_A, "page": 7, "part": "prose"}]


def test_gold_pdf_is_checksum_verified_and_never_fetched_when_download_is_off(tmp_path, monkeypatch):
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"%PDF-1.4 not the book")
    with pytest.raises(RuntimeError, match="unexpected SHA-256"):
        fetch_gold_pdf(fake)
    monkeypatch.setenv("KIRTIS_HOME", str(tmp_path / "empty-cache"))
    with pytest.raises(FileNotFoundError):
        load_gold_sentences(None, download=False)
    assert "All rights reserved" in GOLD_SOURCE["licence"]


class _StubLexicon:
    def lookup(self, word):
        return {"is_homograph": word.casefold() == "namo"} if word.casefold() != "šiltai" else None


class _StubEngine:
    morph_lexicon = _StubLexicon()


def _load_bench(name):
    sys.path.insert(0, str(BENCH_DIR))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(BENCH_DIR))


def test_suite_3_scores_systems_against_gold_without_leaking_sentence_text(tmp_path):
    runner = _load_bench("runner")
    render_tables = _load_bench("render_tables")
    gold_file = tmp_path / "gold.txt"
    gold_file.write_text(f"# part: prose\n{SENT_A}\n{SENT_B}\n{SENT_A}\n", encoding="utf-8")
    answers = {strip_kirtis(s): gold_words(s)[1] for s in (SENT_A, SENT_B)}

    def oracle(text, words):
        return [{"word": w, "kirtis": g, "conf": 0.9} for w, g in zip(words, answers[text], strict=True)]

    def bare(_text, words):
        return [{"word": w, "kirtis": w, "conf": 0.5} for w in words]

    def one_wrong(text, words):
        # "namõ" for every "namo": right in SENT_B, wrong syllable in SENT_A
        return [{**p, "kirtis": "namõ" if p["word"] == "namo" else p["kirtis"], "conf": 0.8} for p in oracle(text, words)]

    s3 = runner.run_suite_3(
        [("Bare", bare), ("One-Wrong", one_wrong), ("Oracle", oracle)],
        _StubEngine(),
        gold_file=gold_file,
        n_boot=200,
        check_corpus_overlap=False,
    )
    assert (s3["sentences_extracted"], s3["sentences_used"], s3["duplicates_skipped"]) == (3, 2, 1)
    assert s3["tokens_used"] == 11 and s3["stress_marks"] == 11
    assert s3["parts"] == {"prose": {"sentences": 2, "tokens": 11}}
    assert s3["homograph_tokens"] == 2 and s3["oov_tokens"] == 1
    by_name = {y["system"]: y for y in s3["systems"]}
    assert by_name["Oracle"]["token_exact"] == 11 and by_name["Oracle"]["sent_exact"] == 2
    assert by_name["Oracle"]["token_ci95"][1] == 100.0 and by_name["Oracle"]["token_ci95"][0] < 100.0
    assert by_name["Bare"]["token_exact"] == 0 and by_name["Bare"]["error_kinds"]["missing_mark"] == 11
    assert by_name["One-Wrong"]["token_exact"] == 10 and by_name["One-Wrong"]["sent_exact"] == 1
    assert by_name["One-Wrong"]["error_kinds"]["wrong_syllable"] == 1
    assert by_name["One-Wrong"]["top_errors"] == [{"pred": "namõ", "reference": "nãmo", "count": 1}]
    assert by_name["One-Wrong"]["by_part"]["prose"]["total"] == 11

    # Every pair of systems is compared, later system first
    assert [(p["system"], p["versus"]) for p in s3["paired"]] == [
        ("Oracle", "Bare"),
        ("Oracle", "One-Wrong"),
        ("One-Wrong", "Bare"),
    ]
    oracle_vs_bare = s3["paired"][0]
    assert (oracle_vs_bare["only_system_correct"], oracle_vs_bare["only_versus_correct"]) == (11, 0)
    assert oracle_vs_bare["diff_pp"] == 100.0 and oracle_vs_bare["mcnemar_p"] < 0.01

    dumped = json.dumps(s3, ensure_ascii=False)
    assert SENT_A not in dumped and SENT_B not in dumped and strip_kirtis(SENT_A) not in dumped

    table = "\n".join(render_tables.suite_3_tables(s3))
    assert "| Oracle | `11/11` (100.00%) |" in table
    assert "| One-Wrong | Bare | 10 | 0 | +90.91 |" in table
    assert "Prose (11)" in table


def test_suite_3_reports_a_missing_gold_set_instead_of_raising(tmp_path, monkeypatch):
    runner = _load_bench("runner")
    monkeypatch.setattr(runner, "load_gold_sentences", lambda _path: (_ for _ in ()).throw(FileNotFoundError("no gold")))
    s3 = runner.run_suite_3([], _StubEngine(), check_corpus_overlap=False)
    assert s3["systems"] == [] and "no gold" in s3["error"]
