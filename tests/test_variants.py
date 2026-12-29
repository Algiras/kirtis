import importlib.util
import json
import sys
from pathlib import Path

import pytest

from kirtis.goldset import gold_words
from kirtis.phonology import normalize_kirtis, stress_of, strip_kirtis, valid_stress_cell, word_key
from kirtis.variants import (
    ACCEPTED,
    ATTESTED,
    STANDARD_SOURCES,
    VariantTable,
    estimate_full_credit,
    load_variants,
)

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
VARIANTS_FILE = BENCH_DIR / "data" / "accent_variants.json"


def _entry(forms, status="accepted", dictionary="DŽ"):
    return {"lemma": "x", "status": status, "sources": [{"dictionary": dictionary}], "forms": forms}


KRAUTUVE = _entry({"krautuvė": [["kráutuvė", "krautùvė"]]})


def test_match_credits_a_listed_variant_in_either_direction_and_any_case():
    table = VariantTable([KRAUTUVE])
    assert table.match("krautuvė", "krautùvė", "kráutuvė") == ACCEPTED
    assert table.match("krautuvė", "kráutuvė", "krautùvė") == ACCEPTED
    assert table.match("Krautuvė", "Krautùvė", "Kráutuvė") == ACCEPTED


def test_match_rejects_equal_unlisted_and_unmarked_predictions():
    table = VariantTable([KRAUTUVE])
    assert table.match("krautuvė", "kráutuvė", "kráutuvė") is None  # already right under the strict score
    assert table.match("krautuvė", "krautuvė̃", "kráutuvė") is None
    assert table.match("krautuvė", "krautuvė", "kráutuvė") is None  # no mark at all
    assert table.match("krautuvė", "kráutuvė", "krautuvė̃") is None  # the book's form is not in the entry
    assert table.match("krautuvės", "krautùvės", "kráutuvės") is None  # another form of the paradigm, not listed


def test_match_needs_every_cell_that_holds_the_reference_form():
    # One spelling, two grammatical slots: `b` is a variant of `a` only in the first
    a, b, c = "áudra", "audrà", "aũdra"
    two_cells = VariantTable([_entry({"audra": [[a, b], [a, c]]})])
    assert two_cells.match("audra", b, a) is None and two_cells.match("audra", c, a) is None
    assert two_cells.match("audra", a, b) == ACCEPTED
    # A slot without a variant is a cell of one form, and it blocks the credit in the same way
    one_form = VariantTable([_entry({"audra": [[a, b], [a]]})])
    assert one_form.match("audra", b, a) is None and one_form.match("audra", a, b) == ACCEPTED


def test_estimate_scales_only_the_credit_found_in_the_random_sample():
    credited = {"krautuvė": 5, "audra": 2}
    est = estimate_full_credit(credited, {"audra": ["audra"], "durys": ["duris", "durų"]}, population=20)
    assert (est["credited_in_sample"], est["tokens"]) == (2, 5 + 2 * 10)
    assert est["ci95"][0] == 5 and est["ci95"][1] == 5 + 4 * 10  # neither or both draws hit the credited lemma
    none = estimate_full_credit({"krautuvė": 5}, {"durys": ["duris"]}, population=20)
    assert (none["tokens"], none["ci95"]) == (5, [5, 5])


def test_lkz_only_variants_are_attested_and_cannot_be_marked_accepted():
    forms = {"kelis": [["kẽlis", "kelìs"]]}
    assert VariantTable([_entry(forms, "attested", "LKŽ")]).match("kelis", "kelìs", "kẽlis") == ATTESTED
    with pytest.raises(ValueError, match="DŽ or BŽ"):
        VariantTable([_entry(forms, "accepted", "LKŽ")])
    with pytest.raises(ValueError, match="unknown status"):
        VariantTable([_entry(forms, "maybe")])


def test_entry_forms_must_keep_the_spelling():
    with pytest.raises(ValueError, match="not spelled"):
        VariantTable([_entry({"krautuvė": [["kráutuvė", "krautùvės"]]})])


def test_variant_file_is_sourced_legal_and_free_of_sentences():
    _table, doc = load_variants(VARIANTS_FILE)
    assert doc["accessed"] and doc["entries"]
    looked_up = {word_key(w) for w in doc["looked_up"]}
    seen = set()
    for e in doc["entries"]:
        where = e["lemma"]
        assert len(e["headwords"]) >= 1 and all(h["form"] and "accent_class" in h for h in e["headwords"]), where
        for src in e["sources"]:
            assert src["dictionary"] in STANDARD_SOURCES | {"LKŽ"}, where
            assert src["url"].startswith("https://ekalba.lt/"), where
        if e["status"] == ATTESTED:
            assert {s["dictionary"] for s in e["sources"]} == {"LKŽ"}, where
        for spelling, cells in e["forms"].items():
            assert " " not in spelling and word_key(spelling) in looked_up, spelling
            assert (where, spelling) not in seen
            seen.add((where, spelling))
            assert max(map(len, cells)) >= 2, spelling
            for cell in cells:
                assert len(set(cell)) == len(cell) >= 1, cell
                for form in cell:
                    st = stress_of(form)
                    assert form == normalize_kirtis(form) and st and valid_stress_cell(spelling, *st), form
    assert all(" " not in w and stress_of(w) is None for w in doc["looked_up"])
    sample = [w for words in doc["selection"]["random_sample"]["lemmas"].values() for w in words]
    assert len(sample) == len(set(sample)) and {word_key(w) for w in sample} <= looked_up


def test_engine_does_not_read_the_variant_file():
    src = BENCH_DIR.parent / "src" / "kirtis"
    users = [p.name for p in src.glob("*.py") if "variants" in p.read_text(encoding="utf-8") and "accent_variants" in p.read_text(encoding="utf-8")]
    imports = [p.name for p in src.glob("*.py") if "from .variants" in p.read_text(encoding="utf-8")]
    assert users == [] and imports == []


def _load_bench(name):
    sys.path.insert(0, str(BENCH_DIR))
    try:
        spec = importlib.util.spec_from_file_location(name, BENCH_DIR / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(BENCH_DIR))


class _StubLexicon:
    def lookup(self, _word):
        return {"is_homograph": False}


class _StubEngine:
    morph_lexicon = _StubLexicon()


SENTS = ["Senà kráutuvė ùždarė durìs.", "Mažà kráutuvė bùvo tuščià."]


def test_suite_3_reports_both_scores_and_leaves_the_strict_one_alone(tmp_path):
    runner, render_tables = _load_bench("runner"), _load_bench("render_tables")
    gold_file = tmp_path / "gold.txt"
    gold_file.write_text("\n".join(SENTS), encoding="utf-8")
    variants_file = tmp_path / "variants.json"
    lkz = _entry({"tuščia": [["tuščià", "tùščia"]]}, "attested", "LKŽ")
    variants_file.write_text(json.dumps({"accessed": "2026-12-26", "looked_up": ["krautuvė", "tuščia"], "entries": [KRAUTUVE, lkz]}), encoding="utf-8")
    answers = {strip_kirtis(s): gold_words(s)[1] for s in SENTS}

    def system(changes):
        return lambda text, words: [{"word": w, "kirtis": changes.get(w, g), "conf": 0.9} for w, g in zip(words, answers[text], strict=True)]

    predictors = [
        ("Unlisted", system({"duris": "dùris"})),
        ("Variant", system({"krautuvė": "krautùvė", "tuščia": "tùščia"})),
        ("Oracle", system({})),
    ]
    args = dict(gold_file=gold_file, n_boot=100, check_corpus_overlap=False)
    s3 = runner.run_suite_3(predictors, _StubEngine(), variants_file=variants_file, **args)
    strict_only = runner.run_suite_3(predictors, _StubEngine(), variants_file=None, **args)
    assert "variant_aware" not in strict_only
    timing = {"ms", "tok_per_sec"}
    for with_v, without in zip(s3["systems"], strict_only["systems"], strict=True):
        assert {k: v for k, v in with_v.items() if k not in timing} == {k: v for k, v in without.items() if k not in timing}
    assert s3["paired"] == strict_only["paired"]

    va = s3["variant_aware"]
    rows = {y["system"]: y for y in va["systems"]}
    assert (rows["Variant"]["strict_exact"], rows["Variant"]["token_exact"], rows["Variant"]["credited"]) == (5, 7, 2)
    assert rows["Variant"]["attested_not_credited"] == 1 and rows["Variant"]["sent_exact"] == 1
    assert (rows["Unlisted"]["credited"], rows["Unlisted"]["token_exact"]) == (0, 7)
    assert rows["Oracle"]["credited"] == 0 and rows["Oracle"]["token_exact"] == 8
    # Pooled over systems: krautuvė twice, tuščia, durys; the last was not looked up
    assert (va["pool_tokens"], va["pool_spellings"], va["looked_up_tokens"], va["looked_up_spellings"]) == (4, 3, 3, 2)
    variant_vs_unlisted = next(p for p in va["paired"] if (p["system"], p["versus"]) == ("Variant", "Unlisted"))
    assert (variant_vs_unlisted["only_system_correct"], variant_vs_unlisted["only_versus_correct"]) == (1, 1)

    table = "\n".join(render_tables.suite_3_tables(s3))
    assert "| Variant | `5/8` (62.50%) |" in table and "`7/8` (87.50%)" in table
    dumped = json.dumps(s3, ensure_ascii=False)
    assert all(s not in dumped and strip_kirtis(s) not in dumped for s in SENTS)
