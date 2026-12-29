import json
import sqlite3
from pathlib import Path

import pytest

from kirtis.morphology import (
    MorphLexicon,
    describe_pos_lt,
    has_distinguishable_morph,
    oov_morph_prior,
    parse_pos_label,
    resolve_homograph_by_morph,
    score_morph_variants,
)
from kirtis.phonology import ACUTE, GRAVE


def test_parse_pos_label_and_describe():
    upos, feats = parse_pos_label("VERB|VerbForm=Part|Voice=Pass|Gender=Fem|Case=Nom|Number=Sing")
    assert upos == "VERB"
    assert feats["Gender"] == "Fem"
    assert describe_pos_lt("NOUN", {"Number": "Sing", "Case": "Gen"}) == "daiktavardis vns. kilm."


def test_oov_morph_prior_and_reflexive_guard():
    # Feminine passive participle: -tà
    assert oov_morph_prior("pateikta", "VERB", {"VerbForm": "Part", "Voice": "Pass", "Case": "Nom", "Gender": "Fem", "Number": "Sing"}, 0.92) == (7, GRAVE)
    # Neuter prefixed non-reflexive participle retracts to prefix
    assert oov_morph_prior("iškelta", "VERB", {"VerbForm": "Part", "Voice": "Pass", "Gender": "Neut"}, 0.90) == (0, GRAVE)
    assert oov_morph_prior("perkelta", "VERB", {"VerbForm": "Part", "Voice": "Pass", "Gender": "Neut"}, 0.90) == (1, ACUTE)
    # Reflexive participle (apsispręsta) MUST NOT retract to `ap-`
    assert oov_morph_prior("apsispręsta", "VERB", {"VerbForm": "Part", "Voice": "Pass", "Gender": "Neut"}, 0.95) is None
    assert oov_morph_prior("pasiskelbta", "VERB", {"VerbForm": "Part", "Voice": "Pass", "Gender": "Neut"}, 0.95) is None


def test_homograph_paradigm_disambiguation():
    labels = [parse_pos_label("NOUN|Case=Gen|Number=Sing"), parse_pos_label("NOUN|Case=Nom|Number=Plur")]
    cells_gen, vars_gen, top_gen = resolve_homograph_by_morph("kalbos", labels, [0.95, 0.05])
    assert top_gen > 0.9
    assert vars_gen[0]["kirtis"] == "kalbõs"
    assert len(cells_gen) >= 1

    cells_nom, vars_nom, _ = resolve_homograph_by_morph("kalbos", labels, [0.05, 0.95])
    assert vars_nom[0]["kirtis"] == "kal̃bos"
    assert cells_nom != cells_gen


def test_homograph_paradigms_added_from_wiktionary_and_lkz():
    gen_sg = parse_pos_label("NOUN|Case=Gen|Number=Sing")
    nom_pl = parse_pos_label("NOUN|Case=Nom|Number=Plur")
    # valdžià (4): gen. sg. valdžiõs, nom. pl. val̃džios
    _, v, _ = resolve_homograph_by_morph("valdžios", [gen_sg, nom_pl], [0.05, 0.95])
    assert v[0]["kirtis"] == "val̃džios"
    _, v, _ = resolve_homograph_by_morph("valdžios", [gen_sg, nom_pl], [0.95, 0.05])
    assert v[0]["kirtis"] == "valdžiõs"
    # víenas (3): "iš vienõs pusės", but "liko víenos"
    _, v, _ = resolve_homograph_by_morph("vienos", [parse_pos_label("ADJ|Case=Gen|Number=Sing|Gender=Fem")], [1.0])
    assert v[0]["kirtis"] == "vienõs"
    _, v, _ = resolve_homograph_by_morph("vienos", [parse_pos_label("ADJ|Case=Nom|Number=Plur|Gender=Fem")], [1.0])
    assert v[0]["kirtis"] == "víenos"
    # naudà (3) gen. sg. naudõs; naudóti fut. 3 naudõs (an acute ending turns circumflex, as in rašýti, rašỹs)
    _, v, _ = resolve_homograph_by_morph("naudos", [gen_sg], [1.0])
    assert v[0]["kirtis"] == "naudõs"
    _, v, _ = resolve_homograph_by_morph("naudos", [parse_pos_label("VERB|Tense=Fut|Person=3")], [1.0])
    assert v[0]["kirtis"] == "naudõs"
    _, v, _ = resolve_homograph_by_morph("naudos", [nom_pl], [1.0])
    assert v[0]["kirtis"] == "náudos"
    # tìkras (4): nom. sg. masc. tìkras, acc. pl. fem. tikràs
    _, v, _ = resolve_homograph_by_morph("tikras", [parse_pos_label("ADJ|Case=Acc|Number=Plur|Gender=Fem")], [1.0])
    assert v[0]["kirtis"] == "tikràs"
    _, v, _ = resolve_homograph_by_morph("tikras", [parse_pos_label("ADJ|Case=Nom|Number=Sing|Gender=Masc")], [1.0])
    assert v[0]["kirtis"] == "tìkras"
    # báltai "Balts" (1): gen. pl. báltų; adjective báltas (3): baltų̃
    _, v, _ = resolve_homograph_by_morph("baltų", [parse_pos_label("NOUN|Case=Gen|Number=Plur|Gender=Masc")], [1.0])
    assert v[0]["kirtis"] == "báltų"
    _, v, _ = resolve_homograph_by_morph("baltų", [parse_pos_label("ADJ|Case=Gen|Number=Plur|Gender=Fem")], [1.0])
    assert v[0]["kirtis"] == "baltų̃"


@pytest.mark.parametrize(
    ("word", "label", "expected"),
    [
        # Víena (1) "Vienna"; the numeral víenas (3) has gen. sg. vienõs
        ("Vienos", "PROPN|Case=Gen|Number=Sing", "Víenos"),
        ("vienos", "NUM|Case=Gen|Number=Sing", "vienõs"),
        # slogà (4)
        ("slogos", "NOUN|Case=Gen|Number=Sing", "slogõs"),
        ("slogos", "NOUN|Case=Nom|Number=Plur", "slõgos"),
        # aukštumà (3a)
        ("aukštuma", "NOUN|Case=Nom|Number=Sing", "aukštumà"),
        ("aukštuma", "NOUN|Case=Ins|Number=Sing", "áukštuma"),
        ("aukštuma", "NOUN|Case=Voc|Number=Sing", "áukštuma"),
        # 1 var̃nas (4) "raven"; várna (1) "crow"
        ("varnas", "NOUN|Case=Nom|Number=Sing", "var̃nas"),
        ("varnas", "NOUN|Case=Acc|Number=Plur", "várnas"),
    ],
)
def test_case_decides_between_two_stresses_of_one_spelling(word: str, label: str, expected: str) -> None:
    # A little probability is left on another reading, as the tagger leaves it
    labels = [parse_pos_label(label), parse_pos_label("PRON|Case=Gen|Number=Sing")]
    _, v, _ = resolve_homograph_by_morph(word, labels, [0.999, 0.001])
    assert v[0]["kirtis"] == expected


def test_curated_paradigm_tones_follow_the_dictionary():
    # galvà (3) has an acute root: LKŽ "Gálvai šalta"; Wiktionary nom. pl. gálvos
    labels = [parse_pos_label("NOUN|Case=Gen|Number=Sing"), parse_pos_label("NOUN|Case=Nom|Number=Plur")]
    _, vars_nom, _ = resolve_homograph_by_morph("galvos", labels, [0.05, 0.95])
    assert vars_nom[0]["kirtis"] == "gálvos"
    _, vars_gen, _ = resolve_homograph_by_morph("galvos", labels, [0.95, 0.05])
    assert vars_gen[0]["kirtis"] == "galvõs"
    # váišės (1) in DŽ; vaĩšės (2) is dialectal. Wiktionary gen. pl. váišių
    _, vars_vaisiu, _ = resolve_homograph_by_morph("vaišių", [parse_pos_label("NOUN|Case=Gen|Number=Plur")], [1.0])
    assert vars_vaisiu[0]["kirtis"] == "váišių"


def test_sqlite_morph_scoring_and_lookup(tmp_path: Path):
    db_path = tmp_path / "morph.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute(
        "CREATE TABLE words (word TEXT PRIMARY KEY, is_homograph INTEGER, total_count INTEGER, "
        "default_form TEXT, default_lemma TEXT, variants_json TEXT)"
    )
    conn.execute(
        "CREATE TABLE lemmas (lemma TEXT NOT NULL, upos TEXT NOT NULL, accent_class TEXT NOT NULL, canonical_form TEXT NOT NULL, PRIMARY KEY (lemma, upos))"
    )
    variants = [
        {"form": "nãmo", "lemma": "namas", "count": 50, "sigs": [["NOUN", {"Case": "Gen", "Number": "Sing"}, 50]]},
        {"form": "namõ", "lemma": "namo", "count": 40, "sigs": [["ADV", {}, 40]]},
    ]
    conn.execute(
        "INSERT INTO words VALUES (?, ?, ?, ?, ?, ?)",
        ("namo", 1, 90, "nãmo", "namas", json.dumps(variants, ensure_ascii=False)),
    )
    conn.execute("INSERT INTO lemmas VALUES (?, ?, ?, ?)", ("namas", "NOUN", "4", "nãmas"))
    conn.commit()
    conn.close()

    lex = MorphLexicon(db_path)
    assert lex.available
    entry = lex.lookup("Namo")
    assert entry is not None and entry["is_homograph"]
    assert has_distinguishable_morph(entry["variants"])
    stats = lex.stats()
    assert stats["unique_words"] == 1 and stats["homographs"] == 1 and stats["lemmas_with_accent_class"] == 1
    par = lex.paradigm("namas")
    assert par is not None and par["accent_classes"][0]["accent_class"] == "4"
    assert len(par["forms"]) == 1 and par["forms"][0]["word"] == "namo"

    parsed = [parse_pos_label("ADV"), parse_pos_label("NOUN|Case=Gen|Number=Sing")]
    cells, ranked_vars, top_p, lemma = score_morph_variants("namo", entry["variants"], parsed, [0.98, 0.02])
    assert ranked_vars[0]["kirtis"] == "namõ"
    assert lemma == "namo"
    assert top_p > 0.8 and cells

    # Partial-paradigm guard: when Gender=Neut passive participle is predicted and DB lacks Neut variants, abstain
    pamir_vars = [
        {"form": "pamìršta", "lemma": "pamirti", "count": 11, "sigs": [["VERB", {"VerbForm": "Fin", "Tense": "Pres"}, 11]]},
        {"form": "pamirštà", "lemma": "pamiršti", "count": 1, "sigs": [["VERB", {"VerbForm": "Part", "Voice": "Pass", "Gender": "Fem"}, 1]]},
    ]
    p_neut = [parse_pos_label("VERB|Gender=Neut|VerbForm=Part|Voice=Pass"), parse_pos_label("VERB|VerbForm=Fin")]
    ncells, nvars, ntop, nlem = score_morph_variants("pamiršta", pamir_vars, p_neut, [0.99, 0.01])
    assert (ncells, nvars, ntop, nlem) == ({}, [], 0.0, None)
    lex.close()
