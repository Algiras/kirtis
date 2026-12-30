import json
import sqlite3
from pathlib import Path

import pytest

from kirtis import KirtisEngine
from kirtis.cli import main
from kirtis.corpus.endings import learn_ending_rules, write_ending_rules
from kirtis.morphology import MorphLexicon
from kirtis.phonology import ACUTE, GRAVE, stress_of


def _db(path: Path, forms: list[str], *, homographs: tuple[str, ...] = ()) -> Path:
    from kirtis.phonology import word_key

    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE words (word TEXT PRIMARY KEY, is_homograph INTEGER, total_count INTEGER, "
        "default_form TEXT, default_lemma TEXT, variants_json TEXT)"
    )
    for f in forms:
        w = word_key(f)
        variants = json.dumps([{"form": f, "lemma": w, "count": 1, "sigs": []}])
        conn.execute("INSERT INTO words VALUES (?,?,?,?,?,?)", (w, int(f in homographs), 1, f, w, variants))
    conn.commit()
    conn.close()
    return path


# -avimas carries the stress of its -a-; -inis words here stress the final short i
FORMS = ["važiãvimas", "keliãvimas", "dainãvimas", "meluõjo", "dainuõjo", "keliuõjo"]


def test_rules_keep_only_endings_that_change_the_inherited_answer():
    pairs = [("xa", (1, GRAVE)), ("ya", (1, GRAVE)), ("za", (1, GRAVE)), ("ko", (2, ACUTE)), ("lo", (2, ACUTE))]
    rules = learn_ending_rules(pairs, min_words=2)
    assert rules[""] == (1, GRAVE, 0.5)
    assert rules["o"] == (2, ACUTE, 0.6667)
    assert "a" not in rules  # same answer as the empty ending


def test_rules_ignore_endings_seen_in_too_few_words():
    pairs = [("ba", (1, GRAVE)), ("ca", (1, GRAVE)), ("do", (2, ACUTE))]
    assert "o" not in learn_ending_rules(pairs, min_words=2)


def test_unknown_word_takes_the_stress_of_its_ending(tmp_path: Path):
    db = _db(tmp_path / "lex.sqlite", FORMS)
    before = KirtisEngine(mode="lexicon", lexicon_db=db).accentuate("ragavimas").tokens[0]
    assert before.source == "lexicon_heuristic"
    write_ending_rules(db, min_words=2)
    tok = KirtisEngine(mode="lexicon", lexicon_db=db).accentuate("ragavimas").tokens[0]
    assert tok.kirtis == "ragãvimas"
    assert tok.source == "ending_rule"
    assert 0 < tok.confidence <= 1


def test_known_word_and_homograph_keep_their_lexicon_source(tmp_path: Path):
    db = _db(tmp_path / "lex.sqlite", [*FORMS, "rãgavimas"], homographs=("rãgavimas",))
    write_ending_rules(db, min_words=2)
    eng = KirtisEngine(mode="lexicon", lexicon_db=db)
    known, hom = eng.accentuate("važiavimas ragavimas").tokens
    assert (known.kirtis, known.source) == ("važiãvimas", "lexicon")
    assert (hom.kirtis, hom.source) == ("rãgavimas", "lexicon_heuristic")


def test_rule_that_is_illegal_for_the_word_falls_back_to_a_shorter_ending(tmp_path: Path):
    db = _db(tmp_path / "lex.sqlite", FORMS)
    write_ending_rules(db, min_words=2)
    conn = sqlite3.connect(db)
    conn.execute("INSERT OR REPLACE INTO ending_rules VALUES ('gavimas', 7, ?, 1.0)", (ACUTE,))  # on the g
    conn.commit()
    conn.close()
    cell = MorphLexicon(db).ending_stress("ragavimas")
    assert cell is not None and cell[0] == stress_of("ragãvimas")


def test_lexicon_without_rules_or_without_file_still_works(tmp_path: Path):
    assert MorphLexicon(_db(tmp_path / "old.sqlite", FORMS)).ending_stress("ragavimas") is None
    assert MorphLexicon(tmp_path / "missing.sqlite").ending_stress("ragavimas") is None


def test_cli_adds_rules_to_an_existing_lexicon(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    db = _db(tmp_path / "lex.sqlite", FORMS)
    for _ in range(2):  # running it again replaces the table
        assert main(["corpus-rules", "--lexicon-db", str(db), "--min-words", "2"]) == 0
    stats = json.loads(capsys.readouterr().out.split("}\n")[0] + "}")
    assert stats["words_used"] == len(FORMS)
    assert MorphLexicon(db).ending_stress("ragavimas") is not None
    assert main(["corpus-rules", "--lexicon-db", str(tmp_path / "missing.sqlite")]) == 1
    assert not (tmp_path / "missing.sqlite").exists()
