import json
import sqlite3
from pathlib import Path

from kirtis.cli import main


def test_cli_pure_python_commands(capsys, tmp_path: Path):
    assert main(["syllabify", "Lietuva", "pir̃kioje", "paimti"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["Lie-tu-va", "pir̃-kio-je", "pa-im-ti"]

    assert main(["ipa", "nãmas"]) == 0
    assert "ˈnaː.mas" in capsys.readouterr().out

    assert main(["validate", "plỹtų"]) == 0
    assert main(["validate", "pĺytų"]) == 1
    assert main(["validate", "kompiùteriù"]) == 1
    capsys.readouterr()

    assert main(["accent", "--mode", "lexicon", "--json", "Lietuva"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stats"]["mode"] == "lexicon"

    assert main(["predict", "--mode", "lexicon", "Senas", "--lang", "en"]) == 0
    assert "ACCENTED:" in capsys.readouterr().out

    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("CREATE TABLE words (word TEXT PRIMARY KEY, is_homograph INTEGER, total_count INTEGER, default_form TEXT, default_lemma TEXT, variants_json TEXT)")
    conn.execute("CREATE TABLE lemmas (lemma TEXT NOT NULL, upos TEXT NOT NULL, accent_class TEXT NOT NULL, canonical_form TEXT NOT NULL, PRIMARY KEY (lemma, upos))")
    conn.execute("INSERT INTO words VALUES (?, 0, 10, 'nãmo', 'namas', '[]')", ("namo",))
    conn.execute("INSERT INTO lemmas VALUES ('namas', 'NOUN', '4', 'nãmas')")
    conn.commit()
    conn.close()

    assert main(["paradigm", "namas", "--lexicon-db", str(db_path)]) == 0
    par = json.loads(capsys.readouterr().out)
    assert par["found"] is True and par["accent_classes"][0]["accent_class"] == "4"
