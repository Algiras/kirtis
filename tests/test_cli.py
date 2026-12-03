import json

from kirtis.cli import main


def test_cli_pure_python_commands(capsys):
    assert main(["syllabify", "Lietuva", "pir̃kioje"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["Lie-tu-va", "pir̃-kio-je"]

    assert main(["ipa", "nãmas"]) == 0
    assert "ˈnaː.mas" in capsys.readouterr().out

    assert main(["validate", "plỹtų"]) == 0
    assert main(["validate", "pĺytų"]) == 1
    capsys.readouterr()

    assert main(["accent", "--mode", "lexicon", "--json", "Lietuva"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stats"]["mode"] == "lexicon"

    assert main(["predict", "--mode", "lexicon", "Senas", "--lang", "en"]) == 0
    assert "ACCENTED:" in capsys.readouterr().out
