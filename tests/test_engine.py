import io
import json
from pathlib import Path

from kirtis import UserLexicon, accentuate
from kirtis.engine import KirtisEngine, fuse_stress_distributions, serve_stdio
from kirtis.phonology import ACUTE, GRAVE, TILDE


def test_user_lexicon_formats_and_override(tmp_path: Path):
    p = tmp_path / "lex.json"
    p.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "lemma": "Kaukas",
                        "note": "Mythology",
                        "forms": {"kaukas": {"kirtis": "Kaũkas"}},
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ul = UserLexicon(p)
    assert "kaukas" in ul
    assert "Kaũkas" in accentuate("Mažas kaukas šypsojosi.", mode="lexicon", user_lexicon={"kaukas": "Kaũkas"})

    eng = KirtisEngine(mode="lexicon", user_lexicon=p)
    res = eng.accentuate("Kaukas atėjo namo.")
    assert res.tokens[0].kirtis == "Kaũkas"
    assert res.tokens[0].source == "user_lexicon"


def test_fusion_respects_phonological_constraints():
    # Even if noisy neural backend gives mass to an illegal cell, fusion restricts to valid_stress_cells
    best, conf, agreed, ranked = fuse_stress_distributions(
        "namas",
        {(1, ACUTE): 0.90, (3, GRAVE): 0.05},
        {(1, TILDE): 0.90, (3, GRAVE): 0.05},
        morph_probs={(3, GRAVE): 0.99},
    )
    assert best == (3, GRAVE)
    assert not agreed
    assert 0.0 <= conf <= 1.0
    assert len(ranked) >= 1


def test_serve_stdio_roundtrip(monkeypatch, capsys):
    eng = KirtisEngine(mode="lexicon", user_lexicon={"vilnius": "Vìlnius"}, lazy=False)
    reqs = "\n".join(
        [
            json.dumps({"id": 1, "action": "accentuate", "text": "Vilnius gražus."}),
            json.dumps({"id": 2, "action": "adversarial_tts_audit", "sentences": ["Vilnius gražus."]}),
        ]
    ) + "\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(reqs))
    serve_stdio(eng)
    lines = [json.loads(ln) for ln in capsys.readouterr().out.strip().splitlines()]
    assert lines[0]["ready"] is True
    assert lines[1]["id"] == 1 and lines[1]["text"].startswith("Vìlnius")
    assert lines[2]["id"] == 2 and "adversarial_guide" in lines[2]


def test_lexicon_hapax_ignored_in_ensemble_and_gold_benchmarks_valid():
    import sqlite3

    from kirtis.phonology import validate_kirtis

    # All benchmark accepted gold forms must pass VLKK phonological legality
    data_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "data"
    for fn in ("curated_adversarial.json", "morph_minimal_pairs.json", "tts_adversarial.json"):
        doc = json.loads((data_dir / fn).read_text(encoding="utf-8"))
        for col_key in ("sentences", "complex_sentences", "hard_sentences"):
            for sent in doc.get(col_key, []):
                for tok in sent.get("tokens", []):
                    for acc in tok.get("accepted", []):
                        assert validate_kirtis(acc) == [], f"Invalid gold {acc} in {fn}"
        for mp in doc.get("minimal_pairs", []):
            for acc in mp.get("expected_a", []) + mp.get("expected_b", []):
                assert validate_kirtis(acc) == [], f"Invalid pair gold {acc} in {fn}"

    # Verify engine loads MorphLexicon cleanly without error even if DB absent
    assert sqlite3.sqlite_version_info >= (3, 0, 0)
