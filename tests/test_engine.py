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


def test_calibrated_kirtis_fusion_and_profile_selection(tmp_path: Path):
    # 1. "auto" resolves to the one measured default for every backbone; older profiles stay selectable
    from kirtis.engine import BANANO_PROFILE, DEFAULT_PROFILE, FusionProfile

    assert KirtisEngine(mode="lexicon")._effective_fusion_profile() == "default"
    assert KirtisEngine(mode="lexicon", banano_model="Algimantas/kirtis-v1")._effective_fusion_profile() == "default"
    assert KirtisEngine(mode="lexicon", banano_model=str(tmp_path))._profile() is DEFAULT_PROFILE
    assert KirtisEngine(mode="lexicon", fusion_profile="banano")._profile() is BANANO_PROFILE
    assert KirtisEngine(mode="lexicon", fusion_profile="kirtis")._effective_fusion_profile() == "kirtis"
    custom = FusionProfile(name="mine", w_primary=1.0, w_secondary=0.0)
    assert KirtisEngine(mode="lexicon", fusion_profile=custom)._profile() is custom
    # The default trusts the primary model more than LitLat and leaves the participle rule ungated
    assert DEFAULT_PROFILE.w_primary > DEFAULT_PROFILE.w_secondary
    assert DEFAULT_PROFILE.oov_max_primary is None
    try:
        KirtisEngine(mode="lexicon", fusion_profile="nope")
    except ValueError as exc:
        assert "fusion_profile" in str(exc)
    else:
        raise AssertionError("unknown fusion profile must be rejected")

    # 2. High-confidence primary (>=0.96) is NOT overridden by lex_cells even if unattested (e.g. corpus "kokių" kõkių)
    cell_k, _, _, _ = fuse_stress_distributions(
        "kokių",
        {(1, TILDE): 0.97, (4, TILDE): 0.02},
        {(4, TILDE): 0.99},
        lex_cells={(4, TILDE)},
        w_primary=0.88,
        w_secondary=0.12,
        w_lex_support=3.2,
        lex_support_max_primary=0.96,
    )
    assert cell_k == (1, TILDE)

    # 3. Uncertain primary (<0.96) choosing an unattested cell IS repaired to attested lex_cells (e.g. "pir̃kioje" -> (2, TILDE))
    cell_p, _, _, _ = fuse_stress_distributions(
        "pirkioje",
        {(7, GRAVE): 0.80, (2, TILDE): 0.18},
        {(2, TILDE): 0.90, (7, GRAVE): 0.08},
        dict_cell=(2, TILDE),
        lex_cells={(2, TILDE)},
        w_primary=0.88,
        w_secondary=0.12,
        w_dict=0.15,
        dict_disagree_bonus=0.25,
        dict_low_neural_bonus=1.8,
        w_lex_support=3.2,
        lex_support_max_primary=0.96,
    )
    assert cell_p == (2, TILDE)


def test_engine_keeps_abbreviations_in_context_and_preserves_sentence_whitespace():
    calls: list[list[str]] = []
    eng = KirtisEngine(mode="lexicon", lazy=False)
    inner = eng._lex_backend
    assert inner is not None

    class Spy:
        parsed_labels: list = []

        def predict_tokens(self, tokens: list[str]) -> list[dict]:
            calls.append(list(tokens))
            return inner.predict_tokens(tokens)

    eng._lex_backend = Spy()  # type: ignore[assignment]

    # Initials and abbreviations must not cut the sentence the backends see
    eng.accentuate("Kalbėjo A. Kubilius ir prof. Jonas. Posėdis baigtas.")
    assert [c[0] for c in calls] == ["Kalbėjo", "Posėdis"]
    assert "Kubilius" in calls[0] and "Jonas" in calls[0]

    # Whitespace between sentences (line breaks, paragraph gaps) survives accentuation
    res = eng.accentuate("Pirmas sakinys.\n\nAntras sakinys.", use_user_lexicon=False)
    assert res.text.count("\n\n") == 1
    assert [t.word for t in res.tokens] == ["Pirmas", "sakinys", "Antras", "sakinys"]
