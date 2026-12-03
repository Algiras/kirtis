from kirtis.adversarial import (
    _is_legal_trap,
    build_adversarial_audit,
    pick_adversarial_trap,
    strip_tts_tags,
)
from kirtis.engine import KirtisEngine
from kirtis.phonology import validate_kirtis


def test_strip_tts_tags():
    assert strip_tts_tags("Senos <short pause> kalbos [breath] garsai.") == "Senos kalbos garsai."


def test_trap_selection_and_legality():
    variants = [{"kirtis": "kalbõs", "prob": 0.9}, {"kirtis": "kal̃bos", "prob": 0.1}]
    trap = pick_adversarial_trap("kalbos", "kalbõs", variants)
    assert trap == "kal̃bos"
    assert _is_legal_trap("kalbos", trap)

    for w, exp in [("pirkioje", "pir̃kioje"), ("prasideda", "prasìdeda"), ("kalvotoje", "kalvótoje")]:
        t = pick_adversarial_trap(w, exp)
        assert t is not None
        assert _is_legal_trap(w, t)
        assert validate_kirtis(t) == []


def test_adversarial_audit_keeps_opposing_homographs_distinct():
    eng = KirtisEngine(mode="lexicon", user_lexicon={"namas": "nãmas"})
    plan = build_adversarial_audit(
        [
            "Senos kalbos <short pause> garsai.",
            "Ilgi kalbos žodžiai skamba gražiai.",
            "Senas namas stovi prie upės.",
        ],
        eng,
        language="en",
    )
    assert "short" not in plan.stress_hints
    assert any(t.source == "user_lexicon" and t.key == "namas" for t in plan.targets)
    assert "CORRECT" in plan.adversarial_guide
    assert "TRAP" in plan.adversarial_guide
