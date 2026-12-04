from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_word_dataset", Path(__file__).resolve().parent.parent / "training" / "build_word_dataset.py"
)
assert _SPEC is not None and _SPEC.loader is not None
bwd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bwd)


def test_lemma_split_is_stable_and_keeps_a_paradigm_together() -> None:
    lemmas = [f"lemma{i}" for i in range(4000)]
    first = [bwd.lemma_split(x, 5) for x in lemmas]
    assert first == [bwd.lemma_split(x, 5) for x in lemmas]
    share = first.count("dev") / len(first)
    assert 0.03 < share < 0.07
    assert bwd.lemma_split("Namas", 5) == bwd.lemma_split("namas", 5)
    assert bwd.lemma_split("namas", 0) == "train" and bwd.lemma_split("namas", 100) == "dev"


def test_usable_stress_requires_one_legal_mark_on_the_same_word() -> None:
    assert bwd.usable_stress("namas", "nãmas")
    assert not bwd.usable_stress("namas", "namas")  # no mark
    assert not bwd.usable_stress("namo", "nãmas")  # different word
    assert not bwd.usable_stress("plytų", "pĺytų")  # illegal mark


def test_type_frequency_and_missing_lists_parse(tmp_path: Path) -> None:
    types = tmp_path / "types.txt"
    types.write_text("ir\t40\t1\nlietuvos\t7\t2\nxyzq\t3\t0\nbroken line\n", encoding="utf-8")
    freq, recognised = bwd.load_type_frequencies(types)
    assert freq == {"ir": 40, "lietuvos": 7, "xyzq": 3}
    assert recognised == {"ir", "lietuvos"}
    missing = tmp_path / "missing.txt"
    missing.write_text("šiek\t17\n\nkm\t5\n", encoding="utf-8")
    assert bwd.load_missing_list(missing) == {"šiek": 17, "km": 5}
