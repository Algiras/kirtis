"""The model card renderer: Suite 7 section and leaving unpublished models out."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import render_model_card as card  # noqa: E402

REPORT = ROOT / "benchmarks" / "results" / "2026-12-04-suites-2-3-7.json"


def _report() -> dict:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_hide_labels_drops_rows_and_pairs_of_an_unpublished_model() -> None:
    report = _report()
    shown = card._hide_labels(report, ["kirtis-full"])
    for key in ("suite_2", "suite_3", "suite_7"):
        names = [y["system"] for y in shown[key]["systems"]]
        assert "kirtis-v2 (standalone)" in names
        assert not [n for n in names if "kirtis-full" in n]
        for pairs in ("paired", "paired_models"):
            for pr in shown[key].get(pairs) or []:
                assert "kirtis-full" not in pr["system"] + pr["versus"]
    # the input report is left as it was
    assert any("kirtis-full" in y["system"] for y in report["suite_7"]["systems"])
    assert card._hide_labels(report, []) is report


def test_measurements_have_a_suite_7_section_without_hidden_models() -> None:
    text = "\n".join(card._measurements(card._hide_labels(_report(), ["kirtis-full"]), "kirtis-v2"))
    assert "### Agreement with LIEPA synthesizer stress (Suite 7)" in text
    assert "kirtis-full" not in text
    assert "| kirtis Ensemble (kirtis-v2) | `20,511/21,187` (96.81%)" in text
    assert "agreement, not accuracy" in text
