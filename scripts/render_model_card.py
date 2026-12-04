#!/usr/bin/env python3
"""Render a Hugging Face model card for a fine-tuned kirtis backbone from measured results.

Every number in the card comes from two files: the `training_metrics.json` the training script wrote
next to the checkpoint, and a `benchmarks/runner.py --json-out` report in which the model was passed
as `--model ... --model-label <label>`. Nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.render_tables import (  # noqa: E402
    _class_table,
    _main_table,
    _paired_cells,
    curated_tables,
)

FRONT_MATTER = """---
license: cc-by-4.0
base_model: {base_model}
language:
  - lt
pipeline_tag: token-classification
datasets:
  - meldynamics/lt-stressed-corpus
tags:
  - lithuanian
  - accentuation
  - kirciavimas
  - xlm-roberta
  - kirtis
  - pitch-accent
---
"""

USAGE = """## Usage

With [`kirtis`](https://github.com/Algiras/kirtis), standalone or as the backbone of the ensemble:

```python
from kirtis import KirtisEngine
from kirtis.backends import BananoBackend

backend = BananoBackend(model_id="{repo}")
preds = backend.predict_tokens(["Trečias", "namo", "aukštas", "švietė", "."])

engine = KirtisEngine(banano_model="{repo}")
print(engine.accentuate("Trečias namo aukštas švietė šiltai.").text)
```

With `transformers`:

```python
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForTokenClassification.from_pretrained("{repo}").eval()

words = ["Trečias", "namo", "aukštas", "švietė", "šiltai", "."]
enc = tokenizer([words], is_split_into_words=True, return_tensors="pt")
with torch.no_grad():
    logits = model(**enc).logits[0]
# 37 classes: 0 = no stress mark; 1..36 = 1 + syllable_index * 3 + accent_index,
# accent_index 0 = grave (short), 1 = acute, 2 = tilde.
```
"""


def _n(k: int, n: int) -> str:
    return f"`{k:,}/{n:,}` ({100.0 * k / n:.2f}%)" if n else "–"


def _training_section(m: dict[str, Any]) -> list[str]:
    ds = m.get("data_stats") or {}
    ws = m.get("word_stats") or {}
    hist = m.get("history") or []
    select_on = m.get("select_on", "sentence")
    out = [
        "## Training",
        "",
        f"- **Base checkpoint:** [`{m['base_model']}`](https://huggingface.co/{m['base_model']}) (CC-BY-4.0). "
        f"{m['trainable_params'] / 1e6:.1f}M of {m['total_params'] / 1e6:.1f}M parameters were trained; the lower layers stayed frozen.",
        f"- **Sentences:** {ds.get('train_examples', 0):,} deduplicated sentences from rows below 98,000 of "
        "[`meldynamics/lt-stressed-corpus`](https://huggingface.co/datasets/meldynamics/lt-stressed-corpus), "
        f"{ds.get('caps_augmented', 0):,} of them converted to ALL-CAPS; {ds.get('dev_examples', 0):,} dev sentences from rows 98,000 to 99,999. "
        "The stress layer of that corpus was produced automatically and is not hand-verified. "
        f"{ds.get('skipped_illegal', 0) + ds.get('skipped_unmapped', 0):,} of {ds.get('stressed_alpha', 0):,} stressed words "
        "were left out because their marks could not be mapped to a legal label.",
    ]
    if ws.get("word_examples"):
        out.append(
            f"- **Isolated words:** {ws['word_examples']:,} extra examples holding {ws.get('mapped_stressed', 0):,} isolated word forms, "
            f"sampled from {ws.get('word_records', 0):,} forms for which the kirtis lexicon has exactly one stress pattern. "
            "The form inventory comes from *Assessment Data of the Dictionary of Modern Lithuanian versus Joint Corpora* "
            "(V. Dadurkevičius, CLARIN-LT, [hdl 20.500.11821/36](https://hdl.handle.net/20.500.11821/36), CC BY 4.0), which has no stress marks; "
            "the stress labels are the lexicon's. Five percent of lemmas were held out of this word list, with all their forms, as a word dev set; "
            "those forms can still occur in the training sentences (see below)."
        )
    if hist:
        last = hist[-1]
        score_key = "select_score" if "select_score" in hist[0] else "dev_tok_acc"
        best = max(hist, key=lambda h: h.get(score_key, -1.0))
        base = hist[0]
        what = {"sentence": "sentence-dev token accuracy", "word": "word-dev accuracy", "mean": "the mean of sentence-dev and word-dev token accuracy"}[select_on]
        out.append(f"- **Schedule:** {last['step']:,} steps over {last.get('epoch', '?')} epochs; the checkpoint kept is the one at step {best['step']:,}, chosen on {what}.")
        out.append("")
        head = "| Checkpoint | Sentence dev tokens | Sentence dev sentences | ECE |"
        rule = "| --- | --- | --- | --- |"
        has_word = "word_dev_tok_total" in best
        if has_word:
            head += " Word dev (lemmas held out of the word list) |"
            rule += " --- |"
        out += [head, rule]
        for name, h in ((f"`{m['base_model']}` before training", base), (f"Kept checkpoint (step {best['step']:,})", best)):
            row = (
                f"| {name} | {_n(h['dev_tok_exact'], h['dev_tok_total'])} | {_n(h['dev_sent_exact'], h['dev_sent_total'])} | {h['dev_ece']:.4f} |"
            )
            if has_word:
                row += f" {_n(h['word_dev_tok_exact'], h['word_dev_tok_total'])} |"
            out.append(row)
    out += _overlap_section(m)
    out += [
        "",
        "Rows from 100,000 on (Suite 2 below) and the hand-stressed reference (Suite 3) were not used for training or for choosing the checkpoint.",
        "Training script: [`training/train_kirtis_v1.py`](https://github.com/Algiras/kirtis/blob/main/training/train_kirtis_v1.py).",
    ]
    return out


def _overlap_section(m: dict[str, Any]) -> list[str]:
    """How much of the word dev set also occurs in the training sentences, from `training/word_dev_overlap.py`."""
    ov = m.get("word_dev_overlap")
    if not ov:
        if (m.get("word_stats") or {}).get("word_dev_examples"):
            return ["", "The word dev set is held out of the word list only; how many of its forms also occur in the training sentences was not counted."]
        return []
    out = [
        "",
        f"**The word dev set is not unseen vocabulary.** It is held out of the word list only: {ov['dev_forms_in_training_sentences']:,} of its "
        f"{ov['dev_forms']:,} forms ({100.0 * ov['dev_forms_in_training_sentences'] / ov['dev_forms']:.1f}%) also occur in the "
        f"{ov['training_sentences']:,} training sentences, and their stress labels come from a lexicon built largely from the same corpus. "
        f"Of the {ov['sample_forms']:,} forms scored, {ov['sample_forms_in_training_sentences']:,} occur in those sentences.",
    ]
    if ov.get("systems"):
        out += [
            "",
            "Scored separately (standalone argmax, 12 isolated words per input; this count includes a few words the training script's own dev metric leaves out):",
            "",
            "| System | All scored forms | Forms that occur in the training sentences | Forms that do not |",
            "| --- | --- | --- | --- |",
        ]
        for name, r in ov["systems"].items():
            out.append(f"| {name} | {_n(*r['all'])} | {_n(*r['in_training_sentences'])} | {_n(*r['not_in_training_sentences'])} |")
    return out


def _hide_labels(report: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Drop the rows and pairs of models that are in the report but are not published, so a card does not cite them."""
    hidden = {f"{label} (standalone)" for label in labels} | {f"kirtis Ensemble ({label})" for label in labels}
    if not hidden:
        return report
    out = dict(report)
    for key, suite in report.items():
        if not isinstance(suite, dict) or "systems" not in suite:
            continue
        suite = dict(suite)
        suite["systems"] = [y for y in suite["systems"] if y["system"] not in hidden]
        for pairs in ("paired", "paired_models"):
            if suite.get(pairs):
                suite[pairs] = [pr for pr in suite[pairs] if pr["system"] not in hidden and pr["versus"] not in hidden]
        out[key] = suite
    return out


def _relevant_pairs(pairs: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    mine = {f"{label} (standalone)", f"kirtis Ensemble ({label})"}
    keep = []
    for pr in pairs:
        names = (pr["system"], pr["versus"])
        if not any(n in mine for n in names):
            continue
        if any(n.startswith(("Lexicon", "LitLat")) for n in names):
            continue
        keep.append(pr)
    return keep


def _pair_table(pairs: list[dict[str, Any]]) -> list[str]:
    out = [
        "| System | Versus | Only the first is right | Only the second is right | Difference (pp) | 95% CI (pp) | McNemar p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    out += [f"| {pr['system']} | {pr['versus']} | {_paired_cells(pr)}" for pr in pairs]
    return out


def _gold_error_note(s3: dict[str, Any], label: str) -> str:
    """Where the standalone model's Suite 3 errors fall, from the report's strata counts."""
    for y in s3.get("systems") or []:
        if y["system"] == f"{label} (standalone)" and y["token_errors"]:
            oov = y["oov_total"] - y["oov_exact"]
            hom = y["homograph_total"] - y["homograph_exact"]
            return (
                f" Of this model's {y['token_errors']:,} standalone errors there, {oov:,} are on words absent from the kirtis lexicon "
                f"and {hom:,} on lexicon homographs."
            )
    return ""


def _measurements(report: dict[str, Any], label: str) -> list[str]:
    out = ["## Measurements", ""]
    s2 = report.get("suite_2") or {}
    s3 = report.get("suite_3") or {}
    s7 = report.get("suite_7") or {}
    out += [
        "All systems in a table were run on the same tokens in one pass of "
        "[`benchmarks/runner.py`](https://github.com/Algiras/kirtis/blob/main/benchmarks/runner.py). "
        "Intervals are Wilson 95% intervals; paired comparisons use the exact McNemar test and a sentence-cluster bootstrap, "
        "and their p-values are not adjusted for the number of comparisons. "
        "`kirtis Ensemble` is the toolkit's lexicon + two-model fusion; the name in brackets is the backbone it uses.",
        "",
    ]
    if s2.get("systems"):
        out += [
            "### Agreement with the corpus stress layer (Suite 2)",
            "",
            f"{s2['sentences_used']:,} sentences / {s2['tokens_used']:,} word tokens from {len(s2.get('docs') or {})} documents: "
            "every eligible row from 100,000 on of `meldynamics/lt-stressed-corpus`. "
            "The reference is that corpus's automatic stress layer, the same kind of labels the model was trained on, "
            "so this measures how well the model reproduces that annotation on unseen documents of one genre (parliamentary transcripts). "
            "It is agreement, not accuracy.",
            "",
        ]
        out += _main_table(s2, "agreement")
        out.append("")
        out += _class_table(s2, "agreement")
        pairs = _relevant_pairs((s2.get("paired_models") or []) + (s2.get("paired") or []), label)
        if pairs:
            out += ["", "Paired comparisons (difference = first minus second):", ""] + _pair_table(pairs)
        out.append("")
    if s3.get("systems"):
        src = s3.get("source") or {}
        cite = f"*{src['title']}* (ed. {src['editor']}, {src['year']})" if src.get("title") else "a hand-accented reference"
        out += [
            "### Accuracy against hand-placed stress (Suite 3)",
            "",
            f"{s3['sentences_used']:,} sentences / {s3['tokens_used']:,} word tokens of fiction and poetry from {cite}, "
            "stressed by hand. The text is all rights reserved and is not redistributed; it is used for evaluation only. "
            "Its vocabulary and genre differ from the training corpus, and "
            f"{s3['oov_tokens']:,} of its tokens are absent from the kirtis lexicon.",
            "",
        ]
        out += _main_table(s3, "accuracy", with_position=True)
        out.append("")
        out += _class_table(s3, "accuracy")
        pairs = _relevant_pairs(s3.get("paired") or [], label)
        if pairs:
            out += ["", "Paired comparisons (difference = first minus second):", ""] + _pair_table(pairs)
        out.append("")
    if s7.get("systems"):
        src = s7.get("source") or {}
        out += [
            "### Agreement with LIEPA synthesizer stress (Suite 7)",
            "",
            f"{s7['phrases_used']:,} short read prompts of [`{src.get('repo', 'meldynamics/liepa-tts')}`]"
            f"({src.get('url', 'https://huggingface.co/datasets/meldynamics/liepa-tts')}) ({src.get('licence', 'CC BY 4.0')}) "
            f"with {s7['tokens_used']:,} stress-marked words; only marked words are scored, and a phrase counts as whole when all of them agree. "
            "The reference was reconstructed by the LIEPA synthesizer's text processor and corrected by listening on a subset: "
            "a second automatic tool, not a hand-verified one, so this is agreement, not accuracy. "
            "It was not used for training or for choosing the checkpoint. "
            "The kirtis lexicon includes a pronunciation lexicon built on LIEPA-3 resources (`svogunas/g2p-lt-lexicon`), "
            "so this reference is not independent of the lexicon or of training labels taken from it.",
            "",
        ]
        out += _main_table(s7, "agreement", with_position=True)
        out += [
            "",
            "By lexicon stratum (agreement %, scored words in the header):",
            "",
            f"| System | Homographs ({s7['homograph_tokens']:,}) | Not in lexicon ({s7['oov_tokens']:,}) |",
            "| --- | --- | --- |",
        ]
        out += [f"| {y['system']} | {y['homograph_pct']:.2f} | {y['oov_pct']:.2f} |" for y in s7["systems"]]
        pairs = _relevant_pairs(s7.get("paired") or [], label)
        if pairs:
            out += ["", "Paired comparisons (difference = first minus second):", ""] + _pair_table(pairs)
        out.append("")
    cur = curated_tables(report)
    if cur:
        out += [
            "### Curated regression suites",
            "",
            "Small hand-written suites from [`Algimantas/kirtis-benchmarks`](https://huggingface.co/datasets/Algimantas/kirtis-benchmarks). "
            "They were written while developing the ensemble's rules, so they are regression checks, not an estimate of accuracy on new text.",
            "",
        ] + cur + [""]
    out += [
        "### What these numbers do not show",
        "",
        "- Suite 2 cannot tell a model error from a reference error, and covers one genre.",
        "- Suite 3 is one anthology of fiction and poetry." + _gold_error_note(s3, label),
    ]
    if s7.get("systems"):
        out.append("- Suite 7 is agreement with a second automatic tool on prompts of about five words, and its reference shares a source with the kirtis lexicon.")
    out += [
        "- Speed is not reported: the benchmark reuses cached model outputs between systems, so its timings are not comparable.",
    ]
    return out


def render(report: dict[str, Any], metrics: dict[str, Any], *, label: str, repo: str) -> str:
    lines = [
        FRONT_MATTER.format(base_model=metrics["base_model"]).rstrip("\n"),
        "",
        f"# `{repo}`",
        "",
        "XLM-RoBERTa-large token classifier for **Lithuanian accentuation (*kirčiavimas*)**: for every word it predicts "
        "the stressed syllable and its accent mark (37 classes). Fine-tuned from "
        f"[`{metrics['base_model']}`](https://huggingface.co/{metrics['base_model']}) as part of the "
        "[`Algiras/kirtis`](https://github.com/Algiras/kirtis) toolkit.",
        "",
    ]
    lines += _training_section(metrics)
    lines.append("")
    lines += _measurements(report, label)
    lines += ["", USAGE.format(repo=repo).rstrip("\n"), ""]
    lines += [
        "## License and acknowledgements",
        "",
        f"Derived from [`{metrics['base_model']}`](https://huggingface.co/{metrics['base_model']}) (CC-BY-4.0) and "
        "`meldynamics/lt-stressed-corpus` (CC-BY-4.0); released under **CC-BY-4.0**. "
        "Sources of the kirtis lexicon and the word-form inventory are listed in "
        "[DATA_LICENSES.md](https://github.com/Algiras/kirtis/blob/main/DATA_LICENSES.md). The `kirtis` code is MIT-licensed.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, required=True, help="benchmarks/runner.py --json-out report that includes the model")
    ap.add_argument("--curated-report", type=Path, help="Optional second report holding suites 1, 4, 5, 6")
    ap.add_argument(
        "--extra-report",
        type=Path,
        action="append",
        default=[],
        help="A later report whose suites are added where --report has none (e.g. a run that holds Suite 7); repeatable",
    )
    ap.add_argument(
        "--hide-label",
        action="append",
        default=[],
        metavar="LABEL",
        help="Leave out the rows of a model that is in a report but is not published; repeatable",
    )
    ap.add_argument("--metrics", type=Path, required=True, help="training_metrics.json of the checkpoint")
    ap.add_argument("--label", required=True, help="The --model-label used in the report, e.g. kirtis-v2")
    ap.add_argument("--repo", required=True, help="Hub repo id, e.g. Algimantas/kirtis-v2")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.curated_report:
        cur = json.loads(args.curated_report.read_text(encoding="utf-8"))
        report.update({k: v for k, v in cur.items() if k.startswith(("suite_1", "suite_4", "suite_5", "suite_6"))})
    for extra in args.extra_report:
        more = json.loads(extra.read_text(encoding="utf-8"))
        report.update({k: v for k, v in more.items() if k.startswith("suite_") and not (report.get(k) or {}).get("systems")})
    report = _hide_labels(report, args.hide_label)
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    names = {y["system"] for s in ("suite_2", "suite_3") for y in (report.get(s) or {}).get("systems", [])}
    if f"{args.label} (standalone)" not in names:
        ap.error(f"the report has no system named '{args.label} (standalone)'")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report, metrics, label=args.label, repo=args.repo), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
