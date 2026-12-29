#!/usr/bin/env python3
"""Render the README benchmark tables (Markdown) from a `benchmarks/runner.py --json-out` report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kirtis.evalstats import wilson_interval


def _frac(k: int, n: int) -> str:
    return f"`{k:,}/{n:,}`"


def _ci(pair: list[float] | None) -> str:
    return f"{pair[0]:.2f}–{pair[1]:.2f}" if pair else "–"


def _wilson_pct(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{100 * lo:.1f}–{100 * hi:.1f}"


def _pc(x: float | None) -> str:
    """A percentage cell; an empty class (no tokens) has no percentage."""
    return "–" if x is None else f"{x:.2f}"


def _p(p: float) -> str:
    if p < 1e-300:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.0e}".replace("e-0", "e-")
    return f"{p:.3f}"


def _main_table(s: dict[str, Any], metric: str, *, with_position: bool = False) -> list[str]:
    # Tokens/s is left out: ensemble rows reuse the standalone rows' memoised model outputs.
    pos_head, pos_rule = ("| Right letter, any mark ", "| --- ") if with_position else ("", "")
    out = [
        f"| System | Token {metric} | 95% CI | Errors | Whole sentences | 95% CI {pos_head}| ECE |",
        f"| --- | --- | --- | --- | --- | --- {pos_rule}| --- |",
    ]
    for y in s["systems"]:
        pos = f"| {y['pos_pct']:.2f}% " if with_position else ""
        out.append(
            f"| {y['system']} | {_frac(y['token_exact'], y['token_total'])} ({y['token_pct']:.2f}%) | {_ci(y['token_ci95'])} "
            f"| {y['token_errors']:,} | {_frac(y['sent_exact'], y['sent_total'])} ({y['sent_pct']:.2f}%) | {_ci(y['sent_ci95'])} "
            f"{pos}| {y['ece']:.4f} |"
        )
    return out


def _class_table(s: dict[str, Any], metric: str) -> list[str]:
    tc = s["token_classes"]
    out = [
        f"By token class and lexicon stratum ({metric} %, count in the header):",
        "",
        f"| System | Regular words ({tc['regular']:,}) | ALL-CAPS ({tc['all_caps']:,}) | Unmarked ({tc['unmarked']:,}) "
        f"| Homographs ({s['homograph_tokens']:,}) | Not in lexicon ({s['oov_tokens']:,}) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for y in s["systems"]:
        bc = y["by_class"]
        out.append(
            f"| {y['system']} | {_pc(bc['regular']['pct'])} | {_pc(bc['all_caps']['pct'])} | {_pc(bc['unmarked']['pct'])} "
            f"| {_pc(y['homograph_pct'])} | {_pc(y['oov_pct'])} |"
        )
    return out


def _kinds_table(s: dict[str, Any], title: str) -> list[str]:
    out = [
        title,
        "",
        "| System | Wrong syllable | Wrong tone | Missing mark | Spurious mark | Other |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for y in s["systems"]:
        k = y["error_kinds"]
        out.append(
            f"| {y['system']} | {k['wrong_syllable']:,} | {k['wrong_tone']:,} | {k['missing_mark']:,} | {k['spurious_mark']:,} | {k['other']:,} |"
        )
    return out


def _paired_cells(pr: dict[str, Any]) -> str:
    return (
        f"{pr['only_system_correct']:,} | {pr['only_versus_correct']:,} | {pr['diff_pp']:+.2f} "
        f"| {pr['diff_ci95_pp'][0]:+.2f} to {pr['diff_ci95_pp'][1]:+.2f} | {_p(pr['mcnemar_p'])} |"
    )


def suite_2_tables(s2: dict[str, Any]) -> list[str]:
    out: list[str] = []
    docs = s2.get("docs") or {}
    out.append(
        f"{s2['sentences_used']:,} sentences / {s2['tokens_used']:,} word tokens from {len(docs)} documents "
        f"({s2['duplicates_skipped']} duplicate sentences skipped). "
        f"Token classes: {s2['token_classes']['regular']:,} regular words, "
        f"{s2['token_classes']['all_caps']:,} ALL-CAPS words, "
        f"{s2['token_classes']['unmarked']:,} tokens the corpus leaves unmarked (initials, acronyms, foreign words). "
        f"Strata: {s2['homograph_tokens']:,} lexicon homographs, {s2['oov_tokens']:,} tokens absent from the lexicon."
    )
    out.append("")
    out += _main_table(s2, "agreement")
    out.append("")
    out += _class_table(s2, "agreement")
    out.append("")
    out.append("By document (token agreement %, tokens in the header):")
    out.append("")
    names = sorted(docs)
    out.append("| System | " + " | ".join(f"{d} ({docs[d]['tokens']:,})" for d in names) + " |")
    out.append("| --- |" + " --- |" * len(names))
    for y in s2["systems"]:
        out.append(f"| {y['system']} | " + " | ".join(_pc(y["by_doc"][d]["pct"]) for d in names) + " |")
    out.append("")
    out += _kinds_table(s2, "Disagreements by kind:")
    if s2.get("paired"):
        out.append("")
        ref = s2["paired"][0]["system"]
        out.append(f"Paired comparison of **{ref}** against each other system on the same tokens:")
        out.append("")
        out.append("| Versus | Only it is right | Only the other is right | Difference (pp) | 95% CI (pp) | McNemar p |")
        out.append("| --- | --- | --- | --- | --- | --- |")
        for pr in s2["paired"]:
            out.append(f"| {pr['versus']} | {_paired_cells(pr)}")
    return out


def suite_3_tables(s3: dict[str, Any]) -> list[str]:
    """Tables for the hand-stressed reference: counts, intervals, genre parts, error kinds, every pair."""
    out: list[str] = []
    src = s3.get("source") or {}
    parts = s3.get("parts") or {}
    tc = s3["token_classes"]
    part_txt = ", ".join(f"{name} {parts[name]['sentences']:,} sentences / {parts[name]['tokens']:,} tokens" for name in sorted(parts))
    cite = (
        f"*{src['title']}* (ed. {src['editor']}; {src['publisher']}, {src['year']}; ISBN {src['isbn']})"
        if src.get("title")
        else f"`{src.get('id', 'user-supplied file')}`"
    )
    out.append(
        f"{s3['sentences_used']:,} sentences / {s3['tokens_used']:,} word tokens carrying {s3['stress_marks']:,} hand-placed stress marks, "
        f"from {cite}: {part_txt}. {s3['duplicates_skipped']} repeated sentences skipped. "
        f"Token classes: {tc['regular']:,} regular words, {tc['all_caps']:,} ALL-CAPS words, "
        f"{tc['unmarked']:,} tokens the reference leaves unmarked (foreign words, initials, letter names, a few bare words in the print). "
        f"Strata: {s3['homograph_tokens']:,} lexicon homographs, {s3['oov_tokens']:,} tokens absent from the lexicon."
    )
    if s3.get("subsample"):
        out.append(f"Evenly spaced subsample of {s3['subsample']:,} sentences, not the full set.")
    ov = s3.get("corpus_overlap")
    if ov:
        out.append("")
        out.append(
            f"Overlap with the training corpus: {ov['shared_with_rows_below_100k']} of the {ov['sentences_checked']:,} sentences long enough to check "
            f"share a {ov['ngram']}-word sequence with rows below 100,000 of `meldynamics/lt-stressed-corpus`, "
            f"and {ov['shared_with_rows_from_100k']} more with the rows from 100,000 on."
        )
    out.append("")
    out += _main_table(s3, "accuracy", with_position=True)
    out.append("")
    names = sorted(parts)
    out.append("By genre (token accuracy with its 95% CI; tokens in the header):")
    out.append("")
    out.append("| System | " + " | ".join(f"{d.capitalize()} ({parts[d]['tokens']:,}) | 95% CI" for d in names) + " |")
    out.append("| --- |" + " --- | --- |" * len(names))
    for y in s3["systems"]:
        cells = " | ".join(f"{_pc(y['by_part'][d]['pct'])} | {_ci(y['by_part'][d]['ci95'])}" for d in names)
        out.append(f"| {y['system']} | {cells} |")
    out.append("")
    out += _class_table(s3, "accuracy")
    out.append("")
    out += _kinds_table(s3, "Errors by kind:")
    if s3.get("paired"):
        out.append("")
        out.append("Paired comparison of every two systems on the same tokens (difference = first minus second; p-values are not adjusted for the number of comparisons):")
        out.append("")
        out.append("| System | Versus | Only the first is right | Only the second is right | Difference (pp) | 95% CI (pp) | McNemar p |")
        out.append("| --- | --- | --- | --- | --- | --- | --- |")
        for pr in s3["paired"]:
            out.append(f"| {pr['system']} | {pr['versus']} | {_paired_cells(pr)}")
    if s3.get("variant_aware"):
        out += ["", "#### Strict and variant-aware scores", ""] + variant_tables(s3)
    return out


def variant_tables(s3: dict[str, Any]) -> list[str]:
    """Strict and variant-aware counts side by side. The strict score stays the main one."""
    va = s3["variant_aware"]
    out = [
        f"{va['pool_tokens']:,} of the {s3['tokens_used']:,} tokens ({va['pool_spellings']:,} spellings) are wrong under the strict score in at least one system. "
        f"{va['looked_up_spellings']:,} of those spellings, holding {va['looked_up_tokens']:,} of the tokens "
        f"({100 * va['looked_up_tokens'] / max(1, va['pool_tokens']):.1f}%), were looked up; the rest get no credit. The last column estimates the credit if all had been looked up, from a random sample of the less frequent words. "
        f"The list has {va['accepted_entries']} words with an accepted variant and {va['attested_entries']} attested only in LKŽ.",
        "",
        "| System | Strict (main) | 95% CI | Variant-aware | 95% CI | Credited | LKŽ only, not credited | Errors looked up | Whole sentences, strict → variant-aware | Estimated credit with full lookup |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    strict = {y["system"]: y for y in s3["systems"]}
    for v in va["systems"]:
        y = strict[v["system"]]
        est = v.get("estimated_full_credit")
        estimate = f"{est['tokens']:,} ({est['ci95'][0]:,}–{est['ci95'][1]:,})" if est else "–"
        out.append(
            f"| {v['system']} | {_frac(y['token_exact'], y['token_total'])} ({y['token_pct']:.2f}%) | {_ci(y['token_ci95'])} "
            f"| {_frac(v['token_exact'], v['token_total'])} ({v['token_pct']:.2f}%) | {_ci(v['token_ci95'])} | {v['credited']:,} | {v['attested_not_credited']:,} "
            f"| {_frac(v['errors_looked_up'], y['token_total'] - y['token_exact'])} "
            f"| {y['sent_exact']:,} → {v['sent_exact']:,} ({y['sent_pct']:.2f}% → {v['sent_pct']:.2f}%) | {estimate} |"
        )
    out += [
        "",
        "Paired comparisons under both scores (difference = first minus second; p-values are not adjusted for the number of comparisons):",
        "",
        "| System | Versus | Strict: difference (pp) | 95% CI (pp) | McNemar p | Variant-aware: difference (pp) | 95% CI (pp) | McNemar p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a, b in zip(s3["paired"], va["paired"], strict=True):
        cells = " | ".join(
            f"{pr['diff_pp']:+.2f} | {pr['diff_ci95_pp'][0]:+.2f} to {pr['diff_ci95_pp'][1]:+.2f} | {_p(pr['mcnemar_p'])}" for pr in (a, b)
        )
        out.append(f"| {a['system']} | {a['versus']} | {cells} |")
    return out


def suite_7_tables(s7: dict[str, Any]) -> list[str]:
    """Tables for the LIEPA prompts: agreement on the words the reference marks, every pair of systems."""
    out: list[str] = []
    src = s7.get("source") or {}
    out.append(
        f"{s7['phrases_used']:,} unique phrases of [`{src.get('repo', 'meldynamics/liepa-tts')}`]({src.get('url', '')}) "
        f"({src.get('licence', 'CC BY 4.0')}) holding {s7['words_in_phrases']:,} words, of which the reference marks {s7['tokens_used']:,}; "
        f"only those are scored. {src.get('recordings', 0):,} recordings by four speakers reduce to {src.get('unique_phrases', 0):,} phrases; "
        f"{s7['phrases_too_short']:,} with fewer than three words and {s7['phrases_without_marks']:,} without any mark are left out. "
        f"Strata of the scored words: {s7['homograph_tokens']:,} lexicon homographs, {s7['oov_tokens']:,} absent from the lexicon."
    )
    ov = s7.get("corpus_overlap")
    if ov:
        out.append("")
        out.append(
            f"Overlap with the training corpus: {ov['shared_with_rows_below_100k']} of the {ov['sentences_checked']:,} phrases long enough to check "
            f"share a {ov['ngram']}-word sequence with rows below 100,000 of `meldynamics/lt-stressed-corpus`, "
            f"and {ov['shared_with_rows_from_100k']} more with the rows from 100,000 on."
        )
    out.append("")
    out += _main_table(s7, "agreement", with_position=True)
    out.append("")
    out.append("By lexicon stratum (agreement %, scored words in the header):")
    out.append("")
    out.append(f"| System | Homographs ({s7['homograph_tokens']:,}) | Not in lexicon ({s7['oov_tokens']:,}) |")
    out.append("| --- | --- | --- |")
    for y in s7["systems"]:
        out.append(f"| {y['system']} | {_pc(y['homograph_pct'])} | {_pc(y['oov_pct'])} |")
    out.append("")
    out += _kinds_table(s7, "Disagreements by kind:")
    if s7.get("paired"):
        out.append("")
        out.append("Paired comparison of every two systems on the same words (difference = first minus second; p-values are not adjusted for the number of comparisons):")
        out.append("")
        out.append("| System | Versus | Only the first agrees | Only the second agrees | Difference (pp) | 95% CI (pp) | McNemar p |")
        out.append("| --- | --- | --- | --- | --- | --- | --- |")
        for pr in s7["paired"]:
            out.append(f"| {pr['system']} | {pr['versus']} | {_paired_cells(pr)}")
    return out


def curated_tables(report: dict[str, Any]) -> list[str]:
    out: list[str] = []
    s1 = report.get("suite_1")
    s5 = {y["system"]: y for y in (report.get("suite_5") or {}).get("systems", [])}
    if s1:
        out.append("| System | Suite 1 tokens | 95% CI | Suite 1 sentences | Suite 1 pairs | Suite 5 pairs | 95% CI | Suite 5 tokens |")
        out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for y in s1["systems"]:
            z = s5.get(y["system"])
            s5_cells = (
                f"`{z['pair_exact']}/{z['pair_total']}` | {_wilson_pct(z['pair_exact'], z['pair_total'])} | `{z['complex_exact']}/{z['complex_total']}`"
                if z
                else "– | – | –"
            )
            out.append(
                f"| {y['system']} | `{y['token_exact']}/{y['token_total']}` | {_wilson_pct(y['token_exact'], y['token_total'])} "
                f"| `{y['sent_exact']}/{y['sent_total']}` | `{y['pair_exact']}/{y['pair_total']}` | {s5_cells} |"
            )
    s6_all = {"kirtis Ensemble": report.get("suite_6"), **(report.get("suite_6_alt") or {})}
    s4_all = {"kirtis Ensemble": report.get("suite_4"), **(report.get("suite_4_alt") or {})}
    for name, s6 in s6_all.items():
        if not s6:
            continue
        s4 = s4_all.get(name) or {}
        inv = "all pass" if s4 and all(v is True or v == 0 for v in s4.values()) else f"{s4}"
        checks = "pass" if all(s6[k] for k in ("trap_legality_passed", "tag_cleanliness_passed", "per_sentence_homograph_passed")) else "FAIL"
        out.append("")
        out.append(
            f"- **{name}** — Suite 4 invariants: {inv}; Suite 6 hard tokens "
            f"`{s6['hard_token_exact']}/{s6['hard_token_total']}` (95% CI {_wilson_pct(s6['hard_token_exact'], s6['hard_token_total'])}), "
            f"watchlist checks: {checks}; misses: "
            + (", ".join(f"`{e['word']}` → `{e['pred']}`" for e in s6["hard_errors"]) or "none")
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    args = ap.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    lines: list[str] = []
    if report.get("suite_2", {}).get("systems"):
        lines += ["### Corpus agreement", ""] + suite_2_tables(report["suite_2"]) + [""]
    if report.get("suite_3", {}).get("systems"):
        lines += ["### Accuracy against hand-verified stress", ""] + suite_3_tables(report["suite_3"]) + [""]
    if report.get("suite_7", {}).get("systems"):
        lines += ["### Agreement with LIEPA synthesizer stress", ""] + suite_7_tables(report["suite_7"]) + [""]
    cur = curated_tables(report)
    if cur:
        lines += ["### Curated regression suites", ""] + cur
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
