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
    # Tokens/s is left out: ensemble rows reuse the standalone rows' memoised model outputs.
    out.append("| System | Token agreement | 95% CI | Errors | Whole sentences | 95% CI | ECE |")
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    for y in s2["systems"]:
        out.append(
            f"| {y['system']} | {_frac(y['token_exact'], y['token_total'])} ({y['token_pct']:.2f}%) | {_ci(y['token_ci95'])} "
            f"| {y['token_errors']:,} | {_frac(y['sent_exact'], y['sent_total'])} ({y['sent_pct']:.2f}%) | {_ci(y['sent_ci95'])} "
            f"| {y['ece']:.4f} |"
        )
    out.append("")
    out.append("By token class and lexicon stratum (agreement %, count in the header):")
    out.append("")
    tc = s2["token_classes"]
    out.append(
        f"| System | Regular words ({tc['regular']:,}) | ALL-CAPS ({tc['all_caps']:,}) | Unmarked ({tc['unmarked']:,}) "
        f"| Homographs ({s2['homograph_tokens']:,}) | Not in lexicon ({s2['oov_tokens']:,}) |"
    )
    out.append("| --- | --- | --- | --- | --- | --- |")
    for y in s2["systems"]:
        bc = y["by_class"]
        out.append(
            f"| {y['system']} | {_pc(bc['regular']['pct'])} | {_pc(bc['all_caps']['pct'])} | {_pc(bc['unmarked']['pct'])} "
            f"| {_pc(y['homograph_pct'])} | {_pc(y['oov_pct'])} |"
        )
    out.append("")
    out.append("By document (token agreement %, tokens in the header):")
    out.append("")
    names = sorted(docs)
    out.append("| System | " + " | ".join(f"{d} ({docs[d]['tokens']:,})" for d in names) + " |")
    out.append("| --- |" + " --- |" * len(names))
    for y in s2["systems"]:
        out.append(f"| {y['system']} | " + " | ".join(_pc(y["by_doc"][d]["pct"]) for d in names) + " |")
    out.append("")
    out.append("Disagreements by kind:")
    out.append("")
    out.append("| System | Wrong syllable | Wrong tone | Missing mark | Spurious mark | Other |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for y in s2["systems"]:
        k = y["error_kinds"]
        out.append(
            f"| {y['system']} | {k['wrong_syllable']:,} | {k['wrong_tone']:,} | {k['missing_mark']:,} | {k['spurious_mark']:,} | {k['other']:,} |"
        )
    if s2.get("paired"):
        out.append("")
        ref = s2["paired"][0]["system"]
        out.append(f"Paired comparison of **{ref}** against each other system on the same tokens:")
        out.append("")
        out.append("| Versus | Only it is right | Only the other is right | Difference (pp) | 95% CI (pp) | McNemar p |")
        out.append("| --- | --- | --- | --- | --- | --- |")
        for pr in s2["paired"]:
            out.append(
                f"| {pr['versus']} | {pr['only_system_correct']:,} | {pr['only_versus_correct']:,} | {pr['diff_pp']:+.2f} "
                f"| {pr['diff_ci95_pp'][0]:+.2f} to {pr['diff_ci95_pp'][1]:+.2f} | {_p(pr['mcnemar_p'])} |"
            )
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
    cur = curated_tables(report)
    if cur:
        lines += ["### Curated regression suites", ""] + cur
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
