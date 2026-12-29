#!/usr/bin/env python3
"""List nouns whose stem stress changes between cases: candidates for `kirtis/data/overrides.json`.

A Lithuanian noun may move its stress to the ending, but when the stem is stressed it is stressed in
the same place with the same accent. The lexicon merges several sources, so a noun that breaks this
rule (*sū̃rio* from the corpus, *sū́riui* from Wiktionary) usually has a wrong form or a form that
really belongs to another word.

This is a list to review, not a list of errors:

- either side can be the wrong one, whatever its frequency, and sometimes both are accepted;
- many conflicts are another word with the same spelling (*tiẽkime* is a verb), shown as `shared`;
  `--unshared` leaves those out and gives a shorter, more reliable list;
- a noun that is wrong in every form does not show up at all.

    python training/find_stress_conflicts.py                 # most frequent candidates
    python training/find_stress_conflicts.py --lemma sūris   # one noun, before adding an override

Needs the files that `training/build_word_dataset.py --download` writes to the local cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from build_word_dataset import AFF, DIC, ensure_archive, wordlist_cache_dir

from kirtis.corpus.hunspell import HunspellDictionary
from kirtis.engine import OVERRIDES_PATH, UserLexicon
from kirtis.phonology import stress_of, word_key

MIN_FORMS = 3  # fewer forms do not show where the stem ends
PREFIX = 3  # dictionary entries are compared with forms that share this many first letters


@dataclass(frozen=True)
class Form:
    word: str
    stressed: str
    freq: int


@dataclass(frozen=True)
class Conflict:
    lemma: str
    freq: int
    sides: list[list[Form]]  # one list per stress pattern, most frequent first


def load_nouns(cache_dir: Path) -> dict[str, list[Form]]:
    """`{lemma: forms}` for the nouns in the word-stress files."""
    out: dict[str, list[Form]] = defaultdict(list)
    for split in ("train", "dev"):
        path = cache_dir / f"word_stress_{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run training/build_word_dataset.py --download first.")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row["pos"] == "noun":
                    out[row["lemma"]].append(Form(row["word"], row["stressed"], int(row["freq"])))
    return dict(out)


def stem_conflict(lemma: str, forms: list[Form]) -> Conflict | None:
    """The noun's stem-stressed forms grouped by stress, or None when they agree."""
    if len(forms) < MIN_FORMS:
        return None
    stem = len(os.path.commonprefix([f.word for f in forms]))
    sides: dict[tuple[int, str], list[Form]] = defaultdict(list)
    for form in forms:
        cell = stress_of(form.stressed)
        if cell is not None and cell[0] < min(stem, len(form.word) - 1):
            sides[cell].append(form)
    if len(sides) < 2:
        return None
    ordered = [sorted(side, key=lambda f: -f.freq) for side in sides.values()]
    ordered.sort(key=lambda side: -sum(f.freq for f in side))
    return Conflict(lemma, sum(f.freq for f in forms), ordered)


def find_collisions(dictionary: HunspellDictionary, wanted: dict[str, set[str]]) -> dict[str, dict[str, list[str]]]:
    """`{lemma: {form: other words with that spelling}}` for the given forms."""
    owners: dict[str, set[str]] = defaultdict(set)
    for lemma, words in wanted.items():
        for word in words:
            owners[word].add(lemma)
    prefixes = {word[:PREFIX] for word in owners}
    found: dict[str, dict[str, set[str]]] = {lemma: defaultdict(set) for lemma in wanted}
    for entry in dictionary.entries:
        if entry.word[:PREFIX].casefold() not in prefixes:
            continue
        for wf in dictionary.expand_entry(entry):
            key = wf.form.casefold()
            for lemma in owners.get(key, ()):
                if wf.lemma.casefold() != lemma or wf.pos != "noun":
                    found[lemma][key].add(f"{wf.lemma} ({wf.pos or 'unknown'})")
    return {lemma: {w: sorted(o) for w, o in sorted(hits.items())} for lemma, hits in found.items()}


def dictionary_forms(dictionary: HunspellDictionary, lemma: str) -> set[str]:
    """Every form the dictionary generates for this noun, whether or not the lexicon has it."""
    return {
        wf.form.casefold()
        for entry in dictionary.entries
        if entry.word.casefold() == lemma
        for wf in dictionary.expand_entry(entry)
        if wf.pos == "noun"
    }


def to_dict(conflict: Conflict, shared: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "lemma": conflict.lemma,
        "freq": conflict.freq,
        "sides": [[{"form": f.stressed, "freq": f.freq} for f in side] for side in conflict.sides],
        "shared": shared,
    }


def describe(row: dict[str, Any], max_forms: int = 4) -> str:
    lines = [f"{row['lemma']}  (corpus frequency {row['freq']:,})"]
    if not row["sides"]:
        lines.append("  no stressed forms filed under this noun in the lexicon")
    for side in row["sides"]:
        more = f" +{len(side) - max_forms}" if len(side) > max_forms else ""
        lines.append("  - " + ", ".join(f"{f['form']} {f['freq']:,}" for f in side[:max_forms]) + more)
    for word, others in row["shared"].items():
        lines.append(f"  shared: {word} = {', '.join(others)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=wordlist_cache_dir())
    ap.add_argument("--lemma", action="append", default=[], help="Check only this noun, conflict or not; repeatable")
    ap.add_argument("--limit", type=int, default=40, help="Most frequent candidates to list (0 = all)")
    ap.add_argument("--unshared", action="store_true", help="Leave out nouns where a conflicting form is also another word")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        nouns = load_nouns(args.cache_dir)
        source = ensure_archive(args.cache_dir, download=False)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    dictionary = HunspellDictionary.load(source / AFF, source / DIC)

    wanted: dict[str, set[str]] = {}
    if args.lemma:
        picked = []
        for lemma in dict.fromkeys(word_key(raw) for raw in args.lemma):
            forms = nouns.get(lemma, [])
            wanted[lemma] = {f.word for f in forms} | dictionary_forms(dictionary, lemma)
            if not wanted[lemma]:
                print(f"{lemma}: not a noun in the lexicon or the dictionary", file=sys.stderr)
                return 1
            everything = [sorted(forms, key=lambda f: -f.freq)] if forms else []
            picked.append(stem_conflict(lemma, forms) or Conflict(lemma, sum(f.freq for f in forms), everything))
    else:
        reviewed = UserLexicon(OVERRIDES_PATH)
        picked = [c for lemma, forms in nouns.items() if lemma not in reviewed and (c := stem_conflict(lemma, forms))]
        picked.sort(key=lambda c: -c.freq)
        wanted = {c.lemma: {f.word for side in c.sides for f in side} for c in picked}

    shared = find_collisions(dictionary, wanted)
    rows = [to_dict(c, shared[c.lemma]) for c in picked]
    total = len(rows)
    if args.unshared:
        rows = [r for r in rows if not r["shared"]]
    kept = len(rows)
    if args.limit > 0 and not args.lemma:
        rows = rows[: args.limit]

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print("\n".join(describe(r, max_forms=99 if args.lemma else 4) for r in rows))
        if not args.lemma:
            print(f"\n{total} nouns with conflicting stem stress; {kept} after filters, {len(rows)} shown.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
