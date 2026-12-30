"""Score the word-ending rules on lexicon words held out of learning them.

    python training/eval_ending_rules.py [--json-out FILE]

Two splits of the single-stress words: by lemma, and by the first five letters. Each puts 10% of its groups
in dev (to choose `MIN_WORDS`) and 10% in test. Related words, such as a verb and its prefixed forms, can
still fall on both sides, and the reference is the lexicon's own, mostly automatic, stress.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from kirtis.backends import LexiconBackend
from kirtis.corpus.endings import MIN_WORDS, lexicon_pairs, write_ending_rules
from kirtis.evalstats import wilson_interval
from kirtis.morphology import MorphLexicon, resolve_lexicon_db
from kirtis.phonology import apply_stress

Row = tuple[str, tuple[int, str], str]
SPLITS: dict[str, Callable[[Row], str]] = {"lemma": lambda r: r[2], "first five letters": lambda r: r[0][:5]}


def bucket(group: str) -> int:
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10


def rules_from(rows: list[Row], min_words: int, path: Path) -> tuple[MorphLexicon, int]:
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE words (word TEXT, is_homograph INTEGER, default_form TEXT, default_lemma TEXT)")
    conn.executemany(
        "INSERT INTO words VALUES (?, 0, ?, ?)",
        [(w, apply_stress(w, len(w) - c[0], c[1]), lemma) for w, c, lemma in rows],
    )
    conn.commit()
    conn.close()
    n = write_ending_rules(path, min_words=min_words)["ending_rules"]
    return MorphLexicon(path), n


def score(rows: list[Row], predict: Callable[[str], tuple[int, str] | None]) -> dict[str, Any]:
    exact = position = 0
    for word, (from_end, mark), _ in rows:
        cell = predict(word)
        same_place = cell is not None and cell[0] == len(word) - from_end
        position += same_place
        exact += bool(same_place and cell and cell[1] == mark)
    n = len(rows)
    low, high = wilson_interval(exact, n)
    return {"n": n, "exact": exact, "exact_pct": round(100 * exact / n, 2),
            "exact_ci95_pct": [round(100 * low, 2), round(100 * high, 2)], "position_pct": round(100 * position / n, 2)}


def evaluate_split(name: str, rows: list[Row]) -> dict[str, Any]:
    buckets = [bucket(SPLITS[name](r)) for r in rows]
    test = [r for r, b in zip(rows, buckets, strict=True) if b == 0]
    dev = [r for r, b in zip(rows, buckets, strict=True) if b == 1]
    train = [r for r, b in zip(rows, buckets, strict=True) if b > 1]
    out: dict[str, Any] = {"dev": {}, "test_guess": score(test, LexiconBackend()._heuristic_cell)}
    with tempfile.TemporaryDirectory() as tmp:
        for min_words in (1, 2, 3, 5, 10):
            lex, n_rules = rules_from(train, min_words, Path(tmp) / "rules.sqlite")

            def by_ending(word: str, lex: MorphLexicon = lex) -> tuple[int, str] | None:
                found = lex.ending_stress(word)
                return found[0] if found else None

            out["dev"][min_words] = {"rules": n_rules, **score(dev, by_ending)}
            if min_words == MIN_WORDS:
                out["test_rules"] = score(test, by_ending)
            lex.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lexicon-db", type=Path)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()
    conn = sqlite3.connect(f"{resolve_lexicon_db(args.lexicon_db).resolve().as_uri()}?mode=ro", uri=True)
    rows = lexicon_pairs(conn)
    conn.close()
    with ProcessPoolExecutor(max_workers=len(SPLITS)) as pool:
        splits = dict(zip(SPLITS, pool.map(evaluate_split, SPLITS, [rows] * len(SPLITS)), strict=True))
    report = {"words": len(rows), "min_words": MIN_WORDS, "splits": splits}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
