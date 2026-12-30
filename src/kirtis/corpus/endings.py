"""Stress rules for unknown words, learned from the endings of the words in the SQLite lexicon.

A rule maps a word ending to a stress cell counted from the end of the word. An ending is stored only
when its most frequent cell differs from the one a shorter stored ending already gives. The rules are
kept in the lexicon file, because they derive from the same sources and carry the same licences.
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..phonology import stress_of, word_key

# Fewest words an ending needs. Chosen on words held out by lemma (training/eval_ending_rules.py).
MIN_WORDS = 1

Cell = tuple[int, str]  # (letters from the end of the word, accent mark)


def lexicon_pairs(conn: sqlite3.Connection) -> list[tuple[str, Cell, str]]:
    """`(word, cell, lemma)` for every word the lexicon gives a single stress."""
    out = []
    for word, form, lemma in conn.execute(
        "SELECT word, default_form, default_lemma FROM words WHERE is_homograph = 0 ORDER BY word"
    ):
        st = stress_of(form)
        if st is not None and word.isalpha() and word_key(form) == word:
            out.append((word, (len(word) - st[0], st[1]), lemma or word))
    return out


def learn_ending_rules(
    pairs: Iterable[tuple[str, Cell]], *, min_words: int = MIN_WORDS
) -> dict[str, tuple[int, str, float]]:
    """`{ending: (letters from the end, mark, share)}`.

    The share is `agreeing words / (words with this ending + 1)`, so one word does not count as certainty.
    """
    pairs = list(pairs)
    totals = Counter(word[i:] for word, _ in pairs for i in range(len(word) + 1))
    counts: dict[str, Counter[Cell]] = defaultdict(Counter)
    for word, cell in pairs:
        for i in range(len(word), -1, -1):
            if totals[word[i:]] < min_words:
                break  # longer endings are rarer still
            counts[word[i:]][cell] += 1

    rules: dict[str, tuple[int, str, float]] = {}
    answer: dict[str, Cell] = {}
    for ending in sorted(counts, key=lambda e: (len(e), e)):
        cells = counts[ending]
        inherited = answer.get(ending[1:]) if ending else None
        best = min(cells, key=lambda c: (-cells[c], c != inherited, c))
        answer[ending] = best
        if best != inherited:
            rules[ending] = (*best, round(cells[best] / (totals[ending] + 1), 4))
    return rules


def store_ending_rules(conn: sqlite3.Connection, *, min_words: int = MIN_WORDS) -> dict[str, Any]:
    """Learn the rules from the `words` table of `conn` and (re)write its `ending_rules` table."""
    pairs = [(word, cell) for word, cell, _ in lexicon_pairs(conn)]
    rules = learn_ending_rules(pairs, min_words=min_words)
    with conn:
        conn.execute("DROP TABLE IF EXISTS ending_rules")
        conn.execute(
            "CREATE TABLE ending_rules (ending TEXT PRIMARY KEY, from_end INTEGER NOT NULL, "
            "mark TEXT NOT NULL, share REAL NOT NULL) WITHOUT ROWID"
        )
        conn.executemany(
            "INSERT INTO ending_rules VALUES (?, ?, ?, ?)", [(e, *rule) for e, rule in rules.items()]
        )
    return {"ending_rules": len(rules), "words_used": len(pairs), "min_words": min_words}


def write_ending_rules(db_path: Path, *, min_words: int = MIN_WORDS) -> dict[str, Any]:
    """Add the rules to an existing lexicon file, without rebuilding it from its sources."""
    if not db_path.is_file():
        raise FileNotFoundError(f"No lexicon at {db_path}; build one with `kirtis corpus-build`.")
    conn = sqlite3.connect(db_path)
    try:
        return store_ending_rules(conn, min_words=min_words)
    finally:
        conn.close()
