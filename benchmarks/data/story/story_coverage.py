"""Audit story vocabulary and build a private contextual backlog from SING."""

import csv
import json
import re
import sys
from pathlib import Path

here = Path(__file__).parent
lines = (here / "clock.txt").read_text().splitlines()
pred = [json.loads(s) for s in (here / "clock.predictions.jsonl").read_text().splitlines()]
pairs = json.loads((here.parent / "curated_adversarial.json").read_text())["minimal_pairs"]
contexts = {
    "aukštas": (1, 2),
    "sūnus": (7, 6),
    "namo": (13, 32),
    "mano": (14, 15),
    "kalbos": (25, 24),
}
anchors = {}
for pair in pairs:
    word = pair["word"]
    if word in contexts:
        for line, side in zip(contexts[word], "ab", strict=False):
            anchors[line, word] = pair["expected_" + side]
assert len(anchors) == 10


def words(s):
    return re.findall(r"\w+", s.lower())


def audit(pred=pred):
    for i, (line, row) in enumerate(zip(lines, pred, strict=True), 1):
        assert row["id"] == f"s{i - 1:02}"
        for j, (word, mark) in enumerate(zip(words(line), row["text"].split(), strict=True)):
            if (i, word) in anchors:
                yield i, j, word, mark, anchors[i, word]
    assert set(anchors) == {
        (i, w) for i, s in enumerate(lines, 1) for w in words(s) if (i, w) in anchors
    }


if __name__ == "__main__":
    checks = list(audit())
    print("Anchor matches", sum(m in expected for _, _, _, m, expected in checks), "/", len(checks))
    tokens = words(" ".join(lines))
    forms = set(tokens)
    print("Tokens, forms, alphabet", len(tokens), len(forms), "".join(sorted(set("".join(forms)))))
    if len(sys.argv) > 1:
        rows = json.loads(Path(sys.argv[1]).read_text())[32:]
        lookup = {}
        for key, text, _ in rows:
            for j, word in enumerate(words(text)):
                if word not in lookup or len(text) < len(lookup[word][2]):
                    lookup[word] = (key, j, text)
        missing = lookup.keys() - forms
        print(
            "SING forms, missing, novel story forms",
            len(lookup),
            len(missing),
            len(forms - lookup.keys()),
        )
        print(
            "Exact training overlaps", set(map(str.lower, lines)) & {t.lower() for _, t, _ in rows}
        )
        with open("backlog.csv", "w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["form", "training_id", "index_zero_based", "source_context"])
            for w in sorted(missing):
                writer.writerow([w, *lookup[w]])
