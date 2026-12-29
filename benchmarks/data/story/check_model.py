"""Run from the checkout with PYTHONPATH=src, e.g. python benchmarks/data/story/check_model.py."""

import re
import sys
import unicodedata

from story_coverage import audit, lines

from kirtis.backends.banano import BananoBackend, decode_word

backend = BananoBackend(sys.argv[1] if len(sys.argv) > 1 else "Algimantas/kirtis-v2", device="cpu")
predictions = []
for i, line in enumerate(lines):
    tokens = re.findall(r"\w+|[^\s\w]", line.lower())
    marks = [
        decode_word(w, dist)[0]
        for w, dist in zip(tokens, backend.predict_tokens(tokens), strict=True)
        if w.isalpha()
    ]
    predictions.append(dict(id=f"s{i:02}", text=" ".join(marks)))
checks = list(audit(predictions))


def normalize(s):
    return unicodedata.normalize("NFC", s)


errors = [
    (n, w, m, refs) for n, _, w, m, refs in checks if normalize(m) not in map(normalize, refs)
]
print("Contextual errors", errors)
if errors or len(checks) != 10:
    raise SystemExit(1)
