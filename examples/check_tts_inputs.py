"""Verify that pronunciation contrasts survive conversion to model inputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kirtis.tts_input import phone_tokens, piper_phonemes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Contrast JSONL, optionally with screening evidence")
    parser.add_argument("--output", type=Path, help="Write verified model-input pairs as JSONL")
    args = parser.parse_args()
    counts: Counter[str] = Counter()
    failures = []
    encoded = []
    with args.pairs.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            pair = row.get("pair", row)
            counts[pair["kind"]] += 1
            preferred, contrast = pair["preferred"], pair["contrast"]
            try:
                positive, negative = phone_tokens(preferred), phone_tokens(contrast)
                piper_positive, piper_negative = piper_phonemes(preferred), piper_phonemes(contrast)
                if positive == negative or piper_positive == piper_negative:
                    raise ValueError("identical model inputs")
            except ValueError as exc:
                failures.append(f"{pair['id']}: {exc}")
                continue
            if args.output is not None:
                encoded.append({
                    "schema_version": 1,
                    "id": pair["id"],
                    "kind": pair["kind"],
                    "text": preferred["normalized_text"],
                    "target_index": pair["target_index"],
                    "preferred_form": preferred["tokens"][pair["target_index"]]["accented"],
                    "contrast_form": contrast["tokens"][pair["target_index"]]["accented"],
                    "preferred_tokens": positive,
                    "contrast_tokens": negative,
                    "preferred_piper": piper_positive,
                    "contrast_piper": piper_negative,
                })
    print(json.dumps({"pairs": dict(counts), "failures": failures}, ensure_ascii=False, indent=2))
    if not counts or failures:
        raise SystemExit(1)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for pair in encoded:
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
