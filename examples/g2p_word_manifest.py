"""Convert the open Lithuanian G2P lexicon to pronunciation JSONL."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from kirtis.corpus.builder import decode_liepa3_stress
from kirtis.phonology import normalize_kirtis
from kirtis.tts import pronunciation_record

SOURCE = "svogunas/g2p-lt-lexicon"
REVISION = "b6fd9bc0ce5e27f3a979310bd17014e30145f261"


def export(input_path: Path, output_path: Path, revision: str) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    decoded_words: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(output_path.suffix + ".tmp")
    with input_path.open(encoding="utf-8", newline="") as src, temp.open("w", encoding="utf-8") as out:
        for i, row in enumerate(csv.DictReader(src, delimiter="\t"), 1):
            word = normalize_kirtis(row["word"])
            phones = row["phonemes"]
            if not word or not phones:
                counts["blank_rows"] += 1
                continue
            spelling = decode_liepa3_stress(word, phones)
            record = pronunciation_record(
                word, spelling or word, source="g2p-lt-lexicon:sampa:decoded",
                utterance_id=f"g2p-{i:06d}",
            )
            record["group"] = record["normalized_text"].casefold()
            record["source_pronunciation"] = {
                "alphabet": "liepa3-sampa",
                "phonemes": phones.split(),
                "dataset": SOURCE,
                "revision": revision,
                "license": "CC-BY-4.0",
                "source_row": i,
            }
            seen.add(record["group"])
            if spelling is not None:
                decoded_words.add(record["group"])
                counts["decoded_rows"] += 1
            counts["exported_rows"] += 1
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp.replace(output_path)
    return {
        "dataset": SOURCE,
        "revision": revision,
        **counts,
        "distinct_spellings": len(seen),
        "distinct_spellings_with_decoded_stress": len(decoded_words),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path, help="Local copy of the selected lexicon.tsv")
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    path = args.input
    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(
            SOURCE, "lexicon.tsv", repo_type="dataset", revision=args.revision,
        ))
    print(json.dumps(export(path, args.output, args.revision), indent=2))


if __name__ == "__main__":
    main()
