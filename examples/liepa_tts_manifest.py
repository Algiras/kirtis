"""Export a revision-pinned Lithuanian text/audio manifest from LIEPA metadata."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from kirtis.liepaset import LIEPA_SOURCE, PARQUET_FILES
from kirtis.tts import liepa_pronunciation_record

REVISION = "7797f739338eba5bdeab4e54e1d5920252e18ed5"
COLUMNS = ["transcription", "text_stressed_unicode_a", "fullname", "filepath", "id"]


def iter_metadata(revision: str, parquet_dir: Path | None) -> Any:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for file in PARQUET_FILES:
        split = Path(file).name.split("-", 1)[0]
        if parquet_dir is not None:
            fh = (parquet_dir / file).open("rb")
        else:
            fh = fs.open(
                f"datasets/{LIEPA_SOURCE['repo']}@{revision}/{file}", "rb",
                block_size=1024 * 1024, cache_type="none",
            )
        with fh:
            for batch in pq.ParquetFile(fh).iter_batches(batch_size=1024, columns=COLUMNS):
                for row in batch.to_pylist():
                    yield row, split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default=REVISION)
    local = parser.add_mutually_exclusive_group()
    local.add_argument("--parquet-dir", type=Path, help="Local copy of the selected HF snapshot")
    local.add_argument("--metadata-jsonl", type=Path, help="Local metadata with a split per row")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    seen: set[str] = set()
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")

    def write_rows(stream: Any, rows: Any) -> None:
        for row, split in rows:
            stats["source_rows"] += 1
            if not row.get("filepath"):
                stats["missing_audio_locator"] += 1
                continue
            record = liepa_pronunciation_record(row, split, args.revision)
            if record is None:
                stats["misaligned"] += 1
                continue
            if record["id"] in seen:
                stats["duplicate_recording"] += 1
                continue
            seen.add(record["id"])
            stats[record["split"]] += 1
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    with tmp.open("w", encoding="utf-8") as out:
        if args.metadata_jsonl:
            with args.metadata_jsonl.open(encoding="utf-8") as source:
                write_rows(out, ((row, row["split"]) for row in map(json.loads, source)))
        else:
            write_rows(out, iter_metadata(args.revision, args.parquet_dir))
    tmp.replace(args.output)
    print(json.dumps({"revision": args.revision, **stats}, indent=2))


if __name__ == "__main__":
    main()
