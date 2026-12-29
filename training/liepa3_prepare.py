"""Stage pinned LIEPA-3 PHON labels or speaker-identified READ audio for training."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from liepa3_shards import REPO, REVISION, read_inventory, verify_file

from kirtis.liepa3 import annotate_phon
from kirtis.phonology import WORD_OR_NUM_RE, word_key


def normalize_group(text: str) -> str:
    return " ".join(word_key(match.group()) for match in WORD_OR_NUM_RE.finditer(text))


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def excluded_groups(paths: list[Path]) -> set[str]:
    groups = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                row = row.get("pair", row)
                row = row.get("preferred", row)
                if text := row.get("normalized_text"):
                    groups.add(normalize_group(text))
    return groups


def attach_source(
    record: dict[str, Any], row: dict[str, Any], shard: str, kind: str, *, split: str,
) -> None:
    key = f"{row['file_path']}:{row.get('segment_id', '')}"
    record.update(
        id=f"liepa3-{digest(key)}",
        group=digest(normalize_group(record["normalized_text"])),
        split=split,
        speaker=row.get("speaker_id") or None,
        duration_ms=row["duration_ms"],
        source_phonemes=row.get("phono") or None,
        audio={
            "dataset": REPO, "revision": REVISION, "license": "CC-BY-4.0", "category": kind,
            "shard": shard, "filename": row["file_path"], "segment_id": row.get("segment_id"),
            "source": row.get("source") or None, "file_hash": row.get("file_hash") or None,
        },
    )


def phon_labels(
    data: pq.ParquetFile, shard: str, blocked: set[str],
) -> list[dict[str, Any]]:
    columns = ["text", "phono", "source", "speaker_id", "file_hash", "file_path", "segment_id", "duration_ms"]
    rows = []
    observed = set()
    for batch in data.iter_batches(columns=columns):
        for row in batch.to_pylist():
            norm = normalize_group(row["text"])
            if not norm or norm in blocked or norm in observed:
                continue
            record = annotate_phon(row["text"], row["phono"])
            if record is None or not any(token["accent"] for token in record["tokens"]):
                continue
            observed.add(norm)
            recording = row["file_hash"] or row["file_path"]
            split = "dev" if int(digest(recording), 16) % 10 == 0 else "train"
            attach_source(record, row, shard, "phon", split=split)
            rows.append(record)
    return rows


def read_audio_rows(
    data: pq.ParquetFile, shard: str, target: Path, blocked: set[str],
    max_speakers: int, per_speaker: int,
) -> list[dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    from kirtis.engine import KirtisEngine
    from kirtis.tts import pronunciation_record
    from kirtis.tts_input import phone_tokens

    by_speaker: dict[str, list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
    metadata = ["text", "speaker_id", "source", "duration_ms", "file_path"]
    observed = set()
    for group in range(data.num_row_groups):
        for index, row in enumerate(data.read_row_group(group, columns=metadata).to_pylist()):
            norm = normalize_group(row["text"])
            if (
                not row["speaker_id"] or not 1_000 <= row["duration_ms"] <= 7_000
                or not norm or norm in blocked or norm in observed
                or any(not token.isalpha() for token in norm.split())
            ):
                continue
            observed.add(norm)
            by_speaker[row["speaker_id"]].append((group, index, row))
    chosen = sorted(by_speaker, key=lambda sp: (-len(by_speaker[sp]), sp))
    if max_speakers:
        chosen = chosen[:max_speakers]
    rng = random.Random(37)
    engine = KirtisEngine(mode="lexicon")
    selected: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for speaker in chosen:
        items = by_speaker[speaker]
        if per_speaker:
            items = rng.sample(items, min(per_speaker, len(items)))
        for number, (group, index, row) in enumerate(items):
            guess = engine.accentuate(row["text"]).text
            try:
                record = pronunciation_record(row["text"], guess, source="kirtis:lexicon:predicted")
                phone_tokens(record)
            except ValueError:
                continue
            attach_source(record, row, shard, "read", split="dev" if number % 12 == 0 else "train")
            selected[group].append((index, record))

    wav_dir = target.parent / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for group, items in sorted(selected.items()):
        batch = data.read_row_group(group, columns=["audio"])
        for index, record in items:
            info = batch.slice(index, 1).to_pylist()[0]["audio"]
            wave, rate = sf.read(io.BytesIO(info["bytes"]), dtype="float32")
            if wave.ndim != 1 or rate != 44_100 or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 0.003:
                continue
            path = wav_dir / f"{record['id']}.wav"
            sf.write(path, np.clip(resample_poly(wave, 1, 2), -1.0, 1.0), 22_050)
            record["audio_path"] = str(path)
            records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("phon", "read"))
    parser.add_argument("parquet", type=Path)
    parser.add_argument("shard", help="Path of the pinned Parquet shard on Hugging Face")
    parser.add_argument("output", type=Path)
    parser.add_argument("--inventory", type=Path, required=True, help="Pinned inventory from liepa3_shards.py")
    parser.add_argument("--exclude", action="append", type=Path, default=[])
    parser.add_argument("--max-speakers", type=int, default=0, help="READ only. Zero includes all speakers.")
    parser.add_argument("--per-speaker", type=int, default=0, help="READ only. Zero includes all selected clips.")
    args = parser.parse_args()
    entry = next((item for item in read_inventory(args.inventory) if item.path == args.shard), None)
    if entry is None or entry.config != args.kind or not entry.sha256:
        parser.error("Provide a matching shard with a SHA-256 in the pinned inventory")
    if min(args.max_speakers, args.per_speaker) < 0:
        parser.error("Speaker and clip limits must be nonnegative")
    verify_file(entry, args.parquet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = pq.ParquetFile(args.parquet)
    blocked = excluded_groups(args.exclude)
    if args.kind == "phon":
        rows = phon_labels(data, args.shard, blocked)
    else:
        rows = read_audio_rows(data, args.shard, args.output, blocked, args.max_speakers, args.per_speaker)
    if not rows:
        raise SystemExit("No usable rows")
    output = args.output.with_suffix(".tmp")
    with output.open("w", encoding="utf-8") as stream:
        for record in rows:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    output.replace(args.output)
    print(json.dumps({"input_rows": data.metadata.num_rows, "staged_rows": len(rows),
                      "train": sum(r["split"] == "train" for r in rows),
                      "speakers_with_ids": len({r["speaker"] for r in rows if r["speaker"]}),
                      "marked_words": sum(bool(t["accent"]) for r in rows for t in r["tokens"])}))


if __name__ == "__main__":
    main()
