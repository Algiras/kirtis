"""Inventory and inspect pinned native-audio shards from the LIEPA-3 mirror."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

REPO = "meldynamics/liepa-3"
REVISION = "f4280530f24cd8a6f25b80db2e7e4d39eb4150cc"
CONFIGS = ("dial", "phon", "read", "spon")
SOURCE = "https://hdl.handle.net/20.500.11821/101"
HF = "https://huggingface.co"
RATE = 44_100
# Dataset Viewer counts, matched to the pinned tree's per-config byte totals.
_RELEASE_ROWS = {"dial": 111_970, "phon": 1_084_228, "read": 2_699_377, "spon": 4_527_544}
DEFAULT_DISK_LIMIT = 1_000_000_000
_CHUNK = 1024 * 1024
_SHARD_PATH = re.compile(r"(?:dial|phon|read|spon)/train-[0-9]{5}(?:-of-[0-9]{5})?\.parquet\Z")


@dataclass(frozen=True)
class Shard:
    path: str
    size_bytes: int
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not _SHARD_PATH.fullmatch(self.path) or type(self.size_bytes) is not int or self.size_bytes < 1:
            raise ValueError(f"Invalid LIEPA-3 shard path or size: {self.path!r}")
        if self.sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError(f"Invalid SHA-256 for {self.path}")

    @property
    def config(self) -> str:
        return self.path.split("/", 1)[0]

    @property
    def url(self) -> str:
        return f"{HF}/datasets/{REPO}/resolve/{REVISION}/{self.path}"

    def record(self) -> dict[str, Any]:
        return {
            "config": self.config, "path": self.path, "url": self.url,
            "size_bytes": self.size_bytes, "sha256": self.sha256,
        }


def list_tree(config: str) -> Iterator[dict[str, Any]]:
    base = f"{HF}/api/datasets/{REPO}/tree/{REVISION}/{config}"
    url = f"{base}?limit=500"
    seen: set[str] = set()
    while url:
        if not url.startswith(base + "?") or url in seen:
            raise ValueError(f"Invalid pagination for {config}")
        seen.add(url)
        with urlopen(Request(url, headers={"User-Agent": "kirtis-liepa3-inventory/1"}), timeout=30) as response:
            yield from json.load(response)
            link = response.headers.get("Link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else ""


def inventory(
    configs: Iterable[str] = CONFIGS,
    tree: Callable[[str], Iterable[dict[str, Any]]] = list_tree,
) -> dict[str, Any]:
    shards = []
    summary = {}
    seen: set[str] = set()
    for config in dict.fromkeys(configs):
        if config not in CONFIGS:
            raise ValueError(f"Unknown LIEPA-3 config: {config}")
        entries = []
        for record in tree(config):
            path = record["path"]
            if record["type"] != "file" or not path.endswith(".parquet"):
                continue
            lfs = record.get("lfs") or {}
            entry = Shard(path, record["size"], lfs.get("oid"))
            if entry.config != config or path in seen or lfs.get("size", entry.size_bytes) != entry.size_bytes:
                raise ValueError(f"Inconsistent Hub tree record: {path}")
            entries.append(entry)
            seen.add(path)
        if not entries:
            raise ValueError(f"No parquet shards found in {config}")
        entries.sort(key=lambda entry: entry.path)
        summary[config] = {
            "shard_count": len(entries),
            "download_bytes": sum(entry.size_bytes for entry in entries),
            "sample_rate_hz": RATE,
            "release_rows": _RELEASE_ROWS[config],
        }
        shards.extend(entry.record() for entry in entries)
    return {
        "dataset": REPO, "revision": REVISION, "license": "CC-BY-4.0", "source": SOURCE,
        "configs": summary, "shards": shards,
    }


def read_inventory(path: Path) -> list[Shard]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["dataset"] != REPO or data["revision"] != REVISION:
        raise ValueError("Inventory points to a different dataset or unpinned revision")
    entries = [Shard(item["path"], item["size_bytes"], item["sha256"]) for item in data["shards"]]
    if not entries or len(entries) != len({entry.path for entry in entries}):
        raise ValueError("Inventory is empty or repeats a shard")
    if any(entry.record() != record for entry, record in zip(entries, data["shards"], strict=True)):
        raise ValueError("Inventory paths, URLs or config names do not match")
    return entries


def verify_file(entry: Shard, path: Path) -> None:
    if path.stat().st_size != entry.size_bytes:
        raise ValueError(f"Size mismatch for {entry.path}")
    if entry.sha256 is not None:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK):
                digest.update(chunk)
        if digest.hexdigest() != entry.sha256:
            raise ValueError(f"SHA-256 mismatch for {entry.path}")


def download(
    entry: Shard, path: Path, *, max_bytes: int, opener: Callable[..., Any] = urlopen,
) -> Path:
    if entry.size_bytes > max_bytes:
        raise ValueError(f"{entry.path} needs {entry.size_bytes} bytes, above disk limit {max_bytes}")
    if path.exists():
        verify_file(entry, path)
        return path
    if shutil.disk_usage(path.parent).free < entry.size_bytes:
        raise ValueError(f"Insufficient free disk space for {entry.path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as target:
        temp = Path(target.name)
        try:
            request = Request(entry.url, headers={"User-Agent": "kirtis-liepa3-inventory/1"})
            with opener(request, timeout=60) as response:
                remaining = entry.size_bytes
                while chunk := response.read(min(remaining + 1, _CHUNK)):
                    if len(chunk) > remaining:
                        raise ValueError(f"Size mismatch for {entry.path}")
                    target.write(chunk)
                    remaining -= len(chunk)
            target.flush()
            verify_file(entry, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def validate_row(row: dict[str, Any], shard: Shard, index: int) -> tuple[dict[str, Any], bytes]:
    fields = ("text", "category", "speaker_id", "source", "file_path", "file_hash", "segment_id")
    for field in fields:
        if not isinstance(row.get(field), str):
            raise ValueError(f"Expected string metadata field {field}")
    if not row["text"].strip() or not row["file_path"].strip() or row["category"] != shard.config:
        raise ValueError("Missing transcript/source path or config mismatch")
    if row.get("phono") is not None and not isinstance(row["phono"], str):
        raise ValueError("Expected string phonetic transcription")
    start, end, duration = (row.get(field) for field in ("start_ms", "end_ms", "duration_ms"))
    if any(type(value) is not int for value in (start, end, duration)) or duration <= 0:
        raise ValueError("Invalid segment timestamps")
    whole_file = start == end == 0
    if not whole_file and (not 0 <= start < end or abs(end - start - duration) > 50):
        raise ValueError("Invalid segment timestamps")

    audio = row.get("audio")
    data = audio.get("bytes") if isinstance(audio, dict) else None
    if not isinstance(data, bytes) or len(data) <= 42 or data[:4] != b"fLaC" or data[4] & 127:
        raise ValueError("Missing embedded FLAC or STREAMINFO header")
    if data[5:8] != b"\x00\x00\x22":
        raise ValueError("Invalid FLAC STREAMINFO size")
    info = int.from_bytes(data[18:26], "big")
    rate = info >> 44
    channels = ((info >> 41) & 7) + 1
    bits_per_sample = ((info >> 36) & 31) + 1
    samples = info & ((1 << 36) - 1)
    if rate != RATE or channels != 1 or bits_per_sample != 16 or not samples:
        raise ValueError("Unexpected FLAC format or missing sample count")
    if abs(duration - samples * 1000 / rate) > 50:
        raise ValueError("FLAC duration does not match segment metadata")

    metadata = {key: value for key, value in row.items() if key != "audio"}
    metadata.update(
        shard=shard.path, revision=REVISION, row_index=index,
        sample_rate_hz=rate, channels=channels, audio_bytes=len(data), audio_path=audio.get("path"),
        timestamp_kind="whole_file" if whole_file else "segment",
    )
    return metadata, data


def iter_rows(
    path: Path, shard: Shard, *, on_invalid: Callable[[int, str], None] | None = None,
) -> Iterator[tuple[dict[str, Any], bytes]]:
    import pyarrow.parquet as pq

    index = 0
    required = {
        "audio", "text", "category", "speaker_id", "source", "file_path",
        "file_hash", "segment_id", "start_ms", "end_ms", "duration_ms",
    }
    with pq.ParquetFile(path) as parquet:
        missing = required.difference(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{shard.path} is missing columns: {', '.join(sorted(missing))}")
        for batch in parquet.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                try:
                    metadata, data = validate_row(row, shard, index)
                except ValueError as exc:
                    if on_invalid is None:
                        raise ValueError(f"{shard.path} row {index}: {exc}") from exc
                    on_invalid(index, str(exc))
                else:
                    yield metadata, data
                index += 1


def profile(path: Path, shard: Shard) -> dict[str, Any]:
    invalid: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    rates: Counter[int] = Counter()
    rows = duration = with_speaker = with_phono = 0

    def reject(_index: int, reason: str) -> None:
        invalid[reason] += 1

    for row, _ in iter_rows(path, shard, on_invalid=reject):
        rows += 1
        duration += row["duration_ms"]
        sources[row["source"] or "(missing)"] += 1
        rates[row["sample_rate_hz"]] += 1
        with_speaker += bool(row["speaker_id"].strip())
        with_phono += bool(row.get("phono"))
    return {
        "revision": REVISION, "shard": shard.path, "size_bytes": shard.size_bytes,
        "sha256": shard.sha256, "valid_rows": rows, "invalid_rows": sum(invalid.values()),
        "invalid_reasons": dict(invalid), "sources": dict(sources), "sampling_rates": dict(rates),
        "duration_ms": duration, "with_speaker_id": with_speaker, "with_phono": with_phono,
    }


def scan(entries: Iterable[Shard], scratch: Path, progress: Path, max_bytes: int, limit: int | None) -> None:
    entries = list(entries)
    accepted = {entry.path: entry for entry in entries}
    completed: set[str] = set()
    if progress.exists():
        with progress.open(encoding="utf-8") as lines:
            for line in lines:
                record = json.loads(line)
                previous = record["shard"]
                if record["revision"] != REVISION:
                    raise ValueError("Progress belongs to a different source revision")
                if previous in accepted and (
                    record["sha256"] != accepted[previous].sha256
                    or record["size_bytes"] != accepted[previous].size_bytes
                ):
                    raise ValueError(f"Progress differs from the accepted inventory for {previous}")
                completed.add(previous)
    scratch.mkdir(parents=True, exist_ok=True)
    progress.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    for entry in entries:
        if entry.path in completed:
            continue
        if limit is not None and count >= limit:
            break
        with tempfile.TemporaryDirectory(dir=scratch, prefix="liepa3-") as directory:
            local = download(entry, Path(directory) / "shard.parquet", max_bytes=max_bytes)
            line = json.dumps(profile(local, entry), ensure_ascii=False)
        with progress.open("a", encoding="utf-8") as output:
            output.write(line + "\n")
        print(line, flush=True)
        count += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("inventory", help="List immutable shard URLs and checksums without downloading audio")
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--config", choices=CONFIGS, action="append")
    inspect = sub.add_parser("inspect", help="Verify and profile an existing local shard")
    inspect.add_argument("--inventory", type=Path, required=True)
    inspect.add_argument("--shard", required=True)
    inspect.add_argument("--local", type=Path, required=True)
    runner = sub.add_parser("scan", help="Download and profile one verified shard at a time")
    runner.add_argument("--inventory", type=Path, required=True)
    runner.add_argument("--scratch", type=Path, required=True)
    runner.add_argument("--progress", type=Path, required=True)
    runner.add_argument("--config", choices=CONFIGS, action="append")
    runner.add_argument("--max-bytes", type=int, default=DEFAULT_DISK_LIMIT, help="Maximum temporary shard bytes")
    count = runner.add_mutually_exclusive_group(required=True)
    count.add_argument("--limit", type=int, help="Maximum newly downloaded shards")
    count.add_argument("--all", action="store_true", help="Scan every unfinished shard in scope")
    args = parser.parse_args()
    if args.command == "inventory":
        report = inventory(args.config or CONFIGS)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(report, stream, indent=2)
                stream.write("\n")
                stream.flush()
                temporary.replace(args.output)
            finally:
                temporary.unlink(missing_ok=True)
        print(json.dumps(report["configs"], indent=2))
    elif args.command == "inspect":
        entry = next((entry for entry in read_inventory(args.inventory) if entry.path == args.shard), None)
        if entry is None:
            parser.error(f"Shard is absent from the pinned inventory: {args.shard}")
        verify_file(entry, args.local)
        print(json.dumps(profile(args.local, entry), ensure_ascii=False, indent=2))
    else:
        if args.max_bytes < 1 or (args.limit is not None and args.limit < 1):
            parser.error("--max-bytes and --limit must be positive")
        entries = [
            entry for entry in read_inventory(args.inventory)
            if args.config is None or entry.config in args.config
        ]
        if not entries:
            parser.error("No shards match the requested configs")
        scan(entries, args.scratch, args.progress, args.max_bytes, args.limit)


if __name__ == "__main__":
    main()
