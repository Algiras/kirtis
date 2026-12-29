from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "liepa3_shards", Path(__file__).resolve().parents[1] / "training" / "liepa3_shards.py"
)
assert _SPEC is not None and _SPEC.loader is not None
shards = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = shards
_SPEC.loader.exec_module(shards)


def test_inventory_uses_pinned_paths_and_preserves_lfs_sha256() -> None:
    config = "phon"
    path = f"{config}/train-00000-of-00136.parquet"
    listing = [
        {"type": "file", "path": path, "size": 20, "lfs": {"oid": "a" * 64, "size": 20}},
        {"type": "file", "path": f"{config}/README.md", "size": 12},
    ]
    listed = shards.inventory(configs=[config], tree=lambda _config: listing)
    assert listed["revision"] == shards.REVISION
    assert listed["configs"][config]["shard_count"] == 1
    assert listed["configs"][config]["download_bytes"] == 20
    record = listed["shards"][0]
    assert record["sha256"] == "a" * 64
    assert record["url"] == f"https://huggingface.co/datasets/meldynamics/liepa-3/resolve/{shards.REVISION}/{path}"


def test_download_verifies_digest_and_never_leaves_partial_file(tmp_path: Path) -> None:
    blob = b"example shard"
    entry = shards.Shard("dial/train-00000.parquet", len(blob), hashlib.sha256(blob).hexdigest())
    calls = []

    def open_shard(request, timeout):
        calls.append((request.full_url, timeout))
        return io.BytesIO(blob)

    path = tmp_path / "picked.parquet"
    with pytest.raises(ValueError, match="disk limit"):
        shards.download(entry, path, max_bytes=len(blob) - 1, opener=open_shard)
    assert not calls
    assert not list(tmp_path.iterdir())

    with pytest.raises(ValueError, match="SHA-256"):
        shards.download(entry, path, max_bytes=1024, opener=lambda *a, **k: io.BytesIO(b"x" * len(blob)))
    assert not list(tmp_path.iterdir())

    shards.download(entry, path, max_bytes=1024, opener=open_shard)
    shards.download(entry, path, max_bytes=1024, opener=open_shard)
    assert path.read_bytes() == blob
    assert len(calls) == 1


def test_validate_native_row_keeps_blank_speaker_and_source_hash() -> None:
    sample_rate, samples = 44_100, 4_410
    streaminfo = bytes(10) + ((sample_rate << 44) | (15 << 36) | samples).to_bytes(8, "big") + bytes(16)
    flac = b"fLaC\x80\x00\x00\x22" + streaminfo + b"\xff\xf8"
    source = {
        "audio": {"bytes": flac, "path": "abc.flac#0.flac"},
        "text": "labas",
        "phono": "l a-b a s",
        "category": "phon",
        "speaker_id": "",
        "source": "Radio",
        "file_path": "audio/phon/M/R/F3/ab/abcdef.flac",
        "file_hash": "abcdef",
        "segment_id": "0000",
        "start_ms": 150,
        "end_ms": 250,
        "duration_ms": 100,
    }
    entry = shards.Shard("phon/train-00000-of-00136.parquet", 12)
    metadata, audio = shards.validate_row(source, entry, 19)
    assert audio == flac
    assert metadata["source"] == "Radio"
    assert metadata["speaker_id"] == ""
    assert metadata["file_hash"] == "abcdef"
    assert metadata["phono"] == "l a-b a s"
    assert metadata["row_index"] == 19
    assert metadata["sample_rate_hz"] == 44100
    assert metadata["duration_ms"] == 100
    with pytest.raises(ValueError, match="FLAC"):
        shards.validate_row({**source, "audio": {"bytes": b"not audio"}}, entry, 20)


def test_validate_whole_file_row_accepts_zero_offset_metadata() -> None:
    streaminfo = bytes(10) + ((44_100 << 44) | (15 << 36) | 4_410).to_bytes(8, "big") + bytes(16)
    flac = b"fLaC\x80\x00\x00\x22" + streaminfo + b"\xff\xf8"
    source = {
        "audio": {"bytes": flac, "path": "one.flac"},
        "text": "labas",
        "category": "read",
        "speaker_id": "A00218",
        "source": "",
        "file_path": "audio/read/AL/A00218/one.flac",
        "file_hash": "",
        "segment_id": "",
        "start_ms": 0,
        "end_ms": 0,
        "duration_ms": 100,
    }
    entry = shards.Shard("read/train-00000.parquet", 12)
    metadata, _ = shards.validate_row(source, entry, 0)
    assert metadata["start_ms"] == metadata["end_ms"] == 0
    assert metadata["speaker_id"] == "A00218"
    assert metadata["duration_ms"] == 100


def test_scan_resumes_after_completed_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = shards.Shard("dial/train-00000.parquet", 12, "a" * 64)
    progress = tmp_path / "progress.jsonl"
    progress.write_text(
        f'{{"revision":"{shards.REVISION}","shard":"{entry.path}","sha256":"{entry.sha256}",'
        f'"size_bytes":{entry.size_bytes}}}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(shards, "download", lambda *_a, **_kw: pytest.fail("downloaded a completed shard"))
    scratch = tmp_path / "scratch"
    shards.scan([entry], scratch, progress, max_bytes=1024, limit=None)
    assert not list(scratch.iterdir())
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 1

    changed = shards.Shard(entry.path, entry.size_bytes, "b" * 64)
    with pytest.raises(ValueError, match="Progress differs"):
        shards.scan([changed], scratch, progress, max_bytes=1024, limit=None)
