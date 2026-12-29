"""Run one local training job within a disk and Apple Metal memory budget."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import IO

GIB = 1024**3


def memory_free_percent(status: str) -> int:
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", status)
    if match is None or not 0 <= int(match.group(1)) <= 100:
        raise ValueError("Could not read macOS memory pressure")
    return int(match.group(1))


def available_memory() -> int:
    status = subprocess.run(
        ["/usr/bin/memory_pressure", "-Q"], check=True, capture_output=True, text=True, timeout=5
    )
    return memory_free_percent(status.stdout)


def training_environment(inherited: dict[str, str]) -> dict[str, str]:
    return {
        **inherited,
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.70",
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.55",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "KIRTIS_TRAIN_THREADS": "2",
    }


def acquire(lock: IO[str]) -> None:
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("A boxed training job is already running") from exc


def stop_child(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=20)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run(command: list[str], checkpoint_dir: Path, reserve: int, growth_limit: int, floor: int) -> int:
    disk_initial = shutil.disk_usage(checkpoint_dir).free

    def check_disk() -> None:
        disk_now = shutil.disk_usage(checkpoint_dir).free
        if disk_now < reserve:
            raise RuntimeError(f"Free disk under {reserve/GIB:g} GiB reserve")
        if disk_initial - disk_now > growth_limit:
            raise RuntimeError(f"Disk use grew beyond the {growth_limit/GIB:g} GiB job budget")

    check_disk()
    if disk_initial < reserve + growth_limit:
        raise RuntimeError("Insufficient free space for both the reserve and the job budget")
    memory = available_memory()
    if memory < floor:
        raise RuntimeError(f"Memory pressure preflight failed at {memory}% free")
    print(f"Preflight passed with {disk_initial/GIB:.1f} GiB free disk and {memory}% free memory", flush=True)

    os.nice(10)
    process = subprocess.Popen(command, env=training_environment(dict(os.environ)), start_new_session=True)
    under_floor = 0
    try:
        while True:
            try:
                exit_code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                exit_code = None
            check_disk()
            if exit_code is not None:
                return exit_code
            memory = available_memory()
            under_floor = under_floor + 1 if memory < floor else 0
            if under_floor >= 2:
                raise RuntimeError(f"Stopped training after sustained memory pressure at {memory}% free")
    finally:
        stop_child(process)


def interrupt(_signal: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True, help="Local filesystem used by the job")
    parser.add_argument("--lock", type=Path, default=Path("out/native-voice/.mac-training.lock"))
    parser.add_argument("--reserve-gib", type=float, default=14)
    parser.add_argument("--max-growth-gib", type=float, default=4)
    parser.add_argument("--memory-floor", type=int, default=15)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or sys.platform != "darwin":
        parser.error("Provide a command after -- and run the guard on macOS")
    if min(args.reserve_gib, args.max_growth_gib) <= 0 or not 1 <= args.memory_floor <= 100:
        parser.error("Provide positive disk budgets and a memory floor from 1 to 100")
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        with args.lock.open("a", encoding="utf-8") as lock:
            acquire(lock)
            return run(command, args.scratch, int(args.reserve_gib * GIB),
                       int(args.max_growth_gib * GIB), args.memory_floor)
    except KeyboardInterrupt:
        print("Stopped local training", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
