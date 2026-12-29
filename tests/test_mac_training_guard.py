import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "training" / "mac_training_guard.py"
spec = importlib.util.spec_from_file_location("mac_training_guard", MODULE)
assert spec is not None and spec.loader is not None
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_invalid_memory_pressure_output_does_not_allow_training():
    assert guard.memory_free_percent("System-wide memory free percentage: 53%\n") == 53
    with pytest.raises(ValueError):
        guard.memory_free_percent("unknown output")


def test_guard_sets_metal_and_thread_caps():
    env = guard.training_environment({"OMP_NUM_THREADS": "12", "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0"})
    assert env["OMP_NUM_THREADS"] == "2"
    assert 0 < float(env["PYTORCH_MPS_LOW_WATERMARK_RATIO"]) < float(env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"]) < 1
