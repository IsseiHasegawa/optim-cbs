"""Spec 14-14: the root conftest.py starts train.py's GPU-hour clock (PROCESS_START) at each test.

This file loads train.py and sets PROCESS_START two hours back, as a pytest session two hours old leaves it in a test
file that loaded train.py when it was collected. With the fixture, a run with --cap-gpu-hours 1 still completes;
without it (pytest --noconftest), the run stops after its first step with status "stopped_cap".
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SEQ_LEN = 16
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-wandb", "--no-compile", "--precision", "fp32"]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")
T.PROCESS_START = time.time() - 2 * 3600  # as if this file had been collected two hours before its tests run


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


def write_data(path, n_train_seq=200):
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    rng.integers(0, 32, n_train_seq * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text('{"complete": true}\n')
    return path


def test_the_clock_starts_at_the_test():
    assert 0 <= time.time() - T.PROCESS_START < 60


def test_a_run_with_a_one_hour_cap_completes(tmp_path):
    data = write_data(tmp_path / "data")
    args = T.parse_args(["--experiment", "exp02", "--wandb-group", "exp02-pilot-P1-r1", "--role", "test",
                         "--seed", "7", "--seed-role", "test", "--horizon-ot", "1", "--est-gpu-hours", "0.01",
                         "--cap-gpu-hours", "1", "--global-batch", "4", "--micro-batch", "2", "--max-steps", "3",
                         "--optimizer", "adamw", "--lr", "1e-3", "--eval-seqs", "4", "--data-dir", str(data),
                         "--ledger-dir", str(tmp_path / "ledger"), "--ckpt-dir", str(tmp_path / "ckpt"),
                         *TINY_MODEL])
    record = T.train(args)
    assert record["status"] == "complete", (record["status"], record.get("failure_reason"))
