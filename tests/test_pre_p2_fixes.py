"""Tests for spec 0-8 (specs/exp00/0-8_pre_p2_fixes.md sec. 4): the default diagnostic interval K = 5 and the new help
and error texts. T2 (the whole suite passes, with the tests that relied on K = 1 now passing --diag-every 1) is the
full `pytest -q` run.

CPU only, no network. W&B is replaced by a stand-in module that keeps what the run logs.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


def argv(data_dir, tmp, *extra, experiment="exp01", steps="12", wandb=False):
    a = ["--experiment", experiment, "--wandb-group", f"{experiment}-t", "--role", "test", "--seed", "7",
         "--seed-role", "test", "--horizon-ot", "0", "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1",
         "--global-batch", "4", "--micro-batch", "2", "--optimizer", "adamw", "--lr", "1e-3", "--eval-seqs", "4",
         "--warmup-steps", "2", "--max-steps", steps, "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"),
         "--ckpt-dir", str(tmp / "ckpt"), *TINY_MODEL, *extra]
    return a if wandb else a + ["--no-wandb"]


class FakeRun:
    def __init__(self, **kwargs):
        self.init_kwargs, self.logs, self.summary, self.url = kwargs, [], {}, "fake://run"

    def log(self, data, step=None):
        self.logs.append((step, dict(data)))

    def save(self, path, base_path=None, policy=None):
        pass

    def finish(self, exit_code=None):
        pass

    def by_step(self):
        merged = {}
        for step, data in self.logs:
            merged.setdefault(step, {}).update(data)
        return merged


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []

    def init(**kwargs):
        runs.append(FakeRun(**kwargs))
        return runs[-1]

    module = types.SimpleNamespace(init=init, Table=lambda columns, data: ("table", columns, data), runs=runs)
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


# ----------------------------------------------------------------------------- T1: default K

def test_t1_default_diag_every(data_dir, tmp_path, fake_wandb):
    args = T.parse_args(argv(data_dir, tmp_path, "--log-every", "3", "--run-id", "k", wandb=True))
    assert args.diag_every == 5
    T.train(args)
    assert json.loads((tmp_path / "ledger" / "k.json").read_text())["diag_every"] == 5
    assert fake_wandb.runs[0].init_kwargs["config"]["diag_every"] == 5
    logged = fake_wandb.runs[0].by_step()
    log_points = [1, 3, 6, 9, 12]
    assert [u for u in sorted(logged) if "grad_norm" in logged[u]] == log_points
    # Only the intervals (3, 6] and (9, 12] hold a step divisible by 5 (steps 5 and 10).
    with_diag = [u for u in log_points if any(k.startswith("diag/") for k in logged[u])]
    assert with_diag == [6, 12]
    for u in with_diag:
        for c in ("blocks_2d", "embedding", "norm"):
            assert f"diag/{c}/delta_norm/mean" in logged[u] and f"diag/{c}/delta_norm/max" in logged[u]


# ----------------------------------------------------------------------------- T3: help and error texts

def test_t3_help_text(data_dir, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        T.parse_args(["--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())  # argparse wraps the help to the terminal width
    assert ("--diag-every DIAG_EVERY per-step update diagnostics every K steps (default 5, decided 2026-10-15 from "
            "P1 1-D); 1 = every step; 0 = off (roles pilot and test only)") in text
    assert "--experiment EXPERIMENT experiment id, e.g. exp01 (CLAUDE.md sec. 5)" in text
    assert "exp02" not in text


def test_t3_experiment_error_text(data_dir, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        T.parse_args(argv(data_dir, tmp_path, experiment="exp1"))
    assert exit_info.value.code == 2
    assert "error: --experiment must look like exp01" in capsys.readouterr().err
