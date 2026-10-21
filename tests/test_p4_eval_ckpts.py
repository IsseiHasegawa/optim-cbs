"""Tests for spec 4-1 (specs/exp01/4-1_p4_eval_and_check.md sec. 5, T1): experiments/exp01_pilot/p4_eval_ckpts.py gives,
for every checkpoint of its list, the numbers of scripts/eval_checkpoint.py on the same checkpoint and setting.

CPU only, no network. The checkpoints are tiny train.py runs (as tests/test_evaluation.py builds them) with different
micro-batches; W&B is replaced by a stand-in module. torch.compile cannot build on this Mac (tests/test_klsoap.py), so
the compile path is checked with a stand-in that counts its calls.
"""
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SEQ_LEN = 16
N_TRAIN_SEQ, N_DEV_SEQ = 200, 20
TINY_MODEL = ["--n-layer", "1", "--n-head", "2", "--d-ff", "64", "--vocab", "256", "--seq-len", str(SEQ_LEN),
              "--no-compile", "--precision", "fp32"]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")
E = load_module(REPO / "scripts" / "eval_checkpoint.py", "eval_checkpoint")
P = load_module(REPO / "experiments" / "exp01_pilot" / "p4_eval_ckpts.py", "p4_eval_ckpts")


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def restore_tf32():
    """p4_eval_ckpts.main turns TF32 on, as train.py does for a run; the flags are put back after each test."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def write_data(path):
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, N_DEV_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    """Tiny checkpoints: micro-batch 1, 2 and 4 (global batch 4), one with another d_model, one with another
    data_dir."""
    root = tmp_path_factory.mktemp("p4eval")
    data = write_data(root / "data")
    other_data = root / "data_copy"
    shutil.copytree(data, other_data)
    out = {}
    for name, micro, d_model, data_dir in (("m1", "1", "32", data), ("m2", "2", "32", data), ("m4", "4", "32", data),
                                           ("wide", "2", "48", data), ("elsewhere", "2", "32", other_data)):
        T.train(T.parse_args([
            "--experiment", "exp02", "--wandb-group", "exp02-t", "--role", "test", "--seed", "7", "--seed-role", "test",
            "--horizon-ot", "0", "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4",
            "--micro-batch", micro, "--optimizer", "adamw", "--lr", "1e-3", "--eval-seqs", "4", "--max-steps", "6",
            "--data-dir", str(data_dir), "--ledger-dir", str(root / "ledger"), "--ckpt-dir", str(root / "ckpt"),
            "--run-id", name, "--save-final", "--no-wandb", "--d-model", d_model, *TINY_MODEL]))
        out[name] = root / "ckpt" / name / "final.pt"
    return out


def write_list(path, entries):
    path.write_text("".join(f"{k} {p}\n" for k, p in entries))
    return path


def strict_lines(path):
    def reject(constant):
        raise ValueError(constant)
    return [json.loads(line, parse_constant=reject) for line in path.read_text().splitlines()]


def test_t1_same_numbers_as_eval_checkpoint(ckpts, tmp_path):
    lst = write_list(tmp_path / "list.txt", [(1, ckpts["m1"]), (2, ckpts["m2"]), (3, ckpts["m4"])])
    out = tmp_path / "p4.jsonl"
    rows = P.main(["--list", str(lst), "--sizes", "4", "all", "--precisions", "fp32", "bf16", "--compile", "off",
                   "--out", str(out), "--no-wandb"])
    lines = strict_lines(out)
    assert all(line.pop("nonfinite_fields") == [] for line in lines)  # added by train.py's append_strict_jsonl
    assert lines == [json.loads(json.dumps(r)) for r in rows] and len(rows) == 3 * 2 * 2
    assert [r["order"] for r in rows] == list(range(1, 13))
    for k, name, micro in ((1, "m1", 1), (2, "m2", 2), (3, "m4", 4)):
        mine = [r for r in rows if r["ckpt_index"] == k]
        ref = E.main([str(ckpts[name]), "--sizes", "4", "all", "--precisions", "fp32", "bf16", "--compile", "off",
                      "--out", str(tmp_path / f"e_{name}.jsonl"), "--no-wandb"])
        assert len(mine) == len(ref) == 4
        for a, b in zip(mine, ref):
            for f in ("checkpoint", "run_id", "step", "tokens", "size", "eval_seqs", "precision", "compile", "loss"):
                assert a[f] == b[f], (name, f)
            assert a["micro_batch"] == micro and a["tf32"] is (a["precision"] == "bf16")
    assert {r["eval_seqs"] for r in rows if r["size"] == "all"} == {N_DEV_SEQ}


@pytest.mark.parametrize("other", ["wide", "elsewhere"])
def test_t1_other_model_fields_or_data_dir_exit_2(ckpts, tmp_path, other):
    lst = write_list(tmp_path / "list.txt", [(1, ckpts["m2"]), (2, ckpts[other])])
    out = tmp_path / "p4.jsonl"
    with pytest.raises(SystemExit) as e:
        P.main(["--list", str(lst), "--sizes", "4", "--precisions", "fp32", "--out", str(out), "--no-wandb"])
    assert e.value.code == 2 and len(strict_lines(out)) == 1  # the first checkpoint's row was written


@pytest.mark.parametrize("text", ["1\n", "x path\n", ""])
def test_t1_malformed_list_exit_2(ckpts, tmp_path, text):
    lst = tmp_path / "list.txt"
    lst.write_text(text)
    with pytest.raises(SystemExit) as e:
        P.main(["--list", str(lst), "--out", str(tmp_path / "o.jsonl"), "--no-wandb"])
    assert e.value.code == 2


def test_t1_repeated_checkpoint_exit_2(ckpts, tmp_path):
    lst = write_list(tmp_path / "list.txt", [(1, ckpts["m1"]), (2, ckpts["m1"])])
    with pytest.raises(SystemExit) as e:
        P.main(["--list", str(lst), "--out", str(tmp_path / "o.jsonl"), "--no-wandb"])
    assert e.value.code == 2


def test_t1_compiled_once(ckpts, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P.torch, "compile", lambda model: calls.append(model) or model)
    lst = write_list(tmp_path / "list.txt", [(5, ckpts["m1"]), (5, ckpts["m2"])])
    rows = P.main(["--list", str(lst), "--sizes", "4", "all", "--precisions", "bf16", "fp32", "--compile", "on",
                   "--out", str(tmp_path / "o.jsonl"), "--no-wandb"])
    assert len(calls) == 1 and len(rows) == 8 and all(r["compile"] is True for r in rows)


class FakeRun:
    def __init__(self, **kwargs):
        self.init_kwargs, self.logs, self.finished = kwargs, [], False

    def log(self, data, step=None):
        self.logs.append(data)

    def finish(self, exit_code=None):
        self.finished = True


def test_t1_wandb(ckpts, tmp_path, monkeypatch):
    runs = []
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(
        init=lambda **kw: runs.append(FakeRun(**kw)) or runs[-1], Table=lambda columns, data: ("table", columns, data)))
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    lst = write_list(tmp_path / "list.txt", [(1, ckpts["m1"])])
    rows = P.main(["--list", str(lst), "--sizes", "4", "--precisions", "fp32", "--out", str(tmp_path / "o.jsonl"),
                   "--wandb-group", "exp01-pilot-P4"])
    (run,) = runs
    kw = run.init_kwargs
    assert (kw["group"], kw["job_type"], kw["name"]) == ("exp01-pilot-P4", "eval", "p4_eval_4242_off")
    assert (kw["entity"], kw["project"]) == ("hasegawa01-allegheny-college", "soap-cbs")
    assert run.logs[0]["evaluations"][2] == [list(r.values()) for r in rows] and run.finished
    with pytest.raises(SystemExit):  # a W&B group is required unless --no-wandb
        P.parse_args(["--list", str(lst), "--out", str(tmp_path / "o.jsonl")])
