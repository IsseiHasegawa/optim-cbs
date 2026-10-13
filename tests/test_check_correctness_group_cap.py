"""Tests for spec 1-1 (specs/exp01/1-1_check_correctness_group_cap.md sec. 4): check_correctness.py puts its summary
W&B run in the group given by --wandb-group and gives every child run the cap of --child-cap-gpu-hours.

CPU only, no network, no real W&B: a fake wandb module records wandb.init. T5 (all earlier tests pass) is the full
`pytest -q` run.
"""
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN)]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")
GROUP = "exp00-t11"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def C():
    return load_module(REPO / "scripts" / "check_correctness.py", "check_correctness")


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


def write_tokens(path, n_tokens, seed=0):
    np.random.default_rng(seed).integers(0, 32, n_tokens, dtype=np.uint16).tofile(path)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    write_tokens(path / "train.bin", N_TRAIN_SEQ * SEQ_LEN + 1)
    write_tokens(path / "dev.bin", 20 * SEQ_LEN + 1, seed=1)
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


def cc_argv(data_dir, tmp, *extra, group=("--wandb-group", GROUP)):
    return ["--optimizers", "adamw", "--lrs", "1e-3", "--k", "2", "--global-batch", "4", "--micro-batch", "4",
            "--out-dir", str(tmp / "out"), "--experiment", "exp00", *group, "--data-dir", str(data_dir),
            "--ledger-dir", str(tmp / "ledger"), "--eval-seqs", "4", *TINY_MODEL, *extra]


@pytest.fixture
def fake_wandb(monkeypatch):
    """The keyword arguments of every wandb.init call; nothing leaves the process."""
    inits = []

    class Run:
        summary = {}

        def log(self, data):
            pass

        def finish(self):
            pass

    def init(**kwargs):
        inits.append(kwargs)
        return Run()

    module = types.ModuleType("wandb")
    module.init, module.Table = init, lambda columns, data: None
    monkeypatch.setitem(sys.modules, "wandb", module)
    return inits


class Stop(Exception):
    pass


@pytest.fixture
def child_runs(C, monkeypatch):
    """The train.py arguments of every child run, recorded instead of starting it. The fifth call is the last child of
    one optimizer; it stops main() there, before the children's checkpoints would be loaded."""
    calls = []

    def run_train(common, extra, run_id, out):
        calls.append([*common, *extra, "--run-id", run_id])
        if len(calls) == 5:
            raise Stop
        return {}

    monkeypatch.setattr(C, "run_train", run_train)
    return calls


@pytest.fixture
def restore_torch_flags(monkeypatch):
    # main() computes the accumulated gradients in this process, in deterministic mode without TF32.
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unset-me")  # records the original state for the teardown
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[:2]
    torch.use_deterministic_algorithms(saved[2], warn_only=saved[3])


# ----------------------------------------------------------------------------- T1: --wandb-group required (sec. 3.1-1)

@pytest.mark.parametrize("no_wandb", [False, True])
def test_t1_no_group_stops_before_any_child_run(C, data_dir, tmp_path, child_runs, fake_wandb, capsys, no_wandb):
    with pytest.raises(SystemExit) as e:
        C.main(cc_argv(data_dir, tmp_path, *(["--no-wandb"] if no_wandb else []), group=()))
    assert e.value.code == 2 and "--wandb-group" in capsys.readouterr().err
    assert child_runs == [] and fake_wandb == [] and not (tmp_path / "out").exists()


# ----------------------------------------------------------------------------- T2: summary run (sec. 3.1-2, 3.1-3)

@pytest.mark.parametrize("group, slurm_job, suffix", [
    (("--wandb-group", GROUP), "123", "_j123"),
    ((f"--wandb-group={GROUP}",), None, r"_local\d{8}-\d{6}"),
])
def test_t2_summary_run_in_the_group(C, data_dir, tmp_path, fake_wandb, restore_torch_flags, monkeypatch, group,
                                     slurm_job, suffix):
    if slurm_job:
        monkeypatch.setenv("SLURM_JOB_ID", slurm_job)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        C.main(cc_argv(data_dir, tmp_path, group=group))
    assert e.value.code == 0
    (init,) = fake_wandb
    assert init["group"] == GROUP and init["job_type"] == "test"
    assert re.fullmatch(re.escape(f"{GROUP}_correctness") + suffix, init["name"]), init["name"]
    assert (init["entity"], init["project"]) == ("hasegawa01-allegheny-college", "soap-cbs")
    settings = json.loads((tmp_path / "out" / "correctness_summary.json").read_text())["settings"]
    assert settings["wandb_group"] == GROUP and settings["wandb_name"] == init["name"]
    assert init["config"] == settings


# ----------------------------------------------------------------------------- T3: child cap (sec. 3.2-1, 3.2-2)

def cap_values(calls):
    out = []
    for args in calls:
        assert args.count("--cap-gpu-hours") == 1
        out.append(args[args.index("--cap-gpu-hours") + 1])
    return out


def test_t3_child_cap_reaches_every_child(C, data_dir, tmp_path, child_runs):
    runs = {}
    for name, extra in (("default", []), ("0.05", ["--child-cap-gpu-hours", "0.05"])):
        child_runs.clear()
        with pytest.raises(Stop):
            C.main(cc_argv(data_dir, tmp_path, "--no-wandb", *extra))
        assert len(child_runs) == 5
        # The run ids and the --resume path carry the time stamp of the call.
        stamp = child_runs[0][-1].rsplit("_", 1)[1]
        runs[name] = [[a.replace(stamp, "<stamp>") for a in args] for args in child_runs]
    assert cap_values(runs["default"]) == ["0.5"] * 5
    assert cap_values(runs["0.05"]) == ["0.05"] * 5
    swap = lambda calls: [[("0.5" if a == "0.05" else a) for a in args] for args in calls]
    assert swap(runs["0.05"]) == runs["default"]
    assert all("--child-cap-gpu-hours" not in args for args in runs["0.05"])


# ----------------------------------------------------------------------------- T4: cap finite and > 0 (sec. 3.2-1)

@pytest.mark.parametrize("cap", ["nan", "inf", "0", "-1"])
def test_t4_bad_child_cap_stops_before_any_child_run(C, data_dir, tmp_path, child_runs, capsys, cap):
    with pytest.raises(SystemExit) as e:
        C.main(cc_argv(data_dir, tmp_path, "--no-wandb", "--child-cap-gpu-hours", cap))
    assert e.value.code == 2 and "--child-cap-gpu-hours" in capsys.readouterr().err
    assert child_runs == [] and not (tmp_path / "out").exists()
