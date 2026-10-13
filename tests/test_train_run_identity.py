"""Tests for spec 0-2 (specs/exp00/0-2_train_run_identity.md sec. 4): run identity, per-run ledger, data guards,
environment record, unique-data consumption, and an unchanged training computation.

CPU only, no network, no W&B: a tiny data directory and a tiny model.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "46d0cb4"  # main before spec 0-2
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-wandb", "--no-compile", "--precision", "fp32"]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")


def write_data(path, complete=True, n_train_seq=N_TRAIN_SEQ):
    # Values below 32 (all below the vocab of 256) give the model something to learn, so that the loss of
    # check_correctness.py's short runs goes down.
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    rng.integers(0, 32, n_train_seq * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=complete)) + "\n")
    return path


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return write_data(tmp_path_factory.mktemp("data"))


def argv(data_dir, tmp, *extra, experiment="exp02", group="exp02-pilot-P1-r1", steps=5):
    return ["--experiment", experiment, "--wandb-group", group, "--role", "test", "--seed", "7",
            "--seed-role", "test", "--horizon-ot", "1", "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1",
            "--global-batch", "4", "--micro-batch", "2", "--max-steps", str(steps), "--optimizer", "adamw",
            "--lr", "1e-3", "--eval-seqs", "4", "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"),
            "--ckpt-dir", str(tmp / "ckpt"), *TINY_MODEL, *extra]


def ledger_file(tmp, run_id):
    return tmp / "ledger" / f"{run_id}.json"


@pytest.fixture
def take_calls(monkeypatch):
    """Counts TokenStream.take calls (one per training step); 0 means the run stopped before step 1."""
    calls = []
    orig = T.TokenStream.take

    def take(self, n):
        calls.append(n)
        return orig(self, n)

    monkeypatch.setattr(T.TokenStream, "take", take)
    return calls


def test_t1_run_id_in_slurm(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    a = T.parse_args(argv(data_dir, tmp_path))
    assert a.run_id == "exp02-pilot-P1-r1_adamw_B4_ot1_s7_j123"
    assert T.run_name(a) == "exp02-pilot-P1-r1_adamw_B4_ot1_s7"
    assert T.parse_args(argv(data_dir, tmp_path, "--run-tag", "x")).run_id == "exp02-pilot-P1-r1_adamw_B4_ot1_s7_j123_x"
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert T.parse_args(argv(data_dir, tmp_path)).run_id == "exp02-pilot-P1-r1_adamw_B4_ot1_s7_j123_a2"
    assert T.parse_args(argv(data_dir, tmp_path, "--run-tag", "x")).run_id == \
        "exp02-pilot-P1-r1_adamw_B4_ot1_s7_j123_a2_x"
    # An explicit --run-id overrides everything (check_correctness.py relies on it).
    assert T.parse_args(argv(data_dir, tmp_path, "--run-id", "given", "--run-tag", "x")).run_id == "given"


def test_t1_run_id_outside_slurm(data_dir, tmp_path):
    run_id = T.parse_args(argv(data_dir, tmp_path)).run_id
    assert re.fullmatch(r"exp02-pilot-P1-r1_adamw_B4_ot1_s7_local\d{8}-\d{6}", run_id)


def test_t2_group_check(data_dir, tmp_path):
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, group="exp03-pilot-P1-r1"))
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, experiment="exp2", group="exp2-pilot"))
    no_group = argv(data_dir, tmp_path)
    i = no_group.index("--wandb-group")
    del no_group[i:i + 2]
    with pytest.raises(SystemExit):  # required even with --no-wandb
        T.parse_args(no_group)


def test_t3_ledger_lifecycle(data_dir, tmp_path, take_calls, monkeypatch):
    args = T.parse_args(argv(data_dir, tmp_path))
    path = ledger_file(tmp_path, args.run_id)
    seen_at_first_step = []
    orig = T.TokenStream.take  # already wrapped by take_calls

    def take(self, n):
        if not seen_at_first_step:
            seen_at_first_step.append(json.loads(path.read_text()))
        return orig(self, n)

    monkeypatch.setattr(T.TokenStream, "take", take)
    record = T.train(args)
    assert seen_at_first_step[0]["status"] == "running"
    assert seen_at_first_step[0]["ended_at"] is None
    final = json.loads(path.read_text())
    assert final["status"] == "complete" == record["status"]
    assert final == json.loads(json.dumps(record, default=str))
    assert not path.with_name(path.name + ".tmp").exists()
    assert final["ended_at"] is not None and final["started_at"] <= final["ended_at"]


def test_t3_ledger_after_failure(data_dir, tmp_path, monkeypatch):
    args = T.parse_args(argv(data_dir, tmp_path))
    orig = T.TokenStream.take

    def take(self, n):
        if self.cursor >= n:  # step 2
            raise ValueError("stop after step 1")
        return orig(self, n)

    monkeypatch.setattr(T.TokenStream, "take", take)
    with pytest.raises(ValueError):
        T.train(args)
    final = json.loads(ledger_file(tmp_path, args.run_id).read_text())
    assert final["status"] == "failed" and "stop after step 1" in final["failure_reason"]
    assert final["throughput"]["steps_done"] == 1


def test_t11_failure_before_loop(data_dir, tmp_path, take_calls, monkeypatch):
    # W&B enabled, with a stand-in module whose init fails: no network, and the real call site is exercised.
    def failing_init(**kwargs):
        raise ConnectionError("wandb.init failed")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=failing_init))
    args = T.parse_args([a for a in argv(data_dir, tmp_path) if a != "--no-wandb"])
    assert not args.no_wandb
    with pytest.raises(ConnectionError):
        T.train(args)
    assert take_calls == []
    path = ledger_file(tmp_path, args.run_id)
    final = json.loads(path.read_text())
    assert final["status"] == "failed"
    assert final["failure_reason"] == repr(ConnectionError("wandb.init failed"))
    assert final["ended_at"] is not None
    assert not path.with_name(path.name + ".tmp").exists()


def test_t12_no_abbreviations(data_dir, tmp_path):
    # Without allow_abbrev=False, argparse would take --ledger as an abbreviation of --ledger-dir.
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, "--ledger", str(tmp_path / "runs.jsonl")))


def test_t4_uniqueness(data_dir, tmp_path, take_calls, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "999")
    args = T.parse_args(argv(data_dir, tmp_path))
    T.train(args)
    path = ledger_file(tmp_path, args.run_id)
    before = path.read_bytes()
    take_calls.clear()
    again = T.parse_args(argv(data_dir, tmp_path))
    assert again.run_id == args.run_id
    with pytest.raises(RuntimeError, match="already used"):
        T.train(again)
    assert take_calls == []
    assert path.read_bytes() == before


def test_t5_required_fields(data_dir, tmp_path, take_calls, monkeypatch):
    # read_code_version (spec 0-7) never returns None; forcing it keeps this a test of the required-field guard.
    monkeypatch.setattr(T, "read_code_version", lambda role: None)  # protocol_revision becomes null
    args = T.parse_args(argv(data_dir, tmp_path))
    with pytest.raises(RuntimeError, match="protocol_revision"):
        T.train(args)
    assert take_calls == []
    assert not ledger_file(tmp_path, args.run_id).exists()


def test_t5_each_required_field(data_dir, tmp_path):
    record = T.train(T.parse_args(argv(data_dir, tmp_path, steps=1)))
    T.check_required_fields(record)
    for key in T.REQUIRED_AT_START:
        with pytest.raises(RuntimeError, match=key):
            T.check_required_fields(dict(record, **{key: None}))


def test_t6_incomplete_manifest(tmp_path, take_calls, monkeypatch):
    built = []
    orig_gpt = T.GPT
    monkeypatch.setattr(T, "GPT", lambda *a, **k: (built.append(1), orig_gpt(*a, **k))[1])
    bad = write_data(tmp_path / "data", complete=False)
    args = T.parse_args(argv(bad, tmp_path))
    with pytest.raises(RuntimeError, match="complete"):
        T.train(args)
    assert take_calls == [] and built == []
    assert not ledger_file(tmp_path, args.run_id).exists()


def test_t6_not_enough_data(data_dir, tmp_path, take_calls, monkeypatch):
    built = []
    orig_gpt = T.GPT
    monkeypatch.setattr(T, "GPT", lambda *a, **k: (built.append(1), orig_gpt(*a, **k))[1])
    too_many = N_TRAIN_SEQ // 4 + 1  # 51 steps x 4 sequences > 200
    args = T.parse_args(argv(data_dir, tmp_path, steps=too_many))
    with pytest.raises(RuntimeError, match="data would repeat"):
        T.train(args)
    assert take_calls == [] and built == []
    # Exactly the whole file is allowed.
    record = T.train(T.parse_args(argv(data_dir, tmp_path, steps=N_TRAIN_SEQ // 4)))
    assert record["status"] == "complete" and record["unique_data_fraction"] == 1.0


def test_t7_unique_data(data_dir, tmp_path):
    k = 3
    record = T.train(T.parse_args(argv(data_dir, tmp_path, steps=k)))
    assert record["train_seqs_available"] == N_TRAIN_SEQ
    assert record["train_seqs_consumed"] == k * 4
    assert record["unique_data_fraction"] == pytest.approx(k * 4 / N_TRAIN_SEQ)


ENV_KEYS = {"python", "torch", "torch_cuda", "cudnn", "numpy", "wandb", "nvidia_driver", "gpu_uuid",
            "node_jobs_at_start", "node_own_jobs_at_start", "node_jobs_at_end", "node_own_jobs_at_end",
            "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_COMPILE_DISABLE",
            "tf32_matmul", "tf32_cudnn", "muon_commit"}  # the last three added by spec 0-7 sec. 3.5-3.6


def test_t8_env_block(data_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    record = T.train(T.parse_args(argv(data_dir, tmp_path, steps=1)))
    env = record["env"]
    assert set(env) == ENV_KEYS
    assert env["nvidia_driver"] is None and env["gpu_uuid"] is None  # CPU
    assert all(env[k] is None for k in ENV_KEYS if k.startswith("node_"))  # outside Slurm
    assert env["torch"] == torch.__version__ and env["numpy"] == np.__version__
    assert env["python"] == sys.version.split()[0]
    assert Path(env["TORCHINDUCTOR_CACHE_DIR"]).name.startswith("torchinductor_")
    assert env["TRITON_CACHE_DIR"] == os.path.join(env["TORCHINDUCTOR_CACHE_DIR"], "triton", "0")
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ  # recording must not set it
    for key in ("experiment", "run_name", "wandb_group", "slurm_array_job_id", "slurm_array_task_id",
                "started_at", "ended_at", "train_seqs_available", "train_seqs_consumed", "unique_data_fraction"):
        assert key in record
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", record["started_at"])


def test_t8_cache_dirs_from_environment(monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/scratch/inductor")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/scratch/triton")
    assert T.compile_cache_dirs(torch.device("cpu")) == dict(TORCHINDUCTOR_CACHE_DIR="/scratch/inductor",
                                                             TRITON_CACHE_DIR="/scratch/triton")


@pytest.fixture(scope="module")
def base_module(tmp_path_factory):
    src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:scripts/train.py"], text=True)
    path = tmp_path_factory.mktemp("base") / "scripts" / "train_base.py"
    path.parent.mkdir()
    path.write_text(src)
    return load_module(path, "train_base")


def capture_train_losses(module, monkeypatch):
    """Loss of every training forward pass (grad enabled), in order."""
    losses = []
    orig = module.GPT.forward

    def forward(self, idx, targets):
        out = orig(self, idx, targets)
        if torch.is_grad_enabled():
            losses.append(out.item())
        return out

    monkeypatch.setattr(module.GPT, "forward", forward)
    return losses


def test_t9_computation_unchanged(data_dir, tmp_path, base_module, monkeypatch):
    common = ["--role", "test", "--seed", "7", "--seed-role", "test", "--horizon-ot", "1",
              "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4", "--micro-batch", "2",
              "--max-steps", "5", "--optimizer", "adamw", "--lr", "1e-3", "--warmup-steps", "2",
              "--eval-every", "2", "--eval-seqs", "4", "--data-dir", str(data_dir), "--ckpt-dir", str(tmp_path / "ckpt"),
              "--save-final", *TINY_MODEL]
    old_losses = capture_train_losses(base_module, monkeypatch)
    old = base_module.train(base_module.parse_args(
        common + ["--run-id", "base", "--ledger", str(tmp_path / "old_runs.jsonl")]))
    new_losses = capture_train_losses(T, monkeypatch)
    new = T.train(T.parse_args(common + ["--run-id", "new", "--experiment", "exp02", "--wandb-group",
                                         "exp02-t9", "--ledger-dir", str(tmp_path / "ledger")]))
    assert len(old_losses) == len(new_losses) == 5 * 2
    assert old_losses == new_losses
    for key in ("first_train_loss", "final_train_loss", "final_val_loss", "steps_done", "tokens_seen"):
        assert old["throughput"][key] == new["throughput"][key]
    a = torch.load(tmp_path / "ckpt" / "base" / "final.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "ckpt" / "new" / "final.pt", map_location="cpu", weights_only=False)
    assert set(a) == set(b)  # checkpoint format
    assert a["model"].keys() == b["model"].keys()
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        assert all(torch.equal(sa[i][k], sb[i][k]) for k in sa[i])
    assert (a["step"], a["cursor"], a["tokens_seen"]) == (b["step"], b["cursor"], b["tokens_seen"])
    # The old ledger format is only written by the old script.
    assert len((tmp_path / "old_runs.jsonl").read_text().splitlines()) == 1


def test_t10_check_correctness(data_dir, tmp_path):
    out = tmp_path / "cc"
    cmd = [sys.executable, str(REPO / "scripts" / "check_correctness.py"), "--optimizers", "adamw", "--lrs", "1e-3",
           "--k", "2", "--global-batch", "4", "--micro-batch", "4", "--out-dir", str(out), "--no-wandb",
           "--experiment", "exp00", "--wandb-group", "exp00-check-correctness",
           "--data-dir", str(data_dir), "--ledger-dir", str(tmp_path / "ledger"), "--eval-seqs", "4",
           *[a for a in TINY_MODEL if a not in ("--no-wandb", "--no-compile", "--precision", "fp32")]]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    summary = json.loads((out / "correctness_summary.json").read_text())
    assert summary["all_passed"] is True
    records = [json.loads(p.read_text()) for p in sorted((tmp_path / "ledger").glob("*.json"))]
    assert len(records) == 5 and all(r["status"] == "complete" for r in records)
    assert all(r["experiment"] == "exp00" and r["wandb_group"] == "exp00-check-correctness" for r in records)
