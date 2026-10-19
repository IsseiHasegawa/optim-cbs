"""Tests for spec 3-1 (specs/exp01/3-1_p3_jobs_and_check.md sec. 6, T12, T14, T15, T16): the P3 round-1 job scripts,
the round-1 submission helper, and two train.py paths that P3 runs on the GPU for the first time.

Nothing is submitted. T12 and T14 run the scripts with a fake git (a clean tree at a fixed commit), a fake python, a
fake nvidia-smi and a fake sbatch (as spec 2-1 T8, T8b); T12 checks the DRY_RUN commands against a table written out
here from README "P3: setup" and spec 3-1 sec. 3 (not derived from the scripts).

T15 and T16 train a tiny model on the CPU through train.py as it is (P3-C7, P3-C8). A failure there is a train.py
finding to report, not something to work around here. They run for all four methods: KL-SOAP is not skipped when
third_party/kl_opt.py is missing (spec 3-1 6a-k); the run then fails with train.py's own message.
"""
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch._dynamo

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
METHODS = ("adamw", "soap", "muon", "klsoap")
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")


# ----------------------------------------------------------------------------- T12, T14: round-1 job scripts

JOB_ID = "4242"
PY = "<PROJECT>/envs/soap/bin/python"
COMMIT = "f" * 40
# README "P3: setup" ("Runs (round 1)", "Variable changed / conditions held fixed") and spec 3-1 sec. 3.1-3.2, written
# out here and not read from the scripts.
COMMON_R1 = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
             "--wandb-group", "exp01-pilot-P3-r1", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--horizon-ot",
             "1", "--eval-divisions", "200", "--warmup-steps", "20", "--decay-frac", "0.10", "--final-lr-frac", "0",
             "--save-final"]
GRID = dict(adamw=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"), soap=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"),
            muon=("0.002", "0.006", "0.02", "0.06", "0.2"), klsoap=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"))
P2_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")
# (method, B, --time, (cap, est) of run 1 (cold start), (cap, est) of runs 2-6), in the order of submission.
ROUND1 = [("adamw", 16, "02:33:00", ("0.60", "0.40"), ("0.34", "0.23")),
          ("adamw", 256, "02:23:00", ("0.57", "0.38"), ("0.31", "0.21")),
          ("adamw", 4096, "02:22:00", ("0.56", "0.38"), ("0.31", "0.21")),
          ("soap", 16, "05:44:00", ("1.12", "0.75"), ("0.87", "0.58")),
          ("soap", 256, "02:33:00", ("0.60", "0.40"), ("0.34", "0.23")),
          ("soap", 4096, "02:22:00", ("0.56", "0.38"), ("0.31", "0.21")),
          ("muon", 16, "03:56:00", ("0.83", "0.55"), ("0.57", "0.38")),
          ("muon", 256, "02:29:00", ("0.58", "0.39"), ("0.33", "0.22")),
          ("muon", 4096, "02:22:00", ("0.56", "0.38"), ("0.31", "0.21")),
          ("klsoap", 16, "06:09:00", ("1.20", "0.80"), ("0.94", "0.63")),
          ("klsoap", 256, "02:36:00", ("0.60", "0.40"), ("0.35", "0.23")),
          ("klsoap", 4096, "02:22:00", ("0.56", "0.38"), ("0.31", "0.21"))]
R1_SCRIPTS = [f"p3_r1_{m}_b{b}" for m, b, *_ in ROUND1]


def round1_runs(method, first, rest):
    """(LR string, run tag, cap, est) of the six runs of a job, in job order: the five LRs ascending, then the repeat
    at the P2 LR."""
    lrs = [*GRID[method], P2_LR[method]]
    tags = [f"lr{x}" for x in GRID[method]] + [f"lr{P2_LR[method]}_r2"]
    return [(lr, tag, *(first if n == 0 else rest)) for n, (lr, tag) in enumerate(zip(lrs, tags))]


def expected_r1(method, batch, first, rest):
    return [["--optimizer", method, "--lr", lr, "--global-batch", str(batch), "--micro-batch", str(min(batch, 32)),
             "--cap-gpu-hours", cap, "--est-gpu-hours", est, "--run-tag", tag, *COMMON_R1]
            for lr, tag, cap, est in round1_runs(method, first, rest)]


def groups(tokens):
    """Options with their values, in order of appearance; positional arguments before the first option kept first."""
    out = []
    for t in tokens:
        if t.startswith("--") or not out:
            out.append([t])
        else:
            out[-1].append(t)
    return [tuple(g) for g in out]


def fake_tree(tmp_path, python_body=None, git_body=None):
    repo, bin_dir, project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
    for path in (repo / "scripts" / "train.py", repo / "third_party" / "kl_opt.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    bin_dir.mkdir(exist_ok=True)
    git = bin_dir / "git"  # a clean tree at a fixed commit, without a repository
    git.write_text(git_body or '#!/bin/sh\ncase " $* " in *" rev-parse "*) echo ' + COMMIT + ' ;; esac\nexit 0\n')
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'name, memory.total [MiB], driver_version'\n"
                   "echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 0'\n")
    for f in (git, smi):
        f.chmod(0o755)
    if python_body is not None:
        py = project / "envs" / "soap" / "bin" / "python"
        py.parent.mkdir(parents=True)
        py.write_text(python_body)
        py.chmod(0o755)
    return repo, bin_dir, project


def run_job(script, tmp_path, *args, dry=True, python_body=None, git_body=None, extra_env=None):
    repo, bin_dir, project = fake_tree(tmp_path, python_body, git_body)
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(project),
               PATH=f"{bin_dir}:{os.environ['PATH']}", **(extra_env or {}))
    env.pop("DRY_RUN", None)
    if dry:
        env["DRY_RUN"] = "1"
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / script), *args], capture_output=True, text=True, env=env,
                         cwd=tmp_path)
    return res, project


def dry_lines(res, project):
    return [shlex.split(x[len("DRY_RUN: "):].replace(str(project), "<PROJECT>")) for x in res.stdout.splitlines()
            if x.startswith("DRY_RUN: ") and x != "DRY_RUN: nothing was run"]


@pytest.mark.parametrize("path", [*(f"{n}.sbatch" for n in R1_SCRIPTS), "p3_r2.sbatch", "p3_submit.sh"])
def test_t12_bash_syntax(path):
    assert subprocess.run(["/bin/bash", "-n", str(JOBS_DIR / path)]).returncode == 0


@pytest.mark.parametrize("row", ROUND1, ids=R1_SCRIPTS)
def test_t12_round1_dry_run(row, tmp_path):
    method, batch, wall, first, rest = row
    script = f"p3_r1_{method}_b{batch}.sbatch"
    lines = (JOBS_DIR / script).read_text().splitlines()
    for line in ("#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue", f"#SBATCH --job-name=exp01-P3-r1-{method}-B{batch}",
                 f"#SBATCH --time={wall}"):
        assert line in lines, line
    res, project = run_job(script, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    out = res.stdout.splitlines()
    assert out[0].startswith(f"job {JOB_ID} on ") and out[0].endswith(f", commit {COMMIT}")
    assert out[-1] == "DRY_RUN: nothing was run" and "NVIDIA" not in res.stdout  # no nvidia-smi under DRY_RUN
    got, want = dry_lines(res, project), expected_r1(method, batch, first, rest)
    assert len(got) == len(want) == 6
    for line, opts in zip(got, want):  # in job order
        assert line[:2] == [PY, "scripts/train.py"]
        assert sorted(groups(line[2:])) == sorted(groups(opts))  # same options and values, none other
        assert len({g[0] for g in groups(line[2:])}) == len(groups(line[2:]))  # none twice


def test_t12_stops_on_dirty_tree(tmp_path):
    git = ('#!/bin/sh\ncase " $* " in *" rev-parse "*) echo ' + COMMIT + ' ;; *" status "*) echo "?? x" ;; esac\n'
           'exit 0\n')
    res, _ = run_job("p3_r1_soap_b256.sbatch", tmp_path, git_body=git)
    assert res.returncode == 1 and "not clean" in res.stderr and "DRY_RUN:" not in res.stdout


# The fake python logs its arguments; it fails (exit 3) for the run tag in $FAKE_FAIL_TAG, and otherwise exits 0.
FAKE_PYTHON = """#!/bin/sh
echo "$*" >> "$PROJECT/calls.txt"
case " $* " in *" --run-tag $FAKE_FAIL_TAG "*) exit 3 ;; esac
exit 0
"""


def log_exits(stdout):
    PC = load_module(JOBS_DIR / "p1_check.py", "p1_check")
    return [PC.LOG_LINE.fullmatch(x).groups() for x in stdout.splitlines() if PC.LOG_LINE.fullmatch(x)]


@pytest.mark.parametrize("fail_tag", ["none", "lr3e-4"])
def test_t14_failed_run_does_not_stop_the_job(tmp_path, fail_tag):
    res, project = run_job("p3_r1_klsoap_b256.sbatch", tmp_path, dry=False, python_body=FAKE_PYTHON,
                           extra_env=dict(FAKE_FAIL_TAG=fail_tag))
    assert res.returncode == (1 if fail_tag != "none" else 0), res.stdout + res.stderr
    assert "NVIDIA H100" in res.stdout  # nvidia-smi runs outside DRY_RUN
    want = [(str(n), tag, "klsoap", "3" if tag == fail_tag else "0")
            for n, (_, tag, _, _) in enumerate(round1_runs("klsoap", ("0.60", "0.40"), ("0.35", "0.23")), 1)]
    assert log_exits(res.stdout) == want  # the runs after the failed one still ran
    calls = (project / "calls.txt").read_text().splitlines()
    assert len(calls) == 6 and all(c.startswith("scripts/train.py --optimizer klsoap ") for c in calls)


# The fake sbatch logs its arguments to $CALLS; it fails for a file name containing $FAKE_FAIL_FILE and otherwise
# answers as sbatch does, with a new job id per call.
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
case " $* " in *"$FAKE_FAIL_FILE"*) echo "sbatch: error: fake failure" >&2; exit 1 ;; esac
n=$(wc -l < "$CALLS" | tr -d ' ')
echo "Submitted batch job $((5000 + n))"
"""


def submit_tree(tmp_path, logs=True):
    """A repository root with copies of the job files, scripts/train.py and logs/, and a bin/ with the fake sbatch."""
    repo, bin_dir = tmp_path / "repo", tmp_path / "bin"
    jobs = repo / "experiments" / "exp01_pilot"
    jobs.mkdir(parents=True)
    for name in R1_SCRIPTS:
        shutil.copy(JOBS_DIR / f"{name}.sbatch", jobs)
    (repo / "scripts").mkdir()
    (repo / "scripts" / "train.py").write_text("")
    if logs:
        (repo / "logs").mkdir()
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(FAKE_SBATCH)
    (bin_dir / "sbatch").chmod(0o755)
    return repo, bin_dir


def run_submit(tmp_path, repo, bin_dir, *args, dry=False, fail_file="nothing"):
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CALLS=str(tmp_path / "calls.txt"),
               FAKE_FAIL_FILE=fail_file)
    env.pop("DRY_RUN", None)
    if dry:
        env["DRY_RUN"] = "1"
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / "p3_submit.sh"), *args], capture_output=True, text=True, env=env,
                         cwd=repo)
    calls = tmp_path / "calls.txt"
    return res, calls.read_text().splitlines() if calls.exists() else []


def test_t14_submit_round1_dry_run(tmp_path):
    repo, bin_dir = submit_tree(tmp_path)
    res, calls = run_submit(tmp_path, repo, bin_dir, "1", dry=True)
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    assert out[-1] == "DRY_RUN: nothing was submitted" and calls == []
    printed = [shlex.split(x[len("DRY_RUN: "):]) for x in out[:-1]]
    assert printed == [["sbatch", f"experiments/exp01_pilot/{name}.sbatch"] for name in R1_SCRIPTS]
    # sbatch <file> only (6a-g): the --time of each job is the one in its file, as in the table.
    for (_, file), (method, batch, wall, _, _) in zip(printed, ROUND1):
        lines = (repo / file).read_text().splitlines()
        assert f"#SBATCH --time={wall}" in lines and f"#SBATCH --job-name=exp01-P3-r1-{method}-B{batch}" in lines


def test_t14_submit_round1(tmp_path):
    repo, bin_dir = submit_tree(tmp_path)
    res, calls = run_submit(tmp_path, repo, bin_dir, "1")
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines() == [f"exp01-P3-r1-{m}-B{b} {5001 + i}" for i, (m, b, *_) in enumerate(ROUND1)]
    assert calls == [f"experiments/exp01_pilot/{name}.sbatch" for name in R1_SCRIPTS]


def test_t14_submit_stops_at_first_failure(tmp_path):
    repo, bin_dir = submit_tree(tmp_path)
    res, calls = run_submit(tmp_path, repo, bin_dir, "1", fail_file="p3_r1_adamw_b4096")
    assert res.returncode == 1 and "sbatch failed for exp01-P3-r1-adamw-B4096" in res.stderr
    assert res.stdout.splitlines() == ["exp01-P3-r1-adamw-B16 5001", "exp01-P3-r1-adamw-B256 5002"]
    assert len(calls) == 3  # nothing after the failed one


@pytest.mark.parametrize("case", ["no logs", "not the root", "no round", "unknown round"])
def test_t14_submit_refuses(tmp_path, case):
    repo, bin_dir = submit_tree(tmp_path, logs=case != "no logs")
    args = {"no round": (), "unknown round": ("3",)}.get(case, ("1",))
    cwd = repo / "experiments" if case == "not the root" else repo
    res, calls = run_submit(tmp_path, cwd, bin_dir, *args, dry=True)
    assert res.returncode == 1 and calls == [] and "DRY_RUN:" not in res.stdout


# ----------------------------------------------------------------------------- T15, T16: train.py on the CPU

SEQ_LEN = 16
N_TRAIN_SEQ = 1024  # S = 250 updates of B = 4 need 1,000 sequences (data never repeats)
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
P3_SCHEDULE = ["--warmup-steps", "2", "--decay-frac", "0.10", "--final-lr-frac", "0"]
# The tiny model has P = 18,528; with B = 4 and L = 16 these OT give S = 250 (T15) and S = 20 (T16).
OT_S250, OT_S20 = "0.0432", "0.0035"
TRAIN_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")  # the P2 LRs


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """The generator of tests/test_diagnostics.py (spec 3-1 6a-a), with more training sequences."""
    path = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


@pytest.fixture
def restore_torch_flags(monkeypatch):
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
             torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unset-me")  # records the original state for the teardown
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    yield
    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark) = saved[:3]
    torch.use_deterministic_algorithms(saved[3], warn_only=saved[4])


@pytest.fixture
def eager_klopt(monkeypatch):
    # kl_opt.py decorates its preconditioner updates with @torch.compile, which cannot build on this Mac
    # (tests/test_klsoap.py, decision B); the other methods do not compile anything with --no-compile.
    monkeypatch.setattr(torch._dynamo.config, "disable", True)


class FakeRun:
    def __init__(self, **kwargs):
        self.summary, self.url = {}, "fake://run"

    def log(self, data, step=None):
        pass

    def save(self, path, base_path=None, policy=None):
        pass

    def finish(self, exit_code=None):
        pass


@pytest.fixture
def fake_wandb(monkeypatch):
    """W&B on, as in the P3 jobs, without the network: the logging path runs and keeps nothing."""
    module = types.SimpleNamespace(init=lambda **kwargs: FakeRun(**kwargs), Table=lambda columns, data: None)
    monkeypatch.setitem(sys.modules, "wandb", module)


def train_argv(data_dir, tmp, method, ot, run_id, *extra):
    return ["--experiment", "exp02", "--wandb-group", "exp02-t", "--role", "test", "--seed", "7", "--seed-role", "test",
            "--horizon-ot", ot, "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4",
            "--micro-batch", "2", "--optimizer", method, "--lr", TRAIN_LR[method], "--eval-seqs", "4",
            "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir", str(tmp / "ckpt"),
            "--run-id", run_id, "--save-final", *TINY_MODEL, *P3_SCHEDULE, *extra]


def capture_losses(monkeypatch):
    """The training loss of every micro-batch, in order (the forward passes with gradients)."""
    losses = []
    orig = T.GPT.forward

    def forward(self, idx, targets):
        out = orig(self, idx, targets)
        if torch.is_grad_enabled():
            losses.append(out.item())
        return out

    monkeypatch.setattr(T.GPT, "forward", forward)
    return losses


def assert_same(a, b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


def eval_losses(path):
    return [(e["kind"], e["step"], e["val/loss"]) for e in map(json.loads, path.read_text().splitlines())]


@pytest.mark.parametrize("method", METHODS)
def test_t15_saves_change_nothing(data_dir, tmp_path, monkeypatch, restore_torch_flags, fake_wandb, eager_klopt,
                                  method):
    """P3-C7: only the round-2 centre runs save along the horizon (--save-every N), and every planned save is also a
    moment point with a read of the gradient norm. A run with saves every 2 updates and the same run without saves must
    give bit-identical losses and final states."""
    S, K = T.horizon_steps(18_528, 4, SEQ_LEN, float(OT_S250), 0.10)
    assert (S, K) == (250, 25)
    # With S <= 200 every update is a token point (D = 200) and so a moment point already; with S = 250 the token
    # points skip u = 1, 6, 11, ..., so the saves at 6, 16, 26, ... add moment reads that the run without saves lacks.
    token_steps = set(T.token_points(S * 4 * SEQ_LEN, 4 * SEQ_LEN))
    saves = set(range(2, S, 2))
    assert len(saves - token_steps) == 25
    results = {}
    for name, extra in (("nosave", ()), ("save", ("--save-every", "2"))):
        losses = capture_losses(monkeypatch)
        record = T.train(T.parse_args(train_argv(data_dir, tmp_path, method, OT_S250, name, "--deterministic",
                                                 *extra)))
        ckpt = torch.load(tmp_path / "ckpt" / name / "final.pt", map_location="cpu", weights_only=False)
        results[name] = dict(record=record, losses=list(losses), model=ckpt["model"], optimizer=ckpt["optimizer"],
                             norms=np.load(tmp_path / "ckpt" / name / "grad_norms.npy"),
                             curve=eval_losses(tmp_path / "ckpt" / name / "eval_curve.jsonl"))
    a, b = results["nosave"], results["save"]
    assert a["record"]["status"] == b["record"]["status"] == "complete"
    assert a["record"]["throughput"]["steps_done"] == b["record"]["throughput"]["steps_done"] == S
    assert sorted(p.name for p in (tmp_path / "ckpt" / "save").glob("step_*.pt")) == [
        f"step_{u:07d}.pt" for u in sorted(saves)]
    assert not list((tmp_path / "ckpt" / "nosave").glob("step_*.pt"))
    assert len(a["losses"]) == 2 * S and a["losses"] == b["losses"]
    assert_same(a["model"], b["model"])
    assert_same(a["optimizer"], b["optimizer"])
    assert a["norms"].shape == (S,) and np.array_equal(a["norms"], b["norms"])
    assert a["curve"] == b["curve"]
    assert a["record"]["final_val_loss_full_fp32"] == b["record"]["final_val_loss_full_fp32"] is not None


@pytest.mark.parametrize("method", METHODS)
def test_t16_last_update_with_lr_0(data_dir, tmp_path, monkeypatch, eager_klopt, method):
    """P3-C8: with f = 0.10 and m = 0 the last update of a run has LR 0, a path the GPU runs for the first time in
    P3. The run must end complete at S, and the last update must leave every parameter as it was (no step, no weight
    decay)."""
    seen = dict(lrs=[], before=[], after=[])
    orig_build, orig_take = T.build_optimizer, T.TokenStream.take

    def build(model, args):
        opt, routing = orig_build(model, args)
        params = list(model.parameters())
        seen.update(opt=opt, base=[g["lr"] for g in opt.param_groups])
        step = opt.step

        def wrapped(*a, **k):
            seen["before"].append([p.detach().clone() for p in params])
            out = step(*a, **k)
            seen["after"].append([p.detach().clone() for p in params])
            return out

        opt.step = wrapped
        return opt, routing

    def take(self, n):
        seen["lrs"].append([g["lr"] for g in seen["opt"].param_groups])
        return orig_take(self, n)

    monkeypatch.setattr(T, "build_optimizer", build)
    monkeypatch.setattr(T.TokenStream, "take", take)
    record = T.train(T.parse_args(train_argv(data_dir, tmp_path, method, OT_S20, "lr0", "--no-wandb")))
    S, K = 20, 2
    assert (record["horizon_steps"], record["lr_schedule"]["decay_steps"]) == (S, K)
    assert record["lr_schedule"]["final_lr_frac"] == 0.0
    assert record["status"] == "complete" and record["horizon_fraction_reached"] == 1
    assert record["throughput"]["steps_done"] == S and record["final_val_loss_full_fp32"] is not None
    assert T.lr_multiplier(S, 2, S, K, 0.0) == 0.0 and T.lr_multiplier(S - 1, 2, S, K, 0.0) == 0.5
    assert len(seen["lrs"]) == len(seen["before"]) == len(seen["after"]) == S
    assert seen["lrs"][S - 1] == [0.0] * len(seen["base"])
    assert seen["lrs"][S - 2] == [b * 0.5 for b in seen["base"]]
    # The update before the last one changes the parameters, so the comparison below can see a change.
    assert any(not torch.equal(x, y) for x, y in zip(seen["before"][S - 2], seen["after"][S - 2]))
    assert all(torch.equal(x, y) for x, y in zip(seen["before"][S - 1], seen["after"][S - 1]))
