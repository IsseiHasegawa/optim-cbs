"""Tests for spec 0-7 (specs/exp00/0-7_preflight_provenance.md sec. 4): the code version read first and checked, CUDA
required except for role test, the checks before train.bin is read, the Muon aux LR ratio, the TF32 and Muon records,
the settings in the ledger, check_correctness.py, pytest collection, and an unchanged computation against e760e9e.

CPU only, no network, no W&B. T11 (all earlier tests pass) is the full `pytest -q` run.
"""
import importlib.metadata
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch._dynamo

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "e760e9e"  # main before spec 0-7
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
OT_S20 = "0.0035"  # S = 20 for the tiny model with B = 4, L = 16
COMMIT = "89abcdef" * 5  # a well-formed commit for the fake git
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")
HAS_KL = (REPO / "third_party" / "kl_opt.py").exists()
HAS_MUON = importlib.util.find_spec("muon") is not None


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")


@pytest.fixture(autouse=True)
def eager_and_outside_slurm(monkeypatch):
    # kl_opt.py decorates its preconditioner updates with @torch.compile, which cannot build on this Mac (spec 0-6).
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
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


def argv(data_dir, tmp, *extra, role="test", optimizer="adamw", lr="1e-3", ot="0", steps="3", wandb=False):
    a = ["--experiment", "exp02", "--wandb-group", "exp02-t", "--role", role, "--seed", "7", "--seed-role", "test",
         "--horizon-ot", ot, "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4",
         "--micro-batch", "2", "--optimizer", optimizer, "--lr", lr, "--eval-seqs", "4", "--warmup-steps", "2",
         "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir", str(tmp / "ckpt"),
         *TINY_MODEL]
    if steps is not None:
        a += ["--max-steps", steps]
    return a + list(extra) + ([] if wandb else ["--no-wandb"])


def run(data_dir, tmp, *extra, **kw):
    return T.train(T.parse_args(argv(data_dir, tmp, *extra, **kw)))


def ledger(tmp, run_id):
    return tmp / "ledger" / f"{run_id}.json"


@pytest.fixture
def train_bin_reads(monkeypatch):
    """Names of the files TokenStream opened: train.bin in this list means the data was read."""
    reads = []
    orig = T.TokenStream.__init__

    def init(self, path, *a, **k):
        reads.append(Path(path).name)
        orig(self, path, *a, **k)

    monkeypatch.setattr(T.TokenStream, "__init__", init)
    return reads


@pytest.fixture
def git(monkeypatch):
    """Replaces the two git calls of read_code_version; every other subprocess runs as usual. Call it with
    rev / status = (stdout, stderr, exit code) and timeout_on = "rev-parse" or "status"."""
    real_run = subprocess.run
    calls = []

    def configure(rev=(COMMIT + "\n", "", 0), status=("", "", 0), timeout_on=None):
        def fake_run(cmd, *a, **k):
            if not cmd or cmd[0] != "git":
                return real_run(cmd, *a, **k)
            calls.append(list(cmd))
            assert cmd[1:4] == ["-C", str(T.REPO), "--no-optional-locks"], cmd  # sec. 3.1-1
            assert k.get("timeout") == 120 and k.get("capture_output") and k.get("text"), k
            sub = cmd[4]
            if sub == timeout_on:
                raise subprocess.TimeoutExpired(cmd, 120, stderr=b"partial stderr")
            out, err, code = rev if sub == "rev-parse" else status
            return subprocess.CompletedProcess(cmd, code, out, err)

        monkeypatch.setattr(T.subprocess, "run", fake_run)
        return calls

    return configure


# ----------------------------------------------------------------------------- T1: code version (sec. 3.1)

GIT_FAILURES = [
    ("non-zero exit", dict(rev=("", "fatal: not a git repository\n", 128)), r"exit 128.*not a git repository"),
    ("stderr, exit 0, rev-parse", dict(rev=(COMMIT + "\n", "error: Interrupted system call\n", 0)),
     "Interrupted system call"),
    ("stderr, exit 0, status", dict(status=("", "warning: could not open directory 'x/'\n", 0)),
     "could not open directory"),
    ("empty stdout", dict(rev=("", "", 0)), "not a 40-character"),
    ("not lowercase hex", dict(rev=(COMMIT.upper() + "\n", "", 0)), "not a 40-character"),
    ("timeout", dict(timeout_on="status"), "no answer within 120 s"),
]


@pytest.mark.parametrize("fake, match", [c[1:] for c in GIT_FAILURES], ids=[c[0] for c in GIT_FAILURES])
def test_t1_git_failure_stops_before_the_data(data_dir, tmp_path, git, train_bin_reads, fake, match):
    calls = git(**fake)
    with pytest.raises(RuntimeError, match=match):
        run(data_dir, tmp_path, "--run-id", "g")  # role test: these stop every role (sec. 6a-6)
    assert calls and "train.bin" not in train_bin_reads
    assert not ledger(tmp_path, "g").exists()


def test_t1_dirty_tree(data_dir, tmp_path, git, train_bin_reads):
    git(status=(" M scripts/train.py\n?? new.py\n", "", 0))
    with pytest.raises(RuntimeError, match=r"not clean; role pilot runs committed code only.* M scripts/train.py"):
        run(data_dir, tmp_path, "--run-id", "p", role="pilot")
    assert train_bin_reads == [] and not ledger(tmp_path, "p").exists()
    record = run(data_dir, tmp_path, "--run-id", "t")
    assert "train.bin" in train_bin_reads  # the instrument does see a read
    assert record["status"] == "complete" and record["protocol_revision"] == COMMIT + "-dirty"
    assert json.loads(ledger(tmp_path, "t").read_text())["protocol_revision"] == COMMIT + "-dirty"


def test_t1_clean_tree(data_dir, tmp_path, git):
    calls = git()
    record = run(data_dir, tmp_path, "--run-id", "c")
    assert record["protocol_revision"] == COMMIT
    assert [c[4:] for c in calls] == [["rev-parse", "HEAD"], ["status", "--porcelain"]]  # read once (sec. 3.1-4)


# ----------------------------------------------------------------------------- T2: CUDA (sec. 3.2)

@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the case without CUDA")
def test_t2_cuda_required_except_role_test(data_dir, tmp_path, git, train_bin_reads):
    git()  # a clean tree, so that role pilot gets past sec. 3.1
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        run(data_dir, tmp_path, "--run-id", "p", role="pilot")
    assert train_bin_reads == [] and not ledger(tmp_path, "p").exists()
    record = run(data_dir, tmp_path, "--run-id", "t")
    assert "train.bin" in train_bin_reads  # the instrument does see a read
    assert record["status"] == "complete" and record["gpu_model"] == "cpu"


# ----------------------------------------------------------------------------- T3: checks before the data load (3.3)

ARGUMENT_FAILURES = [
    ("schedule: max-steps above S", dict(ot=OT_S20, steps="21"), "past the horizon"),
    ("data amount, max-steps given", dict(steps=str(N_TRAIN_SEQ // 4 + 1)), "data would repeat"),
    ("data amount, max-steps = S", dict(ot="0.2", steps=None), "data would repeat"),  # S = 1158 > 50
    ("cap nan", dict(extra=("--cap-gpu-hours", "nan")), "cap-gpu-hours nan must be finite and > 0"),
    ("cap inf", dict(extra=("--cap-gpu-hours", "inf")), "cap-gpu-hours inf must be finite and > 0"),
    ("cap 0", dict(extra=("--cap-gpu-hours", "0")), "cap-gpu-hours 0.0 must be finite and > 0"),
]


@pytest.mark.parametrize("kw, match", [c[1:] for c in ARGUMENT_FAILURES], ids=[c[0] for c in ARGUMENT_FAILURES])
def test_t3_argument_checks_before_the_data(data_dir, tmp_path, train_bin_reads, kw, match):
    kw = dict(kw)
    extra = kw.pop("extra", ())
    with pytest.raises(RuntimeError, match=match):
        run(data_dir, tmp_path, *extra, "--run-id", "r", **kw)
    assert "train.bin" not in train_bin_reads and not ledger(tmp_path, "r").exists()


def test_t3_klopt_checks_before_the_data(data_dir, tmp_path, train_bin_reads, monkeypatch):
    monkeypatch.setattr(T, "KL_OPT_FILE", tmp_path / "missing" / "kl_opt.py")
    with pytest.raises(RuntimeError, match="missing; fetch it with"):
        run(data_dir, tmp_path, "--run-id", "m", optimizer="klsoap")
    changed = tmp_path / "kl_opt.py"
    changed.write_bytes(b"# not the pinned kl_opt.py\n")
    monkeypatch.setattr(T, "KL_OPT_FILE", changed)
    with pytest.raises(RuntimeError, match="does not match the pinned commit"):
        run(data_dir, tmp_path, "--run-id", "s", optimizer="klsoap")
    assert train_bin_reads == []
    assert not ledger(tmp_path, "m").exists() and not ledger(tmp_path, "s").exists()


def test_t3_muon_commit_checked_before_the_data(data_dir, tmp_path, train_bin_reads, monkeypatch):
    monkeypatch.setattr(T, "installed_muon_commit", lambda: "f" * 40)
    with pytest.raises(RuntimeError, match="muon-optimizer: installed commit f{40}"):
        run(data_dir, tmp_path, "--run-id", "u", optimizer="muon", lr="0.02")
    assert train_bin_reads == [] and not ledger(tmp_path, "u").exists()


def test_t3_existing_ledger_file_before_the_data(data_dir, tmp_path, train_bin_reads):
    path = ledger(tmp_path, "dup")
    path.parent.mkdir(parents=True)
    path.write_text('{"kept": true}\n')
    with pytest.raises(RuntimeError, match="already used"):
        run(data_dir, tmp_path, "--run-id", "dup")
    assert train_bin_reads == [] and path.read_text() == '{"kept": true}\n'


@pytest.mark.parametrize("n_tokens", [10 * SEQ_LEN + 1, 10 * SEQ_LEN, 10 * SEQ_LEN + 7])
def test_t3_n_seq_from_size(tmp_path, n_tokens):
    path = tmp_path / "train.bin"
    write_tokens(path, n_tokens)
    for in_memory in (False, True):
        assert T.n_seq_from_size(path, SEQ_LEN) == T.TokenStream(path, SEQ_LEN, 0, in_memory=in_memory).n_seq


# ----------------------------------------------------------------------------- T4: Muon aux LR (sec. 3.4)

def test_t4_aux_lr_argument(data_dir, tmp_path):
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, "--aux-lr", "3e-4", optimizer="muon"))
    assert T.parse_args(argv(data_dir, tmp_path, optimizer="muon")).aux_lr_ratio == 0.015


@pytest.fixture
def built(monkeypatch):
    """The optimizer and its groups' LRs as build_optimizer returns them (before the schedule scales them)."""
    seen = {}
    orig = T.build_optimizer

    def build(model, args):
        opt, routing = orig(model, args)
        seen.update(opt=opt, lrs=[g["lr"] for g in opt.param_groups], routing=routing)
        return opt, routing

    monkeypatch.setattr(T, "build_optimizer", build)
    return seen


@pytest.mark.skipif(not HAS_MUON, reason="muon-optimizer not installed")
@pytest.mark.parametrize("lr, aux", [(0.02, 3e-4), (0.04, 6e-4)])
def test_t4_aux_lr_follows_lr(data_dir, tmp_path, built, lr, aux):
    record = run(data_dir, tmp_path, "--run-id", "a", optimizer="muon", lr=str(lr), steps="1")
    muon_lr, aux_lr = built["lrs"]  # SingleDeviceMuonWithAuxAdam: [Muon group, aux AdamW group]
    assert muon_lr == lr and abs(aux_lr - aux) <= math.ulp(aux)
    cfg = record["optimizer_config"]
    assert cfg["aux_lr_ratio"] == 0.015 and cfg["aux_lr"] == aux_lr and "aux_lr_ratio" in cfg["defaults_used"]
    aux_rows = [r for r in record["routing"] if r["optimizer"] == "aux_adamw"]
    assert aux_rows and all(r["lr"] == aux_lr for r in aux_rows)


@pytest.mark.skipif(not HAS_MUON, reason="muon-optimizer not installed")
def test_t4_checkpoint_with_aux_lr_refused(data_dir, tmp_path, train_bin_reads):
    run(data_dir, tmp_path, "--save-final", "--run-id", "part", optimizer="muon", lr="0.02", steps="2")
    ckpt = torch.load(tmp_path / "ckpt" / "part" / "final.pt", map_location="cpu", weights_only=False)
    ckpt["args"]["aux_lr"] = 3e-4  # as written before spec 0-7
    del ckpt["args"]["aux_lr_ratio"]
    old = tmp_path / "old.pt"
    torch.save(ckpt, old)
    train_bin_reads.clear()
    with pytest.raises(RuntimeError, match=r"arguments differ from the checkpoint: aux_lr \(checkpoint 0.0003"):
        run(data_dir, tmp_path, "--resume", str(old), "--run-id", "r", optimizer="muon", lr="0.02", steps="4")
    assert train_bin_reads == []


# ----------------------------------------------------------------------------- T5: TF32 recorded (sec. 3.5)

@pytest.fixture
def restore_torch_flags(monkeypatch):
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
             torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unset-me")  # records the original state for the teardown
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    yield
    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark) = saved[:3]
    torch.use_deterministic_algorithms(saved[3], warn_only=saved[4])


@pytest.mark.parametrize("deterministic", [False, True])
def test_t5_tf32_recorded(data_dir, tmp_path, restore_torch_flags, deterministic):
    record = run(data_dir, tmp_path, *(["--deterministic"] if deterministic else []), "--run-id", "d")
    env = record["env"]
    assert env["tf32_matmul"] is torch.backends.cuda.matmul.allow_tf32 is (not deterministic)
    assert env["tf32_cudnn"] is torch.backends.cudnn.allow_tf32 is (not deterministic)
    on_disk = json.loads(ledger(tmp_path, "d").read_text())["env"]
    assert (on_disk["tf32_matmul"], on_disk["tf32_cudnn"]) == (not deterministic, not deterministic)


# ----------------------------------------------------------------------------- T6: Muon commit (sec. 3.6)

class FakeDistribution:
    def __init__(self, text):
        self.text = text

    def read_text(self, name):
        return self.text if name == "direct_url.json" else None


def test_t6_installed_commit_from_metadata(monkeypatch):
    def distribution(text):
        return lambda name: FakeDistribution(text) if name == "muon-optimizer" else None

    monkeypatch.setattr(importlib.metadata, "distribution",
                        distribution(json.dumps(dict(url="u", vcs_info=dict(vcs="git", commit_id="abc")))))
    assert T.installed_muon_commit() == "abc"
    for text in (None, "not json", json.dumps(dict(url="u"))):  # no record, malformed, not a VCS install
        monkeypatch.setattr(importlib.metadata, "distribution", distribution(text))
        assert T.installed_muon_commit() is None

    def absent(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", absent)
    assert T.installed_muon_commit() is None


@pytest.mark.skipif(not HAS_MUON, reason="muon-optimizer not installed")
def test_t6_equal_commit_runs(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "installed_muon_commit", lambda: T.MUON_COMMIT)
    record = run(data_dir, tmp_path, "--run-id", "e", optimizer="muon", lr="0.02", steps="1")
    assert record["status"] == "complete" and record["env"]["muon_commit"] == T.MUON_COMMIT


@pytest.mark.parametrize("installed", ["f" * 40, None])
def test_t6_other_or_missing_commit_stops(data_dir, tmp_path, train_bin_reads, monkeypatch, installed):
    monkeypatch.setattr(T, "installed_muon_commit", lambda: installed)
    with pytest.raises(RuntimeError, match=f"installed commit {installed} .*pinned {T.MUON_COMMIT}"):
        run(data_dir, tmp_path, "--run-id", "m", optimizer="muon", lr="0.02")
    assert train_bin_reads == [] and not ledger(tmp_path, "m").exists()


def test_t6_muon_commit_recorded_for_every_method(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "installed_muon_commit", lambda: "c" * 40)
    record = run(data_dir, tmp_path, "--run-id", "a", optimizer="adamw", steps="1")
    assert record["env"]["muon_commit"] == "c" * 40
    assert json.loads(ledger(tmp_path, "a").read_text())["env"]["muon_commit"] == "c" * 40


# ----------------------------------------------------------------------------- T7: settings in the ledger (3.7)

def test_t7_settings_in_the_ledger(data_dir, tmp_path):
    run(data_dir, tmp_path, "--run-id", "s", steps="1")
    rec = json.loads(ledger(tmp_path, "s").read_text())
    assert T.sha256_json(rec["optimizer_config"]) == rec["optimizer_config_hash"]
    assert rec["optimizer_config"]["optimizer"] == "adamw" and rec["optimizer_config"]["weight_decay"] == 0.1
    model = T.GPT(256, 32, 1, 2, 64, SEQ_LEN)
    assert [r["name"] for r in rec["routing"]] == [n for n, _ in model.named_parameters()]
    assert all(set(r) == {"name", "shape", "optimizer", "lr", "weight_decay", "note"} for r in rec["routing"])


@pytest.mark.skipif(not HAS_KL, reason="third_party/kl_opt.py missing: run python scripts/fetch_kl_opt.py")
def test_t7_klsoap_settings_in_the_ledger(data_dir, tmp_path):
    run(data_dir, tmp_path, "--run-id", "k", optimizer="klsoap", steps="2")
    rec = json.loads(ledger(tmp_path, "k").read_text())
    assert T.sha256_json(rec["optimizer_config"]) == rec["optimizer_config_hash"]
    settings = rec["optimizer_config"]["klsoap_settings"]
    assert settings == {k: str(v) if isinstance(v, torch.dtype) else v for k, v in T.KLSOAP_SETTINGS.items()}
    assert {r["optimizer"] for r in rec["routing"]} == {"klsoap", "soap"}


# ----------------------------------------------------------------------------- T8: check_correctness.py (sec. 3.8)

@pytest.fixture(scope="module")
def C():
    return load_module(REPO / "scripts" / "check_correctness.py", "check_correctness")


def test_t8_per_tensor_metric(C):
    # float64, so that the shift of 1e-4 is not rounded away (in float32, 0.02 + 1e-4 - 0.02 = 9.99983e-5)
    big, small = torch.full((8,), 1000.0, dtype=torch.float64), torch.full((8,), 0.02, dtype=torch.float64)
    a = [("model.big", big), ("model.small", small)]
    b = [("model.big", big.clone()), ("model.small", small + 1e-4)]
    d, name = C.per_tensor_diff(a, b)
    assert name == "model.small" and d == pytest.approx(1e-4 / 0.02, rel=1e-6)  # about 5e-3
    assert C.global_rel_diff([t for _, t in a], [t for _, t in b]) == pytest.approx(1e-4 / 1000, rel=1e-6)
    zero = [("opt.p.v", torch.zeros(3))]  # max|a| < 1e-12: the absolute difference
    assert C.per_tensor_diff(zero, [("opt.p.v", torch.full((3,), 1e-3))]) == (pytest.approx(1e-3), "opt.p.v")
    nan = [("opt.p.m", torch.tensor([1.0, float("nan")]))]
    assert C.per_tensor_diff([("opt.p.m", torch.ones(2))], nan) == (math.inf, "opt.p.m")
    assert C.per_tensor_diff(a, a) == (0.0, "model.big")


def test_t8_argument_errors_before_any_run(C, data_dir, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(C, "run_train", lambda *a, **k: calls.append(a))
    out, data = ["--out-dir", str(tmp_path / "out")], ["--data-dir", str(data_dir)]
    for argv_ in (["--optimizers", "adamw", "klsoap", "--lrs", "1e-3", *out, *data],  # 2 optimizers, 1 LR
                  ["--optimizers", "adamw", "--lrs", "1e-3", "3e-3", *out, *data],
                  ["--optimizers", "adamw", "--lrs", "1e-3", *out],                  # no --data-dir
                  ["--optimizers", "adamw", "--lrs", "1e-3", *data]):                # no --out-dir
        with pytest.raises(SystemExit):
            C.main(argv_ + ["--no-wandb"])
    assert calls == [] and not (tmp_path / "out").exists()


def test_t8_cublas_set_in_the_parent(C, data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unset-me")  # records the original state for the teardown
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    seen = []

    class Stop(Exception):
        pass

    def first_run(*a, **k):
        seen.append(os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        raise Stop

    monkeypatch.setattr(C, "run_train", first_run)
    with pytest.raises(Stop):
        C.main(["--optimizers", "adamw", "--lrs", "1e-3", "--out-dir", str(tmp_path / "out"),
                "--data-dir", str(data_dir), "--no-wandb", "--experiment", "exp00", "--wandb-group", "exp00-t8"])
    assert seen == [":4096:8"]


def test_t8_names_must_fit_the_checkpoint(C, data_dir, tmp_path):
    run(data_dir, tmp_path, "--save-final", "--run-id", "n", steps="2")
    ckpt = torch.load(tmp_path / "ckpt" / "n" / "final.pt", map_location="cpu", weights_only=False)
    names = C.optimizer_param_names(ckpt["args"])
    state = dict(C.named_state(ckpt, names))
    assert "model.embed.weight" in state and "opt.embed.weight.exp_avg" in state
    assert "opt.blocks.0.norm1.weight.exp_avg_sq" in state
    with pytest.raises(RuntimeError, match="optimizer parameters"):
        C.named_state(ckpt, names[:-1])
    swapped = [names[1], names[0], *names[2:]]  # two parameters of different shapes in each other's place
    assert swapped[0][1] != swapped[1][1]
    with pytest.raises(RuntimeError, match="shape"):
        C.named_state(ckpt, swapped)


def test_t8_named_rows_end_to_end(data_dir, tmp_path):
    out = tmp_path / "cc"
    cmd = [sys.executable, str(REPO / "scripts" / "check_correctness.py"), "--optimizers", "adamw", "--lrs", "1e-3",
           "--k", "2", "--global-batch", "4", "--micro-batch", "4", "--out-dir", str(out), "--no-wandb",
           "--experiment", "exp00", "--wandb-group", "exp00-t8", "--data-dir", str(data_dir),
           "--ledger-dir", str(tmp_path / "ledger"), "--eval-seqs", "4",
           *[a for a in TINY_MODEL if a not in ("--no-compile", "--precision", "fp32")]]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    row = json.loads((out / "correctness_summary.json").read_text())["results"][0]
    assert row["passed"] and row["resume_diff"] == 0.0 and row["noise_floor"] == 0.0
    assert row["resume_diff_global_info"] == 0.0
    assert row["resume_diff_tensor"].startswith(("model.", "opt.")) and row["noise_floor_tensor"]
    assert row["grad_accum_diff_tensor"].startswith("grad.") and 0 <= row["grad_accum_diff"] <= 1e-5


# ----------------------------------------------------------------------------- T9: pytest collection (sec. 3.9)

def test_t9_collection_from_the_root_is_tests_only():
    env = dict(os.environ, WANDB_MODE="offline")  # in case wandb_test.py were imported after all
    res = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=REPO, capture_output=True,
                         text=True, env=env)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    ids = [line for line in res.stdout.splitlines() if "::" in line]
    assert ids and all(line.startswith("tests/") for line in ids)
    assert "gpu_smoke_test" not in res.stdout and "wandb_test" not in res.stdout


# ----------------------------------------------------------------------------- T10: computation unchanged (sec. 2)

@pytest.fixture(scope="module")
def base_module(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:scripts/train.py"], text=True)
    (root / "scripts").mkdir()
    (root / "scripts" / "train_base.py").write_text(src)
    (root / "third_party").mkdir()
    shutil.copy(REPO / "third_party" / "soap.py", root / "third_party" / "soap.py")  # the base checks its hash
    if HAS_KL:
        shutil.copy(REPO / "third_party" / "kl_opt.py", root / "third_party" / "kl_opt.py")
    return load_module(root / "scripts" / "train_base.py", "train_base")


def capture_losses(module, monkeypatch):
    losses = []
    orig = module.GPT.forward

    def forward(self, idx, targets):
        out = orig(self, idx, targets)
        if torch.is_grad_enabled():
            losses.append(out.item())
        return out

    monkeypatch.setattr(module.GPT, "forward", forward)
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


@pytest.mark.parametrize("optimizer, lr", [("adamw", "1e-3"), ("soap", "3e-3"), ("klsoap", "3e-3"), ("muon", "0.02")])
def test_t10_computation_unchanged(data_dir, tmp_path, base_module, monkeypatch, optimizer, lr):
    if optimizer == "klsoap" and not HAS_KL:
        pytest.skip("third_party/kl_opt.py missing")
    if optimizer == "muon" and not HAS_MUON:
        pytest.skip("muon-optimizer not installed")
    monkeypatch.setattr(base_module, "git_commit", lambda: "base")  # the base copy lives outside the repository
    # Muon at --lr 0.02: the base's fixed aux LR 3e-4 equals 0.02 x 0.015 exactly, so the runs must be identical.
    common = argv(data_dir, tmp_path, "--save-final", "--log-every", "1", optimizer=optimizer, lr=lr, steps="5")
    old_losses = capture_losses(base_module, monkeypatch)
    base_module.train(base_module.parse_args(common + ["--run-id", "old"]))
    new_losses = capture_losses(T, monkeypatch)
    T.train(T.parse_args(common + ["--run-id", "new"]))
    assert len(old_losses) == 10 and old_losses == new_losses
    load = lambda r: torch.load(tmp_path / "ckpt" / r / "final.pt", map_location="cpu", weights_only=False)
    a, b = load("old"), load("new")
    assert_same(a["model"], b["model"])
    assert_same(a["optimizer"], b["optimizer"])  # full state and param_groups (LRs included)
    assert (a["step"], a["cursor"], a["tokens_seen"]) == (b["step"], b["cursor"], b["tokens_seen"])
