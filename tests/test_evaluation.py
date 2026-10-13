"""Tests for spec 0-5 (specs/exp00/0-5_evaluation.md sec. 4): evaluation at token points, final full-dev fp32
evaluation, the test-split rule, the eval curve file and the offline evaluator.

CPU only, no network. W&B is replaced by a stand-in module. T9 (the spec 0-1 to 0-4 tests still pass) is the full
`pytest tests` run.
"""
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SEQ_LEN = 16
N_TRAIN_SEQ, N_DEV_SEQ, N_TEST_SEQ = 200, 20, 12
TINY = dict(vocab=256, d_model=32, n_layer=1, n_head=2, d_ff=64)
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")
# With the tiny model (P = 18,528), B = 4 and L = 16: OT 0.0035 gives S = 20 and OT 0.1729 gives S = 1001.
OT_S20, OT_S1001 = "0.0035", "0.1729"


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


def write_data(path, test=True):
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, N_DEV_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    if test:
        rng.integers(0, 32, N_TEST_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "test.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return write_data(tmp_path_factory.mktemp("data"))


def argv(data_dir, tmp, *extra, role="test", seed_role="test", ot="0", steps="6", lr="1e-3", wandb=False):
    a = ["--experiment", "exp02", "--wandb-group", "exp02-t", "--role", role, "--seed", "7", "--seed-role", seed_role,
         "--horizon-ot", ot, "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4",
         "--micro-batch", "2", "--optimizer", "adamw", "--lr", lr, "--eval-seqs", "4", "--warmup-steps", "2",
         "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir", str(tmp / "ckpt"),
         *TINY_MODEL, *extra]
    if steps is not None:
        a += ["--max-steps", steps]
    return a if wandb else a + ["--no-wandb"]


def run(data_dir, tmp, *extra, **kw):
    return T.train(T.parse_args(argv(data_dir, tmp, *extra, **kw)))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def strict_json(text):
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")
    return json.loads(text, parse_constant=reject)


def curve(tmp, run_id):
    return [strict_json(line) for line in (tmp / "ckpt" / run_id / "eval_curve.jsonl").read_text().splitlines()]


def expected_points(S, D):
    """{step: [k...]} computed directly: point k goes to the first step s with D s >= k S."""
    points = {}
    for k in range(1, D + 1):
        points.setdefault(next(s for s in range(1, S + 1) if D * s >= k * S), []).append(k)
    return points


def direct_loss(ckpt_path, data_path, n_seq, micro_batch=2):
    """Mean loss over the first n_seq sequences, computed here in fp32 from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = T.GPT(TINY["vocab"], TINY["d_model"], TINY["n_layer"], TINY["n_head"], TINY["d_ff"], SEQ_LEN)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokens = np.fromfile(data_path, dtype=np.uint16)
    total = 0.0
    with torch.no_grad():
        for start in range(0, n_seq, micro_batch):
            idx = range(start, min(start + micro_batch, n_seq))
            rows = torch.from_numpy(np.stack([tokens[i * SEQ_LEN:i * SEQ_LEN + SEQ_LEN + 1] for i in idx])
                                    .astype(np.int64))
            total += model(rows[:, :-1], rows[:, 1:]).item() * len(idx)
    return total / n_seq


class FakeRun:
    def __init__(self, **kwargs):
        self.init_kwargs, self.logs, self.saves, self.events = kwargs, [], [], []
        self.summary, self.url = {}, "fake://run"

    def log(self, data, step=None):
        self.logs.append((step, dict(data)))
        self.events.append("log")

    def save(self, path, base_path=None, policy=None):
        self.saves.append(dict(path=path, base_path=base_path, policy=policy))
        self.events.append("save")

    def finish(self, exit_code=None):
        self.events.append("finish")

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


# ----------------------------------------------------------------------------- T1: evaluation points

@pytest.mark.parametrize("ot, S, D, steps", [(OT_S20, 20, 200, None), (OT_S20, 20, 50, None),
                                             (OT_S1001, 1001, 200, "23")])
def test_t1_eval_points(data_dir, tmp_path, fake_wandb, ot, S, D, steps):
    record = run(data_dir, tmp_path, "--eval-divisions", str(D), "--log-every", "1000", "--run-id", "p", ot=ot,
                 steps=steps, wandb=True)
    assert record["horizon_steps"] == S
    last = record["throughput"]["steps_done"]
    want = {s: ks for s, ks in expected_points(S, D).items() if s <= last}
    assert want == {s: ks for s, ks in T.token_points(S * 64, 64, D).items() if s <= last}  # the shared helper
    points = [line for line in curve(tmp_path, "p") if line["kind"] == "point"]
    assert [line["step"] for line in points] == sorted(want)
    logged = fake_wandb.runs[0].by_step()
    for line in points:
        s = line["step"]
        assert line["tokens"] == s * 4 * SEQ_LEN
        assert (line["k_first"], line["k_last"]) == (want[s][0], want[s][-1])
        assert line["eval_seqs"] == 4 and line["eval_precision"] == "fp32" and line["eval_seconds"] >= 0
        got = logged[s]
        assert got["val/loss"] == line["val/loss"] and got["tokens"] == line["tokens"]
        assert (got["k_first"], got["k_last"], got["eval_seqs"], got["eval_precision"]) == (
            want[s][0], want[s][-1], 4, "fp32")
    evaluated = {s for s, d in logged.items() if "val/loss" in d}
    assert evaluated == set(want) | {last}  # plus the final subset value when the last step is not a point


def test_t1_eval_every_ignored_with_ot(data_dir, tmp_path, capsys):
    # S = 1001: points at steps 6 and 11 only, so evaluations every 2 steps would show.
    record = run(data_dir, tmp_path, "--eval-every", "2", "--run-id", "i", ot=OT_S1001, steps="12")
    assert record["eval_every_ignored"] is True
    assert "--eval-every is ignored" in capsys.readouterr().err
    assert [(line["kind"], line["step"]) for line in curve(tmp_path, "i")][:-2] == [("point", 6), ("point", 11)]
    plain = run(data_dir, tmp_path, "--eval-every", "2", "--run-id", "e")  # OT = 0: --eval-every as before
    assert plain["eval_every_ignored"] is False
    assert [line["step"] for line in curve(tmp_path, "e") if line["kind"] == "every"] == [2, 4]
    assert run(data_dir, tmp_path, "--run-id", "n", ot=OT_S20, steps="2")["eval_every_ignored"] is False
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, "--eval-divisions", "0"))


# ----------------------------------------------------------------------------- T2: no effect on training

def capture_losses(monkeypatch):
    """Loss of every training forward pass; also checks that training always runs in train mode."""
    losses = []
    orig = T.GPT.forward

    def forward(self, idx, targets):
        out = orig(self, idx, targets)
        if torch.is_grad_enabled():
            assert self.training, "an evaluation left the model in eval mode"
            losses.append(out.item())
        return out

    monkeypatch.setattr(T.GPT, "forward", forward)
    return losses


def assert_same(a, b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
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


@pytest.mark.parametrize("ot, without, with_", [
    ("0", ("--eval-every", "0"), ("--eval-every", "1")),                     # OT = 0: no evaluation vs every step
    (OT_S20, ("--eval-divisions", "1"), ("--eval-divisions", "200")),        # one point vs every step
    ("0", ("--eval-every", "1", "--eval-precision", "fp32"), ("--eval-every", "1", "--eval-precision", "bf16")),
])
def test_t2_no_effect_on_training(data_dir, tmp_path, monkeypatch, ot, without, with_):
    results = []
    for name, extra in (("a", without), ("b", with_)):
        losses = capture_losses(monkeypatch)
        run(data_dir, tmp_path, *extra, "--save-final", "--run-id", name, ot=ot, steps="6")
        ckpt = torch.load(tmp_path / "ckpt" / name / "final.pt", map_location="cpu", weights_only=False)
        results.append((list(losses), {k: ckpt[k] for k in ("model", "optimizer", "step", "cursor", "tokens_seen",
                                                             "rng")}))
    a, b = curve(tmp_path, "a"), curve(tmp_path, "b")
    assert len(b) > len(a) or {x["eval_precision"] for x in a} != {x["eval_precision"] for x in b}  # it did differ
    assert results[0][0] == results[1][0]
    assert_same(results[0][1], results[1][1])


# ----------------------------------------------------------------------------- T3: precision

@pytest.fixture
def eval_flags(monkeypatch):
    """TF32 and autocast settings seen inside every evaluation forward pass."""
    seen = []
    orig = T.GPT.forward

    def forward(self, idx, targets):
        if not torch.is_grad_enabled():
            seen.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                         torch.is_autocast_enabled("cpu")))
        return orig(self, idx, targets)

    monkeypatch.setattr(T.GPT, "forward", forward)
    return seen


def test_t3_fp32_matches_direct_and_restores_tf32(data_dir, tmp_path, eval_flags):
    record = run(data_dir, tmp_path, "--eval-precision", "fp32", "--save-final", "--run-id", "f")
    during = list(eval_flags)  # before direct_loss, whose own forward passes would be recorded too
    direct = direct_loss(tmp_path / "ckpt" / "f" / "final.pt", data_dir / "dev.bin", 4)
    assert rel(record["throughput"]["final_val_loss"], direct) <= 1e-6
    assert during and all(flags == (False, False, False) for flags in during)
    # train() turns TF32 on for a non-deterministic run; the fp32 evaluations turned it off and back on.
    assert torch.backends.cuda.matmul.allow_tf32 is True and torch.backends.cudnn.allow_tf32 is True
    assert {line["eval_precision"] for line in curve(tmp_path, "f") if line["kind"] == "final_subset"} == {"fp32"}


def test_t3_bf16_differs(data_dir, tmp_path, eval_flags):
    record = run(data_dir, tmp_path, "--eval-precision", "bf16", "--save-final", "--run-id", "b")
    direct = direct_loss(tmp_path / "ckpt" / "b" / "final.pt", data_dir / "dev.bin", 4)
    value = record["throughput"]["final_val_loss"]
    assert value != direct and rel(value, direct) < 0.05
    subset = [flags for flags in eval_flags[:2]]  # the final subset evaluation (two micro-batches of 2)
    assert all(flags == (True, True, True) for flags in subset)  # autocast on, TF32 left as it was
    lines = curve(tmp_path, "b")
    assert [line["eval_precision"] for line in lines] == ["bf16", "fp32"]  # final subset, then full dev in fp32


def test_t3_default_follows_training_precision(data_dir, tmp_path):
    assert T.parse_args(argv(data_dir, tmp_path)).eval_precision == "fp32"
    a = argv(data_dir, tmp_path)
    a[a.index("--precision") + 1] = "bf16"
    assert T.parse_args(a).eval_precision == "bf16"


# ----------------------------------------------------------------------------- T4: final evaluation

def test_t4_final_full_dev(data_dir, tmp_path):
    record = run(data_dir, tmp_path, "--save-final", "--run-id", "c")
    assert record["status"] == "complete"
    direct = direct_loss(tmp_path / "ckpt" / "c" / "final.pt", data_dir / "dev.bin", N_DEV_SEQ)
    assert rel(record["final_val_loss_full_fp32"], direct) <= 1e-6
    assert record["final_eval_seconds"] >= 0 and record["final_eval_error"] is None
    assert record["final_test_loss_full_fp32"] is None
    assert record["peak_vram_before_final_eval_gb"] is None and record["peak_vram_after_final_eval_gb"] is None  # CPU
    final = [line for line in curve(tmp_path, "c") if line["kind"] == "final_dev_full_fp32"]
    assert len(final) == 1 and final[0]["eval_seqs"] == N_DEV_SEQ and final[0]["val/loss"] == record[
        "final_val_loss_full_fp32"]
    # final_val_loss keeps its name and meaning: the subset value at the last step.
    assert rel(record["throughput"]["final_val_loss"],
               direct_loss(tmp_path / "ckpt" / "c" / "final.pt", data_dir / "dev.bin", 4)) <= 1e-6


def test_t4_no_full_dev_unless_complete(data_dir, tmp_path):
    diverged = run(data_dir, tmp_path, "--run-id", "d", lr="1e6", steps="20")
    assert diverged["status"] == "diverged" and diverged["final_val_loss_full_fp32"] is None
    capped = run(data_dir, tmp_path, "--cap-gpu-hours", "1e-12", "--run-id", "s")
    assert capped["status"] == "stopped_cap" and capped["final_val_loss_full_fp32"] is None
    for run_id in ("d", "s"):
        assert not any(line["kind"].startswith("final_dev") for line in curve(tmp_path, run_id))


def test_t4_final_eval_failure_keeps_complete(data_dir, tmp_path, monkeypatch):
    orig = T.evaluate

    def evaluate(model, data, n_seq, *a, **k):
        if n_seq == N_DEV_SEQ:
            raise ValueError("out of memory in the final evaluation")
        return orig(model, data, n_seq, *a, **k)

    monkeypatch.setattr(T, "evaluate", evaluate)
    record = run(data_dir, tmp_path, "--save-final", "--run-id", "x")
    assert record["status"] == "complete"
    assert record["final_eval_error"] == repr(ValueError("out of memory in the final evaluation"))
    assert record["final_val_loss_full_fp32"] is None
    assert (tmp_path / "ckpt" / "x" / "final.pt").exists()  # saved before the final evaluation
    on_disk = strict_json((tmp_path / "ledger" / "x.json").read_text())
    assert on_disk["status"] == "complete" and on_disk["final_eval_error"] == record["final_eval_error"]


def test_t4_sigterm_in_final_eval_fails_the_run(data_dir, tmp_path, monkeypatch):
    orig = T.evaluate

    def evaluate(model, data, n_seq, *a, **k):
        if n_seq == N_DEV_SEQ:
            raise T.Terminated("SIGTERM (Slurm time limit or scancel)")
        return orig(model, data, n_seq, *a, **k)

    monkeypatch.setattr(T, "evaluate", evaluate)
    with pytest.raises(T.Terminated):
        run(data_dir, tmp_path, "--save-final", "--run-id", "t")
    assert strict_json((tmp_path / "ledger" / "t.json").read_text())["status"] == "failed"
    assert (tmp_path / "ckpt" / "t" / "final.pt").exists()  # the checkpoint came before the final evaluation


# ----------------------------------------------------------------------------- T5: test split

@pytest.mark.parametrize("role, seed_role", [("confirm", "development"), ("tune", "confirmation"),
                                             ("test", "test"), ("pilot", "confirmation")])
def test_t5_test_split_refused(data_dir, tmp_path, role, seed_role):
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, "--eval-test-at-end", role=role, seed_role=seed_role))


@pytest.mark.usefixtures("preflight_passes")  # role confirm on the Mac CPU (spec 0-7 sec. 6a-2)
def test_t5_test_split_on_confirmation(data_dir, tmp_path):
    # role confirm runs the whole horizon (spec 0-3), so S = 20 here.
    record = run(data_dir, tmp_path, "--eval-test-at-end", "--save-final", "--run-id", "c", role="confirm",
                 seed_role="confirmation", ot=OT_S20, steps=None)
    assert record["status"] == "complete"
    direct = direct_loss(tmp_path / "ckpt" / "c" / "final.pt", data_dir / "test.bin", N_TEST_SEQ)
    assert rel(record["final_test_loss_full_fp32"], direct) <= 1e-6
    lines = curve(tmp_path, "c")
    assert [line["kind"] for line in lines[-2:]] == ["final_dev_full_fp32", "final_test_full_fp32"]
    assert lines[-1]["test/loss"] == record["final_test_loss_full_fp32"] and lines[-1]["eval_seqs"] == N_TEST_SEQ


@pytest.mark.usefixtures("preflight_passes")  # role confirm on the Mac CPU (spec 0-7 sec. 6a-2)
def test_t5_missing_test_file_refused_before_training(tmp_path):
    data = write_data(tmp_path / "data", test=False)
    with pytest.raises(RuntimeError, match="test.bin"):
        run(data, tmp_path, "--eval-test-at-end", "--run-id", "m", role="confirm", seed_role="confirmation",
            ot=OT_S20, steps=None)
    assert not (tmp_path / "ledger" / "m.json").exists()


# ----------------------------------------------------------------------------- T6: eval curve file

def test_t6_eval_curve_file(data_dir, tmp_path, fake_wandb):
    record = run(data_dir, tmp_path, "--eval-every", "2", "--run-id", "e", wandb=True)
    lines = curve(tmp_path, "e")
    assert [(line["kind"], line["step"]) for line in lines] == [("every", 2), ("every", 4), ("final_subset", 6),
                                                                ("final_dev_full_fp32", 6)]
    assert all(line["nonfinite_fields"] == [] for line in lines)
    assert lines[2]["val/loss"] == record["throughput"]["final_val_loss"]
    path = tmp_path / "ckpt" / "e" / "eval_curve.jsonl"
    fake = fake_wandb.runs[0]
    assert dict(path=str(path), base_path=str(path.parent), policy="now") in fake.saves
    assert fake.events[-1] == "finish"
    assert fake.summary["final_val_loss_full_fp32"] == record["final_val_loss_full_fp32"]


def test_t6_last_point_reused(data_dir, tmp_path):
    # A full-horizon run's last step is the point k = D, whose value is final_val_loss: no second subset evaluation.
    record = run(data_dir, tmp_path, "--eval-divisions", "50", "--run-id", "r", ot=OT_S20, steps=None)
    lines = curve(tmp_path, "r")
    assert "final_subset" not in [line["kind"] for line in lines]
    last_point = [line for line in lines if line["kind"] == "point"][-1]
    assert last_point["step"] == 20 and last_point["k_last"] == 50
    assert last_point["val/loss"] == record["throughput"]["final_val_loss"]


def test_t6_diverged_line_is_strict(data_dir, tmp_path):
    run(data_dir, tmp_path, "--run-id", "d", lr="1e6", steps="20")
    final = [line for line in curve(tmp_path, "d") if line["kind"] == "final_subset"]
    assert len(final) == 1 and final[0]["val/loss"] is None and final[0]["nonfinite_fields"] == ["val/loss"]


# ----------------------------------------------------------------------------- T7: truncated run

@pytest.mark.usefixtures("preflight_passes")  # role pilot on the Mac CPU (spec 0-7 sec. 6a-2)
def test_t7_truncated_pilot(data_dir, tmp_path):
    record = run(data_dir, tmp_path, "--run-id", "t", role="pilot", ot=OT_S1001, steps="23")
    assert record["status"] == "complete" and record["truncated"] is True
    lines = curve(tmp_path, "t")
    assert [line["step"] for line in lines if line["kind"] == "point"] == [6, 11, 16, 21]
    assert [(line["kind"], line["step"]) for line in lines[-2:]] == [("final_subset", 23), ("final_dev_full_fp32", 23)]
    assert record["final_val_loss_full_fp32"] is not None


# ----------------------------------------------------------------------------- T8: offline evaluator

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_t8_offline_evaluator(data_dir, tmp_path):
    record = run(data_dir, tmp_path, "--save-final", "--run-id", "o")
    ckpt = tmp_path / "ckpt" / "o" / "final.pt"
    before = sha256(ckpt)
    out = tmp_path / "offline.jsonl"
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "eval_checkpoint.py"), str(ckpt), "--sizes", "4",
                          "all", "--precisions", "fp32", "bf16", "--out", str(out), "--no-wandb"],
                         capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr[-3000:]
    rows = {(r["size"], r["precision"]): r for r in map(strict_json, out.read_text().splitlines())}
    assert len(rows) == 4
    assert rows[("4", "fp32")]["loss"] == record["throughput"]["final_val_loss"]  # in-run subset, same precision
    assert rows[("all", "fp32")]["loss"] == record["final_val_loss_full_fp32"]
    assert rows[("all", "fp32")]["eval_seqs"] == N_DEV_SEQ
    assert rows[("4", "bf16")]["loss"] != rows[("4", "fp32")]["loss"]
    for r in rows.values():
        assert (r["run_id"], r["step"], r["tokens"], r["compile"]) == ("o", 6, 6 * 4 * SEQ_LEN, False)
        assert r["seconds"] >= 0 and r["peak_vram_gb"] is None
    assert sha256(ckpt) == before  # the checkpoint is only read


def test_t8_offline_evaluator_wandb(data_dir, tmp_path, fake_wandb):
    run(data_dir, tmp_path, "--save-final", "--run-id", "w")
    E = load_module(REPO / "scripts" / "eval_checkpoint.py", "eval_checkpoint")
    rows = E.main([str(tmp_path / "ckpt" / "w" / "final.pt"), "--sizes", "4", "--precisions", "fp32",
                   "--out", str(tmp_path / "o.jsonl"), "--wandb-group", "exp02-pilot-eval"])
    fake = fake_wandb.runs[0]
    assert fake.init_kwargs["group"] == "exp02-pilot-eval" and fake.init_kwargs["job_type"] == "eval"
    assert fake.logs[0][1]["evaluations"][2] == [list(r.values()) for r in rows]
    with pytest.raises(SystemExit):  # a W&B group is required unless --no-wandb
        E.parse_args([str(tmp_path / "ckpt" / "w" / "final.pt"), "--out", str(tmp_path / "o.jsonl")])
