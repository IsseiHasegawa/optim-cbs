"""Tests for spec 0-3 (specs/exp00/0-3_lr_schedule.md sec. 5): the LR schedule (warmup, constant, linear decay over
the last fraction of the horizon), its validity rules, its record, and the resume argument check.

CPU only, no network, no W&B. T10 (the spec 0-1 and 0-2 tests still pass) is the full `pytest tests` run.
"""
import importlib.util
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "260b27c"  # main before spec 0-3
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-wandb", "--no-compile", "--precision", "fp32"]
# With the tiny model (P = 18,528), B = 4 and L = 16, this OT gives S = round(20.265) = 20 updates.
SMALL_OT = "0.0035"
SMALL_S = 20
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")

# Protocol model (sec. 4.1) and the batch grid, for the horizon values.
P_MAIN, L_MAIN = 33_460_992, 1024
B_GRID = (16, 64, 256, 1024, 4096)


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


def argv(data_dir, tmp, *extra, role="test", ot=SMALL_OT, schedule=("--warmup-steps", "2", "--decay-frac", "0.5",
                                                                     "--final-lr-frac", "0.1")):
    return ["--experiment", "exp02", "--wandb-group", "exp02-t", "--role", role, "--seed", "7", "--seed-role", "test",
            "--horizon-ot", ot, "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4",
            "--micro-batch", "2", "--optimizer", "adamw", "--lr", "1e-3", "--eval-seqs", "4",
            "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir", str(tmp / "ckpt"),
            *TINY_MODEL, *schedule, *extra]


def run(data_dir, tmp, *extra, **kw):
    return T.train(T.parse_args(argv(data_dir, tmp, *extra, **kw)))


@pytest.fixture
def applied(monkeypatch):
    """Per step: the LR of every parameter group when the step's batch is taken, and the groups' base LRs."""
    seen = dict(lrs=[], base=None)
    orig_build, orig_take = T.build_optimizer, T.TokenStream.take

    def build(model, args):
        opt, routing = orig_build(model, args)
        seen["opt"], seen["base"] = opt, [g["lr"] for g in opt.param_groups]
        return opt, routing

    def take(self, n):
        seen["lrs"].append([g["lr"] for g in seen["opt"].param_groups])
        return orig_take(self, n)

    monkeypatch.setattr(T, "build_optimizer", build)
    monkeypatch.setattr(T.TokenStream, "take", take)
    return seen


def test_t1_boundaries():
    for W, S, K, m in [(5, 100, 20, 0.1), (2, SMALL_S, 10, 0.1), (0, 160, 16, 0.1), (3, 40_846, 4_085, 0.0)]:
        f = lambda u: T.lr_multiplier(u, W, S, K, m)
        if W:
            assert f(1) == 1 / W and f(W) == 1.0
        assert f(S - K) == 1.0
        assert f(S) == m  # exactly, not up to rounding
        decay = [f(u) for u in range(S - K, S + 1)]
        assert all(a > b for a, b in zip(decay, decay[1:]))
    # f = 0: the multiplier before this spec, min(1, (step + 1) / W).
    for u in range(1, 30):
        assert T.lr_multiplier(u, 4, 100, 0, None) == min(1.0, u / 4)
        assert T.lr_multiplier(u, 0, None, 0, None) == 1.0


@pytest.mark.parametrize("ot", [1, 8])
def test_t2_same_fraction_same_multiplier(ot):
    f, m = 0.1, 0.1
    horizons = {B: T.horizon_steps(P_MAIN, B, L_MAIN, ot, f) for B in B_GRID}
    k_min = min(K for _, K in horizons.values())
    # Stated bound. With u = round(x S) = x S + a and K = f S + b (|a|, |b| <= 1/2), the decay multiplier
    # m + (1 - m)(S - u)/K differs from the continuous m + (1 - m)(1 - x)/f by (1 - m)|f a + (1 - x) b|/(f K)
    # <= (1 - m)/K, since 1 - x <= f in the decay. Two batch sizes can therefore differ by up to 2 (1 - m)/K_min;
    # the test uses the tighter (1 - m)/K_min of the spec, plus 1e-12 for floating point.
    tol = (1 - m) / k_min + 1e-12
    for x in (0.5, 0.9, 0.95, 1.0):
        values = [T.lr_multiplier(round(Fraction(str(x)) * S), 0, S, K, m) for S, K in horizons.values()]
        assert max(values) - min(values) <= tol, (x, values)
    assert all(T.lr_multiplier(S, 0, S, K, m) == m for S, K in horizons.values())


def test_t3_horizon_values():
    assert [T.horizon_steps(P_MAIN, B, L_MAIN, 1, 0)[0] for B in B_GRID] == [40_846, 10_211, 2_553, 638, 160]
    # The one exact half in the grid (sec. 3.1): 326,767.5 rounds to the even 326,768. Rounding half up gives the
    # same there, so a constructed half tells the two apart: 20 * 1 / 8 = 2.5 -> 2 (half to even), not 3.
    assert T.horizon_steps(P_MAIN, 16, L_MAIN, 8, 0)[0] == 326_768
    assert T.horizon_steps(1, 8, 1, 1, 0)[0] == 2
    assert T.horizon_steps(3, 8, 1, 1, 0)[0] == 8  # 7.5 -> 8
    assert T.horizon_steps(P_MAIN, 4096, L_MAIN, 1, 0.1) == (160, 16)
    assert T.horizon_steps(P_MAIN, 4096, L_MAIN, 0, 0) == (None, 0)


@pytest.mark.parametrize("schedule, ot, extra", [
    (("--decay-frac", "-0.1"), SMALL_OT, ()),
    (("--decay-frac", "1.0", "--final-lr-frac", "0.1"), SMALL_OT, ()),
    (("--decay-frac", "0.5"), SMALL_OT, ()),                                # f > 0 without m
    (("--decay-frac", "0.5", "--final-lr-frac", "1.5"), SMALL_OT, ()),
    (("--decay-frac", "0.5", "--final-lr-frac", "-0.1"), SMALL_OT, ()),
    (("--final-lr-frac", "0.5"), SMALL_OT, ()),                             # m with f = 0
    (("--decay-frac", "0.5", "--final-lr-frac", "0.1"), "0", ("--max-steps", "4")),  # OT = 0 allows f = 0 only
    ((), "0", ()),                                                          # OT = 0 needs --max-steps
])
def test_t4_rejected_by_parse_args(data_dir, tmp_path, schedule, ot, extra):
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, *extra, ot=ot, schedule=schedule))


@pytest.fixture
def take_calls(monkeypatch):
    calls = []
    orig = T.TokenStream.take

    def take(self, n):
        calls.append(n)
        return orig(self, n)

    monkeypatch.setattr(T.TokenStream, "take", take)
    return calls


@pytest.mark.usefixtures("preflight_passes")  # roles tune/confirm/probe on the Mac CPU (spec 0-7 sec. 6a-2)
@pytest.mark.parametrize("extra, role, match", [
    (("--warmup-steps", "15"), "test", "exceed the horizon"),               # W + K = 15 + 10 > S = 20
    (("--max-steps", str(SMALL_S + 1)), "test", "past the horizon"),
    (("--max-steps", "10"), "tune", "pilot and test only"),
    (("--max-steps", "10"), "confirm", "pilot and test only"),
    (("--max-steps", "10"), "probe", "pilot and test only"),
])
def test_t4_rejected_before_first_step(data_dir, tmp_path, take_calls, extra, role, match):
    args = T.parse_args(argv(data_dir, tmp_path, *extra, "--run-id", "r", role=role))
    with pytest.raises(RuntimeError, match=match):
        T.train(args)
    assert take_calls == []
    assert not (tmp_path / "ledger" / "r.json").exists()


@pytest.mark.usefixtures("preflight_passes")  # roles pilot/tune on the Mac CPU (spec 0-7 sec. 6a-2)
def test_t4_accepted(data_dir, tmp_path):
    pilot = run(data_dir, tmp_path, "--max-steps", "10", "--run-id", "pilot", role="pilot")
    assert pilot["status"] == "complete" and pilot["throughput"]["steps_done"] == 10
    full = run(data_dir, tmp_path, "--run-id", "tune", role="tune")  # --max-steps omitted: S
    assert full["status"] == "complete" and full["throughput"]["steps_done"] == SMALL_S
    edge = run(data_dir, tmp_path, "--warmup-steps", "10", "--run-id", "edge")  # W + K = S
    assert edge["status"] == "complete"


def test_t5_resume_continuity(data_dir, tmp_path, applied):
    run(data_dir, tmp_path, "--max-steps", "10", "--save-final", "--run-id", "part")
    part = list(applied["lrs"])
    applied["lrs"].clear()
    run(data_dir, tmp_path, "--resume", str(tmp_path / "ckpt" / "part" / "final.pt"), "--run-id", "resumed")
    resumed = list(applied["lrs"])
    applied["lrs"].clear()
    run(data_dir, tmp_path, "--run-id", "full")
    assert len(part) == 10 and len(resumed) == 10
    assert part + resumed == applied["lrs"]
    expected = [1e-3 * T.lr_multiplier(u, 2, SMALL_S, 10, 0.1) for u in range(1, SMALL_S + 1)]
    assert [lrs[0] for lrs in applied["lrs"]] == expected


@pytest.fixture
def checkpoint(data_dir, tmp_path):
    run(data_dir, tmp_path, "--max-steps", "4", "--save-final", "--run-id", "base")
    return tmp_path / "ckpt" / "base" / "final.pt"


@pytest.mark.parametrize("change, name", [
    (("--warmup-steps", "2", "--decay-frac", "0.4", "--final-lr-frac", "0.1"), "decay_frac"),
    (("--warmup-steps", "3", "--decay-frac", "0.5", "--final-lr-frac", "0.1"), "warmup_steps"),
    (("--warmup-steps", "2", "--decay-frac", "0.5", "--final-lr-frac", "0.2"), "final_lr_frac"),
])
def test_t6_resume_schedule_mismatch(data_dir, tmp_path, checkpoint, take_calls, change, name):
    args = T.parse_args(argv(data_dir, tmp_path, "--resume", str(checkpoint), "--run-id", "r", schedule=change))
    with pytest.raises(RuntimeError, match=rf"arguments differ from the checkpoint: {name} ") as err:
        T.train(args)
    assert str(err.value).count("(checkpoint ") == 1  # only the changed argument is named
    assert take_calls == []
    assert not (tmp_path / "ledger" / "r.json").exists()


@pytest.mark.parametrize("change, name", [
    (("--global-batch", "8"), "global_batch"),
    (("--lr", "2e-3"), "lr"),
])
def test_t6_resume_other_mismatch(data_dir, tmp_path, checkpoint, take_calls, change, name):
    args = T.parse_args(argv(data_dir, tmp_path, "--resume", str(checkpoint), "--run-id", "r", *change))
    with pytest.raises(RuntimeError, match=rf"arguments differ from the checkpoint: {name} ") as err:
        T.train(args)
    assert str(err.value).count("(checkpoint ") == 1  # only the changed argument is named
    assert take_calls == []


def test_t6_resume_allow_list(data_dir, tmp_path, checkpoint):
    record = run(data_dir, tmp_path, "--resume", str(checkpoint), "--run-id", "r", "--cap-gpu-hours", "2",
                 "--max-steps", "12")
    assert record["status"] == "complete" and record["throughput"]["steps_done"] == 12


def test_t6_checkpoint_before_spec(data_dir, tmp_path):
    no_decay = ("--warmup-steps", "2")
    run(data_dir, tmp_path, "--max-steps", "4", "--save-final", "--run-id", "old", schedule=no_decay)
    ckpt = torch.load(tmp_path / "ckpt" / "old" / "final.pt", map_location="cpu", weights_only=False)
    del ckpt["args"]["decay_frac"], ckpt["args"]["final_lr_frac"]
    old = tmp_path / "old_format.pt"
    torch.save(ckpt, old)
    record = run(data_dir, tmp_path, "--resume", str(old), "--max-steps", "6", "--run-id", "r", schedule=no_decay)
    assert record["status"] == "complete" and record["throughput"]["steps_done"] == 6
    # The missing value is read as f = 0, so a run with decay does not match it.
    with pytest.raises(RuntimeError, match="decay_frac"):
        run(data_dir, tmp_path, "--resume", str(old), "--run-id", "r2")


def test_t7_ledger(data_dir, tmp_path):
    record = run(data_dir, tmp_path, "--max-steps", "1", "--run-id", "a")
    block = dict(shape="warmup_constant_linear_decay", warmup_steps=2, decay_frac=0.5, final_lr_frac=0.1,
                 horizon_steps=SMALL_S, decay_steps=10, horizon_tokens=SMALL_S * 4 * SEQ_LEN)
    assert record["lr_schedule"] == block
    assert record["lr_schedule_hash"] == T.sha256_json(block)
    on_disk = json.loads((tmp_path / "ledger" / "a.json").read_text())
    assert on_disk["lr_schedule"] == block and on_disk["lr_schedule_hash"] == record["lr_schedule_hash"]
    assert record["planned_tokens"] == 1 * 4 * SEQ_LEN
    other = run(data_dir, tmp_path, "--max-steps", "1", "--run-id", "b",
                schedule=("--warmup-steps", "2", "--decay-frac", "0.4", "--final-lr-frac", "0.1"))
    assert other["lr_schedule_hash"] != record["lr_schedule_hash"]


@pytest.fixture(scope="module")
def base_module(tmp_path_factory):
    src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:scripts/train.py"], text=True)
    path = tmp_path_factory.mktemp("base") / "scripts" / "train_base.py"
    path.parent.mkdir()
    path.write_text(src)
    return load_module(path, "train_base")


def capture_train_losses(module, monkeypatch):
    losses = []
    orig = module.GPT.forward

    def forward(self, idx, targets):
        out = orig(self, idx, targets)
        if torch.is_grad_enabled():
            losses.append(out.item())
        return out

    monkeypatch.setattr(module.GPT, "forward", forward)
    return losses


def test_t8_unchanged_without_decay(data_dir, tmp_path, base_module, monkeypatch):
    # The base copy lives outside the repository, so its git_commit() is None, which its ledger check refuses.
    monkeypatch.setattr(base_module, "git_commit", lambda: "base")
    common = argv(data_dir, tmp_path, "--max-steps", "5", "--eval-every", "2", "--save-final", ot="1",
                  schedule=("--warmup-steps", "2"))
    old_losses = capture_train_losses(base_module, monkeypatch)
    old = base_module.train(base_module.parse_args(common + ["--run-id", "old"]))
    new_losses = capture_train_losses(T, monkeypatch)
    new = T.train(T.parse_args(common + ["--run-id", "new"]))
    assert len(old_losses) == len(new_losses) == 5 * 2
    assert old_losses == new_losses
    for key in ("first_train_loss", "final_train_loss", "final_val_loss", "steps_done", "tokens_seen"):
        assert old["throughput"][key] == new["throughput"][key]
    a = torch.load(tmp_path / "ckpt" / "old" / "final.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "ckpt" / "new" / "final.pt", map_location="cpu", weights_only=False)
    assert set(a) == set(b)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        assert all(torch.equal(sa[i][k], sb[i][k]) for k in sa[i])
    assert [g["lr"] for g in a["optimizer"]["param_groups"]] == [g["lr"] for g in b["optimizer"]["param_groups"]]


def test_t9_one_multiplier_for_every_group(data_dir, tmp_path, applied):
    # Muon's two groups have different base LRs; muon-optimizer 0.1.0 (f98f1ca) is in the Mac .venv since 2026-10-12.
    optimizer = "muon" if importlib.util.find_spec("muon") else "adamw"
    args = argv(data_dir, tmp_path, "--run-id", "g")
    args[args.index("--optimizer") + 1] = optimizer
    T.train(T.parse_args(args))
    assert len(applied["base"]) == 2 and len(applied["lrs"]) == SMALL_S
    for u, lrs in enumerate(applied["lrs"], start=1):
        mult = T.lr_multiplier(u, 2, SMALL_S, 10, 0.1)
        assert lrs == [base * mult for base in applied["base"]]


@pytest.mark.usefixtures("preflight_passes")  # role pilot on the Mac CPU (spec 0-7 sec. 6a-2)
def test_t11_truncation_record(data_dir, tmp_path):
    pilot = run(data_dir, tmp_path, "--max-steps", "7", "--run-id", "p", role="pilot")
    assert pilot["horizon_steps"] == SMALL_S
    assert pilot["truncated"] is True
    assert pilot["horizon_fraction_reached"] == 7 / SMALL_S
    full = run(data_dir, tmp_path, "--run-id", "f", role="pilot")
    assert full["truncated"] is False and full["horizon_fraction_reached"] == 1.0
    on_disk = json.loads((tmp_path / "ledger" / "p.json").read_text())
    assert on_disk["truncated"] is True and on_disk["horizon_fraction_reached"] == 7 / SMALL_S
