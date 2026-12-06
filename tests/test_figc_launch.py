"""Spec 16-1 sec. 8 (exp03 TODO14, Figure C) items 1-11: the formulas of scripts/track3_figc_common.py and the
substitutions, checks and records of scripts/track3_figc_launch.py. CPU only, no GPU, no network, nothing outside
tmp_path is written. The copies are not run whole (the GPU check is spec 16-2's); the stage-3 copy's own loop is run at
the reduced size of tests/test_sweep37_adapt.py, with and without the substitutions, as the shards and models of
tests/test_sweep37.py and tests/test_muonh_s3.py are used here."""
import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.optim import AdamW

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep37 as T37  # noqa: E402
import test_sweep37_adapt as TA  # noqa: E402
from test_sweep37 import sparse_data  # noqa: E402,F401 - the fixture
from test_sweep37_adapt import scaled  # noqa: E402,F401 - the fixture
import track3_figc_common as F  # noqa: E402
import track3_figc_launch as L  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_ledger as SL3  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402

ADAPT = REPO / "scripts" / "track3_sweep37_adapt.py"
# The stage-3 copy as ref_set_hparams below was written from it (main b1025de, unchanged since 8f5f0fa)
ADAPT_SHA = "c189efa26b051ce6e9733c2e33c5d5fb0c01247d5de5a86d82568f3546d47b87"
ENV_OK = {"WORLD_SIZE": "1"}
LEVEL, MULT = "0975", "1414"


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


# ----------------------------------------------------------------------------- run files

def plan_json(tmp):
    path = tmp / "figc_plan.json"
    if not path.exists():
        path.write_text(json.dumps({"theta_muonh_up": "0.123456789", "t0": "0.18"}))
    return str(path)


def run_dict(tmp, cond, purpose="production", check=None, **change):
    """A run file's object that passes sec. 3, for cond; run_dir is a new folder under tmp."""
    run_dir = tmp / f"run_{cond}_{len(list(tmp.glob('run_*')))}"
    run_dir.mkdir()
    T = 26_214_400
    d = dict(schema="figc-run/1", purpose=purpose, run_id=None, cond=cond, level=LEVEL, mult=MULT, seed=1, tokens=T,
             steps=150, batch_tokens=None, plan_path=None, plan_key=None, replay_points=None, start_shard=0,
             run_dir=str(run_dir), check=check)
    if cond == "adapt":
        d.update(steps=None, plan_path=plan_json(tmp), plan_key="theta_muonh_up")
    elif cond == "ramp":
        d.update(plan_path=plan_json(tmp), plan_key="t0")
    elif cond == "replay":
        d.update(replay_points="0:131072,13107200:262144")  # 100 steps of 1/4x, 50 of 1/2x
    elif cond in F.STAGE2_BATCH:
        d.update(batch_tokens=F.STAGE2_BATCH[cond])
    if purpose == "check" and check is None:
        d["check"] = dict(stop_at=None, state_hash=False, save_at=[], patches_off=[], deterministic=False)
    d.update(change)
    return d


def write_run(tmp, d, name=None):
    path = tmp / (name or f"{Path(d['run_dir']).name}.json")
    path.write_text(json.dumps(d))
    return path


def load(tmp, cond, **kw):
    return F.load_run(write_run(tmp, run_dict(tmp, cond, **kw)))


# ----------------------------------------------------------------------------- 0. the files and the imports

def test_constants_are_the_copys():
    assert (F.UNIT, F.B_LO_MIN, F.B_HI_MAX, F.T_UNIT, F.T_MAX) == (S3.MB_TOKENS, S3.B_MIN, S3.B_MAX, S3.T_UNIT,
                                                                   S3.T_MAX)
    assert F.SHARD_B == S3.B_MAX and F.FIRST_RESERVED == C.EXPECTED_TRAIN_SHARDS - C.RESERVED_SHARDS
    assert F.COPIES == {3: "scripts/track3_sweep37_adapt.py", 2: "scripts/track3_sweep37_tuned.py"}
    assert set(F.CONDS) == {"adapt", "ramp", "bbar", "replay", "q", "x1", "big2", "big4"}


def test_importing_and_steps_1_to_5_load_no_torch(tmp_path):
    """Sec. 0 and 6-1: the modules import without torch, and steps 1 to 5 (the run file, the environment, the record)
    do not load it either."""
    path = write_run(tmp_path, run_dict(tmp_path, "bbar"))
    code = ("import sys; sys.path.insert(0, 'scripts'); import track3_figc_launch as L; "
            "a = 'torch' in sys.modules; "
            f"st = L.prepare(['--run-file', {str(path)!r}], {{'WORLD_SIZE': '1'}}); "
            "print(a, 'torch' in sys.modules, st.record['status'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[-1] == "False False running"


# ----------------------------------------------------------------------------- 1. the two values of b-bar (4-1)

# (T, S_A): n_hi = 0 with b-bar 1/4x, n_hi = S_A - 1, n_hi = 0 with b-bar 1x and 1/2x, and others
BBAR_CASES = [(13_107_200, 100), (13_107_200, 67), (1_703_936_000, 3250), (91_750_400, 350), (26_214_400, 150),
              (1_703_936_000, 3333), (5_439_488_000, 4123), (5_439_488_000, 2594)]


@pytest.mark.parametrize("T, S_A", BBAR_CASES)
def test_1_two_values(T, S_A):
    b = F.bbar(T, S_A)
    seq = F.bbar_batches(b)
    assert len(seq) == S_A and sum(seq) == T and seq.count(b.b_hi) == b.n_hi and b.b_lo >= 131072
    assert set(seq) <= {b.b_lo, b.b_hi} and b.b_hi == b.b_lo + 65536 and b.n_hi == (T // 65536) % S_A
    if b.n_hi == 0:
        assert set(seq) == {b.b_lo} and Fraction(T, S_A) == b.b_lo and b.b_lo % 65536 == 0
    reads = np.concatenate([[0], np.cumsum(seq)])
    assert [F.bbar_read(b, k) for k in range(S_A + 1)] == reads.tolist() and F.bbar_read(b, S_A) == T
    # every L consecutive steps hold floor(L n_hi / S_A) or one more b_hi
    hi = np.concatenate([[0], np.cumsum(np.array(seq) == b.b_hi)])
    for n in range(1, S_A + 1):
        counts = hi[n:] - hi[:-n]
        low = n * b.n_hi // S_A
        assert counts.min() >= low and counts.max() <= low + 1, n
    text = ",".join(str(x) for x in seq)
    assert F.bbar_sha256(b) == hashlib.sha256(text.encode()).hexdigest() and " " not in text
    assert F.bbar_values(T, S_A) == dict(b_lo=b.b_lo, b_hi=b.b_hi, n_hi=b.n_hi, bbar_int=F.bbar_int(T, S_A),
                                         seq_sha256=F.bbar_sha256(b))


def test_1_examples_by_hand():
    b = F.bbar(26_214_400, 150)  # N 400: b_lo 2 x 65,536, n_hi 100
    assert (b.b_lo, b.b_hi, b.n_hi) == (131072, 196608, 100)
    assert F.bbar_batches(b)[:6] == [131072, 196608, 196608, 131072, 196608, 196608]
    assert F.bbar_read(b, 3) == 131072 + 2 * 196608
    for bad in ((13_107_201, 10), (0, 10), (13_107_200, 0), (13_107_200.0, 10), (True, 1)):
        with pytest.raises(ValueError):
            F.bbar(*bad)
    with pytest.raises(ValueError):
        F.bbar_batch(b, 150)
    with pytest.raises(ValueError):
        F.bbar_read(b, 151)


@pytest.mark.parametrize("steps, ok", [(101, False), (100, True), (2550, False), (2593, False), (2594, True)])
def test_1_run_file_bounds_of_bbar(tmp_path, steps, ok):
    T = 13_107_200 if steps in (100, 101) else 5_439_488_000
    d = run_dict(tmp_path, "bbar", tokens=T, steps=steps)
    if ok:
        run = F.load_run(write_run(tmp_path, d))
        assert run.bbar_info["b_lo"] >= 131072 and (run.bbar_info["n_hi"] == 0 or run.bbar_info["b_hi"] <= 2097152)
    else:
        with pytest.raises(F.RunFileError, match="^steps: b_"):
            F.load_run(write_run(tmp_path, d))


def refused_by_main(tmp, d, field):
    """load_run refuses d with the field's rule, and the launcher's main returns 2 with nothing made in run_dir."""
    path = write_run(tmp, d)
    with pytest.raises(F.RunFileError, match=f"^{field}: "):
        F.load_run(path)
    assert L.main(["--run-file", str(path)], ENV_OK) == 2 and os.listdir(d["run_dir"]) == []


@pytest.mark.parametrize("T, steps, ok", [
    (13_107_200, 5, False),  # N 200, n_hi 0: every batch 2,621,440
    (52_428_800, 25, True),  # N 800, n_hi 0: every batch 2,097,152, the bound itself
    (52_428_800, 24, False),  # N 800, n_hi 8: b_hi 2,162,688
    (13_107_200, 7, True),  # N 200, n_hi 4: b_lo 1,835,008, b_hi 1,900,544
])
def test_1_revision_1_every_bbar_batch_at_most_the_max(tmp_path, T, steps, ok):
    """Revision 1: with n_hi 0 b_lo is the batch of every step and must not pass 2,097,152 either."""
    b = F.bbar(T, steps)
    top = b.b_hi if b.n_hi else b.b_lo
    assert ok == (F.B_LO_MIN <= b.b_lo and top <= F.B_HI_MAX)
    d = run_dict(tmp_path, "bbar", tokens=T, steps=steps)
    if ok:
        run = F.load_run(write_run(tmp_path, d))
        assert set(F.bbar_batches(b)) <= set(range(F.B_LO_MIN, F.B_HI_MAX + 1, F.UNIT))
        assert run.bbar_info["b_hi" if b.n_hi else "b_lo"] == top
        cfg = S3.load_config(F.copy_env(run), ["copy"])  # the copy's own rule takes it
        assert cfg.forced == ((0, F.bbar_batch(b, 0)),)
    else:
        with pytest.raises(SystemExit):  # what the copy would have done after the start
            S3._forced(f"0:{top}", T)
        refused_by_main(tmp_path, d, "steps")


# ----------------------------------------------------------------------------- 2. bbar_int (4-2)

@pytest.mark.parametrize("T, S_A, want", [
    (5, 2, 2), (7, 2, 4), (1, 2, 0), (3, 2, 2),  # ties: the even side
    (327_680_000, 2 ** 20, 312), (39_321_600, 2 ** 20, 38),  # 312.5 and 37.5
    (26_214_400, 150, 174763), (13_107_200, 67, 195630), (13_107_200, 100, 131072), (10, 3, 3), (11, 3, 4)])
def test_2_bbar_int(T, S_A, want):
    got = F.bbar_int(T, S_A)
    assert got == want and type(got) is int
    assert abs(Fraction(T, S_A) - got) <= Fraction(1, 2)


# ----------------------------------------------------------------------------- 3. the LRs and betas (4-3)

def ref_set_hparams(optimizers, read, B_sched, B_actual, T, mult):
    """The stage-3 copy's set_hparams (lines 359-370 of ADAPT_SHA), copied with its names: optimizers[0] is
    optimizer1 (AdamW), mult the value S3.MULTS[s3cfg.mult]."""
    progress = read / T
    assert 0 <= read < T
    for opt, base in zip(optimizers, (S3.aux_lrs(B_sched), (S3.matrix_lr(B_sched, mult),))):
        for group, lr in zip(opt.param_groups, base):
            if progress < 1 - group["cooldown_frac"]:
                eta = 1.0
            else:
                eta = (1 - progress) / group["cooldown_frac"]
            group["lr"] = lr * eta
    for group in optimizers[0].param_groups:
        group["betas"] = S3.betas(B_actual)


class FakeAdamW:
    def __init__(self):
        self.param_groups = [dict(lr=-1.0, betas=(-1.0, -1.0), cooldown_frac=S3.ROW_1X.aux_cooldown_frac)
                             for _ in range(3)]
        self.calls = 0

    def step(self):
        self.calls += 1


class MuonH:  # the launcher knows MuonH by its type's name
    def __init__(self):
        self.param_groups = [dict(lr=-1.0, cooldown_frac=S3.ROW_1X.matrix_cooldown_frac)]
        self.calls = 0

    def step(self):
        self.calls += 1


def drive_steps(run, reads):
    """The launcher's step wrappers on stand-in optimizers for every step of run: (figc_lr.jsonl rows, groups seen)."""
    st = L.State(run, None)
    a, m = FakeAdamW(), MuonH()
    loader = SimpleNamespace(batches=0, read=0)
    L.wrap_steps([a, m], loader, run, st)
    seen = []
    for k in range(run.steps):
        loader.batches, loader.read = k + 1, reads[k + 1]
        a.step()
        m.step()
        seen.append(([g["lr"] for g in a.param_groups] + [m.param_groups[0]["lr"]], a.param_groups[0]["betas"]))
    st.lr_file.close()
    assert (a.calls, m.calls) == (run.steps, run.steps)
    rows = [json.loads(x) for x in (Path(run.run_dir) / "figc_lr.jsonl").read_text().splitlines()]
    return rows, seen


def test_3_bbar_and_replay_get_the_same_lrs_and_betas(tmp_path):
    assert F.sha256_file(ADAPT) == ADAPT_SHA  # ref_set_hparams was copied from this file
    rb, rr = load(tmp_path, "bbar"), load(tmp_path, "replay")
    assert (rb.tokens, rb.steps, rb.mult) == (rr.tokens, rr.steps, rr.mult) and rr.replay.steps == rr.steps
    b = F.bbar(rb.tokens, rb.steps)
    rows_b, seen_b = drive_steps(rb, [F.bbar_read(b, k) for k in range(rb.steps + 1)])
    rows_r, seen_r = drive_steps(rr, rr.replay.read)
    assert len(rows_b) == len(rows_r) == rb.steps
    b_int = F.bbar_int(rb.tokens, rb.steps)
    for k, (x, y, sx, sy) in enumerate(zip(rows_b, rows_r, seen_b, seen_r)):
        assert x["step"] == y["step"] == k and x["read_bbar"] == y["read_bbar"] == F.bbar_read(b, k)
        assert all(rel(x["lr"][g], y["lr"][g]) <= 1e-12 for g in ("embed", "head", "scalar", "matrix"))
        assert all(rel(p, q) <= 1e-12 for p, q in zip(x["betas"], y["betas"]))
        assert [x["lr"][g] for g in ("embed", "head", "scalar", "matrix")] == sx[0] and list(sx[1]) == x["betas"]
        # the copy's set_hparams with B_sched = B_actual = bbar_int and read = read_bbar(k)
        ref = [FakeAdamW(), MuonH()]
        ref_set_hparams(ref, F.bbar_read(b, k), b_int, b_int, rb.tokens, S3.MULTS[rb.mult])
        want = [g["lr"] for g in ref[0].param_groups] + [ref[1].param_groups[0]["lr"]]
        assert all(rel(p, q) <= 1e-12 for p, q in zip(sx[0], want)), k
        assert all(rel(p, q) <= 1e-12 for p, q in zip(sx[1], ref[0].param_groups[0]["betas"]))
    # the cooldown is reached: the AdamW groups go down in the last 40%, MuonH's from the start
    assert seen_b[0][0][3] == S3.matrix_lr(b_int, S3.MULTS[MULT])
    assert seen_b[-1][0][0] < seen_b[0][0][0] and seen_b[50][0][0] == seen_b[0][0][0]


def test_3_lr_betas_is_the_copys_rule_and_refuses_a_wrong_group_count():
    lrs, betas = F.lr_betas(0, 26_214_400, 150, "1000", [0.4, 0.4, 0.4, 1.0])
    b_int = F.bbar_int(26_214_400, 150)
    assert (lrs["embed"], lrs["head"], lrs["scalar"]) == S3.aux_lrs(b_int) and betas == S3.betas(b_int)
    assert lrs["matrix"] == S3.matrix_lr(b_int, 1.0)
    with pytest.raises(ValueError, match="cooldown fractions"):
        F.lr_betas(0, 26_214_400, 150, "1000", [0.4, 1.0])


def test_3_the_wrappers_on_the_copys_own_optimizers(tmp_path):
    """The real AdamW (fused) and MuonH that the copy's lines build, with their cooldown_frac, take the launcher's
    values; a read that is not the formula's stops with FigcMismatch before MuonH's step."""
    run = load(tmp_path, "bbar")
    st = L.State(run, None)
    S3._torch_parts()
    model = TA.init_model()
    cfg = TA.s3_config(tmp_path / "unused", "forced", run.tokens, forced=((0, 131072),), mult=MULT, level=LEVEL)
    ns = dict(model=model, AdamW=AdamW, MuonH=T37.optimizer_parts(TA.NEW)["MuonH"], S3=S3, s3cfg=cfg)
    exec(T37.between(TA.NEW, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    opts = ns["optimizers"]
    b = F.bbar(run.tokens, run.steps)
    loader = SimpleNamespace(batches=0, read=0)
    L.wrap_steps(opts, loader, run, st)
    for k in range(3):
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        loader.batches, loader.read = k + 1, F.bbar_read(b, k + 1)
        for opt in opts:
            opt.step()
        lrs, betas = F.lr_betas(k, run.tokens, run.steps, MULT, [0.4, 0.4, 0.4, 1.0])
        assert [g["lr"] for g in opts[0].param_groups] == [lrs[g] for g in F.AUX_GROUPS]
        assert opts[1].param_groups[0]["lr"] == lrs["matrix"] and opts[0].param_groups[0]["betas"] == betas
    loader.batches, loader.read = 4, F.bbar_read(b, 4) + 1
    opts[0].step()
    with pytest.raises(L.FigcMismatch) as e:
        opts[1].step()
    assert (e.value.check, e.value.step) == ("lr_read", 3)
    loader.batches = run.steps + 1
    with pytest.raises(L.FigcMismatch, match="lr_step"):
        opts[0].step()
    st.lr_file.close()
    with pytest.raises(L.FigcMismatch, match="optimizers"):
        L.wrap_steps([opts[0]], loader, run, st)


def test_3_bbar_batch_through_the_drivers_before_step(tmp_path, monkeypatch):
    """A7 on a real ProbeDriver in the forced mode with one point: b(k) at every step, the copy's read checked."""
    run = load(tmp_path, "bbar")
    S3._torch_parts()
    b = F.bbar(run.tokens, run.steps)
    monkeypatch.setattr(C, "_rank_world", lambda: (0, 1))
    cfg = S3.load_config(F.copy_env(run), ["copy"])
    assert cfg.forced == ((0, F.bbar_batch(b, 0)),)
    drv, _ = make_driver(tmp_path, cfg)
    wrapped = L.wrap_bbar(S3.ProbeDriver.before_step, run)
    read = 0
    for k in range(run.steps):
        B = wrapped(drv, k, read)
        assert B == F.bbar_batch(b, k) == min(B, run.tokens - read)
        read += B
    assert read == run.tokens and drv.change_steps == [k for k in range(1, run.steps)
                                                      if F.bbar_batch(b, k) != F.bbar_batch(b, k - 1)]
    drv2, _ = make_driver(tmp_path / "2", cfg)
    with pytest.raises(L.FigcMismatch) as e:
        wrapped(drv2, 0, 65536)
    assert (e.value.check, e.value.step) == ("bbar_read", 0)
    with pytest.raises(L.FigcMismatch, match="bbar_read"):
        wrapped(drv2, run.steps, run.tokens)


def make_driver(tmp, cfg):
    """A ProbeDriver on Tiny72 at the real sizes (tests/test_muonh_s3.py driver_for), no probe."""
    model = TA.init_model()
    ns = dict(model=model, AdamW=AdamW, MuonH=T37.optimizer_parts(TA.NEW)["MuonH"], S3=S3, s3cfg=cfg)
    exec(T37.between(TA.NEW, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    out = Path(tmp) / "driver_out"
    out.mkdir(parents=True)
    cfg = dataclasses.replace(cfg, out=str(out))
    return S3.ProbeDriver(cfg, model, ns["optimizers"], T37.fake_res(83), out=str(out), print0=TA.print_to([]),
                          load_shard=None), ns


# ----------------------------------------------------------------------------- 4. the eval points (6-2)

@pytest.mark.parametrize("B, K", [(131072, 13000), (524288, 3250), (1048576, 1700), (2097152, 813), (262144, 1),
                                  (2097152, 125), (131072, 126)])
def test_4_stage_2_eval_steps(B, K):
    orig = S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)
    got = L.wrap_eval_steps(S.eval_steps)(B, K, S.DEFAULT_EVAL_TOKENS)
    assert got == sorted(set(got)) and set(orig) <= set(got) and set(range(0, K, 125)) <= set(got)
    assert set(got) == set(orig) | {j for j in range(0, K, 125)}


def test_4_stage_2_install_wraps_the_modules_eval_steps(tmp_path, monkeypatch):
    st = L.State(load(tmp_path, "x1"), None)
    L.install(st, monkeypatch.setattr)
    orig = {0, 813} | S._token_steps(2097152, 813, S.DEFAULT_EVAL_TOKENS)  # sweep.eval_steps' own rule
    assert S.eval_steps(2097152, 813, S.DEFAULT_EVAL_TOKENS) == sorted(orig | set(range(0, 813, 125)))
    q = {0, 1000} | S._token_steps(131072, 1000, S.DEFAULT_EVAL_TOKENS)  # 1/4x: an eval every 500 steps
    assert q == {0, 500, 1000} and S.eval_steps(131072, 1000, S.DEFAULT_EVAL_TOKENS) == list(range(0, 1001, 125))
    st2 = L.State(load(tmp_path, "x1", purpose="check", check=dict(stop_at=None, state_hash=False, save_at=[],
                                                                   patches_off=["eval"], deterministic=False)), None)
    assert "eval_points" not in st2.patches


class Small:
    """What ProbeDriver.eval_due reads and writes: the TokenPoints of the evals, eval_steps and _eval_open."""

    def __init__(self, T):
        self.evals = S3.TokenPoints(T, S3.EVAL_TOKENS, True)
        self.eval_steps, self._eval_open = set(), None


def test_4_stage_3_eval_due_calls_the_original_once_per_boundary():
    S3._torch_parts()
    real = S3.ProbeDriver.eval_due
    T, S_A = 1_703_936_000, 4000  # b-bar: 393,216 and 458,752 tokens alternate, an eval every ~154 steps
    b = F.bbar(T, S_A)
    bounds = [(k, F.bbar_read(b, k)) for k in range(S_A + 1)]
    plain = Small(T)
    orig_true = {k for k, r in bounds if real(plain, r, k)}
    calls = []

    def counted(self, read, step):
        calls.append(step)
        return real(self, read, step)

    wrapped = L.wrap_eval_due(counted)
    obj = Small(T)
    true = set()
    for k, r in bounds:
        if wrapped(obj, r, k):
            true.add(k)
            assert obj._eval_open is not None
        obj._eval_open = None  # before_step closes it
    assert calls == [k for k, _ in bounds]
    want = orig_true | {k for k, _ in bounds if k % 125 == 0}
    assert true == want == obj.eval_steps and orig_true < want and S_A in orig_true
    assert plain.eval_steps == orig_true


# ----------------------------------------------------------------------------- 5. the first shard (4-5, 6-2)

@pytest.mark.parametrize("T", [13_107_200, 97_902_847, 97_902_848, 1_703_936_000, 5_439_488_000])
def test_5_shard_count_is_shard_bounds(sparse_data, T):
    files = sorted(Path.cwd().glob(S3.TRAIN_PATTERN))
    assert F.shard_count(T, files) == S3.shard_bound(T, S3.B_MAX)["shards_used"]


def test_5_shift_k_and_the_check_before_the_start(sparse_data, tmp_path):
    assert [F.shift_k(j, 56) for j in (1, 2, 3)] == [13, 26, 39]
    assert [F.shift_k(j, 18) for j in (1, 2, 3)] == [25, 50, 75]
    for bad in (0, 4, True):
        with pytest.raises(ValueError):
            F.shift_k(bad, 56)
    T = 5_439_488_000
    assert F.start_shard_check(T, 39) == 56  # shards 39..94
    with pytest.raises(ValueError, match="more than 95"):
        F.start_shard_check(T, 40)
    assert F.start_shard_check(1_703_936_000, F.shift_k(3, 18)) == 18  # 75 + 18 = 93
    d = run_dict(tmp_path, "adapt", tokens=T, start_shard=40)
    assert L.main(["--run-file", str(write_run(tmp_path, d))], ENV_OK) == 2
    assert os.listdir(d["run_dir"]) == []
    d = run_dict(tmp_path, "adapt", tokens=T, start_shard=39)
    st = L.prepare(["--run-file", str(write_run(tmp_path, d))], ENV_OK)
    assert (st.record["start_shard"], st.record["n_T"]) == (39, 56) and "start_shard" in st.patches


@pytest.fixture
def small_shards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = T37.write_small_shards(tmp_path)
    C.reserved(S.shard_plan(C.TRAIN_PATTERN, T37.B_TINY, 10), seqs=T37.PROBE_SEQS, seq_len=T37.SEQ_LEN,
               expected_blocks=T37.SMALL_BLOCKS)
    S3._torch_parts()
    return paths


def test_5_the_loader_starts_at_shard_k(small_shards):
    load = T37.load_shard_of_copy()
    k, B = 3, T37.B_TINY
    loader = L.make_loader(S3.TokenLoader, C, k)(C.TRAIN_PATTERN, load, seq_len=T37.SEQ_LEN, device="cpu")
    assert loader.files == sorted(Path.cwd().glob(C.TRAIN_PATTERN)) and len(loader.files) == 103
    data = load(small_shards[k])
    inputs, targets = loader.next(B)
    assert torch.equal(inputs.reshape(-1), data[:B].to(torch.int32))
    assert torch.equal(targets.reshape(-1), data[1:B + 1].to(torch.int64))
    assert loader.used[0]["index"] == k and loader.position() == dict(shard=k, file=str(small_shards[k]), pos=B)
    plain = S3.TokenLoader(C.TRAIN_PATTERN, load, seq_len=T37.SEQ_LEN, device="cpu")
    for _ in range(4 * 4):  # 4 batches a shard: shards k..k+3, then shard k+4 by the original rule
        a, _ = loader.next(B)
    assert [u["index"] for u in loader.used] == [k, k + 1, k + 2, k + 3, k + 4]
    a0, _ = plain.next(B)
    assert torch.equal(a0.reshape(-1), load(small_shards[0])[:B].to(torch.int32))
    # the guard still stops at the first reserved shard (95)
    far = L.make_loader(S3.TokenLoader, C, 94)(C.TRAIN_PATTERN, load, seq_len=T37.SEQ_LEN, device="cpu")
    for _ in range(4):
        far.next(B)
    with pytest.raises(ValueError, match="reserved for the probe"):
        far.next(B)


def test_5_start_shard_0_keeps_the_loader_and_install_touches_no_eval_data(tmp_path, monkeypatch):
    S3._torch_parts()
    original = S3.TokenLoader
    calls = []

    def patch(owner, name, value):
        calls.append((getattr(owner, "__name__", owner), name))
        monkeypatch.setattr(owner, name, value)

    st0 = L.State(load(tmp_path, "bbar"), None)
    L.install(st0, patch)
    assert S3.TokenLoader is original and "start_shard" not in st0.patches
    assert calls == [("ProbeDriver", "eval_due"), ("ProbeDriver", "__init__"), ("track3_muonh_s3", "AdaptRecorder"),
                     ("ProbeDriver", "before_step")]
    monkeypatch.undo()
    calls.clear()
    st = L.State(load(tmp_path, "replay", start_shard=5), None)
    L.install(st, patch)
    assert issubclass(S3.TokenLoader, original) and S3.TokenLoader is not original
    assert S3.TokenLoader.figc_start_shard == 5
    assert ("track3_muonh_s3", "TokenLoader") in calls
    # the eval data: the copy's own generator on the val files, which no substitution touches
    text = ADAPT.read_text()
    assert 'next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))' in text
    assert all(name != "distributed_data_generator" for _, name in calls)


# ----------------------------------------------------------------------------- 6. the replay's points (4-4)

def fake_a_rows(T, plan):
    """s3_steps.jsonl rows of a made-up A: B_sched by plan [(steps, B)], the last B until T, B_actual cut at T."""
    rows, read, step = [], 0, 0
    for n, B in plan:
        for _ in range(n if n is not None else 10 ** 9):
            if read >= T:
                break
            a = min(B, T - read)
            rows.append(dict(step=step, read=read, B_sched=B, B_actual=a, eta=0.5, betas=[0.9, 0.95]))
            read, step = read + a, step + 1
    return rows


def test_6_points_from_a_rows_replay_a(tmp_path):
    T = 65_536_000
    rows = fake_a_rows(T, [(40, 131072), (20, 262144), (20, 524288), (None, 1048576)])
    assert rows[-1]["B_actual"] == 524288 and rows[-1]["B_sched"] == 1048576  # the last step is a part
    pts = F.replay_points(rows)
    assert pts == "0:131072,5242880:262144,10485760:524288,20971520:1048576"
    rep = F.replay_check(pts, T, len(rows))
    assert list(rep.b_actual) == [r["B_actual"] for r in rows] and rep.steps == len(rows) == 123
    assert list(rep.read) == [r["read"] for r in rows] + [T]
    for wrong in (len(rows) - 1, len(rows) + 1):
        with pytest.raises(ValueError, match="S_A steps"):
            F.replay_check(pts, T, wrong)
    # the copy's forced rule gives the same batches (ProbeDriver.before_step's while loop, by S3._forced's points)
    cfg = S3.load_config(dict(MUONH_S3_MODE="forced", MUONH_S3_LEVEL=LEVEL, MUONH_S3_MULT=MULT,
                              MUONH_S3_TOKENS=str(T), MUONH_S3_FORCED=pts, SWEEP_OUT=str(tmp_path / "o")), ["c"])
    B, nxt, got = S3.start_batch(cfg), 0, []
    for r in rows:
        while nxt < len(cfg.forced) and cfg.forced[nxt][0] <= r["read"]:
            B, nxt = cfg.forced[nxt][1], nxt + 1
        got.append(min(B, T - r["read"]))
    assert got == list(rep.b_actual)
    # a batch that goes back, and a change at a step whose read is not a multiple of anything
    rows2 = fake_a_rows(39_321_600, [(3, 262144), (7, 131072), (None, 2097152)])
    rep2 = F.replay_check(F.replay_points(rows2), 39_321_600, len(rows2))
    assert list(rep2.b_actual) == [r["B_actual"] for r in rows2]
    for bad in ("1:131072", "0:131072,0:262144", "0:131073", "0:131072,39321600:262144", "x"):
        with pytest.raises(ValueError, match="MUONH_S3_FORCED form"):
            F.replay_check(bad, 39_321_600, 10)
    with pytest.raises(ValueError, match="in order"):
        F.replay_points(rows[1:])


def test_6_the_run_file_refuses_points_of_another_length(tmp_path):
    with pytest.raises(F.RunFileError, match="^replay_points: "):
        load(tmp_path, "replay", steps=149)
    run = load(tmp_path, "replay")
    assert run.replay.steps == 150 and run.replay.read[-1] == run.tokens and len(run.replay.read) == 151


# ----------------------------------------------------------------------------- 7. the hashes (4-6)

def test_7_tensor_hashes():
    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    z = torch.tensor(1.5, dtype=torch.bfloat16)
    pairs = [("a", a), ("z", z)]
    h = F.tensors_sha256(pairs)
    assert h == F.tensors_sha256([("a", a.clone()), ("z", z.clone())])
    assert h != F.tensors_sha256([("z", z), ("a", a)])  # the order
    assert h != F.tensors_sha256([("b", a), ("z", z)])  # a name
    b = a.clone()
    b[2, 3] = 11.000001
    assert h != F.tensors_sha256([("a", b), ("z", z)])  # one value
    assert h != F.tensors_sha256([("a", a.reshape(4, 3)), ("z", z)])  # the shape
    assert h != F.tensors_sha256([("a", a.double()), ("z", z)])  # the dtype
    assert F.tensor_bytes("z", z) == b"z\x00torch.bfloat16\x00()\x00" + z.view(torch.int16).numpy().tobytes()
    assert F.tensor_bytes("a", a.t()) == F.tensor_bytes("a", a.t().contiguous())  # values, not strides


def test_7_initial_weights_and_state():
    torch.manual_seed(0)
    model = T37.Tiny72()
    assert F.params_sha256(model) == F.tensors_sha256(model.named_parameters())
    opts = [AdamW(model.parameters(), lr=1e-3)]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opts[0].step()
    s1 = F.state_sha256(model, opts)
    assert s1 == F.state_sha256(model, opts) and set(s1) == {"model", "optimizers", "all"} and len(s1["optimizers"]) == 1
    first = next(iter(opts[0].state.values()))
    first["exp_avg"].view(-1)[0] += 1
    s2 = F.state_sha256(model, opts)
    assert s2["model"] == s1["model"] and s2["optimizers"] != s1["optimizers"] and s2["all"] != s1["all"]
    opts[0].param_groups[0]["lr"] = 2e-3
    assert F.state_sha256(model, opts)["optimizers"] != s2["optimizers"]
    with torch.no_grad():
        model.proj.bias[0] += 1
    assert F.state_sha256(model, opts)["model"] != s1["model"]


# ----------------------------------------------------------------------------- 8. the run file and the copy's env

@pytest.mark.parametrize("cond", F.CONDS)
def test_8_every_cond_passes_and_its_env_is_the_copys_setting(tmp_path, cond):
    run = load(tmp_path, cond)
    assert (run.cond, run.stage, run.copy) == (cond, 3 if cond in F.STAGE3_CONDS else 2,
                                               F.COPIES[3 if cond in F.STAGE3_CONDS else 2])
    assert run.sha256 == hashlib.sha256(Path(run.path).read_bytes()).hexdigest()
    env = F.copy_env(run)
    assert env["SWEEP_OUT"] == f"{run.run_dir}/sweep" and env["SWEEP_RECORD"] == "1"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == f"{run.run_dir}/inductor_cache"
    assert env["TRITON_CACHE_DIR"] == f"{run.run_dir}/triton_cache"
    assert not any(k in env for k in ("SWEEP_SAVE_STEPS", "SWEEP_SAVE_DIR", "MUONH_S3_TRACE", "MUONH_S3_NORMALIZE",
                                      "CUBLAS_WORKSPACE_CONFIG", "MUONH_S3_B"))
    if run.stage == 3:
        cfg = S3.load_config(env, ["copy"])
        mode = dict(adapt="adapt", ramp="simple", bbar="forced", replay="forced")[cond]
        assert (cfg.mode, cfg.level, cfg.mult, cfg.tokens) == (mode, LEVEL, MULT, run.tokens)
        assert cfg.probe is (cond == "adapt") and cfg.estimator == ("muonh_up" if cond == "adapt" else None)
        assert (cfg.plan, cfg.plan_key) == (run.plan_path, run.plan_key) and cfg.out == env["SWEEP_OUT"]
        assert cfg.normalize and not cfg.trace and cfg.save_steps == () and cfg.record
        if cond == "bbar":
            b = F.bbar(run.tokens, run.steps)
            assert cfg.forced == ((0, F.bbar_batch(b, 0)),) and S3.start_batch(cfg) == 131072
        if cond == "replay":
            assert cfg.forced == ((0, 131072), (13_107_200, 262144))
        if cond == "ramp":
            assert cfg.t0 == "0.18"
    else:
        cfg, ccfg = S.load_config(env, ["copy"]), C.load_config(env)
        assert (cfg.batch_tokens, cfg.train_steps, cfg.out, cfg.save_steps) == (F.STAGE2_BATCH[cond], run.steps,
                                                                                env["SWEEP_OUT"], ())
        assert (ccfg.setting, ccfg.probe, ccfg.train_cbs, ccfg.ns, ccfg.determinism) == (
            f"s2_mu{LEVEL}_x{MULT}", "off", "off", "off", "keep")
        row = HP.hparams(ccfg.setting, cfg.batch_tokens)
        base = HP.TABLE["dang"].get(cfg.batch_tokens)
        assert row.muon_mu == S3.LEVELS[LEVEL] and rel(row.muon_lr, base.muon_lr * S3.MULTS[MULT]) <= 1e-15


@pytest.mark.parametrize("cond, role", [("adapt", "adapt_up"), ("ramp", "simple"), ("q", "fixed"), ("x1", "fixed"),
                                        ("big2", "fixed"), ("big4", "fixed")])
def test_8_env_is_stage_3s_ledger_env(tmp_path, cond, role):
    run = load(tmp_path, cond)
    e = dict(role=role, level=run.level, mult=run.mult, tokens=run.tokens, plan_path=run.plan_path,
             batch_tokens=run.batch_tokens, train_steps=run.steps, setting=f"s2_mu{run.level}_x{run.mult}")
    assert F.copy_env(run) == {**SL3.run_env(e), **SL3.path_env(e, run.run_dir)}


def test_8_check_runs_pass(tmp_path):
    chk = dict(stop_at=100, state_hash=True, save_at=[1, 50, 100], patches_off=["eval", "lr"], deterministic=True)
    for cond in ("bbar", "replay"):
        run = load(tmp_path, cond, purpose="check", check=dict(chk))
        assert run.deterministic and run.patches_off == {"eval", "lr"} and run.stop_at == 100
        assert run.save_at == (1, 50, 100)
    run = load(tmp_path, "adapt", purpose="check", check=dict(chk, stop_at=5000, save_at=[4999], patches_off=[]))
    assert run.stop_at == 5000  # adapt has no steps to bound it


REFUSED = [
    (dict(schema="figc-run/2"), "schema"), (dict(purpose="train"), "purpose"), (dict(run_id=3), "run_id"),
    (dict(cond="const"), "cond"), (dict(level="0960"), "level"), (dict(mult=1.414), "mult"),
    (dict(seed="1"), "seed"), (dict(seed=True), "seed"), (dict(seed=-1), "seed"), (dict(seed=2 ** 63), "seed"),
    (dict(seed=1.0), "seed"), (dict(tokens=13_107_201), "tokens"), (dict(tokens=0), "tokens"),
    (dict(tokens=5_452_595_200), "tokens"), (dict(tokens=26_214_400.0), "tokens"), (dict(steps=0), "steps"),
    (dict(steps=None), "steps"), (dict(batch_tokens=131072), "batch_tokens"), (dict(plan_path="/p.json"), "plan_path"),
    (dict(plan_key="t0"), "plan_key"), (dict(replay_points="0:131072"), "replay_points"),
    (dict(start_shard=-1), "start_shard"), (dict(start_shard=1.0), "start_shard"), (dict(run_dir="rel"), "run_dir"),
    (dict(check=dict(stop_at=None, state_hash=False, save_at=[], patches_off=[], deterministic=False)), "check"),
]


@pytest.mark.parametrize("change, field", REFUSED)
def test_8_refused_fields(tmp_path, change, field):
    d = run_dict(tmp_path, "bbar")
    d.update(change)
    with pytest.raises(F.RunFileError, match=f"^{field}: ") as e:
        F.load_run(write_run(tmp_path, d))
    for v in change.values():  # the rule only, never the value
        if isinstance(v, (str, int)) and not isinstance(v, bool) and len(str(v)) > 2:
            assert str(v) not in str(e.value).split(": ", 1)[1]


@pytest.mark.parametrize("cond, change, field", [
    ("adapt", dict(steps=150), "steps"), ("adapt", dict(plan_key="theta"), "plan_key"),
    ("adapt", dict(plan_path="plan.json"), "plan_path"), ("ramp", dict(plan_key=""), "plan_key"),
    ("ramp", dict(plan_path=None), "plan_path"), ("ramp", dict(start_shard=1), "start_shard"),
    ("q", dict(start_shard=2), "start_shard"), ("q", dict(batch_tokens=524288), "batch_tokens"),
    ("x1", dict(batch_tokens=None), "batch_tokens"), ("replay", dict(replay_points=None), "replay_points"),
    ("replay", dict(replay_points=131072), "replay_points"), ("adapt", dict(replay_points="0:131072"),
                                                              "replay_points")])
def test_8_refused_per_cond(tmp_path, cond, change, field):
    with pytest.raises(F.RunFileError, match=f"^{field}: "):
        load(tmp_path, cond, **change)


@pytest.mark.parametrize("cond", list(F.STAGE2_BATCH))
def test_8_revision_1_stage_2_refuses_a_setting_without_the_batchs_row(tmp_path, cond):
    """Revision 1: level 0950 with mult 1000 is Dang et al.'s setting itself, which STAGE2 leaves out inside
    1/4x-4x; the copy's hparams() would stop after the start. The planned pairs pass."""
    with pytest.raises(SystemExit):
        HP.hparams(F.setting_s2("0950", "1000"), F.STAGE2_BATCH[cond])
    refused_by_main(tmp_path, run_dict(tmp_path, cond, level="0950", mult="1000"), "level, mult")
    for level, mult in (("0929", "1000"), ("0975", "0707")):
        run = load(tmp_path, cond, level=level, mult=mult)
        row = HP.hparams(F.copy_env(run)["MUONH_SETTING"], run.batch_tokens)
        assert row.muon_mu == S3.LEVELS[level]


def test_8_missing_and_extra_fields_and_the_file(tmp_path):
    d = run_dict(tmp_path, "bbar")
    del d["start_shard"]
    with pytest.raises(F.RunFileError, match="fields missing: start_shard"):
        F.load_run(write_run(tmp_path, d))
    d = run_dict(tmp_path, "bbar", extra=1)
    with pytest.raises(F.RunFileError, match="unknown fields: extra"):
        F.load_run(write_run(tmp_path, d))
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(F.RunFileError, match="not JSON"):
        F.load_run(bad)
    bad.write_text("[]")
    with pytest.raises(F.RunFileError, match="one JSON object"):
        F.load_run(bad)
    with pytest.raises(F.RunFileError, match="cannot be read"):
        F.load_run(tmp_path / "none.json")
    d = run_dict(tmp_path, "bbar")
    for name in F.RUN_DIR_NAMES:
        (Path(d["run_dir"]) / name).mkdir()
        with pytest.raises(F.RunFileError, match="^run_dir: must hold none"):
            F.load_run(write_run(tmp_path, d))
        (Path(d["run_dir"]) / name).rmdir()
    F.load_run(write_run(tmp_path, d))
    d["run_dir"] = str(tmp_path / "not_there")
    with pytest.raises(F.RunFileError, match="^run_dir: must be an existing folder"):
        F.load_run(write_run(tmp_path, d))


CHECK_OK = dict(stop_at=10, state_hash=True, save_at=[1, 10], patches_off=[], deterministic=False)


@pytest.mark.parametrize("cond, change, field", [
    ("bbar", dict(stop_at=0), "check.stop_at"), ("bbar", dict(stop_at=150), "check.stop_at"),
    ("bbar", dict(stop_at=None), "check.state_hash"), ("bbar", dict(state_hash=1), "check.state_hash"),
    ("bbar", dict(save_at=[10, 1]), "check.save_at"), ("bbar", dict(save_at=[1, 1]), "check.save_at"),
    ("bbar", dict(save_at=[0]), "check.save_at"), ("bbar", dict(save_at=[11]), "check.save_at"),
    ("bbar", dict(stop_at=None, state_hash=False, save_at=[150]), "check.save_at"),
    ("bbar", dict(save_at=[1.0]), "check.save_at"), ("bbar", dict(save_at=1), "check.save_at"),
    ("bbar", dict(patches_off=["seed"]), "check.patches_off"), ("bbar", dict(patches_off=["lr", "lr"]),
                                                                "check.patches_off"),
    ("bbar", dict(patches_off="lr"), "check.patches_off"), ("bbar", dict(deterministic=None), "check.deterministic"),
    ("adapt", dict(patches_off=["lr"]), "check.patches_off"), ("ramp", dict(patches_off=["lr"]), "check.patches_off"),
    ("q", dict(patches_off=["lr"]), "check.patches_off"), ("big4", dict(patches_off=["eval", "lr"]),
                                                           "check.patches_off")])
def test_8_refused_check_fields(tmp_path, cond, change, field):
    with pytest.raises(F.RunFileError, match=f"^{field}: "):
        load(tmp_path, cond, purpose="check", check=dict(CHECK_OK, **change))


def test_8_check_object_needs_purpose_check_and_its_fields(tmp_path):
    with pytest.raises(F.RunFileError, match="^check: must be null with purpose production"):
        load(tmp_path, "bbar", check=dict(CHECK_OK))
    d = run_dict(tmp_path, "bbar", purpose="check")
    d["check"] = None
    with pytest.raises(F.RunFileError, match="^check: must be an object"):
        F.load_run(write_run(tmp_path, d))
    with pytest.raises(F.RunFileError, match="^check: unknown fields: seed"):
        load(tmp_path, "bbar", purpose="check", check=dict(CHECK_OK, seed=1))
    c = dict(CHECK_OK)
    del c["deterministic"]
    with pytest.raises(F.RunFileError, match="^check: fields missing: deterministic"):
        load(tmp_path, "bbar", purpose="check", check=c)


# ----------------------------------------------------------------------------- 9. the environment (6-1 step 3)

@pytest.mark.parametrize("env, det, ok", [
    (dict(WORLD_SIZE="1"), False, True), (dict(WORLD_SIZE="1", MUONH_S3_MODE="adapt"), False, False),
    (dict(WORLD_SIZE="1", MUONH_SETTING="dang"), False, False), (dict(WORLD_SIZE="1", SWEEP_OUT="/x"), False, False),
    (dict(WORLD_SIZE="1", TORCHINDUCTOR_CACHE_DIR="/x"), False, False),
    (dict(WORLD_SIZE="1", TRITON_CACHE_DIR="/x"), False, False), (dict(WORLD_SIZE="2"), False, False),
    (dict(), False, False), (dict(WORLD_SIZE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8"), False, False),
    (dict(WORLD_SIZE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8"), True, True), (dict(WORLD_SIZE="1"), True, False),
    (dict(WORLD_SIZE="1", CUBLAS_WORKSPACE_CONFIG=":16:8"), True, False)])
def test_9_environment(tmp_path, env, det, ok):
    kw = dict(purpose="check", check=dict(CHECK_OK, deterministic=True)) if det else {}
    d = run_dict(tmp_path, "bbar", **kw)
    path = write_run(tmp_path, d)
    run = F.load_run(path)
    if ok:
        L.check_env(run, env)
    else:
        with pytest.raises(L.Refused, match="^environment: "):
            L.check_env(run, env)
        assert L.main(["--run-file", str(path)], env) == 2 and os.listdir(d["run_dir"]) == []


@pytest.mark.parametrize("argv", [[], ["--run-file"], ["--run-file", "a", "b"], ["--run", "a"], ["-h"], ["a"]])
def test_9_the_only_argument(argv, capsys):
    assert L.main(argv, ENV_OK) == 2
    assert "refused, nothing written" in capsys.readouterr().err


# ----------------------------------------------------------------------------- 10. a val loss that is not finite

def finished_files(st):
    names = [n for n in (L.LAUNCH_FILE, L.LR_FILE, L.EVALS_FILE) if (st.dir / n).exists()]
    return {n: (st.dir / n).read_text() for n in names}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_10_stage_3_recorder_stops_on_a_value_not_finite(tmp_path, bad):
    path = write_run(tmp_path, run_dict(tmp_path, "adapt"))
    st = L.prepare(["--run-file", str(path)], ENV_OK)
    S3._torch_parts()
    Rec = L.make_recorder(S3.AdaptRecorder, st.run, st)
    cfg = TA.s3_config(tmp_path / "copy_out", "adapt", st.run.tokens)
    loader = SimpleNamespace(read=0, batches=0, used=[])
    rec = Rec(cfg, [AdamW(torch.nn.Linear(2, 2).parameters())], loader, TA.print_to([]))
    rec.eval(0, torch.tensor(2.718281828), 1.0, 0)
    rec.eval(125, torch.tensor(3.14159265), 2.0, 65536000)
    with pytest.raises(L.FigcNonFinite) as e:
        rec.eval(250, torch.tensor(bad), 3.0, 131072000)
    assert e.value.step == 250
    rec.finish()
    code, again = st.finish(e.value)
    assert (code, again) == (3, False)
    files = finished_files(st)
    rec_json = json.loads(files[L.LAUNCH_FILE])
    assert (rec_json["status"], rec_json["nonfinite_step"], rec_json["exit_code"]) == ("nonfinite", 250, 3)
    assert json.loads(files[L.EVALS_FILE]) == dict(eval_steps=[0, 125, 250], n=3)
    for text in files.values():  # JSON writes a value not finite as NaN, Infinity or -Infinity
        assert not any(x in text for x in ("2.718", "3.141", "NaN", "Infinity"))
        assert F.loss_keys(json.loads(text)) == []
    # the copy's own record keeps its values (closed files, spec 16-3)
    assert len([x for x in (tmp_path / "copy_out" / "metrics.jsonl").read_text().splitlines()]) == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_10_stage_2_recorder_eval_stops_too(tmp_path, bad):
    st = L.State(load(tmp_path, "q"), None)
    cfg = S.Config(131072, 150, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(tmp_path / "copy_out"))
    rec = S.Recorder(cfg, [AdamW(torch.nn.Linear(2, 2).parameters())], 131072, 150, {}, [0, 150], [0],
                     TA.print_to([]))
    wrapped = L.wrap_recorder_eval(S.Recorder.eval, st)
    wrapped(rec, 0, torch.tensor(10.5), 1.0)
    with pytest.raises(L.FigcNonFinite) as e:
        wrapped(rec, 125, torch.tensor(bad), 2.0)
    assert e.value.step == 125 and st.eval_steps == [0, 125] and len(rec.evals) == 2
    rec.finish()


def test_10_nonfinite_is_not_caught_by_except_exception():
    for exc in (L.FigcStop(1), L.FigcNonFinite(1), L.FigcMismatch("x")):
        assert not isinstance(exc, Exception) and isinstance(exc, BaseException)


# ----------------------------------------------------------------------------- 11. no loss in the launcher's files

def test_11_the_guard():
    for obj in ({"val_loss": 1}, {"a": {"Train_LOSS_batch": 1}}, {"a": [{"x": 1}, {"lossy": 2}]}, [{"LOSS": 0}]):
        assert F.loss_keys(obj)
        with pytest.raises(F.LossKeyError):
            F.dumps_guarded(obj)
    assert F.dumps_guarded({"a": [1, {"b": "loss"}]}) == '{"a": [1, {"b": "loss"}]}'  # a value, not a key


def test_11_a_loss_key_is_never_written(tmp_path):
    st = L.State(load(tmp_path, "bbar"), None)
    with pytest.raises(F.LossKeyError):
        st.lr_row(dict(step=0, val_loss=1.0))
    assert not (st.dir / L.LR_FILE).exists()
    st.record["final_val_loss"] = 1.0
    with pytest.raises(F.LossKeyError):
        st.create_record()
    assert not (st.dir / L.LAUNCH_FILE).exists()


def test_11_the_made_up_records_hold_no_loss_key(tmp_path):
    """figc_launch.json with every field filled, figc_lr.jsonl and figc_evals.json of a bbar check run."""
    chk = dict(stop_at=3, state_hash=True, save_at=[2, 3], patches_off=[], deterministic=False)
    path = write_run(tmp_path, run_dict(tmp_path, "bbar", purpose="check", check=chk))
    st = L.prepare(["--run-file", str(path)], ENV_OK)
    torch.manual_seed(0)
    model = T37.Tiny72()
    opts = [AdamW(model.parameters())]
    st.on_built(model, opts)
    st.on_eval(0, torch.tensor(1.0))
    st.lr_row(dict(step=0, read_bbar=0, lr=dict(embed=1.0, head=1.0, scalar=1.0, matrix=1.0), betas=[0.9, 0.95]))
    wrapped = L.wrap_stop(lambda self, step, read: None, st)
    wrapped(None, 0, 0)
    wrapped(None, 1, 0)
    wrapped(None, 2, 0)
    with pytest.raises(L.FigcStop) as e:
        wrapped(None, 3, 0)
    code, _ = st.finish(e.value)
    files = finished_files(st)
    assert code == 0 and set(files) == {L.LAUNCH_FILE, L.LR_FILE, L.EVALS_FILE}
    rec = json.loads(files[L.LAUNCH_FILE])
    assert rec["status"] == "stopped_at" and rec["stop_step"] == 3 and rec["state_sha256"]["all"]
    assert [s["step"] for s in rec["saves"]] == [2, 3]
    for s in rec["saves"]:
        assert F.sha256_file(s["path"]) == s["sha256"] and Path(s["path"]).parent == st.dir / L.SAVES_DIR
        payload = torch.load(s["path"], weights_only=True)
        assert set(payload) == {"step", "model", "optimizers"} and payload["step"] == s["step"]
    for name, text in files.items():
        for obj in [json.loads(x) for x in text.splitlines()] if name == L.LR_FILE else [json.loads(text)]:
            assert F.loss_keys(obj) == []
    assert not any("loss" in k.lower() for k in rec)


# ----------------------------------------------------------------------------- 12. the plan file's SHA-256 (revision 2)

def run_main(tmp, monkeypatch, capsys, cond, launch=None, **change):
    """The launcher's main on a run of cond with the copy not run (launch replaced): (run file dict, exit code, out)."""
    d = run_dict(tmp, cond, **change)
    path = write_run(tmp, d)
    monkeypatch.setattr(L, "launch", launch or (lambda st: st.eval_steps.extend([0, 125])))
    code = L.main(["--run-file", str(path)], ENV_OK)
    out = capsys.readouterr()
    return d, code, out.out + out.err


@pytest.mark.parametrize("cond", ["adapt", "ramp"])
@pytest.mark.parametrize("umask", [0o022, 0o277])  # 0o277 would leave the owner without write by os.open alone
def test_12_the_plan_hash_only_in_the_closed_file(tmp_path, monkeypatch, capsys, cond, umask):
    plan = plan_json(tmp_path)
    sha = F.sha256_file(plan)
    real = L.prepare

    def prepare_then_umask(argv, env):  # the umask from just before figc_closed.json, so that run_dir stays writable
        st = real(argv, env)
        os.umask(umask)
        return st

    monkeypatch.setattr(L, "prepare", prepare_then_umask)
    old = os.umask(0o022)
    try:
        d, code, screen = run_main(tmp_path, monkeypatch, capsys, cond)
    finally:
        os.umask(old)
    run_dir = Path(d["run_dir"])
    assert code == 0, screen
    assert sha not in screen
    assert sorted(os.listdir(run_dir)) == [L.CLOSED_FILE, L.EVALS_FILE, L.LAUNCH_FILE]
    closed = run_dir / L.CLOSED_FILE
    assert json.loads(closed.read_text()) == {"schema": "figc-closed/1", "plan_sha256": sha}
    assert os.stat(closed).st_mode & 0o777 == 0o600
    for name in (L.LAUNCH_FILE, L.EVALS_FILE):
        text = (run_dir / name).read_text()
        assert sha not in text, name
        assert F.closed_keys(json.loads(text)) == [] and '"plan_sha256"' not in text, name
    rec = json.loads((run_dir / L.LAUNCH_FILE).read_text())
    assert rec["plan"] == dict(plan_path=plan, plan_key=d["plan_key"]) and rec["status"] == "finished"


def test_12_a_plan_that_cannot_be_read(tmp_path, monkeypatch, capsys):
    d, code, _ = run_main(tmp_path, monkeypatch, capsys, "adapt", plan_path=str(tmp_path / "no_plan.json"))
    assert code == 0  # with the copy run, its load_config stops on the missing plan
    assert json.loads((Path(d["run_dir"]) / L.CLOSED_FILE).read_text()) == {"schema": "figc-closed/1",
                                                                             "plan_sha256": None}


@pytest.mark.parametrize("cond", ["bbar", "replay", "q", "x1", "big2", "big4"])
def test_12_no_closed_file_for_the_other_conds(tmp_path, monkeypatch, capsys, cond):
    d, code, _ = run_main(tmp_path, monkeypatch, capsys, cond)
    assert code == 0 and not (Path(d["run_dir"]) / L.CLOSED_FILE).exists()
    assert json.loads((Path(d["run_dir"]) / L.LAUNCH_FILE).read_text())["plan"] is None


def test_12_the_plan_hash_key_never_in_an_open_file(tmp_path):
    for obj in ({"plan_sha256": "x"}, {"plan": {"plan_path": "/p", "plan_sha256": None}},
                [{"a": [{"plan_sha256": 1}]}]):
        assert F.closed_keys(obj)
        with pytest.raises(F.ClosedKeyError):
            F.dumps_guarded(obj)
    assert F.dumps_guarded({"a": "plan_sha256"}) == '{"a": "plan_sha256"}'  # a value, not a key
    assert json.loads(F.dumps_closed({"schema": "figc-closed/1", "plan_sha256": "x"}))["plan_sha256"] == "x"
    with pytest.raises(F.LossKeyError):  # the closed file has the loss guard too
        F.dumps_closed({"schema": "figc-closed/1", "val_loss": 1.0})
    st = L.prepare(["--run-file", str(write_run(tmp_path, run_dict(tmp_path, "bbar")))], ENV_OK)
    first = (st.dir / L.LAUNCH_FILE).read_text()
    with pytest.raises(F.ClosedKeyError):
        st.lr_row(dict(step=0, plan_sha256="x"))
    assert not (st.dir / L.LR_FILE).exists()
    st.record["plan"] = dict(plan_path="/p", plan_key="t0", plan_sha256="x")
    with pytest.raises(F.ClosedKeyError):
        st._rewrite_record()
    assert (st.dir / L.LAUNCH_FILE).read_text() == first


def test_12_the_closed_file_is_made_only_new(tmp_path, monkeypatch, capsys):
    """A figc_closed.json in run_dir refuses the run file (exit 2); one that appears after the check is not written
    over, and the run ends as an error recorded in figc_launch.json."""
    assert "figc_closed.json" in F.RUN_DIR_NAMES
    d = run_dict(tmp_path, "ramp")
    (Path(d["run_dir"]) / L.CLOSED_FILE).write_text("there")
    path = write_run(tmp_path, d)
    assert L.main(["--run-file", str(path)], ENV_OK) == 2
    assert sorted(os.listdir(d["run_dir"])) == [L.CLOSED_FILE]
    real = L.prepare

    def prepare_then_race(argv, env):
        st = real(argv, env)
        (st.dir / L.CLOSED_FILE).write_text("there")
        return st

    d = run_dict(tmp_path, "ramp")
    path = write_run(tmp_path, d)
    monkeypatch.setattr(L, "prepare", prepare_then_race)
    monkeypatch.setattr(L, "launch", lambda st: None)
    with pytest.raises(FileExistsError):
        L.main(["--run-file", str(path)], ENV_OK)
    run_dir = Path(d["run_dir"])
    assert (run_dir / L.CLOSED_FILE).read_text() == "there"
    rec = json.loads((run_dir / L.LAUNCH_FILE).read_text())
    assert (rec["status"], rec["error"], rec["exit_code"]) == ("error", "FileExistsError", 1)


# ----------------------------------------------------------------------------- 6-1 and 6-3: the endings and the record

@pytest.mark.parametrize("exc, status, code, field, value", [
    (None, "finished", 0, None, None), (L.FigcStop(7), "stopped_at", 0, "stop_step", 7),
    (L.FigcNonFinite(250), "nonfinite", 3, "nonfinite_step", 250),
    (L.FigcMismatch("bbar_read", 5), "mismatch", 4, "mismatch", dict(check="bbar_read", step=5)),
    (SystemExit(7), "copy_exit", 7, "copy_exit", dict(code=7, kind="int")),
    (SystemExit("muonh_s3: SWEEP_OUT exists"), "copy_exit", 1, "copy_exit", dict(code=None, kind="message")),
    (SystemExit(None), "copy_exit", 1, "copy_exit", dict(code=None, kind="none"))])
def test_endings(tmp_path, monkeypatch, capsys, exc, status, code, field, value):
    path = write_run(tmp_path, run_dict(tmp_path, "replay"))

    def fake_launch(st):
        st.eval_steps.extend([0, 125])
        if exc is not None:
            raise exc

    monkeypatch.setattr(L, "launch", fake_launch)
    assert L.main(["--run-file", str(path)], ENV_OK) == code
    run_dir = Path(json.loads(path.read_text())["run_dir"])
    rec = json.loads((run_dir / L.LAUNCH_FILE).read_text())
    assert (rec["status"], rec["exit_code"]) == (status, code) and rec["end_time"]
    if field:
        assert rec[field] == value
    assert json.loads((run_dir / L.EVALS_FILE).read_text()) == dict(eval_steps=[0, 125], n=2)
    assert not (run_dir / f".{L.LAUNCH_FILE}.tmp").exists()
    out = capsys.readouterr()
    assert f"figc_launch: status {status} exit {code}" in out.out
    if exc is not None and isinstance(exc, SystemExit) and isinstance(exc.code, str):
        assert exc.code in out.err


def test_an_other_exception_is_recorded_and_raised_again(tmp_path, monkeypatch):
    path = write_run(tmp_path, run_dict(tmp_path, "q"))
    monkeypatch.setattr(L, "launch", lambda st: (_ for _ in ()).throw(KeyError("x")))
    with pytest.raises(KeyError):
        L.main(["--run-file", str(path)], ENV_OK)
    rec = json.loads((Path(json.loads(path.read_text())["run_dir"]) / L.LAUNCH_FILE).read_text())
    assert (rec["status"], rec["error"], rec["exit_code"]) == ("error", "KeyError", 1)


def test_the_first_record(tmp_path):
    path = write_run(tmp_path, run_dict(tmp_path, "replay", start_shard=0))
    st = L.prepare(["--run-file", str(path)], ENV_OK)
    rec = json.loads((st.dir / L.LAUNCH_FILE).read_text())
    assert rec["schema"] == "figc-launch/1" and rec["status"] == "running"
    assert rec["run"] == json.loads(path.read_text()) and rec["run_file_sha256"] == F.sha256_file(path)
    assert rec["copy_file"] == str(ADAPT) and rec["copy_sha256"] == F.sha256_file(ADAPT)
    assert set(rec["code_sha256"]) == set(L.CODE_FILES)
    assert all(rec["code_sha256"][n] == F.sha256_file(REPO / "scripts" / n) for n in L.CODE_FILES)
    assert rec["copy_env"] == F.copy_env(st.run) and rec["patches"] == ["eval_points", "init_hash", "nonfinite_stop",
                                                                         "recorder", "lr_override"]
    assert rec["bbar"] == F.bbar_values(26_214_400, 150) and rec["replay"] == dict(points="0:131072,13107200:262144",
                                                                                   steps=150)
    assert rec["seed"] == 1 and rec["start_shard"] == 0 and rec["n_T"] is None and rec["plan"] is None
    with pytest.raises(FileExistsError):
        st.create_record()
    ra = L.prepare(["--run-file", str(write_run(tmp_path, run_dict(tmp_path, "adapt")))], ENV_OK)
    # revision 2: the plan file's SHA-256 is in figc_closed.json only (test_12_*)
    assert ra.record["plan"] == dict(plan_path=plan_json(tmp_path), plan_key="theta_muonh_up")
    assert ra.record["bbar"] is None and ra.record["replay"] is None


@pytest.mark.parametrize("cond, check, want", [
    ("adapt", None, ["eval_points", "init_hash", "nonfinite_stop", "recorder"]),
    ("ramp", None, ["eval_points", "init_hash", "nonfinite_stop", "recorder"]),
    ("bbar", None, ["eval_points", "init_hash", "nonfinite_stop", "recorder", "bbar_batch", "lr_override"]),
    ("bbar", dict(CHECK_OK, patches_off=["eval", "lr"]), ["init_hash", "nonfinite_stop", "recorder", "bbar_batch",
                                                          "stop_save"]),
    ("replay", dict(CHECK_OK, patches_off=["lr"]), ["eval_points", "init_hash", "nonfinite_stop", "recorder",
                                                    "stop_save"]),
    ("big4", None, ["eval_points", "init_hash", "nonfinite_stop"]),
    ("q", dict(CHECK_OK, patches_off=["eval"]), ["init_hash", "nonfinite_stop", "stop_save"])])
def test_patch_names(tmp_path, cond, check, want):
    kw = dict(purpose="check", check=check) if check else {}
    assert L.patch_names(load(tmp_path, cond, **kw)) == want


def test_stage_2_stop_and_save_through_hooks_before_step(tmp_path):
    chk = dict(stop_at=5, state_hash=True, save_at=[2, 5], patches_off=[], deterministic=False)
    st = L.State(load(tmp_path, "big2", purpose="check", check=chk), None)
    torch.manual_seed(0)
    model = T37.Tiny72()
    st.on_built(model, [AdamW(model.parameters())])
    calls = []
    wrapped = L.wrap_stop(lambda self, step: calls.append(step), st)
    for s in range(5):
        wrapped(None, s)
    with pytest.raises(L.FigcStop):
        wrapped(None, 5)
    assert calls == [0, 1, 2, 3, 4] and [s["step"] for s in st.record["saves"]] == [2, 5]
    assert st.record["state_sha256"] == F.state_sha256(model, st.optimizers)


# ----------------------------------------------------------------------------- the stage-3 copy's loop, substituted

def check_run_file(tmp, **chk):
    """A check run of adapt: the substitutions chosen do not depend on the mode, which the reduced-size cfg sets."""
    c = dict(stop_at=None, state_hash=False, save_at=[], patches_off=[], deterministic=False)
    c.update(chk)
    return write_run(tmp, run_dict(tmp, "adapt", purpose="check", check=c))


def test_the_substitutions_change_no_training_step(scaled, monkeypatch):
    """The stage-3 copy's loop at the reduced size (tests/test_sweep37_adapt.py run_new) with the switch run's forced
    batches: with the substitutions (eval points every 3 steps here, the initial weights' hash, the recorder) the
    weights and the optimizers' state at the end are bit for bit those without; the evals are the original's and the
    multiples of 3; the copy's own eval rows are the same at the original points."""
    env = scaled
    plain = TA.run_new(env, "plain", TA.s3_config(env.work / "plain" / "sweep", "forced", TA.JUMP_T, forced=TA.JUMP))
    st = L.prepare(["--run-file", str(check_run_file(env.tmp))], ENV_OK)
    monkeypatch.setattr(F, "EVAL_EVERY", 3)
    L.install(st, monkeypatch.setattr)
    sub = TA.run_new(env, "sub", TA.s3_config(env.work / "sub" / "sweep", "forced", TA.JUMP_T, forced=TA.JUMP))
    assert all(torch.equal(a, b) for a, b in zip(plain["model"].parameters(), sub["model"].parameters()))
    assert T37.same_state([o.state_dict() for o in plain["optimizers"]], [o.state_dict() for o in sub["optimizers"]])
    assert sub["step"] == plain["step"] > 30
    orig = plain["driver"].eval_steps
    assert sub["driver"].eval_steps == orig | {s for s in range(sub["step"] + 1) if s % 3 == 0} > orig
    assert st.eval_steps == sorted(sub["driver"].eval_steps)
    assert st.record["init_weights_sha256"] == F.params_sha256(TA.init_model())

    def evals(name):
        rows = [json.loads(x) for x in (env.work / name / "sweep" / "metrics.jsonl").read_text().splitlines()]
        return {r["step"]: r["val_loss"] for r in rows if r["kind"] == "eval"}

    p, s = evals("plain"), evals("sub")
    assert set(p) == orig and set(s) == sub["driver"].eval_steps and all(p[k] == s[k] for k in p)
    assert type(sub["rec"]).__name__ == "FigcRecorder" and type(plain["rec"]).__name__ == "AdaptRecorder"


def test_stop_and_saves_hold_the_state_of_the_plain_run(scaled, monkeypatch):
    """B4 at the reduced size: the saves at steps 3 and 10 and the stop at 10 hold the weights and optimizer states of
    a run without substitutions at the start of those steps (read by a spy there)."""
    env = scaled

    def cfg(name):
        return TA.s3_config(env.work / name / "sweep", "forced", TA.JUMP_T, forced=TA.JUMP)

    seen = {}
    orig = S3.ProbeDriver.before_step

    def spy(self, step, read):
        if step in (3, 10):
            seen[step] = copy.deepcopy((self.model.state_dict(), [o.state_dict() for o in self.optimizers]))
        return orig(self, step, read)

    monkeypatch.setattr(S3.ProbeDriver, "before_step", spy)
    TA.run_new(env, "plain", cfg("plain"))
    monkeypatch.setattr(S3.ProbeDriver, "before_step", orig)
    st = L.prepare(["--run-file", str(check_run_file(env.tmp, stop_at=10, state_hash=True, save_at=[3, 10]))],
                   ENV_OK)
    L.install(st, monkeypatch.setattr)
    with pytest.raises(L.FigcStop) as e:
        TA.run_new(env, "sub", cfg("sub"))
    assert e.value.step == 10
    for s in st.record["saves"]:
        got = torch.load(s["path"], weights_only=True)
        assert T37.same_state(got["model"], seen[s["step"]][0]) and T37.same_state(got["optimizers"],
                                                                                  seen[s["step"]][1])
    assert [s["step"] for s in st.record["saves"]] == [3, 10]
    assert st.record["state_sha256"] == F.state_sha256(st.model, st.optimizers)
    code, again = st.finish(e.value)
    assert (code, again) == (0, False)
    rec = json.loads((st.dir / L.LAUNCH_FILE).read_text())
    assert rec["status"] == "stopped_at" and rec["stop_step"] == 10 and rec["state_sha256"]["all"]
