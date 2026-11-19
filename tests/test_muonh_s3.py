"""Spec 11-4a sec. 8 (exp03 stream M stage 3) items 1-7, 9-11 and 13: the values of scripts/track3_muonh_s3.py (betas,
LRs, next_batch, eligible, the simple schedule, bias_ratio), the token-based progress, eval and record points and data
position at 1x, the probe's schedule, the last step, the normalization and the judges of
scripts/track3_muonh_s3_check.py on made-up saves and records, the TokenLoader, the leaks of theta, n, m, the squared
gradients and the plan's SHA-256 into the open files; with decisions 112 (det-run) and 113 (fused), the settings, the
check job's ledger (scripts/track3_muonh_s3_ledger.py), its job and submit scripts, CLAUDE.md's two lines (sec. 9) and
the files that must not change. CPU only, no GPU, no network; git is only read."""
import ast
import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.optim import AdamW

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep37 as T37  # noqa: E402
import test_sweep37_adapt as TA  # noqa: E402
import test_todo9_s0 as T9  # noqa: E402
import test_todo9_time as T9T  # noqa: E402
from test_sweep37 import sparse_data  # noqa: E402,F401 - the fixture
from test_sweep37_adapt import check_scaled, scaled  # noqa: E402,F401 - the fixtures
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_muonh_composite as COMP  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_check as CK  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s2_ledger as S2L  # noqa: E402 - its file lists only (spec 11-4c sec. 11)
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402

B1 = 524288
EXP = REPO / "experiments" / "exp03_track3_baseline"
SPEC = REPO / "specs" / "exp03" / "11-4a_muonh_s3_adapt.md"
SPEC_SHA = "b793da9555b9268bb304701c4775ed3f16b1476b4be91b806950cbf152bf5d0e"
BASE = "22541a1"
ROWS = {131072: HP.TABLE["dang"][131072], 262144: HP.INTERP["dang_interp"][262144], 524288: HP.TABLE["dang"][524288],
        1048576: HP.TABLE["dang"][1048576], 2097152: HP.TABLE["dang"][2097152]}


def rel(a, b):
    return abs(a / b - 1)


# ----------------------------------------------------------------------------- 1. betas and LRs (sec. 5.2)

@pytest.mark.parametrize("B", sorted(ROWS))
def test_1_betas_are_the_rows_at_their_b(B):
    got = S3.betas(B)
    assert type(got) is tuple and got == (ROWS[B].adam_beta1, ROWS[B].adam_beta2)


def test_1_lrs_against_the_table():
    for B in (131072, 524288, 2097152):  # equal to the double
        r = ROWS[B]
        assert S3.matrix_lr(B, 1.0) == r.muon_lr and S3.aux_lrs(B) == (r.adam_lr_embed, r.adam_lr_head,
                                                                       r.adam_lr_scalar)
    for B in (262144, 1048576):  # the table holds the digits shown
        r = ROWS[B]
        assert rel(S3.matrix_lr(B, 1.0), r.muon_lr) <= 1e-5
        assert all(rel(a, b) <= 1e-5 for a, b in zip(S3.aux_lrs(B), (r.adam_lr_embed, r.adam_lr_head,
                                                                       r.adam_lr_scalar)))
    assert S3.betas(B1) == (0.858579, 0.975) and S3.aux_lrs(B1) == (0.6, 0.00625, 0.02) and S3.matrix_lr(B1, 1.0) == 0.018
    assert S3.matrix_lr(B1, HP.MULTS["1414"]) == 0.018 * math.sqrt(2.0)


def test_1_the_examples_of_sec_5_2():
    assert S3.aux_lrs(131072) == (0.3, 0.003125, 0.01) and S3.matrix_lr(131072, 1.0) == 0.009
    two = S3.matrix_lr(1048576, 1.0)
    assert rel(two, 0.018 * math.sqrt(2)) <= 1e-12 and round(rel(two, 0.0254558), 8) == 1.73e-06
    half = (S3.matrix_lr(262144, 1.0),) + S3.aux_lrs(262144)
    closed = tuple(x * math.sqrt(0.5) for x in (0.018, 0.6, 0.00625, 0.02))
    assert all(rel(a, b) <= 1e-12 for a, b in zip(half, closed))
    assert [round(x, 8) for x in half] == [0.01272792, 0.42426407, 0.00441942, 0.01414214]
    assert half != (0.0127279, 0.424264, 0.00441942, 0.0141421)  # the table's digits
    want = {196608: (0.81928, 0.990497), 393216: (0.848033, 0.981176), 786432: (0.88453, 0.963051),
            1572864: (0.9, 0.942014)}
    for B, (b1, b2) in want.items():
        g1, g2 = S3.betas(B)
        assert (round(g1, 6), round(g2, 6)) == (b1, b2), B


def test_1_betas_are_monotone_and_below_quarter_the_quarter_row():
    Bs = range(65536, 2097152 + 1, 65536)
    b = [S3.betas(B) for B in Bs]
    assert all(x[0] <= y[0] for x, y in zip(b, b[1:])) and all(x[1] >= y[1] for x, y in zip(b, b[1:]))
    assert all(S3.betas(B)[0] == 0.9 for B in Bs if B >= 1048576)
    assert S3.betas(65536) == S3.betas(131072)
    for bad in (0, 2097152 + 65536, 1.0, True):
        with pytest.raises(ValueError):
            S3.betas(bad)


def test_1_the_rows_note_and_eps_wd_cooldown_of_1x():
    assert "dang_interp" in S3.BETA_NOTE and "not a value of Dang" in S3.BETA_NOTE
    assert (S3.ROW_1X.adam_eps, S3.ROW_1X.adam_wd, S3.ROW_1X.aux_cooldown_frac, S3.ROW_1X.matrix_cooldown_frac) == (
        1e-10, 0.0, 0.4, 1.0)
    assert "not a value of Dang et al." in S3.__doc__ and "0.01272792" in S3.__doc__


# ----------------------------------------------------------------------------- 2. progress, points, positions at 1x

@pytest.mark.parametrize("K", [300, 3250])
def test_2_progress_eval_and_record_points_at_1x(K):
    T = K * B1
    assert all((s * B1) / T == s / K for s in range(K))
    evals, records = S3.TokenPoints(T, S3.EVAL_TOKENS, True), S3.TokenPoints(T, S3.RECORD_TOKENS, False)
    assert [s for s in range(K + 1) if evals.due(s * B1)] == S.eval_steps(B1, K, S.DEFAULT_EVAL_TOKENS)
    assert [s for s in range(K) if records.due(s * B1)] == S.record_steps(B1, K, S.DEFAULT_RECORD_TOKENS)
    for cf in (0.4, 1.0):
        assert all(S3.eta_at(s * B1, T, cf) == C.lr_mult(s, K, cf) for s in range(K))


def zeros_shard(path):
    return torch.zeros(S3.header_tokens(path), dtype=torch.uint16)


@pytest.mark.parametrize("K", [300, 3250])
def test_2_data_position_at_1x_is_the_shard_plans(sparse_data, K, tmp_path):
    plan = S.shard_plan(C.TRAIN_PATTERN, B1, K)
    C.reserved(plan)
    S3._torch_parts()
    loader = S3.TokenLoader(C.TRAIN_PATTERN, zeros_shard, device="cpu")
    assert loader.position() == S.data_position(plan, 0)
    for step in range(1, K + 1):
        loader.next(B1)
        assert loader.position() == S.data_position(plan, step), step
    assert (loader.read, loader.batches) == (K * B1, K)
    # an AdaptRecorder save holds the loader's position
    cfg = TA.s3_config(tmp_path / "out", "fixed", K * B1, batch=B1, save_steps=(K,), save_dir=str(tmp_path / "ck"))
    model = torch.nn.Linear(2, 2)
    rec = S3.AdaptRecorder(cfg, [AdamW(model.parameters())], loader, TA.print_to([]))
    rec.save(K, model)
    rec.finish()
    payload = torch.load(tmp_path / "ck" / f"step{K:06d}.pt", weights_only=True)
    assert payload["data_position"] == S.data_position(plan, K) and payload["tokens"] == K * B1


# ----------------------------------------------------------------------------- 3. the probe's schedule

def driver_for(tmp, cfg, res=None, model=None, lines=None):
    """A ProbeDriver on Tiny72 at the real sizes, with probe_data and record_probe stubbed (the schedule only)."""
    S3._torch_parts()
    model = model or TA.init_model()
    ns = dict(model=model, AdamW=AdamW, MuonH=T37.optimizer_parts(TA.NEW)["MuonH"], S3=S3, s3cfg=cfg)
    exec(T37.between(TA.NEW, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    return S3.ProbeDriver(cfg, model, ns["optimizers"], res or T37.fake_res(83), out=cfg.out,
                          print0=TA.print_to([] if lines is None else lines), load_shard=None), ns


@pytest.fixture
def stub_probe(monkeypatch):
    calls = []
    monkeypatch.setattr(P, "probe_data", lambda load, blocks, m, seqs, seq_len: dict(
        block=blocks[m - 1], error=None, seconds=0.0, seqs=seqs))
    monkeypatch.setattr(P.ProbeRecorder, "record_probe", lambda self, *a, **kw: calls.append(kw) or dict(
        status="ok", first_call=False, step=kw["step"], seconds=dict(total=0.0)))
    return calls


def run_boundaries(driver, T, B):
    read, step = 0, 0
    while read < T:
        driver.before_step(step, read)
        read, step = read + min(B, T - read), step + 1
    return step


def test_3_twelve_probes_ten_usable_at_quarter_fixed(tmp_path, stub_probe):
    T = 1_703_936_000
    cfg = TA.s3_config(tmp_path / "out", "fixed", T, batch=131072, probe=True)
    driver, _ = driver_for(tmp_path, cfg)
    run_boundaries(driver, T, 131072)
    driver.finish()
    reads = [kw["tokens"] for kw in stub_probe]
    assert len(reads) == 12 and reads == [k * S3.I_PROBE for k in range(1, 13)]
    assert [kw["m"] for kw in stub_probe] == [2 * k for k in range(1, 13)]
    assert [k for k, r in enumerate(reads, 1) if S3.eligible(r, T)] == list(range(2, 12))
    alg = [json.loads(x) for x in (tmp_path / "out" / S3.ALG1_FILE).read_text().splitlines()]
    assert [r["block"] for r in alg] == [2 * k - 1 for k in range(1, 13)]
    assert [r["eligible"] for r in alg] == [k in range(2, 12) for k in range(1, 13)]


def test_3_the_boundary_values_of_eligible():
    T = 1_703_936_000
    lo, hi = 3 * T // 20, 9 * T // 10  # 0.15 T and 0.9 T are integers here
    assert 20 * lo == 3 * T and 10 * hi == 9 * T
    assert not S3.eligible(lo, T) and S3.eligible(lo + 1, T)
    assert S3.eligible(hi, T) and not S3.eligible(hi + 1, T)
    assert 1 - hi / T < 0.1  # the float comparison of Alg1Tracker would refuse read = 0.9 T (sec. 10 F)


def test_3_forty_one_probes_at_the_largest_t_and_the_offset(tmp_path, stub_probe):
    T = 5_439_488_000
    cfg = TA.s3_config(tmp_path / "out", "fixed", T, batch=2097152, probe=True)
    driver, _ = driver_for(tmp_path, cfg)
    run_boundaries(driver, T, 2097152)
    driver.finish()
    assert len(stub_probe) == 41 and max(kw["m"] - 1 for kw in stub_probe) == 81 < 83
    offsets = [kw["tokens"] - k * S3.I_PROBE for k, kw in enumerate(stub_probe, 1)]
    assert all(0 <= x <= 2097152 - 65536 for x in offsets)
    assert 2097152 - 65536 == 2_031_616 and round((2097152 - 65536) / S3.I_PROBE * 100, 2) == 1.55


# ----------------------------------------------------------------------------- 4. next_batch (sec. 10 F)

def test_4_next_batch_rounds_up_keeps_the_max_and_the_cap():
    B = 131072
    assert S3.next_batch(64 * 5 * 0.25, 1.0, 0.5, B) == 327680  # exactly 5 microbatches
    assert S3.next_batch(64 * 5 * 0.25 * 1.0000001, 1.0, 0.5, B) == 393216
    assert S3.next_batch(1.0, 1.0, 1.0, 1048576) == 1048576  # never below B_k
    assert S3.next_batch(1e9, 1.0, 1.0, B) == 2097152 and S3.next_batch(1.0, 1e-320, 1e-10, B) == 2097152
    for n, m in ((math.inf, 1.0), (math.nan, 1.0), (None, 1.0), (1.0, None), (1.0, 0.0), (1.0, -1.0),
                 (1.0, math.nan), (1.0, math.inf)):
        assert S3.next_batch(n, m, 0.5, 262144) == 262144


def test_4_the_same_b_as_alg1tracker_with_beta_0():
    gen = torch.Generator().manual_seed(3)
    vals = (torch.rand(60, 2, generator=gen, dtype=torch.float64) * torch.tensor([5e5, 50.0], dtype=torch.float64))
    seq = [(float(n), float(m)) for n, m in vals]
    seq[7], seq[20] = (seq[7][0], None), (seq[20][0], -1.0)  # invalid points
    tracker = E.Alg1Tracker(("k",), 0, 0)
    theta, B_ours, B_tracker = 0.3, 131072, 131072
    for n, m in seq:
        B_ours = S3.next_batch(n, m, theta, B_ours)
        out = tracker.update({"k": (n, m, None)}, 0.5)["k"]
        if out["status"] == "ok":
            B_tracker = min(2097152, max(B_tracker, 65536 * math.ceil(out["b_cand_seq"] / theta ** 2 / 64)))
        assert B_ours == B_tracker


# ----------------------------------------------------------------------------- 5. the simple schedule (sec. 5.2)

def simulate(t0, T):
    """[(B_sched, steps)] of a simple run and its last B_actual, from simple_schedule and simple_next."""
    taus = S3.simple_schedule(t0, T)
    B, done, read, runs = S3.B_MIN, (0, False), 0, []
    while read < T:
        n, done = S3.simple_next(read, T, done, taus)
        B *= 2 ** n
        last = min(B, T - read)
        if last == B:
            if runs and runs[-1][0] == B:
                runs[-1][1] += 1
            else:
                runs.append([B, 1])
        read += last
    return taus, [tuple(x) for x in runs], last


def test_5_the_doublings_of_t0_0_18():
    T = 1_703_936_000
    taus = S3.simple_schedule("0.18", T)
    assert [Fraction(t, T) for t in taus] == [Fraction(x) for x in ("0.18", "0.372", "0.564", "0.756")]


def test_5_simple_neg_and_simple_stop_of_sec_7_1():
    taus, runs, last = simulate("-0.1", 131_072_000)
    assert taus == [-13_107_200, 12_058_624, 37_224_448, 62_390_272]
    assert runs == [(262144, 46), (524288, 48), (1048576, 24), (2097152, 32)] and last == 1_572_864
    assert sum(n for _, n in runs) + 1 == 151
    taus, runs, last = simulate("0.35", 131_072_000)
    assert taus == [45_875_200, 71_041_024, 96_206_848, 121_372_672] and taus[3] >= 9 * 131_072_000 // 10
    assert runs == [(131072, 350), (262144, 96), (524288, 48), (1048576, 33)] and last == 262_144
    assert sum(n for _, n in runs) + 1 == 528


def test_5_a_tau_between_boundaries_doubles_at_the_first_after_it():
    T = 131_072_000
    taus = S3.simple_schedule("0.1000001", T)
    assert taus[0] == math.ceil(Fraction("0.1000001") * T) == 13_107_214 and taus[0] % 131072
    _, runs, _ = simulate("0.1000001", T)
    assert runs[0] == (131072, 101)  # 101 x 131,072 = 13,238,272 is the first boundary at or after tau_0


def test_5_the_lr_floor_is_judged_at_the_boundarys_read():
    T = 131_072_000
    taus = [1, 2, 3, 9 * T // 10]
    assert S3.simple_next(9 * T // 10, T, (3, False), taus) == (1, (4, False))  # 10 (T - read) = T: doubles
    assert S3.simple_next(9 * T // 10 + 65536, T, (3, False), taus) == (0, (4, True))
    taus = [1, 2, 9 * T // 10 - 5, 9 * T // 10 + 7]
    assert S3.simple_next(9 * T // 10 + 1, T, (2, False), taus) == (0, (3, True))
    assert S3.simple_next(T - 65536, T, (3, True), taus) == (0, (4, True))  # never again
    assert S3.simple_next(0, T, (0, False), [-5, 0, 7, 9]) == (2, (2, False))  # tau <= 0: done from the start


# ----------------------------------------------------------------------------- 6. the last step

def set_hparams_ns(cfg):
    model = TA.init_model()
    ns = dict(model=model, AdamW=AdamW, MuonH=T37.optimizer_parts(TA.NEW)["MuonH"], S3=S3, s3cfg=cfg, T=cfg.tokens)
    exec(T37.between(TA.NEW, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    exec(T37.through(TA.NEW, "    def set_hparams(read, B_sched, B_actual):", 'group["betas"] = S3.betas(B_actual)\n'),
         ns)
    return ns


NORMALIZE = T37.through(TA.NEW, "        if s3cfg.normalize and B_actual != S3.B1:", "p.grad.mul_(S3.B1 / B_actual)\n")


def test_6_the_last_step_lr_of_b_sched_betas_and_scale_of_b_actual(tmp_path):
    T = 209_715_200
    ns = set_hparams_ns(TA.s3_config(tmp_path, "forced", T, forced=((0, 131072), (131072000, 2097152))))
    read = T - 1_048_576
    ns["set_hparams"](read, 2097152, 1048576)
    eta_aux, eta_m = S3.eta_at(read, T, 0.4), S3.eta_at(read, T, 1.0)
    assert [g["lr"] for g in ns["optimizer1"].param_groups] == [x * eta_aux for x in S3.aux_lrs(2097152)]
    assert ns["optimizers"][1].param_groups[0]["lr"] == S3.matrix_lr(2097152, 1.0) * eta_m
    assert all(g["betas"] == (0.9, 0.95125) for g in ns["optimizer1"].param_groups)  # the 2x row
    model = ns["model"]
    for p in model.parameters():
        p.grad = torch.full_like(p, 3.0)
    exec(NORMALIZE, dict(s3cfg=SimpleNamespace(normalize=True), B_actual=1048576, S3=S3, model=model))
    assert all(torch.equal(p.grad, torch.full_like(p, 1.5)) for p in model.parameters())
    ns["set_hparams"](T - 65536, 2097152, 65536)  # below 1/4x: the 1/4x row (sec. 10 D)
    assert all(g["betas"] == (0.8, 0.993629) for g in ns["optimizer1"].param_groups)
    with pytest.raises(AssertionError):
        ns["set_hparams"](T, 2097152, 65536)


def rows_of(Bs, T):
    out, read = [], 0
    for s, B in enumerate(Bs):
        a = min(B, T - read)
        out.append(dict(step=s, read=read, B_sched=B, B_actual=a))
        read += a
    return out


def test_6_the_last_steps_smaller_b_is_not_a_switch():
    one = rows_of([131072] * 1000 + [2097152] * 38, 209_715_200)
    assert one[-1]["B_actual"] == 1_048_576 and CK.switch_steps(one) == [1000]
    _, runs, _ = simulate("-0.1", 131_072_000)
    Bs = [B for B, n in runs for _ in range(n)] + [2097152]
    simple = rows_of(Bs, 131_072_000)
    assert simple[0]["B_sched"] == 262144 and len(CK.switch_steps(simple)) == 3 and simple[-1]["B_actual"] == 1572864
    adapt = rows_of([131072] * 1000 + [2097152] * 125, 1000 * 131072 + 124 * 2097152 + 65536)
    assert CK.switch_steps(adapt) == [1000] and adapt[-1]["B_actual"] == 65536


# ----------------------------------------------------------------------------- 7. the normalization and its judges

def grads_of(model, n_mb=2):
    gen = torch.Generator().manual_seed(5)
    for _ in range(n_mb):
        buf = torch.randint(0, T37.V, (2 * T37.SEQ_LEN + 1,), generator=gen)
        model(buf[:-1].view(-1, T37.SEQ_LEN), buf[1:].view(-1, T37.SEQ_LEN)).backward()
    return [p.grad.clone() for p in model.parameters()]


@pytest.mark.parametrize("B_actual, normalize", [(131072, True), (262144, True), (1048576, True), (1572864, True),
                                                 (B1, True), (131072, False)])
def test_7_the_copys_normalization_multiplies_every_grad(B_actual, normalize):
    torch.manual_seed(0)
    model = T37.Tiny72()
    before = grads_of(model)
    exec(NORMALIZE, dict(s3cfg=SimpleNamespace(normalize=normalize), B_actual=B_actual, S3=S3, model=model))
    after = [p.grad for p in model.parameters()]
    if normalize and B_actual != B1:
        assert all(torch.equal(g, b * (B1 / B_actual)) for g, b in zip(after, before))
    else:
        assert all(torch.equal(g, b) for g, b in zip(after, before))


NAMES = ["big", "mid", "small", "zero"]


def trace_rows(c, change=None):
    """One trace row at step 5 with B_actual 524288 / c; sq[name] = [before, after] normalized by c (squared)."""
    sq = {"big": [1e4, 1e4 * c * c], "mid": [3.0, 3.0 * c * c], "small": [1.0, 1.0 * c * c], "zero": [0.0, 0.0]}
    if change:
        change(sq)
    return [dict(kind="names", names=NAMES), dict(kind="trace", step=5, B_actual=int(B1 / c), sq=sq)]


@pytest.mark.parametrize("case, why", [
    ("correct", []), ("missing", ["ratio"]), ("double", ["ratio"]), ("inverse", ["ratio"]),
    ("one tensor missing", ["ratio"]), ("a tensor not recorded", ["tensor names"]), ("an extra tensor", ["tensor names"]),
    ("zero before, not after", ["zero before, not after"]), ("grad None", ["p.grad None"]),
    ("edge in", []), ("edge out", ["ratio"])])
def test_7_the_ii_2_judge_on_made_up_records(case, why):
    c = 4.0
    change = {
        "correct": None,
        "missing": lambda sq: [v.__setitem__(1, v[0]) for v in sq.values()],
        "double": lambda sq: [v.__setitem__(1, v[1] * c * c) for v in sq.values()],
        "inverse": lambda sq: [v.__setitem__(1, v[0] / (c * c)) for v in sq.values()],
        # "small" holds 1e-4 of the squared sum and alone is not normalized
        "one tensor missing": lambda sq: sq["small"].__setitem__(1, sq["small"][0]),
        "a tensor not recorded": lambda sq: sq.pop("mid"),
        "an extra tensor": lambda sq: sq.__setitem__("other", [1.0, 16.0]),
        "zero before, not after": lambda sq: sq.__setitem__("zero", [0.0, 1e-30]),
        "grad None": lambda sq: sq.__setitem__("mid", None),
        "edge in": lambda sq: sq["mid"].__setitem__(1, 3.0 * c * c * (1 + 0.999e-3)),
        "edge out": lambda sq: sq["mid"].__setitem__(1, 3.0 * c * c * (1 + 1.001e-3)),
    }[case]
    rows = trace_rows(c, change)
    got, off = CK.norm_ratios(rows, NAMES, 5, int(B1 / c), True)
    assert sorted(set(got)) == why
    assert (case == "one tensor missing") <= (off == ["small"])
    assert 1.0 / (1e4 + 3.0 + 1.0) < 1.1e-4  # the share of "small"


def test_7_the_ii_2_judge_without_normalization_expects_1():
    rows = trace_rows(1.0)
    assert CK.norm_ratios(rows, NAMES, 5, 131072, False) == ([], [])
    assert CK.norm_ratios(rows, NAMES, 6, 131072, False)[0] == ["trace row missing"]


# made-up saves of det_q_s2 and det_q_s3 at step 1 (sec. 7.2 (i'))

BETA1, BETA2 = 0.8, 0.993629


def det_q_save(scale, g, params=None):
    """A save shaped as the copies': the model (one block matrix, its bias, a rotary buffer, embed, head, gains),
    AdamW over embed, head and the vectors (in model order), MuonH over the matrix; states of one step of g, scaled."""
    params = params or dict(embed=torch.ones(4, 3), q=torch.full((3, 3), 0.5), bias=torch.zeros(3), head=torch.ones(5, 3),
                            gains=torch.ones(3))
    model = {"embed.weight": params["embed"], "blocks.0.attn.q.weight": params["q"],
             "blocks.0.attn.q.bias": params["bias"], "blocks.0.attn.rotary.angular_freq": torch.arange(2.0),
             "proj.weight": params["head"], "norm1.gains": params["gains"]}
    order = [g["embed"], g["head"], g["bias"], g["gains"]]
    state = {i: dict(step=torch.tensor(1.0), exp_avg=(1 - BETA1) * x * scale, exp_avg_sq=(1 - BETA2) * x * x * scale ** 2)
             for i, x in enumerate(order)}
    groups = [dict(lr=0.3 * k, betas=(BETA1, BETA2), eps=1e-10, weight_decay=0.0, params=p)
              for k, p in ((1, [0]), (0.01, [1]), (0.03, [2, 3]))]
    adamw = dict(state=state, param_groups=groups)
    muonh = dict(state={0: dict(momentum=0.05 * g["q"] * scale)}, param_groups=[dict(lr=0.009, mu=0.95, params=[0])])
    return dict(step=1, model=model, optimizers=[adamw, muonh], data_position=dict(shard=0, file="f", pos=131072))


def grads():
    gen = torch.Generator().manual_seed(11)
    g = {k: torch.rand(s, generator=gen) * 0.5 + 0.01 for k, s in (("embed", (4, 3)), ("head", (5, 3)), ("bias", (3,)),
                                                                     ("gains", (3,)), ("q", (3, 3)))}
    g["bias"][0] = 1e-3  # sqrt(v hat) = |g| below 2 x 2^24 x 1e-10: where eps can matter
    return g


def test_7_the_i_prime_judges_of_the_saves():
    g = grads()
    a, b = det_q_save(1, g), det_q_save(4, g)
    assert CK.compare_saves(a, b, scale=True)[0] == []
    assert CK.eps_check(a, b) == (0, 4 * 3 + 5 * 3 + 3 + 3, 0) and CK.groups_differ(a, b) == []
    # one bit of the 4x exp_avg
    bit = copy.deepcopy(b)
    bit["optimizers"][0]["state"][1]["exp_avg"].view(torch.int32)[0, 0] ^= 1
    assert CK.compare_saves(a, bit, scale=True)[0] == ["adamw exp_avg"]
    bit = copy.deepcopy(b)
    bit["optimizers"][0]["state"][0]["exp_avg_sq"].view(torch.int32)[2, 1] ^= 1
    assert CK.compare_saves(a, bit, scale=True)[0] == ["adamw exp_avg_sq"]
    bit = copy.deepcopy(b)
    bit["optimizers"][1]["state"][0]["momentum"].view(torch.int32)[1, 1] ^= 1
    assert CK.compare_saves(a, bit, scale=True)[0] == ["muonh momentum"]
    bit = copy.deepcopy(b)
    bit["model"]["blocks.0.attn.q.weight"].view(torch.int32)[0, 0] ^= 1
    assert CK.compare_saves(a, bit, scale=True)[0] == ["model tensor"]
    # an AdamW parameter element apart where eps is too small to matter, and where it can
    far = copy.deepcopy(b)
    far["model"]["proj.weight"][2, 2] += 1e-6
    assert CK.eps_check(a, far) == (1, 33, 1)
    near = copy.deepcopy(b)
    near["model"]["blocks.0.attn.q.bias"][0] += 1e-6
    assert CK.eps_check(a, near) == (1, 33, 0)
    # the edge: sqrt(v hat) exactly EPS_SPAN is outside
    edge_g = grads()
    edge_g["gains"][1] = CK.EPS_SPAN
    ea, eb = det_q_save(1, edge_g), det_q_save(4, edge_g)
    eb["model"]["norm1.gains"][1] += 1e-6
    sq = (ea["optimizers"][0]["state"][3]["exp_avg_sq"].to(torch.float64) / (1 - BETA2)).sqrt()[1]
    assert CK.eps_check(ea, eb)[2] == (0 if float(sq) < CK.EPS_SPAN else 1)
    moved = copy.deepcopy(b)
    moved["data_position"]["pos"] += 1
    assert CK.groups_differ(a, moved) == ["data_position"]
    moved = copy.deepcopy(b)
    moved["optimizers"][0]["param_groups"][1]["betas"] = (0.8, 0.99)
    assert CK.groups_differ(a, moved) == ["param_groups"]


def write_det_q(work, a1, b1, a_late, b_late, rows_a, rows_b):
    for name, s1, late, rows in (("det_q_s2", a1, a_late, rows_a), ("det_q_s3", b1, b_late, rows_b)):
        sub = work / name
        (sub / "ckpt").mkdir(parents=True)
        (sub / "sweep").mkdir()
        torch.save(s1, sub / "ckpt" / "step000001.pt")
        torch.save(late, sub / "ckpt" / f"step{CK.DET_STEP:06d}.pt")
        (sub / "sweep" / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def grad_row(**change):
    r = dict(kind="grad", step=0, tokens=0, batch_tokens=131072, first_mb_tokens=65536,
             first_mb_sqsum={"adamw_g0": 1.5, "muonh_g0": 2.5}, batch_sqsum={"adamw_g0": 3.5, "muonh_g0": 4.5},
             update_norm={"adamw_g0": 0.1, "adamw_g1": 0.2, "adamw_g2": 0.3, "muonh_g0": 0.7},
             train_loss_first_mb=10.5, train_loss_batch=10.25)
    for k, v in change.items():
        if isinstance(v, dict):
            r[k] = dict(r[k], **v)
        else:
            r[k] = v
    return [r, dict(kind="eval", step=0, tokens=0, val_loss=10.8, train_time_s=0.0)]


@pytest.mark.parametrize("change, verdict", [
    ({}, "pass"), (dict(update_norm={"adamw_g1": 0.25}), "pass"), (dict(batch_sqsum={"muonh_g0": 4.5000001}), "fail"),
    (dict(train_loss_batch=10.2500001), "fail"), (dict(update_norm={"muonh_g0": 0.7000001}), "fail"),
    (dict(first_mb_tokens=65537), "fail")])
def test_7_the_i_prime_judge_of_the_grad_row(tmp_path, change, verdict):
    g = grads()
    a, b = det_q_save(1, g), det_q_save(4, g)
    write_det_q(tmp_path, a, b, a, a, grad_row(), grad_row(**change))
    got = CK.check_det_q(tmp_path)
    assert got["verdict"] == verdict, got
    closed = json.loads((tmp_path / "det_q_s3" / "sweep" / CK.CLOSED_RECORD).read_text())
    assert closed["kind"] == "det_q" and set(closed["adamw_update_norm"]) == {"det_q_s2", "det_q_s3"}
    # verdicts, counts and kinds of reasons only: the AdamW update norms are in the closed record
    assert set(got) == {"verdict", "reasons", "n_compared", "adamw_unequal", "adamw_elements",
                        "adamw_unequal_fraction"} and "0.25" not in json.dumps(got)


# ----------------------------------------------------------------------------- 9. bias_ratio (decision 98)

def test_9_bias_ratio_of_decision_98():
    q, h = S3.betas(131072), S3.betas(262144)
    got = [round(S3.bias_ratio([q] * s + [h], s + 1), 4) for s in (100, 260, 650, 975)]
    assert got == [1.2284, 1.089, 1.0077, 1.001]
    assert round(S3.bias_ratio([q] * 1000 + [h], 1001), 4) == 1.0008
    assert round(S3.bias_ratio([q] * 1000 + [S3.betas(2097152)], 1001), 4) == 1.0008
    assert S3.bias_ratio([q] * 50, 50) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        S3.bias_ratio([q] * 3, 4)


def test_9_the_drivers_ratio_is_bias_ratio(tmp_path, stub_probe):
    cfg = TA.s3_config(tmp_path / "out", "forced", 20 * 131072 + 5 * 262144, forced=((0, 131072), (20 * 131072, 262144)))
    driver, _ = driver_for(tmp_path, cfg)
    read, hist, ratios = 0, [], []
    for step in range(25):
        B = driver.before_step(step, read)
        driver.after_step(step, read, B, B, 0.1 * step)
        hist.append(S3.betas(B))
        ratios.append(S3.bias_ratio(hist, step + 1))
        read += B
    driver.finish()
    rows = [json.loads(x) for x in (tmp_path / "out" / S3.STEPS_FILE).read_text().splitlines()]
    assert [r["bias_ratio"] for r in rows] == ratios
    summary = json.loads((tmp_path / "out" / S3.SUMMARY_FILE).read_text())
    assert summary["bias_flag"] == "yes" and summary["bias_ratio_max"] == max(ratios)  # a switch at step 20


# ----------------------------------------------------------------------------- 10. the TokenLoader

@pytest.fixture
def small_shards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = T37.write_small_shards(tmp_path)
    C.reserved(S.shard_plan(C.TRAIN_PATTERN, T37.B_TINY, 10), seqs=T37.PROBE_SEQS, seq_len=T37.SEQ_LEN,
               expected_blocks=T37.SMALL_BLOCKS)
    S3._torch_parts()
    return paths


def test_10_one_b_gives_the_copys_batches(small_shards):
    old = T37.loader_of_copy()(C.TRAIN_PATTERN, T37.B_TINY, seq_len=T37.SEQ_LEN)
    new = S3.TokenLoader(C.TRAIN_PATTERN, T37.load_shard_of_copy(), seq_len=T37.SEQ_LEN, device="cpu")
    for _ in range(95 * ((T37.TRAIN_TOKENS - 2) // T37.B_TINY)):
        (a, b), (c, d) = next(old), new.next(T37.B_TINY)
        assert torch.equal(a, c) and torch.equal(b, d) and (c.dtype, d.dtype) == (torch.int32, torch.int64)
    with pytest.raises(ValueError, match="reserved for the probe"):
        new.next(T37.B_TINY)


def test_10_changing_b_follows_the_rule_and_the_position_of_d7(small_shards):
    load = T37.load_shard_of_copy()
    new = S3.TokenLoader(C.TRAIN_PATTERN, load, seq_len=T37.SEQ_LEN, device="cpu")
    assert new.position() == dict(shard=0, file=str(small_shards[0]), pos=0)
    shard, pos = 0, 0
    data = load(small_shards[0])
    for B in [12, 24, 48, 96, 12, 192, 12, 12, 24, 96, 48, 192, 24]:
        if pos + B + 1 >= T37.TRAIN_TOKENS:  # the rule of #37's loader
            shard, pos = shard + 1, 0
            data = load(small_shards[shard])
        inputs, targets = new.next(B)
        assert torch.equal(inputs.reshape(-1), data[pos:pos + B].to(torch.int32))
        assert torch.equal(targets.reshape(-1), data[pos + 1:pos + B + 1].to(torch.int64))
        pos += B
        # the shard of the last batch and the position after it, also right after the shard is used up
        assert new.position() == dict(shard=shard, file=str(small_shards[shard]), pos=pos)
    assert [u["index"] for u in new.used] == list(range(shard + 1))


def test_10_shard_bound(sparse_data):
    plan = S3.shard_bound(5_439_488_000, 2097152)
    assert plan["shards_used"] == 56 and plan["pattern"] == C.TRAIN_PATTERN and plan["shards_available"] == 103
    C.reserved(plan)
    assert S3.shard_bound(97_902_847, 2097152)["shards_used"] == 1
    assert S3.shard_bound(97_902_848, 2097152)["shards_used"] == 2
    with pytest.raises(SystemExit, match="do not hold"):
        S3.shard_bound(10 ** 13, 2097152)


# ----------------------------------------------------------------------------- the settings (sec. 2)

def plan_file(tmp, **fields):
    path = tmp / "plan.json"
    path.write_text(json.dumps(dict(dict(theta="0.123456789", t0="0.18"), **fields)))
    return str(path)


def env_of(tmp, mode, **extra):
    env = dict(MUONH_S3_MODE=mode, MUONH_S3_LEVEL="0950", MUONH_S3_MULT="1000", MUONH_S3_TOKENS="131072000",
               SWEEP_OUT=str(tmp / "out"))
    env.update({"adapt": dict(MUONH_S3_ESTIMATOR="muonh_up", MUONH_S3_PLAN=plan_file(tmp), MUONH_S3_PLAN_KEY="theta"),
                "simple": dict(MUONH_S3_PLAN=plan_file(tmp), MUONH_S3_PLAN_KEY="t0"),
                "fixed": dict(MUONH_S3_B="524288"),
                "forced": dict(MUONH_S3_FORCED="0:131072,65536000:262144")}[mode])
    env.update(extra)
    return {k: v for k, v in env.items() if v is not None}


@pytest.mark.parametrize("mode", S3.MODES)
def test_settings_of_each_mode(tmp_path, mode):
    cfg = S3.load_config(env_of(tmp_path, mode), ["copy"])
    assert cfg.mode == mode and cfg.tokens == 131_072_000 and cfg.probe is (mode == "adapt")
    assert "0.123456789" not in json.dumps(asdict(cfg)) and "0.123456789" not in S3.config_line(cfg)
    assert cfg.t0 == ("0.18" if mode == "simple" else None)
    assert S3.start_batch(cfg) == {"adapt": 131072, "simple": 131072, "fixed": 524288, "forced": 131072}[mode]


@pytest.mark.parametrize("change, message", [
    (dict(MUONH_SETTING="dang"), "unknown variables"), (dict(SWEEP_BATCH_TOKENS="524288"), "unknown variables"),
    (dict(MUONH_S3_FOO="1"), "unknown variables"), (dict(MUONH_S3_TOKENS="131072001"), "multiple of 13107200"),
    (dict(MUONH_S3_TOKENS="5452595200"), "up to 5439488000"), (dict(MUONH_S3_MODE="ramp"), "must be one of"),
    (dict(MUONH_S3_LEVEL="0960"), "must be one of"), (dict(MUONH_S3_B="65536"), "from 131072 to 2097152"),
    (dict(MUONH_S3_B="131073"), "not a multiple of 65536"), (dict(MUONH_S3_TOKENS="13107200", MUONH_S3_B="2097152"),
                                                             "not a multiple of MUONH_S3_B"),
    (dict(MUONH_S3_FORCED="0:131072"), "refused with mode fixed"), (dict(MUONH_S3_PROBE="maybe"), "must be one of"),
    (dict(MUONH_S3_NORMALIZE="off"), "forced only"), (dict(MUONH_S3_TRACE="1"), "forced only"),
    (dict(SWEEP_SAVE_STEPS="250"), "SWEEP_SAVE_DIR is required"), (dict(SWEEP_SAVE_STEPS="251", SWEEP_SAVE_DIR="x"),
                                                                    r"in 1\.\.250"),
    (dict(SWEEP_SAVE_DIR="x"), "without SWEEP_SAVE_STEPS"), (dict(SWEEP_RECORD="2"), "must be one of")])
def test_settings_refused(tmp_path, change, message):
    with pytest.raises(SystemExit, match=message):
        S3.load_config(env_of(tmp_path, "fixed", **change), ["copy"])


@pytest.mark.parametrize("mode, change, message", [
    ("adapt", dict(MUONH_S3_PROBE="off"), "must be on with mode adapt"),
    ("simple", dict(MUONH_S3_PROBE="on"), "must be off with mode simple"),
    ("forced", dict(MUONH_S3_PROBE="on"), "must be off with mode forced"),
    ("adapt", dict(MUONH_S3_ESTIMATOR=None), "MUONH_S3_ESTIMATOR is required"),
    ("simple", dict(MUONH_S3_ESTIMATOR="s1_d0"), "MUONH_S3_ESTIMATOR is refused"),
    ("adapt", dict(MUONH_S3_PLAN=None), "MUONH_S3_PLAN is required"),
    ("forced", dict(MUONH_S3_FORCED="0:131072,65536000:262144,65536000:524288"), "not ascending"),
    ("forced", dict(MUONH_S3_FORCED="0:131072,0:262144"), "starting with 0:"),
    ("forced", dict(MUONH_S3_FORCED="65536:131072"), "starting with 0:"),
    ("forced", dict(MUONH_S3_FORCED="0:131072,131072000:262144"), "not below T"),
    ("forced", dict(MUONH_S3_FORCED="0:131072,65536000:4194304"), "from 131072 to 2097152"),
    ("simple", dict(SWEEP_SAVE_STEPS="1", SWEEP_SAVE_DIR="x"), "fixed only")])
def test_settings_refused_per_mode(tmp_path, mode, change, message):
    with pytest.raises(SystemExit, match=message):
        S3.load_config(env_of(tmp_path, mode, **change), ["copy"])


def test_settings_take_no_argument_and_no_existing_out(tmp_path):
    with pytest.raises(SystemExit, match="takes no arguments"):
        S3.load_config(env_of(tmp_path, "fixed"), ["copy", "1"])
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match="exists; it is not reused"):
        S3.load_config(env_of(tmp_path, "fixed"), ["copy"])


@pytest.mark.parametrize("content, message", [
    ("{not json", "cannot be read"), ('{"t0": "0.18"}', "has no field 'theta'"),
    ('{"theta": 0.123456789}', "not a decimal string"), ('{"theta": "1e-2"}', "not a decimal string"),
    ('{"theta": "-0.123456789"}', "not positive"), ('{"theta": "0.000000000"}', "not positive")])
def test_plan_errors_never_show_the_value(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(SystemExit, match=message) as e:
        S3.load_config(env_of(tmp_path, "adapt", MUONH_S3_PLAN=str(path)), ["copy"])
    assert "0.123456789" not in str(e.value) and "1e-2" not in str(e.value)
    with pytest.raises(SystemExit, match="cannot be read") as e:
        S3.load_config(env_of(tmp_path, "adapt", MUONH_S3_PLAN=str(tmp_path / "none.json")), ["copy"])
    assert "0.1234" not in str(e.value)


def test_the_driver_needs_world_size_1_and_37s_radii(tmp_path, monkeypatch, stub_probe):
    cfg = TA.s3_config(tmp_path / "out", "fixed", 131072000, batch=131072)
    monkeypatch.setattr(C, "_rank_world", lambda: (0, 2))
    with pytest.raises(SystemExit, match="world size 1, not 2"):
        driver_for(tmp_path, cfg)
    monkeypatch.setattr(C, "_rank_world", lambda: (0, 1))
    torch.manual_seed(0)
    with pytest.raises(SystemExit, match="radii of .* matrices are not #37's ratios"):
        driver_for(tmp_path, TA.s3_config(tmp_path / "out2", "fixed", 131072000, batch=131072), model=T37.Tiny72())
    ev = [json.loads(x) for x in (tmp_path / "out2" / S3.EVENTS_FILE).read_text().splitlines()]
    assert ev[0]["kind"] == "radius" and ev[0]["radius_ok"] is False


# ----------------------------------------------------------------------------- 11. leaks (decisions 94, 96, 107, 108)

THETA, N_MARK, M_MARK, SQ_MARK = "0.123456789", 987654.321, 0.000123456, 1234.5678
OPEN_FILES = ("hparams.json", "summary.json", S3.SUMMARY_FILE, S3.STEPS_FILE, S3.EVENTS_FILE)


def test_11_no_marker_in_the_open_files(check_scaled, monkeypatch):
    env = check_scaled
    S3._torch_parts()
    monkeypatch.setattr(COMP, "alg1_terms_R", lambda row, w, w_first=None: {"muonh_up": (N_MARK, M_MARK, None)})
    monkeypatch.setattr(COMP, "s1_d0_terms", lambda row: (N_MARK, M_MARK, None))

    def sqsums(self):
        return ([torch.tensor(SQ_MARK) for _ in self.all_named], [False] * len(self.all_named))
    monkeypatch.setattr(S3.ProbeDriver, "_sqsums", sqsums)
    plan = TA.write_plan(env.tmp / "plan.json", theta=THETA)
    plan_sha = hashlib.sha256(Path(plan).read_bytes()).hexdigest()
    w = env.work
    runs = {
        "adapt": TA.s3_config(w / "adapt" / "sweep", "adapt", TA.ALG1_T, estimator="muonh_up", plan=plan,
                              plan_key="theta", probe=True),
        "forced": TA.s3_config(w / "forced" / "sweep", "forced", TA.ONE_T, forced=TA.ONE, trace=True),
        "fixed": TA.s3_config(w / "fixed" / "sweep", "fixed", 10 * TA.B1S, batch=TA.B1S, probe=True,
                              save_steps=(10,), save_dir=str(w / "fixed" / "ckpt"))}
    lines = []
    for name, cfg in runs.items():
        ns = TA.run_new(env, name, cfg)
        lines += ns["lines"] + [S3.config_line(cfg)]
    marks = [THETA, json.dumps(N_MARK), json.dumps(M_MARK), "1.23456e-04", json.dumps(SQ_MARK), plan_sha,
             "987654", "1234.567"]
    texts = {}
    for name in runs:
        out = w / name / "sweep"
        for f in OPEN_FILES:
            if (out / f).is_file():
                texts[f"{name}/{f}"] = (out / f).read_text()
        for f in (out / x for x in ("hparams.json", "summary.json", S3.SUMMARY_FILE)):
            if f.is_file():
                texts[f"{name}/{f.name} open"] = json.dumps(S3.open_fields(json.loads(f.read_text())))
    save = torch.load(w / "fixed" / "ckpt" / "step000010.pt", weights_only=True)
    texts["save"] = json.dumps({k: v for k, v in save.items() if k not in ("model", "optimizers")})
    texts["lines"] = "\n".join(lines)
    # the ledger's own record after finish, as the job writes it for a sub-run (start's fields made up here)
    rid = L.run_id("alg1_up", 9)
    (w / "adapt" / "console.txt").write_text("logs/0f0f.txt\n" + "\n".join(lines) + "\n")
    rec = dict(run_id=rid, status="running", stage3_copy=True, tokens=TA.ALG1_T, sweep_out=str(w / "adapt" / "sweep"),
               console_path=str(w / "adapt" / "console.txt"), job_dir=str(w), work_dir=str(w / "adapt"),
               start_epoch=0.0, save_steps=None, plan_path=plan, plan_key="theta",
               env=dict(MUONH_S3_PLAN=plan, MUONH_S3_PLAN_KEY="theta"),
               **{k: f"x{k}" for k in ("protocol_revision", "role", "method", "horizon_ot", "seed_role", "seed",
                                       "gpu_model", "data_manifest_hash", "optimizer_config_hash", "lr_schedule_hash",
                                       "experiment")},
               global_sequences=1, tokens_per_update=1, model_parameters=1, planned_tokens=1, gpu_count=1,
               estimated_gpu_hours=1, hard_gpu_hour_cap=1)
    ledger_dir = env.tmp / "ledger"
    ledger_dir.mkdir()
    ML.write(ledger_dir / f"{rid}.json", rec, create=True)
    L.finish(ledger_dir, rid, torchrun_exit=0)
    texts["ledger"] = (ledger_dir / f"{rid}.json").read_text()
    texts["wandb"] = json.dumps(L.wandb_config(json.loads(texts["ledger"])))
    out, _ = CK.verify(w)
    texts["verify"] = json.dumps(out) + "\n".join(CK.summary_lines(out))
    for key, text in texts.items():
        for mark in marks:
            assert mark not in text, (key, mark)
    # the markers reached the closed files, so the test looked where they would show
    assert json.dumps(N_MARK) in (w / "adapt" / "sweep" / S3.ALG1_FILE).read_text()
    assert json.dumps(float(torch.tensor(SQ_MARK))) in (w / "forced" / "sweep" / S3.TRACE_FILE).read_text()
    assert plan_sha in (w / "adapt" / "sweep" / S3.PLAN_REF_FILE).read_text()
    assert THETA not in (w / "adapt" / "sweep" / S3.PLAN_REF_FILE).read_text()
    hp = json.loads((w / "adapt" / "sweep" / "hparams.json").read_text())
    assert hp["plan_path"] == plan and hp["plan_key"] == "theta" and "theta" not in json.dumps(hp).replace(
        '"plan_key": "theta"', "")


def test_11_open_keys_pass_only_their_names():
    rec = {"finished": True, "theta": THETA, "n": N_MARK, "estimates": {}, "batch_sqsum": SQ_MARK, "plan_sha256": "x",
           "mode": "adapt"}
    assert S3.open_fields(rec) == {"finished": True, "mode": "adapt"}
    assert not {"theta", "n", "m", "estimates", "matrices", "batch_sqsum", "plan_sha256", "alg1", "B_next",
                "muonh_up", "s1_d0", "sq"} & set(S3.OPEN_KEYS_S3)
    assert not set(ML.CLOSED_KEYS) & set(S3.OPEN_KEYS_S3)


# ----------------------------------------------------------------------------- 13. the judges

def made_alg1(work, name, Bs, alg_rows, T, theta="0.5"):
    sub = work / name / "sweep"
    sub.mkdir(parents=True)
    plan = work / "plan.json"
    plan.write_text(json.dumps(dict(theta=theta)))
    rows = rows_of(Bs, T)
    (sub / S3.STEPS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (sub / S3.ALG1_FILE).write_text("".join(json.dumps(r) + "\n" for r in alg_rows))
    (sub / "hparams.json").write_text(json.dumps(dict(tokens=T, plan_path=str(plan), plan_key="theta",
                                                      estimator="muonh_up")))
    (sub / "summary.json").write_text(json.dumps(dict(tokens=T)))
    return rows


def alg_row(k, step, read, B_before, n, m, status="ok"):
    return dict(k=k, step=step, read=read, m=2 * k, block=2 * k - 1, point_status=status, radius_ok=True,
                B_before=B_before, muonh_up=dict(n=n, m=m))


def test_13_iii_unconfirmed_when_b_never_changes_and_failures(tmp_path):
    T, B = 393_216_000, 131072
    Bs = [B] * (T // B)
    rows = made_alg1(tmp_path, "alg1_up", Bs, [alg_row(1, 1000, 131072000, B, 1.0, None),
                                               alg_row(2, 2000, 262144000, B, 1.0, None)], T)
    assert rows[-1]["read"] + rows[-1]["B_actual"] == T
    got = CK.check_alg1(tmp_path, "alg1_up")
    assert got["verdict"] == "unconfirmed" and got["n_changes"] == 0 and got["probe_status"] == {"ok": 2}
    # B to 4x after point 1 by next_batch, as the record says: pass
    n, m = 1e6, 1.0
    Bs = [B] * 1000 + [2097152] * ((T - 1000 * B) // 2097152)
    good = [alg_row(1, 1000, 131072000, B, n, m), alg_row(2, 1063, 1000 * B + 63 * 2097152, 2097152, n, m)]
    shutil.rmtree(tmp_path / "alg1_up")
    made_alg1(tmp_path, "alg1_up", Bs, good, T)
    assert CK.check_alg1(tmp_path, "alg1_up")["verdict"] == "pass"
    # the record's n and m give 2^k... but the run used another B: fail
    shutil.rmtree(tmp_path / "alg1_up")
    made_alg1(tmp_path, "alg1_up", Bs, [alg_row(1, 1000, 131072000, B, 1.0, 1.0), good[1]], T)
    assert "B after a probe" in CK.check_alg1(tmp_path, "alg1_up")["reasons"]
    # a change outside a probe and a decrease
    shutil.rmtree(tmp_path / "alg1_up")
    bad = [B] * 1000 + [2097152] * 10 + [1048576] * 3 + [2097152] * ((T - 1000 * B - 13 * 2097152 + 1048576 * 0) //
                                                                    2097152)
    made_alg1(tmp_path, "alg1_up", bad, good, T)
    why = CK.check_alg1(tmp_path, "alg1_up")["reasons"]
    assert "B_sched decreased" in why and "change outside a probe" in why


def test_13_the_overall_exit_codes(tmp_path, monkeypatch):
    def parts(*verdicts):
        return tuple((f"p{i}", (lambda v: lambda w: CK.part(v))(v)) for i, v in enumerate(verdicts))
    monkeypatch.setattr(CK, "RECORD_ONLY", ())
    monkeypatch.setattr(CK, "CLOCK_SUBS", ())
    for verdicts, code in ((("pass", "pass"), 0), (("pass", "unconfirmed"), 2), (("pass", "missing"), 2),
                           (("fail", "unconfirmed"), 1), (("pass", "fail"), 1)):
        monkeypatch.setattr(CK, "PARTS", parts(*verdicts))
        out, got = CK.verify(tmp_path)
        assert got == code and out["exit"] == code and out["verdict"] == {0: "pass", 1: "fail", 2: "ask"}[code]
    monkeypatch.setattr(CK, "PARTS", (("p", lambda w: (_ for _ in ()).throw(KeyError("x"))),))
    out, got = CK.verify(tmp_path)
    assert got == 2 and out["parts"]["p"]["verdict"] == "missing"


def test_13_an_empty_job_directory_is_asked_about(tmp_path):
    out, code = CK.verify(tmp_path)
    assert code == 2 and all(p["verdict"] == "missing" for p in out["parts"].values())
    assert CK.main(["verify", str(tmp_path), "--out", str(tmp_path / "s3_check.json")]) == 2
    assert json.loads((tmp_path / "s3_check.json").read_text())["exit"] == 2


def test_13_det_judges_catch_a_field_off(check_scaled):
    env = check_scaled
    w = env.work
    TA.run_old(env, "det_s2", TA.B1S, TA.DET_K, HP.TABLE["dang"][524288],
               C.Config("dang", "steps", "off", "off", (5, 10), "keep"), (10,))
    TA.run_new(env, "det_s3", TA.s3_config(w / "det_s3" / "sweep", "fixed", TA.DET_K * TA.B1S, batch=TA.B1S,
                                           probe=True, save_steps=(10,), save_dir=str(w / "det_s3" / "ckpt")))
    assert CK.check_det(w)["verdict"] == "pass"
    sweep = w / "det_s3" / "sweep"

    def tamper(name, fn):
        path = sweep / name
        old = path.read_text()
        rows = [json.loads(x) for x in old.splitlines()]
        fn(rows)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        got = CK.check_det(w)
        path.write_text(old)
        return got["reasons"]

    def last_digit(rows):
        r = next(r for r in rows if r.get("kind") == "eval" and r["step"] == 5)
        r["val_loss"] = math.nextafter(r["val_loss"], 0)
    assert tamper("metrics.jsonl", last_digit) == ["metrics rows"]
    assert tamper("metrics.jsonl", lambda rows: rows.pop(next(i for i, r in enumerate(rows)
                                                               if r.get("kind") == "grad"))) == ["metrics rows"]
    assert tamper("cbs_probe.jsonl", lambda rows: rows[0].update(lr_mult=rows[0]["lr_mult"] + 1e-12)) == ["probe row"]
    assert tamper("cbs_probe.jsonl", lambda rows: rows[0].update(seconds={}, first_call=None, alg1={})) == []
    assert tamper(S3.ALG1_FILE, lambda rows: rows[0]["muonh_up"].update(n=rows[0]["muonh_up"]["n"] * (1 + 1e-15))) \
        == ["composite"]


# ----------------------------------------------------------------------------- det-run (decision 112)

TARGET_OK = "import sys\nfrom pathlib import Path\nimport os\nPath(os.environ['SWEEP_OUT']).mkdir()\n" \
            "print('argv', sys.argv)\n"


@pytest.fixture
def det_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *a, **kw: calls.append(("det", a, kw)))
    monkeypatch.setattr(torch, "manual_seed", lambda s: calls.append(("seed", s)))
    return calls


@pytest.mark.parametrize("cublas", [None, "", ":16:8", ":4096:2"])
def test_det_run_a_needs_cublas(tmp_path, det_calls, cublas):
    env = {} if cublas is None else dict(CUBLAS_WORKSPACE_CONFIG=cublas)
    with pytest.raises(SystemExit, match=":4096:8 expected"):
        CK.det_run(tmp_path / "t.py", env)
    assert det_calls == []


def test_det_run_b_the_order(tmp_path, det_calls, monkeypatch):
    monkeypatch.setattr(CK.runpy, "run_path", lambda path, run_name: det_calls.append(("run", path, run_name,
                                                                                       list(sys.argv))))
    monkeypatch.setattr(sys, "argv", ["x", "det-run", "t"])
    target = tmp_path / "t.py"
    target.write_text("")
    assert CK.det_run(target, dict(CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_OUT=str(tmp_path / "o"))) == 0
    assert det_calls == [("det", (True,), dict(warn_only=False)), ("seed", 1),
                         ("run", str(target), "__main__", [str(target)])]


@pytest.mark.parametrize("body, raises", [("raise SystemExit(0)\n", SystemExit), ("raise SystemExit(3)\n", SystemExit),
                                          ("raise RuntimeError('x')\n", RuntimeError), ("", None)])
def test_det_run_c_the_targets_exit_passes(tmp_path, det_calls, monkeypatch, body, raises):
    target = tmp_path / "t.py"
    target.write_text(TARGET_OK + body)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setenv("SWEEP_OUT", str(tmp_path / "o"))  # the target's own environment
    env = dict(CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_OUT=str(tmp_path / "o"))
    if raises is None:
        assert CK.det_run(target, env) == 0
    else:
        with pytest.raises(raises) as e:
            CK.det_run(target, env)
        if raises is SystemExit:
            assert e.value.code == int(body.split("(")[1].split(")")[0])
    assert (tmp_path / "o" / CK.META_FILE).is_file()  # written also when the target raises


def test_det_run_d_the_meta(tmp_path, det_calls, monkeypatch):
    target = tmp_path / "t.py"
    target.write_text(TARGET_OK + f"Path(os.environ['SWEEP_OUT'], 'plan_seen').write_text({THETA!r})\n")
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setenv("SWEEP_OUT", str(tmp_path / "o"))
    CK.det_run(target, dict(CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_OUT=str(tmp_path / "o")))
    meta = json.loads((tmp_path / "o" / CK.META_FILE).read_text())
    assert set(meta) == {"target", "target_sha256", "seed", "deterministic", "cublas_workspace_config", "torch",
                         "backend", "start_time", "end_time"}
    assert meta["target_sha256"] == S.sha256_file(target) and meta["seed"] == 1
    assert meta["cublas_workspace_config"] == ":4096:8" and meta["torch"] == torch.__version__
    assert THETA not in json.dumps(meta) and set(meta) <= set(S3.OPEN_KEYS_S3)
    # rank 0 only
    monkeypatch.setenv("SWEEP_OUT", str(tmp_path / "o2"))
    CK.det_run(tmp_path / "t.py", dict(CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_OUT=str(tmp_path / "o2"), RANK="1"))
    assert (tmp_path / "o2").is_dir() and not (tmp_path / "o2" / CK.META_FILE).exists()


# ----------------------------------------------------------------------------- fused (decision 113)

def test_fused_on_the_cpu_and_its_fields(tmp_path):
    out = CK.fused_check("cpu")
    assert out["verdict"] == "pass" and len(out["comparisons"]) == 9 and all(c["passed"] for c in out["comparisons"])
    assert out["exp_avg_dtype"] == {"a": "float32", "b_g0": "bfloat16", "b_g1": "float32", "b_g2": "float32"}
    assert out["code_sha256"] == S.sha256_file(REPO / "scripts" / "track3_muonh_s3_check.py")
    assert (out["seed"], out["gpu"], out["torch"]) == (20261030, "cpu", torch.__version__)
    assert out["start_time"] and out["end_time"]
    dp = out["comparisons"][-1]
    assert dp["rel_current"] <= 1e-3 and dp["rel_first_betas"] >= 0.1 and dp["rel_product"] >= 0.1
    assert round(dp["rel_first_betas"], 2) == 4.99 and round(dp["rel_product"], 2) == 0.96
    assert CK.main(["fused", "--out", str(tmp_path / "f.json"), "--device", "cpu"]) == 0
    assert json.loads((tmp_path / "f.json").read_text())["verdict"] == "pass"


def test_fused_fails_when_the_betas_do_not_change(monkeypatch):
    monkeypatch.setattr(CK, "FUSED_BETAS", ((0.8, 0.993629), (0.8, 0.993629)))
    out = CK.fused_check("cpu")
    assert out["verdict"] == "fail" and not any(c["passed"] for c in out["comparisons"][:-1])


# ----------------------------------------------------------------------------- the check job's ledger (sec. 10 K)

def test_ledger_names_cap_and_settings():
    assert L.cap_hours() == 4 and L.JOB_NAME == "exp03-todo9-s3-check"
    assert list(L.SUB_RUNS) == ["det_s2", "det_s3", "det_q_s2", "det_q_s3", "jump_on", "jump_off", "one_on",
                                "one_off", "simple_neg", "simple_stop", "alg1_up", "alg1_s1"]
    for sub in L.SUB_RUNS:
        rid = L.run_id(sub, 50123456)
        assert rid == f"exp03-step5-muonh-s3_check_{sub}_j50123456" and len(rid) <= 64
        assert L.ledger_path("/x", rid).name == f"{rid}.json"
    with pytest.raises(L.LedgerError):
        L.run_id("fused_beta", 1)
    tokens = {s: L.tokens_of(s) for s in L.SUB_RUNS}
    assert tokens["det_s2"] == tokens["det_s3"] == (157_286_400, 524288)
    assert tokens["det_q_s2"] == tokens["det_q_s3"] == (39_321_600, 131072)
    assert tokens["jump_on"] == (288_358_400, 131072) and tokens["one_on"] == (209_715_200, 131072)
    assert tokens["simple_neg"] == (131_072_000, 262144) and tokens["simple_stop"] == (131_072_000, 131072)
    assert tokens["alg1_up"] == (393_216_000, 131072)
    assert L.CHECK_PLAN == {"theta": "0.01", "t0_neg": "-0.1", "t0_stop": "0.35"}
    assert sum(s["minutes"] for s in L.SUB_RUNS.values()) == 15 + 15 + 8 + 8 + 13 + 13 + 10 + 10 + 8 + 8 + 17 + 17


def test_ledger_settings_are_sec_7_1s_and_load_in_the_copy(tmp_path):
    """Each stage-3 sub-run's settings load in track3_muonh_s3 (the stage-2 ones in its own settings)."""
    plan = tmp_path / "check_plan.json"
    plan.write_text(json.dumps(L.CHECK_PLAN))
    for sub, spec in L.SUB_RUNS.items():
        env = dict(spec["env"], SWEEP_OUT=str(tmp_path / sub / "sweep"))
        if "SWEEP_SAVE_STEPS" in env:
            env["SWEEP_SAVE_DIR"] = str(tmp_path / sub / "ckpt")
        if spec["code"] == L.COPY_S2:
            cfg, ccfg = S.load_config(env, ["copy"]), C.load_config(env)
            assert cfg.train_steps == 300 and ccfg.setting == "dang" and cfg.record
            continue
        if spec.get("plan"):
            env["MUONH_S3_PLAN"] = str(plan)
        cfg = S3.load_config(env, ["copy"])
        assert (cfg.tokens, S3.start_batch(cfg)) == L.tokens_of(sub)
    jump = S3.load_config(dict(L.SUB_RUNS["jump_on"]["env"], SWEEP_OUT=str(tmp_path / "j")), ["c"])
    assert [p[0] for p in jump.forced] == [0, 131_072_000, 141_557_760, 162_529_280, 204_472_320]
    assert jump.trace and jump.normalize and not S3.load_config(dict(L.SUB_RUNS["jump_off"]["env"],
                                                                     SWEEP_OUT=str(tmp_path / "k")), ["c"]).normalize


@pytest.fixture
def project(tmp_path, monkeypatch):
    p = SimpleNamespace(root=tmp_path / "project")
    p.data = p.root / "data" / "track3" / "fineweb10B"
    p.data.mkdir(parents=True)
    for k, n in enumerate(T37.REAL_COUNTS, 1):
        (p.data / f"fineweb_train_{k:06d}.bin").write_bytes(T9.header(n))
    p.manifest = p.root / "data" / "track3" / "manifest_103.json"
    p.manifest.write_text("{}\n")
    p.ledger = p.root / "ledger" / "runs"
    p.ledger.mkdir(parents=True)
    p.work = p.root / "runs" / "exp03" / "exp03-todo9-s3-check_j77"
    (p.work / "data").mkdir(parents=True)
    (p.work / "data" / "fineweb10B").symlink_to(p.data)
    (p.work / "pip_freeze.txt").write_text("torch==2.14.0\n")
    (p.work / "check_plan.json").write_text(json.dumps(L.CHECK_PLAN))
    return p


def sub_env(p, sub):
    d = p.work / sub
    env = dict(L.SUB_RUNS[sub]["env"], SWEEP_OUT=str(d / "sweep"), TORCHINDUCTOR_CACHE_DIR=str(d / "inductor_cache"),
               TRITON_CACHE_DIR=str(d / "triton_cache"))
    if "SWEEP_SAVE_STEPS" in env:
        env["SWEEP_SAVE_DIR"] = str(d / "ckpt")
    if L.SUB_RUNS[sub].get("plan"):
        env["MUONH_S3_PLAN"] = str(p.work / "check_plan.json")
    return env


def start(p, sub, **kw):
    args = dict(env=sub_env(p, sub), cublas=":4096:8" if L.SUB_RUNS[sub]["det"] else None, gpu_clock_query="q")
    args.update(kw)
    rec = L.start_record(p.ledger, sub, "77", "abc", "H100", 4, p.manifest, {"torch": "2.14.0"},
                         p.work / "pip_freeze.txt", p.work / sub, "w001", **args)
    return L.start(p.ledger, rec), rec


def test_ledger_start_and_its_refusals(project):
    p = project
    path, rec = start(p, "det_s3")
    assert rec["role"] == "step5_muonh_s3_check" and rec["method"] == "muonh_s3" and rec["seed"] == "det-run:1"
    assert rec["launcher"] == "scripts/track3_muonh_s3_check.py det-run" and rec["mode"] == "det"
    assert rec["planned_tokens"] == 157_286_400 and rec["reserved_shards"][0]["index"] == 95
    assert set(rec["code_sha256"]) == set(L.CODE_FILES_S3) and "plan_sha256" not in rec
    _, rec = start(p, "alg1_up")
    assert rec["plan_path"].endswith("check_plan.json") and rec["plan_key"] == "theta" and rec["seed"] == "torch_default"
    assert "0.01" not in json.dumps(rec)
    with pytest.raises(L.LedgerError, match="exists"):
        start(p, "det_s3")
    with pytest.raises(L.LedgerError, match="CUBLAS_WORKSPACE_CONFIG is None"):
        start(p, "det_q_s3", cublas=None)
    with pytest.raises(L.LedgerError, match="CUBLAS_WORKSPACE_CONFIG is ':4096:8'"):
        start(p, "jump_on", cublas=":4096:8")
    with pytest.raises(L.LedgerError, match="runs with"):
        start(p, "jump_on", env=dict(sub_env(p, "jump_on"), MUONH_S3_NORMALIZE="off"))
    with pytest.raises(L.LedgerError, match="SWEEP_OUT is"):
        start(p, "one_on", env=dict(sub_env(p, "one_on"), SWEEP_OUT=str(p.work / "x")))
    with pytest.raises(L.LedgerError, match="time limit"):
        L.start_record(p.ledger, "one_on", "77", "abc", "H100", 3, p.manifest, {"t": 1}, p.work / "pip_freeze.txt",
                       p.work / "one_on", "w", env=sub_env(p, "one_on"))
    (p.work / "check_plan.json").write_text(json.dumps(dict(L.CHECK_PLAN, theta="0.02")))
    with pytest.raises(L.LedgerError, match="not sec. 7.1's made-up plan"):
        start(p, "simple_neg")
    assert [x["run_id"] for x in L.load_all(p.ledger)] == [L.run_id("alg1_up", 77), L.run_id("det_s3", 77)]
    with pytest.raises(L.LedgerError, match="running"):
        L.precheck(p.ledger)


def finish_outputs(p, sub, summary, hparams=None, s3=None, meta=None, closed=True):
    out = p.work / sub / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "hparams.json").write_text(json.dumps(hparams or dict(mode="x", theta=THETA)))
    if s3 is not None:
        (out / S3.SUMMARY_FILE).write_text(json.dumps(s3))
    if meta is not None:
        (out / "det_run_meta.json").write_text(json.dumps(meta))
    if closed:
        for f in ("metrics.jsonl", S3.ALG1_FILE, "cbs_probe.jsonl"):
            (out / f).write_text(json.dumps(dict(n=N_MARK)) + "\n")
    (p.work / "logs").mkdir(exist_ok=True)
    log = p.work / "logs" / "0f0f-1a.txt"
    log.write_text("code\n")
    (p.work / sub / "console.txt").write_text("logs/0f0f-1a.txt\nstep:1 train_time:1s step_avg:1ms\n")
    (p.work / sub / "gpu_memory.csv").write_text("t, 1024, 81559, 0\nt, 40123, 81559, 97\n")


def test_ledger_finish_record_close_and_upload(project, monkeypatch):
    p = project
    path, rec = start(p, "alg1_up")
    finish_outputs(p, "alg1_up", dict(finished=True, tokens=393_216_000, val_loss_all_finite=True, final_val_loss=3.9,
                                      config={"x": 1}), s3=dict(n_probes=2, n_errors=0, B_next=1))
    assert L.finish(p.ledger, rec["run_id"], torchrun_exit=0) == (rec["run_id"], "complete")
    got = json.loads(path.read_text())
    assert got["open_fields"] == {"hparams.json": {"mode": "x"}, "summary.json": dict(
        finished=True, tokens=393_216_000, val_loss_all_finite=True, final_val_loss=3.9), S3.SUMMARY_FILE: dict(
        n_probes=2, n_errors=0)}
    assert got["track3_log_path"].endswith("logs/0f0f-1a.txt") and got["gpu_memory_used_max_mib"] == 40123
    assert got["consumed_tokens"] == 393_216_000 and THETA not in path.read_text()
    with pytest.raises(L.LedgerError, match="not running"):
        L.finish(p.ledger, rec["run_id"], torchrun_exit=0)
    assert L.record(p.ledger, rec["run_id"], check_exit=2, check_path="c.json") == dict(check_exit=2, check_path="c.json")
    with pytest.raises(L.LedgerError, match="written already"):
        L.record(p.ledger, rec["run_id"], check_exit=0)
    closed = L.close(p.ledger, rec["run_id"])
    with tarfile.open(closed["closed_path"]) as tar:
        assert sorted(tar.getnames()) == sorted(f"sweep/{f}" for f in ("metrics.jsonl", S3.ALG1_FILE, "cbs_probe.jsonl"))
    sent = []
    fake = SimpleNamespace(init=lambda **kw: sent.append(kw) or SimpleNamespace(
        summary={}, url="https://wandb/x", finish=lambda: None))
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert L.upload(p.ledger, rec["run_id"]) == 0
    assert sent[0]["config"] == dict(status="complete", open=got["open_fields"]) and sent[0]["id"] == rec["run_id"]
    assert sent[0]["group"] == "exp03-step5-muonh-s3" and sent[0]["job_type"] == "step5_muonh_s3_check"
    assert L.upload(p.ledger, rec["run_id"]) == 2  # sent already


@pytest.mark.parametrize("case, status, detail", [
    ("diverged", "failed", "diverged"), ("short", "failed", "failed"), ("exit", "failed", "failed"),
    ("cap", "stopped", "failed"), ("old", "complete", "complete")])
def test_ledger_finish_statuses(project, case, status, detail):
    p = project
    sub = "det_s2" if case == "old" else "one_on"
    _, rec = start(p, sub)
    T = rec["tokens"]
    summary = dict(finished=True, tokens=T, val_loss_all_finite=True, final_val_loss=3.5)
    if case == "diverged":
        summary["val_loss_all_finite"] = False
    elif case == "short":
        summary["tokens"] = T - 65536
    elif case == "cap":  # the copy was stopped by SIGTERM: its summary is the one of exit
        summary.update(finished=False, tokens=T // 2)
    elif case == "old":
        summary = dict(finished=True, final_val_loss=3.5, val_loss_all_finite=True, train_steps=300,
                       batch_tokens=524288)
    finish_outputs(p, sub, summary, meta=dict(seed=1, deterministic=True) if case == "old" else None)
    got = L.finish(p.ledger, rec["run_id"], torchrun_exit=1 if case == "exit" else 0, stopped_cap=case == "cap")
    led = json.loads(L.ledger_path(p.ledger, rec["run_id"]).read_text())
    assert got[1] == status and led["status_detail"] == detail and led["diverged"] is (case == "diverged")
    if case == "old":
        assert led["consumed_tokens"] == 157_286_400 and led["open_fields"]["det_run_meta.json"] == dict(
            seed=1, deterministic=True)


def test_ledger_not_started_and_closed_fields(project, monkeypatch):
    p = project
    _, rec = start(p, "one_off")
    assert L.finish(p.ledger, rec["run_id"], not_started=True)[1] == "stopped"
    _, rec = start(p, "jump_off")
    finish_outputs(p, "jump_off", dict(finished=True, tokens=288_358_400, val_loss_all_finite=True))
    L.finish(p.ledger, rec["run_id"], torchrun_exit=0)
    path = L.ledger_path(p.ledger, rec["run_id"])
    led = json.loads(path.read_text())
    led["open_fields"]["summary.json"]["estimates"] = {"x": 1}
    path.write_text(json.dumps(led))
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kw: pytest.fail("sent")))
    assert L.upload(p.ledger, rec["run_id"]) == 2  # a ledger with a closed field is not sent
    assert json.loads(path.read_text())["wandb_status"] == "not_attempted"
    # and the config filters each file's fields again by OPEN_KEYS_S3
    assert "estimates" not in json.dumps(L.wandb_config(led))


def test_ledger_is_standard_library_only_and_its_cli(tmp_path):
    for module in ("track3_muonh_s3_ledger", "track3_muonh_s3", "track3_muonh_s3_check"):
        code = f"import sys; sys.path.insert(0, 'scripts'); import {module}; print('torch' in sys.modules)"
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "False", module
    led = [sys.executable, "-B", "scripts/track3_muonh_s3_ledger.py"]
    out = subprocess.run(led + ["env", "--sub-run", "jump_on"], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == [f"{k}={v}" for k, v in L.SUB_RUNS["jump_on"]["env"].items()]
    subprocess.run(led + ["check-plan", "--out", str(tmp_path / "p.json")], cwd=REPO, check=True, capture_output=True)
    assert json.loads((tmp_path / "p.json").read_text()) == L.CHECK_PLAN
    out = subprocess.run(led + ["sub-runs"], cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()
    assert [x.split()[2] for x in out] == ["det"] * 4 + ["prod"] * 8


# ----------------------------------------------------------------------------- the job and submit scripts (sec. 7.3)

SCRIPTS = ("todo9_s3_check.sbatch", "todo9_s3_check_submit.sh")
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    scripts/track3_muonh_s3_ledger.py)
        [ "$2" = upload ] && { echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit 0; }
        [ "$2" = start ] && [ -n "$FAKE_START_FAIL" ] && [ "$4" = "$FAKE_START_FAIL" ] && exit 1 ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
# torchrun --standalone --nproc_per_node=1 [<check tool> det-run] <copy>: the files a sub-run writes, noted
FAKE_TORCHRUN = """#!REALPY
import json, os, sys, uuid
from pathlib import Path
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
keep = ("SWEEP_", "MUONH_", "PROBE_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
with open(project / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(),
                            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)})) + "\\n")
out = Path(os.environ["SWEEP_OUT"])
out.mkdir(parents=True)
log = Path("logs") / f"{uuid.uuid4()}.txt"
log.parent.mkdir(exist_ok=True)
log.write_text("code\\n" + "=" * 100 + "\\n")
print(log, flush=True)
if "MUONH_S3_TOKENS" in os.environ:
    T = int(os.environ["MUONH_S3_TOKENS"])
    summary = dict(finished=True, tokens=T, val_loss_all_finite=True, final_val_loss=3.5)
    (out / "s3_summary.json").write_text(json.dumps(dict(finished=True, n_errors=0)))
    (out / "s3_alg1.jsonl").write_text("{}\\n")
else:
    summary = dict(finished=True, final_val_loss=3.5, val_loss_all_finite=True)
(out / "summary.json").write_text(json.dumps(summary))
(out / "hparams.json").write_text(json.dumps(dict(mode="x")))
(out / "metrics.jsonl").write_text("{}\\n")
sys.exit(0)
""".replace("REALPY", sys.executable)


class S3Tree(T9.Tree):
    """test_todo9_s0's tree moved to $HOME/soap-cbs-s3, with stage 3's scripts, the 103 shard headers and stand-ins
    for torchrun, nvidia-smi and python (the ledger's W&B upload is noted, never sent)."""

    def __init__(self, tmp):
        super().__init__(tmp)
        new = self.home / "soap-cbs-s3"
        self.repo.rename(new)
        self.repo = new
        for name in SCRIPTS:
            shutil.copy(EXP / name, self.repo / "experiments" / "exp03_track3_baseline" / name)
        data = self.project / "data" / "track3" / "fineweb10B"
        data.mkdir(parents=True)
        for k, n in enumerate(T37.REAL_COUNTS, 1):
            (data / f"fineweb_train_{k:06d}.bin").write_bytes(T9.header(n))
        envbin = self.project / "envs" / "soap" / "bin"
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "nvidia-smi", T9T.FAKE_NVIDIA_SMI)):
            path.write_text(body)
            path.chmod(0o755)
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "stage 3"], check=True)


@pytest.fixture
def tree(tmp_path):
    return S3Tree(tmp_path)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_syntax_and_the_tree_check(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0
    text = (EXP / name).read_text()
    assert 'WANT=$(cd "$HOME/soap-cbs-s3" 2> /dev/null && pwd -P || true)' in text
    assert ("stage 2 stays in ~/soap-cbs-muonh" in text) is name.endswith(".sh")
    if name.endswith(".sbatch"):
        lines = text.splitlines()
        for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out", "unset CUBLAS_WORKSPACE_CONFIG"]:
            assert line in lines, line
        assert 'case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac' in text
        assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in lines)


def test_the_job_dry_run(tree):
    res = tree.run("todo9_s3_check.sbatch", CAP_H="4", FAKE_LIMIT="4:00:00", FAKE_DF_KB="100000000")
    assert res.returncode == 0, res.stderr + res.stdout
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-s3-check_j{T9.JOB}"
    runs = T9.dry(res.stdout, "DRY_RUN: ")
    for sub, spec in L.SUB_RUNS.items():
        (line,) = [x for x in runs if x.startswith(f"DRY_RUN: {sub} run: cd {work} && env")]
        _, env, words = T9.env_words(line.split(": ", 2)[2].replace(f"cd {work}", f"cd {work}", 1))
        want = dict(spec["env"], SWEEP_OUT=f"{work}/{sub}/sweep", TORCHINDUCTOR_CACHE_DIR=f"{work}/{sub}/inductor_cache",
                    TRITON_CACHE_DIR=f"{work}/{sub}/triton_cache")
        if "SWEEP_SAVE_STEPS" in want:
            want["SWEEP_SAVE_DIR"] = f"{work}/{sub}/ckpt"
        if spec.get("plan"):
            want["MUONH_S3_PLAN"] = f"{work}/check_plan.json"
        if spec["det"]:
            want["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            assert "scripts/track3_muonh_s3_check.py" in " ".join(words) and "det-run" in words
        else:
            assert "det-run" not in words
        assert env == want, sub
        code = [i for i, x in enumerate(words) if x.endswith(spec["code"])]
        assert len(code) == 1 and words[code[0] + 1] == ">" and line.endswith(
            f" > {work}/{sub}/console.txt 2> {work}/{sub}/stderr.txt &")
        if spec["det"]:
            assert words[code[0] - 1] == "det-run"
    assert any("track3_muonh_s3_check.py fused" in x for x in runs) and any(" verify " in x for x in runs)
    assert "DRY_RUN: nothing was run" in res.stdout and not work.exists() and list(tree.ledger.iterdir()) == []


def test_the_job_runs_every_sub_run_in_the_job_directory(tree):
    res = tree.run("todo9_s3_check.sbatch", dry=False, CAP_H="4", FAKE_LIMIT="4:00:00", FAKE_DF_KB="100000000",
                   SLURM_JOB_NAME="exp03-todo9-s3-check")
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-s3-check_j{T9.JOB}"
    calls = [json.loads(x) for x in (tree.project / "torchrun_calls.txt").read_text().splitlines()]
    assert [Path(c["env"]["SWEEP_OUT"]).parent.name for c in calls] == list(L.SUB_RUNS)
    assert all(Path(c["cwd"]).resolve() == work.resolve() for c in calls)
    for c, (sub, spec) in zip(calls, L.SUB_RUNS.items()):
        assert ("det-run" in c["argv"]) is spec["det"] and ("CUBLAS_WORKSPACE_CONFIG" in c["env"]) is spec["det"]
    recs = L.load_all(tree.ledger)
    assert len(recs) == 12 and all(r["status"] == "complete" for r in recs), [r["status_note"] for r in recs]
    assert all(r["check_exit"] == 2 and r["tree_clean_at_end"] is True and r["closed_sha256"] for r in recs)
    assert all(r["track3_log_path"] and Path(r["track3_log_path"]).parent == work / "logs" for r in recs)
    uploads = (tree.project / "upload_calls.txt").read_text().splitlines()
    assert len(uploads) == 12
    assert json.loads((work / "check_plan.json").read_text()) == L.CHECK_PLAN
    assert json.loads((work / "s3_check.json").read_text())["exit"] == 2
    assert res.returncode == 1  # verify asks (the stand-in's records are not the copies')
    assert "overall: ask (exit 2)" in res.stdout


def test_a_failed_start_ends_the_sub_runs_and_the_job_still_closes_the_others(tree):
    res = tree.run("todo9_s3_check.sbatch", dry=False, CAP_H="4", FAKE_LIMIT="4:00:00", FAKE_DF_KB="100000000",
                   SLURM_JOB_NAME="exp03-todo9-s3-check", FAKE_START_FAIL="jump_on")
    assert res.returncode == 1 and "the ledger of jump_on could not be started" in res.stderr
    calls = [json.loads(x) for x in (tree.project / "torchrun_calls.txt").read_text().splitlines()]
    assert [Path(c["env"]["SWEEP_OUT"]).parent.name for c in calls] == list(L.SUB_RUNS)[:4]
    recs = L.load_all(tree.ledger)
    assert sorted(r["sub_run"] for r in recs) == sorted(list(L.SUB_RUNS)[:4])
    assert all(r["status"] == "complete" and r["check_exit"] == 2 and r["closed_sha256"] for r in recs)
    assert len((tree.project / "upload_calls.txt").read_text().splitlines()) == 4


def test_the_submit_checks_the_cost_and_the_queue(tree):
    sacct = ("100|exp03-todo9-s3-check|02:00:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1\n"
             "101|exp03-todo9-s2-lr-mu0950-x0707-B524288-K3250|09:00:00|gres/gpu:h100-80=1")
    res = tree.run("todo9_s3_check_submit.sh", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    assert ("cost of stage 3: spent 4.00 SU (sacct, JobName exp03-todo9-s3-*) + queued caps 0.00 SU + this job 8 SU "
            "= 12.00 SU (limit 200, decision 99)") in res.stdout
    assert T9.dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-s3-check --time=04:00:00 --export=ALL,CAP_H=4 "
        "experiments/exp03_track3_baseline/todo9_s3_check.sbatch"]
    res = tree.run("todo9_s3_check_submit.sh", FAKE_SACCT="100|exp03-todo9-s3-x|96:00:00|gres/gpu:h100-80=1")
    assert res.returncode == 0 and "= 200.00 SU (limit 200" in res.stdout  # at the limit: submitted
    res = tree.run("todo9_s3_check_submit.sh", FAKE_SACCT="100|exp03-todo9-s3-x|96:00:36|gres/gpu:h100-80=1")
    assert res.returncode == 1 and "above the stage-3 limit of 200 SU" in res.stderr
    res = tree.run("todo9_s3_check_submit.sh", FAKE_QUEUE="9 exp03-todo9-s3-check PENDING 0:00 4:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    res = tree.run("todo9_s3_check_submit.sh", HOME=str(tree.tmp))
    assert res.returncode == 1 and "not $HOME/soap-cbs-s3" in res.stderr
    assert tree.calls() == []


# ----------------------------------------------------------------------------- CLAUDE.md, the spec, the kept files

def at_base(rel):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "show", f"{BASE}:{rel}"],
                          capture_output=True, check=True).stdout.decode()


def test_the_spec_is_the_one_given():
    """The body (sec. 0-11) is the 173 lines given; revision 1 follows a blank line, revision 2 (2026-11-02) follows
    revision 1, and revision 3 (2026-11-09) follows revision 2. The whole is the spec with revision 3 added: a later
    change of the spec changes these two values too."""
    data = SPEC.read_bytes()
    lines = data.splitlines(keepends=True)
    assert hashlib.sha256(b"".join(lines[:173])).hexdigest() == SPEC_SHA
    rest = b"".join(lines[173:]).decode()
    assert rest.startswith("\n## 12. 改定1（")
    assert rest.count("\n## 13. 改定2（") == 1 and rest.index("\n## 13. 改定2（") > 0
    assert rest.count("\n## 14. 改定3（") == 1 and rest.index("\n## 14. 改定3（") > rest.index("\n## 13. 改定2（")
    assert hashlib.sha256(data).hexdigest() == "21a0b21f1c04d88f35099b31c7181d7bb16030be35238b210c41c09f1d13f084"
    assert len(lines) == 207


PREV5 = "Stream M's stage 2 (decided 2026-10-29, spec 11-3b) "
PREV10 = "- A fifth working tree on Bridges-2, "


def lines_of_sec_9():
    """The two lines sec. 9 quotes: (the sec-5 line, the sec-10 line)."""
    sec9 = SPEC.read_text().split("\n## 9.", 1)[1].split("\n## 10.", 1)[0]
    quotes = re.findall(r"「(.*?)」", sec9)
    (line5,) = [q for q in quotes if q.startswith("Stream M's stage 3")]
    (line10,) = [q for q in quotes if q.startswith("A sixth working tree")]
    return line5, "- " + line10


def check_claude_md_s3(new, line5, line10):
    """Revisions 2 and 3 of the spec: other streams may add lines to CLAUDE.md, so neither the number of lines nor the
    line after the sec-10 line is looked at, and they may change lines already there, so the base's lines are not
    looked at either (revision 3). Only the two lines, their sections and the line right before each are."""
    assert new.count(line5) == 1 and new.count(line10) == 1, f"count: {new.count(line5)}, {new.count(line10)}"
    i, j = new.index(line5), new.index(line10)
    heads = {h: [k for k, x in enumerate(new) if x.startswith(h)] for h in ("## 5.", "## 6.", "## 10.")}
    # One heading each, so that "the section" names one range.
    assert all(len(at) == 1 for at in heads.values()), f"headings: {heads}"
    (h5,), (h6,), (h10,) = heads.values()
    assert h5 < i < h6, f"sec 5: line {i}, headings {h5}, {h6}"
    assert h10 < j, f"sec 10: line {j}, heading {h10}"
    assert new[i - 1].startswith(PREV5), f"before the sec-5 line: {new[i - 1][:60]}"
    assert new[j - 1].startswith(PREV10), f"before the sec-10 line: {new[j - 1][:60]}"
    assert "\u2014" not in line5 + line10, "em dash"


def test_claude_md_keeps_its_lines_and_has_the_two_lines_of_sec_9():
    check_claude_md_s3((REPO / "CLAUDE.md").read_text().splitlines(), *lines_of_sec_9())


def made_up_claude_md_s3(case):
    """(the current CLAUDE.md changed as case says, in memory only; the sec-5 line; the sec-10 line)."""
    line5, line10 = lines_of_sec_9()
    lines = (REPO / "CLAUDE.md").read_text().splitlines()
    i, j = lines.index(line5), lines.index(line10)
    assert i < j
    wb = [k for k, x in enumerate(lines) if x.startswith("W&B: entity ")][0]
    old = at_base("CLAUDE.md").splitlines()
    assert old.count(lines[wb]) == 1 and lines[wb] != lines[wb + 1] and lines[wb + 1] in old
    other5 = "Exception for another stream (made up): the W&B group is `exp03-other`."
    other10 = "- A seventh working tree on Bridges-2, `~/soap-cbs-other` (made up), pull only."
    if case == "others-after-m":
        lines.insert(j + 1, other10)
        lines.insert(i + 1, other5)
    elif case == "a-line-between-sec-5-and-its-previous":
        lines.insert(i, other5)
    elif case == "a-line-between-sec-10-and-its-previous":
        lines.insert(j, other10)
    elif case == "the-sec-5-line-gone":
        del lines[i]
    elif case == "the-sec-10-line-twice":
        lines.insert(j + 1, line10)
    elif case == "a-line-of-the-base-gone":
        del lines[wb]
    elif case == "two-lines-of-the-base-swapped":
        lines[wb], lines[wb + 1] = lines[wb + 1], lines[wb]
    elif case == "line-4-changed":
        assert lines[3].startswith("Paper target:")
        lines[3] = "Paper target: a made-up venue with a made-up deadline."
    elif case == "the-line-before-the-sec-10-line-changed":
        assert lines[j - 1].startswith(PREV10)
        lines[j - 1] = "- The fifth" + lines[j - 1][len("- A fifth"):]
    elif case == "an-em-dash-in-the-sec-5-line":
        # In the quote of sec. 9 too: otherwise the line fails the count, not the em-dash check.
        line5 = line5.replace(" (decided", " \u2014 (decided", 1)
        lines[i] = line5
    else:
        assert case == "now", case
    return lines, line5, line10


@pytest.mark.parametrize("case, fails_at", [
    ("now", None),
    ("others-after-m", None),
    ("a-line-between-sec-5-and-its-previous", "before the sec-5 line"),
    ("a-line-between-sec-10-and-its-previous", "before the sec-10 line"),
    ("the-sec-5-line-gone", "count"),
    ("the-sec-10-line-twice", "count"),
    ("a-line-of-the-base-gone", None),
    ("two-lines-of-the-base-swapped", None),
    ("line-4-changed", None),
    ("the-line-before-the-sec-10-line-changed", "before the sec-10 line"),
    ("an-em-dash-in-the-sec-5-line", "em dash")])
def test_the_claude_md_check_on_made_up_files(case, fails_at):
    """Item 3 of revisions 2 and 3 of the spec. A failing case must fail at the check it is about."""
    lines, line5, line10 = made_up_claude_md_s3(case)
    assert (lines == (REPO / "CLAUDE.md").read_text().splitlines()) == (case == "now")
    if fails_at is None:
        check_claude_md_s3(lines, line5, line10)
    else:
        with pytest.raises(AssertionError, match=f"^{re.escape(fails_at)}"):
            check_claude_md_s3(lines, line5, line10)


KEPT = ["scripts/track3_sweep37_tuned.py", "scripts/track3_sweep_common.py", "scripts/track3_muonh_hparams.py",
        "scripts/track3_sweep37_cbs.py", "scripts/track3_cbs_probe.py", "scripts/track3_cbs_estimators.py",
        "third_party/modded_nanogpt/track3_37_muonh.py", "scripts/track3_muonh_blind_check.py",
        "scripts/track3_muonh_s2_check.py", "scripts/track3_muonh_check.py", "scripts/track3_muonh_s2_ledger.py",
        "scripts/track3_muonh_s2_plan.py", "scripts/upload_track3_muonh_wandb.py",
        "experiments/exp03_track3_baseline/todo9_s2_run.sbatch", "experiments/exp03_track3_baseline/todo9_s2_submit.sh",
        "tests/", "experiments/exp03_track3_baseline/results/"]
SHA_9 = {"scripts/track3_sweep37_tuned.py": "82e25267bf0fc4a1", "scripts/track3_sweep_common.py": "a2b14edab38b23c2",
         "scripts/track3_muonh_hparams.py": "3fc744b2f512cfe9", "scripts/track3_sweep37_cbs.py": "0eb59aa2ade88ad7",
         "scripts/track3_cbs_probe.py": "70503978f486d528", "scripts/track3_cbs_estimators.py": "ca8270a9005133c3",
         "third_party/modded_nanogpt/track3_37_muonh.py": "0e6bec478444692c",
         "scripts/track3_muonh_blind_check.py": "613c811a37b0ca6c", "scripts/track3_muonh_s2_check.py": "f23c873d28f3d344",
         "scripts/track3_muonh_check.py": "140ce909a761893a"}


def kept_unchanged(repo, base, items):
    """{item: the number of files base has under it}, after checking, read only, that each item has a file in base,
    that every such file is in the working tree, and that git diff of the working tree against base shows none of them
    changed. A file base does not have (a new test, tracked or not) is not looked at."""
    git = ["git", "--no-optional-locks", "-C", str(repo)]
    counts, files = {}, []
    for item in items:
        got = subprocess.run(git + ["ls-tree", "-r", "--name-only", base, "--", item], capture_output=True, text=True,
                             check=True).stdout.splitlines()
        assert got, f"{base} has no file at {item}"
        counts[item] = len(got)
        files += got
    missing = [f for f in files if not (Path(repo) / f).is_file()]
    assert not missing, missing
    assert subprocess.run(git + ["diff", "--quiet", base, "--", *files]).returncode == 0
    return counts


# Revision 3 item 6: the two files of fb632b4 that revision 3 changed, each with the functions it changed.
REV3_FUNCTIONS = {"tests/test_todo9_s2.py": ("check_claude_md", "made_up_claude_md",
                                             "test_8_the_claude_md_checks_on_made_up_files"),
                  "tests/test_todo9_time.py": ("test_8_claude_md_only_gains_one_line",)}
# Revision 3 item 7: stream K's two files of fb632b4, not looked at (stream M does not look at stream K's files).
STREAM_K_TESTS = ("tests/test_todo10_s0.py", "tests/test_sweep19.py")


def outside_functions(text, names):
    """text with each top-level function of names, its decorators included, replaced by a line with its name. Each
    must be there once."""
    lines = text.splitlines(keepends=True)
    spans = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            assert node.name not in spans, f"twice: {node.name}"
            spans[node.name] = (min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1, node.end_lineno)
    assert set(spans) == set(names), f"missing: {sorted(set(names) - set(spans))}"
    out, at = [], 0
    for name, (a, b) in sorted(spans.items(), key=lambda kv: kv[1]):
        out += lines[at:a] + [f"<{name}>\n"]
        at = b
    return "".join(out + lines[at:])


def check_changed_only_within(old, new, names):
    """Revision 3 item 6: old and new, two versions of a test file, differ only inside the top-level functions named
    (decorators included), and each has each of them once."""
    assert outside_functions(old, names) == outside_functions(new, names), "outside: a line outside them differs"


def test_the_files_of_sec_9_are_main_fb632b4s():
    """The files fb632b4 has under the items of KEPT are in the working tree byte for byte, before the branch's commit
    and after it; the branch's new files are not compared. Revision 1 item 6: the branch took in fb632b4, where stream
    K changed tests/test_todo10_s0.py after 22541a1. todo9.md is not in KEPT: it is checked by
    test_todo9_md_only_gains_its_end_after_fb632b4 below (it may only gain its end). Revision 3 item 6: of the 50 files
    fb632b4 has under tests/, the two revision 3 changed are left out of the byte comparison and may differ from
    fb632b4 only inside the functions revision 3 changed. Revision 3 item 7: stream K's two files there
    (STREAM_K_TESTS) are left out of it too and not looked at, as stream K's tests do not look at stream M's files.
    The other 46 are compared byte for byte, one item each."""
    git = ["git", "--no-optional-locks", "-C", str(REPO)]
    tests = subprocess.run(git + ["ls-tree", "-r", "--name-only", "fb632b4", "--", "tests/"], capture_output=True,
                           text=True, check=True).stdout.splitlines()
    assert len(tests) == 50 and set(REV3_FUNCTIONS) <= set(tests) and set(STREAM_K_TESTS) <= set(tests)
    byte_tests = [x for x in tests if x not in REV3_FUNCTIONS and x not in STREAM_K_TESTS]
    assert len(byte_tests) == 46
    counts = kept_unchanged(REPO, "fb632b4", [x for x in KEPT if x != "tests/"] + byte_tests)
    assert counts["experiments/exp03_track3_baseline/results/"] == 25
    assert all(n == 1 for item, n in counts.items() if not item.endswith("/"))
    for rel_, names in REV3_FUNCTIONS.items():
        old = subprocess.run(git + ["show", f"fb632b4:{rel_}"], capture_output=True, check=True).stdout.decode()
        check_changed_only_within(old, (REPO / rel_).read_text(), names)
    for rel_, prefix in SHA_9.items():
        assert S.sha256_file(REPO / rel_).startswith(prefix), rel_
    import track3_muonh_s2_ledger as S2L
    assert set(SHA_9) == {S2L.REPO.joinpath(x).relative_to(REPO).as_posix() for x in S2L.CODE_FILES_S2}


def test_kept_unchanged_on_a_made_up_repository(tmp_path):
    """The check above on a repository in tmp_path: new files pass, committed or not; a base file changed by one byte,
    committed or not, or removed fails; an item base has no file at fails."""
    repo = tmp_path / "r"
    (repo / "kept" / "dir").mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for rel_, text in (("kept/a.py", "a = 1\n"), ("kept/dir/b.txt", "b\n"), ("kept/dir/c.txt", "c\n"),
                       ("other.txt", "o\n")):
        (repo / rel_).write_text(text)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "base"], check=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    items = ["kept/a.py", "kept/dir/"]
    assert kept_unchanged(repo, base, items) == {"kept/a.py": 1, "kept/dir/": 2}
    # (a) a new file, untracked and then committed
    (repo / "kept" / "dir" / "new.txt").write_text("new\n")
    assert kept_unchanged(repo, base, items) == {"kept/a.py": 1, "kept/dir/": 2}
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "new file"], check=True)
    assert kept_unchanged(repo, base, items) == {"kept/a.py": 1, "kept/dir/": 2}
    # a file outside the items may change
    (repo / "other.txt").write_text("changed\n")
    kept_unchanged(repo, base, items)
    # (b) one byte of a base file, in the working tree and then committed
    (repo / "kept" / "dir" / "b.txt").write_text("B\n")
    with pytest.raises(AssertionError):
        kept_unchanged(repo, base, items)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "changed"], check=True)
    with pytest.raises(AssertionError):
        kept_unchanged(repo, base, items)
    (repo / "kept" / "dir" / "b.txt").write_text("b\n")
    kept_unchanged(repo, base, items)  # the working tree as base again
    # (c) a base file removed, in the working tree and then committed
    (repo / "kept" / "a.py").unlink()
    with pytest.raises(AssertionError, match="kept/a.py"):
        kept_unchanged(repo, base, items)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "removed"], check=True)
    with pytest.raises(AssertionError, match="kept/a.py"):
        kept_unchanged(repo, base, items)
    # an item base has no file at (a mistyped item)
    with pytest.raises(AssertionError, match="has no file at kept/none.py"):
        kept_unchanged(repo, base, ["kept/none.py"])


MADE_UP_TEST_FILE = '''import pytest

A = 1


def f(x):
    return x + A


@pytest.mark.parametrize("x", [1, 2])
def test_g(x):
    assert f(x) > 0


def test_h():
    assert A == 1
'''


@pytest.mark.parametrize("case, fails_at", [
    ("same", None),
    ("inside-f", None),
    ("inside-test_g-and-its-decorator", None),
    ("a-line-outside-the-functions", "outside"),
    ("a-line-of-a-function-not-named", "outside"),
    ("f-gone", "missing"),
    ("f-twice", "twice")])
def test_the_changed_only_within_check_on_made_up_files(case, fails_at):
    """Revision 3 item 6, on a made-up test file in memory, with f and test_g named: (a) a change only inside the
    named functions passes, (b) a changed line outside them fails, (c) a named function gone fails."""
    old = MADE_UP_TEST_FILE
    edits = {"same": [],
             "inside-f": [("    return x + A\n", "    y = x + A\n    return y\n")],
             "inside-test_g-and-its-decorator": [("[1, 2]", "[1, 2, 3]"), ("f(x) > 0", "f(x) >= 2")],
             "a-line-outside-the-functions": [("A = 1\n", "A = 2\n")],
             "a-line-of-a-function-not-named": [("assert A == 1", "assert A >= 1")],
             "f-gone": [("def f(x):\n    return x + A\n\n\n", "")],
             "f-twice": [("def test_h():", "def f(x):\n    return x\n\n\ndef test_h():")]}[case]
    new = old
    for a, b in edits:
        assert new.count(a) == 1, a
        new = new.replace(a, b)
    assert (new == old) == (case == "same")
    if fails_at is None:
        check_changed_only_within(old, new, ("f", "test_g"))
    else:
        with pytest.raises(AssertionError, match=f"^{re.escape(fails_at)}"):
            check_changed_only_within(old, new, ("f", "test_g"))


TODO9 = "experiments/exp03_track3_baseline/todo/todo9.md"
LIST_HEAD = "## 段階2：11-3cの選択の一覧（決定96）"


def only_gains_its_end(repo, base, rel_, head):
    """The number of bytes rel_ gained after base, after checking, read only, that rel_ at base is the start of rel_ in
    the working tree byte for byte and that what follows it, if anything, opens with a blank line and then the line
    head."""
    old = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "show", f"{base}:{rel_}"],
                         capture_output=True, check=True).stdout
    new = (Path(repo) / rel_).read_bytes()
    assert new.startswith(old), f"{rel_} differs from {base} before its end"
    added = new[len(old):]
    if added:
        assert added.split(b"\n")[:2] == [b"", head.encode()], \
            f"the end {rel_} gained does not open with a blank line and {head}"
    return len(added)


def test_todo9_md_only_gains_its_end_after_fb632b4():
    """fb632b4's todo9.md is the start of the working tree's todo9.md, and what follows it, if anything, opens with a
    blank line and the heading of the list of 11-3c's choices. Spec 11-4a line 11 leaves that list (decision 96, its
    own commit) and any change of todo9.md out of 11-4a, so no byte fb632b4 has may change while the list may be added
    at the end (the user's decision D6, 2026-11-01)."""
    only_gains_its_end(REPO, "fb632b4", TODO9, LIST_HEAD)


def test_only_gains_its_end_on_a_made_up_repository(tmp_path):
    """The check above on a repository in tmp_path: the file as base and the file with an end under the heading pass,
    committed or not; one byte changed before the end fails, and so does an end that opens with another heading or
    without the blank line."""
    repo = tmp_path / "r"
    (repo / "todo").mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    doc, rel_ = repo / "todo" / "t.md", "todo/t.md"
    old = "# t\n\n## 段階2 commit 3\n- 1\n".encode()
    end = f"\n{LIST_HEAD}\n- C1\n".encode()
    doc.write_bytes(old)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "base"], check=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert only_gains_its_end(repo, base, rel_, LIST_HEAD) == 0
    # (a) an end added, in the working tree and then committed
    doc.write_bytes(old + end)
    assert only_gains_its_end(repo, base, rel_, LIST_HEAD) == len(end)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "end"], check=True)
    assert only_gains_its_end(repo, base, rel_, LIST_HEAD) == len(end)
    # (b) one byte before the end changed, the end kept
    doc.write_bytes(old.replace(b"- 1", b"- 2") + end)
    with pytest.raises(AssertionError, match="before its end"):
        only_gains_its_end(repo, base, rel_, LIST_HEAD)
    # (c) an end under another heading, without the blank line, or with two blank lines
    for other in ("\n## 段階2：11-3cの選択の一覧（決定97）\n- C1\n", f"{LIST_HEAD}\n- C1\n", f"\n\n{LIST_HEAD}\n- C1\n"):
        doc.write_bytes(old + other.encode())
        with pytest.raises(AssertionError, match="does not open with"):
            only_gains_its_end(repo, base, rel_, LIST_HEAD)


# ----------------------------------------------------------------------------- spec 11-4c: the roles of the runs

BASE_C = "e7885d3"  # origin/main of spec 11-4c (todo9.md's two sections of 2026-11-18 at its lines 870 and 877)


def test_11_4c_names_roles_and_the_check_part_kept():
    assert L.ROLES == ("check",) and L.RUN_ROLES == ("adapt_up", "adapt_s1", "simple", "rep_up", "nocal_up",
                                                     "nocal_s1", "fixed")
    for role in L.COPY_ROLES:
        for T in (L.T_FIRST, L.T_MAX):
            rid = L.run_id_of(f"{role}_mu0975_T{T}", 501234567)
            assert len(rid) <= 64 and L.parse_run_id(rid)["role"] == role and L.parse_run_id(rid)["tokens"] == T
            with pytest.raises(L.LedgerError):
                L.ledger_path("/x", rid)  # the check job's route refuses a run's run_id
    rid = L.run_id_of("fixed_mu0929_B2097152_K72375", 501234567)
    assert len(rid) <= 64 and L.parse_run_id(rid) == dict(role="fixed", level="0929", tokens=None, batch_tokens=2097152,
                                                          train_steps=72375, job="501234567",
                                                          label="fixed_mu0929_B2097152_K72375")
    with pytest.raises(L.LedgerError):
        L.runs_ledger_path("/x", L.run_id("alg1_up", 5))
    assert [L.priority_of(r, lv, L.T_FIRST) for r, lv in (("adapt_up", "0950"), ("adapt_up", "0929"), ("rep_up", "0950"),
            ("simple", "0950"), ("adapt_s1", "0975"), ("simple", "0975"), ("nocal_s1", "0950"))] == [1, 2, 2, 3, 4, 5, 6]
    assert L.priority_of("adapt_up", "0950", L.T_FIRST + L.T_UNIT) == 3
    assert L.MULT_OF == {"0950": "1000", "0929": "1000", "0975": "0707"}


def test_11_4c_the_fixed_runs_env_is_stage_2s_expected_env(tmp_path):
    """Spec 11-4c sec. 10 item 10: stage 2's functions are read here only."""
    import track3_muonh_s2_ledger as S2
    for level in L.LEVEL_ORDER:
        for b in L.FIXED_BATCHES:
            e = dict(role="fixed", level=level, batch_tokens=b, train_steps=1625, setting=L.fixed_setting(level, b))
            assert e["setting"] == S2.setting_for(level, L.MULT_OF[level], b)
            assert L.run_env(e) == S2.expected_env(dict(setting=e["setting"], records="none", saves=()), b, 1625)
            assert L.method_of(e) == S2.method_of(e["setting"])
    e = dict(role="fixed", level="0975", batch_tokens=262144, train_steps=5925, setting="s2_mu0975_x0707")
    env = dict(L.run_env(e), **L.path_env(e, tmp_path / "f"))
    cfg, ccfg = S.load_config(env, ["copy"]), C.load_config(env)
    assert (cfg.batch_tokens, cfg.train_steps, cfg.record, ccfg.setting) == (262144, 5925, True, "s2_mu0975_x0707")
    assert set(L.path_env(e, tmp_path / "f")) == {"SWEEP_OUT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"}


def test_11_4c_the_copys_env_loads_in_the_copy(tmp_path):
    """Sec. 3: each role of the stage-3 copy passes 11-4a's load_config, without MUONH_CBS_DETERMINISM (normal mode)
    and with MUONH_S3_PROBE only where the probe runs."""
    plan = tmp_path / "s3_plan_v1.json"
    plan.write_text(json.dumps(dict(theta_muonh_up="0.5", theta_s1_d0="0.6", t0="0.18", version=1, recalibrated={})))
    nocal = tmp_path / L.NOCAL_PLAN
    nocal.write_text(json.dumps({L.NOCAL_KEY: L.NOCAL_THETA}))
    for role in L.COPY_ROLES:
        for level in ((L.BASE_LEVEL,) if role.startswith("nocal") else L.LEVEL_ORDER):
            e = dict(role=role, level=level, mult=L.MULT_OF[level], tokens=L.T_FIRST,
                     plan_path=str(nocal if role.startswith("nocal") else plan))
            env = dict(L.run_env(e), **L.path_env(e, tmp_path / f"{role}_{level}"))
            cfg = S3.load_config(env, ["copy"])
            assert (cfg.mode, cfg.level, cfg.mult, cfg.tokens) == ("simple" if role == "simple" else "adapt", level,
                                                                   L.MULT_OF[level], L.T_FIRST)
            assert cfg.estimator == (None if role == "simple" else L.ESTIMATOR_OF[role])
            assert cfg.plan_key == L.plan_key_of(role) and cfg.probe is (role != "simple") and cfg.record
            assert cfg.determinism == "keep" and "MUONH_CBS_DETERMINISM" not in env
            assert ("MUONH_S3_PROBE" in env) is (role != "simple")
            assert "theta" not in json.dumps(asdict(cfg)).replace("theta_", "")


def test_11_4c_the_copys_status_and_the_calibration_check(tmp_path):
    rec = dict(tokens=L.T_FIRST)
    ok = {"summary.json": dict(finished=True, last_eval_tokens=L.T_FIRST, val_loss_all_finite=True)}
    assert L.copy_status(rec, ok, 0) == ("complete", None, False)
    assert L.copy_status(rec, ok, 1)[0] == "failed"
    assert L.copy_status(rec, {"summary.json": dict(ok["summary.json"], last_eval_tokens=L.T_FIRST - 65536)}, 0)[0] \
        == "failed"
    assert L.copy_status(rec, {"summary.json": dict(ok["summary.json"], val_loss_all_finite=False)}, 0) == (
        "failed", "a val loss is NaN or Inf", True)
    recheck = tmp_path / "recheck_open.json"
    recheck.write_text(json.dumps(dict(passed=False, estimator="muonh_up", plan_path="/x/closed/s3_plan_v2.json")))
    run = dict(run_id="r", role_name="adapt_up", plan_version=1)
    assert L.calibration_check(run, recheck) == 2
    for bad in (dict(run, plan_version=2), dict(run, role_name="simple"), dict(run, role_name="adapt_s1")):
        with pytest.raises(L.LedgerError):
            L.calibration_check(bad, recheck)
    assert L.calibration_check(dict(run, role_name="rep_up"), recheck) == 2
    recheck.write_text(json.dumps(dict(passed=True, estimator="muonh_up")))
    with pytest.raises(L.LedgerError, match="made a new plan"):
        L.calibration_check(run, recheck)


SEC_11_C = ("Stream M's stage 3 on Anvil (decided 2026-11-18, spec 11-4c) ",
            "- On Anvil, stream M's stage 3 jobs run from `~/soap-cbs-s3` ")


def lines_of_11_4c():
    spec = (REPO / "specs" / "exp03" / "11-4c_muonh_s3_anvil.md").read_text()
    quotes = re.findall(r"「(.*?)」", spec.split("\n## 11.", 1)[1].split("\n## 12.", 1)[0])
    (line5,) = [q for q in quotes if q.startswith(SEC_11_C[0])]
    (line10,) = [q for q in quotes if q.startswith(SEC_11_C[1])]
    return line5, line10


def test_11_4c_claude_md_has_the_two_lines_after_stream_ms():
    """Spec 11-4c sec. 11: each line once, in its section, right after stream M's line of 11-4a there (the 11-4a
    revision 2 item 5 rule: new lines after stream M's); no em dash. 11-4a's own check still holds."""
    new = (REPO / "CLAUDE.md").read_text().splitlines()
    line5, line10 = lines_of_11_4c()
    # revision 2 D-b changes the job name of the fixed first ten in the sec-5 line (two jobs per level)
    old_name, new_name = "`exp03-todo9-s3-fixed-mu<level>[-r<n>]`", "`exp03-todo9-s3-fixed-mu<level>-(a|b)[-r<n>]`"
    assert line5.count(old_name) == 1
    line5 = line5.replace(old_name, new_name)
    assert new.count(line5) == 1 and new.count(line10) == 1
    i, j = new.index(line5), new.index(line10)
    h5, h6, h10 = (next(k for k, x in enumerate(new) if x.startswith(h)) for h in ("## 5.", "## 6.", "## 10."))
    assert h5 < i < h6 and h10 < j
    old5, old10 = lines_of_sec_9()
    assert new[i - 1] == old5 and new[j - 1] == old10
    assert "\u2014" not in line5 + line10
    check_claude_md_s3(new, old5, old10)


KEPT_C = sorted(set(L.CODE_FILES_S3) | set(S2L.CODE_FILES_S2) | set(S2L.RUN1_SAME) | set(S2L.RECORDED_FILES_S2) | {
    "experiments/exp03_track3_baseline/todo9_s3_check.sbatch", "experiments/exp03_track3_baseline/todo9_s3_check_submit.sh",
    "scripts/track3_muonh_ledger.py", "experiments/exp03_track3_baseline/results/"})


def test_11_4c_sec_11s_files_are_e7885d3s():
    """Spec 11-4c sec. 11: CODE_FILES_S2, RUN1_SAME, CODE_FILES_S3, 11-4a's job and submit, stage 2's and stage 0's
    tools and records are those of e7885d3; todo9.md is e7885d3's with, at most, an end added."""
    counts = kept_unchanged(REPO, BASE_C, KEPT_C)
    assert all(n >= 1 for n in counts.values())
    old = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "show", f"{BASE_C}:{TODO9}"],
                         capture_output=True, check=True).stdout
    assert (REPO / TODO9).read_bytes().startswith(old)
