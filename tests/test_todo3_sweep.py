"""Spec 10-3 sec. 10 (exp03 TODO3): round25 and K1, K_max, beta_1, the rules of sec. 5.4 and 5.6, the premises, the
Fieller interval, K*, Bcrit, the chi^2 p-value, the bootstrap, the TODO3 ledger, the job and submit scripts with
stand-ins for nvidia-smi, squeue, sacct, sbatch, python and torchrun, and the W&B upload (wandb mocked). CPU only, no
network. Revision 3: the figure of the results, from the committed result files."""
import json
import math
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(EXP))
import track3_ledger as TL  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_fit as FT  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as PL  # noqa: E402
import todo3_plot as FIG  # noqa: E402
import upload_track3_sweep_wandb as W  # noqa: E402

B1 = 524288
COMMIT = "0123456789abcdef0123456789abcdef01234567"
EVAL, RECORD = 65_536_000, 13_107_200
BETA1 = dict(value=-0.146, raw=-0.146, reason="test")
T = 3.28


def write_header(path, tokens, magic=S.MAGIC, version=S.VERSION):
    path.write_bytes(struct.pack("<3i", magic, version, tokens) + bytes(S.HEADER_BYTES - 12))


def shard_dir(root, sizes, d=None):
    d = d or root / "data" / "fineweb10B"
    d.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(sizes, 1):
        write_header(d / f"fineweb_train_{k:06d}.bin", n)
    write_header(d / "fineweb_val_000000.bin", 10)  # not a train shard
    return d


def ledger_inputs(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest, pip = root / "manifest_103.json", root / "pip_freeze.txt"
    manifest.write_text("{}\n")
    pip.write_text("torch==2.14.0\n")
    return manifest, pip


def make3(root, B, K, job, **kw):
    manifest, pip = ledger_inputs(root)
    work = root / "runs" / f"exp03-todo3-B{B}_j{job}" / "sweep_prod"
    return SL.start_record3(B, K, job, COMMIT, "NVIDIA H100 80GB HBM3", SL.cap_hours(B, K), manifest,
                            {"torch": "2.14.0"}, pip, work, "host", eval_tokens=EVAL, record_tokens=RECORD,
                            record_enabled=1, **kw)


def put_run(ledger, root, B, K, job, L=None, status="complete", verdict="pass", **fields):
    """A TODO3 ledger as finish and the job's check leave it (written directly)."""
    rec = make3(root, B, K, job)
    rec.update(status=status, final_val_loss_full=L, final_val_loss=None if L is None else round(L, 5), **fields)
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / f"{rec['run_id']}.json"
    TL.write_ledger(path, rec, create=True)
    work = Path(rec["work_dir"]).parent
    work.mkdir(parents=True, exist_ok=True)
    if verdict is not None:
        (work / "sweep_check.json").write_text(json.dumps(dict(verdict=verdict)) + "\n")
    return path


def pts(*pairs, new=True):
    return [dict(K=k, L=l, new=new, run_id=f"r{k}") for k, l in pairs]


def existing():
    return PL.existing_points()


def ref25(x):
    """Round to 25 without fractions (the test's own reference; no exact halves are given to it)."""
    lo = 25 * math.floor(x / 25)
    return max(25, lo if x - lo < lo + 25 - x else lo + 25)


def expect_next(k_ref, l_ref, l_aim, beta, kmax):
    k = k_ref * math.exp((l_ref - l_aim) / abs(beta))
    return ref25(min(min(max(k, k_ref / 2), 2 * k_ref), kmax))


@pytest.fixture
def data103(tmp_path):
    return shard_dir(tmp_path / "d103", [100_000_000] * 103)


# ----------------------------------------------------------------------------- 1. round25 and K1

def test_round25_and_k1():
    assert [PL.round25(x) for x in (0, 1, 12.5, 24, 26, 37.5, 37.6, 62.5, Fraction(3225, 2), 1612.6, 3225)] == [
        25, 25, 25, 25, 25, 25, 50, 50, 1600, 1625, 3225]
    assert PL.round25(Fraction(1612)) == 1600 and PL.round25(Fraction(1613)) == 1625
    assert {b: PL.k_first(b) for b in (65536, 131072, 262144, 524288, 1048576, 2097152, 4194304)} == {
        65536: 25800, 131072: 12900, 262144: 6450, 524288: 3000, 1048576: 1600, 2097152: 800, 4194304: 400}
    assert PL.round25(Fraction(3225 * B1, 1048576)) == 1600  # 1,612.5: the smaller one


# ----------------------------------------------------------------------------- 2. K_max

@pytest.mark.parametrize("B", [65536, 131072, 524288, 4194304])
def test_k_max_is_the_shard_plan_limit(tmp_path, monkeypatch, B):
    rnd = random.Random(B)
    sizes = [rnd.randrange(B + 2, 9 * B) for _ in range(30)]
    d = shard_dir(tmp_path, sizes)
    monkeypatch.chdir(tmp_path)
    pattern = "data/fineweb10B/fineweb_train_*.bin"
    total = sum((n - 2) // B for n in sizes)
    assert S.shard_plan(pattern, B, total)["consumed_tokens"] == total * B
    with pytest.raises(SystemExit, match="shards are needed"):
        S.shard_plan(pattern, B, total + 1)
    assert PL.k_max(PL.shard_tokens(d), B) == (total - total % 25, total)
    for K in rnd.sample(range(1, total + 5), 20):  # the plan's own walk says what shard_plan says
        try:
            S.shard_plan(pattern, B, K)
            ok = True
        except SystemExit:
            ok = False
        assert PL.fits(sizes, B, K) == ok, K


def test_k_max_of_103_shards_of_100m_tokens(data103):
    sizes = PL.shard_tokens(data103)
    assert len(sizes) == 103  # the val shard is not counted
    got = {b: PL.k_max(sizes, b)[0] for b in (65536, 131072, 262144, 524288, 1048576, 2097152, 4194304)}
    # todo3.md (the estimate from 1 shard ~ 1e8 tokens): 157,075 ... 2,350
    assert got == {65536: 157075, 131072: 78475, 262144: 39225, 524288: 19550, 1048576: 9775, 2097152: 4825,
                   4194304: 2350}
    assert PL.k_max(sizes, 524288)[1] == 19570  # 190 x 103, cut down to 19,550


def test_k_max_refuses_shards_that_break_the_rule(tmp_path):
    d = shard_dir(tmp_path, [10 * 65536, 65536, 10 * 65536])  # a second shard with fewer than B + 1 tokens
    with pytest.raises(PL.PlanError, match="fewer than one batch"):
        PL.k_max(PL.shard_tokens(d), 65536)
    write_header(d / "fineweb_train_000002.bin", 100, magic=1)
    with pytest.raises(PL.PlanError, match="magic 1"):
        PL.shard_tokens(d)
    with pytest.raises(PL.PlanError, match="no fineweb_train"):
        PL.shard_tokens(tmp_path)


# ----------------------------------------------------------------------------- 3. beta_1

def test_beta_one():
    line = lambda k, a=4.45, b=-0.145: a + b * math.log(k)  # noqa: E731
    one = [dict(p, L=line(p["K"])) for p in existing()] + pts((3000, line(3000)))
    got = PL.beta_one(one)
    assert got["value"] == pytest.approx(-0.145, abs=1e-12) and got["value"] == got["raw"]
    assert PL.beta_one(existing()) is None  # no K = 3,000 yet
    assert PL.beta_one(existing() + pts((3100, 3.28))) is None
    # |beta_README| = 0.14625: kept from 0.073125 to 0.2925
    for slope, kept in ((0.01, False), (-0.05, False), (-0.4, False), (-0.07313, True), (-0.29249, True),
                        (-0.0731, False), (-0.29251, False)):
        ps = [dict(p, L=line(p["K"], b=slope)) for p in existing()] + pts((3000, line(3000, b=slope)))
        b1 = PL.beta_one(ps)
        assert b1["raw"] == pytest.approx(slope, abs=1e-9)
        assert b1["value"] == (b1["raw"] if kept else PL.BETA_README), slope


def test_second_runs_wait_for_beta_one(tmp_path, data103):
    led = tmp_path / "ledger"
    put_run(led, tmp_path, 131072, 12900, "11", 3.2900)
    put_run(led, tmp_path, 524288, 3000, "12", status="running", verdict=None)
    rows = {r["batch_tokens"]: r for r in PL.evaluate(led, data103)["batches"]}
    assert rows[131072]["state"] == "wait" and "beta_1" in rows[131072]["reason"]
    assert rows[524288]["state"] == "wait" and "is running" in rows[524288]["reason"]
    assert rows[262144]["next_k"] == 6450  # a first run needs no beta


# ----------------------------------------------------------------------------- 4. the rules of sec. 5.4

def test_first_runs_and_the_1x_start(tmp_path, data103):
    plan = PL.evaluate(tmp_path / "none", data103)
    assert [(s["batch_tokens"], s["train_steps"], s["cap_h"]) for s in plan["submit"]] == [
        (131072, 12900, 3), (262144, 6450, 2), (524288, 3000, 2), (1048576, 1600, 2), (2097152, 800, 2)]
    one = next(r for r in plan["batches"] if r["batch_tokens"] == B1)
    assert one["n_points"] == 4 and one["n_new_runs"] == 0 and "3,000" in one["rule"]
    # the 4 existing points have both sides but one K: no fit, and 1x starts at 3,000
    assert {p["L"] > T for p in existing()} == {True, False}


def test_one_side_next_k(data103):
    kmax = 78475
    r = PL.decide(131072, pts((12900, 3.2900)), kmax, BETA1)
    assert (r["state"], r["k_ref"], r["l_ref"], r["l_aim"], r["beta"]) == ("next", 12900, 3.29, T - 0.005, -0.146)
    assert r["next_k"] == expect_next(12900, 3.29, T - 0.005, -0.146, kmax) == 14300
    assert "beta_1" in r["beta_reason"]
    assert PL.decide(131072, pts((12900, 3.40)), kmax, BETA1)["next_k"] == 25800  # at most x 2
    r = PL.decide(131072, pts((12900, 3.15)), kmax, BETA1)  # at least / 2, from below towards T + 0.005
    assert (r["l_aim"], r["next_k"]) == (T + 0.005, 6450)
    assert PL.decide(131072, pts((12900, 3.40)), 20000, BETA1)["next_k"] == 20000  # at most K_max
    # nearest to T is the reference
    r = PL.decide(131072, pts((12900, 3.300), (25800, 3.2850)), kmax, BETA1)
    assert (r["k_ref"], r["l_ref"]) == (25800, 3.2850)


def test_next_k_moves_25_steps_away_from_existing_k():
    raw = 1000 * math.exp(0.015 / 0.146)
    assert PL.next_k(1000, 3.29, 3.275, -0.146, 10**6, [1000])[0] == ref25(raw) == 1100
    assert PL.next_k(1000, 3.29, 3.275, -0.146, 10**6, [1000, 1100, 1125])[0] == 1150  # more steps for a lower loss
    raw = 1000 * math.exp(-0.015 / 0.146)
    assert ref25(raw) == 900
    assert PL.next_k(1000, 3.27, 3.285, -0.146, 10**6, [1000, 900])[0] == 875  # fewer steps for a higher loss
    k, _, note = PL.next_k(1000, 3.40, 3.275, -0.146, 2000, [1000, 2000])
    assert k is None and "outside 25..2000" in note
    r = PL.decide(131072, pts((1000, 3.40), (1990, 3.33)), 2000, BETA1)  # 2,000 is 10 steps from 1,990
    assert r["state"] == "cannot_plan" and r["next_k"] is None


def test_both_sides(data103):
    r = PL.decide(131072, pts((12900, 3.2850), (25800, 3.2700)), 78475, BETA1)
    assert r["state"] == "identified" and r["fit"]["kstar_low"] < r["fit"]["kstar"] < r["fit"]["kstar_high"]
    # not bounded: one more beyond the outer point nearer T, L_aim = T -+ 0.010
    ps = pts((6450, 3.2804), (6475, 3.2797))
    assert PL.ols(ps).fieller() is None
    r = PL.decide(262144, ps, 39225, BETA1)
    bb = PL.ols(ps).beta
    assert (r["state"], r["k_ref"], r["l_ref"], r["l_aim"]) == ("next", 6475, 3.2797, T - 0.010)
    assert (r["beta"], r["beta_reason"]) == (bb, "beta_b (least squares of the batch's points)")
    assert r["next_k"] == expect_next(6475, 3.2797, T - 0.010, bb, 39225)
    r = PL.decide(262144, pts((6450, 3.2802), (6475, 3.2795)), 39225, BETA1)
    assert (r["k_ref"], r["l_aim"]) == (6450, T + 0.010)
    assert r["next_k"] < 6450
    # beta >= 0
    assert PL.decide(262144, pts((6450, 3.2700), (6475, 3.2900)), 39225, BETA1)["state"] == "unfittable"
    # not bounded after 4 new runs
    ps = pts((6450, 3.2804), (6475, 3.2797), (6500, 3.2803), (6525, 3.2798))
    assert PL.ols(ps).fieller() is None and PL.decide(262144, ps, 39225, BETA1)["state"] == "unidentified"


def test_beta_b_and_its_range():
    ps = pts((1600, 3.2900), (3200, 3.2850))  # slope -0.0072: under 1/3 x |beta_1|
    r = PL.decide(1048576, ps, 9775, BETA1)
    assert r["beta"] == -0.146 and "outside 1/3-3" in r["beta_reason"]
    ps = pts((1600, 3.2900), (3200, 3.30))  # slope >= 0, one side
    r = PL.decide(1048576, ps, 9775, BETA1)
    assert r["beta"] == -0.146 and ">= 0" in r["beta_reason"]
    ps = pts((1600, 3.3500), (3200, 3.2900))  # slope -0.0866: kept
    r = PL.decide(1048576, ps, 9775, BETA1)
    assert r["beta"] == pytest.approx(-0.06 / math.log(2)) and r["beta_reason"].startswith("beta_b")
    assert r["next_k"] == expect_next(3200, 3.29, T - 0.005, r["beta"], 9775)


def test_four_runs_on_one_side_then_k_max_or_half():
    up = pts((1600, 3.40), (3200, 3.35), (6400, 3.31), (9000, 3.29))
    r = PL.decide(1048576, up, 9775, BETA1)
    assert (r["state"], r["next_k"]) == ("next", 9775)
    assert PL.decide(1048576, up + pts((9775, 3.285)), 9775, BETA1)["state"] == "censored_above"
    assert PL.decide(1048576, up[:3] + pts((9775, 3.29)), 9775, BETA1)["state"] == "censored_above"
    down = pts((100, 3.27), (200, 3.26), (400, 3.25), (800, 3.24))
    r = PL.decide(2097152, down, 4825, BETA1)
    assert (r["state"], r["next_k"]) == ("next", 50)
    assert PL.decide(2097152, down + pts((50, 3.275)), 4825, BETA1)["state"] == "censored_below"
    # the 5th run on the other side: the fit, and no more runs if it is not bounded
    r = PL.decide(1048576, up + pts((9775, 3.2799)), 9775, BETA1)
    assert r["state"] in ("identified", "unidentified") and r["next_k"] is None


def test_the_four_existing_1x_points_are_not_new_runs(data103):
    new = pts((3000, 3.2797), (3025, 3.2795), (3050, 3.2796))
    ps = existing() + new
    assert PL.ols(ps).fieller() is None
    r = PL.decide(B1, ps, 19550, PL.beta_one(ps))
    assert r["state"] == "next" and "not bounded, 3 new runs" in r["rule"]
    r = PL.decide(B1, ps + pts((3075, 3.2797)), 19550, PL.beta_one(ps))
    assert r["state"] == "unidentified"
    # through the ledgers: 1 new run, 5 points
    one = PL.decide(B1, existing() + pts((3000, 3.2910)), 19550, None)
    assert one["state"] == "identified"


def test_the_plan_reads_the_latest_run_of_each_b_and_k(tmp_path, data103):
    led = tmp_path / "ledger"
    put_run(led, tmp_path, 524288, 3000, "20", 3.2910)
    put_run(led, tmp_path, 131072, 12900, "21", status="stopped_cap", verdict=None)
    put_run(led, tmp_path, 262144, 6450, "22", 3.2850, verdict="fail")
    put_run(led, tmp_path, 1048576, 1600, "23", status="diverged", verdict=None)
    rows = {r["batch_tokens"]: r for r in PL.evaluate(led, data103)["batches"]}
    assert "retry it with todo3_submit.sh retry 21" in rows[131072]["reason"]
    assert "sweep_check.json says fail" in rows[262144]["reason"]
    assert "diverged" in rows[1048576]["reason"] and "stop condition" in rows[1048576]["reason"]
    assert all(rows[b]["state"] == "wait" for b in (131072, 262144, 1048576))
    put_run(led, tmp_path, 131072, 12900, "31", 3.2900, retry_of_job="21")  # the retry replaces it
    rows = {r["batch_tokens"]: r for r in PL.evaluate(led, data103, None)["batches"]}
    assert rows[131072]["state"] == "next" and rows[131072]["n_new_runs"] == 1
    q = tmp_path / "queue.txt"
    q.write_text("900 exp03-todo3-B131072 PENDING 0:00 3:00:00\n901 exp03-todo2-det RUNNING 0:01 2:00:00\n")
    rows = {r["batch_tokens"]: r for r in PL.evaluate(led, data103, q)["batches"]}
    assert rows[131072]["state"] == "wait" and "in the queue" in rows[131072]["reason"]
    assert rows[2097152]["state"] == "next"


# ----------------------------------------------------------------------------- 5. the premises

@pytest.mark.parametrize("key", ["code_sha256", "common_sha256", "manifest_sha256", "pip_freeze_sha256"])
def test_premises_stop_the_plan(tmp_path, data103, monkeypatch, capsys, key):
    led = tmp_path / "ledger"
    put_run(led, tmp_path, 524288, 3000, "40", 3.2910)
    put_run(led, tmp_path, 131072, 12900, "41", 3.2900, **{key: "0" * 64})
    out = tmp_path / "plan.json"
    assert PL.main(["--ledger-dir", str(led), "--data-dir", str(data103), "--out", str(out)]) == 1
    assert f"differ in {key}" in capsys.readouterr().err and not out.exists()
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    SL.invalidate(led, "41", "a test")
    assert PL.main(["--ledger-dir", str(led), "--data-dir", str(data103), "--out", str(out)]) == 0
    plan = json.loads(out.read_text())
    assert plan["invalid_jobs_ignored"] == ["41"] and plan["n_valid_ledgers"] == 1


# ----------------------------------------------------------------------------- 6. 8x and 1/8x

def test_extra_batches():
    states = {1048576: "identified", 2097152: "identified"}
    fits = {1048576: dict(kstar=2000.0), 2097152: dict(kstar=1200.0)}
    deps, test, text = PL.EXTRAS[0][1:]
    assert PL.extra_state(states, fits, deps, test, text)[0] == "add"  # 0.6
    fits[2097152]["kstar"] = 1300.0
    assert PL.extra_state(states, fits, deps, test, text)[0] == "not_added"
    states[2097152] = "censored_below"
    assert PL.extra_state(states, fits, deps, test, text)[0] == "not_added"
    states[2097152] = "next"
    assert PL.extra_state(states, fits, deps, test, text)[0] == "not_decided"
    deps, test, text = PL.EXTRAS[1][1:]
    states = {262144: "identified", 131072: "identified"}
    fits = {262144: dict(kstar=5000.0), 131072: dict(kstar=7950.0)}
    assert PL.extra_state(states, fits, deps, test, text)[0] == "add"  # 1.59
    fits[131072]["kstar"] = 8000.0
    assert PL.extra_state(states, fits, deps, test, text)[0] == "not_added"  # 1.6 is not < 1.6
    states[131072] = "unidentified"
    assert PL.extra_state(states, fits, deps, test, text)[0] == "not_added"


def test_8x_is_added_by_the_plan(tmp_path, data103):
    led = tmp_path / "ledger"
    for job, (b, k, l) in enumerate([(1048576, 1600, 3.29), (1048576, 3200, 3.27), (2097152, 800, 3.29),
                                     (2097152, 1600, 3.27)], 50):
        put_run(led, tmp_path, b, k, str(job), l)
    rows = {r["batch_tokens"]: r for r in PL.evaluate(led, data103)["batches"]}
    assert rows[4194304]["state"] == "next" and rows[4194304]["next_k"] == 400 and rows[4194304]["k_max"] == 2350
    assert rows[65536]["state"] == "not_decided"
    for p in led.glob("*_B2097152_K*_j5[23].json"):
        p.unlink()
    for job, (b, k, l) in enumerate([(2097152, 1300, 3.30), (2097152, 2600, 3.20)], 60):  # K*(4)/K*(2) = 0.66
        put_run(led, tmp_path, b, k, str(job), l)
    rows = {r["batch_tokens"]: r for r in PL.evaluate(led, data103)["batches"]}
    assert rows[2097152]["state"] == "identified" and rows[4194304]["state"] == "not_added"


# ----------------------------------------------------------------------------- 7. Fieller

def holds(fit, x):
    q = (PL.Z * PL.SIGMA) ** 2
    return (fit.alpha + fit.beta * x - T) ** 2 <= q * (1 / fit.n + (x - fit.xbar) ** 2 / fit.sxx)


def test_fieller_matches_the_set_counted_on_a_grid():
    for ps in (pts((1000, 3.300), (1400, 3.282), (2000, 3.270)), pts((3000, 3.2905), (3250, 3.2793)),
               existing() + pts((3000, 3.2910))):
        fit = PL.ols(ps)
        lo, hi = fit.fieller()
        x = np.linspace(math.log(100), math.log(1e6), 400_001)
        inside = x[holds(fit, x)]
        step = x[1] - x[0]
        assert abs(inside.min() - math.log(lo)) <= step and abs(inside.max() - math.log(hi)) <= step
        assert np.all(np.diff(np.flatnonzero(holds(fit, x))) == 1)  # one interval
        assert lo < fit.kstar() < hi
    fit = PL.ols(pts((1000, 3.2801), (1025, 3.2799)))
    assert fit.fieller() is None and fit.beta ** 2 * fit.sxx <= (PL.Z * PL.SIGMA) ** 2
    assert holds(fit, math.log(1e-3)) and holds(fit, math.log(1e12))  # not bounded


# ----------------------------------------------------------------------------- 8. K*

def test_kstar_of_a_line_and_the_side_targets():
    a, b = 4.45, -0.145
    ps = pts(*[(k, a + b * math.log(k)) for k in (2000, 3000, 4000)])
    fit, rec = FT.fit_batch(ps)
    assert rec["kstar"] == pytest.approx(math.exp((T - a) / b), rel=1e-12)
    assert rec["side"]["3.29"]["kstar"] == pytest.approx(math.exp((3.29 - a) / b), rel=1e-12)
    assert rec["side"]["3.27"]["kstar"] == pytest.approx(math.exp((3.27 - a) / b), rel=1e-12)
    assert max(abs(r["residual"]) for r in rec["residuals"]) < 1e-12 and rec["resid_sigma"] < 1e-12
    assert rec["kstar_window"] == pytest.approx(rec["kstar"], rel=1e-12)
    ps = pts(*[(k, a + b * math.log(k)) for k in (3100, 3200, 3300)])
    assert FT.fit_batch(ps)[1]["side"] == {}  # no point above 3.29 nor at or below 3.27
    se = PL.SIGMA / 0.145 * math.sqrt(1 / 3 + (math.log(rec["kstar"]) - fit.xbar) ** 2 / fit.sxx)
    assert rec["se_ln_kstar"] == pytest.approx(se, rel=1e-12)
    fit, rec = FT.fit_batch(pts((2000, 3.30), (3000, 3.28), (4000, 3.29), (5000, 3.27)))
    assert rec["outliers"] == [x["run_id"] for x in rec["residuals"] if abs(x["residual"]) > 3 * PL.SIGMA]
    assert rec["outliers"] and rec["resid_sigma"] == pytest.approx(
        math.sqrt(sum(x["residual"] ** 2 for x in rec["residuals"]) / 2))
    fit, rec = FT.fit_batch(pts((2000, 3.30), (3000, 3.30), (4000, 3.31)))
    assert rec["kstar"] is None and rec["kstar_low"] is None  # beta >= 0


# ----------------------------------------------------------------------------- 9. Bcrit

def test_border_fit_recovers_a_and_c():
    a, c = 1000.0, 2.236 * B1
    bs = [131072, 262144, 524288, 1048576, 2097152]
    got = FT.border_fit(bs, [a + c / b for b in bs], [0.01, 0.02, 0.005, 0.01, 0.03])
    assert got[0] == pytest.approx(a, rel=1e-9) and got[1] == pytest.approx(c, rel=1e-9) and got[2] < 1e-15
    assert FT.border_values(a, c) == (c / a, c / (5 * a) + 1.2 * 131072)
    got = FT.border_fit(bs, [-500 + 3736 * B1 / b for b in bs], [0.01] * 5)
    assert got[0] == pytest.approx(-500, rel=1e-8)


def on_curve(led, root, a, c, censor=(), jobs=None, extra=()):
    """Two runs per batch at K* e^(+-0.2) on L = 3.28 - 0.145 ln(K / K*), K* = a + c / b (b in units of 1x); 1x gets
    two such runs next to the 4 existing points. censor: batches given 4 runs above T up to K_max; extra: more b."""
    jobs = jobs if jobs is not None else iter(range(100, 1000))
    for b in (Fraction(1, 4), Fraction(1, 2), 1, 2, 4, *extra):
        B = int(B1 * b)
        if B in censor:
            kmax = PL.k_max([100_000_000] * 103, B)[0]
            for k, l in ((100, 3.5), (200, 3.45), (400, 3.4), (kmax, 3.3)):
                put_run(led, root, B, k, str(next(jobs)), l)
            continue
        ks = float(a + c / b)
        for e in (-0.2, 0.2):
            k = round(ks * math.exp(e))
            put_run(led, root, B, k, str(next(jobs)), T - 0.145 * math.log(k / ks))


def test_analyse_bcrit_r_and_the_csv(tmp_path, data103):
    led = tmp_path / "ledger"
    on_curve(led, tmp_path, 1000, 2236)
    runs, kst, border = FT.analyse(led, data103, n_boot=500)
    assert border["status"] == "identified", border["reasons"]
    assert border["bcrit_tokens"] == pytest.approx(2.236 * B1, rel=0.02)
    assert border["bstar_tokens"] == pytest.approx(border["c_tokens_steps"] / (5 * border["a_steps"]) + 1.2 * 131072)
    k = {r["batch_tokens"]: r.get("kstar_steps") for r in kst}
    assert [(x["pair"], x["r"]) for x in border["r"]] == [
        (f"r({PL.b_text(b)})", k[2 * b] / k[b]) for b in (131072, 262144, 524288, 1048576)]
    assert border["diagnostics"]["r_quarter"]["r"] == k[262144] / k[131072]
    assert border["bootstrap"]["seed"] == 20261025 and border["bootstrap"]["n"] == 500
    assert len(runs) == 4 + 10 and {r["name"] for r in runs if r["name"]} == {x[0] for x in PL.EXISTING_1X}
    assert sorted(border["inputs_sha256"]) == sorted(p.stem for p in led.glob("*.json"))
    assert FT.main(["--ledger-dir", str(led), "--data-dir", str(data103), "--out-dir", str(tmp_path / "o")]) == 0
    head = (tmp_path / "o" / "todo3_kstar.csv").read_text().splitlines()[0]
    assert "kstar_steps" in head and "batch_tokens" in head
    assert json.loads((tmp_path / "o" / "todo3_border.json").read_text())["bootstrap"]["n"] == 10_000


def test_analyse_cannot_summarize_and_unidentified(tmp_path, data103):
    led = tmp_path / "a"
    on_curve(led, tmp_path / "ra", -100, 3336, extra=(8,))  # a < 0 adds 8x (sec. 5.6); its runs finish it
    border = FT.analyse(led, data103, n_boot=200)[2]
    assert border["states"]["8"] == "identified"
    assert border["a_steps"] < 0 and border["status"] == "not_summarized"
    assert any("a <= 0" in r and "要約できない" in r for r in border["reasons"])
    led = tmp_path / "b"
    on_curve(led, tmp_path / "rb", 1000, 2236, censor=(1048576, 2097152))
    border = FT.analyse(led, data103, n_boot=200)[2]
    assert [c["state"] for c in border["censored"]] == ["censored_above", "censored_above"]
    assert border["status"] == "unidentified" and "2 censored batches (2 or more)" in border["reasons"]
    led = tmp_path / "c"
    on_curve(led, tmp_path / "rc", 1000, 2236, censor=(2097152,))
    border = FT.analyse(led, data103, n_boot=200)[2]
    assert border["status"] == "identified" and any("one censored batch (4x, K* > K_max 4825" in r
                                                    for r in border["reasons"])


def test_grid_points():
    assert FT.grid_points(300_000, 1_100_000) == 2 and FT.grid_points(600_000, 1_000_000) == 0
    assert FT.grid_points(524288, 524288) == 1 and FT.grid_points(100_000, 50_000_000) == 9


# ----------------------------------------------------------------------------- 10. chi^2

def test_chi2_p_values():
    for x, dof in ((3.841458820694124, 1), (5.991464547107979, 2), (7.814727903251178, 3)):
        assert FT.chi2_sf(x, dof) == pytest.approx(0.05, abs=1e-12)
    for x in (0.01, 0.5, 1, 2.5, 7, 20, 60):
        assert FT.chi2_sf(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)), rel=1e-11)
        assert FT.chi2_sf(x, 2) == pytest.approx(math.exp(-x / 2), rel=1e-11)
        assert FT.chi2_sf(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2), rel=1e-11)
    assert FT.chi2_sf(0, 3) == 1.0


# ----------------------------------------------------------------------------- 11. bootstrap

def test_bootstrap_is_reproducible_and_counts_failures():
    assert (FT.N_BOOT, FT.SEED) == (10_000, 20261025)
    # three batches whose beta / se(beta) is about 2: each has a draw with beta >= 0 about 2.3% of the time
    sxx = 2 * 0.2 ** 2
    beta = -2.0 * PL.SIGMA / math.sqrt(sxx)
    fits, runs, ident = {}, [], []
    for B, ks in ((131072, 12000), (262144, 6000), (524288, 3000)):
        ps = pts(*[(round(ks * math.exp(e)), T + beta * e) for e in (-0.2, 0.2)])
        fits[B] = PL.ols(ps)
        runs += [(B, p["K"]) for p in ps]
        ident.append(B)
    one = FT.bootstrap(runs, fits, ident, n_boot=4000, seed=7)
    assert one == FT.bootstrap(runs, fits, ident, n_boot=4000, seed=7)
    assert one != FT.bootstrap(runs, fits, ident, n_boot=4000, seed=8)
    assert one["failed_fraction"] == sum(one["failures"].values()) / 4000 and one["n_ok"] == 4000 - sum(
        one["failures"].values())
    expect = 1 - (1 - 0.5 * math.erfc(2.0 / math.sqrt(2))) ** 3
    assert one["failures"]["beta_nonneg"] / 4000 == pytest.approx(expect, abs=0.012)
    assert one["failed_fraction"] > FT.FAIL_MAX


def test_more_than_2_5_percent_failures_make_the_border_unidentified(tmp_path, data103, monkeypatch):
    led = tmp_path / "ledger"
    on_curve(led, tmp_path, 1000, 2236)
    real = FT.bootstrap
    monkeypatch.setattr(FT, "bootstrap", lambda *a: dict(real(*a), failed_fraction=0.026))
    border = FT.analyse(led, data103, n_boot=100)[2]
    assert border["status"] == "unidentified" and any("bootstrap draws failed" in r for r in border["reasons"])


# ----------------------------------------------------------------------------- 12. the TODO3 ledger

def test_ledger_todo3_names_and_fields(tmp_path):
    rec = make3(tmp_path, 4194304, 157075, "99999999")
    assert rec["run_id"] == "exp03-step4-todo3_muon36_B4194304_K157075_j99999999" and len(rec["run_id"]) <= 64
    assert SL.RUN_ID3.match(rec["run_id"]) and not SL.RUN_ID.match(rec["run_id"])
    assert len(SL.run_id3(4194304, 9_999_999, "99999999")) <= 64
    assert all(rec[k] not in (None, "") for k in SL.REQUIRED_AT_START)
    assert (rec["experiment"], rec["role"], rec["method"], rec["wandb_group"], rec["seed_role"], rec["seed"],
            rec["code_file"]) == ("exp03", "step4_sweep", "muon_track3_36", "exp03-step4-todo3", "sweep",
                                  "torch_default", "scripts/track3_sweep36.py")
    assert (rec["check"], rec["mode"], rec["batch_multiple"], rec["cap_h"], rec["hard_gpu_hour_cap"]) == (
        "sweep", "prod", "8", SL.cap_hours(4194304, 157075), SL.cap_hours(4194304, 157075))
    assert make3(tmp_path, 131072, 12900, "1")["batch_multiple"] == "1/4"
    assert rec["code_sha256"] == SL.sha256_file(REPO / "scripts/track3_sweep36.py")
    assert rec["common_sha256"] == SL.sha256_file(REPO / "scripts/track3_sweep_common.py")
    assert rec["manifest_sha256"] == rec["data_manifest_hash"] and rec["pip_freeze_sha256"]
    assert rec["save_steps"] is None and rec["save_dir"] is None and rec["probe_out"] is None


@pytest.mark.parametrize("kw, message", [
    (dict(batch=100_000), "multiple of 65536"), (dict(steps=24), "at least 25"),
    (dict(eval_tokens=13_107_200), "eval tokens"), (dict(record_enabled=0), "record enabled"),
    (dict(record_tokens=None), "record tokens"), (dict(save_steps=(10,)), "saves nothing"),
    (dict(save_dir="/x"), "saves nothing"), (dict(probe_seed=1), "no probe seed"), (dict(check="full"), "check sweep"),
    (dict(mode="det"), "check sweep")])
def test_ledger_todo3_settings(kw, message):
    args = dict(check="sweep", mode="prod", batch=131072, steps=12900, eval_tokens=EVAL, record_tokens=RECORD,
                record_enabled=1)
    args.update(kw)
    with pytest.raises(SL.LedgerError, match=message):
        SL.check_settings3(args.pop("check"), args.pop("mode"), args.pop("batch"), args.pop("steps"),
                           args.pop("eval_tokens"), args.pop("record_tokens"), args.pop("record_enabled"), **args)


def test_cap_hours():
    assert [SL.cap_hours(b, k) for b, k in ((131072, 12900), (262144, 6450), (524288, 3000), (1048576, 1600),
                                            (2097152, 800))] == [3, 2, 2, 2, 2]
    b = Fraction(131072, B1)
    t = max(12900 * (b * (Fraction(11, 10) - c) + c) + 614 * 12900 * b / 3250 for c in (0, Fraction(15, 100)))
    assert SL.cap_hours(131072, 12900) == math.ceil((Fraction(13, 10) * t + 900) / 3600)
    assert SL.cap_hours(65536, 157075) == 17 and SL.cap_hours(131072, 78475) == 13


def finished_run(tmp_path, B=131072, K=12900, job="7", final=3.2791234567, ledger=None):
    ledger = ledger or tmp_path / "ledger"
    rec = make3(tmp_path, B, K, job)
    path = SL.start(ledger, rec)
    run = Path(rec["work_dir"])
    (run / "logs").mkdir(parents=True)
    vals = [(s, "4.00000" if s < K else f"{final:.5f}") for s in S.eval_steps(B, K, EVAL)]
    (run / "logs" / "abc.txt").write_bytes((REPO / SL.NEW_CODE).read_bytes() + b"\n" + b"=" * 100 + b"\n" + "".join(
        f"step:{s}/{K} val_loss:{v} train_time:{s / 10:.3f}s step_avg:1.00ms\n" for s, v in vals).encode())
    (run / "gpu_memory.csv").write_text("t, 100, 81559, 0\n")
    (run / "sweep").mkdir()
    (run / "sweep" / "metrics.jsonl").write_text(json.dumps(dict(kind="eval", step=0, tokens=0, val_loss=10.8,
                                                                 train_time_s=0.0)) + "\n")
    (run / "sweep" / "summary.json").write_text(json.dumps(dict(final_val_loss=final, shard_plan=dict(
        discarded_tokens=4321, consumed_tokens=K * B))))
    return path, ledger


def test_ledger_todo3_finish_reads_every_digit(tmp_path):
    path, ledger = finished_run(tmp_path)
    assert SL.finish3(ledger, 131072, 12900, "7", 0, False) == (SL.run_id3(131072, 12900, "7"), "complete")
    out = TL.read_ledger(path)
    assert (out["final_val_loss"], out["final_val_loss_full"], out["discarded_tokens"]) == (3.27912, 3.2791234567,
                                                                                         4321)
    assert out["gpu_memory_used_max_mib"] == 100 and out["code_in_log_matches"] is True


def test_ledger_todo3_cli_precheck_latest_and_invalidate(tmp_path, monkeypatch, capsys):
    led = tmp_path / "ledger"
    assert SL.main(["latest", "--todo", "todo3", "--ledger-dir", str(led)]) == 2
    put_run(led, tmp_path, 131072, 12900, "70", status="stopped_cap", verdict=None)
    assert SL.main(["precheck", "--batch-tokens", "131072", "--train-steps", "12900", "--ledger-dir", str(led)]) == 1
    assert "valid ledgers of B 131072 K 12900 exist" in capsys.readouterr().err
    assert SL.main(["precheck", "--batch-tokens", "131072", "--train-steps", "12900", "--retry-of-job", "70",
                    "--ledger-dir", str(led)]) == 0
    assert "retry of exp03-step4-todo3_muon36_B131072_K12900_j70 (status stopped_cap)" in capsys.readouterr().out
    assert SL.main(["precheck", "--batch-tokens", "131072", "--train-steps", "12900", "--retry-of-job", "69",
                    "--ledger-dir", str(led)]) == 1
    assert SL.main(["latest", "--todo", "todo3", "--batch-tokens", "131072", "--train-steps", "12900",
                    "--ledger-dir", str(led)]) == 0
    assert capsys.readouterr().out.split() == ["70", "exp03-step4-todo3_muon36_B131072_K12900_j70", "stopped_cap"]
    put_run(led, tmp_path, 262144, 6450, "65", 3.29, code_sha256="0" * 64)  # now the first valid ledger
    assert SL.main(["precheck", "--batch-tokens", "524288", "--train-steps", "3000", "--ledger-dir", str(led)]) == 1
    assert "the code differs from the first valid TODO3 ledger" in capsys.readouterr().err
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    SL.invalidate(led, "70", "a test")
    SL.invalidate(led, "65", "a test")
    assert SL.main(["latest", "--todo", "todo3", "--ledger-dir", str(led)]) == 2
    assert "invalid jobs ignored: 65, 70" in capsys.readouterr().out
    assert SL.main(["precheck", "--batch-tokens", "131072", "--train-steps", "12900", "--ledger-dir", str(led)]) == 0
    with pytest.raises(SystemExit):
        SL.main(["latest", "--todo", "todo3", "--stage", "det", "--ledger-dir", str(led)])
    with pytest.raises(SystemExit):
        SL.main(["latest", "--ledger-dir", str(led)])


def test_ledger_todo3_cli_start_and_finish(tmp_path, capsys):
    manifest, pip = ledger_inputs(tmp_path)
    led = tmp_path / "ledger"
    run = tmp_path / "runs" / "exp03-todo3-B524288_j8" / "sweep_prod"
    base = ["--todo", "todo3", "--check", "sweep", "--mode", "prod", "--batch-tokens", "524288", "--train-steps",
            "3000", "--ledger-dir", str(led), "--job-id", "8"]
    start = ["start", *base, "--work-dir", str(run), "--commit", COMMIT, "--gpu-model", "H100", "--manifest",
             str(manifest), "--versions", '{"torch": "2.14.0"}', "--pip-freeze", str(pip), "--host", "w001",
             "--cap-h", "2", "--eval-tokens", "65536000", "--record-tokens", "13107200", "--record-enabled", "1"]
    assert SL.main(start) == 0
    rec = TL.read_ledger(led / "exp03-step4-todo3_muon36_B524288_K3000_j8.json")
    assert (rec["status"], rec["hostname"], rec["host"], rec["cap_h"]) == ("running", "w001", "w001", 2)
    assert SL.main(start) == 1  # the file exists (and its B and K have a valid ledger)
    assert SL.main(["finish", *base, "--torchrun-exit", "1"]) == 0
    assert TL.read_ledger(led / "exp03-step4-todo3_muon36_B524288_K3000_j8.json")["status"] == "failed"
    bad = list(start)
    bad[bad.index("--check") + 1] = "full"
    assert SL.main(bad) == 1


def test_todo2_ledgers_and_todo3_ledgers_stay_apart(tmp_path):
    led = tmp_path / "ledger"
    put_run(led, tmp_path, 524288, 3250, "80", 3.28)
    assert SL.load_all(led) == [] and SL.latest(led, "full") is None
    assert SL.run_id("full", "prod", B1, 3250, "1") == "exp03-step4-todo2_muon36_full_prod_B524288_K3250_j1"


# ----------------------------------------------------------------------------- 13. the job and submit scripts

SCRIPTS = ["todo3_run.sbatch", "todo3_submit.sh"]
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    *upload_track3_sweep_wandb.py) echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit ${FAKE_UPLOAD_EXIT:-0} ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
# torchrun --standalone --nproc_per_node=1 <script>: writes what a run of the new code would write in its directory
FAKE_TORCHRUN = """#!REALPY
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
keep = ("SWEEP_", "PROBE_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
with open(project / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(),
                            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)})) + "\\n")
script = args[2]
sys.path.insert(0, str(Path(script).parent))
import track3_sweep_check as SC
B, K = int(os.environ["SWEEP_BATCH_TOKENS"]), int(os.environ["SWEEP_TRAIN_STEPS"])
final = float(os.environ.get("FAKE_FINAL", "3.2791234567"))
steps = SC.eval_steps(B, K, 65536000)
vals = {s: (final if s == K else 4.0) for s in steps}
Path("logs").mkdir()
with open("logs/0f0f.txt", "wb") as f:
    f.write(Path(script).read_bytes() + b"\\n" + ("=" * 100 + "\\nRunning PyTorch fake\\n" + "=" * 100 + "\\n").encode())
    for s in steps:
        f.write(f"step:{s}/{K} val_loss:{vals[s]:.5f} train_time:{s / 10:.3f}s step_avg:1.00ms\\n".encode())
out = Path("sweep")
out.mkdir()
rows = []
for s in range(K + 1):
    if s in steps:
        rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=vals[s], train_time_s=s / 10))
    if s < K:
        rows.append(dict(kind="lr", step=s, lr=[[SC.ref_lr(v, s, K) for v in g] for g in SC.REF_LR["36"]]))
(out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows))
(out / "summary.json").write_text(json.dumps(dict(finished=True, final_val_loss=final, config=dict(
    batch_tokens=B, train_steps=K, eval_tokens=65536000, save_steps=[]),
    shard_plan=dict(consumed_tokens=K * B, discarded_tokens=385280))))
gpu = Path("gpu_memory.csv")
for _ in range(100):
    if gpu.exists() and gpu.stat().st_size:
        break
    time.sleep(0.05)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
""".replace("REALPY", sys.executable)
FAKE_NVIDIA_SMI = """#!/bin/sh
case " $* " in
    *" -l "*) printf 't, 1024, 81559, 0\\nt, 40123, 81559, 97\\n'; exec sleep 600 ;;
    *) echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 570.86.15' ;;
esac
"""
FAKE_SQUEUE = """#!/bin/sh
case " $* " in
    *" -j "*) echo "${FAKE_LIMIT:-2:00:00}" ;;
    *) [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE" ;;
esac
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
n=$(wc -l < "$CALLS" | tr -d ' ')
echo "Submitted batch job 900$n"
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
JOB = "4321"
COPIED = ["track3_log.py", "track3_ledger.py", "track3_sweep_ledger.py", "track3_sweep_common.py", "track3_sweep36.py",
          "track3_sweep_check.py", "upload_track3_sweep_wandb.py", "track3_sweep_plan.py", "track3_sweep_fit.py"]


class Tree:
    """A git repository with the TODO3 files, a $PROJECT (103 train shard headers) and a bin/ of stand-ins."""

    def __init__(self, tmp):
        self.tmp, self.repo, self.bin, self.project = tmp, tmp / "repo", tmp / "bin", tmp / "project"
        for rel in [f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        self.data = shard_dir(None, [100_000_000] * 103, d=self.project / "data" / "track3" / "fineweb10B")
        (self.project / "data" / "track3" / "manifest_103.json").write_text('{"files": []}\n')
        self.bin.mkdir()
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI), (self.bin / "squeue", FAKE_SQUEUE),
                           (self.bin / "sbatch", FAKE_SBATCH), (self.bin / "sacct", FAKE_SACCT)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_", "SWEEP_", "PROBE_", "CUBLAS_",
                                                                         "TODO3_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB, PROJECT=str(self.project), USER="u",
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=300)

    def lines(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def put(self, B, K, job, L=None, **kw):
        """A finished TODO3 run in this $PROJECT (its ledger and sweep_check.json)."""
        rec_root = self.tmp / "inputs"
        path = put_run(self.ledger, rec_root, B, K, job, L, **kw)
        rec = TL.read_ledger(path)
        work = self.project / "runs" / "exp03" / f"exp03-todo3-B{B}_j{job}"
        work.mkdir(parents=True, exist_ok=True)
        if kw.get("verdict", "pass") is not None:
            shutil.copy(Path(rec["work_dir"]).parent / "sweep_check.json", work)
        rec["work_dir"] = str(work / "sweep_prod")
        TL.write_ledger(path, rec)
        return path


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


def dry_lines(out, prefix):
    return [x for x in out.splitlines() if x.startswith(prefix)]


def run_line(line):
    """'DRY_RUN: run <c>: cd <dir> && env K=V ... argv...' -> (dir, {K: V}, argv)."""
    head, cmd = line.split(" && env ", 1)
    words = shlex.split(cmd)
    env = dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--"))
    return head.split(": cd ", 1)[1], env, [w for w in words if "=" not in w or w.startswith("--")]


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_header():
    text = (EXP / "todo3_run.sbatch").read_text().splitlines()
    for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                 "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
        assert line in text, line
    assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in text)  # given by todo3_submit.sh


ROUND1 = [(131072, 12900, 3), (262144, 6450, 2), (524288, 3000, 2), (1048576, 1600, 2), (2097152, 800, 2)]


def sbatch_line(B, K, h, retry=""):
    return (f"DRY_RUN: sbatch --job-name=exp03-todo3-B{B} --time={h:02d}:00:00 --export=ALL,TODO3_B={B},TODO3_K={K},"
            f"CAP_H={h},RETRY_OF={retry} experiments/exp03_track3_baseline/todo3_run.sbatch")


def test_submit_round1_dry_run(tree):
    sacct = "\n".join(["100|exp03-todo3-B131072|01:00:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1",
                       "101|exp03-todo2-full|01:00:00|gres/gpu:h100-80=1"])
    res = tree.run("todo3_submit.sh", "round1", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the round1 display of the report (pytest -s)
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [sbatch_line(*r) for r in ROUND1]
    assert "caps of the jobs to submit now: 22 SU" in res.stdout and "  spent: 2.00 SU" in res.stdout
    assert "exp03-todo2-full" not in res.stdout and "ledger check: no valid TODO3 ledger" in res.stdout
    assert "do not pull in ~/soap-cbs" in res.stdout and tree.sbatch_calls() == []
    res = tree.run("todo3_submit.sh", "round1", FAKE_QUEUE="555 exp03-todo3-B524288 PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "a TODO3 job is in the queue" in res.stderr
    tree.put(524288, 3000, "60", 3.2910)
    res = tree.run("todo3_submit.sh", "round1")
    assert res.returncode == 1 and "TODO3 ledgers exist" in res.stderr
    for args in (("retry",), ("retry", "x"), ("round2",), ("next", "1"), ()):
        res = tree.run("todo3_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args
    (tree.repo / "new.txt").write_text("x")
    res = tree.run("todo3_submit.sh", "next")
    assert res.returncode == 1 and "not clean" in res.stderr


def test_submit_next_and_retry_dry_run(tree):
    for job, (B, K, L) in enumerate([(131072, 12900, 3.2900), (262144, 6450, 3.2850), (524288, 3000, 3.2910),
                                     (1048576, 1600, 3.2760)], 61):
        tree.put(B, K, str(job), L)
    tree.put(2097152, 800, "65", status="stopped_cap", verdict=None)
    res = tree.run("todo3_submit.sh", "next", FAKE_QUEUE="555 exp03-todo3-B262144 RUNNING 0:10 2:00:00")
    assert res.returncode == 0, res.stderr
    plan = PL.evaluate(tree.ledger, tree.data, None)
    want = {(s["batch_tokens"], s["train_steps"], s["cap_h"]) for s in plan["submit"] if s["batch_tokens"] != 262144}
    got = dry_lines(res.stdout, "DRY_RUN: sbatch")
    assert sorted(got) == sorted(sbatch_line(*w) for w in want) and len(got) == 2  # 1/4x and 2x
    assert "1/2x B 262144: wait" in res.stdout and "retry it with todo3_submit.sh retry 65" in res.stdout
    res = tree.run("todo3_submit.sh", "retry", "65")
    assert res.returncode == 0, res.stderr
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [sbatch_line(2097152, 800, 2, "65")]
    assert "never because of its values" in res.stdout
    for job, err in (("61", "is complete"), ("99", "0 TODO3 ledgers of job 99")):
        res = tree.run("todo3_submit.sh", "retry", job)
        assert res.returncode == 1 and err in res.stdout + res.stderr, job
    res = tree.run("todo3_submit.sh", "retry", "65", FAKE_QUEUE="9 exp03-todo3-B2097152 PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    tree.put(524288, 3250, "70", 3.28, code_sha256="0" * 64)
    res = tree.run("todo3_submit.sh", "next")
    assert res.returncode == 1 and "differ in code_sha256" in res.stderr


def test_submit_asks_before_a_real_submission(tree):
    res = tree.run("todo3_submit.sh", "round1", dry=False, stdin="no\n")
    assert res.returncode == 1 and tree.sbatch_calls() == []
    res = tree.run("todo3_submit.sh", "round1", dry=False, stdin="yes\n")
    assert res.returncode == 0 and "exp03-todo3-B131072 9001" in res.stdout and len(tree.sbatch_calls()) == 5
    assert tree.sbatch_calls()[0] == sbatch_line(*ROUND1[0])[len("DRY_RUN: sbatch "):]


def test_run_dry_run_and_refusals(tree):
    res = tree.run("todo3_run.sbatch", TODO3_B="131072", TODO3_K="12900", CAP_H="3", FAKE_LIMIT="3:00:00",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_EVAL_TOKENS="1", PROBE_SEED="1", SWEEP_SAVE_STEPS="5")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout
    (line,) = dry_lines(res.stdout, "DRY_RUN: run sweep:")
    cwd, env, argv = run_line(line)
    work = tree.project / "runs" / "exp03" / f"exp03-todo3-B131072_j{JOB}"
    assert cwd == f"{work}/sweep_prod"
    assert argv[1:] == ["--standalone", "--nproc_per_node=1", f"{tree.repo}/scripts/track3_sweep36.py"]
    assert env == dict(SWEEP_BATCH_TOKENS="131072", SWEEP_TRAIN_STEPS="12900", SWEEP_RECORD="1",
                       TORCHINDUCTOR_CACHE_DIR=f"{cwd}/inductor_cache", TRITON_CACHE_DIR=f"{cwd}/triton_cache")
    (ledger,) = dry_lines(res.stdout, "DRY_RUN: ledger:")
    words = shlex.split(ledger.split(":", 1)[1])
    assert words[words.index("--todo") + 1] == "todo3" and words[words.index("--cap-h") + 1] == "3"
    assert words[words.index("--check") + 1] == "sweep" and "--save-steps" not in words
    assert "no valid TODO3 ledger yet" in res.stdout and not tree.ledger.exists() and not work.exists()
    for kw, err in ((dict(CAP_H="2"), "the rule gives 3"), (dict(TODO3_B="100000"), "multiple of 65536"),
                    (dict(TODO3_K="24"), "at least 25"), (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'"),
                    (dict(RETRY_OF="x"), "RETRY_OF must be")):
        args = dict(TODO3_B="131072", TODO3_K="12900", CAP_H="3", FAKE_LIMIT="3:00:00")
        args.update(kw)
        res = tree.run("todo3_run.sbatch", **args)
        assert res.returncode == 1 and err in res.stderr, kw
    tree.put(524288, 3000, "60", 3.2910, code_sha256="0" * 64)  # the first valid ledger has another code
    res = tree.run("todo3_run.sbatch", TODO3_B="131072", TODO3_K="12900", CAP_H="3", FAKE_LIMIT="3:00:00")
    assert res.returncode == 1 and "differs from the first valid TODO3 ledger" in res.stderr
    shutil.rmtree(tree.ledger)
    tree.put(131072, 12900, "61", 3.2900)
    res = tree.run("todo3_run.sbatch", TODO3_B="131072", TODO3_K="12900", CAP_H="3", FAKE_LIMIT="3:00:00")
    assert res.returncode == 1 and "valid ledgers of B 131072 K 12900 exist" in res.stderr


def test_run_real_run(tree):
    res = tree.run("todo3_run.sbatch", dry=False, TODO3_B="524288", TODO3_K="100", CAP_H="1", FAKE_LIMIT="1:00:00",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stdout + res.stderr
    (call,) = [json.loads(x) for x in tree.lines("torchrun_calls.txt")]
    assert "CUBLAS_WORKSPACE_CONFIG" not in call["env"] and not any(k.startswith("PROBE_") for k in call["env"])
    rec = TL.read_ledger(tree.ledger / f"{SL.run_id3(524288, 100, JOB)}.json")
    assert (rec["status"], rec["final_val_loss"], rec["final_val_loss_full"], rec["discarded_tokens"]) == (
        "complete", 3.27912, 3.2791234567, 385280)
    work = tree.project / "runs" / "exp03" / f"exp03-todo3-B524288_j{JOB}"
    assert json.loads((work / "sweep_check.json").read_text())["verdict"] == "pass"
    assert len(tree.lines("upload_calls.txt")) == 1 and rec["gpu_memory_used_max_mib"] == 40123
    rows = {r["batch_tokens"]: r for r in PL.evaluate(tree.ledger, tree.data)["batches"]}
    assert rows[524288]["n_new_runs"] == 1 and rows[524288]["points"][0]["L"] == 3.2791234567


# ----------------------------------------------------------------------------- 15. the review of 2026-10-26

def test_k_max_run_above_t_is_censored_at_any_number_of_runs(tmp_path, data103):
    r = PL.decide(2097152, pts((800, 3.40), (2500, 3.33), (4825, 3.30)), 4825, BETA1)
    assert (r["state"], r["next_k"]) == ("censored_above", None) and "K* > K_max 4825" in r["rule"]
    assert PL.decide(2097152, pts((800, 3.40), (2500, 3.33)), 4825, BETA1)["state"] == "next"
    assert PL.decide(2097152, pts((800, 3.27), (4825, 3.25)), 4825, BETA1)["state"] == "next"  # below: not censored
    led = tmp_path / "ledger"
    put_run(led, tmp_path, 524288, 3000, "1", 3.2910)
    for job, (k, l) in enumerate([(800, 3.40), (2500, 3.33), (4825, 3.30)], 2):
        put_run(led, tmp_path, 2097152, k, str(job), l)
    out = tmp_path / "plan.json"
    assert PL.main(["--ledger-dir", str(led), "--data-dir", str(data103), "--out", str(out)]) == 0
    row = next(r for r in json.loads(out.read_text())["batches"] if r["batch_tokens"] == 2097152)
    print(json.dumps(row, indent=1, ensure_ascii=False))  # the 4x row of the report (pytest -s)
    assert (row["state"], row["n_new_runs"], row["k_max"]) == ("censored_above", 3, 4825)


@pytest.mark.parametrize("log, point", [(None, False), ("+6e-6", False), ("-6e-6", False), ("+4e-6", True),
                                        ("-4e-6", True)])
def test_final_val_loss_full_must_match_the_log(tmp_path, data103, log, point):
    led = tmp_path / "ledger"
    put_run(led, tmp_path, 524288, 3000, "1", 3.2910)
    path = put_run(led, tmp_path, 131072, 12900, "2", 3.2900)
    rec = TL.read_ledger(path)
    rec["final_val_loss"] = None if log is None else 3.2900 + float(log)
    TL.write_ledger(path, rec)
    row = next(r for r in PL.evaluate(led, data103)["batches"] if r["batch_tokens"] == 131072)
    if point:
        assert row["state"] == "next" and row["n_points"] == 1
    else:
        assert row["state"] == "wait" and row["n_points"] == 0
        assert "differ by more than 5e-06" in row["reason"] and "protocol 13.3" in row["reason"]


@pytest.mark.parametrize("case", ["next", "wait", "cannot_plan", "over_unidentified"])
def test_border_is_in_progress_while_a_batch_is_open(tmp_path, data103, monkeypatch, case):
    led = tmp_path / "ledger"
    censor = (1048576, 2097152) if case == "over_unidentified" else ()
    on_curve(led, tmp_path, 1000, 2236, censor=censor)
    if case in ("next", "over_unidentified"):
        for p in led.glob("*_B131072_K*.json"):
            p.unlink()  # 1/4x has no run: its next K is K1
    elif case == "wait":
        put_run(led, tmp_path, 131072, 12900, "999", status="running", verdict=None)
    else:
        real = PL.evaluate

        def evaluate(*a, **kw):
            plan = real(*a, **kw)
            next(r for r in plan["batches"] if r["batch_tokens"] == 131072)["state"] = "cannot_plan"
            return plan
        monkeypatch.setattr(PL, "evaluate", evaluate)
    border = FT.analyse(led, data103, n_boot=100)[2]
    want = "cannot_plan" if case == "cannot_plan" else "next" if case != "wait" else "wait"
    assert border["status"] == "in_progress"
    assert border["reasons"][0].startswith(f"batches still in progress: 1/4x {want}")
    if case == "over_unidentified":
        assert "2 censored batches (2 or more)" in border["reasons"]
    else:
        assert border["bcrit_tokens"] > 0 and "bootstrap" in border  # given for reference


def test_next_keeps_the_plan_and_never_overwrites_it(tree):
    (tree.bin / "date").write_text('#!/bin/sh\necho 20261026T120000Z\n')
    (tree.bin / "date").chmod(0o755)
    for job, (B, K, L) in enumerate([(131072, 12900, 3.2900), (262144, 6450, 3.2850), (524288, 3000, 3.2910),
                                     (1048576, 1600, 3.2760), (2097152, 800, 3.2832)], 61):
        tree.put(B, K, str(job), L)
    plans = tree.project / "runs" / "exp03" / "todo3_plans"
    res = tree.run("todo3_submit.sh", "next")
    assert res.returncode == 0 and not plans.exists()  # DRY_RUN keeps nothing
    n = len(dry_lines(res.stdout, "DRY_RUN: sbatch"))
    ids = "-".join(f"900{i}" for i in range(1, n + 1))
    keep = plans / f"plan_20261026T120000Z_{ids}.json"
    plans.mkdir(parents=True)
    keep.write_text("old\n")
    res = tree.run("todo3_submit.sh", "next", dry=False, stdin="yes\n")
    assert res.returncode == 1 and "exists; the plan is not kept and nothing is overwritten" in res.stderr
    assert keep.read_text() == "old\n" and len(tree.sbatch_calls()) == n
    shutil.rmtree(plans)
    (tree.tmp / "sbatch_calls.txt").unlink()
    res = tree.run("todo3_submit.sh", "next", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert f"plan kept: {keep}" in res.stdout
    plan = json.loads(keep.read_text())
    assert [(s["batch_tokens"], s["train_steps"]) for s in plan["submit"]] == [
        tuple(map(int, re.search(r"TODO3_B=(\d+),TODO3_K=(\d+)", c).groups())) for c in tree.sbatch_calls()]


# ----------------------------------------------------------------------------- 14. W&B

class FakeRun:
    def __init__(self):
        self.step, self.logged, self.summary, self.artifacts, self.url = 0, [], {}, [], "https://wandb/run"

    def log(self, data, step):
        self.logged.append((step, data))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        pass


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, path):
        self.files.append(path)


class FakeWandb:
    Artifact = FakeArtifact

    def __init__(self):
        self.calls = []

    def init(self, **kw):
        self.calls.append(kw)
        self.run = FakeRun()
        return self.run


def test_wandb_names_of_a_todo3_run(tmp_path, monkeypatch):
    path, ledger = finished_run(tmp_path)
    SL.finish3(ledger, 131072, 12900, "7", 0, False)
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert W.upload(path) == 0
    kw = fake.calls[0]
    rid = "exp03-step4-todo3_muon36_B131072_K12900_j7"
    assert (kw["id"], kw["name"], kw["group"], kw["job_type"], kw["entity"], kw["project"]) == (
        rid, rid, "exp03-step4-todo3", "step4_sweep", "hasegawa01-allegheny-college", "soap-cbs")
    assert kw["config"]["final_val_loss_full"] == 3.2791234567 and kw["config"]["batch_multiple"] == "1/4"
    assert fake.run.summary["final_val_loss"] == 3.27912 and fake.run.summary["check"] == "sweep"
    assert TL.read_ledger(path)["wandb_status"] == "ok"


# Revision 3: the figure of the results, drawn from the committed result files only

def test_figure_writes_png_and_pdf(tmp_path, capsys):
    out = tmp_path / "fig" / "todo3_kstar.png"
    assert FIG.main(["--kstar", str(EXP / "results" / "todo3_kstar.csv"), "--border",
                     str(EXP / "results" / "todo3_border.json"), "--out", str(out)]) == 0
    assert capsys.readouterr().out.split() == [str(out), str(out.with_suffix(".pdf"))]
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.with_suffix(".pdf").read_bytes()[:5] == b"%PDF-"


def test_figure_ratio_labels_come_from_border_r():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    points, pairs, border = FIG.load(FIG.KSTAR, FIG.BORDER)
    fig = FIG.draw(points, pairs, border)
    drawn = [(t.get_text(), to_hex(t.get_color()), t.get_fontweight()) for t in fig.axes[0].texts
             if t.get_text().startswith("\u00d7") and "\n" not in t.get_text()]
    plt.close(fig)
    assert [FIG.ratio_label(e["r"])[0] for e in border["r"]] == ["\u00d70.35", "\u00d70.50", "\u00d70.59", "\u00d70.71"]
    assert [d[0] for d in drawn] == ["\u00d70.35", "\u00d70.50", "\u00d70.59", "\u00d70.71"]
    assert [d[0] for d in drawn if d[1] == FIG.ORANGE and d[2] == "bold"] == ["\u00d70.71"]
    assert all(d[1] == FIG.INK and d[2] == "normal" for d in drawn[:3])
    assert [FIG.ratio_label(e["r"])[0] for e in border["r"] if FIG.ratio_label(e["r"])[1]] == ["\u00d70.71"]
