"""Spec 11-4d-2a sec. 15 (exp03 stream M stage 3, the judgment's core) for scripts/track3_muonh_s3_judge.py, on made-up
data only. P1: the counted runs (with snapshot's refusals, G12), the states, T*, steps*, K*, sigma-hat, D, the intervals
and words, U and U', G4, G8, G9, the main conclusion and its statements, the check of the cluster, the draws rebuilt
from their seeds, the copy and the guards of time and environment. P2 (from the banner below): the reasons (G5), the
table, the differences (G10), the sensitivity of 0.0019 and the interval of 0.0013 only, the copy's details. Stage 2's
plan is a made-up one in a fake repository (addendum B.1); the four batches' JSON is the repository's (its bytes). No
real data of Anvil or Bridges-2 is read. CPU only."""
import builtins
import io
import json
import math
import os
import random
import shutil
import stat
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_muonh_s2_bstar as BS  # noqa: E402
import track3_muonh_s3_judge as J  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402

AFTER = datetime(2026, 12, 1, 6, 0, 0, tzinfo=timezone.utc)  # t* is 2026-12-01 04:59:59 UTC
START, END = "2026-11-28T08:00:00-05:00", "2026-11-28T10:00:00-05:00"
ADDED = "2026-11-20 15:00:00 UTC"
B1, T1 = 524288, L.T_FIRST
T0 = 1_310_720_000  # 100 x 13,107,200 (K_eq 2500)
BETA = -0.151
KMAX = {131072: 40000, 262144: 20000, 524288: 10375, 1048576: 5175, 2097152: 2575}
# Made-up K*(b) of each level (the main levels' between the two K of the first ten, the base level's own two K)
KSTAR = {"0929": {131072: 12400, 262144: 6250, 524288: 3300, 1048576: 1840, 2097152: 1180},
         "0975": {131072: 12200, 262144: 6200, 524288: 3320, 1048576: 1870, 2097152: 1200},
         "0950": {131072: 12400, 262144: 6250, 524288: 3300, 1048576: 1840}}
BASE_KS = {131072: (13000, 11800), 262144: (6500, 6000), 524288: (3250, 3400), 1048576: (1625, 2050)}
CONFIGS = [f"{r}_mu{lv}" for r in P.CONFIG_ROLES for lv in L.LEVEL_ORDER]


@pytest.fixture(autouse=True)
def fewer_draws(monkeypatch):
    """Most tests need the logic, not 10,000 draws; those that need them ask for n_full."""
    monkeypatch.setattr(J, "N_DRAWS", 400)


@pytest.fixture
def n_full(monkeypatch):
    monkeypatch.setattr(J, "N_DRAWS", 10_000)


def ks_of(level, b):
    if level == "0950":
        return BASE_KS[b]
    return tuple(k for bb, k in L.FIRST_TEN[level] if bb == b)


def curve_k(kstars, x):
    """K*(b) = A + C / b between the two points around x (b in units of 1x), the spec's formula written again."""
    pts = sorted((b / B1, k) for b, k in kstars.items())
    for (x1, k1), (x2, k2) in zip(pts, pts[1:]):
        if x1 <= x <= x2:
            a = (x2 * k2 - x1 * k1) / (x2 - x1)
            c = x1 * x2 * (k1 - k2) / (x2 - x1)
            return a + c / x
    raise AssertionError(x)


class World:
    """$PROJECT on Anvil with made-up ledgers, record and s3_inputs.json, and a fake repository (addendum B.1)."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.project = tmp / "project"
        self.ledger = self.project / "ledger" / "runs"
        self.ledger.mkdir(parents=True)
        self.runs = self.project / "runs" / "exp03"
        self.runs.mkdir(parents=True)
        self.subs = self.runs / "s3_submissions.jsonl"
        self.subs.write_text("")
        self.inputs = self.runs / "s3_inputs.json"
        self.checks = self.project / "checks"
        self.checks.mkdir()
        self.job = 60_000_000
        self.loss = {}
        self.steps = {}
        self.env_delta = lambda level, b, K: 0.001 + 0.0002 * (K % 3)
        self.kstar = {lv: dict(v) for lv, v in KSTAR.items()}
        self.add_input("calib", self.closed_plan(1), version=1)

    def next_job(self):
        self.job += 1
        return self.job

    # -- s3_inputs.json (written as inputs-add does, with a fixed added time)
    def closed_plan(self, k):
        d = self.tmp / f"closed_v{k}"
        d.mkdir()
        path = d / f"s3_plan_v{k}.json"
        path.write_text(json.dumps(dict(theta_muonh_up="0.123456789", version=k)))
        os.chmod(path, 0o600)
        return path

    def add_input(self, kind, plan=None, version=None, added=ADDED, **extra):
        f = self.tmp / f"{kind}_{len(list(self.tmp.glob(kind + '_*')))}.json"
        f.write_text(json.dumps(dict(plan_path=str(plan) if plan else None, **extra)))
        line = dict(kind=kind, path=str(f), sha256=J.sha256_file(f), version=version,
                    plan_path=str(plan) if plan else None, added_time_utc=added, **extra)
        with open(self.inputs, "a") as fh:
            fh.write(json.dumps(line) + "\n")
        return line

    def recheck(self, estimator, passed, version=None):
        plan = None if passed else self.closed_plan(version)
        return self.add_input("recheck", plan, version=None if passed else version, estimator=estimator,
                              passed=passed, run_id=L.run_id_of(f"adapt_up_mu0950_T{T1}", 1))

    def submit(self, job, labels, kind="submitted", time="2026-11-25 12:00:00 UTC"):
        line = dict(kind=kind, job_id=str(job), time_utc=time, runs=[dict(label=x) for x in labels])
        with open(self.subs, "a") as f:
            f.write(json.dumps(line) + "\n")

    def record(self, **line):
        with open(self.subs, "a") as f:
            f.write(json.dumps(line) + "\n")

    # -- ledgers
    def write(self, rec):
        (self.ledger / f"{rec['run_id']}.json").write_text(json.dumps(rec))
        return rec["run_id"]

    def copy_run(self, role, level, T, loss, steps, job=None, status="complete", end=END, start=START,
                 diverged=False, plan_version=None, invalid=False):
        job = job or self.next_job()
        label = f"{role}_mu{level}_T{T}"
        rid = L.run_id_of(label, job)
        pv = plan_version if plan_version is not None else (1 if role in ("adapt_up", "adapt_s1", "rep_up") else None)
        rec = dict(run_id=rid, run_label=label, job_id=str(job), role_name=role, level=level, experiment="exp03",
                   todo="todo9", stage="s3", status=status, diverged=diverged, stage3_copy=True, tokens=T,
                   plan_version=pv, final_val_loss=loss, calibration_run=None, start_time=start, end_time=end,
                   open_fields={"summary.json": dict(finished=True, last_eval_tokens=T, train_steps=steps)})
        if invalid:
            rec.update(invalid=True, invalid_reason="made up")
        self.loss[label], self.steps[label] = loss, steps
        return self.write(rec)

    def fixed_run(self, level, b, K, loss, job=None, status="complete", end=END, start=START, verdict="pass",
                  check_exit=0, diverged=False, invalid=False):
        job = job or self.next_job()
        label = f"fixed_mu{level}_B{b}_K{K}"
        rid = L.run_id_of(label, job)
        check = self.checks / f"{rid}.json"
        check.write_text(json.dumps(dict(verdict=verdict)))
        rec = dict(run_id=rid, run_label=label, job_id=str(job), role_name="fixed", level=level, experiment="exp03",
                   todo="todo9", stage="s3", status=status, diverged=diverged, stage3_copy=False, batch_tokens=b,
                   train_steps=K, plan_version=None, final_val_loss_full=loss, final_val_loss=round(loss, 5),
                   check_exit=check_exit, check_path=str(check), calibration_run=None, start_time=start,
                   end_time=end)
        if invalid:
            rec.update(invalid=True, invalid_reason="made up")
        self.loss[label] = loss
        return self.write(rec)

    def fixed_batch(self, level, b, kstar=None, ks=None):
        kstar = kstar or self.kstar[level][b]
        for K in ks or ks_of(level, b):
            self.fixed_run(level, b, K, 3.28 + BETA * math.log(K / kstar))

    def config(self, role, level, D=-0.05, bbar=0.8, Ts=None, beta=BETA, kstars=None):
        """Runs of a configuration whose point P lies at b-bar with D = ln(steps* / K(b-bar)): by default the first
        budget and a second T on the other side of T* (multiples of 13,107,200)."""
        s_star = curve_k(kstars or self.kstar[level], bbar) * math.exp(D)
        t_star = bbar * B1 * s_star
        if Ts is None:
            unit = 13_107_200
            Ts = (T1, math.floor(0.8 * t_star / unit) * unit if t_star < T1 else math.ceil(1.2 * t_star / unit) * unit)
        for T in Ts:
            self.copy_run(role, level, T, 3.28 + beta * math.log(T / t_star), round(T / (bbar * B1)))
        return math.log(t_star), math.log(s_star)

    def repeats(self, deltas=((0.001, 3), (-0.0015, -2), (0.002, 4))):
        for level, (dl, ds) in zip(L.LEVEL_ORDER, deltas):
            label = f"adapt_up_mu{level}_T{T1}"
            self.copy_run("rep_up", level, T1, self.loss[label] + dl, self.steps[label] + ds)

    def full(self, D=None, bbar=None, skip=()):
        for level in L.LEVEL_ORDER:
            for b in sorted(self.kstar[level]):
                if f"fixed_mu{level}_B{b}" not in skip:
                    self.fixed_batch(level, b)
        for unit in CONFIGS:
            if unit in skip:
                continue
            role, level = unit.rsplit("_mu", 1)
            self.config(role, level, D=(D or {}).get(unit, -0.05), bbar=(bbar or {}).get(unit, 0.8))
        if "repeats" not in skip:
            self.repeats()
        return self

    # -- the snapshot and the fake repository
    def snapshot(self, now=AFTER):
        return J.snapshot(self.ledger, self.subs, self.inputs, self.tmp / "s3_judge", now, "0" * 40, "testhost")

    def s2_plan(self, extra_points=(), drop=()):
        levels, job = [], 50_000_000
        for level in L.LEVEL_ORDER:
            mult = L.MULT_OF[level]
            batches, points = [], []
            sel = f"exp03-step5-muonh-s2_lr_mu{level}_x{mult}_B{B1}_K3250_j{job}"
            for b in L.FIXED_BATCHES:
                ks = ks_of(level, b) if (level != "0950" or b in BASE_KS) else (813, 1550)
                runs = []
                for K in ks:
                    job += 1
                    rid = f"exp03-step5-muonh-s2_k_mu{level}_B{b}_K{K}_j{job}"
                    if level in L.MAIN_LEVELS and (b, K) == (B1, 3250):
                        rid = sel
                    else:
                        runs.append(dict(K=K, job=str(job), run_id=rid))
                    if (level, b, K) not in drop:
                        loss = self.loss.get(f"fixed_mu{level}_B{b}_K{K}", 3.3) - self.env_delta(level, b, K)
                        points.append(dict(run_id=rid, K=K, L=loss, job=str(job), batch_tokens=b))
                batches.append(dict(batch_tokens=b, setting=L.fixed_setting(level, b), mult=mult, k_first=ks[0],
                                    runs=runs))
            points += [dict(p, batch_tokens=p["batch_tokens"]) for p in extra_points if p["level"] == level]
            levels.append(dict(level=level, lr=dict(selected=mult, selected_run_id=sel), batches=batches,
                               points=points))
        return dict(levels=levels, constants=dict(k_max={str(b): k for b, k in KMAX.items()}))

    def repo(self, **kw):
        root = self.tmp / f"fake_repo_{len(list(self.tmp.glob('fake_repo_*')))}"
        res = root / "experiments" / "exp03_track3_baseline" / "results"
        res.mkdir(parents=True)
        (res / Path(P.S2_PLAN).name).write_text(json.dumps(self.s2_plan(**kw)))
        shutil.copyfile(REPO / J.BASE_BATCHES_FILE, res / Path(J.BASE_BATCHES_FILE).name)
        return root, J.sha256_file(res / Path(P.S2_PLAN).name)

    def run(self, snap=None, **kw):
        snap = snap or self.snapshot()
        root, sha = self.repo(**kw)
        return J.run(snap, root, sha)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def tamper(snap, rel, change):
    """Changes a file of the copy and its SHA-256 in the manifest (so that only the change is tested)."""
    path = snap / rel
    path.write_text(change(path.read_text()))
    man = json.loads((snap / "manifest.json").read_text())
    for f in man["files"]:
        if f["copy"] == rel:
            f["sha256"] = J.sha256_file(path)
    (snap / "manifest.json").write_text(json.dumps(man))


def ledger_copy(snap, rid):
    return f"input/ledger/{rid}.json"


def edit_json(**fields):
    return lambda text: json.dumps(dict(json.loads(text), **fields))


def make_curve(points, gaps=(), missing=()):
    nodes = [(J.grid_index(b), b, math.log(k)) for b, k in sorted(points.items())]
    return J.Curve(nodes, sorted(gaps), set(missing))


# ----------------------------------------------------------------------------- the grid and D (secs. 3, 8; B.7 e)

def test_grid_is_ln2_in_100000_and_the_measured_batches_are_on_its_numbers():
    assert J.H == math.log(2) / 100_000
    for k, b in enumerate(L.FIXED_BATCHES):
        assert J.grid_index(b) == 100_000 * k
        assert abs(J.lnb(J.grid_index(b)) - math.log(b)) <= 4e-15
    for bad in (131071, 393216, 65536):
        with pytest.raises(J.JudgeError):
            J.grid_index(bad)
    # two octaves (1x missing): the grid between 1/2x and 2x has the same step and 200,001 numbers
    c = make_curve({262144: 6250, 1048576: 1840}, gaps=[524288], missing=[524288])
    assert c.idx == [100_000, 300_000]
    assert len(range(c.idx[0], c.idx[-1] + 1)) == 200_001
    assert c.ln_k(100_000) == math.log(6250) and c.ln_k(300_000) == math.log(1840)


def test_3_1_by_hand_inside_outside_and_neither():
    c = make_curve({262144: 6400, 524288: 3600})
    a, cc = c.segs[0]
    assert a == pytest.approx(800) and cc == pytest.approx(2800)
    k = 800 + 2800 / 0.75  # K*(0.75x) of A + C / b
    for want in (-0.05, 0.05):
        lnS = math.log(k) + want
        lnT = math.log(0.75 * B1) + lnS
        d, q, side = c.d(lnT, lnS)
        assert abs(d - want) <= J.H / 4 + 1e-9
        assert side == ("in" if want < 0 else "out")
        assert q in (158_496, 158_497)  # around ln(0.75 / 0.25) / ln 2 x 100,000
    assert c.d(math.log(1e11), math.log(100.0)) is None  # beyond the large end, no dominance


def random_curve(rng, n, lo=0, hi=4):
    batches = sorted(rng.sample([131072 << i for i in range(lo, hi + 1)], n))
    a = rng.uniform(200, 2500)
    c = rng.uniform(500, 4000)
    return {b: a + c / (b / B1) * rng.uniform(0.97, 1.03) for b in batches}


def test_the_closed_form_on_curves_without_losing_points():
    """15: with b-bar inside the curve, the grid's D and ln(steps* / K(b-bar)) differ by at most h/4 + 1e-9."""
    rng = random.Random(7)
    done = 0
    while done < 300:
        pts = random_curve(rng, rng.randint(2, 5))
        c = make_curve(pts)
        if len(J.undominated(c.nodes)) != len(c.nodes):
            continue
        x = math.exp(rng.uniform(math.log(min(pts) / B1), math.log(max(pts) / B1)))
        want = rng.uniform(-0.1, 0.1)
        if abs(want) < 1e-4:
            continue
        lnS = math.log(curve_k(pts, x)) + want
        lnT = math.log(x * B1) + lnS
        d, _, _ = c.d(lnT, lnS)
        assert abs(d - want) <= J.H / 4 + 1e-9
        done += 1


def tie(c, i, v, side):
    """A P whose grid numbers i and i + 1 give the same value of D_in (side 'in') or D_out, bit for bit: at i the
    tokens' term sets the minimum of D_in (the steps' term that of D_out), at i + 1 the other term."""
    lt0, lt1 = J.lnb(i) + c.ln_k(i), J.lnb(i + 1) + c.ln_k(i + 1)
    lk0, lk1 = c.ln_k(i), c.ln_k(i + 1)
    if side == "in":
        lnT = lt0 - v
        for _ in range(200):
            want = lt0 - lnT
            lnS = lk1 - want
            if lk1 - lnS == want:
                return lnT, lnS, want
            lnT = math.nextafter(lnT, -math.inf)
    else:
        lnS = lk0 + v
        for _ in range(200):
            want = lnS - lk0
            lnT = lt1 + want
            if lnT - lt1 == want:
                return lnT, lnS, want
            lnS = math.nextafter(lnS, math.inf)
    raise AssertionError("no tie found")


def test_b7e_the_points_around_b_bar_give_the_whole_grids_d_q_and_side():
    """Addendum B.7 e (in P1): made-up curves, P inside, outside, beyond both ends, ties and b-bar on a point."""
    rng = random.Random(11)
    cases = []
    while len(cases) < 14:
        pts = random_curve(rng, rng.randint(2, 4), 0, 3)
        c = make_curve(pts)
        if len(J.undominated(c.nodes)) != len(c.nodes):
            continue
        u = rng.uniform(-0.4, 1.4)  # b-bar also beyond the ends
        lo, hi = math.log(min(pts) / B1), math.log(max(pts) / B1)
        x = math.exp(lo + u * (hi - lo))
        xin = min(max(x, min(pts) / B1), max(pts) / B1)
        lnS = math.log(curve_k(pts, xin)) + rng.uniform(-0.08, 0.08)
        cases.append((c, math.log(x * B1) + lnS, lnS))
    c = make_curve({262144: 6400, 524288: 3600, 1048576: 2200})
    for side in ("in", "out"):
        lnT, lnS, v = tie(c, 150_000, 0.03, side)
        cases.append((c, lnT, lnS))
        got = c.d(lnT, lnS)
        assert got[1] == 150_000 and abs(got[0]) == v  # the same value: the smaller ln b
    node = J.lnb(200_000) + c.ln_k(200_000)  # b-bar on the 1x point
    cases.append((c, node - 0.02 + 1e-12, c.ln_k(200_000) - 0.02))
    for c, lnT, lnS in cases:
        assert c.d(lnT, lnS) == c.d(lnT, lnS, full=True)


def test_the_curve_through_the_measured_point_and_the_line_where_a_is_not_above_0():
    c = make_curve({262144: 6000, 524288: 3000})  # A = 0: the line in (ln tokens, ln steps)
    assert c.segs[0][0] <= 0
    mid = 150_000
    t = 0.5
    assert c.ln_k(mid) == pytest.approx(math.log(6000) + t * (math.log(3000) - math.log(6000)), abs=1e-15)
    assert c.ln_k(100_000) == math.log(6000)


# ----------------------------------------------------------------------------- the draws of one P (secs. 8, 10)

def test_f1_f2_and_the_kstar_of_a_draw():
    c = make_curve({262144: 6400, 524288: 3600})
    x = 0.5 * 2 ** (150_000.5 / 100_000 - 1)  # between two grid numbers
    lnS = math.log(curve_k({262144: 6400, 524288: 3600}, x))
    got = J.judge_draw(c, math.log(x * B1) + lnS, lnS)
    assert got[3] == "F1" and math.isnan(got[0])
    ctx = dict(batches=[262144, 524288], cls={262144: "curve", 524288: "curve"},
               idx={262144: 100_000, 524288: 200_000}, gaps=[], missing=set())
    assert J.curve_of(ctx, [math.log(6400), math.log(9000)]) == "F2"  # 1x loses to 1/2x: one point left
    assert J.curve_of(ctx, [math.log(6400), math.nan]) == "kstar"
    assert J.judge_draw("kstar", 1.0, 1.0)[3] == "kstar"
    assert J.judge_draw(c, math.nan, 1.0)[3] == "tstar"


def p_at(pts, x, d):
    lnS = math.log(curve_k(pts, x)) + d
    return math.log(x * B1) + lnS, lnS


def test_3_2_3_inside_a_missing_point_between_its_neighbours():
    pts = {131072: 12400, 262144: 6250, 1048576: 1840}
    c = make_curve(pts, gaps=[524288], missing=[524288])
    got = J.judge_draw(c, *p_at(pts, 0.8, -0.03))
    assert got[3] == "between" and got[4] == frozenset([524288])


def test_3_2_3_two_points_without_kstar_in_a_row_are_skipped_together():
    pts = {131072: 12400, 262144: 6250, 2097152: 1180}
    c = make_curve(pts, gaps=[524288, 1048576], missing=[524288])  # 1x missing, 2x a data reason
    got = J.judge_draw(c, *p_at(pts, 0.8, -0.03))
    assert got[3] == "between" and got[4] == frozenset([524288, 1048576])
    assert not got[4] <= {524288}  # a data reason among the causes: not missing only


def test_3_2_3_the_neighbours_are_those_left_after_the_losing_points():
    ctx = dict(batches=[131072, 262144, 524288, 1048576], cls={131072: "curve", 262144: "curve",
                                                               524288: "missing", 1048576: "curve"},
               idx={b: J.grid_index(b) for b in (131072, 262144, 524288, 1048576)}, gaps=[524288],
               missing={524288})
    lnk = [math.log(12400), math.log(13000), math.nan, math.log(1840)]  # 1/2x loses to 1/4x
    c = J.curve_of(ctx, lnk)
    assert [n[1] for n in c.nodes] == [131072, 1048576]
    assert c.groups == [(0, 300_000, frozenset([524288]))]
    got = J.judge_draw(c, *p_at({131072: 12400, 1048576: 1840}, 0.4, -0.03))
    assert got[3] == "between" and got[4] == frozenset([524288])


def test_3_2_3_q_on_a_neighbour_counts_both_ends_by_grid_number():
    """Q exactly on the 1/2x point, the left neighbour of a missing 1x: undetermined (both ends included). The grid's
    value at the point equals log(b), but exp of it is below 262144: the grid number must be compared."""
    pts = {131072: 12400, 262144: 6250, 1048576: 1840}
    c = make_curve(pts, gaps=[524288], missing=[524288])
    lnS = c.ln_k(100_000) - 0.03
    lnT = J.lnb(100_000) + lnS + 0.1 * J.H  # b-bar just above the point
    assert c.d(lnT, lnS)[1] == 100_000
    assert math.exp(J.lnb(100_000)) < 262144
    got = J.judge_draw(c, lnT, lnS)
    assert got[3] == "between" and got[4] == frozenset([524288])


@pytest.mark.parametrize("missing, want", [([2097152], frozenset([2097152])), ([], None)])
def test_10_ii_beyond_the_large_end(missing, want):
    """B.6 a: 2x a data reason and 4x missing beyond the large end: the cause is 4x; without it a data reason."""
    pts = {131072: 12400, 262144: 6250, 524288: 3300}
    c = make_curve(pts, gaps=[1048576] + missing, missing=missing)
    lnS = math.log(3300) - 0.5
    lnT = math.log(3300 * B1) + 0.9  # more tokens than the curve's end, fewer steps: no dominance
    got = J.judge_draw(c, lnT, lnS)
    assert got[3] == "edge" and got[4] == want


def test_10_ii_beyond_the_small_end_and_both_or_neither():
    pts = {262144: 6250, 524288: 3300}
    c = make_curve(pts, gaps=[131072], missing=[131072])
    lnS = math.log(6250) + 0.5
    lnT = math.log(6250 * 262144) - 0.9
    assert J.judge_draw(c, lnT, lnS)[4] == frozenset([131072])
    assert J.edge_cause(c, math.log(6250 * 262144) - 1, math.log(3300) - 1) is None  # both ends
    assert J.edge_cause(c, math.log(3300 * B1) - 0.01, math.log(3300) + 0.01) is None  # neither


# ----------------------------------------------------------------------------- the interval, words (sec. 9)

def test_interval_at_exactly_250_undetermined_and_251(n_full):
    v = np.linspace(-0.05, -0.01, 10_000)
    v[:250] = np.nan
    got = J.interval(v)
    assert got["n_undetermined"] == 250 and got["lo"] is not None
    assert got["lo"] == float(np.percentile(v[250:], 2.5)) and got["hi"] == float(np.percentile(v[250:], 97.5))
    v[250] = np.nan
    assert J.interval(v)["lo"] is None


def test_the_quantiles_are_numpys_linear_also_with_0():
    """9: numpy.percentile's linear, not quantile_ext (its 0 and +inf rules are for [0, +inf]; D is never exactly 0, so
    the two differ only on such values)."""
    v = np.concatenate([np.zeros(10), np.linspace(0.001, 0.05, 390)])
    got = J.interval(v)
    assert got["lo"] == float(np.percentile(v, 2.5)) > 0 and got["hi"] == float(np.percentile(v, 97.5))


def test_words_by_role_and_an_upper_end_of_exactly_0():
    assert J.word_of("主", -0.02, -0.001) == "支持"
    assert J.word_of("副", 0.001, 0.02) == "否定"
    assert J.word_of("主", -0.02, 0.0) == "決まらない"
    assert J.word_of("主", 0.0, 0.02) == "決まらない"
    assert J.word_of("探索", -0.02, -0.001) == "内側"
    assert J.word_of("記述", 0.001, 0.02) == "外側"
    assert J.word_of("探索", -0.02, 0.0) == "区間が0をまたぐ"
    assert [J.role_kind(r, lv) for r in P.CONFIG_ROLES for lv in L.LEVEL_ORDER] == [
        "記述", "主", "主", "副", "副", "副", "探索", "探索", "探索"]


# ----------------------------------------------------------------------------- 3.2's 6 (G4)

def bound_case(runs, curve=None):
    """runs: (T, L, steps); curve: {batch: K*} of the level's curve points."""
    row = dict(pts=[dict(T=t, L=lo, steps=s) for t, lo, s in runs])
    curve = curve or {131072: 12400}
    ctx = dict(batches=sorted(curve), cls={b: "curve" for b in curve}, idx={b: J.grid_index(b) for b in curve},
               point=[math.log(curve[b]) for b in sorted(curve)])
    return J.bound_of(row, ctx)


def test_g4_the_guards_of_the_bound():
    # a run at or below 3.28 on the small side: no run above with a smaller T
    assert not bound_case([(T0, 3.27, 2500), (T1, 3.30, 3250)])["used"]
    # above, below, above: T_u is the first, the only run up to it
    b = bound_case([(T0, 3.30, 2500), (T1, 3.27, 3250), (2_097_152_000, 3.29, 4000)])
    assert b["used"] and b["T_u"] == T0 and b["T_low"] == T1
    # all above 3.28 with the loss going up with T: not a bound
    b = bound_case([(T0, 3.30, 2500), (T1, 3.31, 3250)])
    assert not b["used"] and b["T_u"] == T1 and "下がっていない" in b["guard"]
    # steps not increasing with T
    b = bound_case([(T0, 3.31, 3300), (T1, 3.30, 3250)])
    assert not b["used"] and "増えていない" in b["guard"]
    # one run: used as the sentence says
    assert bound_case([(T1, 3.30, 3250)])["used"]
    # at or below 3.28 only
    assert not bound_case([(T0, 3.27, 2500), (T1, 3.26, 3250)])["used"]


def test_g4_censored_above_is_negated_and_m_inside_and_outside():
    t_max = L.T_MAX
    b = bound_case([(t_max, 3.30, 20000)], {131072: 12400, 524288: 3300})
    assert b["used"] and b["negated"]
    # a fixed point just inside and just outside e^-m of (T_u, steps_u)
    k = 3000.0
    for eps, want in ((1e-9, True), (-1e-9, False)):
        t_u = k * B1 * math.exp(J.M_BOUND + eps)
        s_u = k * math.exp(J.M_BOUND + 0.01)
        row = dict(pts=[dict(T=t_u, L=3.30, steps=s_u)])
        ctx = dict(batches=[524288], cls={524288: "curve"}, idx={524288: 200_000}, point=[math.log(k)])
        assert J.bound_of(row, ctx)["negated"] is want
    assert J.M_BOUND == pytest.approx(0.0168, abs=1e-4)


# ----------------------------------------------------------------------------- the counted runs (sec. 5)

def test_calibration_is_the_plan_tools_runs_is_calibration():
    rng = random.Random(3)
    for _ in range(300):
        nv = {e: rng.randint(1, 4) for e in ("muonh_up", "s1_d0") if rng.random() < 0.7}
        role = rng.choice(L.RUN_ROLES)
        pv = rng.choice([None, 1, 2, 3, 4, True, "2"])
        mine = J.is_calibration(dict(role=role, plan_version=pv), nv)
        theirs = P.Runs.is_calibration(SimpleNamespace(new_versions={e: (v, "/x") for e, v in nv.items()}),
                                       dict(role=role, plan_version=pv))
        assert mine == theirs


def test_end_time_with_offsets_and_t_star_exactly(world):
    world.full()
    lv, b = "0929", 131072
    cases = {"2026-12-01T13:59:59+09:00": True, "2026-11-30T23:59:59-05:00": True,
             "2026-12-01T00:00:00-05:00": False, "2026-12-01T14:00:00+09:00": False}
    rids = {}
    for k, (end, _) in enumerate(cases.items()):
        rids[end] = world.fixed_run(lv, 262144, 7000 + 25 * k, 3.25, end=end, start="2026-11-30T20:00:00-05:00")
    res = world.run()
    runs = {r["run_id"]: r for r in res["runs"]}
    for end, want in cases.items():
        assert runs[rids[end]]["counted"] is want
        if not want:
            assert runs[rids[end]]["why"] == "t*の後に終わった（t*に走っていた）"
    assert b in KSTAR[lv]


@pytest.mark.parametrize("field", ["end_time", "start_time"])
def test_a_time_without_offset_stops(world, field):
    world.full()
    rid = world.fixed_run("0929", 262144, 7000, 3.25)
    rec = json.loads((world.ledger / f"{rid}.json").read_text())
    rec[field] = "2026-11-28T10:00:00"
    (world.ledger / f"{rid}.json").write_text(json.dumps(rec))
    with pytest.raises(J.JudgeError, match="no offset"):
        world.snapshot()
    rec[field] = START if field == "start_time" else END
    (world.ledger / f"{rid}.json").write_text(json.dumps(rec))
    snap = world.snapshot()
    tamper(snap, ledger_copy(snap, rid), edit_json(**{field: "yesterday"}))
    with pytest.raises(J.JudgeError, match="cannot be read"):
        world.run(snap)


def test_not_counted_runs_and_their_state_at_t_star(world):
    world.full()
    late = world.fixed_run("0929", 262144, 7000, 3.25, end="2026-12-01T03:00:00-05:00",
                           start="2026-12-01T01:00:00-05:00")
    running = world.fixed_run("0929", 262144, 7025, 3.25, status="running", end=None,
                              start="2026-11-30T22:00:00-05:00")
    failed = world.fixed_run("0929", 262144, 7050, 3.25, status="failed")
    stopped = world.fixed_run("0929", 262144, 7075, 3.25, status="stopped")
    invalid = world.fixed_run("0929", 262144, 7100, 3.25, verdict="fail", check_exit=1, invalid=True)
    world.submit(70_000_001, ["fixed_mu0929_B262144_K7125"])
    world.submit(70_000_001, ["fixed_mu0929_B262144_K7125"], kind="recovered")  # the same run once in the list
    world.submit(70_000_002, ["fixed_mu0929_B262144_K7150"])
    world.record(kind="cancelled", job_id="70000002", time_utc="2026-11-26 12:00:00 UTC")
    res = world.run()
    why = {r["run_id"]: r["why"] for r in res["runs"]}
    assert why[late] == "t*の後に終わった（t*に待っていた）"
    assert why[running] == "t*に走っていた（記録が閉じていない）"
    assert why[failed] == "失敗" and why[stopped] == "止まった" and why[invalid] == "無効の印"
    assert [(u["label"], u["why"]) for u in res["unledgered"]] == [
        ("fixed_mu0929_B262144_K7125", "t*に待っていた（または失われた）"),
        ("fixed_mu0929_B262144_K7150", "取り消された")]


def test_two_counted_runs_of_a_label_stop(world):
    world.full()
    world.fixed_run("0929", 262144, 6500, 3.27)
    with pytest.raises(J.JudgeError, match="two counted runs"):
        world.run()


def test_calibration_runs_are_not_counted_and_their_divergence_marks_nothing(world):
    world.full()
    world.recheck("muonh_up", False, version=2)
    # the counted runs are on plan version 2; the version 1 runs added now are calibration runs
    for path in list(world.ledger.glob("*_adapt_up_*.json")) + list(world.ledger.glob("*_rep_up_*.json")):
        rec = json.loads(path.read_text())
        rec["plan_version"] = 2
        path.write_text(json.dumps(rec))
    for level in L.LEVEL_ORDER:
        world.copy_run("adapt_up", level, T1, 3.5, 4000, plan_version=1, status="failed", diverged=True)
        world.copy_run("adapt_up", level, T1 + 13_107_200, 3.2, 4100, plan_version=1)
    res = world.run()
    calib = [r for r in res["runs"] if r["why"] == "較正のrun"]
    assert len(calib) == 6
    assert not res["configs"]["adapt_up_mu0929"]["diverged"]
    assert res["configs"]["adapt_up_mu0929"]["state"] == "identified"


# ----------------------------------------------------------------------------- snapshot (sec. 4, G12) and run's guards

def test_snapshot_and_judge_refuse_at_t_star_and_read_nothing(tmp_path):
    t = datetime(2026, 12, 1, 4, 59, 59, tzinfo=timezone.utc)
    nowhere = tmp_path / "nowhere"
    with pytest.raises(J.JudgeError, match="not after t"):
        J.snapshot(nowhere, nowhere, nowhere, nowhere, t, "0" * 40, "h")
    with pytest.raises(J.JudgeError, match="not after t"):
        J.judge(nowhere, now=t, numpy_version=J.NUMPY_VERSION, porcelain="")
    assert not nowhere.exists()


def mark_check_exit_missing(world):
    rid = world.fixed_run("0929", 262144, 7000, 3.25, check_exit=None)
    return rid


@pytest.mark.parametrize("case", ["check_exit", "check_exit_invalid", "no_point", "added_after"])
def test_snapshot_refuses_g12(world, case):
    world.full()
    if case == "check_exit":
        rid = world.fixed_run("0929", 262144, 7000, 3.25, check_exit=None)
    elif case == "check_exit_invalid":
        rid = world.fixed_run("0929", 262144, 7000, 3.25, check_exit=None, verdict="fail", invalid=True)
    elif case == "no_point":
        rid = world.fixed_run("0929", 262144, 7000, 3.25, verdict="fail", check_exit=1)
    else:
        rid = "s3_inputs.json line 1"
        world.recheck("muonh_up", True)
        lines = world.inputs.read_text().splitlines()
        lines[1] = json.dumps(dict(json.loads(lines[1]), added_time_utc="2026-12-01 05:00:00 UTC"))
        world.inputs.write_text("\n".join(lines) + "\n")
    with pytest.raises(J.JudgeError, match="refused") as e:
        world.snapshot()
    assert rid in str(e.value)
    assert not (world.tmp / "s3_judge").exists()


def test_a_complete_calibration_run_without_a_point_is_not_refused(world):
    world.full()
    world.recheck("muonh_up", False, version=2)
    rid = world.copy_run("rep_up", "0950", T1 + 13_107_200, 3.3, 4000, plan_version=1)
    rec = json.loads((world.ledger / f"{rid}.json").read_text())
    rec["open_fields"]["summary.json"]["finished"] = False
    (world.ledger / f"{rid}.json").write_text(json.dumps(rec))
    for path in world.ledger.glob("*_adapt_up_*.json"):
        rec = json.loads(path.read_text())
        rec["plan_version"] = 2
        path.write_text(json.dumps(rec))
    for path in world.ledger.glob("*_rep_up_*.json"):
        rec = json.loads(path.read_text())
        if rec["run_id"] != rid:
            rec["plan_version"] = 2
            path.write_text(json.dumps(rec))
    world.run()


def test_the_copy_is_read_through_the_manifests_maps(world):
    world.full()
    world.recheck("s1_d0", True)
    snap = world.snapshot()
    man = json.loads((snap / "manifest.json").read_text())
    assert man["schema"] == J.SNAPSHOT_SCHEMA and man["t_star"] == J.T_STAR_TEXT
    assert man["snapshot_time_utc"] == "2026-12-01 06:00:00 UTC" and man["hostname"] == "testhost"
    assert len(man["check_path_map"]) == 28 and len(man["inputs_path_map"]) == 2
    # the originals are gone: run reads the copy only
    shutil.rmtree(world.checks)
    for line in world.inputs.read_text().splitlines():
        Path(json.loads(line)["path"]).unlink()
    res = world.run(snap)
    assert res["summary"]["fixed"]["fixed_mu0929_B131072"]["class"] == "curve"


def test_plan_path_and_the_closed_files_are_never_read_or_copied(world, monkeypatch):
    world.full()
    closed = world.project / "runs" / "exp03" / "a_job_j1" / "a_run"
    closed.mkdir(parents=True)
    marks = [closed / n for n in ("closed.tgz", "s3_alg1.jsonl", "cbs_probe.jsonl", "metrics.jsonl")]
    plans = sorted(world.tmp.glob("closed_v*/s3_plan_v*.json"))
    for m in marks:
        m.write_text("0.123456789")
    for rid in list(world.ledger.glob("*_adapt_up_mu0929_*.json"))[:1]:
        rec = json.loads(rid.read_text())
        rec.update(closed_path=str(marks[0]), plan_path=str(plans[0]))
        rid.write_text(json.dumps(rec))
    opened = []
    real_open = builtins.open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)  # pathlib's read_text and read_bytes
    for m in marks + plans:
        os.chmod(m, 0)
    try:
        snap = world.snapshot()
        world.run(snap)
    finally:
        for m in marks + plans:
            os.chmod(m, 0o600)
    names = {str(m) for m in marks + plans}
    assert any(x.endswith("manifest.json") for x in opened) and any("/input/ledger/" in x for x in opened)
    assert not names & set(opened)
    man = json.loads((snap / "manifest.json").read_text())
    assert not names & {f["orig"] for f in man["files"]}
    assert not any(p.name in {m.name for m in marks + plans} for p in snap.rglob("*"))


def run_stops(world, change, match):
    world.full()
    snap = world.snapshot()
    change(snap)
    with pytest.raises((J.JudgeError, P.PlanError), match=match):
        world.run(snap)


def first_fixed(snap):
    return sorted(p.name for p in (snap / "input" / "ledger").glob("*_fixed_mu0929_B131072_*"))[0]


@pytest.mark.parametrize("name, change, match", [
    ("sha", lambda s: (s / "input" / "s3_submissions.jsonl").write_text("{}\n"), "SHA-256"),
    ("extra", lambda s: (s / "input" / "ledger" / "extra.json").write_text("{}"), "does not list"),
    ("schema", lambda s: tamper_manifest(s, schema="v0"), "schema or t_star"),
    ("t_star", lambda s: tamper_manifest(s, t_star="2026-11-30T23:59:59-04:00"), "schema or t_star"),
    ("map", lambda s: tamper_manifest(s, check_path_map={}), "check_path_map"),
    ("inputs_map", lambda s: tamper_manifest(s, inputs_path_map={}), "inputs_path_map"),
    ("map_value", lambda s: tamper_manifest(s, inputs_path_map={"x": "input/nothing"}), "does not list"),
    ("check_exit", lambda s: tamper(s, "input/ledger/" + first_fixed(s), edit_json(check_exit=None)),
     "without check_exit"),
    ("no_point", lambda s: tamper(s, "input/ledger/" + first_fixed(s), edit_json(final_val_loss=3.0)),
     "no point"),
    ("run_id", lambda s: tamper(s, "input/ledger/" + first_fixed(s), edit_json(run_id="x")), "cannot be read"),
    ("size", lambda s: tamper(s, "input/ledger/" + first_fixed(s), edit_json(train_steps=1)), "run_id's"),
    ("kind", lambda s: tamper(s, "input/s3_inputs.json", lambda t: t + json.dumps(dict(
        kind="other", added_time_utc=ADDED)) + "\n"), "kind"),
    ("added", lambda s: tamper(s, "input/s3_inputs.json", lambda t: t.replace(ADDED, "2026-12-01 05:00:00 UTC")),
     "after t"),
    ("version", lambda s: tamper(s, "input/s3_inputs.json", lambda t: t + json.dumps(dict(
        kind="recheck", passed=False, version=None, added_time_utc=ADDED)) + "\n"), "without its version"),
    ("path", lambda s: tamper(s, "input/s3_inputs.json", lambda t: t.replace('"path": "', '"path": "/x')),
     "inputs_path_map"),
    ("inputs_sha", lambda s: tamper(s, sorted(json.loads((s / "manifest.json").read_text())[
        "inputs_path_map"].values())[0], lambda t: t + " "), "SHA-256"),
    ("unreadable", lambda s: tamper(s, "input/s3_submissions.jsonl", lambda t: "{"), "cannot be read"),
    ("not_object", lambda s: tamper(s, "input/s3_submissions.jsonl", lambda t: "[]\n"), "not an object"),
    ("ledger_json", lambda s: tamper(s, "input/ledger/" + first_fixed(s), lambda t: "{"), "cannot be read"),
    ("manifest_json", lambda s: (s / "manifest.json").write_text("{"), "manifest.json .* cannot be read"),
])
def test_run_stops_on_what_snapshot_refuses_and_on_what_cannot_happen(world, name, change, match):
    run_stops(world, change, match)


def tamper_manifest(snap, **fields):
    path = snap / "manifest.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **fields)))


def test_run_stops_without_the_steps_of_a_copy_run(world):
    world.full()
    snap = world.snapshot()
    rel = "input/ledger/" + sorted(p.name for p in (snap / "input" / "ledger").glob("*_simple_mu0929_*"))[0]

    def no_steps(text):
        rec = json.loads(text)
        rec["open_fields"]["summary.json"]["train_steps"] = None
        return json.dumps(rec)

    tamper(snap, rel, no_steps)
    with pytest.raises(J.JudgeError, match="number of steps"):
        world.run(snap)


def test_run_stops_on_the_repositorys_files(world, monkeypatch):
    world.full()
    snap = world.snapshot()
    root, sha = world.repo()
    with pytest.raises(J.JudgeError, match="stage 2's plan"):
        J.run(snap, root, "0" * 64)
    (root / J.BASE_BATCHES_FILE).write_text('{"batches": [131072]}')
    with pytest.raises(J.JudgeError, match="aa42a10f"):
        J.run(snap, root, sha)


@pytest.mark.parametrize("drop, extra, match", [
    ((("0929", 131072, 13000),), (), "0 points"),
    ((), (dict(level="0975", run_id="x", K=3400, L=3.3, job="1", batch_tokens=524288),), "2 points"),
    ((("0950", 262144, 6500),), (), "0 points"),
])
def test_the_check_of_the_cluster_needs_one_stage_2_point_per_pair(world, drop, extra, match):
    world.full()
    with pytest.raises(J.JudgeError, match=match):
        world.run(drop=drop, extra_points=extra)


def test_t975_outside_its_table_stops(world, monkeypatch):
    world.full()
    monkeypatch.setattr(J, "T975", {})
    with pytest.raises(J.JudgeError, match="T975"):
        world.run()


def test_t975_is_scipys():
    """B.4 f: the table against scipy.stats.t.ppf(0.975, df). On this Mac (scipy 1.18.1, numpy 2.5.3, arm64) df 6,
    11 and 20 differ from the table by 1 ulp (reported to the chat); every value is within 1 ulp."""
    scipy_stats = pytest.importorskip("scipy.stats")
    for df, v in J.T975.items():
        assert abs(float(scipy_stats.t.ppf(0.975, df)) - v) <= math.ulp(v)


# ----------------------------------------------------------------------------- the whole judgment

def test_the_full_world_and_the_summarys_form(world):
    world.full(D={"adapt_up_mu0975": 0.05, "simple_mu0929": -0.05, "simple_mu0975": 0.05})
    res = world.run()
    s = res["summary"]
    assert s["schema"] == J.SUMMARY_SCHEMA and s["manifest_sha256"] == res["manifest_sha256"]
    want = {f"fixed_mu{lv}_B{b}" for lv in L.MAIN_LEVELS for b in L.FIXED_BATCHES}
    want |= {f"fixed_mu0950_B{b}" for b in (131072, 262144, 524288, 1048576)}
    assert set(s["fixed"]) == want and len(want) == 14 and set(s["configs"]) == set(CONFIGS)
    for u in CONFIGS:
        if s["configs"][u]["role_kind"] in ("探索", "記述"):
            assert s["configs"][u]["word"] not in ("支持", "否定")
    assert all(f == dict(state="identified", **{"class": "curve"}, ln_kstar=f["ln_kstar"]) for f in s["fixed"].values())
    c = s["configs"]
    assert c["adapt_up_mu0929"]["word"] == "支持" and c["adapt_up_mu0975"]["word"] == "否定"
    assert c["simple_mu0929"]["word"] == "内側" and c["simple_mu0975"]["word"] == "外側"
    assert c["adapt_up_mu0950"]["role_kind"] == "記述" and c["adapt_up_mu0950"]["word"] == "内側"
    assert s["main_conclusion"] == "支持されなかった"
    for u in CONFIGS:
        assert set(c[u]) == {"role_kind", "state", "case", "outcome", "word", "reason", "ln_T_star",
                             "ln_steps_star", "D", "lo", "hi", "n_undetermined", "n_missing_only"}
        assert c[u]["case"] == "a" and c[u]["outcome"] == "出た" and c[u]["n_undetermined"] == 0
        assert abs(c[u]["D"] - (0.05 if u in ("adapt_up_mu0975", "simple_mu0975") else -0.05)) < 2e-3
    assert s["env_check"]["verdict"] == "合" and s["env_check"]["n_pairs"] == 18
    assert set(s) == {"schema", "manifest_sha256", "sigma_hat", "sigma_hat_steps", "sigma_a", "fixed", "configs",
                      "diff", "main_conclusion", "env_check"}


def test_t_star_steps_star_and_k_star_are_the_fits(world):
    world.full()
    res = world.run()
    cfg = res["configs"]["adapt_s1_mu0975"]
    pts = sorted((r for r in res["runs"] if r["counted"] and r["role"] == "adapt_s1" and r["level"] == "0975"),
                 key=lambda r: (int(r["job"]), r["run_id"]))
    fit = TP.Fit([r["T"] // B1 for r in pts], [r["L"] for r in pts])
    ln_t = (3.28 - fit.alpha) / fit.beta + math.log(B1)
    assert cfg["ln_T_star"] == pytest.approx(ln_t, abs=1e-12)
    xs = sorted((math.log(r["T"]), math.log(r["steps"])) for r in pts)
    (x0, y0), (x1, y1) = xs
    assert cfg["ln_steps_star"] == pytest.approx(y0 + (ln_t - x0) * (y1 - y0) / (x1 - x0), abs=1e-12)
    assert not cfg["extrapolated"]
    row = res["fixed"]["fixed_mu0975_B262144"]
    assert row["ln_kstar"] == pytest.approx(math.log(6200), abs=1e-9)
    assert res["summary"]["configs"]["adapt_s1_mu0975"]["ln_T_star"] == cfg["ln_T_star"]


def test_steps_star_outside_the_runs_is_extrapolated_and_marked(world):
    """G6: three runs whose least-squares line crosses 3.28 below the smallest T; steps* from the nearest two."""
    world.full(skip=("adapt_up_mu0929", "repeats"))
    runs = ((76 * 13_107_200, 3.2801), (T1, 3.24), (183 * 13_107_200, 3.23))
    for T, loss in runs:
        world.copy_run("adapt_up", "0929", T, loss, round(T / (0.8 * B1)))
    world.repeats()
    res = world.run()
    cfg = res["configs"]["adapt_up_mu0929"]
    assert cfg["state"] == "identified" and cfg["extrapolated"]
    xs = [math.log(T) for T, _ in runs]
    ys = [math.log(round(T / (0.8 * B1))) for T, _ in runs]
    assert cfg["ln_T_star"] < xs[0]
    want = ys[0] + (cfg["ln_T_star"] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    assert cfg["ln_steps_star"] == pytest.approx(want, abs=1e-12)
    assert cfg["residual_sigma"] is not None and cfg["outcome"] == "出た"
    res["environment"] = {}
    assert f"ln Tの当てはめの残差のσ（記述）：{cfg['residual_sigma']!r}" in "\n".join(J.table_lines(res))
    assert "（外挿、G6）" in "\n".join(J.table_lines(res))


def test_draws_rebuilt_from_the_seeds_at_some_numbers(world, n_full):
    """15 (P1): fixed ln K*, adaptive T* and steps* and D of draw k, made again from the seeds by hand."""
    world.full(D={"adapt_up_mu0929": -0.02})
    snap = world.snapshot()
    root, sha = world.repo()
    res = J.run(snap, root, sha)
    dr = res["_draws"]
    sig = res["sigma"]
    level, unit = "0929", "adapt_up_mu0929"
    fixed = sorted((r for r in res["runs"] if r["counted"] and r["fixed"] and r["level"] == level),
                   key=lambda r: (int(r["job"]), r["run_id"]))
    noise = np.random.default_rng(20261025 + 100 + 1).normal(0.0, 0.0013, size=(10_000, len(fixed)))
    pts = sorted((r for r in res["runs"] if r["counted"] and r["role"] == "adapt_up" and r["level"] == level),
                 key=lambda r: (int(r["job"]), r["run_id"]))
    rng = np.random.default_rng(20261925 + 100 + 10 * 1 + 1)
    a_noise = rng.normal(0.0, sig["sigma_a"], size=(10_000, len(pts)))
    s_noise = rng.normal(0.0, sig["sigma_hat_steps"], size=10_000)
    for k in (0, 1, 4321, 9999):
        lnk = {}
        for j, b in enumerate(L.FIXED_BATCHES):
            cols = [i for i, r in enumerate(fixed) if r["batch"] == b]
            f0 = TP.Fit([fixed[i]["K"] for i in cols], [fixed[i]["L"] for i in cols])
            f1 = TP.Fit([fixed[i]["K"] for i in cols], [f0.alpha + f0.beta * math.log(fixed[i]["K"]) + noise[k, i]
                                                        for i in cols])
            lnk[b] = (3.28 - f1.alpha) / f1.beta
            assert dr[f"fixed_lnk_{level}"][k, j] == pytest.approx(lnk[b], abs=1e-9)
        f0 = TP.Fit([r["T"] // B1 for r in pts], [r["L"] for r in pts])
        f1 = TP.Fit([r["T"] // B1 for r in pts], [f0.alpha + f0.beta * math.log(r["T"] // B1) + a_noise[k, i]
                                                  for i, r in enumerate(pts)])
        ln_t = (3.28 - f1.alpha) / f1.beta + math.log(B1)
        xs = sorted((math.log(r["T"]), math.log(r["steps"])) for r in pts)
        (x0, y0), (x1, y1) = xs
        ln_s = y0 + (ln_t - x0) * (y1 - y0) / (x1 - x0) + s_noise[k]
        assert dr[f"lnT_{unit}"][k] == pytest.approx(ln_t, abs=1e-9)
        assert dr[f"lnS_{unit}"][k] == pytest.approx(ln_s, abs=1e-9)
        assert dr[f"D_{unit}"][k] == pytest.approx(grid_d(lnk, ln_t, ln_s), abs=1e-9)


def grid_d(lnk, ln_t, ln_s):
    """D of 3.1 on the whole grid, written again with numpy (no point loses on the made-up curves)."""
    bs = sorted(lnk)
    i = np.arange(0, 100_000 * (len(bs) - 1) + 1)
    x = np.exp(math.log(131072) + i * (math.log(2) / 100_000)) / B1
    k = np.empty(len(i))
    for j, (b1, b2) in enumerate(zip(bs, bs[1:])):
        x1, x2, k1, k2 = b1 / B1, b2 / B1, math.exp(lnk[b1]), math.exp(lnk[b2])
        a = (x2 * k2 - x1 * k1) / (x2 - x1)
        c = x1 * x2 * (k1 - k2) / (x2 - x1)
        sl = slice(100_000 * j, 100_000 * (j + 1) + 1)
        k[sl] = a + c / x[sl]
    lk = np.log(k)
    lk[::100_000] = [lnk[b] for b in bs]
    lt = np.log(x * B1) + lk
    d_out = np.max(np.minimum(ln_t - lt, ln_s - lk))
    d_in = np.max(np.minimum(lt - ln_t, lk - ln_s))
    return d_out if d_out > 0 else -d_in


def test_the_same_copy_gives_the_same_draws_and_the_job_ids_are_numbers(world):
    world.full()
    # a batch with runs in jobs 999 and 1000: 999 first (as a number), the strings would put 1000 first
    for job, K in ((1000, 5925), (999, 6500)):
        for p in world.ledger.glob(f"*_fixed_mu0975_B262144_K{K}_*.json"):
            p.unlink()
        world.fixed_run("0975", 262144, K, 3.28 + BETA * math.log(K / 6200), job=job)
    snap = world.snapshot()
    root, sha = world.repo()
    a, b = J.run(snap, root, sha), J.run(snap, root, sha)
    assert a["summary"] == b["summary"]
    for k in a["_draws"]:
        assert np.array_equal(a["_draws"][k], b["_draws"][k], equal_nan=True)
    order = [r["job"] for r in sorted((r for r in a["runs"] if r["counted"] and r["fixed"] and r["level"] == "0975"),
                                      key=lambda r: (int(r["job"]), r["run_id"]))]
    assert order[:2] == ["999", "1000"]
    fixed = [r for r in a["runs"] if r["counted"] and r["fixed"] and r["level"] == "0975"]
    fixed.sort(key=lambda r: (int(r["job"]), r["run_id"]))
    noise = np.random.default_rng(20261025 + 100 + 2).normal(0.0, 0.0013, size=(J.N_DRAWS, len(fixed)))
    cols = [i for i, r in enumerate(fixed) if r["batch"] == 262144]
    assert cols == [0, 1]
    f0 = TP.Fit([fixed[i]["K"] for i in cols], [fixed[i]["L"] for i in cols])
    y = [f0.alpha + f0.beta * math.log(fixed[i]["K"]) + noise[7, i] for i in cols]
    f1 = TP.Fit([fixed[i]["K"] for i in cols], y)
    assert a["_draws"]["fixed_lnk_0975"][7, 1] == pytest.approx((3.28 - f1.alpha) / f1.beta, abs=1e-12)


def test_the_adaptive_generator_draws_the_losses_then_the_steps(world):
    """G2, and sigma_a (above 0.0013 here) for every configuration, not the main two only."""
    world.full(skip=("repeats",))
    world.repeats(deltas=((0.004, 3), (-0.003, -2), (0.005, 4)))
    res = world.run()
    sig = res["sigma"]
    assert sig["sigma_a"] == sig["sigma_hat"] > 0.0013
    for unit, c, ell in (("simple_mu0950", 3, 0), ("adapt_s1_mu0929", 2, 1), ("adapt_up_mu0950", 1, 0)):
        cfg = res["configs"][unit]
        pts = sorted(cfg["pts"], key=lambda r: (int(r["job"]), r["run_id"]))
        rng = np.random.default_rng(20261925 + 100 + 10 * c + ell)
        noise = rng.normal(0.0, sig["sigma_a"], size=(J.N_DRAWS, len(pts)))
        steps = rng.normal(0.0, sig["sigma_hat_steps"], size=J.N_DRAWS)
        f0 = TP.Fit([r["T"] // B1 for r in pts], [r["L"] for r in pts])
        lnT = J.refit_lnk(f0, noise) + math.log(B1)
        assert np.array_equal(res["_draws"][f"lnT_{unit}"], lnT, equal_nan=True)
        want = np.asarray(J.steps_at(cfg["xs"], cfg["ys"], lnT)) + steps
        assert np.array_equal(res["_draws"][f"lnS_{unit}"], want, equal_nan=True)


# ----------------------------------------------------------------------------- the states and the boundary

def test_fixed_batch_states_cannot_plan_divergence_and_missing(world):
    world.full(skip=("fixed_mu0950_B1048576", "fixed_mu0950_B524288", "fixed_mu0950_B262144",
                     "fixed_mu0929_B2097152", "fixed_mu0975_B2097152", "fixed_mu0975_B1048576"))
    for K in (25, 50, 75, 100):  # four at or below 3.28 from K 25: half of 25 is not below it
        world.fixed_run("0950", 1048576, K, 3.20)
    world.fixed_run("0950", 524288, 3250, 3.30)
    world.fixed_run("0950", 524288, 3400, 3.5, status="failed", diverged=True)
    world.fixed_run("0950", 262144, 6500, 3.5, status="failed", diverged=True)
    world.fixed_run("0950", 131072, 12000, 3.5, status="failed", diverged=True)
    world.fixed_run("0975", 2097152, 2575, 3.40)  # above 3.28 at K_max
    world.fixed_run("0975", 1048576, 1625, 3.30)
    res = world.run()
    f = res["summary"]["fixed"]
    assert f["fixed_mu0950_B1048576"] == dict(state="cannot_plan", **{"class": "data"}, ln_kstar=None)
    assert f["fixed_mu0950_B524288"]["state"] == "next" and f["fixed_mu0950_B524288"]["class"] == "data"
    assert f["fixed_mu0950_B262144"]["state"] == "no_points" and f["fixed_mu0950_B262144"]["class"] == "data"
    assert f["fixed_mu0950_B131072"]["class"] == "curve"
    assert f["fixed_mu0929_B2097152"] == dict(state="no_points", **{"class": "missing"}, ln_kstar=None)
    assert f["fixed_mu0975_B2097152"]["class"] == "excluded"
    assert f["fixed_mu0975_B1048576"] == dict(state="next", **{"class": "missing"}, ln_kstar=None)
    # G9: the base level has one curve point and no missing point: data, with the explore and describe words
    c = res["summary"]["configs"]
    assert c["simple_mu0950"]["word"] == "データの理由（曲線の点が2つ未満）"
    assert c["adapt_s1_mu0950"]["word"] == "決まらない（曲線の点が2つ未満）"
    assert c["adapt_up_mu0950"]["D"] is None and c["adapt_up_mu0950"]["n_undetermined"] is None


def test_g9_with_missing_points_cannot_be_judged(world):
    world.full(skip=("fixed_mu0950_B1048576", "fixed_mu0950_B524288", "fixed_mu0950_B262144"))
    res = world.run()
    c = res["summary"]["configs"]["adapt_s1_mu0950"]
    assert c["outcome"] == "行えなかった" and c["word"] is None and c["D"] is None


def test_a_missing_1x_point_makes_the_main_level_cannot_and_a_data_reason_does_not(world):
    world.full(skip=("fixed_mu0929_B524288",))
    res = world.run()
    c = res["summary"]["configs"]["adapt_up_mu0929"]
    assert c["n_undetermined"] == J.N_DRAWS and c["n_missing_only"] == J.N_DRAWS
    assert c["outcome"] == "行えなかった" and c["lo"] is None
    assert res["configs"]["adapt_up_mu0929"]["undetermined"]["causes"] == {"524288": J.N_DRAWS}


def test_a_data_reason_point_gives_undetermined_over_2_5_percent(world):
    world.full(skip=("fixed_mu0929_B524288",))
    world.fixed_run("0929", 524288, 3250, 3.27)  # both sides with beta >= 0: unfittable, a data reason
    world.fixed_run("0929", 524288, 3400, 3.29)
    res = world.run()
    st = res["summary"]["fixed"]["fixed_mu0929_B524288"]
    assert (st["state"], st["class"]) == ("unfittable", "data")
    for unit, word in (("adapt_up_mu0929", "決まらない（未定が2.5%を超えた）"),
                       ("simple_mu0929", "未定が2.5%を超えて区間なし")):
        c = res["summary"]["configs"][unit]
        assert c["outcome"] == "出た" and c["word"] == word and c["n_missing_only"] == 0


def test_a_configuration_whose_only_run_diverged_is_b(world):
    world.full(skip=("adapt_s1_mu0929",))
    world.copy_run("adapt_s1", "0929", T1, 3.5, 4000, status="failed", diverged=True)
    res = world.run()
    c = res["summary"]["configs"]["adapt_s1_mu0929"]
    assert (c["state"], c["case"], c["outcome"], c["word"]) == ("no_points", "b", "出た", "決まらない（データの理由）")


def test_case_c_with_and_without_the_bound(world):
    world.full(skip=("simple_mu0975", "adapt_s1_mu0975"))
    world.copy_run("simple", "0975", T1, 3.29, 4062)  # one run above 3.28: next; its bound loses no point
    world.copy_run("adapt_s1", "0975", 260 * 13_107_200, 3.30, 1500)  # 4x's point has fewer tokens and steps
    res = world.run()
    c = res["summary"]["configs"]
    assert (c["simple_mu0975"]["case"], c["simple_mu0975"]["outcome"]) == ("c", "行えなかった")
    assert c["adapt_s1_mu0975"]["state"] == "next" and c["adapt_s1_mu0975"]["case"] == "c"
    assert c["adapt_s1_mu0975"]["word"] == "否定" and c["adapt_s1_mu0975"]["outcome"] == "出た"
    assert res["configs"]["adapt_s1_mu0975"]["bound"]["by"] == 2097152


def test_censored_above_is_b_and_negated(world):
    world.full(skip=("adapt_up_mu0975", "repeats"))
    for T in (L.T_MAX // 2 // 13_107_200 * 13_107_200, L.T_MAX):
        world.copy_run("adapt_up", "0975", T, 3.30 + 0.01 * (T == L.T_MAX // 2 // 13_107_200 * 13_107_200), 6000 +
                       1000 * (T == L.T_MAX))
    res = world.run()
    c = res["summary"]["configs"]["adapt_up_mu0975"]
    assert c["case"] == "b" and c["word"] == "否定"


# ----------------------------------------------------------------------------- sigma-hat (3.5, boundary 3)

def test_sigma_hat_sigma_hat_steps_and_sigma_a(world):
    world.full()
    res = world.run()
    s = res["summary"]
    dl = [0.001, -0.0015, 0.002]
    assert s["sigma_hat"] == pytest.approx(math.sqrt(sum(x * x for x in dl) / 6), abs=1e-12)
    assert s["sigma_a"] == max(0.0013, s["sigma_hat"])
    pairs = res["sigma"]["pairs"]
    assert s["sigma_hat_steps"] == pytest.approx(math.sqrt(sum(p["dlns"] ** 2 for p in pairs) / 6), abs=1e-15)


def test_without_sigma_hat_g9_is_still_cannot(world):
    """B.4 a: sigma-hat none comes before G9: one curve point and no missing point is 行えなかった, not 出た."""
    world.full(skip=("repeats", "fixed_mu0950_B262144", "fixed_mu0950_B524288", "fixed_mu0950_B1048576"))
    for K in (25, 50, 75, 100):
        world.fixed_run("0950", 1048576, K, 3.20)  # cannot_plan
    for b, (k1, k2) in ((524288, (3250, 3400)), (262144, (6000, 6500))):
        world.fixed_run("0950", b, k1, 3.27)  # both sides, beta >= 0: unfittable
        world.fixed_run("0950", b, k2, 3.29)
    res = world.run()
    assert [res["fixed"][f"fixed_mu0950_B{b}"]["class"] for b in (131072, 262144, 524288, 1048576)] == [
        "curve", "data", "data", "data"]
    for u in ("adapt_up_mu0950", "adapt_s1_mu0950", "simple_mu0950"):
        c = res["summary"]["configs"][u]
        assert (c["outcome"], c["word"], c["D"]) == ("行えなかった", None, None)


def test_a_missing_repeat_makes_every_a_cannot_and_keeps_d(world):
    world.full(skip=("repeats",))
    for level in ("0950", "0929"):
        label = f"adapt_up_mu{level}_T{T1}"
        world.copy_run("rep_up", level, T1, world.loss[label] + 0.001, world.steps[label])
    res = world.run()
    s = res["summary"]
    assert s["sigma_hat"] is None and s["sigma_a"] is None and s["sigma_hat_steps"] is None
    assert res["sigma"]["partial"]["n"] == 2
    assert [{k: m[k] for k in ("level", "unit", "label", "diverged")} for m in res["sigma"]["missing"]] == [
        dict(level="0975", unit="rep_up_mu0975", label=f"rep_up_mu0975_T{T1}", diverged=False)]
    for u in CONFIGS:
        c = s["configs"][u]
        assert c["outcome"] == "行えなかった" and c["word"] is None and c["D"] is not None
        assert c["lo"] is None and c["n_undetermined"] is None
    assert s["main_conclusion"] == "2026-12-05までに行えなかった"


def test_the_first_adapt_up_of_a_pair_diverged(world):
    world.full(skip=("adapt_up_mu0975", "repeats"))
    world.copy_run("adapt_up", "0975", T1, 3.5, 4000, status="failed", diverged=True)
    world.copy_run("adapt_up", "0975", T0, 3.29, 3125)
    for level in ("0950", "0929"):
        label = f"adapt_up_mu{level}_T{T1}"
        world.copy_run("rep_up", level, T1, world.loss[label] + 0.001, world.steps[label])
    world.copy_run("rep_up", "0975", T1, 3.27, 4062)
    res = world.run()
    assert [{k: m[k] for k in ("level", "unit", "label", "diverged")} for m in res["sigma"]["missing"]] == [
        dict(level="0975", unit="adapt_up_mu0975", label=f"adapt_up_mu0975_T{T1}", diverged=True)]
    assert res["summary"]["sigma_hat"] is None


# ----------------------------------------------------------------------------- U and U' (boundary 4)

def test_u_prime_at_2_5_percent_decides_between_cannot_and_out(monkeypatch, world):
    world.full()
    snap = world.snapshot()
    root, sha = world.repo()
    n = J.N_DRAWS
    for n_mo, want in ((n - n // 40, "行えなかった"), (n - n // 40 - 1, "出た")):
        def fake(curves, lnT, lnS, missing, n_mo=n_mo):
            D = np.full(J.N_DRAWS, np.nan)
            return D, dict(kinds={"between": J.N_DRAWS}, causes={}, n_missing_only=n_mo)
        monkeypatch.setattr(J, "draws_of", fake)
        c = J.run(snap, root, sha)["summary"]["configs"]["adapt_up_mu0929"]
        assert c["outcome"] == want and c["n_missing_only"] == n_mo
        assert c["word"] == (None if want == "行えなかった" else "決まらない（未定が2.5%を超えた）")


def boundary_ctx(cls):
    batches = sorted(cls)
    return dict(level="0929", batches=batches, cls=cls, idx={b: J.grid_index(b) for b in batches},
                gaps=[b for b in batches if cls[b] in ("data", "missing")],
                missing={b for b in batches if cls[b] == "missing"})


@pytest.mark.parametrize("scene", ["inside", "end_shrinks", "overlap", "data_end"])
def test_the_four_scenes_of_the_boundary(scene):
    """Four scenes of todo9's boundary 4 (reviewer AI's boundary_U2.py was not available here; made from the text):
    an inside missing point, a missing end point that shrinks the curve, causes that overlap (a missing and a data
    point), and P beyond an end with no missing point there."""
    ks = KSTAR["0929"]
    if scene == "inside":
        cls = {b: "curve" for b in ks} | {524288: "missing"}
        x, d, want_kind, want_mo = 0.8, -0.03, "between", True
    elif scene == "end_shrinks":
        cls = {b: "curve" for b in ks} | {2097152: "missing"}
        x, d, want_kind, want_mo = 3.0, -0.6, "edge", True
    elif scene == "overlap":
        cls = {b: "curve" for b in ks} | {524288: "missing", 1048576: "data"}
        x, d, want_kind, want_mo = 0.8, -0.03, "between", False
    else:
        cls = {b: "curve" for b in ks} | {2097152: "data"}
        x, d, want_kind, want_mo = 3.0, -0.6, "edge", False
    ctx = boundary_ctx(cls)
    lnk = [math.log(ks[b]) if cls[b] == "curve" else math.nan for b in ctx["batches"]]
    c = J.curve_of(ctx, lnk)
    pts = {b: ks[b] for b in ks if cls[b] == "curve"}
    if x > max(pts) / B1:  # more tokens and fewer steps than the curve's large end: no dominance
        end = max(pts)
        lnS = math.log(pts[end]) - 0.3
        lnT = math.log(end * pts[end]) + 0.3
    else:
        lnT, lnS = p_at(pts, x, d)
    got = J.judge_draw(c, lnT, lnS)
    assert got[3] == want_kind
    assert (got[4] is not None and got[4] <= ctx["missing"]) is want_mo
    D, und = J.draws_of([c] * J.N_DRAWS, np.full(J.N_DRAWS, lnT), np.full(J.N_DRAWS, lnS), ctx["missing"])
    assert np.isnan(D).all() and und["n_missing_only"] == (J.N_DRAWS if want_mo else 0)
    assert und["kinds"] == {want_kind: J.N_DRAWS}


# ----------------------------------------------------------------------------- the main conclusion (sec. 12)

def conc(*pairs):
    configs = {f"adapt_up_mu{lv}": dict(unit=f"adapt_up_mu{lv}", outcome=o, word=w)
               for lv, (o, w) in zip(L.MAIN_LEVELS, pairs)}
    return J.main_conclusion(configs)


def test_the_four_forms_of_the_main_conclusion():
    assert conc(("出た", "支持"), ("出た", "支持"))["text"] == "RQ3（主）は支持された"
    got = conc(("出た", "支持"), ("出た", "決まらない（未定が2.5%を超えた）"))
    assert got["text"] == "支持されなかった" and got["counts"]["決まらない"] == 1
    assert got["undecided_kinds"] == ["決まらない（未定が2.5%を超えた）"]
    got = conc(("出た", "否定"), ("行えなかった", None))
    assert got["text"] == "支持されなかった" and got["counts"] == {"支持": 0, "否定": 1, "決まらない": 0,
                                                                  "行えなかった": 1}
    assert conc(("出た", "支持"), ("行えなかった", None))["text"] == "2026-12-05までに行えなかった"
    assert conc(("行えなかった", None), ("行えなかった", None))["text"] == "2026-12-05までに行えなかった"


def test_the_statements_go_to_the_console_judge_json_and_table_md(world):
    world.full(D={"adapt_up_mu0975": 0.0})
    snap = world.snapshot()
    root, sha = world.repo()
    real = J.run
    out = io.StringIO()
    J.run = lambda s, r, h: real(s, root, sha)
    try:
        res = J.judge(snap, now=AFTER, numpy_version=J.NUMPY_VERSION, porcelain="", head="f" * 40)
    finally:
        J.run = real
    with redirect_stdout(out):
        print("\n".join(J.console_lines(res)))
    console = out.getvalue()
    table = (snap / "out" / "table.md").read_text()
    judged = json.loads((snap / "out" / "judge.json").read_text())
    for text in (console, table, json.dumps(judged, ensure_ascii=False)):
        for s in J.STATEMENTS + (J.NOT_NO_EFFECT, J.R2_0813):
            assert s in text
        assert "主の結論" in text or "main_conclusion" in text
    assert judged["environment"]["numpy"] == J.NUMPY_VERSION and judged["environment"]["head"] == "f" * 40
    assert json.loads((snap / "out" / "summary.json").read_text()) == res["summary"]
    with np.load(snap / "out" / "draws.npz") as z:
        assert "D_adapt_up_mu0929" in z.files and "fixed_lnk_0950" in z.files


# ----------------------------------------------------------------------------- the check of the cluster (sec. 13)

def test_the_check_of_the_cluster_and_its_records(world):
    world.full()
    res = world.run()
    env = res["env_check"]
    d = [p["d"] for p in env["pairs"]]
    assert env["n_pairs"] == 18 and env["verdict"] == "合"
    assert env["mean_d"] == pytest.approx(np.mean(d), abs=1e-15)
    half = J.T975[17] * np.std(d, ddof=1) / math.sqrt(18)
    assert env["lo"] == pytest.approx(np.mean(d) - half, abs=1e-12)
    assert env["without_1x"]["n_pairs"] == 16 and len(env["base_pairs"]) == 3
    assert env["with_base"]["n_pairs"] == 21
    assert env["sigma_A"] is None and env["sigma_A_note"] == "定義できない（根号の中が0以下）"


def test_the_check_of_the_cluster_with_missing_pairs_and_a_mismatch(world):
    world.env_delta = lambda level, b, K: 0.01
    world.full(skip=("fixed_mu0975_B131072", "fixed_mu0975_B262144", "fixed_mu0975_B524288",
                     "fixed_mu0975_B1048576", "fixed_mu0975_B2097152", "fixed_mu0929_B262144",
                     "fixed_mu0929_B524288", "fixed_mu0929_B1048576", "fixed_mu0929_B2097152"))
    world.fixed_run("0929", 262144, 6500, 3.30)
    res = world.run()
    env = res["summary"]["env_check"]
    assert env["n_pairs"] == 3 and env["verdict"] == "クラスタの不一致"
    assert res["main_conclusion"]["cluster_mismatch"] == dict(mean_d=env["mean_d"])
    assert f"クラスタの不一致：dの平均 {env['mean_d']!r}" in J.console_lines(res)
    world2 = World(world.tmp / "w2")
    world2.full(skip=tuple(f"fixed_mu{lv}_B{b}" for lv in L.MAIN_LEVELS for b in L.FIXED_BATCHES))
    world2.fixed_run("0929", 131072, 13000, 3.30)
    env = world2.run()["summary"]["env_check"]
    assert env == dict(n_pairs=1, mean_d=env["mean_d"], lo=None, hi=None, verdict="判定できない")
    world3 = World(world.tmp / "w3")
    world3.full(skip=tuple(f"fixed_mu{lv}_B{b}" for lv in L.MAIN_LEVELS for b in L.FIXED_BATCHES))
    env = world3.run()["summary"]["env_check"]
    assert env == dict(n_pairs=0, mean_d=None, lo=None, hi=None, verdict="判定できない")


def test_sigma_a_of_the_cluster_when_the_root_is_positive(world):
    world.env_delta = lambda level, b, K: 0.001 + 0.004 * ((K // 25) % 2)
    world.full()
    env = world.run()["env_check"]
    assert env["sigma_A"] == pytest.approx(math.sqrt(env["var_d"] - 0.0013 ** 2), abs=1e-15)


# ----------------------------------------------------------------------------- time, environment, command line

def test_judge_stops_with_another_numpy_a_dirty_tree_an_early_snapshot_and_an_existing_out(world):
    world.full()
    snap = world.snapshot()
    with pytest.raises(J.JudgeError, match="numpy"):
        J.judge(snap, now=AFTER, numpy_version="2.5.2", porcelain="")
    with pytest.raises(J.JudgeError, match="not clean"):
        J.judge(snap, now=AFTER, numpy_version=J.NUMPY_VERSION, porcelain="?? x\n")
    early = world.tmp / "early"
    shutil.copytree(snap, early)
    tamper_manifest(early, snapshot_time_utc="2026-12-01 04:59:59 UTC")
    with pytest.raises(J.JudgeError, match="not after t"):
        J.judge(early, now=AFTER, numpy_version=J.NUMPY_VERSION, porcelain="")
    (snap / "out").mkdir()
    with pytest.raises(J.JudgeError, match="not overwritten"):
        J.judge(snap, now=AFTER, numpy_version=J.NUMPY_VERSION, porcelain="")


def test_snapshot_refuses_an_input_file_changed_after_inputs_add(world):
    world.full()
    path = Path(json.loads(world.inputs.read_text().splitlines()[0])["path"])
    path.write_text(path.read_text() + " ")
    with pytest.raises(J.JudgeError, match="SHA-256 changed"):
        world.snapshot()


def test_jsonable_and_git():
    t = datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc)
    got = J.jsonable({"a": np.int64(3), "b": [t, np.float32(0.5), math.nan], "_c": 1, "pts": [], "fit": 0,
                      "d": frozenset([2, 1])})
    assert got == {"a": 3, "b": ["2026-12-01T06:00:00+00:00", 0.5, None], "d": [1, 2]}
    assert J.git("--version").startswith("git version")


def test_snapshot_never_overwrites_a_snapshot(world):
    world.full()
    world.snapshot()
    with pytest.raises(J.JudgeError, match="not overwritten"):
        world.snapshot()


def test_the_command_line_has_no_time_argument(capsys):
    for argv in (["--help"], ["snapshot", "--help"], ["judge", "--help"]):
        with pytest.raises(SystemExit):
            J.main(argv)
        text = capsys.readouterr().out
        assert "--now" not in text and "time" not in text.split("usage:")[1].split("\n")[0]
    for argv in (["snapshot", "--now", "2026-12-02T00:00:00+00:00"], ["judge", "x", "--now", "2026-12-02"]):
        with pytest.raises(SystemExit) as e:
            J.main(argv)
        assert e.value.code == 2


class Clock(datetime):
    when = AFTER

    @classmethod
    def now(cls, tz=None):
        return cls.when.astimezone(tz)


def test_the_command_line_before_and_after_t_star(world, monkeypatch, capsys):
    world.full()
    monkeypatch.setattr(J, "datetime", Clock)
    monkeypatch.setattr(J, "git", lambda *a: "" if a[0] == "status" else "e" * 40 + "\n")
    monkeypatch.setenv("PROJECT", str(world.project))
    Clock.when = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    assert J.main(["snapshot"]) == 1
    assert "not after t" in capsys.readouterr().err
    Clock.when = AFTER
    monkeypatch.delenv("PROJECT")
    assert J.main(["snapshot"]) == 1
    assert "PROJECT is not set" in capsys.readouterr().err
    monkeypatch.setenv("PROJECT", str(world.project))
    assert J.main(["snapshot", "--ledger-dir", str(world.ledger)]) == 0
    root = Path(capsys.readouterr().out.split("snapshot: ")[1].strip())
    assert root.parent == world.project / "runs" / "exp03" / "s3_judge"
    Clock.when = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    assert J.main(["judge", str(root)]) == 1
    assert "not after t" in capsys.readouterr().err
    Clock.when = AFTER
    repo_root, sha = world.repo()
    monkeypatch.setattr(J, "REPO", repo_root)
    monkeypatch.setattr(P, "S2_PLAN_SHA256", sha)
    assert J.main(["judge", str(root)]) == 0
    out = capsys.readouterr().out
    assert "主の結論：" in out and (root / "out" / "summary.json").is_file()
    assert json.loads((root / "out" / "judge.json").read_text())["environment"]["head"] == "e" * 40


# ============================================================================= P2 (sec. 15)
# ----------------------------------------------------------------------------- sigma 0.0019 and 0.0013 only

def test_the_0019_and_0013_columns_are_sigma_times_standard_normal_bit_for_bit(world):
    world.full()
    res = world.run()
    dr = res["_draws"]
    level, unit = "0929", "adapt_s1_mu0929"
    fixed = sorted((r for r in res["runs"] if r["counted"] and r["fixed"] and r["level"] == level),
                   key=lambda r: (int(r["job"]), r["run_id"]))
    z = np.random.default_rng(J.seed_fixed(level)).standard_normal((J.N_DRAWS, len(fixed)))
    for sigma, name in ((0.0013, f"fixed_lnk_{level}"), (0.0019, f"fixed_lnk_0019_{level}")):
        for j, b in enumerate(L.FIXED_BATCHES):
            cols = [i for i, r in enumerate(fixed) if r["batch"] == b]
            fit = TP.Fit([fixed[i]["K"] for i in cols], [fixed[i]["L"] for i in cols])
            assert np.array_equal(dr[name][:, j], J.refit_lnk(fit, sigma * z[:, cols]), equal_nan=True)
    n13 = np.random.default_rng(J.seed_fixed(level)).normal(0.0, 0.0013, size=z.shape)
    n19 = np.random.default_rng(J.seed_fixed(level)).normal(0.0, 0.0019, size=z.shape)
    assert np.array_equal(n13, 0.0013 * z) and np.array_equal(n19, 0.0019 * z)
    assert np.allclose(n13 * (0.0019 / 0.0013), n19, rtol=1e-15, atol=0)
    cfg = res["configs"][unit]
    za = np.random.default_rng(J.seed_adapt("adapt_s1", level)).standard_normal((J.N_DRAWS, len(cfg["pts"])))
    lnT = J.refit_lnk(cfg["fit"], 0.0013 * za) + J.LN_B1
    assert np.array_equal(dr[f"lnT_0013_{unit}"], lnT)
    assert np.array_equal(dr[f"lnS_0013_{unit}"], J.steps_at(cfg["xs"], cfg["ys"], lnT))  # no steps added
    for key in ("sens_0019", "only_0013"):
        assert set(cfg[key]) == {"lo", "hi", "n_undetermined", "n_missing_only"}  # no word
    assert cfg["only_0013"]["lo"] is not None and cfg["sens_0019"]["lo"] is not None


def test_without_sigma_hat_the_0013_interval_is_kept_and_no_sensitivity(world):
    world.full(skip=("repeats",))
    res = world.run()
    c = res["configs"]["adapt_up_mu0929"]
    assert c["only_0013"]["lo"] is not None and c["sens_0019"] is None and c["outcome"] == "行えなかった"
    assert "D_adapt_up_mu0929" not in res["_draws"] and "D_0013_adapt_up_mu0929" in res["_draws"]


# ----------------------------------------------------------------------------- the differences (G10)

def test_the_differences_of_the_same_draw_numbers(world):
    world.full(D={"adapt_s1_mu0929": -0.02, "simple_mu0929": 0.03})
    res = world.run()
    dr, d = res["_draws"], res["differences"]["0929"]
    assert np.array_equal(dr["diff_up_minus_s1_0929"], dr["D_adapt_up_mu0929"] - dr["D_adapt_s1_mu0929"])
    want = J.interval(dr["D_adapt_up_mu0929"] - dr["D_adapt_simple_mu0929"]) if False else None
    assert want is None
    diff = dr["D_adapt_up_mu0929"] - dr["D_simple_mu0929"]
    iv = J.interval(diff)
    assert d["up_minus_simple"] == dict(computed=True, D=res["configs"]["adapt_up_mu0929"]["D"]
                                        - res["configs"]["simple_mu0929"]["D"], lo=iv["lo"], hi=iv["hi"],
                                        n_undetermined=iv["n_undetermined"], n_missing_only=None)
    s = res["summary"]["diff"]["0929"]["up_minus_simple"]
    assert s == dict(D=d["up_minus_simple"]["D"], lo=iv["lo"], hi=iv["hi"], n_undetermined=iv["n_undetermined"])
    assert "word" not in d["up_minus_s1"]


def test_a_difference_is_undetermined_where_either_draw_is():
    up = dict(unit="adapt_up_mu0950", case="a", lo=-0.1, D=-0.05)
    s1 = dict(unit="adapt_s1_mu0950", case="a", lo=-0.1, D=-0.02)
    simple = dict(unit="simple_mu0950", case="c", lo=None, D=None)
    configs = {c["unit"]: c for c in (up, s1, simple)}
    a = np.linspace(-0.06, -0.04, J.N_DRAWS)
    b = np.linspace(-0.03, -0.01, J.N_DRAWS)
    a[:5], b[3:12] = np.nan, np.nan
    draws = {"D_adapt_up_mu0950": a, "D_adapt_s1_mu0950": b}
    got = J.differences(configs, draws, "0950")
    assert got["up_minus_s1"]["n_undetermined"] == 12 and got["up_minus_s1"]["lo"] is None  # 12 x 40 > 400
    assert got["up_minus_s1"]["D"] == pytest.approx(-0.03)
    assert got["up_minus_simple"] == dict(computed=False, why="2の(a)で区間が出ていない：simple_mu0950")
    up["D"] = None
    assert J.differences(configs, draws, "0950")["up_minus_s1"]["D"] is None


def test_no_difference_when_an_interval_does_not_come_out(world):
    world.full(skip=("fixed_mu0929_B524288",))
    res = world.run()
    assert res["differences"]["0929"]["up_minus_s1"]["computed"] is False
    assert res["summary"]["diff"]["0929"] == dict(up_minus_s1=None, up_minus_simple=None)
    assert res["summary"]["diff"]["0975"]["up_minus_s1"] is not None


# ----------------------------------------------------------------------------- the reasons (sec. 11, G5)

def sub(kind, time="2026-11-25 12:00:00 UTC", **kw):
    return dict(kind=kind, time_utc=time, **kw)


U = "simple_mu0975"


def test_deferred_and_its_four_reasons():
    for why, want in (("su", "SUの上限"), ("su_below", "SUの上限"), ("balance", "SUの上限"), ("window", "期限")):
        last = J.last_lines([sub("deferred", runs=[dict(label=f"{U}_T{T1}", unit=U, reason=why)])])
        assert last[U]["reason"] == want and last[U]["detail"] == [why]


@pytest.mark.parametrize("codes, want", [(["6"], "SUの上限"), (["7_low"], "SUの上限"), (["6", "7_low"], "SUの上限"),
                                         (["6", "5"], "期限"), (["6_unreadable"], "期限"), (["7_unreadable"], "期限"),
                                         (["8"], "期限"), ([], "期限")])
def test_refused_and_its_codes(codes, want):
    last = J.last_lines([sub("refused", codes=codes, runs=[dict(label=f"{U}_T{T1}", unit=U, codes=codes)])])
    assert last[U]["reason"] == want


def test_a_refused_line_with_code_4_ack_retry_ok_and_lines_after_t_star_are_not_read():
    lines = [sub("deferred", runs=[dict(label=f"{U}_T{T1}", unit=U, reason="su")]),
             sub("refused", time="2026-11-30 06:00:00 UTC", codes=["4", "6"], runs=[dict(label="x", unit=U)]),
             sub("ack", unit=U), sub("retry_ok", label=f"{U}_T{T1}"),
             sub("deferred", time="2026-12-01 05:00:00 UTC", runs=[dict(label="x", unit=U, reason="window")])]
    assert J.last_lines(lines)[U]["reason"] == "SUの上限" and J.last_lines(lines)[U]["line"] == 0


def test_submitted_labels_cancelled_jobs_and_the_files_order():
    lines = [sub("deferred", runs=[dict(label=f"{U}_T{T1}", unit=U, reason="su")]),
             sub("submitted", job_id="7", runs=[dict(label=f"{U}_T{T1}"), dict(label="fixed_mu0929_B262144_K6500")]),
             sub("cancelled", job_id="7"),
             sub("recovered", job_id="8", runs=[dict(label="adapt_s1_mu0950_T1703936000")])]
    last = J.last_lines(lines)
    assert last[U]["kind"] == "cancelled" and last[U]["reason"] == "期限"
    assert last["fixed_mu0929_B262144"]["kind"] == "cancelled"
    assert last["adapt_s1_mu0950"]["kind"] == "recovered"
    same = [sub("submitted", job_id="9", runs=[dict(label=f"{U}_T{T1}")]),
            sub("deferred", runs=[dict(label=f"{U}_T{T1}", unit=U, reason="balance")])]  # the same second
    assert J.last_lines(same)[U]["reason"] == "SUの上限"
    assert J.last_lines(same[::-1])[U]["reason"] == "期限"
    assert J.reason_of({}, U) == dict(line=None, kind=None, time_utc=None, detail=None, reason="期限", unit=U)
    with pytest.raises(J.JudgeError, match="no unit"):
        J.last_lines([sub("submitted", job_id="1", runs=[dict(label="bad")])])
    with pytest.raises(J.JudgeError, match="UTC"):
        J.last_lines([sub("deferred", time="2026-11-25", runs=[])])
    assert J.combined(["期限", "SUの上限"]) == "期限" and J.combined(["SUの上限", "発散"]) == "発散"
    assert J.combined(["SUの上限"]) == "SUの上限" and J.combined([]) is None


def test_the_reasons_in_the_judgment(world):
    world.full(skip=("simple_mu0975", "fixed_mu0929_B524288", "fixed_mu0950_B262144", "fixed_mu0950_B524288",
                     "fixed_mu0950_B1048576"))
    world.copy_run("simple", "0975", T1, 3.29, 4062)
    world.record(kind="deferred", time_utc="2026-11-29 10:00:00 UTC",
                 runs=[dict(label="simple_mu0975_T2000000000", unit="simple_mu0975", reason="su")])
    world.record(kind="refused", time_utc="2026-11-29 11:00:00 UTC", codes=["7_low"],
                 runs=[dict(label="fixed_mu0929_B524288_K3250", unit="fixed_mu0929_B524288", codes=["7_low"])])
    res = world.run()
    c = res["summary"]["configs"]
    assert (c["simple_mu0975"]["outcome"], c["simple_mu0975"]["reason"]) == ("行えなかった", "SUの上限")
    assert (c["adapt_up_mu0929"]["outcome"], c["adapt_up_mu0929"]["reason"]) == ("行えなかった", "SUの上限")
    assert res["configs"]["adapt_up_mu0929"]["missing_causes"][0]["unit"] == "fixed_mu0929_B524288"
    assert (c["adapt_s1_mu0950"]["outcome"], c["adapt_s1_mu0950"]["reason"]) == ("行えなかった", "期限")  # G9
    assert res["fixed"]["fixed_mu0929_B524288"]["reason"]["reason"] == "SUの上限"


def test_the_reason_of_a_missing_repeat_and_of_a_diverged_one(world):
    world.full(skip=("repeats", "adapt_up_mu0975"))
    world.copy_run("adapt_up", "0975", T1, 3.5, 4000, status="failed", diverged=True)
    world.copy_run("adapt_up", "0975", T0, 3.29, 3125)
    world.copy_run("rep_up", "0975", T1, 3.27, 4062)
    label = f"adapt_up_mu0929_T{T1}"
    world.copy_run("rep_up", "0929", T1, world.loss[label] + 0.001, world.steps[label])
    world.record(kind="deferred", time_utc="2026-11-29 10:00:00 UTC",
                 runs=[dict(label=f"rep_up_mu0950_T{T1}", unit="rep_up_mu0950", reason="su_below")])
    res = world.run()
    got = {m["label"]: m["reason"] for m in res["sigma"]["missing"]}
    assert got == {f"rep_up_mu0950_T{T1}": "SUの上限", f"adapt_up_mu0975_T{T1}": "発散"}
    assert res["sigma"]["reason"] == "発散"
    assert res["summary"]["configs"]["adapt_up_mu0929"]["reason"] == "発散"


# ----------------------------------------------------------------------------- the table (boundary 7)

def test_the_table_lists_the_runs_not_counted_the_bounds_and_sigma_a(world):
    world.full(skip=("simple_mu0975",))
    world.copy_run("simple", "0975", T1, 3.29, 4062)
    world.copy_run("simple", "0975", 2_097_152_000, 3.2, 5000, end="2026-12-01T02:00:00-05:00",
                   start="2026-11-30T22:00:00-05:00")
    world.copy_run("simple", "0975", 2_110_259_200, 3.2, 5000, end="2026-12-01T05:00:00-05:00",
                   start="2026-12-01T01:00:00-05:00")
    world.submit(70_000_001, [f"simple_mu0975_T{2_123_366_400}"])
    world.submit(70_000_002, [f"simple_mu0975_T{2_136_473_600}"])
    world.record(kind="cancelled", job_id="70000002", time_utc="2026-11-26 12:00:00 UTC")
    world.add_input("base_interval", batches=[131072, 262144])
    snap = world.snapshot()
    root, sha = world.repo()
    res = J.run(snap, root, sha)
    res["environment"] = dict(numpy="2.5.3", python="3", platform="p", machine="m", head="h")
    text = "\n".join(J.table_lines(res))
    assert "t*の後に終わった（t*に走っていた）" in text and "t*の後に終わった（t*に待っていた）" in text
    assert f"simple_mu0975_T{2_123_366_400} job 70000001：t*に待っていた（または失われた）" in text
    assert f"simple_mu0975_T{2_136_473_600} job 70000002：取り消された" in text
    assert "T*の界：下界 T_u 1703936000" in text and "定義できない（根号の中が0以下）" in text
    assert "印：s3_inputs.jsonのbase_batches [131072, 262144]" in text
    assert "数えたrun：" in text and "最終val loss" in text and "## 差の区間（G10、記述）" in text
    assert "σ＝0.0019の感度" in text and "0.0013だけの区間（記述）" in text


def test_the_table_of_a_missing_point_and_of_missing_repeats(world):
    world.full(skip=("fixed_mu0929_B524288", "repeats"))
    for level in ("0950", "0929"):
        label = f"adapt_up_mu{level}_T{T1}"
        world.copy_run("rep_up", level, T1, world.loss[label] + 0.001, world.steps[label])
    res = world.run()
    res["environment"] = {}
    text = "\n".join(J.table_lines(res))
    assert "そろった組だけ（記録、2組）" in text and f"欠けた組：rep_up_mu0975_T{T1}：期限" in text
    assert "fixed_mu0929_B524288：状態 no_points、分け方 missing" in text
    assert "最後の行：行なし" in text


def test_the_table_of_an_interval_that_does_not_come_out(world):
    world.full(skip=("fixed_mu0929_B524288",))
    res = world.run()
    res["environment"] = {}
    text = "\n".join(J.table_lines(res))
    assert "欠けた点の原因：fixed_mu0929_B524288" in text and "区間なし（未定" in text
    world2 = World(world.tmp / "w2")
    world2.full(skip=("fixed_mu0929_B524288",))
    world2.fixed_run("0929", 524288, 3250, 3.27)
    world2.fixed_run("0929", 524288, 3400, 3.29)
    res = world2.run()
    res["environment"] = {}
    text = "\n".join(J.table_lines(res))
    assert "「決まらない」の種類：未定が2.5%を超えた" in text


# ----------------------------------------------------------------------------- the copy's details (appendix A.1)

def test_the_copy_is_byte_for_byte_with_its_names(world):
    world.full()
    check_job = world.ledger / "exp03-step5-muonh-s3_check_fused_j123.json"  # glob of load_runs, not a run
    check_job.write_text(json.dumps(dict(run_id="exp03-step5-muonh-s3_check_fused_j123")))
    other = world.ledger / "exp03-step5-muonh-s2_k_mu0929_B131072_K13000_j5.json"  # not the glob
    other.write_text("{}")
    world.add_input("base_interval", batches=[131072, 262144, 524288, 1048576])
    snap = world.snapshot()
    assert snap.name == "20261201T060000Z"
    man = json.loads((snap / "manifest.json").read_text())
    copies = {f["copy"]: f for f in man["files"]}
    assert "input/ledger/exp03-step5-muonh-s3_check_fused_j123.json" in copies
    assert not any("muonh-s2" in c for c in copies)
    for f in man["files"]:
        assert Path(f["orig"]).is_absolute() and Path(f["orig"]).read_bytes() == (snap / f["copy"]).read_bytes()
        assert f["sha256"] == J.sha256_file(snap / f["copy"])
    lines = [json.loads(x) for x in world.inputs.read_text().splitlines()]
    assert [man["inputs_path_map"][x["path"]] for x in lines] == [
        f"input/inputs_files/{i}_{Path(x['path']).name}" for i, x in enumerate(lines)]
    for orig, rel in man["check_path_map"].items():
        assert rel == f"input/check/{Path(orig).stem}.s2_check.json"
    assert set(man) == {"schema", "snapshot_time_utc", "t_star", "tools_head", "hostname", "files", "check_path_map",
                        "inputs_path_map"}
    assert man["tools_head"] == "0" * 40
    world.run(snap)


def test_snapshot_refuses_a_missing_check_file_or_record(world):
    world.full()
    rid = world.fixed_run("0929", 262144, 7000, 3.25, verdict="fail", check_exit=1, invalid=True)
    (world.checks / f"{rid}.json").unlink()
    world.subs.unlink()
    with pytest.raises(J.JudgeError) as e:
        world.snapshot()
    assert f"{rid}: its check_path" in str(e.value) and "s3_submissions.jsonl is missing" in str(e.value)
    assert not (world.tmp / "s3_judge").exists()
    world.subs.write_text("")
    (world.checks / f"{rid}.json").write_text("{}")
    inputs = world.inputs.read_text()
    world.inputs.unlink()  # read_inputs gives no line for a missing file; snapshot refuses it
    with pytest.raises(J.JudgeError, match="s3_inputs.json is missing"):
        world.snapshot()
    world.inputs.write_text(inputs)
    world.snapshot()


def test_run_needs_the_record_of_the_copy(world):
    world.full()
    snap = world.snapshot()
    (snap / "input" / "s3_submissions.jsonl").unlink()
    man = json.loads((snap / "manifest.json").read_text())
    man["files"] = [f for f in man["files"] if f["copy"] != "input/s3_submissions.jsonl"]
    (snap / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(J.JudgeError, match="is missing"):
        world.run(snap)


def test_the_table_lists_the_last_line_of_every_unit(world):
    world.full()
    world.record(kind="deferred", time_utc="2026-11-29 10:00:00 UTC",
                 runs=[dict(label=f"nocal_up_mu0950_T{T1}", unit="nocal_up_mu0950", reason="window")])
    res = world.run()
    res["environment"] = {}
    text = "\n".join(J.table_lines(res))
    assert "- nocal_up_mu0950：期限（最後の行：deferred 2026-11-29 10:00:00 UTC ['window']）" in text
    assert "- fixed_mu0950_B1048576：期限（最後の行：行なし）" in text


def test_the_tool_runs_as_a_program(monkeypatch, capsys):
    import runpy
    tool = REPO / "scripts" / "track3_muonh_s3_judge.py"
    monkeypatch.setattr(sys, "argv", [str(tool), "--help"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(tool), run_name="__main__")
    assert e.value.code == 0 and "snapshot" in capsys.readouterr().out


# ============================================================================= fix 1 (2026-11-24): C1 and C2
# ----------------------------------------------------------------------------- C1: out/ only with all four files

def judged_world(world):
    """The full world's result, with the environment judge adds before write_outputs."""
    world.full()
    res = world.run()
    res["environment"] = dict(numpy=J.NUMPY_VERSION, python="3", platform="p", machine="m", head="a" * 40)
    return res


@pytest.mark.parametrize("how", ["savez", "nan", "fsync"])
def test_fix1_c1_a_failure_part_way_leaves_neither_out_nor_a_temporary_folder(world, monkeypatch, how):
    """C1-1: np.savez failing and a NaN that json.dumps refuses (summary.json, the last file written before the fix),
    and os.fsync failing at the second file in the temporary folder: the error comes out, and neither out/ nor a
    temporary folder is left."""
    res = judged_world(world)
    parent = world.tmp / "snap"
    parent.mkdir()
    if how == "savez":
        def savez(*a, **k):
            raise OSError("made-up savez failure")
        monkeypatch.setattr(J.np, "savez", savez)
        want = pytest.raises(OSError, match="made-up savez failure")
    elif how == "nan":
        res["summary"]["sigma_hat"] = math.nan
        want = pytest.raises(ValueError, match="not JSON compliant")
    else:
        calls, real_fsync = [], os.fsync

        def fsync(fd):
            calls.append(fd)
            if len(calls) == 2:
                raise OSError("made-up fsync failure")
            real_fsync(fd)
        monkeypatch.setattr(J.os, "fsync", fsync)
        want = pytest.raises(OSError, match="made-up fsync failure")
    with want:
        J.write_outputs(parent / "out", res)
    assert list(parent.iterdir()) == []


def test_fix1_c1_the_four_files_only_through_a_temporary_folder_with_the_same_contents(world, monkeypatch):
    """C1-2: judge writes out/ with the four files only, through a temporary folder .out.partial-<pid>-<8 hex digits>
    beside it (each file fsynced) that is renamed to out/ and not left; the contents are those of the formulas before
    the fix. A temporary folder left by a killed judge neither stops judge nor is touched."""
    import re
    world.full()
    snap = world.snapshot()
    left = snap / ".out.partial-1-0123abcd"
    left.mkdir()
    (left / "judge.json").write_text("{")
    before = sorted(p.name for p in snap.iterdir())
    root, sha = world.repo()
    real, real_rename, real_fsync = J.run, os.rename, os.fsync
    renames, synced = [], []

    def rename(src, dst):
        renames.append((Path(src), Path(dst), sorted(p.name for p in Path(src).iterdir())))
        real_rename(src, dst)

    def fsync(fd):
        synced.append(fd)
        real_fsync(fd)
    monkeypatch.setattr(J, "run", lambda s, r, h: real(s, root, sha))
    monkeypatch.setattr(J.os, "rename", rename)
    monkeypatch.setattr(J.os, "fsync", fsync)
    res = J.judge(snap, now=AFTER, numpy_version=J.NUMPY_VERSION, porcelain="", head="f" * 40)
    out = snap / "out"
    four = ["draws.npz", "judge.json", "summary.json", "table.md"]
    assert sorted(p.name for p in out.iterdir()) == four
    assert sorted(p.name for p in snap.iterdir()) == sorted(before + ["out"])
    assert (left / "judge.json").read_text() == "{" and [p.name for p in left.iterdir()] == ["judge.json"]
    [(tmp, dst, names)] = renames
    assert dst == out and tmp.parent == snap and names == four and not tmp.exists()
    assert re.fullmatch(rf"\.out\.partial-{os.getpid()}-[0-9a-f]{{8}}", tmp.name)
    assert len(synced) == 4
    dumps = dict(indent=1, ensure_ascii=False, allow_nan=False)
    assert (out / "judge.json").read_text() == json.dumps(J.jsonable(res), **dumps) + "\n"
    assert (out / "table.md").read_text() == "\n".join(J.table_lines(res)) + "\n"
    assert (out / "summary.json").read_text() == json.dumps(res["summary"], **dumps) + "\n"
    with np.load(out / "draws.npz") as z:
        assert sorted(z.files) == sorted(res["_draws"])
        for k in z.files:
            assert np.array_equal(z[k], res["_draws"][k], equal_nan=True)


@pytest.mark.parametrize("kept", [None, "x"])
def test_fix1_c1_an_existing_out_is_not_overwritten(world, kept):
    """C1-3: an out/ that is there when write_outputs is called (empty, which os.rename would replace, or holding a
    file) stops it with JudgeError; out/ is unchanged and no temporary folder is left."""
    res = judged_world(world)
    parent = world.tmp / "snap"
    out = parent / "out"
    out.mkdir(parents=True)
    if kept:
        (out / kept).write_bytes(b"kept")
    with pytest.raises(J.JudgeError, match="not overwritten"):
        J.write_outputs(out, res)
    assert [p.name for p in parent.iterdir()] == ["out"]
    assert [(p.name, p.read_bytes()) for p in out.iterdir()] == ([(kept, b"kept")] if kept else [])


# ----------------------------------------------------------------------------- C2: the fits in judge.json

def test_fix1_c2_judge_json_has_each_fits_alpha_beta_and_n(world, monkeypatch):
    """C2-1: every fixed batch and every configuration in judge.json has fit_params: where the fit is computed (a
    fixed batch identified; a configuration identified or with three counted points or more) x, alpha, beta and n of
    TP.Fit on its counted points, else null; summary.json and table.md do not have it. The world has fixed batches
    identified, next and without points, and configurations identified with two and with three points, next with
    three and next with one."""
    unit = 13_107_200
    world.full(skip=("adapt_up_mu0929", "simple_mu0975", "adapt_s1_mu0975", "repeats", "fixed_mu0975_B1048576",
                     "fixed_mu0929_B2097152"))
    for T, loss in ((76 * unit, 3.2801), (T1, 3.24), (183 * unit, 3.23)):
        world.copy_run("adapt_up", "0929", T, loss, round(T / (0.8 * B1)))
    for T, loss in ((T1, 3.31), (150 * unit, 3.30), (183 * unit, 3.29)):
        world.copy_run("simple", "0975", T, loss, round(T / (0.8 * B1)))
    world.copy_run("adapt_s1", "0975", T1, 3.29, 4062)
    world.fixed_run("0975", 1048576, 1625, 3.30)
    world.repeats()
    snap = world.snapshot()
    root, sha = world.repo()
    real = J.run
    monkeypatch.setattr(J, "run", lambda s, r, h: real(s, root, sha))
    J.judge(snap, now=AFTER, numpy_version=J.NUMPY_VERSION, porcelain="", head="f" * 40)
    judged = json.loads((snap / "out" / "judge.json").read_text())
    counted = {}
    for r in judged["runs"]:
        if r["counted"]:
            counted.setdefault(r["unit"], []).append(r)
    seen = set()
    for part in ("fixed", "configs"):
        for u, row in judged[part].items():
            assert "fit_params" in row
            pts = counted.get(u, [])
            assert [r["run_id"] for r in pts] == row["runs"]
            if part == "fixed":
                fitted, x, ks = row["state"] == "identified", "ln K", [r["K"] for r in pts]
            else:
                fitted = row["state"] == "identified" or len(pts) >= 3
                x, ks = "ln(T // 524288)", [r["T"] // B1 for r in pts]
            got = row["fit_params"]
            seen.add((part, row["state"], len(pts), fitted))
            if not fitted:
                assert got is None
                continue
            fit = TP.Fit(ks, [r["L"] for r in pts])
            assert set(got) == {"x", "alpha", "beta", "n"} and got["x"] == x and got["n"] == len(pts)
            assert abs(got["alpha"] - fit.alpha) <= 1e-12 and abs(got["beta"] - fit.beta) <= 1e-12
    assert {("fixed", "identified", 2, True), ("fixed", "next", 1, False), ("fixed", "no_points", 0, False),
            ("configs", "identified", 2, True), ("configs", "identified", 3, True), ("configs", "next", 3, True),
            ("configs", "next", 1, False)} <= seen
    for name in ("summary.json", "table.md"):
        assert "fit_params" not in (snap / "out" / name).read_text()
