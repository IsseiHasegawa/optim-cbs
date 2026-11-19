"""Spec 11-4c sec. 10 (exp03 stream M stage 3 on Anvil), items 1-5, 8 and 9 for scripts/track3_muonh_s3_plan.py on
made-up data only: the T rule, the states of the runs (points, calibration runs, repeats, waiting, not finished,
stop), the gates and the waves, the fixed batches, the choice of the runs and their jobs, inputs-add and the leaks of
theta, n, m and the plan's SHA-256. Stage 2's plan is the repository's (its K, settings and multipliers are open, sec.
3); no real data of Anvil or Bridges-2 is read. CPU only."""
import ast
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))
import test_sweep37 as T37  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402

S2_PLAN = REPO / P.S2_PLAN
NOW = datetime(2026, 11, 20, 12, 0, 0, tzinfo=P.EST)
# Markers of the leak tests (sec. 9): theta in the closed plans, n and m in a closed s3_alg1.jsonl
THETA_MARK = "0.123456789"
NM_MARK = "1234.5678"
B1 = 524288
# The commit of the made-up submissions: a real one, whose todo9.md has the two sections (sec. 7 item 3)
HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def header(n):
    return struct.pack("<3i", 20240520, 1, n) + bytes(1024 - 12)


class World:
    """$PROJECT with the ledgers, the record, s3_inputs.json and 103 shard headers (the real token counts), the files of
    squeue and sacct, and the closed plans of calib and recheck (600, holding THETA_MARK)."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.project = tmp / "project"
        self.ledger = self.project / "ledger" / "runs"
        self.ledger.mkdir(parents=True)
        self.runs = self.project / "runs" / "exp03"
        self.runs.mkdir(parents=True)
        self.subs = self.runs / "s3_submissions.jsonl"
        self.inputs = self.runs / "s3_inputs.json"
        self.jobs = self.runs / "s3_jobs"
        self.data = self.project / "data" / "track3" / "fineweb10B"
        self.data.mkdir(parents=True)
        for k, n in enumerate(T37.REAL_COUNTS, 1):
            (self.data / f"fineweb_train_{k:06d}.bin").write_bytes(header(n))
        self.queue = tmp / "queue.txt"
        self.queue.write_text("")
        self.sacct = tmp / "sacct.txt"
        self.sacct.write_text("")
        self.checks = tmp / "checks"
        self.checks.mkdir()
        self.plan_files = {}
        self.head = HEAD  # the commit of the made-up submissions

    # -- inputs
    def closed_plan(self, k, **thetas):
        d = self.tmp / f"calib_v{k}_{len(list(self.tmp.glob(f'calib_v{k}_*')))}" / "closed"
        d.mkdir(parents=True, mode=0o700)
        path = d / f"s3_plan_v{k}.json"
        body = dict(theta_muonh_up=THETA_MARK, theta_s1_d0=THETA_MARK, t0="0.1800000000", version=k,
                    recalibrated={})
        body.update(thetas)
        path.write_text(json.dumps(body))
        os.chmod(path, 0o600)
        self.plan_files[k] = path
        return path

    def calib(self):
        plan = self.closed_plan(1)
        opened = plan.parent.parent / "calib_open.json"
        opened.write_text(json.dumps(dict(plan_path=str(plan), time_est="2026-11-19 10:00:00 EST", t0="0.18")))
        return P.inputs_add(self.inputs, calib_open=opened, plan=plan)

    def recheck(self, estimator, passed, latest=None, new=None, run_id=None):
        role = {"muonh_up": "adapt_up", "s1_d0": "adapt_s1"}[estimator]
        rid = run_id or L.run_id_of(f"{role}_mu0950_T{L.T_FIRST}", 101 if role == "adapt_up" else 102)
        body = dict(run_id=rid, estimator=estimator, passed=passed, ratio=1.0, time_est="2026-11-21 10:00:00 EST")
        if not passed:
            inp = P.read_inputs(self.inputs)
            latest = inp["latest"] if latest is None else latest
            new = latest + 1 if new is None else new
            path = self.closed_plan(new)
            body.update(plan_path=str(path), calibration_run=rid, latest_version=latest,
                        latest_plan_path=inp["versions"].get(latest, "/nowhere"))
        f = self.tmp / f"recheck_{estimator}_{len(list(self.tmp.glob('recheck_*')))}.json"
        f.write_text(json.dumps(body))
        return P.inputs_add(self.inputs, recheck=f)

    def interval(self, *batches):
        f = self.tmp / f"interval_{len(list(self.tmp.glob('interval_*')))}.json"
        f.write_text(json.dumps(dict(batches=list(batches))))
        return P.inputs_add(self.inputs, base_interval=f)

    # -- the record and the queue
    def submit(self, job, entries, name=None, priority=None):
        line = dict(kind="submitted", job_id=str(job), job_name=name or f"exp03-todo9-s3-b{job % 100:02d}",
                    nn=f"{job % 100:02d}", head=self.head, priority=priority or min(e["priority"] for e in entries),
                    labels=[e["label"] for e in entries], runs=[P.run_summary(e) for e in entries])
        with open(self.subs, "a") as f:
            f.write(json.dumps(line) + "\n")

    def queued(self, *jobs, state="PENDING"):
        self.queue.write_text("".join(f"{j} exp03-todo9-s3-b{j % 100:02d} {state}\n" for j in jobs))

    # -- ledgers
    def copy_ledger(self, label, job, L_=3.3, status="complete", finished=True, last=None, plan_version=None,
                    diverged=False, steps=None, calibration_run=None):
        p = L.parse_run_id(L.run_id_of(label, job))
        rid = L.run_id_of(label, job)
        pv = plan_version if plan_version is not None else (1 if p["role"] in ("adapt_up", "adapt_s1", "rep_up")
                                                            else None)
        rec = dict(run_id=rid, run_label=label, job_id=str(job), role_name=p["role"], level=p["level"],
                   experiment="exp03", todo="todo9", stage="s3", status=status, diverged=diverged, stage3_copy=True,
                   tokens=p["tokens"], plan_version=pv, final_val_loss=L_, calibration_run=calibration_run,
                   open_fields={"summary.json": dict(finished=finished, last_eval_tokens=last or p["tokens"],
                                                     train_steps=steps or p["tokens"] // B1)})
        (self.ledger / f"{rid}.json").write_text(json.dumps(rec))
        return rec

    def fixed_ledger(self, label, job, L_=3.3, status="complete", verdict="pass", log_L=None, diverged=False):
        p = L.parse_run_id(L.run_id_of(label, job))
        rid = L.run_id_of(label, job)
        check = self.checks / f"{rid}.json"
        check.write_text(json.dumps(dict(verdict=verdict)))
        rec = dict(run_id=rid, run_label=label, job_id=str(job), role_name="fixed", level=p["level"],
                   experiment="exp03", todo="todo9", stage="s3", status=status, diverged=diverged, stage3_copy=False,
                   batch_tokens=p["batch_tokens"], train_steps=p["train_steps"], plan_version=None,
                   final_val_loss_full=L_, final_val_loss=round(L_, 5) if log_L is None else log_L,
                   check_exit=0 if verdict == "pass" else 1, check_path=str(check), calibration_run=None)
        (self.ledger / f"{rid}.json").write_text(json.dumps(rec))
        return rec

    def plan(self, now=NOW):
        return P.evaluate(self.ledger, self.subs, self.queue, self.sacct, self.inputs, S2_PLAN, self.data, now)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def labels(plan):
    return [e["label"] for it in plan["submittable"] for e in it["entries"]]


def config(plan, name):
    (row,) = [r for r in plan["configs"] if r["config"] == name]
    return row


def entry(role, level, T=None, B=None, K=None, version=1, path="/p/s3_plan_v1.json"):
    if role == "fixed":
        return P.make_entry("fixed", level, batch=B, steps=K, setting=L.fixed_setting(level, B))
    plan = ("/p/s3_nocal_plan.json", None) if role.startswith("nocal") else (path, version)
    return P.make_entry(role, level, tokens=T or L.T_FIRST, plan=plan)


def wave1_labels():
    return {f"adapt_up_mu0950_T{L.T_FIRST}", f"adapt_s1_mu0950_T{L.T_FIRST}", f"adapt_up_mu0929_T{L.T_FIRST}",
            f"adapt_up_mu0975_T{L.T_FIRST}", f"simple_mu0950_T{L.T_FIRST}", f"simple_mu0929_T{L.T_FIRST}",
            f"simple_mu0975_T{L.T_FIRST}", f"nocal_up_mu0950_T{L.T_FIRST}", f"nocal_s1_mu0950_T{L.T_FIRST}"}


def first_ten(level):
    return [f"fixed_mu{level}_B{b}_K{k}" for b, k in P.FIRST_TEN[level]]


# ----------------------------------------------------------------------------- 1. the T rule

def loss_line(K, kstar=3000.0, beta=-0.151):
    """L = 3.28 + beta ln(K / K*): a made-up curve through 3.28 at K*."""
    return 3.28 + beta * math.log(K / kstar)


@pytest.mark.parametrize("curve, ends", [(lambda K: loss_line(K, 3000.0), ("identified",)),
                                         (lambda K: loss_line(K, 2000.0), ("identified",)),
                                         (lambda K: 3.40, ("censored_above",))])
def test_1_the_t_rule_is_decide_on_k_eq(world, curve, ends):
    """A main level's adapt_up after the gate: the first T is 1,703,936,000, each next T is decide on K_eq = T /
    524,288 times 524,288, a multiple of 13,107,200, at least 13,107,200 from every T so far and at most 5,439,488,000;
    above 3.28 only, four new runs go to the cap and then censored_above."""
    world.calib()
    world.recheck("muonh_up", True)
    Ts, job = [], 500
    for _ in range(8):
        row = config(world.plan(), "adapt_up_mu0929")
        if row["state"] != "next":
            break
        T = row["next_T"]
        if not Ts:
            assert T == L.T_FIRST
        else:
            pts = [dict(K=t // B1, L=curve(t // B1), run_id=str(t), new=True) for t in Ts]
            want = TP.decide(B1, pts, 10375, dict(value=TP.BETA1_TODO8))
            assert want["state"] == "next" and T == want["next_k"] * B1, (Ts, want)
        assert T % 13_107_200 == 0 and 13_107_200 <= T <= 5_439_488_000
        assert all(abs(T - t) >= 13_107_200 for t in Ts)
        Ts.append(T)
        job += 1
        world.copy_ledger(f"adapt_up_mu0929_T{T}", job, L_=curve(T // B1))
    assert row["state"] in ends, row
    if ends == ("censored_above",):
        assert len(Ts) == 5 and Ts[-1] == L.T_MAX and row["state"] == "censored_above"
        assert len({t for t in Ts}) == 5


def test_1_no_decide_on_a_configuration_without_a_point(world, monkeypatch):
    """decide(BASE, []) gives 3,000 steps; a configuration without a point is never passed to it."""
    world.calib()
    real = TP.decide

    def guard(batch, points, kmax, beta1):
        assert points, "decide was called without a point"
        return real(batch, points, kmax, beta1)

    monkeypatch.setattr(TP, "decide", guard)
    plan = world.plan()
    assert all(r["next_T"] == L.T_FIRST for r in plan["configs"] if r["state"] == "next")
    assert TP.decide.__name__ == "guard" and real(B1, [], 10375, dict(value=-0.15))["next_k"] == 3000


# ----------------------------------------------------------------------------- 2. the states of the runs

def test_2_calibration_runs_repeats_and_nocal_are_no_points_of_the_t_rule(world):
    world.calib()
    world.copy_ledger(f"adapt_up_mu0950_T{L.T_FIRST}", 101, L_=3.27)
    world.recheck("muonh_up", False)  # version 2; job 101 (version 1) is a calibration run
    world.copy_ledger(f"adapt_up_mu0929_T{L.T_FIRST}", 103, L_=3.29)  # version 1: a calibration run too
    world.copy_ledger(f"rep_up_mu0975_T{L.T_FIRST}", 104, L_=3.25)  # version 1: a calibration run
    world.copy_ledger(f"nocal_up_mu0950_T{L.T_FIRST}", 105, L_=3.20)
    plan = world.plan()
    base = config(plan, "adapt_up_mu0950")
    assert base["points"] == [] and base["state"] == "next" and base["next_T"] == L.T_FIRST
    assert config(plan, "adapt_up_mu0929")["points"] == []
    got = {c["run_id"] for c in plan["calibration_runs"]}
    assert got == {L.run_id_of(f"adapt_up_mu0950_T{L.T_FIRST}", 101), L.run_id_of(f"adapt_up_mu0929_T{L.T_FIRST}", 103),
                   L.run_id_of(f"rep_up_mu0975_T{L.T_FIRST}", 104)}
    # the reruns use the new version; the repeats are submittable again with it
    sub = {e["label"]: e for it in plan["submittable"] for e in it["entries"]}
    assert sub[f"adapt_up_mu0950_T{L.T_FIRST}"]["plan_version"] == 2
    assert sub[f"rep_up_mu0975_T{L.T_FIRST}"]["plan_version"] == 2
    assert f"nocal_up_mu0950_T{L.T_FIRST}" not in sub  # done, and never in a configuration's points
    nocal = [r for r in plan["singles"] if r["role"] == "nocal_up"][0]
    assert nocal["state"] == "done"
    # a recorded calibration run is no longer listed to record
    rec = json.loads((world.ledger / f"{L.run_id_of(f'adapt_up_mu0950_T{L.T_FIRST}', 101)}.json").read_text())
    rec["calibration_run"] = dict(path="/x", sha256="0" * 64)
    (world.ledger / f"{rec['run_id']}.json").write_text(json.dumps(rec))
    assert rec["run_id"] not in {c["run_id"] for c in world.plan()["calibration_runs"]}


def test_2_the_newest_job_of_a_label_counts(world):
    world.calib()
    world.recheck("muonh_up", True)
    lab = f"adapt_up_mu0929_T{L.T_FIRST}"
    world.copy_ledger(lab, 201, status="failed")
    plan = world.plan()
    assert config(plan, "adapt_up_mu0929")["state"] == "wait"
    (it,) = [it for it in plan["submittable"] if it["entries"][0]["label"] == lab]
    assert it["entries"][0]["retry_of"] == L.run_id_of(lab, 201)
    assert plan["not_finished"] == [dict(run_id=L.run_id_of(lab, 201), label=lab, job="201")]
    world.copy_ledger(lab, 230, L_=3.27)
    row = config(world.plan(), "adapt_up_mu0929")
    assert [p["job"] for p in row["points"]] == ["230"] and row["state"] == "next"
    # an older failed job does not replace a newer point
    world.copy_ledger(lab, 210, status="failed")
    assert [p["job"] for p in config(world.plan(), "adapt_up_mu0929")["points"]] == ["230"]


@pytest.mark.parametrize("case", ["diverged", "stale", "odd", "cannot_plan"])
def test_2_stop(world, monkeypatch, case):
    world.calib()
    world.recheck("muonh_up", True)
    lab = f"adapt_up_mu0929_T{L.T_FIRST}"
    if case == "diverged":
        world.copy_ledger(lab, 301, status="failed", diverged=True, L_=float("nan"))
    elif case == "stale":
        world.copy_ledger(lab, 301, status="running")
    elif case == "odd":
        world.copy_ledger(lab, 301, last=L.T_FIRST - 65536)
    else:
        world.copy_ledger(lab, 301, L_=3.27)
        real = TP.decide
        monkeypatch.setattr(TP, "decide", lambda b, p, k, beta: dict(real(b, p, k, beta), state="cannot_plan",
                                                                      next_k=None, reason="made up"))
    plan = world.plan()
    assert plan["stop"] and lab not in labels(plan)
    assert P.plan_lines(plan)[-1] == "ユーザーに諮る"
    if case == "stale":
        assert "stale" in plan["stop"][0]
        world.queued(301, state="RUNNING")  # in squeue: waiting, no stop
        plan = world.plan()
        assert not plan["stop"] and config(plan, "adapt_up_mu0929")["state"] == "wait"


def test_2_waiting_runs_and_the_wave_just_submitted(world):
    """After the first wave is submitted (jobs in squeue, no ledger yet), none of its runs is submittable again; a
    job that left squeue without a ledger is not finished (a retry)."""
    world.calib()
    plan = world.plan()
    wave = [it for it in plan["submittable"]]
    world.submit(401, [e for it in wave if it["kind"] == "run" and it["priority"] <= 2 for e in it["entries"]])
    jobs = {(lv, part): job for (lv, part), job in zip([(lv, x) for lv in L.MAIN_LEVELS for x in P.PARTS],
                                                       (402, 405, 403, 406))}
    for (lv, part), job in jobs.items():
        world.submit(job, [e for it in wave if it["kind"] == "fixed_first" and (it["level"], it["part"]) == (lv, part)
                           for e in it["entries"]], name=f"exp03-todo9-s3-fixed-mu{lv}-{part}")
    world.submit(404, [e for it in wave if it["kind"] == "run" and it["priority"] >= 3 for e in it["entries"]])
    world.queued(401, 402, 403, 404, 405, 406)
    plan = world.plan()
    assert plan["submittable"] == [] and not plan["stop"]
    assert len(plan["waiting"]) == 9 + 20  # the copy's runs and the first ten of both main levels
    # job 404 (priority 3-6) left the queue without starting: its runs are retries, the others still wait
    world.queued(401, 402, 403, 405, 406)
    plan = world.plan()
    got = {e["label"]: e["retry_of"] for it in plan["submittable"] for e in it["entries"]}
    assert set(got) == {f"simple_mu{lv}_T{L.T_FIRST}" for lv in L.LEVEL_ORDER} | {
        f"adapt_s1_mu0950_T{L.T_FIRST}", f"nocal_up_mu0950_T{L.T_FIRST}", f"nocal_s1_mu0950_T{L.T_FIRST}"}
    assert all(v.endswith("_j404") for v in got.values())
    # revision 2 D-b: 0929-a left the queue with three runs done, 0929-b still waits: one retry job of a's rest, in
    # the same order, named -a-r1; nothing of b. Revision 4 item 2: 1/4x, whose two first runs are points, has its
    # state; the other batches' additions wait for their own first runs
    world.queued(401, 403, 405, 406)
    for b, k in P.FIRST_TEN["0929"][:3]:
        world.fixed_ledger(f"fixed_mu0929_B{b}_K{k}", 402)
    plan = world.plan()
    (it,) = [it for it in plan["submittable"] if it["kind"] == "fixed_first"]
    assert (it["level"], it["part"], it["retry_n"]) == ("0929", "a", 1)
    assert [e["label"] for e in it["entries"]] == first_ten("0929")[3:5]
    assert all(e["retry_of"] == L.run_id_of(e["label"], 402) for e in it["entries"])
    assert P.bundle([it], [])[0]["name"] == "exp03-todo9-s3-fixed-mu0929-a-r1"
    rows = {r["batch_tokens"]: r for r in plan["fixed"] if r["level"] == "0929"}
    assert rows[131072]["state"] not in (None, "wait") and all(r["state"] == "wait" for b, r in rows.items()
                                                                 if b != 131072)
    assert "not finished" in rows[262144]["why"] and "waiting" in rows[2097152]["why"]
    # b left too, without starting: its retry is -b-r1 with all five
    world.queued(401, 403, 406)
    (it,) = [it for it in world.plan()["submittable"] if it["kind"] == "fixed_first" and it["part"] == "b"]
    assert [e["label"] for e in it["entries"]] == first_ten("0929")[5:]
    assert P.bundle([it], [])[0]["name"] == "exp03-todo9-s3-fixed-mu0929-b-r1"


# ----------------------------------------------------------------------------- 3. the gates and the waves

def test_3_nothing_before_calib(world):
    plan = world.plan()
    assert plan["submittable"] == [] and plan["latest_version"] is None and not plan["stop"]
    assert all(r["state"] == "wait" for r in plan["configs"] + plan["singles"])


def test_3_the_first_wave(world):
    world.calib()
    plan = world.plan()
    runs = [it for it in plan["submittable"] if it["kind"] == "run"]
    assert {it["entries"][0]["label"] for it in runs} == wave1_labels()
    fixed = [it for it in plan["submittable"] if it["kind"] == "fixed_first"]
    assert [(it["level"], it["part"], [e["label"] for e in it["entries"]]) for it in fixed] == [
        ("0929", "a", first_ten("0929")[:5]), ("0929", "b", first_ten("0929")[5:]),
        ("0975", "a", first_ten("0975")[:5]), ("0975", "b", first_ten("0975")[5:])]
    assert [e["label"] for e in fixed[0]["entries"]] == ["fixed_mu0929_B131072_K13000", "fixed_mu0929_B131072_K11800",
                                                        "fixed_mu0929_B262144_K6500", "fixed_mu0929_B262144_K6000",
                                                        "fixed_mu0929_B524288_K3250"]
    assert all(e["plan_version"] == 1 and e["plan_path"] == str(world.plan_files[1]) for it in runs
               for e in it["entries"] if not e["role"].startswith("nocal"))
    assert [it["priority"] for it in plan["submittable"]] == sorted(it["priority"] for it in plan["submittable"])
    assert plan["submittable"][0]["entries"][0]["label"] == f"adapt_up_mu0950_T{L.T_FIRST}"


def points_of_wave1(world):
    for i, lab in enumerate(sorted(wave1_labels())):
        world.copy_ledger(lab, 600 + i, L_=3.27)
    for level in L.MAIN_LEVELS:
        for lab in first_ten(level):
            world.fixed_ledger(lab, 700, L_=3.30)


@pytest.mark.parametrize("up, s1", [(None, None), (True, None), (True, True), (False, None), (False, False),
                                    (None, True)])
def test_3_the_gates(world, up, s1):
    world.calib()
    points_of_wave1(world)
    if up is not None:
        world.recheck("muonh_up", up)
    if s1 is not None:
        world.recheck("s1_d0", s1)
    plan = world.plan()
    sub = set(labels(plan))
    rep = {f"rep_up_mu{lv}_T{L.T_FIRST}" for lv in L.LEVEL_ORDER}
    s1_main = {f"adapt_s1_mu{lv}_T{L.T_FIRST}" for lv in L.MAIN_LEVELS}
    assert (rep <= sub) is (up is not None) and not (rep & sub and up is None)
    assert (s1_main <= sub) is (s1 is not None)
    later_up = {r["config"] for r in plan["configs"] if r["role"] == "adapt_up" and r["state"] == "next"
                and r["next_T"] != L.T_FIRST}
    later_simple = {r["config"] for r in plan["configs"] if r["role"] == "simple" and r["state"] == "next"}
    assert later_simple == ({f"simple_mu{lv}" for lv in L.LEVEL_ORDER} if up is not None else set())
    if up is True:
        assert later_up == {f"adapt_up_mu{lv}" for lv in L.LEVEL_ORDER}
    if up is False:  # the first runs of adapt_up are calibration runs: the reruns (new version), no later runs yet
        assert later_up == set()
        assert {f"adapt_up_mu{lv}_T{L.T_FIRST}" for lv in L.LEVEL_ORDER} <= sub
        assert all(e["plan_version"] == plan["latest_version"] for it in plan["submittable"] for e in it["entries"]
                   if e["role"] in ("adapt_up", "rep_up"))
    if up is None:
        assert later_up == set()
        assert all(r["state"] == "wait" for r in plan["configs"] if r["role"] in ("adapt_up", "simple"))
    s1_rows = {r["config"]: r for r in plan["configs"] if r["role"] == "adapt_s1"}
    if s1 is None:
        assert all(r["state"] == "wait" for r in s1_rows.values())
    if s1 is False:
        assert s1_rows["adapt_s1_mu0950"]["next_T"] == L.T_FIRST  # the rerun of the base level's first S1


def test_3_the_base_levels_rerun_and_the_main_first_runs_go_without_waiting(world):
    """Sec. 5.5 (todo9 839): after a failed muonh_up gate the rerun of the base level's first run, the main levels' first
    runs and the three repeats are submittable at once, with the new version, before the rerun has a result."""
    world.calib()
    world.copy_ledger(f"adapt_up_mu0950_T{L.T_FIRST}", 101, L_=3.27)
    world.submit(110, [entry("adapt_up", "0929"), entry("adapt_up", "0975")])
    world.queued(110)
    world.recheck("muonh_up", False)
    plan = world.plan()
    sub = {e["label"]: e for it in plan["submittable"] for e in it["entries"]}
    want = {f"{r}_mu{lv}_T{L.T_FIRST}" for r in ("adapt_up", "rep_up") for lv in L.LEVEL_ORDER}
    assert want <= set(sub) and all(sub[x]["plan_version"] == 2 for x in want)
    assert sub[f"adapt_up_mu0929_T{L.T_FIRST}"]["retry_of"] is None  # a new run on version 2, not a retry


# ----------------------------------------------------------------------------- 4. the fixed batches

def test_4_the_first_twenty_are_sec_3s_table_from_stage_2s_plan():
    s2 = P.read_s2_plan(S2_PLAN)
    plan = json.loads(S2_PLAN.read_text())
    for level in L.MAIN_LEVELS:
        assert tuple(s2["levels"][level]["first"]) == P.FIRST_TEN[level]
        lv = [x for x in plan["levels"] if x["level"] == level][0]
        assert lv["lr"]["selected"] == L.MULT_OF[level] and "_K3250_" in lv["lr"]["selected_run_id"]
        for b, k in P.FIRST_TEN[level]:
            row = [x for x in lv["batches"] if x["batch_tokens"] == b][0]
            assert row["setting"] == L.fixed_setting(level, b) and row["mult"] == L.MULT_OF[level]
            assert k == 3250 and b == B1 or k in [r["K"] for r in row["runs"]]
    assert P.FIRST_TEN["0929"] == ((131072, 13000), (131072, 11800), (262144, 6500), (262144, 6000), (524288, 3250),
                                   (524288, 3400), (1048576, 1625), (1048576, 2050), (2097152, 813), (2097152, 1550))
    assert P.FIRST_TEN["0975"] == ((131072, 13000), (131072, 11525), (262144, 6500), (262144, 5925), (524288, 3250),
                                   (524288, 3400), (1048576, 1625), (1048576, 2125), (2097152, 813), (2097152, 1625))
    assert {lv: L.fixed_setting(lv, B1) for lv in L.MAIN_LEVELS} == {"0929": "s2_mu0929_x1000",
                                                                     "0975": "s2_mu0975_x0707"}


def test_4_a_stage_2_plan_that_differs_stops(tmp_path):
    other = tmp_path / "s2.json"
    other.write_bytes(S2_PLAN.read_bytes() + b"\n")
    with pytest.raises(P.PlanError, match="is not"):
        P.read_s2_plan(other)


def test_4_a_stage_2_plan_whose_first_ten_differ_stops(tmp_path, monkeypatch):
    """Sec. 3: the twenty runs read from stage 2's plan must be the table's; one K changed (the SHA-256 made to match)
    stops the tool."""
    plan = json.loads(S2_PLAN.read_text())
    lv = [x for x in plan["levels"] if x["level"] == "0975"][0]
    row = [x for x in lv["batches"] if x["batch_tokens"] == 262144][0]
    row["runs"][1]["K"] = 5950
    other = tmp_path / "s2.json"
    other.write_text(json.dumps(plan))
    monkeypatch.setattr(P, "S2_PLAN_SHA256", P.sha256_file(other))
    with pytest.raises(P.PlanError, match="level 0975: the first ten runs"):
        P.read_s2_plan(other)
    row["runs"][1]["K"] = 5925
    lv["lr"]["selected"] = "1000"
    other.write_text(json.dumps(plan))
    monkeypatch.setattr(P, "S2_PLAN_SHA256", P.sha256_file(other))
    with pytest.raises(P.PlanError, match="selected x1000, sec. 3 has x0707"):
        P.read_s2_plan(other)


def fixed_world(world, level, pairs):
    """The first ten of the main levels done; pairs {batch: [(K, L), ...]} replace the losses of level's runs."""
    world.calib()
    for lv in L.MAIN_LEVELS:
        for b, k in P.FIRST_TEN[lv]:
            Ls = dict(pairs.get(b, [])) if lv == level else {}
            world.fixed_ledger(f"fixed_mu{lv}_B{b}_K{k}", 700, L_=Ls.get(k, 3.30 if k == P.FIRST_TEN[lv][0][1] or
                                                                      b != 131072 else 3.25))


def test_4_the_k_rule_adds_also_to_a_bracketed_batch_whose_interval_is_open(world):
    """C8: 1x of 0929 with K 3250 at 3.2805 and 3400 at 3.2795 brackets 3.28 but the Fieller interval is open: one
    more run (decide's next), the first two counted in MAX_NEW."""
    fixed_world(world, "0929", {B1: [(3250, 3.2805), (3400, 3.2795)]})
    plan = world.plan()
    (row,) = [r for r in plan["fixed"] if r["level"] == "0929" and r["batch_tokens"] == B1]
    pts = [dict(K=3250, L=3.2805, run_id="a", new=True), dict(K=3400, L=3.2795, run_id="b", new=True)]
    want = TP.decide(B1, pts, 18050, dict(value=TP.BETA1_TODO8))
    assert want["state"] == "next" and want["fit"]["kstar_low"] is None
    assert row["state"] == "next" and row["next_K"] == want["next_k"]
    assert f"fixed_mu0929_B{B1}_K{want['next_k']}" in labels(plan)
    # after two more runs that do not close it, MAX_NEW (4, the first two included) ends it as unidentified
    world.fixed_ledger(f"fixed_mu0929_B{B1}_K{want['next_k']}", 800, L_=3.2801)
    nxt = [r for r in world.plan()["fixed"] if r["level"] == "0929" and r["batch_tokens"] == B1][0]
    assert nxt["state"] == "next"
    world.fixed_ledger(f"fixed_mu0929_B{B1}_K{nxt['next_K']}", 801, L_=3.2799)
    last = [r for r in world.plan()["fixed"] if r["level"] == "0929" and r["batch_tokens"] == B1][0]
    assert last["state"] in ("unidentified", "identified") and last["next_K"] is None
    assert len(last["points"]) == TP.MAX_NEW


def test_4_additions_wait_while_their_batchs_first_runs_wait(world):
    """Revision 4 item 2: nine of the ten done, 4x's K 1550 still waiting in job -b: only 4x waits."""
    world.calib()
    ten = [entry("fixed", "0929", B=b, K=k) for b, k in P.FIRST_TEN["0929"]]
    world.submit(402, ten[:5], name="exp03-todo9-s3-fixed-mu0929-a")
    world.submit(403, ten[5:], name="exp03-todo9-s3-fixed-mu0929-b")
    world.queued(403)
    for b, k in P.FIRST_TEN["0929"][:9]:
        world.fixed_ledger(f"fixed_mu0929_B{b}_K{k}", 402 if (b, k) in P.FIRST_TEN["0929"][:5] else 403, L_=3.33)
    rows = {r["batch_tokens"]: r for r in world.plan()["fixed"] if r["level"] == "0929"}
    assert rows[2097152]["state"] == "wait" and "a first run of the batch is waiting" in rows[2097152]["why"]
    assert all(r["state"] not in (None, "wait") for b, r in rows.items() if b != 2097152)


def test_4_k_max_must_be_stage_2s(world):
    (world.data / "fineweb_train_000001.bin").write_bytes(header(90_000_000))
    with pytest.raises(P.PlanError, match="K_max at B"):
        world.plan()


def test_4_the_base_interval_starts_at_k_first(world):
    world.calib()
    world.interval(262144, B1)
    plan = world.plan()
    base = {r["batch_tokens"]: r for r in plan["fixed"] if r["level"] == "0950"}
    assert set(base) == {262144, B1}
    assert base[262144]["next_K"] == 6500 and base[B1]["next_K"] == 3250
    sub = {e["label"]: e for it in plan["submittable"] for e in it["entries"]}
    e = sub[f"fixed_mu0950_B262144_K6500"]
    assert e["setting"] == "dang_interp" and e["mult"] == "1000" and e["priority"] == 3
    assert sub[f"fixed_mu0950_B{B1}_K3250"]["setting"] == "dang"
    world.interval(1048576)  # a later interval adds a batch
    assert {r["batch_tokens"] for r in world.plan()["fixed"] if r["level"] == "0950"} == {262144, B1, 1048576}


# ----------------------------------------------------------------------------- 5. the choice and the jobs

def test_5_the_caps_of_sec_6():
    caps = {lv: L.job_cap_h([entry("fixed", lv, B=b, K=k)["cap_s"] for b, k in P.FIRST_TEN[lv]])
            for lv in L.MAIN_LEVELS}
    assert caps == {"0929": 22, "0975": 23}  # one job each (spec 11-4c's body)
    # revision 2 D-b: the two jobs of each level, 11 h and 12 h (sums of the caps 36,389 + 42,349 and 36,196 + 43,102 s)
    sums = {(lv, part): sum(e["cap_s"] for e in fixed_item(lv, part)["entries"]) for lv in L.MAIN_LEVELS
            for part in P.PARTS}
    assert sums == {("0929", "a"): 36389, ("0929", "b"): 42349, ("0975", "a"): 36196, ("0975", "b"): 43102}
    assert {k: L.job_cap_h([v]) for k, v in sums.items()} == {("0929", "a"): 11, ("0929", "b"): 12,
                                                             ("0975", "a"): 11, ("0975", "b"): 12}
    e = entry("adapt_up", "0950")
    assert e["cap_s"] == 9029 and abs(e["cap_s"] / 3600 - 2.508) < 1e-3
    exact = (Fraction(13, 10) * (Fraction(L.T_FIRST) * Fraction("0.297") / 131072 * Fraction(6, 5) * Fraction("1.22")
                                 + 600) + 900)
    assert e["cap_s"] == math.ceil(exact)
    simple = entry("simple", "0950")
    assert simple["cap_s"] == math.ceil(Fraction(13, 10) * (13000 * Fraction("0.297") * Fraction(6, 5) + 600) + 900)
    f = entry("fixed", "0929", B=2097152, K=1550)
    assert f["cap_s"] == math.ceil(Fraction(13, 10) * (1550 * Fraction("4.274") * Fraction(6, 5) + 600) + 900)


def item(role, level, T=None, B=None, K=None):
    e = entry(role, level, T=T, B=B, K=K)
    return dict(kind="run", entries=[e], priority=e["priority"])


def fixed_item(level, part):
    ten = [entry("fixed", level, B=b, K=k) for b, k in P.FIRST_TEN[level]]
    return dict(kind="fixed_first", level=level, part=part, retry_n=0, priority=2,
                entries=ten[:5] if part == "a" else ten[5:])


def test_5_jobs_m_fixed_r_and_the_12_hour_split():
    """Revision 2: the order M, 0929-a, 0929-b, 0975-a, 0975-b, R (D-b), and jobs M and R cut at 12 h (D-a)."""
    items = [item("adapt_up", "0950"), item("adapt_up", "0929"), item("simple", "0950"), item("nocal_up", "0950"),
             fixed_item("0975", "b"), fixed_item("0929", "b"), fixed_item("0975", "a"), fixed_item("0929", "a")]
    jobs = P.bundle(items, [])
    assert [(j["kind"], j["name"]) for j in jobs] == [
        ("M", None), ("fixed", "exp03-todo9-s3-fixed-mu0929-a"), ("fixed", "exp03-todo9-s3-fixed-mu0929-b"),
        ("fixed", "exp03-todo9-s3-fixed-mu0975-a"), ("fixed", "exp03-todo9-s3-fixed-mu0975-b"), ("R", None)]
    assert [e["label"] for e in jobs[0]["entries"]] == [f"adapt_up_mu0950_T{L.T_FIRST}", f"adapt_up_mu0929_T{L.T_FIRST}"]
    assert jobs[0]["priority"] == 1 and jobs[5]["priority"] == 3 and [j["cap_h"] for j in jobs[1:5]] == [11, 12, 11, 12]
    # five first-budget adaptive runs (about 2.5 h each) do not fit 12 h: two jobs, cut where the first would exceed
    many = [item("adapt_s1", lv, T=L.T_FIRST + 13_107_200 * i) for i in range(2) for lv in L.LEVEL_ORDER][:5]
    jobs = P.bundle(many, [])
    assert [j["kind"] for j in jobs] == ["R", "R"] and [len(j["entries"]) for j in jobs] == [4, 1]
    assert all(j["cap_h"] <= 12 for j in jobs) and L.JOB_MAX_H == 12
    assert L.job_cap_h([e["cap_s"] for e in jobs[0]["entries"] + jobs[1]["entries"][:1]]) > 12
    # every run's own cap fits 12 h: T's cap (adaptive, with the probe) and 1/4x's K_max (fixed)
    assert entry("adapt_s1", "0950", T=L.T_MAX)["cap_s"] < 12 * 3600
    assert entry("fixed", "0929", B=131072, K=72375)["cap_s"] < 12 * 3600


def test_5_the_choice_cuts_from_below_run_by_run():
    """Priority 3 fits and priority 6 does not (su); a later run is su_below even if it is small. The window defers a
    run and still tries the next ones."""
    items = [item("adapt_up", "0950"), item("simple", "0950"), item("adapt_s1", "0950"), item("simple", "0929"),
             item("nocal_up", "0950")]
    assert [it["priority"] for it in items] == [1, 3, 4, 5, 6]
    # 172 SU used: job M (adapt_up, 3 h) -> 175; job R with simple (3 h) -> 178, with adapt_s1 (5 h) -> 180; the
    # main level's simple makes R 7 h -> 182 > 180: su, and nocal_up after it su_below although it is the last
    chosen, deferred = P.choose(items, [], False, 0, finished=162.0, queued=10.0, balance=500.0)
    assert [it["entries"][0]["label"] for it in chosen] == [f"adapt_up_mu0950_T{L.T_FIRST}",
                                                           f"simple_mu0950_T{L.T_FIRST}", f"adapt_s1_mu0950_T{L.T_FIRST}"]
    assert 172.0 + sum(j["cap_h"] for j in P.bundle(chosen, [])) == 180
    assert [(it["entries"][0]["label"], r) for it, r in deferred] == [(f"simple_mu0929_T{L.T_FIRST}", "su"),
                                                                      (f"nocal_up_mu0950_T{L.T_FIRST}", "su_below")]
    # the window: 6 GPUs, 5 used outside t12s33-: one job fits (M), R is deferred, nothing below is cut by it
    chosen, deferred = P.choose(items, [], True, 5, finished=0.0, queued=0.0, balance=500.0)
    assert [it["entries"][0]["role"] for it in chosen] == ["adapt_up"]
    assert [r for _, r in deferred] == ["window"] * 4
    # the balance: below 180 - the finished SU defers the first run and every later one
    chosen, deferred = P.choose(items, [], False, 0, finished=100.0, queued=0.0, balance=79.9)
    assert chosen == [] and [r for _, r in deferred] == ["balance"] + ["su_below"] * 4
    chosen, _ = P.choose(items, [], False, 0, finished=100.0, queued=0.0, balance=80.0)  # 80 = 180 - 100: enough
    assert len(chosen) == 5


# ----------------------------------------------------------------------------- 8. inputs-add and its versions

def test_8_inputs_add_checks_the_recheck(world):
    world.calib()
    with pytest.raises(P.PlanError, match="has a calib line already"):
        world.calib()
    # rep_up, another level or another budget is not a recheck of the gate
    for rid in (L.run_id_of(f"rep_up_mu0950_T{L.T_FIRST}", 9), L.run_id_of(f"adapt_up_mu0929_T{L.T_FIRST}", 9),
                L.run_id_of("adapt_up_mu0950_T1520435200", 9)):
        with pytest.raises(P.PlanError, match="not the base level's first"):
            world.recheck("muonh_up", True, run_id=rid)
    world.recheck("s1_d0", False)  # version 2
    with pytest.raises(P.PlanError, match="has a recheck of s1_d0 already"):
        world.recheck("s1_d0", True)
    # muonh_up recalibrated from an old version (1, built before s1's v2): the versions would overlap
    with pytest.raises(P.PlanError, match="not the latest version 2"):
        world.recheck("muonh_up", False, latest=1, new=2)
    with pytest.raises(P.PlanError, match="not 3 or is in s3_inputs.json"):
        world.recheck("muonh_up", False, latest=2, new=4)
    line = world.recheck("muonh_up", False)
    assert line["version"] == 3
    inp = P.read_inputs(world.inputs)
    assert inp["latest"] == 3 and sorted(inp["versions"]) == [1, 2, 3]


def test_8_inputs_are_checked_again_when_read(world):
    world.calib()
    line = json.loads(world.inputs.read_text().splitlines()[0])
    Path(line["path"]).write_text(Path(line["path"]).read_text() + " ")
    with pytest.raises(P.PlanError, match="SHA-256 changed"):
        world.plan()


def test_8_the_new_plans_version_and_calibration_runs_per_estimator(world):
    """Two recalibrations (s1_d0 to v2, then muonh_up to v3): a muonh_up run on v2 is a calibration run (v2 < 3), an
    s1_d0 run on v2 is not."""
    world.calib()
    world.recheck("s1_d0", False)
    world.copy_ledger(f"adapt_up_mu0929_T{L.T_FIRST}", 501, plan_version=2)
    world.copy_ledger(f"adapt_s1_mu0929_T{L.T_FIRST}", 502, plan_version=2)
    world.recheck("muonh_up", False)
    plan = world.plan()
    cal = {c["run_id"] for c in plan["calibration_runs"]}
    assert L.run_id_of(f"adapt_up_mu0929_T{L.T_FIRST}", 501) in cal
    assert L.run_id_of(f"adapt_s1_mu0929_T{L.T_FIRST}", 502) not in cal
    assert config(plan, "adapt_s1_mu0929")["points"] != []


# ----------------------------------------------------------------------------- 9. the leaks

def secrets(world):
    out = [THETA_MARK, NM_MARK]
    out += [P.sha256_file(p) for p in world.plan_files.values()]
    return out


def test_9_no_theta_or_plan_sha_in_the_plans_outputs(world, capsys):
    world.calib()
    world.copy_ledger(f"adapt_up_mu0950_T{L.T_FIRST}", 101, L_=3.27)
    world.recheck("muonh_up", False)
    out = world.tmp / "plan.json"
    code = P.main(["plan", "--ledger-dir", str(world.ledger), "--submissions", str(world.subs), "--queue",
                   str(world.queue), "--sacct", str(world.sacct), "--inputs", str(world.inputs), "--s2-plan",
                   str(S2_PLAN), "--data-dir", str(world.data), "--now", NOW.isoformat(), "--out", str(out)])
    got = capsys.readouterr()
    assert code == 0, got.err
    kept = list((world.runs / "s3_plans").glob("*.json"))
    assert len(kept) == 1 and kept[0].read_text() == out.read_text()
    texts = [out.read_text(), got.out, got.err, world.inputs.read_text()]
    for s in secrets(world):
        for t in texts:
            assert s not in t
    # the plan's errors name the file, not its content
    world.plan_files[1].write_text("{not json " + THETA_MARK)
    line = json.loads(world.inputs.read_text().splitlines()[0])
    Path(line["path"]).write_text("broken " + THETA_MARK)
    code = P.main(["plan", "--ledger-dir", str(world.ledger), "--submissions", str(world.subs), "--queue",
                   str(world.queue), "--sacct", str(world.sacct), "--inputs", str(world.inputs), "--s2-plan",
                   str(S2_PLAN), "--data-dir", str(world.data), "--out", str(world.tmp / "plan2.json")])
    got = capsys.readouterr()
    assert code == 1 and "ERROR" in got.err
    assert all(s not in got.err + got.out for s in secrets(world))


def test_the_tool_imports_no_torch():
    code = "import sys; sys.path.insert(0, 'scripts'); import track3_muonh_s3_plan; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_nocal_plan_and_its_theta(tmp_path):
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    assert L.NOCAL_THETA == f"{Decimal('4.0261') ** Decimal('-0.5'):.10f}" == "0.4983766898"
    assert len(L.NOCAL_THETA.replace("0.", "", 1)) == 10
    P.nocal_plan(tmp_path / "n.json")
    assert json.loads((tmp_path / "n.json").read_text()) == {"theta_nocal": "0.4983766898"}
    with pytest.raises(FileExistsError):
        P.nocal_plan(tmp_path / "n.json")


def test_slurm_times():
    assert P.slurm_seconds("22:00:00") == 79200 and P.slurm_seconds("1-00:00:00") == 86400
    assert P.slurm_seconds("30:00") == 1800 and P.slurm_seconds("UNLIMITED") is None
    assert P.slurm_seconds("2-03:04:05") == 2 * 86400 + 3 * 3600 + 4 * 60 + 5


def test_the_job_files_fields_and_types():
    e = entry("adapt_up", "0950")
    assert L.entry_problems(e) == []
    for change, text in ((dict(theta="0.1"), "wrong fields"), (dict(tokens=str(L.T_FIRST)), "tokens is not int"),
                         (dict(priority=2), "priority 2 is not"), (dict(mult="1414"), "mult 1414"),
                         (dict(cap_s=1), "cap_s 1"), (dict(plan_version=2), "plan_version"),
                         (dict(plan_key="theta_s1_d0"), "plan_key"), (dict(tokens=L.T_FIRST + 1), "is not a multiple"),
                         (dict(label="x"), "label 'x'"), (dict(retry_of="exp03-step5-muonh-s3_x_j1"), "retry_of")):
        bad = L.entry_problems(dict(e, **change))
        assert any(text in b for b in bad), (change, bad)
    f = entry("fixed", "0929", B=B1, K=3250)
    assert L.entry_problems(dict(f, setting="dang")) and L.entry_problems(dict(f, batch_tokens=65536))
    n = entry("nocal_up", "0950")
    assert L.entry_problems(n) == [] and L.entry_problems(dict(n, level="0929", mult="1000", label=n["label"]))
    job = dict(code_sha256=L.code_files(), runs=[e, e])
    assert any("twice" in b for b in L.job_problems(job))
    assert L.job_problems(dict(job, extra=1)) and L.job_problems(dict(code_sha256={}, runs=[e]))


# ----------------------------------------------------------------------------- revision 1 (item 2 and the estimators)

def ack(world, unit, why="the user settled it"):
    return P.ack(SimpleNamespace(ledger_dir=world.ledger, submissions=world.subs, queue=world.queue, sacct=world.sacct,
                                 inputs=world.inputs, s2_plan=S2_PLAN, data_dir=world.data, now=NOW.isoformat(),
                                 unit=unit, why=why))


def test_rev1_an_ack_settles_a_diverged_configuration(world):
    world.calib()
    world.recheck("muonh_up", True)
    lab = f"adapt_up_mu0929_T{L.T_FIRST}"
    world.copy_ledger(lab, 301, status="failed", diverged=True, L_=float("nan"))
    plan = world.plan()
    assert any("--record-ack adapt_up_mu0929" in s for s in plan["stop"]) and plan["units"]["adapt_up_mu0929"] == \
        "diverged"
    for unit, text in (("adapt_up_mu0975", "an ack is for a diverged or cannot_plan unit only"),
                       ("adapt_up_mu0931", "is not a unit of the plan")):
        with pytest.raises(P.PlanError, match=text):
            ack(world, unit)
    with pytest.raises(P.PlanError, match="must say why"):
        ack(world, "adapt_up_mu0929", why=" ")
    line = ack(world, "adapt_up_mu0929")
    assert line["kind"] == "ack" and line["state"] == "diverged" and line["time_est"] and line["time_utc"]
    plan = world.plan()
    row = config(plan, "adapt_up_mu0929")
    assert not plan["stop"] and row["state"] == "diverged" and row["acked"] is True and row["next_T"] is None
    assert lab not in labels(plan) and plan["acked"] == ["adapt_up_mu0929"]
    with pytest.raises(P.PlanError, match="acknowledged already"):
        ack(world, "adapt_up_mu0929")


def test_rev1_an_ack_settles_cannot_plan_and_a_diverged_batch(world, monkeypatch):
    world.calib()
    world.recheck("muonh_up", True)
    world.copy_ledger(f"adapt_up_mu0929_T{L.T_FIRST}", 301, L_=3.27)
    real = TP.decide
    monkeypatch.setattr(TP, "decide", lambda b, p, k, beta: dict(real(b, p, k, beta), state="cannot_plan",
                                                                  next_k=None, reason="made up"))
    assert any("adapt_up_mu0929: cannot_plan" in s for s in world.plan()["stop"])
    assert ack(world, "adapt_up_mu0929")["state"] == "cannot_plan"
    assert not any(s.startswith("adapt_up_mu0929") for s in world.plan()["stop"])
    monkeypatch.setattr(TP, "decide", real)
    # a run of a main level's first ten diverged: its batch stops the level until acknowledged, then the other
    # batches go on (their additions) and the diverged run is not retried
    for b, k in P.FIRST_TEN["0975"]:
        if (b, k) == (262144, 6500):
            world.fixed_ledger(f"fixed_mu0975_B{b}_K{k}", 700, status="failed", diverged=True)
        else:
            world.fixed_ledger(f"fixed_mu0975_B{b}_K{k}", 700, L_=3.30)
    plan = world.plan()
    rows = {r["batch_tokens"]: r for r in plan["fixed"] if r["level"] == "0975"}
    assert rows[262144]["state"] == "diverged" and all(r["state"] == "wait" for b, r in rows.items() if b != 262144)
    assert any("--record-ack fixed_mu0975_B262144" in s for s in plan["stop"])
    ack(world, "fixed_mu0975_B262144")
    plan = world.plan()
    rows = {r["batch_tokens"]: r for r in plan["fixed"] if r["level"] == "0975"}
    assert rows[262144]["state"] == "diverged" and rows[262144]["acked"] is True and not plan["stop"]
    assert {b for b, r in rows.items() if r["state"] == "next"} == {131072, 524288, 1048576, 2097152}
    assert not [it for it in plan["submittable"] if it["kind"] == "fixed_first" and it["level"] == "0975"]


def test_rev1_a_run_marked_invalid_is_not_there_and_is_retried(world, monkeypatch):
    monkeypatch.setattr(L.SL, "add_wandb_tag", lambda ids: [])
    world.calib()
    world.recheck("muonh_up", True)
    lab = f"adapt_up_mu0929_T{L.T_FIRST}"
    e = entry("adapt_up", "0929", version=1, path=str(world.plan_files[1]))
    world.submit(301, [e])
    rec = world.copy_ledger(lab, 301, last=L.T_FIRST - 65536)  # complete, but its last eval is not at T
    assert any("--invalid" in s for s in world.plan()["stop"])
    with pytest.raises(L.LedgerError, match="must say why"):
        L.run_record(world.ledger, rec["run_id"], invalid="")
    got = L.run_record(world.ledger, rec["run_id"], invalid="its last eval is not at T")
    assert got["invalid"] is True and got["invalid_reason"] and got["invalidated_at"]
    plan = world.plan()
    assert not plan["stop"] and config(plan, "adapt_up_mu0929")["state"] == "wait"
    (it,) = [it for it in plan["submittable"] if it["entries"][0]["label"] == lab]
    assert it["entries"][0]["retry_of"] == rec["run_id"]
    with pytest.raises(L.LedgerError, match="marked already"):
        L.run_record(world.ledger, rec["run_id"], invalid="again")
    # a point, a failed, a diverged or a running run is not marked invalid
    for job, kw, text in ((302, dict(), "is a point"), (303, dict(status="failed"), "is failed"),
                          (304, dict(status="failed", diverged=True), "diverged"), (305, dict(status="running"),
                                                                                    "still running")):
        r = world.copy_ledger(f"adapt_up_mu0975_T{L.T_FIRST}", job, **kw)
        with pytest.raises(L.LedgerError, match=text):
            L.run_record(world.ledger, r["run_id"], invalid="x")
    fixed = world.fixed_ledger(f"fixed_mu0929_B{B1}_K3250", 306, verdict="fail")
    assert L.run_record(world.ledger, fixed["run_id"], invalid="s2_check failed")["invalid"] is True
    fixed = world.fixed_ledger(f"fixed_mu0929_B{B1}_K3400", 307, L_=3.28, log_L=3.28002)  # 2e-5 from the log
    assert L.run_record(world.ledger, fixed["run_id"], invalid="the log's 5 digits")["invalid"] is True


def test_rev1_a_label_lost_twice_stops(world):
    """Two runs of the same label in jobs that ended without its ledger (skipped, or not started): stop."""
    world.calib()
    e = entry("adapt_up", "0950", version=1, path=str(world.plan_files[1]))
    world.submit(401, [e])
    plan = world.plan()
    assert not plan["stop"] and [x["retry_of"] for it in plan["submittable"] for x in it["entries"]
                                 if x["label"] == e["label"]] == [L.run_id_of(e["label"], 401)]
    world.submit(402, [dict(e, retry_of=L.run_id_of(e["label"], 401))])
    world.queued(402)
    assert not world.plan()["stop"]  # the second job still waits
    world.queued()
    plan = world.plan()
    assert any("401 and 402 both ended without a ledger" in s for s in plan["stop"])
    assert e["label"] not in labels(plan)
    # a ledger marked invalid is not a run that ended without its ledger
    rec = world.copy_ledger(e["label"], 402, last=L.T_FIRST - 65536)
    rec.update(invalid=True, invalid_reason="x", invalidated_at="t")
    (world.ledger / f"{rec['run_id']}.json").write_text(json.dumps(rec))
    assert not world.plan()["stop"]


def test_rev1_calibration_runs_are_per_estimator(world):
    """muonh_up's recalibration (v2) makes muonh_up's runs on v1 calibration runs, not s1_d0's or simple's."""
    world.calib()
    world.recheck("muonh_up", False)
    for i, role in enumerate(("adapt_up", "rep_up", "adapt_s1", "simple")):
        world.copy_ledger(f"{role}_mu0929_T{L.T_FIRST}", 800 + i, L_=3.27, plan_version=1)
    plan = world.plan()
    cal = {c["run_id"] for c in plan["calibration_runs"]}
    assert cal == {L.run_id_of(f"{r}_mu0929_T{L.T_FIRST}", 800 + i) for i, r in enumerate(("adapt_up", "rep_up"))}
    assert config(plan, "adapt_s1_mu0929")["points"] and config(plan, "simple_mu0929")["points"]
    assert config(plan, "adapt_up_mu0929")["points"] == []


def test_rev1_an_invalid_ledger_is_never_a_point(world):
    """A ledger marked invalid (by run-record --invalid, or as stage 2 marks one) is no point and no stop, whatever it
    holds; its run is retried if a job of the record ran it."""
    world.calib()
    world.recheck("muonh_up", True)
    lab = f"adapt_up_mu0929_T{L.T_FIRST}"
    world.submit(310, [entry("adapt_up", "0929", version=1, path=str(world.plan_files[1]))])
    rec = world.copy_ledger(lab, 310, L_=3.27)  # a point
    assert config(world.plan(), "adapt_up_mu0929")["points"]
    rec.update(invalid=True, invalid_reason="marked by hand", invalidated_at="t")
    (world.ledger / f"{rec['run_id']}.json").write_text(json.dumps(rec))
    plan = world.plan()
    assert config(plan, "adapt_up_mu0929")["points"] == [] and not plan["stop"]
    assert [e["retry_of"] for it in plan["submittable"] for e in it["entries"] if e["label"] == lab] == [rec["run_id"]]


# ----------------------------------------------------------------------------- revision 2 (D-c)

def retry_ok(world, label, why="the user found the cause"):
    return P.retry_ok(SimpleNamespace(ledger_dir=world.ledger, submissions=world.subs, queue=world.queue,
                                      sacct=world.sacct, inputs=world.inputs, s2_plan=S2_PLAN, data_dir=world.data,
                                      now=NOW.isoformat(), label=label, why=why))


def lost_twice_world(world):
    world.calib()
    e = entry("adapt_up", "0950", version=1, path=str(world.plan_files[1]))
    world.submit(401, [e])
    world.submit(402, [dict(e, retry_of=L.run_id_of(e["label"], 401))])
    return e


def test_rev2_retry_ok_lets_a_lost_twice_label_go_once_more(world):
    e = lost_twice_world(world)
    plan = world.plan()
    assert plan["lost_twice"] == [e["label"]] and any("--record-retry " + e["label"] in s for s in plan["stop"])
    with pytest.raises(P.PlanError, match="not stopped as lost twice"):
        retry_ok(world, f"adapt_up_mu0929_T{L.T_FIRST}")
    with pytest.raises(P.PlanError, match="must say why"):
        retry_ok(world, e["label"], why="")
    line = retry_ok(world, e["label"])
    assert line["kind"] == "retry_ok" and line["label"] == e["label"] and line["time_est"] and line["time_utc"]
    plan = world.plan()
    assert not plan["stop"] and plan["lost_twice"] == []
    assert [x["retry_of"] for it in plan["submittable"] for x in it["entries"] if x["label"] == e["label"]] == [
        L.run_id_of(e["label"], 402)]
    with pytest.raises(P.PlanError, match="not stopped as lost twice"):
        retry_ok(world, e["label"])
    # counted again from the retry_ok on: one more lost run is a retry, two more are a stop again
    world.submit(403, [dict(e, retry_of=L.run_id_of(e["label"], 402))])
    assert not world.plan()["stop"]
    world.submit(404, [dict(e, retry_of=L.run_id_of(e["label"], 403))])
    plan = world.plan()
    assert plan["lost_twice"] == [e["label"]] and any("403 and 404" in s for s in plan["stop"])


def test_rev2_a_cancelled_job_is_not_lost(world):
    """D-c: a job whose cancellation is recorded (--record-cancel, R2's 4) does not count as one that ended without a
    ledger; cancelling the same run's job twice is no stop."""
    e = lost_twice_world(world)
    with open(world.subs, "a") as f:
        f.write(json.dumps(dict(kind="cancelled", job_id="402")) + "\n")
    plan = world.plan()
    assert not plan["stop"] and plan["lost_twice"] == []
    with open(world.subs, "a") as f:
        f.write(json.dumps(dict(kind="cancelled", job_id="401")) + "\n")
    assert not world.plan()["stop"]


# ----------------------------------------------------------------------------- revision 4

@pytest.mark.parametrize("done", ["a", "b"])
def test_rev4_a_batch_waits_for_its_own_first_runs_only(world, done):
    """Item 2: with only job -a of 0929 finished, 1/4x and 1/2x have their states and 1x, 2x and 4x wait; with only job
    -b finished, 2x and 4x have theirs and 1/4x, 1/2x and 1x wait (1x has a first run in each job)."""
    world.calib()
    ten = [entry("fixed", "0929", B=b, K=k) for b, k in P.FIRST_TEN["0929"]]
    jobs = {"a": (402, ten[:5]), "b": (403, ten[5:])}
    for part, (job, entries) in jobs.items():
        world.submit(job, entries, name=f"exp03-todo9-s3-fixed-mu0929-{part}")
    world.queued(*[job for part, (job, _) in jobs.items() if part != done])
    job, entries = jobs[done]
    for e in entries:
        world.fixed_ledger(e["label"], job, L_=3.33 if e["train_steps"] == max(
            k for b, k in P.FIRST_TEN["0929"] if b == e["batch_tokens"]) else 3.27)
    plan = world.plan()
    rows = {r["batch_tokens"]: r for r in plan["fixed"] if r["level"] == "0929"}
    out = {131072, 262144} if done == "a" else {1048576, 2097152}
    assert {b for b, r in rows.items() if r["state"] != "wait"} == out
    assert all(r["state"] is not None and r.get("rule") for b, r in rows.items() if b in out)
    assert all("revision 4 item 2" in r["why"] and "waiting" in r["why"] for b, r in rows.items() if b not in out)
    assert not [it for it in plan["submittable"] if it["kind"] == "fixed_first" and it["level"] == "0929"]
    # the other main level, nothing submitted yet: its two jobs are submittable and every batch of it waits
    assert {it["part"] for it in plan["submittable"] if it["kind"] == "fixed_first" and it["level"] == "0975"} == {
        "a", "b"}
    assert all(r["state"] == "wait" and "not finished" in r["why"] for r in plan["fixed"] if r["level"] == "0975")


def test_rev4_lost_cancelled_lost_is_lost_twice(world):
    """Item 4: a cancelled job's attempt is skipped, not a break: lost (401), cancelled (402), lost (403) is a stop."""
    e = lost_twice_world(world)
    with open(world.subs, "a") as f:
        f.write(json.dumps(dict(kind="cancelled", job_id="402")) + "\n")
    assert not world.plan()["stop"]
    world.submit(403, [dict(e, retry_of=L.run_id_of(e["label"], 402))])
    plan = world.plan()
    assert plan["lost_twice"] == [e["label"]] and any("401 and 403" in s for s in plan["stop"])
    # still: a cancelled job never counts as lost (cancelling 403 too leaves one lost run, 401)
    with open(world.subs, "a") as f:
        f.write(json.dumps(dict(kind="cancelled", job_id="403")) + "\n")
    assert not world.plan()["stop"]


# ----------------------------------------------------------------------------- fix 5 (batch_rows's waiting runs)

def addition_world(world):
    """1x of 0929 with its first two runs bracketing 3.28 and an open interval: one addition is next (as in
    test_4_the_k_rule_adds_also_to_a_bracketed_batch_whose_interval_is_open). Returns its entry."""
    fixed_world(world, "0929", {B1: [(3250, 3.2805), (3400, 3.2795)]})
    (row,) = [r for r in world.plan()["fixed"] if r["level"] == "0929" and r["batch_tokens"] == B1]
    assert row["state"] == "next"
    return entry("fixed", "0929", B=B1, K=row["next_K"])


def fixed_row(plan, level, batch):
    (row,) = [r for r in plan["fixed"] if r["level"] == level and r["batch_tokens"] == batch]
    return row


def test_fix5_a_waiting_addition_of_a_main_level(world):
    """(a) An addition of 0929's 1x waits in the queue: the plan is made, the batch waits, nothing more is added."""
    e = addition_world(world)
    world.submit(801, [e])
    world.queued(801)
    plan = world.plan()
    row = fixed_row(plan, "0929", B1)
    assert row["state"] == "wait" and row["why"] == "a run is waiting or not finished" and row["next_K"] is None
    assert L.run_id_of(e["label"], 801) in plan["waiting"] and not plan["stop"]
    assert not [x for it in plan["submittable"] for x in it["entries"]
                if x["role"] == "fixed" and (x["level"], x["batch_tokens"]) == ("0929", B1)]


@pytest.mark.parametrize("how", ["no_ledger", "failed", "invalid"])
def test_fix5_b_an_addition_that_is_no_point_is_retried(world, monkeypatch, how):
    """(b) The addition's job ended without its ledger, the run failed, or it is complete but no point and marked
    invalid: the same label is a retry, retry_of its run."""
    monkeypatch.setattr(L.SL, "add_wandb_tag", lambda ids: [])
    e = addition_world(world)
    world.submit(801, [e])
    if how == "failed":
        world.fixed_ledger(e["label"], 801, status="failed")
    elif how == "invalid":
        rec = world.fixed_ledger(e["label"], 801, verdict="fail")  # s2_check failed: not a point, a stop
        assert any(rec["run_id"] in s for s in world.plan()["stop"])
        L.run_record(world.ledger, rec["run_id"], invalid="s2_check failed")
    plan = world.plan()
    assert not plan["stop"] and fixed_row(plan, "0929", B1)["state"] == "wait"
    got = [x for it in plan["submittable"] for x in it["entries"] if x["label"] == e["label"]]
    assert [(x["retry_of"], x["train_steps"]) for x in got] == [(L.run_id_of(e["label"], 801), e["train_steps"])]
    assert [x["run_id"] for x in plan["not_finished"]] == [L.run_id_of(e["label"], 801)]


def test_fix5_c_a_waiting_run_of_the_base_interval(world):
    """(c) The base level's interval batch 1/2x: its first run waits in the queue; the plan is made, the batch waits."""
    world.calib()
    world.interval(262144)
    plan = world.plan()
    assert fixed_row(plan, "0950", 262144)["state"] == "next"
    e = entry("fixed", "0950", B=262144, K=fixed_row(plan, "0950", 262144)["next_K"])
    world.submit(901, [e])
    world.queued(901)
    plan = world.plan()
    row = fixed_row(plan, "0950", 262144)
    assert row["state"] == "wait" and L.run_id_of(e["label"], 901) in plan["waiting"]
    assert e["label"] not in labels(plan)


def outer_aug_assigns(source):
    """(function, line, name) of each compound assignment (+= and the like) in a nested function to a name that the
    function neither binds otherwise nor declares nonlocal or global: Python makes that name the function's own, and
    the statement raises UnboundLocalError when it runs."""
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    bad = []

    def own_scope(fn):
        stack, out = list(fn.body), []
        while stack:
            node = stack.pop()
            out.append(node)
            if not isinstance(node, funcs + (ast.ClassDef, ast.Lambda)):  # their bodies are their own scopes
                stack.extend(ast.iter_child_nodes(node))
        return out

    def check(fn):
        nodes = own_scope(fn)
        aug = {id(n.target) for n in nodes if isinstance(n, ast.AugAssign)}
        comp = {id(x) for n in nodes if isinstance(n, ast.comprehension) for x in ast.walk(n.target)}
        bound = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
        for n in nodes:
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and id(n) not in aug | comp:
                bound.add(n.id)
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                bound.update(n.names)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                bound.update((a.asname or a.name).split(".")[0] for a in n.names)
            elif isinstance(n, funcs + (ast.ClassDef,)):
                bound.add(n.name)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                bound.add(n.name)
        bad.extend((fn.name, n.lineno, n.target.id) for n in nodes
                   if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id not in bound)

    def visit(node, depth):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, funcs) and depth:
                check(child)
            visit(child, depth + isinstance(child, funcs))

    visit(ast.parse(source), 0)
    return bad


def test_fix5_e_no_compound_assignment_to_an_outer_name_in_a_nested_function():
    """(e) The stage-3 tools have none; the check finds one in a made-up nested function and passes the bound ones."""
    for rel in ("scripts/track3_muonh_s3_plan.py", "scripts/track3_muonh_s3_ledger.py",
                "scripts/track3_muonh_s3_calib.py"):
        assert outer_aug_assigns((REPO / rel).read_text()) == [], rel
    made_up = "def f():\n    x = []\n    def g(y):\n        {}\n        x += [1]\n        y += 1\n    return g\n"
    assert outer_aug_assigns(made_up.format("pass")) == [("g", 5, "x")]
    with pytest.raises(UnboundLocalError):
        ns = {}
        exec(made_up.format("pass"), ns)
        ns["f"]()(0)
    for bind in ("nonlocal x", "x = []", "global x", "import x", "for x in ([],): pass"):
        assert outer_aug_assigns(made_up.format(bind)) == [], bind
    assert outer_aug_assigns("def f():\n    def g():\n        [x for x in ()]\n        x += 1\n") == [("g", 4, "x")]
    assert outer_aug_assigns("x = 0\ndef f():\n    x += 1\n") == []  # not nested: outside this check


# ----------------------------------------------------------------------------- revision 5 (fix 6): every line runs

def test_rev5_the_readers_refuse_what_they_cannot_read(world, tmp_path):
    with pytest.raises(P.PlanError, match="has no time zone"):
        P.parse_now("2026-11-20T12:00:00")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json\n")
    with pytest.raises(P.PlanError, match=r"--submissions .* cannot be read \(JSONDecodeError\)"):
        P.read_jsonl(bad, "--submissions")
    for path, kind in ((bad, "JSONDecodeError"), (tmp_path / "missing.json", "FileNotFoundError")):
        with pytest.raises(P.PlanError, match=rf"cannot be read \({kind}\)"):
            P.read_json(path, "--decision")
    assert P.slurm_seconds("1-05:00") is None and P.slurm_seconds("UNLIMITED") is None  # D-MM:SS is no Slurm form
    assert P.slurm_seconds("1-02:03:04") == 93784 and P.slurm_seconds("05:00") == 300
    assert P.read_queue(None) == {} and P.read_sacct(None) == {}
    for data in ({}, dict(batches=[]), dict(batches=[123]), dict(batches=[True]), dict(batches="524288")):
        with pytest.raises(P.PlanError, match="has no list 'batches'"):
            P.interval_batches(data, "the base interval")
    with pytest.raises(P.PlanError, match="K 10 is below 25"):  # a run the job file's check would refuse
        P.make_entry("fixed", "0929", batch=131072, steps=10, setting=L.fixed_setting("0929", 131072))
    # s3_inputs.json: a line of an unknown kind, and a line whose file is gone or has no path
    world.calib()
    lines = world.inputs.read_text()
    with open(world.inputs, "a") as f:
        f.write(json.dumps(dict(kind="made_up")) + "\n")
    with pytest.raises(P.PlanError, match="has a line of kind 'made_up'"):
        P.read_inputs(world.inputs)
    first = json.loads(lines.splitlines()[0])
    for path, kind in (("/nowhere/calib_open.json", "FileNotFoundError"), (None, "TypeError")):
        world.inputs.write_text(json.dumps(dict(first, path=path)) + "\n")
        with pytest.raises(P.PlanError, match=rf"calib_open.json .* cannot be read \({kind}\)"):
            P.read_inputs(world.inputs)


def test_rev5_stage_2s_plan_and_the_shards_other_premises(world, tmp_path, monkeypatch):
    """read_s2_plan: a batch's setting or multiplier not sec. 3's, a main level's selected LR run not 1x K 3250;
    k_maxes: not 103 shards."""
    plan = json.loads(S2_PLAN.read_text())
    other = tmp_path / "s2.json"
    for change, text in (("setting", "level 0929 B 131072: stage 2's setting dang x1000 is not sec. 3's"),
                         ("mult", "level 0929 B 131072: stage 2's setting .* x0707 is not sec. 3's"),
                         ("run_id", "level 0929: the selected LR run is not 1x K 3250"),
                         ("point", "level 0929: the selected LR run is not 1x K 3250")):
        p = json.loads(json.dumps(plan))
        lv = [x for x in p["levels"] if x["level"] == "0929"][0]
        row = [x for x in lv["batches"] if x["batch_tokens"] == 131072][0]
        if change == "setting":
            row["setting"] = "dang"
        elif change == "mult":
            row["mult"] = "0707"
        elif change == "run_id":
            lv["lr"]["selected_run_id"] = lv["lr"]["selected_run_id"].replace("_K3250_", "_K3400_")
        else:
            lv["points"] = [x for x in lv["points"] if x["run_id"] != lv["lr"]["selected_run_id"]]
        other.write_text(json.dumps(p))
        monkeypatch.setattr(P, "S2_PLAN_SHA256", P.sha256_file(other))
        with pytest.raises(P.PlanError, match=text):
            P.read_s2_plan(other)
    monkeypatch.undo()
    (world.data / "fineweb_train_000103.bin").unlink()
    with pytest.raises(P.PlanError, match="102 train shards in .* 103 expected"):
        world.plan()


def test_rev5_inputs_add_on_the_command_line(world):
    """inputs-add run as the user runs it: its three inputs, and its refusals (exit 1, ERROR on stderr)."""
    def cli(*args):
        return subprocess.run([sys.executable, "-B", "scripts/track3_muonh_s3_plan.py", "inputs-add", "--inputs",
                               str(world.inputs), *args], cwd=REPO, capture_output=True, text=True)

    def refused(res, text):
        assert res.returncode == 1 and res.stdout == "" and f"ERROR: PlanError: {text}" in res.stderr, res.stderr

    refused(cli(), "give --calib-open with --plan, --recheck or --base-interval")
    recheck = world.tmp / "recheck_open.json"
    recheck.write_text(json.dumps(dict(run_id=L.run_id_of(f"adapt_up_mu0950_T{L.T_FIRST}", 101),
                                       estimator="muonh_up", ratio=1.0)))
    refused(cli("--recheck", str(recheck)), "s3_inputs.json has no calib line yet")
    plan = world.closed_plan(1)
    opened = plan.parent.parent / "calib_open.json"
    renamed = plan.parent / "s3_plan_v1_copy.json"
    renamed.write_bytes(plan.read_bytes())
    opened.write_text(json.dumps(dict(plan_path=str(plan), time_est="2026-11-19 10:00:00 EST")))
    refused(cli("--calib-open", str(opened), "--plan", str(renamed)), "--plan must be calib's s3_plan_v1.json")
    elsewhere = world.tmp / "elsewhere" / "s3_plan_v1.json"
    refused(cli("--calib-open", str(opened), "--plan", str(elsewhere)), "calib_open.json's plan_path is not --plan")
    opened.write_text(json.dumps(dict(plan_path=str(elsewhere), time_est="2026-11-19 10:00:00 EST")))
    refused(cli("--calib-open", str(opened), "--plan", str(elsewhere)), f"{elsewhere} is not a file")
    assert not world.inputs.exists()
    opened.write_text(json.dumps(dict(plan_path=str(plan), time_est="2026-11-19 10:00:00 EST")))
    res = cli("--calib-open", str(opened), "--plan", str(plan))
    assert res.returncode == 0 and res.stdout.startswith(f"added to {world.inputs}: calib ") and \
        res.stdout.rstrip().endswith("plan version 1"), res.stderr
    refused(cli("--recheck", str(recheck)), "recheck_open.json has no passed true or false")
    recheck.write_text(json.dumps(dict(json.loads(recheck.read_text()), passed=True)))
    res = cli("--recheck", str(recheck))
    assert res.returncode == 0 and f"added to {world.inputs}: recheck " in res.stdout, res.stderr
    interval = world.tmp / "interval.json"
    interval.write_text(json.dumps(dict(batches=[262144, 524288])))
    res = cli("--base-interval", str(interval))
    assert res.returncode == 0 and f"added to {world.inputs}: base_interval " in res.stdout, res.stderr
    inp = P.read_inputs(world.inputs)
    assert inp["latest"] == 1 and inp["rechecks"]["muonh_up"]["passed"] is True and inp["base_batches"] == [
        262144, 524288]


def test_rev5_a_single_run_that_diverged_or_is_a_stop(world):
    """5.3's repeats and uncalibrated theta: a diverged rep_up stops its unit until --record-ack; a stale nocal_up
    run is a stop."""
    world.calib()
    world.recheck("muonh_up", True)
    world.copy_ledger(f"rep_up_mu0929_T{L.T_FIRST}", 501, status="failed", diverged=True)
    world.copy_ledger(f"nocal_up_mu0950_T{L.T_FIRST}", 502, status="running")  # its job is not in the queue: stale
    plan = world.plan()
    rows = {r["label"]: r for r in plan["singles"]}
    rep = rows[f"rep_up_mu0929_T{L.T_FIRST}"]
    assert rep["state"] == "diverged" and rep["acked"] is False
    assert rows[f"nocal_up_mu0950_T{L.T_FIRST}"]["state"] == "stop"
    assert any("rep_up_mu0929: " in s and "--record-ack rep_up_mu0929" in s for s in plan["stop"])
    assert any("stale" in s and f"nocal_up_mu0950_T{L.T_FIRST}" in s for s in plan["stop"])
    ack(world, "rep_up_mu0929")
    rep = {r["label"]: r for r in world.plan()["singles"]}[f"rep_up_mu0929_T{L.T_FIRST}"]
    assert rep["state"] == "diverged" and rep["acked"] is True


def test_rev5_a_fixed_batch_that_cannot_be_planned(world, monkeypatch):
    """batch_rows: decide's cannot_plan on a fixed batch stops that unit until --record-ack."""
    fixed_world(world, "0929", {})
    real = TP.decide
    monkeypatch.setattr(TP, "decide", lambda b, p, k, beta: dict(real(b, p, k, beta), state="cannot_plan",
                                                                  next_k=None, reason="made up"))
    plan = world.plan()
    row = fixed_row(plan, "0929", 131072)
    assert row["state"] == "cannot_plan" and row["acked"] is False and row["next_K"] is None
    assert any(s.startswith("fixed_mu0929_B131072: cannot_plan (made up)") for s in plan["stop"])
    ack(world, "fixed_mu0929_B131072")
    plan = world.plan()
    assert fixed_row(plan, "0929", 131072)["acked"] is True
    assert not any(s.startswith("fixed_mu0929_B131072") for s in plan["stop"])
