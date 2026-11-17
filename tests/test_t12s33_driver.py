"""Spec 14-6 sec. 14 (exp03 TODO12 stages 3-2 and 3-3): scripts/track3_cmp_t12s33_driver.py, D1-D9, with a stand-in
copy that writes the run's ledger through the real train_start_record (patched()), a clock the test moves, and
stand-ins for git show, squeue, sacct and nvidia-smi (one test of D4 runs real processes and real signals). The
synthetic losses and K never appear in what the driver prints. CPU only, no network."""
import datetime
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_plan as TP  # noqa: E402
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_t12s33_driver as D  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402

EST = TP.EST
T_START = datetime.datetime(2026, 11, 20, 0, tzinfo=EST).timestamp()
START_LINE = re.compile(r"label (w1|h1|w2|h2|w3|h3|check), resume_n [0-9]+, mode (all|resume|check): started")
END_LINE = re.compile(r"end: reason (done|time|cutoff|group_stop|job_stop|usr1|config)( \([A-Za-z]+\))?"
                      r"(, runs finished [0-9]+, divergence (yes|no), pair stop (yes|no))?")
DECIDE_STATES = ("next", "wait", "identified", "unfittable", "unidentified", "censored", "cannot_plan")


def loss(pt, K):
    """A synthetic loss: K*(pt) about 1.05 the first K, slope 0.15 in ln K; 5 decimals as the log prints."""
    kstar = {131072: 13600, 262144: 6800, 524288: 3400, 1048576: 1700, 2097152: 1330}[pt.batch]
    return f"{3.28 + 0.15 * (math.log(kstar) - math.log(K)):.5f}"


class FakeProc:
    """A copy that ends at once, or (held) waits until a USR1 reaches it or, with hold_waits, ends by itself after that
    many waits; each wait moves the clock by its timeout."""

    def __init__(self, world, code=0, held=None):
        self.world, self.pid, self.code, self.held, self.waits = world, 424242, code, held, 0

    def wait(self, timeout=None):
        self.waits += 1
        w = self.world
        if self.held is None:
            return self.code
        w.clock += timeout if timeout else 30
        if w.usr1_at is not None and w.clock >= w.usr1_at and w.driver.usr1_at is None:
            w.driver.on_usr1(signal.SIGUSR1, None)
        if w.raise_in_wait and self.waits == 2:
            raise RuntimeError("inside the wait")
        if self.held is None:
            return self.code
        if w.hold_waits and self.waits >= w.hold_waits:
            self.held()
            self.held = None
            return self.code
        raise subprocess.TimeoutExpired("copy", timeout)


class World:
    """$PROJECT, the three JSON files of sec. 13 as git show gives them, the clock and the queue."""

    def __init__(self, tmp, monkeypatch, waiting=(), scenario=None):
        self.tmp, self.project = tmp, tmp / "project"
        self.sel = TP.select_bytes()
        monkeypatch.setattr(PL, "SELECT_SHA256", hashlib.sha256(self.sel).hexdigest())
        self.table = TP.lr_table_of(self.sel, waiting)
        self.files = {PL.SELECT_COPY: self.sel, PL.LR_TABLE: json.dumps(self.table).encode(),
                      PL.SB_TABLE: json.dumps(TP.sb_table()).encode()}
        self.clock, self.queue, self.states = T_START, set(), {}
        self.scenario = scenario or (lambda env, pt, K: ("complete", loss(pt, K)))
        self.envs, self.kills, self.out = [], [], []
        self.usr1_at, self.hold_waits, self.raise_in_wait = None, 1, False
        self.driver = None
        self.matcher = (0, "一致\n")
        self.over, self.outer, self.wandb = {}, None, None

    def run(self, mode="all", label="w1", n=0, job="30000001", extra_env=None):
        name = "t12s33-check" if mode == "check" else f"t12s33-{label}" + (f"r{n}" if n else "")
        env = dict(PATH=os.environ["PATH"], PROJECT=str(self.project), T12S33_MODE=mode, T12S33_LABEL=label,
                   T12S33_RESUME_N=str(n), SUBMIT_COMMIT=TP.C40, JOB_T0=str(int(self.clock)), SLURM_JOB_ID=job,
                   SLURM_JOB_NAME=name, SLURM_SUBMIT_DIR=str(self.tmp / "repo"))
        env.update(extra_env or {})
        self.driver = FakeDriver(self, env)
        self.out.clear()
        code = self.driver.run()
        return code

    kind = "job"

    @property
    def plan_dir(self):
        return self.project / "ledger" / ("t12s33_plan" if self.kind == "job" else "t12s33_check_plan")

    @property
    def ledger_dir(self):
        return self.project / "ledger" / ("runs_t12s33" if self.kind == "job" else "runs_t12s33_check")

    def record(self, job="30000001", name=None):
        name = name or next(p.name for p in self.plan_dir.glob(f"*_j{job}.jsonl"))
        return D.read_jsonl(self.plan_dir / name)

    def runs(self, job="30000001"):
        return [x for x in self.record(job) if x["kind"] == "before"]


class FakeDriver(D.Driver):
    def __init__(self, world, environ):
        super().__init__(environ)
        self.w = world

    def now(self):
        return self.w.clock

    def git_show(self, commit, path):
        return self.w.files[path]

    def run_matcher(self, path):
        assert Path(path).read_bytes() == self.w.sel and not Path(path).resolve().is_relative_to(REPO)
        return self.w.matcher

    def kill(self, pid, sig):
        self.w.kills.append((pid, sig))
        proc = self.proc
        if proc is not None and proc.held is not None:
            proc.held()
            proc.held = None

    def in_queue(self, job):
        return str(job) in self.w.queue

    def sacct_state(self, job):
        return self.w.states.get(str(job), "COMPLETED")

    def gpu_used(self):
        return 300

    def kmax(self, data_dir):
        return dict(PL.KMAX)

    def print(self, text):
        self.w.out.append(text)
        if self.w.outer is not None:  # the outer job's output, as the job's stdout goes there
            with open(self.w.outer, "a") as f:
                f.write(f"{D.LINE} {text}\n")

    def wandb_name(self, run_id):
        return self.w.wandb(run_id) if self.w.wandb else super().wandb_name(run_id)

    def start_copy(self, env, out_path):
        w = self.w
        w.envs.append(dict(env))
        pt = PL.point_of(env["T12S33_POINT"])
        K = int(env["T12_K"])
        what = w.scenario(env, pt, K)
        outcome, L = what[0], what[1]
        hold = what[2] if len(what) > 2 else None

        def make(outcome=outcome):
            saves = tuple(int(x) for x in env["T12_SAVE_STEPS"].split(",")) if env.get("T12_SAVE_STEPS") else ()
            return TP.make_rec(w.project, pt, K, int(env["CMP_SEED"]), job=env["SLURM_JOB_ID"],
                               serial=int(env["T12_RUN_SERIAL"]), purpose=env["T12S33_PURPOSE"],
                               kind=env["T12S33_KIND"], label=env["T12S33_JOB_LABEL"],
                               resume_n=int(env["T12S33_RESUME_N"]), test=env["T12_TEST"],
                               lr=env.get("CMP_LR_MULT"), saves=saves, retry_of_job=env.get("RETRY_OF") or None,
                               outcome=outcome, L=L, job_name=env["T12S33_JOB_NAME"], env_over=env,
                               end=datetime.datetime.fromtimestamp(w.clock, EST).isoformat(timespec="seconds"),
                               **w.over.get(env["T12_RUN_SERIAL"], {}))
        w.clock += K * 0.1
        if hold is None:
            make()
            return FakeProc(w, 0 if outcome == "complete" else 1)
        return FakeProc(w, 1, held=lambda: make(hold))


def run_world(tmp_path, monkeypatch, **kw):
    return World(tmp_path, monkeypatch, **kw)


def no_values(w, *texts):
    """No K, seed, run_id, loss or decide state in what was printed (sec. 9-8, D7)."""
    out = list(w.out) + list(texts)
    assert len(w.out) <= 3
    for line in w.out:
        assert START_LINE.fullmatch(line) or END_LINE.fullmatch(line) or line.startswith(("CHECK ",)), line
    joined = "\n".join(out)
    assert "exp03-step6" not in joined and "val_loss" not in joined and "_K" not in joined
    assert not re.search(r"\b3\.2[0-9]{3,}", joined)
    for s in DECIDE_STATES:
        assert not re.search(rf"\b{s}\b", joined), s


# ----------------------------------------------------------------------------- D1

def test_d1_all_runs_the_points_in_order_with_their_runs(tmp_path, monkeypatch, frozen_files, capsys):
    w = run_world(tmp_path, monkeypatch)
    code = w.run()
    assert code == 0, w.out
    no_values(w, capsys.readouterr().out + capsys.readouterr().err)
    runs = w.runs()
    seen = list(dict.fromkeys(r["point"] for r in runs))
    assert seen == [p.name for p in PL.point_order("w1")]
    # the base beta's 1x points: the first run, 3-2's seed 2 and 3, then the K rule from seed 11
    for p in ("muonw_95_524288", "muon1_95_524288"):
        mine = [(r["slot"], r["purpose"], r["K"], r["seed"]) for r in runs if r["point"] == p]
        assert mine[:3] == [("F", "first", 3250, 1), ("S2", "s32", 3250, 2), ("S3", "s32", 3250, 3)]
        assert all(s >= 11 for _, purpose, _, s in mine[3:]) and mine[3][3] == 11
        assert [x[0] for x in mine[3:]] == [f"K{i}" for i in range(1, len(mine) - 2)]
    # a point's runs follow one another; the saves of the first run at 1x only
    order = [r["point"] for r in runs]
    assert all(order.index(p) + order.count(p) - 1 == max(i for i, x in enumerate(order) if x == p) for p in set(order))
    for r in runs:
        want = PL.save_steps(r["K"]) if r["point"].endswith("_524288") and r["slot"] == "F" else ()
        assert tuple(r["saves"]) == want
    rec = w.record()
    kinds = [x["kind"] for x in rec]
    assert kinds[0] == "job_start" and kinds[-1] == "job_end" and rec[-1]["reason"] == "done"
    assert kinds.count("before") == kinds.count("after") == len(runs)
    ends = [x for x in rec if x["kind"] == "point_end"]
    assert len(ends) == 10 and all(x["state"] in PL.FINAL_STATES for x in ends)
    assert not any((w.plan_dir / "locks").iterdir())
    # the ledger knows the record's line of its run
    for r in runs:
        led = json.loads((w.ledger_dir / f"{r['run_id']}.json").read_text())
        assert led["t12s33"]["plan_log"]["line"] == next(i for i, x in enumerate(rec, 1) if x is r or x == r)
        assert led["t12s33"]["purpose"] == r["purpose"] and led["wandb_group"] == "exp03-step6-muoncmp-s33-anvil"


def test_d1_the_k_rule_is_track3_sweep_plans(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    assert w.run() == 0
    runs = w.runs()
    for p in {r["point"] for r in runs}:
        pt = PL.point_of(p)
        mine = [r for r in runs if r["point"] == p and not r["slot"].startswith("S")]
        pts = []
        for r in mine:
            if pts:
                out = PL.k_rule(pt.batch, pts, PL.KMAX[pt.batch])
                assert out["state"] == "next" and out["next_k"] == r["K"]
            pts.append(dict(K=r["K"], L=float(loss(pt, r["K"])), new=True))
        end = next(x for x in w.record() if x["kind"] == "point_end" and x["point"] == p)
        assert PL.k_rule(pt.batch, pts, PL.KMAX[pt.batch])["state"] == end["state"]


# ----------------------------------------------------------------------------- D2

@pytest.mark.parametrize("outcome,over,rows,reason", [
    ("diverged", dict(tree_changed=True), [3, 4, 5], "job_stop"),  # diverged with the tree changed is D4's form too
    ("d4", dict(tree_changed=True), [4, 5], "job_stop"),
    ("tree", {}, [5], "job_stop"),
    ("complete", dict(pip_freeze_sha256="0" * 64), [9], "job_stop"),
])
def test_d2_the_classes_and_what_the_driver_does(tmp_path, monkeypatch, frozen_files, outcome, over, rows, reason):
    def scenario(env, pt, K):
        if pt.name == "muonw_95_524288":
            return (outcome, loss(pt, K))
        return ("complete", loss(pt, K))
    w = run_world(tmp_path, monkeypatch, scenario=scenario)
    real = TP.make_rec

    def make(*a, **kw):
        if kw.get("serial") == 1:
            kw.update(over)
        return real(*a, **kw)
    monkeypatch.setattr(TP, "make_rec", make)
    assert w.run() == 1
    after = next(x for x in w.record() if x["kind"] == "after")
    assert after["rows"] == rows and w.record()[-1]["reason"] == reason
    assert len(w.runs()) == 1  # nothing after a stop of the job


def test_d2_unreadable_and_no_ledger_stop_the_job(tmp_path, monkeypatch, frozen_files):
    import shutil
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K)))
    real = TP.make_rec

    def make(*a, **kw):
        rec = real(*a, **kw)
        shutil.rmtree(Path(rec["work_dir"]) / "logs")
        (Path(rec["work_dir"]) / "logs").write_text("not a directory")
        return rec
    monkeypatch.setattr(TP, "make_rec", make)
    assert w.run() == 1
    assert 2 in next(x for x in w.record() if x["kind"] == "after")["rows"]
    w2 = World(tmp_path / "b", monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K)))
    monkeypatch.setattr(TP, "make_rec", lambda *a, **kw: None)  # the copy refused before training
    assert w2.run() == 1
    assert next(x for x in w2.record() if x["kind"] == "after")["rows"] == [1]


def test_d2_a_failed_run_ends_its_point_and_two_in_a_row_stop_the_job(tmp_path, monkeypatch, frozen_files):
    fails = {"muonw_95_524288": "failed", "muon1_95_524288": "complete", "muon1_95_131072": "failed",
             "muonw_95_131072": "failed"}
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (fails.get(pt.name, "complete"), loss(pt, K)))
    assert w.run() == 1
    ends = [(x["point"], x["state"]) for x in w.record() if x["kind"] == "point_end"]
    assert ends[0] == ("muonw_95_524288", "failed_wait") and ("muon1_95_131072", "failed_wait") in ends
    assert w.record()[-1]["reason"] == "job_stop" and "two runs in a row" in w.record()[-1]["why"]


def test_d2_a_diverged_run_is_retried_with_the_next_seed(tmp_path, monkeypatch, frozen_files):
    seen = []

    def scenario(env, pt, K):
        seen.append((pt.name, env["CMP_SEED"]))
        if pt.name == "muon1_95_131072" and env["CMP_SEED"] == "1":
            return ("diverged", "nan")
        return ("complete", loss(pt, K))
    w = run_world(tmp_path, monkeypatch, scenario=scenario)
    assert w.run() == 0
    mine = [r for r in w.runs() if r["point"] == "muon1_95_131072"]
    assert [(r["slot"], r["purpose"], r["seed"]) for r in mine[:2]] == [("F", "first", 1), ("F", "div_retry", 11)]
    assert mine[0]["K"] == mine[1]["K"] and mine[2]["seed"] == 12


# ----------------------------------------------------------------------------- D3

def test_d3_a_d4_of_the_pairs_other_job_stops_the_next_run_until_unstop(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    other = TP.make_rec(w.project, PL.Point("muonw", "975", 131072), 13000, 1, job="29000001", outcome="d4",
                        label="w2")
    code = w.run()
    assert code == 1 and w.runs() == [] and w.record()[-1]["reason"] == "group_stop"
    gs = next(x for x in w.record() if x["kind"] == "group_stop")
    assert gs["runs"][0]["run_id"] == other["run_id"] and gs["runs"][0]["kind"] == "D4"
    assert not any((w.plan_dir / "locks").iterdir())
    with open(w.plan_dir / "unstop.jsonl", "a") as f:
        f.write(json.dumps(dict(run_id=other["run_id"], reason="not an error", at="x", user="u")) + "\n")
    assert w.run(job="30000002") == 0
    assert w.runs("30000002")


def test_d3_the_other_pair_does_not_stop(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    TP.make_rec(w.project, PL.Point("muonh", "975", 131072), 13000, 1, job="29000001", outcome="d4", label="h2")
    assert w.run() == 0


# ----------------------------------------------------------------------------- D4

def test_d4_usr1_after_training_reaches_the_copy_and_nothing_starts_after(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        "complete", loss(pt, K)) if env["T12_RUN_SERIAL"] != "002" else ("complete", loss(pt, K), "stopped"))
    w.hold_waits = 0
    w.usr1_at = T_START + 3250 * 2 + 600
    assert w.run() == 0
    assert w.kills == [(424242, signal.SIGUSR1)]
    assert len(w.runs()) == 2 and w.record()[-1]["reason"] == "usr1"
    ends = [x for x in w.record() if x["kind"] == "point_end"]
    assert ends[-1]["state"] == "time" and any(x["kind"] == "signal" and x["signal"] == "usr1" for x in w.record())


def test_d4_usr1_before_training(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K), "none"))
    w.hold_waits = 0
    w.usr1_at = T_START + 3250 + 30
    real = TP.make_rec
    monkeypatch.setattr(TP, "make_rec", lambda *a, **kw: None if kw.get("outcome") == "none" else real(*a, **kw))
    assert w.run() == 0
    assert w.kills == [(424242, signal.SIGUSR1)] and w.record()[-1]["reason"] == "usr1"
    assert [x["state"] for x in w.record() if x["kind"] == "point_end"] == ["time"]


def test_d4_the_cutoff_stops_the_run_like_usr1(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K), "stopped"))
    w.clock = PL.CUTOFF.timestamp() - 3250 * 1.11 * 0.9987 * 1.2 - 10 - 3250  # the first run fits, by 10 s
    w.hold_waits = 0
    assert w.run() == 0
    assert w.kills == [(424242, signal.SIGUSR1)] and w.record()[-1]["reason"] == "cutoff"
    assert w.clock >= PL.CUTOFF.timestamp()
    assert any(x["kind"] == "signal" and x["signal"] == "cutoff" for x in w.record())


def test_d4_after_the_cutoff_nothing_starts(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    w.clock = PL.CUTOFF.timestamp() + 1
    assert w.run() == 0 and w.runs() == [] and w.record()[-1]["reason"] == "cutoff"


def test_d4_an_exception_waits_for_the_copy(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K), "complete"))
    w.hold_waits, w.raise_in_wait = 4, True
    code = w.run()
    assert code == 1 and w.driver.proc.waits >= 4 and w.driver.proc.held is None
    assert any(x["kind"] == "exception" for x in w.record())
    assert END_LINE.fullmatch(w.out[-1]) and "(RuntimeError)" in w.out[-1]


COPY_AFTER = """#!/bin/bash
trap 'echo usr1 >> "$MARK"; kill "$(cat "$CHILD")" 2> /dev/null; exit 0' USR1
sleep 60 &
echo $! > "$CHILD"
echo started >> "$MARK"
wait $!
"""
COPY_BEFORE = """#!/bin/bash
sleep 60 &
echo $! > "$CHILD"
echo started >> "$MARK"
wait $!
"""


@pytest.mark.parametrize("body,trapped", [(COPY_AFTER, True), (COPY_BEFORE, False)])
def test_d4_real_signals_reach_the_copys_bash_only(tmp_path, monkeypatch, body, trapped):
    script = tmp_path / "copy.sh"
    script.write_text(body)
    monkeypatch.setattr(D, "COPY", str(script))
    mark, child = tmp_path / "mark", tmp_path / "child"
    d = D.Driver(environ={})
    env = dict(os.environ, MARK=str(mark), CHILD=str(child))
    d.proc_running = True
    d.proc = d.start_copy(env, tmp_path / "copy.out")
    for _ in range(100):
        if child.exists() and mark.exists():
            break
        time.sleep(0.05)
    d.on_usr1(signal.SIGUSR1, None)
    code = d.proc.wait(timeout=20)
    pid = int(child.read_text())
    if trapped:
        assert code == 0 and "usr1" in mark.read_text()
    else:
        assert code == -signal.SIGUSR1
        # the copy's child was not signalled (not the process group): it is still there
        os.kill(pid, 0)
        os.kill(pid, signal.SIGTERM)
    assert d.usr1_at is not None


# ----------------------------------------------------------------------------- D5

def test_d5_resume_retries_a_failed_point_and_goes_on(tmp_path, monkeypatch, frozen_files):
    first = {"v": True}

    def scenario(env, pt, K):
        if pt.name == "muonw_95_524288" and env["T12_RUN_SERIAL"] == "001" and first["v"]:
            return ("failed", loss(pt, K))
        return ("complete", loss(pt, K))
    w = run_world(tmp_path, monkeypatch, scenario=scenario)
    w.usr1_at = T_START + 3250 * 3 + 1  # the job ends early (by its limit) after a few runs
    w.hold_waits = 1
    real = w.scenario

    def held(env, pt, K):
        o = real(env, pt, K)
        return o if env["T12_RUN_SERIAL"] != "003" else (o[0], o[1], "stopped")
    w.scenario = held
    w.hold_waits = 0
    assert w.run() == 0 and w.record()[-1]["reason"] == "usr1"
    first["v"] = False
    w.scenario = real
    w.usr1_at = None
    w.clock += 3600
    assert w.run(mode="resume", n=1, job="30000002") == 0
    rec2 = w.record("30000002")
    plan = next(x for x in rec2 if x["kind"] == "resume_plan")
    assert plan["points"][0]["step"]["purpose"] == "fail_retry"
    r1 = [r for r in w.runs("30000002") if r["point"] == "muonw_95_524288"]
    assert (r1[0]["purpose"], r1[0]["retry_of_job"], r1[0]["seed"], r1[0]["K"]) == ("fail_retry", "30000001", 1, 3250)
    assert w.envs[-len(w.runs("30000002"))]["RETRY_OF"] == "30000001"
    assert r1[0]["saves"] == list(PL.save_steps(3250))  # the first run's saves again
    # the point stopped by the limit is not run again
    stopped = [x["point"] for x in w.record() if x["kind"] == "point_end" and x["state"] == "time"]
    assert stopped and not any(r["point"] in stopped for r in w.runs("30000002"))
    assert w.record("30000002")[-1]["reason"] == "done"


@pytest.mark.parametrize("state,ledger,want", [
    ("TIMEOUT", "failed", "time"), ("TIMEOUT", None, "time"), ("TIMEOUT", "complete", "counted"),
    ("NODE_FAIL", None, "nolerger"), ("NODE_FAIL", "failed", "failed"), ("CANCELLED", "complete", "counted"),
    ("NODE_FAIL", "running_k", "job_stop")])
def test_d5_a_run_the_job_ended_in(tmp_path, monkeypatch, frozen_files, state, ledger, want):
    w = run_world(tmp_path, monkeypatch)
    pt = PL.Point("muonw", "95", 524288)
    w.plan_dir.mkdir(parents=True)
    run_id = CL.train_run_id(3, "q95", "muonw", 524288, 3250, 1, "30000001")
    before = dict(kind="before", serial=1, point=pt.name, slot="F", purpose="first", test="q95", K=3250, seed=1,
                  saves=list(PL.save_steps(3250)), lr_mult="1.0", retry_of_job=None, run_id=run_id)
    (w.plan_dir / "t12s33-w1_j30000001.jsonl").write_text(json.dumps(dict(kind="job_start")) + "\n"
                                                          + json.dumps(before) + "\n")
    if ledger == "running_k":
        rec = TP.make_rec(w.project, pt, 3250, 1, job="30000001", outcome="complete", status="running",
                          run_check_ok=None)
    elif ledger:
        TP.make_rec(w.project, pt, 3250, 1, job="30000001", outcome=ledger)
    w.states["30000001"] = state
    code = w.run(mode="resume", n=1, job="30000002")
    if want == "job_stop":
        assert code == 1 and w.record("30000002")[-1]["reason"] == "job_stop" and w.runs("30000002") == []
        return
    assert code == 0
    first = w.runs("30000002")
    if want == "time":
        assert all(r["point"] != pt.name for r in first)
    elif want == "nolerger":
        assert (first[0]["point"], first[0]["purpose"], first[0]["seed"], first[0]["K"], first[0]["retry_of_job"]) == \
            (pt.name, "first", 1, 3250, None)
    elif want == "failed":
        assert (first[0]["purpose"], first[0]["retry_of_job"]) == ("fail_retry", "30000001")
    else:  # counted: 3-2's seed 2 comes next
        assert (first[0]["point"], first[0]["slot"], first[0]["seed"]) == (pt.name, "S2", 2)


def test_d5_a_lock_of_a_queued_job_stops_and_a_stale_one_is_taken(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    lock = w.plan_dir / "locks" / "muonw_95_524288"
    lock.mkdir(parents=True)
    (lock / "owner").write_text(json.dumps(dict(job_id="29999999", job_name="t12s33-w1")))
    w.queue.add("29999999")
    assert w.run() == 1 and w.record()[-1]["reason"] == "job_stop" and lock.exists()
    w.queue.clear()
    assert w.run(mode="resume", n=1, job="30000002") == 0  # the name of the lock is the point's, w1 and w1r1 alike
    assert any(x["kind"] == "stale_lock" for x in w.record("30000002"))


def test_d5_the_seeds_go_on_from_the_ledgers(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    w.usr1_at = T_START + 3250 * 4 + 1
    w.scenario = lambda env, pt, K: ("complete", loss(pt, K)) if env["T12_RUN_SERIAL"] != "004" else (
        "complete", loss(pt, K), "stopped")
    w.hold_waits = 0
    assert w.run() == 0
    w.usr1_at = None
    w.scenario = lambda env, pt, K: ("complete", loss(pt, K))
    assert w.run(mode="resume", n=1, job="30000002") == 0
    used = {}
    for job in ("30000001", "30000002"):
        for r in w.runs(job):
            used.setdefault(r["point"], []).append(r["seed"])
    for p, seeds in used.items():
        assert len(seeds) == len(set(seeds)), (p, seeds)


# ----------------------------------------------------------------------------- D6

def test_d6_the_childs_environment(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        "diverged" if pt.name == "muon1_95_131072" and env["CMP_SEED"] == "1" else "complete", loss(pt, K)))
    extra = dict(DRY_RUN="1", CMP_MU="0.5", SWEEP_TRAIN_STEPS="9", PROBE_X="1", T12_K="7", T12S33_KIND="check",
                 RETRY_OF="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", CAP_MIN="1", KEEP_ME="yes")
    assert w.run(extra_env=extra) == 0
    base_keys = {"PATH", "PROJECT", "JOB_T0", "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_SUBMIT_DIR", "KEEP_ME"}
    for env, r in zip(w.envs, w.runs()):
        assert "DRY_RUN" not in env and "PYTHONPATH" not in env and env["KEEP_ME"] == "yes"
        assert env["T12_K"] == str(r["K"]) and env["CMP_SEED"] == str(r["seed"]) and env["T12S33_KIND"] == "job"
        assert ("RETRY_OF" in env) == bool(r["retry_of_job"]) and "CMP_MU" not in env  # beta 0.95
        assert ("T12_SAVE_STEPS" in env) == bool(r["saves"]) and env["CAP_MIN"] == "2880"
        assert env["CMP_LR_MULT"] == r["lr_mult"] and env["T12S33_DRIVER"] == "1"
        assert "SWEEP_TRAIN_STEPS" not in env and "PROBE_X" not in env and "CUBLAS_WORKSPACE_CONFIG" not in env
        assert set(env) - base_keys == {"T12_STAGE", "T12_TEST", "CMP_METHOD", "CMP_SETTING", "CMP_SEED",
                                        "CMP_RECORD_MATRIX", "T12_B", "T12_K", "CAP_MIN", "SUBMIT_COMMIT",
                                        "T12_RUN_SERIAL", "T12S33_KIND", "T12S33_JOB_NAME", "T12S33_DRIVER",
                                        "T12S33_JOB_LABEL", "T12S33_RESUME_N", "T12S33_POINT", "T12S33_PURPOSE",
                                        "T12S33_LR_TABLE_COMMIT", "T12S33_LR_TABLE_SHA256", "T12S33_SB_TABLE_SHA256",
                                        "T12S33_PLAN_LOG", "T12S33_PLAN_LINE", "CMP_LR_MULT"} \
            | ({"T12_SAVE_STEPS"} if r["saves"] else set())


def test_d6_beta_0975_gets_cmp_mu(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    assert w.run(label="w2") == 0
    for env, r in zip(w.envs, w.runs()):
        assert env["CMP_MU"] == {"975": "0.975", "929": "0.929"}[PL.point_of(r["point"]).beta]


# ----------------------------------------------------------------------------- D7

def test_d7_nothing_of_a_value_goes_out(tmp_path, monkeypatch, frozen_files, capsys):
    markers = {}

    def scenario(env, pt, K):
        markers[pt.name] = loss(pt, K)
        return (("diverged", "nan") if env["CMP_SEED"] == "1" and pt.batch == 262144 and pt.method == "muon1"
                else ("complete", loss(pt, K)))  # muon1: not U9's exception
    w = run_world(tmp_path, monkeypatch, scenario=scenario)
    assert w.run() == 0
    cap = capsys.readouterr()
    no_values(w, cap.out, cap.err)
    assert len(w.out) == 2 and START_LINE.fullmatch(w.out[0]) and END_LINE.fullmatch(w.out[1])
    for bad in ("3250", *markers.values()):
        assert bad not in "\n".join(w.out + [cap.out, cap.err])
    # a config error, the exception, the resume: two lines at most, none of the values
    w.matcher = (1, "食い違い muonw β0.95 131072（1/4×）：表のm 1、selectのm 2.0")
    assert w.run(job="30000009") == 2 and len(w.out) == 1 and w.out[0] == "end: reason config (ConfigError)"
    cap = capsys.readouterr()
    no_values(w, cap.out, cap.err)


# ----------------------------------------------------------------------------- D8

def test_d8_a_waiting_point_goes_to_the_end(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, waiting=("muonw_95_131072",))
    assert w.run() == 0
    ends = [(x["point"], x["state"]) for x in w.record() if x["kind"] == "point_end"]
    assert ends[-1] == ("muonw_95_131072", "check_pending")
    assert "muonw_95_131072" not in {r["point"] for r in w.runs()}
    # read again at the end: done now, it runs last
    w2 = World(tmp_path / "b", monkeypatch, waiting=("muonw_95_131072",))
    done = json.loads(w2.files[PL.LR_TABLE])
    for e in done["entries"]:
        e["check_status"] = "done" if e["check_status"] == "waiting" else e["check_status"]
    calls = {"n": 0}
    real = FakeDriver.git_show

    def show(self, commit, path):
        if path == PL.LR_TABLE:
            calls["n"] += 1
            if calls["n"] > 1:
                return json.dumps(done).encode()
        return real(self, commit, path)
    monkeypatch.setattr(FakeDriver, "git_show", show)
    assert w2.run() == 0
    assert [r["point"] for r in w2.runs()][-1] == "muonw_95_131072" and calls["n"] == 2


# ----------------------------------------------------------------------------- D9

def test_d9_the_caches_of_counted_and_diverged_runs_only(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("diverged", "nan") if pt.name == "muon1_95_131072" and env["CMP_SEED"] == "1" else ("complete", loss(pt, K))))
    assert w.run() == 0
    for r in w.runs():
        led = json.loads((w.ledger_dir / f"{r['run_id']}.json").read_text())
        gone = [not Path(p).exists() for p in led["cache_dirs"].values()]
        assert gone == [True, True], r["point"]
        assert led["cache_dirs"]["inductor"].endswith("/run/inductor_cache")  # the ledger still names them
    after = [x for x in w.record() if x["kind"] == "after"]
    assert all(x["caches"] == "removed" for x in after)


def test_d9_u9s_divergence_and_caches_outside_the_run_are_kept(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("diverged", "nan") if pt.name == "muonw_95_524288" else ("complete", loss(pt, K))))
    assert w.run() == 1  # U9: the pair stops before the next run
    first = w.runs()[0]
    led = json.loads((w.ledger_dir / f"{first['run_id']}.json").read_text())
    assert all(Path(p).exists() for p in led["cache_dirs"].values())
    assert w.record()[-1]["reason"] == "group_stop"
    d = D.Driver(environ={})
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    rec = dict(work_dir=str(tmp_path / "run"), cache_dirs=dict(inductor=str(outside / "a"), triton=str(outside / "b")))
    (outside / "a").mkdir()
    assert d.remove_caches(rec).startswith("kept") and (outside / "a").exists()


# ----------------------------------------------------------------------------- the check job (sec. 12)

def check_world(tmp_path, monkeypatch, wandb_name=None):
    w = World(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("complete", loss(pt, K)) if env["T12_RUN_SERIAL"] == "001" else ("complete", loss(pt, K), "stopped")))
    w.kind, w.hold_waits = "check", 0
    w.usr1_at = T_START + 50 * 0.1 + 300 * 0.1 + 120
    w.over = {"001": dict(wandb_status="ok")}
    w.wandb = wandb_name or (lambda rid: "t12s33-check-j30000001-r001")
    (tmp_path / "repo" / "logs").mkdir(parents=True)
    w.outer = tmp_path / "repo" / "logs" / "t12s33-check-30000001.out"
    w.outer.write_text("t12s33 job: the 27 files of revision 7 (7): unchanged since c3e6025\n"
                       "t12s33 job: checks passed: mode check, label check, resume 0, HEAD = SUBMIT_COMMIT\n")
    real = FakeDriver.start_copy

    def start_copy(self, env, out_path):
        proc = real(self, env, out_path)
        if env.get("T12_SAVE_STEPS"):  # the saves the run writes (track3_sweep_common: step%06d.pt)
            rid = CL.train_run_id(3, "chk", env["CMP_METHOD"], int(env["T12_B"]), int(env["T12_K"]),
                                  int(env["CMP_SEED"]), env["SLURM_JOB_ID"])
            d = w.project / "checkpoints" / rid
            d.mkdir(parents=True)
            for s in env["T12_SAVE_STEPS"].split(","):
                (d / f"step{int(s):06d}.pt").write_bytes(b"x")
        return proc
    monkeypatch.setattr(FakeDriver, "start_copy", start_copy)
    return w


def test_check_job_passes(tmp_path, monkeypatch, frozen_files):
    w = check_world(tmp_path, monkeypatch)
    assert w.run(mode="check", label="check") == 0, w.out
    assert w.out[1] == "CHECK PASSED (other lines of the outer output: 0)" and w.record()[-1]["reason"] == "usr1"
    runs = w.runs()
    assert [(r["point"], r["K"], r["seed"], r["saves"], r["lr_mult"], r["test"]) for r in runs] == [
        ("muonw_95_524288", 50, 1, [25, 50], "1.0", "chk"), ("muonh_95_524288", 300, 1, [], None, "chk")]
    assert w.envs[0]["CAP_MIN"] == "60" and "CMP_LR_MULT" not in w.envs[1]
    assert (w.project / "ledger" / "runs_t12s33_check").is_dir() and not (w.project / "ledger" / "runs_t12s33").exists()


@pytest.mark.parametrize("change,item", [
    ("name", "run 1 W&B display name"), ("outer", "the outer output holds what it must not"),
    ("save", "run 1 save 2"), ("memory", "the GPU memory before run 2 below 1 GiB")])
def test_check_job_items(tmp_path, monkeypatch, frozen_files, change, item):
    w = check_world(tmp_path, monkeypatch, wandb_name=(lambda rid: rid) if change == "name" else None)
    if change == "outer":
        with open(w.outer, "a") as f:
            f.write("t12s33 job: step:300/300\n")
    if change == "save":
        real = FakeDriver.start_copy

        def start_copy(self, env, out_path):
            proc = real(self, env, out_path)
            for p in (w.project / "checkpoints").glob("*/step000050.pt"):
                p.unlink()
            return proc
        monkeypatch.setattr(FakeDriver, "start_copy", start_copy)
    if change == "memory":
        monkeypatch.setattr(FakeDriver, "gpu_used", lambda self: 2048)
    assert w.run(mode="check", label="check") == 1
    assert w.out[1].startswith("CHECK FAILED: ") and item in w.out[1]
    for bad in D.OUTER_BAD:
        assert bad not in w.out[1]


# ----------------------------------------------------------------------------- spec 14-6 revision 2 (sec. 20)

def unstop_record(w, run_id, kind):
    with open(w.plan_dir / "unstop.jsonl", "a") as f:
        f.write(json.dumps(dict(run_id=run_id, kind=kind, reason="not an error", at="x", user="u")) + "\n")


def test_20_1_1_the_check_jobs_seeds_follow_the_runs_already_there(tmp_path, monkeypatch, frozen_files):
    w = check_world(tmp_path, monkeypatch)
    for i, (method, K) in enumerate((("muonw", 50), ("muonw", 50), ("muonh", 300))):
        TP.make_rec(w.project, PL.Point(method, "95", 524288), K, i + 1, job=f"2999999{i}", kind="check",
                    outcome="failed", saves=())
    w.wandb = lambda rid: "t12s33-check-j30000001-r001"
    assert w.run(mode="check", label="check") == 0, w.out
    assert [(r["point"], r["seed"]) for r in w.runs()] == [("muonw_95_524288", 3), ("muonh_95_524288", 2)]
    assert [e["CMP_SEED"] for e in w.envs] == ["3", "2"]


def test_20_1_2_a_stopped_run_waits_for_unstop_then_its_slot_runs_again(tmp_path, monkeypatch, frozen_files, capsys):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("tree", loss(pt, K)) if env["SLURM_JOB_ID"] == "30000001" and env["T12_RUN_SERIAL"] == "001"
        else ("complete", loss(pt, K))))
    assert w.run() == 1 and w.record()[-1]["reason"] == "job_stop"
    first = w.runs()[0]
    # no unstop: the resume does not start, and resume-summary says the point waits for it
    assert w.run(mode="resume", n=1, job="30000002") == 1
    plan = next(x for x in w.record("30000002") if x["kind"] == "resume_plan")
    assert plan["blocks"] and w.runs("30000002") == []
    kinds = D.summary_kinds(w.driver.resume_plan())
    assert kinds[0] == "止めで終えた・解除待ち" and set(kinds[1:]) == {"そのほか（続き・済み）"}  # sec. 21-3
    no_values(w, capsys.readouterr().out)
    # after unstop: the same slot, K and saves, the next seed, purpose stop_retry; the released run is not counted
    unstop_record(w, first["run_id"], "tree_changed")
    assert w.run(mode="resume", n=2, job="30000003") == 0
    again = w.runs("30000003")[0]
    assert (again["slot"], again["purpose"], again["K"], again["seed"], again["saves"]) == (
        "F", "stop_retry", first["K"], 11, first["saves"])
    led = json.loads((w.ledger_dir / f"{again['run_id']}.json").read_text())
    assert led["t12s33"]["purpose"] == "stop_retry"
    nxt = [r for r in w.runs("30000003") if r["point"] == first["point"]]
    assert [(r["slot"], r["seed"]) for r in nxt[:3]] == [("F", 11), ("S2", 2), ("S3", 3)]


def test_20_1_2_a_d4_run_waits_on_the_pair_and_is_retried_after_unstop(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("d4", loss(pt, K)) if pt.name == "muon1_95_131072" and env["CMP_SEED"] == "1" else ("complete", loss(pt, K))))
    assert w.run() == 1 and w.record()[-1]["reason"] == "group_stop"
    ends = {x["point"]: x["state"] for x in w.record() if x["kind"] == "point_end"}
    assert ends["muon1_95_131072"] == "stopped_wait"
    d4 = next(r for r in w.runs() if r["point"] == "muon1_95_131072")
    unstop_record(w, d4["run_id"], "D4")
    w.usr1_at = None
    assert w.run(mode="resume", n=1, job="30000002") == 0
    again = [r for r in w.runs("30000002") if r["point"] == "muon1_95_131072"][0]
    assert (again["slot"], again["purpose"], again["K"], again["seed"]) == ("F", "stop_retry", d4["K"], 11)


def test_20_2_a_running_run_after_usr1_is_time_in_the_job_and_in_the_resume(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("complete", loss(pt, K)) if env["T12_RUN_SERIAL"] != "002" else ("complete", loss(pt, K), "failed")))
    w.hold_waits, w.usr1_at = 0, T_START + 3250 * 0.2 + 300
    assert w.run() == 0 and w.record()[-1]["reason"] == "usr1"
    ends = [x for x in w.record() if x["kind"] == "point_end"]
    assert ends[-1]["state"] == "time" and ends[-1]["point"] == "muonw_95_524288"
    # rebuild: in a record with a signal line, a run that ended after it short of step K is "時間", one before it not
    w2 = run_world(tmp_path / "b", monkeypatch)
    w2.plan_dir.mkdir(parents=True)
    a, b = PL.Point("muonw", "95", 524288), PL.Point("muon1", "95", 524288)
    lines = [dict(kind="job_start")]
    for serial, pt in ((1, a), (2, b)):
        TP.make_rec(w2.project, pt, 3250, 1, job="30000001", serial=serial, outcome="failed")
        rid = CL.train_run_id(3, "q95", pt.method, 524288, 3250, 1, "30000001")
        before = dict(kind="before", serial=serial, point=pt.name, slot="F", purpose="first", test="q95", K=3250,
                      seed=1, saves=list(PL.save_steps(3250)), lr_mult="1.0", retry_of_job=None, run_id=rid)
        lines.append(before)
        if serial == 2:
            lines.append(dict(kind="signal", signal="usr1", at=1))
        lines.append(dict(kind="after", serial=serial, run_id=rid, rows=[8]))
    (w2.plan_dir / "t12s33-w1_j30000001.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    w2.run(mode="resume", n=1, job="30000002")
    plan = {p["point"]: p["step"] for p in next(x for x in w2.record("30000002") if x["kind"] == "resume_plan")["points"]}
    assert plan[a.name]["purpose"] == "fail_retry"  # ended before the USR1: failed, retried
    assert plan[b.name]["kind"] == "end" and plan[b.name]["state"] == "time"  # after it: "時間"


def test_20_2_k3_a_usr1_while_the_copy_starts_reaches_it(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K), "stopped"))
    w.hold_waits = 0
    real = FakeDriver.start_copy

    def start_copy(self, env, out_path):
        proc = real(self, env, out_path)
        self.on_usr1(signal.SIGUSR1, None)  # self.proc is not the new copy yet
        return proc
    monkeypatch.setattr(FakeDriver, "start_copy", start_copy)
    assert w.run() == 0 and w.record()[-1]["reason"] == "usr1"
    assert w.kills == [(424242, signal.SIGUSR1)] and w.driver.proc is None


def test_20_2_k5_the_cutoff_comes_before_a_stop_of_the_job(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", loss(pt, K), "tree"))
    w.clock = PL.CUTOFF.timestamp() - 3250 * 1.11 * 0.9987 * 1.2 - 10 - 325
    w.hold_waits = 0
    assert w.run() == 0
    assert w.record()[-1]["reason"] == "cutoff" and 5 in next(x for x in w.record() if x["kind"] == "after")["rows"]


def test_20_2_k4_a_retry_of_3_2s_slot_that_does_not_fit_is_skipped(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("failed", loss(pt, K)) if env["T12_RUN_SERIAL"] == "002" else ("complete", loss(pt, K))))
    w.usr1_at = None
    assert w.run() == 0
    w.clock = PL.CUTOFF.timestamp() - 3250 * 1.11 * 0.9987 * 1.2 + 60  # nothing of 1x fits any more
    assert w.run(mode="resume", n=1, job="30000002") == 0
    rec = [x for x in w.record("30000002") if x.get("point") == "muonw_95_524288"]
    skips = [(x["slot"], x["purpose"]) for x in rec if x["kind"] == "skip"]
    assert skips == [("S2", "fail_retry"), ("S3", "s32")]
    assert [x["state"] for x in rec if x["kind"] == "point_end"] == ["time"]


def test_20_2_d7_the_texts_of_stops_exceptions_and_the_submit_commands(tmp_path, monkeypatch, frozen_files, capsys):
    for scenario, code in ((lambda env, pt, K: ("tree", loss(pt, K)), 1),
                           (lambda env, pt, K: ("d4", loss(pt, K)) if pt.batch == 131072 else ("complete", loss(pt, K)),
                            1)):
        w = World(tmp_path / str(code) / str(len(capsys.readouterr().out)), monkeypatch, scenario=scenario)
        assert w.run() == code
        no_values(w, capsys.readouterr().out)
        assert w.run(mode="resume", n=1, job="30000002") == 1
        no_values(w, capsys.readouterr().out)
    rid = "exp03-step6-muoncmp-s3_q95_muonw_B524288_K3250_s1_j30000001"
    for exc in (D.End("job_stop", f"{rid}: classes [5]"), RuntimeError(f"{rid} at step:3250/3250 val_loss:3.27800")):
        def boom(*a, **kw):
            raise exc
        monkeypatch.setattr(D, "plan_driver", boom)
        for argv in (["dry-env", "--mode", "all", "--label", "w1"], ["resume-summary", "--label", "w1"]):
            assert D.main(argv) == 1
            cap = capsys.readouterr()
            assert "exp03-step6" not in cap.err + cap.out and "3250" not in cap.err and "val_loss" not in cap.err


def test_20_2_k1_k2_the_handler_comes_before_the_imports_and_a_failed_import_ends_in_config(tmp_path):
    d = tmp_path / "scripts"
    d.mkdir()
    import shutil
    shutil.copy(REPO / "scripts" / "track3_cmp_t12s33_driver.py", d / "track3_cmp_t12s33_driver.py")
    mark = tmp_path / "mark"
    (d / "track3_cmp_t12s33_plan.py").write_text(
        "import os, signal\n"
        f"open({str(mark)!r}, 'w').write(str(signal.getsignal(signal.SIGUSR1) not in (signal.SIG_DFL, None)))\n"
        "raise ImportError('no numpy here')\n")
    res = subprocess.run([sys.executable, str(d / "track3_cmp_t12s33_driver.py")], capture_output=True, text=True,
                         env={"PATH": os.environ["PATH"]}, timeout=60)
    assert res.returncode == 2 and res.stdout == "t12s33 driver: end: reason config (ConfigError)\n", res
    assert res.stderr == "" and mark.read_text() == "True"


@pytest.mark.parametrize("line,passes", [
    ("slurmstepd: info: Anvil prolog done", True), ("t12s33 job: env CMP_SEED=1 here", False),
    ("anvil: K300 in a message", False), ("t12s33 driver: a second driver line", False)])
def test_20_2_k9_the_outer_output(tmp_path, monkeypatch, frozen_files, line, passes):
    w = check_world(tmp_path, monkeypatch)
    with open(w.outer, "a") as f:
        f.write(line + "\n")
    code = w.run(mode="check", label="check")
    if passes:
        assert code == 0 and w.out[1] == f"CHECK PASSED (other lines of the outer output: 1 | {line})"
    else:
        assert code == 1 and w.out[1].startswith("CHECK FAILED: ")


# ----------------------------------------------------------------------------- spec 14-6 revision 3 (sec. 21)

@pytest.mark.parametrize("where", ["earlier_check_job", "run_1"])
def test_21_mf1_the_check_job_does_not_read_the_stops_of_a_pair(tmp_path, monkeypatch, frozen_files, where):
    """A D4 of an earlier check job's run, or of the check job's own first run, in runs_t12s33_check does not stop it
    (sec. 21-2, MF1); the production job is stopped by such a run in runs_t12s33 (the next test)."""
    w = check_world(tmp_path, monkeypatch)
    pt = PL.Point("muonw", "95", 524288)
    if where == "earlier_check_job":
        TP.make_rec(w.project, pt, 50, 1, job="29999990", kind="check", outcome="d4", saves=())
        assert PL.group_stops(w.ledger_dir, "w", set())  # the pair would be stopped if it were read
    else:
        real = w.scenario
        w.scenario = lambda env, p, K: ("d4", loss(p, K)) if env["T12_RUN_SERIAL"] == "001" else real(env, p, K)
    code = w.run(mode="check", label="check")
    assert len(w.runs()) == 2 and "group_stop" not in [x["kind"] for x in w.record()]
    assert "ended early" not in w.out[1] and w.record()[-1]["reason"] == "usr1"
    if where == "earlier_check_job":
        assert code == 0 and w.out[1] == "CHECK PASSED (other lines of the outer output: 0)", w.out
        assert [r["seed"] for r in w.runs()] == [2, 1]
    else:
        assert code == 1 and w.out[1].startswith("CHECK FAILED: ") and "run 1 run_check_ok" in w.out[1]


def test_21_mf1_a_production_job_still_reads_the_stops_of_its_pair(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    TP.make_rec(w.project, PL.Point("muonw", "95", 524288), 3250, 1, job="29999990", outcome="d4", label="w1")
    assert w.run() == 1 and w.runs() == [] and w.record()[-1]["reason"] == "group_stop"


@pytest.mark.parametrize("where", ["final_check", "wait"])
def test_21_sf1_an_exception_in_the_check_job_is_check_failed(tmp_path, monkeypatch, frozen_files, where):
    w = check_world(tmp_path, monkeypatch)
    if where == "final_check":
        def boom(self, runs):
            raise RuntimeError("inside the final check")
        monkeypatch.setattr(FakeDriver, "final_check", boom)
    else:
        w.raise_in_wait = True  # in the second run's wait; the copy is waited for
    assert w.run(mode="check", label="check") == 1
    assert w.out[1].startswith("CHECK FAILED: ") and "例外：RuntimeError" in w.out[1] and "PASSED" not in w.out[1]
    assert END_LINE.fullmatch(w.out[-1]) and "(RuntimeError)" in w.out[-1]
    assert any(x["kind"] == "exception" for x in w.record())


def test_21_sf1_the_check_passes_only_if_it_ended_by_the_usr1(tmp_path, monkeypatch, frozen_files):
    w = check_world(tmp_path, monkeypatch)
    w.usr1_at, w.hold_waits = None, 3  # no USR1: the second run ends by itself, stopped
    assert w.run(mode="check", label="check") == 1
    assert w.out[1].startswith("CHECK FAILED: ") and "the end reason done, not usr1" in w.out[1]
    assert w.record()[-1]["reason"] == "done"


def test_21_k6_unstop_records_read_again_once(tmp_path, monkeypatch):
    path = tmp_path / "unstop.jsonl"
    path.write_text('{"run_id": "a"}\n{"run_id": "b"')  # the tool is writing the second line
    slept = []

    def done_writing(s):
        slept.append(s)
        path.write_text('{"run_id": "a"}\n{"run_id": "b"}\n')
    assert PL.read_unstop(path, sleep=done_writing) == {"a", "b"} and slept == [5]
    for bad, exc in (('{"run_id": "a"}\n{"run_id": "b"', ValueError), ("{}\n", KeyError), ("[1]\n", TypeError)):
        path.write_text(bad)
        with pytest.raises(exc):
            PL.read_unstop(path, sleep=slept.append)
    assert slept == [5, 5, 5, 5]


def test_21_k6_unreadable_unstop_records_stop_the_job(tmp_path, monkeypatch, frozen_files, capsys):
    w = run_world(tmp_path, monkeypatch)
    w.plan_dir.mkdir(parents=True)
    (w.plan_dir / "unstop.jsonl").write_text('{"run_id": "exp03-step6-muoncmp-s3_q95_muonw_B524288_K3250')
    monkeypatch.setattr(PL, "REREAD_S", 0)
    assert w.run() == 1 and w.runs() == []
    end = w.record()[-1]
    assert end["reason"] == "job_stop" and end["why"] == "the unstop records cannot be read: JSONDecodeError"
    assert w.out[-1] == "end: reason job_stop, runs finished 0, divergence no, pair stop yes"
    no_values(w, capsys.readouterr().out)


def signals(rec):
    return [(i, x["signal"]) for i, x in enumerate(rec) if x["kind"] == "signal"]


def test_21_k7_a_usr1_between_runs_gets_one_signal_line(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    calls = {"n": 0}
    real = FakeDriver.used_seeds

    def used_seeds(self, pt):
        calls["n"] += 1
        if calls["n"] == 2:  # after the first run's after line, before the second run: no copy is running
            self.on_usr1(signal.SIGUSR1, None)
        return real(self, pt)
    monkeypatch.setattr(FakeDriver, "used_seeds", used_seeds)
    assert w.run() == 0 and w.record()[-1]["reason"] == "usr1" and w.kills == []
    rec = w.record()
    after = next(i for i, x in enumerate(rec) if x["kind"] == "after")
    assert signals(rec) == [(after + 1, "usr1")] and len(w.runs()) == 1
    # rebuild reads as before: the first run ended before the signal line, counted; the resume goes on with 3-2
    w.clock += 3600
    assert w.run(mode="resume", n=1, job="30000002") == 0
    assert (w.runs("30000002")[0]["point"], w.runs("30000002")[0]["slot"]) == ("muonw_95_524288", "S2")


def test_21_k7_the_cutoff_between_runs_gets_one_signal_line(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch)
    w.clock = PL.CUTOFF.timestamp() - 3250 * 1.11 * 0.9987 * 1.2 - 1000  # the first run fits
    real = FakeDriver.remove_caches

    def remove_caches(self, rec):
        w.clock = PL.CUTOFF.timestamp() + 1  # the cutoff passes after the copy ended
        return real(self, rec)
    monkeypatch.setattr(FakeDriver, "remove_caches", remove_caches)
    assert w.run() == 0 and w.record()[-1]["reason"] == "cutoff" and w.kills == []
    rec = w.record()
    after = next(i for i, x in enumerate(rec) if x["kind"] == "after")
    assert signals(rec) == [(after + 1, "cutoff")]


def test_21_k7_a_usr1_in_a_run_gets_one_signal_line_before_its_after_line(tmp_path, monkeypatch, frozen_files):
    w = run_world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        "complete", loss(pt, K)) if env["T12_RUN_SERIAL"] != "002" else ("complete", loss(pt, K), "stopped"))
    w.hold_waits, w.usr1_at = 0, T_START + 3250 * 2 + 600
    assert w.run() == 0
    rec = w.record()
    after2 = next(i for i, x in enumerate(rec) if x["kind"] == "after" and x["serial"] == 2)
    assert signals(rec) == [(after2 - 1, "usr1")]  # once, though the job's end looks at it again


@pytest.mark.parametrize("stdout,code,want", [
    ("wandb: WARNING a newer version\nt12s33-check-j1-r001\n\n", 0, "t12s33-check-j1-r001"),
    ("t12s33-check-j1-r001\n", 0, "t12s33-check-j1-r001"), ("\n \n", 0, "unreadable: no output"),
    ("t12s33-check-j1-r001\n", 1, "unreadable: exit 1")])
def test_21_k8_the_wandb_name_is_the_last_line_of_the_childs_stdout(monkeypatch, stdout, code, want):
    seen = []

    def run(argv, **kw):
        seen.append(kw)
        return subprocess.CompletedProcess(argv, code, stdout=stdout, stderr="wandb: a line on stderr\n")
    monkeypatch.setattr(D.subprocess, "run", run)
    assert D.Driver(environ={}).wandb_name("rid") == want
    assert seen[0]["capture_output"] is True


FIVE_KINDS = ("落ちたrunの走らせ直し", "止めで終えた・解除待ち", "未完了", "確かめ未了", "そのほか（続き・済み）")


def test_21_3_the_five_kinds_of_resume_summary():
    pt = PL.Point("muonw", "95", 524288)
    other = "そのほか（続き・済み）"
    # the rest: a point that goes on (in the K rule or not yet), one that decide, the time rule or divergences ended
    plan = [(pt, s, None) for s in PL.P.FINAL + ("cannot_plan", "time", "diverged_out")]
    plan += [(pt, None, D.Step("end", state=s)) for s in PL.P.FINAL + ("cannot_plan", "time", "diverged_out")]
    plan += [(pt, None, D.Step("run", slot, purpose, 3250, seed)) for slot, purpose, seed in (
        ("F", "first", 1), ("S2", "s32", 2), ("K1", "krule", 11), ("K1", "div_retry", 12), ("F", "stop_retry", 11))]
    assert D.summary_kinds(plan) == [other] * len(plan)
    others = [(pt, None, D.Step("run", "F", "fail_retry", 3250, 1, "30000001")),
              (pt, None, D.Step("pause", state="stopped_wait")), (pt, "incomplete", None),
              (pt, "check_pending", None)]
    assert D.summary_kinds(others) == ["落ちたrunの走らせ直し", "止めで終えた・解除待ち", "未完了", "確かめ未了"]
    assert set(D.summary_kinds(plan + others)) == set(FIVE_KINDS)


def test_21_3_resume_summary_does_not_tell_how_a_point_ended(tmp_path, monkeypatch, frozen_files, capsys):
    """Points that decide ended, one that divergences ended (the seeds used up), one the time ended and points not
    started show one kind; the printed summary holds no value, no decide state and no other kind (D7)."""
    order = PL.point_order("w1")

    def scenario(env, pt, K):
        return ("diverged", "nan") if pt == order[2] else ("complete", loss(pt, K))  # muon1: not U9's exception
    full = run_world(tmp_path / "a", monkeypatch, scenario=scenario)
    assert full.run() == 0
    n = next(r["serial"] for r in full.runs() if r["point"] == order[3].name)  # the first run of the fourth point
    w = run_world(tmp_path / "b", monkeypatch, scenario=lambda env, pt, K: (
        ("complete", loss(pt, K), "failed") if env["T12_RUN_SERIAL"] == f"{n:03d}" else scenario(env, pt, K)))
    w.hold_waits, w.usr1_at = 0, T_START
    assert w.run() == 0 and w.record()[-1]["reason"] == "usr1"
    ends = {x["point"]: x["state"] for x in w.record() if x["kind"] == "point_end"}
    assert ends[order[0].name] in PL.P.FINAL and ends[order[1].name] in PL.P.FINAL
    assert ends[order[2].name] == "diverged_out" and ends[order[3].name] == "time"
    env = dict(PATH=os.environ["PATH"], PROJECT=str(w.project), T12S33_MODE="resume", T12S33_LABEL="w1",
               T12S33_RESUME_N="1", SUBMIT_COMMIT=TP.C40, JOB_T0=str(int(w.clock)), SLURM_JOB_ID="30000002",
               SLURM_JOB_NAME="t12s33-w1r1", SLURM_SUBMIT_DIR=str(w.tmp / "repo"))
    d = FakeDriver(w, env)
    d.setup()
    other = "そのほか（続き・済み）"
    assert D.summary_kinds(d.resume_plan()) == [other] * 10
    monkeypatch.setattr(D, "plan_driver", lambda mode, label, resume_n: d)
    capsys.readouterr()
    assert D.main(["resume-summary", "--label", "w1"]) == 0
    cap = capsys.readouterr()
    assert cap.out.splitlines() == [f"{i} {other}" for i in range(1, 11)]
    no_values(w, cap.out, cap.err)
    assert all(line.split(" ", 1)[1] in FIVE_KINDS for line in cap.out.splitlines())
    for word in PL.P.FINAL + ("時間", "発散", "Kの規則"):
        assert word not in cap.out.replace(other, ""), word
