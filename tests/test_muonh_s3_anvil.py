"""Spec 11-4c sec. 10 (exp03 stream M stage 3 on Anvil), items 6, 7 and 9 for the submit (todo9_s3_anvil_submit.sh and
track3_muonh_s3_plan.py decide, record, job-file) and the job (todo9_s3_anvil.sbatch, track3_muonh_s3_ledger.py's
run-* routes): the refusals 1-8, R1's (0)-(iv), the SU and the balance, the record's lines, the job files, the job's
DRY_RUN and a job run end to end with stand-ins whose run directory and ledger the 11-4b recheck reads, and the leaks.
Anvil's commands (squeue, sacct, scontrol, mybalance, sbatch) are stand-ins that print outputs of the shapes Anvil gave
(the request of 2026-11-18); nothing runs on a GPU and no real data is read. git is only read."""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))
import test_muonh_s3_plan as T  # noqa: E402
import test_sweep37 as T37  # noqa: E402
import test_todo9_time as T9T  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s2_ledger as S2  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_calib as CAL  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402
import track3_sweep_check as SC  # noqa: E402

EXP = REPO / "experiments" / "exp03_track3_baseline"
SBATCH, SUBMIT = "todo9_s3_anvil.sbatch", "todo9_s3_anvil_submit.sh"
HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
# The shapes Anvil gave (the request, 2026-11-18): mybalance at 00:41 EST, AccrueTime of 2026-11-10, a sacct line
MYBALANCE = """
Allocation     Type    SU Limit    SU Usage   SU Usage  SU Balance
Account                           (account)     (user)
=============  ====  ==========  ========== ==========  ==========
cis261753-ai     AI       895.0        24.6       24.6       870.4

"""
ACCRUE_SET, ACCRUE_UNKNOWN = "AccrueTime=2026-11-10T23:11:46", "AccrueTime=Unknown"
TRES = "cpu=12,mem=240000M,node=1,billing=1,gres/gpu=1"


def scontrol_job(job, name, accrue):
    return (f"JobId={job} JobName={name}\n   UserId=u(1) GroupId=g(1) MCS_label=N/A\n   Priority=1 Nice=0 Account="
            f"cis261753-ai QOS=ai\n   JobState=PENDING Reason=Priority Dependency=(null)\n   SubmitTime=2026-11-10T"
            f"23:11:46 EligibleTime=2026-11-10T23:11:46\n   {accrue}\n   StartTime=Unknown EndTime=Unknown\n")


def gpu_line(job, name, tres=TRES):
    return f"{job:<20}{name:<80}{tres:<300}".rstrip() + "\n"


class Slurm:
    """The outputs of one reading of the queue: R1's jobs (t12s33-*), stream M's, the others'."""

    def __init__(self):
        self.t12 = {x: dict(job=1000 + i, state="COMPLETED", start="2026-11-17T01:00:00", accrue=None)
                    for i, x in enumerate(P.T12_FIRST + P.T12_SECOND)}
        self.others = []  # (job, name, state, gpus)
        self.s3 = []  # (job, name, state, limit, elapsed, gpus)
        self.balance = MYBALANCE

    def pending_t12(self, *labels, accrue=ACCRUE_SET):
        for x in labels:
            self.t12[x].update(state="PENDING", start="Unknown", accrue=accrue)

    def texts(self):
        r1 = "".join(f"{v['job']}|t12s33-{k}|{v['state']}|{v['start']}\n" for k, v in self.t12.items())
        pending, accrue, gpus, queue, limits, su = "", "", "", "", "", ""
        for k, v in self.t12.items():
            if v["state"] == "PENDING":
                pending += f"{v['job']} t12s33-{k}\n"
                accrue += f"### {v['job']}\n" + scontrol_job(v["job"], f"t12s33-{k}", v["accrue"])
                gpus += gpu_line(v["job"], f"t12s33-{k}")
                queue += f"{v['job']} t12s33-{k} PENDING\n"
        for job, name, state, n in self.others:
            gpus += gpu_line(job, name, TRES.replace("gres/gpu=1", f"gres/gpu={n}"))
            queue += f"{job} {name} {state}\n"
            if state == "PENDING":
                pending += f"{job} {name}\n"
                accrue += f"### {job}\n" + scontrol_job(job, name, ACCRUE_SET)
        for job, name, state, limit, elapsed, n in self.s3:
            # sacct lists every job since -S, running and waiting ones too (a waiting one: Elapsed 0, no AllocTRES)
            alloc = "" if n == 0 or state == "PENDING" else TRES.replace("gres/gpu=1", f"gres/gpu={n}")
            su += f"{job}|{name}|{state}|{elapsed or '00:00:00'}|{alloc}\n"
            if state in ("PENDING", "RUNNING"):
                queue += f"{job} {name} {state}\n"
                limits += f"{job} {name} {limit}\n"
                gpus += gpu_line(job, name, TRES.replace("gres/gpu=1", f"gres/gpu={n}"))
                if state == "PENDING":
                    pending += f"{job} {name}\n"
                    accrue += f"### {job}\n" + scontrol_job(job, name, ACCRUE_SET)
        return dict(r1=r1, pending=pending, accrue=accrue, gpus=gpus, queue=queue, limits=limits, su=su,
                    balance=self.balance)


def backup_ledgers(backup, repo=REPO, change=None):
    """The ledgers of jobs 49993242, 50033738 and the 12 of 50088227 in the copy of Bridges-2, with the code's SHA-256
    of repo (change: {file: another SHA-256} in every one of them)."""
    backup.mkdir(parents=True, exist_ok=True)
    now = {rel: P.sha256_file(Path(repo) / rel) for rel in sorted(set(L.CODE_FILES_S3) | set(S2.CODE_FILES_S2))}
    now.update(change or {})
    run1 = {rel: now[rel] for rel in S2.RUN1_SAME}
    (backup / P.RUN1_LEDGER).write_text(json.dumps(dict(run_id="r1", code_sha256=run1)))
    (backup / P.S2_REPRO_LEDGER).write_text(json.dumps(dict(code_sha256={rel: now[rel] for rel in S2.CODE_FILES_S2})))
    for sub in L.SUB_RUNS:
        (backup / f"{L.run_id(sub, P.CHECK_JOB)}.json").write_text(json.dumps(dict(
            code_sha256={rel: now[rel] for rel in L.CODE_FILES_S3})))


def made_up_repo(where):
    """A git repository with the working tree's code (CODE_FILES_S3, CODE_FILES_S2) and todo9.md in one commit: the
    commit of a submission whose todo9.md has the sections of sec. 7 item 3 as the working tree has them now."""
    for rel in sorted(set(L.CODE_FILES_S3) | set(S2.CODE_FILES_S2) | {P.TODO9}):
        (where / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, where / rel)
    git = ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(where)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "x"], check=True, capture_output=True)
    return subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


class Decide:
    """A world of test_muonh_s3_plan with the files the submit gathers; decide() runs the decision in this process
    against a made-up repository (made_up_repo) whose commit the made-up submissions name."""

    def __init__(self, tmp):
        self.w = T.World(tmp)
        self.slurm = Slurm()
        self.backup = tmp / "backup"
        backup_ledgers(self.backup)
        self.n = 0
        self.repo = tmp / "repo"
        self.head = made_up_repo(self.repo)
        self.w.head = self.head

    def args(self, now=T.NOW, refuse1=(), failed=(), head=None, sums="ok", pip="a" * 64, repo=None):
        head, repo = head or self.head, repo or self.repo
        self.n += 1
        d = self.w.tmp / f"gather{self.n}"
        d.mkdir()
        for k, v in self.slurm.texts().items():
            (d / k).write_text(v)
        self.w.queue.write_text((d / "queue").read_text())
        self.w.sacct.write_text((d / "r1").read_text())
        return argparse.Namespace(
            ledger_dir=str(self.w.ledger), submissions=str(self.w.subs), queue=str(d / "queue"), sacct=str(d / "r1"),
            inputs=str(self.w.inputs), s2_plan=str(T.S2_PLAN), data_dir=str(self.w.data), now=now.isoformat(),
            plan_out=str(d / "plan.json"), decision=str(d / "decision.json"), repo=str(repo), backup=str(self.backup),
            head=head, sums=sums, pip_sha=pip, want_pip_sha="a" * 64, r1_sacct=str(d / "r1"),
            pending=str(d / "pending"), accrue=str(d / "accrue"), gpus=str(d / "gpus"), su_sacct=str(d / "su"),
            limits=str(d / "limits"), balance=str(d / "balance"), refuse1=list(refuse1), failed=list(failed))

    def decide(self, **kw):
        return P.decide(self.args(**kw))


@pytest.fixture
def dec(tmp_path):
    d = Decide(tmp_path)
    d.w.calib()
    return d


def codes(d):
    return d["refused"]["codes"] if d["refused"] else []


# ----------------------------------------------------------------------------- 6. the refusals and their records

def test_6_a_good_first_wave(dec):
    d = dec.decide()
    assert d["refused"] is None, d["refused"]
    assert [(j["kind"], j["name"]) for j in d["jobs"]] == [
        ("M", None), ("fixed", "exp03-todo9-s3-fixed-mu0929-a"), ("fixed", "exp03-todo9-s3-fixed-mu0929-b"),
        ("fixed", "exp03-todo9-s3-fixed-mu0975-a"), ("fixed", "exp03-todo9-s3-fixed-mu0975-b"), ("R", None), ("R", None)]
    assert [j["cap_h"] for j in d["jobs"]] == [L.job_cap_h([e["cap_s"] for e in j["entries"]]) for j in d["jobs"]]
    # revision 2: M 8 h, the fixed jobs 11 and 12 h, R cut at 12 h with nocal_s1 alone (3 h)
    assert [j["cap_h"] for j in d["jobs"]] == [8, 11, 12, 11, 12, 12, 3]
    assert [e["label"] for e in d["jobs"][6]["entries"]] == [f"nocal_s1_mu0950_T{L.T_FIRST}"]
    assert d["jobs"][0]["cap_h"] == L.job_cap_h([9029] * 3) == 8
    assert [e["label"] for e in d["jobs"][0]["entries"]] == [f"adapt_up_mu{lv}_T{L.T_FIRST}" for lv in L.LEVEL_ORDER]
    assert d["deferred"] == [] and d["su"]["new"] == sum(j["cap_h"] for j in d["jobs"])
    assert d["balance"] == 870.4 and d["r1"]["window"] is False
    assert d["checks"]["code_sha256"] == L.code_files()


@pytest.mark.parametrize("case, code", [
    ("tree", "1"), ("failed", "6_unreadable"), ("code", "2"), ("sums", "2"), ("pip", "2"), ("todo9", "3"),
    ("time", "4"), ("r1_missing", "5"), ("r1_zero", "5"), ("r1_accrue", "5"), ("r1_iii", "5"), ("gres", "6_unreadable"),
    ("su_line", "6_unreadable"),
    ("unreadable", "7_unreadable"), ("unknown_job", "8"), ("stop", "8")])
def test_6_each_refusal(dec, monkeypatch, case, code):
    s = dec.slurm
    kw = {}
    if case == "tree":
        kw["refuse1"] = ["the working tree is not clean: M x"]
    elif case == "failed":
        kw["failed"] = ["6_unreadable squeue -t PENDING failed"]
    elif case == "code":
        backup_ledgers(dec.backup, change={"scripts/track3_muonh_s3.py": "0" * 64})
    elif case == "sums":
        kw["sums"] = "failed"
    elif case == "pip":
        kw["pip"] = "b" * 64
    elif case == "todo9":
        dec.w.submit(1, [T.entry("adapt_up", "0950")])
        dec.w.subs.write_text(dec.w.subs.read_text().replace(dec.head, "0d3bcb88e346a265512b50e77dbe9eb17c75c69f"))
    elif case == "time":
        kw["now"] = datetime(2026, 11, 30, 0, 0, 0, tzinfo=P.EST)
    elif case == "r1_missing":
        del s.t12["h3"]
    elif case == "r1_zero":
        s.pending_t12("w2")
    elif case == "r1_accrue":
        s.pending_t12("w3", accrue=ACCRUE_UNKNOWN)
    elif case == "r1_iii":
        s.pending_t12("w3")  # w3 waits with its AccrueTime; its retry t12s33-w3r1 too, without one
        s.t12["w3r1"] = dict(job=1100, state="PENDING", start="Unknown", accrue=ACCRUE_UNKNOWN)
    elif case == "gres":
        s.others.append((5000, "other-job", "RUNNING", 1))
        s.balance = MYBALANCE
        dec.slurm.texts_orig = dec.slurm.texts
        dec.slurm.texts = lambda: dict(dec.slurm.texts_orig(), gpus=gpu_line(5000, "other-job", "cpu=12,node=1"))
    elif case == "su_line":
        s.s3.append((2000, "exp03-todo9-s3-b01", "COMPLETED", "bad", "cpu=1", 1))
        dec.slurm.texts_orig = dec.slurm.texts
        dec.slurm.texts = lambda: dict(dec.slurm.texts_orig(), su="2000|exp03-todo9-s3-b01|COMPLETED|xx|cpu=1\n")
    elif case == "unreadable":
        s.balance = MYBALANCE.replace("cis261753-ai     AI", "cis261753-ai     XX")
    elif case == "unknown_job":
        s.s3.append((3000, "exp03-todo9-s3-b07", "PENDING", "5:00:00", None, 1))
    elif case == "stop":
        dec.w.copy_ledger(f"adapt_up_mu0950_T{L.T_FIRST}", 101, status="running")
    d = dec.decide(**kw)
    assert code in codes(d), d["refused"]
    assert d["jobs"] == [] and d["deferred"] == []
    if case == "r1_iii":
        assert any(w.startswith("(iii)") for w in d["refused"]["why"]["5"])
    # the refusal is recorded with the runs submittable then
    path = Path(dec.w.tmp / "d.json")
    path.write_text(json.dumps(d))
    P.record(argparse.Namespace(submissions=str(dec.w.subs), what="refused", decision=str(path), now=None))
    line = json.loads(dec.w.subs.read_text().splitlines()[-1])
    assert line["kind"] == "refused" and code in line["codes"]
    if case != "stop":
        assert {x["unit"] for x in line["runs"]} >= {f"adapt_up_mu0950", "fixed_mu0929_B131072"}


def test_6_the_last_second_of_the_29th_may_submit(dec):
    assert dec.decide(now=datetime(2026, 11, 29, 23, 59, 59, tzinfo=P.EST))["refused"] is None
    assert codes(dec.decide(now=datetime(2026, 11, 30, 0, 0, 0, tzinfo=P.EST))) == ["4"]


def test_6_r1_the_window_and_its_end(dec):
    s = dec.slurm
    s.pending_t12("w3")  # (i)-(iii) in force: w3 waits with an AccrueTime
    s.others = [(5000, "q2-a", "RUNNING", 2), (5001, "q2-b", "PENDING", 1)]
    d = dec.decide()
    assert d["refused"] is None and d["r1"]["window"] is True and d["r1"]["other_gpus"] == 3
    assert len(d["jobs"]) == 3 and {x["reason"] for x in d["deferred"]} == {"window"}
    # the window takes the jobs in order: M, then the fixed job of 0929, then 0975; R is deferred
    assert [j["kind"] for j in d["jobs"]] == ["M", "fixed", "fixed"]
    s.t12["w3"].update(state="RUNNING", start="2026-11-19T00:00:00")  # (iv): w3 and h3 started, no window
    d = dec.decide()
    assert d["r1"]["window"] is False and len(d["jobs"]) == 7 and d["deferred"] == []
    s.t12["w3"].update(state="CANCELLED by 8401905", start="Unknown")  # cancelled before it started: the same
    assert dec.decide()["r1"]["window"] is False


def r1_texts(rows, pending=(), unknown=()):
    """sacct, squeue -t PENDING, scontrol and squeue -O of t12s33-* jobs: rows [(job, name, state, start)]; pending names
    wait (AccrueTime set unless in unknown)."""
    sacct = "".join(f"{j}|{n}|{s}|{t}\n" for j, n, s, t in rows)
    jobs = {n: j for j, n, _, _ in rows}
    pend = "".join(f"{jobs[n]} {n}\n" for n in pending)
    acc = "".join(f"### {jobs[n]}\n" + scontrol_job(jobs[n], n, ACCRUE_UNKNOWN if n in unknown else ACCRUE_SET)
                  for n in pending)
    gpus = "".join(gpu_line(jobs[n], n) for n in pending)
    return sacct, pend, acc, gpus


DONE = [(1, "t12s33-w1", "COMPLETED", "2026-11-17T01:00:00"), (2, "t12s33-h1", "COMPLETED", "2026-11-17T01:00:00"),
        (3, "t12s33-w2", "RUNNING", "2026-11-17T02:00:00"), (4, "t12s33-h2", "FAILED", "2026-11-17T02:00:00"),
        (5, "t12s33-w3", "COMPLETED", "2026-11-17T03:00:00"), (6, "t12s33-h3", "RUNNING", "2026-11-17T03:00:00")]


def with_rows(base, **changes):
    return [(j, n, *changes[n]) if n in changes else (j, n, s, t) for j, n, s, t in base]


@pytest.mark.parametrize("case, window, problem", [
    # w1 started; its retry w1r1 waits (with an AccrueTime): (0) holds by w1's original job
    ("w1_retry_waits", False, None),
    # the original h1 was cancelled before it started and its retry waits: (0) holds
    ("h1_cancelled_retry_waits", False, None),
    # w3 started, its retry waits with AccrueTime=Unknown: (iv) holds by the originals, (iii) is not looked at
    ("w3_retry_unknown_after_iv", False, None),
    # the original w3 waits with Unknown: (i)
    ("w3_waits_unknown", True, "(i)"),
    # w3 waits with an AccrueTime, a retry of w1 waits with Unknown: (iii) counts retries while (iv) does not hold
    ("w1_retry_unknown_before_iv", True, "(iii)"),
    # the original w2 still waits: (0)
    ("w2_waits", True, "(0)")])
def test_6_r1_reads_the_original_jobs_and_retries_only_in_iii(case, window, problem):
    """Revision 1 item 1: (0), (i) and (iv) by the newest job named t12s33-L itself; t12s33-Lr<n> only in (iii)."""
    rows, pending, unknown = list(DONE), [], []
    if case == "w1_retry_waits":
        rows.append((11, "t12s33-w1r1", "PENDING", "Unknown"))
        pending = ["t12s33-w1r1"]
    elif case == "h1_cancelled_retry_waits":
        rows = with_rows(rows, **{"t12s33-h1": ("CANCELLED by 8401905", "Unknown")})
        rows.append((12, "t12s33-h1r1", "PENDING", "Unknown"))
        pending = ["t12s33-h1r1"]
    elif case == "w3_retry_unknown_after_iv":
        rows.append((15, "t12s33-w3r1", "PENDING", "Unknown"))
        pending, unknown = ["t12s33-w3r1"], ["t12s33-w3r1"]
    elif case == "w3_waits_unknown":
        rows = with_rows(rows, **{"t12s33-w3": ("PENDING", "Unknown")})
        pending, unknown = ["t12s33-w3"], ["t12s33-w3"]
    elif case == "w1_retry_unknown_before_iv":
        rows = with_rows(rows, **{"t12s33-w3": ("PENDING", "Unknown")})
        rows.append((11, "t12s33-w1r1", "PENDING", "Unknown"))
        pending, unknown = ["t12s33-w3", "t12s33-w1r1"], ["t12s33-w1r1"]
    elif case == "w2_waits":
        rows = with_rows(rows, **{"t12s33-w2": ("PENDING", "Unknown"), "t12s33-w3": ("PENDING", "Unknown")})
        pending = ["t12s33-w2", "t12s33-w3"]
    r = P.r1_check(*r1_texts(rows, pending, unknown))
    assert r["window"] is window
    if problem is None:
        assert r["problems"] == [], r["problems"]
    else:
        assert [x for x in r["problems"] if x.startswith(problem)], r["problems"]
    # the newest original job is used whatever the retries; the retries are shown with their own names
    assert {k: v["name"] for k, v in r["seen"]["t12"].items()} == {x: f"t12s33-{x}" for x in P.T12_FIRST + P.T12_SECOND}
    assert [v["name"] for v in r["seen"]["retries"]] == [n for _, n, _, _ in rows if "r" in n.split("-")[1][2:]]


def test_6_r1_newest_original_job_and_a_missing_original():
    rows = DONE + [(21, "t12s33-h2", "PENDING", "Unknown")]  # a later job of the same original name decides
    r = P.r1_check(*r1_texts(rows, ["t12s33-h2"]))
    assert r["seen"]["t12"]["h2"]["job"] == 21 and any(x.startswith("(0)") for x in r["problems"])
    rows = [x for x in DONE if x[1] != "t12s33-h3"] + [(16, "t12s33-h3r1", "COMPLETED", "2026-11-18T00:00:00")]
    r = P.r1_check(*r1_texts(rows))
    assert r["problems"] == ["t12s33-h3 is not found in sacct (-S 2026-11-16)"]  # a retry does not stand for it


def test_6_the_su_of_sec_7_item_6(dec):
    s = dec.slurm
    s.s3 = [(2001, "exp03-todo9-s3-b01", "COMPLETED", None, "2-22:30:00", 1),  # 70.5
            (2002, "exp03-todo9-s3-b02", "CANCELLED by 8401905", None, "00:00:00", 0),  # never ran: 0
            (2003, "exp03-todo9-s3-fixed-mu0929", "RUNNING", "22:00:00", "05:00:00", 1),  # its --time only: 22
            (2004, "exp03-todo9-s3-b03", "PENDING", "1-02:00:00", None, 1)]  # 26
    for job, name in ((2003, "exp03-todo9-s3-fixed-mu0929"), (2004, "exp03-todo9-s3-b03")):
        dec.w.submit(job, [T.entry("adapt_up", "0950")], name=name)
    d = dec.decide()
    assert d["su"]["finished"] == 70.5 and d["su"]["queued"] == 48.0
    assert {r["job"]: r["su"] for r in d["su"]["rows"]} == {"2001": 70.5, "2002": 0.0, "2003": 22.0, "2004": 26.0}
    assert d["refused"] is None and d["su"]["finished"] + d["su"]["queued"] + d["su"]["new"] <= 180
    assert [x["reason"] for x in d["deferred"]][0] == "su" and {x["reason"] for x in d["deferred"][1:]} <= {"su_below"}
    # the balance: 180 - 70.5 = 109.5 SU needed
    dec.slurm.balance = MYBALANCE.replace("870.4", "109.4")
    d = dec.decide()
    assert codes(d) == ["7_low"] and [x["reason"] for x in d["deferred"]][:2] == ["balance", "su_below"]
    dec.slurm.balance = MYBALANCE.replace("870.4", "109.5")
    assert dec.decide()["refused"] is None


def test_6_nothing_chosen_for_su_is_code_6(dec):
    dec.slurm.s3 = [(2001, "exp03-todo9-s3-b01", "COMPLETED", None, "7-12:00:00", 1)]  # 180 SU spent
    d = dec.decide()
    assert codes(d) == ["6"] and d["deferred"][0]["reason"] == "su"
    assert all(x["reason"] == "su_below" for x in d["deferred"][1:])


def test_6_mybalance_lines():
    assert P.balance_of(MYBALANCE) == 870.4
    for bad in (MYBALANCE.replace("870.4", "n/a"), MYBALANCE + "cis261753-ai     AI 1 2 3 4\n", "",
                MYBALANCE.replace("       895.0", "")):
        assert P.balance_of(bad) is None


def test_6_squeue_o_keeps_the_names_and_reads_gres_gpu():
    long = "exp03-todo9-s3-fixed-mu0929-r1"
    r = P.r1_check("".join(f"{i}|t12s33-{x}|COMPLETED|t\n" for i, x in enumerate(P.T12_FIRST + P.T12_SECOND)), "",
                   "", gpu_line(9, long, "cpu=12,gres/gpu:h100=2,gres/gpu=2,mem=1M"))
    assert r["seen"]["gpus"] == {"9": 2} and r["other_gpus"] == 2 and not r["problems"]
    r = P.r1_check("", "", "", gpu_line(9, long, "cpu=12,node=1"))
    assert any("no gres/gpu=N" in x for x in r["unreadable"]) and not any("gres" in x for x in r["problems"])


def test_6_the_script_reads_the_commands_of_sec_7():
    text = (EXP / SUBMIT).read_text()
    for cmd in ('sacct -X -P -n -S 2026-11-16 -u "$USER" --format=JobID,JobName%40,State,Start',
                'sacct -X -P -n -S 2026-11-17 -u "$USER" --format=JobID,JobName%40,State,Elapsed,AllocTRES',
                'squeue -h -u "$USER" -t PENDING -o "%i %j"', 'squeue -h -u "$USER" -o "%i %j %T"',
                'squeue -h -u "$USER" -p ai -t PENDING,RUNNING,COMPLETING,CONFIGURING -O "JobID:20,Name:80,tres-alloc:300"',
                'scontrol show job "$id"', "mybalance", "scontrol show config",
                'sacct -j "$JOBID" -X -P -n --format=JobID,JobName%60,Comment%80,Submit,State'):
        assert cmd in text, cmd


def test_6_the_records_job_files_and_nn(dec, monkeypatch):
    d = dec.decide()
    path = dec.w.tmp / "d.json"
    path.write_text(json.dumps(d))
    nns = []
    for i, j in enumerate(d["jobs"]):
        nn, name, cap_h, jf, sha = P.job_file(d, i, dec.w.jobs, P.read_submissions(dec.w.subs))
        assert oct(os.stat(jf).st_mode & 0o777) == "0o600" and L.read_job_file(jf, sha)
        assert name == (j["name"] or f"exp03-todo9-s3-b{nn}")
        P.record(argparse.Namespace(submissions=str(dec.w.subs), what="submitted", decision=str(path), index=i,
                                    job_id=9000 + i, job_file=str(jf), nn=nn, name=name, now=None))
        nns.append(nn)
    assert nns == ["01", "02", "03", "04", "05", "06", "07"]
    lines = P.read_submissions(dec.w.subs)
    assert [x["job_name"] for x in lines] == ["exp03-todo9-s3-b01", "exp03-todo9-s3-fixed-mu0929-a",
                                              "exp03-todo9-s3-fixed-mu0929-b", "exp03-todo9-s3-fixed-mu0975-a",
                                              "exp03-todo9-s3-fixed-mu0975-b", "exp03-todo9-s3-b06", "exp03-todo9-s3-b07"]
    assert all(x["head"] == dec.head and x["cap_h"] and x["labels"] and x["plan_out"] for x in lines)
    # NN: the largest of the record and of s3_jobs/ + 1; a file there is never overwritten
    (dec.w.jobs / "07.json").write_text("{}")
    assert P.next_nn(P.read_submissions(dec.w.subs), dec.w.jobs) == 8  # 07 is a job's and the file's
    monkeypatch.setattr(P, "next_nn", lambda subs, jobs_dir: 1)  # an NN whose file is there (O_EXCL)
    with pytest.raises(P.PlanError, match="exists; it is not overwritten"):
        P.job_file(d, 0, dec.w.jobs, [])
    assert json.loads((dec.w.jobs / "01.json").read_text())["runs"] == d["jobs"][0]["entries"]
    monkeypatch.undo()
    # cancelled and recovered
    P.record(argparse.Namespace(submissions=str(dec.w.subs), what="cancelled", job_id=9000, now=None))
    with pytest.raises(P.PlanError, match="not in s3_submissions"):
        P.record(argparse.Namespace(submissions=str(dec.w.subs), what="cancelled", job_id=1, now=None))
    nn, name, cap_h, jf, sha = P.job_file(d, 0, dec.w.jobs, P.read_submissions(dec.w.subs))
    assert nn == "08"
    rec = argparse.Namespace(submissions=str(dec.w.subs), what="recovered", job_id=9100, name=name,
                             comment=f"{dec.head} s3 {nn}", jobs_dir=str(dec.w.jobs), now=None)
    P.record(rec)
    last = P.read_submissions(dec.w.subs)[-1]
    assert last["kind"] == "recovered" and last["nn"] == "08" and last["job_file_sha256"] == sha
    with pytest.raises(P.PlanError, match="already"):
        P.record(rec)
    with pytest.raises(P.PlanError, match="missing"):
        P.record(argparse.Namespace(**dict(vars(rec), job_id=9101, comment=f"{dec.head} s3 55")))
    # the job of the recovered line counts: no unknown job in squeue
    dec.slurm.s3.append((9100, name, "PENDING", f"{cap_h}:00:00", None, 1))
    assert "8" not in codes(dec.decide())


def raw_sections(text):
    """The three sections as fix 2 compared them (to the line before the next '## ', trailing whitespace kept): the
    test's own reading, to show that a case below would have been refused before revision 3."""
    lines = text.splitlines(keepends=True)
    out = {}
    for head in P.TODO9_HEADS:
        at = [i for i, x in enumerate(lines) if x.startswith(head)]
        if len(at) != 1:
            continue
        end = next((j for j in range(at[0] + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
        out[head] = "".join(lines[at[0]:end])
    return out


def test_6_todo9s_sections_against_the_first_submission(dec):
    """Sec. 7 item 3 with revision 2 item 3 and revision 3 (D-d): the three headings once each, and their sections,
    without their trailing whitespace, as the first submission's commit has them."""
    assert len(P.TODO9_HEADS) == 3 and P.TODO9_HEADS[2] == "## 主の2水準の固定batchの最初の10本のjobの分け方"
    assert P.todo9_check(REPO, []) == []
    dec.w.submit(1, [T.entry("adapt_up", "0950")])
    lines = P.read_submissions(dec.w.subs)
    assert P.todo9_check(dec.repo, lines) == []  # the made-up commit has the working tree's todo9.md
    # e7885d3 has two of them: only the third is refused (it is missing there). The first ran to the end of the file
    # there and is followed by a blank line and the third now: the same without its trailing whitespace (revision 3)
    lines[0]["head"] = "e7885d320c8b3a21adae22b4146f1a91f98cf19c"
    got = P.todo9_check(REPO, lines)
    assert len(got) == 1 and P.TODO9_HEADS[2] in got[0] and "spec 11-4c revision 3" in got[0]
    old = subprocess.run(["git", "-C", str(REPO), "show", f"e7885d3:{P.TODO9}"], capture_output=True, text=True,
                         check=True).stdout
    now_text = (REPO / P.TODO9).read_text()
    first_old, first_now = raw_sections(old)[P.TODO9_HEADS[0]], raw_sections(now_text)[P.TODO9_HEADS[0]]
    assert first_old != first_now and first_old.rstrip() == first_now.rstrip()
    assert P.todo9_sections(old)[P.TODO9_HEADS[0]] == P.todo9_sections(now_text)[P.TODO9_HEADS[0]] == first_now.rstrip()
    lines[0]["head"] = "0d3bcb88e346a265512b50e77dbe9eb17c75c69f"  # before them: all three differ
    assert len(P.todo9_check(REPO, lines)) == 3
    text = (REPO / P.TODO9).read_text()
    sections = P.todo9_sections(text)
    assert set(sections) == set(P.TODO9_HEADS)
    assert all(s.startswith(h) and "\n## " not in s and s == s.rstrip() for h, s in sections.items())
    assert P.todo9_sections(text.replace(P.TODO9_HEADS[0], "## changed", 1)).keys() == set(P.TODO9_HEADS[1:])
    assert P.todo9_sections(text + P.TODO9_HEADS[1] + "\n").keys() == {P.TODO9_HEADS[0], P.TODO9_HEADS[2]}
    # the third heading missing from the working tree is refused, and so is a byte changed in its section
    work = dec.w.tmp / "tree"
    (work / P.TODO9).parent.mkdir(parents=True)
    (work / P.TODO9).write_text(text.replace(P.TODO9_HEADS[2], "## 別の見出し", 1))
    assert any(P.TODO9_HEADS[2] in x for x in P.todo9_check(work, []))
    i = text.index(P.TODO9_HEADS[2]) + len(P.TODO9_HEADS[2]) + 5
    (dec.repo / P.TODO9).write_text(text[:i] + "X" + text[i + 1:])
    got = P.todo9_check(dec.repo, lines[:0] + [dict(lines[0], head=dec.head)])
    assert len(got) == 1 and P.TODO9_HEADS[2] in got[0]


@pytest.mark.parametrize("case", ["a_section_after_the_last", "b_sections_between_them", "c_blank_tail",
                                  "d_a_line_at_the_end", "e_a_space_inside"])
def test_rev3_todo9s_sections_without_trailing_whitespace(dec, case):
    """Revision 3 item 2 (a)-(e): the made-up repository's commit, which the first submission names, has the working
    tree's todo9.md; its working tree's todo9.md is changed and compared again. The cases start from that todo9.md
    cut after the last of the three sections (a section added after it, a later record, is not theirs)."""
    dec.w.submit(1, [T.entry("adapt_up", "0950")])
    subs = P.read_submissions(dec.w.subs)
    assert subs[0]["head"] == dec.head
    text = (dec.repo / P.TODO9).read_text()
    at = {h: text.index("\n" + h) + 1 for h in P.TODO9_HEADS}  # where each heading's line starts
    order = sorted(P.TODO9_HEADS, key=at.get)
    last = order[-1]
    after = text.find("\n## ", at[last])  # where a later section starts, if todo9.md has one after the last
    if after != -1:
        text = text[:after + 1]
    assert text.endswith("\n") and raw_sections(text)[last] == text[at[last]:]  # the last runs to the end

    def check(new):
        (dec.repo / P.TODO9).write_text(new)
        return P.todo9_check(dec.repo, subs)

    if case[0] in "abc":
        if case[0] == "a":
            new = text + "\n## 作り物の記録（段階3）\n\n- 1行目\n"
        elif case[0] == "b":  # a section, with blank lines around it, before the second and the third heading
            new = text
            for k, h in enumerate(order[1:]):
                i = new.index("\n" + h) + 1
                new = new[:i] + f"\n## 作り物の記録{k}\n\n- 1行目\n\n" + new[i:]
        else:
            new = text + "\n \t\n\n"
        assert any(raw_sections(new)[h] != raw_sections(text)[h] for h in P.TODO9_HEADS)  # refused by fix 2's form
        assert check(new) == []
    elif case[0] == "d":
        got = check(text + "作り物の記録の行（見出しなし）\n")
        assert len(got) == 1 and last in got[0] and "spec 11-4c revision 3" in got[0]
    else:  # one space in the middle of the first body line of each section in turn
        for h in P.TODO9_HEADS:
            i = text.index("\n", at[h]) + 1
            while text[i] == "\n":
                i += 1
            j = text.index("\n", i)
            assert not text.startswith("## ", i) and j - i >= 2
            got = check(text[:(i + j) // 2] + " " + text[(i + j) // 2:])
            assert len(got) == 1 and h in got[0] and "spec 11-4c revision 3" in got[0]


def test_6_the_cancel_hint(dec):
    """A run deferred by the window whose priority is above a waiting stream M job's: that job is named."""
    dec.slurm.pending_t12("w3")
    dec.slurm.others = [(5000, "q2", "RUNNING", 4)]
    dec.w.submit(4000, [T.entry("nocal_up", "0950")], name="exp03-todo9-s3-b09")
    dec.slurm.s3.append((4000, "exp03-todo9-s3-b09", "PENDING", "3:00:00", None, 1))
    d = dec.decide()
    assert d["cancel_hint"]["job_id"] == "4000" and d["cancel_hint"]["priority"] == 6
    assert any("scancel is the user's" in x for x in P.decision_lines(d))


# ----------------------------------------------------------------------------- the stand-ins and the tree

FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "python": "3.12.14", "torch": "2.14.0+cu130", "triton": "3.8.0"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    scripts/upload_track3_muonh_wandb.py) echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit 0 ;;
    scripts/track3_muonh_s3_ledger.py) [ "$2" = run-upload ] && { echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit 0; } ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_CMD = """#!REALPY
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
name, args = Path(sys.argv[0]).name, sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps([name] + args) + "\\n")
def out(key):
    sys.stdout.write(Path(os.environ["FAKE_DIR"], key).read_text() if Path(os.environ["FAKE_DIR"], key).exists() else "")
if name == "squeue":
    if "-j" in args:
        print(os.environ.get("FAKE_LIMIT", "1:00:00"))
    elif "-O" in args:
        out("gpus")
    elif "PENDING" in args:
        out("pending")
    elif "%i %j %l" in args:
        out("limits")
    else:
        out("queue")
elif name == "sacct":
    out("r1" if "2026-11-16" in args else "su" if "2026-11-17" in args else "sacct_j")
elif name == "scontrol":
    if args[:2] == ["show", "config"]:
        print("ClusterName             = " + os.environ.get("FAKE_CLUSTER", "anvil"))
    else:
        text = Path(os.environ["FAKE_DIR"], "accrue").read_text()
        block = [b for b in text.split("### ")[1:] if b.split("\\n", 1)[0].strip() == args[-1]]
        sys.stdout.write(block[0].split("\\n", 1)[1] if block else f"JobId={args[-1]} AccrueTime=Unknown\\n")
elif name == "mybalance":
    out("balance")
elif name == "sbatch":
    counter = Path(os.environ["FAKE_DIR"], "next_job")
    n = int(counter.read_text()) if counter.exists() else 77000
    counter.write_text(str(n + 1))
    print(os.environ.get("FAKE_SBATCH_OUT", "{n}").replace("{n}", str(n)))  # sbatch --parsable
elif name == "date":
    print(os.environ["FAKE_NOW"])
""".replace("REALPY", sys.executable)


def copy_outputs():
    """The fake torchrun: what a run of the copy writes in its SWEEP_OUT and the Track 3 log in logs/ of the cwd."""
    return """#!REALPY
import hashlib, json, math, os, sys, uuid
from pathlib import Path
from types import SimpleNamespace
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
with open(project / "torchrun_calls.txt", "a") as f:
    keep = ("SWEEP_", "MUONH_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(), env={k: v for k, v in sorted(os.environ.items())
                                                              if k.startswith(keep)})) + "\\n")
copy = Path(args[-1])
sys.path.insert(0, str(copy.parent))
out = Path(os.environ["SWEEP_OUT"])
out.mkdir(parents=True)
log = Path("logs") / f"{uuid.uuid4()}.txt"
log.parent.mkdir(exist_ok=True)
print(log, flush=True)
def lines(rows):
    return "".join(json.dumps(r) + "\\n" for r in rows)
if "MUONH_S3_TOKENS" in os.environ:
    import track3_muonh_s3 as S3
    T, plan = int(os.environ["MUONH_S3_TOKENS"]), os.environ["MUONH_S3_PLAN"]
    rows, read, step = [], 0, 0
    while read < T:
        B = S3.B_MIN if read < S3.I_PROBE else 4 * S3.B_MIN
        rows.append(dict(step=step, read=read, B_sched=B, B_actual=min(B, T - read)))
        read, step = read + rows[-1]["B_actual"], step + 1
    (out / S3.STEPS_FILE).write_text(lines(rows))
    alg = [dict(kind="s3_alg1", k=k, step=k, read=k * S3.I_PROBE, m=2 * k, block=2 * k - 1, eligible=True,
                drive=os.environ.get("MUONH_S3_ESTIMATOR"), muonh_up=dict(n=1234.5678, m=1234.5678, status="ok"),
                s1_d0=dict(n=1234.5678, m=1234.5678, status="ok")) for k in range(1, 3)]
    (out / S3.ALG1_FILE).write_text(lines(alg))
    (out / S3.PLAN_REF_FILE).write_text(json.dumps(dict(plan_path=plan, plan_key=os.environ["MUONH_S3_PLAN_KEY"],
        plan_sha256=hashlib.sha256(Path(plan).read_bytes()).hexdigest())) + "\\n")
    (out / "hparams.json").write_text(json.dumps(dict(mode=os.environ["MUONH_S3_MODE"],
        level=os.environ["MUONH_S3_LEVEL"], mult=os.environ["MUONH_S3_MULT"], tokens=T,
        estimator=os.environ.get("MUONH_S3_ESTIMATOR"), plan_path=plan, plan_key=os.environ["MUONH_S3_PLAN_KEY"],
        start_batch=S3.B_MIN)))
    (out / "summary.json").write_text(json.dumps(dict(finished=True, tokens=T, last_eval_tokens=T,
        tokens_planned=T, train_steps=len(rows), val_loss_all_finite=True, final_val_loss=3.27)))
    (out / S3.SUMMARY_FILE).write_text(json.dumps(dict(finished=True, n_probes=2, n_errors=0)))
    (out / "metrics.jsonl").write_text(json.dumps(dict(kind="grad", batch_sqsum=1234.5678)) + "\\n")
    log.write_text("code\\n")
else:
    import track3_muonh_hparams as HP, track3_muonh_check as MC, track3_sweep_check as SC
    B, K, setting = int(os.environ["SWEEP_BATCH_TOKENS"]), int(os.environ["SWEEP_TRAIN_STEPS"]), os.environ["MUONH_SETTING"]
    row = HP.hparams(setting, B)
    initial = [[row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar], [row.muon_lr]]
    cool = [[row.aux_cooldown_frac] * 3, [row.matrix_cooldown_frac]]
    steps = SC.eval_steps(B, K, 65536000)
    vals = {s: (3.2791234567 if s == K else 4.0) for s in steps}
    rec = MC.record_steps(B, K, 13107200)
    rows = []
    for s in range(K + 1):
        if s in steps:
            rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=vals[s], train_time_s=s / 10))
        if s < K:
            rows.append(dict(kind="lr", step=s, lr=[[SC.ref_lr(initial[o][g], s, K, cool[o][g]) for g in range(len(initial[o]))]
                                                     for o in range(2)]))
        if s in rec:
            rows.append(dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                             first_mb_sqsum=1234.5678, batch_sqsum=1234.5678, update_norm=[[1.0] * 3, [1.0]],
                             train_loss_first_mb=4.0, train_loss_batch=4.0))
    (out / "metrics.jsonl").write_text(lines(rows))
    code = Path(os.environ["COPY_CODE"]).read_bytes()
    with open(log, "wb") as f:
        f.write(code + b"\\n" + ("=" * 100 + "\\nRunning PyTorch fake\\n" + "=" * 100 + "\\n").encode())
        for s in steps:
            f.write(f"step:{s}/{K} val_loss:{vals[s]:.5f} train_time:{s / 10:.3f}s step_avg:1.00ms\\n".encode())
    led = json.loads(Path(os.environ["FAKE_LEDGER_DIR"], "exp03-step5-muonh-s3_" + Path(os.environ["SWEEP_OUT"]).parent.name
                          + "_j" + os.environ["SLURM_JOB_ID"] + ".json").read_text())
    groups = {n: v for n, v in MC.expected_groups(row).items()}
    (out / "hparams.json").write_text(json.dumps(dict(setting=setting, batch_tokens=B, row=row._asdict(),
        groups=groups, table_sha256=led["code_sha256"][MC.TABLE_FILE], cbs_sha256=led["code_sha256"][MC.CBS_FILE])))
    (out / "summary.json").write_text(json.dumps(dict(finished=True, final_val_loss=3.2791234567,
        group_names=MC.GROUP_NAMES, config=dict(batch_tokens=B, train_steps=K, eval_tokens=65536000,
        record_tokens=13107200, record=True, save_steps=[]), shard_plan=dict(consumed_tokens=K * B,
        discarded_tokens=385280))))
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
""".replace("REALPY", sys.executable)


class Tree:
    """$HOME/soap-cbs-s3 (a git repository with scripts/, third_party/modded_nanogpt, the two scripts with their
    expected values rewritten for this $PROJECT, todo9.md and stage 2's plan), $PROJECT (envs with the stand-ins of
    python and torchrun, 103 shard headers, the manifest, wandb/, the copy of Bridges-2's ledgers) and bin/ with the
    stand-ins of squeue, sacct, scontrol, mybalance, sbatch, date and nvidia-smi."""

    def __init__(self, tmp):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-s3", tmp / "bin", tmp / "project"
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=ignore)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt",
                        ignore=ignore)
        exp = self.repo / "experiments" / "exp03_track3_baseline"
        (exp / "todo").mkdir(parents=True)
        (exp / "results").mkdir()
        shutil.copy(REPO / P.TODO9, exp / "todo" / "todo9.md")
        shutil.copy(T.S2_PLAN, exp / "results" / T.S2_PLAN.name)
        self.manifest = self.project / "data" / "track3" / "manifest_103.json"
        self.data = self.project / "data" / "track3" / "fineweb10B"
        self.data.mkdir(parents=True)
        for k, n in enumerate(T37.REAL_COUNTS, 1):
            (self.data / f"fineweb_train_{k:06d}.bin").write_bytes(T.header(n))
        self.manifest.write_text("{}\n")
        pip = hashlib.sha256(b"torch==2.14.0\n").hexdigest()
        for name in L.RECORDED_FILES_S3[1:]:  # the 11-4a scripts the check job's code lists
            shutil.copy(REPO / name, self.repo / name)
        for name, extra in ((SBATCH, {"WANT_MANIFEST_SHA": P.sha256_file(self.manifest)}), (SUBMIT, {})):
            text = (EXP / name).read_text()
            text = text.replace("ANVIL_PROJECT=/anvil/projects/x-cis261753", f"ANVIL_PROJECT={self.project}", 1)
            text = re.sub(r"WANT_PIP_SHA=[0-9a-f]{64}", f"WANT_PIP_SHA={pip}", text, count=1)
            for k, v in extra.items():
                text = re.sub(rf"{k}=[0-9a-f]{{64}}", f"{k}={v}", text, count=1)
            (exp / name).write_text(text)
        self.ledger = self.project / "ledger" / "runs"
        self.ledger.mkdir(parents=True)
        (self.project / "wandb").mkdir()
        self.runs = self.project / "runs" / "exp03"
        self.runs.mkdir(parents=True)
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        self.bin.mkdir()
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", copy_outputs()),
                           (self.bin / "nvidia-smi", T9T.FAKE_NVIDIA_SMI)):
            path.write_text(body)
            path.chmod(0o755)
        for name in ("squeue", "sacct", "scontrol", "mybalance", "sbatch", "date"):
            (self.bin / name).write_text(FAKE_CMD)
            (self.bin / name).chmod(0o755)
        self.fake = tmp / "fake"
        self.fake.mkdir()
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        self.head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        backup_ledgers(self.project / "bridges2_backup_2026-11" / "ledger" / "runs", repo=self.repo)
        self.slurm = Slurm()
        self.world = T.World(tmp / "w")  # its calib files and plans; the inputs go to this $PROJECT

    def calib(self):
        self.world.inputs = self.runs / "s3_inputs.json"
        return self.world.calib()

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ("SLURM", "DRY_RUN", "CAP_H", "FAKE_", "SWEEP_", "PROBE_", "MUONH_", "CUBLAS_", "S3_", "SUBMIT_COMMIT",
             "TORCH", "WANDB_MODE", "PYTHONPATH"))}
        env.update(PROJECT=str(self.project), USER="u", HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}",
                   CALLS=str(self.tmp / "calls.txt"), FAKE_DIR=str(self.fake), FAKE_NOW=T.NOW.isoformat(),
                   FAKE_LEDGER_DIR=str(self.ledger))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        for k, v in self.slurm.texts().items():
            (self.fake / k).write_text(v)
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=600)

    def calls(self, name=None):
        path = self.tmp / "calls.txt"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if name is None or r[0] == name]

    def subs(self):
        return P.read_submissions(self.runs / "s3_submissions.jsonl")


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.mark.parametrize("name", (SBATCH, SUBMIT))
def test_scripts_syntax_and_anvil_lines(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0
    text = (EXP / name).read_text()
    assert "\u2014" not in text
    if name == SBATCH:
        lines = text.splitlines()
        for line in ["#SBATCH --partition=ai", "#SBATCH --account=cis261753-ai", "#SBATCH --gpus-per-node=1",
                     "#SBATCH --cpus-per-task=12", "#SBATCH --output=logs/%x-%j.out", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "unset LD_LIBRARY_PATH CC CXX", 'WANT_GPU="NVIDIA H100 80GB HBM3"',
                     "WANT_PIP_SHA=d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0"]:
            assert line in lines, line
        assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in lines)
        # the expected values are todo12_anvil_train.sbatch's
        block = lambda t: t.split("# --- expected values")[1].split("# --- end of expected values ---")[0]  # noqa: E731
        want = [x for x in block((EXP / "todo12_anvil_train.sbatch").read_text()).splitlines() if "=" in x]
        got = [x for x in block(text).splitlines() if "=" in x]
        assert got == want


def test_the_submits_dry_run(tree):
    tree.calib()
    res = tree.run(SUBMIT)
    assert res.returncode == 0, res.stderr + res.stdout
    out = res.stdout
    assert f"HEAD {tree.head}" in out and "SU: finished 0.00" in out and "balance 870.4" in out
    assert "R1: t12s33-h1 job 1001 COMPLETED" in out and "window (ii) not in force" in out
    sb = [x for x in out.splitlines() if x.startswith("DRY_RUN: job ") and "sbatch" in x]
    assert len(sb) == 7 and "--job-name=exp03-todo9-s3-fixed-mu0929-a --time=11:00:00" in sb[1]
    assert "--job-name=exp03-todo9-s3-fixed-mu0975-b --time=12:00:00" in sb[4] and "CAP_H=12" in sb[2]
    assert f'--comment="{tree.head} s3 <NN>"' in sb[0] and "--time=3:00:00" in sb[6]
    assert "DRY_RUN: nothing was run" in out and "todo9_s3_anvil.sbatch exit 0" in out
    assert "DRY_RUN: adapt_up_mu0950_T1703936000 run (adapt_up, cap 9029 s)" in out
    assert tree.calls("sbatch") == [] and not (tree.runs / "s3_submissions.jsonl").exists()
    assert not (tree.runs / "s3_jobs").exists() and not (tree.runs / "s3_nocal_plan.json").exists()
    assert len(list((tree.runs / "s3_plans").glob("*.json"))) == 1
    sacct = [c for c in tree.calls("sacct")]
    assert sacct and all("-S" in c for c in sacct)


def test_the_submit_says_yes_and_records(tree):
    tree.calib()
    res = tree.run(SUBMIT, dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr + res.stdout
    sb = tree.calls("sbatch")
    assert all(c[1] == "--parsable" for c in sb)  # revision 1 item 4
    assert [c[2] for c in sb] == ["--job-name=exp03-todo9-s3-b01", "--job-name=exp03-todo9-s3-fixed-mu0929-a",
                                  "--job-name=exp03-todo9-s3-fixed-mu0929-b", "--job-name=exp03-todo9-s3-fixed-mu0975-a", "--job-name=exp03-todo9-s3-fixed-mu0975-b",
                                  "--job-name=exp03-todo9-s3-b06", "--job-name=exp03-todo9-s3-b07"]
    assert sb[0][3] == "--time=8:00:00" and sb[0][4] == f"--comment={tree.head} s3 01"
    exp = dict(x.split("=", 1) for x in sb[0][5][len("--export=ALL,"):].split(","))
    assert exp["SUBMIT_COMMIT"] == tree.head and exp["CAP_H"] == "8"
    assert [c[3] for c in sb] == [f"--time={h}:00:00" for h in (8, 11, 12, 11, 12, 12, 3)]
    assert L.read_job_file(exp["S3_JOB_FILE"], exp["S3_JOB_SHA256"])
    lines = tree.subs()
    assert [x["kind"] for x in lines] == ["deferred"] + ["submitted"] * 7
    assert lines[0]["answer"] == "yes" and [x["job_id"] for x in lines[1:]] == [str(77000 + i) for i in range(7)]
    assert json.loads((tree.runs / "s3_nocal_plan.json").read_text()) == {"theta_nocal": "0.4983766898"}
    assert "AccrueTime of stream M's waiting jobs" in res.stdout
    # 9: neither theta nor the plan's SHA-256 in the display, the record, the job files, the plans kept or the inputs
    secrets = [T.THETA_MARK, P.sha256_file(tree.world.plan_files[1])]
    texts = [res.stdout, res.stderr, (tree.runs / "s3_submissions.jsonl").read_text(),
             (tree.runs / "s3_inputs.json").read_text()]
    texts += [x.read_text() for x in (tree.runs / "s3_jobs").glob("*.json")]
    texts += [x.read_text() for x in (tree.runs / "s3_plans").glob("*.json")]
    assert len(texts) == 4 + 7 + 2 and all(s not in t for s in secrets for t in texts)
    # the next run: the jobs wait in squeue, nothing is submittable
    tree.slurm.s3 = [(int(x["job_id"]), x["job_name"], "PENDING", f"{x['cap_h']}:00:00", None, 1) for x in lines[1:]]
    res = tree.run(SUBMIT, dry=False, stdin="yes\n")
    assert res.returncode == 1 and "nothing is submittable now" in res.stdout
    assert tree.subs()[-1]["kind"] == "refused" and tree.subs()[-1]["codes"] == ["8"]


def test_the_submit_records_an_answer_that_is_not_yes(tree):
    tree.calib()
    tree.slurm.pending_t12("w3")
    tree.slurm.others = [(5000, "q2", "RUNNING", 3)]
    res = tree.run(SUBMIT, dry=False, stdin="no\n")
    assert res.returncode == 1 and "nothing was submitted" in res.stdout
    (line,) = tree.subs()
    assert line["kind"] == "deferred" and line["answer"] == "no"
    assert {x["reason"] for x in line["runs"]} == {"window"} and tree.calls("sbatch") == []


def test_the_submit_refuses_and_records(tree):
    tree.calib()
    tree.slurm.pending_t12("w2")
    res = tree.run(SUBMIT, dry=False, stdin="yes\n")
    assert res.returncode == 1 and "REFUSED 5" in res.stdout
    (line,) = tree.subs()
    assert line["kind"] == "refused" and line["codes"] == ["5"] and line["runs"]
    res = tree.run(SUBMIT, dry=True)  # DRY_RUN records nothing, also a refusal
    assert res.returncode == 1 and len(tree.subs()) == 1
    res = tree.run(SUBMIT, dry=False, FAKE_CLUSTER="bridges2")
    assert res.returncode == 1 and "not anvil" in res.stderr and len(tree.subs()) == 1
    res = tree.run(SUBMIT, dry=False, MUONH_S3_MODE="adapt", stdin="yes\n")
    assert res.returncode == 1 and "REFUSED 1: the shell has MUONH_S3_MODE" in res.stdout
    res = tree.run(SUBMIT, dry=False, HOME=str(tree.tmp), stdin="yes\n")
    assert "REFUSED 1: the repository is" in res.stdout


def test_the_submit_stops_when_the_queue_changes_after_the_answer(tree):
    tree.calib()
    # sacct gives a new finished job between the two readings: the SU changed
    script = tree.bin / "sacct"
    more = ('Path(os.environ["FAKE_DIR"], "su").write_text(Path(os.environ["FAKE_DIR"], "su").read_text() + '
            '"9|exp03-todo9-s3-b99|COMPLETED|01:00:00|gres/gpu=1\\n") if "2026-11-17" in args else None\n    ')
    assert FAKE_CMD.count('out("r1" if') == 1
    script.write_text(FAKE_CMD.replace('out("r1" if', more + 'out("r1" if'))
    res = tree.run(SUBMIT, dry=False, stdin="yes\n")
    assert res.returncode == 1 and "changed after the answer" in res.stderr and tree.calls("sbatch") == []


def test_record_cancel_and_recover_routes(tree):
    tree.calib()
    res = tree.run(SUBMIT, dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    res = tree.run(SUBMIT, "--record-cancel", "77003", dry=False)
    assert res.returncode == 0 and tree.subs()[-1] == dict(tree.subs()[-1], kind="cancelled", job_id="77003")
    # a job made by hand with an existing job file: recover it from its comment
    jf = sorted((tree.runs / "s3_jobs").glob("*.json"))[0]
    shutil.copy(jf, tree.runs / "s3_jobs" / "09.json")
    (tree.fake / "sacct_j").write_text(f"77100|exp03-todo9-s3-b09|{tree.head} s3 09|2026-11-09T13:53:11|PENDING\n")
    res = tree.run(SUBMIT, "--record-recover", "77100", dry=False)
    assert res.returncode == 0, res.stderr
    assert tree.subs()[-1]["kind"] == "recovered" and tree.subs()[-1]["nn"] == "09"


# ----------------------------------------------------------------------------- 7. a job end to end

def made_up_job(tree, entries):
    data = dict(code_sha256=L.code_files(), runs=entries)
    assert L.job_problems(data) == []
    jobs = tree.runs / "s3_jobs"
    jobs.mkdir(exist_ok=True)
    path = jobs / "01.json"
    path.write_text(json.dumps(data, indent=1))
    os.chmod(path, 0o600)
    return path, P.sha256_file(path), L.job_cap_h([e["cap_s"] for e in entries])


def test_7_the_jobs_dry_run(tree):
    tree.calib()
    e = P.make_entry("adapt_up", "0950", tokens=L.T_FIRST, plan=(str(tree.world.plan_files[1]), 1))
    path, sha, cap = made_up_job(tree, [e])
    res = tree.run(SBATCH, CAP_H=str(cap), S3_JOB_FILE=str(path), S3_JOB_SHA256=sha, SUBMIT_COMMIT=tree.head,
                   SLURM_SUBMIT_DIR=str(tree.repo))
    assert res.returncode == 0, res.stderr + res.stdout
    line = [x for x in res.stdout.splitlines() if x.startswith(f"DRY_RUN: {e['label']} run")][0]
    words = shlex.split(line.split(" && env ", 1)[1])
    work = tree.project / "runs" / "exp03" / "exp03-todo9-s3-<name>_j<jobid>"
    env = dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--") and not w.startswith(">"))
    i = words.index(str(tree.project / "envs" / "soap" / "bin" / "torchrun"))
    assert words[i:] == [words[i], "--standalone", "--nproc_per_node=1", str(tree.repo / L.COPY_S3), ">",
                         f"{work}/{e['label']}/console.txt", "2>", f"{work}/{e['label']}/stderr.txt", "&"]
    work = tree.project / "runs" / "exp03" / "exp03-todo9-s3-<name>_j<jobid>"
    assert env == dict(L.run_env(e), SWEEP_OUT=f"{work}/{e['label']}/sweep",
                       TORCHINDUCTOR_CACHE_DIR=f"{work}/{e['label']}/inductor_cache",
                       TRITON_CACHE_DIR=f"{work}/{e['label']}/triton_cache", MUONH_S3_PLAN=e["plan_path"])
    assert "DRY_RUN: nothing was run" in res.stdout and list(tree.ledger.iterdir()) == []
    for bad, text in ((dict(S3_JOB_SHA256="0" * 64), "SHA-256 the job was given"), (dict(CAP_H=str(cap + 1)), f"CAP_H is {cap + 1}"),
                      (dict(SUBMIT_COMMIT="f" * 40), "is not SUBMIT_COMMIT"), (dict(PYTHONPATH="x"), "PYTHONPATH")):
        res = tree.run(SBATCH, **dict(dict(CAP_H=str(cap), S3_JOB_FILE=str(path), S3_JOB_SHA256=sha,
                                           SUBMIT_COMMIT=tree.head, SLURM_SUBMIT_DIR=str(tree.repo)), **bad))
        assert res.returncode == 1 and text in res.stderr + res.stdout, (bad, res.stderr)


def test_7_a_job_end_to_end_and_the_recheck_reads_it(tree, monkeypatch, capsys):
    """Job file -> the job (stand-in copies) -> run-start, run-finish, run-record, run-close; the run directories are
    <job dir>/<label>/ with sweep/ and closed.tgz, the fixed run's s2_check passes, and 11-4b's recheck reads the base
    level's first adapt_up and its ledger; the plan tool then takes its recheck_open.json (and refuses a rep_up's)."""
    tree.calib()
    plan1 = tree.world.plan_files[1]
    fixed = P.make_entry("fixed", "0950", batch=524288, steps=25, setting="dang")
    up = P.make_entry("adapt_up", "0950", tokens=L.T_FIRST, plan=(str(plan1), 1))
    path, sha, cap = made_up_job(tree, [up, fixed])
    res = tree.run(SBATCH, dry=False, CAP_H=str(cap), S3_JOB_FILE=str(path), S3_JOB_SHA256=sha,
                   SUBMIT_COMMIT=tree.head, SLURM_SUBMIT_DIR=str(tree.repo), SLURM_JOB_ID="88001",
                   SLURM_JOB_NAME="exp03-todo9-s3-b01", SLURM_CPUS_ON_NODE="12", FAKE_LIMIT=f"{cap}:00:00",
                   COPY_CODE=str(tree.repo / L.COPY_S2))
    assert res.returncode == 0, res.stderr[-3000:] + res.stdout[-3000:]
    work = tree.runs / "exp03-todo9-s3-b01_j88001"
    calls = [json.loads(x) for x in (tree.project / "torchrun_calls.txt").read_text().splitlines()]
    assert [Path(c["env"]["SWEEP_OUT"]).parent.name for c in calls] == [up["label"], fixed["label"]]
    assert all(Path(c["cwd"]).resolve() == work.resolve() for c in calls)
    recs = {r["run_label"]: r for r in L.load_runs(tree.ledger)}
    for e in (up, fixed):
        r = recs[e["label"]]
        assert r["status"] == "complete" and r["tree_clean_at_end"] is True and r["closed_sha256"], r["status_note"]
        assert Path(r["closed_path"]) == work / e["label"] / "closed.tgz"
        assert r["job_file_sha256"] == sha and r["submit_commit"] == tree.head and r["cluster"] == "anvil"
        assert r["role"] == f"step5_muonh_s3_{e['role']}" and r["wandb_group"] == "exp03-step5-muonh-s3"
    f = recs[fixed["label"]]
    assert f["check_exit"] == 0 and json.loads(Path(f["check_path"]).read_text())["verdict"] == "pass"
    assert f["method"] == "muonh_dang_tuned" and f["final_val_loss"] == 3.27912 and f["hparams_match"] is True
    assert abs(f["final_val_loss_full"] - f["final_val_loss"]) <= 5e-6 and P.fixed_point(f)["K"] == 25
    u = recs[up["label"]]
    assert u["plan_version"] == 1 and u["config"] == "adapt_up_mu0950" and u["final_val_loss"] == 3.27
    assert f["config"] == "fixed_mu0950" and f["repeat_of_config"] is None and f["plan_version"] is None
    assert P.copy_point(u)["T"] == L.T_FIRST
    with tarfile.open(u["closed_path"]) as tar:
        assert {f"sweep/{S3.ALG1_FILE}", f"sweep/{S3.PLAN_REF_FILE}", "sweep/metrics.jsonl"} <= set(tar.getnames())
    uploads = (tree.project / "upload_calls.txt").read_text().splitlines()
    assert len(uploads) == 2 and "upload_track3_muonh_wandb.py" in uploads[1] and "--attach" in uploads[1]
    # 11-4b's recheck on the run directory and its ledger
    bstar = tree.tmp / "bstar.json"
    bstar.write_text(json.dumps(dict(levels=[dict(level="0950", calibration_target_decision_61=dict(
        kind="point", tokens=524288.0))], rho_obs=[dict(level="0929", point=1.0566), dict(level="0975", point=0.9366)])))
    monkeypatch.setattr(CAL, "BSTAR_SHA256", P.sha256_file(bstar))
    out = tree.tmp / "recheck"
    code = CAL.main(["recheck", "--run-dir", str(work / up["label"]), "--run-ledger",
                     str(tree.ledger / f"{u['run_id']}.json"), "--plan", str(plan1), "--bstar", str(bstar), "--out",
                     str(out)])
    got = capsys.readouterr()
    assert code == 0, got.err
    opened = json.loads((out / "recheck_open.json").read_text())
    assert opened["run_id"] == u["run_id"] and opened["passed"] is True
    line = P.inputs_add(tree.world.inputs, recheck=out / "recheck_open.json")
    assert line["estimator"] == "muonh_up" and line["passed"] is True
    rep = dict(opened, run_id=L.run_id_of(f"rep_up_mu0950_T{L.T_FIRST}", 88001), estimator="muonh_up")
    (tree.tmp / "rep.json").write_text(json.dumps(rep))
    with pytest.raises(P.PlanError, match="not the base level's first"):
        P.inputs_add(tree.world.inputs, recheck=tree.tmp / "rep.json")
    # status
    rows = L.run_status_rows(tree.ledger)
    assert {r["role"] for r in rows} == {"adapt_up", "fixed"} and all(r["calibration_run"] == "no" for r in rows)
    # 9: no marker of n, m, theta or the plan's SHA-256 in what is open
    secrets = [T.THETA_MARK, T.NM_MARK, P.sha256_file(plan1)]
    opened_texts = [(tree.ledger / f"{r['run_id']}.json").read_text() for r in recs.values()]
    opened_texts += [res.stdout, res.stderr, path.read_text(), json.dumps(L.wandb_config(u)),
                     json.dumps(rows, default=str), (out / "recheck_open.json").read_text()]
    opened_texts += [p.read_text() for p in (work / up["label"] / "sweep").glob("*")
                     if p.name in ("hparams.json", "summary.json", S3.SUMMARY_FILE, S3.STEPS_FILE)]
    for s in secrets:
        assert all(s not in t for t in opened_texts), s
    # a time limit too short for the second run: it is not started and gets no ledger
    path2 = tree.runs / "s3_jobs" / "02.json"
    path2.write_text(path.read_text())
    os.chmod(path2, 0o600)
    res = tree.run(SBATCH, dry=False, CAP_H=str(cap), S3_JOB_FILE=str(path2), S3_JOB_SHA256=P.sha256_file(path2),
                   SUBMIT_COMMIT=tree.head, SLURM_SUBMIT_DIR=str(tree.repo), SLURM_JOB_ID="88002",
                   SLURM_JOB_NAME="exp03-todo9-s3-b02", SLURM_CPUS_ON_NODE="12", FAKE_LIMIT=f"{cap}:00:00",
                   COPY_CODE=str(tree.repo / L.COPY_S2), SECONDS=str(cap * 3600 - up["cap_s"] + 60))
    assert res.returncode == 1, res.stderr
    assert f"----- {up['label']}: not started" in res.stdout and f"----- {fixed['label']}: not started" in res.stdout
    assert not [r for r in L.load_runs(tree.ledger) if r["job_id"] == "88002"]


def test_7_run_start_refusals(tree):
    tree.calib()
    plan1 = tree.world.plan_files[1]
    up = P.make_entry("adapt_up", "0950", tokens=L.T_FIRST, plan=(str(plan1), 1))
    nocal = P.make_entry("nocal_up", "0950", tokens=L.T_FIRST, plan=(str(tree.runs / L.NOCAL_PLAN), None))
    path, sha, cap = made_up_job(tree, [up, nocal])
    work = tree.runs / "exp03-todo9-s3-b01_j5"
    (work / "data").mkdir(parents=True)
    (work / "data" / "fineweb10B").symlink_to(tree.data)
    (work / "pip.txt").write_text("x\n")

    def start(index, **kw):
        e = [up, nocal][index]
        args = dict(env=dict(L.run_env(e), **L.path_env(e, work / e["label"])), gpu_clock_query="q")
        args.update(kw)
        return L.run_start_record(tree.ledger, path, sha, index, "5", "exp03-todo9-s3-b01", "c" * 40, "c" * 40,
                                  "H100", cap, tree.manifest, {"torch": "x"}, work / "pip.txt", work / e["label"],
                                  "host", **args)

    rec = start(0)
    assert rec["plan_version"] == 1 and "plan_sha256" not in json.dumps(rec) and T.THETA_MARK not in json.dumps(rec)
    os.chmod(plan1, 0o644)
    with pytest.raises(L.LedgerError, match="readable by its owner only"):
        start(0)
    os.chmod(plan1, 0o600)
    with pytest.raises(L.LedgerError, match="these differ"):
        start(0, env=dict(L.run_env(up), **L.path_env(up, work / up["label"]), MUONH_S3_PROBE="off"))
    with pytest.raises(L.LedgerError, match="cannot be read"):
        start(1)  # no s3_nocal_plan.json yet
    P.nocal_plan(tree.runs / L.NOCAL_PLAN)
    assert start(1)["plan_version"] is None
    (tree.runs / L.NOCAL_PLAN).write_text(json.dumps({"theta_nocal": "0.5"}))
    with pytest.raises(L.LedgerError, match="is not sec. 2's"):
        start(1)
    with pytest.raises(L.LedgerError, match="SHA-256 the job was given"):
        L.run_start_record(tree.ledger, path, "0" * 64, 0, "5", "exp03-todo9-s3-b01", "c" * 40, "c" * 40, "H100",
                           cap, tree.manifest, {}, work / "pip.txt", work / up["label"], "h")
    with pytest.raises(L.LedgerError, match="time limit"):
        L.run_start_record(tree.ledger, path, sha, 0, "5", "exp03-todo9-s3-b01", "c" * 40, "c" * 40, "H100",
                           cap + 1, tree.manifest, {}, work / "pip.txt", work / up["label"], "h")
    with pytest.raises(L.LedgerError, match="not the commit"):
        L.run_start_record(tree.ledger, path, sha, 0, "5", "exp03-todo9-s3-b01", "c" * 40, "d" * 40, "H100",
                           cap, tree.manifest, {}, work / "pip.txt", work / up["label"], "h")
    L.run_start(tree.ledger, rec)
    with pytest.raises(L.LedgerError, match="is running in"):
        start(0)


# ----------------------------------------------------------------------------- revision 1 (items 2-4)

def test_rev1_6_is_the_180_su_only_and_unreadable_lines_are_6_unreadable(dec):
    dec.slurm.s3 = [(2001, "exp03-todo9-s3-b01", "COMPLETED", None, "7-12:00:00", 1)]  # 180 SU spent
    d = dec.decide()
    assert codes(d) == ["6"]
    dec.slurm.texts_orig = dec.slurm.texts
    dec.slurm.texts = lambda: dict(dec.slurm.texts_orig(), su="2001|exp03-todo9-s3-b01|COMPLETED|bad|gres/gpu=1\n")
    d = dec.decide()
    assert codes(d) == ["6_unreadable"] and d["jobs"] == []
    dec.slurm.texts = dec.slurm.texts_orig
    d = dec.decide(failed=["6_unreadable sacct -S 2026-11-17 failed", "5 scontrol show job 9 failed"])
    assert codes(d) == ["5", "6_unreadable"]
    # the refused line: every code of the attempt, and each submittable run with its label, unit and codes
    path = dec.w.tmp / "d.json"
    path.write_text(json.dumps(d))
    P.record(argparse.Namespace(submissions=str(dec.w.subs), what="refused", decision=str(path), now=None))
    line = P.read_submissions(dec.w.subs)[-1]
    assert line["codes"] == ["5", "6_unreadable"] and line["runs"]
    assert all(set(x) == {"label", "unit", "codes"} and x["codes"] == ["5", "6_unreadable"] for x in line["runs"])
    assert {x["unit"] for x in line["runs"]} >= {"adapt_up_mu0950", "fixed_mu0929_B131072", "nocal_s1_mu0950"}


@pytest.mark.parametrize("out, ok", [("{n}", True), ("{n};anvil", True), ("Submitted batch job {n}", False),
                                     ("{n}\nwarning: x", False), ("", False)])
def test_rev1_sbatch_parsable_output(tree, out, ok):
    """Revision 1 item 4: one line of the job id (";<cluster>" after it allowed); otherwise the submit stops without a
    submitted line, prints the steps of --record-recover and submits no later job."""
    tree.calib()
    res = tree.run(SUBMIT, dry=False, stdin="yes\n", FAKE_SBATCH_OUT=out)
    subs = [x for x in tree.subs() if x["kind"] == "submitted"]
    if ok:
        assert res.returncode == 0, res.stderr
        assert [x["job_id"] for x in subs] == [str(77000 + i) for i in range(7)]
    else:
        assert res.returncode == 1 and "not one line of the job id" in res.stderr and "--record-recover" in res.stderr
        assert subs == [] and len(tree.calls("sbatch")) == 1


def test_rev1_record_ack_route(tree):
    tree.calib()
    w = tree.world
    w.ledger = tree.ledger
    w.copy_ledger(f"simple_mu0975_T{L.T_FIRST}", 501, status="failed", diverged=True, L_=float("nan"))
    res = tree.run(SUBMIT, "--record-ack", "simple_mu0929", "not diverged", dry=False)
    assert res.returncode == 1 and "an ack is for a diverged or cannot_plan unit only" in res.stderr
    res = tree.run(SUBMIT, "--record-ack", "simple_mu0931", "x", dry=False)
    assert res.returncode == 1 and "usage" in res.stderr
    res = tree.run(SUBMIT, "--record-ack", "simple_mu0975", "the user: a node fault, the level is settled", dry=False)
    assert res.returncode == 0, res.stderr
    (line,) = tree.subs()
    assert line["kind"] == "ack" and line["unit"] == "simple_mu0975" and line["state"] == "diverged"
    assert line["why"].startswith("the user") and line["time_est"].endswith("EST") and line["time_utc"].endswith("UTC")
    res = tree.run(SUBMIT, dry=True)
    assert "simple_mu0975: diverged" in res.stdout and "STOP" not in res.stdout


def test_rev1_run_record_invalid_by_run_rid(tree, monkeypatch):
    tree.calib()
    w = tree.world
    w.ledger = tree.ledger
    rec = w.copy_ledger(f"adapt_up_mu0950_T{L.T_FIRST}", 501, last=L.T_FIRST - 65536)
    monkeypatch.setattr(L.SL, "add_wandb_tag", lambda ids: ["W&B is not reachable (made up)"])
    code = L.main(["run-record", "--run-rid", rec["run_id"], "--ledger-dir", str(tree.ledger), "--invalid",
                   "its last eval is not at T"])
    got = json.loads((tree.ledger / f"{rec['run_id']}.json").read_text())
    assert code == 0 and got["invalid"] is True and got["invalid_reason"] == "its last eval is not at T"
    assert got["invalidated_at"] and L.main(["run-record", "--run-id", rec["run_id"], "--ledger-dir", str(tree.ledger),
                                             "--invalid", "again"]) == 1
    assert L.main(["run-record", "--run-id", rec["run_id"], "--ledger-dir", str(tree.ledger), "--invalid", "x",
                   "--check-exit", "0"]) == 1


# ----------------------------------------------------------------------------- revision 2

def test_rev2_the_first_wave_in_the_window(dec):
    """D-a and D-b: w3 and h3 wait, no other GPU: job M (8 h), the four fixed jobs and job R (12 h) take the 6 GPUs;
    nocal_s1's job, cut from R at 12 h, is deferred (window) to the next submission."""
    dec.slurm.pending_t12("w3", "h3")
    d = dec.decide()
    assert d["refused"] is None and d["r1"]["window"] is True and d["r1"]["other_gpus"] == 0
    assert [(j["kind"], j["name"], j["cap_h"]) for j in d["jobs"]] == [
        ("M", None, 8), ("fixed", "exp03-todo9-s3-fixed-mu0929-a", 11), ("fixed", "exp03-todo9-s3-fixed-mu0929-b", 12),
        ("fixed", "exp03-todo9-s3-fixed-mu0975-a", 11), ("fixed", "exp03-todo9-s3-fixed-mu0975-b", 12), ("R", None, 12)]
    assert [e["label"] for e in d["jobs"][5]["entries"]] == [
        f"simple_mu0950_T{L.T_FIRST}", f"adapt_s1_mu0950_T{L.T_FIRST}", f"simple_mu0929_T{L.T_FIRST}",
        f"simple_mu0975_T{L.T_FIRST}", f"nocal_up_mu0950_T{L.T_FIRST}"]
    assert d["deferred"] == [dict(label=f"nocal_s1_mu0950_T{L.T_FIRST}", unit="nocal_s1_mu0950", reason="window")]
    # the job files of the fixed jobs: five runs each, in the order of the ten
    for j, (lv, part) in zip(d["jobs"][1:5], [(lv, x) for lv in L.MAIN_LEVELS for x in P.PARTS]):
        ten = [f"fixed_mu{lv}_B{b}_K{k}" for b, k in P.FIRST_TEN[lv]]
        assert [e["label"] for e in j["entries"]] == (ten[:5] if part == "a" else ten[5:])
        assert L.job_problems(dict(code_sha256=d["checks"]["code_sha256"], runs=j["entries"])) == []
    # a job over 12 h is refused by the job file's check (as the job's)
    ten = [P.make_entry("fixed", "0975", batch=b, steps=k, setting=L.fixed_setting("0975", b))
           for b, k in P.FIRST_TEN["0975"]]
    assert any("above 12 h" in x for x in L.job_problems(dict(code_sha256=d["checks"]["code_sha256"], runs=ten)))
    for name, ok in (("exp03-todo9-s3-fixed-mu0929-a", True), ("exp03-todo9-s3-fixed-mu0975-b-r2", True),
                     ("exp03-todo9-s3-fixed-mu0929", False), ("exp03-todo9-s3-fixed-mu0929-r1", False)):
        assert bool(L.JOB_NAME_RUN.fullmatch(name)) is ok, name


def test_rev2_record_retry_route(tree):
    tree.calib()
    w = tree.world
    w.subs = tree.runs / "s3_submissions.jsonl"
    e = T.entry("adapt_up", "0950", version=1, path=str(w.plan_files[1]))
    w.head = tree.head
    w.submit(401, [e])
    w.submit(402, [dict(e, retry_of=L.run_id_of(e["label"], 401))])
    res = tree.run(SUBMIT, dry=True)
    assert res.returncode == 1 and "REFUSED 8" in res.stdout and "--record-retry " + e["label"] in res.stdout
    res = tree.run(SUBMIT, "--record-retry", f"adapt_up_mu0929_T{L.T_FIRST}", "x", dry=False)
    assert res.returncode == 1 and "not stopped as lost twice" in res.stderr
    res = tree.run(SUBMIT, "--record-retry", "adapt_up_mu0950", "x", dry=False)
    assert res.returncode == 1 and "usage" in res.stderr
    res = tree.run(SUBMIT, "--record-retry", e["label"], "the user: the plan file was missing, now made", dry=False)
    assert res.returncode == 0, res.stderr
    line = tree.subs()[-1]
    assert line["kind"] == "retry_ok" and line["label"] == e["label"] and line["why"].startswith("the user")
    res = tree.run(SUBMIT, dry=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr


# ----------------------------------------------------------------------------- revision 4

@pytest.mark.parametrize("name, level, part, keep", [("exp03-todo9-s3-fixed-mu0929-a", "0929", "a", 5),
                                                     ("exp03-todo9-s3-fixed-mu0975-b-r1", "0975", "b", 3)])
def test_rev4_the_job_runs_the_names_of_the_fixed_jobs(tree, name, level, part, keep):
    """Item 6: todo9_s3_anvil.sbatch with DRY_RUN and the job name of a fixed job (-a, and a retry -b-r1 of the last
    three runs of b) passes; the name of one job for the ten (before revision 2) does not."""
    tree.calib()
    ten = [P.make_entry("fixed", level, batch=b, steps=k, setting=L.fixed_setting(level, b))
           for b, k in P.FIRST_TEN[level]]
    entries = (ten[:5] if part == "a" else ten[5:])[-keep:]
    if name.endswith("-r1"):
        entries = [dict(e, retry_of=L.run_id_of(e["label"], 77002)) for e in entries]
    assert L.first_ten_part(entries) == (level, part)
    path, sha, cap = made_up_job(tree, entries)
    env = dict(CAP_H=str(cap), S3_JOB_FILE=str(path), S3_JOB_SHA256=sha, SUBMIT_COMMIT=tree.head,
               SLURM_SUBMIT_DIR=str(tree.repo))
    res = tree.run(SBATCH, SLURM_JOB_NAME=name, **env)
    assert res.returncode == 0, res.stderr + res.stdout[-2000:]
    assert f"({name})" in res.stdout and "DRY_RUN: nothing was run" in res.stdout
    assert [x.split()[1] for x in res.stdout.splitlines() if x.startswith("DRY_RUN: fixed_mu") and " run (" in x] == [
        e["label"] for e in entries]
    res = tree.run(SBATCH, SLURM_JOB_NAME=f"exp03-todo9-s3-fixed-mu{level}", **env)
    assert res.returncode == 1 and "the job name is" in res.stderr + res.stdout


def test_rev4_the_12_hour_check_is_for_jobs_m_and_r_only(monkeypatch):
    """Item 1: with sec. 6's 600 s raised (made up) so that 0975's job b needs 13 h, its job file passes (24 h for a job
    of the first ten) and a job M or R of 13 h is refused; the kind is told by the runs."""
    monkeypatch.setattr(L, "START_SECONDS", 700)
    code = L.code_files()
    ten = [P.make_entry("fixed", "0975", batch=b, steps=k, setting=L.fixed_setting("0975", b))
           for b, k in P.FIRST_TEN["0975"]]
    b = ten[5:]
    assert L.job_cap_h([e["cap_s"] for e in b]) == 13 and L.first_ten_part(b) == ("0975", "b")
    assert L.job_problems(dict(code_sha256=code, runs=b)) == []
    retry = [dict(e, retry_of=L.run_id_of(e["label"], 77002)) for e in b[1:]]
    assert L.first_ten_part(retry) == ("0975", "b") and L.job_problems(dict(code_sha256=code, runs=retry)) == []
    copies = [T.entry("adapt_up", lv) for lv in L.LEVEL_ORDER] + [T.entry("rep_up", lv) for lv in ("0950", "0929")]
    assert L.job_cap_h([e["cap_s"] for e in copies]) == 13 and L.first_ten_part(copies) is None
    assert [x for x in L.job_problems(dict(code_sha256=code, runs=copies)) if "above 12 h (a job M or R" in x]
    # not a job of the first ten: fixed runs with a run of another kind, of both parts, out of order, or additions
    k_rule = P.make_entry("fixed", "0975", batch=131072, steps=14000, setting=L.fixed_setting("0975", 131072))
    for runs in (b + copies[:1], ten[4:6], b[::-1], [k_rule] + ten[:1]):
        assert L.first_ten_part(runs) is None
    assert any("above 12 h (a job M or R" in x for x in L.job_problems(dict(code_sha256=code, runs=b + copies[:1])))
    # all ten in one job (before revision 2): not a job of -a or -b, so the 12 h of a job M or R
    assert any("above 12 h" in x for x in L.job_problems(dict(code_sha256=code, runs=ten)))


@pytest.mark.parametrize("i", [0, 1, 2])
def test_rev4_a_record_heading_starting_with_one_of_the_three_is_refused(dec, i):
    """Item 3: a record's section whose heading starts with one of the three headings makes that heading's line not
    one; the refusal shows where records go and the rule for their headings. A commit git cannot read shows neither."""
    dec.w.submit(1, [T.entry("adapt_up", "0950")])
    subs = P.read_submissions(dec.w.subs)
    text = (dec.repo / P.TODO9).read_text()
    head = P.TODO9_HEADS[i]
    (dec.repo / P.TODO9).write_text(text + f"\n{head}の記録（作り物）\n\n- 1行目\n")
    got = P.todo9_check(dec.repo, subs)
    assert len(got) == 1 and head in got[0] and "has not exactly one line" in got[0]
    assert "as a new '## ' section" in got[0] and "does not start with any of the three headings" in got[0]
    (dec.repo / P.TODO9).write_text(text)
    got = P.todo9_check(dec.repo, [dict(subs[0], head="f" * 40)])
    assert len(got) == 1 and "cannot be read" in got[0] and "'## '" not in got[0] and "heading" not in got[0]


# ----------------------------------------------------------------------------- fix 5

def test_fix5_d_the_decision_with_a_waiting_run_of_the_base_interval(dec):
    """(d) The submit's decision while the base level's interval run (1/2x, in job b02) waits in the queue: the plan is
    made (no refusal 8 for it), its batch waits and the run is in no new job."""
    dec.w.interval(262144)
    e = T.entry("fixed", "0950", B=262144, K=6500)
    assert e["label"] in T.labels(dec.w.plan())
    dec.w.submit(4102, [e], name="exp03-todo9-s3-b02")
    dec.slurm.s3.append((4102, "exp03-todo9-s3-b02", "PENDING", f"{L.job_cap_h([e['cap_s']])}:00:00", None, 1))
    d = dec.decide()
    assert d["refused"] is None, d["refused"]
    assert [x for x in d["summary"] if x.startswith("  fixed 0950 B 262144: wait")]
    assert f"waiting: {L.run_id_of(e['label'], 4102)}" in d["summary"]
    assert e["label"] not in [x["label"] for j in d["jobs"] for x in j["entries"]] and d["jobs"]


# ----------------------------------------------------------------------------- revision 5 (fix 6): every line runs

def test_rev5_any_exception_of_the_plan_is_refusal_8(dec, monkeypatch):
    """Item 1: an exception of any type while the plan is made (here a made-up NameError from evaluate) is refused as 8
    with its type and text, and recorded so; nothing is submitted."""
    def broken(*a, **kw):
        raise NameError("name 'made_up' is not defined")

    monkeypatch.setattr(P, "evaluate", broken)
    d = dec.decide()
    assert "8" in codes(d) and d["jobs"] == [] and d["summary"] == []
    assert "the plan cannot be made: NameError: name 'made_up' is not defined" in d["refused"]["why"]["8"]
    path = dec.w.tmp / "d.json"
    path.write_text(json.dumps(d))
    P.record(argparse.Namespace(submissions=str(dec.w.subs), what="refused", decision=str(path), now=None))
    line = P.read_submissions(dec.w.subs)[-1]
    assert line["kind"] == "refused" and "8" in line["codes"] and any("NameError" in w for w in line["why"]["8"])


@pytest.mark.parametrize("case, text", [
    ("differ", "RUN1_SAME ['scripts/track3_sweep37_tuned.py'] differ from (or are missing in) " + P.RUN1_LEDGER),
    ("unreadable", f"the ledger {P.RUN1_LEDGER} cannot be read (JSONDecodeError)"),
    ("missing", f"the ledger {P.RUN1_LEDGER} cannot be read (FileNotFoundError)"),
    ("no_code", f"the ledger {P.RUN1_LEDGER} has no code_sha256")])
def test_rev5_the_code_check_against_job_49993242s_ledger(dec, case, text):
    """Sec. 7 item 2 (1): RUN1_SAME against the Bridges-2 copy's ledger of job 49993242: a file that differs, a ledger
    that cannot be read or has no code_sha256: refusal 2."""
    path = dec.backup / P.RUN1_LEDGER
    rec = json.loads(path.read_text())
    if case == "differ":
        rec["code_sha256"][S2.RUN1_SAME[0]] = "0" * 64
        path.write_text(json.dumps(rec))
    elif case == "unreadable":
        path.write_text("{not json")
    elif case == "missing":
        path.unlink()
    else:
        path.write_text(json.dumps(dict(run_id=rec["run_id"])))
    bad, _, _ = P.code_checks(dec.repo, dec.backup)
    assert bad == [text]
    d = dec.decide()
    assert codes(d) == ["2"] and d["refused"]["why"]["2"] == [text] and d["jobs"] == []


def test_rev5_other_jobs_in_sacct_and_squeue_are_skipped(dec):
    """r1_check and su_used read only their own lines: the comparison's t12s33- jobs, jobs of other names, lines that
    are short, without a job id or empty, change neither R1 nor the SU; a finished stage-3 job counts its elapsed."""
    base = dec.decide()
    assert base["refused"] is None and base["su"]["finished"] == 0
    noise_r1 = "\nabc|t12s33-w1|COMPLETED|2026-11-17T01:00:00\n5100|exp03-other-job|COMPLETED|2026-11-17T01:00:00\n" \
               "5101|t12s33-xx|COMPLETED|2026-11-17T01:00:00\nshort|line\n"
    noise_su = "\n6000|t12s33-w1|COMPLETED|10:00:00|cpu=12,gres/gpu=1\n6001|other-job|COMPLETED|10:00:00|gres/gpu=1\n" \
               "6002|exp03-todo9-s3-b01|COMPLETED\nxyz|exp03-todo9-s3-b01|COMPLETED|10:00:00|gres/gpu=1\n" \
               "2000|exp03-todo9-s3-b01|COMPLETED|02:00:00|cpu=12,mem=240000M,node=1,billing=1,gres/gpu=1\n"
    orig = dec.slurm.texts
    dec.slurm.texts = lambda: dict(orig(), r1=orig()["r1"] + noise_r1, su=orig()["su"] + noise_su,
                                   gpus=orig()["gpus"] + "\n   \n")
    dec.w.submit(2000, [T.entry("adapt_up", "0975")], name="exp03-todo9-s3-b01")
    d = dec.decide()
    assert d["refused"] is None, d["refused"]
    assert d["r1"] == base["r1"] and d["su"]["finished"] == 2.0
    assert [r["job"] for r in d["su"]["rows"]] == ["2000"]


def test_rev5_a_queued_job_whose_time_or_gpus_cannot_be_read():
    """su_used: a stage-3 job in squeue whose --time is not a Slurm time, or whose GPUs squeue -O did not give, is a
    problem (6_unreadable), not 0 SU."""
    limits = "7000 exp03-todo9-s3-b07 UNLIMITED\n7001 exp03-todo9-s3-b08 3:00:00\n7002 exp03-todo9-s3-b09 2:00:00\n"
    finished, queued, problems, rows = P.su_used("", limits, {"7000": 1, "7002": 1})
    assert finished == 0 and queued == 2.0 and [r["job"] for r in rows] == ["7002"]
    assert problems == ["the queued exp03-todo9-s3-b07 (job 7000): its --time 'UNLIMITED' or its GPUs cannot be read",
                        "the queued exp03-todo9-s3-b08 (job 7001): its --time '3:00:00' or its GPUs cannot be read"]


def test_rev5_the_backstops_of_the_su_and_the_job_file(dec, monkeypatch, tmp_path):
    """decide's checks after the choice, reached here by a made-up choice: the jobs over 180 SU (refusal 6) and a job
    whose file would be refused (refusal 8); job_file refuses that job too."""
    dec.slurm.s3.append((2000, "exp03-todo9-s3-b01", "COMPLETED", None, "178:00:00", 1))  # 2 SU left
    dec.w.submit(2000, [T.entry("adapt_up", "0975")], name="exp03-todo9-s3-b01")
    assert any("no run is chosen" in w for w in dec.decide()["refused"]["why"]["6"])  # the real choice cuts at SU
    monkeypatch.setattr(P, "choose", lambda items, *a: (items, []))
    d = dec.decide()
    assert "6" in codes(d) and "the jobs would exceed 180 SU" in d["refused"]["why"]["6"] and d["jobs"]
    dec.slurm.s3.clear()
    bad = lambda items, *a: ([dict(items[0], entries=[dict(items[0]["entries"][0], cap_s=1)])], [])  # noqa: E731
    monkeypatch.setattr(P, "choose", bad)
    d = dec.decide()
    assert codes(d) == ["8"] and any(w.startswith("a job file would be refused: ") and "cap_s 1 is not sec. 6's" in w
                                     for w in d["refused"]["why"]["8"])
    with pytest.raises(P.PlanError, match="the job file would be refused: .*cap_s 1"):
        P.job_file(d, 0, None, [], out=str(tmp_path / "job.json"))
    assert not (tmp_path / "job.json").exists()


def test_rev5_record_and_job_file_refusals(dec, tmp_path, capsys):
    """record: refused with a decision that has no refusal; recovered with a comment not '<HEAD> s3 <NN>', a name not
    exp03-todo9-s3-*, or an NN in the record already. main job-file without --jobs-dir and --submissions or --out."""
    d = dec.decide()
    path = dec.w.tmp / "d.json"
    path.write_text(json.dumps(d))
    with pytest.raises(P.PlanError, match="the decision has no refusal"):
        P.record(argparse.Namespace(submissions=str(dec.w.subs), what="refused", decision=str(path), now=None))
    nn, name, cap_h, jf, sha = P.job_file(d, 0, dec.w.jobs, P.read_submissions(dec.w.subs))
    P.record(argparse.Namespace(submissions=str(dec.w.subs), what="submitted", decision=str(path), index=0,
                                job_id=9000, job_file=str(jf), nn=nn, name=name, now=None))
    rec = dict(submissions=str(dec.w.subs), what="recovered", job_id=9100, name=name, jobs_dir=str(dec.w.jobs),
               now=None)
    for comment, nm in ((f"{dec.head} s3", name), (f"{dec.head[:7]} s3 {nn}", name), (f"{dec.head} s3 {nn}", "x-b01")):
        with pytest.raises(P.PlanError, match=r"is not '<HEAD> s3 <NN>' or its name"):
            P.record(argparse.Namespace(**dict(rec, comment=comment, name=nm)))
    with pytest.raises(P.PlanError, match=f"NN {nn} is in s3_submissions.jsonl already"):
        P.record(argparse.Namespace(**dict(rec, comment=f"{dec.head} s3 {nn}")))
    assert [x["kind"] for x in P.read_submissions(dec.w.subs)] == ["submitted"]
    assert P.main(["job-file", "--decision", str(path), "--index", "0"]) == 1
    err = capsys.readouterr().err
    assert "ERROR: PlanError: job-file takes --jobs-dir and --submissions, or --out (DRY_RUN)" in err


# ----------------------------------------------------------------------------- revision 5: the ledger's and calib's
# functions of 11-4c, every line

def test_rev5_ledger_names_entries_and_job_files(tmp_path):
    with pytest.raises(L.LedgerError, match="the job id must be digits, not '12a'"):
        L.run_id_of("adapt_up_mu0950_T1703936000", "12a")
    with pytest.raises(L.LedgerError, match="characters, at most"):
        L.run_id_of("x" * 200, 1)
    up = T.entry("adapt_up", "0950")
    assert L.entry_problems("x") == ["a run is not an object"]
    assert L.entry_problems(dict(up, role="made_up")) == ["unknown role 'made_up'"]
    assert L.entry_problems(dict(up, level="0931")) == ["unknown level '0931'"]
    rep = T.entry("rep_up", "0950")
    assert f"rep_up runs T {L.T_FIRST}, not {L.T_FIRST + L.T_UNIT}" in L.entry_problems(
        dict(rep, tokens=L.T_FIRST + L.T_UNIT))
    nocal = P.make_entry("nocal_up", "0950", tokens=L.T_FIRST, plan=("/p/" + L.NOCAL_PLAN, None))
    assert L.entry_problems(dict(nocal, plan_path="/p/other.json")) == [f"nocal_up's plan is {L.NOCAL_PLAN}"]
    # first_ten_part: the base level has no first ten, and one job holds one level
    base = [P.make_entry("fixed", "0950", batch=b, steps=k, setting=L.fixed_setting("0950", b))
            for b, k in L.FIRST_TEN["0929"][:2]]
    ten = [P.make_entry("fixed", "0929", batch=b, steps=k, setting=L.fixed_setting("0929", b))
           for b, k in L.FIRST_TEN["0929"]]
    assert L.first_ten_part(base) is None and L.first_ten_part(ten[:1] + base[1:]) is None
    assert L.first_ten_part([]) is None and L.first_ten_part(ten[:5]) == ("0929", "a")
    code = L.code_files()
    for runs in ([], "runs"):
        assert L.job_problems(dict(code_sha256=code, runs=runs)) == ["runs is not a list of runs"]
    # read_job_file: missing, not JSON, refused by its check
    with pytest.raises(L.LedgerError, match=r"cannot be read \(FileNotFoundError\)"):
        L.read_job_file(tmp_path / "none.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(L.LedgerError, match="is not JSON"):
        L.read_job_file(bad)
    bad.write_text(json.dumps(dict(code_sha256=code)))
    with pytest.raises(L.LedgerError, match="the job file's fields are not"):
        L.read_job_file(bad)
    # plan_problems: a copy's plan that is not there
    assert L.plan_problems(dict(up, plan_path=str(tmp_path / "s3_plan_v1.json"))) == [
        f"the plan {tmp_path / 's3_plan_v1.json'} is missing (FileNotFoundError)"]
    # load_runs: the check job's ledgers (not a stage-3 run's run_id) are not read
    (tmp_path / "ledger").mkdir()
    (tmp_path / "ledger" / f"{L.run_id('det_s2', 5)}.json").write_text("{not json")
    assert L.load_runs(tmp_path / "ledger") == []


class Started:
    """A job of tree (job 6, exp03-todo9-s3-b01) whose runs are started: their ledgers say running."""

    def __init__(self, tree, entries):
        self.tree, self.entries = tree, entries
        self.path, self.sha, self.cap = made_up_job(tree, entries)
        self.work = tree.runs / "exp03-todo9-s3-b01_j6"
        (self.work / "data").mkdir(parents=True)
        (self.work / "data" / "fineweb10B").symlink_to(tree.data)
        (self.work / "pip.txt").write_text("x\n")
        self.rid = []
        for i, e in enumerate(entries):
            rec = self.record(i)
            L.run_start(tree.ledger, rec)
            self.rid.append(rec["run_id"])

    def record(self, index, **kw):
        e = self.entries[min(index, len(self.entries) - 1)]  # an index past the runs uses the last run's settings
        args = dict(index=index, job_name="exp03-todo9-s3-b01", run_dir=self.work / e["label"],
                    env=dict(L.run_env(e), **L.path_env(e, self.work / e["label"])), gpu_clock_query="q")
        args.update(kw)
        return L.run_start_record(self.tree.ledger, self.path, self.sha, args.pop("index"), "6", args.pop("job_name"),
                                  "c" * 40, "c" * 40, "H100", self.cap, self.tree.manifest, {"torch": "x"},
                                  self.work / "pip.txt", args.pop("run_dir"), "host", **args)

    def ledger(self, i):
        return json.loads((self.tree.ledger / f"{self.rid[i]}.json").read_text())

    def edit(self, i, **fields):
        path = self.tree.ledger / f"{self.rid[i]}.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), **fields)))

    def console(self, i, text):
        run = self.work / self.entries[i]["label"]
        run.mkdir(parents=True, exist_ok=True)
        (run / "console.txt").write_text(text)


def started(tree, n_fixed=5):
    tree.calib()
    up = P.make_entry("adapt_up", "0950", tokens=L.T_FIRST, plan=(str(tree.world.plan_files[1]), 1))
    fixed = [P.make_entry("fixed", "0950", batch=524288, steps=25 * (i + 1), setting="dang") for i in range(n_fixed)]
    return Started(tree, [up] + fixed)


def test_rev5_run_start_refusals_of_the_job_and_the_run(tree, monkeypatch):
    s = started(tree, n_fixed=1)
    with pytest.raises(L.LedgerError, match="the job file has 2 runs; there is no run 2"):
        s.record(2)
    with pytest.raises(L.LedgerError, match=r"the job name 'exp03-todo9-s3-fixed-mu0929' is not exp03-todo9-s3-b<NN>"):
        s.record(1, job_name="exp03-todo9-s3-fixed-mu0929")
    with pytest.raises(L.LedgerError, match="the run directory is <runs>/exp03-todo9-s3-b01_j6/"):
        s.record(1, run_dir=s.work / "elsewhere")
    with pytest.raises(L.LedgerError, match="CUBLAS_WORKSPACE_CONFIG is ':4096:8'; stage 3 runs in the normal mode"):
        s.record(1, cublas=":4096:8")
    now = L.code_files()
    monkeypatch.setattr(L, "code_files", lambda: dict(now, **{L.COPY_S3: "0" * 64}))
    with pytest.raises(L.LedgerError, match=rf"the code differs from the job file's .*\['{L.COPY_S3}'\]"):
        s.record(1)


def test_rev5_run_finish_branches(tree):
    """--not-started and its refusals, a finish without --torchrun-exit, a second finish, a copy run stopped by the
    time limit, fixed runs whose console names no log, a log that cannot be read or holds two trials (failed, with
    torchrun's exit), and a ledger that holds a closed field."""
    s = started(tree)
    up, fx = 0, [1, 2, 3, 4, 5]
    with pytest.raises(L.LedgerError, match="--not-started takes no --torchrun-exit"):
        L.run_finish(tree.ledger, s.rid[fx[0]], torchrun_exit=0, not_started=True)
    s.console(fx[0], "logs/x.txt\n")
    with pytest.raises(L.LedgerError, match="exists, so the copy was started"):
        L.run_finish(tree.ledger, s.rid[fx[0]], not_started=True)
    (s.work / s.entries[fx[0]]["label"] / "console.txt").unlink()
    with pytest.raises(L.LedgerError, match="--torchrun-exit is required"):
        L.run_finish(tree.ledger, s.rid[fx[0]])
    assert L.run_finish(tree.ledger, s.rid[fx[0]], not_started=True) == (s.rid[fx[0]], "stopped")
    assert s.ledger(fx[0])["status_detail"] == "not_started"
    with pytest.raises(L.LedgerError, match="has status stopped, not running; it is not changed"):
        L.run_finish(tree.ledger, s.rid[fx[0]], torchrun_exit=0)
    # the copy: summary.json not finished, stopped by the time limit
    sweep = s.work / s.entries[up]["label"] / "sweep"
    sweep.mkdir(parents=True)
    (sweep / "summary.json").write_text(json.dumps(dict(finished=False, val_loss_all_finite=True)))
    assert L.run_finish(tree.ledger, s.rid[up], torchrun_exit=1, stopped_cap=True) == (s.rid[up], "stopped")
    assert s.ledger(up)["status_note"] == "stopped by the time limit"
    # fixed: no log named, a log that is no Track 3 log, a log of two trials
    s.console(fx[2], "logs/0a1b.txt\n")
    (s.work / "logs").mkdir()
    (s.work / "logs" / "0a1b.txt").write_text("no separator here\n")
    two = b"code\n" + b"=" * 100 + b"\n" + b"step:0/50 val_loss:4.00000 train_time:0.000s step_avg:1.00ms\n" * 2
    s.console(fx[3], "logs/0a2b.txt\n")
    (s.work / "logs" / "0a2b.txt").write_bytes(two)
    for i, text in ((fx[1], "no Track 3 log named by the first line of the console"),
                    (fx[2], "the log cannot be read: no line starting with ==== (not a Track 3 log)"),
                    (fx[3], "2 trials in the log, 1 run")):
        assert L.run_finish(tree.ledger, s.rid[i], torchrun_exit=1) == (s.rid[i], "failed")
        assert s.ledger(i)["status_note"] == f"{text}; torchrun exit 1", s.ledger(i)["status_note"]
    assert s.ledger(fx[3])["trials_in_log"] == 2
    # a ledger changed by hand to hold a closed field: nothing is written
    s.edit(fx[4], reason="made up")
    with pytest.raises(L.LedgerError, match=r"closed fields \['reason'\]; nothing is written"):
        L.run_finish(tree.ledger, s.rid[fx[4]], torchrun_exit=0)
    assert s.ledger(fx[4])["status"] == "running"


def test_rev5_run_record_close_and_check_verdict(tree):
    s = started(tree, n_fixed=2)
    up, fx = 0, 1
    with pytest.raises(L.LedgerError, match="is still running; finish it first"):
        L.run_close(tree.ledger, s.rid[up])
    sweep = s.work / s.entries[up]["label"] / "sweep"
    sweep.mkdir(parents=True)
    (sweep / "summary.json").write_text(json.dumps(dict(finished=False)))
    L.run_finish(tree.ledger, s.rid[up], torchrun_exit=1)
    with pytest.raises(L.LedgerError, match=r"record takes .* and --calibration-run, not \['made_up'\]"):
        L.run_record(tree.ledger, s.rid[up], made_up=1)
    with pytest.raises(L.LedgerError, match=r"cannot be read \(FileNotFoundError\)"):
        L.run_record(tree.ledger, s.rid[up], calibration_run=str(tree.tmp / "none.json"))
    recheck = tree.tmp / "recheck_open.json"
    recheck.write_text(json.dumps(dict(passed=False, estimator="muonh_up", plan_path="/p/s3_plan_v2.json")))
    got = L.run_record(tree.ledger, s.rid[up], calibration_run=str(recheck))
    assert got["calibration_run"] == dict(path=str(recheck.resolve()), sha256=P.sha256_file(recheck))
    with pytest.raises(L.LedgerError, match=r"\['calibration_run'\] are written already; nothing is changed"):
        L.run_record(tree.ledger, s.rid[up], calibration_run=str(recheck))
    # close: none of the closed files, then closed, then closed already
    with pytest.raises(L.LedgerError, match="none of .* is in "):
        L.run_close(tree.ledger, s.rid[up])
    (sweep / "metrics.jsonl").write_text("{}\n")
    assert L.run_close(tree.ledger, s.rid[up])["closed_path"] == str(s.work / s.entries[up]["label"] / "closed.tgz")
    with pytest.raises(L.LedgerError, match="is closed already"):
        L.run_close(tree.ledger, s.rid[up])
    # check_verdict: no check_path or a file that is gone reads as no verdict
    assert L.check_verdict(dict(check_path=None)) is None
    assert L.check_verdict(dict(check_path=str(tree.tmp / "gone.json"))) is None


def test_rev5_run_upload_and_the_ledgers_commands(tree, monkeypatch, capsys):
    """run_upload: a fixed run, a running run, a ledger with a closed field and a config with one (a made-up config:
    the backstop after the ledger's check) are not sent; a run is sent once (a made-up wandb), a failed upload is
    recorded. The command routes run-upload, run-status and job-check (code differs), and the check job's upload and
    status in main."""
    s = started(tree, n_fixed=1)
    up, fx = 0, 1
    sent = []
    fake = SimpleNamespace(init=lambda **kw: sent.append(kw) or SimpleNamespace(summary={}, url="https://wandb/x",
                                                                                finish=lambda: None))
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert L.run_upload(tree.ledger, s.rid[fx]) == 2
    assert "a fixed run is uploaded with scripts/upload_track3_muonh_wandb.py" in capsys.readouterr().err
    assert L.main(["run-upload", "--run-id", s.rid[up], "--ledger-dir", str(tree.ledger)]) == 2  # still running
    assert "status running; not uploaded" in capsys.readouterr().err
    sweep = s.work / s.entries[up]["label"] / "sweep"
    sweep.mkdir(parents=True)
    (sweep / "summary.json").write_text(json.dumps(dict(finished=False)))
    L.run_finish(tree.ledger, s.rid[up], torchrun_exit=1)
    s.edit(up, note="made up")
    assert L.run_upload(tree.ledger, s.rid[up]) == 2
    assert "the ledger has closed fields ['note']" in capsys.readouterr().err
    rec = s.ledger(up)
    del rec["note"]
    (tree.ledger / f"{s.rid[up]}.json").write_text(json.dumps(rec))
    real = L.wandb_config
    monkeypatch.setattr(L, "wandb_config", lambda r: dict(real(r), estimates=1))
    assert L.run_upload(tree.ledger, s.rid[up]) == 1 and sent == []
    assert (s.ledger(up)["wandb_status"], s.ledger(up)["wandb_error"]) == ("failed", "LedgerError")
    monkeypatch.setattr(L, "wandb_config", real)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kw: (_ for _ in ()).throw(
        RuntimeError("made up"))))
    assert L.run_upload(tree.ledger, s.rid[up]) == 1 and s.ledger(up)["wandb_error"] == "RuntimeError"
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert L.run_upload(tree.ledger, s.rid[up]) == 0 and len(sent) == 1 and sent[0]["id"] == s.rid[up]
    assert (s.ledger(up)["wandb_status"], s.ledger(up)["wandb_url"]) == ("ok", "https://wandb/x")
    assert L.run_upload(tree.ledger, s.rid[up]) == 2 and len(sent) == 1  # ok already
    capsys.readouterr()
    assert L.main(["run-status", "--ledger-dir", str(tree.ledger)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == " ".join(L.RUN_STATUS_COLUMNS) and out[-1] == "2 stage-3 run ledgers" and len(out) == 4
    now = L.code_files()
    monkeypatch.setattr(L, "code_files", lambda: dict(now, **{L.COPY_S3: "0" * 64}))
    assert L.main(["job-check", "--job-file", str(s.path), "--sha256", s.sha]) == 1
    assert f"the SHA-256 of ['{L.COPY_S3}'] differ from the job file's" in capsys.readouterr().err
    # the check job's routes (11-4a) in main, which 11-4c changed: status of an empty directory, upload of no ledger
    empty = tree.tmp / "empty"
    empty.mkdir()
    assert L.main(["status", "--ledger-dir", str(empty)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "0 stage-3 check ledgers"
    row = dict({k: f"a {k}" for k in L.STATUS_COLUMNS}, **{L.STATUS_COLUMNS[-1]: None})  # a made-up check ledger's row
    monkeypatch.setattr(L, "status_rows", lambda d: [row])
    assert L.main(["status", "--ledger-dir", str(empty)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        " ".join([f"a_{k}" for k in L.STATUS_COLUMNS[:-1]] + ["-"]), "1 stage-3 check ledgers"]
    assert L.main(["upload", "--run-id", L.run_id("det_s2", 5), "--ledger-dir", str(empty)]) == 1
    assert "ERROR: " in capsys.readouterr().err


@pytest.mark.parametrize("case, text", [("plan_key", "the run's s3_plan_ref.json: plan_key is a mismatch"),
                                        ("run_id", "the run's ledger has no run_id")])
def test_rev5_calib_recheck_stops(tmp_path, capsys, monkeypatch, case, text):
    """11-4b's recheck (changed by 11-4c): a run whose s3_plan_ref.json names another estimator's key, a ledger
    without run_id: it stops (exit 1) and writes nothing."""
    import test_muonh_s3_calib as TC
    bstar = TC.made_up_bstar(tmp_path, monkeypatch)
    plan = TC.made_up_plan(tmp_path)
    run, ledger = TC.made_up_run(tmp_path, "s1_d0", 786432, plan)
    if case == "plan_key":
        TC.write_lines(run / "sweep" / S3.PLAN_REF_FILE, [dict(plan_path=str(plan), plan_key="theta_muonh_up",
                                                               plan_sha256=TC.sha256(plan))])
        sha, members = TC.make_tgz(run, [S3.ALG1_FILE, S3.PLAN_REF_FILE])
        ledger.write_text(json.dumps(dict(json.loads(ledger.read_text()), closed_sha256=sha,
                                          closed_members=members)))
    else:
        rec = json.loads(ledger.read_text())
        del rec["run_id"]
        ledger.write_text(json.dumps(rec))
    code, out, err = TC.run_recheck(capsys, run, ledger, plan, bstar, tmp_path / "out")
    assert code == 1 and text in err and out == ""
    assert not (tmp_path / "out").exists()
