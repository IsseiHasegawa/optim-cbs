"""Spec 14-5 sec. 8-2 (exp03 TODO12 stage 3-1 case C): scripts/track3_cmp_s31_anvil.py, the Anvil job
(todo12_anvil_train.sbatch), the submit script (todo12_s31_anvil_submit.sh) and the check job, on a synthetic replica of
Bridges-2, synthetic Anvil ledgers made by the real train_start_record (through the wrapper) and stand-ins for Slurm.
No test reads the clock: every time is given. CPU only, no network."""
import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cmp_s2 as T2  # noqa: E402  (the Tree and the Slurm stand-ins)
import test_cmp_s31 as T31  # noqa: E402  (s31_rec: a synthetic Bridges-2 ledger)
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_anvil as LA  # noqa: E402
import track3_cmp_s31 as S  # noqa: E402
import track3_cmp_s31_anvil as A  # noqa: E402

EXP = REPO / "experiments" / "exp03_track3_baseline"
EST = datetime.timezone(datetime.timedelta(hours=-5))
VERSIONS = dict(cuda="13.0", cudnn=92400, nccl="2.30.7", python="3.12.14", torch="2.14.0+cu130", triton="3.8.0")
OCEAN = "/ocean/projects/cis260285p/ihasegaw/"
# Marker values: none of them may appear in an output before select is complete (V3)
V_C, V_SIDE, V_EDGE, V_DREF, V_S2 = "3.24681", "3.25792", "3.23579", "3.31313", "3.27246"
V_A, V_O = "3.22468", "3.21357"
MARKERS = (V_C, V_SIDE, V_EDGE, V_DREF, V_S2, V_A, V_O, "3.20246", "3.19135", "3.29999")
NOW = datetime.datetime(2026, 11, 12, 12, tzinfo=EST)
T1, T2_ = A.T1_BASE, A.T2_BASE


def est(day, hour, minute=0):
    return datetime.datetime(2026, 11, day, hour, minute, tzinfo=EST)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def snapshot(root):
    """{path: (size, sha256, mtime)} of every file under root."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[str(p)] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
    return out


class World:
    """A replica of Bridges-2 (74 runs of 3-1, 50302846, the 6 runs of stage 2, their Slurm outputs, the two lists),
    Anvil's clone (a git repository with logs/), Anvil's $PROJECT with its ledgers, the queue and sacct."""

    def __init__(self, tmp, monkeypatch):
        self.tmp, self.mp = tmp, monkeypatch
        self.repo, self.project = tmp / "home" / "soap-cbs-muoncmp", tmp / "project"
        self.led = self.project / "ledger" / "runs"
        self.ocean, self.home = tmp / "rep_ocean", tmp / "rep_home"
        for rel in (S.SCRIPT, VERDICT_REL, *A.FROZEN):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "base")
        self.head = git(self.repo, "rev-parse", "HEAD")
        monkeypatch.setattr(A, "SWITCH_BASE", self.head)
        self.replica()
        (self.project / "wandb").mkdir(parents=True)
        self.led.mkdir(parents=True)
        self.manifest, self.pip = tmp / "manifest_103.json", tmp / "pip_freeze.txt"
        self.manifest.write_text("{}\n")
        self.pip.write_text("torch==2.14.0\n")
        monkeypatch.setitem(A.ANVIL, "manifest_sha256", CL.sha256_file(self.manifest))
        monkeypatch.setitem(A.ANVIL, "pip_freeze_sha256", CL.sha256_file(self.pip))
        self.bev = A.rebuild(self.rp)
        self.pts = A.points20(self.bev)
        self.queue, self.rows = [], {}
        self.job, self.clock = 23000000, est(10, 0)

    def replica(self):
        led = self.ocean / "ledger" / "runs"
        repo = self.home / "soap-cbs-muoncmp"
        edges = {c: (e, job) for c, e, job in A.EXPECTED}
        job = 50290000
        for u in S.ORDER:
            for p in (S.START if isinstance(u, S.Cond) else ("dref",)):
                if isinstance(u, S.Dref):
                    v = V_DREF
                elif u in edges:
                    v = V_EDGE if p == edges[u][0] else V_C if p == "c" else V_SIDE
                else:
                    v = V_C if p == "c" else V_SIDE
                j = int(edges[u][1]) if isinstance(u, S.Cond) and u in edges and p == edges[u][0] else job
                job += 1
                T31.s31_rec(led, repo, u, p, j, "usable", v, commit=self.head)
        T31.s31_rec(led, repo, A.CASE_C[0], "p2", 50302846, "failed", commit=self.head)
        for k, m in enumerate(("muonw", "muonw", "muonw", "muonh", "muonh", "muonh")):
            seed = k % 3
            rid = f"exp03-step6-muoncmp-s2_repro_{m}_B524288_K3250_s{seed}_j{50255262 + k}"
            (led / f"{rid}.json").write_text(json.dumps(dict(
                experiment="exp03", todo="todo12", stage=2, test="repro", role="step6_muoncmp_s2_repro", run_id=rid,
                job_id=str(50255262 + k), cmp_method=m, seed=seed, status="complete", step_seconds=1.1,
                final_val_loss_text=V_S2, batch_tokens=524288, train_steps=3250)))
        for p in led.glob("*.json"):  # Ocean's paths, as the copies keep them
            p.write_text(p.read_text().replace(str(self.ocean) + "/", OCEAN))
        verify = self.ocean / "_verify_2026-11-07"
        verify.mkdir(parents=True)
        lines = [f"{k}\t{v}" for k, v in sorted(A.files_of(self.ocean, "_verify_2026-11-07").items())]
        (verify / "list_anvil.txt").write_text("\n".join(lines) + "\n")
        self.home_list = self.tmp / "list_home_anvil.txt"
        self.home_list.write_text("\n".join(f"{k}\t{v}" for k, v in sorted(A.files_of(self.home).items())) + "\n")
        self.rp = A.Replica(self.ocean, self.home, verify / "list_anvil.txt", self.home_list,
                            ocean_list_sha=CL.sha256_file(verify / "list_anvil.txt"),
                            home_list_sha=CL.sha256_file(self.home_list))

    # ------------------------------------------------------------------------- Anvil's records

    def pt(self, n):
        """The point of sec. 5's row n (1-20)."""
        return self.pts[n - 1]

    def tick(self, minutes=10):
        self.clock += datetime.timedelta(minutes=minutes)
        return self.clock

    def run(self, n, kind="usable", value=None, end=True, start=None, **over):
        """An Anvil run of point n made by the real train_start_record through the wrapper, ended with train-finish's
        fields; its job's sacct row (ended unless end is False). kind as T31.s31_rec."""
        p = self.pt(n)
        self.job += 1
        job, start = str(self.job), start or self.tick()
        name = CL.train_job_name(3, p.tid.test)
        work = self.project / "runs" / "exp03" / f"{name}_j{job}" / "run"
        work.mkdir(parents=True)
        with A.patched(CL, EXPECTED_CLUSTER="anvil"):
            rec = LA.wrap_start(CL.train_start_record)(
                p.tid, job, name, self.head, self.head, "NVIDIA H100 80GB HBM3", 180, self.manifest, VERSIONS,
                self.pip, work, "a001", self.project, self.led, tree_clean=True,
                environ=dict(SLURM_CLUSTER_NAME="anvil", SLURM_JOB_ID=job))
        K = p.tid.train_steps
        value = value or (V_A if p.role == "A" else V_O if p.role == "O" else "3.20246")
        reached = kind in ("usable", "tree", "check", "diverged_k")
        val_k = f"step:{K}/{K} val_loss:{'nan' if kind == 'diverged_k' else value} train_time:1.000s step_avg:1.00ms\n"
        # the training lines of the Slurm output (r 1.0 against stage 2's 1.1 s per step); a run that did not reach
        # step K stopped at step 400
        steps = [n for n in (500, 1000) if n <= K] if reached else [400]
        train = "".join(f"step:{n}/{K} train_time:{1.1 * n:.3f}s step_avg:1100.00ms\n" for n in steps)
        (self.repo / "logs" / f"{name}-{job}.out").write_text("job output\n" + train + (val_k if reached else ""))
        if reached:
            (work / "logs").mkdir()
            (work / "logs" / "uuid.txt").write_text("code\n====\n" + val_k)
        rec.update(start_epoch=start.timestamp(), start_time=start.isoformat(), status="complete",
                   end_time=(start + datetime.timedelta(hours=1)).isoformat(), elapsed_s=3600.0, torchrun_exit_code=0,
                   stopped_cap=False, diverged=False, code_in_log_matches=True, final_step=K,
                   final_val_loss_text=value, run_check_ok=True, run_check_note=None, matrix_rows=K,
                   tree_changed=False, step_seconds=1.1, gpu_memory_used_max_mib=36000)
        if kind in ("failed", "diverged"):
            rec.update(status="failed", final_step=400, final_val_loss_text=None, run_check_ok=False,
                       matrix_rows=400, stopped_cap=kind == "failed", diverged=kind == "diverged")
        elif kind == "diverged_k":
            rec.update(status="failed", final_val_loss_text="nan", run_check_ok=False, diverged=True,
                       run_check_note="val_loss nan")
        elif kind == "tree":
            rec.update(tree_changed=True, tree_changed_note="HEAD moved")
        elif kind == "check":
            rec.update(run_check_ok=False, run_check_note="1 lr value differs")
        elif kind == "running":
            rec.update(status="running", final_step=None, final_val_loss_text=None, run_check_ok=None,
                       matrix_rows=None, end_time=None)
        rec.update(over)
        (self.led / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n")
        self.rows[job] = dict(name=name, comment=f"{self.head} {p.tid.cmp_method} B{p.tid.batch_tokens} {p.tid.test}",
                              submit=start - datetime.timedelta(minutes=1), start=start,
                              end=start + datetime.timedelta(hours=1) if end else None,
                              state="COMPLETED" if end else "RUNNING")
        if not end:
            self.queue.append(f"{job}|{name}|RUNNING|{self.rows[job]['comment']}")
        return rec

    def queued(self, n, state="PENDING", submit=None, start=None):
        """A job of point n in the queue (no ledger yet) and its sacct row."""
        p = self.pt(n)
        self.job += 1
        job, name = str(self.job), CL.train_job_name(3, p.tid.test)
        comment = f"{self.head} {p.tid.cmp_method} B{p.tid.batch_tokens} {p.tid.test}"
        self.queue.append(f"{job}|{name}|{state}|{comment}")
        submit = submit or self.tick()
        self.rows[job] = dict(name=name, comment=comment, submit=submit, start=start, end=None, state=state)
        return job

    def mark(self, rec, head, at=None, why="revision record"):
        at = at or self.tick(1)
        path = self.led / f"{rec['run_id']}.json"
        data = json.loads(path.read_text())
        data.update(invalid=True, invalid_reason=f"{head} {why}", invalidated_at=at.isoformat())
        path.write_text(json.dumps(data, indent=2) + "\n")
        self.tick()
        return data

    def invalidate(self, rec, head, at=None, why="revision record"):
        """The real procedure: the wrapper's invalidate (track3_cmp_ledger_anvil.py), its time fixed at at."""
        at = at or self.tick(1)
        queue = [(x.split("|")[1], x.split("|")[3]) for x in self.queue]
        with A.patched(CL, now_text=lambda: at.isoformat()), A.patched(A.SL, add_wandb_tag=lambda ids: []), \
                contextlib.redirect_stdout(io.StringIO()):
            LA.invalidate(self.led, rec["job_id"], f"{head} {why}", read_queue=lambda: queue)
        self.tick()

    def unqueue(self, job, end=None):
        self.queue = [x for x in self.queue if not x.startswith(f"{job}|")]
        self.rows[job].update(end=end or self.tick(), state="CANCELLED")

    def sacct(self):
        def t(x):
            return "Unknown" if x is None else x.astimezone(A.NY).strftime("%Y-%m-%dT%H:%M:%S")
        return "\n".join(f"{j}|{r['name']}|{r['comment']}|{t(r['submit'])}|{'None' if r['start'] is None else t(r['start'])}"
                         f"|{t(r['end'])}|{r['state']}" for j, r in self.rows.items()) + "\n"

    # ------------------------------------------------------------------------- the script

    def assess(self, now=NOW, t1=T1, t2=T2_):
        return A.assess(self.led, self.pts, A.parse_queue("\n".join(self.queue)), now, t1, t2, self.repo)

    def main(self, *argv, now=NOW, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with A.patched(A, squeue_text=lambda: "\n".join(self.queue) + "\n", sacct_text=self.sacct,
                       now_utc=lambda: now), A.patched(sys, stdin=io.StringIO(stdin)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = A.main([argv[0], *(["--ledger-dir", str(self.led)] if argv[0] != "consts" else []), *argv[1:]],
                        rp=self.rp, repo=self.repo)
        return rc, out.getvalue(), err.getvalue()


VERDICT_REL = "experiments/exp03_track3_baseline/results/todo12_s2_check.json"


@pytest.fixture
def w(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_the_world_rebuilds(w):
    rc, out, err = w.main("rebuild-check")
    assert rc == 0, err
    assert "16 conditions inside at c, 8 needs_ext" in out


# ----------------------------------------------------------------------------- 1. 7-2: the replicas and their lists

def test_1_the_lists_sha256_and_the_files(w):
    assert A.check_replicas(w.rp, full=True)[-1].startswith("the home replica")
    (w.ocean / "_verify_2026-11-07" / "other.txt").write_text("not compared\n")  # _verify_2026-11-07/ is not compared
    A.check_replicas(w.rp, full=True)
    with pytest.raises(A.S31Error, match="SHA-256"):
        A.check_replicas(w.rp._replace(ocean_list_sha="0" * 64), full=False)
    with pytest.raises(A.S31Error, match="SHA-256"):
        A.check_replicas(w.rp._replace(home_list_sha="0" * 64), full=False)
    extra = w.ocean / "ledger" / "extra.txt"
    extra.write_text("x")
    with pytest.raises(A.S31Error, match="1 file\\(s\\) not listed"):
        A.check_replicas(w.rp, full=True)
    A.check_replicas(w.rp, full=False)  # the lists' SHA-256 only
    extra.unlink()
    out = next((w.home / "soap-cbs-muoncmp" / "logs").glob("*.out"))
    size = out.stat().st_size
    out.write_text(out.read_text() + "more\n")
    with pytest.raises(A.S31Error, match="1 of another size"):
        A.check_replicas(w.rp, full=True)
    out.unlink()
    with pytest.raises(A.S31Error, match="1 listed file\\(s\\) missing"):
        A.check_replicas(w.rp, full=True)
    assert size


# ----------------------------------------------------------------------------- 2. 7-3: the status of 11/7 made again

def test_2_the_rebuild_reads_oceans_paths_and_finds_the_record(w):
    led = w.ocean / "ledger" / "runs"
    assert all(json.loads(p.read_text()).get("work_dir", OCEAN).startswith(OCEAN) for p in led.glob("*s3_*.json"))
    ev = A.rebuild(w.rp)
    assert [c for c in S.CONDITIONS if ev.marks[c]["mark"] == "needs_ext"] == list(A.CASE_C)
    c1 = A.CASE_C[0]
    assert ev.points[c1]["p2"].state == "retryable"  # 50302846: no Track 3 log, step K not reached (sec. 7-3)
    assert CL.load_all is A.CL.load_all and "remap" not in repr(CL.load_all)


def set_value(w, cond, point, value):
    led = w.ocean / "ledger" / "runs"
    for p in led.glob("*s3_*.json"):
        r = json.loads(p.read_text())
        if (r["test"], r["cmp_method"], r["batch_tokens"]) == (S.test_name(cond.beta, point), cond.method, cond.batch):
            r["final_val_loss_text"] = value
            p.write_text(json.dumps(r))
            return p
    raise AssertionError("no such run")


def test_2_one_change_stops_the_rebuild(w):
    set_value(w, S.Cond("muonw", 524288, "95"), "n1", "3.20000")  # a condition of the 16 moves to n1
    with pytest.raises(A.S31Error, match="not the record"):
        A.rebuild(w.rp)


def test_2_another_job_of_b_stops_the_rebuild(w):
    led = w.ocean / "ledger" / "runs"
    p = next(led.glob("*_j50281983.json"))
    p.rename(p.with_name(p.name.replace("50281983", "50281984")))
    r = json.loads(p.with_name(p.name.replace("50281983", "50281984")).read_text())
    r.update(job_id="50281984", run_id=r["run_id"].replace("50281983", "50281984"))
    p.with_name(p.name.replace("50281983", "50281984")).write_text(json.dumps(r))
    with pytest.raises(A.S31Error, match="not usable job 50281983"):
        A.rebuild(w.rp)


def test_2_nothing_is_written_under_the_replicas_and_no_git_runs_there(w, monkeypatch):
    before = snapshot(w.ocean) | snapshot(w.home)
    calls = []
    real = subprocess.run

    def spy(argv, *a, **kw):
        calls.append([str(x) for x in argv])
        return real(argv, *a, **kw)
    monkeypatch.setattr(S.subprocess, "run", spy)
    w.run(1)
    for cmd in ("rebuild-check", "frozen-check", "status", "plan-all", "plan-missing", "deadlines", "timing",
                "ledgers", "consts"):
        rc, out, err = w.main(cmd)
        assert rc == 0, (cmd, err)
    rc, _, err = w.main("select", "--out", str(w.tmp / "sel.json"))
    assert rc == 0, err
    assert snapshot(w.ocean) | snapshot(w.home) == before
    gits = [c for c in calls if c[:1] == ["git"]]
    assert gits and not any(str(w.ocean) in " ".join(c) or str(w.home) in " ".join(c) for c in gits)
    with pytest.raises(A.S31Error, match="git would be called under the replica"):
        with A.no_git_under(w.rp):
            S.check_script_unchanged(w.bev, w.rp.repo)


# ----------------------------------------------------------------------------- 3. sec. 5: the 20 points

TABLE5 = """\
muonw 524288 3250 anvrec rec - -
muonh 524288 3250 anvrec rec - -
muonw 2097152 813 dref dang - -
muonh 2097152 813 dref dang - -
muon2 524288 3250 lr95p1 dang - 2.0
muon2 524288 3250 lr95p2 dang - 4.0
muonh 2097152 1275 lr95n1 dang - 0.7071067811865476
muonh 2097152 1275 lr95n2 dang - 0.5
muonh 524288 3250 lr975n1 dang 0.975 0.7071067811865476
muonh 524288 3250 lr975n2 dang 0.975 0.5
muonh 524288 3250 lr929p1 dang 0.929 1.4142135623730951
muonh 524288 3250 lr929p2 dang 0.929 2.0
muonh 2097152 1275 lr975n1 dang 0.975 0.7071067811865476
muonh 2097152 1275 lr975n2 dang 0.975 0.5
muon1 524288 3250 lr975n1 dang 0.975 0.7071067811865476
muon1 524288 3250 lr975n2 dang 0.975 0.5
muon2 131072 13000 lr95p1 dang - 2.0
muon2 131072 13000 lr95p2 dang - 4.0
muon2 524288 3250 lr929p1 dang 0.929 2.0
muon2 524288 3250 lr929p2 dang 0.929 4.0
"""


def test_3_plan_all_is_the_table_of_sec_5(w):
    rc, out, err = w.main("plan-all")
    assert rc == 0, err
    assert out == TABLE5
    assert [p.role for p in w.pts] == ["rec", "rec", "dref", "dref"] + ["A", "O"] * 8
    assert {p.tid.test for p in w.pts} == set(LA.POINT_TESTS)
    for p in w.pts:
        assert len(CL.tid_run_id(p.tid, "12345678")) <= 64
        m, b, k, test, setting, mu, lr = p.line.split()
        env = CL.train_env(p.tid, w.tmp / "run", "1", w.tmp)
        assert env.get("CMP_MU", "-") == mu and env.get("CMP_LR_MULT", "-") == lr and env["CMP_SETTING"] == setting


# ----------------------------------------------------------------------------- 4. 7-4: Anvil's points

@pytest.mark.parametrize("field,value", [
    ("cluster", "bridges2"), ("pip_freeze_sha256", "0" * 64), ("torch_version", "2.14.0"), ("cuda_version", "12.8"),
    ("triton_version", "3.5.0"), ("gpu_name", "NVIDIA H100"), ("manifest_sha256", "0" * 64),
    ("software", dict(VERSIONS, cudnn="92400")), ("software", dict(VERSIONS, cudnn=92300)),
    ("software", dict(VERSIONS, nccl="2.30.6")), ("software", dict(VERSIONS, nccl=[2, 30, 7])),
    ("code_sha256", {"scripts/track3_cmp_w.py": "0" * 64})])
def test_4_each_counted_condition_stops(w, field, value):
    w.run(5)
    assert w.main("status")[0] == 0
    w.run(6, **{field: value})
    rc, out, err = w.main("status")
    assert rc == 2 and "it is not counted as an Anvil point" in err and not out


def test_4_other_runs_of_3_1_on_anvil_stop(w):
    rec = w.run(5)
    path = w.led / f"{rec['run_id']}.json"
    other = dict(json.loads(path.read_text()), test="lr95c", role="step6_muoncmp_s3_lr95c", lr_mult=1.0,
                 run_id=rec["run_id"].replace("lr95p1", "lr95c"), invalid=True, invalid_reason="[caseC:D3a] x",
                 invalidated_at=est(10, 1).isoformat())
    (w.led / f"{other['run_id']}.json").write_text(json.dumps(other))
    rc, _, err = w.main("status")
    assert rc == 2 and "none of the 20 points" in err


def test_4_an_anvrec_run_of_another_identity_stops(w):
    rec = w.run(1)
    (w.led / f"{rec['run_id']}.json").write_text(json.dumps(dict(rec, train_steps=3000)))
    rc, _, err = w.main("status")
    assert rc == 2 and "none of the 20 points" in err


def test_4_a_queued_anvrec_job_is_waiting_and_not_submitted_twice(w):
    w.queued(1)
    a = w.assess()
    assert a.state[w.pt(1)].state == "waiting" and a.state[w.pt(2)].state == "absent"
    rc, out, err = w.main("plan-missing")
    assert rc == 0 and out.splitlines()[0] == w.pt(2).line and w.pt(1).line not in out


def test_4_an_anvrec_comment_that_cannot_be_read_stops(w):
    w.queue.append(f"23999999|exp03-todo12-s3-anvrec|PENDING|{w.head} muon1 B524288 anvrec")
    rc, _, err = w.main("status")
    assert rc == 2 and "<muonw|muonh> B524288 anvrec" in err


@pytest.mark.parametrize("dup", [False, True])
def test_4_a_check_failed_anvrec_run_stops_its_pair(w, dup):
    if dup:  # left out as a duplicate: the used run is the smaller job id
        w.run(1)
        w.run(1, "check")
    else:
        w.run(1, "check")
    a = w.assess()
    assert "w" in a.stopped_pairs and "h" not in a.stopped_pairs
    assert a.marks[A.CASE_C[5]]["mark"] == "stopped"  # muon1 is pair w
    assert all(a.marks[c]["mark"] != "stopped" for c in A.CASE_C if c.pair == "h")


def test_4_the_patches_are_put_back_even_after_an_error(w):
    load, check = CL.load_all, S.check_counted
    w.run(5, cluster="bridges2")
    with pytest.raises(A.S31Error):
        w.assess()
    assert CL.load_all is load and S.check_counted is check
    led = w.ocean / "ledger" / "runs"
    bad = next(led.glob("*_j50281983.json"))
    bad.write_text(bad.read_text().replace('"bridges2"', '"anvil"'))
    with pytest.raises(A.S31Error):
        A.rebuild(w.rp)
    assert CL.load_all is load and S.check_counted is check


# ----------------------------------------------------------------------------- 5. 7-5: the marks of case C

C1, C2, C3, C4, C5, C6, C7, C8 = A.CASE_C  # rows 5-20 of sec. 5: A is 3 + 2k, O is 4 + 2k


def a_of(k):
    return 3 + 2 * k


def o_of(k):
    return 4 + 2 * k


def mark(w, k, **kw):
    return w.assess(**kw).marks[A.CASE_C[k - 1]]


def test_5_waiting_until_both_ended(w):
    w.run(a_of(1))
    assert mark(w, 1)["mark"] == "waiting"
    w.queued(o_of(1), "RUNNING", start=w.clock)
    assert mark(w, 1)["mark"] == "waiting"


@pytest.mark.parametrize("a,o,want,sel", [
    ("usable", "usable", "edge", "O"),  # (5) O lower than A by more than the threshold (the threshold: below)
    ("usable", "diverged", "inside", "A"),  # (2)
    ("usable", "tree", "needs_rerun", None),  # (1) before the last submission
    ("tree", "usable", "needs_rerun", None),
    ("usable", "exhausted", "edge_not_extended", "A"),  # (4)
    ("exhausted", "usable", "edge_not_extended", "A")])  # (3)
def test_5_the_rows(w, a, o, want, sel):
    for n, kind in ((a_of(1), a), (o_of(1), o)):
        if kind == "exhausted":
            for _ in range(3):
                w.run(n, "failed")
        else:
            w.run(n, kind)
    mk = mark(w, 1)
    assert mk["mark"] == want and mk["note"] == A.NOTE_C
    assert mk["selected"] == {"A": "p1", "O": "p2", None: None}[sel]


def test_5_the_threshold(w):
    w.run(a_of(1), value="3.22468")
    w.run(o_of(1), value="3.22268")  # exactly 0.002 lower: A stays
    assert (mark(w, 1)["mark"], mark(w, 1)["selected"]) == ("inside", "p1")
    w2_value = "3.22267"  # more than 0.002 lower: O
    rec = w.run(o_of(2), value=w2_value)
    w.run(a_of(2), value="3.22468")
    assert (mark(w, 2)["mark"], mark(w, 2)["selected"], mark(w, 2)["m"]) == ("edge", "n2", 0.5)
    assert rec


def test_5_rule_1_after_the_last_submission(w):
    w.run(a_of(1))
    w.run(o_of(1), "tree")
    after = T1 + datetime.timedelta(minutes=1)
    mk = mark(w, 1, now=after)
    assert (mk["mark"], mk["selected"]) == ("edge_not_extended", "p1")


def test_5_after_the_cutoff_a_queued_job_is_not_unfinished(w):
    w.run(a_of(1))
    late = T2_ + datetime.timedelta(minutes=1)
    assert mark(w, 1, now=late)["mark"] == "edge_not_extended"  # O absent after the cutoff: (4)
    w.queued(o_of(1), "RUNNING", start=est(16, 20))
    assert mark(w, 1, now=late)["mark"] == "waiting"


def test_5_d4_of_a_or_o_stops_the_pairs_conditions_and_cancels_its_jobs(w):
    w.run(o_of(1), "check")  # muon2: pair h
    pend = [w.queued(n) for n in (1, 2, 3, 4, a_of(6), a_of(2))]  # rec w, rec h, dref w, dref h, muon1 (w), muonh
    a = w.assess()
    assert "h" in a.stopped_pairs and "w" not in a.stopped_pairs
    assert {c for c, mk in a.marks.items() if mk["mark"] == "stopped"} == {c for c in A.CASE_C if c.pair == "h"}
    assert sorted(j for j, _, _ in a.cancels) == sorted([pend[1], pend[3], pend[5]])  # pair h, its 4 checks included
    rc, out, _ = w.main("plan-missing")
    assert w.pt(2).line not in out and w.pt(4).line not in out  # the stopped pair's checks are not submitted again


def test_5_d4_of_dref_is_d4(w):
    w.run(3, "check")
    a = w.assess()
    assert "w" in a.stopped_pairs and a.four[A.UNITS4[2]]["final"] == "unavailable"


def test_5_the_first_divergence_of_a_is_checking_and_cancels_all_but_the_four(w):
    w.run(a_of(2), "diverged")
    pend = [w.queued(n) for n in (1, 3, a_of(1), o_of(6))]
    a = w.assess()
    assert a.checking and all(mk["mark"] == "checking" for mk in a.marks.values())
    assert sorted(j for j, _, _ in a.cancels) == sorted(pend[2:])  # the 4 checks are not cancelled
    assert [h for _, _, h, _ in a.commands] == [A.PLACEHOLDER]
    rc, out, err = w.main("plan-missing")
    assert w.pt(2).line in out and w.pt(4).line in out  # the 4 checks are still submitted
    assert not any(p.line in out for p in w.pts if p.role in ("A", "O"))


def test_5_a_divergence_in_a_d4_pair_is_checking_too(w):
    w.run(o_of(1), "check")
    w.run(a_of(2), "diverged")  # muonh: pair h, already stopped
    a = w.assess()
    assert a.checking and a.marks[C1]["mark"] == "stopped" and a.marks[C6]["mark"] == "checking"


def test_5_the_first_divergence_of_a_check_is_checking(w):
    w.run(4, "diverged")
    assert w.assess().checking


def test_5_an_o_divergence_is_not_checking(w):
    w.run(o_of(1), "diverged")
    a = w.assess()
    assert not a.checking and a.marks[C1]["mark"] == "waiting"


@pytest.mark.parametrize("head", [A.DIV, A.RERUN])
def test_5_d4_goes_on_under_another_head(w, head):
    """A [caseC:div] or [caseC:rerun] mark on a check_failed run, as the original track3_cmp_ledger.py invalidate would
    set it (the wrapper refuses it, decision 22): D4 goes on, status shows the mismatch, select stops, and the mark
    cannot be undone (the original refuses a second mark)."""
    rec = w.run(o_of(1), "check")
    w.mark(rec, head)
    a = w.assess()
    assert "h" in a.stopped_pairs and any("check_failed run" in m for m in a.mismatches)
    rc, out, _ = w.main("status")
    assert rc == 0 and "MISMATCH (select stops)" in out
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"))
    assert rc == 2 and "do not fit" in err
    with pytest.raises(CL.LedgerError, match="already marked"):
        w.invalidate(rec, A.D3A)


def test_5_a_d3a_mark_ends_d4(w):
    rec = w.run(o_of(1), "check")
    assert "h" in w.assess().stopped_pairs
    w.invalidate(rec, A.D3A)  # the real procedure (the wrapper)
    assert "h" not in w.assess().stopped_pairs


# ----------------------------------------------------------------------------- 6. 7-5-2: the invalid marks

def test_6_a_second_divergence_after_a_div_mark_stops_the_condition(w):
    first = w.run(a_of(2), "diverged")
    o = w.run(o_of(2))
    w.mark(first, A.DIV)
    w.mark(o, A.DIV)
    w.run(a_of(2), "diverged")
    pend = w.queued(a_of(3))
    a = w.assess()
    assert not a.checking and C2 in a.second and a.marks[C2]["mark"] == "stopped" and "ask the user" in a.marks[C2][
        "reason"]
    assert not a.cancels and pend  # no cancel, not checking (revision 8 (3))
    assert a.marks[C3]["mark"] == "waiting"


def test_6_d3a_between_div_and_the_divergence_makes_it_a_first_one(w):
    first = w.run(a_of(2), "diverged")
    w.mark(first, A.DIV)
    again = w.run(a_of(2), "diverged")
    w.mark(again, A.D3A)  # an error was found: what came before does not count
    w.run(a_of(2), "diverged")
    a = w.assess()
    assert a.checking and C2 not in a.second


def test_6_d3a_then_div_then_the_divergence_is_the_second(w):
    x = w.run(a_of(2), "diverged")
    w.mark(x, A.D3A)
    y = w.run(a_of(2), "diverged")
    w.mark(y, A.DIV)
    w.run(a_of(2), "diverged")
    a = w.assess()
    assert C2 in a.second and not a.checking


def test_6_a_second_divergence_of_a_check(w):
    x = w.run(1, "diverged")
    w.mark(x, A.DIV)
    w.run(1, "diverged")
    w.run(3)
    a = w.assess()
    u = A.UNITS4[0]
    assert a.four[u]["final"] == "diverged" and not a.checking and a.four[A.UNITS4[2]]["final"] == "usable"


def test_6_checking_lasts_until_the_marks_then_missing_submits_again(w):
    d = w.run(a_of(2), "diverged")
    o = w.run(o_of(2))
    job = w.queued(a_of(1))
    a = w.assess()
    assert a.checking and any(j == job for j, _, _ in a.cancels)
    w.unqueue(job)  # the user cancelled it
    w.mark(d, A.DIV)
    a = w.assess()
    assert C2 in a.blocked and not a.checking  # O is left of the old generation: mark it too
    assert [(j, h) for u, j, h, _ in a.commands if u == C2.name] == [(o["job_id"], A.DIV)]
    rc, out, _ = w.main("plan-missing")
    assert rc == 0 and w.pt(a_of(1)).line in out and w.pt(a_of(2)).line not in out
    w.mark(o, A.DIV)
    rc, out, _ = w.main("plan-missing")
    assert w.pt(a_of(2)).line in out and w.pt(o_of(2)).line in out


def test_6_an_unusable_check_is_submitted_after_rerun(w):
    x = w.run(3, "tree")
    a = w.assess()
    assert a.four[A.UNITS4[2]]["final"] is None and [(j, h) for _, j, h, _ in a.commands] == [(x["job_id"], A.RERUN)]
    assert w.pt(3).line not in w.main("plan-missing")[1]
    w.mark(x, A.RERUN)
    assert w.pt(3).line in w.main("plan-missing")[1]


def test_6_two_runs_of_the_last_generation_and_one_now_is_retryable(w):
    for _ in range(2):
        w.run(3, "failed")
    t = w.run(3, "tree")
    w.mark(t, A.RERUN)
    for r in [json.loads(p.read_text()) for p in w.led.glob("*dref_muonw*.json")]:
        if not r.get("invalid"):
            w.mark(r, A.RERUN)
    w.run(3, "failed")
    a = w.assess()
    assert a.state[w.pt(3)].state == "retryable"


def test_6_a_condition_marked_in_part(w):
    a_rec = w.run(a_of(1), "tree")
    o_rec = w.run(o_of(1))
    assert mark(w, 1)["mark"] == "needs_rerun"
    w.mark(a_rec, A.RERUN)
    a = w.assess()
    assert C1 in a.blocked and [(j, h) for u, j, h, _ in a.commands if u == C1.name] == [(o_rec["job_id"], A.RERUN)]
    for cmd in ("status", "plan-missing", "deadlines", "timing"):
        assert w.main(cmd)[0] == 0
    assert w.pt(a_of(1)).line not in w.main("plan-missing")[1]


def test_6_a_check_marked_in_part(w):
    one = w.run(3, "failed")
    two = w.run(3, "tree")
    w.mark(two, A.RERUN)
    a = w.assess()
    assert A.UNITS4[2] in a.blocked and [j for u, j, _, _ in a.commands if u == "dref_muonw"] == [one["job_id"]]
    assert w.main("plan-missing")[0] == 0 and w.pt(3).line not in w.main("plan-missing")[1]


@pytest.mark.parametrize("case", ["div_without_divergence", "rerun_without_unusable", "rerun_after_t1"])
def test_6_marks_that_do_not_fit_stop_select_only(w, case):
    r = w.run(a_of(1), "failed" if case != "rerun_after_t1" else "tree")
    w.run(o_of(1))
    head = A.DIV if case == "div_without_divergence" else A.RERUN
    # the points not submitted extend the times at T1: the last submission is then T1_EXT
    w.mark(r, head, at=A.T1_EXT + datetime.timedelta(minutes=5) if case == "rerun_after_t1" else None)
    now = A.T1_EXT + datetime.timedelta(hours=1)
    a = w.assess(now=now, t1=A.T1_EXT, t2=A.T2_EXT)
    assert a.mismatches
    for cmd in ("status", "plan-all", "deadlines", "timing", "ledgers"):
        assert w.main(cmd, now=now)[0] == 0, cmd
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"), now=now)
    assert rc == 2 and "do not fit" in err


def test_6_an_unknown_head_stops_all_but_status(w):
    r = w.run(a_of(1), "tree")
    w.mark(r, "[caseC:other]")
    rc, out, _ = w.main("status")
    assert rc == 0 and "UNKNOWN HEAD" in out
    for cmd in ("plan-all", "plan-missing", "deadlines", "timing", "ledgers", "rebuild-check", "frozen-check", "cost"):
        rc, _, err = w.main(cmd)
        assert rc == 2 and "without a head" in err, cmd


# ----------------------------------------------------------------------------- 7. 7-6: the differences and the checks

def complete_world(w, a_values=None, o_values=None, checks=("usable",) * 4):
    for k in range(1, 9):
        w.run(a_of(k), value=(a_values or {}).get(k))
        w.run(o_of(k), value=(o_values or {}).get(k, "3.29999"))
    for n, kind in zip((1, 2, 3, 4), checks):
        w.run(n, kind)


def test_7_the_bound_of_d_and_no_a(w):
    # B is V_EDGE 3.23579; |d| / sqrt(2) >= 0.004 is d^2 / 2 >= 0.000016
    hi = Fraction(V_EDGE) + Fraction(5657, 1000000)  # just above 0.004 x sqrt(2) = 0.0056569
    lo = Fraction(V_EDGE) + Fraction(5656, 1000000)
    complete_world(w, a_values={1: f"{hi:.6f}".rstrip("0"), 2: f"{lo:.6f}".rstrip("0")})
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"))
    data = json.loads((w.tmp / "s.json").read_text())
    assert rc == 0 and data["complete"], err
    rows = {r["condition"]: r for r in data["conditions"]}
    assert rows[C1.name]["cluster_diff"]["check_needed"] is True
    assert rows[C2.name]["cluster_diff"]["check_needed"] is False


def test_7_no_a_is_written(w):
    complete_world(w)
    for p in [*w.led.glob("*lr95n1_muonh_B2097152*.json"), *w.led.glob("*lr95n2_muonh_B2097152*.json")]:
        w.mark(json.loads(p.read_text()), A.D3A)  # every run of condition 2 (no mark half set, decision 21)
    w.run(o_of(2))  # O runs again; A is not submitted again
    # condition 2 without A: its A is absent after the cutoff -> (3) edge_not_extended, "Aなし"; its points not
    # submitted at T1 extend the times, so the cutoff is T2_EXT
    late = A.T2_EXT + datetime.timedelta(hours=1)
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"), now=late)
    data = json.loads((w.tmp / "s.json").read_text())
    rows = {r["condition"]: r for r in data["conditions"]}
    assert rows[C2.name]["cluster_diff"]["note"] == "Aなし" and rows[C2.name]["downstream_loss"]["cluster"] == "bridges2"


@pytest.mark.parametrize("n", [0, 2])
def test_7_the_reference_of_rec_must_be_one(w, n):
    led = w.ocean / "ledger" / "runs"
    p = next(led.glob("*s2_repro_muonw_B524288_K3250_s0_*.json"))
    if n == 0:
        p.unlink()
    else:
        shutil.copy(p, p.with_name(p.name.replace("j5025", "j9025")))
    w.rp = w.rp._replace(ocean_list_sha=None)  # the lists are not the point here
    with pytest.raises(A.S31Error, match="seed 0 runs of muonw"):
        A.stage2_seed0(w.rp, "muonw")


def test_7_d4_of_a_cancels_the_pairs_checks_which_end_unavailable_after_the_cutoff(w):
    w.run(1)  # rec muonw, pair w, usable before the stop
    w.run(a_of(6), "check")  # muon1: pair w stops
    a = w.assess(now=T2_ + datetime.timedelta(hours=1))
    assert a.four[A.UNITS4[0]]["final"] == "usable" and a.four[A.UNITS4[2]]["final"] == "unavailable"
    assert w.assess().four[A.UNITS4[2]]["final"] is None  # before the cutoff, not ended yet


def test_7_a_check_failed_rec_is_unavailable_and_the_drefs_comparison_stays(w):
    complete_world(w, checks=("check", "usable", "usable", "usable"))
    late = T2_ + datetime.timedelta(hours=1)
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"), now=late)
    data = json.loads((w.tmp / "s.json").read_text())
    four = {f["name"]: f for f in data["four"]}
    assert data["complete"] and four["rec_muonw"]["ended"] == "unavailable" and "diff" not in four["rec_muonw"]
    assert "diff" in four["dref_muonw"] and four["dref_muonw"]["dang"] == repr(
        S.H.TABLE_W[("dang", 2097152)].ref_val_loss)


def test_7_an_exhausted_check_is_unavailable_before_the_cutoff(w):
    for _ in range(3):
        w.run(3, "failed")
    assert w.assess().four[A.UNITS4[2]]["final"] == "unavailable"


# ----------------------------------------------------------------------------- 8. 7-7: the deadlines

def dl(w, now):
    rows = A.parse_sacct(w.sacct(), w.pts)
    return A.deadlines(now, rows, w.led, w.pts, w.repo, w.rp)


AFTER_T1 = T1 + datetime.timedelta(seconds=1)


def drop(w, n):
    """Remove the runs of point n (its ledgers and its sacct rows), as if it had never been submitted."""
    p = w.pt(n)
    for f in w.led.glob(f"*_{p.tid.test}_{p.tid.cmp_method}_B{p.tid.batch_tokens}_*.json"):
        f.unlink()
    w.rows = {j: r for j, r in w.rows.items() if not (r["name"].endswith(p.tid.test) and r["comment"].endswith(
        f"{p.tid.cmp_method} B{p.tid.batch_tokens} {p.tid.test}"))}


def test_8_nothing_left_at_t1_keeps_the_times(w):
    complete_world(w)
    got = dl(w, AFTER_T1)
    assert (got.t1, got.t2, got.extended) == (T1, T2_, False)
    assert dl(w, T1).extended is False  # 23:59:00 itself is not after T1
    late = dl(w, T2_ + datetime.timedelta(days=3))
    assert (late.t1, late.t2, late.extended) == (T1, T2_, False)  # no extension after the cutoff


def test_8_a_not_submitted(w):
    complete_world(w)
    drop(w, 20)
    assert dl(w, T1).extended is False  # not yet after T1
    got = dl(w, AFTER_T1)
    assert (got.t1, got.t2, got.extended) == (A.T1_EXT, A.T2_EXT, True)
    assert got.reasons == ["(a) 20 O muon2_B524288_b929 lr929p2: not submitted"]
    # extended once: nothing more at T2, whatever is left
    assert dl(w, A.T2_EXT + datetime.timedelta(days=1)).t2 == A.T2_EXT


def test_8_a_cancelled_before_it_started_is_a(w):
    complete_world(w)
    drop(w, 20)
    job = w.queued(20)
    w.unqueue(job, end=est(13, 0))
    assert dl(w, AFTER_T1).reasons == ["(a) 20 O muon2_B524288_b929 lr929p2: not submitted"]


def test_8_b_pending_at_t1(w):
    complete_world(w)
    rec = next(json.loads(p.read_text()) for p in w.led.glob("*lr929p2_muon2*.json"))
    (w.led / f"{rec['run_id']}.json").unlink()
    w.rows[rec["job_id"]].update(submit=est(14, 20), start=est(15, 1), end=est(15, 2))  # started after T1
    got = dl(w, est(15, 3))
    assert got.extended and got.reasons == ["(b) 20 O muon2_B524288_b929 lr929p2: PENDING"]
    w.rows[rec["job_id"]].update(start=None, end=None, state="PENDING")  # Start None: not started
    assert dl(w, est(15, 3)).reasons == ["(b) 20 O muon2_B524288_b929 lr929p2: PENDING"]


def test_8_c_a_rerun_needed_and_a_rerun_running(w):
    for k in range(1, 9):
        w.run(a_of(k))
        if k != 8:
            w.run(o_of(k))
    for n in (1, 2, 3, 4):
        w.run(n)
    w.run(20, "failed")
    got = dl(w, AFTER_T1)
    assert got.reasons == ["(c) 20 O muon2_B524288_b929 lr929p2: needs a rerun (retryable, waiting)"]
    w.run(20, "running", end=False, start=est(14, 23))  # the retry runs at T1: no extension
    assert dl(w, AFTER_T1).extended is False


def test_8_c_rule_1_at_t1_is_before_the_last_submission(w):
    complete_world(w)
    rec = w.run(20, "tree")  # condition 8 has 2 O runs now; the one with the smaller job id is used: make it unusable
    first = next(json.loads(p.read_text()) for p in sorted(w.led.glob("*lr929p2_muon2*.json")))
    w.rows[rec["job_id"]].update(submit=est(11, 0))
    (w.led / f"{first['run_id']}.json").write_text(json.dumps(dict(first, tree_changed=True, tree_changed_note="x")))
    got = dl(w, AFTER_T1)
    assert got.extended and all(r.startswith("(c)") and "needs_rerun" in r for r in got.reasons)


def test_8_d_checking_at_t1(w):
    complete_world(w)
    w.run(a_of(2), "diverged")
    got = dl(w, AFTER_T1)
    assert got.extended and got.reasons[0].startswith("(d)")


def test_8_points_not_counted(w):
    complete_world(w)
    for p in w.led.glob("*lr95p2_muon2_B524288*.json"):  # condition 1's O, pair h
        p.unlink()
    w.rows = {j: r for j, r in w.rows.items() if not (r["name"].endswith("lr95p2") and "B524288" in r["comment"])}
    w.run(o_of(2), "check")  # D4 stops pair h: its points (and its checks) do not extend
    assert dl(w, AFTER_T1).extended is False


def test_8_what_came_after_t1_is_not_in_its_state(w):
    complete_world(w)
    d = w.run(a_of(2), "diverged", start=est(14, 23, 30))  # ends after T1: not in T1's state
    assert dl(w, AFTER_T1).extended is False
    w.rows[d["job_id"]].update(end=est(14, 23, 50))  # ended before T1: checking at T1
    assert dl(w, AFTER_T1).extended is True
    w.rows[d["job_id"]].update(end=est(15, 1))
    late_mark = w.run(o_of(1), "check", start=est(15, 2))  # D4 after T1
    assert late_mark and dl(w, AFTER_T1).extended is False
    one = dl(w, est(15, 3))
    two = dl(w, est(16, 20))  # both after T1 and before T2: the same answer
    assert (one.extended, one.t1) == (two.extended, two.t1)


def test_8_a_mark_after_t1_is_left_out(w):
    complete_world(w)
    rec = next(json.loads(p.read_text()) for p in w.led.glob("*lr929p2_muon2*.json"))
    w.mark(rec, A.D3A, at=est(15, 2))  # after T1: at T1 the point was a usable run
    assert dl(w, AFTER_T1).extended is False
    w.mark(rec, A.D3A, at=est(14, 22))  # before T1: the point was not submitted again at T1
    assert dl(w, AFTER_T1).extended is True


def test_8_the_same_records_give_the_same_answer_later(w):
    complete_world(w)
    drop(w, 20)
    first = dl(w, AFTER_T1)
    w.run(20, start=est(15, 2))  # submitted after T1, before the new T1
    w.run(20, "failed", start=est(17, 0))
    w.queued(20, "RUNNING", submit=est(17, 2), start=est(17, 3))  # a third one running
    for now in (est(15, 3), est(17, 4)):
        got = dl(w, now)
        assert (got.t1, got.t2, got.extended, got.reasons) == (first.t1, first.t2, first.extended, first.reasons)


def test_8_a_ledger_of_a_job_sacct_does_not_show_stops(w):
    rec = w.run(1)
    del w.rows[rec["job_id"]]
    with pytest.raises(A.S31Error, match="sacct does not show"):
        dl(w, AFTER_T1)


def test_8_sacct_rows(w):
    w.run(1)
    w.rows["22113208"] = dict(name="commentcheck", comment="0000000 muonw B524288 lr95c", submit=est(9, 13),
                              start=None, end=est(9, 13), state="CANCELLED")
    w.rows["23999998"] = dict(name="exp03-todo12-anvil-check", comment="", submit=est(9, 14), start=est(9, 14),
                              end=est(9, 15), state="COMPLETED")
    rows = A.parse_sacct(w.sacct(), w.pts)
    assert [j.test for j in rows] == ["anvrec"]  # other names are not read
    line = f"23999996|exp03-todo12-s3-dref|{w.head} muonh B2097152 dref|2026-11-10T01:00:00|Unknown|Unknown|PENDING"
    (one,) = A.parse_sacct(line, w.pts)
    assert one.start is None and one.end is None and one.submit == est(10, 1)  # America/New_York, EST
    w.rows["23999997"] = dict(name="exp03-todo12-s3-lr975n1", comment=f"{w.head} muonw B524288 lr975n1",
                              submit=est(10, 1), start=None, end=None, state="PENDING")  # no such point
    with pytest.raises(A.S31Error, match="names none of the 20 points"):
        A.parse_sacct(w.sacct(), w.pts)
    w.rows["23999997"]["comment"] = "garbled"
    with pytest.raises(A.S31Error, match="names none of the 20 points"):
        A.parse_sacct(w.sacct(), w.pts)


def test_8_one_test_name_of_several_conditions(w):
    for n in (a_of(3), a_of(5), a_of(6)):  # lr975n1 of conditions 3, 5 and 6
        w.queued(n)
    rows = A.parse_sacct(w.sacct(), w.pts)
    assert sorted((j.method, j.batch) for j in rows) == [("muon1", 524288), ("muonh", 524288), ("muonh", 2097152)]
    a = w.assess()
    assert [a.state[w.pt(n)].state for n in (a_of(3), a_of(5), a_of(6))] == ["waiting"] * 3


def test_8_the_time_rule_excludes_only_when_its_job_ended_by_t1(w):
    complete_world(w)
    for p in w.led.glob("*lr95p2_muon2_B131072*.json"):  # condition 7's O, a 1/4x point
        p.unlink()
    w.rows = {j: r for j, r in w.rows.items() if not (r["name"].endswith("lr95p2") and "B131072" in r["comment"])}
    rec_job = min((j for j, r in w.rows.items() if r["name"].endswith("anvrec")), key=int)
    slow(w, rec_job, r=2.4)  # 1/4x: 75 min x 2.4 = 180 > 170
    assert dl(w, AFTER_T1).extended is False
    w.rows[rec_job].update(end=est(15, 0))  # the job of r ended after T1: the kind counts
    assert dl(w, AFTER_T1).extended is True


def slow(w, job, r, step_s=1.1):
    """Write the step 500 and 1000 lines of job's Slurm output so that r is r (stage 2's step_seconds are 1.1)."""
    name = w.rows[job]["name"]
    d = Fraction(str(r)) * Fraction(str(step_s)) * 500
    out = w.repo / "logs" / f"{name}-{job}.out"
    old = out.read_text() if out.exists() else ""
    out.write_text(f"step:500/3250 train_time:600.000s step_avg:1200.00ms\nstep:1000/3250 val_loss:{V_A} "
                   f"train_time:1150.000s step_avg:1150.00ms\nstep:1000/3250 train_time:{600 + float(d):.3f}s "
                   f"step_avg:1.00ms\n" + old)


# ----------------------------------------------------------------------------- 9. 7-8: the time rule

def tm(w, until=None):
    return A.timing(A.parse_sacct(w.sacct(), w.pts), w.repo, w.rp, w.led, until=until)


def test_9_r_its_window_and_no_val_value(w):
    rec = w.run(1)
    slow(w, rec["job_id"], r=1.3)
    got = tm(w)
    assert got.status == "decided" and abs(got.r - 1.3) < 1e-9 and got.job.job_id == rec["job_id"]
    assert got.job.end is not None and got.job.end.isoformat() in "\n".join(got.lines)
    for cmd in ("timing", "status"):
        rc, out, err = w.main(cmd)
        assert rc == 0 and V_A not in out + err and "1.3000" in out
    assert tm(w).r == got.r  # the same records, the same r


def test_9_the_first_muonw_job_decides_and_does_not_change(w):
    first = w.queued(1, "RUNNING", start=est(10, 1))
    h = w.run(2)
    slow(w, h["job_id"], r=1.0)
    assert tm(w).status == "not_yet"  # muonw's first job runs without the step 1000 line: muonh is not looked at
    (w.repo / "logs" / f"exp03-todo12-s3-anvrec-{first}.out").write_text("")
    slow(w, first, r=1.2)
    got = tm(w)
    assert got.job.job_id == first and abs(got.r - 1.2) < 1e-9
    later = w.run(1)
    slow(w, later["job_id"], r=2.0)
    assert tm(w).job.job_id == first


def test_9_muonh_when_muonws_first_job_ended_without_step_1000(w):
    a = w.run(1, "failed")
    h = w.run(2)
    slow(w, h["job_id"], r=1.1)
    got = tm(w)
    assert got.job.job_id == h["job_id"] and any(f"job {a['job_id']}" in x for x in got.lines)


def test_9_no_r_when_both_first_jobs_ended_without_step_1000(w):
    w.run(1, "failed")
    w.run(2, "failed")
    later = w.run(2)
    slow(w, later["job_id"], r=3.0)  # a later job is not looked at
    got = tm(w)
    assert got.status == "unavailable" and got.stopped == ()


def test_9_step_1000_without_step_500_stops(w):
    rec = w.run(1)
    out = w.repo / "logs" / f"exp03-todo12-s3-anvrec-{rec['job_id']}.out"
    out.write_text("step:1000/3250 train_time:1150.000s step_avg:1150.00ms\n")
    with pytest.raises(A.S31Error, match="no step 500 line"):
        tm(w)


@pytest.mark.parametrize("kind,limit", [("4x", 170 / (1.75 * 60)), ("1/4x", 170 / 75), ("dref", 170 / 72),
                                        ("1x", 170 / 66)])
def test_9_the_170_minutes_unrounded(w, kind, limit):
    rec = w.run(1)
    slow(w, rec["job_id"], r=round(limit + 0.0005, 4))
    assert kind in tm(w).stopped
    w2 = w.run(1)
    assert w2  # the first job decides; write it again just below
    (w.repo / "logs" / f"exp03-todo12-s3-anvrec-{rec['job_id']}.out").write_text("")
    slow(w, rec["job_id"], r=round(limit - 0.0005, 4))
    assert kind not in tm(w).stopped


def test_9_the_stopped_kinds_are_not_submitted(w):
    rec = w.run(1)
    slow(w, rec["job_id"], r=1.7)  # 4x: 105 min x 1.7 = 178.5 > 170; the others not
    rc, out, err = w.main("plan-missing")
    assert rc == 0 and not any(p.line in out for p in w.pts if p.kind == "4x")
    assert all(p.line in out for p in w.pts if p.kind != "4x" and p.order != 1)
    x = w.run(7, "failed")
    rc, _, err = w.main("plan-retry", "--job", x["job_id"])
    assert rc == 2 and "the time rule stops 4x" in err
    job = w.queued(8)
    for cmd in ("status", "timing"):  # 6-5 in both (revision 4, S2)
        rc, out, _ = w.main(cmd)
        assert rc == 0 and f"the time rule stops 4x (r 1.7000): scancel {job} (a reason of time); ask the user" in out


# ----------------------------------------------------------------------------- 10. 7-9: the table and V3

def no_values(text):
    return not any(m in text for m in MARKERS)


JUDGED = ("recorded_only", "lower_of_A_and_O", "dang_check_needed", "within", "check_needed", "cluster_diff",
          "downstream_loss", "d_mean", "four_mean")


def test_10_nothing_of_a_value_before_complete(w):
    complete_world(w)
    drop(w, 20)  # not complete: condition 8 waits for O
    w.queued(20)
    sel = w.tmp / "s.json"
    outs = [w.main(cmd) for cmd in ("status", "plan-all", "plan-missing", "deadlines", "timing", "consts", "ledgers",
                                    "rebuild-check", "frozen-check")]
    outs.append(w.main("cost", stdin=w.pt(20).line + "\n"))
    outs.append(w.main("select", "--out", str(sel)))
    for rc, out, err in outs:
        assert rc == 0, err
        assert no_values(out + err) and not any(k in out + err for k in JUDGED)
    data = sel.read_text()
    assert no_values(data) and not any(f'"{k}"' in data for k in JUDGED)
    sel_d = json.loads(data)
    assert sel_d["complete"] is False and sel_d["e4"] is None
    assert all(e["needs_setting_check"] is None and e["needs_cluster_check"] is None and e["withheld_until_complete"]
               for e in sel_d["lr_table"]["entries"])


def test_10_complete_needs_the_four_ended(w):
    complete_world(w)
    drop(w, 4)
    w.queued(4, "RUNNING", start=est(12, 0))
    assert A.is_complete(w.assess()) is False
    w.unqueue(w.queue[0].split("|")[0])
    assert A.is_complete(w.assess()) is False  # dref muonh absent before the cutoff: not ended
    assert A.is_complete(w.assess(now=T2_ + datetime.timedelta(hours=1)))  # "確かめできず" after the cutoff


def test_10_complete_writes_the_values_once(w):
    complete_world(w)
    sel = w.tmp / "s.json"
    rc, out, err = w.main("select", "--out", str(sel))
    data = json.loads(sel.read_text())
    assert rc == 0 and data["complete"] and "the 48 hours" in out
    rows = {r["condition"]: r for r in data["conditions"]}
    r1 = rows[C1.name]
    assert r1["mark"] == "inside" and r1["A"]["value"] == V_A and r1["O"]["value"] == "3.29999" and r1["B"]["value"] == \
        V_EDGE and r1["downstream_loss"] == dict(value=V_A, cluster="anvil", job_id=r1["A"]["run_id"].split("_j")[-1])
    assert r1["recorded_only"]["lower_of_A_and_O"] == "A"
    assert rows["muonw_B524288_b95"]["downstream_loss"]["cluster"] == "bridges2"
    assert data["e4"] is not None and data["summary"]["n_four"] == 4
    assert data["frozen"]["first_commit"] == w.head
    rc, _, err = w.main("select", "--out", str(sel))
    assert rc == 2 and "never overwritten" in err


def test_10_a_stopped_condition_withholds_only_what_it_feeds(w):
    complete_world(w)
    w.run(o_of(2), "check")  # pair h stops: conditions 1-5, 7, 8 stopped; condition 6 (muon1, pair w) is not
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"))
    assert rc == 0, err
    data = json.loads((w.tmp / "s.json").read_text())
    entries = data["lr_table"]["entries"]
    stopped = {c.name for c in A.CASE_C if c.pair == "h"}
    assert {c.name for c in A.CASE_C if c.pair == "w"} == {C6.name}
    for e in entries:  # every other source is decided, so only what a stopped condition feeds has no m
        assert (e["m"] is None) == bool(stopped & set(e["sources"])), e
        if e["m"] is None:
            assert any(f"{n} stopped" in e["reason"] for n in stopped)
    w1 = next(e for e in entries if e["method"] == "muonw" and e["beta"] == "95" and e["batch"] == 524288)
    assert w1["m"] is not None and data["lr_table"]["withheld"] == []  # pair h's other conditions are not withheld


def test_10_case_c_and_the_cluster_check_go_to_what_they_feed(w):
    hi = Fraction(V_EDGE) + Fraction(6, 1000)
    complete_world(w, a_values={6: f"{hi}"})  # condition 6 (muon1 524288 975): d = 0.006, a check is needed
    w.main("select", "--out", str(w.tmp / "s.json"))
    entries = json.loads((w.tmp / "s.json").read_text())["lr_table"]["entries"]
    fed = [e for e in entries if C6.name in e["sources"]]
    assert fed and all(e["case_c"] and e["note"] == A.NOTE_C and e["needs_cluster_check"] for e in fed)
    assert any(e["how"] == "from_beta" for e in fed)
    other = next(e for e in entries if e["method"] == "muonw" and e["beta"] == "95" and e["batch"] == 524288)
    assert other["case_c"] is False and other["needs_cluster_check"] is False


@pytest.mark.parametrize("change", ["frozen", "uncommitted", "switch"])
def test_10_select_stops_on_a_changed_tree(w, change):
    complete_world(w)
    target = {"frozen": A.FROZEN[0], "uncommitted": A.FROZEN[1], "switch": "scripts/track3_cmp_ledger.py"}[change]
    (w.repo / target).parent.mkdir(parents=True, exist_ok=True)
    (w.repo / target).write_text("changed\n")
    if change != "uncommitted":
        git(w.repo, "add", "-A")
        git(w.repo, "commit", "-q", "-m", "change")
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"))
    assert rc == 2 and {"frozen": "frozen files differ", "uncommitted": "uncommitted changes",
                        "switch": "files of revision 7 (7) differ"}[change] in err
    rc, _, err = w.main("frozen-check")
    assert (rc == 0) == (change == "uncommitted")


# ----------------------------------------------------------------------------- 11. the Anvil job (sec. 4-1)

ANVIL_JOB = "experiments/exp03_track3_baseline/todo12_anvil_train.sbatch"
BLOCK = ("# --- expected values (spec 14-5 sec. 4-1) ---", "# --- end of expected values ---")
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*)
        if [ -n "$FAKE_VERSIONS" ]; then echo "$FAKE_VERSIONS"; else
            echo '{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "python": "3.12.14", "torch": "2.14.0+cu130", "triton": "3.8.0"}'
        fi
        exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    scripts/upload_track3_cmp_wandb.py) echo "upload stand-in: nothing sent"; exit 1 ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_NVIDIA_SMI = """#!/bin/sh
case "$*" in
    -L) [ -z "$FAKE_NO_GPU" ] || exit 9; echo "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-x)" ;;
    *noheader*) echo "NVIDIA H100 80GB HBM3, 81559 MiB, 615.71.09" ;;
    *) echo "name, memory.total [MiB], driver_version"; echo "NVIDIA H100 80GB HBM3, 81559 MiB, 615.71.09" ;;
esac
"""


def block_of(text):
    lines = text.splitlines(keepends=True)
    i, j = lines.index(BLOCK[0] + "\n"), lines.index(BLOCK[1] + "\n")
    return lines, i, j


class Job(T2.Tree):
    """T2's tree with the Anvil job and the wrapper, the job's block of expected values rewritten for this $PROJECT and
    these stand-ins (spec 14-5 sec. 4-1: the tests rewrite only that block)."""

    def __init__(self, tmp, **want):
        super().__init__(tmp, stage3=True)
        for rel in ("scripts/track3_cmp_ledger_anvil.py", ANVIL_JOB):
            shutil.copy(REPO / rel, self.repo / rel)
        (self.project / "envs" / "soap" / "bin" / "python").write_text(FAKE_PYTHON)
        (self.bin / "nvidia-smi").write_text(FAKE_NVIDIA_SMI)
        (self.project / "wandb").mkdir()
        values = dict(ANVIL_PROJECT=str(self.project), WANT_PIP_SHA=hashlib.sha256(b"torch==2.14.0\n").hexdigest(),
                      WANT_MANIFEST_SHA=hashlib.sha256(b"{}\n").hexdigest())
        values.update(want)
        lines, i, j = block_of((self.repo / ANVIL_JOB).read_text())
        for k in range(i + 1, j):
            name = lines[k].split("=", 1)[0]
            if name in values:
                lines[k] = f"{name}={values[name]}\n" if " " not in values[name] else f'{name}="{values[name]}"\n'
        (self.repo / ANVIL_JOB).write_text("".join(lines))
        self.commit("anvil")

    def anvil(self, **kw):
        env = dict(T12_STAGE="3", T12_TEST="anvrec", CMP_METHOD="muonw", CMP_SETTING="rec", CMP_SEED="0",
                   CMP_RECORD_MATRIX="1", T12_B="524288", T12_K="3250", CAP_MIN="180", SUBMIT_COMMIT=self.head,
                   RETRY_OF="", SLURM_CLUSTER_NAME="anvil", SLURM_CPUS_ON_NODE="12", FAKE_LIMIT="3:00:00",
                   LD_LIBRARY_PATH="/spack/openmpi/lib", CC="mpicc", CXX="mpiCC", LD_PRELOAD="/apps/xalt/libxalt.so")
        env.update(kw)
        res = self.run(ANVIL_JOB.split("/")[-1], **env)
        return res


def test_11_the_job_differs_only_in_the_rows_of_sec_4_1():
    import difflib
    old = (EXP / "todo12_train.sbatch").read_text().splitlines()
    new = (REPO / ANVIL_JOB).read_text().splitlines()
    allowed = (BLOCK[0], "# Spec 14-5 sec. 4-1 (decision 5)", "# Spec 14-5 sec. 4-1: Anvil's $PROJECT",
               "GOT_MANIFEST_SHA=", "# Spec 14-5 sec. 4-1: revision 7 (3)(v)", '    [ "$GPU_NAME" = "$WANT_GPU" ]')
    seen = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        assert op != "delete", old[i1:i2]
        if op == "replace":
            pair = (old[i1:i2], new[j1:j2])
            assert pair in ((["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1"],
                             ["#SBATCH --partition=ai", "#SBATCH --account=cis261753-ai", "#SBATCH --gpus-per-node=1",
                              "#SBATCH --cpus-per-task=12"]),
                            (['LEDGER=("$PY" scripts/track3_cmp_ledger.py)'],
                             ['LEDGER=("$PY" scripts/track3_cmp_ledger_anvil.py)'])), pair
            seen.append(pair[1][0])
            continue
        first = new[j1]
        assert any(first.startswith(a) for a in allowed), new[j1:j2]
        seen.append(first)
    assert len(seen) == 8  # the 2 replacements and the 6 inserted pieces
    lines, i, j = block_of((REPO / ANVIL_JOB).read_text())
    body = "".join(lines[:i] + lines[j + 1:])
    assert all(v not in body for v in ("/anvil/projects/x-cis261753", "d14a0a46", "a9c63e45", "92400"))


def test_11_dry_run_on_a_compute_node(tmp_path):
    t = Job(tmp_path)
    res = t.anvil()
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert out.rstrip().endswith("DRY_RUN: nothing was run")
    assert "LD_LIBRARY_PATH=/spack/openmpi/lib CC=mpicc CXX=mpiCC (unset now)" in out
    assert "environment after unset: LD_LIBRARY_PATH='' CC='' CXX=''" in out
    assert "LD_PRELOAD=/apps/xalt/libxalt.so (kept)" in out and "module list exit" in out  # module is not defined
    assert "CPUs 12 (SLURM_CPUS_ON_NODE) = 12" in out and "versions = the expected values" in out
    assert "pip freeze sha256" in out and "train-code-check" not in res.stderr


def test_11_dry_run_on_a_login_node(tmp_path):
    t = Job(tmp_path)
    res = t.anvil(SLURM_JOB_ID=None, SLURM_CPUS_ON_NODE=None)
    assert res.returncode == 0, res.stderr
    assert "the number of CPUs is not checked" in res.stdout and "the time limit is not checked" in res.stdout


@pytest.mark.parametrize("kw,err", [
    (dict(SLURM_CPUS_ON_NODE=None), "SLURM_CPUS_ON_NODE is not set"),
    (dict(SLURM_CPUS_ON_NODE="8"), "SLURM_CPUS_ON_NODE is 8, not 12"),
    (dict(PROJECT="/elsewhere"), "not "),
    (dict(FAKE_VERSIONS='{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "torch": "2.14.0", "triton": "3.8.0"}'),
     "versions differ: torch"),
    (dict(FAKE_VERSIONS='{"cuda": "13.0", "cudnn": "92400", "nccl": "2.30.7", "torch": "2.14.0+cu130", '
                        '"triton": "3.8.0"}'), "cudnn '92400' (str), not 92400 (int)"),
    (dict(FAKE_VERSIONS='{"cuda": "13.0", "cudnn": null, "nccl": "2.30.7", "torch": "2.14.0+cu130", '
                        '"triton": "3.8.0"}'), "cudnn None"),  # a GPU is seen: null is a difference
])
def test_11_refusals(tmp_path, kw, err):
    t = Job(tmp_path)
    res = t.anvil(**kw)
    assert res.returncode == 1 and err in res.stderr, res.stderr


def test_11_the_manifest_and_wandb(tmp_path):
    t = Job(tmp_path)
    (t.project / "data" / "track3" / "manifest_103.json").write_text("{ }\n")
    res = t.anvil()
    assert res.returncode == 1 and "the SHA-256 of" in res.stderr and "revision 7 (3)(iv)" in res.stderr
    (t.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")
    (t.project / "wandb").rmdir()
    res = t.anvil()
    assert res.returncode == 1 and "wandb is not a directory" in res.stderr


@pytest.mark.parametrize("gone", [False, True])
def test_11_no_gpu_seen_in_dry_run(tmp_path, gone):
    t = Job(tmp_path)
    if gone:
        (t.bin / "nvidia-smi").unlink()  # no nvidia-smi at all: set -e does not stop
    versions = ('{"cuda": "13.0", "cudnn": null, "nccl": "unavailable: RuntimeError", "torch": "2.14.0+cu130", '
                '"triton": "3.8.0"}')
    res = t.anvil(SLURM_JOB_ID=None, SLURM_CPUS_ON_NODE=None, FAKE_NO_GPU="1", FAKE_VERSIONS=versions)
    assert res.returncode == 0, res.stderr
    assert "cudnn is None, not compared" in res.stdout and "nccl is 'unavailable: RuntimeError', not compared" in \
        res.stdout


# ----------------------------------------------------------------------------- 12. the submit script (sec. 6)

SUBMIT = "experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh"
SHIM_PYTHON = """#!/bin/sh
case "$1" in
    scripts/track3_cmp_s31_anvil.py) shift; exec REALPY -B -c '
import datetime, json, sys
sys.path.insert(0, "scripts")
import track3_cmp_s31_anvil as A
c = json.load(open(sys.argv[1]))
A.default_replica = lambda: A.Replica(*map(A.Path, c["paths"]), ocean_list_sha=c["osha"], home_list_sha=c["hsha"])
A.now_utc = lambda: datetime.datetime.fromisoformat(c["now"])
A.SWITCH_BASE = c["switch_base"]
for k, v in c["anvil"].items():
    A.ANVIL[k] = v
sys.exit(A.main(sys.argv[2:]))' "$SHIM" "$@" ;;
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "torch": "2.14.0+cu130", "triton": "3.8.0"}'; exit 0 ;; esac ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_SQUEUE = """#!/bin/sh
fmt=""
while [ $# -gt 0 ]; do case "$1" in -o) fmt=$2; shift ;; esac; shift; done
[ -s "$FAKE_QUEUE_FILE" ] || exit 0
case "$fmt" in
    "%i %j %Z %k") awk -F'|' -v d="$FAKE_WORKDIR" '{ print $1 " " $2 " " d " " $4 }' "$FAKE_QUEUE_FILE" ;;
    "%j|%k") awk -F'|' '{ print $2 "|" $4 }' "$FAKE_QUEUE_FILE" ;;
    *) cat "$FAKE_QUEUE_FILE" ;;
esac
"""
FAKE_SACCT = """#!/bin/sh
cat "$FAKE_SACCT_FILE"
"""
FAKE_SCONTROL = """#!/bin/sh
echo "ClusterName             = ${FAKE_CLUSTER:-anvil}"
"""
FAKE_MYQUOTA = """#!/bin/sh
echo "projects  649.5G  307300 files (quota 1000000)"
"""


class Submit:
    """The World's clone with every file the submit script and its commands read, stand-ins for Slurm and a python that
    gives track3_cmp_s31_anvil.py the World's replica and a fixed time."""

    def __init__(self, w, now=NOW):
        self.w, self.now = w, now
        for rel in [f"scripts/{n}" for n in T2.COPIED] + ["scripts/track3_cmp_ledger_anvil.py",
                                                         "scripts/track3_cmp_s31_anvil.py", SUBMIT, ANVIL_JOB]:
            (w.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, w.repo / rel)
        git(w.repo, "add", "-A")
        git(w.repo, "commit", "-q", "-m", "scripts")
        self.bin = w.tmp / "bin"
        self.bin.mkdir()
        envbin = w.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        for path, body in ((envbin / "python", SHIM_PYTHON), (self.bin / "squeue", FAKE_SQUEUE),
                           (self.bin / "sacct", FAKE_SACCT), (self.bin / "scontrol", FAKE_SCONTROL),
                           (self.bin / "myquota", FAKE_MYQUOTA), (self.bin / "sbatch", T2.FAKE_SBATCH)):
            path.write_text(body)
            path.chmod(0o755)
        self.switch_base = git(w.repo, "rev-parse", "HEAD")
        self.later = None  # a time the second and later deadlines calls see (with the shim of the test below)

    @property
    def head(self):
        return git(self.w.repo, "rev-parse", "HEAD")

    def run(self, *args, dry=True, stdin="", **extra):
        w = self.w
        (w.tmp / "shim.json").write_text(json.dumps(dict(
            paths=[str(w.rp.ocean), str(w.rp.home), str(w.rp.ocean_list), str(w.rp.home_list)], osha=w.rp.ocean_list_sha,
            hsha=w.rp.home_list_sha, now=self.now.isoformat(), switch_base=self.switch_base,
            later=self.later.isoformat() if self.later else None,
            anvil=dict(manifest_sha256=A.ANVIL["manifest_sha256"], pip_freeze_sha256=A.ANVIL["pip_freeze_sha256"]))))
        (w.tmp / "queue.txt").write_text("\n".join(w.queue) + ("\n" if w.queue else ""))
        (w.tmp / "sacct.txt").write_text(w.sacct() if w.rows else "")
        env = {k: v for k, v in os.environ.items() if not k.startswith((
            "SLURM", "DRY_RUN", "CAP_", "RETRY_OF", "FAKE_", "CMP_", "SWEEP_", "PROBE_", "CUBLAS_", "T12_",
            "SUBMIT_COMMIT", "TORCHDYNAMO_", "TORCH_COMPILE_", "TORCHINDUCTOR_", "NVIDIA_TF32_OVERRIDE", "WANDB_",
            "PYTHONPATH"))}
        env.update(HOME=str(w.tmp / "home"), PROJECT=str(w.project), USER="u", PATH=f"{self.bin}:{os.environ['PATH']}",
                   SHIM=str(w.tmp / "shim.json"), FAKE_QUEUE_FILE=str(w.tmp / "queue.txt"),
                   FAKE_SACCT_FILE=str(w.tmp / "sacct.txt"), FAKE_WORKDIR=str(w.repo), CALLS=str(w.tmp / "calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        env = {k: v for k, v in env.items() if v is not None}
        return subprocess.run(["/bin/bash", SUBMIT, *args, "--s2-verdict", VERDICT_REL], input=stdin,
                              capture_output=True, text=True, env=env, cwd=w.repo, timeout=600)

    def calls(self):
        path = self.w.tmp / "calls.txt"
        out, cur = [], []
        for line in (path.read_text().splitlines() if path.exists() else []):
            if line == "--":
                out.append(cur)
                cur = []
            else:
                cur.append(line)
        return out


@pytest.fixture
def sub(w):
    return Submit(w)


def test_12_all_shows_the_20_jobs_in_order(sub):
    res = sub.run("all")
    assert res.returncode == 0, res.stderr
    shown = [x[len("DRY_RUN: "):] for x in res.stdout.splitlines() if x.startswith("DRY_RUN: sbatch")]
    assert len(shown) == 20
    head = sub.head
    for line, p in zip(shown, sub.w.pts):
        m, b, k, test, setting, mu, lr = p.line.split()
        assert line.startswith(f"sbatch --job-name=exp03-todo12-s3-{test} --time=03:00:00 "
                               f"--comment=\"{head} {m} B{b} {test}\" --export=ALL,T12_STAGE=3,T12_TEST={test},"
                               f"CMP_METHOD={m},CMP_SETTING={setting},CMP_SEED=0,CMP_RECORD_MATRIX=1,T12_B={b},T12_K={k},"
                               f"CAP_MIN=180,SUBMIT_COMMIT={head},RETRY_OF=")
        assert (f",CMP_MU={mu}" in line) == (mu != "-") and (f",CMP_LR_MULT={lr}" in line) == (lr != "-")
        assert line.endswith(" experiments/exp03_track3_baseline/todo12_anvil_train.sbatch")
    assert "projects  649.5G  307300 files" in res.stdout and "DRY_RUN: nothing was submitted" in res.stdout
    assert no_values(res.stdout + res.stderr)


def test_12_a_real_submission(sub):
    res = sub.run("all", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    calls = sub.calls()
    assert len(calls) == 20 and calls[0][:4] == ["--job-name=exp03-todo12-s3-anvrec", "--time=03:00:00",
                                                f"--comment={sub.head} muonw B524288 anvrec",
                                                calls[0][3]] and calls[0][-1].endswith("todo12_anvil_train.sbatch")


@pytest.mark.parametrize("case,err", [
    ("cluster", "ClusterName is bridges2, not anvil"), ("dirty", "working tree is not clean"),
    ("logs", "logs/ is missing"), ("other_job", "jobs are running or waiting from this tree"),
    ("variable", "this shell has CMP_SEED"), ("switch", "the files of the jobs and the choice changed"),
    ("wandb", "wandb is not a directory"), ("verdict", "stage 2's verdict"), ("threshold", "THRESHOLD_CONFIRMED is False"),
    ("replica", "rebuild-check failed"), ("deadline", "the last submission has passed"), ("cap", "cap of 180 SU")])
def test_12_refusals(sub, case, err):
    w, extra = sub.w, {}
    if case == "cluster":
        extra["FAKE_CLUSTER"] = "bridges2"
    elif case == "dirty":
        (w.repo / "x.txt").write_text("x")
    elif case == "logs":
        shutil.rmtree(w.repo / "logs")
    elif case == "other_job":
        w.queue.append(f"23999990|exp03-todo11-other|PENDING|{sub.head} x")
    elif case == "variable":
        extra["CMP_SEED"] = "1"
    elif case == "switch":
        (w.repo / "scripts" / "track3_cmp_run_check.py").write_text("# changed\n")
        git(w.repo, "add", "-A")
        git(w.repo, "commit", "-q", "-m", "change")
    elif case == "wandb":
        (w.project / "wandb").rmdir()
    elif case == "verdict":
        (w.repo / VERDICT_REL).write_text("{}\n")
        git(w.repo, "add", "-A")
        git(w.repo, "commit", "-q", "-m", "verdict")
        sub.switch_base = sub.head
    elif case == "threshold":
        s = (w.repo / S.SCRIPT).read_text().replace("THRESHOLD_CONFIRMED = True", "THRESHOLD_CONFIRMED = False")
        (w.repo / S.SCRIPT).write_text(s)
        git(w.repo, "add", "-A")
        git(w.repo, "commit", "-q", "-m", "v1")
        sub.switch_base = sub.head
    elif case == "replica":
        (w.ocean / "ledger" / "extra.txt").write_text("x")
    elif case == "deadline":
        sub.now = A.T1_EXT + datetime.timedelta(minutes=1)
    elif case == "cap":
        rec = w.run(1)
        w.rows[rec["job_id"]].update(start=est(10, 0), end=est(17, 13))  # 181 hours
    res = sub.run("missing" if case == "cap" else "all", **extra)
    assert res.returncode == 1 and err in res.stderr, res.stderr[-2000:]
    assert "DRY_RUN: sbatch" not in res.stdout


def test_12_the_frozen_files_after_the_first_submission(sub):
    w = sub.w
    first = sub.head  # the commit of the first submission
    w.rows["23100001"] = dict(name="exp03-todo12-s3-anvrec", comment=f"{first} muonw B524288 anvrec",
                              submit=est(10, 0), start=None, end=None, state="PENDING")
    w.queue.append(f"23100001|exp03-todo12-s3-anvrec|PENDING|{first} muonw B524288 anvrec")
    (w.repo / A.FROZEN[2]).write_text((w.repo / A.FROZEN[2]).read_text() + "# changed\n")
    git(w.repo, "add", "-A")
    git(w.repo, "commit", "-q", "-m", "frozen")
    w.queue.clear()
    res = sub.run("missing")
    assert res.returncode == 1 and "frozen files differ" in res.stderr


def test_12_the_watch_warns_and_waits_and_cancelled_jobs_do_not_refuse_by_number(sub):
    w = sub.w
    for k in range(70):  # cancelled before they started: no SU, no refusal by their number
        w.rows[str(23200000 + k)] = dict(name="exp03-todo12-s3-dref", comment=f"{w.head} muonw B2097152 dref",
                                         submit=est(10, 0), start=None, end=est(10, 1), state="CANCELLED")
    rec = w.run(1)
    w.rows[rec["job_id"]].update(start=est(10, 2), end=est(11, 16))  # 38 hours used
    res = sub.run("missing", dry=False, stdin="no\n")
    assert res.returncode == 1 and "WARNING: the use may pass the watch of 38 SU" in res.stdout
    assert "nothing was submitted" in res.stdout and not sub.calls()  # it waited for the answer (read -p shows no
    # prompt without a terminal)


# ----------------------------------------------------------------------------- 13. the check job (sec. 4-2)

CHECK = REPO / "checks" / "anvil_s31_job_check" / "anvil_job_check.sbatch"


def sbatch_lines(path):
    return [x for x in Path(path).read_text().splitlines() if x.startswith("#SBATCH")]


def test_13_the_sbatch_lines_of_the_check_job():
    job, check = sbatch_lines(REPO / ANVIL_JOB), sbatch_lines(CHECK)
    own = ("--job-name", "--time", "--output", "--signal")
    assert [x for x in job if not x.split()[1].startswith(own)] == [x for x in check if not x.split()[1].startswith(own)]
    assert "#SBATCH --job-name=exp03-todo12-anvil-check" in check and "#SBATCH --time=00:15:00" in check
    assert "#SBATCH --output=logs/%x-%j.out" in check and not any("--signal" in x for x in check)


def test_13_the_variables_and_the_caches():
    job, check = (REPO / ANVIL_JOB).read_text().splitlines(), CHECK.read_text().splitlines()
    unset = [x.strip() for x in job if x.strip().startswith("unset LD_LIBRARY_PATH")]
    assert unset == ["unset LD_LIBRARY_PATH CC CXX"] and [x.strip() for x in check if x.strip().startswith(
        "unset LD_LIBRARY_PATH")] == unset
    dry = next(i for i, x in enumerate(check) if "todo12_anvil_train.sbatch" in x and "bash " in x)
    export = next(i for i, x in enumerate(check) if "export TORCHINDUCTOR_CACHE_DIR" in x)
    opened = max(i for i, x in enumerate(check[:export]) if x.strip() == "(")
    closed = next(i for i, x in enumerate(check) if i > export and x.strip() == ")")
    assert dry < opened < export < closed  # after the job's DRY_RUN, inside a subshell
    assert "DRY_RUN=1" in "".join(check[dry - 2:dry + 1]) and "env -u SLURM_JOB_ID -u SLURM_JOB_NAME" in "".join(
        check[dry - 2:dry + 1])
    assert check[-1] == 'echo "CHECK PASSED"'


@pytest.mark.parametrize("path", [ANVIL_JOB, SUBMIT, "checks/anvil_s31_job_check/anvil_job_check.sbatch"])
def test_13_bash_syntax(path):
    assert subprocess.run(["/bin/bash", "-n", str(REPO / path)]).returncode == 0


# ----------------------------------------------------------------------------- revision 4 (code review 1)

def plan(w, now=NOW):
    rc, out, err = w.main("plan-missing", now=now)
    assert rc == 0, err
    return out.splitlines()


def test_r4_m1_1_a_diverged_and_o_check_failed_marked_in_part(w):
    """Decision 21 (M1 (1)): condition 2 (muonh 2097152, pair h); A diverged, O check_failed."""
    a = w.run(a_of(2), "diverged")
    o = w.run(o_of(2), "check")
    pair_h = {p.line for p in w.pts if p.unit.pair == "h"}
    got = w.assess()
    assert "h" in got.stopped_pairs and got.checking and not set(plan(w)) & pair_h
    assert [(j, h) for u, j, h, _ in got.commands if u == C2.name] == [(a["job_id"], A.PLACEHOLDER),
                                                                       (o["job_id"], A.D3A)]
    # the real procedure on O: the wrapper refuses [caseC:div] and [caseC:rerun] (decision 22)
    for head in (A.DIV, A.RERUN):
        with pytest.raises(CL.LedgerError, match="D4 ends only with"):
            w.invalidate(o, head)
    w.invalidate(a, A.DIV)  # A only: O is left of the old generation
    got = w.assess()
    assert "h" in got.stopped_pairs and not got.checking  # D4 goes on; 確かめ中 ends with A's mark
    assert not set(plan(w)) & pair_h and w.pt(a_of(6)).line in plan(w)  # pair w goes on
    assert [(j, h) for u, j, h, _ in got.commands if u == C2.name] == [(o["job_id"], A.D3A)]
    rc, out, _ = w.main("status")
    assert f"job {o['job_id']}: " in out and f'--reason "{A.D3A} <revision record and why>"' in out
    assert "the wrapper refuses [caseC:div] and [caseC:rerun] on it" in out
    w.invalidate(o, A.D3A)
    got = w.assess()
    assert "h" not in got.stopped_pairs and not got.blocked
    assert {w.pt(a_of(2)).line, w.pt(o_of(2)).line, w.pt(a_of(1)).line} <= set(plan(w))


def test_r4_m1_2_a_diverged_and_o_marked_first(w):
    """Decision 21 (M1 (2)): A diverged, O usable; O marked first."""
    complete_world(w)
    a = next(json.loads(p.read_text()) for p in w.led.glob("*lr95n1_muonh_B2097152*.json"))
    path = w.led / f"{a['run_id']}.json"
    path.unlink()
    a = w.run(a_of(2), "diverged")
    o = next(json.loads(p.read_text()) for p in w.led.glob("*lr95n2_muonh_B2097152*.json"))
    assert w.assess().checking
    w.invalidate(o, A.DIV)
    got = w.assess()
    assert got.checking and C2 in got.blocked  # A diverged and has no mark: 確かめ中 goes on
    late = A.T2_EXT + datetime.timedelta(hours=1)
    got = w.assess(now=late, t1=A.T1_EXT, t2=A.T2_EXT)
    assert got.checking and got.marks[C2]["mark"] == "checking" and not A.is_complete(got)
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"), now=late)
    assert rc == 0 and json.loads((w.tmp / "s.json").read_text())["complete"] is False
    w.invalidate(a, A.DIV)
    got = w.assess(now=late, t1=A.T1_EXT, t2=A.T2_EXT)
    assert not got.checking and not got.blocked and got.marks[C2]["mark"] == "edge_not_extended"


def test_r4_m1_a_check_marked_in_part(w):
    """Decision 21 for the 4 checks: dref muonw diverged, a duplicate usable; the duplicate marked first."""
    x = w.run(3, "diverged")
    y = w.run(3)
    assert w.assess().checking
    w.invalidate(y, A.DIV)
    got = w.assess()
    assert got.checking and A.UNITS4[2] in got.blocked
    late = A.T2_EXT + datetime.timedelta(hours=1)
    assert not A.is_complete(w.assess(now=late, t1=A.T1_EXT, t2=A.T2_EXT))
    w.invalidate(x, A.DIV)
    assert not w.assess().checking


@pytest.mark.parametrize("what", ["a", "b", "c", "c_ii", "d"])
def test_r4_the_times_extended_at_t2(w, what):
    """Not extended at T1; extended at T2 by (a)-(d) and (c)(ii) (revision 4, S3)."""
    complete_world(w)
    after_t1, before_t2 = est(15, 1), est(16, 20)
    if what == "a":
        rec = next(json.loads(p.read_text()) for p in w.led.glob("*lr929p2_muon2*.json"))
        w.mark(rec, A.D3A, at=after_t1)  # at T1 a usable run; at T2 none
    elif what == "b":
        rec = next(json.loads(p.read_text()) for p in w.led.glob("*lr929p2_muon2*.json"))
        w.mark(rec, A.D3A, at=after_t1)
        w.queued(20, submit=est(15, 2))
    elif what in ("c", "c_ii", "d"):
        n, kind = {"c": (20, "failed"), "c_ii": (3, "tree"), "d": (a_of(2), "diverged")}[what]
        drop(w, n)
        w.run(n, kind, start=est(14, 23))  # runs at T1 (no reason then), ends before T2
    first = dl(w, after_t1)
    assert first.extended is False
    got = dl(w, T2_ + datetime.timedelta(seconds=1))
    assert got.extended and got.at == T2_ and (got.t1, got.t2) == (A.T1_EXT, A.T2_EXT)
    want = {"a": "(a)", "b": "(b)", "c": "(c)", "c_ii": "(c)", "d": "(d)"}[what]
    assert any(r.startswith(want) for r in got.reasons), got.reasons
    if what == "c_ii":
        assert got.reasons == ["(c)  3 dref dref_muonw dref: needs a rerun (unusable, )"]


def test_r4_an_unreadable_invalidated_at_stops_the_state_at_t1(w):
    complete_world(w)
    rec = next(json.loads(p.read_text()) for p in w.led.glob("*lr929p2_muon2*.json"))
    path = w.led / f"{rec['run_id']}.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), invalid=True, invalid_reason="[caseC:D3a] x",
                                    invalidated_at="sometime")))
    with pytest.raises(A.S31Error, match="cannot be read"):
        dl(w, AFTER_T1)


def test_r4_timing_shows_the_gpu_memory_and_asks(w):
    rec = w.run(1)
    (Path(rec["work_dir"]) / "gpu_memory.csv").write_text(
        "2026/11/10 00:10:00.000, 35000, 81559, 98\n2026/11/10 00:10:30.000, 36025, 81559, 99\n")
    slow(w, rec["job_id"], r=1.7)
    job = w.queued(7)
    rc, out, _ = w.main("timing")
    assert rc == 0 and f"GPU memory of job {rec['job_id']}: max 36025 MiB" in out
    assert f"scancel {job} (a reason of time); ask the user" in out and "STOPPED_KINDS 4x" in out


def test_r4_no_training_line_with_step_1000_reached_stops(w):
    rec = w.run(1)
    (w.repo / "logs" / f"exp03-todo12-s3-anvrec-{rec['job_id']}.out").write_text(
        "step:500/3250 loss 1.0 time 600\nstep:1000/3250 val_loss:3.22468 train_time:1150.000s step_avg:1.15ms\n")
    with pytest.raises(A.S31Error, match="has no training line of the form"):
        tm(w)
    rc, out, err = w.main("timing")
    assert rc == 2 and V_A not in out + err  # the val line is never shown


def test_r4_a_queued_job_of_no_point_stops_with_s31error(w):
    w.queue.append(f"23999995|exp03-todo12-s3-lr975n1|PENDING|{w.head} muonw B524288 lr975n1")
    rc, _, err = w.main("cost", stdin="")
    assert rc == 2 and "is none of the 20 points" in err


@pytest.mark.parametrize("state", ["waiting", "d4", "checking", "second", "edge", "partial"])
def test_r4_v3_in_each_state(w, state):
    """V3 before complete with markers in every value (A, O, the 16, dref, the 4 checks) in six states."""
    complete_world(w, o_values={1: V_O} if state == "edge" else None)
    drop(w, 20)
    w.queued(20)
    if state == "d4":
        w.run(o_of(2), "check")
    elif state == "checking":
        w.run(a_of(2), "diverged")
    elif state == "second":
        d = w.run(a_of(3), "diverged")
        for p in w.led.glob("*lr975n*_muonh_B524288*.json"):
            r = json.loads(p.read_text())
            if not r.get("invalid"):
                w.mark(r, A.DIV)
        w.run(a_of(3), "diverged")
        assert d and C3 in w.assess().second
    elif state == "partial":
        r = next(json.loads(p.read_text()) for p in w.led.glob("*lr95n1_muonh_B2097152*.json"))
        w.mark(r, A.D3A)
        assert C2 in w.assess().blocked
    elif state == "edge":
        assert w.assess().marks[C1]["mark"] == "edge"
    sel = w.tmp / "s.json"
    outs = [w.main(cmd) for cmd in ("status", "plan-all", "plan-missing", "deadlines", "timing", "consts", "ledgers",
                                    "rebuild-check", "frozen-check")]
    outs += [w.main("cost", stdin=w.pt(20).line + "\n"), w.main("select", "--out", str(sel))]
    for rc, out, err in outs:
        assert rc == 0, err
        assert no_values(out + err) and not any(k in out + err for k in JUDGED)
    data = sel.read_text()
    assert json.loads(data)["complete"] is False and no_values(data) and not any(f'"{k}"' in data for k in JUDGED)


def test_r4_complete_needs_no_mark_half_set(w):
    """Decision 21 by the real procedure (revision 5, 検討5): the wrapper marks only A of condition 2 [caseC:D3a], O is
    left usable without a mark, nothing runs again, and the cutoff passes: complete does not come (decision 24 does not
    apply, O is not check_failed)."""
    complete_world(w)
    assert A.is_complete(w.assess())
    r = next(json.loads(p.read_text()) for p in w.led.glob("*lr95n1_muonh_B2097152*.json"))
    w.invalidate(r, A.D3A)
    late = A.T2_EXT + datetime.timedelta(hours=1)  # A not submitted at T1 extends the times
    got = w.assess(now=late, t1=A.T1_EXT, t2=A.T2_EXT)
    assert C2 in got.blocked and C2 not in got.blocked_d4 and not A.is_complete(got)
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"), now=late)
    data = json.loads((w.tmp / "s.json").read_text())
    assert rc == 0 and data["deadlines"]["extended"] and data["complete"] is False, err


@pytest.mark.parametrize("case", ["code_sha256", "submit_commit"])
def test_r4_the_freeze_of_each_run(w, case):
    complete_world(w)
    rec = next(json.loads(p.read_text()) for p in w.led.glob("*dref_muonh*.json"))  # not the first job
    path = w.led / f"{rec['run_id']}.json"
    if case == "code_sha256":
        path.write_text(json.dumps(dict(rec, anvil_code_sha256={k: "0" * 64 for k in LA.ANVIL_CODE})))
        want = "anvil_code_sha256 of"
    else:  # a commit that changed a frozen file, then a commit that put it back
        f = w.repo / A.FROZEN[2]
        old = f.read_text()
        f.write_text(old + "# changed\n")
        git(w.repo, "commit", "-q", "-am", "changed")
        changed = git(w.repo, "rev-parse", "HEAD")
        f.write_text(old)
        git(w.repo, "commit", "-q", "-am", "back")
        path.write_text(json.dumps(dict(rec, submit_commit=changed, commit=changed)))
        want = "differ between the first submission's commit"
    rc, _, err = w.main("select", "--out", str(w.tmp / "s.json"))
    assert rc == 2 and want in err and not (w.tmp / "s.json").exists()


def test_r4_the_job_refuses_another_project_with_its_cause(tmp_path):
    t = Job(tmp_path)
    res = t.anvil(PROJECT="/elsewhere")
    assert res.returncode == 1 and f"PROJECT is '/elsewhere', not {t.project}" in res.stderr


def test_r4_the_job_refuses_another_gpu_without_dry_run(tmp_path):
    t = Job(tmp_path)
    (t.bin / "nvidia-smi").write_text(FAKE_NVIDIA_SMI.replace("NVIDIA H100 80GB HBM3, 81559", "NVIDIA A100, 81559"))
    res = t.anvil(dry=False)
    assert res.returncode == 1 and "the GPU is 'NVIDIA A100', not NVIDIA H100 80GB HBM3" in res.stderr
    assert not (t.project / "runs").exists()  # stopped before anything is made
    assert not t.ledger.exists() or not list(t.ledger.glob("*.json"))


def test_r4_the_submit_script_refuses_another_tree(sub, tmp_path):
    other = tmp_path / "home2" / "soap-cbs-muoncmp"
    other.parent.mkdir()
    other.symlink_to(tmp_path / "elsewhere")
    res = sub.run("all", HOME=str(tmp_path / "home2"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-muoncmp" in res.stderr


def test_r4_the_submit_script_reads_the_deadline_again_after_yes(sub):
    w = sub.w
    sub.later = A.T1_EXT + datetime.timedelta(minutes=1)
    shim = w.project / "envs" / "soap" / "bin" / "python"
    shim.write_text(shim.read_text().replace(
        'A.now_utc = lambda: datetime.datetime.fromisoformat(c["now"])',
        'import os\n'
        'if sys.argv[2] == "deadlines":\n'
        '    n = int(open(os.environ["DL_COUNT"]).read()) + 1 if os.path.exists(os.environ["DL_COUNT"]) else 1\n'
        '    open(os.environ["DL_COUNT"], "w").write(str(n))\n'
        '    if n >= 2:\n'
        '        c["now"] = c["later"]\n'
        'A.now_utc = lambda: datetime.datetime.fromisoformat(c["now"])'))
    res = sub.run("all", dry=False, stdin="yes\n", DL_COUNT=str(w.tmp / "dl_count"))
    assert res.returncode == 1 and "after the answer, the last submission has passed" in res.stderr
    assert (w.tmp / "dl_count").read_text() == "2" and not sub.calls()


def test_r4_sbatch_prints_more_than_one_line(sub):
    (sub.bin / "sbatch").write_text(T2.FAKE_SBATCH.replace('echo "Submitted batch job 9001"',
                                                           'echo "note: the site"; echo "Submitted batch job 9001"'))
    res = sub.run("all", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert res.stdout.count(" 9001\n") == 20 and "tres-alloc" in res.stdout


def test_r4_the_check_job_matches_lines_not_the_last_one():
    text = CHECK.read_text()
    assert "tail -n 1" not in text
    assert 'grep -qx "DRY_RUN: nothing was run" <<< "$DRY_OUT"' in text and '[ "$DCODE" -eq 0 ]' in text
    assert 'grep -qx "compile ok True" <<< "$COMPILE"' in text


# ----------------------------------------------------------------------------- revision 5 (the code review 2)

ALL_CMDS = ("status", "plan-all", "plan-missing", "deadlines", "timing", "consts", "ledgers", "rebuild-check",
            "frozen-check")


@pytest.mark.parametrize("where", ["condition", "check"])
def test_r5_sf1_a_div_mark_with_a_check_failed_run_left_is_complete_after_the_cutoff(w, where):
    """Decision 24 (SF-1): A of condition 2 diverged and its O is check_failed (for the 4 checks: dref muonw diverged
    and a duplicate of it is check_failed). The check finds no error and the wrapper marks the diverged run
    [caseC:div]; the check_failed run cannot take [caseC:div] (decision 22) and is left valid. The pair stays stopped
    (D4), status still shows the blocked unit and the [caseC:D3a] command, no output has a value before the cutoff
    (the pair's checks that were never run end only then), and complete comes after it."""
    if where == "condition":
        unit, pair, n_div, n_failed, checks = C2, "h", a_of(2), o_of(2), (1, 3)
    else:
        unit, pair, n_div, n_failed, checks = A.UNITS4[2], "w", 3, 3, (2, 4)
    for k in range(1, 9):
        if where == "check" or k != 2:
            w.run(a_of(k))
            w.run(o_of(k), value="3.29999")
    d = w.run(n_div, "diverged")
    f = w.run(n_failed, "check")
    for n in checks:  # the other pair's two checks; the stopped pair's are not run (D4 cancels them)
        w.run(n)
    got = w.assess()
    assert pair in got.stopped_pairs and got.checking
    for head in (A.DIV, A.RERUN):
        with pytest.raises(CL.LedgerError, match="D4 ends only with"):
            w.invalidate(f, head)
    w.invalidate(d, A.DIV)
    got = w.assess()
    assert pair in got.stopped_pairs and not got.checking and unit in got.blocked and got.blocked_d4 == {unit}
    assert not A.is_complete(got)
    rc, out, _ = w.main("status")
    assert rc == 0 and f"blocked {unit.name}: " in out
    assert f"invalidate --job {f['job_id']} --reason \"{A.D3A} <revision record and why>\"" in out
    sel = w.tmp / "before.json"
    outs = [w.main(cmd) for cmd in ALL_CMDS]
    outs += [w.main("cost", stdin=w.pt(20).line + "\n"), w.main("select", "--out", str(sel))]
    for rc, out, err in outs:
        assert rc == 0, err
        assert no_values(out + err) and not any(k in out + err for k in JUDGED)
    data = sel.read_text()
    assert json.loads(data)["complete"] is False and no_values(data) and not any(f'"{k}"' in data for k in JUDGED)
    late = T2_ + datetime.timedelta(hours=1)
    got = w.assess(now=late)
    assert unit in got.blocked and got.blocked_d4 == {unit} and A.is_complete(got)
    rc, out, err = w.main("select", "--out", str(w.tmp / "after.json"), now=late)
    data = json.loads((w.tmp / "after.json").read_text())
    assert rc == 0 and data["complete"] is True and data["deadlines"]["extended"] is False, err
    rows = {r["condition"]: r for r in data["conditions"]}
    assert all(rows[c.name]["mark"] == "stopped" for c in A.CASE_C if c.pair == pair)


def test_r5_a_divergence_left_of_an_earlier_generation_is_the_first(w):
    """Revision 5, 検討5 (the reading in the report of revision 4's fix): A1 diverged and is marked [caseC:div]; a
    duplicate A1' that diverged too is left valid of the earlier generation. With no diverged run of the current
    generation it is the first divergence (確かめ中), not the second. Once A1' and O are marked too, a new A that
    diverges is the second."""
    x = w.run(a_of(2), "diverged")
    y = w.run(a_of(2), "diverged")  # a duplicate of the same point
    o = w.run(o_of(2))
    w.invalidate(x, A.DIV)
    got = w.assess()
    assert got.checking and C2 not in got.second and got.marks[C2]["mark"] == "checking"
    assert C2 in got.blocked and C2 not in got.blocked_d4
    assert {j for u, j, h, _ in got.commands if u == C2.name and h == A.PLACEHOLDER} == {y["job_id"], o["job_id"]}
    w.invalidate(y, A.DIV)
    w.invalidate(o, A.DIV)
    got = w.assess()
    assert not got.checking and not got.blocked and not got.second
    w.run(a_of(2), "diverged")
    got = w.assess()
    assert C2 in got.second and not got.checking and got.marks[C2]["mark"] == "stopped"


def test_r5_a_diverged_run_whose_tree_changed_takes_only_d3a(w):
    """Revision 5, 検討1 through the real procedure: an O that reached step K with NaN, its tree changed and its record
    check failed is check_failed for S.run_state (a divergence with the tree changed is not one); status gives it
    [caseC:D3a] and the wrapper refuses [caseC:div] and [caseC:rerun] on it."""
    a = w.run(a_of(2), "diverged")
    o = w.run(o_of(2), "diverged_k", tree_changed=True, tree_changed_note="HEAD moved")
    got = w.assess()
    assert got.state[w.pt(o_of(2))].state == "check_failed" and "h" in got.stopped_pairs and got.checking
    assert [(j, h) for u, j, h, _ in got.commands if u == C2.name] == [(a["job_id"], A.PLACEHOLDER),
                                                                       (o["job_id"], A.D3A)]
    for head in (A.DIV, A.RERUN):
        with pytest.raises(CL.LedgerError, match="D4 ends only with"):
            w.invalidate(o, head)
    w.invalidate(o, A.D3A)
    assert "h" not in w.assess().stopped_pairs


@pytest.mark.parametrize("case", ["no_file", "no_line"])
def test_r5_no_training_line_stops_in_the_words_of_its_case(w, case):
    """Revision 5, 検討2: the stop of sec. 7-8, 7 says whether the Slurm output is missing or has no training line, and
    status, plan-missing, plan-retry and deadlines (which call timing) stop too."""
    rec = w.run(1)
    out = w.repo / "logs" / f"exp03-todo12-s3-anvrec-{rec['job_id']}.out"
    if case == "no_file":
        out.unlink()
        want, other = "does not exist", "has no training line"
    else:
        out.write_text(f"job output\nstep:1000/3250 val_loss:{V_A} train_time:1150.000s step_avg:1.15ms\n")
        want, other = "has no training line of the form", "does not exist"
    with pytest.raises(A.S31Error, match=want) as e:
        tm(w)
    assert other not in str(e.value) and "ask the user" in str(e.value)
    x = w.run(7, "failed")
    for argv, now in ((("timing",), NOW), (("status",), NOW), (("plan-missing",), NOW),
                      (("plan-retry", "--job", x["job_id"]), NOW), (("deadlines",), AFTER_T1)):
        rc, got, err = w.main(*argv, now=now)
        assert rc == 2 and want in err and other not in err and V_A not in got + err, argv
