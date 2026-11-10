"""exp03 TODO12 stage 3-1 case C on Anvil AI (spec 14-5 sec. 5 and 7; todo/todo12.md "段階3-1", revisions 7 and 8): the
20 points (the edge point A re-measured and the outer point O of the 8 conditions that needed an outer point, and the 4
unbiased checks), their states, the marks of case C, the cluster differences, the deadlines and their extension, the
time rule, and the table of the 24 conditions. Standard library only. Run on an Anvil login node in ~/soap-cbs-muoncmp
with $PROJECT/envs/soap/bin/python.

    rebuild-check          sec. 7-2 and 7-3: the replicas against their lists, and Bridges-2's status of 2026-11-07
                           made again from them (no value)
    frozen-check           sec. 2 and 6-2: the 27 files of revision 7 (7) against c3e6025 and the 4 frozen files against
                           the commit of the first submission (sacct)
    status                 the 20 points, the 8 conditions, what acts at once, the invalid marks to set, the time rule
    plan-all | plan-missing | plan-retry --job <id>
                           one line per job, "<method> <B> <K> <test> <setting> <mu> <lr_mult>" in the order of sec. 5
    deadlines              sec. 7-7: the last submission and the cutoff, and whether they were extended (once)
    timing                 sec. 7-8: the slowness r and the kinds of job the time rule stops
    cost                   sec. 6-4: the SU used, left in the queue and of the plan lines on stdin; the cap and the watch
    select --out <path>    sec. 7-9: the table of the 24 conditions (values only when complete); never overwritten
    consts                 the threshold, the times, the caps and the heads of the invalid marks

Every sub-command but consts takes --ledger-dir (Anvil's $PROJECT/ledger/runs). The time is read once in main(); the
functions take it as an argument. Nothing here writes into the replicas or calls git under them; no loss value is
shown before select is complete (V3). The squeue and sacct lines are read as spec 14-5 sec. 7-4 and 7-7 say.
"""
import argparse
import contextlib
import datetime
import getpass
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_anvil as LA  # noqa: E402
import track3_cmp_s31 as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import LedgerError, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SCRIPT = "scripts/track3_cmp_s31_anvil.py"
# Spec 14-5 sec. 0 and 2: the four files frozen at the first submission
FROZEN = ("scripts/track3_cmp_ledger_anvil.py", "experiments/exp03_track3_baseline/todo12_anvil_train.sbatch",
          "experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh", SCRIPT)
SWITCH_BASE = "c3e6025"  # revision 7 (7): the 27 files of S.SWITCH_FILES stay as at this commit
S31Error = S.S31Error
NY = ZoneInfo("America/New_York")
EST = datetime.timezone(datetime.timedelta(hours=-5))


def at_est(text):
    return datetime.datetime.fromisoformat(text)


# Revision 7 (6) and revision 8 (5): the last submission T1 and the cutoff T2, extended once
T1_BASE, T2_BASE = at_est("2026-11-14T23:59:00-05:00"), at_est("2026-11-16T23:59:00-05:00")
T1_EXT, T2_EXT = at_est("2026-11-19T23:59:00-05:00"), at_est("2026-11-21T23:59:00-05:00")
SACCT_START, SACCT_END = "2026-11-09", "2026-11-21T23:59:00"
# Spec 14-5 sec. 7-3: Bridges-2's status of 2026-11-07 15:30 EST (the 7 outer points were submitted then), no queue
REBUILD_NOW = at_est("2026-11-07T15:30:00-05:00")
CAP_MIN, TIME = 180, "03:00:00"  # revision 7 (6): 3 h per job
CAP_SU, WATCH_SU, JOB_CAP_SU = 180, 38, 3  # revision 7 (6); Anvil: 1 SU per GPU hour
LIMIT_MIN = 170  # spec 14-5 sec. 6-5: 3 h less the stop 300 s before the limit and the end of the job
HOURS = {"1x": 1.1, "4x": 1.75, "1/4x": 1.25, "rec": 1.1, "dref": 1.2}  # revision 7 (6), per run [guess]
KIND_OF_K = {3250: "1x", 1275: "4x", 13000: "1/4x"}
NOTE_C = "Anvilで広げた（案C）"
REC_TEST, REC_B, REC_K = LA.REC_TEST, 524288, 3250
JOB_PREFIX = S.JOB_PREFIX
D3A, DIV, RERUN = LA.HEADS
PLACEHOLDER = "[caseC:<div か D3a>]"

# Spec 14-5 sec. 7-4 (revision 7 (3)(iv)(v) and (7)): what a counted Anvil run must have
ANVIL = dict(cluster="anvil", pip_freeze_sha256="d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0",
             torch_version="2.14.0+cu130", cuda_version="13.0", triton_version="3.8.0",
             gpu_name="NVIDIA H100 80GB HBM3",
             manifest_sha256="a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28")
SOFTWARE = dict(cudnn=92400, nccl="2.30.7")  # VERSIONS_PY's types: cuDNN an integer, NCCL a string


def _c(method, batch, beta="95"):
    return S.Cond(method, batch, beta)


# Spec 14-5 sec. 7-3 and the table of revision 7: the 8 conditions (U16's order), the edge chosen and the job of B
EXPECTED = ((_c("muon2", 524288), "p1", "50281983"), (_c("muonh", 2097152), "n1", "50281996"),
            (_c("muonh", 524288, "975"), "n1", "50282007"), (_c("muonh", 524288, "929"), "p1", "50282011"),
            (_c("muonh", 2097152, "975"), "n1", "50282019"), (_c("muon1", 524288, "975"), "n1", "50282031"),
            (_c("muon2", 131072), "p1", "50282041"), (_c("muon2", 524288, "929"), "p1", "50282050"))
CASE_C = tuple(c for c, _, _ in EXPECTED)


class Replica(NamedTuple):
    """The replicas of Bridges-2 on Anvil (read only) and their lists (spec 14-5 sec. 1-3, 7-2)."""
    ocean: Path
    home: Path
    ocean_list: Path
    home_list: Path
    ocean_prefix: str = "/ocean/projects/cis260285p/ihasegaw/"
    ocean_list_sha: str = "141d710b713e77cda6b3f82a128cf9e8ade4a27857042420d151cfad3e458eb4"
    home_list_sha: str = "d8b13b816208a4ef6628595185389c5433df41aacf4aa662e7aacb64004e05f5"

    @property
    def ledger(self):
        return self.ocean / "ledger" / "runs"

    @property
    def repo(self):
        return self.home / "soap-cbs-muoncmp"


def default_replica():
    ocean, home = LA.REPLICAS
    return Replica(ocean, home, ocean / "_verify_2026-11-07" / "list_anvil.txt", Path.home() / "list_home_anvil.txt")


# ----------------------------------------------------------------------------- patches for a call only (sec. 7-1)

@contextlib.contextmanager
def patched(obj, **attrs):
    saved = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(obj, k, v)


def under(path, roots):
    p = Path(path).resolve()
    return any(p.is_relative_to(Path(r).resolve()) for r in roots)


@contextlib.contextmanager
def no_git_under(rp):
    """Spec 14-5 sec. 7-1 (K7): git is never called with a path under the replicas."""
    orig = S.git

    def git(repo, *args):
        if under(repo, (rp.ocean, rp.home)):
            raise S31Error(f"git would be called under the replica {repo}; the git checks are made in Anvil's clone")
        return orig(repo, *args)
    with patched(S, git=git):
        yield


def remap(x, old, new):
    if isinstance(x, str):
        return new + x[len(old):] if x.startswith(old) else x
    if isinstance(x, list):
        return [remap(v, old, new) for v in x]
    if isinstance(x, dict):
        return {k: remap(v, old, new) for k, v in x.items()}
    return x


@contextlib.contextmanager
def replica_view(rp):
    """Spec 14-5 sec. 7-1 (a): the ledgers of the replica with Ocean's paths read as the replica's, in memory only."""
    orig = CL.load_all
    new = str(rp.ocean).rstrip("/") + "/"

    def load_all(ledger_dir):
        return [remap(r, rp.ocean_prefix, new) for r in orig(ledger_dir)]
    with patched(CL, load_all=load_all):
        yield


@contextlib.contextmanager
def anvil_view(ledger_dir, keep_jobs=None, marks_until=None):
    """The Anvil ledgers as at a time (sec. 7-7): only those of keep_jobs, without the invalid marks set after
    marks_until. Nothing is written."""
    orig = CL.load_all
    target = Path(ledger_dir).resolve()

    def load_all(d):
        recs = orig(d)
        if Path(d).resolve() != target or keep_jobs is None:
            return recs
        out = []
        for r in recs:
            if is_anvil31(r) and r.get("job_id") not in keep_jobs:
                continue
            t = CL.epoch_of(r.get("invalidated_at"))
            if marks_until is not None and r.get("invalid") is True:
                if t is None:  # spec 14-5 sec. 7-7 (revision 4, 検討7): as the evaluation of now, it stops
                    raise S31Error(f"the invalidated_at of {r['run_id']} cannot be read, so the state at "
                                   f"{marks_until.isoformat()} cannot be made; ask the user")
                if t > marks_until.timestamp():
                    r = {k: v for k, v in r.items() if k not in ("invalid", "invalid_reason", "invalidated_at")}
            out.append(r)
        return out
    with patched(CL, load_all=load_all):
        yield


# ----------------------------------------------------------------------------- 7-2: the replicas against their lists

def read_list(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rel, _, size = line.rpartition("\t")
        if not rel or not re.fullmatch(r"[0-9]+", size):
            raise S31Error(f"the line {line[:80]!r} of {path} is not '<path>\\t<size>'")
        rel = rel[2:] if rel.startswith("./") else rel
        out[rel] = int(size)
    return out


def files_of(root, skip=None):
    out = {}
    for d, dirs, files in os.walk(root):
        rel_d = os.path.relpath(d, root)
        if skip and (rel_d == skip or rel_d.startswith(skip + os.sep)):
            dirs[:] = []
            continue
        for f in files:
            p = os.path.join(d, f)
            st = os.lstat(p)
            if stat.S_ISREG(st.st_mode):
                out[os.path.normpath(os.path.relpath(p, root))] = st.st_size
    return out


def check_replicas(rp, full):
    """Sec. 7-2: the two lists have their SHA-256; with full, every regular file of each replica (outside
    _verify_2026-11-07/) is in its list with the same size and the list has nothing more. S31Error otherwise."""
    lines = []
    for name, path, want in (("Ocean", rp.ocean_list, rp.ocean_list_sha), ("home", rp.home_list, rp.home_list_sha)):
        try:
            got = sha256_file(path)
        except OSError as e:
            raise S31Error(f"the list of the {name} replica {path} cannot be read ({type(e).__name__})")
        if got != want:
            raise S31Error(f"the list of the {name} replica {path} has SHA-256 {got}, not {want}")
        lines.append(f"list of the {name} replica {path}: SHA-256 {got}")
    if full:
        verify = "_verify_2026-11-07"
        for name, root, path, skip in (("Ocean", rp.ocean, rp.ocean_list, verify), ("home", rp.home, rp.home_list,
                                                                                   None)):
            want = {k: v for k, v in read_list(path).items() if not (skip and k.split("/")[0] == skip)}
            got = files_of(root, skip)
            more, less = sorted(set(got) - set(want)), sorted(set(want) - set(got))
            size = sorted(k for k in set(got) & set(want) if got[k] != want[k])
            if more or less or size:
                raise S31Error(f"the {name} replica {root} is not its list: {len(more)} file(s) not listed (first "
                               f"{more[:3]}), {len(less)} listed file(s) missing (first {less[:3]}), {len(size)} of "
                               f"another size (first {size[:3]})")
            lines.append(f"the {name} replica: {len(got)} regular files = the list")
    return lines


# ----------------------------------------------------------------------------- 7-3: Bridges-2's status of 11/7

def rebuild(rp):
    """Sec. 7-3: S.evaluate of the replica at 2026-11-07 15:30 EST with no queue; S31Error unless it is the record (the
    8 conditions needs_ext with their edge and B's job, the other 16 inside at c, both dref usable, no pair stopped)."""
    with replica_view(rp), no_git_under(rp):
        ev = S.evaluate(rp.ledger, ("w", "h"), [], REBUILD_NOW, rp.repo)
    bad = []
    want = {c: (e, j) for c, e, j in EXPECTED}
    got = [c for c in S.CONDITIONS if ev.marks[c]["mark"] == "needs_ext"]
    if got != list(CASE_C):
        bad.append(f"needs_ext: {[c.name for c in got]}, not {[c.name for c in CASE_C]}")
    for c in S.CONDITIONS:
        mk = ev.marks[c]
        if c in want:
            e, job = want[c]
            run = ev.points[c][e].run
            if mk["mark"] != "needs_ext" or mk["selected"] != e:
                bad.append(f"{c.name}: {mk['mark']} at {mk['selected']}, not needs_ext at {e}")
            elif ev.points[c][e].state != "usable" or run is None or run.get("job_id") != job:
                bad.append(f"{c.name} {e}: {ev.points[c][e].state} {run and run.get('job_id')}, not usable job {job}")
        elif (mk["mark"], mk["selected"]) != ("inside", "c"):
            bad.append(f"{c.name}: {mk['mark']} at {mk['selected']}, not inside at c")
    for m in S.DANG_METHODS:
        if ev.points[S.Dref(m)]["dref"].state != "usable":
            bad.append(f"dref {m}: {ev.points[S.Dref(m)]['dref'].state}, not usable")
    if ev.stopped:
        bad.append(f"stopped pairs {sorted(ev.stopped)}")
    if bad:
        raise S31Error("the status of 2026-11-07 made again from the replica is not the record (spec 14-5 sec. 7-3): "
                       + "; ".join(bad))
    return ev


# ----------------------------------------------------------------------------- 5: the 20 points

class Unit4(NamedTuple):
    """One of the 4 unbiased checks (revision 7 (4)): rec (the record's setting at 1x) or dref (Dang et al.'s 4x)."""
    kind: str
    method: str

    @property
    def name(self):
        return f"{self.kind}_{self.method}"

    @property
    def pair(self):
        return CL.PAIR_OF[self.method]

    @property
    def test(self):
        return REC_TEST if self.kind == "rec" else S.DREF_TEST

    @property
    def tid(self):
        if self.kind == "rec":
            return CL.train_id(3, REC_TEST, self.method, "rec", 0, REC_B, REC_K, 1)
        return S.dref_tid(self.method)


UNITS4 = (Unit4("rec", "muonw"), Unit4("rec", "muonh"), Unit4("dref", "muonw"), Unit4("dref", "muonh"))


class Pt(NamedTuple):
    order: int
    role: str  # rec, dref, A, O
    unit: object  # Unit4 or S.Cond
    point: str  # anvrec, dref, or the point of the condition (the edge for A, its outer point for O)
    tid: CL.TrainId
    line: str
    kind: str  # the kind of job for the time rule: 1x, 4x, 1/4x, rec, dref

    @property
    def key(self):
        return self.tid.test, self.tid.cmp_method, self.tid.batch_tokens

    @property
    def name(self):
        return f"{self.order:>2} {self.role} {self.unit.name} {self.tid.test}"


def plan_line(method, batch, steps, test, setting, mu, lr):
    return f"{method} {batch} {steps} {test} {setting} {mu} {lr}"


def points20(rebuilt):
    """The 20 points in the order of sec. 5 (revision 7 (7)): the 4 checks, then the 8 conditions (U16), A first. The
    conditions and edges come from the status made again (sec. 7-3), never written by hand; the strings of CMP_MU and
    CMP_LR_MULT are S's (mu_text, lr_text)."""
    out = []
    for u in UNITS4:
        setting, k = ("rec", REC_K) if u.kind == "rec" else ("dang", S.dref_k())
        out.append(Pt(len(out) + 1, u.kind, u, u.test, u.tid,
                      plan_line(u.method, u.tid.batch_tokens, k, u.test, setting, "-", "-"), u.kind))
    conds = [c for c in S.CONDITIONS if rebuilt.marks[c]["mark"] == "needs_ext"]
    for c in conds:
        e = rebuilt.marks[c]["selected"]
        for role, p in (("A", e), ("O", S.OUTER[e])):
            m, b, k, test, mu, lr = S.cond_line(c, p).split()
            out.append(Pt(len(out) + 1, role, c, p, S.point_tid(c, p), plan_line(m, b, k, test, "dang", mu, lr),
                          KIND_OF_K[int(k)]))
    if [(p.unit, p.point) for p in out[4:] if p.role == "A"] != [(c, e) for c, e, _ in EXPECTED]:
        raise S31Error("the 8 conditions and edges of the status made again are not the table of revision 7")
    if any(len(CL.tid_run_id(p.tid, "12345678")) > CL.MAX_ID for p in out):
        raise S31Error("a run_id of the 20 points is longer than 64 characters with an 8-digit job id")
    return out


def is_anvil31(r):
    """A run of stage 3-1 on Anvil: a training ledger of stage 3 with a stage 3-1 test or anvrec."""
    return (CL.is_train(r) and r.get("stage") == 3
            and (CL.is_s31_test(r.get("test")) or r.get("test") == REC_TEST))


def anvil31_runs(ledger_dir, pts):
    """The Anvil stage 3-1 ledgers, valid and invalid; S31Error if one is not one of the 20 points (sec. 7-4)."""
    runs = [r for r in CL.train_runs(ledger_dir, valid_only=False) if is_anvil31(r)]
    tids = {p.tid for p in pts}
    other = [r["run_id"] for r in runs if CL.ledger_train_id(r) not in tids]
    if other:
        raise S31Error(f"Anvil's ledgers hold stage 3-1 runs that are none of the 20 points ({', '.join(other)}); "
                       "nothing is decided, ask the user (spec 14-5 sec. 7-4)")
    return runs


def check_counted(rec):
    """Spec 14-5 sec. 7-4, in place of S.check_counted while Anvil's points are told (revision 7 (7), (3)(iv)(v))."""
    bad = [f"{k} {rec.get(k)!r}" for k, v in ANVIL.items() if type(rec.get(k)) is not type(v) or rec.get(k) != v]
    code = rec.get("code_sha256") if isinstance(rec.get("code_sha256"), dict) else {}
    bad += [f"code_sha256 of {p}" for p, sha in CL.TRAIN_CODE_SHA256_S3.items() if code.get(p) != sha]
    sw = rec.get("software") if isinstance(rec.get("software"), dict) else {}
    bad += [f"software {k} {sw.get(k)!r}" for k, v in SOFTWARE.items()
            if type(sw.get(k)) is not type(v) or sw.get(k) != v]
    if bad:
        raise S31Error(f"{rec['run_id']}: {'; '.join(bad)}; it is not counted as an Anvil point: nothing is decided, "
                       "ask the user (todo12.md revision 7 (7), spec 14-5 sec. 7-4)")


# ----------------------------------------------------------------------------- the queue (sec. 7-4)

def parse_queue(text):
    """S.parse_queue, and the anvrec jobs' method and B from their comment '<HEAD> <muonw|muonh> B524288 anvrec'."""
    out = []
    for q in S.parse_queue(text):
        if q.name == JOB_PREFIX + REC_TEST:
            w = q.comment.split()
            if len(w) != 4 or w[1] not in S.DANG_METHODS or w[2] != f"B{REC_B}" or w[3] != REC_TEST:
                raise S31Error(f"the queued job {q.job_id} {q.name} has the comment {q.comment!r}, not '<HEAD> "
                               f"<muonw|muonh> B{REC_B} {REC_TEST}'")
            q = q._replace(test=REC_TEST, method=w[1], batch=REC_B)
        out.append(q)
    return out


def read_text(argv, what):
    try:
        res = subprocess.run(argv, capture_output=True, text=True,
                             env={**os.environ, "TZ": "America/New_York"} if argv[0] == "sacct" else None)
    except OSError as e:
        raise S31Error(f"{argv[0]} cannot be run ({type(e).__name__}: {e}); {what} is unknown")
    if res.returncode != 0:
        raise S31Error(f"{' '.join(argv[:2])} failed (exit {res.returncode}: {res.stderr.strip()}); {what} is unknown")
    return res.stdout


def user():
    return os.environ.get("USER") or getpass.getuser()


def squeue_text():
    return read_text(["squeue", "-u", user(), "-h", "-o", "%i|%j|%T|%k"], "the queue")


def sacct_text():
    return read_text(["sacct", "-X", "-n", "-P", "-u", user(), "-S", SACCT_START, "-E", SACCT_END, "-o",
                      "JobID,JobName%60,Comment%120,Submit,Start,End,State"], "the jobs so far")


# ----------------------------------------------------------------------------- sacct (sec. 7-7)

class SJob(NamedTuple):
    job_id: str
    name: str
    test: str
    method: str
    batch: int
    head: str  # the commit the job was submitted from (the comment's first word)
    comment: str
    submit: datetime.datetime
    start: datetime.datetime | None  # None: not started
    end: datetime.datetime | None  # None: not ended
    state: str


def sacct_time(text):
    t = text.strip()
    if t in ("", "None", "Unknown"):
        return None
    try:
        return datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=NY)
    except ValueError:
        raise S31Error(f"the sacct time {t!r} cannot be read")


def parse_sacct(text, pts):
    """[SJob] of every sacct row named exp03-todo12-s3-<a test of the 20 points> (sec. 7-7); S31Error if such a row's
    comment is not '<HEAD> <method> B<B> <test>' or names no point. Rows of other names are not read."""
    keys = {p.key for p in pts}
    tests = {p.tid.test for p in pts}
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        f = [x.strip() for x in line.split("|")]
        if len(f) != 7:
            raise S31Error(f"the sacct line {line[:120]!r} has {len(f)} fields, not 7")
        jid, name, comment, submit, start, end, state = f
        if not name.startswith(JOB_PREFIX) or name[len(JOB_PREFIX):] not in tests:
            continue
        test = name[len(JOB_PREFIX):]
        w = comment.split()
        if (len(w) != 4 or not re.fullmatch(r"[0-9a-f]{40}", w[0]) or not re.fullmatch(r"B[1-9][0-9]*", w[2])
                or w[3] != test or (test, w[1], int(w[2][1:])) not in keys):
            raise S31Error(f"sacct: job {jid} {name} has the comment {comment!r}, which names none of the 20 points "
                           "(spec 14-5 sec. 7-7); nothing is decided")
        sub = sacct_time(submit)
        if sub is None:
            raise S31Error(f"sacct: job {jid} has no submit time")
        out.append(SJob(jid, name, test, w[1], int(w[2][1:]), w[0], comment, sub, sacct_time(start), sacct_time(end),
                        state))
    return out


def first_commit(rows, ledger_dir):
    """Sec. 2: the commit of the first submission (the head of the comment of the job submitted first), checked against
    that job's ledger's submit_commit if it made one; None before the first submission."""
    if not rows:
        return None
    first = min(rows, key=lambda j: (j.submit, int(j.job_id)))
    recs = [r for r in CL.load_all(ledger_dir) if r.get("job_id") == first.job_id]
    for r in recs:
        if r.get("submit_commit") != first.head:
            raise S31Error(f"job {first.job_id}: its comment names {first.head}, its ledger's submit_commit is "
                           f"{r.get('submit_commit')}")
    return first.head


# ----------------------------------------------------------------------------- 7-5 and 7-6: the states and the marks

def unit_runs(runs, unit):
    if isinstance(unit, S.Cond):
        return [r for r in runs if CL.s31_condition(r) == unit.key]
    return [r for r in runs if (r.get("stage"), r.get("test"), r.get("cmp_method")) == (3, unit.test, unit.method)]


def unit_of_run(r):
    if CL.s31_condition(r) is not None:
        return S.BY_KEY[CL.s31_condition(r)]
    return Unit4("rec" if r["test"] == REC_TEST else "dref", r["cmp_method"])


def run_state_of(r, repo, queued_ids):
    """S.run_state of a run whose job is not queued (None if it is, or if it did not reach step K nor diverge)."""
    if r.get("job_id") in queued_ids:
        return None
    return S.run_state(r, S.run_facts(r, repo))[0]


def epoch(r):
    return CL.epoch_of(r.get("invalidated_at"))


def gen_at_mark(r, mine, method, repo):
    """The runs of r's generation when r was marked: started after the latest counted mark before r started, and not
    after r's mark."""
    marks = [epoch(x) for x, _ in CL.counted_invalid(mine, method, repo) if epoch(x) is not None]
    before = [t for t in marks if t < r.get("start_epoch", 0)]
    t0, t1 = (max(before) if before else None), epoch(r)
    return [x for x in mine if (t0 is None or CL.started_after(x, t0)) and not CL.started_after(x, t1)]


class Assessment(NamedTuple):
    pts: list
    ev: S.Evaluation
    state: dict  # Pt: PointResult
    marks: dict  # Cond: {mark, selected, m, reason, note}
    stopped_pairs: dict  # pair: [why] (D4, revision 7 (2)(i) and revision 8 (1))
    second: dict  # Cond or Unit4: why (revision 8 (3))
    checking: list  # why (the first divergence: 確かめ中)
    four: dict  # Unit4: {state, final, why}
    cancels: list  # (job_id, name, why)
    commands: list  # (unit name, job_id, head, why)
    blocked: dict  # Cond or Unit4: why
    blocked_d4: set  # the units of blocked whose valid runs left are all check_failed (decision 24)
    mismatches: list
    bad_heads: list
    qjobs: list
    now: datetime.datetime
    t1: datetime.datetime
    t2: datetime.datetime

    def pt(self, unit, role):
        return next(p for p in self.pts if p.unit == unit and p.role == role)

    def jobs_of(self, p):
        return [q for q in self.qjobs if (q.test, q.method, q.batch) == p.key]


DONE_MARKS = ("inside", "edge", "edge_not_extended", "stopped")


def mark_c(c, e, o, A, O, before_last, after_cut):
    """Sec. 7-5-3 (revision 7 (2)(ii)): the mark of a condition from A (the edge point) and O, once both ended."""
    def out(mark, why, selected=None):
        return dict(mark=mark, selected=selected, m=float(S.mults(c.method)[selected]) if selected else None,
                    reason=why, note=NOTE_C)

    def unfinished(x):
        return after_cut and x.state in ("absent", "retryable")
    ended = ("usable", "diverged", "unusable", "exhausted")
    if not all(x.state in ended or unfinished(x) for x in (A, O)):
        return out("waiting", f"A ({e}) {A.state}, O ({o}) {O.state}")
    if "check_failed" in (A.state, O.state) or A.state == "diverged":
        raise S31Error(f"{c.name}: A {A.state}, O {O.state} reached the marks; ask the user")
    if "unusable" in (A.state, O.state):
        if before_last:
            return out("needs_rerun", f"①: A {A.state}, O {O.state}; after a revision record both are marked "
                                      f"{RERUN} and run anew (D3)")
        return out("edge_not_extended", f"①: A {A.state}, O {O.state} after the last submission", e)
    if O.state == "diverged":
        return out("inside", f"②: O ({o}) diverged; the edge {e} is kept (U9)", e)
    if A.state != "usable":
        return out("edge_not_extended", f"③: A ({e}) {A.state if A.state == 'exhausted' else 'did not end'}", e)
    if O.state != "usable":
        return out("edge_not_extended", f"④: O ({o}) {O.state if O.state == 'exhausted' else 'did not end'}", e)
    if A.value - O.value > S.THRESHOLD:
        return out("edge", f"⑤: O ({o}) is chosen (lower than A by more than THRESHOLD)", o)
    return out("inside", f"⑤: A ({e}) is chosen (O is not lower than A by more than THRESHOLD)", e)


def assess(ledger_dir, pts, qjobs, now, t1, t2, repo, before_last=None):
    """Sec. 7-4 to 7-6 at now: the 20 points' states, the immediate actions, the marks of the 8 conditions, the 4
    checks, the invalid marks to set and the marks already set that do not fit."""
    before_last = now <= t1 if before_last is None else before_last
    after_cut = now > t2
    runs = anvil31_runs(ledger_dir, pts)
    queued = {q.job_id for q in qjobs}
    state = {}
    with patched(S, check_counted=check_counted):
        ev = S.evaluate(ledger_dir, ("w", "h"), qjobs, now, repo)
        book = S.Book()
        for p in pts:
            if p.role in ("A", "O"):
                state[p] = ev.points[p.unit][p.point]
            elif p.role == "dref":
                state[p] = ev.points[S.Dref(p.unit.method)]["dref"]
            else:
                mine = [r for r in unit_runs(runs, p.unit)]
                gen, _ = S.generation_of(mine, p.unit.method, repo, "the anvrec runs' generation cannot be counted")
                state[p] = S.eval_point(p.tid, gen, [q for q in qjobs if q.test == REC_TEST], queued, repo, book)
    conds = [p.unit for p in pts if p.role == "A"]
    # 7-5-1, 1 and 2 (decisions 19 and 21): D4 from the check_failed runs of the 20 points in any generation, valid
    # ones (the current generation's, as S.evaluate's stopped, and those left of an earlier generation while only some
    # runs are marked) and invalid ones whose head is not [caseC:D3a]: only a [caseC:D3a] mark on that run ends D4
    stopped = {pair: list(w) for pair, w in ev.stopped.items()}
    bad_heads, mismatches = [], []
    failed = set()
    for r in sorted(runs, key=lambda x: int(x["job_id"])):
        head = LA.reason_head(r.get("invalid_reason")) if SL.is_invalid(r) else None
        if SL.is_invalid(r) and head is None:
            bad_heads.append(f"{r['run_id']}: its invalid_reason does not start with {', '.join(LA.HEADS)}; the "
                             "generations cannot be read (spec 14-5 sec. 7-5-2)")
        if head == D3A or run_state_of(r, repo, queued) != "check_failed":
            continue
        failed.add(r["run_id"])
        pair = CL.PAIR_OF[r["cmp_method"]]
        if not any(r["run_id"] in w for w in stopped.get(pair, [])):
            what = f"marked {head or 'without a head'}" if SL.is_invalid(r) else "valid"
            stopped.setdefault(pair, []).append(
                f"{unit_of_run(r).name}: {r['run_id']} ({what}) reached step K and its record check did not pass; D4 "
                f"ends only with a {D3A} mark on it (decisions 19 and 21)")
    # 7-5-1, 3 and 4: the divergences of A and the 4 checks
    second, first = {}, []
    for p in pts:
        if p.role not in ("A", "rec", "dref"):
            continue
        div = [rec for rec, st, _ in state[p].counted if st == "diverged"]
        now_gen = {rec["run_id"] for rec, _, _ in state[p].counted}
        left = [x for x in runs if CL.ledger_train_id(x) == p.tid and not SL.is_invalid(x)
                and x["run_id"] not in now_gen and run_state_of(x, repo, queued) == "diverged"]
        if not div and not left:
            continue
        mine = unit_runs(runs, p.unit)
        d3a = [epoch(x) for x in mine if SL.is_invalid(x) and LA.reason_head(x.get("invalid_reason")) == D3A]
        t = max(d3a) if d3a else None
        prior = [x for x in mine if SL.is_invalid(x) and LA.reason_head(x.get("invalid_reason")) == DIV
                 and (t is None or CL.started_after(x, t)) and CL.ledger_train_id(x) == p.tid
                 and run_state_of(x, repo, queued) == "diverged"]
        names = ", ".join(x["run_id"] for x in div + left)
        if prior and div:
            second[p.unit] = (f"{p.unit.name}: {names} diverged again after the {DIV} mark of "
                              f"{', '.join(x['run_id'] for x in prior)} (revision 8 (3)): ask the user")
        else:
            first.append((p, f"{p.unit.name} {p.role}: {names} diverged (revision 7 (2)(i)): check by the definition "
                             "of an error of revision 7 (3)"))
    checking = [w for _, w in first]
    anvil_jobs = [q for q in qjobs if q.test in LA.POINT_TESTS]
    cancels = []
    for pair, whys in stopped.items():
        cancels += [(q.job_id, q.name, f"pair {pair} stopped (D4)") for q in anvil_jobs
                    if CL.PAIR_OF[q.method] == pair and q.state == "PENDING"]
    if checking:
        cancels += [(q.job_id, q.name, "確かめ中 (revision 7 (2)(i))") for q in anvil_jobs
                    if q.test not in (S.DREF_TEST, REC_TEST) and q.state == "PENDING"]
    # 7-5-3
    marks = {}
    for c in conds:
        pa, po = next(p for p in pts if p.unit == c and p.role == "A"), next(p for p in pts if p.unit == c
                                                                             and p.role == "O")
        if c.pair in stopped:
            marks[c] = dict(mark="stopped", selected=None, m=None, note=NOTE_C,
                            reason="the pair is stopped (D4): " + "; ".join(stopped[c.pair]))
        elif c in second:
            marks[c] = dict(mark="stopped", selected=None, m=None, note=NOTE_C, reason=second[c])
        elif checking:
            marks[c] = dict(mark="checking", selected=None, m=None, note=NOTE_C,
                            reason="確かめ中: " + "; ".join(checking))
        else:
            marks[c] = mark_c(c, pa.point, po.point, state[pa], state[po], before_last, after_cut)
    # 7-6: the 4 checks' ends
    four = {}
    for p in pts:
        if p.role not in ("rec", "dref"):
            continue
        st = state[p]
        if st.state == "usable":
            final, why = "usable", ""
        elif st.state == "check_failed":
            final, why = "unavailable", "check_failed (revision 8 (1))"
        elif p.unit in second:
            final, why = "diverged", second[p.unit]
        elif st.state == "diverged":
            final, why = None, "diverged: 確かめ中"
        elif st.state == "exhausted":
            final, why = "unavailable", "3 runs in the generation, none reached step K"
        elif after_cut and not [q for q in qjobs if (q.test, q.method, q.batch) == p.key]:
            final, why = "unavailable", f"after the cutoff, {st.state}"
        else:
            final, why = None, st.state
        four[p.unit] = dict(state=st.state, final=final, why=why)
    # 7-5-2: the invalid marks to set, and those set that do not fit
    commands, blocked, blocked_d4 = [], {}, set()

    def command(unit, head, why, older=None):
        for r in sorted(unit_runs(runs, unit), key=lambda x: int(x["job_id"])):
            if not SL.is_invalid(r) and (older is None or r in older):
                if (unit.name, r["job_id"]) not in {(u, j) for u, j, _, _ in commands}:
                    if r["run_id"] in failed:  # decision 22: the wrapper refuses [caseC:div] and [caseC:rerun] here
                        commands.append((unit.name, r["job_id"], D3A, f"{why}; a check_failed run: D4 ends only with "
                                         f"{D3A}, and the wrapper refuses {DIV} and {RERUN} on it"))
                    else:
                        commands.append((unit.name, r["job_id"], head, why))
    for c in conds:
        if marks[c]["mark"] == "needs_rerun":
            command(c, RERUN, "① before the last submission")
    for p in pts:
        if p.role in ("rec", "dref") and state[p].state == "unusable" and before_last:
            command(p.unit, RERUN, "an unusable run of the 4 checks (revision 7 (4))")
    for p, why in first:
        command(p.unit, PLACEHOLDER, "the first divergence; the head is decided by the check and the revision record")
    for unit in conds + list(UNITS4):
        mine = unit_runs(runs, unit)
        counted = CL.counted_invalid(mine, unit.method, repo)
        if not counted:
            continue
        try:
            last = CL.latest_mark(counted, "the generation cannot be told")
        except LedgerError as e:
            raise S31Error(str(e))
        older = [r for r in mine if not SL.is_invalid(r) and not CL.started_after(r, epoch(last))]
        if older:
            head = LA.reason_head(last.get("invalid_reason")) or "<head>"
            blocked[unit] = (f"{last['run_id']} was marked at {last['invalidated_at']} and valid runs did not start "
                             f"after it ({', '.join(r['run_id'] for r in older)}): mark them too")
            # Decision 24: a check_failed run takes only [caseC:D3a] (decision 22), so when no error is found it stays
            # valid for good; its pair is stopped by D4 and no value of it enters the table
            if all(r["run_id"] in failed for r in older):
                blocked_d4.add(unit)
            command(unit, head, "the rest of a mark (s31_blocked or train_blocked)", older)
    for r in (x for x in runs if SL.is_invalid(x)):
        head = LA.reason_head(r.get("invalid_reason"))
        if head not in (DIV, RERUN):
            continue
        unit = unit_of_run(r)
        gen = gen_at_mark(r, unit_runs(runs, unit), unit.method, repo)
        if isinstance(unit, S.Cond):
            pa, po = next(p for p in pts if p.unit == unit and p.role == "A"), next(p for p in pts if p.unit == unit
                                                                                    and p.role == "O")
            div_ids, rerun_ids = {pa.tid}, {pa.tid, po.tid}
        else:
            div_ids = rerun_ids = {unit.tid}
        states = [(x, run_state_of(x, repo, queued)) for x in gen]
        if run_state_of(r, repo, queued) == "check_failed":
            mismatches.append(f"{r['run_id']}: {head} on a check_failed run; D4 goes on (decision 19)")
        if head == DIV and not any(CL.ledger_train_id(x) in div_ids and s == "diverged" for x, s in states):
            mismatches.append(f"{r['run_id']}: {DIV} but its generation has no diverged "
                              f"{'A' if isinstance(unit, S.Cond) else 'run'}")
        if head == RERUN:
            if not any(CL.ledger_train_id(x) in rerun_ids and s == "unusable" for x, s in states):
                mismatches.append(f"{r['run_id']}: {RERUN} but its generation has no unusable "
                                  f"{'A or O' if isinstance(unit, S.Cond) else 'run'}")
            if epoch(r) is None or epoch(r) > t1.timestamp():
                mismatches.append(f"{r['run_id']}: {RERUN} set at {r.get('invalidated_at')}, after the last "
                                  f"submission {t1.isoformat()}")
    return Assessment(pts, ev, state, marks, stopped, second, checking, four, cancels, commands, blocked, blocked_d4,
                      mismatches, bad_heads, qjobs, now, t1, t2)


def is_complete(a):
    """Sec. 7-9: the 8 marks decided, not 確かめ中, no job of the 16 in the queue, the 4 checks ended, and no invalid
    mark set in part (valid runs left after a mark of the same condition or setting; decision 21), but for the units
    whose valid runs left are all check_failed (decision 24)."""
    conds = [p.unit for p in a.pts if p.role == "A"]
    return (all(a.marks[c]["mark"] in DONE_MARKS for c in conds) and not a.checking
            and not any(a.jobs_of(p) for p in a.pts if p.role in ("A", "O"))
            and all(a.four[u]["final"] for u in UNITS4) and not set(a.blocked) - a.blocked_d4)


# ----------------------------------------------------------------------------- 7-8: the time rule

STEP_LINE = re.compile(r"step:([0-9]+)/([0-9]+) train_time:([0-9]+(?:\.[0-9]*)?)s step_avg:([0-9.]+)ms")


class Timing(NamedTuple):
    status: str  # decided, not_yet, unavailable
    job: SJob | None
    r: float | None
    stopped: tuple  # the kinds the time rule stops
    lines: list


def train_times(path):
    """({500: text, 1000: text}, the number of training lines) of a Slurm output (lines that match the training line's
    form whole; a val line never does); ({}, None) if there is no output file."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return {}, None
    except OSError as e:
        raise S31Error(f"the Slurm output {path} cannot be read ({type(e).__name__})")
    out, n = {}, 0
    for raw in data.splitlines():
        m = STEP_LINE.fullmatch(raw.decode(errors="replace").rstrip("\r"))
        if m:
            n += 1
            if int(m[1]) in (500, 1000):
                out.setdefault(int(m[1]), m[3])
    return out, n


def denominators(rp, method):
    """Sec. 7-8: Bridges-2's 3 valid stage 2 runs of the method (the replica), (mean step_seconds, [(run_id, s)])."""
    with replica_view(rp):
        runs = CL.train_runs(rp.ledger)
    pat = re.compile(rf"exp03-step6-muoncmp-s2_repro_{method}_B524288_K3250_s([012])_j[0-9]+")
    mine = [r for r in runs if pat.fullmatch(r.get("run_id", ""))]
    vals = [(r["run_id"], r.get("step_seconds")) for r in mine]
    if len(mine) != 3 or {pat.fullmatch(r["run_id"])[1] for r in mine} != {"0", "1", "2"} or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for _, v in vals):
        raise S31Error(f"the replica has {len(mine)} valid stage 2 runs of {method} with a step_seconds (3 expected, "
                       "seeds 0, 1, 2; spec 14-5 sec. 7-8)")
    return sum(v for _, v in vals) / 3, vals


def ledger_of_job(ledger_dir, job_id):
    recs = [r for r in CL.load_all(ledger_dir) if is_anvil31(r) and r.get("job_id") == job_id]
    return recs[0] if len(recs) == 1 else None


def timing(rows, repo, rp, ledger_dir, until=None):
    """Sec. 7-8 (revision 8 (4)) over the sacct rows as at until (None: as they are)."""
    view = [j for j in rows if until is None or j.submit <= until]

    def ended(j):
        return j.end is not None and (until is None or j.end <= until)
    first = {m: min((j for j in view if j.test == REC_TEST and j.method == m), key=lambda j: int(j.job_id),
                    default=None) for m in S.DANG_METHODS}
    lines = []
    chosen = None
    for m in S.DANG_METHODS:
        j = first[m]
        if j is None:
            return Timing("not_yet", None, None, (), [f"r: not yet (no anvrec {m} job)"])
        out = Path(repo) / CL.SLURM_OUT.format(job_name=j.name, job_id=j.job_id)
        times, n = train_times(out)
        if 1000 in times:
            chosen = j
            break
        if not ended(j):
            return Timing("not_yet", None, None, (), [f"r: not yet (job {j.job_id}, anvrec {m}, has no step 1000 "
                                                      "line and is not ended)"])
        rec = ledger_of_job(ledger_dir, j.job_id)
        k = rec.get("final_step") if rec else None
        if not n and isinstance(k, int) and not isinstance(k, bool) and k >= 1000:
            # revision 5, 検討2: a missing file and a file of another form have different causes to look for
            what = (f"its Slurm output {out} does not exist (the output may have gone to another path); r is not made"
                    if n is None else
                    f"its Slurm output {out} has no training line of the form 'step:<n>/<K> train_time:<t>s "
                    "step_avg:<a>ms'; the form may differ, so r is not made")
            raise S31Error(f"job {j.job_id} (anvrec {m}) ended, its ledger's final_step is {k}, and {what}: ask the user "
                           "(spec 14-5 sec. 7-8, 7)")
        lines.append(f"job {j.job_id} (anvrec {m}) ended without a step 1000 line")
    if chosen is None:
        return Timing("unavailable", None, None, (), lines + ["r cannot be made: no kind is stopped (spec 14-5 sec. "
                                                              "7-8, 5)"])
    if 500 not in times:
        raise S31Error(f"the Slurm output of job {chosen.job_id} has a step 1000 line and no step 500 line; ask the "
                       "user (spec 14-5 sec. 7-8, 6)")
    num = (Fraction(times[1000]) - Fraction(times[500])) / 500
    mean, vals = denominators(rp, chosen.method)
    r = float(num) / mean
    stopped = tuple(k for k in HOURS if HOURS[k] * 60 * r > LIMIT_MIN)
    lines += [f"r = {r:.4f} from job {chosen.job_id} (anvrec {chosen.method}, End {chosen.end.isoformat() if chosen.end else 'not ended'}): "
              f"step 500 train_time {times[500]} s, step 1000 train_time {times[1000]} s, {float(num):.4f} s per "
              f"step; over the mean step_seconds {mean:.4f} s of " + ", ".join(f"{a} {b}" for a, b in vals),
              "the numerator is the window of steps 500 to 1000; the denominator is from the first val step to step "
              "K (both without the val time)"]
    lines += [f"{k}: {HOURS[k] * 60:.0f} min x r = {HOURS[k] * 60 * r:.1f} min "
              f"{'> 170: STOPPED by the time rule' if k in stopped else '<= 170'}" for k in HOURS]
    rec = ledger_of_job(ledger_dir, chosen.job_id)
    if rec is None or not rec.get("work_dir"):
        lines.append(f"GPU memory of job {chosen.job_id}: no ledger with a run directory yet")
    else:
        mem, samples, note = CL.gpu_memory(Path(rec["work_dir"]))
        lines.append(f"GPU memory of job {chosen.job_id}: max {mem} MiB over {samples} samples of gpu_memory.csv"
                     + (f" ({note})" if note else ""))
    return Timing("decided", chosen, r, stopped, lines)


def time_rule_lines(qjobs, pts, tm):
    """Sec. 6-5: the scancel of the PENDING jobs of the kinds the time rule stops, and asking the user."""
    if not tm.stopped:
        return []
    late = [q.job_id for q in qjobs if q.test in LA.POINT_TESTS and q.state == "PENDING"
            and point_of_job(pts, q).kind in tm.stopped]
    return [f"the time rule stops {', '.join(tm.stopped)} (r {tm.r:.4f}): "
            + (f"scancel {' '.join(late)} (a reason of time)" if late else "no PENDING job of them")
            + "; ask the user (revision 8 (4); continuing needs a revision that sets an exception to revision 7 (7))"]


def point_of_job(pts, q):
    """The point of a queued job of the 20 points' tests (S31Error if it names none: 検討2)."""
    p = next((x for x in pts if x.key == (q.test, q.method, q.batch)), None)
    if p is None:
        raise S31Error(f"the queued job {q.job_id} {q.name} ({q.method} B{q.batch}) is none of the 20 points")
    return p


# ----------------------------------------------------------------------------- 7-7: the deadlines

class Deadlines(NamedTuple):
    t1: datetime.datetime
    t2: datetime.datetime
    extended: bool
    at: datetime.datetime | None
    reasons: list


def snapshot_queue(rows, T):
    return [S.QJob(j.job_id, j.name, "PENDING" if j.start is None or j.start > T else "RUNNING", j.comment, j.test,
                   j.method, j.batch) for j in rows if j.submit <= T and (j.end is None or j.end > T)]


def extension_reasons(T, rows, ledger_dir, pts, repo, rp):
    """Sec. 7-7 (revision 8 (5)): why the times are extended at T, from the jobs ended by T and the marks set by T."""
    ids = {j.job_id for j in rows}
    alien = [r["run_id"] for r in CL.train_runs(ledger_dir, valid_only=False) if is_anvil31(r)
             and r.get("job_id") not in ids]
    if alien:
        raise S31Error(f"Anvil's ledgers hold runs of jobs sacct does not show ({', '.join(alien)})")
    ended = {j.job_id for j in rows if j.end is not None and j.end <= T}
    q = snapshot_queue(rows, T)
    with anvil_view(ledger_dir, ended, T):
        a = assess(ledger_dir, pts, q, T, T1_BASE, T2_BASE, repo, before_last=True)
    tm = timing(rows, repo, rp, ledger_dir, until=T)
    kinds = tm.stopped if tm.status == "decided" and tm.job.end is not None and tm.job.end <= T else ()
    out = [f"(d) 確かめ中 at {T.isoformat()}"] if a.checking else []
    for p in pts:
        if (p.role in ("A", "O") and a.marks[p.unit]["mark"] == "stopped") or p.unit.pair in a.stopped_pairs \
                or p.kind in kinds:
            continue
        st, jobs = a.state[p].state, a.jobs_of(p)
        if st == "absent":
            out.append(f"(a) {p.name}: not submitted")
        elif any(x.state == "PENDING" for x in jobs):
            out.append(f"(b) {p.name}: PENDING")
        elif not jobs and (st == "retryable" or (p.role in ("rec", "dref") and st == "unusable")
                           or (p.role in ("A", "O") and a.marks[p.unit]["mark"] == "needs_rerun")):
            out.append(f"(c) {p.name}: needs a rerun ({st}, {a.marks[p.unit]['mark'] if p.role in ('A', 'O') else ''})")
    return out


def deadlines(now, rows, ledger_dir, pts, repo, rp):
    for T in (T1_BASE, T2_BASE):
        if now > T:
            reasons = extension_reasons(T, rows, ledger_dir, pts, repo, rp)
            if reasons:
                return Deadlines(T1_EXT, T2_EXT, True, T, reasons)
    return Deadlines(T1_BASE, T2_BASE, False, None, [])


# ----------------------------------------------------------------------------- what the user and the submit script ask

def blocked_units(ledger_dir, repo):
    """{unit: why} of S's rules: the conditions s31_blocked and the methods train_blocked (dref, anvrec) names."""
    out = {}
    try:
        for key, why in CL.s31_blocked(ledger_dir, repo).items():
            out[S.BY_KEY.get(key, key)] = why
        for test, kind in ((S.DREF_TEST, "dref"), (REC_TEST, "rec")):
            for m, why in CL.train_blocked(ledger_dir, 3, test, repo).items():
                out[Unit4(kind, m)] = why
    except LedgerError as e:
        raise S31Error(str(e))
    return out


def excluded(a, p, tm, blocked):
    """Why missing and retry do not submit the point (spec 14-5 sec. 6-1), or None."""
    if p.unit.pair in a.stopped_pairs:
        return f"pair {p.unit.pair} is stopped (D4): " + "; ".join(a.stopped_pairs[p.unit.pair])
    if p.unit in a.second:
        return a.second[p.unit]
    if p.role in ("A", "O"):
        mk = a.marks[p.unit]
        if mk["mark"] == "stopped":
            return mk["reason"]
        if a.checking:
            return "確かめ中 (revision 7 (2)(i)): " + "; ".join(a.checking)
        if mk["mark"] == "needs_rerun":
            return f"needs_rerun ({mk['reason']}); after the marks its points are submitted anew with missing"
    if p.unit in blocked:
        return blocked[p.unit]
    if p.kind in tm.stopped:
        return f"the time rule stops {p.kind} (r {tm.r:.4f}, revision 8 (4)): ask the user"
    return None


def plan_missing(a, tm, ledger_dir, repo):
    lines, notes = [], []
    blocked = blocked_units(ledger_dir, repo)
    for p in a.pts:
        why = excluded(a, p, tm, blocked)
        if why:
            notes.append(f"{p.line}: not submitted: {why}")
            continue
        if a.state[p].state != "absent":
            continue
        try:
            CL.train_precheck(ledger_dir, p.tid, None, repo=repo)
        except LedgerError as e:
            notes.append(f"{p.line}: not submitted: {e}")
            continue
        lines.append(p.line)
    return lines, notes


def plan_retry(a, tm, job, ledger_dir, repo):
    recs = [r for r in anvil31_runs(ledger_dir, a.pts) if r.get("job_id") == str(job) and not SL.is_invalid(r)]
    if len(recs) != 1:
        raise S31Error(f"job {job} has {len(recs)} valid ledgers of the 20 points (1 expected)")
    p = next(x for x in a.pts if x.tid == CL.ledger_train_id(recs[0]))
    why = excluded(a, p, tm, blocked_units(ledger_dir, repo))
    if why:
        raise S31Error(f"{p.name}: not retried: {why}")
    if a.state[p].state == "waiting":
        raise S31Error(f"{p.name}: {a.state[p].why}; wait for it to end")
    return p.line


def ledger_lines(ledger_dir, pts):
    return [f"{'invalid' if SL.is_invalid(r) else 'valid'} {r.get('job_id')} {r.get('cmp_method')} "
            f"{r.get('batch_tokens')} {r.get('test')} {r.get('status')} {r.get('run_id')}"
            for r in sorted(anvil31_runs(ledger_dir, pts), key=lambda r: int(r.get("job_id") or 0))]


def deadline_lines(dl, now):
    out = [f"last submission {dl.t1.isoformat()}, cutoff {dl.t2.isoformat()}; extended: {dl.extended}"
           + (f" (at {dl.at.isoformat()}: {'; '.join(dl.reasons)})" if dl.extended else ""),
           f"LAST_SUBMISSION_PASSED {now > dl.t1}", f"CUTOFF_PASSED {now > dl.t2}"]
    return out


def status_lines(a, tm, dl, ledger_dir):
    out = [f"case C (todo12.md revisions 7 and 8) on Anvil, now {a.now.isoformat()}; THRESHOLD {S.THRESHOLD}; no loss "
           "value is shown (V3)"] + deadline_lines(dl, a.now)
    out.append("the 20 points (order, role, unit, test: state, run):")
    for p in a.pts:
        pt = a.state[p]
        out.append(f"  {p.name}: {pt.state} {pt.run['run_id'] if pt.run else '-'}" + (f" ({pt.why})" if pt.why else ""))
    out.append("the 8 conditions:")
    for c, mk in a.marks.items():
        sel = f", point {mk['selected']} (x{S.mults(c.method)[mk['selected']]})" if mk["selected"] else ""
        out.append(f"  {c.name} [{mk['note']}]: {mk['mark']}{sel}: {mk['reason']}")
    out.append("the 4 checks (revision 7 (4)):")
    for u, f in a.four.items():
        out.append(f"  {u.name}: {f['state']}; {'ended: ' + f['final'] if f['final'] else 'not ended'}"
                   + (f" ({f['why']})" if f["why"] else ""))
    for pair, whys in a.stopped_pairs.items():
        out.append(f"pair {pair}: STOPPED (D4): {'; '.join(whys)}")
    for u, why in a.second.items():
        out.append(f"second divergence: {why}")
    if a.checking:
        out.append("確かめ中: " + "; ".join(a.checking) + "; the started jobs run to their end and are not used until "
                   "the cause is known")
    if a.cancels:
        jobs = sorted({j for j, _, _ in a.cancels}, key=int)
        out += [f"  PENDING {j} {n}: {why}" for j, n, why in a.cancels]
        out.append(f"  the user cancels them (this script cancels nothing): scancel {' '.join(jobs)}")
    for u, why in a.blocked.items():
        out.append(f"blocked {u.name}: {why}")
    if a.commands:
        out.append("invalid marks to set (after the revision record; Terminal 3, ~/soap-cbs-muoncmp):")
        out += [f"  {u} job {j}: $PROJECT/envs/soap/bin/python scripts/track3_cmp_ledger_anvil.py invalidate --job {j} "
                f"--reason \"{h} <revision record and why>\" --ledger-dir {ledger_dir}   # {why}"
                for u, j, h, why in a.commands]
    out += [f"MISMATCH (select stops): {m}" for m in a.mismatches]
    out += [f"UNKNOWN HEAD (every sub-command but status stops): {m}" for m in a.bad_heads]
    out += ["time rule (sec. 7-8): " + x for x in tm.lines + time_rule_lines(a.qjobs, a.pts, tm)]
    if a.now > a.t2:
        pend = [q.job_id for q in a.qjobs if q.test in LA.POINT_TESTS and q.state == "PENDING"]
        out.append("after the cutoff: " + (f"scancel {' '.join(pend)} (a reason of time)" if pend
                                            else "no PENDING job of the 20 points"))
    out.append("jobs of the 20 points in the queue: " + (", ".join(
        f"{q.job_id} {q.name} {q.state}" for q in a.qjobs if q.test in LA.POINT_TESTS) or "none"))
    return out


def point_of_line(pts, line):
    w = line.split()
    if len(w) != 7:
        raise S31Error(f"the plan line {line!r} is not '<method> <B> <K> <test> <setting> <mu> <lr_mult>'")
    p = next((x for x in pts if x.line == line), None)
    if p is None:
        raise S31Error(f"the plan line {line!r} is none of the 20 points")
    return p


def cost(rows, qjobs, plan, pts, now):
    """Sec. 6-4: (lines, cap_ok, watch_passed) for this submission's plan lines."""
    def hours(j):
        return 0.0 if j.start is None or j.start > now else ((j.end or now) - j.start).total_seconds() / 3600
    by_id = {j.job_id: j for j in rows}
    used = sum(hours(j) for j in rows)
    queued = [q for q in qjobs if q.test in LA.POINT_TESTS]
    lines, left = [], 0.0
    for q in queued:
        p = point_of_job(pts, q)
        so_far = hours(by_id[q.job_id]) if q.job_id in by_id and q.state != "PENDING" else 0.0
        x = max(HOURS[p.kind] - so_far, 0.0)
        left += x
        lines.append(f"  {q.job_id} {q.name} {q.state} ({p.kind}): expected {HOURS[p.kind]:.2f}, so far {so_far:.2f}, "
                     f"left {x:.2f} SU")
    this = sum(HOURS[point_of_line(pts, line).kind] for line in plan)
    watch = used + left + this
    cap = used + JOB_CAP_SU * len(queued) + JOB_CAP_SU * len(plan)
    lines = [f"SU used by the jobs of the 20 points (sacct since {SACCT_START}, 1 SU per GPU hour): {used:.2f}"] + lines
    lines += [f"watch [guess]: used {used:.2f} + left of the queued jobs {left:.2f} + this submission {this:.2f} = "
              f"{watch:.2f} SU against {WATCH_SU} SU",
              f"cap: used {used:.2f} + {len(queued)} queued x {JOB_CAP_SU} + {len(plan)} now x {JOB_CAP_SU} = {cap:.2f} "
              f"SU against {CAP_SU} SU", f"WATCH_PASSED {watch > WATCH_SU}", f"CAP_OK {cap <= CAP_SU}"]
    return lines, cap <= CAP_SU, watch > WATCH_SU


# ----------------------------------------------------------------------------- 7-9: the table of the 24 conditions

def git_checks(repo, rows, ledger_dir, porcelain):
    """Sec. 2, 6-2 and 7-9: the 27 files of revision 7 (7) since c3e6025, the 4 frozen files since the first
    submission's commit, and (porcelain) no uncommitted change. Lines; S31Error if one does not hold."""
    out = []
    res = S.git(repo, "diff", "--quiet", SWITCH_BASE, "HEAD", "--", *S.SWITCH_FILES)
    if res.returncode != 0:
        raise S31Error(f"the {len(S.SWITCH_FILES)} files of revision 7 (7) differ between {SWITCH_BASE} and HEAD (git "
                       f"diff exit {res.returncode}: {res.stderr.strip()})")
    out.append(f"the {len(S.SWITCH_FILES)} files of revision 7 (7): unchanged since {SWITCH_BASE}")
    first = first_commit(rows, ledger_dir)
    if first is None:
        out.append("no job of the 20 points was submitted yet: the frozen files are not compared")
    else:
        res = S.git(repo, "diff", "--quiet", first, "HEAD", "--", *FROZEN)
        if res.returncode != 0:
            raise S31Error(f"the frozen files differ between the first submission's commit {first} and HEAD (git diff "
                           f"exit {res.returncode}: {res.stderr.strip()})")
        out.append(f"the 4 frozen files: unchanged since the first submission's commit {first}")
    if porcelain:
        res = S.git(repo, "status", "--porcelain")
        if res.returncode != 0 or res.stdout.strip():
            raise S31Error("the working tree has uncommitted changes (git status --porcelain)")
    return out, first


def run_freeze(repo, first, ledger_dir, pts):
    """Sec. 7-9 (decision 23, revision 4, 検討10): every valid Anvil run has, in anvil_code_sha256, the SHA-256 of the
    wrapper and the job at the first submission's commit, and the frozen and the 27 files did not change between that
    commit and its submit_commit. Lines; S31Error otherwise."""
    runs = [r for r in anvil31_runs(ledger_dir, pts) if not SL.is_invalid(r)]
    if first is None or not runs:
        return []
    want = {}
    for rel in LA.ANVIL_CODE:
        res = S.git(repo, "show", f"{first}:{rel}")
        if res.returncode != 0:
            raise S31Error(f"{rel} cannot be read at the first submission's commit {first} ({res.stderr.strip()})")
        want[rel] = hashlib.sha256(res.stdout.encode()).hexdigest()
    for r in runs:
        got = r.get("anvil_code_sha256") if isinstance(r.get("anvil_code_sha256"), dict) else {}
        bad = [rel for rel in LA.ANVIL_CODE if got.get(rel) != want[rel]]
        if bad:
            raise S31Error(f"{r['run_id']}: anvil_code_sha256 of {', '.join(bad)} is not the first submission's "
                           f"({first}); nothing is chosen (spec 14-5 sec. 7-9, decision 23)")
        res = S.git(repo, "diff", "--quiet", first, str(r.get("submit_commit")), "--", *FROZEN, *S.SWITCH_FILES)
        if res.returncode != 0:
            raise S31Error(f"{r['run_id']}: the frozen files or the 27 files differ between the first submission's "
                           f"commit {first} and its submit_commit {r.get('submit_commit')} (git diff exit "
                           f"{res.returncode}); nothing is chosen (spec 14-5 sec. 7-9, decision 23)")
    return [f"each of the {len(runs)} valid Anvil runs: anvil_code_sha256 as at {first}, and no frozen file nor any "
            "of the 27 files changed between that commit and its submit_commit"]


def value_text(pt):
    return pt.run["final_val_loss_text"] if pt is not None and pt.state == "usable" else None


def stage2_seed0(rp, method):
    with replica_view(rp):
        runs = CL.train_runs(rp.ledger)
    pat = re.compile(rf"exp03-step6-muoncmp-s2_repro_{method}_B524288_K3250_s0_j[0-9]+")
    mine = [r for r in runs if pat.fullmatch(r.get("run_id", ""))]
    if len(mine) != 1:
        raise S31Error(f"the replica has {len(mine)} valid stage 2 seed 0 runs of {method} (1 expected; spec 14-5 sec. "
                       "7-6)")
    return mine[0]


def need(d):
    return d * d / 2 >= S.E4_BOUND


def select(ledger_dir, out, now, rp, repo, qtext, stext):
    out = Path(out)
    if out.exists():
        raise S31Error(f"{out} exists; the output is never overwritten")
    rlines = check_replicas(rp, full=True)
    bev = rebuild(rp)
    pts = points20(bev)
    rows = parse_sacct(stext, pts)
    glines, first = git_checks(repo, rows, ledger_dir, porcelain=True)
    glines += run_freeze(repo, first, ledger_dir, pts)
    S.check_script_unchanged(bev, repo)
    dl = deadlines(now, rows, ledger_dir, pts, repo, rp)
    a = assess(ledger_dir, pts, parse_queue(qtext), now, dl.t1, dl.t2, repo)
    if a.bad_heads or a.mismatches:
        raise S31Error("invalid marks that do not fit: " + "; ".join(a.bad_heads + a.mismatches))
    complete = is_complete(a)
    conds = [p.unit for p in pts if p.role == "A"]
    comb = bev._replace(marks={c: (a.marks[c] if c in a.marks else bev.marks[c]) for c in S.CONDITIONS}, stopped={})
    flagged, e4 = set(), None
    if complete:
        needed, rows4 = S.e4_checks(bev, True)
        flagged, e4 = {(x["pair"], x["batch"]) for x in needed}, dict(dang_check_needed=needed, checks=rows4)
    diffs = {}
    for c in conds:
        A, B = a.state[a.pt(c, "A")], bev.points[c][a.pt(c, "A").point]
        if complete:
            diffs[c] = (dict(A=None, B=value_text(B), d=None, check_needed=None, note="Aなし") if A.state != "usable"
                        else dict(A=value_text(A), B=value_text(B), d=str(A.value - B.value),
                                  d_float=float(A.value - B.value), check_needed=need(A.value - B.value)))
    entries, withheld = S.lr_table(comb, flagged)
    case_names = {c.name for c in conds}
    for e in entries:
        e["case_c"] = bool(case_names & set(e["sources"]))
        if e["case_c"]:
            e["note"] = NOTE_C
        if complete:
            e["needs_cluster_check"] = any(diffs[c]["check_needed"] for c in conds if c.name in e["sources"])
        else:
            e.update(needs_setting_check=None, needs_cluster_check=None, withheld_until_complete=True)
    rows_c = []
    for c in S.CONDITIONS:
        mk = comb.marks[c]
        row = dict(condition=c.name, pair=c.pair, method=c.method, batch=c.batch, beta=c.beta, K=S.K_S31[c.batch],
                   centre=S.center(c.method, c.batch), mark=mk["mark"], selected=mk["selected"],
                   m=None if mk["m"] is None else repr(mk["m"]), reason=mk["reason"], case_c=c in conds)
        if c in conds:
            pa, po = a.pt(c, "A"), a.pt(c, "O")
            row.update(note=NOTE_C, B=dict(point=pa.point, run_id=bev.points[c][pa.point].run["run_id"],
                                           cluster="bridges2"),
                       A=dict(point=pa.point, state=a.state[pa].state, run_id=(a.state[pa].run or {}).get("run_id")),
                       O=dict(point=po.point, state=a.state[po].state, run_id=(a.state[po].run or {}).get("run_id")))
        if complete:
            if c in conds:
                pa, po = a.pt(c, "A"), a.pt(c, "O")
                A, O, B = a.state[pa], a.state[po], bev.points[c][pa.point]
                sel = None if mk["selected"] is None else (O if mk["selected"] == po.point else (A if A.state == "usable"
                                                                                                  else B))
                src = None if sel is None else ("bridges2" if sel is B else "anvil")
                row["downstream_loss"] = None if sel is None else dict(value=value_text(sel), cluster=src,
                                                                       job_id=sel.run["job_id"])
                row["A"]["value"], row["O"]["value"], row["B"]["value"] = value_text(A), value_text(O), value_text(B)
                row["cluster_diff"] = diffs[c]
                row["recorded_only"] = dict(S.recorded_only(c, bev.points[c]), lower_of_A_and_O=(
                    None if not (A.state == O.state == "usable") else "A" if A.value < O.value
                    else "O" if O.value < A.value else "same"))
            else:
                pt = bev.points[c]["c"]
                row["downstream_loss"] = dict(value=value_text(pt), cluster="bridges2", job_id=pt.run["job_id"])
                row["recorded_only"] = S.recorded_only(c, bev.points[c])
        rows_c.append(row)
    four = []
    for u in UNITS4:
        p = a.pt(u, u.kind)
        row = dict(name=u.name, state=a.four[u]["state"], ended=a.four[u]["final"], why=a.four[u]["why"],
                   run_id=(a.state[p].run or {}).get("run_id"))
        if complete:
            ref = stage2_seed0(rp, u.method) if u.kind == "rec" else bev.points[S.Dref(u.method)]["dref"].run
            row.update(bridges2=dict(run_id=ref["run_id"], value=ref["final_val_loss_text"]))
            if a.state[p].state == "usable":
                d = a.state[p].value - Fraction(ref["final_val_loss_text"])
                row.update(anvil=value_text(a.state[p]), diff=str(d), diff_float=float(d), check_needed=need(d))
            if u.kind == "dref":
                table = S.H.TABLE_W if u.pair == "w" else S.H.TABLE_H
                row["dang"] = repr(table[("dang", S.DREF_B)].ref_val_loss)
        four.append(row)
    summary = None
    if complete:
        ds = [x["d_float"] for x in diffs.values() if x.get("d_float") is not None]
        fs = [x["diff_float"] for x in four if "diff_float" in x]
        se = (math.sqrt(sum((v - sum(fs) / len(fs)) ** 2 for v in fs) / (len(fs) - 1)) / math.sqrt(len(fs))
              if len(fs) > 1 else None)
        summary = dict(d_mean=sum(ds) / len(ds) if ds else None, d_min=min(ds, default=None),
                       d_max=max(ds, default=None), n_d=len(ds), four_mean=sum(fs) / len(fs) if fs else None,
                       four_se=se, n_four=len(fs), note="recorded only")
    used = [x for x in bev.used()]
    anvil_used = [a.state[p].run for p in pts if a.state[p].run is not None]
    data = dict(
        spec="14-5 sec. 7-9", todo="todo12.md stage 3-1, revisions 7 and 8", now=now.isoformat(),
        written_at=now.isoformat(), complete=complete, threshold=str(S.THRESHOLD),
        deadlines=dict(t1=dl.t1.isoformat(), t2=dl.t2.isoformat(), extended=dl.extended, reasons=dl.reasons),
        frozen=dict(first_commit=first, files={f: sha256_file(repo / f) for f in FROZEN}),
        git_checks=glines, replicas=rlines,
        runs=[dict(run_id=r["run_id"], cluster="bridges2", ledger_sha256=sha256_file(rp.ledger / f"{r['run_id']}.json"))
              for r in used] + [dict(run_id=r["run_id"], cluster="anvil",
                                     ledger_sha256=sha256_file(Path(ledger_dir) / f"{r['run_id']}.json"))
                                for r in anvil_used],
        conditions=rows_c, four=four, summary=summary,
        lr_table=dict(partial=not complete, entries=entries, withheld=withheld),
        muon1_lr_fixed=S.muon1_fixed(entries), e5=S.e5_list(comb), e4=e4,
        pending_jobs=[dict(job_id=q.job_id, name=q.name, state=q.state) for q in a.qjobs if q.test in LA.POINT_TESTS])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        f.write(json.dumps(data, indent=1, allow_nan=False) + "\n")
    shown = [f"complete: {complete}" + ("" if complete else " (no loss value and no judgement made from one is "
                                                            "written until it is, V3)")]
    shown += [f"{r['condition']}: {r['mark']}" + (f", point {r['selected']}" if r["selected"] else "")
              + (f" [{NOTE_C}]" if r["case_c"] else "") for r in rows_c]
    if complete:
        shown.append(f"the 48 hours of revision 7 (3) count from {now.isoformat()}")
    return data, shown


# ----------------------------------------------------------------------------- command line

def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def heads_ok(ledger_dir, pts):
    bad = [r["run_id"] for r in anvil31_runs(ledger_dir, pts)
           if SL.is_invalid(r) and LA.reason_head(r.get("invalid_reason")) is None]
    if bad:
        raise S31Error(f"invalid marks without a head of {', '.join(LA.HEADS)}: {', '.join(bad)}; the generations "
                       "cannot be read, only status runs (spec 14-5 sec. 7-5-2)")


def run(args, now, rp, repo):
    if args.cmd == "consts":
        print(f"THRESHOLD {S.THRESHOLD}")
        print(f"T1 {T1_BASE.isoformat()} {T1_EXT.isoformat()}")
        print(f"T2 {T2_BASE.isoformat()} {T2_EXT.isoformat()}")
        print(f"CAP_MIN {CAP_MIN}")
        print(f"TIME {TIME}")
        print(f"CAP_SU {CAP_SU}")
        print(f"WATCH_SU {WATCH_SU}")
        print(f"HEADS {' '.join(LA.HEADS)}")
        return 0
    ledger_dir = args.ledger_dir
    if under(ledger_dir, (rp.ocean, rp.home)):
        raise S31Error(f"--ledger-dir {ledger_dir} is inside a replica; Anvil's ledgers are not mixed with them")
    if args.cmd == "select":
        _, shown = select(ledger_dir, args.out, now, rp, repo, squeue_text(), sacct_text())
        print("\n".join(shown + [f"written: {args.out}"]))
        return 0
    lines = check_replicas(rp, full=args.cmd == "rebuild-check")
    bev = rebuild(rp)
    pts = points20(bev)
    if args.cmd != "status":
        heads_ok(ledger_dir, pts)
    if args.cmd == "rebuild-check":
        print("\n".join(lines + ["the status of 2026-11-07 made again: 16 conditions inside at c, 8 needs_ext ("
                                 + ", ".join(f"{c.name} {e}" for c, e, _ in EXPECTED) + "), both dref usable, no pair "
                                 "stopped (spec 14-5 sec. 7-3)"]))
        return 0
    if args.cmd == "plan-all":
        print("\n".join(p.line for p in pts))
        return 0
    if args.cmd == "ledgers":
        out = ledger_lines(ledger_dir, pts)
        if out:
            print("\n".join(out))
        return 0
    rows = parse_sacct(sacct_text(), pts)
    if args.cmd == "frozen-check":
        print("\n".join(git_checks(repo, rows, ledger_dir, porcelain=False)[0]))
        return 0
    if args.cmd == "timing":
        tm = timing(rows, repo, rp, ledger_dir)
        lines = tm.lines + time_rule_lines(parse_queue(squeue_text()), pts, tm)
        print("\n".join(lines + [f"STOPPED_KINDS {','.join(tm.stopped) or '-'}"]))
        return 0
    dl = deadlines(now, rows, ledger_dir, pts, repo, rp)
    qjobs = parse_queue(squeue_text())
    if args.cmd == "deadlines":
        out = deadline_lines(dl, now)
        if now > dl.t2:
            pend = [q.job_id for q in qjobs if q.test in LA.POINT_TESTS and q.state == "PENDING"]
            out.append("after the cutoff: " + (f"scancel {' '.join(pend)} (a reason of time; the started jobs run to "
                                                "their end and are used)" if pend else "no PENDING job of the 20 points"))
        print("\n".join(out))
        return 0
    if args.cmd == "cost":
        plan = [x for x in sys.stdin.read().splitlines() if x.strip()]
        lines, _, _ = cost(rows, qjobs, plan, pts, now)
        print("\n".join(lines))
        return 0
    tm = timing(rows, repo, rp, ledger_dir)
    a = assess(ledger_dir, pts, qjobs, now, dl.t1, dl.t2, repo)
    if args.cmd == "status":
        print("\n".join(status_lines(a, tm, dl, ledger_dir)))
        return 0
    if now > dl.t1:
        raise S31Error(f"{args.cmd}: the last submission {dl.t1.isoformat()} has passed (revision 7 (6))")
    if args.cmd == "plan-retry":
        print(plan_retry(a, tm, args.job, ledger_dir, repo))
        return 0
    lines, notes = plan_missing(a, tm, ledger_dir, repo)
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    if lines:
        print("\n".join(lines))
    return 0


def main(argv=None, rp=None, repo=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rebuild-check", "frozen-check", "status", "plan-all", "plan-missing", "plan-retry", "deadlines",
                 "timing", "cost", "select", "ledgers"):
        p = sub.add_parser(name)
        p.add_argument("--ledger-dir", required=True)
        if name == "plan-retry":
            p.add_argument("--job", required=True)
        if name == "select":
            p.add_argument("--out", required=True)
    sub.add_parser("consts")
    args = ap.parse_args(argv)
    now = now_utc()  # the only read of the clock (spec 14-5 sec. 7-1)
    rp = rp or default_replica()
    try:
        with no_git_under(rp):
            return run(args, now, rp, Path(repo or REPO))
    except (S31Error, LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
