"""exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3", spec 14-6 sec. 9): the driver of one outer job
(experiments/exp03_track3_baseline/todo12_s33_anvil_job.sbatch), which runs the job's runs one after another, each
with the copy experiments/exp03_track3_baseline/todo12_s33_anvil_run.sh.

    $PROJECT/envs/soap/bin/python scripts/track3_cmp_t12s33_driver.py
        (in the outer job; T12S33_MODE all|resume|check, T12S33_LABEL, T12S33_RESUME_N, SUBMIT_COMMIT, JOB_T0,
        SLURM_JOB_ID, SLURM_JOB_NAME, PROJECT)
    ... track3_cmp_t12s33_driver.py dry-env --mode <all|resume|check> --label <label> [--resume-n <n>]
        the environment of the job's first run, NUL-separated KEY=VALUE, made by child_env from this process's
        environment (the submit script's DRY_RUN, spec 14-6 sec. 11)
    ... track3_cmp_t12s33_driver.py resume-summary --label <label>
        for each point of the label, its number (1-10) and how a resume job goes on with it, one of five kinds (sec.
        21-3): 「落ちたrunの走らせ直し」, 「止めで終えた・解除待ち」, 「未完了」, 「確かめ未了」 or 「そのほか（続き・
        済み）」 (the rest: it goes on, or decide, the time rule or divergences ended it), and a line "label stop: ..."
        if runs of classes 2, 5, 9 wait for an unstop record (sec. 11, 20-1 2; no K, seed, run_id or loss)

Start (sec. 9-1): the SIGUSR1 handler first; the inputs; the three JSON files of sec. 13 read with git show
<SUBMIT_COMMIT>:<path>, their SHA-256 recorded; the lr table checked (sec. 8-2); the select copy written to a temporary
file outside the repository and scripts/track3_cmp_s33_lr_match.py run on it (exit 0 and 「一致」 required); K_max
(sec. 8-4) and s(b); after the cutoff nothing is started (exit 0). Anything that fails here starts nothing (exit 2).
Then the points of the label in sec. 8-1's order (all), as made again from the records and the ledgers (resume, sec.
9-6), or the two runs of the check job (check, sec. 12). Before each run: the stops of the pair (sec. 8-10; not in the
check job, sec. 21-2 MF1), USR1, the time rule (sec. 8-9), the GPU memory. After each run: the classes of sec. 9-4, the
caches of a counted run and of a run that diverged (not U9's exception) removed, the record. When the driver notices a
USR1 or the cutoff, between runs too, the record gets one signal line of that kind (sec. 21-2, K7); a run that ended
after it short of step K is "時間" (sec. 20-2, 21-2 K1). A run of classes 2, 4, 5 or 9 waits for an unstop record;
until then the pair (4) or the label (2, 5, 9) does not resume, and after it the run's slot runs again with the same K
and saves and the next seed (stop_retry, sec. 20-1 2). Unstop records still unreadable when read again 5 s later stop
the job (sec. 21-2, K6).

The record: <plan dir>/<job name>_j<job id>.jsonl, appended to only (flush and fsync per line); it holds K, seeds,
run_ids and the decisions, and is not opened by anyone until the 3-3 jobs have left the queue (sec. 9-5, 19). The
outer job's output gets two lines of this file only, the start and the end (sec. 9-8); an exception is shown by its
type only.
Exit: 0 done, time (a run stopped by the limit), cutoff, usr1; 1 a stop of the pair or of the job (and a lock held by
a queued job); 2 the start failed (config). The check job prints CHECK PASSED only if every item passes, it ended by
the USR1, no exception came and its exit is 0; an exception other than End is an item 「例外：<type>」 (sec. 21-2, SF1).
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

EARLY_USR1 = []  # the time of a USR1 that came before the Driver's handler was in place (sec. 20-2, K1)


def early_usr1(signum, frame):
    EARLY_USR1.append(time.time())


if __name__ == "__main__":
    signal.signal(signal.SIGUSR1, early_usr1)  # before the heavy imports below (numpy), sec. 9-1 and 20-2 (K1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import track3_cmp_t12s33_plan as PL  # numpy (track3_sweep_plan); a failure is shown by its type only (sec. 9-8)
    from track3_ledger import LedgerError, read_ledger
    IMPORT_ERROR = None
except Exception as e:  # noqa: BLE001
    PL, IMPORT_ERROR = None, e

    class LedgerError(Exception):  # stands in, so that the except clauses below can be read (sec. 20-2, K2)
        pass

    def read_ledger(path):
        raise ImportError("track3_ledger")

REPO = Path(__file__).resolve().parent.parent
COPY = "experiments/exp03_track3_baseline/todo12_s33_anvil_run.sh"
MODES = ("all", "resume", "check")
CAP_MIN = {"job": 2880, "check": 60}  # sec. 4: the outer job's limit in minutes (48 h, 1 h)
PLAN_SUB = {"job": "t12s33_plan", "check": "t12s33_check_plan"}  # sec. 3, under $PROJECT/ledger
RUNS_SUB = {"job": "t12s33", "check": "t12s33_check"}  # sec. 3, under $PROJECT/runs/exp03
# Sec. 9-4: what the child gets from os.environ (these are left out and given again for the run)
DROP_PREFIXES = ("T12_", "CMP_", "SWEEP_", "PROBE_", "T12S33_")
DROP_NAMES = ("RETRY_OF", "SUBMIT_COMMIT", "CAP_MIN", "CUBLAS_WORKSPACE_CONFIG", "DRY_RUN")
WAIT_S = 30
EXIT = {"done": 0, "time": 0, "cutoff": 0, "usr1": 0, "group_stop": 1, "job_stop": 1, "config": 2}
JOB_STOP_ROWS = (1, 2, 5, 9)  # sec. 9-4: the classes that stop the job
STOP_ROWS = {2, 4, 5, 9}  # sec. 20-1 2: the classes whose run waits for an unstop record (and is retried after it)
LINE = "t12s33 driver:"
GIB_MIB = 1024


class CheckRun(NamedTuple):
    method: str
    K: int
    saves: tuple
    lr_mult: str | None


# Sec. 12: the two runs of the check job (test chk, B 524,288, beta 0.95)
CHECK_B = 524288  # the seed: check_seed (sec. 20-1 1)
CHECK_RUNS = (CheckRun("muonw", 50, (25, 50), "1.0"), CheckRun("muonh", 300, (), None))
OUTER_BAD = ("/50", "/300", "_K", "val_loss")  # sec. 12: what the outer output must not hold


class ConfigError(Exception):
    """The start failed: nothing is started (exit 2)."""


class End(Exception):
    """The job ends now, for the reason given (sec. 9-8)."""

    def __init__(self, reason, why=""):
        super().__init__(reason)
        self.reason, self.why = reason, why


class Res(NamedTuple):
    """One run of a point, as the plan reads it: its slot (F the first run, S2/S3 3-2's seed 2 and 3, K<n> the n-th
    run of the K rule; a retry keeps its slot), purpose, K, seed, what came of it, and its loss as a number (counted
    runs only; for decide, never shown)."""
    slot: str
    purpose: str
    K: int
    seed: int
    outcome: str  # counted, diverged, failed, time, nolerger, stopped, unstopped, skipped_time
    job_id: str = ""
    run_id: str = ""
    retry_of_job: str | None = None
    L: float | None = None


class Step(NamedTuple):
    kind: str  # run, end, pause
    slot: str = ""
    purpose: str = ""
    K: int = 0
    seed: int = 0
    retry_of_job: str | None = None
    state: str = ""
    why: object = None


# ----------------------------------------------------------------------------- the plan of a point

def next_step(pt, results, used, k1, kmax, at_start):
    """The next thing to do with the point (sec. 8-3 to 8-7, 9-4, 9-6), from its runs so far (results, in order) and
    the seeds its ledgers used (used). at_start: the start of a resume job, where a run that failed is retried."""
    def slot_runs(slot):
        return [r for r in results if r.slot == slot]

    def after(slot, runs, retry_purpose):
        last = runs[-1]
        if last.outcome == "diverged":
            s = PL.next_seed(used)
            if s is None:
                return Step("end", state="diverged_out", why=f"{slot}: the seeds 11-20 are used up")
            return Step("run", slot, retry_purpose, last.K, s, why="a divergence: the same K, the next seed")
        if last.outcome == "failed":
            if at_start:
                return Step("run", slot, "fail_retry", last.K, last.seed, last.job_id, why="a failed run again")
            return Step("pause", state="failed_wait", why=f"{slot}: failed, retried by a new job")
        if last.outcome == "nolerger":
            return Step("run", slot, last.purpose, last.K, last.seed, last.retry_of_job,
                        why="no ledger: the same K and seed")
        if last.outcome == "time":
            return Step("end", state="time", why=f"{slot}: stopped by the time")
        if last.outcome == "stopped":  # sec. 20-1 2: classes 2, 4, 5, 9 wait for an unstop record
            return Step("pause", state="stopped_wait", why=f"{slot}: stopped, waiting for an unstop record")
        if last.outcome == "unstopped":  # sec. 20-1 2: the same slot, K and saves, the next seed
            s = PL.next_seed(used)
            if s is None:
                return Step("end", state="diverged_out", why=f"{slot}: the seeds 11-20 are used up")
            return Step("run", slot, "stop_retry", last.K, s, why="an unstopped run: the same K, the next seed")
        return None  # counted, skipped_time: the slot is closed

    first = slot_runs("F")
    if not first:
        return Step("run", "F", "first", k1, PL.SEED_FIRST, why="the first run")
    step = after("F", first, "div_retry")
    if step:
        return step
    if pt.base_1x:
        for seed in PL.SEEDS_S32:
            slot = f"S{seed}"
            runs = slot_runs(slot)
            if not runs:
                return Step("run", slot, "s32", PL.K_BASE_1X, seed, why="3-2")
            step = after(slot, runs, "s32")
            if step:
                return step
    ks = [r for r in results if r.slot.startswith("K")]
    if ks:
        last = ks[-1].slot
        step = after(last, [r for r in ks if r.slot == last], "div_retry")
        if step:
            return step
    points = [dict(K=r.K, L=r.L, new=True) for r in results if r.outcome == "counted" and not r.slot.startswith("S")]
    out = PL.k_rule(pt.batch, points, kmax)
    if out["state"] != "next":
        return Step("end", state=out["state"], why=out)
    s = PL.next_seed(used)
    if s is None:
        return Step("end", state="diverged_out", why="the K rule: the seeds 11-20 are used up")
    return Step("run", f"K{len({r.slot for r in ks}) + 1}", "krule", out["next_k"], s, why=out)


def child_env(base, ctx, pt, step, serial, line, lr_mult, saves, test):
    """The environment of one run (sec. 9-4): base without T12_*, CMP_*, SWEEP_*, PROBE_*, T12S33_*, RETRY_OF,
    SUBMIT_COMMIT, CAP_MIN, CUBLAS_WORKSPACE_CONFIG and DRY_RUN, and this run's variables. The submit script's DRY_RUN
    gets its environment from here too."""
    env = {k: v for k, v in base.items() if not k.startswith(DROP_PREFIXES) and k not in DROP_NAMES}
    env.update(T12_STAGE="3", T12_TEST=test, CMP_METHOD=pt.method, CMP_SETTING="dang", CMP_SEED=str(step.seed),
               CMP_RECORD_MATRIX="1", T12_B=str(pt.batch), T12_K=str(step.K), CAP_MIN=str(CAP_MIN[ctx["kind"]]),
               SUBMIT_COMMIT=ctx["commit"], T12_RUN_SERIAL=f"{serial:03d}", T12S33_KIND=ctx["kind"],
               T12S33_JOB_NAME=ctx["job_name"], T12S33_DRIVER="1", T12S33_JOB_LABEL=ctx["label"],
               T12S33_RESUME_N=str(ctx["resume_n"]), T12S33_POINT=pt.name, T12S33_PURPOSE=step.purpose,
               T12S33_LR_TABLE_COMMIT=ctx["commit"], T12S33_LR_TABLE_SHA256=ctx["sha"]["lr_table"],
               T12S33_SB_TABLE_SHA256=ctx["sha"]["sb_table"], T12S33_PLAN_LOG=str(ctx["record"]),
               T12S33_PLAN_LINE=str(line))
    if step.retry_of_job:
        env["RETRY_OF"] = str(step.retry_of_job)
    if pt.mu is not None:
        env["CMP_MU"] = pt.mu
    if lr_mult is not None:
        env["CMP_LR_MULT"] = lr_mult
    if saves:
        env["T12_SAVE_STEPS"] = ",".join(map(str, saves))
    return env


class Record:
    """<plan dir>/<job name>_j<job id>.jsonl, appended to only, each line flushed and synced (sec. 9-5)."""

    def __init__(self, path):
        self.path = Path(path)
        self.n = sum(1 for _ in open(self.path)) if self.path.exists() else 0

    def write(self, obj):
        with open(self.path, "a") as f:
            f.write(json.dumps(obj, allow_nan=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.n += 1
        return self.n


def read_jsonl(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


# ----------------------------------------------------------------------------- the driver

class Driver:
    """One outer job. The clock, git, the copy, squeue, sacct, nvidia-smi and the signals go through methods that the
    tests replace."""

    def __init__(self, environ=None, repo=None):
        self.environ = dict(os.environ if environ is None else environ)
        self.repo = Path(repo) if repo else REPO
        self.proc, self.proc_running = None, False
        self.usr1_at = self.cut_at = None
        self.noted = set()  # the kinds of signal the record has a line of (sec. 21-2, K7)
        self.serial = 0
        self.failed_in_row = 0
        self.finished = 0
        self.diverged = False
        self.results = {}
        self.record = None
        self.ctx = {}

    # --- what the tests replace
    def now(self):
        return time.time()

    def git_show(self, commit, path):
        res = subprocess.run(["git", "-C", str(self.repo), "--no-optional-locks", "show", f"{commit}:{path}"],
                             capture_output=True)
        if res.returncode != 0:
            raise ConfigError(f"git show {commit}:{path} failed (exit {res.returncode})")
        return res.stdout

    def run_matcher(self, path):
        res = subprocess.run([sys.executable, str(self.repo / PL.MATCHER), str(path)], capture_output=True, text=True,
                             cwd=str(self.repo))
        return res.returncode, res.stdout

    def start_copy(self, env, out_path):
        with open(out_path, "ab") as f:
            return subprocess.Popen(["bash", str(self.repo / COPY)], stdout=f, stderr=subprocess.STDOUT, env=env,
                                    cwd=str(self.repo))

    def kill(self, pid, sig):
        os.kill(pid, sig)

    def in_queue(self, job):
        return CL().job_in_queue(job)

    def sacct_state(self, job):
        res = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "-o", "State"], capture_output=True,
                             text=True)
        if res.returncode != 0:
            raise End("job_stop", f"sacct -j {job} failed (exit {res.returncode})")
        words = res.stdout.split()
        return words[0] if words else ""

    def gpu_used(self):
        try:
            res = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True)
            return int(res.stdout.split()[0]) if res.returncode == 0 else None
        except (OSError, ValueError, IndexError):
            return None

    def kmax(self, data_dir):
        return PL.kmax_table(data_dir)

    def print(self, text):
        print(f"{LINE} {text}", flush=True)

    # --- signals
    def on_usr1(self, signum, frame):
        if self.usr1_at is None:
            self.usr1_at = self.now()
        if self.proc is not None and self.proc_running:
            try:
                self.kill(self.proc.pid, signal.SIGUSR1)  # the copy's bash only, not the process group
            except OSError:
                pass

    def note_signals(self):
        """Sec. 21-2 (K7): one signal line (kind, time) per kind the driver has noticed, written from the main flow,
        not the handler (a write there could cut into another). A run whose after line comes later and that is short
        of step K is "時間" when a resume reads the record (rebuild, sec. 20-2 and 21-2 K1)."""
        for kind, at in (("cutoff", self.cut_at), ("usr1", self.usr1_at)):
            if at is not None and kind not in self.noted:
                self.record.write(dict(kind="signal", signal=kind, at=at))
                self.noted.add(kind)

    # --- the start (sec. 9-1)
    def inputs(self):
        e = self.environ
        mode = e.get("T12S33_MODE")
        if mode not in MODES:
            raise ConfigError(f"T12S33_MODE {mode!r}")
        kind = "check" if mode == "check" else "job"
        label = e.get("T12S33_LABEL")
        if label not in (("check",) if kind == "check" else PL.LABELS):
            raise ConfigError(f"T12S33_LABEL {label!r}")
        n_text = e.get("T12S33_RESUME_N", "")
        if not re.fullmatch(r"0|[1-9][0-9]*", n_text) or (int(n_text) > 0) != (mode == "resume"):
            raise ConfigError(f"T12S33_RESUME_N {n_text!r} for the mode {mode}")
        n = int(n_text)
        commit = e.get("SUBMIT_COMMIT", "")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ConfigError("SUBMIT_COMMIT is not a 40-digit commit")
        t0 = e.get("JOB_T0", "")
        if not re.fullmatch(r"[1-9][0-9]*", t0):
            raise ConfigError("JOB_T0 is not the job's start in seconds")
        job_id = e.get("SLURM_JOB_ID", "")
        if not re.fullmatch(r"[0-9]+", job_id):
            raise ConfigError("SLURM_JOB_ID is not a job id")
        want = "t12s33-check" if kind == "check" else f"t12s33-{label}" + (f"r{n}" if n else "")
        if e.get("SLURM_JOB_NAME") != want:
            raise ConfigError(f"SLURM_JOB_NAME is not {want}")
        project = e.get("PROJECT")
        if not project:
            raise ConfigError("PROJECT is not set")
        project = Path(project)
        plan_dir = project / "ledger" / PLAN_SUB[kind]
        return dict(mode=mode, kind=kind, label=label, resume_n=n, commit=commit, t0=int(t0), job_id=job_id,
                    job_name=want, project=project, ledger_dir=project / "ledger" / LW().LEDGER_SUB[kind],
                    plan_dir=plan_dir, runs_root=project / "runs" / "exp03" / RUNS_SUB[kind],
                    data_dir=project / "data" / "track3" / "fineweb10B",
                    record=plan_dir / f"{want}_j{job_id}.jsonl")

    def setup(self):
        ctx = self.inputs()
        ctx["plan_dir"].mkdir(parents=True, exist_ok=True)
        self.record = Record(ctx["record"])
        raw = {k: self.git_show(ctx["commit"], p) for k, p in (("select", PL.SELECT_COPY), ("lr_table", PL.LR_TABLE),
                                                              ("sb_table", PL.SB_TABLE))}
        sha = {k: PL.sha256_bytes(v) for k, v in raw.items()}
        if sha["select"] != PL.SELECT_SHA256:
            raise ConfigError("the select copy's SHA-256 is not that of spec 14-6 sec. 1-4")
        select = PL.load_json(raw["select"], "the select copy")
        table = PL.check_lr_table(PL.load_json(raw["lr_table"], "the lr table"), select)
        s_table = PL.check_sb_table(PL.load_json(raw["sb_table"], "the s(b) table"))
        with tempfile.TemporaryDirectory(prefix="t12s33_select_") as d:
            if Path(d).resolve().is_relative_to(self.repo.resolve()):
                raise ConfigError("the temporary directory is inside the repository")
            copy = Path(d) / "select.json"
            copy.write_bytes(raw["select"])
            code, out = self.run_matcher(copy)
        if code != 0 or out.strip() != "一致":
            raise ConfigError(f"track3_cmp_s33_lr_match.py exit {code}, not 0 with 一致 (spec 14-6 sec. 9-1)")
        kmax = self.kmax(ctx["data_dir"])
        import numpy  # noqa: F401  (sec. 9-1; track3_sweep_plan has imported it already)
        ctx.update(sha=sha, select=select, table=table, s_table=s_table, kmax=kmax, numpy=numpy.__version__)
        self.ctx = ctx
        self.record.write(dict(kind="job_start", job_id=ctx["job_id"], job_name=ctx["job_name"], mode=ctx["mode"],
                               label=ctx["label"], resume_n=ctx["resume_n"], JOB_T0=ctx["t0"], commit=ctx["commit"],
                               sha256=sha, k_max=kmax, s=s_table, r=PL.R_ANVIL, cutoff=PL.CUTOFF.isoformat(),
                               numpy=ctx["numpy"], matcher="一致", at=self.now()))
        return ctx

    # --- locks (sec. 9-7)
    def lock_dir(self, pt):
        return self.ctx["plan_dir"] / "locks" / pt.name

    def take_lock(self, pt):
        d = self.lock_dir(pt)
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            d.mkdir()
        except FileExistsError:
            try:
                owner = json.loads((d / "owner").read_text())
            except (OSError, ValueError):
                owner = {}
            job = str(owner.get("job_id") or "")
            try:
                queued = bool(job) and job != self.ctx["job_id"] and self.in_queue(job)
            except LedgerError as e:
                raise End("job_stop", f"lock {pt.name}: the queue cannot be read ({e})")
            if queued:
                raise End("job_stop", f"lock {pt.name} is held by job {job}, which is in the queue")
            self.record.write(dict(kind="stale_lock", point=pt.name, owner=owner, at=self.now()))
            shutil.rmtree(d)
            d.mkdir()
        (d / "owner").write_text(json.dumps(dict(job_id=self.ctx["job_id"], job_name=self.ctx["job_name"],
                                                 at=self.now())) + "\n")

    def release_lock(self, pt):
        d = self.lock_dir(pt)
        if d.exists():
            shutil.rmtree(d)

    # --- the ledgers
    def ledger_of(self, run_id):
        path = self.ctx["ledger_dir"] / f"{run_id}.json"
        return read_ledger(path) if path.exists() else None

    def used_seeds(self, pt):
        return {r.get("seed") for r in PL.ledgers(self.ctx["ledger_dir"]) if PL.point_of_rec(r) == pt}

    def unstopped(self):
        """The run_ids of the unstop records; a line still unreadable when read again 5 s later stops the job, with the
        type of the error only as its reason (sec. 21-2, K6)."""
        try:
            return PL.read_unstop(self.ctx["plan_dir"] / "unstop.jsonl")
        except (ValueError, KeyError, TypeError) as e:
            raise End("job_stop", f"the unstop records cannot be read: {type(e).__name__}")

    def classify(self, rec, planned, identity=True):
        """(rows of sec. 9-4, outcome, the names counted fails on, step K seen) of a run after its copy ended
        (PL.classify); a run of classes 2, 4, 5 or 9 is stopped, or unstopped once an unstop record names it (sec.
        20-1 2)."""
        c = PL.classify(rec, planned, self.ctx["ledger_dir"], identity)
        outcome = c.outcome
        if set(c.rows) & STOP_ROWS:
            outcome = "unstopped" if rec.get("run_id") in self.unstopped() else "stopped"
        return c.rows, outcome, c.names, c.reached

    def u9(self, pt, rows):
        return 3 in rows and pt.u9

    # --- one run (sec. 9-3, 9-4)
    def pre_run(self, pt, K):
        """Sec. 9-3: None if the run may start, else why not (group_stop, usr1, cutoff, time). The check job does not
        read the stops of a pair (sec. 21-2, MF1): the runs of earlier check jobs in its ledger directory would stop
        it before its own runs; the production jobs read them as before."""
        if self.ctx["kind"] == "job":
            stops = PL.group_stops(self.ctx["ledger_dir"], pt.pair, self.unstopped())
            if stops:
                self.record.write(dict(kind="group_stop", pair=pt.pair, runs=stops, at=self.now()))
                raise End("group_stop", f"pair {pt.pair}")
        if self.usr1_at is not None:
            self.note_signals()
            raise End("usr1")
        now = self.now()
        if now >= PL.epoch(PL.CUTOFF):
            if self.cut_at is None:
                self.cut_at = now
            self.note_signals()
            raise End("cutoff")
        if not PL.fits(K, pt.batch, now, self.ctx["t0"], self.ctx["s_table"]):
            return "time"
        return None

    def run_copy(self, pt, step, lr_mult, saves, test, extra):
        self.serial += 1
        serial = self.serial
        ctx = self.ctx
        parent = ctx["runs_root"] / f"{ctx['job_name']}_j{ctx['job_id']}_r{serial:03d}"
        run_id = CL().train_run_id(3, test, pt.method, pt.batch, step.K, step.seed, ctx["job_id"])
        planned = dict(kind="before", serial=serial, point=pt.name, slot=step.slot, purpose=step.purpose, test=test,
                       K=step.K, seed=step.seed, saves=list(saves), lr_mult=lr_mult, retry_of_job=step.retry_of_job,
                       run_id=run_id, end_estimate=PL.end_estimate(step.K, pt.batch, self.now(), ctx["s_table"]),
                       why=step.why, gpu_memory_mib=self.gpu_used(), at=self.now(), **extra)
        line = self.record.write(planned)
        parent.mkdir(parents=True)
        env = child_env(self.environ, ctx, pt, step, serial, line, lr_mult, saves, test)
        self.proc_running = True
        self.proc = self.start_copy(env, parent / "copy.out")
        if self.usr1_at is not None or self.cut_at is not None:  # one that came while the copy started (K3)
            try:
                self.kill(self.proc.pid, signal.SIGUSR1)
            except OSError:
                pass
        code = self.wait_copy()  # an exception leaves proc_running set: run() waits for the copy (sec. 9-4)
        self.proc_running = False
        self.proc = None
        self.note_signals()  # before the after line: the run ended after the signal (sec. 20-2, 21-2 K7)
        rec = self.ledger_of(run_id)
        rows, outcome, names, reached = self.classify(rec, planned, identity=self.ctx["kind"] == "job")
        caches = None
        if (outcome == "counted" or (outcome == "diverged" and not self.u9(pt, rows))) \
                and not set(rows) & {1, 2, 4, 5, 9}:
            caches = self.remove_caches(rec)
        self.finished += 1
        self.diverged = self.diverged or 3 in rows
        L = float(rec["final_val_loss_text"]) if outcome == "counted" else None
        self.record.write(dict(kind="after", serial=serial, point=pt.name, run_id=run_id, copy_exit=code, rows=rows,
                               outcome=outcome, counted_fails=names, caches=caches, at=self.now()))
        res = Res(step.slot, step.purpose, step.K, step.seed, outcome, ctx["job_id"], run_id, step.retry_of_job, L)
        return planned, res, rows, reached

    def wait_copy(self):
        while True:
            left = PL.epoch(PL.CUTOFF) - self.now()
            if left <= 0 and self.cut_at is None:
                self.cut_at = self.now()
                try:
                    self.kill(self.proc.pid, signal.SIGUSR1)
                except OSError:
                    pass
            try:
                return self.proc.wait(timeout=min(WAIT_S, left) if left > 0 else WAIT_S)
            except subprocess.TimeoutExpired:
                continue

    def remove_caches(self, rec):
        """Sec. 9-4 (decided 2026-11-16 08:03 EST): the two compile caches of the ledger's cache_dirs, only if both
        resolve to directories directly under the run's work_dir; the ledger is not changed."""
        dirs = rec.get("cache_dirs") or {}
        paths = [Path(dirs.get(k) or "") for k in ("inductor", "triton")]
        work = Path(rec["work_dir"]).resolve()
        if not all(str(p) and p.resolve().parent == work for p in paths):
            return "kept: a cache directory is not directly under the run directory"
        for p in paths:
            if p.exists():
                shutil.rmtree(p)
        return "removed"

    # --- the points
    def results_of(self, pt):
        return self.results.setdefault(pt, [])

    def seed_shift(self, pt, step):
        """Sec. 8-6 (todo12.md 726): the partner point's run of the same slot and attempt used another seed."""
        if step.seed < PL.SEEDS_ADDED[0]:
            return None
        other = self.results.get(PL.partner(self.ctx["label"], pt), [])
        mine = [r for r in self.results_of(pt) if r.slot == step.slot]
        theirs = [r for r in other if r.slot == step.slot]
        if len(theirs) <= len(mine):
            return None
        return theirs[len(mine)].seed != step.seed

    def run_point(self, pt, at_start):
        ctx = self.ctx
        row = ctx["table"][pt]
        done_first = [r for r in self.results_of(pt) if r.slot == "F"]
        k1, info = (done_first[0].K, None) if done_first else PL.first_k(pt, ctx["select"], ctx["kmax"][pt.batch])
        self.take_lock(pt)
        try:
            while True:
                step = next_step(pt, self.results_of(pt), self.used_seeds(pt), k1, ctx["kmax"][pt.batch], at_start)
                at_start = False
                if step.kind in ("end", "pause"):
                    self.record.write(dict(kind="point_end", point=pt.name, state=step.state, why=step.why,
                                           at=self.now()))
                    return
                if step.purpose == "fail_retry":
                    tid = CL().train_id(3, pt.test, pt.method, "dang", step.seed, pt.batch, step.K, 1, pt.mu,
                                        row["m"], ",".join(map(str, PL.saves_of(pt, step.slot, step.K))) or None)
                    try:
                        with LW().patched():
                            CL().train_precheck(ctx["ledger_dir"], tid, step.retry_of_job, in_queue=self.in_queue)
                    except LedgerError as e:
                        self.record.write(dict(kind="point_end", point=pt.name, state="incomplete",
                                               why=f"train_precheck refused the retry: {e}", at=self.now()))
                        return
                why = self.pre_run(pt, step.K)
                if why == "time":
                    if step.slot in ("S2", "S3"):  # 3-2's slot, its retries too: on to the K rule (sec. 20-2, K4)
                        self.record.write(dict(kind="skip", point=pt.name, slot=step.slot, purpose=step.purpose,
                                               K=step.K, seed=step.seed, why="the time rule", at=self.now()))
                        self.results_of(pt).append(Res(step.slot, step.purpose, step.K, step.seed, "skipped_time"))
                        continue
                    self.record.write(dict(kind="point_end", point=pt.name, state="time",
                                           why=f"the time rule ({step.slot})", at=self.now()))
                    return
                saves = PL.saves_of(pt, step.slot, step.K)
                extra = dict(seed_shift=self.seed_shift(pt, step), first_k=info if step.purpose == "first" else None)
                _, res, rows, reached = self.run_copy(pt, step, row["m"], saves, pt.test, extra)
                self.results_of(pt).append(res)
                self.failed_in_row = self.failed_in_row + 1 if res.outcome == "failed" else 0
                cut = "cutoff" if self.cut_at is not None else "usr1" if self.usr1_at is not None else None
                if cut:  # sec. 20-2 (SF2, K5): before the job's stops; a run short of step K is "時間"
                    if not reached:
                        self.record.write(dict(kind="point_end", point=pt.name, state="time",
                                               why="ended after the USR1 or the cutoff", at=self.now()))
                    raise End(cut)
                if res.outcome == "time":
                    self.record.write(dict(kind="point_end", point=pt.name, state="time",
                                           why="stopped by the limit", at=self.now()))
                    raise End("time")
                if set(rows) & set(JOB_STOP_ROWS):
                    raise End("job_stop", f"the classes {rows}")
                if self.failed_in_row >= 2:
                    raise End("job_stop", "two runs in a row failed")
        finally:
            self.release_lock(pt)

    def points_in_order(self, points):
        """Sec. 9-2: the points whose lr is waiting for a check go to the end of the job."""
        table = self.ctx["table"]
        return [p for p in points if table[p]["check_status"] != "waiting"], [p for p in points
                                                                               if table[p]["check_status"] == "waiting"]

    def run_points(self, points, at_start=False):
        ready, waiting = self.points_in_order(points)
        for pt in ready:
            self.run_point(pt, at_start)
        if waiting:
            raw = self.git_show(self.ctx["commit"], PL.LR_TABLE)
            table = PL.check_lr_table(PL.load_json(raw, "the lr table"), self.ctx["select"])
            for pt in waiting:
                if table[pt]["check_status"] == "waiting":
                    self.record.write(dict(kind="point_end", point=pt.name, state="check_pending",
                                           why="the lr table says waiting at the end of the job", at=self.now()))
                else:
                    self.ctx["table"][pt] = table[pt]
                    self.run_point(pt, at_start)

    # --- resume (sec. 9-6)
    def records_of_label(self):
        """[(job id, resume n, lines)] of the label's earlier records, by (n, job id)."""
        out = []
        pat = re.compile(rf"t12s33-{self.ctx['label']}(?:r(?P<n>[1-9][0-9]?))?_j(?P<job>[0-9]+)\.jsonl")
        for p in self.ctx["plan_dir"].glob(f"t12s33-{self.ctx['label']}*_j*.jsonl"):
            m = pat.fullmatch(p.name)
            if m and p.resolve() != self.ctx["record"].resolve():
                out.append((int(m["n"] or 0), int(m["job"]), m["job"], read_jsonl(p)))
        return [(job, n, lines) for n, _, job, lines in sorted(out)]

    def rebuild(self):
        """(results by point, final state by point, the label's blocks) made again from the records and the ledgers
        (sec. 9-6, 20-1 2, 20-2): a run short of step K whose after line comes after the record's first signal line,
        or that has no after line in a record with a signal line or of a job that timed out, is "時間", whatever its
        classes (2, 3, 5 and 9 too; sec. 21-2 K1); a run of classes 2, 4, 5 or 9 is stopped until an unstop record
        names it, and a stopped one of classes 2, 5 or 9 blocks the label (blocks: [(job id, serial, classes)])."""
        results, final, blocks = {}, {}, []
        for job, _, lines in self.records_of_label():
            signal_at = next((i for i, x in enumerate(lines) if x.get("kind") == "signal"), None)
            after_at = {x["serial"]: i for i, x in enumerate(lines) if x.get("kind") == "after"}
            state = None
            for i, x in enumerate(lines):
                kind = x.get("kind")
                if kind == "point_end" and x.get("state") in PL.FINAL_STATES:
                    final[PL.point_of(x["point"])] = x["state"]
                if kind == "skip":
                    results.setdefault(PL.point_of(x["point"]), []).append(
                        Res(x["slot"], x.get("purpose", "s32"), x["K"], x["seed"], "skipped_time", job))
                if kind != "before":
                    continue
                pt = PL.point_of(x["point"])
                rec = self.ledger_of(x["run_id"])
                a = after_at.get(x["serial"])
                late = signal_at is not None and (a is None or a > signal_at)
                if a is None and not late:
                    if state is None:
                        state = self.sacct_state(job)
                    late = state == "TIMEOUT"
                rows, outcome, _, reached = self.classify(rec, x) if rec is not None else ([1], "nolerger", [], False)
                if late and not reached:
                    outcome = "time"
                if outcome == "stopped" and set(rows) & {2, 5, 9}:
                    blocks.append((job, x["serial"], rows))
                L = float(rec["final_val_loss_text"]) if outcome == "counted" else None
                results.setdefault(pt, []).append(Res(x["slot"], x["purpose"], x["K"], x["seed"], outcome, job,
                                                      x["run_id"], x.get("retry_of_job"), L))
        return results, final, blocks

    def resume_plan(self):
        """[(point, final state or None, the first step)] of the label (sec. 9-6), and the label's blocks."""
        self.results, final, blocks = self.rebuild()
        out = []
        for pt in PL.point_order(self.ctx["label"]):
            if pt in final:
                out.append((pt, final[pt], None))
                continue
            first = [r for r in self.results_of(pt) if r.slot == "F"]
            k1 = first[0].K if first else PL.first_k(pt, self.ctx["select"], self.ctx["kmax"][pt.batch])[0]
            step = next_step(pt, self.results_of(pt), self.used_seeds(pt), k1, self.ctx["kmax"][pt.batch], True)
            out.append((pt, None, step))
        self.blocks = blocks
        return out

    # --- the check job (sec. 12)
    def check_seed(self, method):
        """Sec. 20-1 1: 1 + the runs of the method already in the check job's ledger directory."""
        return 1 + sum(1 for r in PL.ledgers(self.ctx["ledger_dir"]) if r.get("cmp_method") == method) \
            if self.ctx["ledger_dir"].exists() else 1

    def run_check(self):
        out = []
        for spec in CHECK_RUNS:
            pt = PL.Point(spec.method, PL.BASE_BETA, CHECK_B)
            step = Step("run", "F", "check", spec.K, self.check_seed(spec.method), why="the check job")
            self.take_lock(pt)
            try:
                if self.pre_run(pt, spec.K) == "time":
                    raise End("time")
                planned, res, rows, _ = self.run_copy(pt, step, spec.lr_mult, spec.saves, "chk", {})
                out.append((pt, spec, planned, res, rows))
            finally:
                self.release_lock(pt)
            if self.usr1_at is not None or self.cut_at is not None or res.outcome == "time":
                break
        return out

    def final_check(self, runs):
        """Sec. 12 and 20-2: the items of the check job; ([] if all pass, else their names, no value), and the lines of
        the outer output that neither the job nor the driver wrote (allowed, listed)."""
        ctx, bad = self.ctx, []
        if len(runs) != 2:
            return [f"{len(runs)} runs ran, 2 expected"], []
        (pt1, s1, p1, r1, _), (pt2, s2, p2, r2, _) = runs
        rec1, rec2 = self.ledger_of(r1.run_id), self.ledger_of(r2.run_id)
        if rec1 is None or rec2 is None:
            return ["a ledger of the check runs is missing"], []
        ok, names = PL.counted(rec1, p1, ctx["ledger_dir"], identity=False)
        if rec1.get("status") != "complete":
            bad.append("run 1 complete")
        if rec1.get("run_check_ok") is not True:
            bad.append("run 1 run_check_ok")
        bad += [f"run 1 counted item {n}" for n in names]
        save_dir = ctx["project"] / "checkpoints" / r1.run_id
        for s in s1.saves:
            if not (save_dir / f"step{s:06d}.pt").is_file():  # track3_sweep_common.Recorder.save
                bad.append(f"run 1 save {s1.saves.index(s) + 1}")
        if rec1.get("wandb_status") != "ok":
            bad.append("run 1 wandb_status")
        if self.wandb_name(r1.run_id) != f"{ctx['job_name']}-j{ctx['job_id']}-r{p1['serial']:03d}":
            bad.append("run 1 W&B display name")
        if rec2.get("stopped_cap") is not True:
            bad.append("run 2 stopped by the limit")
        if rec2.get("status") == "complete":
            bad.append("run 2 not complete")
        with LW().patched():
            w1, w2 = CL().step_k_state(rec1).where, CL().step_k_state(rec2).where
        out1 = Path(rec1["work_dir"]).parent.parent / "copy.out"
        if not any(str(out1) in w for w in w1):
            bad.append("run 1 step K seen in its copy.out through patched()")
        if w2:
            bad.append("run 2 step K seen nowhere")
        mem = p2.get("gpu_memory_mib")
        if not isinstance(mem, int) or mem >= GIB_MIB:
            bad.append("the GPU memory before run 2 below 1 GiB")
        for i, rec in ((1, rec1), (2, rec2)):
            run_dir = Path(rec["work_dir"])
            if not (run_dir.parent.parent / "copy.out").is_file():
                bad.append(f"run {i} copy.out")
            if not (run_dir / "gpu_memory.csv").is_file():
                bad.append(f"run {i} gpu_memory.csv")
        locks = ctx["plan_dir"] / "locks"
        if locks.exists() and any(locks.iterdir()):
            bad.append("the locks removed")
        lines = read_jsonl(ctx["record"])
        kinds = [(x.get("kind"), x.get("serial")) for x in lines]
        if not all(k in kinds for k in (("job_start", None), ("before", 1), ("after", 1), ("before", 2),
                                        ("after", 2))):
            bad.append("the record's lines")
        if any(Path(p).exists() for p in (rec1.get("cache_dirs") or {}).values()):
            bad.append("run 1 cache removed")
        # sec. 20-2 (K10): run 2's caches may not be made yet; the record must not say they were removed
        if any(x.get("kind") == "after" and x.get("serial") == 2 and x.get("caches") for x in lines):
            bad.append("run 2 cache kept")
        problems, others = self.outer_problems(((s1.K, p1["seed"]), (s2.K, p2["seed"])))
        return bad + problems, others

    def wandb_name(self, run_id):
        """The W&B display name of the run, read by a child process whose output is caught (sec. 20-2, K10): the
        last line of its stdout that is not empty, since wandb may print a warning there first (sec. 21-2, K8)."""
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import wandb, upload_track3_cmp_wandb as U; "
                "print(wandb.Api().run(f'{U.ENTITY}/soap-cbs-t12s33/{sys.argv[2]}').name)")
        try:
            res = subprocess.run([sys.executable, "-c", code, str(self.repo / "scripts"), run_id], capture_output=True,
                                 text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"unreadable: {type(e).__name__}"
        if res.returncode != 0:
            return f"unreadable: exit {res.returncode}"
        lines = [x.strip() for x in res.stdout.splitlines() if x.strip()]
        return lines[-1] if lines else "unreadable: no output"

    def outer_problems(self, runs):
        """(problems, other lines) of the outer output (sec. 12, 20-2 K9): lines that neither the job nor the driver
        wrote are allowed and listed; none may hold OUTER_BAD or a check run's K or seed; the driver has its start
        line only so far."""
        name = f"{self.ctx['job_name']}-{self.ctx['job_id']}.out"
        path = Path(self.environ.get("SLURM_SUBMIT_DIR", ".")) / "logs" / name
        try:
            lines = [x for x in path.read_text(errors="replace").splitlines() if x.strip()]
        except OSError:
            return ["the outer output cannot be read"], []
        bad = []
        others = [x for x in lines if not x.startswith(("t12s33 job:", LINE))]
        if sum(x.startswith(LINE) for x in lines) != 1:
            bad.append("the outer output has not exactly the driver's start line")
        words = list(OUTER_BAD)
        for K, seed in runs:
            words += [f"/{K}", f"K{K}", f"T12_K={K}", f"train-steps {K}", f"_s{seed}_", f"CMP_SEED={seed}",
                      f"--seed {seed}"]
        if any(w in x for x in lines for w in words):
            bad.append("the outer output holds what it must not")
        return bad, others

    # --- the job
    def run(self):
        """The exit code; the two lines of sec. 9-8."""
        reason, why = "done", ""
        try:
            if IMPORT_ERROR is not None:
                raise ConfigError(f"import: {type(IMPORT_ERROR).__name__}")
            self.setup()
        except (ConfigError, LedgerError, OSError, ValueError, KeyError, TypeError, ImportError, End) as e:
            if self.record is not None:
                self.record.write(dict(kind="job_end", reason="config", why=f"{type(e).__name__}: {e}",
                                       at=self.now()))
            self.print(f"end: reason config ({type(e).__name__})")
            return EXIT["config"]
        except Exception as e:  # noqa: BLE001 - PlanError and the like: shown by the type only
            if self.record is not None:
                self.record.write(dict(kind="job_end", reason="config", why=f"{type(e).__name__}: {e}",
                                       at=self.now()))
            self.print(f"end: reason config ({type(e).__name__})")
            return EXIT["config"]
        ctx = self.ctx
        self.print(f"label {ctx['label']}, resume_n {ctx['resume_n']}, mode {ctx['mode']}: started")
        failed, shown, others, exc = None, "", [], None
        try:
            now = self.now()
            if now >= PL.epoch(PL.CUTOFF):
                if self.cut_at is None:
                    self.cut_at = now
                self.note_signals()
                raise End("cutoff", "the cutoff passed before the job started")
            if ctx["mode"] == "check":
                runs = self.run_check()
                failed, others = self.final_check(runs)  # after the USR1 too (sec. 12)
                reason = "cutoff" if self.cut_at is not None else "usr1" if self.usr1_at is not None else "done"
            elif ctx["mode"] == "all":
                self.run_points(PL.point_order(ctx["label"]))
            else:
                plan = self.resume_plan()
                self.record.write(dict(kind="resume_plan", points=[
                    dict(point=pt.name, final=state, step=None if step is None else step._asdict())
                    for pt, state, step in plan], blocks=self.blocks, at=self.now()))
                if self.blocks:  # sec. 20-1 2: classes 2, 5, 9 not released by an unstop record stop the label
                    raise End("job_stop", f"{len(self.blocks)} run(s) that stopped a job have no unstop record")
                self.run_points([pt for pt, state, _ in plan if state is None], at_start=True)
        except End as e:
            reason, why = e.reason, e.why
            if ctx["mode"] == "check" and failed is None:
                failed = [f"the check ended early ({e.reason})"]
        except Exception as e:  # noqa: BLE001 - the copy is waited for; the type only goes out (sec. 9-4, 9-8)
            self.wait_running()
            reason, why, shown = "job_stop", f"{type(e).__name__}: {e}", f" ({type(e).__name__})"
            exc = type(e).__name__
            self.record.write(dict(kind="exception", type=exc, text=str(e), at=self.now()))
        self.note_signals()  # one that came after the last check of it (sec. 21-2, K7)
        stop = self.pair_stopped()
        self.record.write(dict(kind="job_end", reason=reason, why=why, runs_finished=self.finished,
                               diverged=self.diverged, pair_stop=stop, at=self.now()))
        code = EXIT[reason]
        if ctx["mode"] == "check":
            # Sec. 21-2 (SF1): an exception is an item of its own, and the check passes only if every item passes, the
            # job ended by the USR1, no exception came and the exit is 0
            failed = list(failed or [])
            if exc is not None:
                failed.append(f"例外：{exc}")
            if reason != "usr1" and not failed:
                failed.append(f"the end reason {reason}, not usr1")
            if failed:
                code = max(code, 1)
            passed = not failed and reason == "usr1" and exc is None and code == 0
            listed = f" (other lines of the outer output: {len(others)}" + "".join(f" | {x}" for x in others) + ")"
            self.print(("CHECK PASSED" if passed else "CHECK FAILED: " + "; ".join(failed)) + listed)
        self.print(f"end: reason {reason}{shown}, runs finished {self.finished}, divergence "
                   f"{'yes' if self.diverged else 'no'}, pair stop {'yes' if stop else 'no'}")
        return code

    def wait_running(self):
        if self.proc is not None and self.proc_running:
            while True:
                try:
                    self.proc.wait(timeout=WAIT_S)
                    break
                except subprocess.TimeoutExpired:
                    continue
            self.proc_running = False

    def pair_stopped(self):
        if self.ctx.get("kind") != "job":
            return False
        pair = PL.JOBS[self.ctx["label"]][0][0]
        try:
            return bool(PL.group_stops(self.ctx["ledger_dir"], CL().PAIR_OF[pair], self.unstopped()))
        except Exception:  # noqa: BLE001 - shown as a stop: a run that cannot be read stops the pair too
            return True


def CL():
    return PL.CL


def LW():
    return PL.LW


# ----------------------------------------------------------------------------- for the submit script (sec. 11)

def plan_driver(mode, label, resume_n, environ=None):
    """A Driver set up from the repository's HEAD and $PROJECT without a job (the submit script's view)."""
    base = dict(os.environ if environ is None else environ)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    name = "t12s33-check" if mode == "check" else f"t12s33-{label}" + (f"r{resume_n}" if resume_n else "")
    # The driver's own inputs for its checks only; the copy's environment is made from base (the submit shell's)
    inputs = dict(base, T12S33_MODE=mode, T12S33_LABEL=label, T12S33_RESUME_N=str(resume_n), SUBMIT_COMMIT=head,
                  JOB_T0=str(int(time.time())), SLURM_JOB_ID="0", SLURM_JOB_NAME=name)
    d = Driver(inputs)
    d.base = base
    ctx = d.inputs()
    d.ctx = ctx
    raw = {k: d.git_show(head, p) for k, p in (("select", PL.SELECT_COPY), ("lr_table", PL.LR_TABLE),
                                               ("sb_table", PL.SB_TABLE))}
    ctx.update(sha={k: PL.sha256_bytes(v) for k, v in raw.items()}, select=PL.load_json(raw["select"], "select"))
    ctx.update(table=PL.check_lr_table(PL.load_json(raw["lr_table"], "lr table"), ctx["select"]),
               s_table=PL.check_sb_table(PL.load_json(raw["sb_table"], "s(b) table")), kmax=d.kmax(ctx["data_dir"]))
    ctx["record"] = ctx["plan_dir"] / f"{name}_j<jobid>.jsonl (DRY_RUN)"
    return d


def first_run(d):
    """(point, step, lr_mult, saves, test) of the job's first run."""
    ctx = d.ctx
    if ctx["mode"] == "check":
        spec = CHECK_RUNS[0]
        return (PL.Point(spec.method, PL.BASE_BETA, CHECK_B),
                Step("run", "F", "check", spec.K, d.check_seed(spec.method)), spec.lr_mult, spec.saves, "chk")
    if ctx["mode"] == "all":
        pt = PL.point_order(ctx["label"])[0]
        k1, _ = PL.first_k(pt, ctx["select"], ctx["kmax"][pt.batch])
        step = Step("run", "F", "first", k1, PL.SEED_FIRST)
    else:
        plan = [(pt, step) for pt, state, step in d.resume_plan() if state is None and step.kind == "run"]
        if not plan:
            raise ConfigError("the resume has no run to start")
        pt, step = plan[0]
    return pt, step, ctx["table"][pt]["m"], PL.saves_of(pt, step.slot, step.K), pt.test


OTHER_KIND = "そのほか（続き・済み）"
# Sec. 21-3: the two end states with a kind of their own; time, diverged_out and decide's states are OTHER_KIND
END_KINDS = {"incomplete": "未完了", "check_pending": "確かめ未了"}


def summary_kinds(plan):
    """The kind of each point of a resume plan for the submit script, one of five (sec. 11, 20-1 2, 21-3). A point
    that goes on (in the K rule or not yet in it), and one that decide ended (identified, censored_above,
    censored_below, unidentified, unfittable, cannot_plan), the time rule ended or divergences ended (the seeds used
    up), are one kind, OTHER_KIND: whether decide or the time ended a point depends on K and on judgements made from
    the losses, which are not shown point by point (todo12.md 866)."""
    out = []
    for pt, state, step in plan:
        end = state if state is not None else step.state if step.kind == "end" else None
        if end in END_KINDS:
            out.append(END_KINDS[end])
        elif step is not None and step.kind == "pause" and step.state == "stopped_wait":
            out.append("止めで終えた・解除待ち")
        elif step is not None and step.purpose == "fail_retry":
            out.append("落ちたrunの走らせ直し")
        else:
            out.append(OTHER_KIND)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        d = Driver()
        d.usr1_at = EARLY_USR1[0] if EARLY_USR1 else None
        signal.signal(signal.SIGUSR1, d.on_usr1)  # in place of early_usr1, set before the imports (sec. 9-1)
        return d.run()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    de = sub.add_parser("dry-env")
    de.add_argument("--mode", required=True, choices=MODES)
    de.add_argument("--label", required=True)
    de.add_argument("--resume-n", type=int, default=0)
    rs = sub.add_parser("resume-summary")
    rs.add_argument("--label", required=True)
    args = ap.parse_args(argv)
    try:
        if IMPORT_ERROR is not None:
            raise ConfigError(f"import: {type(IMPORT_ERROR).__name__}")
        if args.cmd == "dry-env":
            d = plan_driver(args.mode, args.label, args.resume_n)
            pt, step, lr, saves, test = first_run(d)
            env = child_env(d.base, d.ctx, pt, step, 1, 1, lr, saves, test)
            sys.stdout.write("".join(f"{k}={v}\0" for k, v in env.items()))
        else:
            d = plan_driver("resume", args.label, 1)
            for i, kind in enumerate(summary_kinds(d.resume_plan()), 1):
                print(f"{i} {kind}")
            if d.blocks:  # classes 2, 5, 9 without an unstop record: the label does not resume (sec. 20-1 2)
                print(f"label stop: {len(d.blocks)} run(s) that stopped a job wait for an unstop record")
    except End as e:  # the reason only: the detail (in a record) may name a job's run
        print(f"ERROR: {e.reason}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - the type only (no K or run_id in this output, sec. 11)
        print(f"ERROR: {type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
