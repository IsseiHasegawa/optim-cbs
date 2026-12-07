"""exp03 TODO14 (Figure C), spec 16-3 sec. 7: the ledger tool of the Anvil production job
(experiments/exp03_track3_baseline/todo14_anvil_run.sbatch), with the status tool as its command `status` (7-9).

    job-check     --job-file F --sha256 S --commit C [--job-name NAME] [--limit-s L]
    make-runs     --job-file F --job-dir D --job-id J --data DATA
    run-start     --job-file F --job-dir D --job-id J --ledger-dir L --closed-dir CD --manifest M --pip-freeze P
                  --gpu NAME --gpu-driver DRV --gpu-memory-total MIB --versions JSON --host H --job-start-epoch E
    check-compare --job-dir D --ledger-dir L --run-id R --launch-exit N1 [--partner-exit N2]
    run-phase     --ledger-dir L --run-id R --phase production --remaining-s X
    run-finish    --ledger-dir L --run-id R --job-dir D --closed-dir CD [--torchrun-exit N]
                  [--usr1 | --reason short_check|time_left|job_error]
    run-finish    --ledger-dir L --run-id R --lost
    run-finish    --ledger-dir L --run-id R --job-dir D --closed-dir CD --recover --slurm-log P [--dry-run]
    run-mark      --ledger-dir L --run-id R [--failure-class infrastructure|our_setting]
                  [--invalid --invalid-reason TEXT]
    status        --ledger-dir L --jobs-dir JD [--queue-file Q] [--sacct-file S] [--json OUT]

Exit codes: 0 done; 1 a rule broken, nothing changed. check-compare: 0 pass, 1 short_check_mismatch, 2
short_check_error (also when it cannot compare at all, since the job then ends the run as a short check that did not
end as planned). run-finish: 0 when the ledger ends complete or diverged, 1 otherwise (the job's own exit code).

What may be opened is listed in 9-2; this tool shows and writes nothing else (todo14.md sec. 10). It reads the copy's
summary.json, hparams.json and s3_summary.json (closed) only to copy the fields of 9-3 into the ledger and the copy's
final_val_loss into the closed record of 9-1, which _write_closed_record alone writes. Every other file it writes goes
through F.dumps_guarded. Paths come from the arguments only: no default $PROJECT path is held here. torch, the copies'
track3_sweep_common and the tracking service of sec. 10 are not imported (the tool runs on a login node too).
"""
import argparse
import datetime
import getpass
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import track3_figc_common as F  # noqa: E402
import track3_figc_plain as P  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402

REPO = F.REPO
JOB_SCHEMA = "figc-job/1"
SHORT_SCHEMA = "figc-short-check/1"
CLOSED_RECORD_SCHEMA = "figc-closed-record/1"
STATUS_SCHEMA = "figc-status/1"
JOB_FIELDS = ("schema", "unit", "rerun", "retry_of", "retry_reason", "run", "short_check", "time", "submission")
TIME_FIELDS = ("e_run_s", "cap_run_s", "e_chk_s", "cap_chk_s", "limit_s")
SHORT_FIELDS = ("steps", "partner")
RETRY_REASONS = ("infrastructure", "our_setting")
FAILURE_CLASSES = RETRY_REASONS  # todo14.md sec. 9: the cause is the infrastructure's or our setting's
FINISH_REASONS = ("short_check", "time_left", "job_error")
GROUP = "exp03-step8-figc"
JOB_PREFIX = "exp03-todo14-"
EXPERIMENT, TODO, STAGE = "exp03", "todo14", "step8"
METHOD = "muonh_figc"
WANDB_STATUS = "deferred"  # sec. 10: nothing is sent before the values are opened (16-5)
RETRY_OF = re.compile(rf"{GROUP}_.*_j[0-9]+")
RUN_ID = re.compile(rf"{GROUP}_[A-Za-z0-9_]+_j[0-9]+")
COMMIT = re.compile(r"[0-9a-f]{40}")
DIGITS = re.compile(r"[0-9]+")
SEED_ROLES = {211: "main", 307: "main", 419: "main", 503: "added", 607: "added", 701: "added",
              809: "shift", 907: "shift", 1009: "shift"}
PARTNERS = ("plain", "eval_off")
RUN_FILE, LAUNCH_FILE_JSON, PARTNER_FILE_JSON = "run.json", "check_launch.json", "check_partner.json"
RUN_DIR, LAUNCH_DIR, PARTNER_DIR = "run", "check_launch", "check_partner"
SHORT_CHECK_FILE = "short_check.json"
LAUNCH_RECORD, EVALS_RECORD, PLAIN_RECORD = "figc_launch.json", "figc_evals.json", P.PLAIN_FILE
LAUNCH_STATUSES_FAILED = ("mismatch", "copy_exit", "error")
# 9-2: the files of a job dir that may be opened; every other file in it is closed (the caches included)
OPEN_TOP = (RUN_FILE, LAUNCH_FILE_JSON, PARTNER_FILE_JSON, SHORT_CHECK_FILE, "gpu_memory.csv", "pip_freeze.txt")
OPEN_IN_RUN_DIR = ("figc_launch.json", "figc_evals.json", "figc_lr.jsonl", "figc_plain.json")
# 9-3: stage 2's summary.json fields that pass into the ledger (E9); val_loss_all_finite is renamed
S2_OPEN = ("finished", "b", "batch_tokens", "train_steps", "last_eval_step", "n_eval_points", "torch", "hostname",
           "start_time", "end_time")
FINITE_KEY, FINITE_AS = "val_loss_all_finite", "evals_all_finite"
S3_COPY_FILES = (("hparams", "hparams.json"), ("summary", "summary.json"), ("s3_summary", S3.SUMMARY_FILE))
# Revision 3: hparams.json's row_1x (S3.ROW_1X._asdict()) holds two constants of track3_muonh_hparams.py, record #37's
# losses, not a result of Figure C; they are left out of the copy, and any other key holding "loss" still stops it
ROW_1X_DROPPED = ("ref_val_loss", "ref_val_loss_alt")
# 8-2: the code recorded in every ledger (todo14.md sec. 20), by name
CODE_FILES = {Path(rel).name: rel for rel in F.COPIES.values()}
CODE_FILES.update({name: f"scripts/{name}" for name in (
    "track3_figc_ledger.py", "track3_figc_launch.py", "track3_figc_common.py", "track3_figc_plain.py",
    "track3_muonh_s3.py", "track3_sweep_common.py", "track3_sweep37_cbs.py", "track3_muonh_hparams.py",
    "track3_muonh_composite.py")})
CODE_FILES["todo14_anvil_run.sbatch"] = "experiments/exp03_track3_baseline/todo14_anvil_run.sbatch"

# 6: the constants of the time, fixed by the spec; they change only by a revision after a job ran out of time
TOKEN_SECONDS = Fraction("0.297") / 131072
MARGIN, PROBE_FACTOR = Fraction("1.2"), Fraction("1.22")
START_S, EVAL_S = 600, 15
CHK_RUNS, CHK_START_S, CHK_DET = 2, 180, 2
CAP_MULT, CAP_ADD = Fraction("1.3"), 900
TIME_UNIT = 900
# Written out rather than read from the copies' modules, whose values the reduced-size tests replace
EVAL_TOKENS = 65_536_000  # the copies' own eval interval (S3.EVAL_TOKENS, sweep's DEFAULT_EVAL_TOKENS)
SHORT_N, SHORT_N_FIXED = 150, 25
STAGE2_NO_ADDED = ("x1", "big2", "big4")  # 5-1: their own eval points hold every multiple of 125 already


class Rule(Exception):
    """A rule of spec 16-3 broken: exit 1 (check-compare 2), nothing changed. The text never holds a value of a
    closed file."""


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def say(text):
    print(text, flush=True)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _need(ok, field, rule):
    if not ok:
        raise Rule(f"{field}: {rule}")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_new(path, obj):
    """A new file only, through F.dumps_guarded (a file that may be opened)."""
    text = F.dumps_guarded(obj, indent=1) + "\n"
    with open(path, "x") as f:
        f.write(text)


def replace_guarded(path, obj):
    """E13: written to a temporary file of the same folder, then renamed over the old one; never removed."""
    path = Path(path)
    text = F.dumps_guarded(obj, indent=1) + "\n"
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    """The object of a JSON file, or None if it is missing or not JSON (the caller says which record is missing)."""
    try:
        with open(path) as f:
            return json.loads(f.read())
    except (OSError, ValueError):
        return None


def read_jsonl(path):
    try:
        with open(path) as f:
            return [json.loads(x) for x in f.read().splitlines() if x.strip()]
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- 2: the names

def batch_of(run):
    """2-1's <B>: the batch of q, x1, big2 and big4; b-bar_int for bbar; the first batch 1/4x for adapt, ramp and
    replay (replay's first point is A's first batch)."""
    cond = run["cond"]
    if cond in F.STAGE2_BATCH:
        return run["batch_tokens"]
    if cond == "bbar":
        return F.bbar_int(run["tokens"], run["steps"])
    return S3.B_MIN


def names(run, rerun, job_id=None):
    """2-2: unit, job_name, run_stem and run_id (None without job_id) of a job file's run; spec 16-4 uses it too."""
    cond, level, seed, k = run["cond"], run["level"], run["seed"], run["start_shard"]
    unit = f"{cond}-mu{level}-s{seed}" + (f"-k{k}" if k else "") + (f"-r{rerun}" if rerun >= 1 else "")
    stem = f"{GROUP}_{cond}_mu{level}_s{seed}" + (f"_k{k}" if k else "") + f"_B{batch_of(run)}"
    if cond != "adapt":  # S_A is A's result, unknown when it starts
        stem += f"_K{run['steps']}"
    return dict(unit=unit, job_name=JOB_PREFIX + unit, run_stem=stem,
                run_id=None if job_id is None else f"{stem}_j{job_id}")


def role_of(run):
    return f"step8_figc_{run['cond']}" + ("_shift" if run["start_shard"] else "")


# ----------------------------------------------------------------------------- 5-1: N and the partner

def short_check_rule(run):
    """(N, partner) of 5-1. The shifted-order set has eval_off: the unchanged copy cannot read from shard k."""
    cond = run["cond"]
    if run["start_shard"] != 0:
        return SHORT_N, "eval_off"
    if cond in ("bbar", "replay"):
        return SHORT_N, "eval_off"
    if cond in STAGE2_NO_ADDED:
        return SHORT_N_FIXED, "plain"
    return SHORT_N, "plain"


# ----------------------------------------------------------------------------- 6: the time

def t_step(b):
    """t(b) of S3.T_STEP (job 50010779) as fractions: a point's value, between two points the straight line."""
    points = sorted((B, Fraction(repr(t))) for B, t in S3.T_STEP.items())
    if not points[0][0] <= b <= points[-1][0]:
        raise ValueError(f"the batch {b} is outside the table {points[0][0]}..{points[-1][0]}")
    for (b0, t0), (b1, t1) in zip(points, points[1:]):
        if b0 <= b <= b1:
            return t0 + (t1 - t0) * Fraction(b - b0, b1 - b0)


def stage2_added_evals(B, S_A):
    """The multiples s of 125 with 0 < s < S_A that are not the copy's own eval points {0, S_A} and
    {ceil(m 65,536,000 / B) < S_A}: the points the launcher adds (E5; the tests compare them with
    track3_sweep_common.eval_steps, which this tool does not import)."""
    own, m = {0, S_A}, 1
    while True:
        s = -(-m * EVAL_TOKENS // B)
        if s >= S_A:
            break
        own.add(s)
        m += 1
    return [s for s in range(F.EVAL_EVERY, S_A, F.EVAL_EVERY) if s not in own]


def added_evals(run):
    """6's n: an upper bound for adapt (S_A <= T / 131,072), the multiples of 125 below S_A for the other stage-3
    conds, the launcher's own count for stage 2."""
    cond, T, S = run["cond"], run["tokens"], run["steps"]
    if cond == "adapt":
        return (T // S3.B_MIN - 1) // F.EVAL_EVERY
    if cond in F.STAGE3_CONDS:
        return (S - 1) // F.EVAL_EVERY
    return len(stage2_added_evals(run["batch_tokens"], S))


def first_batch(run):
    """6's b_0: the batch of the short check's first steps."""
    cond = run["cond"]
    if cond in F.STAGE2_BATCH:
        return run["batch_tokens"]
    if cond == "bbar":
        b = F.bbar(run["tokens"], run["steps"])
        return b.b_hi if b.n_hi > 0 else b.b_lo
    return S3.B_MIN


def times(run, N):
    """6: e_run_s, cap_run_s, e_chk_s, cap_chk_s and limit_s in whole seconds, computed with fractions."""
    cond, T, S = run["cond"], run["tokens"], run["steps"]
    n = added_evals(run)
    if cond == "adapt":
        e_run = T * TOKEN_SECONDS * MARGIN * PROBE_FACTOR + START_S + EVAL_S * n
    elif cond in F.STAGE3_CONDS:
        e_run = T * TOKEN_SECONDS * MARGIN + START_S + EVAL_S * n
    else:
        e_run = S * t_step(run["batch_tokens"]) * MARGIN + START_S + EVAL_S * n
    cap_run = math.ceil(CAP_MULT * e_run + CAP_ADD)
    e_chk = CHK_RUNS * (CHK_START_S + N * t_step(first_batch(run)) * CHK_DET)
    cap_chk = math.ceil(CAP_MULT * e_chk)
    limit = math.ceil(Fraction(cap_run + cap_chk, TIME_UNIT)) * TIME_UNIT
    return dict(e_run_s=math.ceil(e_run), cap_run_s=cap_run, e_chk_s=math.ceil(e_chk), cap_chk_s=cap_chk,
                limit_s=limit)


# ----------------------------------------------------------------------------- 3, 7-2: the job file

class Job:
    """A job file that passed sec. 3: its object, the run as F.load_run read it, the names and the rules' values."""

    def __init__(self, path, sha256, data, loaded):
        self.path, self.sha256, self.data, self.loaded = path, sha256, data, loaded
        self.run, self.rerun = data["run"], data["rerun"]
        self.names = names(self.run, self.rerun)
        self.N, self.partner = data["short_check"]["steps"], data["short_check"]["partner"]
        self.time = data["time"]
        self.stage = loaded.stage


def _fields(d, want, what):
    _need(isinstance(d, dict), what, "must be an object")
    missing, extra = sorted(set(want) - set(d)), sorted(set(d) - set(want))
    _need(not missing, what, f"fields missing: {', '.join(missing)}")
    _need(not extra, what, f"unknown fields: {', '.join(extra)}")


def load_job_run(run):
    """7-2: the run copied with a temporary folder as run_dir, written to a temporary file and read by F.load_run
    (purpose production, check null and run_id null kept); both removed after."""
    with tempfile.TemporaryDirectory(prefix="figc_job_check_") as tmp:
        run_dir = Path(tmp) / "run_dir"
        run_dir.mkdir()
        path = Path(tmp) / "run.json"
        path.write_text(F.dumps_guarded(dict(run, run_dir=str(run_dir))) + "\n")
        try:
            return F.load_run(path)
        except F.RunFileError as e:
            raise Rule(f"run: {e}") from None


def check_job(d):
    """The rules of sec. 3 on the object d, the SHA-256 and the commit aside: the F.Run of its run."""
    _fields(d, JOB_FIELDS, "job file")
    _need(d["schema"] == JOB_SCHEMA, "schema", f"must be {JOB_SCHEMA!r}")
    rerun = d["rerun"]
    _need(_is_int(rerun) and rerun >= 0, "rerun", "must be an integer of at least 0")
    if rerun == 0:
        _need(d["retry_of"] is None, "retry_of", "must be null with rerun 0")
        _need(d["retry_reason"] is None, "retry_reason", "must be null with rerun 0")
    else:
        _need(isinstance(d["retry_of"], str) and RETRY_OF.fullmatch(d["retry_of"]) is not None, "retry_of",
              f"must be a run_id ({GROUP}_..._j<digits>) with rerun {rerun}")
        _need(d["retry_reason"] in RETRY_REASONS, "retry_reason",
              f"must be {' or '.join(RETRY_REASONS)} with rerun {rerun}")
    run = d["run"]
    _need(isinstance(run, dict), "run", "must be an object")
    _need(run.get("purpose") == "production", "run.purpose", "must be production")
    _need("check" in run and run["check"] is None, "run.check", "must be null")
    _need("run_id" in run and run["run_id"] is None, "run.run_id", "must be null (the job fills it)")
    _need("run_dir" in run and run["run_dir"] is None, "run.run_dir", "must be null (the job fills it)")
    loaded = load_job_run(run)
    want = names(run, rerun)["unit"]
    _need(d["unit"] == want, "unit", f"must be {want} (names of the run and rerun)")
    _fields(d["short_check"], SHORT_FIELDS, "short_check")
    N, partner = short_check_rule(run)
    sc = d["short_check"]
    _need(_is_int(sc["steps"]) and sc["steps"] == N, "short_check.steps", f"must be {N} (5-1)")
    _need(isinstance(sc["partner"], str) and sc["partner"] == partner, "short_check.partner",
          f"must be {partner} (5-1)")
    _fields(d["time"], TIME_FIELDS, "time")
    _need(all(_is_int(d["time"][k]) for k in TIME_FIELDS), "time", "every value must be an integer")
    got = times(run, N)
    bad = [k for k in TIME_FIELDS if d["time"][k] != got[k]]
    _need(not bad, "time", "differs from sec. 6's formula in " + ", ".join(f"{k} (sec. 6: {got[k]})" for k in bad))
    sub = d["submission"]
    _need(isinstance(sub, dict), "submission", "must be an object")
    _need(isinstance(sub.get("commit"), str) and COMMIT.fullmatch(sub["commit"]) is not None, "submission.commit",
          "must be 40 lower-case hexadecimal digits")
    try:
        F.dumps_guarded(sub)
    except (F.LossKeyError, F.ClosedKeyError):
        raise Rule("submission: holds a key that a file that may be opened must not hold") from None
    except (TypeError, ValueError):
        raise Rule("submission: is not JSON") from None
    return loaded


def load_job(path, sha256=None, commit=None):
    """The job file at path by every rule of sec. 3, the SHA-256 of the bytes read first."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError:
        raise Rule(f"job file {path}: cannot be read") from None
    sha = hashlib.sha256(raw).hexdigest()
    if sha256 is not None:
        _need(sha == sha256, "job file", f"its SHA-256 is {sha}, not {sha256}")
    try:
        d = json.loads(raw)
    except ValueError:
        raise Rule("job file: not JSON") from None
    loaded = check_job(d)
    if commit is not None:
        _need(d["submission"]["commit"] == commit, "submission.commit", f"is {d['submission']['commit']}, not {commit}")
    return Job(str(Path(os.path.abspath(path))), sha, d, loaded)


def cmd_job_check(a):
    job = load_job(a.job_file, a.sha256, a.commit)
    if a.job_name is not None:
        _need(a.job_name == job.names["job_name"], "job name", f"is {a.job_name}, not {job.names['job_name']}")
    if a.limit_s is not None:
        _need(a.limit_s == job.time["limit_s"], "time limit",
              f"Slurm's is {a.limit_s} s, the job file's limit_s {job.time['limit_s']} s")
    t = job.time
    say(f"job-check unit {job.names['unit']} job_name {job.names['job_name']} run_stem {job.names['run_stem']} "
        f"N {job.N} partner {job.partner} " + " ".join(f"{k} {t[k]}" for k in TIME_FIELDS))
    return 0


# ----------------------------------------------------------------------------- 4, 7-3: make-runs

def job_dir_of(path, job, job_id):
    jd = Path(os.path.abspath(path))
    _need(DIGITS.fullmatch(str(job_id)) is not None, "--job-id", "must be digits")
    _need(jd.is_dir(), "--job-dir", f"{jd} is not an existing folder")
    want = f"{job.names['job_name']}_j{job_id}"
    _need(jd.name == want, "--job-dir", f"its name is {jd.name}, not {want}")
    return jd


def check_run_file(d, run_dir, N):
    """The short check's launcher side (4-2): the run with purpose check and the check object of the spec."""
    return dict(d, purpose="check", run_id=None, run_dir=str(run_dir),
                check=dict(stop_at=N, state_hash=True, save_at=[], patches_off=[], deterministic=True))


def plain_env(check_d, partner_dir):
    """4-3: copy_env of the check run with run_dir <job dir>/check_partner, read through F.load_run from a temporary
    file (so that SWEEP_OUT and the two caches lie under check_partner, as plain's check_env_field asks)."""
    with tempfile.TemporaryDirectory(prefix="figc_partner_env_") as tmp:
        path = Path(tmp) / "check_partner_run.json"
        path.write_text(F.dumps_guarded(dict(check_d, run_dir=str(partner_dir))) + "\n")
        try:
            return F.copy_env(F.load_run(path))
        except F.RunFileError as e:
            raise Rule(f"check_partner: {e}") from None


def cmd_make_runs(a):
    job = load_job(a.job_file)
    jd = job_dir_of(a.job_dir, job, a.job_id)
    data = os.path.abspath(a.data)
    _need(os.path.isdir(data), "--data", f"{data} is not a folder")
    targets = [jd / n for n in (RUN_FILE, LAUNCH_FILE_JSON, PARTNER_FILE_JSON, RUN_DIR, LAUNCH_DIR, PARTNER_DIR)]
    there = [str(p) for p in targets if os.path.lexists(p)]
    _need(not there, "--job-dir", f"holds {', '.join(there)} already; nothing is made")
    for name in (RUN_DIR, LAUNCH_DIR, PARTNER_DIR):
        (jd / name / "data").mkdir(parents=True)
        os.symlink(data, jd / name / "data" / "fineweb10B")
    run = job.run
    rid = names(run, job.rerun, a.job_id)["run_id"]
    write_new(jd / RUN_FILE, dict(run, run_id=rid, run_dir=str(jd / RUN_DIR)))
    check_d = check_run_file(run, jd / LAUNCH_DIR, job.N)
    write_new(jd / LAUNCH_FILE_JSON, check_d)
    if job.partner == "plain":
        partner = dict(schema=P.PLAIN_SCHEMA, stage=job.stage, env=plain_env(check_d, jd / PARTNER_DIR),
                       seed=run["seed"], run_dir=str(jd / PARTNER_DIR), stop_at=job.N, state_hash=True, save_at=[],
                       deterministic=True,
                       made_from=dict(run_file=str(jd / LAUNCH_FILE_JSON),
                                      sha256=F.sha256_file(jd / LAUNCH_FILE_JSON)))
    else:
        partner = dict(check_d, run_dir=str(jd / PARTNER_DIR), check=dict(check_d["check"], patches_off=["eval"]))
    write_new(jd / PARTNER_FILE_JSON, partner)
    try:
        F.load_run(jd / RUN_FILE)
        F.load_run(jd / LAUNCH_FILE_JSON)
        if job.partner == "plain":
            P.load_plain(jd / PARTNER_FILE_JSON)
        else:
            F.load_run(jd / PARTNER_FILE_JSON)
    except (F.RunFileError, P.PlainFileError) as e:
        raise Rule(f"a run file made is refused by its loader: {e}") from None
    for name in (RUN_FILE, LAUNCH_FILE_JSON, PARTNER_FILE_JSON):
        say(f"make-runs {name} {jd / name} sha256 {F.sha256_file(jd / name)}")
    say(f"make-runs short check N {job.N} partner {job.partner}")
    return 0


# ----------------------------------------------------------------------------- 7-4, 8: run-start

def code_sha256():
    out = {}
    for name, rel in CODE_FILES.items():
        try:
            out[name] = F.sha256_file(REPO / rel)
        except OSError:
            raise Rule(f"code file {rel} cannot be read") from None
    return out


def code_digest(code):
    """E6: the SHA-256 of the lines "<name> <SHA-256>" of code_sha256 in the order of the names, joined by newlines."""
    return sha256_text("\n".join(f"{name} {code[name]}" for name in sorted(code)))


def ledger_path(ledger_dir, run_id):
    _need(isinstance(run_id, str) and RUN_ID.fullmatch(run_id) is not None, "--run-id",
          f"{run_id!r} is not a Figure C run_id")
    return Path(ledger_dir) / f"{run_id}.json"


def read_ledger(ledger_dir, run_id):
    path = ledger_path(ledger_dir, run_id)
    rec = read_json(path)
    _need(isinstance(rec, dict), "ledger", f"{path} is missing or not JSON")
    _need((rec.get("experiment"), rec.get("todo"), rec.get("stage")) == (EXPERIMENT, TODO, STAGE)
          and rec.get("run_id") == run_id, "ledger", f"{path} is not a Figure C ledger of {run_id}")
    return rec, path


def file_entry(path):
    _need(os.path.isfile(path), "job dir", f"{path} is missing")
    return str(path), F.sha256_file(path)


def cmd_run_start(a):
    job = load_job(a.job_file)
    jd = job_dir_of(a.job_dir, job, a.job_id)
    run = job.run
    nm = names(run, job.rerun, a.job_id)
    rid = nm["run_id"]
    _need(os.path.isdir(a.ledger_dir), "--ledger-dir", f"{a.ledger_dir} is not a folder")
    lpath = ledger_path(a.ledger_dir, rid)
    _need(not os.path.lexists(lpath), "ledger", f"{lpath} exists; nothing is written")
    cpath = Path(a.closed_dir) / f"{rid}.json"
    _need(not os.path.lexists(cpath), "closed record", f"{cpath} exists; nothing is written")
    seed = run["seed"]
    _need(seed in SEED_ROLES, "run.seed", f"{seed} is none of {', '.join(map(str, SEED_ROLES))} (E8)")
    try:
        versions = json.loads(a.versions)
    except ValueError:
        raise Rule("--versions: not JSON") from None
    _need(isinstance(versions, dict), "--versions", "must be a JSON object")
    _need(DIGITS.fullmatch(a.job_start_epoch) is not None, "--job-start-epoch", "must be whole seconds")
    try:
        manifest_sha, pip_sha = F.sha256_file(a.manifest), F.sha256_file(a.pip_freeze)
    except OSError:
        raise Rule("--manifest or --pip-freeze cannot be read") from None
    run_file, run_sha = file_entry(jd / RUN_FILE)
    launch_file, launch_sha = file_entry(jd / LAUNCH_FILE_JSON)
    partner_file, partner_sha = file_entry(jd / PARTNER_FILE_JSON)
    code = code_sha256()
    digest = code_digest(code)
    B, T, S, role = batch_of(run), run["tokens"], run["steps"], role_of(run)
    stage3 = job.stage == 3
    t = job.time
    rec = dict(
        # protocol sec. 13.2 (track3_ledger.REQUIRED_AT_START)
        run_id=rid, protocol_revision=job.data["submission"]["commit"], role=role, method=METHOD,
        horizon_ot=f"figc_T{T}" if stage3 else f"figc_K{S}", global_sequences=B // 1024, tokens_per_update=B,
        seed_role=SEED_ROLES[seed], seed=seed, model_parameters=SL.MODEL_PARAMETERS,
        planned_tokens=T if stage3 else S * B, gpu_model=a.gpu, gpu_count=1,
        estimated_gpu_hours=round((t["e_chk_s"] + t["e_run_s"]) / 3600, 3),
        hard_gpu_hour_cap=round(t["limit_s"] / 3600, 3), data_manifest_hash=manifest_sha,
        optimizer_config_hash=digest, lr_schedule_hash=digest, experiment=EXPERIMENT,
        # what the run is
        todo=TODO, stage=STAGE, cond=run["cond"], level=run["level"], mult=run["mult"],
        start_shard=run["start_shard"], tokens=T, steps=S, batch_tokens=run["batch_tokens"],
        bbar=F.bbar_values(T, S) if run["cond"] in ("bbar", "replay") else None,
        plan_path=run["plan_path"], plan_key=run["plan_key"], unit=nm["unit"], job_name=nm["job_name"],
        job_id=str(a.job_id), wandb_group=GROUP, wandb_run_name=rid, job_type=role, wandb_status=WANDB_STATUS,
        # the files
        job_file=job.path, job_file_sha256=job.sha256, submission=job.data["submission"], rerun=job.rerun,
        retry_of=job.data["retry_of"], retry_reason=job.data["retry_reason"], run_file=run_file,
        run_file_sha256=run_sha, check_launch_file=launch_file, check_launch_sha256=launch_sha,
        check_partner_file=partner_file, check_partner_sha256=partner_sha, job_dir=str(jd),
        # the time
        time=t, job_start_epoch=int(a.job_start_epoch), remaining_before_production_s=None,
        start_time=now_text(), end_time=None, production_start_epoch=None, production_seconds=None,
        # what the job ran on
        host=a.host, gpu_driver=a.gpu_driver, gpu_memory_total=a.gpu_memory_total, software=versions,
        pip_freeze_path=os.path.abspath(a.pip_freeze), pip_freeze_sha256=pip_sha,
        data_manifest_path=os.path.abspath(a.manifest), code_sha256=code,
        # the short check (5) and the state (8-3)
        short_check_plan=dict(steps=job.N, partner=job.partner), short_check=None, status="running",
        phase="short_check", failure_reason=None, failure_class=None, invalid=False, invalid_reason=None, marks=[],
        # the production's result, written by run-finish
        launch_status=None, launch_exit_code=None, stop_step=None, nonfinite_step=None, mismatch=None,
        copy_exit=None, error=None, torchrun_exit=None, init_weights_sha256=None, n_evals=None, steps_done=None,
        steps_minus_target=None, tokens_read=None, copy_open=None, closed_path=None, closed_written=False)
    try:
        TL.check_required(rec)
    except TL.LedgerError as e:
        raise Rule(str(e)) from None
    write_new(lpath, rec)
    say(f"ledger {rid} status running phase short_check ({lpath})")
    return 0


# ----------------------------------------------------------------------------- 5-3, 7-5: check-compare

def _side(run_dir, record_name, exit_code, N, with_evals, name, errors):
    """One run of the short check from its open records: what short_check.json keeps, and the reasons (into
    errors) why it did not end as planned."""
    rec = read_json(Path(run_dir) / record_name)
    side = dict(status=None, stop_step=None, torchrun_exit=exit_code, state_sha256=None, init_weights_sha256=None,
                eval_steps=None, start_time=None, end_time=None)
    if exit_code is not None and exit_code != 0:
        errors.append(f"{name} torchrun exit {exit_code}")
    if not isinstance(rec, dict):
        errors.append(f"{name} has no {record_name}")
        return side
    state = rec.get("state_sha256")
    side.update(status=rec.get("status"), stop_step=rec.get("stop_step"),
                state_sha256=state.get("all") if isinstance(state, dict) else None,
                init_weights_sha256=rec.get("init_weights_sha256"), start_time=rec.get("start_time"),
                end_time=rec.get("end_time"))
    if side["status"] != "stopped_at":
        errors.append(f"{name} status {side['status']}, not stopped_at")
    if side["stop_step"] != N:
        errors.append(f"{name} stopped at step {side['stop_step']}, not {N}")
    if not isinstance(side["state_sha256"], str):
        errors.append(f"{name} has no state_sha256")
    if with_evals:
        ev = read_json(Path(run_dir) / EVALS_RECORD)
        steps = ev.get("eval_steps") if isinstance(ev, dict) else None
        if not isinstance(steps, list) or not all(_is_int(s) for s in steps):
            errors.append(f"{name} has no {EVALS_RECORD}")
        else:
            side["eval_steps"] = sorted(s for s in steps if s < N)
    return side


def _read_at(rows, step):
    hits = [r.get("read") for r in rows if isinstance(r, dict) and r.get("step") == step]
    return hits[0] if len(hits) == 1 and _is_int(hits[0]) else None


def short_check(jd, plan, cond, launch_exit, partner_exit):
    """5-3 on the open records of <job dir>: the content of short_check.json and the exit code."""
    N, partner = plan["steps"], plan["partner"]
    errors, mismatch = [], []
    L = _side(jd / LAUNCH_DIR, LAUNCH_RECORD, launch_exit, N, True, LAUNCH_DIR, errors)
    if partner_exit is None:
        errors.append("check_partner was not run")
        Pt = dict(status=None, stop_step=None, torchrun_exit=None, state_sha256=None, init_weights_sha256=None,
                  eval_steps=None, start_time=None, end_time=None)
    else:
        record = PLAIN_RECORD if partner == "plain" else LAUNCH_RECORD
        Pt = _side(jd / PARTNER_DIR, record, partner_exit, N, partner == "eval_off", PARTNER_DIR, errors)
    added = read_124 = read_125 = None
    if N == SHORT_N:
        if partner == "eval_off":
            added = None if Pt["eval_steps"] is None else F.EVAL_EVERY not in Pt["eval_steps"]
        elif cond in F.STAGE3_CONDS:
            rows = read_jsonl(jd / LAUNCH_DIR / "sweep" / S3.STEPS_FILE)
            read_124, read_125 = (None, None) if rows is None else (_read_at(rows, 124), _read_at(rows, 125))
            if read_124 is None or read_125 is None:
                errors.append(f"check_launch {S3.STEPS_FILE} has no row of step 124 or 125")
            else:  # TokenPoints.due: an own point at 125 only if read crossed a multiple of 65,536,000 there
                added = read_125 // EVAL_TOKENS == read_124 // EVAL_TOKENS
        else:  # q: its own points are the steps 500, 1,000, ...
            added = True
    if not errors:
        if L["state_sha256"] != Pt["state_sha256"]:
            mismatch.append("1 state_sha256.all differs")
        if partner == "eval_off" and L["init_weights_sha256"] != Pt["init_weights_sha256"]:
            mismatch.append("2 init_weights_sha256 differs")
        if N == SHORT_N and F.EVAL_EVERY not in L["eval_steps"]:
            mismatch.append("3 check_launch has no eval at step 125")
        if partner == "eval_off" and not set(Pt["eval_steps"]) <= set(L["eval_steps"]):
            mismatch.append("4 an eval step of check_partner below N is not one of check_launch's")
    if errors:
        verdict, code, reasons = "short_check_error", 2, errors
    elif mismatch:
        verdict, code, reasons = "short_check_mismatch", 1, mismatch
    else:
        verdict, code, reasons = "pass", 0, []
    body = dict(schema=SHORT_SCHEMA, verdict=verdict, reasons=reasons, steps=N, partner=partner,
                runs={LAUNCH_DIR: L, PARTNER_DIR: Pt}, added_eval_125=added, read_124=read_124, read_125=read_125)
    return body, code


def cmd_check_compare(a):
    rec, lpath = read_ledger(a.ledger_dir, a.run_id)
    _need(rec.get("status") == "running" and rec.get("phase") == "short_check", "ledger",
          f"status {rec.get('status')} phase {rec.get('phase')}, not running short_check")
    _need(rec.get("short_check") is None, "ledger", "has a short check already")
    jd = Path(os.path.abspath(a.job_dir))
    _need(str(jd) == rec.get("job_dir"), "--job-dir", f"is not the ledger's job dir {rec.get('job_dir')}")
    out = jd / SHORT_CHECK_FILE
    _need(not os.path.lexists(out), "short check", f"{out} exists; nothing is written")
    body, code = short_check(jd, rec["short_check_plan"], rec["cond"], a.launch_exit, a.partner_exit)
    body = dict(body, run_id=a.run_id)
    write_new(out, body)
    rec["short_check"] = body
    replace_guarded(lpath, rec)
    say(f"short check {body['verdict']} N {body['steps']} partner {body['partner']} reasons "
        f"{'; '.join(body['reasons']) or 'none'}")
    return code


# ----------------------------------------------------------------------------- 7-6: run-phase

def cmd_run_phase(a):
    rec, lpath = read_ledger(a.ledger_dir, a.run_id)
    _need(rec.get("status") == "running" and rec.get("phase") == "short_check", "ledger",
          f"status {rec.get('status')} phase {rec.get('phase')}, not running short_check")
    sc = rec.get("short_check")
    _need(isinstance(sc, dict) and sc.get("verdict") == "pass", "ledger",
          "the short check has not passed; the production does not start (todo14.md sec. 11)")
    rec.update(phase=a.phase, remaining_before_production_s=a.remaining_s, production_start_epoch=int(time.time()))
    replace_guarded(lpath, rec)
    say(f"ledger {a.run_id} phase {a.phase} remaining {a.remaining_s} s")
    return 0


# ----------------------------------------------------------------------------- 7-7, 8-3, 9: run-finish

def stage3_steps(rows):
    """steps_done of a stage-3 copy (the rows of s3_steps.jsonl) and whether the rows are the steps 0 .. n - 1."""
    if rows is None:
        return None, False
    ok = all(isinstance(r, dict) and r.get("step") == i for i, r in enumerate(rows))
    return len(rows), ok


def copy_open(stage, run_dir):
    """9-3: the copy's open fields for the ledger; final_val_loss is left out and val_loss_all_finite renamed, and
    stage 3's row_1x is copied without ROW_1X_DROPPED (revision 3)."""
    sweep = Path(run_dir) / "sweep"

    def pick(d, keys):
        if not isinstance(d, dict):
            return None
        out = {k: d[k] for k in keys if k in d and k != "final_val_loss" and k != FINITE_KEY}
        if FINITE_KEY in d and FINITE_KEY in keys:
            out[FINITE_AS] = d[FINITE_KEY]
        return out

    if stage == 3:
        out = {name: pick(read_json(sweep / fname), S3.OPEN_KEYS_S3) for name, fname in S3_COPY_FILES}
        hp = out["hparams"]
        if isinstance(hp, dict) and isinstance(hp.get("row_1x"), dict):
            hp["row_1x"] = {k: v for k, v in hp["row_1x"].items() if k not in ROW_1X_DROPPED}
        return out
    return pick(read_json(sweep / "summary.json"), S2_OPEN + (FINITE_KEY,))


def is_open(rel):
    """Whether a file of the job dir (its path relative to the job dir) is one of 9-2's files that may be opened."""
    parts = rel.parts
    if len(parts) == 1:
        return parts[0] in OPEN_TOP
    if parts[0] not in (RUN_DIR, LAUNCH_DIR, PARTNER_DIR):
        return False
    return (len(parts) == 2 and parts[1] in OPEN_IN_RUN_DIR) or parts[1:] == ("sweep", S3.STEPS_FILE)


def closed_files(jd):
    """9-1: the closed files of 9-2 that exist, with their SHA-256: every regular file of the job dir that is not
    open, in the three run dirs and outside them. Links are not followed (data/fineweb10B is the data's)."""
    jd = Path(jd)
    out = []
    for base, dirs, files in os.walk(jd):
        dirs.sort()
        for n in sorted(files):
            p = Path(base) / n
            if p.is_symlink() or not p.is_file() or is_open(p.relative_to(jd)):
                continue
            out.append(dict(path=str(p), sha256=F.sha256_file(p)))
    return out


def _write_closed_record(closed_dir, run_id, final_val_loss, files):
    """9-1: <closed dir>/<run_id>.json, mode 600 in a folder of mode 700, a new file only. The one place of this tool
    that writes a key holding "loss" (F.dumps_closed refuses such a key by design); nothing of it is printed."""
    d = Path(closed_dir)
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)  # a umask may have taken bits, or the folder may be older
    path = d / f"{run_id}.json"
    text = json.dumps(dict(schema=CLOSED_RECORD_SCHEMA, run_id=run_id, final_val_loss=final_val_loss, files=files),
                      indent=1) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    return path


def production_result(rec, run_dir, torchrun_exit):
    """The production run's fields of 8-2 from its open records (and the copy's summary.json for steps_done of stage
    2, read by this tool only), and the values the status of 8-3 needs."""
    stage3 = rec["cond"] in F.STAGE3_CONDS
    launch = read_json(Path(run_dir) / LAUNCH_RECORD)
    evals = read_json(Path(run_dir) / EVALS_RECORD)
    summary = read_json(Path(run_dir) / "sweep" / "summary.json")
    summary = summary if isinstance(summary, dict) else None
    launch = launch if isinstance(launch, dict) else None
    rows_ok = True
    if stage3:
        rows = read_jsonl(Path(run_dir) / "sweep" / S3.STEPS_FILE)
        steps_done, rows_ok = stage3_steps(rows)
        if not rows_ok:
            steps_done = None
        last = rows[-1] if rows_ok and rows else {}
        tokens = last["read"] + last["B_actual"] if _is_int(last.get("read")) and _is_int(last.get("B_actual")) \
            else None
    else:
        last = summary.get("last_eval_step") if summary and summary.get("finished") is True else None
        steps_done = last if _is_int(last) else None
        tokens = None if steps_done is None else steps_done * rec["batch_tokens"]
    get = (lambda k: launch.get(k)) if launch else (lambda k: None)
    fields = dict(launch_status=get("status"), launch_exit_code=get("exit_code"), stop_step=get("stop_step"),
                  nonfinite_step=get("nonfinite_step"), mismatch=get("mismatch"), copy_exit=get("copy_exit"),
                  error=get("error"), torchrun_exit=torchrun_exit, init_weights_sha256=get("init_weights_sha256"),
                  n_evals=evals.get("n") if isinstance(evals, dict) else None, steps_done=steps_done,
                  tokens_read=tokens, copy_open=copy_open(3 if stage3 else 2, run_dir))
    if rec["cond"] == "ramp" and steps_done is not None:
        fields["steps_minus_target"] = steps_done - rec["steps"]  # revision 1: shown, not a failure
    return fields, launch, summary, rows_ok


def judge(rec, fields, launch, summary, rows_ok, torchrun_exit):
    """8-3 for a production that ended: (status, failure_reason), from the open records and the exit codes only."""
    if launch is None:
        return "failed", "refused" if torchrun_exit == 2 else "no_record"
    st = launch.get("status")
    if st == "nonfinite":
        return "diverged", None
    if st in LAUNCH_STATUSES_FAILED:
        return "failed", st
    if st != "finished":  # "running": the launcher's end was never written
        return "failed", "no_record"
    done = fields["steps_done"]
    if rec["cond"] in ("adapt", "ramp"):  # the copy decides their step count (revision 1)
        train_steps = summary.get("train_steps") if summary else None
        if not rows_ok or done is None or not _is_int(train_steps) or done != train_steps:
            return "failed", "record_mismatch"
    elif not rows_ok:
        return "failed", "record_mismatch"
    elif rec["cond"] in F.STAGE2_BATCH and done is None:  # the copy's summary.json missing or not finished (sec. 14)
        return "failed", "record_mismatch"
    elif done != rec["steps"]:  # a step count that is known and is not S_A
        return "failed", "steps_differ"
    if launch.get("exit_code") != 0 or torchrun_exit != 0 or not (summary and summary.get("finished") is True):
        return "failed", "record_mismatch"  # finished by the launcher's record, not by the others
    return "complete", None


def job_in_queue(job_id):
    """Whether squeue -h -j <id> lists the job (any line). Slurm answers "Invalid job id" (exit 1) for a job it no
    longer holds, which counts as not listed; any other failure cannot tell, and nothing is changed (E11)."""
    try:
        res = subprocess.run(["squeue", "-h", "-j", str(job_id)], capture_output=True, text=True)
    except OSError as e:
        raise Rule(f"squeue cannot be run ({type(e).__name__})") from None
    if res.returncode != 0:
        if "invalid job id" in res.stderr.lower():
            return False
        raise Rule(f"squeue -h -j {job_id} failed (exit {res.returncode}); whether the job is queued cannot be told")
    return res.stdout.strip() != ""


def production_finish(rec, jd, closed_dir, run_id, torchrun_exit, status=None, reason=None):
    """8-3 and 9-1 for a run whose production started: (status, failure_reason, the production's fields, what the
    closed record holds). A status given (--usr1, --reason) is kept; otherwise judge decides it."""
    fields, launch, summary, rows_ok = production_result(rec, jd / RUN_DIR, torchrun_exit)
    if status is None:
        status, reason = judge(rec, fields, launch, summary, rows_ok, torchrun_exit)
    cpath = Path(closed_dir) / f"{run_id}.json"
    _need(not os.path.lexists(cpath), "closed record", f"{cpath} exists; nothing is written")
    fields.update(closed_path=str(cpath), closed_written=True)
    return status, reason, fields, (summary.get("final_val_loss") if summary else None, closed_files(jd))


def write_finish(lpath, rec, closed_dir, run_id, closed):
    """9-3: a copied field with "loss" in a key stops at F.dumps_guarded, before anything is written; then the closed
    record (if the production started) and the ledger."""
    F.dumps_guarded(rec)
    if closed is not None:
        _write_closed_record(closed_dir, run_id, *closed)
    replace_guarded(lpath, rec)


def cmd_run_finish(a):
    _need(a.recover or (a.slurm_log is None and not a.dry_run), "run-finish",
          "--slurm-log and --dry-run go with --recover only")
    rec, lpath = read_ledger(a.ledger_dir, a.run_id)
    _need(rec.get("status") == "running", "ledger", f"status is {rec.get('status')}, not running; nothing is changed")
    if a.recover:
        return run_finish_recover(a, rec, lpath)
    if a.lost:
        _need(not (a.usr1 or a.reason or a.torchrun_exit is not None or a.job_dir or a.closed_dir), "--lost",
              "takes no other option (the job dir is not read)")
        _need(not job_in_queue(rec["job_id"]), "--lost", f"job {rec['job_id']} is in squeue; nothing is changed")
        rec.update(status="failed", failure_reason="lost", end_time=now_text())
        replace_guarded(lpath, rec)
        say(f"ledger {a.run_id} status failed failure_reason lost")
        return 1
    _need(a.job_dir is not None and a.closed_dir is not None, "run-finish", "--job-dir and --closed-dir are needed")
    jd = Path(os.path.abspath(a.job_dir))
    _need(str(jd) == rec.get("job_dir"), "--job-dir", f"is not the ledger's job dir {rec.get('job_dir')}")
    production = rec.get("phase") == "production"
    if a.usr1:
        status, reason = "stopped_cap", "time_limit"
    elif a.reason == "short_check":
        sc = read_json(jd / SHORT_CHECK_FILE)
        verdict = sc.get("verdict") if isinstance(sc, dict) else None
        status = "failed"
        reason = verdict if verdict in ("short_check_mismatch", "short_check_error") else "short_check_error"
    elif a.reason in ("time_left", "job_error"):
        status, reason = "failed", a.reason
    else:
        _need(production, "run-finish", "without --usr1 or --reason the production must have started")
        _need(a.torchrun_exit is not None, "run-finish", "--torchrun-exit is needed after the production")
        status = reason = None
    closed = None
    if production:
        status, reason, fields, closed = production_finish(rec, jd, a.closed_dir, a.run_id, a.torchrun_exit, status,
                                                           reason)
        start = rec.get("production_start_epoch")
        fields["production_seconds"] = None if start is None else int(time.time()) - start
        rec.update(fields)
    elif a.torchrun_exit is not None:
        rec["torchrun_exit"] = a.torchrun_exit
    rec.update(status=status, failure_reason=reason, end_time=now_text())
    write_finish(lpath, rec, a.closed_dir, a.run_id, closed)
    extra = f" nonfinite_step {rec['nonfinite_step']}" if status == "diverged" else ""
    say(f"ledger {a.run_id} status {status} failure_reason {reason or 'none'}{extra}")
    return 0 if status in ("complete", "diverged") else 1


# ----------------------------------------------------------------------------- 7-7 revision 3: run-finish --recover

# Condition 5: the line run-finish wrote before revision 3, word for word, and the job script's lines around it
# (todo14_anvil_run.sbatch: "$(now) stage <name> ...", now being date +%Y-%m-%dT%H:%M:%S%z)
RECOVER_STOPPED = ("figc_ledger: stopped: a key holding 'loss' was about to be written: "
                   "['$.copy_open.hparams.row_1x.ref_val_loss', '$.copy_open.hparams.row_1x.ref_val_loss_alt']")
STOPPED_PREFIX = "figc_ledger: stopped:"
LOG_TIME = "%Y-%m-%dT%H:%M:%S%z"
PRODUCTION_END = re.compile(r"(\S+) stage production end exit (.*)")
FINISH_START = re.compile(r"(\S+) stage run-finish start (.*)")
FINISH_END = re.compile(r"(\S+) stage run-finish end exit (.*)")
ANY_STAGE = re.compile(r"\S+ stage .*")
# Condition 4: End is the machine's local time, without a zone
SACCT_RECOVER = ["sacct", "-X", "-n", "-P", "-j", None, "-o", "JobID,State,ExitCode,End"]
SACCT_END = "%Y-%m-%dT%H:%M:%S"
RECOVER_REASON = ("改め3の前のcopy_openの確かめ（row_1x.ref_val_loss・ref_val_loss_alt）で止まった。"
                  "spec 16-3 改め3、todo14.md 改定2")


def sacct_end(job_id):
    """Condition 4: sacct's one line of the job, State FAILED, ExitCode 1:0 and End a time; (state, exit_code and end
    as sacct wrote them, End as epoch seconds)."""
    argv = [str(job_id) if x is None else x for x in SACCT_RECOVER]
    try:
        res = subprocess.run(argv, capture_output=True, text=True)
    except OSError as e:
        raise Rule(f"sacct cannot be run ({type(e).__name__})") from None
    _need(res.returncode == 0, "sacct", f"-j {job_id} exited {res.returncode}")
    rows = [x.strip() for x in res.stdout.splitlines() if x.strip()]
    _need(len(rows) == 1, "sacct", f"-j {job_id} gave {len(rows)} lines, not 1")
    w = rows[0].split("|")
    _need(len(w) == 4 and w[0] == str(job_id), "sacct", f"its line is not {job_id}|State|ExitCode|End")
    _, state, exit_code, end = w
    _need(state == "FAILED", "sacct", f"State of job {job_id} is {state}, not FAILED")
    _need(exit_code == "1:0", "sacct", f"ExitCode of job {job_id} is {exit_code}, not 1:0")
    try:
        end_epoch = datetime.datetime.strptime(end, SACCT_END).timestamp()
    except ValueError:
        raise Rule(f"sacct: End of job {job_id} is {end!r}, not a time of the form {SACCT_END}") from None
    return dict(state=state, exit_code=exit_code, end=end), end_epoch


def recover_job_name(rec):
    """Condition 5: the job name, by names, of the run and rerun of the job file the ledger names (the file still the
    one whose SHA-256 the ledger holds)."""
    path = rec.get("job_file")
    try:
        raw = Path(path).read_bytes()
    except (OSError, TypeError):
        raise Rule(f"job file {path}: cannot be read") from None
    _need(hashlib.sha256(raw).hexdigest() == rec.get("job_file_sha256"), "job file",
          f"{path}: its SHA-256 is not the ledger's job_file_sha256")
    try:
        d = json.loads(raw)
        return names(d["run"], d["rerun"])["job_name"]
    except (ValueError, KeyError, TypeError):
        raise Rule(f"job file {path}: its run and rerun cannot be read") from None


def slurm_log_lines(path, job_name, job_id):
    """Condition 5: the file named <job name>-<job id>.out holds the four lines once each and in this order, and no
    stage line after the last: (the production end's time as written, as a datetime, the file's SHA-256)."""
    p = Path(path)
    want = f"{job_name}-{job_id}.out"
    _need(p.name == want, "--slurm-log", f"its name is {p.name}, not {want}")
    try:
        raw = p.read_bytes()
    except OSError:
        raise Rule(f"--slurm-log {p} cannot be read") from None
    lines = raw.decode("utf-8", errors="replace").splitlines()

    def once(hit, what):
        found = [i for i, x in enumerate(lines) if hit(x)]
        _need(len(found) == 1, "--slurm-log", f"has {len(found)} lines of {what}, not 1")
        return found[0]

    def timed(pattern, i, tail, what):
        m = pattern.fullmatch(lines[i])
        _need(m[2] == tail, "--slurm-log", f"its {what} line ends with {m[2]!r}, not {tail!r}")
        try:
            return m[1], datetime.datetime.strptime(m[1], LOG_TIME)
        except ValueError:
            raise Rule(f"--slurm-log: the time of its {what} line is not of the form {LOG_TIME}") from None

    i1 = once(PRODUCTION_END.fullmatch, "stage production end")
    i2 = once(FINISH_START.fullmatch, "stage run-finish start")
    i3 = once(lambda x: x.startswith(STOPPED_PREFIX), repr(STOPPED_PREFIX))
    i4 = once(FINISH_END.fullmatch, "stage run-finish end")
    text, end = timed(PRODUCTION_END, i1, "0", "production end")
    timed(FINISH_START, i2, "(--torchrun-exit 0)", "run-finish start")
    _need(lines[i3] == RECOVER_STOPPED, "--slurm-log",
          "its figc_ledger stop is not the one of row_1x's two keys that revision 3 recovers")
    timed(FINISH_END, i4, "1", "run-finish end")
    _need(i1 < i2 < i3 < i4, "--slurm-log",
          "its four lines are not in the order production end, run-finish start, the stop, run-finish end")
    after = sum(1 for x in lines[i4 + 1:] if ANY_STAGE.fullmatch(x))
    _need(after == 0, "--slurm-log", f"has {after} stage lines after run-finish's end")
    return text, end, hashlib.sha256(raw).hexdigest()


def changed_after(jd, end_epoch):
    """Condition 6: the regular files of the job dir, walked as closed_files walks it (links not followed), whose
    modification time is not before sacct's End + 1 s."""
    out = []
    for base, dirs, files in os.walk(jd):
        dirs.sort()
        for n in sorted(files):
            p = Path(base) / n
            if p.is_symlink() or not p.is_file():
                continue
            if not os.lstat(p).st_mtime < end_epoch + 1:
                out.append(str(p))
    return out


def tool_head():
    """Condition 7: the clone this tool runs from is clean (git status --porcelain empty); its HEAD."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        except OSError as e:
            raise Rule(f"git cannot be run ({type(e).__name__})") from None
    st = git("status", "--porcelain")
    _need(st.returncode == 0, "repo", f"git status in {REPO} exited {st.returncode}")
    _need(st.stdout.strip() == "", "repo", f"{REPO} is not clean (git status --porcelain)")
    head = git("rev-parse", "HEAD")
    sha = head.stdout.strip()
    _need(head.returncode == 0 and COMMIT.fullmatch(sha) is not None, "repo", f"the HEAD of {REPO} cannot be read")
    return sha


def run_finish_recover(a, rec, lpath):
    """7-7 --recover (revision 3, todo14.md revision 2): conditions 1 to 7 (status running is checked by the caller),
    then what run-finish --torchrun-exit 0 writes, with the end time from the Slurm log and finish_recovered added.
    --dry-run goes as far as F.dumps_guarded and writes nothing."""
    others = [name for name, given in (("--torchrun-exit", a.torchrun_exit is not None), ("--usr1", a.usr1),
                                       ("--reason", a.reason is not None), ("--lost", a.lost)) if given]
    _need(not others, "--recover", f"goes with none of {', '.join(others)}; nothing is changed")
    _need(a.slurm_log is not None and a.job_dir is not None and a.closed_dir is not None, "--recover",
          "needs --slurm-log, --job-dir and --closed-dir")
    _need(rec.get("phase") == "production", "ledger", f"phase is {rec.get('phase')}, not production")  # 1
    start = rec.get("production_start_epoch")
    _need(_is_int(start), "ledger", "production_start_epoch is not an integer")
    jd = Path(os.path.abspath(a.job_dir))  # 2
    _need(str(jd) == rec.get("job_dir"), "--job-dir", f"is not the ledger's job dir {rec.get('job_dir')}")
    cpath = Path(a.closed_dir) / f"{a.run_id}.json"
    _need(not os.path.lexists(cpath), "closed record", f"{cpath} exists; nothing is written")
    job_id = rec.get("job_id")
    _need(not job_in_queue(job_id), "--recover", f"job {job_id} is in squeue; nothing is changed")  # 3
    sacct, end_epoch = sacct_end(job_id)  # 4
    log_time, end, log_sha = slurm_log_lines(a.slurm_log, recover_job_name(rec), job_id)  # 5
    late = changed_after(jd, end_epoch)  # 6
    if late:
        raise Rule(f"job dir: {len(late)} files changed at or after sacct's End + 1 s, the first {late[0]}")
    commit = tool_head()  # 7
    status, reason, fields, closed = production_finish(rec, jd, a.closed_dir, a.run_id, 0)
    fields["production_seconds"] = int(end.timestamp()) - start
    rec.update(fields)
    rec.update(status=status, failure_reason=reason, end_time=end.isoformat(timespec="seconds"))
    rec["finish_recovered"] = dict(
        commit=commit, time=now_text(), user=getpass.getuser(), host=socket.gethostname(),
        slurm_log=dict(path=os.path.abspath(a.slurm_log), sha256=log_sha), sacct=sacct, production_end=log_time,
        reason=RECOVER_REASON)
    if a.dry_run:
        F.dumps_guarded(rec)
        say(f"run-finish --recover --dry-run: would write ledger {a.run_id} status {status} failure_reason "
            f"{reason or 'none'} closed record files {len(closed[1])}; nothing was written")
        return 0
    write_finish(lpath, rec, a.closed_dir, a.run_id, closed)
    extra = f" nonfinite_step {rec['nonfinite_step']}" if status == "diverged" else ""
    say(f"ledger {a.run_id} status {status} failure_reason {reason or 'none'}{extra} (recovered, spec 16-3 revision 3)")
    return 0 if status in ("complete", "diverged") else 1


# ----------------------------------------------------------------------------- 7-8: run-mark

def cmd_run_mark(a):
    rec, lpath = read_ledger(a.ledger_dir, a.run_id)
    _need(a.failure_class is not None or a.invalid, "run-mark", "give --failure-class or --invalid")
    _need(a.invalid or a.invalid_reason is None, "--invalid-reason", "goes with --invalid")
    mark = dict(time=now_text())
    if a.failure_class is not None:
        _need(rec.get("status") in ("failed", "stopped_cap"), "--failure-class",
              f"is for a failed or stopped_cap ledger, not {rec.get('status')}")
        rec["failure_class"] = mark["failure_class"] = a.failure_class
    if a.invalid:
        _need(isinstance(a.invalid_reason, str) and a.invalid_reason.strip() != "", "--invalid-reason",
              "must say why the run is not counted")
        rec.update(invalid=True, invalid_reason=a.invalid_reason)
        mark.update(invalid=True, invalid_reason=a.invalid_reason)
    rec["marks"] = list(rec.get("marks") or []) + [mark]
    replace_guarded(lpath, rec)
    say(f"ledger {a.run_id} marked " + " ".join(f"{k} {v}" for k, v in mark.items() if k != "time"))
    return 0


# ----------------------------------------------------------------------------- 7-9: status

def slurm_seconds(text):
    """[D-][HH:]MM:SS (squeue, sacct) in seconds, or None (UNLIMITED, INVALID, empty)."""
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)(?:\.\d+)?", (text or "").strip())
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def parse_queue(text):
    """{job id: (name, state, used s, limit s)} of squeue -h -u $USER -o "%i %j %T %M %l", Figure C's jobs only."""
    out = {}
    for line in (text or "").splitlines():
        w = line.split()
        if len(w) == 5 and w[1].startswith(JOB_PREFIX):
            out[w[0]] = dict(name=w[1], state=w[2], used_s=slurm_seconds(w[3]), limit_s=slurm_seconds(w[4]))
    return out


# Without -S, sacct returns only the jobs since midnight; no Figure C job on Anvil is older than this day (revision 2).
# %100 keeps a long job name whole, in case -P cuts it.
SACCT = ["sacct", "-X", "-n", "-P", "-S", "2026-12-06T00:00:00", "-o",
         "JobID,JobName%100,State,ExitCode,Elapsed,Start,End"]


def parse_sacct(text):
    """{job id: row} of SACCT (7-9, revision 2), Figure C's jobs only."""
    out = {}
    for line in (text or "").splitlines():
        w = line.split("|")
        if len(w) == 7 and w[1].startswith(JOB_PREFIX):
            out[w[0]] = dict(name=w[1], state=w[2], exit_code=w[3], elapsed_s=slurm_seconds(w[4]), start=w[5],
                             end=w[6])
    return out


def load_ledgers(ledger_dir):
    """The Figure C ledgers: <L>/exp03-step8-figc_*.json of experiment exp03, todo todo14, stage step8."""
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_json(path)
        _need(isinstance(rec, dict), "ledger", f"{path} is not JSON")
        if (rec.get("experiment"), rec.get("todo"), rec.get("stage")) == (EXPERIMENT, TODO, STAGE):
            out.append(rec)
    return out


def load_job_units(jobs_dir):
    """(units, unreadable): the unit of each job file <JD>/*.json of schema figc-job/1."""
    units, bad = [], []
    for path in sorted(Path(jobs_dir).glob("*.json")):
        d = read_json(path)
        if isinstance(d, dict) and d.get("schema") == JOB_SCHEMA and isinstance(d.get("unit"), str):
            units.append(d["unit"])
        else:
            bad.append(path.name)
    return units, bad


def _dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def status_rows(ledger_dir, jobs_dir, queue_text, sacct_text):
    """7-9 from the ledgers, the job files and the two Slurm outputs given as text (16-4 reads this too); nothing in
    a job dir or the closed records' folder is opened."""
    ledgers = load_ledgers(ledger_dir)
    units, bad = load_job_units(jobs_dir)
    queue, sacct = parse_queue(queue_text), parse_sacct(sacct_text)
    rows = []
    for r in ledgers:
        jid = r.get("job_id")
        q, s = queue.get(jid), sacct.get(jid)
        elapsed = s["elapsed_s"] if s else None
        rows.append(dict(
            unit=r.get("unit"), run_id=r.get("run_id"), cond=r.get("cond"), level=r.get("level"), seed=r.get("seed"),
            start_shard=r.get("start_shard"), job_id=jid, slurm_state=q["state"] if q else s["state"] if s else None,
            status=r.get("status"), phase=r.get("phase"), failure_reason=r.get("failure_reason"),
            failure_class=r.get("failure_class"), invalid=SL.is_invalid(r),
            short_check=_dig(r, "short_check", "verdict"),
            S_A=r.get("steps_done") if r.get("cond") == "adapt" else r.get("steps"),
            bbar_int=_dig(r, "bbar", "bbar_int"),
            t0=_dig(r, "copy_open", "hparams", "t0") if r.get("cond") == "ramp" else None,
            nonfinite_step=r.get("nonfinite_step"), elapsed_s=elapsed,
            gpu_hours=None if elapsed is None else round(elapsed / 3600, 3), retry_of=r.get("retry_of")))
    counts = {k: 0 for k in TL.STATUSES}
    for r in ledgers:
        counts[r.get("status")] = counts.get(r.get("status"), 0) + 1
    used = [v["elapsed_s"] for v in sacct.values() if v["elapsed_s"] is not None]
    limits = [v["limit_s"] for v in queue.values() if v["limit_s"] is not None]
    have = {r.get("unit") for r in ledgers}
    summary = dict(
        runs=len(ledgers), counts=counts, sacct_jobs=len(sacct), gpu_hours=round(sum(used) / 3600, 3),
        queue_jobs=len(queue), queue_time_limit_hours=round(sum(limits) / 3600, 3),
        stale=[r.get("run_id") for r in ledgers if r.get("status") == "running" and r.get("job_id") not in queue],
        submitted_without_ledger=[u for u in units if u not in have], unreadable_job_files=bad)
    return dict(schema=STATUS_SCHEMA, rows=rows, summary=summary)


def _v(x):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return str(x)


def read_command(argv, what):
    try:
        res = subprocess.run(argv, capture_output=True, text=True)
    except OSError as e:
        raise Rule(f"{what} cannot be run ({type(e).__name__})") from None
    _need(res.returncode == 0, what, f"exited {res.returncode}")
    return res.stdout


def read_text_file(path, what):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        raise Rule(f"{what} {path} cannot be read") from None


def cmd_status(a):
    if a.queue_file is not None:
        queue = read_text_file(a.queue_file, "--queue-file")
    else:
        user = os.environ.get("USER")
        _need(bool(user), "USER", "is not set; squeue -u $USER cannot be asked")
        queue = read_command(["squeue", "-h", "-u", user, "-o", "%i %j %T %M %l"], "squeue")
    if a.sacct_file is not None:
        sacct = read_text_file(a.sacct_file, "--sacct-file")
    else:
        sacct = read_command(SACCT, "sacct")
    out = status_rows(a.ledger_dir, a.jobs_dir, queue, sacct)
    for r in out["rows"]:
        say(f"run {_v(r['unit'])} {_v(r['run_id'])} cond {_v(r['cond'])} mu {_v(r['level'])} seed {_v(r['seed'])} "
            f"shift {_v(r['start_shard'])} job {_v(r['job_id'])} slurm {_v(r['slurm_state'])} status {_v(r['status'])} "
            f"phase {_v(r['phase'])} reason {_v(r['failure_reason'])} class {_v(r['failure_class'])} "
            f"invalid {_v(r['invalid'])} short_check {_v(r['short_check'])} S_A {_v(r['S_A'])} "
            f"bbar_int {_v(r['bbar_int'])} t0 {_v(r['t0'])} nonfinite_step {_v(r['nonfinite_step'])} "
            f"elapsed_s {_v(r['elapsed_s'])} gpu_h {_v(r['gpu_hours'])} retry_of {_v(r['retry_of'])}")
    s = out["summary"]
    say(f"summary runs {s['runs']} " + " ".join(f"{k} {n}" for k, n in s["counts"].items()))
    say(f"summary gpu_hours {s['gpu_hours']} (sacct elapsed x 1 GPU, {s['sacct_jobs']} Figure C jobs)")
    say(f"summary queue_time_limit_hours {s['queue_time_limit_hours']} ({s['queue_jobs']} Figure C jobs in squeue)")
    say(f"summary stale {' '.join(s['stale']) or 'none'}")
    say(f"summary submitted_without_ledger {' '.join(s['submitted_without_ledger']) or 'none'}")
    if s["unreadable_job_files"]:
        say(f"summary unreadable_job_files {' '.join(s['unreadable_job_files'])}")
    if a.json is not None:
        write_new(a.json, out)
    return 0


# ----------------------------------------------------------------------------- the command line

def parser():
    p = argparse.ArgumentParser(prog="track3_figc_ledger.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("job-check")
    c.add_argument("--job-file", required=True)
    c.add_argument("--sha256", required=True)
    c.add_argument("--commit", required=True)
    c.add_argument("--job-name")
    c.add_argument("--limit-s", type=int)
    m = sub.add_parser("make-runs")
    for name in ("--job-file", "--job-dir", "--job-id", "--data"):
        m.add_argument(name, required=True)
    s = sub.add_parser("run-start")
    for name in ("--job-file", "--job-dir", "--job-id", "--ledger-dir", "--closed-dir", "--manifest", "--pip-freeze",
                 "--gpu", "--gpu-driver", "--gpu-memory-total", "--versions", "--host", "--job-start-epoch"):
        s.add_argument(name, required=True)
    k = sub.add_parser("check-compare")
    for name in ("--job-dir", "--ledger-dir", "--run-id"):
        k.add_argument(name, required=True)
    k.add_argument("--launch-exit", required=True, type=int)
    k.add_argument("--partner-exit", type=int)
    h = sub.add_parser("run-phase")
    h.add_argument("--ledger-dir", required=True)
    h.add_argument("--run-id", required=True)
    h.add_argument("--phase", required=True, choices=("production",))
    h.add_argument("--remaining-s", required=True, type=int)
    f = sub.add_parser("run-finish")
    f.add_argument("--ledger-dir", required=True)
    f.add_argument("--run-id", required=True)
    f.add_argument("--job-dir")
    f.add_argument("--closed-dir")
    f.add_argument("--torchrun-exit", type=int)
    how = f.add_mutually_exclusive_group()
    how.add_argument("--usr1", action="store_true")
    how.add_argument("--reason", choices=FINISH_REASONS)
    f.add_argument("--lost", action="store_true")
    f.add_argument("--recover", action="store_true")
    f.add_argument("--slurm-log")
    f.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("run-mark")
    r.add_argument("--ledger-dir", required=True)
    r.add_argument("--run-id", required=True)
    r.add_argument("--failure-class", choices=FAILURE_CLASSES)
    r.add_argument("--invalid", action="store_true")
    r.add_argument("--invalid-reason")
    t = sub.add_parser("status")
    t.add_argument("--ledger-dir", required=True)
    t.add_argument("--jobs-dir", required=True)
    t.add_argument("--queue-file")
    t.add_argument("--sacct-file")
    t.add_argument("--json")
    return p


COMMANDS = {"job-check": cmd_job_check, "make-runs": cmd_make_runs, "run-start": cmd_run_start,
            "check-compare": cmd_check_compare, "run-phase": cmd_run_phase, "run-finish": cmd_run_finish,
            "run-mark": cmd_run_mark, "status": cmd_status}


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return COMMANDS[a.cmd](a)
    except (Rule, OSError, F.LossKeyError, F.ClosedKeyError) as e:
        text = f"{type(e).__name__}: {getattr(e, 'filename', '')}" if isinstance(e, OSError) else str(e)
        print(f"figc_ledger: stopped: {text}", file=sys.stderr)
        return 2 if a.cmd == "check-compare" else 1


if __name__ == "__main__":
    sys.exit(main())
