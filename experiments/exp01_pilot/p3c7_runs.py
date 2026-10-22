"""P3-C7 run list and budget (spec 3-9 sec. 2-4, with the implementation-plan review of sec. 9; README "P3-C7 GPU
check, with save/resume in the decay: setup"): the one source of the P3-C7 runs and their train.py commands, used by
p3c7_submit.sh, p3c7.sbatch, p3c7_compare.py and p3c7_check.py. Standard library only, so that it runs on a Bridges-2
login node with any Python 3; tests/test_p3c7_runs.py checks the constants against train.py (sec. 9 Q9 (a)).

  python p3c7_runs.py rows <job>                             the runs of job 0, 1 or 2 with est, cap and --time
  python p3c7_runs.py runs <job> <job id> [<job 1 id>]       one line per run: n, tag, method, resume source or -
  python p3c7_runs.py argv <job> <n> <job id> [<job 1 id>]   the command of run n, one argument per line
  python p3c7_runs.py files <job> <job id>                   the files a copy of the job holds or lists as absent
  python p3c7_runs.py p5                                     the final P5 verdict, committed (sec. 9 Q8)
  python p3c7_runs.py job1 [<job 1 id>]                      job 1's id from the sacct rows on stdin
  python p3c7_runs.py budget <job>                           the budget of a submission (sacct rows on stdin)
runs and argv take $PROJECT from the environment (the paths of the job); p3c7_check.py builds the same commands with
PROJECT below (CLAUDE.md sec. 10), so that a job run under another $PROJECT does not match. Job 2 takes job 1's id
(R4 resumes job 1's R1); a job id may be the placeholder <jobid> or <job1id> of a DRY_RUN.
sacct rows: `sacct -X -P -n -S 2026-10-20 -o JobID,JobName,State,Elapsed` (as p5_submit.sh), or the same with a
header line.

The values of spec 3-9 sec. 2 are written below and checked when the module is loaded (horizon, decay, refreshes,
token points, saves, evaluation points). est per run = startup (cold for the first run of a job) + 7 x the P2
production training time at B = 64 + point evaluations + final_subset evaluation + final evaluation + saves, with the
upper ends of the F14 ranges (spec 3-9 sec. 2, Q6; sec. 9 "Cost model"); est and cap = 1.5 x est rounded up to 0.01
GPU-h; --time = the sum of the caps + 10 min for the comparison + 15 min, rounded up to the minute (sec. 3.1; job 0
too, sec. 9 Q9 (b)). Any error exits 1.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
METHODS = ("adamw", "soap", "muon", "klsoap")
GROUP, SEED, OT, B, MICRO, L, P = "exp01-pilot-P3C7", 101, "0.04", 64, 32, 1024, 33_460_992
W, DECAY_FRAC = 20, "0.10"
PROJECT = "/ocean/projects/cis260285p/ihasegaw"  # CLAUDE.md sec. 10
# Spec 3-9 sec. 2, written out.
S, K = 408, 41
DECAY = (368, 408)  # first and last decay update
REFRESHES = (371, 381, 391, 401)  # SOAP and KL-SOAP refreshes in the decay (u - 1 a multiple of 10)
N_POINTS, N_NOT_POINTS = 200, 208  # distinct token-point updates (D = 200) and the other updates
SAVE_EVERY, RESUME_STEP = 25, 375
SAVES = tuple(range(25, 401, 25))
SAVES_OFF_POINTS = (50, 75, 150, 175, 250, 275, 350, 375)
EVAL_DIVISIONS = 20
EVAL_POINTS = (21, 41, 62, 82, 102, 123, 143, 164, 184, 204, 225, 245, 266, 286, 306, 327, 347, 368, 388, 408)
LR = dict(adamw="0.001", soap="0.00173205", muon="0.0109545", klsoap="0.00173205")  # F18
TAU = "19.785115694999902"  # --clip-norm with all digits, as P5 (README 1195)
JOB0_STEPS = 40
# tag: kind, --save-every, --diag-every, --max-steps (None: S), resume source (tag, whose job) or None.
TAGS = {"J0": ("short", 0, 5, JOB0_STEPS, None),
        "R0": ("reference", 0, 5, None, None),
        "R1": ("saves", SAVE_EVERY, 5, None, None),
        "R2": ("no_diagnostics", 0, 0, None, None),
        "R3": ("resume", SAVE_EVERY, 5, None, ("R1", "this job")),  # sec. 9 Q2 (a): --save-every 25 as R1
        "R4": ("resume_other_job", SAVE_EVERY, 5, None, ("R1", "job 1")),
        "R5": ("repeat_other_job", 0, 5, None, None)}
JOB_TAGS = {0: ("J0",), 1: ("R0", "R1", "R2", "R3"), 2: ("R4", "R5")}  # runs in method order (sec. 9 Q3 (a))
# Criteria (README "Criteria"; Q7 (a)) and the recorded pairs, (name, run, reference).
CRITERIA = (("saves", "R1", "R0"), ("diagnostics", "R2", "R0"), ("resume", "R3", "R1"))
PAIRS = {1: (("R1", "R0"), ("R2", "R0"), ("R3", "R1"), ("R3", "R0")), 2: (("R4", "R1"), ("R4", "R0"), ("R5", "R0"))}
RECORDED = {1: (("R3", "R0"),), 2: PAIRS[2]}
# Cost (F14: README 499-504, 518-523; the upper ends), seconds.
TPS = dict(adamw=1.075e6, soap=0.709e6, muon=0.891e6, klsoap=0.685e6)  # P2 production tokens/s at B = 64
SLOWDOWN = 7  # deterministic mode (spec 3-9 Q6 (a))
COLD_S, WARM_S, POINT_S, SUBSET_S, FINAL_S, SAVE_S = 511.1, 28.1, 0.32, 1.20, 27.1, 0.82
COMPARE_S, COMPARE_MIN, MARGIN_MIN = 300, 10, 15  # the comparison in the budget (Q9 (h)) and in --time
FINAL_PT_MB = dict(adamw=401.6, soap=745.7, muon=345.0, klsoap=745.9)  # README 510-513 (every save has this size)
# Budget (spec 3-9 sec. 4; sec. 9 "Also applied"), SU.
USE_P1_P3, RESERVE_SU, PILOT_LIMIT, SU_PER_GPU_HOUR = 60.43, 3.9, 125.0, 2.0
SACCT_START = "2026-10-20"
COUNTED = ("exp01-P4-", "exp01-P5-", "exp01-P3C7-")  # the P3 rows exp01-P3-r1- / -r2- are in the 60.43
P5_VERDICT = Path("experiments") / "exp01_pilot" / "results" / "p5_verdict.json"
# sacct State (first word): the end states and the states of a job that has not ended (p5_check.py).
ENDED_STATES = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED",
                "REVOKED", "TIMEOUT"}
ACTIVE_STATES = {"PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "CONFIGURING", "COMPLETING"}
PLACEHOLDERS = ("<jobid>", "<job1id>")
ROW_COLUMNS = ("n", "method", "tag", "kind", "save_every", "diag_every", "max_steps", "resume_source", "updates",
               "est_gpu_h", "cap_gpu_h")


class RunsError(Exception):
    """The run list cannot be given (exit 1)."""


def up(x):
    """Rounded up to 0.01 (p5_runs.up)."""
    return math.ceil(round(x * 100, 6)) / 100


def centi(text):
    """'2.65' -> 265 (hundredths of a GPU-hour)."""
    whole, _, frac = text.partition(".")
    return int(whole) * 100 + int((frac + "00")[:2])


# ----------------------------------------------------------------------------- spec 3-9 sec. 2

def token_points(horizon_tokens, tokens_per_step, n_points):
    """{update: [k, ...]}, as train.py's token_points (exact integers)."""
    points = {}
    for k in range(1, n_points + 1):
        points.setdefault(-(-k * horizon_tokens // (n_points * tokens_per_step)), []).append(k)
    return points


def check_table():
    """The written values of sec. 2 against the formulas of train.py (horizon_steps, lr_multiplier, token_points),
    in exact arithmetic."""
    s = round(Fraction(OT) * 20 * P / (B * L))
    k = round(Fraction(DECAY_FRAC) * s)
    points = token_points(s * B * L, B * L, 200)
    evals = tuple(sorted(token_points(s * B * L, B * L, EVAL_DIVISIONS)))
    got = dict(S=s, K=k, decay=(s - k + 1, s), refreshes=tuple(u for u in range(s - k + 1, s + 1) if (u - 1) % 10 == 0),
               points=(len(points), s - len(points)), saves=tuple(range(SAVE_EVERY, s, SAVE_EVERY)),
               off=tuple(u for u in range(SAVE_EVERY, s, SAVE_EVERY) if u not in points), evals=evals)
    want = dict(S=S, K=K, decay=DECAY, refreshes=REFRESHES, points=(N_POINTS, N_NOT_POINTS), saves=SAVES,
                off=SAVES_OFF_POINTS, evals=EVAL_POINTS)
    if got != want:
        raise RunsError(f"spec 3-9 sec. 2 values {want}; computed {got}")
    if not DECAY[0] <= RESUME_STEP < DECAY[1] or RESUME_STEP in points or RESUME_STEP not in SAVES:
        raise RunsError(f"the resume step {RESUME_STEP} must be a save in the decay that is not a token point")
    if not any(a < RESUME_STEP < b for a, b in zip(REFRESHES, REFRESHES[1:])):
        raise RunsError(f"the resume step {RESUME_STEP} must lie between two refreshes")


check_table()


# ----------------------------------------------------------------------------- runs

RUNS = tuple(dict(job=j, n=i + 1, method=m, tag=t)
             for j, tags in JOB_TAGS.items() for i, (m, t) in enumerate((m, t) for m in METHODS for t in tags))


def runs_of(job):
    if job not in JOB_TAGS:
        raise RunsError(f"job {job!r}: P3-C7 has jobs 0, 1 and 2")
    return [r for r in RUNS if r["job"] == job]


def run_of(job, n):
    found = [r for r in runs_of(job) if r["n"] == n]
    if not found:
        raise RunsError(f"job {job} has no run {n}")
    return found[0]


def find_run(job, method, tag):
    return next(r for r in runs_of(job) if (r["method"], r["tag"]) == (method, tag))


def updates(tag):
    """(first, last) update of the run's process."""
    _, _, _, max_steps, resume = TAGS[tag]
    return (RESUME_STEP + 1 if resume else 1), (max_steps or S)


def eval_points(tag):
    first, last = updates(tag)
    return tuple(u for u in EVAL_POINTS if first <= u <= last)


def saves(tag):
    """The step_*.pt updates of the run (train.py 1349-1350; final.pt not included)."""
    first, last = updates(tag)
    every = TAGS[tag][1]
    return tuple(u for u in range(first, last + 1) if every and u % every == 0 and u < last)


def run_seconds(run):
    """The estimate of spec 3-9 sec. 2 (F14 upper ends, 7x), seconds, unrounded."""
    tag = run["tag"]
    first, last = updates(tag)
    startup = COLD_S if run["n"] == 1 else WARM_S
    train = SLOWDOWN * (last - first + 1) * B * L / TPS[run["method"]]
    subset = 0.0 if last in EVAL_POINTS else SUBSET_S  # train.py: a point evaluated at the last step gives it
    return startup + train + len(eval_points(tag)) * POINT_S + subset + FINAL_S + (len(saves(tag)) + 1) * SAVE_S


def est_cap(run):
    hours = run_seconds(run) / 3600
    return f"{up(hours):.2f}", f"{up(1.5 * hours):.2f}"


def job_seconds(job):
    """The expected use of a job: its runs and, for jobs 1 and 2, the comparison (Q9 (h))."""
    return sum(run_seconds(r) for r in runs_of(job)) + (COMPARE_S if job else 0)


def time_text(job):
    """--time: the sum of the caps + 10 min + 15 min, rounded up to the minute (integer arithmetic)."""
    seconds = sum(centi(est_cap(r)[1]) for r in runs_of(job)) * 36 + (COMPARE_MIN + MARGIN_MIN) * 60
    minutes = -(-seconds // 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def storage_gb(job):
    """GB of checkpoints the job writes on Ocean (step_*.pt and final.pt of every run, F14 sizes)."""
    return sum((len(saves(r["tag"])) + 1) * FINAL_PT_MB[r["method"]] for r in runs_of(job)) / 1000


def check_id(text, placeholder):
    if not (re.fullmatch(r"[1-9][0-9]*", text or "") or text == placeholder):
        raise RunsError(f"{text!r} is not a Slurm job id (or {placeholder} in a DRY_RUN)")
    return text


def run_id(run, job_id):
    """train.py's run_id (F13): <group>_<method>_B64_ot0.04_s101_j<job>_<tag>."""
    return f"{GROUP}_{run['method']}_B{B}_ot{OT}_s{SEED}_j{job_id}_{run['tag']}"


def ckpt_dir(project):
    return f"{project}/exp01/P3C7/ckpt"


def source_run(run, job_id, job1_id):
    """(run, its job id) of the run's resume source, or None."""
    resume = TAGS[run["tag"]][4]
    if resume is None:
        return None
    tag, whose = resume
    if whose == "this job":
        return find_run(run["job"], run["method"], tag), job_id
    return find_run(1, run["method"], tag), check_id(job1_id, "<job1id>")


def resume_path(run, job_id, job1_id, project):
    src = source_run(run, job_id, job1_id)
    if src is None:
        return None
    return f"{ckpt_dir(project)}/{run_id(*src)}/step_{RESUME_STEP:07d}.pt"


def train_argv(run, job_id, job1_id, project):
    """The train.py command of a run (README "Setting"; the plan's common arguments, defaults given explicitly)."""
    m, tag = run["method"], run["tag"]
    _, save_every, diag_every, max_steps, _ = TAGS[tag]
    est, cap = est_cap(run)
    argv = [f"{project}/envs/soap/bin/python", "scripts/train.py", "--optimizer", m, "--lr", LR[m], "--global-batch",
            str(B), "--micro-batch", str(MICRO), "--cap-gpu-hours", cap, "--est-gpu-hours", est, "--run-tag", tag,
            "--experiment", "exp01", "--role", "pilot", "--seed", str(SEED), "--seed-role", "development",
            "--wandb-group", GROUP, "--data-dir", f"{project}/data/fineweb_edu_gpt2_7B", "--ckpt-dir",
            ckpt_dir(project), "--horizon-ot", OT, "--warmup-steps", str(W), "--decay-frac", DECAY_FRAC,
            "--final-lr-frac", "0", "--eval-divisions", str(EVAL_DIVISIONS), "--eval-seqs", "256",
            "--eval-precision", "bf16", "--no-eval-compile", "--precision", "bf16", "--compile", "--deterministic",
            "--clip-norm", TAU, "--save-final", "--save-every", str(save_every), "--diag-every", str(diag_every)]
    if max_steps is not None:
        argv += ["--max-steps", str(max_steps)]
    path = resume_path(run, job_id, job1_id, project)
    if path is not None:
        argv += ["--resume", path]
    return argv


def saved_args(run, job_id, job1_id, project):
    """The saved arguments a checkpoint of the run must hold (sec. 9 Q7): run_id with the job id, run tag,
    save_every, diag_every, resume."""
    _, save_every, diag_every, _, _ = TAGS[run["tag"]]
    return dict(run_id=run_id(run, job_id), run_tag=run["tag"], save_every=save_every, diag_every=diag_every,
                resume=resume_path(run, job_id, job1_id, project))


def compare_argv(job, job_id, job1_id, project):
    """The p3c7_compare.py command at the end of jobs 1 and 2."""
    argv = [f"{project}/envs/soap/bin/python", "experiments/exp01_pilot/p3c7_compare.py", str(job), job_id]
    return argv + ([check_id(job1_id, "<job1id>")] if job == 2 else [])


def compare_json(project, job_id):
    return f"{project}/exp01/P3C7/compare_{job_id}.json"


def files(job, job_id):
    """[(relative path in the copy, source on Bridges-2)]: the files a copy of the job must hold or list in absent.txt
    (sec. 9 Q5 (a)). Job 2's copy holds job 2's files only; job 1's copy is read with it."""
    runs = runs_of(job)
    check_id(job_id, "<jobid>")
    out = [("sacct.txt", f"sacct -X -P -S {SACCT_START} -o JobID,JobName,State,ExitCode,Elapsed,NodeList"),
           (f"slurm/exp01-P3C7-j{job}-{job_id}.out", f"~/soap-cbs/logs/exp01-P3C7-j{job}-{job_id}.out")]
    if job:
        out.append((f"compare_{job_id}.json", compare_json(PROJECT, job_id)))
    for r in runs:
        rid = run_id(r, job_id)
        out += [(f"ledger/{rid}.json", f"{PROJECT}/ledger/runs/{rid}.json"),
                (f"ckpt/{rid}/eval_curve.jsonl", f"{ckpt_dir(PROJECT)}/{rid}/eval_curve.jsonl"),
                (f"ckpt/{rid}/grad_norms.npy", f"{ckpt_dir(PROJECT)}/{rid}/grad_norms.npy")]
    return out


def job_name(job):
    return f"exp01-P3C7-j{job}"


# ----------------------------------------------------------------------------- P5 verdict (sec. 9 Q8)

def git(repo, *args):
    res = subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True, text=True)
    if res.returncode not in (0, 1):
        raise RunsError(f"git {' '.join(args)}: exit {res.returncode}: {res.stderr.strip()}")
    return res.returncode


def p5_verdict(repo):
    """The final P5 verdict: results/p5_verdict.json tracked and unchanged against HEAD, stage 2, values.verdict
    COMPLETE or FAIL (p5_check.py writes the final name only then); else RunsError."""
    path = Path(repo) / P5_VERDICT
    if not path.is_file():
        raise RunsError(f"{P5_VERDICT} is missing: P5 has not ended (spec 3-9 sec. 3.3, Q9)")
    if git(repo, "ls-files", "--error-unmatch", str(P5_VERDICT)) != 0:
        raise RunsError(f"{P5_VERDICT} is not tracked by git: the final P5 verdict must be committed")
    if git(repo, "diff", "--quiet", "HEAD", "--", str(P5_VERDICT)) != 0:
        raise RunsError(f"{P5_VERDICT} differs from HEAD: the final P5 verdict must be committed")
    try:
        data = json.loads(path.read_text())
        stage, values = data["stage"], data["values"]
        verdict, line, commit = values["verdict"], values["line"], data["commit"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RunsError(f"{P5_VERDICT} is not readable as a P5 verdict: {e!r}") from None
    if stage != 2 or verdict not in ("COMPLETE", "FAIL"):
        raise RunsError(f"{P5_VERDICT}: stage {stage!r}, verdict {verdict!r}; the final P5 verdict has stage 2 and "
                        "verdict COMPLETE or FAIL")
    return dict(verdict=verdict, line=line, commit=commit)


# ----------------------------------------------------------------------------- sacct and budget

def elapsed_hours(text):
    """sacct Elapsed, [D-][HH:]MM:SS, in hours; RunsError if it cannot be read."""
    days, _, clock = text.rpartition("-")
    try:
        seconds = 0.0
        for part in clock.split(":"):
            seconds = seconds * 60 + float(part)
        return (int(days) if days else 0) * 24 + seconds / 3600
    except ValueError:
        raise RunsError(f"sacct Elapsed {text!r} is not [D-][HH:]MM:SS") from None


def parse_sacct(text):
    """[(JobID, JobName, State, Elapsed)] from `sacct -X -P` output: with a header line, or without one (-n, the
    columns JobID, JobName, State, Elapsed)."""
    lines = [x for x in (text or "").splitlines() if x.strip()]
    if not lines:
        return []
    if lines[0].split("|")[0] == "JobID":
        header = lines[0].split("|")
        if any(len(x.split("|")) != len(header) for x in lines[1:]) or not {"JobName", "State", "Elapsed"} <= set(
                header):
            raise RunsError("sacct output: a row does not fit the header, or JobName, State or Elapsed is missing")
        rows = [dict(zip(header, x.split("|"))) for x in lines[1:]]
        out = [(r["JobID"], r["JobName"], r["State"], r["Elapsed"]) for r in rows]
    else:
        out = []
        for x in lines:
            cells = x.split("|")
            if len(cells) != 4:
                raise RunsError(f"sacct -n output: expected JobID|JobName|State|Elapsed, got {x!r}")
            out.append(tuple(cells))
    for row in out:
        elapsed_hours(row[3])
    return out


def state_word(state):
    """'CANCELLED by 123' -> 'CANCELLED'; RunsError for a state that is neither ended nor active."""
    word = (state or "").strip().split(" ")[0]
    if word not in ENDED_STATES | ACTIVE_STATES:
        raise RunsError(f"sacct State {state!r} is neither an end state nor the state of a job that has not ended")
    return word


def job1_id(rows, given=None):
    """Job 1's id for job 2 (spec 3-9 sec. 3.3, sec. 9): the one ended exp01-P3C7-j1 row of sacct, or the given id,
    checked against its row (name and end state) when sacct has several. None if sacct has no job-1 row."""
    j1 = [(jid, state_word(st)) for jid, name, st, _ in rows if name == job_name(1)]
    if given is not None:
        check_id(given, None)
        match = [w for jid, w in j1 if jid == given]
        if not match:
            raise RunsError(f"job {given} is not an {job_name(1)} row of sacct")
        if match[0] not in ENDED_STATES:
            raise RunsError(f"job 1 ({given}) has not ended (State {match[0]})")
        return given
    if not j1:
        return None
    if any(w in ACTIVE_STATES for _, w in j1):
        raise RunsError(f"job 1 has not ended: {', '.join(f'{j} {w}' for j, w in j1)}")
    if len(j1) > 1:
        raise RunsError(f"sacct has {len(j1)} {job_name(1)} rows ({', '.join(j for j, _ in j1)}); give job 1's id: "
                        "p3c7_submit.sh 2 <job 1 id>")
    return j1[0][0]


def budget(job, sacct, p5_ended):
    """The budget terms of submitting job (spec 3-9 sec. 4, Q1 (a); sec. 9 Q6 (a)): use so far from sacct (every state)
    + the expected use of this job and of the later jobs of this check + the reserve (released when a P5 rerun is in
    sacct or P5 has ended) <= 125 SU. A job 0 or 1 that fits only without job 2 passes, with job 2 out of plan."""
    used = [(name, elapsed_hours(e)) for _, name, _, e in sacct if name.startswith(COUNTED)]
    use = USE_P1_P3 + SU_PER_GPU_HOUR * sum(h for _, h in used)
    later = [j for j in JOB_TAGS if j >= job]
    expected = {j: SU_PER_GPU_HOUR * job_seconds(j) / 3600 for j in later}
    rerun_in_sacct = any(name.startswith("exp01-P5-re-") for _, name, _, _ in sacct)
    reserve = 0.0 if rerun_in_sacct or p5_ended else RESERVE_SU
    with_2 = use + sum(expected.values()) + reserve
    without_2 = None if job == 2 else use + sum(v for j, v in expected.items() if j != 2) + reserve
    passes_with = with_2 <= PILOT_LIMIT
    passes = passes_with if job == 2 else without_2 <= PILOT_LIMIT
    return dict(use=dict(constant_p1_p3=USE_P1_P3, sacct_rows=len(used), sacct_gpu_hours=sum(h for _, h in used),
                         total=use),
                expected=expected, reserve=dict(su=reserve, rerun_in_sacct=rerun_in_sacct, p5_ended=p5_ended),
                total_with_job2=with_2, total_without_job2=without_2, limit=PILOT_LIMIT, passes=passes,
                job2_out_of_plan=job != 2 and passes and not passes_with)


def plan(job, sacct, p5_ended):
    """(lines to print, passes) of a submission."""
    res = budget(job, sacct, p5_ended)
    u, rv = res["use"], res["reserve"]
    lines = [f"# p3c7_runs.py budget {job}",
             f"use: {u['constant_p1_p3']:.2f} (P1-P3) + 2 x {u['sacct_gpu_hours']:.4f} GPU-h ({u['sacct_rows']} sacct "
             f"rows {', '.join(COUNTED)}) = {u['total']:.2f} SU"]
    lines += [f"expected use of job {j} (7x): {v:.2f} SU" + (" (this job)" if j == job else "")
              for j, v in res["expected"].items()]
    lines.append(f"reserve: {rv['su']:.2f} SU" + (" (released: P5 has ended)" if rv["p5_ended"] else
                                                  " (released: a P5 rerun is in sacct)" if rv["rerun_in_sacct"] else ""))
    lines.append(f"pilot rule with job 2: {res['total_with_job2']:.2f} <= {PILOT_LIMIT:.2f} SU: "
                 + ("PASS" if res["total_with_job2"] <= PILOT_LIMIT else "FAIL"))
    if job != 2:
        lines.append(f"pilot rule without job 2: {res['total_without_job2']:.2f} <= {PILOT_LIMIT:.2f} SU: "
                     + ("PASS" if res["total_without_job2"] <= PILOT_LIMIT else "FAIL"))
    if res["job2_out_of_plan"]:
        lines.append("job 2: out of plan (budget; spec 3-9 sec. 8 Q1 (a), sec. 9 Q6 (a))")
    lines.append(f"budget: {'PASS' if res['passes'] else 'REFUSED'}" + (
        "" if res["passes"] or job == 2 else " (job 1 does not fit: stop, the user decides; protocol sec. 13.3)"))
    caps = sum(centi(est_cap(r)[1]) for r in runs_of(job)) / 100
    lines.append(f"caps of the job being submitted: {caps:.2f} GPU-h = {2 * caps:.2f} SU (budget layer 1: spent + caps "
                 "+ reserve 295 against `projects`, README 1338)")
    lines.append(f"storage: ~{storage_gb(job):.1f} GB of checkpoints on Ocean for this job (~"
                 f"{sum(storage_gb(j) for j in JOB_TAGS):.0f} GB for the three jobs); check the free space with "
                 "projects")
    lines.append(f"submit {job_name(job)} {time_text(job)} {job}")
    return lines, res["passes"]


# ----------------------------------------------------------------------------- command line

def rows_text(job):
    rows = runs_of(job)
    lines = [f"# p3c7_runs.py rows {job}", "# " + "\t".join(ROW_COLUMNS)]
    for r in rows:
        kind, save_every, diag_every, max_steps, resume = TAGS[r["tag"]]
        first, last = updates(r["tag"])
        lines.append("\t".join([str(r["n"]), r["method"], r["tag"], kind, str(save_every), str(diag_every),
                                str(max_steps or "-"), f"{resume[1]} {resume[0]}" if resume else "-",
                                f"{first}-{last}", *est_cap(r)]))
    lines += [f"# est_unrounded {r['n']} {r['method']} {r['tag']} {run_seconds(r) / 3600!r}" for r in rows]
    lines.append(f"# time {time_text(job)}")
    lines.append(f"# expected_su {SU_PER_GPU_HOUR * job_seconds(job) / 3600:.2f} (7x, with the comparison"
                 f"{' of 300 s' if job else ': none in job 0'})")
    return lines


def environ_project():
    project = os.environ.get("PROJECT")
    if not project:
        raise RunsError("$PROJECT is not set")
    return project


def int_arg(text, what):
    if not re.fullmatch(r"[0-9]+", text or ""):
        raise RunsError(f"{what} {text!r} is not a number")
    return int(text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("rows", "runs", "argv", "files", "p5", "job1", "budget"))
    p.add_argument("form", nargs="*")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return 1 if e.code else 0
    f = args.form
    try:
        if args.command == "rows" and len(f) == 1:
            print("\n".join(rows_text(int_arg(f[0], "job"))))
        elif args.command == "runs" and len(f) in (2, 3):
            job = int_arg(f[0], "job")
            job_id, job1 = check_id(f[1], "<jobid>"), (f[2] if len(f) == 3 else None)
            if (job == 2) != (job1 is not None):
                raise RunsError("job 2, and only job 2, takes job 1's id")
            project = environ_project()
            for r in runs_of(job):
                print("\t".join([str(r["n"]), r["tag"], r["method"], resume_path(r, job_id, job1, project) or "-"]))
        elif args.command == "argv" and len(f) in (3, 4):
            job, n = int_arg(f[0], "job"), int_arg(f[1], "run")
            job_id, job1 = check_id(f[2], "<jobid>"), (f[3] if len(f) == 4 else None)
            if (job == 2) != (job1 is not None):
                raise RunsError("job 2, and only job 2, takes job 1's id")
            print("\n".join(train_argv(run_of(job, n), job_id, job1, environ_project())))
        elif args.command == "files" and len(f) == 2:
            print("\n".join(f"{rel}\t{src}" for rel, src in files(int_arg(f[0], "job"), f[1])))
        elif args.command == "p5" and not f:
            v = p5_verdict(REPO)
            print(f"P5 final verdict: {v['verdict']} ({P5_VERDICT}, analysis commit {v['commit']}): {v['line']}")
        elif args.command == "job1" and len(f) <= 1:
            jid = job1_id(parse_sacct(sys.stdin.read()), f[0] if f else None)
            if jid is None:
                raise RunsError(f"no {job_name(1)} job in sacct (job 1 first)")
            print(jid)
        elif args.command == "budget" and len(f) == 1:
            job = int_arg(f[0], "job")
            runs_of(job)
            try:
                p5_verdict(REPO)
                ended = True
            except RunsError:
                ended = False
            lines, passes = plan(job, parse_sacct(sys.stdin.read()), ended)
            print("\n".join(lines))
            if not passes:
                print("ERROR: the budget rule refuses this submission", file=sys.stderr)
                return 1
        else:
            raise RunsError(f"usage: see python {Path(__file__).name} --help")
    except RunsError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
