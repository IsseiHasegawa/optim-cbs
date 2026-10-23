"""exp02 probe 9A, the cost and variance job on pilot checkpoints (spec 9-1 sec. 4.7, 6 and 13), the c-hat scan (sec.
18.1) and the deterministic-probe check (sec. 19): one job per method in each.

  python probe_9a_runs.py checkpoints <method>             the checkpoints of the method's job, one path per line
  python probe_9a_runs.py argv <process> <method> <jobid> <start>   probe_9a.py command, one argument per line
  python probe_9a_runs.py checkargv <process> <method>     the same command with --check-only (the login-node check
                                                           of probe_9a_submit.sh, spec 9-1 sec. 14 S2)
  python probe_9a_runs.py t2argv <method> <u> <jobid>      the GPU T2 train.py command, one argument per line
  python probe_9a_runs.py t2final <method> <u> <jobid>     the final.pt that command writes
  python probe_9a_runs.py plan [<method> ...] < sacct      estimate, cap and --time per job, the row total, and one
                                                           "submit <job name> <time>" line per job (exit 1: refused)
  python probe_9a_runs.py files <jobid> <method>           the files a copy to the Mac holds: copy path <TAB> source
  python probe_9a_runs.py scan checkpoints|argv|checkargv|plan|files ...   the same for the c-hat scan (process 1
                                                           only: argv <method> <jobid> <start>, checkargv <method>)
  python probe_9a_runs.py det checkpoints|argv|checkargv|plan|files ...    the same for the deterministic-probe check
                                                           (argv D|N <method> <jobid> <start>, checkargv D|N <method>)

Standard library only (it runs on a login node). Paths are under $PROJECT (CLAUDE.md sec. 10 when it is not set). The
checkpoint list comes from the README values (spec 9-1 sec. 13 G); the user's Bridges-2 listing of 2026-10-22 20:10 EDT
found every one, and probe_9a_submit.sh checks them again before it submits.
"""
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp01_pilot"))
import p3c7_runs as R  # noqa: E402

METHODS = ("adamw", "soap", "muon", "klsoap")
GROUP = "exp02-probe-9A"  # W&B group and run-name prefix (spec 9-1 sec. 8 Q6)
DIR = "experiments/exp02_probe"
SEQ_LEN = 1024
# P5 8x B = 256 (README "P5: results" job table; LR = the 1x centre, p5_runs.FIRST_LR; tag lr<LR>, p5_runs line 150).
P5_JOBS = dict(adamw=49564985, soap=49564989, muon=49564998, klsoap=49565006)
P5_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")
P5_STEPS = (5110, 10220)  # checkpoints 5 and 10 (README 1207-1208)
# P3 round 2, 1x B = 256 centre runs (README "P3: results"; tags from p3_round2_runs.tsv; W&B group of p3_r2.sbatch).
P3_JOBS = dict(adamw=49499450, soap=49499451, muon=49499452, klsoap=49499453)
P3_TAGS = dict(adamw="lr1e-3_c", soap="lr3e-3_c", muon="lr0.02_c", klsoap="lr3e-3_c")
P3_STEP = 128  # checkpoint 1: u % 10 != 0, a step without a refresh (spec 9-1 sec. 6)
# P3-C7 job 1, R1 (deterministic mode; README "P3-C7: clarification before job 2").
JOB1 = "49578771"
R1_STEPS = (350, 375)

SCAN_GROUP, DET_GROUP = f"{GROUP}-scan", f"{GROUP}-det"  # spec 9-1 sec. 18.1 and 19: group and run-name prefix
# Process 1 (spec 9-1 sec. 6), as probe_9a.py arguments.
COST = dict(grid=(16, 256, 4096), n_sel=8, n_held=8, c=("0.25", "1", "4", "16"), matrices=("qkv", "w1"),
            e_sel=1024, e_eval=1024, g=8192, h=16, b_ref=16384, n_ref=8, precisions=("bf16", "fp32"),
            wd_off_b=(256,), big_eval=(256, "4", 8192, "fp32"), timing_b=256)
# The c-hat scan (spec 9-1 sec. 18.1): process 1 only, at the P5 checkpoints, no timing checkpoint.
SCAN = dict(grid=(8, 16, 256, 4096), n_sel=16, n_held=16,
            c=("0.015625", "0.03125", "0.0625", "0.125", "0.25", "0.5", "1"), matrices=(), e_sel=1024, e_eval=1024,
            g=0, h=0, b_ref=16384, n_ref=8, precisions=("fp32",), wd_off_b=(), big_eval=(256, "0.0625", 8192, "fp32"))
# The deterministic-probe check (spec 9-1 sec. 19): probes 0-3 of each B, each computed twice in process D and in
# process N; L_E(w) twice on the first 256 sequences of E_sel; the Delta compared for the whole model and the matrices.
DET = dict(grid=(16, 256, 4096), n_probes=4, e_sel=256, matrices=("qkv", "w1"))
DET_REPEATS = 2
HVP_CHUNK = 4  # sequences per double-backward pass (spec 9-1 sec. 4.3: "a few"; ~0.2 GB of fp32 logits each)
# Process 2 (spec 9-1 sec. 13 C); the HVP tried twice on the first 16 sequences of H_batch, chunk HVP_CHUNK as in
# process 1 (sec. 14 S1, 16 J2).
P2_GRID, P2_E, P2_HVP, P2_HVP_TRIALS = (16, 256), 256, 16, 2
# GPU T2 train.py runs (spec 9-1 sec. 13 I).
T2_EST, T2_CAP = "0.1", "0.5"

# Estimate (spec 9-1 sec. 6, 13 H and I; every constant 【推測】 or measured elsewhere, as noted).
TOKENS_PER_S = 1.0e6  # gradients (sec. 6, "~1 M tokens/s")
PER_SEQ_S = dict(bf16=0.309e-3, fp32=1.87e-3)  # evaluation, compile on (p4_check.PER_SEQ_S)
HVP_S = 360 / 28  # sec. 6: ~6 min for 28 HVPs on 16 sequences
LOAD_S = 120  # loads and steps per checkpoint (sec. 6)
COLD_S, WARM_S = 644, 33  # p4_check: the job's first compile; a later one (each checkpoint after a reset, sec. 13 Q1)
TIMING_H = 0.05  # the timing probe (sec. 6)
PROCESS2_H = 0.25  # process 2 with its two train.py runs (sec. 13 I)
# Process D (spec 9-1 sec. 19): gradients 1.85x, bf16 evaluation 2.25x the run's mode (the largest ratios of the cost
# job, README "Deterministic against default mode": 1.55-1.85x and 2.20-2.23x); one Delta file written (D) or read and
# hashed (N) per probe, 133.8 MB 【推測】.
DET_GRAD_FACTOR, DET_BF16_EVAL_FACTOR, DELTA_IO_S = 1.85, 2.25, 3.0
# D reads every sequence it gathers through memmap at the first slow rate of the cost job (process 2, the first bf16
# evaluation: 0.017-0.020 s per sequence), no page cache assumed; N reads train.bin into memory once per process at the
# lower sequential rate of notebook 2026-09-25 (134-169 MB/s) (spec 9-1 sec. 19; review 2026-10-23 11:32 EDT, S1).
MEMMAP_S_PER_SEQ, TRAIN_TOKENS, READ_BYTES_PER_S = 0.020, 7_000_000_695, 134e6
CAP_FACTOR, MARGIN_MIN = 1.5, 15  # cap = 1.5 x estimate, --time = cap + 15 min (sec. 4.7)
SU_PER_GPU_HOUR = 2.0  # H100 (CLAUDE.md sec. 10)
LIMIT_SU = 360.0  # protocol sec. 13.1 "Checkpoint と state 介入", 180 GPU-h
SACCT_START = "2026-10-22"  # no exp02 job before spec 9-1


class RunsError(Exception):
    """The values cannot be given (exit 1)."""


def project():
    return os.environ.get("PROJECT") or R.PROJECT


def up(x):
    """Rounded up to 0.01 (p3c7_runs.up)."""
    return math.ceil(round(x * 100, 6)) / 100


def check_method(method):
    if method not in METHODS:
        raise RunsError(f"{method!r} is not one of {', '.join(METHODS)}")
    return method


def check_job(job_id):
    try:
        return R.check_id(job_id, "<jobid>")
    except R.RunsError as e:
        raise RunsError(str(e)) from None


def run_name(group, method, b, ot, seed):
    """train.run_name: {group}_{method}_B{b}_ot{ot:g}_s{seed}."""
    return f"{group}_{method}_B{b}_ot{ot:g}_s{seed}"


def p5_path(method, u, prj=None):
    rid = f"{run_name('exp01-pilot-P5', method, 256, 8, 101)}_j{P5_JOBS[method]}_lr{P5_LR[method]}"
    return f"{prj or project()}/checkpoints/{rid}/step_{u:07d}.pt"


def p3_path(method, prj=None):
    rid = f"{run_name('exp01-pilot-P3-r1', method, 256, 1, 101)}_j{P3_JOBS[method]}_{P3_TAGS[method]}"
    return f"{prj or project()}/checkpoints/{rid}/step_{P3_STEP:07d}.pt"


def r1_run(method):
    return R.find_run(1, method, "R1")


def r1_path(method, u, prj=None):
    return f"{R.ckpt_dir(prj or project())}/{R.run_id(r1_run(method), JOB1)}/step_{u:07d}.pt"


@dataclass(frozen=True)
class Ckpt:
    """A checkpoint of the job and the parent run's B, OT and seed (for the probe run name)."""
    kind: str  # full (process 1), timing (process 1), deterministic (process 2)
    path: str
    u: int
    b: int
    ot: float
    seed: int = 101


def checkpoints(method, prj=None):
    """In the order the job uses them: process 2 first (R1 at 350 and 375), then process 1 (the timing checkpoint, then
    P5 checkpoints 5 and 10; spec 9-1 sec. 16 J3: the only step without a refresh comes before the cap can stop it)."""
    check_method(method)
    return ([Ckpt("deterministic", r1_path(method, u, prj), u, 64, 0.04) for u in R1_STEPS]
            + [Ckpt("timing", p3_path(method, prj), P3_STEP, 256, 1.0)]
            + [Ckpt("full", p5_path(method, u, prj), u, 256, 8.0) for u in P5_STEPS])


def scan_checkpoints(method, prj=None):
    """The c-hat scan (spec 9-1 sec. 18.1) and the deterministic-probe check (sec. 19): P5 checkpoints 5 and 10."""
    check_method(method)
    return [Ckpt("full", p5_path(method, u, prj), u, 256, 8.0) for u in P5_STEPS]


def probe_run_name(method, ck, group=GROUP, mode=None):
    """The run-name prefix is the W&B group (CLAUDE.md sec. 5, spec 9-1 sec. 18.2); mode D or N follows u (sec. 19)."""
    return f"{run_name(group, method, ck.b, ck.ot, ck.seed)}_u{ck.u}" + (f"_{mode}" if mode else "")


def probe_run_id(method, ck, job_id, group=GROUP, mode=None):
    """spec 9-1 sec. 4.5: <group>_<method>_B<run B>_ot<OT>_s<seed>_u<u>[_<D|N>]_j<job id>."""
    return f"{probe_run_name(method, ck, group, mode)}_j{job_id}"


# ----------------------------------------------------------------------------- counts and estimate

@dataclass(frozen=True)
class Settings:
    """What process 1 measures at one full checkpoint (probe_9a.py arguments)."""
    grid: tuple = COST["grid"]
    n_sel: int = COST["n_sel"]
    n_held: int = COST["n_held"]
    c: tuple = COST["c"]
    matrices: tuple = COST["matrices"]
    e_sel: int = COST["e_sel"]
    e_eval: int = COST["e_eval"]
    g: int = COST["g"]
    h: int = COST["h"]
    b_ref: int = COST["b_ref"]
    n_ref: int = COST["n_ref"]
    precisions: tuple = COST["precisions"]
    wd_off_b: tuple = COST["wd_off_b"]
    big_eval: tuple = COST["big_eval"]
    extra: dict = field(default_factory=dict)


def counts(s=Settings()):
    """Sequences of one full checkpoint (spec 9-1 sec. 6): gradient sequences (probes, repeats, G, references) and
    evaluated sequences per precision, and the number of HVPs. The baselines (L_E(w) twice) and the warm-up are
    counted as evaluations and gradients too, although sec. 6 leaves them out (they are small)."""
    probes = sum((s.n_sel + s.n_held) * b for b in s.grid)
    repeats = sum(s.grid) + (s.grid[0] if s.grid else 0)
    refs = s.n_ref * s.b_ref + s.n_ref * (s.b_ref // 2)
    grad = dict(probes=probes, repeats=repeats, g=s.g, refs=refs)
    targets = 1 + len(s.matrices)
    n_eval_rows = len(s.grid) * (s.n_sel + s.n_held) + 2 * s.n_ref
    per_e = (s.e_sel * (len(s.grid) * s.n_sel + s.n_ref) + s.e_eval * (len(s.grid) * s.n_held + s.n_ref))
    evals = {p: per_e * len(s.c) * targets for p in s.precisions}
    wd = [b for b in s.wd_off_b if b in s.grid]
    for p in s.precisions:
        evals[p] += len(wd) * s.n_held * len(s.c) * s.e_eval
    big = 0
    if s.big_eval:
        b, _, n, prec = s.big_eval
        big = s.n_held * n if b in s.grid else 0
        evals[prec] = evals.get(prec, 0) + big
    baseline = {p: 2 * (s.e_sel + s.e_eval) for p in s.precisions}
    if big:
        baseline[s.big_eval[3]] = baseline.get(s.big_eval[3], 0) + 2 * s.big_eval[2]
    hvps = (len(s.grid) * s.n_held + s.n_ref // 2) if s.h else 0
    return dict(grad=grad, grad_total=sum(grad.values()), evals=evals, eval_rows=n_eval_rows, big=big,
                baseline=baseline, hvps=hvps)


def checkpoint_seconds(s=Settings()):
    """Spec 9-1 sec. 6 terms of one full checkpoint, in seconds (the baselines are not in sec. 6 and not here)."""
    n = counts(s)
    terms = dict(gradients=n["grad_total"] * SEQ_LEN / TOKENS_PER_S,
                 evaluations=sum(v * PER_SEQ_S[p] for p, v in n["evals"].items()),
                 hvp=n["hvps"] * HVP_S, loads_steps=LOAD_S)
    return terms, sum(terms.values())


def process2_seconds():
    """Process 2 with its two train.py runs (sec. 13 I) and its two HVP trials on 16 sequences, each as one process-1
    HVP (HVP_S; sec. 16 J2)."""
    return PROCESS2_H * 3600 + P2_HVP_TRIALS * HVP_S


def job_seconds(s=Settings()):
    """One job: two full checkpoints, the timing probe, the first compile, one later compile per checkpoint of
    process 1 (sec. 13 Q1), process 2."""
    _, ck = checkpoint_seconds(s)
    n_p1 = len(P5_STEPS) + 1
    terms = dict(full=len(P5_STEPS) * ck, timing=TIMING_H * 3600, cold=COLD_S, warm=n_p1 * WARM_S,
                 process2=process2_seconds())
    return terms, sum(terms.values())


def time_text(cap):
    """--time: cap + 15 min, rounded up to the minute."""
    minutes = math.ceil(round(cap * 60 + MARGIN_MIN, 6))
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def scan_settings():
    return Settings(**SCAN)


def scan_job_seconds():
    """One scan job (spec 9-1 sec. 18.1): two full checkpoints, the first compile, one later compile per checkpoint."""
    _, ck = checkpoint_seconds(scan_settings())
    terms = dict(full=len(P5_STEPS) * ck, cold=COLD_S, warm=len(P5_STEPS) * WARM_S)
    return terms, sum(terms.values())


def det_checkpoint_seconds(mode):
    """One checkpoint of process D or N (spec 9-1 sec. 19), in seconds: the gradients of every probe computation
    (x DET_GRAD_FACTOR in D), L_E(w) twice in bf16 and fp32 (bf16 x DET_BF16_EVAL_FACTOR in D), the loads and steps,
    one Delta file per probe; in D the memmap reads of every gathered sequence (each probe's batch once, each
    evaluation of L_E(w) in full)."""
    s = DET
    grad = DET_REPEATS * s["n_probes"] * sum(s["grid"]) * SEQ_LEN / TOKENS_PER_S
    bf16 = PER_SEQ_S["bf16"] * (DET_BF16_EVAL_FACTOR if mode == "D" else 1.0)
    terms = dict(gradients=grad * (DET_GRAD_FACTOR if mode == "D" else 1.0),
                 evaluations=2 * s["e_sel"] * (bf16 + PER_SEQ_S["fp32"]), loads_steps=LOAD_S,
                 delta_files=s["n_probes"] * len(s["grid"]) * DELTA_IO_S)
    if mode == "D":
        terms["memmap_reads"] = (s["n_probes"] * sum(s["grid"]) + 2 * 2 * s["e_sel"]) * MEMMAP_S_PER_SEQ
    return terms, sum(terms.values())


def det_job_seconds():
    """One deterministic-probe job: process D, then process N, each with its first compile and one later compile per
    checkpoint; N also reads train.bin into memory once."""
    terms = {}
    for mode in ("D", "N"):
        _, ck = det_checkpoint_seconds(mode)
        terms[mode] = COLD_S + len(P5_STEPS) * (WARM_S + ck)
    terms["N"] += TRAIN_TOKENS * 2 / READ_BYTES_PER_S
    return terms, sum(terms.values())


JOB_SECONDS = dict(cost=lambda: job_seconds(), scan=scan_job_seconds, det=det_job_seconds)


def estimate(job="cost"):
    """(estimate, cap) of one job of the cost job, the scan or the deterministic-probe check in GPU-hours, rounded up
    to 0.01; the same for every method (sec. 6)."""
    _, seconds = JOB_SECONDS[job]()
    est = up(seconds / 3600)
    return est, up(CAP_FACTOR * est)


def checkpoint_estimates():
    """GPU-hours per checkpoint kind, for the ledger: a full checkpoint with its later compile, the timing checkpoint
    with its later compile, and for each checkpoint of process 2 half of process 2 and of the job's first compile
    (process 2 runs first). Two full, one timing and two deterministic checkpoints sum to the job's estimate. D and N:
    half of that process (spec 9-1 sec. 19)."""
    _, ck = checkpoint_seconds()
    det, _ = det_job_seconds()
    return dict(full=(ck + WARM_S) / 3600, timing=TIMING_H + WARM_S / 3600,
                deterministic=(process2_seconds() + COLD_S) / 3600 / len(R1_STEPS),
                **{mode: det[mode] / 3600 / len(P5_STEPS) for mode in ("D", "N")})


def job_name(method, job="cost"):
    """The Slurm job name: exp02-probe-9A[-scan|-det]-<method> (spec 9-1 sec. 4.5, 18.1, 19)."""
    return f"{GROUP}-{method}" if job == "cost" else f"{GROUP}-{job}-{method}"


def plan(sacct_text, methods, job="cost"):
    """(lines, submits): every term of the row total (spec 9-1 sec. 4.7: the SU of every sacct row whose JobName starts
    with exp02-, elapsed x 2, plus the caps of the planned jobs, <= 360 SU), and the jobs to submit. RunsError if the
    total is over the limit or sacct cannot be read. job: cost, scan or det (sec. 18.2: the same row)."""
    try:
        rows = R.parse_sacct(sacct_text)
        spent_rows = [(j, n, s, R.elapsed_hours(e) * SU_PER_GPU_HOUR) for j, n, s, e in rows if n.startswith("exp02-")]
    except R.RunsError as e:
        raise RunsError(str(e)) from None
    est, cap = estimate(job)
    wall = time_text(cap)
    lines = [f"spent {j} {n} {s} {su:.2f} SU" for j, n, s, su in spent_rows]
    spent = sum(r[3] for r in spent_rows)
    _, seconds = JOB_SECONDS[job]()
    for m in methods:
        lines.append(f"job {job_name(m, job)}: estimate {est:.2f} GPU-h ({seconds / 3600:.4f} unrounded), cap "
                     f"{cap:.2f} GPU-h, --time {wall}")
    planned = len(methods) * cap * SU_PER_GPU_HOUR
    total = spent + planned
    lines.append(f"total: spent {spent:.2f} SU (exp02- rows since {SACCT_START}) + planned caps {planned:.2f} SU = "
                 f"{total:.2f} SU (limit {LIMIT_SU:.0f} SU)")
    lines.append(f"estimate of the planned jobs: {len(methods) * est:.2f} GPU-h = "
                 f"{len(methods) * est * SU_PER_GPU_HOUR:.2f} SU")
    if total > LIMIT_SU + 1e-9:
        raise RunsError("\n".join(lines + [f"refused: {total:.2f} SU > {LIMIT_SU:.0f} SU"]))
    return lines, [f"submit {job_name(m, job)} {wall}" for m in methods]


# ----------------------------------------------------------------------------- commands

def put(argv, option, value=None):
    """argv with option set to value (value None: a flag): replaced where it is, else added at the end; never twice."""
    at = [i for i, a in enumerate(argv) if a == option]
    if len(at) > 1 or (value is not None and at and at[0] + 1 >= len(argv)):
        raise RunsError(f"{option} appears {len(at)} times in R1's command, or has no value")
    if value is None:
        return argv if at else argv + [option]
    if at:
        return argv[:at[0] + 1] + [value] + argv[at[0] + 2:]
    return argv + [option, value]


def out_dir(job_id, prj=None, job="cost"):
    """$PROJECT/exp02/probe9A[_scan|_det]/<job id> (spec 9-1 sec. 18.1, 19)."""
    return f"{prj or project()}/exp02/probe9A{'' if job == 'cost' else '_' + job}/{job_id}"


def t2_tag(u):
    return f"t2u{u}"


def t2_argv(method, u, job_id, prj=None):
    """The GPU T2 run (spec 9-1 sec. 7, 13 I): R1's command (p3c7_runs.train_argv) resumed at u for one update, with
    only arguments of RESUME_MAY_DIFFER changed (train.py 80-83): run tag, checkpoint and ledger directories under the
    job's output, --max-steps u + 1, --resume, --no-wandb, --no-data-in-memory, est and cap. --experiment exp01 and
    --wandb-group exp01-pilot-P3C7 stay."""
    check_method(method)
    check_job(job_id)
    if u not in R1_STEPS:
        raise RunsError(f"GPU T2 runs at u in {R1_STEPS}, not {u}")
    prj = prj or project()
    out = out_dir(job_id, prj)
    argv = R.train_argv(r1_run(method), JOB1, None, prj)
    for option, value in (("--run-tag", t2_tag(u)), ("--ckpt-dir", f"{out}/t2"), ("--ledger-dir", f"{out}/ledger"),
                          ("--max-steps", str(u + 1)), ("--resume", r1_path(method, u, prj)),
                          ("--est-gpu-hours", T2_EST), ("--cap-gpu-hours", T2_CAP)):
        argv = put(argv, option, value)
    return put(put(argv, "--no-wandb"), "--no-data-in-memory")


def t2_run_id(method, u, job_id):
    return f"{run_name(R.GROUP, method, R.B, float(R.OT), R.SEED)}_j{job_id}_{t2_tag(u)}"


def t2_final(method, u, job_id, prj=None):
    return f"{out_dir(job_id, prj)}/t2/{t2_run_id(method, u, job_id)}/final.pt"


def probe_argv(process, method, job_id, start, prj=None):
    """The probe_9a.py command of one process (spec 9-1 sec. 4.5, 6, 13)."""
    check_method(method)
    check_job(job_id)
    if process not in ("1", "2"):
        raise RunsError(f"process {process!r} is not 1 or 2")
    if not (start == "<start>" or start.isdigit()):
        raise RunsError(f"job start {start!r} is not seconds since the epoch")
    prj = prj or project()
    est, cap = estimate()
    cks = checkpoints(method, prj)
    argv = [f"{prj}/envs/soap/bin/python", f"{DIR}/probe_9a.py", "--process", process, "--out", out_dir(job_id, prj),
            "--ledger-dir", f"{prj}/ledger/runs", "--wandb-group", GROUP, "--est-gpu-hours", f"{est:.2f}",
            "--cap-gpu-hours", f"{cap:.2f}", "--job-start", start]
    if process == "2":
        argv += ["--checkpoints", *[c.path for c in cks if c.kind == "deterministic"],
                 "--t2-final", *[f"{u}={t2_final(method, u, job_id, prj)}" for u in R1_STEPS]]
        return argv
    s = COST
    b, c, n, prec = s["big_eval"]
    return argv + ["--timing", next(c_.path for c_ in cks if c_.kind == "timing"), "--timing-b", str(s["timing_b"]),
                   "--checkpoints", *[c_.path for c_ in cks if c_.kind == "full"],
                   "--grid", *map(str, s["grid"]), "--n-sel", str(s["n_sel"]), "--n-held", str(s["n_held"]),
                   "--c", *s["c"], "--matrices", *s["matrices"], "--e-sel", str(s["e_sel"]),
                   "--e-eval", str(s["e_eval"]), "--g", str(s["g"]), "--h", str(s["h"]),
                   "--hvp-chunk", str(HVP_CHUNK), "--b-ref", str(s["b_ref"]), "--n-ref", str(s["n_ref"]),
                   "--precisions", *s["precisions"], "--wd-off-b", *map(str, s["wd_off_b"]),
                   "--big-eval", str(b), c, str(n), prec]


def check_argv(process, method, prj=None):
    """probe_9a.py --check-only with the job's arguments; the job id is not known yet (sec. 14 S2)."""
    return probe_argv(process, method, "<jobid>", "0", prj) + ["--check-only", "--job-id", "<jobid>"]


def head_argv(process, method, job_id, start, job, prj):
    """The probe_9a.py arguments every process has (sec. 4.5), for the scan or the deterministic-probe check."""
    check_method(method)
    check_job(job_id)
    if not (start == "<start>" or start.isdigit()):
        raise RunsError(f"job start {start!r} is not seconds since the epoch")
    est, cap = estimate(job)
    return [f"{prj}/envs/soap/bin/python", f"{DIR}/probe_9a.py", "--process", process, "--out",
            out_dir(job_id, prj, job), "--ledger-dir", f"{prj}/ledger/runs", "--wandb-group",
            SCAN_GROUP if job == "scan" else DET_GROUP, "--est-gpu-hours", f"{est:.2f}", "--cap-gpu-hours",
            f"{cap:.2f}", "--job-start", start, "--checkpoints", *[c.path for c in scan_checkpoints(method, prj)]]


def scan_argv(method, job_id, start, prj=None):
    """The process-1 command of the c-hat scan (spec 9-1 sec. 18.1); no --timing, no G, HVP or wd_off."""
    prj = prj or project()
    s = SCAN
    b, c, n, prec = s["big_eval"]
    return head_argv("1", method, job_id, start, "scan", prj) + [
        "--grid", *map(str, s["grid"]), "--n-sel", str(s["n_sel"]), "--n-held", str(s["n_held"]), "--c", *s["c"],
        "--matrices", *s["matrices"], "--e-sel", str(s["e_sel"]), "--e-eval", str(s["e_eval"]), "--g", str(s["g"]),
        "--h", str(s["h"]), "--b-ref", str(s["b_ref"]), "--n-ref", str(s["n_ref"]), "--precisions", *s["precisions"],
        "--wd-off-b", *map(str, s["wd_off_b"]), "--big-eval", str(b), c, str(n), prec]


def det_argv(process, method, job_id, start, prj=None):
    """The command of process D or N of the deterministic-probe check (spec 9-1 sec. 19); both read and write the Delta
    files under <out>/delta."""
    if process not in ("D", "N"):
        raise RunsError(f"process {process!r} is not D or N")
    prj = prj or project()
    s = DET
    return head_argv(process, method, job_id, start, "det", prj) + [
        "--grid", *map(str, s["grid"]), "--n-probes", str(s["n_probes"]), "--e-sel", str(s["e_sel"]),
        "--matrices", *s["matrices"], "--delta-dir", f"{out_dir(job_id, prj, 'det')}/delta"]


def job_check_argv(job, process, method, prj=None):
    """--check-only with the scan's or the check's arguments (sec. 14 S2, 18.2)."""
    argv = scan_argv(method, "<jobid>", "0", prj) if job == "scan" else det_argv(process, method, "<jobid>", "0", prj)
    return argv + ["--check-only", "--job-id", "<jobid>"]


def files(job_id, method):
    """[(path in the copy, source on Bridges-2)]: sacct, the job log, per process its log and summary, per checkpoint
    its rows and its ledger, and the two GPU T2 runs' ledgers and logs. The GPU T2 final.pt files stay on Ocean (spec
    9-1 sec. 13)."""
    check_method(method)
    check_job(job_id)
    prj = R.PROJECT
    out = out_dir(job_id, prj)
    name = f"exp02-probe-9A-{method}"
    rows = [("sacct.txt", f"sacct -X -P -S {SACCT_START} -o JobID,JobName,State,ExitCode,Elapsed,NodeList"),
            (f"slurm/{name}-{job_id}.out", f"~/soap-cbs/logs/{name}-{job_id}.out")]
    for p in ("2", "1"):
        rows += [(f"process{p}.json", f"{out}/process{p}.json"), (f"process{p}.log", f"{out}/process{p}.log")]
    for ck in checkpoints(method, prj):
        rid = probe_run_id(method, ck, job_id)
        rows += [(f"rows/{rid}.jsonl", f"{out}/{rid}.jsonl"), (f"ledger/{rid}.json", f"{prj}/ledger/runs/{rid}.json")]
    for u in R1_STEPS:
        rid = t2_run_id(method, u, job_id)
        rows += [(f"t2/{rid}.json", f"{out}/ledger/{rid}.json"), (f"t2/t2u{u}.log", f"{out}/t2u{u}.log")]
    return rows


def job_files(job_id, method, job):
    """The copy of a scan or deterministic-probe job: sacct, the job log, per process its log and summary, per
    checkpoint (and process) its rows and ledger; for the check the .sha256 of every Delta file (the files themselves,
    12.85 GB, stay on Ocean)."""
    check_method(method)
    check_job(job_id)
    prj = R.PROJECT
    out = out_dir(job_id, prj, job)
    name = job_name(method, job)
    rows = [("sacct.txt", f"sacct -X -P -S {SACCT_START} -o JobID,JobName,State,ExitCode,Elapsed,NodeList"),
            (f"slurm/{name}-{job_id}.out", f"~/soap-cbs/logs/{name}-{job_id}.out")]
    procs = ("1",) if job == "scan" else ("D", "N")
    for p in procs:
        rows += [(f"process{p}.json", f"{out}/process{p}.json"), (f"process{p}.log", f"{out}/process{p}.log")]
    for p in procs:
        for ck in scan_checkpoints(method, prj):
            rid = probe_run_id(method, ck, job_id, SCAN_GROUP if job == "scan" else DET_GROUP,
                               None if job == "scan" else p)
            rows += [(f"rows/{rid}.jsonl", f"{out}/{rid}.jsonl"),
                     (f"ledger/{rid}.json", f"{prj}/ledger/runs/{rid}.json")]
    if job == "det":
        for ck in scan_checkpoints(method, prj):
            for b in DET["grid"]:
                for i in range(DET["n_probes"]):
                    f = f"u{ck.u}_B{b}_i{i}.pt.sha256"
                    rows.append((f"delta/{f}", f"{out}/delta/{f}"))
    return rows


def job_main(job, argv):
    """probe_9a_runs.py scan ... and det ...: the commands of the scan and of the deterministic-probe check."""
    methods_of = lambda ms: ms or list(METHODS)
    if argv[:1] == ["checkpoints"] and len(argv) == 2:
        print("\n".join(c.path for c in scan_checkpoints(argv[1])))
    elif job == "scan" and argv[:1] == ["argv"] and len(argv) == 4:
        print("\n".join(scan_argv(argv[1], argv[2], argv[3])))
    elif job == "det" and argv[:1] == ["argv"] and len(argv) == 5:
        print("\n".join(det_argv(argv[1], argv[2], argv[3], argv[4])))
    elif job == "scan" and argv[:1] == ["checkargv"] and len(argv) == 2:
        print("\n".join(job_check_argv("scan", "1", check_method(argv[1]))))
    elif job == "det" and argv[:1] == ["checkargv"] and len(argv) == 3:
        print("\n".join(job_check_argv("det", argv[1], check_method(argv[2]))))
    elif argv[:1] == ["plan"]:
        methods = methods_of(argv[1:])
        for m in methods:
            check_method(m)
        if len(set(methods)) != len(methods):
            raise RunsError("a method is listed twice")
        lines, submits = plan(sys.stdin.read(), methods, job)
        print("\n".join(lines + submits))
    elif argv[:1] == ["files"] and len(argv) == 3:
        print("\n".join(f"{a}\t{b}" for a, b in job_files(argv[1], argv[2], job)))
    else:
        raise RunsError(f"usage: {job} checkpoints <method> | "
                        + ("argv <method> <jobid> <start> | checkargv <method>" if job == "scan" else
                           "argv D|N <method> <jobid> <start> | checkargv D|N <method>")
                        + " | plan [<method> ...] | files <jobid> <method>")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv[:1] in (["scan"], ["det"]):
            job_main(argv[0], argv[1:])
        elif argv[:1] == ["checkpoints"] and len(argv) == 2:
            print("\n".join(c.path for c in checkpoints(argv[1])))
        elif argv[:1] == ["argv"] and len(argv) == 5:
            print("\n".join(probe_argv(argv[1], argv[2], argv[3], argv[4])))
        elif argv[:1] == ["checkargv"] and len(argv) == 3:
            print("\n".join(check_argv(argv[1], argv[2])))
        elif argv[:1] == ["t2argv"] and len(argv) == 4:
            print("\n".join(t2_argv(argv[1], int(argv[2]), argv[3])))
        elif argv[:1] == ["t2final"] and len(argv) == 4:
            check_job(argv[3])
            print(t2_final(check_method(argv[1]), int(argv[2]), argv[3]))
        elif argv[:1] == ["plan"]:
            methods = argv[1:] or list(METHODS)
            for m in methods:
                check_method(m)
            if len(set(methods)) != len(methods):
                raise RunsError("a method is listed twice")
            lines, submits = plan(sys.stdin.read(), methods)
            print("\n".join(lines + submits))
        elif argv[:1] == ["files"] and len(argv) == 3:
            print("\n".join(f"{a}\t{b}" for a, b in files(argv[1], argv[2])))
        else:
            raise RunsError("usage: checkpoints <method> | argv <process> <method> <jobid> <start> | "
                            "checkargv <process> <method> | "
                            "t2argv <method> <u> <jobid> | t2final <method> <u> <jobid> | plan [<method> ...] | "
                            "files <jobid> <method>")
    except (RunsError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
