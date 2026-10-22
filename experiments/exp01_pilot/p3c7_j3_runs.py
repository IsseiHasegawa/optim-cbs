"""P3-C7 job 3 (P3C7-C2) run list and budget (spec 3-18 sec. 2-4, with the implementation-plan review of 2026-10-22;
README "P3-C7 job 3 (P3C7-C2): where the KL-SOAP resume difference arises: setup"): the one source of job 3's runs and
their train.py commands, used by p3c7_j3_submit.sh, p3c7_j3.sbatch, p3c7_j3_compare.py and p3c7_j3_check.py. Standard
library only, so that it runs on a Bridges-2 login node with any Python 3; it imports p3c7_runs and changes nothing
there.

  python p3c7_j3_runs.py rows                              the six runs with est, cap and --time
  python p3c7_j3_runs.py runs <job 3 id> <job 1 id>        one line per run: n, tag, resume source or -, environment
                                                           or -
  python p3c7_j3_runs.py argv <n> <job 3 id> <job 1 id>    the command of run n, one argument per line
  python p3c7_j3_runs.py files <job 3 id>                  the files a copy of job 3 holds or lists as absent (21)
  python p3c7_j3_runs.py budget                            the budget of the submission (sacct rows on stdin)
  python p3c7_j3_runs.py sums <job 1 id> <file>            job 1's four KL-SOAP lines of the checksum file (G13)
runs and argv take $PROJECT from the environment (the paths of the job); p3c7_j3_check.py builds the same commands with
p3c7_runs.PROJECT, so that a job run under another $PROJECT does not match. A job id may be the placeholder <jobid> or
<job1id> of a DRY_RUN. sacct rows: as p3c7_runs.py budget reads them.

Every command starts from p3c7_runs.train_argv of job 1's KL-SOAP R1 (S3: R3) and takes the values of spec 3-18 sec. 2:
an option already in it gets the new value, one that is not is added at the end, and no option appears twice. S1 and S3
run under `env TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0`, so that the logged command line shows it. p3c7_runs.run_seconds
reads the run list of jobs 0-2 (TAGS), so cost_seconds below writes the same formula for any first and last update;
est, cap, --time, expected use and storage of sec. 2 are written below and checked when the module is loaded. Any
error exits 1.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3c7_runs as R  # noqa: E402

REPO = R.REPO
JOB_NAME = "exp01-P3C7-j3"
METHOD = "klsoap"
ENV_S = "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0"  # S1 and S3 only (README "Runs", spec 3-18 sec. 8 Q2 (a))
# README "Runs": n, tag, job 1's run whose command it starts from, --save-every and --max-steps (None: as that run),
# resume source (tag, whose job) or None, and whether the S environment is set.
RUNS3 = (dict(n=1, tag="Z", base="R1", save_every=0, max_steps=375, resume=("R1", "job 1"), env=False),
         dict(n=2, tag="Y0", base="R1", save_every=375, max_steps=376, resume=None, env=False),
         dict(n=3, tag="Y1", base="R1", save_every=376, max_steps=381, resume=None, env=False),
         dict(n=4, tag="Y3", base="R1", save_every=376, max_steps=381, resume=("R1", "job 1"), env=False),
         dict(n=5, tag="S1", base="R1", save_every=None, max_steps=None, resume=None, env=True),
         dict(n=6, tag="S3", base="R3", save_every=None, max_steps=None, resume=("S1", "this job"), env=True))
# Spec 3-18 sec. 2 and README "Cost and budget", written out (checked by check_table).
EST_CAP = dict(Z=("0.16", "0.23"), Y0=("0.09", "0.14"), Y1=("0.09", "0.14"), Y3=("0.02", "0.03"), S1=("0.10", "0.15"),
               S3=("0.03", "0.04"))
CAPS_GPU_H, TIME, EXPECTED_SU, N_FILES, STORAGE_GB = "0.73", "01:09:00", "1.09", 26, "19.4"
RESERVE_SU = 0.0  # P5 has ended (spec 3-18 sec. 4)
# The checksum file of job 1's checkpoints (spec 3-18 G13): written at 03:25 EDT on 2026-10-22 in
# $PROJECT/exp01/P3C7/ckpt as `<sha256>  <run_id>/<file>` lines, R0, R1 and R3 final.pt and R1 step_0000375.pt per
# method; its SHA-256 is that of notebook 2026-10-22 (implementation-plan review, Q2).
SUMS_FILE = "sha256_job1_ckpt_before_job2.txt"
SUMS_SHA256 = "091ef3f085fc5a46453998ac445bd9107c1f967a70e4b0a693820ab9c11d7002"
SUM_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")
ROW_COLUMNS = ("n", "tag", "base", "save_every", "max_steps", "resume_source", "environment", "updates", "est_gpu_h",
               "cap_gpu_h")


def run_of(n):
    found = [r for r in RUNS3 if r["n"] == n]
    if not found:
        raise R.RunsError(f"job 3 has no run {n}")
    return found[0]


def find(tag):
    return next(r for r in RUNS3 if r["tag"] == tag)


def base_run(run):
    """Job 1's KL-SOAP run whose command the run starts from."""
    return R.find_run(1, METHOD, run["base"])


def save_every(run):
    return R.TAGS[run["base"]][1] if run["save_every"] is None else run["save_every"]


def max_steps(run):
    """--max-steps, or S when it is not given (train.py 1116-1117 saves S as max_steps)."""
    return run["max_steps"] or R.S


def updates(run):
    """(first, last) update of the run's process; Z has none (first = last + 1)."""
    return (R.RESUME_STEP + 1 if run["resume"] else 1), max_steps(run)


def eval_points(run):
    first, last = updates(run)
    return tuple(u for u in R.EVAL_POINTS if first <= u <= last)


def saves(run):
    """The step_*.pt updates of the run (train.py 1349-1350; final.pt not included)."""
    first, last = updates(run)
    every = save_every(run)
    return tuple(u for u in range(first, last + 1) if every and u % every == 0 and u < last)


def cost_seconds(n, method, first, last, every):
    """The formula of p3c7_runs.run_seconds (F14 upper ends, 7x) for a run of updates first..last, seconds."""
    startup = R.COLD_S if n == 1 else R.WARM_S
    train = R.SLOWDOWN * (last - first + 1) * R.B * R.L / R.TPS[method]
    points = [u for u in R.EVAL_POINTS if first <= u <= last]
    n_saves = len([u for u in range(first, last + 1) if every and u % every == 0 and u < last])
    subset = 0.0 if last in R.EVAL_POINTS else R.SUBSET_S  # train.py: a point evaluated at the last step gives it
    return startup + train + len(points) * R.POINT_S + subset + R.FINAL_S + (n_saves + 1) * R.SAVE_S


def run_seconds(run):
    first, last = updates(run)
    return cost_seconds(run["n"], METHOD, first, last, save_every(run))


def est_cap(run):
    hours = run_seconds(run) / 3600
    return f"{R.up(hours):.2f}", f"{R.up(1.5 * hours):.2f}"


def job_seconds():
    """The expected use of job 3: its runs and the comparison (spec 3-18 sec. 2)."""
    return sum(run_seconds(r) for r in RUNS3) + R.COMPARE_S


def expected_su():
    return R.SU_PER_GPU_HOUR * job_seconds() / 3600


def caps_centi():
    return sum(R.centi(est_cap(r)[1]) for r in RUNS3)


def time_text():
    """--time: the sum of the caps + 10 min + 15 min, rounded up to the minute (integer arithmetic)."""
    seconds = caps_centi() * 36 + (R.COMPARE_MIN + R.MARGIN_MIN) * 60
    minutes = -(-seconds // 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def n_files():
    """step_*.pt and final.pt files the job writes."""
    return sum(len(saves(r)) + 1 for r in RUNS3)


def storage_gb():
    return n_files() * R.FINAL_PT_MB[METHOD] / 1000


def check_table():
    """The written values of spec 3-18 sec. 2 against the formulas above."""
    got = dict(est_cap={r["tag"]: est_cap(r) for r in RUNS3}, caps=f"{caps_centi() / 100:.2f}", time=time_text(),
               expected=f"{expected_su():.2f}", files=n_files(), storage=f"{storage_gb():.1f}")
    want = dict(est_cap=EST_CAP, caps=CAPS_GPU_H, time=TIME, expected=EXPECTED_SU, files=N_FILES, storage=STORAGE_GB)
    if got != want:
        raise R.RunsError(f"spec 3-18 sec. 2 values {want}; computed {got}")


check_table()


# ----------------------------------------------------------------------------- commands

def run_id(run, job_id):
    """train.py's run_id: exp01-pilot-P3C7_klsoap_B64_ot0.04_s101_j<job 3 id>_<tag>."""
    return R.run_id(dict(method=METHOD, tag=run["tag"]), job_id)


def resume_path(run, job_id, job1_id, project):
    if run["resume"] is None:
        return None
    tag, whose = run["resume"]
    if whose == "job 1":
        src = R.run_id(R.find_run(1, METHOD, tag), R.check_id(job1_id, "<job1id>"))
    else:
        src = run_id(find(tag), R.check_id(job_id, "<jobid>"))
    return f"{R.ckpt_dir(project)}/{src}/step_{R.RESUME_STEP:07d}.pt"


def put(argv, option, value):
    """argv with option set to value: replaced where it is, else added at the end; never twice."""
    at = [i for i, a in enumerate(argv) if a == option]
    if len(at) > 1 or (at and at[0] + 1 >= len(argv)):
        raise R.RunsError(f"{option} appears {len(at)} times in job 1's command, or has no value")
    if at:
        return argv[:at[0] + 1] + [value] + argv[at[0] + 2:]
    return argv + [option, value]


def train_argv(run, job_id, job1_id, project):
    """The command of a run (README "Runs"): job 1's KL-SOAP R1 or R3 command with the values of spec 3-18 sec. 2."""
    R.check_id(job_id, "<jobid>")
    R.check_id(job1_id, "<job1id>")
    argv = R.train_argv(base_run(run), job1_id, None, project)
    est, cap = est_cap(run)
    values = [("--run-tag", run["tag"]), ("--cap-gpu-hours", cap), ("--est-gpu-hours", est)]
    if run["save_every"] is not None:
        values.append(("--save-every", str(run["save_every"])))
    if run["max_steps"] is not None:
        values.append(("--max-steps", str(run["max_steps"])))
    path = resume_path(run, job_id, job1_id, project)
    if path is not None:
        values.append(("--resume", path))
    for option, value in values:
        argv = put(argv, option, value)
    options = [a for a in argv if a.startswith("--")]
    if len(options) != len(set(options)):
        raise R.RunsError(f"run {run['tag']}: an option appears twice")
    return (["env", ENV_S] if run["env"] else []) + argv


def saved_args(run, job_id, job1_id, project):
    """The saved arguments a checkpoint of the run must hold (spec 3-18 sec. 2)."""
    return dict(run_id=run_id(run, job_id), run_tag=run["tag"], max_steps=max_steps(run), save_every=save_every(run),
                save_final=True, diag_every=R.TAGS[run["base"]][2],
                resume=resume_path(run, job_id, job1_id, project))


def compare_argv(job_id, job1_id, project):
    """The p3c7_j3_compare.py command at the end of job 3."""
    return [f"{project}/envs/soap/bin/python", "experiments/exp01_pilot/p3c7_j3_compare.py",
            R.check_id(job_id, "<jobid>"), R.check_id(job1_id, "<job1id>")]


def files(job_id):
    """[(relative path in the copy, source on Bridges-2)]: the files a copy of job 3 must hold or list in absent.txt
    (as p3c7_runs.files): sacct.txt, the job log, the compare JSON, and per run the ledger, eval_curve.jsonl and
    grad_norms.npy."""
    R.check_id(job_id, "<jobid>")
    out = [("sacct.txt", f"sacct -X -P -S {R.SACCT_START} -o JobID,JobName,State,ExitCode,Elapsed,NodeList"),
           (f"slurm/{JOB_NAME}-{job_id}.out", f"~/soap-cbs/logs/{JOB_NAME}-{job_id}.out"),
           (f"compare_{job_id}.json", R.compare_json(R.PROJECT, job_id))]
    for r in RUNS3:
        rid = run_id(r, job_id)
        out += [(f"ledger/{rid}.json", f"{R.PROJECT}/ledger/runs/{rid}.json"),
                (f"ckpt/{rid}/eval_curve.jsonl", f"{R.ckpt_dir(R.PROJECT)}/{rid}/eval_curve.jsonl"),
                (f"ckpt/{rid}/grad_norms.npy", f"{R.ckpt_dir(R.PROJECT)}/{rid}/grad_norms.npy")]
    return out


def sums_lines(data, job1_id, sha256=SUMS_SHA256):
    """Job 1's four KL-SOAP lines of the checksum file, in its order (R0, R1, R3 final.pt, R1 step_0000375.pt), after
    the whole file's SHA-256 is checked: each of the four paths exactly once, and no line of another method."""
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise R.RunsError(f"the checksum file has SHA-256 {got}; {sha256} expected (notebook 2026-10-22)")
    R.check_id(job1_id, None)
    want = [f"{R.run_id(R.find_run(1, METHOD, tag), job1_id)}/{name}" for tag, name in
            (("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"), ("R1", f"step_{R.RESUME_STEP:07d}.pt"))]
    found = {p: [] for p in want}
    for line in data.decode().splitlines():
        m = SUM_LINE.fullmatch(line.strip())
        if m and m[2] in found:
            found[m[2]].append(line.strip())
    bad = [f"{p} ({len(v)} lines)" for p, v in found.items() if len(v) != 1]
    if bad:
        raise R.RunsError(f"the checksum file must hold each of job 1's four KL-SOAP files once: {', '.join(bad)}")
    out = [found[p][0] for p in want]
    prefix = f"{R.GROUP}_{METHOD}_"
    if any(not SUM_LINE.fullmatch(x)[2].startswith(prefix) for x in out):
        raise R.RunsError("a selected line is not of a KL-SOAP run")
    return out


# ----------------------------------------------------------------------------- budget (spec 3-18 sec. 4)

def budget(sacct):
    """The pilot rule of submitting job 3: use so far from sacct (every row whose name begins with a COUNTED prefix,
    in any state, as p3c7_runs.budget counts it) + job 3's expected use + the reserve (0: P5 has ended) <= 125 SU."""
    used = [(name, R.elapsed_hours(e)) for _, name, _, e in sacct if name.startswith(R.COUNTED)]
    use = R.USE_P1_P3 + R.SU_PER_GPU_HOUR * sum(h for _, h in used)
    expected = expected_su()
    total = use + expected + RESERVE_SU
    return dict(use=dict(constant_p1_p3=R.USE_P1_P3, sacct_rows=len(used), sacct_gpu_hours=sum(h for _, h in used),
                         total=use),
                expected=expected, reserve=RESERVE_SU, total=total, limit=R.PILOT_LIMIT, passes=total <= R.PILOT_LIMIT)


def plan(sacct):
    """(lines to print, passes) of the submission."""
    res = budget(sacct)
    u = res["use"]
    ok = "PASS" if res["passes"] else "FAIL"
    lines = ["# p3c7_j3_runs.py budget",
             f"use: {u['constant_p1_p3']:.2f} (P1-P3) + 2 x {u['sacct_gpu_hours']:.4f} GPU-h ({u['sacct_rows']} sacct "
             f"rows {', '.join(R.COUNTED)}) = {u['total']:.2f} SU",
             f"expected use of job 3 (7x, with the comparison of {R.COMPARE_S} s): {res['expected']:.2f} SU",
             f"reserve: {res['reserve']:.2f} SU (P5 has ended; spec 3-18 sec. 4)",
             f"pilot rule: {u['total']:.2f} + {res['expected']:.2f} + {res['reserve']:.2f} = {res['total']:.2f} <= "
             f"{R.PILOT_LIMIT:.2f} SU: {ok}",
             f"budget: {'PASS' if res['passes'] else 'REFUSED'}",
             f"caps of job 3: {caps_centi() / 100:.2f} GPU-h = {2 * caps_centi() / 100:.2f} SU (budget layer 1: spent "
             "+ caps + reserve 295 against `projects`, README 1338)",
             f"storage: ~{storage_gb():.1f} GB of checkpoints on Ocean for job 3 ({n_files()} files of "
             f"{R.FINAL_PT_MB[METHOD]} MB); check the free space with projects",
             f"submit {JOB_NAME} {time_text()}"]
    return lines, res["passes"]


# ----------------------------------------------------------------------------- command line

def rows_text():
    lines = ["# p3c7_j3_runs.py rows", "# " + "\t".join(ROW_COLUMNS)]
    for r in RUNS3:
        first, last = updates(r)
        resume = f"{r['resume'][1]} {r['resume'][0]}" if r["resume"] else "-"
        lines.append("\t".join([str(r["n"]), r["tag"], f"job 1 {r['base']}", str(save_every(r)), str(max_steps(r)),
                                resume, ENV_S if r["env"] else "-", f"{first}-{last}", *est_cap(r)]))
    lines += [f"# est_unrounded {r['n']} {r['tag']} {run_seconds(r) / 3600!r}" for r in RUNS3]
    lines.append(f"# time {time_text()}")
    lines.append(f"# expected_su {expected_su():.2f} (7x, with the comparison of {R.COMPARE_S} s)")
    lines.append(f"# storage {storage_gb():.1f} GB ({n_files()} files)")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("rows", "runs", "argv", "files", "budget", "sums"))
    p.add_argument("form", nargs="*")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return 1 if e.code else 0
    f = args.form
    try:
        if args.command == "rows" and not f:
            print("\n".join(rows_text()))
        elif args.command == "runs" and len(f) == 2:
            job_id, job1 = R.check_id(f[0], "<jobid>"), R.check_id(f[1], "<job1id>")
            project = R.environ_project()
            for r in RUNS3:
                print("\t".join([str(r["n"]), r["tag"], resume_path(r, job_id, job1, project) or "-",
                                 ENV_S if r["env"] else "-"]))
        elif args.command == "argv" and len(f) == 3:
            run = run_of(R.int_arg(f[0], "run"))
            print("\n".join(train_argv(run, f[1], f[2], R.environ_project())))
        elif args.command == "files" and len(f) == 1:
            print("\n".join(f"{rel}\t{src}" for rel, src in files(f[0])))
        elif args.command == "budget" and not f:
            lines, passes = plan(R.parse_sacct(sys.stdin.read()))
            print("\n".join(lines))
            if not passes:
                print("ERROR: the budget rule refuses this submission", file=sys.stderr)
                return 1
        elif args.command == "sums" and len(f) == 2:
            try:
                data = Path(f[1]).read_bytes()
            except OSError as e:
                raise R.RunsError(f"{f[1]}: cannot be read: {e}") from None
            print("\n".join(sums_lines(data, f[0])))
        else:
            raise R.RunsError(f"usage: see python {Path(__file__).name} --help")
    except R.RunsError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
