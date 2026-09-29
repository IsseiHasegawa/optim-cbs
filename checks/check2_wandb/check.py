"""Check 2 of 2026-09-29 (W&B): evaluate the pass criteria written in checks/check2_wandb/*.sbatch.

Question: with W&B on, can the result of each run be followed in W&B, and does each W&B run point to the right
Slurm job, ledger record and commit? The jobs are the check-1 jobs with W&B on; the one change in the runs is
W&B on (group check2-wandb, working files in $PROJECT/wandb). Ledger and checkpoints: $PROJECT/checks/check2_wandb.
  2-A single.sbatch        one run, 300 steps
  2-B array.sbatch         4 array tasks, each the 2-A run
  2-C cap_seg1/2.sbatch    train.py stops itself (--cap-gpu-hours); a new job continues from the checkpoint
  2-D fail.sbatch          negative control: runs out of data at step 8
  2-E timeout.sbatch       stopped by the Slurm time limit (no ledger record expected, see check 1-C)

Criteria for every W&B run (2-A..2-E):
  - exactly one W&B run in group check2-wandb has the run id as its name
  - W&B config: ledger.slurm_job_id = the sacct job id; ledger.protocol_revision = the expected commit (not
    dirty) and = the ledger's protocol_revision (when the job has a ledger record)
  - the ledger's wandb_url points to this W&B run (when the job has a ledger record)
  - W&B working files: one run-*-<W&B id> directory under $PROJECT/wandb, none under the repository's wandb/
Per test: see the sbatch files. train.py logs train/loss at step 1 and at every 10th step (log_every 10).

Run on a login node after all jobs have ended (Terminal 1, in ~/soap-cbs). Reads sacct, the check-2 ledger,
the checkpoint directory, $PROJECT/wandb and the W&B API. W&B is only read: nothing in W&B is changed.
  $PROJECT/envs/soap/bin/python checks/check2_wandb/check.py --expect-commit <commit of the jobs> \
      --single K1 --array K2 --cap-seg1 K3 --cap-seg2 K4 --fail K5 --timeout K6
Read-only test of the W&B reading part on an existing run (before the jobs):
  $PROJECT/envs/soap/bin/python checks/check2_wandb/check.py --probe-run <W&B run id>

A job option that is left out is NOT RUN, which is not a pass. WAIT means W&B has not decided the state of a
run yet (2-E: W&B marks a run "crashed" some time after its process stopped; how long is not known): run the
checker again later. The exit code is 0 only if every criterion passed and there is no NOT RUN and no WAIT.
INFO lines are recorded but are not criteria. The result, with the train/loss history of every W&B run (for
the figure), is written as JSON under $PROJECT/checks/check2_wandb/.
"""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # checks/check2_wandb/check.py -> repository root
PROJECT = Path(os.environ.get("PROJECT", "."))
CHECK_DIR = PROJECT / "checks" / "check2_wandb"
WANDB_DIR = PROJECT / "wandb"  # WANDB_DIR in the sbatch files
ENTITY_PROJECT = "hasegawa01-allegheny-college/soap-cbs"
GROUP = "check2-wandb"

# Values fixed in the job files and in train.py (keep in sync with checks/check2_wandb/*.sbatch).
B, SEQ_LEN, MEASURE_SKIP = 256, 1024, 20
STEPS_SHORT = 300    # single.sbatch (2-A), array.sbatch (2-B)
STEPS_LONG = 8000    # cap_seg1/2.sbatch (2-C), timeout.sbatch (2-E)
ARRAY_TASKS = 4
LOG_EVERY = 10       # train.py: train/loss at step 1 and every 10th step
REL_TOL = 1e-9       # W&B train/loss vs ledger loss
TIME_LIMITS = {"chk2-single": "00:30:00", "chk2-array": "00:30:00", "chk2-cap-seg1": "00:15:00",
               "chk2-cap-seg2": "00:50:00", "chk2-fail": "00:20:00", "chk2-timeout": "00:15:00"}
SU_PER_GPU_HOUR_H100 = 2

FIELDS = ["JobID", "JobIDRaw", "JobName", "Partition", "QOS", "Account", "AllocTRES", "NodeList",
          "State", "ExitCode", "Submit", "Start", "End", "Elapsed", "Timelimit"]


# ----------------------------------------------------------------------------- inputs: sacct, ledger, git

def sacct_rows(job):
    """One row per allocation (-X); an array job id gives one row per task."""
    out = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "--format=" + ",".join(FIELDS)],
                         capture_output=True, text=True, check=True).stdout
    return [dict(zip(FIELDS, line.split("|"))) for line in out.splitlines() if line.strip()]


def load_ledger(path):
    """All records, and the line numbers that are not valid JSON."""
    records, bad = [], []
    if not Path(path).exists():
        return records, bad
    with open(path) as f:
        for i, line in enumerate(f, 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                bad.append(i)
    return records, bad


def ts(s):
    try:
        return datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None  # "Unknown", "None", ""


def seconds(elapsed):  # sacct Elapsed: [D-]HH:MM:SS
    days, _, hms = elapsed.rpartition("-")
    h, m, s = (float(x) for x in hms.split(":"))
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + s


def git_commit():
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


# ----------------------------------------------------------------------------- inputs: W&B (read only)

def logged_steps(after, upto):
    """Steps at which train.py logs train/loss among steps after+1 .. upto: step 1 and every 10th step."""
    return [s for s in range(after + 1, upto + 1) if s == 1 or s % LOG_EVERY == 0]


def loss_history(run):
    """([(step, loss)] of train/loss sorted by step, [steps whose row has train/loss None]).

    The W&B API (wandb 0.30.0, probe of run 8j9gvxwc on 2026-09-29) also returns a row for a step at which
    train/loss was not logged, with train/loss None: there, step 0, where train.py logs only the routing table.
    Such rows are not train/loss points; their steps are returned separately. Raises ValueError on a row without
    an integer _step, or with a train/loss that is neither None nor a number."""
    out, without = [], []
    for row in run.scan_history(keys=["train/loss"]):
        step, loss = row.get("_step"), row.get("train/loss")
        if isinstance(step, float) and step.is_integer():
            step = int(step)
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"unexpected W&B history row: {row!r}")
        if loss is None:
            without.append(step)
            continue
        if isinstance(loss, bool) or not isinstance(loss, (int, float)):
            raise ValueError(f"unexpected W&B history row: {row!r}")
        out.append((step, float(loss)))
    return sorted(out), sorted(without)


def summary_of(run):
    try:
        return dict(run.summary._json_dict)
    except AttributeError:
        return dict(run.summary)


def close(a, b):
    ok_types = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (a, b))
    return ok_types and abs(a - b) <= REL_TOL * max(abs(a), abs(b))


def steps_text(steps):
    return f"{len(steps)} points, steps {steps[0]}..{steps[-1]}" if steps else "no points"


def steps_diff(got, want):
    missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
    dup = len(got) - len(set(got))
    return (f"got {steps_text(got)}; expected {steps_text(want)}; missing {missing[:10]}"
            f"{'...' if len(missing) > 10 else ''}; extra {extra[:10]}{'...' if len(extra) > 10 else ''}; "
            f"duplicates {dup}")


class WandbView:
    """The W&B runs of group check2-wandb, read once."""

    def __init__(self):
        import wandb
        self.version = getattr(wandb, "__version__", None)
        self.runs = list(wandb.Api().runs(ENTITY_PROJECT, filters={"group": GROUP}))

    def named(self, name):
        return [r for r in self.runs if r.name == name]


# ----------------------------------------------------------------------------- report

class Report:
    def __init__(self):
        self.rows = []
        self.histories = {}  # label -> W&B run and its train/loss history (for the figure)
        self.expected_names = set()

    def check(self, group, name, ok, detail=""):
        self.rows.append(dict(group=group, check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
        return bool(ok)

    def info(self, group, name, detail):
        self.rows.append(dict(group=group, check=name, result="INFO", detail=str(detail)))

    def wait(self, group, name, detail):
        self.rows.append(dict(group=group, check=name, result="WAIT", detail=str(detail)))

    def not_run(self, group, why="no job id given"):
        self.rows.append(dict(group=group, check="job was run", result="NOT RUN", detail=why))


def commit_ok(rev, expected):
    return bool(rev) and not rev.endswith("-dirty") and (rev.startswith(expected) or expected.startswith(rev))


def add_all(rep, group, criteria):
    return all([rep.check(group, c, ok, d) for c, ok, d in criteria])


# ----------------------------------------------------------------------------- criteria: Slurm and ledger (as check 1)

def normal_run_criteria(row, by_job, name, steps, expected_commit):
    """Slurm and ledger criteria of a run that should finish normally (as check 1-A)."""
    out = [("sacct JobName " + name, row["JobName"] == name, row["JobName"]),
           ("sacct State COMPLETED", row["State"] == "COMPLETED", row["State"]),
           ("sacct ExitCode 0:0", row["ExitCode"] == "0:0", row["ExitCode"]),
           ("partition GPU-shared", row["Partition"] == "GPU-shared", row["Partition"]),
           ("time limit " + TIME_LIMITS[name], row["Timelimit"] == TIME_LIMITS[name], row["Timelimit"])]
    recs = by_job.get(row["JobIDRaw"], [])
    out.append(("exactly one ledger record for this job", len(recs) == 1, f"{len(recs)} record(s)"))
    if len(recs) == 1:
        r, t = recs[0], recs[0].get("throughput") or {}
        rev = str(r.get("protocol_revision"))
        out += [("ledger status complete", r.get("status") == "complete", r.get("status")),
                (f"steps_done = {steps}", t.get("steps_done") == steps, t.get("steps_done")),
                ("gpu_model contains H100", "H100" in str(r.get("gpu_model")), r.get("gpu_model")),
                ("protocol_revision = expected commit, not dirty", commit_ok(rev, expected_commit), rev)]
    return out


def run_info(rep, group, row, by_job):
    wait = (ts(row["Start"]) - ts(row["Submit"])) if ts(row["Start"]) and ts(row["Submit"]) else None
    sacct_su = seconds(row["Elapsed"]) / 3600 * SU_PER_GPU_HOUR_H100 if row["Elapsed"] else None
    rep.info(group, "sacct", f"job {row['JobID']} (raw {row['JobIDRaw']}), node {row['NodeList']}, "
                              f"AllocTRES {row['AllocTRES']}")
    rep.info(group, "times", f"submit {row['Submit']}, start {row['Start']}, end {row['End']}, wait {wait}, "
                             f"elapsed {row['Elapsed']}, SU from sacct elapsed x 2 = "
                             f"{sacct_su if sacct_su is None else round(sacct_su, 3)}")
    for r in by_job.get(row["JobIDRaw"], []):
        t = r.get("throughput") or {}
        rep.info(group, "ledger", f"run_id {r.get('run_id')}, status {r.get('status')}, steps_done "
                                  f"{t.get('steps_done')}, startup_s {t.get('startup_s')}, tokens_per_s "
                                  f"{t.get('tokens_per_s')}, failure_reason {r.get('failure_reason')}")


def one_row(rep, group, job, name):
    """The single sacct row of a non-array job, or None (reported as FAIL)."""
    try:
        rows = sacct_rows(job)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        rep.check(group, "sacct row found", False, repr(e))
        return None
    if not rep.check(group, "exactly one sacct row", len(rows) == 1, f"{len(rows)} row(s)"):
        return None
    if rows[0]["JobName"] != name:
        rep.check(group, "sacct JobName " + name + " (right job id?)", False, rows[0]["JobName"])
        return None
    return rows[0]


def the_record(by_job, row):
    recs = by_job.get(row["JobIDRaw"], [])
    return recs[0] if len(recs) == 1 else None


# ----------------------------------------------------------------------------- criteria: W&B

def wandb_run(rep, g, view, run_id):
    """The one W&B run named run_id in the group, or None (reported as FAIL)."""
    rep.expected_names.add(run_id)
    runs = view.named(run_id)
    if not rep.check(g, f"exactly one W&B run named {run_id} in group {GROUP}", len(runs) == 1,
                     f"{len(runs)} run(s)" + (": " + ", ".join(r.id for r in runs) if runs else "")):
        return None
    return runs[0]


def wandb_common(rep, g, run, row, rec, commit):
    """Criteria for every W&B run. rec is the job's ledger record, or None if there is none (2-E)."""
    led = dict(run.config).get("ledger") or {}
    rep.check(g, "W&B config ledger.slurm_job_id = sacct job id", str(led.get("slurm_job_id")) == row["JobIDRaw"],
              f"{led.get('slurm_job_id')} vs {row['JobIDRaw']}")
    rev = str(led.get("protocol_revision"))
    rep.check(g, "W&B config protocol_revision = expected commit, not dirty", commit_ok(rev, commit), rev)
    if rec is not None:
        rep.check(g, "W&B config protocol_revision = ledger protocol_revision", rev == str(rec.get("protocol_revision")),
                  f"{rev} vs {rec.get('protocol_revision')}")
        url = str(rec.get("wandb_url"))
        rep.check(g, "ledger wandb_url points to this W&B run", url.rstrip("/").endswith(f"/{ENTITY_PROJECT}/runs/{run.id}"),
                  url)
    local = sorted(str(p) for d in (WANDB_DIR / "wandb", WANDB_DIR) for p in d.glob(f"run-*-{run.id}") if p.is_dir())
    in_repo = sorted(str(p) for p in (REPO / "wandb").glob(f"run-*-{run.id}"))
    rep.check(g, "W&B working files: one run directory under $PROJECT/wandb", len(local) == 1, local)
    rep.check(g, "W&B working files: none in the repository", not in_repo, in_repo)
    rep.info(g, "W&B run", f"id {run.id}, name {run.name}, state {run.state}, "
                           f"job_type {getattr(run, 'job_type', None)}, url {run.url}")


def wandb_history(rep, g, label, run, expected):
    """Checks that train/loss is at exactly the expected steps (None = only record it). Returns the history."""
    try:
        hist, without = loss_history(run)
    except Exception as e:  # noqa: BLE001 - any API error is reported, not raised
        rep.check(g, "W&B train/loss history readable", False, repr(e))
        return None
    steps = [s for s, _ in hist]
    rep.histories[label] = dict(wandb_id=run.id, name=run.name, state=run.state, url=run.url,
                                steps=steps, loss=[v for _, v in hist], steps_without_loss=without)
    rep.info(g, "W&B history rows without train/loss (steps; expected: the step where the routing table is logged)",
             without)
    if expected is not None:
        rep.check(g, f"W&B train/loss at step 1 and every 10th step ({steps_text(expected)})", steps == expected,
                  steps_diff(steps, expected))
    return hist


def wandb_finished(rep, g, run, status):
    rep.check(g, "W&B state finished", run.state == "finished", run.state)
    s = summary_of(run).get("status")
    rep.check(g, f"W&B summary status {status}", s == status, s)


# ----------------------------------------------------------------------------- tests

def check_normal(rep, g, label, row, by_job, view, name, run_id, commit):
    """2-A, and each task of 2-B."""
    add_all(rep, g, normal_run_criteria(row, by_job, name, STEPS_SHORT, commit))
    rec = the_record(by_job, row)
    run = wandb_run(rep, g, view, run_id)
    if run is not None:
        wandb_common(rep, g, run, row, rec, commit)
        wandb_finished(rep, g, run, "complete")
        hist = wandb_history(rep, g, label, run, logged_steps(0, STEPS_SHORT))
        if hist is not None:
            at = dict(hist)
            t = (rec or {}).get("throughput") or {}
            for step, key in ((1, "first_train_loss"), (STEPS_SHORT, "final_train_loss")):
                rep.check(g, f"W&B train/loss at step {step} = ledger {key} (relative difference <= {REL_TOL:g})",
                          close(at.get(step), t.get(key)), f"{at.get(step)!r} vs {t.get(key)!r}")
    run_info(rep, g, row, by_job)
    return run


def check_array(rep, job, by_job, view, bad_lines, n_lines, commit):
    group = "2-B array"
    try:
        rows = sacct_rows(job)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        rep.check(group, "sacct rows found", False, repr(e))
        return
    rep.check(group, f"{ARRAY_TASKS} array tasks in sacct", len(rows) == ARRAY_TASKS, [r["JobID"] for r in rows])
    ids = []
    for row in rows:
        run = check_normal(rep, f"{group} task {row['JobID']}", f"2-B {row['JobID']}", row, by_job, view,
                           "chk2-array", f"chk2_array_{row['JobID']}", commit)
        if run is not None:
            ids.append(run.id)
    rep.check(group, f"{ARRAY_TASKS} different W&B runs", len(ids) == ARRAY_TASKS and len(set(ids)) == ARRAY_TASKS, ids)
    rep.check(group, "every line of the check-2 ledger is valid JSON", not bad_lines,
              f"{n_lines} lines; invalid: {bad_lines[:20]}")
    spans = [(ts(r["Start"]), ts(r["End"])) for r in rows if ts(r["Start"]) and ts(r["End"])]
    peak = max((sum(1 for s, e in spans if s <= t < e) for t, _ in spans), default=0)
    rep.info(group, "most tasks running at the same time (queue-dependent)", peak)


def check_cap(rep, seg1, seg2, by_job, view, commit):
    group = "2-C self-stop + resume"
    g1, g2 = group + " part 1", group + " part 2"
    r1 = one_row(rep, g1, seg1, "chk2-cap-seg1") if seg1 else None
    if seg1 is None:
        rep.not_run(g1)
    ckpts, end1, stop, hist1 = [], None, None, None
    if r1:
        rep.check(g1, "sacct State COMPLETED (the run stopped itself)", r1["State"] == "COMPLETED", r1["State"])
        rep.check(g1, "sacct ExitCode 0:0", r1["ExitCode"] == "0:0", r1["ExitCode"])
        rep.check(g1, "time limit 00:15:00", r1["Timelimit"] == TIME_LIMITS["chk2-cap-seg1"], r1["Timelimit"])
        el = seconds(r1["Elapsed"]) if r1["Elapsed"] else None
        rep.check(g1, "ended before the time limit (elapsed < 15 min)", el is not None and el < 15 * 60, r1["Elapsed"])
        recs = by_job.get(r1["JobIDRaw"], [])
        ckpt_dir = CHECK_DIR / "ckpt" / f"chk2_cap_seg1_{r1['JobIDRaw']}"
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        if rep.check(g1, "exactly one ledger record for this job", len(recs) == 1, f"{len(recs)} record(s)"):
            p1 = recs[0]
            done = (p1.get("throughput") or {}).get("steps_done")
            rep.check(g1, "ledger status stopped_cap", p1.get("status") == "stopped_cap", p1.get("status"))
            rep.check(g1, f"stopped before {STEPS_LONG} steps", isinstance(done, int) and done < STEPS_LONG, done)
            rep.check(g1, "protocol_revision = expected commit, not dirty",
                      commit_ok(str(p1.get("protocol_revision")), commit), p1.get("protocol_revision"))
            stop_ckpt = ckpt_dir / f"step_{done:07d}.pt" if isinstance(done, int) else None
            if rep.check(g1, "checkpoint saved at the stop step, and it is the last one (no steps lost)",
                         bool(stop_ckpt and stop_ckpt.exists() and ckpts and ckpts[-1] == stop_ckpt),
                         f"stop step {done}; last checkpoint {ckpts[-1].name if ckpts else None}"):
                stop = done
        run1 = wandb_run(rep, g1, view, f"chk2_cap_seg1_{r1['JobIDRaw']}")
        if run1 is not None:
            wandb_common(rep, g1, run1, r1, the_record(by_job, r1), commit)
            wandb_finished(rep, g1, run1, "stopped_cap")
            if stop is None:
                rep.check(g1, "stop step known (needed for the W&B history check)", False, "see the criteria above")
            hist1 = wandb_history(rep, g1, "2-C part 1", run1, logged_steps(0, stop) if stop is not None else None)
        end1 = ts(r1["End"])
        run_info(rep, g1, r1, by_job)

    if seg2 is None:
        rep.not_run(g2)
        return
    r2 = one_row(rep, g2, seg2, "chk2-cap-seg2")
    if r2 is None:
        return
    add_all(rep, g2, normal_run_criteria(r2, by_job, "chk2-cap-seg2", STEPS_LONG, commit))
    start2 = ts(r2["Start"])
    rep.check(g2, "started after part 1 ended (dependency)", bool(start2 and end1 and start2 >= end1),
              f"part 1 end {end1}, part 2 start {start2}")
    rec2 = the_record(by_job, r2)
    last = ckpts[-1] if ckpts else None
    resume = int(last.stem.split("_")[1]) if last else None
    if rec2 is not None and last is not None:
        t = rec2.get("throughput") or {}
        parent = rec2.get("parent_checkpoint")
        rep.check(g2, "parent_checkpoint = part 1's last checkpoint",
                  bool(parent) and Path(parent).resolve() == last.resolve(), f"{parent} vs {last}")
        expected = max(0, STEPS_LONG - resume - MEASURE_SKIP)
        rep.check(g2, "only the remaining steps were run in this job (measured_steps + 20 = 8000 - resume step)",
                  t.get("measured_steps") == expected,
                  f"measured_steps {t.get('measured_steps')}, expected {expected} (resume step {resume})")
    elif last is None:
        rep.check(g2, "part 1 checkpoint available to compare", False, "no part 1 checkpoint found")
    run2 = wandb_run(rep, g2, view, f"chk2_cap_seg2_{r2['JobIDRaw']}")
    if run2 is not None:
        wandb_common(rep, g2, run2, r2, rec2, commit)
        wandb_finished(rep, g2, run2, "complete")
        cfg_resume = dict(run2.config).get("resume")
        rep.check(g2, "W&B config resume = part 1's last checkpoint",
                  bool(cfg_resume and last) and Path(cfg_resume).resolve() == last.resolve(), f"{cfg_resume} vs {last}")
        hist2 = wandb_history(rep, g2, "2-C part 2", run2, logged_steps(resume, STEPS_LONG) if resume is not None else None)
        if hist1 and hist2:
            s1, s2 = [s for s, _ in hist1], [s for s, _ in hist2]
            rep.check(g2, "part 2's first logged step is after part 1's last logged step", s2[0] > s1[-1],
                      f"part 1 last {s1[-1]}, part 2 first {s2[0]}")
            both = sorted(s1 + s2)
            want = logged_steps(0, STEPS_LONG)
            rep.check(g2, "parts 1 + 2: train/loss at step 1 and every 10th step to 8000, each exactly once",
                      both == want, steps_diff(both, want))
            rep.info(g2, "train/loss: part 1 last logged vs part 2 first logged",
                     f"step {hist1[-1][0]}: {hist1[-1][1]:.4f}; step {hist2[0][0]}: {hist2[0][1]:.4f}")
        else:
            rep.check(g2, "W&B histories of parts 1 and 2 available to compare", False,
                      f"part 1: {len(hist1) if hist1 else 'no'} points, part 2: {len(hist2) if hist2 else 'no'} points")
    run_info(rep, g2, r2, by_job)


def check_fail(rep, job, by_job, view, commit):
    g = "2-D negative control"
    row = one_row(rep, g, job, "chk2-fail")
    if row is None:
        return
    rep.check(g, "sacct State FAILED", row["State"] == "FAILED", row["State"])
    rep.check(g, "sacct ExitCode not 0:0", row["ExitCode"] != "0:0", row["ExitCode"])
    rec = the_record(by_job, row)
    done = None
    if rep.check(g, "exactly one ledger record for this job", rec is not None,
                 f"{len(by_job.get(row['JobIDRaw'], []))} record(s)"):
        rep.check(g, "ledger status failed", rec.get("status") == "failed", rec.get("status"))
        rep.check(g, "failure_reason contains 'exhausted'", "exhausted" in str(rec.get("failure_reason")),
                  rec.get("failure_reason"))
        done = (rec.get("throughput") or {}).get("steps_done")
    run = wandb_run(rep, g, view, f"chk2_fail_{row['JobIDRaw']}")
    if run is not None:
        wandb_common(rep, g, run, row, rec, commit)
        rep.check(g, "W&B state failed", run.state == "failed", run.state)
        s = summary_of(run).get("status")
        rep.check(g, "W&B summary status failed", s == "failed", s)
        if not isinstance(done, int):
            rep.check(g, "ledger steps_done known (needed for the W&B history check)", False, done)
        wandb_history(rep, g, "2-D", run, logged_steps(0, done) if isinstance(done, int) else None)
    run_info(rep, g, row, by_job)


def check_timeout(rep, job, by_job, view, commit):
    g = "2-E time limit"
    row = one_row(rep, g, job, "chk2-timeout")
    if row is None:
        return
    rep.check(g, "sacct State TIMEOUT", row["State"].startswith("TIMEOUT"), row["State"])
    rep.check(g, "time limit 00:15:00", row["Timelimit"] == TIME_LIMITS["chk2-timeout"], row["Timelimit"])
    recs = by_job.get(row["JobIDRaw"], [])
    rep.info(g, "ledger records for this job (0 expected: train.py is killed before it writes one)", len(recs))
    run = wandb_run(rep, g, view, f"chk2_timeout_{row['JobIDRaw']}")
    if run is not None:
        wandb_common(rep, g, run, row, None, commit)
        if run.state == "running":
            rep.wait(g, "W&B state crashed",
                     "still 'running' on the W&B server; W&B marks a run crashed some time after its process "
                     "stopped. Run the checker again later.")
        else:
            rep.check(g, "W&B state crashed", run.state == "crashed", run.state)
        summ = summary_of(run)
        rep.check(g, "W&B summary has no status (train.py's final block did not run)", "status" not in summ,
                  summ.get("status"))
        hist = wandb_history(rep, g, "2-E", run, None)
        if hist is not None:
            steps = [s for s, _ in hist]
            last = steps[-1] if steps else None
            rep.check(g, f"history stops midway (last logged step < {STEPS_LONG})",
                      last is not None and last < STEPS_LONG, last)
            if last is not None:
                want = logged_steps(0, last)
                rep.check(g, "train/loss at step 1 and every 10th step up to the last logged step", steps == want,
                          steps_diff(steps, want))
        ckpts = sorted((CHECK_DIR / "ckpt" / f"chk2_timeout_{row['JobIDRaw']}").glob("step_*.pt"))
        rep.info(g, "last checkpoint", ckpts[-1].name if ckpts else None)
    run_info(rep, g, row, by_job)


# ----------------------------------------------------------------------------- probe (before the jobs)

def probe(run_id, ledger_path):
    """Read one existing W&B run the way the checker does, and print what came back. Changes nothing."""
    import wandb
    print(f"wandb {getattr(wandb, '__version__', None)}")
    run = wandb.Api().run(f"{ENTITY_PROJECT}/{run_id}")
    print(f"run {run.id}: name {run.name}, group {getattr(run, 'group', None)}, state {run.state}, job_type {getattr(run, 'job_type', None)}")
    print(f"url {run.url}")
    led = dict(run.config).get("ledger")
    print(f"config: {len(dict(run.config))} keys; ledger in config: {type(led).__name__}"
          + (f", slurm_job_id {led.get('slurm_job_id')!r}, protocol_revision {led.get('protocol_revision')!r}"
             if isinstance(led, dict) else ""))
    print(f"summary: status {summary_of(run).get('status')!r}")
    hist, without = loss_history(run)  # raises on a row without an integer _step
    steps = [s for s, _ in hist]
    print(f"train/loss history: {steps_text(steps)}; first rows {hist[:3]}; last rows {hist[-2:]}")
    print(f"rows without train/loss (skipped): steps {without}")
    if steps:
        print(f"steps = step 1 and every 10th step up to {steps[-1]}: {steps == logged_steps(0, steps[-1])}")
    records, _ = load_ledger(ledger_path)
    recs = [r for r in records if r.get("run_id") == run.name]
    print(f"ledger {ledger_path}: {len(recs)} record(s) with run_id {run.name}")
    if len(recs) == 1:
        t, at = recs[0].get("throughput") or {}, dict(hist)
        print(f"ledger wandb_url {recs[0].get('wandb_url')}")
        for step, key in ((1, "first_train_loss"), (t.get("steps_done"), "final_train_loss")):
            if step in at:
                print(f"step {step}: W&B {at[step]!r} vs ledger {key} {t.get(key)!r} -> "
                      f"{'equal within 1e-9' if close(at[step], t.get(key)) else 'DIFFERENT'}")
            else:
                print(f"step {step}: not logged in W&B (ledger {key} {t.get(key)!r})")
    print("PROBE DONE (read only)")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-commit", help="commit the jobs were submitted with (required unless --probe-run)")
    p.add_argument("--single", help="job id of 2-A (single.sbatch)")
    p.add_argument("--array", help="array job id of 2-B (array.sbatch)")
    p.add_argument("--cap-seg1", help="job id of 2-C part 1 (cap_seg1.sbatch)")
    p.add_argument("--cap-seg2", help="job id of 2-C part 2 (cap_seg2.sbatch)")
    p.add_argument("--fail", help="job id of 2-D (fail.sbatch)")
    p.add_argument("--timeout", help="job id of 2-E (timeout.sbatch)")
    p.add_argument("--ledger", default=str(CHECK_DIR / "runs.jsonl"))
    p.add_argument("--no-save", action="store_true", help="do not write the JSON result file")
    p.add_argument("--probe-run", help="only read this existing W&B run and print what the API returns")
    p.add_argument("--probe-ledger", default=str(PROJECT / "ledger" / "runs.jsonl"),
                   help="ledger to compare the probed run with (default: the main ledger)")
    args = p.parse_args()
    if args.probe_run:
        probe(args.probe_run, args.probe_ledger)
        return
    if not args.expect_commit:
        p.error("--expect-commit is required")

    records, bad = load_ledger(args.ledger)
    by_job = {}
    for r in records:
        by_job.setdefault(str(r.get("slurm_job_id")), []).append(r)
    view = WandbView()

    rep = Report()
    c = args.expect_commit
    if args.single:
        row = one_row(rep, "2-A single", args.single, "chk2-single")
        if row:
            check_normal(rep, "2-A single", "2-A", row, by_job, view, "chk2-single", f"chk2_single_{row['JobIDRaw']}", c)
    else:
        rep.not_run("2-A single")
    if args.array:
        check_array(rep, args.array, by_job, view, bad, len(records) + len(bad), c)
    else:
        rep.not_run("2-B array")
    if args.cap_seg1 or args.cap_seg2:
        check_cap(rep, args.cap_seg1, args.cap_seg2, by_job, view, c)
    else:
        rep.not_run("2-C self-stop + resume")
    if args.fail:
        check_fail(rep, args.fail, by_job, view, c)
    else:
        rep.not_run("2-D negative control")
    if args.timeout:
        check_timeout(rep, args.timeout, by_job, view, c)
    else:
        rep.not_run("2-E time limit")
    others = sorted(r.name for r in view.runs if r.name not in rep.expected_names)
    rep.info("all", f"other W&B runs in group {GROUP} (not from these jobs)", others)

    for r in rep.rows:
        print(f"{r['result']:8s} {r['group']:36s} {r['check']}: {r['detail']}")
    n = {k: sum(1 for r in rep.rows if r["result"] == k) for k in ("PASS", "FAIL", "WAIT", "NOT RUN", "INFO")}
    passed = n["FAIL"] == 0 and n["WAIT"] == 0 and n["NOT RUN"] == 0 and n["PASS"] > 0
    print(f"\nPASS {n['PASS']}, FAIL {n['FAIL']}, WAIT {n['WAIT']}, NOT RUN {n['NOT RUN']}, INFO {n['INFO']} -> "
          f"{'ALL PASSED' if passed else 'NOT PASSED'}")

    if not args.no_save:
        sacct_by_check = {}  # raw sacct rows, for the table and figure
        for label, job in (("2-A", args.single), ("2-B", args.array), ("2-C part 1", args.cap_seg1),
                           ("2-C part 2", args.cap_seg2), ("2-D", args.fail), ("2-E", args.timeout)):
            if job:
                try:
                    sacct_by_check[label] = sacct_rows(job)
                except (subprocess.CalledProcessError, FileNotFoundError) as e:
                    sacct_by_check[label] = repr(e)
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        out = CHECK_DIR / f"check_wandb_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(dict(
            passed=passed, counts=n, rows=rep.rows, sacct=sacct_by_check, wandb_histories=rep.histories,
            args=vars(args), checker_commit=git_commit(), wandb_version=view.version,
            host=socket.gethostname(), time=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            ledger_lines=len(records) + len(bad), ledger_invalid_lines=bad), indent=2) + "\n")
        print(f"written: {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
