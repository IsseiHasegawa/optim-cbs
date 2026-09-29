"""Check 1 of 2026-09-28 (SLURM): evaluate the pass criteria written in checks/check1_slurm/*.sbatch.

Question: can production-style training runs be run through Slurm on Bridges-2, including what the real
runs will need? 1-A one run in one job; 1-B many jobs at once appending to one ledger; 1-C a run stopped by
the Slurm time limit and continued from its checkpoint in a new job; 1-D a failing run shows up as a
failure (negative control); 1-E a time limit long enough for an 8x run is accepted; 1-C2 (added 2026-09-29
after 1-C part 1 left no ledger record) as 1-C, but train.py stops itself before the time limit.

Run on a login node after all jobs have ended (Terminal 1, in ~/soap-cbs). It only reads sacct, the check
ledger and the checkpoint directory: no GPU, no SU, no torch.
  $PROJECT/envs/soap/bin/python checks/check1_slurm/check.py --expect-commit $(git rev-parse HEAD) \
      --single J1 --array J2 --seg1 J3 --seg2 J4 --fail J5 --longtime J6 \
      --cap-seg1 J7 --cap-seg2 J8 --expect-commit-c2 <commit of the 1-C2 jobs>

A job option that is left out is reported as NOT RUN, which is not a pass. The exit code is 0 only if
every criterion passed and nothing is NOT RUN. INFO lines are recorded but are not criteria.
The result is also written as JSON under $PROJECT/checks/check1_slurm/.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # checks/check1_slurm/check.py -> repository root
PROJECT = Path(os.environ.get("PROJECT", "."))
CHECK_DIR = PROJECT / "checks" / "check1_slurm"

# Values fixed in the job files (keep in sync with checks/check1_slurm/*.sbatch).
B, SEQ_LEN, MEASURE_SKIP = 256, 1024, 20
STEPS_SHORT = 300        # single.sbatch (1-A, 1-E), array.sbatch (1-B)
STEPS_TIMEOUT = 8000     # timeout_seg1/seg2.sbatch (1-C)
STEPS_FAIL = 20          # fail.sbatch (1-D)
ARRAY_TASKS = 4
TIME_LIMITS = {"chk1-single": "00:30:00", "chk1-longtime": "08:00:00", "chk1-array": "00:30:00",
               "chk1-timeout-seg1": "00:15:00", "chk1-timeout-seg2": "00:50:00", "chk1-fail": "00:20:00",
               "chk1-cap-seg1": "00:15:00", "chk1-cap-seg2": "00:50:00"}
SU_PER_GPU_HOUR_H100 = 2

FIELDS = ["JobID", "JobIDRaw", "JobName", "Partition", "QOS", "Account", "AllocTRES", "NodeList",
          "State", "ExitCode", "Submit", "Start", "End", "Elapsed", "Timelimit"]


# ----------------------------------------------------------------------------- inputs

def sacct_rows(job):
    """One row per allocation (-X); an array job id gives one row per task."""
    out = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "--format=" + ",".join(FIELDS)],
                         capture_output=True, text=True, check=True).stdout
    return [dict(zip(FIELDS, line.split("|"))) for line in out.splitlines() if line.strip()]


def batch_max_rss(job_id):
    try:
        out = subprocess.run(["sacct", "-j", str(job_id), "-n", "-P", "--format=JobID,MaxRSS"],
                             capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    for line in out.splitlines():
        jid, _, rss = line.partition("|")
        if jid.endswith(".batch"):
            return rss
    return None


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


# ----------------------------------------------------------------------------- criteria

class Report:
    def __init__(self):
        self.rows = []

    def check(self, group, name, ok, detail=""):
        self.rows.append(dict(group=group, check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
        return bool(ok)

    def info(self, group, name, detail):
        self.rows.append(dict(group=group, check=name, result="INFO", detail=str(detail)))

    def not_run(self, group, why="no job id given"):
        self.rows.append(dict(group=group, check="job was run", result="NOT RUN", detail=why))


def commit_ok(rev, expected):
    return bool(rev) and not rev.endswith("-dirty") and (rev.startswith(expected) or expected.startswith(rev))


def normal_run_criteria(row, by_job, name, steps, expected_commit):
    """Criteria for a run that should finish normally (1-A). Returns [(check, ok, detail)]."""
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


def add_all(rep, group, criteria):
    return all([rep.check(group, c, ok, d) for c, ok, d in criteria])


def run_info(rep, group, row, by_job):
    wait = (ts(row["Start"]) - ts(row["Submit"])) if ts(row["Start"]) and ts(row["Submit"]) else None
    sacct_su = seconds(row["Elapsed"]) / 3600 * SU_PER_GPU_HOUR_H100 if row["Elapsed"] else None
    rep.info(group, "sacct", f"job {row['JobID']} (raw {row['JobIDRaw']}), QOS {row['QOS']}, account "
                              f"{row['Account']}, node {row['NodeList']}, AllocTRES {row['AllocTRES']}")
    rep.info(group, "times", f"submit {row['Submit']}, start {row['Start']}, end {row['End']}, wait {wait}, "
                             f"elapsed {row['Elapsed']}, SU from sacct elapsed x 2 = "
                             f"{sacct_su if sacct_su is None else round(sacct_su, 3)}")
    rep.info(group, "MaxRSS of the batch step", batch_max_rss(row["JobID"]))
    for r in by_job.get(row["JobIDRaw"], []):
        t = r.get("throughput") or {}
        rep.info(group, "ledger", f"run_id {r.get('run_id')}, host {r.get('host')}, startup_s "
                                  f"{t.get('startup_s')}, tokens_per_s {t.get('tokens_per_s')}, actual_su "
                                  f"{r.get('actual_su')}, failure_reason {r.get('failure_reason')}")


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


def check_single(rep, group, job, name, by_job, commit):
    row = one_row(rep, group, job, name)
    if row is None:
        return
    add_all(rep, group, normal_run_criteria(row, by_job, name, STEPS_SHORT, commit))
    run_info(rep, group, row, by_job)


def check_array(rep, job, by_job, bad_lines, n_lines, commit):
    group = "1-B array"
    try:
        rows = sacct_rows(job)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        rep.check(group, "sacct rows found", False, repr(e))
        return
    rep.check(group, f"{ARRAY_TASKS} array tasks in sacct", len(rows) == ARRAY_TASKS,
              [r["JobID"] for r in rows])
    run_ids = []
    for row in rows:
        g = f"{group} task {row['JobID']}"
        add_all(rep, g, normal_run_criteria(row, by_job, "chk1-array", STEPS_SHORT, commit))
        run_ids += [r.get("run_id") for r in by_job.get(row["JobIDRaw"], [])]
        run_info(rep, g, row, by_job)
    rep.check(group, f"{ARRAY_TASKS} different run ids in the ledger",
              len(run_ids) == ARRAY_TASKS and len(set(run_ids)) == ARRAY_TASKS, run_ids)
    rep.check(group, "every line of the check ledger is valid JSON", not bad_lines,
              f"{n_lines} lines; invalid: {bad_lines[:20]}")
    spans = [(ts(r["Start"]), ts(r["End"])) for r in rows if ts(r["Start"]) and ts(r["End"])]
    peak = max((sum(1 for s, e in spans if s <= t < e) for t, _ in spans), default=0)
    rep.info(group, "most tasks running at the same time (queue-dependent)", peak)
    rep.info(group, "nodes", sorted({r["NodeList"] for r in rows}))


def check_timeout(rep, seg1, seg2, by_job, commit):
    group = "1-C time limit + resume"
    r1 = one_row(rep, group + " part 1", seg1, "chk1-timeout-seg1") if seg1 else None
    if seg1 is None:
        rep.not_run(group + " part 1")
    ckpts, end1 = [], None
    if r1:
        g = group + " part 1"
        rep.check(g, "sacct State TIMEOUT", r1["State"].startswith("TIMEOUT"), r1["State"])
        rep.check(g, "time limit 00:15:00", r1["Timelimit"] == TIME_LIMITS["chk1-timeout-seg1"], r1["Timelimit"])
        recs = by_job.get(r1["JobIDRaw"], [])
        if rep.check(g, "exactly one ledger record for this job", len(recs) == 1,
                     f"{len(recs)} record(s)" + ("; none means the run was killed before train.py wrote it"
                                                 if not recs else "")):
            r, t = recs[0], recs[0].get("throughput") or {}
            rep.check(g, "ledger status failed", r.get("status") == "failed", r.get("status"))
            rep.check(g, "failure_reason contains SIGTERM", "SIGTERM" in str(r.get("failure_reason")),
                      r.get("failure_reason"))
            rep.check(g, f"stopped before {STEPS_TIMEOUT} steps (the time limit was reached)",
                      isinstance(t.get("steps_done"), int) and t["steps_done"] < STEPS_TIMEOUT, t.get("steps_done"))
            rep.check(g, "protocol_revision = expected commit, not dirty",
                      commit_ok(str(r.get("protocol_revision")), commit), r.get("protocol_revision"))
        ckpt_dir = CHECK_DIR / "ckpt" / f"chk1_timeout_seg1_{r1['JobIDRaw']}"
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        rep.check(g, "at least one step_*.pt checkpoint", len(ckpts) >= 1, f"{len(ckpts)} in {ckpt_dir}")
        rep.info(g, "checkpoint files (bytes)", sum(p.stat().st_size for p in ckpts))
        end1 = ts(r1["End"])
        run_info(rep, g, r1, by_job)

    p1 = (by_job.get(r1["JobIDRaw"], [None]) if r1 else [None])[0]
    check_part2(rep, group + " part 2", seg2, "chk1-timeout-seg2", ckpts, end1, p1, by_job, commit)


def check_part2(rep, g, seg2, name, ckpts, end1, p1, by_job, commit):
    """Part 2 of 1-C and 1-C2: a new job continues part 1 from part 1's last checkpoint to 8000 steps.
    p1 is part 1's ledger record, or None if part 1 has none."""
    if seg2 is None:
        rep.not_run(g)
        return
    r2 = one_row(rep, g, seg2, name)
    if r2 is None:
        return
    add_all(rep, g, normal_run_criteria(r2, by_job, name, STEPS_TIMEOUT, commit))
    start2 = ts(r2["Start"])
    rep.check(g, "started after part 1 ended (dependency)", bool(start2 and end1 and start2 >= end1),
              f"part 1 end {end1}, part 2 start {start2}")
    recs = by_job.get(r2["JobIDRaw"], [])
    if len(recs) == 1 and ckpts:
        r, t = recs[0], recs[0].get("throughput") or {}
        last = ckpts[-1]
        resume_step = int(last.stem.split("_")[1])
        parent = r.get("parent_checkpoint")
        same = bool(parent) and Path(parent).resolve() == last.resolve()
        rep.check(g, "parent_checkpoint = part 1's last checkpoint", same, f"{parent} vs {last}")
        rep.check(g, f"tokens_seen = {STEPS_TIMEOUT} x {B} x {SEQ_LEN}",
                  t.get("tokens_seen") == STEPS_TIMEOUT * B * SEQ_LEN, t.get("tokens_seen"))
        expected = max(0, STEPS_TIMEOUT - resume_step - MEASURE_SKIP)
        rep.check(g, "only the remaining steps were run in this job (measured_steps + 20 = 8000 - resume step)",
                  t.get("measured_steps") == expected,
                  f"measured_steps {t.get('measured_steps')}, expected {expected} (resume step {resume_step})")
        t1 = (p1 or {}).get("throughput") or {}
        lost = (t1["steps_done"] - resume_step) if isinstance(t1.get("steps_done"), int) else \
            "unknown (part 1 has no ledger record)"
        rep.info(g, "steps lost in part 1 (part 1 steps_done - resume step)", lost)
        rep.info(g, "train loss: part 1 last vs part 2 first (a restart from scratch would start near 10.9)",
                 f"{t1.get('final_train_loss', 'unknown (no part 1 record)')} vs {t.get('first_train_loss')}")
    elif not ckpts:
        rep.check(g, "part 1 checkpoint available to compare", False, "no part 1 checkpoint found")
    run_info(rep, g, r2, by_job)


def check_cap(rep, seg1, seg2, by_job, commit):
    """1-C2: as 1-C, but part 1 has --cap-gpu-hours 0.1667 (10 min) under a 15-min time limit, so train.py
    should stop itself, save a checkpoint at the stop step and write a ledger record (status stopped_cap)."""
    group = "1-C2 self-stop + resume"
    g = group + " part 1"
    r1 = one_row(rep, g, seg1, "chk1-cap-seg1") if seg1 else None
    if seg1 is None:
        rep.not_run(g)
    ckpts, end1, p1 = [], None, None
    if r1:
        rep.check(g, "sacct State COMPLETED (the run stopped itself)", r1["State"] == "COMPLETED", r1["State"])
        rep.check(g, "sacct ExitCode 0:0", r1["ExitCode"] == "0:0", r1["ExitCode"])
        rep.check(g, "time limit 00:15:00", r1["Timelimit"] == TIME_LIMITS["chk1-cap-seg1"], r1["Timelimit"])
        el = seconds(r1["Elapsed"]) if r1["Elapsed"] else None
        rep.check(g, "ended before the time limit (elapsed < 15 min)", el is not None and el < 15 * 60,
                  r1["Elapsed"])
        recs = by_job.get(r1["JobIDRaw"], [])
        ckpt_dir = CHECK_DIR / "ckpt" / f"chk1_cap_seg1_{r1['JobIDRaw']}"
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        if rep.check(g, "exactly one ledger record for this job", len(recs) == 1, f"{len(recs)} record(s)"):
            p1 = recs[0]
            t = p1.get("throughput") or {}
            done = t.get("steps_done")
            rep.check(g, "ledger status stopped_cap", p1.get("status") == "stopped_cap", p1.get("status"))
            rep.check(g, f"stopped before {STEPS_TIMEOUT} steps", isinstance(done, int) and done < STEPS_TIMEOUT, done)
            rep.check(g, "protocol_revision = expected commit, not dirty",
                      commit_ok(str(p1.get("protocol_revision")), commit), p1.get("protocol_revision"))
            stop_ckpt = ckpt_dir / f"step_{done:07d}.pt" if isinstance(done, int) else None
            rep.check(g, "checkpoint saved at the stop step, and it is the last one (no steps lost)",
                      bool(stop_ckpt and stop_ckpt.exists() and ckpts and ckpts[-1] == stop_ckpt),
                      f"stop step {done}; last checkpoint {ckpts[-1].name if ckpts else None}")
        rep.info(g, "checkpoint files (count, bytes)", (len(ckpts), sum(p.stat().st_size for p in ckpts)))
        end1 = ts(r1["End"])
        run_info(rep, g, r1, by_job)
    check_part2(rep, group + " part 2", seg2, "chk1-cap-seg2", ckpts, end1, p1, by_job, commit)


def check_fail(rep, job, by_job, commit):
    group = "1-D negative control"
    row = one_row(rep, group, job, "chk1-fail")
    if row is None:
        return
    rep.check(group, "sacct State FAILED", row["State"] == "FAILED", row["State"])
    rep.check(group, "sacct ExitCode not 0:0", row["ExitCode"] != "0:0", row["ExitCode"])
    recs = by_job.get(row["JobIDRaw"], [])
    if rep.check(group, "exactly one ledger record for this job", len(recs) == 1, f"{len(recs)} record(s)"):
        r = recs[0]
        rep.check(group, "ledger status failed", r.get("status") == "failed", r.get("status"))
        rep.check(group, "failure_reason contains 'exhausted'", "exhausted" in str(r.get("failure_reason")),
                  r.get("failure_reason"))
    normal = normal_run_criteria(row, by_job, "chk1-fail", STEPS_FAIL, commit)
    failed = [c for c, ok, _ in normal if not ok]
    rep.check(group, "self-test: the 1-A criteria report FAIL for this job", bool(failed), f"failed: {failed}")
    run_info(rep, group, row, by_job)


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-commit", required=True, help="commit the jobs were submitted with")
    p.add_argument("--single", help="job id of 1-A (single.sbatch)")
    p.add_argument("--array", help="array job id of 1-B (array.sbatch)")
    p.add_argument("--seg1", help="job id of 1-C part 1 (timeout_seg1.sbatch)")
    p.add_argument("--seg2", help="job id of 1-C part 2 (timeout_seg2.sbatch)")
    p.add_argument("--fail", help="job id of 1-D (fail.sbatch)")
    p.add_argument("--longtime", help="job id of 1-E (single.sbatch with --time=08:00:00)")
    p.add_argument("--cap-seg1", help="job id of 1-C2 part 1 (cap_seg1.sbatch)")
    p.add_argument("--cap-seg2", help="job id of 1-C2 part 2 (cap_seg2.sbatch)")
    p.add_argument("--expect-commit-c2", help="commit the 1-C2 jobs were submitted with (default: --expect-commit)")
    p.add_argument("--ledger", default=str(CHECK_DIR / "runs.jsonl"))
    p.add_argument("--no-save", action="store_true", help="do not write the JSON result file")
    args = p.parse_args()

    records, bad = load_ledger(args.ledger)
    by_job = {}
    for r in records:
        by_job.setdefault(str(r.get("slurm_job_id")), []).append(r)

    rep = Report()
    if args.single:
        check_single(rep, "1-A single", args.single, "chk1-single", by_job, args.expect_commit)
    else:
        rep.not_run("1-A single")
    if args.array:
        n_lines = len(records) + len(bad)
        check_array(rep, args.array, by_job, bad, n_lines, args.expect_commit)
    else:
        rep.not_run("1-B array")
    if args.seg1 or args.seg2:
        check_timeout(rep, args.seg1, args.seg2, by_job, args.expect_commit)
    else:
        rep.not_run("1-C time limit + resume")
    if args.fail:
        check_fail(rep, args.fail, by_job, args.expect_commit)
    else:
        rep.not_run("1-D negative control")
    if args.longtime:
        check_single(rep, "1-E long time limit", args.longtime, "chk1-longtime", by_job, args.expect_commit)
    else:
        rep.not_run("1-E long time limit")
    if args.cap_seg1 or args.cap_seg2:
        check_cap(rep, args.cap_seg1, args.cap_seg2, by_job, args.expect_commit_c2 or args.expect_commit)
    else:
        rep.not_run("1-C2 self-stop + resume")

    for r in rep.rows:
        print(f"{r['result']:8s} {r['group']:32s} {r['check']}: {r['detail']}")
    n = {k: sum(1 for r in rep.rows if r["result"] == k) for k in ("PASS", "FAIL", "NOT RUN", "INFO")}
    passed = n["FAIL"] == 0 and n["NOT RUN"] == 0 and n["PASS"] > 0
    print(f"\nPASS {n['PASS']}, FAIL {n['FAIL']}, NOT RUN {n['NOT RUN']}, INFO {n['INFO']} -> "
          f"{'ALL PASSED' if passed else 'NOT PASSED'}")

    if not args.no_save:
        sacct_by_check = {}  # raw sacct rows, for checks/check1_slurm/report.py (figure and table)
        for label, job in (("1-A", args.single), ("1-B", args.array), ("1-C part 1", args.seg1),
                           ("1-C part 2", args.seg2), ("1-D", args.fail), ("1-E", args.longtime),
                           ("1-C2 part 1", args.cap_seg1), ("1-C2 part 2", args.cap_seg2)):
            if job:
                try:
                    sacct_by_check[label] = sacct_rows(job)
                except (subprocess.CalledProcessError, FileNotFoundError) as e:
                    sacct_by_check[label] = repr(e)
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        out = CHECK_DIR / f"check_slurm_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(dict(
            passed=passed, counts=n, rows=rep.rows, sacct=sacct_by_check, args=vars(args),
            checker_commit=git_commit(),
            host=socket.gethostname(), time=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            ledger_lines=len(records) + len(bad), ledger_invalid_lines=bad), indent=2) + "\n")
        print(f"written: {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
