"""Check 3 of 2026-09-29 (data on the GPU, reproduction): evaluate the criteria written in checks/check3_repro/*.sbatch.

Questions:
  3-A data            does the GPU node read the data recorded when the data set was made?
  3-B re-run, det     with the deterministic setting (fp32, --deterministic, no compile), does the same run give
                      exactly the same weights and optimizer state when it is run twice? (adamw and soap)
  3-C re-run, prod    with the setting of the real runs (bf16 + compile), how much do 4 runs of the same run differ?
                      (measurement; its criteria only check that the measurement is valid)
  3-D resume, det     does a run stopped at step 55 and continued in a new job end exactly like 3-B run a?
  3-E resume, prod    does a run stopped at step 1280 and continued in a new job end within the spread of 3-C?
All runs: adamw lr 1e-3 (soap lr 3e-3 in 3-B/3-D), warmup 20, B=256, micro-batch 32, seed 5, data in memory, H100,
W&B group check3-repro. Ledger and checkpoints: $PROJECT/checks/check3_repro.

Run on a login node after all jobs have ended (Terminal 1, in ~/soap-cbs). Reads sacct, the check-3 ledger, the
data-check JSON of 3-A, the W&B API (read only) and the deterministic checkpoints (about 4.6 GB in total, two at a
time, compared on the CPU with 2 threads; about 1-2 min). Nothing is changed.
  $PROJECT/envs/soap/bin/python checks/check3_repro/check.py --expect-commit <commit of the jobs> \
      --data L1 --det-repeat L2 --prod-repeat L3 --det-seg1 L4 --det-seg2 L5 --prod-seg1 L6 --prod-seg2 L7
Read-only test of the checkpoint comparison on two existing checkpoint files (before the jobs):
  $PROJECT/envs/soap/bin/python checks/check3_repro/check.py --probe-ckpt <file A> <file B>

A job option that is left out is NOT RUN, which is not a pass. The exit code is 0 only if every criterion passed
and nothing is NOT RUN. INFO lines are recorded but are not criteria. The result, with the loss histories (for the
figure), is written as JSON under $PROJECT/checks/check3_repro/.
"""
import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # checks/check3_repro/check.py -> repository root
PROJECT = Path(os.environ.get("PROJECT", "."))
CHECK_DIR = PROJECT / "checks" / "check3_repro"
ENTITY_PROJECT = "hasegawa01-allegheny-college/soap-cbs"
GROUP = "check3-repro"

# Values fixed in the job files (keep in sync with checks/check3_repro/*.sbatch).
B, SEQ_LEN, MEASURE_SKIP = 256, 1024, 20
DET_STEPS, DET_STOP = 100, 55
PROD_STEPS, PROD_STOP, EVAL_EVERY = 2560, 1280, 256
N_PROD = 4
T_975_DF3 = 3.182446305284263                    # t quantile 0.975, 3 degrees of freedom (N_PROD - 1)
PI_FACTOR = T_975_DF3 * math.sqrt(1 + 1 / N_PROD)  # 95% prediction interval for one more run: mean +/- 3.558 SD
DET_TASKS = {0: ("adamw", "a"), 1: ("adamw", "b"), 2: ("soap", "a"), 3: ("soap", "b")}
SEG_TASKS = {0: "adamw", 1: "soap"}
TIME_LIMITS = {"chk3-data": "00:15:00", "chk3-det": "00:40:00", "chk3-prod": "00:40:00",
               "chk3-det-seg1": "00:30:00", "chk3-det-seg2": "00:30:00",
               "chk3-prod-seg1": "00:30:00", "chk3-prod-seg2": "00:30:00"}
SU_PER_GPU_HOUR_H100 = 2
SAME_SETTINGS = ("method", "global_sequences", "seed", "optimizer_config_hash", "lr_schedule_hash",
                 "data_manifest_hash", "data_in_memory", "planned_tokens", "protocol_revision")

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


def task_of(row):
    """Array task number from sacct JobID '<array job>_<task>'."""
    return int(row["JobID"].rpartition("_")[2])


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ----------------------------------------------------------------------------- inputs: W&B (read only)

def series(run, key):
    """([(step, value)] of one logged key sorted by step, [steps whose row has the key None]).
    The W&B API (wandb 0.30.0) may return rows for steps at which the key was not logged, with value None
    (probe of 2026-09-29). Raises ValueError on a row without an integer _step or with a non-number value."""
    out, without = [], []
    for row in run.scan_history(keys=[key]):
        step, v = row.get("_step"), row.get(key)
        if isinstance(step, float) and step.is_integer():
            step = int(step)
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"unexpected W&B history row: {row!r}")
        if v is None:
            without.append(step)
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"unexpected W&B history row: {row!r}")
        out.append((step, float(v)))
    return sorted(out), sorted(without)


class WandbView:
    """The W&B runs of group check3-repro, read once."""

    def __init__(self):
        import wandb
        self.version = getattr(wandb, "__version__", None)
        self.runs = list(wandb.Api().runs(ENTITY_PROJECT, filters={"group": GROUP}))

    def named(self, name):
        return [r for r in self.runs if r.name == name]


# ----------------------------------------------------------------------------- checkpoints (CPU, read only)

def flatten(o, path=""):
    """(path, leaf) for every leaf of nested dicts / lists / tuples; tensors and numpy arrays are leaves."""
    if isinstance(o, dict):
        for k in sorted(o, key=str):
            yield from flatten(o[k], f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from flatten(v, f"{path}[{i}]")
    else:
        yield path, o


def compare_trees(a, b):
    """(max abs difference over floating-point tensors, number of tensors compared, problems).
    A problem is anything that is not a floating-point difference: a different structure, shape or dtype,
    an integer tensor or plain value that differs, or a NaN."""
    import numpy as np
    import torch
    la, lb = dict(flatten(a)), dict(flatten(b))
    problems = []
    only_a, only_b = sorted(set(la) - set(lb)), sorted(set(lb) - set(la))
    if only_a or only_b:
        problems.append(f"different structure: only in the first {only_a[:3]}, only in the second {only_b[:3]}")
    max_diff, n = 0.0, 0
    for k in sorted(set(la) & set(lb)):
        x, y = la[k], lb[k]
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (torch.is_tensor(x) and torch.is_tensor(y)):
                problems.append(f"{k}: tensor vs non-tensor")
                continue
            if tuple(x.shape) != tuple(y.shape) or x.dtype != y.dtype:
                problems.append(f"{k}: {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}")
                continue
            n += 1
            if x.is_floating_point():
                if x.numel() == 0:
                    continue
                d = (x.double() - y.double()).abs().max().item()
                if d != d:  # NaN
                    problems.append(f"{k}: NaN in the difference")
                    continue
                max_diff = max(max_diff, d)
            elif not torch.equal(x, y):
                problems.append(f"{k}: values differ ({x.dtype})")
        elif isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and np.array_equal(x, y)):
                problems.append(f"{k}: arrays differ")
        elif x != y:
            problems.append(f"{k}: {x!r} vs {y!r}")
    return max_diff, n, problems


def load_ckpt(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def det_setting(ck):
    a = ck.get("args") or {}
    return dict(precision=a.get("precision"), deterministic=a.get("deterministic"), compile=a.get("compile"))


def compare_ckpts(pa, pb):
    """Compare two train.py checkpoints: weights, the full optimizer state (incl. param groups), counters, RNG."""
    import torch
    torch.set_num_threads(2)  # login node: keep the load small
    a, b = load_ckpt(pa), load_ckpt(pb)
    w = compare_trees(a.get("model"), b.get("model"))
    s = compare_trees(a.get("optimizer"), b.get("optimizer"))
    r = compare_trees(a.get("rng"), b.get("rng"))
    counters = {k: (a.get(k), b.get(k)) for k in ("step", "cursor", "tokens_seen")}
    args_a, args_b = a.get("args") or {}, b.get("args") or {}
    res = dict(first=str(pa), second=str(pb),
               weights_max_abs=w[0], weights_tensors=w[1], weights_problems=w[2],
               state_max_abs=s[0], state_tensors=s[1], state_problems=s[2],
               counters=counters, counters_equal=all(x == y for x, y in counters.values()),
               rng_equal=not r[2] and r[0] == 0.0,
               args_that_differ=sorted(k for k in set(args_a) | set(args_b) if args_a.get(k) != args_b.get(k)),
               setting_first=det_setting(a), setting_second=det_setting(b))
    del a, b
    return res


def identical(res):
    return (res["weights_max_abs"] == 0.0 and not res["weights_problems"] and res["weights_tensors"] > 0
            and res["state_max_abs"] == 0.0 and not res["state_problems"] and res["state_tensors"] > 0
            and res["counters_equal"])


# ----------------------------------------------------------------------------- report

class Report:
    def __init__(self):
        self.rows = []
        self.data = {}          # measurements and histories, saved in the JSON
        self.sacct_seen = []    # every sacct row of the given jobs (for the data-hash criterion)

    def check(self, group, name, ok, detail=""):
        self.rows.append(dict(group=group, check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
        return bool(ok)

    def info(self, group, name, detail):
        self.rows.append(dict(group=group, check=name, result="INFO", detail=str(detail)))

    def not_run(self, group, why="no job id given"):
        self.rows.append(dict(group=group, check="job was run", result="NOT RUN", detail=why))


def commit_ok(rev, expected):
    return bool(rev) and not rev.endswith("-dirty") and (rev.startswith(expected) or expected.startswith(rev))


def add_all(rep, group, criteria):
    return all([rep.check(group, c, ok, d) for c, ok, d in criteria])


def the_record(by_job, row):
    recs = by_job.get(row["JobIDRaw"], [])
    return recs[0] if len(recs) == 1 else None


def run_criteria(row, by_job, name, steps, commit):
    """Slurm and ledger criteria of a run that should end normally after `steps` steps."""
    out = [("sacct JobName " + name, row["JobName"] == name, row["JobName"]),
           ("sacct State COMPLETED", row["State"] == "COMPLETED", row["State"]),
           ("sacct ExitCode 0:0", row["ExitCode"] == "0:0", row["ExitCode"]),
           ("time limit " + TIME_LIMITS[name], row["Timelimit"] == TIME_LIMITS[name], row["Timelimit"])]
    recs = by_job.get(row["JobIDRaw"], [])
    out.append(("exactly one ledger record for this job", len(recs) == 1, f"{len(recs)} record(s)"))
    if len(recs) == 1:
        r, t = recs[0], recs[0].get("throughput") or {}
        rev = str(r.get("protocol_revision"))
        out += [("ledger status complete", r.get("status") == "complete", r.get("status")),
                (f"steps_done = {steps}", t.get("steps_done") == steps, t.get("steps_done")),
                ("gpu_model contains H100", "H100" in str(r.get("gpu_model")), r.get("gpu_model")),
                ("protocol_revision = expected commit, not dirty", commit_ok(rev, commit), rev)]
    return out


def run_info(rep, group, row, by_job):
    wait = (ts(row["Start"]) - ts(row["Submit"])) if ts(row["Start"]) and ts(row["Submit"]) else None
    su = seconds(row["Elapsed"]) / 3600 * SU_PER_GPU_HOUR_H100 if row["Elapsed"] else None
    rep.info(group, "sacct", f"job {row['JobID']} (raw {row['JobIDRaw']}), node {row['NodeList']}, start "
                              f"{row['Start']}, end {row['End']}, wait {wait}, elapsed {row['Elapsed']}, SU from "
                              f"sacct elapsed x 2 = {su if su is None else round(su, 3)}")
    for r in by_job.get(row["JobIDRaw"], []):
        t = r.get("throughput") or {}
        rep.info(group, "ledger", f"run_id {r.get('run_id')}, status {r.get('status')}, steps_done "
                                  f"{t.get('steps_done')}, first/final train loss {t.get('first_train_loss')} / "
                                  f"{t.get('final_train_loss')}, final val loss {t.get('final_val_loss')}, step time "
                                  f"median {t.get('step_time_median_s')} s, tokens/s {t.get('tokens_per_s')}, "
                                  f"startup_s {t.get('startup_s')}")


def get_rows(rep, group, job, expected_n=None):
    try:
        rows = sacct_rows(job)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        rep.check(group, "sacct rows found", False, repr(e))
        return []
    if expected_n is not None:
        rep.check(group, f"{expected_n} sacct row(s)", len(rows) == expected_n, [r["JobID"] for r in rows])
    rep.sacct_seen += rows
    return rows


def wandb_run(rep, g, view, run_id):
    runs = view.named(run_id) if view else []
    if not rep.check(g, f"exactly one W&B run named {run_id}", len(runs) == 1, f"{len(runs)} run(s)"):
        return None
    return runs[0]


def record_history(rep, label, run, keys=("train/loss", "val/loss")):
    h = dict(wandb_id=run.id, name=run.name, state=run.state)
    for key in keys:
        try:
            pts, without = series(run, key)
            h[key] = dict(steps=[s for s, _ in pts], values=[v for _, v in pts], steps_without=without)
        except Exception as e:  # noqa: BLE001 - reported, not raised
            h[key] = dict(error=repr(e))
    rep.data.setdefault("histories", {})[label] = h
    return h


def compare_and_report(rep, g, pa, pb, what):
    """Criteria: the two checkpoints are identical (weights, optimizer state, counters)."""
    try:
        res = compare_ckpts(pa, pb)
    except Exception as e:  # noqa: BLE001
        rep.check(g, f"{what}: checkpoints could be compared", False, repr(e))
        return None
    rep.check(g, f"{what}: weights identical (max abs difference 0.0)",
              res["weights_max_abs"] == 0.0 and not res["weights_problems"] and res["weights_tensors"] > 0,
              f"max abs diff {res['weights_max_abs']!r} over {res['weights_tensors']} tensors; "
              f"problems {res['weights_problems'][:3]}")
    rep.check(g, f"{what}: optimizer state identical (max abs difference 0.0, same structure)",
              res["state_max_abs"] == 0.0 and not res["state_problems"] and res["state_tensors"] > 0,
              f"max abs diff {res['state_max_abs']!r} over {res['state_tensors']} tensors; "
              f"problems {res['state_problems'][:3]}")
    rep.check(g, f"{what}: same step, data cursor and tokens_seen", res["counters_equal"], res["counters"])
    rep.info(g, f"{what}: RNG state equal", res["rng_equal"])
    rep.info(g, f"{what}: args that differ", res["args_that_differ"])
    rep.data.setdefault("checkpoint_comparisons", []).append(dict(what=f"{g}: {what}", **res))
    return res


def det_setting_check(rep, g, res, which):
    s = res[which]
    rep.check(g, f"checkpoint made with fp32, deterministic, no compile ({which.split('_')[1]})",
              s == dict(precision="fp32", deterministic=True, compile=False), s)


# ----------------------------------------------------------------------------- 3-A data

def check_data(rep, job):
    g = "3-A data"
    rows = get_rows(rep, g, job, 1)
    if len(rows) != 1:
        return None
    row = rows[0]
    rep.check(g, "sacct JobName chk3-data", row["JobName"] == "chk3-data", row["JobName"])
    rep.check(g, "sacct State COMPLETED", row["State"] == "COMPLETED", row["State"])
    rep.check(g, "sacct ExitCode 0:0", row["ExitCode"] == "0:0", row["ExitCode"])
    path = CHECK_DIR / f"data_check_{row['JobIDRaw']}.json"
    if not rep.check(g, "data-check result written by the job", path.exists(), path):
        return None
    d = json.loads(path.read_text())
    for s in ("train", "dev"):
        v = (d.get("splits") or {}).get(s) or {}
        rep.check(g, f"{s}.bin sha256 = manifest", bool(v.get("match")) and v.get("sha256") == v.get("manifest_sha256"),
                  f"{v.get('sha256')} vs {v.get('manifest_sha256')}")
        rep.info(g, f"{s}.bin", f"{v.get('bytes')} bytes, {v.get('n_seq')} sequences, read in {v.get('seconds')} s "
                                f"({v.get('MBps')} MB/s)")
    rep.info(g, "read on", f"host {d.get('host')}, manifest sha256 {d.get('manifest_sha256')}, revision "
                           f"{d.get('manifest_revision')}")
    rep.data["data_check"] = d
    return d


def check_data_everywhere(rep, data, by_job, fresh_first_losses):
    g = "3-A data"
    recs = [r for row in rep.sacct_seen if row["JobName"] != "chk3-data" for r in by_job.get(row["JobIDRaw"], [])]
    hashes = sorted({str(r.get("data_manifest_hash")) for r in recs})
    want = (data or {}).get("manifest_sha256")
    rep.check(g, "every check-3 run records data_manifest_hash = sha256 of manifest.json measured in 3-A",
              bool(want) and len(recs) > 0 and hashes == [want], f"{len(recs)} records; hashes {hashes}; 3-A {want}")
    values = [v for _, v in fresh_first_losses]
    rep.check(g, f"production runs from step 0 ({N_PROD} of 3-C + 3-E part 1): identical train loss at step 1",
              len(values) == N_PROD + 1 and all(is_number(v) for v in values) and len(set(values)) == 1,
              fresh_first_losses)


# ----------------------------------------------------------------------------- 3-B re-run, deterministic

def check_det_repeat(rep, job, by_job, view, commit):
    g = "3-B re-run (det)"
    rows = get_rows(rep, g, job, len(DET_TASKS))
    ckpts, hist = {}, {}
    for row in rows:
        opt, r = DET_TASKS.get(task_of(row), ("?", "?"))
        gt = f"{g} {opt} {r}"
        add_all(rep, gt, run_criteria(row, by_job, "chk3-det", DET_STEPS, commit))
        run_id = f"chk3_det_{opt}_{r}_{job}"
        ck = CHECK_DIR / "ckpt" / run_id / "final.pt"
        if rep.check(gt, "final checkpoint exists", ck.exists(), ck):
            ckpts[(opt, r)] = ck
        runs = view.named(run_id) if view else []
        if len(runs) == 1:
            hist[(opt, r)] = record_history(rep, f"3-B {opt} {r}", runs[0], keys=("train/loss",))
        rep.info(gt, "W&B runs with this name", len(runs))
        run_info(rep, gt, row, by_job)
    for opt in ("adamw", "soap"):
        a, b = ckpts.get((opt, "a")), ckpts.get((opt, "b"))
        if not (a and b):
            rep.check(f"{g} {opt}", "both checkpoints available to compare", False, f"a {a}, b {b}")
            continue
        res = compare_and_report(rep, f"{g} {opt}", a, b, "a vs b")
        if res:
            det_setting_check(rep, f"{g} {opt}", res, "setting_first")
            det_setting_check(rep, f"{g} {opt}", res, "setting_second")
        ha, hb = hist.get((opt, "a")), hist.get((opt, "b"))
        if ha and hb and "values" in ha["train/loss"] and "values" in hb["train/loss"]:
            same = ha["train/loss"] == hb["train/loss"]
            rep.info(f"{g} {opt}", "W&B train/loss of a and b identical at every logged step",
                     f"{same} ({len(ha['train/loss']['steps'])} points)")
    return ckpts


# ----------------------------------------------------------------------------- 3-C re-run, production

def check_prod_repeat(rep, job, by_job, view, commit):
    g = "3-C re-run (prod)"
    rows = get_rows(rep, g, job, N_PROD)
    recs, firsts, hists = [], [], []
    for row in rows:
        gt = f"{g} task {row['JobID']}"
        add_all(rep, gt, run_criteria(row, by_job, "chk3-prod", PROD_STEPS, commit))
        rec = the_record(by_job, row)
        if rec is not None:
            recs.append(rec)
            firsts.append((rec.get("run_id"), (rec.get("throughput") or {}).get("first_train_loss")))
        run = wandb_run(rep, gt, view, f"chk3_prod_{row['JobID']}")
        if run is not None:
            cfg = dict(run.config)
            rep.check(gt, "W&B config precision bf16 and compile true",
                      cfg.get("precision") == "bf16" and cfg.get("compile") is True,
                      f"precision {cfg.get('precision')}, compile {cfg.get('compile')}")
            hists.append(record_history(rep, f"3-C {row['JobID']}", run))
        run_info(rep, gt, row, by_job)
    diff = {k: sorted({json.dumps(r.get(k), sort_keys=True) for r in recs}) for k in SAME_SETTINGS}
    rep.check(g, f"the {N_PROD} ledger records have the same settings", len(recs) == N_PROD and
              all(len(v) == 1 for v in diff.values()),
              {k: v for k, v in diff.items() if len(v) != 1} or f"equal: {', '.join(SAME_SETTINGS)}")
    finals = [(r.get("throughput") or {}).get("final_val_loss") for r in recs]
    ok = rep.check(g, f"final val loss (step {PROD_STEPS}) recorded for all {N_PROD} runs",
                   len(finals) == N_PROD and all(is_number(v) for v in finals), finals)
    out = dict(finals=finals if ok else None, fresh_first_losses=firsts, val_by_step={})
    if ok:
        m, sd = statistics.mean(finals), statistics.stdev(finals)
        out.update(mean=m, sd=sd, lo=m - PI_FACTOR * sd, hi=m + PI_FACTOR * sd)
        rep.info(g, f"RESULT final val loss at step {PROD_STEPS} ({N_PROD} runs)",
                 f"{[round(v, 4) for v in finals]}; mean {m:.4f}, SD {sd:.4f}, max - min {max(finals) - min(finals):.4f}")
    # val loss at every 256 steps (W&B) and train loss at every 10 steps (W&B), across the runs
    val = {}
    for h in hists:
        v = h.get("val/loss") or {}
        for s, x in zip(v.get("steps", []), v.get("values", [])):
            val.setdefault(s, []).append(x)
    out["val_by_step"] = val
    if val:
        rep.info(g, "RESULT val loss across runs at each eval step: step: max - min (n runs)",
                 "; ".join(f"{s}: {max(xs) - min(xs):.4f} ({len(xs)})" for s, xs in sorted(val.items())))
    tr = {}
    for h in hists:
        v = h.get("train/loss") or {}
        for s, x in zip(v.get("steps", []), v.get("values", [])):
            tr.setdefault(s, []).append(x)
    full = {s: xs for s, xs in tr.items() if len(xs) == N_PROD}
    if full:
        rng = {s: max(xs) - min(xs) for s, xs in full.items()}
        worst = max(rng, key=rng.get)
        rep.info(g, "RESULT train loss across runs: max - min at steps 1, 300, 1280, 2560, and the largest",
                 f"1: {rng.get(1)}, 300: {rng.get(300)}, 1280: {rng.get(1280)}, 2560: {rng.get(2560)}; "
                 f"largest {rng[worst]:.4f} at step {worst}")
    rep.info(g, "tokens/s of the runs", [(r.get("throughput") or {}).get("tokens_per_s") for r in recs])
    rep.data["3-C"] = {k: v for k, v in out.items() if k != "val_by_step"}
    return out


# ----------------------------------------------------------------------------- 3-D resume, deterministic

def check_det_resume(rep, seg1, seg2, by_job, view, commit, det_ckpts):
    g = "3-D resume (det)"
    end1, part1_ckpt = {}, {}
    if seg1 is None:
        rep.not_run(g + " part 1")
    else:
        for row in get_rows(rep, g + " part 1", seg1, len(SEG_TASKS)):
            opt = SEG_TASKS.get(task_of(row), "?")
            gt = f"{g} {opt} part 1"
            add_all(rep, gt, run_criteria(row, by_job, "chk3-det-seg1", DET_STOP, commit))
            ck = CHECK_DIR / "ckpt" / f"chk3_detseg1_{opt}_{seg1}" / "final.pt"
            if rep.check(gt, "final.pt exists", ck.exists(), ck):
                part1_ckpt[opt] = ck
            end1[opt] = ts(row["End"])
            run_info(rep, gt, row, by_job)
    if seg2 is None:
        rep.not_run(g + " part 2")
        return
    for row in get_rows(rep, g + " part 2", seg2, len(SEG_TASKS)):
        opt = SEG_TASKS.get(task_of(row), "?")
        gt = f"{g} {opt} part 2"
        add_all(rep, gt, run_criteria(row, by_job, "chk3-det-seg2", DET_STEPS, commit))
        start2 = ts(row["Start"])
        rep.check(gt, "started after part 1 ended", bool(start2 and end1.get(opt) and start2 >= end1[opt]),
                  f"part 1 end {end1.get(opt)}, part 2 start {start2}")
        rec = the_record(by_job, row)
        if rec is not None:
            t = rec.get("throughput") or {}
            parent, p1 = rec.get("parent_checkpoint"), part1_ckpt.get(opt)
            rep.check(gt, "parent_checkpoint = part 1's final.pt",
                      bool(parent and p1) and Path(parent).resolve() == p1.resolve(), f"{parent} vs {p1}")
            want = DET_STEPS - DET_STOP - MEASURE_SKIP
            rep.check(gt, f"only the remaining steps run in this job (measured_steps = {want})",
                      t.get("measured_steps") == want, t.get("measured_steps"))
        ck = CHECK_DIR / "ckpt" / f"chk3_detseg2_{opt}_{seg2}" / "final.pt"
        ref = det_ckpts.get((opt, "a"))
        if rep.check(gt, "final checkpoint exists, and 3-B run a's to compare with", ck.exists() and bool(ref),
                     f"{ck} ({ck.exists()}), 3-B a {ref}"):
            res = compare_and_report(rep, gt, ck, ref, "resumed vs 3-B run a")
            if res:
                det_setting_check(rep, gt, res, "setting_first")
        runs = view.named(f"chk3_detseg2_{opt}_{seg2}") if view else []
        if len(runs) == 1:
            record_history(rep, f"3-D {opt} part 2", runs[0], keys=("train/loss",))
        run_info(rep, gt, row, by_job)


# ----------------------------------------------------------------------------- 3-E resume, production

def check_prod_resume(rep, seg1, seg2, by_job, view, commit, prod):
    g = "3-E resume (prod)"
    end1, p1, first = None, None, None
    if seg1 is None:
        rep.not_run(g + " part 1")
    else:
        rows = get_rows(rep, g + " part 1", seg1, 1)
        if rows:
            row = rows[0]
            gt = g + " part 1"
            add_all(rep, gt, run_criteria(row, by_job, "chk3-prod-seg1", PROD_STOP, commit))
            ck = CHECK_DIR / "ckpt" / f"chk3_prodseg1_{row['JobIDRaw']}" / "final.pt"
            if rep.check(gt, "final.pt exists", ck.exists(), ck):
                p1 = ck
            rec = the_record(by_job, row)
            if rec is not None:
                first = (rec.get("run_id"), (rec.get("throughput") or {}).get("first_train_loss"))
                v1280 = (prod.get("val_by_step") or {}).get(PROD_STOP) or []
                rep.info(gt, f"val loss at step {PROD_STOP}: this run vs 3-C (min, max)",
                         f"{(rec.get('throughput') or {}).get('final_val_loss')} vs "
                         f"{(min(v1280), max(v1280)) if v1280 else None}")
            runs = view.named(f"chk3_prodseg1_{row['JobIDRaw']}") if view else []
            if len(runs) == 1:
                record_history(rep, "3-E part 1", runs[0])
            end1 = ts(row["End"])
            run_info(rep, gt, row, by_job)
    if seg2 is None:
        rep.not_run(g + " part 2")
        return first
    rows = get_rows(rep, g + " part 2", seg2, 1)
    if not rows:
        return first
    row = rows[0]
    gt = g + " part 2"
    add_all(rep, gt, run_criteria(row, by_job, "chk3-prod-seg2", PROD_STEPS, commit))
    start2 = ts(row["Start"])
    rep.check(gt, "started after part 1 ended", bool(start2 and end1 and start2 >= end1),
              f"part 1 end {end1}, part 2 start {start2}")
    rec = the_record(by_job, row)
    if rec is not None:
        t = rec.get("throughput") or {}
        parent = rec.get("parent_checkpoint")
        rep.check(gt, "parent_checkpoint = part 1's final.pt",
                  bool(parent and p1) and Path(parent).resolve() == p1.resolve(), f"{parent} vs {p1}")
        rep.check(gt, f"tokens_seen = {PROD_STEPS} x {B} x {SEQ_LEN}", t.get("tokens_seen") == PROD_STEPS * B * SEQ_LEN,
                  t.get("tokens_seen"))
        want = PROD_STEPS - PROD_STOP - MEASURE_SKIP
        rep.check(gt, f"only the remaining steps run in this job (measured_steps = {want})",
                  t.get("measured_steps") == want, t.get("measured_steps"))
        v = t.get("final_val_loss")
        if prod.get("finals"):
            lo, hi = prod["lo"], prod["hi"]
            rep.check(gt, f"final val loss in the 95% prediction interval of 3-C (mean +/- {PI_FACTOR:.3f} SD)",
                      is_number(v) and lo <= v <= hi,
                      f"{v} in [{lo:.4f}, {hi:.4f}] (3-C mean {prod['mean']:.4f}, SD {prod['sd']:.4f})")
            rep.data["3-E"] = dict(final_val_loss=v, lo=lo, hi=hi)
        else:
            rep.check(gt, "3-C final val losses available for the interval", False, "3-C incomplete")
    runs = view.named(f"chk3_prodseg2_{row['JobIDRaw']}") if view else []
    if len(runs) == 1:
        h = record_history(rep, "3-E part 2", runs[0])
        val = prod.get("val_by_step") or {}
        pts = dict(zip((h.get("val/loss") or {}).get("steps", []), (h.get("val/loss") or {}).get("values", [])))
        rep.info(gt, "val loss after the resume: step: this run (3-C min, max)",
                 "; ".join(f"{s}: {x:.4f} ({min(val[s]):.4f}, {max(val[s]):.4f})" if val.get(s) else f"{s}: {x:.4f}"
                           for s, x in sorted(pts.items())))
    run_info(rep, gt, row, by_job)
    return first


# ----------------------------------------------------------------------------- probe (before the jobs)

def probe_ckpt(pa, pb):
    """Compare two existing checkpoint files the way the checker does and print the result. Changes nothing."""
    import torch
    print(f"torch {torch.__version__}")
    t = time.time()
    res = compare_ckpts(pa, pb)
    print(f"first : {pa}\nsecond: {pb}")
    print(f"weights: max abs diff {res['weights_max_abs']!r} over {res['weights_tensors']} tensors; "
          f"problems {len(res['weights_problems'])} {res['weights_problems'][:3]}")
    print(f"optimizer state: max abs diff {res['state_max_abs']!r} over {res['state_tensors']} tensors; "
          f"problems {len(res['state_problems'])} {res['state_problems'][:3]}")
    print(f"counters (first, second): {res['counters']}; equal: {res['counters_equal']}")
    print(f"RNG equal: {res['rng_equal']}; args that differ: {res['args_that_differ']}")
    print(f"settings: first {res['setting_first']}, second {res['setting_second']}")
    print(f"-> {'IDENTICAL' if identical(res) else 'DIFFERENT'} ({time.time() - t:.1f} s, read only)")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-commit", help="commit the jobs were submitted with (required unless --probe-ckpt)")
    p.add_argument("--data", help="job id of 3-A (verify_data.sbatch)")
    p.add_argument("--det-repeat", help="array job id of 3-B (det_repeat.sbatch)")
    p.add_argument("--prod-repeat", help="array job id of 3-C (prod_repeat.sbatch)")
    p.add_argument("--det-seg1", help="array job id of 3-D part 1 (det_seg1.sbatch)")
    p.add_argument("--det-seg2", help="array job id of 3-D part 2 (det_seg2.sbatch)")
    p.add_argument("--prod-seg1", help="job id of 3-E part 1 (prod_seg1.sbatch)")
    p.add_argument("--prod-seg2", help="job id of 3-E part 2 (prod_seg2.sbatch)")
    p.add_argument("--ledger", default=str(CHECK_DIR / "runs.jsonl"))
    p.add_argument("--no-save", action="store_true", help="do not write the JSON result file")
    p.add_argument("--probe-ckpt", nargs=2, metavar=("A", "B"), help="only compare two checkpoint files and print")
    args = p.parse_args()
    if args.probe_ckpt:
        probe_ckpt(*args.probe_ckpt)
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

    data = check_data(rep, args.data) if args.data else rep.not_run("3-A data")
    det_ckpts = check_det_repeat(rep, args.det_repeat, by_job, view, c) if args.det_repeat else {}
    if not args.det_repeat:
        rep.not_run("3-B re-run (det)")
    prod = check_prod_repeat(rep, args.prod_repeat, by_job, view, c) if args.prod_repeat else {}
    if not args.prod_repeat:
        rep.not_run("3-C re-run (prod)")
    if args.det_seg1 or args.det_seg2:
        check_det_resume(rep, args.det_seg1, args.det_seg2, by_job, view, c, det_ckpts)
    else:
        rep.not_run("3-D resume (det)")
    first_e = None
    if args.prod_seg1 or args.prod_seg2:
        first_e = check_prod_resume(rep, args.prod_seg1, args.prod_seg2, by_job, view, c, prod)
    else:
        rep.not_run("3-E resume (prod)")
    if args.data:
        firsts = list(prod.get("fresh_first_losses") or []) + ([first_e] if first_e else [])
        check_data_everywhere(rep, data, by_job, firsts)
    rep.check("all", "every line of the check-3 ledger is valid JSON", not bad,
              f"{len(records) + len(bad)} lines; invalid: {bad[:20]}")
    names = {row["JobID"] for row in rep.sacct_seen}
    rep.info("all", f"W&B runs in group {GROUP}", sorted(r.name for r in view.runs))

    for r in rep.rows:
        print(f"{r['result']:8s} {r['group']:34s} {r['check']}: {r['detail']}")
    n = {k: sum(1 for r in rep.rows if r["result"] == k) for k in ("PASS", "FAIL", "NOT RUN", "INFO")}
    passed = n["FAIL"] == 0 and n["NOT RUN"] == 0 and n["PASS"] > 0
    print(f"\nPASS {n['PASS']}, FAIL {n['FAIL']}, NOT RUN {n['NOT RUN']}, INFO {n['INFO']} -> "
          f"{'ALL PASSED' if passed else 'NOT PASSED'}")

    if not args.no_save:
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        out = CHECK_DIR / f"check_repro_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(dict(
            passed=passed, counts=n, rows=rep.rows, data=rep.data, sacct=rep.sacct_seen, args=vars(args),
            jobs_seen=sorted(names), checker_commit=git_commit(), wandb_version=view.version,
            host=socket.gethostname(), time=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            ledger_lines=len(records) + len(bad), ledger_invalid_lines=bad), indent=2, default=str) + "\n")
        print(f"written: {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
