"""exp03 stream M stage 3 on Anvil (spec 11-4c secs. 5 and 7, todo/todo9.md stage 3): the plan of the stage-3 runs and
the parts of experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh that are written in Python.

    plan        --ledger-dir --submissions --queue --sacct --inputs --s2-plan --data-dir [--now] --out
                Sec. 5: the state of every configuration (T rule), of the fixed batches (K rule), the gates, and the
                runs that may be submitted now (submittable, in the order of sec. 5.5), waiting, not finished and
                stop. --out gets the JSON (a new file) and $PROJECT/runs/exp03/s3_plans/<UTC time>.json (the
                directory next to --submissions) the same; the console a summary.
    inputs-add  --inputs (--calib-open <calib_open.json> --plan <s3_plan_v1.json> | --recheck <recheck_open.json> |
                --base-interval <spec 11-4d's output>): one line appended to s3_inputs.json (sec. 5.1).
    nocal-plan  --out: sec. 2's s3_nocal_plan.json (open: theta_nocal = 4.0261^(-1/2) to 10 significant digits).
    decide      the submit's checks 2-8 of sec. 7, the choice of the runs and their jobs (the inputs are the files the
                submit wrote from squeue, sacct, scontrol and mybalance); writes --decision and prints what is
                shown before the answer.
    same        --a --b: exit 0 if two decisions submit the same jobs with the same queue and SU (sec. 7: read
                again after the answer).
    job-file    --decision --index --jobs-dir --submissions: <jobs dir>/<NN>.json (600, never overwritten).
    record      --submissions (--deferred | --refused | --submitted | --cancelled | --recovered) ...: one line of
                s3_submissions.jsonl (sec. 7, C13).
    ack         <the plan's inputs> --unit --why: revision 1 item 2's ack line for a diverged or cannot_plan unit.
    retry-ok    <the plan's inputs> --label --why: revision 2 D-c's retry_ok line for a label stopped as lost twice.
    show-jobs   --decision: the jobs' sbatch commands and job files (DRY_RUN).
numpy and the standard library (scripts/track3_sweep_plan.py's decide, k_max and shard_tokens are imported and not
changed). Theta, the points' n and m and the content and SHA-256 of a closed plan JSON are never read: of a plan the
tool uses its path and the version k of its name s3_plan_v<k>.json, of calib_open.json and recheck_open.json only the
times, passed, estimator, run_id, calibration_run, plan_path, latest_version and latest_plan_path (C5, decisions 91, 94,
96, 108). Exit codes: 0 done, 1 refused or stopped (the reason is printed).
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_s2_ledger as S2  # noqa: E402 - RUN1_SAME and CODE_FILES_S2 only (todo9.md: its names are not used)
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402
from track3_ledger import LedgerError, read_ledger, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EST = timezone(timedelta(hours=-5), "EST")
LAST_SUBMIT = datetime(2026, 11, 29, 23, 59, 59, tzinfo=EST)  # R2's 2
NO_SUBMIT_FROM = datetime(2026, 11, 30, 0, 0, 0, tzinfo=EST)
VERDICT_AT = datetime(2026, 11, 30, 23, 59, 59, tzinfo=EST)  # t* of todo9.md's boundary
S2_PLAN = "experiments/exp03_track3_baseline/results/todo9_s2_plan_20261101T1354.json"
S2_PLAN_SHA256 = "b0d2f913d670f61404c5be8df7853b472c7cdfb0f702dd3207c834cf9cbf50e6"
TODO9 = "experiments/exp03_track3_baseline/todo/todo9.md"
# Sec. 7 item 3 (C17) and revision 2 item 3: the sections the first submission's commit fixes
TODO9_HEADS = ("## 段階3：判定の「行えなかった」の境目", "## Anvilの固定batchの足し方",
               "## 主の2水準の固定batchの最初の10本のjobの分け方")
B1 = TP.BASE
K_EQ_MAX = S3.T_MAX // B1  # 10,375
BETA1 = dict(value=TP.BETA1_TODO8)
N_SHARDS, N_TRAIN = 103, 95  # decision 8: the shards 0-94 in name order
# Sec. 3's first ten runs of each main level and their two jobs (revision 2 D-b), kept in the ledger since revision 4
# item 1
FIRST_TEN, PARTS, PART_SPLIT = L.FIRST_TEN, L.PARTS, L.PART_SPLIT
CONFIG_ROLES = ("adapt_up", "adapt_s1", "simple")
LIVE = ("RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "REQUEUED", "RESIZING", "SUSPENDED")
# Sec. 7: Anvil's numbers
PROJECT_ANVIL = "/anvil/projects/x-cis261753"
ACCOUNT = "cis261753-ai"
SU_LIMIT = 180  # R2's 5
WINDOW_GPUS = 6  # R1's (ii)
JOB_PREFIX = L.JOB_PREFIX  # exp03-todo9-s3-
T12 = re.compile(r"t12s33-(?P<label>[wh][1-3])(?:r(?P<n>[1-9][0-9]*))?")
T12_FIRST, T12_SECOND = ("w1", "h1", "w2", "h2"), ("w3", "h3")
RUN1_LEDGER = "exp03-step5-muonh-s0_dang_B524288_K3250_j49993242.json"
S2_REPRO_LEDGER = "exp03-step5-muonh-s2_repro_mu0950_B524288_K3250_j50033738.json"
CHECK_JOB = "50088227"
BACKUP = "bridges2_backup_2026-11/ledger/runs"
GRES = re.compile(r"(?:^|,)gres/gpu=(?P<n>[0-9]+)(?:,|$)")
REFUSALS = ("1", "2", "3", "4", "5", "6", "6_unreadable", "7_low", "7_unreadable", "8")  # revision 1 item 3


class PlanError(Exception):
    pass


# ----------------------------------------------------------------------------- small parts

def parse_now(text=None):
    if not text:
        return datetime.now(timezone.utc)
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise PlanError(f"--now {text!r} has no time zone")
    return t


def times(t):
    return dict(time_est=t.astimezone(EST).strftime("%Y-%m-%d %H:%M:%S EST"),
                time_utc=t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))


def read_jsonl(path, what):
    """The lines of a JSON Lines file; [] if it does not exist."""
    p = Path(path)
    if not p.exists():
        return []
    try:
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        raise PlanError(f"{what} {path} cannot be read ({type(e).__name__})") from None


def read_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise PlanError(f"{what} {path} cannot be read ({type(e).__name__})") from None


def append_line(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def slurm_seconds(text):
    """[D-]HH:MM:SS, H:MM:SS or MM:SS in seconds; None if it is none of these (UNLIMITED, INVALID)."""
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d{2})", (text or "").strip())
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    if m.group(2) is None and m.group(1) is not None:  # D-MM:SS is not a Slurm form
        return None
    return ((d * 24 + h) * 60 + mi) * 60 + s


def unit_of(e):
    """The configuration (or the batch) of a run, the unit of todo9.md's boundary (sec. 7, C13)."""
    if e["role"] == "fixed":
        return f"fixed_mu{e['level']}_B{e['batch_tokens']}"
    return f"{e['role']}_mu{e['level']}"


def make_entry(role, level, *, tokens=None, batch=None, steps=None, setting=None, plan=None, retry_of=None):
    """A run of sec. 3 with the fields of a job file (sec. 7 item 8)."""
    e = dict(label=None, role=role, level=level, mult=L.MULT_OF[level], tokens=tokens, batch_tokens=batch,
             train_steps=steps, setting=setting, plan_path=None, plan_key=L.plan_key_of(role), plan_version=None,
             priority=L.priority_of(role, level, tokens), retry_of=retry_of, cap_s=None)
    if role != "fixed":
        e["plan_path"], e["plan_version"] = plan
    e["label"] = L.label_of(e)
    e["cap_s"] = L.run_cap_s(e)
    bad = L.entry_problems(e)
    if bad:
        raise PlanError(f"{e['label']}: {'; '.join(bad)}")
    return e


def order_key(e):
    size = (e["tokens"],) if e["role"] != "fixed" else (e["batch_tokens"], e["train_steps"])
    return (e["priority"], L.LEVEL_ORDER.index(e["level"]), L.RUN_ROLES.index(e["role"]), size)


# ----------------------------------------------------------------------------- the inputs (sec. 5.1)

def read_s2_plan(path):
    """Stage 2's plan (SHA-256 checked): the selected multipliers, each level's rows (setting, mult, k_first) and the
    first ten runs of the main levels, which must be sec. 3's (exit 1 otherwise), and K_max. No loss is read."""
    if sha256_file(path) != S2_PLAN_SHA256:
        raise PlanError(f"--s2-plan {path} is not {S2_PLAN} (SHA-256 {S2_PLAN_SHA256[:8]}...)")
    plan = read_json(path, "--s2-plan")
    levels = {lv["level"]: lv for lv in plan["levels"]}
    out = dict(k_max={int(b): k for b, k in plan["constants"]["k_max"].items()}, levels={})
    for level in L.LEVEL_ORDER:
        lv = levels[level]
        if lv["lr"]["selected"] != L.MULT_OF[level]:
            raise PlanError(f"level {level}: stage 2 selected x{lv['lr']['selected']}, sec. 3 has x{L.MULT_OF[level]}")
        rows = {b["batch_tokens"]: dict(setting=b["setting"], mult=b["mult"], k_first=b["k_first"],
                                        runs=[(r["K"], int(r["job"])) for r in b["runs"]]) for b in lv["batches"]}
        for b, row in rows.items():
            if row["mult"] != L.MULT_OF[level] or (b in L.FIXED_BATCHES and row["setting"] != L.fixed_setting(level, b)):
                raise PlanError(f"level {level} B {b}: stage 2's setting {row['setting']} x{row['mult']} is not sec. 3's")
        first = []
        if level in L.MAIN_LEVELS:
            sel = lv["lr"]["selected_run_id"]
            pts = [p for p in lv["points"] if p["run_id"] == sel]
            if "_K3250_" not in sel or len(pts) != 1 or (pts[0]["K"], pts[0]["batch_tokens"]) != (3250, B1):
                raise PlanError(f"level {level}: the selected LR run is not 1x K 3250 in levels[].points")
            for b in sorted(rows):
                ks = [k for k, _ in sorted(rows[b]["runs"], key=lambda r: r[1])]
                first += [(b, k) for k in ([3250] if b == B1 else []) + ks]
            if tuple(first) != FIRST_TEN[level]:
                raise PlanError(f"level {level}: the first ten runs of stage 2's plan are not those of sec. 3")
        out["levels"][level] = dict(rows=rows, first=first)
    return out


def k_maxes(data_dir, s2):
    """C8: K_max(b) over the first 95 shards in name order; it must be stage 2's (exit 1 otherwise)."""
    sizes = TP.shard_tokens(data_dir)
    if len(sizes) != N_SHARDS:
        raise PlanError(f"{len(sizes)} train shards in {data_dir}, {N_SHARDS} expected (decision 8)")
    out = {}
    for b in L.FIXED_BATCHES:
        out[b], _ = TP.k_max(sizes[:N_TRAIN], b)
        if out[b] != s2["k_max"].get(b):
            raise PlanError(f"K_max at B {b} is {out[b]}, stage 2's plan has {s2['k_max'].get(b)}")
    return out


def checked_file(line, what):
    """A file named in s3_inputs.json, its SHA-256 checked again (sec. 5.1)."""
    path = line.get("path")
    try:
        got = sha256_file(path)
    except (OSError, TypeError) as e:
        raise PlanError(f"{what} {path} cannot be read ({type(e).__name__})") from None
    if got != line.get("sha256"):
        raise PlanError(f"{what} {path} is not the file added to s3_inputs.json (its SHA-256 changed)")
    return read_json(path, what)


def interval_batches(data, what):
    batches = data.get("batches") if isinstance(data, dict) else None
    if not isinstance(batches, list) or not batches or any(not L.is_int(b) or b not in L.FIXED_BATCHES
                                                           for b in batches):
        raise PlanError(f"{what} has no list 'batches' of batches of {L.FIXED_BATCHES}")
    return batches


def read_inputs(path):
    """s3_inputs.json: the plan's versions {k: path}, the gates {estimator: line} and the base level's interval."""
    lines = read_jsonl(path, "--inputs")
    out = dict(calib=None, rechecks={}, versions={}, base_batches=[], lines=lines)
    for line in lines:
        kind = line.get("kind")
        if kind == "calib":
            checked_file(line, "calib_open.json")
            out["calib"] = line
            out["versions"][1] = line["plan_path"]
        elif kind == "recheck":
            checked_file(line, "recheck_open.json")
            out["rechecks"][line["estimator"]] = line
            if line["passed"] is False:
                out["versions"][line["version"]] = line["plan_path"]
        elif kind == "base_interval":
            for b in interval_batches(checked_file(line, "the base interval"), "the base interval"):
                if b not in out["base_batches"]:
                    out["base_batches"].append(b)
        else:
            raise PlanError(f"--inputs has a line of kind {kind!r}")
    out["latest"] = max(out["versions"]) if out["versions"] else None
    return out


def read_submissions(path):
    return read_jsonl(path, "--submissions")


def submitted_lines(subs):
    return [s for s in subs if s.get("kind") in ("submitted", "recovered")]


def read_queue(path):
    """{job id: (name, state)} of `squeue -h -u $USER -o "%i %j %T"`."""
    out = {}
    if path is None:
        return out
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) >= 2 and f[0].isdigit():
            out[f[0]] = (f[1], f[2] if len(f) > 2 else "")
    return out


def read_sacct(path):
    """{job id: dict(name, state, start)} of `sacct -X -P -n ... --format=JobID,JobName%40,State,Start`."""
    out = {}
    if path is None:
        return out
    for line in Path(path).read_text().splitlines():
        f = line.split("|")
        if len(f) >= 4 and f[0].strip().isdigit():
            out[f[0].strip()] = dict(name=f[1].strip(), state=f[2].strip(), start=f[3].strip())
    return out


# ----------------------------------------------------------------------------- the runs (sec. 5.2)

# Sec. 5.2's points: the ledger's functions (its run-record --invalid refuses a point by the same conditions)
copy_point, fixed_point, check_verdict = L.copy_point, L.fixed_point, L.check_verdict


class Runs:
    """The attempts of every label (ledgers and the runs of the submitted jobs) and their states. A ledger marked
    invalid (run-record --invalid, revision 1 item 2) counts as not there: its run is not finished and retried."""

    def __init__(self, recs, subs, queue, sacct, new_versions):
        self.queue, self.sacct, self.new_versions = queue, sacct, new_versions
        self.by_label, self.stop, self.calibration, self.lost_twice = {}, [], [], []
        seen, invalid = set(), set()
        # Revision 2 D-c: a job whose cancellation is recorded never counts as one that ended without a ledger (lost),
        # and only the attempts submitted after a label's last retry_ok line count again
        self.cancelled = {str(s["job_id"]) for s in subs if s.get("kind") == "cancelled"}
        order = {str(s["job_id"]): i for i, s in enumerate(subs) if s.get("kind") in ("submitted", "recovered")}
        retry_ok = {}
        for i, s in enumerate(subs):
            if s.get("kind") == "retry_ok":
                retry_ok[s["label"]] = i
        for r in recs:
            if SL.is_invalid(r):
                invalid.add((r["run_label"], str(r["job_id"])))
                continue
            a = dict(label=r["run_label"], job=str(r["job_id"]), rec=r, role=r["role_name"], level=r["level"],
                     plan_version=r.get("plan_version"), run_id=r["run_id"])
            self.by_label.setdefault(a["label"], []).append(a)
            seen.add((a["label"], a["job"]))
        for s in submitted_lines(subs):
            for e in s.get("runs") or []:
                key = (e["label"], str(s["job_id"]))
                if key in seen:
                    continue
                seen.add(key)
                a = dict(label=e["label"], job=str(s["job_id"]), rec=None, role=e["role"], level=e["level"],
                         plan_version=e.get("plan_version"), run_id=L.run_id_of(e["label"], s["job_id"]),
                         invalidated=key in invalid)
                self.by_label.setdefault(a["label"], []).append(a)
        self.state = {}
        for label, atts in self.by_label.items():
            valid = []
            for a in atts:
                if self.is_calibration(a):
                    if a["rec"] is not None and not a["rec"].get("calibration_run"):
                        self.calibration.append(dict(run_id=a["run_id"], estimator=L.ESTIMATOR_OF[a["role"]],
                                                     recheck=new_versions[L.ESTIMATOR_OF[a["role"]]][1]))
                    continue
                valid.append(a)
            if valid:
                valid.sort(key=lambda a: int(a["job"]))
                self.state[label] = self.judge(valid[-1])
                after = [a for a in valid if order.get(a["job"], -1) > retry_ok.get(label, -1)
                         and self.lost(a) is not None]
                if len(after) >= 2 and all(self.lost(a) for a in after[-2:]):
                    valid = after
                    self.stop.append(f"{label}: its runs in jobs {valid[-2]['job']} and {valid[-1]['job']} both ended "
                                     "without a ledger (skipped or not started in the job): ask the user before it is "
                                     f"submitted again; then todo9_s3_anvil_submit.sh --record-retry {label} "
                                     "\"<reason>\" (revision 2 D-c)")
                    self.state[label] = dict(self.state[label], state="lost_twice")
                    self.lost_twice.append(label)

    def lost(self, a):
        """True for a run of a job that ended without its ledger (not one marked invalid); None for a run of a job whose
        cancellation is recorded, which is skipped when two lost ones in a row are counted (revision 4 item 4: the
        cancellation does not remove the cause of the one before it); False otherwise."""
        if a["job"] in self.cancelled:
            return None
        return a["rec"] is None and not a.get("invalidated") and not self.live(a["job"])

    def is_calibration(self, a):
        """C5: a run of estimator e's adapt_* or rep_up on a plan version below the one e's failed recheck made."""
        if a["role"] not in ("adapt_up", "adapt_s1", "rep_up"):
            return False
        e = L.ESTIMATOR_OF[a["role"]]
        return e in self.new_versions and L.is_int(a["plan_version"]) and a["plan_version"] < self.new_versions[e][0]

    def live(self, job):
        return job in self.queue or (self.sacct.get(job) or {}).get("state", "").split(" ")[0] in LIVE

    def judge(self, a):
        """dict(state, attempt, point): waiting, not_finished, point, diverged, stale or odd (complete, no point)."""
        r = a["rec"]
        out = dict(attempt=a, point=None)
        if r is None:
            return dict(out, state="waiting" if self.live(a["job"]) else "not_finished")
        if r["status"] == "running":
            if self.live(a["job"]):
                return dict(out, state="waiting")
            self.stop.append(f"{r['run_id']} says running and its job {a['job']} is neither in squeue nor running in "
                             "sacct (stale): close it with run-finish --stopped (sec. 4)")
            return dict(out, state="stale")
        if r.get("diverged"):
            return dict(out, state="diverged")
        if r["status"] in ("failed", "stopped"):
            return dict(out, state="not_finished")
        p = copy_point(r) if r["stage3_copy"] else fixed_point(r)
        if r["status"] == "complete" and p is not None:
            return dict(out, state="point", point=dict(p, job=a["job"], label=a["label"], run_id=r["run_id"]))
        self.stop.append(f"{r['run_id']} is {r['status']} but not a point of sec. 5.2 (a stop condition, protocol 13.3); "
                         f"after the user's decision: run-record --run-id {r['run_id']} --invalid \"<reason>\"")
        return dict(out, state="odd")

    def labels(self, pred):
        return {lab: st for lab, st in self.state.items() if pred(L.parse_run_id(st["attempt"]["run_id"]))}


# ----------------------------------------------------------------------------- the rules (secs. 5.3-5.5)

def gate_allows(role, level, n_points, gates):
    """Sec. 5.5: (allowed, why not). gates: {estimator: 'passed' | 'failed' | None}."""
    up, s1 = gates["muonh_up"], gates["s1_d0"]
    if role == "adapt_up":
        if n_points == 0 or up is not None:
            return True, None
        return False, "after muonh_up's recheck of the base level's first adapt_up (gate)"
    if role == "simple":
        if n_points == 0 or up is not None:
            return True, None
        return False, "after muonh_up's recheck (decision 95's later runs, gate)"
    if role == "rep_up":
        return (up is not None), (None if up is not None else "after muonh_up's recheck (3.5, gate)")
    if role == "adapt_s1":
        if (n_points == 0 and level == L.BASE_LEVEL) or s1 is not None:
            return True, None
        return False, "after s1_d0's recheck of the base level's first adapt_s1 (gate)"
    return True, None


def group_state(states):
    """(blocking state, retries) of a group of labels: diverged, stop (odd or stale), wait (waiting or not finished)
    or None; the not-finished attempts to retry."""
    kinds = {s["state"] for s in states.values()}
    retries = [s["attempt"] for s in states.values() if s["state"] == "not_finished"]
    if "diverged" in kinds:
        return "diverged", retries
    if kinds & {"odd", "stale", "lost_twice"}:
        return "stop", retries
    if kinds & {"waiting", "not_finished"}:
        return "wait", retries
    return None, retries


def decide_row(points, kmax, base, unit):
    """track3_sweep_plan.decide on the points (all new); base the batch (T rule: 1x on K_eq = T / 524,288)."""
    pts = [dict(K=p["K"], L=p["L"], run_id=p["run_id"], new=True) for p in points]
    row = TP.decide(base, pts, kmax, BETA1)
    fit = row.get("fit") or {}
    return dict(state=row["state"], next_k=row.get("next_k"), rule=row.get("rule"), beta=row.get("beta"),
                k_ref=row.get("k_ref"), l_ref=row.get("l_ref"), l_aim=row.get("l_aim"),
                fieller=[fit.get("kstar_low"), fit.get("kstar_high")] if fit else None,
                kstar=fit.get("kstar") if fit else None, reason=row.get("reason"), unit=unit)


def retry_entry(a, plan_for):
    """The entry that retries attempt a: the same label, the latest plan for the copy (C5), retry_of its run_id."""
    p = L.parse_run_id(a["run_id"])
    if p["role"] == "fixed":
        return make_entry("fixed", p["level"], batch=p["batch_tokens"], steps=p["train_steps"],
                          setting=L.fixed_setting(p["level"], p["batch_tokens"]), retry_of=a["run_id"])
    return make_entry(p["role"], p["level"], tokens=p["tokens"], plan=plan_for(p["role"]), retry_of=a["run_id"])


def evaluate(ledger_dir, submissions, queue, sacct, inputs, s2_plan, data_dir, now=None):
    """The plan of sec. 5 as a dict; PlanError if a premise fails."""
    now = now or datetime.now(timezone.utc)
    s2 = read_s2_plan(s2_plan)
    kmax = k_maxes(data_dir, s2)
    inp = read_inputs(inputs)
    subs = read_submissions(submissions)
    q, sa = read_queue(queue), read_sacct(sacct)
    new_versions = {e: (line["version"], line["path"]) for e, line in inp["rechecks"].items()
                    if line["passed"] is False}
    runs = Runs(L.load_runs(ledger_dir), subs, q, sa, new_versions)
    gates = {e: (None if e not in inp["rechecks"] else ("passed" if inp["rechecks"][e]["passed"] else "failed"))
             for e in S3.ESTIMATORS}
    has_plan = inp["latest"] is not None
    nocal_path = str(Path(submissions).resolve().parent / L.NOCAL_PLAN)
    # Revision 1 item 2: a unit (configuration or batch) whose divergence or cannot_plan the user acknowledged is not
    # planned further and not a stop; its state is shown
    acked = {s["unit"]: s for s in subs if s.get("kind") == "ack"}

    def halt(unit, what):
        if unit in acked:
            return True
        stop.append(f"{unit}: {what}: a stop condition (CLAUDE.md 8); after the user's decision: "
                    f"todo9_s3_anvil_submit.sh --record-ack {unit} \"<reason>\" (revision 1 item 2)")
        return False

    def plan_for(role):
        if role in ("nocal_up", "nocal_s1"):
            return nocal_path, None
        return inp["versions"][inp["latest"]], inp["latest"]

    submittable, stop, waiting, not_finished = [], list(runs.stop), [], []

    def add_retries(retries):
        for a in retries:
            not_finished.append(dict(run_id=a["run_id"], label=a["label"], job=a["job"]))
            submittable.append(dict(kind="run", entries=[retry_entry(a, plan_for)]))

    # 5.3: the nine configurations
    configs = []
    for role in CONFIG_ROLES:
        for level in L.LEVEL_ORDER:
            states = runs.labels(lambda p, role=role, level=level: p["role"] == role and p["level"] == level)
            pts = sorted((s["point"] for s in states.values() if s["state"] == "point"), key=lambda p: int(p["job"]))
            row = dict(role=role, level=level, config=f"{role}_mu{level}",
                       points=[dict(T=p["T"], steps=p["steps"], L=p["L"], job=p["job"], label=p["label"]) for p in pts],
                       state=None, next_T=None, why=None)
            blocking, retries = group_state(states)
            ok, why = gate_allows(role, level, len(pts), gates)
            if not has_plan:
                row.update(state="wait", why="no plan JSON yet (calib first, sec. 5.5)")
            elif blocking == "diverged":
                row.update(state="diverged", why="a run diverged: not planned further (sec. 5.2)",
                           acked=halt(row["config"], "a run diverged (NaN or Inf val loss)"))
            elif blocking == "stop":
                row.update(state="stop", why="a run is stale or not a point")
            elif blocking == "wait":
                row.update(state="wait", why="a run is waiting or not finished")
                waiting += [s["attempt"]["run_id"] for s in states.values() if s["state"] == "waiting"]
                add_retries(retries)
            elif not ok:
                row.update(state="wait", why=why)
            elif not pts:
                row.update(state="next", next_T=L.T_FIRST, rule="1: no point yet: the first budget (decision 51)")
            else:
                d = decide_row([dict(K=p["T"] // B1, L=p["L"], run_id=p["label"]) for p in pts], K_EQ_MAX, B1,
                               row["config"])
                row.update(state=d["state"], rule=d["rule"], beta=d["beta"], k_eq_ref=d["k_ref"], l_ref=d["l_ref"],
                           l_aim=d["l_aim"], fieller_k_eq=d["fieller"], why=d["reason"])
                if d["state"] == "next":
                    row["next_T"] = d["next_k"] * B1
                elif d["state"] == "cannot_plan":
                    row["acked"] = halt(row["config"], f"cannot_plan ({d['reason']})")
            if row["state"] == "next":
                submittable.append(dict(kind="run", entries=[make_entry(role, level, tokens=row["next_T"],
                                                                        plan=plan_for(role))]))
            configs.append(row)

    # 5.3: the repeats and the uncalibrated theta (one run each)
    singles = []
    for role, levels in (("rep_up", L.LEVEL_ORDER), ("nocal_up", (L.BASE_LEVEL,)), ("nocal_s1", (L.BASE_LEVEL,))):
        for level in levels:
            label = f"{role}_mu{level}_T{L.T_FIRST}"
            states = {label: runs.state[label]} if label in runs.state else {}
            blocking, retries = group_state(states)
            ok, why = gate_allows(role, level, 0, gates)
            row = dict(role=role, level=level, label=label, state=None, why=None,
                       point=(states.get(label) or {}).get("point"))
            if not has_plan:
                row.update(state="wait", why="no plan JSON yet")
            elif blocking == "diverged":
                row.update(state="diverged", acked=halt(f"{role}_mu{level}", f"{label} diverged"))
            elif blocking == "stop":
                row.update(state="stop")
            elif blocking == "wait":
                row.update(state="wait", why="waiting or not finished")
                waiting += [s["attempt"]["run_id"] for s in states.values() if s["state"] == "waiting"]
                add_retries(retries)
            elif row["point"] is not None:
                row.update(state="done")
            elif not ok:
                row.update(state="wait", why=why)
            else:
                row.update(state="next")
                submittable.append(dict(kind="run", entries=[make_entry(role, level, tokens=L.T_FIRST,
                                                                        plan=plan_for(role))]))
            singles.append(row)

    # 5.4: the fixed batches
    fixed = []

    def batch_rows(level, batches, first_k, wait_all, held):
        """wait_all holds every batch of the level; held {batch: why} only the batches named (revision 4 item 2)."""
        for b in batches:
            states = runs.labels(lambda p, b=b: p["role"] == "fixed" and p["level"] == level and
                                 p["batch_tokens"] == b)
            pts = sorted((dict(s["point"], K=s["point"]["K"]) for s in states.values() if s["state"] == "point"),
                         key=lambda p: int(p["job"]))
            row = dict(level=level, batch_tokens=b, points=[dict(K=p["K"], L=p["L"], job=p["job"], label=p["label"])
                                                            for p in pts], state=None, next_K=None, why=None,
                       k_max=kmax[b])
            setting = L.fixed_setting(level, b)
            blocking, retries = group_state(states)
            if not has_plan:
                row.update(state="wait", why="no plan JSON yet (sec. 5.5: nothing before calib)")
            elif blocking == "diverged":
                row.update(state="diverged", acked=halt(f"fixed_mu{level}_B{b}", "a run diverged"))
            elif blocking == "stop":
                row.update(state="stop")
            elif wait_all:
                row.update(state="wait", why=wait_all)
            elif b in held:
                row.update(state="wait", why=held[b])
            elif blocking == "wait":
                row.update(state="wait", why="a run is waiting or not finished")
                waiting.extend([s["attempt"]["run_id"] for s in states.values() if s["state"] == "waiting"])
                add_retries(retries)
            elif not pts and first_k is not None:
                row.update(state="next", next_K=first_k(b), rule="no point yet: stage 2's k_first (sec. 5.4)")
            else:
                d = decide_row(pts, kmax[b], b, f"fixed_mu{level}_B{b}")
                row.update(state=d["state"], rule=d["rule"], beta=d["beta"], k_ref=d["k_ref"], l_ref=d["l_ref"],
                           l_aim=d["l_aim"], fieller_k=d["fieller"], why=d["reason"])
                if d["state"] == "next":
                    row["next_K"] = d["next_k"]
                elif d["state"] == "cannot_plan":
                    row["acked"] = halt(f"fixed_mu{level}_B{b}", f"cannot_plan ({d['reason']})")
            if row["state"] == "next":
                submittable.append(dict(kind="run", entries=[make_entry("fixed", level, batch=b, steps=row["next_K"],
                                                                        setting=setting)]))
            fixed.append(row)

    for level in L.MAIN_LEVELS:
        first = [make_entry("fixed", level, batch=b, steps=k, setting=L.fixed_setting(level, b))
                 for b, k in s2["levels"][level]["first"]]
        states = {e["label"]: runs.state.get(e["label"]) for e in first}
        # a diverged run of an acknowledged batch is settled: it neither holds the level nor is retried
        present = {k: v for k, v in states.items() if v is not None and not (
            v["state"] == "diverged" and f"fixed_mu{level}_B{L.parse_run_id(v['attempt']['run_id'])['batch_tokens']}"
            in acked)}
        blocking, _ = group_state(present)
        wait_all, held = None, {}
        if not has_plan:
            wait_all = "no plan JSON yet"
        elif blocking in ("diverged", "stop"):
            wait_all = f"a run of the first ten is {blocking}"  # the batch's row or the run names the stop
        else:
            # Revision 2 D-b: two jobs per level, each submitted, waiting and retried on its own
            for part, entries in zip(PARTS, (first[:PART_SPLIT], first[PART_SPLIT:])):
                mine = {e["label"]: present.get(e["label"]) for e in entries if e["label"] in present
                        or states[e["label"]] is None}
                if any(s is not None and s["state"] == "waiting" for s in mine.values()):
                    waiting += [s["attempt"]["run_id"] for s in mine.values() if s and s["state"] == "waiting"]
                    continue
                redo = {s["attempt"]["label"]: s["attempt"]["run_id"] for s in mine.values()
                        if s is not None and s["state"] == "not_finished"}
                again = [e for e in entries if e["label"] in redo or states[e["label"]] is None]
                if not again:
                    continue
                for label, rid in redo.items():
                    not_finished.append(dict(run_id=rid, label=label, job=mine[label]["attempt"]["job"]))
                n_jobs = sum(1 for s in submitted_lines(subs) if re.fullmatch(
                    rf"{JOB_PREFIX}fixed-mu{level}-{part}(-r[0-9]+)?", s.get("job_name", "")))
                submittable.append(dict(kind="fixed_first", level=level, part=part, retry_n=n_jobs, entries=[
                    make_entry("fixed", e["level"], batch=e["batch_tokens"], steps=e["train_steps"],
                               setting=e["setting"], retry_of=redo.get(e["label"])) for e in again]))
            # Revision 4 item 2: a batch waits for its own first runs only (1x for both jobs), not for the level's ten
            for b in sorted({e["batch_tokens"] for e in first}):
                mine = [states[e["label"]] for e in first if e["batch_tokens"] == b]
                if any(s is None or s["state"] != "point" for s in mine):
                    held[b] = ("a first run of the batch is waiting (sec. 5.4, revision 4 item 2)"
                               if any(s is not None and s["state"] == "waiting" for s in mine)
                               else "the first runs of the batch are not finished (sec. 5.4, revision 4 item 2)")
        batch_rows(level, sorted(L.FIXED_BATCHES), None, wait_all, held)
    k_first = {b: row["k_first"] for b, row in s2["levels"][L.BASE_LEVEL]["rows"].items()}
    batch_rows(L.BASE_LEVEL, inp["base_batches"], lambda b: k_first[b], None, {})

    for it in submittable:
        it["priority"] = min(e["priority"] for e in it["entries"])
        it["estimate_s"] = [round(float(L.run_seconds(e)), 1) for e in it["entries"]]  # sec. 5.6: e beside the cap
        it["order"] = order_key(min(it["entries"], key=order_key))
    submittable.sort(key=lambda it: it["order"])
    for it in submittable:
        del it["order"]
    units = {r["config"]: r["state"] for r in configs}
    units.update({f"{r['role']}_mu{r['level']}": r["state"] for r in singles})
    units.update({f"fixed_mu{r['level']}_B{r['batch_tokens']}": r["state"] for r in fixed})
    t = now.astimezone(EST)
    return dict(units=units, acked=sorted(acked), lost_twice=sorted(runs.lost_twice),
        **times(now), hours_to_last_submit=(LAST_SUBMIT - now).total_seconds() / 3600,
        hours_to_verdict=(VERDICT_AT - now).total_seconds() / 3600, ledger_dir=str(ledger_dir),
        submissions=str(submissions), queue=str(queue) if queue else None, sacct=str(sacct) if sacct else None,
        inputs=str(inputs), s2_plan=str(s2_plan), s2_plan_sha256=S2_PLAN_SHA256, data_dir=str(data_dir),
        k_max={str(b): k for b, k in kmax.items()}, latest_version=inp["latest"],
        latest_plan_path=inp["versions"].get(inp["latest"]) if has_plan else None, base_interval=inp["base_batches"],
        gates={e: dict(state=gates[e], new_version=new_versions.get(e, (None,))[0]) for e in S3.ESTIMATORS},
        calibration_runs=runs.calibration, configs=configs, singles=singles, fixed=fixed, submittable=submittable,
        waiting=sorted(set(waiting)), not_finished=not_finished, stop=stop, constants=dict(
            t_first=L.T_FIRST, t_unit=L.T_UNIT, t_max=L.T_MAX, k_eq_max=K_EQ_MAX, beta1=TP.BETA1_TODO8,
            max_new=TP.MAX_NEW, target=TP.TARGET), est_date=t.strftime("%Y-%m-%d"))


def plan_lines(plan):
    out = [f"now {plan['time_est']} ({plan['time_utc']}); last submission 2026-11-29 23:59:59 EST in "
           f"{plan['hours_to_last_submit']:.1f} h, verdicts 2026-11-30 23:59:59 EST in {plan['hours_to_verdict']:.1f} h",
           f"plan version {plan['latest_version'] or 'none (calib first)'}; gates: "
           + ", ".join(f"{e} {g['state'] or 'not yet'}" + (f" (new version {g['new_version']})" if g['new_version']
                                                           else "") for e, g in plan["gates"].items())]
    for r in plan["configs"]:
        pts = " ".join(f"T{p['T']}:{p['L']!r}" for p in r["points"])
        nxt = f" next T {r['next_T']}" if r["next_T"] else ""
        out.append(f"  {r['config']}: {r['state']}{nxt}; points [{pts}]" + (f"; {r['why']}" if r.get("why") else "")
                   + (f"; {r['rule']}" if r.get("rule") else ""))
    for r in plan["singles"]:
        out.append(f"  {r['label']}: {r['state']}" + (f"; {r['why']}" if r.get("why") else ""))
    for r in plan["fixed"]:
        pts = " ".join(f"K{p['K']}:{p['L']!r}" for p in r["points"])
        nxt = f" next K {r['next_K']}" if r["next_K"] else ""
        out.append(f"  fixed {r['level']} B {r['batch_tokens']}: {r['state']}{nxt}; points [{pts}]"
                   + (f"; {r['why']}" if r.get("why") else ""))
    for c in plan["calibration_runs"]:
        out.append(f"calibration run to record: {c['run_id']} (record --calibration-run {c['recheck']})")
    for it in plan["submittable"]:
        labels = ", ".join(e["label"] + (f" (retry of {e['retry_of']})" if e["retry_of"] else "")
                           for e in it["entries"])
        caps = sum(e["cap_s"] for e in it["entries"])
        out.append(f"submittable (priority {it['priority']}): {labels}; estimate {sum(it['estimate_s']):.0f} s, "
                   f"cap {caps} s")
    for rid in plan["waiting"]:
        out.append(f"waiting: {rid}")
    for x in plan["not_finished"]:
        out.append(f"not finished (retry): {x['run_id']}")
    for s in plan["stop"]:
        out.append(f"STOP: {s}")
    if plan["stop"]:
        out.append("ユーザーに諮る")
    return out


def write_new(path, text, mode=None):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode or 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    if mode is not None:
        os.chmod(path, mode)


def write_plan(plan, out):
    """--out (a new file) and the same in <dir of --submissions>/s3_plans/<UTC time>.json (sec. 5.1)."""
    text = json.dumps(plan, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    write_new(out, text)
    keep = Path(plan["submissions"]).resolve().parent / "s3_plans"
    keep.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    write_new(keep / f"{stamp}.json", text)
    return keep / f"{stamp}.json"


# ----------------------------------------------------------------------------- inputs-add (sec. 5.1)

def inputs_add(inputs, calib_open=None, plan=None, recheck=None, base_interval=None):
    inp = read_inputs(inputs)
    if calib_open:
        if inp["calib"] is not None:
            raise PlanError("s3_inputs.json has a calib line already (one calib, sec. 5.1)")
        got = read_json(calib_open, "calib_open.json")
        if not plan or Path(plan).name != "s3_plan_v1.json":
            raise PlanError("--plan must be calib's s3_plan_v1.json")
        if not isinstance(got, dict) or Path(str(got.get("plan_path"))).resolve() != Path(plan).resolve():
            raise PlanError("calib_open.json's plan_path is not --plan")
        if not Path(plan).is_file():
            raise PlanError(f"{plan} is not a file")
        line = dict(kind="calib", path=str(Path(calib_open).resolve()), sha256=sha256_file(calib_open),
                    plan_path=str(Path(plan).resolve()), version=1, time_est=got.get("time_est"),
                    time_utc=got.get("time_utc"))
    elif recheck:
        if inp["calib"] is None:
            raise PlanError("s3_inputs.json has no calib line yet")
        got = read_json(recheck, "recheck_open.json")
        if not isinstance(got, dict) or not isinstance(got.get("passed"), bool):
            raise PlanError("recheck_open.json has no passed true or false")
        p = L.parse_run_id(str(got.get("run_id")))
        e = got.get("estimator")
        if p is None or p["role"] not in ("adapt_up", "adapt_s1") or p["level"] != L.BASE_LEVEL or \
                p["tokens"] != L.T_FIRST or L.ESTIMATOR_OF[p["role"]] != e:
            raise PlanError("the recheck's run is not the base level's first adapt_up or adapt_s1 of its estimator "
                            "(rep_up, other levels and other budgets are refused, sec. 5.1)")
        if e in inp["rechecks"]:
            raise PlanError(f"s3_inputs.json has a recheck of {e} already (one per estimator, decision 65)")
        line = dict(kind="recheck", path=str(Path(recheck).resolve()), sha256=sha256_file(recheck), estimator=e,
                    run_id=got["run_id"], passed=got["passed"], version=None, plan_path=None,
                    calibration_run=got.get("calibration_run"), time_est=got.get("time_est"),
                    time_utc=got.get("time_utc"))
        if got["passed"] is False:
            m = L.PLAN_FILE.fullmatch(Path(str(got.get("plan_path"))).name)
            latest = inp["latest"]
            if got.get("latest_version") != latest or \
                    Path(str(got.get("latest_plan_path"))).resolve() != Path(inp["versions"][latest]).resolve():
                raise PlanError(f"the recheck recalibrated from version {got.get('latest_version')}, not the latest "
                                f"version {latest} and its path (sec. 8: --latest-plan)")
            if m is None or int(m["k"]) != latest + 1 or int(m["k"]) in inp["versions"]:
                raise PlanError(f"the new plan's version is not {latest + 1} or is in s3_inputs.json already")
            line.update(version=int(m["k"]), plan_path=str(Path(got["plan_path"]).resolve()))
    elif base_interval:
        interval_batches(read_json(base_interval, "the base interval"), "the base interval")
        line = dict(kind="base_interval", path=str(Path(base_interval).resolve()), sha256=sha256_file(base_interval))
    else:
        raise PlanError("give --calib-open with --plan, --recheck or --base-interval")
    line.update(**{f"added_{k}": v for k, v in times(datetime.now(timezone.utc)).items()})
    append_line(inputs, line)
    return line


# ----------------------------------------------------------------------------- the submit (sec. 7)

def todo9_sections(text):
    """{heading: the section's lines from the heading to the line before the next '## ' (or the end of the file),
    without its trailing whitespace (str.rstrip(): blank lines and newlines too)} of TODO9_HEADS; a heading that is
    not at the start of exactly one line is missing. Revision 3 (D-d): a '## ' section added after the last of them
    puts a blank line at the end of that one, which is not the rule's text; anything else is compared byte for byte."""
    lines = text.splitlines(keepends=True)
    out = {}
    for head in TODO9_HEADS:
        at = [i for i, x in enumerate(lines) if x.startswith(head)]
        if len(at) != 1:
            continue
        end = next((j for j in range(at[0] + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
        out[head] = "".join(lines[at[0]:end]).rstrip()
    return out


# Revisions 3 and 4 (item 3): where records go, shown with a refusal of the sections (not when git cannot read them)
TODO9_PLACE = ("add records to todo9.md as a new '## ' section (at the end by default), not inside these three "
               "sections (spec 11-4c revision 3), under a heading that does not start with any of the three headings "
               "(revision 4)")


def todo9_check(repo, subs):
    """Sec. 7 item 3: problems ([] if none)."""
    now = todo9_sections((Path(repo) / TODO9).read_text())
    bad = [f"todo9.md has not exactly one line starting with {h!r}: {TODO9_PLACE}" for h in TODO9_HEADS
           if h not in now]
    first = next((s for s in submitted_lines(subs) if s.get("kind") == "submitted"), None)
    if first is not None and not bad:
        got = subprocess.run(["git", "-C", str(repo), "show", f"{first['head']}:{TODO9}"], capture_output=True)
        if got.returncode != 0:
            return [f"todo9.md of the first submission's commit {first['head']} cannot be read"]
        then = todo9_sections(got.stdout.decode())
        bad += [f"the section {h!r} differs from the one of the first submission's commit {first['head'][:7]} "
                f"(trailing whitespace aside): {TODO9_PLACE}" for h in TODO9_HEADS if then.get(h) != now[h]]
    return bad


def code_checks(repo, backup):
    """Sec. 7 item 2 (1) and (4): RUN1_SAME against the ledgers of jobs 49993242 and 50033738, CODE_FILES_S3 against
    the 12 ledgers of the check job 50088227. Returns (problems, the other CODE_FILES_S2 that differ, the SHA-256)."""
    now = {rel: sha256_file(Path(repo) / rel) for rel in sorted(set(L.CODE_FILES_S3) | set(S2.CODE_FILES_S2))}
    bad = []

    def code_of(name):
        try:
            rec = json.loads((Path(backup) / name).read_text())
        except (OSError, ValueError) as e:
            bad.append(f"the ledger {name} cannot be read ({type(e).__name__})")
            return None
        code = rec.get("code_sha256") if isinstance(rec, dict) else None
        if not isinstance(code, dict):
            bad.append(f"the ledger {name} has no code_sha256")
            return None
        return code

    repro = None
    for name in (RUN1_LEDGER, S2_REPRO_LEDGER):
        code = code_of(name)
        if code is None:
            continue
        repro = code if name == S2_REPRO_LEDGER else repro
        differ = [f for f in S2.RUN1_SAME if code.get(f) != now[f]]
        if differ:
            bad.append(f"RUN1_SAME {differ} differ from (or are missing in) {name}")
    for sub in L.SUB_RUNS:
        name = f"{L.run_id(sub, CHECK_JOB)}.json"
        code = code_of(name)
        if code is not None:
            differ = [f for f in L.CODE_FILES_S3 if code.get(f) != now[f]]
            if differ:
                bad.append(f"CODE_FILES_S3 {differ} differ from (or are missing in) {name}")
    others = [f for f in S2.CODE_FILES_S2 if f not in S2.RUN1_SAME and (repro or {}).get(f) != now[f]]
    return bad, others, {f: now[f] for f in L.CODE_FILES_S3}


def r1_check(sacct_text, pending_text, accrue_text, gpu_text):
    """Sec. 7 item 5 (R1's (0)-(iv)) as revision 1 item 1 reads it: for each label L (w1, h1, w2, h2, w3, h3) the
    newest job named t12s33-L itself (its original job) decides (0), (i) and (iv); a retry t12s33-L r<n> only counts in
    (iii). dict(problems, unreadable, window, other_gpus, seen)."""
    newest, retries = {}, []
    for line in sacct_text.splitlines():
        f = line.split("|")
        if len(f) < 4 or not f[0].strip().isdigit():
            continue
        m = T12.fullmatch(f[1].strip())
        if not m:
            continue
        row = dict(job=int(f[0]), name=f[1].strip(), state=f[2].strip(), start=f[3].strip())
        if m["n"]:
            retries.append(row)
        elif m["label"] not in newest or row["job"] > newest[m["label"]]["job"]:
            newest[m["label"]] = row
    problems = [f"t12s33-{x} is not found in sacct (-S 2026-11-16)" for x in T12_FIRST + T12_SECOND if x not in newest]

    def cancelled(x):  # cancelled before it started
        return x["state"].startswith("CANCELLED") and x["start"] in ("Unknown", "None")

    def started(x):
        return x["state"] != "PENDING" and not cancelled(x)

    accrue = {}
    for block in accrue_text.split("### ")[1:]:
        head, _, body = block.partition("\n")
        got = re.findall(r"\bAccrueTime=(\S+)", body)
        accrue[head.strip()] = got[0] if len(got) == 1 else None
    pending = {}
    for line in pending_text.splitlines():
        f = line.split()
        if len(f) >= 2 and f[0].isdigit():
            pending[f[0]] = f[1]
    gpus, others, unreadable = {}, 0, []
    for line in gpu_text.splitlines():
        if not line.strip():
            continue
        f = line.split()
        m = GRES.search(f[2]) if len(f) == 3 else None
        if m is None:
            unreadable.append(f"squeue -O tres-alloc: no gres/gpu=N in the line {line.strip()!r} (not read as 0)")
            continue
        gpus[f[0]] = int(m["n"])
        if not f[1].startswith("t12s33-"):
            others += int(m["n"])
    window = False
    if not problems:
        if not all(started(newest[x]) or cancelled(newest[x]) for x in T12_FIRST):
            problems.append("(0) the original jobs of w1, h1, w2 and h2 have not all started or been cancelled before "
                            "they started")
        window = not all(started(newest[x]) or cancelled(newest[x]) for x in T12_SECOND)  # not (iv)
        if window:
            for x in T12_SECOND:
                if newest[x]["state"] == "PENDING" and accrue.get(str(newest[x]["job"])) in (None, "Unknown"):
                    problems.append(f"(i) {newest[x]['name']} (job {newest[x]['job']}) waits with AccrueTime "
                                    f"{accrue.get(str(newest[x]['job']))}")
            for job, name in pending.items():
                if name.startswith("t12s33-") and accrue.get(job) in (None, "Unknown"):
                    problems.append(f"(iii) the waiting {name} (job {job}) has AccrueTime {accrue.get(job)}")
    seen = dict(t12=newest, retries=retries, accrue=accrue, gpus=gpus)
    return dict(problems=problems, unreadable=unreadable, window=window, other_gpus=others, seen=seen)


def balance_of(text):
    """Sec. 7 item 7 (C16): the SU Balance of the cis261753-ai line of mybalance, or None if it cannot be read."""
    rows = [x.split() for x in text.splitlines() if x.split() and x.split()[0] == ACCOUNT]
    if len(rows) != 1 or len(rows[0]) != 6 or rows[0][1] != "AI":
        return None
    try:
        nums = [float(x) for x in rows[0][2:]]
    except ValueError:
        return None
    return nums[3] if all(math.isfinite(x) for x in nums) else None


def su_used(sacct_text, limits_text, gpus):
    """Sec. 7 item 6: (finished SU, queued SU, problems, rows): the finished exp03-todo9-s3- jobs (not in squeue) their
    Elapsed x GPUs (AllocTRES empty: 0), those in squeue their --time x GPUs."""
    limits, problems, rows = {}, [], []
    for line in limits_text.splitlines():
        f = line.split()
        if len(f) >= 3 and f[0].isdigit() and f[1].startswith(JOB_PREFIX):
            limits[f[0]] = (f[1], f[2])
    finished = 0.0
    for line in sacct_text.splitlines():
        f = line.split("|")
        if len(f) < 5 or not f[0].strip().isdigit() or not f[1].strip().startswith(JOB_PREFIX):
            continue
        job = f[0].strip()
        if job in limits:
            continue
        secs = slurm_seconds(f[3])
        tres = f[4].strip()
        m = GRES.search(tres)
        if secs is None or (tres and m is None):
            problems.append(f"sacct line {line.strip()!r}: Elapsed or the GPUs of AllocTRES cannot be read")
            continue
        n = int(m["n"]) if m else 0
        finished += secs * n / 3600
        rows.append(dict(job=job, name=f[1].strip(), state=f[2].strip(), su=secs * n / 3600))
    queued = 0.0
    for job, (name, limit) in limits.items():
        secs = slurm_seconds(limit)
        if secs is None or job not in gpus:
            problems.append(f"the queued {name} (job {job}): its --time {limit!r} or its GPUs cannot be read")
            continue
        queued += secs * gpus[job] / 3600
        rows.append(dict(job=job, name=name, state="queued", su=secs * gpus[job] / 3600))
    return finished, queued, problems, rows


def bundle(items, subs):
    """C3: the jobs of the chosen items, in the order of submission (M, the fixed jobs 0929-a, 0929-b, 0975-a, 0975-b,
    R); each M or R job at most 12 h (revision 2 D-a), split where it does not exceed."""
    def split(entries, kind):
        jobs, cur = [], []
        for e in entries:
            if cur and L.job_cap_h([x["cap_s"] for x in cur + [e]]) > L.JOB_MAX_H:
                jobs.append(cur)
                cur = []
            cur.append(e)
        if cur:
            jobs.append(cur)
        return [dict(kind=kind, name=None, level=None, entries=j) for j in jobs]

    runs = sorted((e for it in items if it["kind"] == "run" for e in it["entries"]), key=order_key)
    out = split([e for e in runs if e["priority"] <= 2], "M")
    for level in L.MAIN_LEVELS:
        for part in PARTS:
            for it in items:
                if it["kind"] == "fixed_first" and (it["level"], it["part"]) == (level, part):
                    name = f"{JOB_PREFIX}fixed-mu{level}-{part}" + (f"-r{it['retry_n']}" if it["retry_n"] else "")
                    out.append(dict(kind="fixed", name=name, level=level, entries=it["entries"]))
    out += split([e for e in runs if e["priority"] >= 3], "R")
    for j in out:
        j["cap_h"] = L.job_cap_h([e["cap_s"] for e in j["entries"]])
        j["priority"] = min(e["priority"] for e in j["entries"])
    return out


def choose(items, subs, window, other_gpus, finished, queued, balance):
    """Sec. 7's choice, run by run in the order of priority: a run that the 6 GPUs of R1's (ii) cannot hold is deferred
    (window) and the next ones are still tried; one that the 180 SU or the balance cannot hold is deferred (su,
    balance) with every one after it (su_below)."""
    chosen, deferred, stopped = [], [], None
    for it in items:
        if stopped:
            deferred.append((it, "su_below"))
            continue
        jobs = bundle(chosen + [it], subs)
        if window and other_gpus + len(jobs) > WINDOW_GPUS:
            deferred.append((it, "window"))
            continue
        if finished + queued + sum(j["cap_h"] for j in jobs) > SU_LIMIT:
            deferred.append((it, "su"))
            stopped = "su"
            continue
        if balance < SU_LIMIT - finished:
            deferred.append((it, "balance"))
            stopped = "balance"
            continue
        chosen.append(it)
    return chosen, deferred


def units(items):
    return [dict(label=e["label"], unit=unit_of(e)) for it in items for e in it["entries"]]


def decide(args):
    """The submit's checks, choice and jobs: the decision as a dict (refused is None or the codes and why)."""
    now = parse_now(args.now)
    refused = {}

    def refuse(code, why):
        refused.setdefault(code, []).append(why)

    for why in args.refuse1:
        refuse("1", why)
    for line in args.failed:  # a command of the submit's gather that failed: "<code> <what>"
        code, _, what = line.partition(" ")
        refuse(code if code in REFUSALS else "8", what)
    subs = read_submissions(args.submissions)
    plan, plan_out = None, None
    try:
        plan = evaluate(args.ledger_dir, args.submissions, args.queue, args.sacct, args.inputs, args.s2_plan,
                        args.data_dir, now)
        plan_out = str(write_plan(plan, args.plan_out))
    except Exception as e:  # revision 5 item 1: any exception of the plan is refusal 8 with its type, not a crash
        refuse("8", f"the plan cannot be made: {type(e).__name__}: {e}")
    bad, others, code = code_checks(args.repo, args.backup)
    for why in bad:
        refuse("2", why)
    if args.sums != "ok":
        refuse("2", "sha256sum -c third_party/modded_nanogpt/SHA256SUMS failed")
    if args.pip_sha != args.want_pip_sha:
        refuse("2", f"the SHA-256 of pip freeze is {args.pip_sha}, not {args.want_pip_sha}")
    for why in todo9_check(args.repo, subs):
        refuse("3", why)
    if now >= NO_SUBMIT_FROM:
        refuse("4", f"{times(now)['time_est']} is at or after 2026-11-30 00:00:00 EST (R2's 2)")
    r1 = r1_check(Path(args.r1_sacct).read_text(), Path(args.pending).read_text(), Path(args.accrue).read_text(),
                  Path(args.gpus).read_text())
    for why in r1["problems"]:
        refuse("5", why)
    for why in r1["unreadable"]:  # revision 1 item 3: a line of squeue or sacct that cannot be read
        refuse("6_unreadable", why)
    finished, queued, su_problems, su_rows = su_used(Path(args.su_sacct).read_text(), Path(args.limits).read_text(),
                                                    r1["seen"]["gpus"])
    for why in su_problems:
        refuse("6_unreadable", why)
    balance = balance_of(Path(args.balance).read_text())
    if balance is None:
        refuse("7_unreadable", "mybalance has no line 'cis261753-ai AI <4 numbers>' (exactly one, 6 words)")
    known = {str(s["job_id"]) for s in submitted_lines(subs)}
    queue = read_queue(args.queue)
    unknown = sorted(j for j, (name, _) in queue.items() if name.startswith(JOB_PREFIX) and j not in known)
    if unknown:
        refuse("8", f"jobs {unknown} named {JOB_PREFIX}* are in squeue but not in s3_submissions.jsonl (recover them "
                    "with --record-recover <jobid>)")
    if plan is not None and plan["stop"]:
        refuse("8", f"the plan says stop: {'; '.join(plan['stop'])}")
    items = plan["submittable"] if plan is not None else []
    if plan is not None and not items and not refused:
        refuse("8", "nothing is submittable now")
    chosen, deferred, jobs = [], [], []
    if not refused:
        chosen, deferred = choose(items, subs, r1["window"], r1["other_gpus"], finished, queued, balance)
        jobs = bundle(chosen, subs)
        if not chosen:
            first = deferred[0][1] if deferred else None
            refuse({"su": "6", "balance": "7_low", "window": "5"}.get(first, "8"),
                   f"no run is chosen (the first is deferred: {first})")
        elif finished + queued + sum(j["cap_h"] for j in jobs) > SU_LIMIT:
            refuse("6", "the jobs would exceed 180 SU")
        for j in jobs:
            bad = L.job_problems(dict(code_sha256=code, runs=j["entries"]))
            if bad:
                refuse("8", f"a job file would be refused: {'; '.join(bad)}")
    pend = [(s, s["job_id"]) for s in submitted_lines(subs) if queue.get(str(s["job_id"]), ("", ""))[1] == "PENDING"]
    hint = None
    if any(r == "window" for _, r in deferred) and pend:
        top = min(it["priority"] for it, r in deferred if r == "window")
        low = max(pend, key=lambda x: (x[0].get("priority", 0), int(x[1])))
        if low[0].get("priority", 0) > top:
            hint = dict(job_id=str(low[1]), priority=low[0].get("priority"), name=low[0].get("job_name"),
                        deferred_priority=top)
    return dict(
        **times(now), head=args.head, plan_out=plan_out, refused=None if not refused else dict(
            codes=sorted(refused, key=REFUSALS.index), why=refused),
        submittable=units(items), checks=dict(code_problems=bad, code_files_s2_differ=others, sums=args.sums,
                                              pip_sha256=args.pip_sha, code_sha256=code),
        r1=dict(window=r1["window"], other_gpus=r1["other_gpus"], seen=r1["seen"]),
        su=dict(finished=finished, queued=queued, new=sum(j["cap_h"] for j in jobs), limit=SU_LIMIT, rows=su_rows),
        balance=balance, jobs=jobs, deferred=[dict(label=x["label"], unit=x["unit"], reason=r)
                                              for it, r in deferred for x in units([it])],
        cancel_hint=hint, summary=plan_lines(plan) if plan is not None else [])


def decision_lines(d):
    out = [f"HEAD {d['head']}", f"time {d['time_est']} ({d['time_utc']})"]
    c = d["checks"]
    out.append(f"checks: code {'ok' if not c['code_problems'] else c['code_problems']}; SHA256SUMS {c['sums']}; "
               f"pip freeze {c['pip_sha256']}; other CODE_FILES_S2 that differ from job 50033738's: "
               f"{c['code_files_s2_differ'] or 'none'}")
    seen = d["r1"]["seen"]
    out.append("R1: " + ", ".join(f"{v['name']} job {v['job']} {v['state']} start {v['start']}"
                                  for k, v in sorted(seen["t12"].items()))
               + "; retries (only (iii)): " + (", ".join(f"{v['name']} job {v['job']} {v['state']}"
                                                         for v in seen.get("retries", [])) or "none")
               + f"; AccrueTime {seen['accrue']}; GPUs of the ai jobs {seen['gpus']}; window (ii) "
               + ("in force" if d["r1"]["window"] else "not in force") + f", GPUs outside t12s33- {d['r1']['other_gpus']}")
    s = d["su"]
    out.append(f"SU: finished {s['finished']:.2f} + queued --time {s['queued']:.2f} + new {s['new']} = "
               f"{s['finished'] + s['queued'] + s['new']:.2f} (limit {s['limit']}); balance {d['balance']}")
    for row in s["rows"]:
        out.append(f"  SU {row['job']} {row['name']} {row['state']} {row['su']:.2f}")
    out += [f"plan: {x}" for x in d["summary"]]
    for i, j in enumerate(d["jobs"]):
        out.append(f"job {i + 1} ({j['kind']}{' ' + j['name'] if j['name'] else ''}): --time {j['cap_h']} h, "
                   f"priority {j['priority']}, runs " + ", ".join(e["label"] for e in j["entries"]))
    for x in d["deferred"]:
        out.append(f"deferred: {x['label']} ({x['unit']}): {x['reason']}")
    if d["cancel_hint"]:
        h = d["cancel_hint"]
        out.append(f"window: a run of priority {h['deferred_priority']} waits; the lowest waiting stream M job is "
                   f"{h['job_id']} ({h['name']}, priority {h['priority']}); scancel is the user's (R2's 4)")
    if d["refused"]:
        for code in d["refused"]["codes"]:
            for why in d["refused"]["why"][code]:
                out.append(f"REFUSED {code}: {why}")
    return out


def same(a, b):
    """Sec. 7: after the answer, the queue and SU read again must give the same jobs (names, runs, --time)."""
    def key(d):
        return (d["refused"], [(j["kind"], j["name"], j["cap_h"], [e["label"] for e in j["entries"]])
                               for j in d["jobs"]], round(d["su"]["finished"], 6), round(d["su"]["queued"], 6),
                d["r1"]["window"], d["r1"]["other_gpus"])
    return key(a) == key(b)


def next_nn(subs, jobs_dir):
    nums = [int(s["nn"]) for s in submitted_lines(subs) if str(s.get("nn", "")).isdigit()]
    nums += [int(p.stem) for p in Path(jobs_dir).glob("*.json") if p.stem.isdigit()]
    return max(nums, default=0) + 1


def job_file(decision, index, jobs_dir, subs, out=None):
    """<jobs dir>/<NN>.json (600, O_EXCL), NN the largest number of the record and of <jobs dir> + 1: (nn, name,
    CAP_H, path, sha256). With out (DRY_RUN): that path instead, NN 00."""
    j = decision["jobs"][index]
    text = "00" if out else f"{next_nn(subs, jobs_dir):02d}"
    name = j["name"] or f"{JOB_PREFIX}b{text}"
    data = dict(code_sha256=decision["checks"]["code_sha256"], runs=j["entries"])
    bad = L.job_problems(data)
    if bad:
        raise PlanError(f"the job file would be refused: {'; '.join(bad)}")
    if out:
        path = Path(out)
    else:
        Path(jobs_dir).mkdir(parents=True, exist_ok=True)
        path = Path(jobs_dir) / f"{text}.json"
    try:
        write_new(path, json.dumps(data, indent=1) + "\n", 0o600)
    except FileExistsError:
        raise PlanError(f"{path} exists; it is not overwritten") from None
    return text, name, j["cap_h"], path, sha256_file(path)


def run_summary(e):
    return {k: e[k] for k in ("label", "role", "level", "plan_version", "priority", "retry_of")}


def record(args):
    subs = read_submissions(args.submissions)
    now = parse_now(args.now)
    line = dict(kind=args.what, **times(now))
    if args.what in ("deferred", "refused", "submitted"):
        d = read_json(args.decision, "--decision")
    if args.what == "deferred":
        line.update(answer=args.answer, runs=d["deferred"], plan_out=d["plan_out"])
    elif args.what == "refused":
        if not d["refused"]:
            raise PlanError("the decision has no refusal")
        # revision 1 item 3: every code of the attempt, and each submittable run with its label, unit and the codes
        line.update(codes=d["refused"]["codes"], why=d["refused"]["why"],
                    runs=[dict(x, codes=d["refused"]["codes"]) for x in d["submittable"]], plan_out=d["plan_out"])
    elif args.what == "submitted":
        j = d["jobs"][args.index]
        path = Path(args.job_file)
        line.update(job_id=str(args.job_id), job_name=args.name, nn=args.nn, job_file=str(path.resolve()),
                    job_file_sha256=sha256_file(path), head=d["head"], cap_h=j["cap_h"], priority=j["priority"],
                    labels=[e["label"] for e in j["entries"]], runs=[run_summary(e) for e in j["entries"]],
                    checks=d["checks"], plan_out=d["plan_out"])
    elif args.what == "cancelled":
        if str(args.job_id) not in {str(s["job_id"]) for s in submitted_lines(subs)}:
            raise PlanError(f"job {args.job_id} is not in s3_submissions.jsonl")
        line.update(job_id=str(args.job_id))
    elif args.what == "recovered":
        if str(args.job_id) in {str(s["job_id"]) for s in submitted_lines(subs)}:
            raise PlanError(f"job {args.job_id} is in s3_submissions.jsonl already")
        m = re.fullmatch(r"(?P<head>[0-9a-f]{40}) s3 (?P<nn>[0-9]{2,})", (args.comment or "").strip())
        if m is None or not args.name.startswith(JOB_PREFIX):
            raise PlanError(f"job {args.job_id}: the comment {args.comment!r} is not '<HEAD> s3 <NN>' or its name "
                            f"{args.name!r} is not {JOB_PREFIX}*")
        path = Path(args.jobs_dir) / f"{m['nn']}.json"
        if not path.is_file():
            raise PlanError(f"{path} is missing: nothing is recovered (ask the user)")
        data = L.read_job_file(path)
        if any(str(s.get("nn")) == m["nn"] for s in submitted_lines(subs)):
            raise PlanError(f"NN {m['nn']} is in s3_submissions.jsonl already")
        line.update(job_id=str(args.job_id), job_name=args.name, nn=m["nn"], job_file=str(path.resolve()),
                    job_file_sha256=sha256_file(path), head=m["head"], cap_h=L.job_cap_h(
                        [e["cap_s"] for e in data["runs"]]), priority=min(e["priority"] for e in data["runs"]),
                    labels=[e["label"] for e in data["runs"]], runs=[run_summary(e) for e in data["runs"]])
    append_line(args.submissions, line)
    return line


def ack(args):
    """Revision 1 item 2: an ack line in s3_submissions.jsonl (the times, the unit, its state, the reason) for a unit
    whose state is diverged or cannot_plan now; any other state, an unknown unit or one acknowledged already is
    refused."""
    if not args.why or not args.why.strip():
        raise PlanError("the reason must say why the unit is settled")
    now = parse_now(args.now)
    plan = evaluate(args.ledger_dir, args.submissions, args.queue, args.sacct, args.inputs, args.s2_plan,
                    args.data_dir, now)
    if args.unit in plan["acked"]:
        raise PlanError(f"{args.unit} is acknowledged already")
    state = plan["units"].get(args.unit)
    if state is None:
        raise PlanError(f"{args.unit} is not a unit of the plan (<role>_mu<level> or fixed_mu<level>_B<batch>)")
    if state not in ("diverged", "cannot_plan"):
        raise PlanError(f"{args.unit} is {state}; an ack is for a diverged or cannot_plan unit only")
    line = dict(kind="ack", **times(now), unit=args.unit, state=state, why=args.why)
    append_line(args.submissions, line)
    return line


def retry_ok(args):
    """Revision 2 D-c: a retry_ok line (the times, the label, the reason) for a label whose stop is lost_twice now;
    the attempts after it are counted again."""
    if not args.why or not args.why.strip():
        raise PlanError("the reason must say why the label may be submitted again")
    now = parse_now(args.now)
    plan = evaluate(args.ledger_dir, args.submissions, args.queue, args.sacct, args.inputs, args.s2_plan,
                    args.data_dir, now)
    if args.label not in plan["lost_twice"]:
        raise PlanError(f"{args.label} is not stopped as lost twice; a retry_ok is for such a label only")
    line = dict(kind="retry_ok", **times(now), label=args.label, why=args.why)
    append_line(args.submissions, line)
    return line


def show_jobs(d, script):
    for i, j in enumerate(d["jobs"]):
        name = j["name"] or f"{JOB_PREFIX}b<NN>"
        print(f"DRY_RUN: job {i + 1}: sbatch --job-name={name} --time={j['cap_h']}:00:00 --comment=\"{d['head']} s3 "
              f"<NN>\" --export=ALL,S3_JOB_FILE=<jobs dir>/<NN>.json,S3_JOB_SHA256=<sha256>,SUBMIT_COMMIT={d['head']},"
              f"CAP_H={j['cap_h']} {script}")
        print(f"DRY_RUN: job {i + 1} file: " + json.dumps(dict(code_sha256=d["checks"]["code_sha256"],
                                                                runs=j["entries"])))


def nocal_plan(out):
    write_new(out, json.dumps({L.NOCAL_KEY: L.NOCAL_THETA}) + "\n")


# ----------------------------------------------------------------------------- the command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def plan_args(p):
        for name in ("--ledger-dir", "--submissions", "--queue", "--sacct", "--inputs", "--s2-plan", "--data-dir"):
            p.add_argument(name, required=True)
        p.add_argument("--now")

    p = sub.add_parser("plan")
    plan_args(p)
    p.add_argument("--out", required=True)
    p = sub.add_parser("inputs-add")
    p.add_argument("--inputs", required=True)
    p.add_argument("--calib-open")
    p.add_argument("--plan")
    p.add_argument("--recheck")
    p.add_argument("--base-interval")
    p = sub.add_parser("nocal-plan")
    p.add_argument("--out", required=True)
    p = sub.add_parser("decide")
    plan_args(p)
    for name in ("--plan-out", "--decision", "--repo", "--backup", "--head", "--sums", "--pip-sha", "--want-pip-sha",
                 "--r1-sacct", "--pending", "--accrue", "--gpus", "--su-sacct", "--limits", "--balance"):
        p.add_argument(name, required=True)
    p.add_argument("--refuse1", action="append", default=[])
    p.add_argument("--failed", action="append", default=[])
    p = sub.add_parser("same")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = sub.add_parser("job-file")
    p.add_argument("--decision", required=True)
    p.add_argument("--jobs-dir")
    p.add_argument("--submissions")
    p.add_argument("--out")
    p.add_argument("--index", required=True, type=int)
    p = sub.add_parser("record")
    p.add_argument("--submissions", required=True)
    p.add_argument("--what", required=True, choices=("deferred", "refused", "submitted", "cancelled", "recovered"))
    for name in ("--decision", "--answer", "--job-id", "--job-file", "--nn", "--name", "--comment", "--jobs-dir",
                 "--now"):
        p.add_argument(name)
    p.add_argument("--index", type=int)
    p = sub.add_parser("ack")
    plan_args(p)
    p.add_argument("--unit", required=True)
    p.add_argument("--why", required=True)
    p = sub.add_parser("retry-ok")
    plan_args(p)
    p.add_argument("--label", required=True)
    p.add_argument("--why", required=True)
    p = sub.add_parser("show-jobs")
    p.add_argument("--decision", required=True)
    p.add_argument("--script", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "plan":
            plan = evaluate(args.ledger_dir, args.submissions, args.queue, args.sacct, args.inputs, args.s2_plan,
                            args.data_dir, parse_now(args.now))
            kept = write_plan(plan, args.out)
            print("\n".join(plan_lines(plan)))
            print(f"plan: {args.out} (kept as {kept})")
            return 1 if plan["stop"] else 0
        if args.cmd == "inputs-add":
            line = inputs_add(args.inputs, args.calib_open, args.plan, args.recheck, args.base_interval)
            print(f"added to {args.inputs}: {line['kind']} {line['path']} sha256 {line['sha256']}"
                  + (f", plan version {line['version']}" if line.get("version") else ""))
        elif args.cmd == "nocal-plan":
            nocal_plan(args.out)
            print(f"{args.out}: {L.NOCAL_KEY} {L.NOCAL_THETA}")
        elif args.cmd == "decide":
            d = decide(args)
            write_new(args.decision, json.dumps(d, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
            print("\n".join(decision_lines(d)))
            return 1 if d["refused"] else 0
        elif args.cmd == "same":
            return 0 if same(read_json(args.a, "--a"), read_json(args.b, "--b")) else 1
        elif args.cmd == "job-file":
            if not args.out and not (args.jobs_dir and args.submissions):
                raise PlanError("job-file takes --jobs-dir and --submissions, or --out (DRY_RUN)")
            subs = read_submissions(args.submissions) if args.submissions else []
            nn, name, cap_h, path, sha = job_file(read_json(args.decision, "--decision"), args.index, args.jobs_dir,
                                                  subs, args.out)
            if args.out:
                print(name, cap_h, path, sha)
            else:
                print(nn, name, cap_h, path, sha)
        elif args.cmd == "record":
            line = record(args)
            print(f"recorded {line['kind']} in {args.submissions}")
        elif args.cmd == "ack":
            line = ack(args)
            print(f"recorded ack of {line['unit']} ({line['state']}) in {args.submissions}")
        elif args.cmd == "retry-ok":
            line = retry_ok(args)
            print(f"recorded retry_ok of {line['label']} in {args.submissions}")
        elif args.cmd == "show-jobs":
            show_jobs(read_json(args.decision, "--decision"), args.script)
    except (PlanError, TP.PlanError, LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
