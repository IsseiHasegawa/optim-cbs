"""exp03 TODO12 stages 3-2 and 3-3 (spec 14-6 sec. 10, the first stage; sec. 22, the second: redact-log and
plan-check): the tool. None of its outputs holds a K, a run's time, a run_id or a loss of stages 3-2 and 3-3 (dry-plan
shows the first runs' K, which 3-1's values and the rules decide); a run is named by its handle, (job id, serial). It
reads the real clock in main() only. The jobs do not import it (it is not frozen: the second stage came after the
submission).

    python scripts/track3_cmp_t12s33.py <sub-command> ...
    lr-table --select <select copy> --out <path>
        the lr table of sec. 8-2 (results/todo12_s33_lr_table.json) from the copy of 3-1's complete select output: its
        60 rows with m as the copy's text, and check_status waiting where todo12.md 700's rule meets a check not done
        (E4: e4.dang_check_needed, the entries' needs_setting_check; revision 7 (3): needs_cluster_check; revision 7
        (4): four[].check_needed, the whole pair), else not_needed. A person changes check_status only.
    sb-table --replica-ledger <dir> --out <path> [--replica-list <file>]
        s(b) of the time rule (sec. 13, B5) from the replica of Bridges-2's ledgers (read only): 1/4x, 1x and 4x the
        largest step_seconds of (i) 3-1's base beta runs on Bridges-2 and (ii) stage 2's runs (1x); 1/2x and 2x the
        larger of s(n) x T8(b) / T8(n) over the two neighbours n, T8 the mean of TODO8's MuonW final_train_time_s /
        final_step. Only step_seconds, final_train_time_s, final_step and the fields that tell a run are kept from a
        ledger (no loss is read).
    status      per label and job: the state, the AccrueTime of a waiting job, the elapsed time, the runs finished,
                a run running, the largest GPU memory, a divergence, the stop of the pair, the reason the job ended;
                whether the first wave (w1, h1, w2, h2) has started; the runs that stop a pair and those that stopped
                a job (classes 2, 5, 9; sec. 20-2, K13; not those that ended after the record's signal line short of
                step K, which are "時間", sec. 21-2 K4) by handle and kind only
    unstop --job <id> --serial <NNN> --reason <text>
                adds (run_id, kind, reason, time, $USER) to <plan dir>/unstop.jsonl for a run that stops its pair
                (D4, U9; sec. 8-10) or stopped a job (classes 2, 5, 9; sec. 20-1 2) and has no unstop yet; prints
                「1件足した」 or why not. A resume runs the released run's slot again (stop_retry)
    invalidate --job <id> --serial <NNN> --reason "[t12s33:A] <text>"
                marks one run invalid as track3_cmp_ledger.invalidate writes it (invalid, invalid_reason,
                invalidated_at, through <ledger>.tmp), refused while its job or a job of its label is in the queue
                (sec. 20-2, K11), if it is marked already, a .tmp is there or the ledger is missing; then the W&B
                tag invalid (project soap-cbs-t12s33), whose output is caught: only the count and whether it worked
                are printed
    dry-plan [--select ..] [--lr-table ..] [--sb-table ..] [--data-dir ..]
                the first run of each of the 60 points (label, point, method, beta, batch, K, seed, saves,
                CMP_LR_MULT, the hours estimated)
    count-runs  the number of ledgers in $PROJECT/ledger/runs_t12s33 (the submit script refuses all unless it is 0)
    pair-stop --pair <w|h>
                yes or no: whether a run stops the pair (for the submit script's resume)
    redact-log --job <id> --serial <NNN> [--track3] | redact-log --outer --job <id>
                (sec. 22-1) the run's <run parent>/copy.out, with --track3 the Track 3 log copy.out names once
                (logs/<uuid>.txt in the run directory), with --outer the outer job's Slurm output
                ~/soap-cbs-t12s33/logs/<job name>-<id>.out; of a file over 10 MB its last 10 MB. Lines with loss (any
                case) are left out; every number becomes <n> but those after exit, exit code, returncode and signal
                and a traceback's line; a line seen before is left out, except inside a traceback (from "Traceback
                (most recent call last):" to the next line that is not indented), and a traceback block seen before
                (the same lines once the numbers are replaced) is left out whole (fix 1); nothing is printed if a
                name of sec. 10 is still followed by a number. It ends with two lines, whether lines with loss and
                whether repeated lines were left out: no count of lines anywhere (the number of lines would tell K)
    plan-check --label <label>
                (sec. 22-2) per run of the label's jobs (t12s33-<label>, t12s33-<label>r<n>), its handle and ok,
                mismatch: <items> or ledger missing (no ledger yet, or running), then the counts: the record's line
                before the run against its ledger and the plan (the plan module; the lr table, the select copy and
                the files of sec. 0 at the job's commit, read with git show). Ledgers are read only
The submit script calls count-runs, dry-plan, pair-stop and status; their work is in the frozen plan module (count-runs,
pair-stop; sec. 20-2, K12), and the second stage does not change these four.
"""
import argparse
import contextlib
import datetime
import getpass
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_t12s33_plan as PL  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import LedgerError, read_ledger, sha256_file  # noqa: E402

CL, LW = PL.CL, PL.LW
REPO = PL.REPO
INVALID_HEAD = "[t12s33:A]"
WANDB_PROJECT = "soap-cbs-t12s33"
# The replica's list of files and its SHA-256 (spec 14-5 sec. 7-2, the Replica of track3_cmp_s31_anvil.py)
REPLICA_LIST = Path("/anvil/projects/x-cis261753/bridges2_backup_2026-11/_verify_2026-11-07/list_anvil.txt")
REPLICA_LIST_SHA256 = "141d710b713e77cda6b3f82a128cf9e8ade4a27857042420d151cfad3e458eb4"
# sb-table: the fields kept from a ledger (sec. 13: no loss)
SB_KEEP = frozenset(("run_id", "experiment", "todo", "role", "stage", "test", "cmp_method", "batch_tokens", "cluster",
                     "status", "invalid", "step_seconds", "final_train_time_s", "final_step"))
TODO8_GLOB, TODO8_ROLE = "exp03-step4-todo8_*.json", "step4_sweep"
WAVE1 = ("w1", "h1", "w2", "h2")


class ToolError(Exception):
    pass


def project():
    p = os.environ.get("PROJECT")
    if not p:
        raise ToolError("PROJECT is not set")
    return Path(p)


def dirs(kind="job"):
    p = project()
    return dict(ledger=p / "ledger" / LW.LEDGER_SUB[kind], plan=p / "ledger" / ("t12s33_plan" if kind == "job"
                                                                                  else "t12s33_check_plan"))


# ----------------------------------------------------------------------------- lr-table

def lr_table(select_bytes, made_at):
    sha = hashlib.sha256(select_bytes).hexdigest()
    if sha != PL.SELECT_SHA256:
        raise ToolError(f"the select copy's SHA-256 is not {PL.SELECT_SHA256} (spec 14-6 sec. 1-4)")
    sel = json.loads(select_bytes)
    lt = sel.get("lr_table") or {}
    if sel.get("complete") is not True or lt.get("partial") is not False:
        raise ToolError("the select output is not complete")
    entries = lt.get("entries") or []
    if len(entries) != 60:
        raise ToolError(f"the select output's lr table has {len(entries)} entries, not 60")
    e4 = {(x["pair"], x["batch"]) for x in (sel.get("e4") or {}).get("dang_check_needed") or []}
    four = sel.get("four") or []
    if len(four) != 4 or any(not isinstance(r.get("check_needed"), bool) for r in four):
        raise ToolError("four[] has not 4 rows with check_needed true or false; revision 7 (4)'s check cannot be told")
    four_pairs = {CL.PAIR_OF[r["name"].split("_", 1)[1]] for r in four if r["check_needed"]}
    rows = []
    for e in entries:
        if not isinstance(e.get("m"), str) or not all(isinstance(e.get(k), bool) for k in ("needs_setting_check",
                                                                                           "needs_cluster_check")):
            raise ToolError(f"the entry {e.get('method')} {e.get('beta')} {e.get('batch')} has no m or no check marks")
        src_batches = {int(re.search(r"_B([0-9]+)_", s)[1]) for s in e["sources"]}
        why = []
        if e["needs_setting_check"] or any((e["pair"], b) in e4 for b in src_batches):
            why.append("E4")
        if e["needs_cluster_check"]:
            why.append("revision 7 (3)")
        if e["pair"] in four_pairs:
            why.append("revision 7 (4)")
        rows.append(dict(method=e["method"], beta=e["beta"], batch=e["batch"], m=e["m"], lr=e["lr"],
                         centre=e["centre"], how=e["how"], sources=e["sources"], case_c=e.get("case_c"),
                         check_reasons=why, check_status="waiting" if why else "not_needed"))
    return dict(spec="14-6 sec. 8-2 and 10 (lr-table); todo12.md 700-703", select_sha256=sha, made_at=made_at,
                rule="check_status: waiting if a source condition of the point (track3_cmp_s31.multiplier) has a "
                     "check not done (E4: the pair and batch; revision 7 (3): the condition; revision 7 (4): the "
                     "pair), else not_needed; a person changes it to done when the check is done", entries=rows)


# ----------------------------------------------------------------------------- sb-table

def keep(d):
    return {k: v for k, v in d.items() if k in SB_KEEP}


def read_kept(path):
    data = Path(path).read_bytes()
    return json.loads(data, object_hook=keep), hashlib.sha256(data).hexdigest()


def sb_table(replica_ledger, list_sha, made_at):
    if list_sha != REPLICA_LIST_SHA256:
        raise ToolError(f"the replica's list has the SHA-256 {list_sha}, not {REPLICA_LIST_SHA256}")
    root = Path(replica_ledger)
    cand = []
    for path in sorted(root.glob(f"{CL.GROUP_PREFIX}*_*.json")):
        r, sha = read_kept(path)
        if r.get("experiment") != "exp03" or r.get("todo") != "todo12" or r.get("invalid") is True:
            continue
        if r.get("cluster") != "bridges2" or r.get("status") != "complete" or not CL.is_train(r):
            continue
        v = r.get("step_seconds")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if r.get("stage") == 3 and CL.s31_beta(r.get("test")) == "95":
            cand.append(dict(source="i", run_id=r["run_id"], batch=r["batch_tokens"], value=v, ledger_sha256=sha))
        elif r.get("stage") == 2 and r.get("batch_tokens") == PL.X1:
            cand.append(dict(source="ii", run_id=r["run_id"], batch=r["batch_tokens"], value=v, ledger_sha256=sha))
    t8 = {}
    for path in sorted(root.glob(TODO8_GLOB)):
        r, sha = read_kept(path)
        if (r.get("experiment") != "exp03" or r.get("todo") != "todo8" or r.get("role") != TODO8_ROLE
                or r.get("invalid") is True or r.get("status") != "complete"):
            continue
        t, n = r.get("final_train_time_s"), r.get("final_step")
        if isinstance(t, (int, float)) and isinstance(n, int) and n > 0:
            cand.append(dict(source="iii", run_id=r["run_id"], batch=r["batch_tokens"], value=t / n,
                             ledger_sha256=sha))
            t8.setdefault(r["batch_tokens"], []).append(t / n)
    s = {}
    for b in (131072, PL.X1, 2097152):
        vals = [c["value"] for c in cand if c["source"] in ("i", "ii") and c["batch"] == b]
        if not vals:
            raise ToolError(f"no run of (i) or (ii) at B {b}")
        s[b] = max(vals)
    mean = {b: sum(v) / len(v) for b, v in t8.items()}
    for b, (lo, hi) in ((262144, (131072, PL.X1)), (1048576, (PL.X1, 2097152))):
        if not all(x in mean for x in (b, lo, hi)):
            raise ToolError(f"TODO8's runs do not give T8 at {b}, {lo} and {hi}")
        s[b] = max(s[n] * mean[b] / mean[n] for n in (lo, hi))
    return dict(spec="14-6 sec. 13 (sb-table, B5)", made_at=made_at, replica_ledger=str(root),
                replica_list_sha256=list_sha, s={str(b): s[b] for b in PL.BATCHES},
                t8_mean={str(b): v for b, v in sorted(mean.items())}, candidates=cand,
                rule="1/4x, 1x, 4x: the largest step_seconds of (i) 3-1's runs of the base beta on Bridges-2 "
                     "(complete, valid) and (ii) stage 2's runs (1x); (iii) TODO8's MuonW final_train_time_s / "
                     "final_step is not "
                     "used there. 1/2x and 2x: the larger of s(n) x T8(b) / T8(n) over the two neighbours n, T8 the "
                     "mean of (iii) at that batch (a ratio only)")


# ----------------------------------------------------------------------------- the records and the queue

def records(plan_dir):
    """{job id: (job name, lines)} of the plan directory's records."""
    out = {}
    for p in Path(plan_dir).glob("t12s33-*_j*.jsonl"):
        m = re.fullmatch(r"(?P<name>t12s33-[a-z0-9]+)_j(?P<job>[0-9]+)\.jsonl", p.name)
        if m:
            lines = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            out[m["job"]] = (m["name"], lines)
    return out


def before_of(plan_dir, job, serial):
    """(the job's name, the record's line before the run) of a handle (job id, serial)."""
    if not re.fullmatch(r"[0-9]+", str(job)) or not re.fullmatch(r"[0-9]{3}", str(serial)):
        raise ToolError("--job must be a job id and --serial 3 digits")
    recs = records(plan_dir)
    if str(job) not in recs:
        raise ToolError(f"no record of job {job}")
    found = [x for x in recs[str(job)][1] if x.get("kind") == "before" and x.get("serial") == int(serial)]
    if len(found) != 1:
        raise ToolError(f"job {job} has {len(found)} runs of serial {serial} in its record (1 expected)")
    return recs[str(job)][0], found[0]


def run_id_of(plan_dir, job, serial):
    """The run_id of a handle (job id, serial), from the job's record."""
    return before_of(plan_dir, job, serial)[1]["run_id"]


def run_text(argv):
    try:
        res = subprocess.run(argv, capture_output=True, text=True,
                             env={**os.environ, "TZ": "America/New_York"} if argv[0] == "sacct" else None)
    except OSError as e:
        raise ToolError(f"{argv[0]} cannot be run ({type(e).__name__})")
    if res.returncode != 0:
        raise ToolError(f"{argv[0]} failed (exit {res.returncode})")
    return res.stdout


def user():
    return os.environ.get("USER") or getpass.getuser()


def queue():
    """{job id: (name, state, elapsed)} of this user's t12s33 jobs in squeue."""
    out = {}
    for line in run_text(["squeue", "-u", user(), "-h", "-o", "%i|%j|%T|%M"]).splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) == 4 and f[1].startswith("t12s33-"):
            out[f[0]] = (f[1], f[2], f[3])
    return out


def sacct_rows():
    """{job id: (name, state, start, elapsed)} of this user's t12s33 jobs since 2026-11-16."""
    out = {}
    for line in run_text(["sacct", "-X", "-n", "-P", "-u", user(), "-S", PL.SACCT_START, "-o",
                          "JobID,JobName%40,State,Start,Elapsed"]).splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) == 5 and f[1].startswith("t12s33-"):
            out[f[0]] = (f[1], f[2], f[3], f[4])
    return out


def accrue_time(job):
    text = run_text(["scontrol", "show", "job", str(job)])
    m = re.search(r"AccrueTime=(\S+)", text)
    return m[1] if m else "unknown"


# ----------------------------------------------------------------------------- status

def handle(rec):
    return f"(job {rec.get('job_id')}, serial {(rec.get('t12s33') or {}).get('run_serial')})"


def reached_k(ledger_dir, lines, after):
    """Whether step K of the run of a record's after line is seen somewhere, as PL.classify reads it (sec. 21-2, K4).
    No ledger: no. No before line, or a ledger that cannot be read: yes, so that the run stays listed as a stop."""
    before = next((x for x in lines if x.get("kind") == "before" and x.get("serial") == after.get("serial")), None)
    path = Path(ledger_dir) / f"{after.get('run_id')}.json"
    if before is None:
        return True
    if not path.exists():
        return False
    try:
        return PL.classify(read_ledger(path), before, ledger_dir).reached
    except (LedgerError, OSError, ValueError, KeyError, TypeError):
        return True


def status_lines():
    d = dirs()
    q, sa = queue(), sacct_rows()
    recs = records(d["plan"]) if d["plan"].exists() else {}
    runs = PL.ledgers(d["ledger"]) if d["ledger"].exists() else []
    unst = PL.read_unstop(d["plan"] / "unstop.jsonl")
    lines = []
    jobs = {**{j: (r[0], r[1], r[3]) for j, r in sa.items()}, **{j: (r[0], r[1], r[2]) for j, r in q.items()}}
    started = {}
    for label in PL.LABELS:
        mine = sorted((j for j, (name, _, _) in jobs.items()
                       if re.fullmatch(rf"t12s33-{label}(r[1-9][0-9]?)?", name)), key=int)
        if not mine:
            lines.append(f"{label}: no job")
            started[label] = False
            continue
        for j in mine:
            name, state, elapsed = jobs[j]
            lines_j = recs.get(j, (name, []))[1]
            before = {x["serial"] for x in lines_j if x.get("kind") == "before"}
            after = [x for x in lines_j if x.get("kind") == "after"]
            ended = [x for x in lines_j if x.get("kind") == "job_end"]
            mem = [r.get("gpu_memory_used_max_mib") for r in runs if r.get("job_id") == j]
            mem = [m for m in mem if isinstance(m, int)]
            div = any(3 in (x.get("rows") or []) for x in after) or any(
                r.get("diverged") is True for r in runs if r.get("job_id") == j)
            acc = f", AccrueTime {accrue_time(j)}" if state == "PENDING" else ""
            lines.append(f"{label} job {j} ({name}): {state}{acc}, elapsed {elapsed}, runs finished {len(after)}, "
                         f"a run running {'yes' if state == 'RUNNING' and len(before) > len(after) else 'no'}, "
                         f"GPU memory max {max(mem) if mem else '-'} MiB, divergence {'yes' if div else 'no'}, "
                         f"ended {ended[-1].get('reason') if ended else '-'}")
        started[label] = any(jobs[j][1] not in ("PENDING",) for j in mine)
    for pair in ("w", "h"):
        stops = PL.group_stops(d["ledger"], pair, unst) if d["ledger"].exists() else []
        by_id = {r["run_id"]: r for r in runs}
        shown = sorted({f"{handle(by_id[s['run_id']])} {s['kind']}" for s in stops if s["run_id"] in by_id})
        lines.append(f"pair {pair}: stop {'yes' if stops else 'no'}" + (f"; {', '.join(shown)}" if shown else ""))
    # sec. 20-2 (K13): the runs that stopped a job (classes 2, 5, 9 of the record's after line), by handle and kind;
    # sec. 21-2 (K4): not those whose after line comes after the record's signal line and that are short of step K
    # ("時間", as the driver's rebuild reads them)
    stopped = []
    for j, (_, lines_j) in sorted(recs.items(), key=lambda x: int(x[0])):
        signal_at = next((i for i, x in enumerate(lines_j) if x.get("kind") == "signal"), None)
        for i, x in enumerate(lines_j):
            rows = (x.get("rows") or []) if x.get("kind") == "after" else []
            hit = [r for r in (2, 5, 9) if r in rows]
            if not hit or (signal_at is not None and i > signal_at and not reached_k(d["ledger"], lines_j, x)):
                continue
            released = " released" if x.get("run_id") in unst else ""
            stopped += [f"(job {j}, serial {x['serial']:03d}) {PL.STOP_KIND[r]}{released}" for r in hit]
    lines.append("runs that stopped a job (candidates of kind A): " + (", ".join(stopped) if stopped else "none"))
    lines.append(f"first wave (w1, h1, w2, h2) started or ended: {'yes' if all(started[x] for x in WAVE1) else 'no'}")
    return lines


# ----------------------------------------------------------------------------- unstop and invalidate

def unstop(job, serial, reason, when):
    d = dirs()
    if not reason or not reason.strip():
        raise ToolError("--reason must say why the stop is released")
    _, before = before_of(d["plan"], job, serial)
    rid = before["run_id"]
    unst = PL.read_unstop(d["plan"] / "unstop.jsonl")
    if rid in unst:
        raise ToolError("this run has an unstop record already")
    rec = read_ledger(d["ledger"] / f"{rid}.json")
    kind = PL.stop_kind(rec, before, d["ledger"], unst)
    if kind is None:
        raise ToolError("this run stops neither its pair (sec. 8-10) nor a job (classes 2, 5, 9; sec. 20-1 2)")
    with open(d["plan"] / "unstop.jsonl", "a") as f:
        f.write(json.dumps(dict(run_id=rid, kind=kind, reason=reason, at=when, user=user())) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return "1件足した"


def invalidate(job, serial, reason, when, in_queue=None, tag=None, queue_names=None):
    d = dirs()
    words = reason.split(maxsplit=1) if isinstance(reason, str) else []
    if not words or words[0] != INVALID_HEAD:
        raise ToolError(f"the reason must start with {INVALID_HEAD} (spec 14-6 sec. 10)")
    name, before = before_of(d["plan"], job, serial)
    rid = before["run_id"]
    if (in_queue or CL.job_in_queue)(str(job)):
        raise ToolError(f"job {job} is in the queue; cancel it first (todo12.md 707)")
    label = re.fullmatch(r"t12s33-([a-z0-9]+?)(r[1-9][0-9]?)?", name)[1]
    try:
        names = (queue_names or CL.queue_job_names)()
    except LedgerError as e:
        raise ToolError(f"the queue cannot be read ({type(e).__name__}); nothing is written")
    busy = sorted(n for n in names if re.fullmatch(rf"t12s33-{label}(r[1-9][0-9]?)?", n))
    if busy:  # sec. 20-2 (K11): as the frozen invalidate's R14, no job of the label may wait or run
        raise ToolError(f"a job of {label} is in the queue ({', '.join(busy)}); nothing is written")
    path = d["ledger"] / f"{rid}.json"
    if not path.exists():
        raise ToolError("the run has no ledger")
    rec = read_ledger(path)
    if "invalid" in rec:
        raise ToolError("the run is marked already")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        raise ToolError("a .tmp of the ledger exists")
    rec.update(invalid=True, invalid_reason=reason, invalidated_at=when)  # as track3_cmp_ledger.invalidate
    with open(tmp, "x") as f:
        f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        warnings = (tag or SL.add_wandb_tag)([rid], project=WANDB_PROJECT)
    return [f"invalid: 1 run marked (job {job}, serial {serial})",
            f"W&B: tag invalid {'added' if not warnings else 'not added'} for 1 run ({len(warnings)} warning(s))"]


# ----------------------------------------------------------------------------- dry-plan and count-runs

def dry_plan(select_path, table_path, sb_path, data_dir):
    select = json.loads(Path(select_path).read_bytes())
    table = PL.check_lr_table(json.loads(Path(table_path).read_bytes()), select)
    s = PL.check_sb_table(json.loads(Path(sb_path).read_bytes()))
    kmax = PL.kmax_table(data_dir)
    lines = ["label point method beta batch K seed saves CMP_LR_MULT hours check_status"]
    for label in PL.LABELS:
        for pt in PL.point_order(label):
            K, _ = PL.first_k(pt, select, kmax[pt.batch])
            saves = PL.saves_of(pt, "F", K)
            hours = K * s[pt.batch] * PL.R_ANVIL * PL.MARGIN_TIME / 3600
            lines.append(f"{label} {pt.name} {pt.method} 0.{pt.beta} {pt.batch} {K} {PL.SEED_FIRST} "
                         f"{','.join(map(str, saves)) or '-'} {table[pt]['m']} {hours:.2f} {table[pt]['check_status']}")
    return lines


# ----------------------------------------------------------------------------- redact-log (sec. 22-1)

REDACT_MAX = 10 * 1024 * 1024  # sec. 22-1: of a larger file only the last 10 MB is read
# Sec. 22-1 2: every number becomes <n> (integers, decimals, exponents, the parts of times, dates and paths); kept are
# only the numbers after exit, exit code, returncode and signal, and a traceback's line number (TB_FRAME)
NUMBER = re.compile(r"(?P<word>\b(?:exit code|exit|returncode|signal)\s+)(?P<kept>\d+)(?!\d|\.\d)"
                    r"|\d+(?:\.\d+)*(?:[eE][+-]?\d+)?")
TB_FRAME = re.compile(r'(?P<head>.*File ".*", line )(?P<line>\d+)(?P<tail>.*)')
# Sec. 22-1 3: the names of sec. 10 that must not be followed by a number once the numbers are replaced (T12_ is
# T<n>_ by then)
GUARD = re.compile(r"(?:_K|T(?:12|<n>)_K=|SWEEP_TRAIN_STEPS=|train_steps|--train-steps|T(?:12|<n>)_SAVE_STEPS"
                   r"|SWEEP_SAVE_STEPS|--save-steps)[\s=:\"',\[(]*\d|step[^\s/]*\d[^\s/]*\.pt")
# Sec. 22-1 4: a traceback block runs from this line to the next line that is not indented (the exception's line)
TB_START = re.compile(r"(?P<prefix>.*?)Traceback \(most recent call last\):\s*")
TRACK3_LOG = re.compile(r"logs/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.txt")


def redact_numbers(line):
    """Sec. 22-1 2: the line with every number replaced by <n> but the kept ones."""
    def one(m):
        return m["word"] + m["kept"] if m["kept"] is not None else "<n>"
    frame = TB_FRAME.fullmatch(line)
    if frame:
        return NUMBER.sub(one, frame["head"]) + frame["line"] + NUMBER.sub(one, frame["tail"])
    return NUMBER.sub(one, line)


def redact(text):
    """Sec. 22-1: the lines to print, the lines with loss and the repeated lines left out. No count of either is kept
    (4: the number of lines would tell K). A traceback block keeps its equal lines, but a block seen before (the same
    lines once the numbers are replaced) is left out whole: a block caught at every eval would tell K by its number
    (fix 1). ToolError if a name of sec. 10 is still followed by a number (3)."""
    out, seen, blocks = [], set(), set()
    loss = repeated = False
    prefix, block = None, []  # inside a traceback block: what comes before "Traceback" on its first line, its lines

    def close():
        nonlocal repeated
        key = tuple(block)
        if key in blocks:
            repeated = True
        else:
            blocks.add(key)
            seen.update(block)
            out.extend(block)
        block.clear()

    for line in text.splitlines():
        start = TB_START.fullmatch(line)
        if start and prefix is not None:
            close()  # a new block begins before the last one ended
        ends = False
        if start:
            prefix = start["prefix"]
        elif prefix is not None:
            rest = line[len(prefix):] if line.startswith(prefix) else ""
            ends = not rest[:1].isspace()  # the first line that is not indented ends the block, itself included
        if "loss" in line.lower():
            loss = True
        elif prefix is not None:
            block.append(redact_numbers(line))
        else:
            red = redact_numbers(line)
            if red in seen:
                repeated = True
            else:
                seen.add(red)
                out.append(red)
        if ends:
            close()
            prefix = None
    if prefix is not None:  # a block the file ends in
        close()
    if any(GUARD.search(x) for x in out):
        raise ToolError("a number is left after a name of spec 14-6 sec. 10 (sec. 22-1 3); nothing is printed")
    return out + [f"lossを含む行を除いた：{'あり' if loss else 'なし'}",
                  f"2回目以後の同じ行を除いた：{'あり' if repeated else 'なし'}"]


def read_tail(path):
    """The text of a file, of its last 10 MB if it is larger (the first, cut line left out)."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size > REDACT_MAX:
            f.seek(size - REDACT_MAX)
            data = f.read()
            data = data.split(b"\n", 1)[1] if b"\n" in data else b""
        else:
            data = f.read()
    return data.decode("utf-8", errors="replace")


def check_handle(job, serial=None):
    if not re.fullmatch(r"[0-9]+", str(job)) or (serial is not None and not re.fullmatch(r"[0-9]{3}", str(serial))):
        raise ToolError("--job must be a job id and --serial three digits")


def job_name_of(job):
    """The name of a t12s33 job, from the records or else sacct."""
    d = dirs()
    recs = records(d["plan"]) if d["plan"].exists() else {}
    if str(job) in recs:
        return recs[str(job)][0]
    rows = sacct_rows()
    if str(job) in rows:
        return rows[str(job)][0]
    raise ToolError("the job is in neither the records nor sacct")


def redact_path(job, serial=None, track3=False, outer=False):
    """The file redact-log reads (sec. 22-1). No message names a run_id or a number of a path."""
    check_handle(job, None if outer else serial)
    if outer:
        name = job_name_of(job)
        path = Path(os.environ.get("HOME") or Path.home()) / "soap-cbs-t12s33" / "logs" / f"{name}-{job}.out"
        if not path.is_file():
            raise ToolError("the outer job's Slurm output is not there")
        return path
    d = dirs()
    recs = records(d["plan"]) if d["plan"].exists() else {}
    if str(job) not in recs or not any(x.get("kind") == "before" and x.get("serial") == int(serial)
                                       for x in recs[str(job)][1]):
        raise ToolError("the handle is not in the records")
    name = recs[str(job)][0]
    parent = project() / "runs" / "exp03" / "t12s33" / f"{name}_j{job}_r{serial}"
    copy = parent / "copy.out"
    if not copy.is_file():
        raise ToolError("the run has no copy.out")
    if not track3:
        return copy
    found = set()
    with open(copy, "rb") as f:  # the whole file, line by line: the line is near its top
        for raw in f:
            text = raw.decode("utf-8", errors="replace").strip()
            if TRACK3_LOG.fullmatch(text):
                found.add(text)
    if len(found) != 1:
        raise ToolError("copy.out names no Track 3 log, or more than one (sec. 22-1); nothing is printed")
    log = parent / f"{name}_j{job}" / "run" / found.pop()
    if not log.is_file():
        raise ToolError("the run has no Track 3 log")
    return log


def redact_log(job, serial=None, track3=False, outer=False):
    return redact(read_tail(redact_path(job, serial, track3, outer)))


# ----------------------------------------------------------------------------- plan-check (sec. 22-2)

# Sec. 22-2: the versions of spec 14-5 sec. 4-1 (the plan module's values, the same), compared with their types.
# Python is not in 4-1: 3.12.14 is the version of Anvil's $PROJECT/envs/soap (notebook/2026-11-07.md, line 61),
# chosen by the user on 2026-11-18.
VERSIONS_WANT = dict(cuda=PL.ANVIL["cuda_version"], cudnn=PL.SOFTWARE["cudnn"], nccl=PL.SOFTWARE["nccl"],
                     python="3.12.14", torch=PL.ANVIL["torch_version"], triton=PL.ANVIL["triton_version"])
SEEDS_RETRY = frozenset(PL.SEEDS_ADDED)


def git_show(commit, path, repo=None):
    res = subprocess.run(["git", "-C", str(repo or REPO), "--no-optional-locks", "show", f"{commit}:{path}"],
                         capture_output=True)
    if res.returncode != 0:
        raise ToolError("a file of the job's commit cannot be read with git show in this clone (pull it first)")
    return res.stdout


class AtCommit:
    """What a job's commit holds (sec. 22-2): the SHA-256 of the files of spec 14-6 sec. 0 (the three JSON files of
    sec. 13 among them), the lr table's rows and the select copy, all read with git show <commit>:<path>."""

    def __init__(self, commit, repo=None):
        raw = {p: git_show(commit, p, repo) for p in LW.FROZEN}
        self.frozen = {p: hashlib.sha256(b).hexdigest() for p, b in raw.items()}
        try:
            self.table = {(r["method"], r["beta"], r["batch"]): r for r in json.loads(raw[PL.LR_TABLE])["entries"]}
            self.select = json.loads(raw[PL.SELECT_COPY])
        except (ValueError, KeyError, TypeError) as e:
            raise ToolError(f"the lr table or the select copy of the job's commit cannot be read ({type(e).__name__})")


def _is(got, want):
    return type(got) is type(want) and got == want


def earlier_same_slot(before, earlier):
    return [x for x in earlier if x.get("point") == before.get("point") and x.get("slot") == before.get("slot")]


def plan_items(label, job, name, commit, at, before, rec, earlier):
    """The names of the items of sec. 22-2 on which the record's line before the run, its ledger and the plan
    disagree; [] if none. No value is named."""
    bad = []
    try:
        pt = PL.point_of(before.get("point"))
    except PL.PlanError:
        return ["plan.point"]
    serial, purpose, slot = before.get("serial"), before.get("purpose"), before.get("slot") or ""
    K, seed, saves, lr = before.get("K"), before.get("seed"), before.get("saves"), before.get("lr_mult")
    t = rec.get("t12s33") if isinstance(rec.get("t12s33"), dict) else {}
    same = earlier_same_slot(before, earlier)
    # the identity: the record against the ledger
    want_mu = None if pt.mu is None else float(pt.mu)
    try:
        want_lr = 1.0 if lr is None else float(lr) if isinstance(lr, str) else None
    except ValueError:
        want_lr = None
    for k, ok in (("job_id", _is(rec.get("job_id"), str(job))), ("job_name", _is(rec.get("job_name"), name)),
                  ("cmp_method", _is(rec.get("cmp_method"), pt.method)), ("mu", _is(rec.get("mu"), want_mu)),
                  ("batch_tokens", _is(rec.get("batch_tokens"), pt.batch)), ("test", _is(rec.get("test"),
                                                                                         before.get("test"))),
                  ("seed", _is(rec.get("seed"), seed)), ("train_steps", _is(rec.get("train_steps"), K)),
                  ("save_steps", isinstance(saves, list) and _is(rec.get("save_steps"), saves)),
                  ("lr_mult", want_lr is not None and _is(rec.get("lr_mult"), want_lr)),
                  ("t12s33.kind", t.get("kind") == "job"), ("t12s33.job_label", t.get("job_label") == label),
                  ("t12s33.run_serial", isinstance(serial, int) and t.get("run_serial") == f"{serial:03d}"),
                  ("t12s33.point", t.get("point") == dict(method=pt.method, beta=pt.beta, batch=pt.batch)),
                  ("t12s33.purpose", t.get("purpose") == purpose)):
        if not ok:
            bad.append(k)
    # the identity: the record against the plan (the plan module; the K of the K rule is decide's and not checked)
    if pt not in PL.point_order(label):
        bad.append("plan.point")
    if before.get("test") != pt.test:
        bad.append("plan.test")
    slot_ok = {"first": slot == "F", "s32": slot in ("S2", "S3"), "krule": re.fullmatch(r"K[1-9][0-9]*", slot)}
    if not (slot_ok[purpose] if purpose in slot_ok else purpose in PL.PURPOSES[:-1] and bool(same)):
        bad.append("plan.slot")
    if purpose == "first":
        try:
            k_ok = K == PL.first_k(pt, at.select, PL.KMAX[pt.batch])[0]
        except (PL.PlanError, KeyError, TypeError, ValueError):
            k_ok = False
    elif purpose == "s32":
        k_ok = K == PL.K_BASE_1X
    elif purpose in ("div_retry", "fail_retry", "stop_retry"):
        k_ok = any(x.get("K") == K for x in same)
    else:
        k_ok = isinstance(K, int) and not isinstance(K, bool) and K > 0
    if not k_ok:
        bad.append("plan.K")
    seed_int = isinstance(seed, int) and not isinstance(seed, bool)
    if purpose == "first":
        s_ok = seed_int and seed == PL.SEED_FIRST
    elif purpose == "s32":
        s_ok = seed_int and (seed in SEEDS_RETRY or (slot in ("S2", "S3") and seed == int(slot[1])))
    elif purpose == "fail_retry":
        s_ok = seed_int and any(x.get("K") == K and x.get("seed") == seed for x in same)
    else:
        s_ok = seed_int and seed in SEEDS_RETRY
    if not s_ok:
        bad.append("plan.seed")
    try:
        if not isinstance(K, int) or saves != list(PL.saves_of(pt, slot, K)):
            bad.append("plan.saves")
    except TypeError:
        bad.append("plan.saves")
    # lr: CMP_LR_MULT is the m of the point's row of the lr table (the same text)
    row = at.table.get((pt.method, pt.beta, pt.batch))
    if row is None or not _is(lr, row.get("m")):
        bad.append("lr_table.m")
    # the record of the 72 matrices: the fields of track3_cmp_run_check.py that give its rows
    try:
        check = json.loads(Path(rec["run_check_path"]).read_text())
        for k in ("matrix_rows", "matrix_meta_rows"):
            if not _is(check.get(k), K):
                bad.append(f"run_check.{k}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        bad.append("run_check")
    # SHA-256 and the commit
    if rec.get("submit_commit") != commit:
        bad.append("submit_commit")
    if t.get("lr_table_commit") != commit:
        bad.append("t12s33.lr_table_commit")
    for k, p in (("lr_table_sha256", PL.LR_TABLE), ("sb_table_sha256", PL.SB_TABLE)):
        if t.get(k) != at.frozen[p]:
            bad.append(f"t12s33.{k}")
    if rec.get("code_sha256_t12s33") != at.frozen:
        bad.append("code_sha256_t12s33")
    # the versions of spec 14-5 sec. 4-1 and pip freeze
    sw = rec.get("software") if isinstance(rec.get("software"), dict) else {}
    bad += [f"software.{k}" for k, want in VERSIONS_WANT.items() if not _is(sw.get(k), want)]
    if rec.get("pip_freeze_sha256") != PL.ANVIL["pip_freeze_sha256"]:
        bad.append("pip_freeze_sha256")
    return bad


def handle_text(job, serial):
    return f"(job {job}, serial {serial:03d})" if isinstance(serial, int) and not isinstance(serial, bool) \
        else f"(job {job}, serial ?)"


def plan_check(label):
    """Sec. 22-2: per run of the label's jobs (t12s33-<label>, t12s33-<label>r<n>), its handle and ok, mismatch:
    <items> or ledger missing (no ledger yet, or the run is running); then the counts. Ledgers are read only."""
    d = dirs()
    recs = records(d["plan"]) if d["plan"].exists() else {}
    jobs = sorted(((j, name, lines) for j, (name, lines) in recs.items()
                   if re.fullmatch(rf"t12s33-{label}(r[1-9][0-9]?)?", name)), key=lambda x: int(x[0]))
    out, n, earlier, at_commit = [], dict(ok=0, mismatch=0, missing=0), [], {}
    for job, name, lines in jobs:
        start = next((x for x in lines if x.get("kind") == "job_start"), {})
        commit = start.get("commit") if isinstance(start.get("commit"), str) else None
        if commit is not None and commit not in at_commit:
            at_commit[commit] = AtCommit(commit)
        at = at_commit.get(commit)
        for before in (x for x in lines if x.get("kind") == "before"):
            h = handle_text(job, before.get("serial"))
            path = d["ledger"] / f"{before.get('run_id')}.json"
            if not path.is_file():
                rec = None
            else:
                try:
                    rec = read_ledger(path)
                except (OSError, ValueError):
                    rec = {}
                rec = rec if isinstance(rec, dict) else {}
            if rec is None or rec.get("status") == "running":
                out.append(f"{h} ledger missing")
                n["missing"] += 1
            else:
                bad = plan_items(label, job, name, commit, at, before, rec, earlier) if rec and at else \
                    ["ledger"] if not rec else ["submit_commit"]
                out.append(f"{h} ok" if not bad else f"{h} mismatch: {', '.join(bad)}")
                n["ok" if not bad else "mismatch"] += 1
            earlier.append(before)
    if not jobs:
        out.append("no run of the label in the records")
    out.append(f"runs {sum(n.values())}: ok {n['ok']}, mismatch {n['mismatch']}, ledger missing {n['missing']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lt = sub.add_parser("lr-table")
    lt.add_argument("--select", required=True)
    lt.add_argument("--out", required=True)
    sb = sub.add_parser("sb-table")
    sb.add_argument("--replica-ledger", required=True)
    sb.add_argument("--replica-list", default=str(REPLICA_LIST))
    sb.add_argument("--out", required=True)
    sub.add_parser("status")
    for name in ("unstop", "invalidate"):
        p = sub.add_parser(name)
        for a in ("--job", "--serial", "--reason"):
            p.add_argument(a, required=True)
    dp = sub.add_parser("dry-plan")
    dp.add_argument("--select", default=str(REPO / PL.SELECT_COPY))
    dp.add_argument("--lr-table", default=str(REPO / PL.LR_TABLE))
    dp.add_argument("--sb-table", default=str(REPO / PL.SB_TABLE))
    dp.add_argument("--data-dir")
    sub.add_parser("count-runs")
    ps = sub.add_parser("pair-stop")
    ps.add_argument("--pair", required=True, choices=("w", "h"))
    rl = sub.add_parser("redact-log")
    rl.add_argument("--job", required=True)
    rl.add_argument("--serial")
    rl.add_argument("--track3", action="store_true")
    rl.add_argument("--outer", action="store_true")
    pc = sub.add_parser("plan-check")
    pc.add_argument("--label", required=True, choices=PL.LABELS)
    args = ap.parse_args(argv)
    if args.cmd == "redact-log" and (args.outer == (args.serial is not None) or (args.outer and args.track3)):
        ap.error("redact-log takes --job <id> --serial <NNN> [--track3], or --outer --job <id>")
    now = datetime.datetime.now().astimezone()  # the one reading of the clock (sec. 10)
    when = now.isoformat(timespec="seconds")
    try:
        if args.cmd in ("lr-table", "sb-table"):
            out = Path(args.out)
            if out.exists():
                raise ToolError(f"{out} exists; it is not overwritten")
            if args.cmd == "lr-table":
                data = lr_table(Path(args.select).read_bytes(), when)
            else:
                data = sb_table(args.replica_ledger, sha256_file(args.replica_list), when)
            with open(out, "x") as f:
                f.write(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"written: {out}")
        elif args.cmd == "status":
            print("\n".join(status_lines()))
        elif args.cmd == "unstop":
            print(unstop(args.job, args.serial, args.reason, when))
        elif args.cmd == "invalidate":
            print("\n".join(invalidate(args.job, args.serial, args.reason, when)))
        elif args.cmd == "dry-plan":
            data_dir = args.data_dir or str(project() / "data" / "track3" / "fineweb10B")
            print("\n".join(dry_plan(args.select, args.lr_table, args.sb_table, data_dir)))
        elif args.cmd == "count-runs":  # the plan module's, frozen (sec. 20-2, K12)
            print(PL.count_runs(dirs()["ledger"]))
        elif args.cmd == "pair-stop":
            d = dirs()
            print("yes" if PL.pair_stopped(d["ledger"], d["plan"], args.pair) else "no")
        elif args.cmd == "redact-log":  # sec. 22-1: built whole before anything is printed
            print("\n".join(redact_log(args.job, args.serial, args.track3, args.outer)))
        elif args.cmd == "plan-check":  # sec. 22-2
            print("\n".join(plan_check(args.label)))
    except (ToolError, PL.PlanError, LedgerError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"ERROR: {type(e).__name__}: {e}" if isinstance(e, (ToolError, PL.PlanError)) else
              f"ERROR: {type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
