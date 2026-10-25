"""Ledger records of the exp03 TODO1 Track 3 runs (spec 10-1 sec. 6). Standard library only, so that the login node
can read them too.

    start  : make $PROJECT/ledger/runs/<run_id>.json with status=running for the run of the job (one run per job:
             muon36 rep 1, 2 or 3, spec 10-1 revision 1 R3); refused if the file exists or a required field
             (scripts/train.py REQUIRED_AT_START) is empty
    finish : read the job's Track 3 log (scripts/track3_log.py) and write the run's status: complete, diverged,
             stopped_cap or failed; also the largest memory.used of <work dir>/gpu_memory.csv (the nvidia-smi
             samples of todo1_train.sbatch), or null and the reason; the required fields are not changed
    latest : the latest job of a record (and rep), for todo1_submit.sh

Files are strict JSON (NaN and +-inf become null and are listed in nonfinite_fields), as scripts/train.py
write_ledger.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_log  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CODE_DIR = REPO / "third_party" / "modded_nanogpt"
EXPERIMENT, ROLE, GROUP = "exp03", "baseline_repro", "exp03-baseline-todo1"
TOKENS_PER_UPDATE, GLOBAL_SEQUENCES = 524288, 512
MODEL_PARAMETERS = 162_354_816
# scripts/train.py REQUIRED_AT_START (protocol sec. 13.2); copied, not imported: train.py needs torch
REQUIRED_AT_START = (
    "run_id", "protocol_revision", "role", "method", "horizon_ot", "global_sequences", "tokens_per_update",
    "seed_role", "seed", "model_parameters", "planned_tokens", "gpu_model", "gpu_count", "estimated_gpu_hours",
    "hard_gpu_hour_cap", "data_manifest_hash", "optimizer_config_hash", "lr_schedule_hash", "experiment",
)
# Spec 10-1 revision 1 R3: #36 only, one run per job (no num_trials argument), reps 1-3; the code sets no seed
RECORDS = dict(
    muon36=dict(code="track3_36_muon.py", method="muon_track3_36", train_steps=3250, compare_step=3250,
                num_trials=1, estimated_gpu_hours=1.1, reps=(1, 2, 3)),
)
STATUSES = ("running", "complete", "diverged", "stopped_cap", "failed")
GPU_MEMORY_CSV = "gpu_memory.csv"  # nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu
RUN_ID = re.compile(rf"^{GROUP}_(?P<record>muon36)_r(?P<rep>[0-9]+)_j(?P<job>[0-9]+)$")


class LedgerError(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def check_record(record, rep):
    if record not in RECORDS:
        raise LedgerError(f"unknown record {record!r} (only {', '.join(RECORDS)})")
    if rep not in RECORDS[record]["reps"]:
        raise LedgerError(f"{record} rep must be one of {RECORDS[record]['reps']}, not {rep}")


def run_ids(record, job_id, rep):
    check_record(record, rep)
    return [f"{GROUP}_{record}_r{rep}_j{job_id}"]


def retry_targets(record, rep, retry_of):
    """The run the new run retries: an earlier run of the same record and rep (protocol sec. 13.2)."""
    if not retry_of:
        return [None]
    m = RUN_ID.match(retry_of)
    if m is None:
        raise LedgerError(f"retry_of {retry_of!r} is not a TODO1 run_id")
    if m["record"] != record or int(m["rep"]) != rep:
        raise LedgerError(f"retry_of {retry_of!r} is not a {record} run of rep {rep}")
    return [retry_of]


def finite_or_null(obj, path, found):
    """Copy of obj with each non-finite number replaced by None (scripts/train.py finite_or_null)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        found.append(path)
        return None
    if isinstance(obj, dict):
        return {k: finite_or_null(v, f"{path}.{k}" if path else str(k), found) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_or_null(v, f"{path}.{i}", found) for i, v in enumerate(obj)]
    return obj


def write_ledger(path, record, create=False):
    """As scripts/train.py write_ledger: strict JSON; create=True fails if the file exists, otherwise the file is
    replaced atomically."""
    found = []
    clean = finite_or_null({k: v for k, v in record.items() if k != "nonfinite_fields"}, "", found)
    clean["nonfinite_fields"] = found
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    if create:
        with open(path, "x") as f:
            f.write(text)
    else:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)


def read_ledger(path):
    return json.loads(Path(path).read_text())


def check_required(rec):
    empty = [k for k in REQUIRED_AT_START if rec.get(k) is None or rec.get(k) == ""]
    if empty:
        raise LedgerError(f"{rec.get('run_id')}: required ledger fields are empty: {empty} (CLAUDE.md 4.4)")


def start_records(record, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host, rep,
                  retry_of=None, gpu_memory=None, gpu_driver=None):
    check_record(record, rep)
    spec = RECORDS[record]
    code = CODE_DIR / spec["code"]
    code_sha = sha256_file(code)
    manifest_sha = sha256_file(manifest)
    started = now_text()
    out = []
    for k, (run_id, retry) in enumerate(zip(run_ids(record, job_id, rep), retry_targets(record, rep, retry_of)), 1):
        rec = dict(
            run_id=run_id, protocol_revision=commit, role=ROLE, method=spec["method"], horizon_ot="track3_fixed",
            global_sequences=GLOBAL_SEQUENCES, tokens_per_update=TOKENS_PER_UPDATE,
            seed_role="repro", seed="torch_default", model_parameters=MODEL_PARAMETERS,
            planned_tokens=spec["train_steps"] * TOKENS_PER_UPDATE, gpu_model=gpu_model, gpu_count=1,
            estimated_gpu_hours=spec["estimated_gpu_hours"], hard_gpu_hour_cap=cap_h,
            data_manifest_hash=manifest_sha, optimizer_config_hash=code_sha, lr_schedule_hash=code_sha,
            experiment=EXPERIMENT,
            record=record, rep=rep, trial=k, num_trials=spec["num_trials"], job_id=str(job_id), retry_of=retry,
            status="running", status_note=None, code_file=f"third_party/modded_nanogpt/{spec['code']}",
            code_sha256=code_sha, data_manifest_path=str(manifest), train_steps=spec["train_steps"],
            compare_step=spec["compare_step"], host=host, gpu_memory_total=gpu_memory, gpu_driver=gpu_driver,
            software=versions, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
            work_dir=str(work_dir), start_time=started, start_epoch=time.time(),
            end_time=None, elapsed_s=None, track3_log_path=None, track3_log_sha256=None, torchrun_exit_code=None,
            stopped_cap=None, code_in_log_matches=None, compare_val_loss=None, final_step=None, final_val_loss=None,
            final_train_time_s=None, n_val_points=None, trials_in_log=None,
            gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
            wandb_run_name=run_id, wandb_group=GROUP, wandb_status="not_attempted", wandb_url=None,
        )
        check_required(rec)
        out.append(rec)
    return out


def start(ledger_dir, records):
    """Create every file, or none: all names are checked before the first is written."""
    ledger_dir = Path(ledger_dir)
    paths = [ledger_dir / f"{r['run_id']}.json" for r in records]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise LedgerError(f"ledger files exist; nothing is written: {existing}")
    ledger_dir.mkdir(parents=True, exist_ok=True)
    for path, rec in zip(paths, records):
        write_ledger(path, rec, create=True)
    return paths


def trial_status(trial, train_steps, stopped):
    """(status, note) of one trial of the log (spec 10-1 sec. 6)."""
    if trial is None:
        return ("stopped_cap", "not started before the time limit") if stopped else ("failed", "no lines in the log")
    if not trial.finite():
        bad = next(p for p in trial.points if not math.isfinite(p.val_loss))
        return "diverged", f"val_loss {bad.val_loss} at step {bad.step}"
    if any(p.total != train_steps for p in trial.points):
        return "failed", f"a val line of another train_steps than {train_steps}"
    if trial.malformed:
        return "failed", f"malformed val_loss lines {[n for n, _ in trial.malformed]}"
    last = trial.last()
    if last.step == train_steps:
        return "complete", None
    if stopped:
        return "stopped_cap", f"stopped by the time limit after step {last.step}"
    return "failed", f"the log ends at step {last.step} of {train_steps}"


def gpu_memory(work_dir):
    """(largest memory.used in MiB, number of samples, None), or (None, None, reason) if the file is missing or a line
    cannot be read; a reading problem is recorded, it never changes the run's status."""
    path = Path(work_dir) / GPU_MEMORY_CSV
    try:
        lines = [x for x in path.read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError) as e:
        return None, None, f"{path} cannot be read: {type(e).__name__}: {e}"
    used = []
    for n, line in enumerate(lines, 1):
        fields = [f.strip() for f in line.split(",")]
        try:
            if len(fields) != 4:
                raise ValueError(f"{len(fields)} fields, 4 expected")
            used.append(int(fields[1]))  # MiB: the query uses nounits
        except ValueError as e:
            return None, None, f"{path} line {n} '{line}' cannot be read: {e}"
    if not used:
        return None, None, f"{path} has no samples"
    return max(used), len(used), None


def finish(ledger_dir, record, job_id, work_dir, torchrun_exit, stopped_cap, rep):
    """Write the end of every run of the job; returns {run_id: status}."""
    spec = RECORDS[record]
    paths = [Path(ledger_dir) / f"{r}.json" for r in run_ids(record, job_id, rep)]
    recs = [read_ledger(p) for p in paths]
    for rec in recs:
        if rec["status"] != "running":
            raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    end, end_epoch = now_text(), time.time()
    mem_max, mem_samples, mem_note = gpu_memory(work_dir)
    logs = sorted((Path(work_dir) / "logs").glob("*.txt"))
    log, log_note, matches = None, None, None
    if len(logs) != 1:
        log_note = f"{len(logs)} Track 3 logs in {Path(work_dir) / 'logs'} (exactly 1 expected)"
    else:
        try:
            log = track3_log.read(logs[0])
            code = (REPO / recs[0]["code_file"]).read_bytes()
            matches = log.code == code + b"\n"
            if len(log.trials) > spec["num_trials"]:
                log_note, log = f"{len(log.trials)} trials in the log, {spec['num_trials']} run", None
        except track3_log.LogError as e:
            log_note, log = f"the log cannot be read: {e}", None
    result = {}
    for k, (path, rec) in enumerate(zip(paths, recs)):
        if log is None:
            status, note = "failed", log_note
        else:
            trial = log.trials[k] if k < len(log.trials) else None
            status, note = trial_status(trial, spec["train_steps"], stopped_cap)
            if status == "failed" and torchrun_exit != 0:
                note = f"{note}; torchrun exit {torchrun_exit}"
            if trial is not None:
                last = trial.last()
                try:
                    compare = trial.val(spec["compare_step"])
                except track3_log.LogError as e:
                    compare, status, note = None, "failed", str(e)
                rec.update(compare_val_loss=compare, final_step=last.step, final_val_loss=last.val_loss,
                           final_train_time_s=last.train_time, n_val_points=len(trial.points))
        if len(logs) == 1:
            rec.update(track3_log_path=str(logs[0]), track3_log_sha256=sha256_file(logs[0]))
        rec.update(status=status, status_note=note, end_time=end, elapsed_s=end_epoch - rec["start_epoch"],
                   torchrun_exit_code=torchrun_exit, stopped_cap=stopped_cap, code_in_log_matches=matches,
                   trials_in_log=None if log is None else len(log.trials), gpu_memory_used_max_mib=mem_max,
                   gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
        check_required(rec)
        write_ledger(path, rec)
        result[rec["run_id"]] = status
    return result


def load_all(ledger_dir):
    """Every TODO1 ledger record in ledger_dir (other experiments' files are skipped)."""
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("record") in RECORDS:
            out.append(rec)
    return out


def jobs(recs, record, rep=None):
    """{job id: [records sorted by trial]} of one record (and rep)."""
    out = {}
    for r in recs:
        if r["record"] == record and (rep is None or r["rep"] == rep):
            out.setdefault(r["job_id"], []).append(r)
    return {j: sorted(rs, key=lambda r: r["trial"]) for j, rs in out.items()}


def latest(ledger_dir, record, rep=None):
    """(job id, run_id to give as RETRY_OF, all complete?, statuses) of the latest job (of any rep if rep is None), or
    None."""
    if rep is not None:
        check_record(record, rep)
    elif record not in RECORDS:
        raise LedgerError(f"unknown record {record!r} (only {', '.join(RECORDS)})")
    js = jobs(load_all(ledger_dir), record, rep)
    if not js:
        return None
    job = max(js, key=int)
    rs = js[job]
    complete = len(rs) == RECORDS[record]["num_trials"] and all(r["status"] == "complete" for r in rs)
    return job, rs[0]["run_id"], complete, ",".join(f"{r['run_id']}={r['status']}" for r in rs)


def parse_versions(text):
    try:
        versions = json.loads(text)
    except json.JSONDecodeError as e:
        raise LedgerError(f"--versions is not JSON: {e}") from None
    if not isinstance(versions, dict) or not versions:
        raise LedgerError("--versions must be a non-empty JSON object")
    return versions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "finish", "latest"):
        p = sub.add_parser(name)
        p.add_argument("--record", required=True)
        p.add_argument("--rep", type=int, required=name != "latest")
        p.add_argument("--ledger-dir", required=True)
        if name in ("start", "finish"):
            p.add_argument("--job-id", required=True)
            p.add_argument("--work-dir", required=True)
    s = sub.choices["start"]
    for name in ("--commit", "--gpu-model", "--manifest", "--versions", "--pip-freeze", "--host"):
        s.add_argument(name, required=True)
    s.add_argument("--cap-h", required=True, type=int)
    s.add_argument("--retry-of", default="")
    s.add_argument("--gpu-memory")
    s.add_argument("--gpu-driver")
    f = sub.choices["finish"]
    f.add_argument("--torchrun-exit", required=True, type=int)
    f.add_argument("--stopped-cap", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "start":
            recs = start_records(args.record, args.job_id, args.commit, args.gpu_model, args.cap_h, args.manifest,
                                 parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host,
                                 args.rep, retry_of=args.retry_of or None, gpu_memory=args.gpu_memory,
                                 gpu_driver=args.gpu_driver)
            for path in start(args.ledger_dir, recs):
                print(f"ledger {path}")
        elif args.cmd == "finish":
            for run_id, status in finish(args.ledger_dir, args.record, args.job_id, args.work_dir,
                                         args.torchrun_exit, args.stopped_cap, args.rep).items():
                print(f"run {run_id} {status}")
        else:
            found = latest(args.ledger_dir, args.record, args.rep)
            if found is None:
                print(f"no {args.record}{'' if args.rep is None else f' rep {args.rep}'} ledger in {args.ledger_dir}")
                return 2
            job, first, complete, statuses = found
            print(f"{job} {first} {'complete' if complete else 'incomplete'} {statuses}")
    except (LedgerError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
