"""Ledger records of the exp03 TODO1 Track 3 runs (spec 10-1 sec. 6). Standard library only, so that the login node
can read them too.

    start  : make $PROJECT/ledger/runs/<run_id>.json with status=running for every run of the job (3 for muonw12, 1
             for klsoaph19); refused if a file exists or a required field (scripts/train.py REQUIRED_AT_START) is empty
    finish : split the job's Track 3 log into its trials (scripts/track3_log.py) and write each run's status:
             complete, diverged, stopped_cap or failed; the required fields are not changed
    latest : the latest job of a record (and seed), for todo1_submit.sh retry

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
RECORDS = dict(
    muonw12=dict(code="track3_12_muonw.py", method="muonw_track3_12", train_steps=3350, compare_step=3325,
                 num_trials=3, estimated_gpu_hours=3.3, seeds=None),
    klsoaph19=dict(code="track3_19_klsoap_h.py", method="klsoap_h_track3_19", train_steps=3125, compare_step=3125,
                   num_trials=1, estimated_gpu_hours=2.5, seeds=(7, 8, 9)),
)
STATUSES = ("running", "complete", "diverged", "stopped_cap", "failed")
RUN_ID = re.compile(rf"^{GROUP}_(?:muonw12_t(?P<trial>[1-3])|klsoaph19_s(?P<seed>[0-9]+))_j(?P<job>[0-9]+)$")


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


def check_record(record, seed):
    if record not in RECORDS:
        raise LedgerError(f"unknown record {record!r} (muonw12 or klsoaph19)")
    seeds = RECORDS[record]["seeds"]
    if seeds is None and seed is not None:
        raise LedgerError(f"{record} takes no seed (its code sets none)")
    if seeds is not None and seed not in seeds:
        raise LedgerError(f"{record} seed must be one of {seeds}, not {seed}")


def run_ids(record, job_id, seed=None):
    check_record(record, seed)
    if record == "muonw12":
        return [f"{GROUP}_muonw12_t{k}_j{job_id}" for k in range(1, 4)]
    return [f"{GROUP}_klsoaph19_s{seed}_j{job_id}"]


def retry_targets(record, seed, retry_of):
    """The run each new run retries: for muonw12 retry_of names trial 1 of the earlier job, and trial k of the new job
    retries trial k of that job; for klsoaph19 it is the earlier run of the same seed."""
    n = RECORDS[record]["num_trials"]
    if not retry_of:
        return [None] * n
    m = RUN_ID.match(retry_of)
    if m is None:
        raise LedgerError(f"retry_of {retry_of!r} is not a TODO1 run_id")
    if record == "muonw12":
        if m["trial"] != "1":
            raise LedgerError(f"retry_of {retry_of!r}: give trial 1 of the earlier muonw12 job")
        return [f"{GROUP}_muonw12_t{k}_j{m['job']}" for k in range(1, 4)]
    if m["seed"] is None or int(m["seed"]) != seed:
        raise LedgerError(f"retry_of {retry_of!r} is not a klsoaph19 run of seed {seed}")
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


def start_records(record, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host, seed=None,
                  retry_of=None, gpu_memory=None, gpu_driver=None):
    check_record(record, seed)
    spec = RECORDS[record]
    code = CODE_DIR / spec["code"]
    code_sha = sha256_file(code)
    manifest_sha = sha256_file(manifest)
    started = now_text()
    out = []
    for k, (run_id, retry) in enumerate(zip(run_ids(record, job_id, seed), retry_targets(record, seed, retry_of)), 1):
        rec = dict(
            run_id=run_id, protocol_revision=commit, role=ROLE, method=spec["method"], horizon_ot="track3_fixed",
            global_sequences=GLOBAL_SEQUENCES, tokens_per_update=TOKENS_PER_UPDATE,
            seed_role="repro", seed="torch_default" if seed is None else seed, model_parameters=MODEL_PARAMETERS,
            planned_tokens=spec["train_steps"] * TOKENS_PER_UPDATE, gpu_model=gpu_model, gpu_count=1,
            estimated_gpu_hours=spec["estimated_gpu_hours"], hard_gpu_hour_cap=cap_h,
            data_manifest_hash=manifest_sha, optimizer_config_hash=code_sha, lr_schedule_hash=code_sha,
            experiment=EXPERIMENT,
            record=record, trial=k, num_trials=spec["num_trials"], job_id=str(job_id), retry_of=retry,
            status="running", status_note=None, code_file=f"third_party/modded_nanogpt/{spec['code']}",
            code_sha256=code_sha, data_manifest_path=str(manifest), train_steps=spec["train_steps"],
            compare_step=spec["compare_step"], host=host, gpu_memory_total=gpu_memory, gpu_driver=gpu_driver,
            software=versions, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
            work_dir=str(work_dir), start_time=started, start_epoch=time.time(),
            end_time=None, elapsed_s=None, track3_log_path=None, track3_log_sha256=None, torchrun_exit_code=None,
            stopped_cap=None, code_in_log_matches=None, compare_val_loss=None, final_step=None, final_val_loss=None,
            final_train_time_s=None, n_val_points=None, trials_in_log=None,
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


def finish(ledger_dir, record, job_id, work_dir, torchrun_exit, stopped_cap, seed=None):
    """Write the end of every run of the job; returns {run_id: status}."""
    spec = RECORDS[record]
    paths = [Path(ledger_dir) / f"{r}.json" for r in run_ids(record, job_id, seed)]
    recs = [read_ledger(p) for p in paths]
    for rec in recs:
        if rec["status"] != "running":
            raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    end, end_epoch = now_text(), time.time()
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
                   trials_in_log=None if log is None else len(log.trials))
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


def jobs(recs, record, seed=None):
    """{job id: [records sorted by trial]} of one record (and seed)."""
    out = {}
    for r in recs:
        if r["record"] == record and (seed is None or r["seed"] == seed):
            out.setdefault(r["job_id"], []).append(r)
    return {j: sorted(rs, key=lambda r: r["trial"]) for j, rs in out.items()}


def latest(ledger_dir, record, seed=None):
    """(job id, run_id to give as RETRY_OF, all complete?, statuses) of the latest job, or None."""
    check_record(record, seed)
    js = jobs(load_all(ledger_dir), record, seed)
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
        p.add_argument("--seed", type=int)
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
                                 seed=args.seed, retry_of=args.retry_of or None, gpu_memory=args.gpu_memory,
                                 gpu_driver=args.gpu_driver)
            for path in start(args.ledger_dir, recs):
                print(f"ledger {path}")
        elif args.cmd == "finish":
            for run_id, status in finish(args.ledger_dir, args.record, args.job_id, args.work_dir,
                                         args.torchrun_exit, args.stopped_cap, seed=args.seed).items():
                print(f"run {run_id} {status}")
        else:
            found = latest(args.ledger_dir, args.record, args.seed)
            if found is None:
                print(f"no {args.record} ledger in {args.ledger_dir}")
                return 2
            job, first, complete, statuses = found
            print(f"{job} {first} {'complete' if complete else 'incomplete'} {statuses}")
    except (LedgerError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
