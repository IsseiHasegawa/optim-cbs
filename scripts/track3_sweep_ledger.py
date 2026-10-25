"""Ledger records of the exp03 step-4 batch-sweep runs, TODO2 (spec 10-2 sec. 6). Standard library only, so that the
login node can read them too.

    start  : make $PROJECT/ledger/runs/<run_id>.json with status=running for one run; refused if the file exists, if a
             required field (protocol sec. 13.2) is empty, or if the settings given are not those of the check
    finish : read the run directory and write the run's status: complete, diverged, stopped_cap or failed
             - an observation run (track3_probe.py) is complete when every save up to the stop step is there and
               probe/probe_meta.json says it stopped at that step (and its val losses are finite);
             - the full run (full_prod) is complete when its last val loss is at step K and all are finite; the
               largest memory.used of <run dir>/gpu_memory.csv is recorded too;
             the path, bytes and SHA-256 of every save line of <run dir>/sweep/metrics.jsonl are copied into saves
             (they are checked against the files by track3_sweep_check.py and track3_probe_compare.py, not here)
    latest : the latest job of a stage (det, diag, full), for todo2_submit.sh; a job made invalid is ignored
    invalidate --job <jobid> --reason <text> : mark every ledger of a job that cannot be used (spec 10-2 revision 2,
             R11): invalid=true, invalid_reason and invalidated_at are added and nothing else in the ledger changes, no
             file is removed; refused if one of them is invalid already. Then the tag invalid is added to each of those
             W&B runs (only the tag: config, summary and files are not sent); a W&B failure leaves the ledgers written
             and prints a warning

The record format and the shared helpers are those of scripts/track3_ledger.py (imported, not changed): strict JSON,
NaN and +-inf become null and are listed in nonfinite_fields.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_log  # noqa: E402
from track3_ledger import (  # noqa: E402
    REQUIRED_AT_START, LedgerError, check_required, gpu_memory, now_text, parse_versions, read_ledger, sha256_file,
    trial_status, write_ledger,
)

REPO = Path(__file__).resolve().parent.parent
EXPERIMENT, ROLE, GROUP, METHOD = "exp03", "step4_verify", "exp03-step4-todo2", "muon_track3_36"
MODEL_PARAMETERS = 162_354_816
ORIG_CODE = "third_party/modded_nanogpt/track3_36_muon.py"
NEW_CODE, COMMON = "scripts/track3_sweep36.py", "scripts/track3_sweep_common.py"
ORIG_B, ORIG_K = 524288, 3250  # #36 lines 249 and 267: the original code reads no setting
PROBE_STEPS = (0, 1, 2, 3, 10, 50, 125, 250)  # scripts/track3_probe.py DEFAULT_STEPS
PROBE_STOP = 250
EVAL, RECORD = 65_536_000, 13_107_200  # scripts/track3_sweep_common.py defaults
# Spec 10-2 revision 1, R5: the saves of the observation runs of the new code, and of B_full
# (track3_sweep_common.save_steps_equal(3250, 8), written out here because this file uses the standard library only).
DET_SAVE = (125, 250)
FULL_SAVE = (407, 813, 1219, 1625, 2032, 2438, 2844, 3250)
# Spec 10-2 revision 2, R10: every observation run starts from torch.manual_seed(PROBE_SEED) (scripts/track3_probe.py);
# the full run gets no seed.
PROBE_SEED = 1
WANDB_ENTITY, WANDB_PROJECT = "hasegawa01-allegheny-college", "soap-cbs"  # as upload_track3_sweep_wandb.py
INVALID_TAG = "invalid"
# Spec 10-2 sec. 6.1 and 9: what each check runs. sweep: (eval tokens, record tokens, record on), None for #36 itself;
# save: SWEEP_SAVE_STEPS, None for #36 itself (it has no saves).
CHECKS = dict(
    orig=dict(code=ORIG_CODE, probe=True, sweep=None, save=None),
    new=dict(code=NEW_CODE, probe=True, sweep=(EVAL, RECORD, 1), save=DET_SAVE),
    e25=dict(code=NEW_CODE, probe=True, sweep=(13_107_200, RECORD, 1), save=DET_SAVE),
    origrep=dict(code=ORIG_CODE, probe=True, sweep=None, save=None),
    new0=dict(code=NEW_CODE, probe=True, sweep=(EVAL, RECORD, 0), save=DET_SAVE),
    full=dict(code=NEW_CODE, probe=False, sweep=(EVAL, RECORD, 1), save=FULL_SAVE),
)
STAGES = dict(det=("orig", "new", "e25"), diag=("origrep", "new0"), full=("full",))
ESTIMATED_GPU_HOURS = dict(det=0.25, prod=1.2)
MAX_ID = 64  # W&B run ids
RUN_ID = re.compile(rf"^{GROUP}_muon36_(?P<check>[a-z0-9]+)_(?P<mode>det|prod)_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)"
                    r"_j(?P<job>[0-9]+)$")


def mode_of(check):
    return "det" if CHECKS[check]["probe"] else "prod"


def run_id(check, mode, batch, steps, job):
    rid = f"{GROUP}_muon36_{check}_{mode}_B{batch}_K{steps}_j{job}"
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def code_hash(check):
    """SHA-256 of the code that runs: #36, or the new code and the shared part joined in this order."""
    spec = CHECKS[check]
    if spec["sweep"] is None:
        return sha256_file(REPO / spec["code"])
    h = hashlib.sha256()
    h.update((REPO / NEW_CODE).read_bytes())
    h.update((REPO / COMMON).read_bytes())
    return h.hexdigest()


def check_settings(check, mode, batch, steps, eval_tokens, record_tokens, record_enabled, save_steps=None,
                   save_dir=None, probe_seed=None):
    if check not in CHECKS:
        raise LedgerError(f"unknown check {check!r} (only {', '.join(CHECKS)})")
    if mode != mode_of(check):
        raise LedgerError(f"check {check} runs in mode {mode_of(check)}, not {mode}")
    for name, v in (("batch tokens", batch), ("train steps", steps)):
        if not isinstance(v, int) or v <= 0:
            raise LedgerError(f"{name} must be a positive integer, not {v!r}")
    sweep = CHECKS[check]["sweep"]
    given = (eval_tokens, record_tokens, record_enabled)
    if sweep is None:
        if (batch, steps) != (ORIG_B, ORIG_K):
            raise LedgerError(f"check {check} runs #36 itself: B {ORIG_B} and K {ORIG_K}, not {batch} and {steps}")
        if given != (None, None, None):
            raise LedgerError(f"check {check} runs #36 itself, which reads no eval, record or record-enabled setting")
    elif given != sweep:
        raise LedgerError(f"check {check} runs with eval tokens, record tokens, record enabled {sweep}, not {given}")
    save = CHECKS[check]["save"]
    if save is None:
        if save_steps or save_dir:
            raise LedgerError(f"check {check} runs #36 itself, which has no saves")
    else:
        if tuple(save_steps or ()) != save:
            raise LedgerError(f"check {check} saves at steps {list(save)}, not {list(save_steps or ())}")
        if not save_dir:
            raise LedgerError(f"check {check} saves, so the save directory is required")
    if CHECKS[check]["probe"]:
        if probe_seed != PROBE_SEED:
            raise LedgerError(f"check {check} runs the probe with PROBE_SEED={PROBE_SEED}, not {probe_seed!r}")
    elif probe_seed is not None:
        raise LedgerError(f"check {check} does not run the probe, so it takes no probe seed")


def check_save_dir(check, save_dir, work_dir, rid):
    """The saves of an observation run go to <run dir>/ckpt, those of B_full to $PROJECT/checkpoints/<run_id>/."""
    if CHECKS[check]["save"] is None:
        return
    if CHECKS[check]["probe"]:
        if Path(save_dir) != Path(work_dir) / "ckpt":
            raise LedgerError(f"check {check} saves to {Path(work_dir) / 'ckpt'}, not {save_dir}")
    elif Path(save_dir).name != rid:
        raise LedgerError(f"check {check} saves to a directory named after the run_id {rid}, not {save_dir}")


def start_record(check, mode, batch, steps, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze,
                 work_dir, host, eval_tokens=None, record_tokens=None, record_enabled=None, retry_of_job=None,
                 ledger_dir=None, gpu_memory_total=None, gpu_driver=None, inductor_cache=None, triton_cache=None,
                 save_steps=None, save_dir=None, probe_seed=None):
    check_settings(check, mode, batch, steps, eval_tokens, record_tokens, record_enabled, save_steps, save_dir,
                   probe_seed)
    spec = CHECKS[check]
    rid = run_id(check, mode, batch, steps, job_id)
    check_save_dir(check, save_dir, work_dir, rid)
    retry_of = None
    if retry_of_job:
        earlier = run_id(check, mode, batch, steps, retry_of_job)
        if ledger_dir is not None and (Path(ledger_dir) / f"{earlier}.json").exists():
            retry_of = earlier
    digest = code_hash(check)
    work_dir = Path(work_dir)
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE, method=METHOD, horizon_ot=f"sweep_K{steps}",
        global_sequences=batch // 1024, tokens_per_update=batch, seed_role="verify",
        seed=f"probe:{probe_seed}" if spec["probe"] else "torch_default",
        model_parameters=MODEL_PARAMETERS, planned_tokens=steps * batch, gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=ESTIMATED_GPU_HOURS[mode], hard_gpu_hour_cap=cap_h,
        data_manifest_hash=sha256_file(manifest), optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT,
        check=check, mode=mode, batch_tokens=batch, train_steps=steps, eval_tokens=eval_tokens,
        record_tokens=record_tokens, record_enabled=record_enabled,
        probe_steps=list(PROBE_STEPS) if spec["probe"] else None, probe_stop_step=PROBE_STOP if spec["probe"] else None,
        code_file=spec["code"], code_sha256=sha256_file(REPO / spec["code"]),
        common_sha256=None if spec["sweep"] is None else sha256_file(REPO / COMMON),
        job_id=str(job_id), retry_of=retry_of, retry_of_job=str(retry_of_job) if retry_of_job else None,
        status="running", status_note=None, host=host, gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver,
        software=versions, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
        data_manifest_path=str(manifest), work_dir=str(work_dir),
        sweep_out=None if spec["sweep"] is None else str(work_dir / "sweep"),
        probe_out=str(work_dir / "probe") if spec["probe"] else None,
        save_steps=list(save_steps) if spec["save"] is not None else None,
        save_dir=str(save_dir) if spec["save"] is not None else None, saves=None,
        torchinductor_cache_dir=inductor_cache, triton_cache_dir=triton_cache,
        start_time=now_text(), start_epoch=time.time(), end_time=None, elapsed_s=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, torchrun_exit_code=None,
        stopped_cap=None, final_step=None, final_val_loss=None, final_train_time_s=None, n_val_points=None,
        probe_saved=None, probe_stopped_at=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        wandb_run_name=rid, wandb_group=GROUP, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def start(ledger_dir, rec):
    path = Path(ledger_dir) / f"{rec['run_id']}.json"
    if path.exists():
        raise LedgerError(f"{path} exists; nothing is written")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_ledger(path, rec, create=True)
    return path


def probe_status(rec, trial, stopped):
    """(status, note, saved s, stopped_at) of an observation run."""
    probe = Path(rec["probe_out"])
    saved = sorted(int(p.name[1:7]) for p in probe.glob("s[0-9][0-9][0-9][0-9][0-9][0-9].pt")) if probe.is_dir() else []
    try:
        stopped_at = json.loads((probe / "probe_meta.json").read_text()).get("stopped_at")
    except (OSError, ValueError):
        stopped_at = None
    if trial is not None and not trial.finite():
        bad = next(p for p in trial.points if not math.isfinite(p.val_loss))
        return "diverged", f"val_loss {bad.val_loss} at step {bad.step}", saved, stopped_at
    if trial is not None and trial.malformed:
        return "failed", f"malformed val_loss lines {[n for n, _ in trial.malformed]}", saved, stopped_at
    if trial is not None and any(p.total != rec["train_steps"] for p in trial.points):
        return "failed", f"a val line of another train_steps than {rec['train_steps']}", saved, stopped_at
    if saved == rec["probe_steps"] and stopped_at == rec["probe_stop_step"]:
        return "complete", None, saved, stopped_at
    note = f"saves {saved} of {rec['probe_steps']}, stopped_at {stopped_at} (probe_meta.json)"
    return ("stopped_cap" if stopped else "failed"), note, saved, stopped_at


def save_lines(rec):
    """[{step, path, bytes, sha256}] of the save lines of the run's metrics.jsonl (empty if it is missing)."""
    path = Path(rec["sweep_out"]) / "metrics.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
            except ValueError:  # a line cut by the end of the process
                continue
            if r.get("kind") == "save":
                out.append({k: r.get(k) for k in ("step", "path", "bytes", "sha256")})
    return out


def finish(ledger_dir, check, mode, batch, steps, job_id, torchrun_exit, stopped_cap):
    """Write the end of one run; returns (run_id, status)."""
    path = Path(ledger_dir) / f"{run_id(check, mode, batch, steps, job_id)}.json"
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    work = Path(rec["work_dir"])
    end, end_epoch = now_text(), time.time()
    logs = sorted((work / "logs").glob("*.txt"))
    trial, note, matches, n_trials = None, None, None, None
    if len(logs) != 1:
        note = f"{len(logs)} Track 3 logs in {work / 'logs'} (exactly 1 expected)"
    else:
        try:
            log = track3_log.read(logs[0])
            matches = log.code == (REPO / rec["code_file"]).read_bytes() + b"\n"
            n_trials = len(log.trials)
            if n_trials > 1:
                note = f"{n_trials} trials in the log, 1 run"
            else:
                trial = log.trials[0] if log.trials else None
        except track3_log.LogError as e:
            note = f"the log cannot be read: {e}"
    if note is not None:
        status = "failed"
    elif rec["probe_out"] is not None:
        status, note, saved, stopped_at = probe_status(rec, trial, stopped_cap)
        rec.update(probe_saved=saved, probe_stopped_at=stopped_at)
    else:
        status, note = trial_status(trial, rec["train_steps"], stopped_cap)
    if status == "failed" and torchrun_exit != 0:
        note = f"{note}; torchrun exit {torchrun_exit}"
    if trial is not None and trial.points:
        last = trial.last()
        rec.update(final_step=last.step, final_val_loss=last.val_loss, final_train_time_s=last.train_time,
                   n_val_points=len(trial.points))
    if len(logs) == 1:
        rec.update(track3_log_path=str(logs[0]), track3_log_sha256=sha256_file(logs[0]))
    if rec.get("save_steps"):
        rec["saves"] = save_lines(rec)
    if rec["probe_out"] is None:
        mem_max, mem_samples, mem_note = gpu_memory(work)
        rec.update(gpu_memory_used_max_mib=mem_max, gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
    rec.update(status=status, status_note=note, end_time=end, elapsed_s=end_epoch - rec["start_epoch"],
               torchrun_exit_code=torchrun_exit, stopped_cap=stopped_cap, code_in_log_matches=matches,
               trials_in_log=n_trials)
    check_required(rec)
    write_ledger(path, rec)
    return rec["run_id"], status


def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("check") in CHECKS:
            out.append(rec)
    return out


def is_invalid(rec):
    return rec.get("invalid") is True


def invalid_jobs(ledger_dir, stage):
    """The job ids of the stage whose ledgers are marked invalid, in order."""
    return sorted({r["job_id"] for r in load_all(ledger_dir) if r["check"] in STAGES[stage] and is_invalid(r)}, key=int)


def latest(ledger_dir, stage):
    """(job id, first run_id, every check of the stage complete?, statuses) of the stage's latest job that is not
    invalid, or None."""
    if stage not in STAGES:
        raise LedgerError(f"unknown stage {stage!r} (only {', '.join(STAGES)})")
    jobs = {}
    for r in load_all(ledger_dir):
        if r["check"] in STAGES[stage] and not is_invalid(r):
            jobs.setdefault(r["job_id"], []).append(r)
    if not jobs:
        return None
    job = max(jobs, key=int)
    rs = sorted(jobs[job], key=lambda r: STAGES[stage].index(r["check"]))
    complete = [r["check"] for r in rs] == list(STAGES[stage]) and all(r["status"] == "complete" for r in rs)
    return job, rs[0]["run_id"], complete, ",".join(f"{r['run_id']}={r['status']}" for r in rs)


def add_wandb_tag(run_ids, entity=WANDB_ENTITY, project=WANDB_PROJECT):
    """Add the tag invalid to each W&B run; returns the warnings (empty if every run has the tag now).

    Run.update() of the public API would also send the run's config and summary again, so only the tags are sent, with
    the upsertBucket mutation that Run.update() itself uses (wandb 0.30.0).
    """
    try:
        import wandb
        api = wandb.Api()
    except Exception as e:  # noqa: BLE001 - no W&B (or no login) must not undo the ledgers already written
        return [f"W&B is not reachable ({type(e).__name__}: {e}); add the tag {INVALID_TAG} to {', '.join(run_ids)} "
                "by hand"]
    mutation = """
    mutation UpsertBucket($id: String!, $tags: [String!]) {
        upsertBucket(input: {id: $id, tags: $tags}) { bucket { id tags } }
    }
    """
    warnings = []
    for rid in run_ids:
        try:
            run = api.run(f"{entity}/{project}/{rid}")
            tags = list(run.tags or [])
            if INVALID_TAG in tags:
                print(f"W&B {rid}: has the tag {INVALID_TAG} already")
                continue
            run._exec(mutation, id=run.storage_id, tags=tags + [INVALID_TAG])
            print(f"W&B {rid}: tag {INVALID_TAG} added")
        except Exception as e:  # noqa: BLE001 - one run that fails does not stop the others
            warnings.append(f"W&B {rid}: the tag was not added ({type(e).__name__}: {e}); add it by hand")
    return warnings


def invalidate(ledger_dir, job, reason):
    """Mark every ledger of the job invalid; returns (paths, W&B warnings)."""
    job = str(job)
    if not re.fullmatch(r"[0-9]+", job):
        raise LedgerError(f"--job must be a job id, not {job!r}")
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the job cannot be used")
    found = [(p, read_ledger(p)) for p in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json"))]
    found = [(p, r) for p, r in found if r.get("experiment") == EXPERIMENT and r.get("job_id") == job]
    if not found:
        raise LedgerError(f"no ledger of job {job} in {ledger_dir}; nothing is written")
    paths, recs = [p for p, _ in found], [r for _, r in found]
    done = [r["run_id"] for r in recs if "invalid" in r]
    if done:
        raise LedgerError(f"already marked: {', '.join(done)}; nothing is written")
    # Checked for all before the first write, so that a refusal leaves no ledger of the job half marked.
    stale = [str(p.with_name(p.name + ".tmp")) for p in paths if p.with_name(p.name + ".tmp").exists()]
    if stale:
        raise LedgerError(f"{', '.join(stale)} exist; nothing is written")
    when = now_text()
    for path, rec in zip(paths, recs):
        # The record as read, plus three keys at its end. write_ledger is not used: it would recompute
        # nonfinite_fields from values that are already null, and so change a field that is there.
        rec.update(invalid=True, invalid_reason=reason, invalidated_at=when)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "x") as f:
            f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        print(f"invalid: {path}")
    return paths, add_wandb_tag([r["run_id"] for r in recs])


def optional_int(text):
    return None if text in (None, "") else int(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--check", required=True)
        p.add_argument("--mode", required=True)
        p.add_argument("--batch-tokens", required=True, type=int)
        p.add_argument("--train-steps", required=True, type=int)
        p.add_argument("--ledger-dir", required=True)
        p.add_argument("--job-id", required=True)
    s = sub.choices["start"]
    for name in ("--work-dir", "--commit", "--gpu-model", "--manifest", "--versions", "--pip-freeze", "--host"):
        s.add_argument(name, required=True)
    s.add_argument("--cap-h", required=True, type=int)
    for name in ("--eval-tokens", "--record-tokens", "--record-enabled"):
        s.add_argument(name, default="")
    for name in ("--retry-of-job", "--gpu-memory", "--gpu-driver", "--inductor-cache-dir", "--triton-cache-dir",
                 "--save-steps", "--save-dir", "--probe-seed"):
        s.add_argument(name, default="")
    f = sub.choices["finish"]
    f.add_argument("--torchrun-exit", required=True, type=int)
    f.add_argument("--stopped-cap", action="store_true")
    la = sub.add_parser("latest")
    la.add_argument("--stage", required=True)
    la.add_argument("--ledger-dir", required=True)
    inv = sub.add_parser("invalidate")
    inv.add_argument("--job", required=True)
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "start":
            rec = start_record(
                args.check, args.mode, args.batch_tokens, args.train_steps, args.job_id, args.commit, args.gpu_model,
                args.cap_h, args.manifest, parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host,
                eval_tokens=optional_int(args.eval_tokens), record_tokens=optional_int(args.record_tokens),
                record_enabled=optional_int(args.record_enabled), retry_of_job=args.retry_of_job or None,
                ledger_dir=args.ledger_dir, gpu_memory_total=args.gpu_memory or None,
                gpu_driver=args.gpu_driver or None, inductor_cache=args.inductor_cache_dir or None,
                triton_cache=args.triton_cache_dir or None,
                save_steps=tuple(int(x) for x in args.save_steps.split(",")) if args.save_steps else None,
                save_dir=args.save_dir or None, probe_seed=optional_int(args.probe_seed))
            print(f"ledger {start(args.ledger_dir, rec)}")
        elif args.cmd == "finish":
            rid, status = finish(args.ledger_dir, args.check, args.mode, args.batch_tokens, args.train_steps,
                                 args.job_id, args.torchrun_exit, args.stopped_cap)
            print(f"run {rid} {status}")
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.job, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
        else:
            found = latest(args.ledger_dir, args.stage)
            if found is None:
                ignored = invalid_jobs(args.ledger_dir, args.stage)
                print(f"no {args.stage} ledger in {args.ledger_dir}"
                      + (f" (invalid jobs ignored: {', '.join(ignored)})" if ignored else ""))
                return 2
            job, first, complete, statuses = found
            print(f"{job} {first} {'complete' if complete else 'incomplete'} {statuses}")
    except (LedgerError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
