"""Ledger records of the exp03 step-4 batch-sweep runs, TODO2 (spec 10-2 sec. 6) and TODO3 (spec 10-3 sec. 3; select it
with --todo todo3, the default is todo2). Standard library only, so that the login node can read them too.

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
TODO3 (one run of the new code per job, todo3_run.sbatch): start and finish take --todo todo3 --check sweep --mode prod;
    finish also copies final_val_loss_full (every digit) and discarded_tokens from <run dir>/sweep/summary.json;
    latest --todo todo3 [--batch-tokens B --train-steps K] gives the latest valid TODO3 job (of that B and K);
    precheck --batch-tokens B --train-steps K [--retry-of-job <jobid>] is the job's check before it makes anything
    (the code's SHA-256 against the first valid TODO3 ledger, no valid ledger of the same B and K unless a retry);
    cap-h --batch-tokens B --train-steps K prints the time limit CAP_H of spec 10-3 sec. 7. invalidate finds the
    ledgers of TODO2 and TODO3 both; an invalid ledger is left out of latest, precheck, the plan and the fit.
TODO8 (spec 10-5 sec. 5; one run of scripts/track3_sweep36_tuned.py per job, todo8_run.sbatch): start, finish, latest,
    precheck and cap-h take --todo todo8 (precheck and cap-h default to todo3). The batch must be a key of
    scripts/track3_tuned_hparams.py; the run whose K is that row's dang_steps (the first run of the batch) saves at
    save_steps(K) into $PROJECT/checkpoints/<run_id>/, the others save nothing. The code's SHA-256 is that of three
    files (the copy, track3_sweep_common.py and the table); finish also reads <run dir>/sweep/hparams.json into
    hparams and sets hparams_match (track3_sweep_check.py hparams_mismatches is empty). CAP_H adds S = 8 x 120 s to a
    run that saves (sec. 11). save-steps --batch-tokens B --train-steps K prints the save steps of a TODO8 run,
    comma-separated, or nothing. invalidate finds TODO8 ledgers too.
    recheck8 --job <jobid> --reason <text> [--dry-run] (spec 10-5 revision 2) judges a finished TODO8 run again from its
    log, by finish's steps, when finish failed only because the log could not be read (status failed, the note
    "the log cannot be read: ...", torchrun exit 0, not stopped by the time limit). The values it replaces are kept:
    corrections (a list, only appended to) gets {time, commit, reason, before, after}; start, end, elapsed time,
    torchrun exit, saves and GPU memory are not touched. Then the W&B run gets the tag ledger_corrected (as
    invalidate: a W&B failure leaves the ledger written and prints a warning). --dry-run prints before and after and
    writes nothing.

The record format and the shared helpers are those of scripts/track3_ledger.py (imported, not changed): strict JSON,
NaN and +-inf become null and are listed in nonfinite_fields.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from fractions import Fraction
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
CORRECTED_TAG = "ledger_corrected"  # spec 10-5 revision 2: a ledger judged again by recheck8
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
# Spec 10-3 sec. 3 (decision 5-c): TODO3, the batch sweep of the new code. One run per job in the normal mode with the
# records on and no saves; the run directory is <job dir>/sweep_prod, hence check sweep and mode prod.
ROLE3, GROUP3 = "step4_sweep", "exp03-step4-todo3"
CHECK3, MODE3 = "sweep", "prod"
MB_TOKENS = 65_536  # scripts/track3_sweep_common.py MB_TOKENS: the batch tokens are a multiple of it
MIN_K3 = 25
RUN_ID3 = re.compile(rf"^{GROUP3}_muon36_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_j(?P<job>[0-9]+)$")
# Spec 10-3 sec. 7 (todo3.md, cost): T = max over c of K (b (A_PLUS_C - c) + c) + OVERHEAD_S K b / ORIG_K seconds,
# CAP_H = ceil((1.3 T + 900) / 3600) hours; in fractions, so that a value on a whole hour is not rounded the wrong way.
A_PLUS_C, OVERHEAD_S, C_VALUES = Fraction(11, 10), 614, (Fraction(0), Fraction(15, 100))
# Spec 10-5 sec. 5 (decision E1 and the names of 2026-10-26 12:59): TODO8, the batch sweep of MuonW with Dang et al.'s
# settings per batch.
ROLE8, GROUP8, METHOD8 = "step4_sweep", "exp03-step4-todo8", "muonw_dang_tuned"
TUNED_CODE, TABLE = "scripts/track3_sweep36_tuned.py", "scripts/track3_tuned_hparams.py"
RUN_ID8 = re.compile(rf"^{GROUP8}_muonw_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_j(?P<job>[0-9]+)$")
# Spec 10-5 sec. 11 (decision 2026-10-26 13:04): S of a run that saves, 8 saves x 120 s. A guess (one save writes
# 1.38 GB and computes its SHA-256); the measured value is the seconds of the save lines of TODO2's B_full.
SAVE_SECONDS8 = 8 * 120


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
    return sweep_code_hash()


def sweep_code_hash():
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
    return finish_path(path, torchrun_exit, stopped_cap)


def read_log(work, code_file):
    """(logs, trial, note, code_in_log_matches, trials_in_log) of the run directory: the note says why the log gives
    no trial (None if it does)."""
    logs = sorted((work / "logs").glob("*.txt"))
    trial, note, matches, n_trials = None, None, None, None
    if len(logs) != 1:
        note = f"{len(logs)} Track 3 logs in {work / 'logs'} (exactly 1 expected)"
    else:
        try:
            log = track3_log.read(logs[0])
            matches = log.code == (REPO / code_file).read_bytes() + b"\n"
            n_trials = len(log.trials)
            if n_trials > 1:
                note = f"{n_trials} trials in the log, 1 run"
            else:
                trial = log.trials[0] if log.trials else None
        except track3_log.LogError as e:
            note = f"the log cannot be read: {e}"
    return logs, trial, note, matches, n_trials


def finish_path(path, torchrun_exit, stopped_cap, more=None):
    """The end of the run whose ledger is path; more(rec), if given, adds fields before the record is written."""
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    work = Path(rec["work_dir"])
    end, end_epoch = now_text(), time.time()
    logs, trial, note, matches, n_trials = read_log(work, rec["code_file"])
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
    if more is not None:
        more(rec)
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


def add_wandb_tag(run_ids, entity=WANDB_ENTITY, project=WANDB_PROJECT, tag=INVALID_TAG):
    """Add the tag (invalid unless told otherwise) to each W&B run; returns the warnings (empty if every run has the
    tag now).

    Run.update() of the public API would also send the run's config and summary again, so only the tags are sent, with
    the upsertBucket mutation that Run.update() itself uses (wandb 0.30.0).
    """
    try:
        import wandb
        api = wandb.Api()
    except Exception as e:  # noqa: BLE001 - no W&B (or no login) must not undo the ledgers already written
        return [f"W&B is not reachable ({type(e).__name__}: {e}); add the tag {tag} to {', '.join(run_ids)} "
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
            if tag in tags:
                print(f"W&B {rid}: has the tag {tag} already")
                continue
            run._exec(mutation, id=run.storage_id, tags=tags + [tag])
            print(f"W&B {rid}: tag {tag} added")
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
    paths = [p for g in (GROUP, GROUP3, GROUP8) for p in sorted(Path(ledger_dir).glob(f"{g}_*.json"))]
    found = [(p, read_ledger(p)) for p in paths]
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


# ----------------------------------------------------------------------------- TODO3 (spec 10-3)

def run_id3(batch, steps, job):
    rid = f"{GROUP3}_muon36_B{batch}_K{steps}_j{job}"
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def batch_multiple(batch):
    """b = batch tokens / 524,288 as an exact fraction: '1/4', '1', '2'."""
    return str(Fraction(batch, ORIG_B))


def run_seconds(batch, steps):
    """T of spec 10-3 sec. 7, the larger of the two values of c, as a fraction of seconds."""
    b = Fraction(batch, ORIG_B)
    return max(steps * (b * (A_PLUS_C - c) + c) + Fraction(OVERHEAD_S) * steps * b / ORIG_K for c in C_VALUES)


def cap_hours(batch, steps):
    """CAP_H = ceil((1.3 T + 900) / 3600) hours (spec 10-3 sec. 7)."""
    x = (Fraction(13, 10) * run_seconds(batch, steps) + 900) / 3600
    return -(-x.numerator // x.denominator)


def check_settings3(check, mode, batch, steps, eval_tokens, record_tokens, record_enabled, save_steps=None,
                    save_dir=None, probe_seed=None):
    if (check, mode) != (CHECK3, MODE3):
        raise LedgerError(f"a TODO3 run is check {CHECK3}, mode {MODE3} (the normal mode), not {check} {mode}")
    if not isinstance(batch, int) or batch <= 0 or batch % MB_TOKENS:
        raise LedgerError(f"batch tokens must be a positive multiple of {MB_TOKENS}, not {batch!r}")
    if not isinstance(steps, int) or steps < MIN_K3:
        raise LedgerError(f"train steps must be an integer of at least {MIN_K3}, not {steps!r}")
    given = (eval_tokens, record_tokens, record_enabled)
    if given != (EVAL, RECORD, 1):
        raise LedgerError(f"a TODO3 run has eval tokens, record tokens, record enabled {(EVAL, RECORD, 1)}, not {given}")
    if save_steps or save_dir:
        raise LedgerError("a TODO3 run saves nothing (no save steps, no save directory)")
    if probe_seed is not None:
        raise LedgerError("a TODO3 run does not run the probe, so it takes no probe seed")


def load_all3(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP3}_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("role") == ROLE3:
            out.append(rec)
    return out


def valid3(ledger_dir):
    return [r for r in load_all3(ledger_dir) if not is_invalid(r)]


def invalid_jobs3(ledger_dir):
    return sorted({r["job_id"] for r in load_all3(ledger_dir) if is_invalid(r)}, key=int)


def latest3(ledger_dir, batch=None, steps=None):
    """The latest valid TODO3 ledger (of that B and K if given), or None."""
    recs = [r for r in valid3(ledger_dir)
            if batch is None or (r["batch_tokens"], r["train_steps"]) == (batch, steps)]
    return max(recs, key=lambda r: int(r["job_id"])) if recs else None


def precheck3(ledger_dir, batch, steps, retry_of_job=None):
    """Spec 10-3 sec. 4, before a TODO3 run makes anything: the two codes have the SHA-256 of the first valid TODO3
    ledger (the smallest job id; nothing to compare for the first run), and no valid ledger of the same B and K exists,
    unless this is a retry of that B and K's latest ledger, which is not complete. Returns the lines to print."""
    recs = valid3(ledger_dir)
    code, common = sha256_file(REPO / NEW_CODE), sha256_file(REPO / COMMON)
    lines = []
    if recs:
        first = min(recs, key=lambda r: int(r["job_id"]))
        if (first["code_sha256"], first["common_sha256"]) != (code, common):
            raise LedgerError(f"the code differs from the first valid TODO3 ledger {first['run_id']}: "
                              f"{NEW_CODE} {code} (ledger {first['code_sha256']}), {COMMON} {common} "
                              f"(ledger {first['common_sha256']})")
        lines.append(f"code sha256 {code} {common} = the first valid TODO3 ledger {first['run_id']}")
    else:
        lines.append(f"code sha256 {code} {common}: no valid TODO3 ledger yet, this run's is the reference")
    same = [r for r in recs if (r["batch_tokens"], r["train_steps"]) == (batch, steps)]
    if not retry_of_job:
        if same:
            raise LedgerError(f"valid ledgers of B {batch} K {steps} exist ({', '.join(r['run_id'] for r in same)}); "
                              "a run that did not end is retried with todo3_submit.sh retry <jobid>")
        lines.append(f"no valid ledger of B {batch} K {steps}")
        return lines
    last = max(same, key=lambda r: int(r["job_id"])) if same else None
    if last is None or last["job_id"] != str(retry_of_job):
        raise LedgerError(f"job {retry_of_job} is not the latest valid run of B {batch} K {steps} "
                          f"({last['run_id'] if last else 'there is none'}); nothing to retry")
    if last["status"] == "complete":
        raise LedgerError(f"{last['run_id']} is complete; there is nothing to retry")
    lines.append(f"retry of {last['run_id']} (status {last['status']})")
    return lines


def start_record3(batch, steps, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host,
                  check=CHECK3, mode=MODE3, eval_tokens=None, record_tokens=None, record_enabled=None,
                  retry_of_job=None, ledger_dir=None, gpu_memory_total=None, gpu_driver=None, inductor_cache=None,
                  triton_cache=None, save_steps=None, save_dir=None, probe_seed=None):
    check_settings3(check, mode, batch, steps, eval_tokens, record_tokens, record_enabled, save_steps, save_dir,
                    probe_seed)
    rid = run_id3(batch, steps, job_id)
    if ledger_dir is not None:
        precheck3(ledger_dir, batch, steps, retry_of_job)
    retry_of = None
    if retry_of_job:
        earlier = run_id3(batch, steps, retry_of_job)
        if ledger_dir is not None and (Path(ledger_dir) / f"{earlier}.json").exists():
            retry_of = earlier
    digest = sweep_code_hash()
    manifest_sha = sha256_file(manifest)
    work_dir = Path(work_dir)
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE3, method=METHOD, horizon_ot=f"sweep_K{steps}",
        global_sequences=batch // 1024, tokens_per_update=batch, seed_role="sweep", seed="torch_default",
        model_parameters=MODEL_PARAMETERS, planned_tokens=steps * batch, gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=round(float(run_seconds(batch, steps)) / 3600, 3), hard_gpu_hour_cap=cap_h,
        data_manifest_hash=manifest_sha, optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT, todo="todo3",
        check=check, mode=mode, batch_tokens=batch, batch_multiple=batch_multiple(batch), train_steps=steps,
        eval_tokens=eval_tokens, record_tokens=record_tokens, record_enabled=record_enabled,
        probe_steps=None, probe_stop_step=None,
        code_file=NEW_CODE, code_sha256=sha256_file(REPO / NEW_CODE), common_sha256=sha256_file(REPO / COMMON),
        manifest_sha256=manifest_sha,
        job_id=str(job_id), retry_of=retry_of, retry_of_job=str(retry_of_job) if retry_of_job else None,
        status="running", status_note=None, host=host, hostname=host, cap_h=cap_h,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver,
        software=versions, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
        data_manifest_path=str(manifest), work_dir=str(work_dir), sweep_out=str(work_dir / "sweep"), probe_out=None,
        save_steps=None, save_dir=None, saves=None,
        torchinductor_cache_dir=inductor_cache, triton_cache_dir=triton_cache,
        start_time=now_text(), start_epoch=time.time(), end_time=None, elapsed_s=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, torchrun_exit_code=None,
        stopped_cap=None, final_step=None, final_val_loss=None, final_val_loss_full=None, discarded_tokens=None,
        final_train_time_s=None, n_val_points=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        wandb_run_name=rid, wandb_group=GROUP3, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def summary_values3(rec):
    """final_val_loss_full (every digit; the ledger's final_val_loss is the log's 5) and discarded_tokens, from
    <run dir>/sweep/summary.json; null if it cannot be read."""
    try:
        summary = json.loads((Path(rec["sweep_out"]) / "summary.json").read_text())
    except (OSError, ValueError):
        summary = {}
    rec.update(final_val_loss_full=summary.get("final_val_loss"),
               discarded_tokens=(summary.get("shard_plan") or {}).get("discarded_tokens"))


def finish3(ledger_dir, batch, steps, job_id, torchrun_exit, stopped_cap):
    path = Path(ledger_dir) / f"{run_id3(batch, steps, job_id)}.json"
    return finish_path(path, torchrun_exit, stopped_cap, more=summary_values3)


# ----------------------------------------------------------------------------- TODO8 (spec 10-5)

def tuned():
    """scripts/track3_tuned_hparams.py, imported only by the TODO8 functions, so that the TODO2 and TODO3 commands do
    not need the file."""
    import track3_tuned_hparams
    return track3_tuned_hparams


def run_id8(batch, steps, job):
    rid = f"{GROUP8}_muonw_B{batch}_K{steps}_j{job}"
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def row8(batch):
    table = tuned().TABLE
    if batch not in table:
        raise LedgerError(f"batch tokens {batch!r} are not in {TABLE} ({', '.join(map(str, table))})")
    return table[batch]


def save_steps8(batch, steps):
    """The save steps of a TODO8 run: save_steps(K) if K is the batch's dang_steps (its first run), else None."""
    return tuple(tuned().save_steps(steps)) if steps == row8(batch).dang_steps else None


def save_seconds8(batch, steps):
    return SAVE_SECONDS8 if save_steps8(batch, steps) else 0


def cap_hours8(batch, steps):
    """CAP_H = ceil((1.3 T + 900 + S) / 3600) hours (spec 10-5 sec. 11): T as for TODO3, S for a run that saves."""
    x = (Fraction(13, 10) * run_seconds(batch, steps) + 900 + save_seconds8(batch, steps)) / 3600
    return -(-x.numerator // x.denominator)


def code_files8():
    return {"code_sha256": sha256_file(REPO / TUNED_CODE), "common_sha256": sha256_file(REPO / COMMON),
            "table_sha256": sha256_file(REPO / TABLE)}


def sweep_code_hash8():
    h = hashlib.sha256()
    for rel in (TUNED_CODE, COMMON, TABLE):
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


def check_batch_steps8(batch, steps):
    if not isinstance(batch, int) or isinstance(batch, bool):
        raise LedgerError(f"batch tokens must be an integer, not {batch!r}")
    row8(batch)
    if not isinstance(steps, int) or steps < MIN_K3:
        raise LedgerError(f"train steps must be an integer of at least {MIN_K3}, not {steps!r}")


def check_settings8(check, mode, batch, steps, eval_tokens, record_tokens, record_enabled, save_steps=None,
                    save_dir=None, probe_seed=None):
    if (check, mode) != (CHECK3, MODE3):
        raise LedgerError(f"a TODO8 run is check {CHECK3}, mode {MODE3} (the normal mode), not {check} {mode}")
    check_batch_steps8(batch, steps)
    given = (eval_tokens, record_tokens, record_enabled)
    if given != (EVAL, RECORD, 1):
        raise LedgerError(f"a TODO8 run has eval tokens, record tokens, record enabled {(EVAL, RECORD, 1)}, "
                          f"not {given}")
    want = save_steps8(batch, steps)
    if want is None:
        if save_steps or save_dir:
            raise LedgerError(f"a TODO8 run of K {steps} (not dang_steps {row8(batch).dang_steps}) saves nothing")
    else:
        if tuple(save_steps or ()) != want:
            raise LedgerError(f"the first TODO8 run of B {batch} (K = dang_steps {steps}) saves at {list(want)}, not "
                              f"{list(save_steps or ())}")
        if not save_dir:
            raise LedgerError(f"the first TODO8 run of B {batch} saves, so the save directory is required")
    if probe_seed is not None:
        raise LedgerError("a TODO8 run does not run the probe, so it takes no probe seed")


def check_save_dir8(save_dir, rid):
    """The saves go to $PROJECT/checkpoints/<run_id>/."""
    if save_dir and (Path(save_dir).name != rid or Path(save_dir).parent.name != "checkpoints"):
        raise LedgerError(f"a TODO8 run saves to <$PROJECT>/checkpoints/{rid}, not {save_dir}")


def load_all8(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP8}_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("role") == ROLE8 and rec.get("todo") == "todo8":
            out.append(rec)
    return out


def valid8(ledger_dir):
    return [r for r in load_all8(ledger_dir) if not is_invalid(r)]


def invalid_jobs8(ledger_dir):
    return sorted({r["job_id"] for r in load_all8(ledger_dir) if is_invalid(r)}, key=int)


def latest8(ledger_dir, batch=None, steps=None):
    """The latest valid TODO8 ledger (of that B and K if given), or None."""
    recs = [r for r in valid8(ledger_dir)
            if batch is None or (r["batch_tokens"], r["train_steps"]) == (batch, steps)]
    return max(recs, key=lambda r: int(r["job_id"])) if recs else None


def precheck8(ledger_dir, batch, steps, retry_of_job=None):
    """As precheck3, with the SHA-256 of the three files (the copy, the common part and the table)."""
    recs = valid8(ledger_dir)
    now = code_files8()
    lines = []
    if recs:
        first = min(recs, key=lambda r: int(r["job_id"]))
        then = {k: first.get(k) for k in now}
        if then != now:
            raise LedgerError(f"the code differs from the first valid TODO8 ledger {first['run_id']}: "
                              + ", ".join(f"{k} {now[k]} (ledger {then[k]})" for k in now if now[k] != then[k]))
        lines.append(f"code sha256 {' '.join(now.values())} = the first valid TODO8 ledger {first['run_id']}")
    else:
        lines.append(f"code sha256 {' '.join(now.values())}: no valid TODO8 ledger yet, this run's is the reference")
    same = [r for r in recs if (r["batch_tokens"], r["train_steps"]) == (batch, steps)]
    if not retry_of_job:
        if same:
            raise LedgerError(f"valid ledgers of B {batch} K {steps} exist ({', '.join(r['run_id'] for r in same)}); "
                              "a run that did not end is retried with todo8_submit.sh retry <jobid>")
        lines.append(f"no valid ledger of B {batch} K {steps}")
        return lines
    last = max(same, key=lambda r: int(r["job_id"])) if same else None
    if last is None or last["job_id"] != str(retry_of_job):
        raise LedgerError(f"job {retry_of_job} is not the latest valid run of B {batch} K {steps} "
                          f"({last['run_id'] if last else 'there is none'}); nothing to retry")
    if last["status"] == "complete":
        raise LedgerError(f"{last['run_id']} is complete; there is nothing to retry")
    lines.append(f"retry of {last['run_id']} (status {last['status']})")
    return lines


def start_record8(batch, steps, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host,
                  check=CHECK3, mode=MODE3, eval_tokens=None, record_tokens=None, record_enabled=None,
                  retry_of_job=None, ledger_dir=None, gpu_memory_total=None, gpu_driver=None, inductor_cache=None,
                  triton_cache=None, save_steps=None, save_dir=None, probe_seed=None):
    check_settings8(check, mode, batch, steps, eval_tokens, record_tokens, record_enabled, save_steps, save_dir,
                    probe_seed)
    rid = run_id8(batch, steps, job_id)
    check_save_dir8(save_dir, rid)
    if ledger_dir is not None:
        precheck8(ledger_dir, batch, steps, retry_of_job)
    retry_of = None
    if retry_of_job:
        earlier = run_id8(batch, steps, retry_of_job)
        if ledger_dir is not None and (Path(ledger_dir) / f"{earlier}.json").exists():
            retry_of = earlier
    row = row8(batch)
    saves = save_steps8(batch, steps)
    digest = sweep_code_hash8()
    manifest_sha = sha256_file(manifest)
    work_dir = Path(work_dir)
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE8, method=METHOD8, horizon_ot=f"sweep_K{steps}",
        global_sequences=batch // 1024, tokens_per_update=batch, seed_role="sweep", seed="torch_default",
        model_parameters=MODEL_PARAMETERS, planned_tokens=steps * batch, gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=round(float(run_seconds(batch, steps) + save_seconds8(batch, steps)) / 3600, 3),
        hard_gpu_hour_cap=cap_h,
        data_manifest_hash=manifest_sha, optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT, todo="todo8",
        check=check, mode=mode, batch_tokens=batch, batch_multiple=batch_multiple(batch), train_steps=steps,
        eval_tokens=eval_tokens, record_tokens=record_tokens, record_enabled=record_enabled,
        probe_steps=None, probe_stop_step=None,
        code_file=TUNED_CODE, **code_files8(), table_file=TABLE, manifest_sha256=manifest_sha,
        dang_steps=row.dang_steps, dang_val_loss=row.dang_val_loss, is_round1=steps == row.dang_steps,
        hparams=None, hparams_match=None,
        job_id=str(job_id), retry_of=retry_of, retry_of_job=str(retry_of_job) if retry_of_job else None,
        status="running", status_note=None, host=host, hostname=host, cap_h=cap_h,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver,
        software=versions, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
        data_manifest_path=str(manifest), work_dir=str(work_dir), sweep_out=str(work_dir / "sweep"), probe_out=None,
        save_steps=list(saves) if saves else None, save_dir=str(save_dir) if saves else None, saves=None,
        torchinductor_cache_dir=inductor_cache, triton_cache_dir=triton_cache,
        start_time=now_text(), start_epoch=time.time(), end_time=None, elapsed_s=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, torchrun_exit_code=None,
        stopped_cap=None, final_step=None, final_val_loss=None, final_val_loss_full=None, discarded_tokens=None,
        final_train_time_s=None, n_val_points=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        wandb_run_name=rid, wandb_group=GROUP8, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def summary_values8(rec):
    """summary_values3, and hparams.json: its content into hparams, hparams_match (null if it cannot be read)."""
    summary_values3(rec)
    import track3_sweep_check
    try:
        used = json.loads((Path(rec["sweep_out"]) / "hparams.json").read_text())
    except (OSError, ValueError):
        rec.update(hparams=None, hparams_match=None)
        return
    rec.update(hparams=used, hparams_match=not track3_sweep_check.hparams_mismatches(used, rec["batch_tokens"]))


def finish8(ledger_dir, batch, steps, job_id, torchrun_exit, stopped_cap):
    path = Path(ledger_dir) / f"{run_id8(batch, steps, job_id)}.json"
    return finish_path(path, torchrun_exit, stopped_cap, more=summary_values8)


# Spec 10-5 revision 2: the fields recheck8 may change, whose values before are kept in corrections
RECHECK_FIELDS = ("status", "status_note", "final_step", "final_val_loss", "final_train_time_s", "n_val_points",
                  "code_in_log_matches", "trials_in_log", "track3_log_path", "track3_log_sha256",
                  "final_val_loss_full", "discarded_tokens", "hparams_match")
RECHECK_NOTE = "the log cannot be read:"


def repo_head():
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise LedgerError(f"the commit of {REPO} cannot be read ({e}); nothing is written") from None
    if not re.fullmatch(r"[0-9a-f]{40}", out):
        raise LedgerError(f"git rev-parse HEAD gave {out!r}; nothing is written")
    return out


def recheck8(ledger_dir, job, reason, dry_run=False):
    """Judge the TODO8 run of the job again from its log (spec 10-5 revision 2); returns (path, before, after,
    W&B warnings). LedgerError, with nothing written, if the ledger is not one this is for."""
    job = str(job)
    if not re.fullmatch(r"[0-9]+", job):
        raise LedgerError(f"--job must be a job id, not {job!r}")
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the ledger is judged again")
    found = [(p, read_ledger(p)) for p in sorted(Path(ledger_dir).glob(f"{GROUP8}_*.json"))]
    found = [(p, r) for p, r in found if r.get("job_id") == job]
    if len(found) != 1:
        raise LedgerError(f"{len(found)} TODO8 ledgers of job {job} in {ledger_dir} (1 expected); nothing is written")
    path, rec = found[0]
    why = [text for text, bad in (
        (f"role {rec.get('role')!r}, not {ROLE8}", rec.get("role") != ROLE8),
        (f"wandb_group {rec.get('wandb_group')!r}, not {GROUP8}", rec.get("wandb_group") != GROUP8),
        (f"status {rec.get('status')!r}, not failed", rec.get("status") != "failed"),
        (f"status_note {rec.get('status_note')!r} does not start with {RECHECK_NOTE!r}",
         not str(rec.get("status_note") or "").startswith(RECHECK_NOTE)),
        (f"torchrun_exit_code {rec.get('torchrun_exit_code')!r}, not 0", rec.get("torchrun_exit_code") != 0),
        ("stopped by the time limit", bool(rec.get("stopped_cap"))),
        (f"corrections has an entry with the reason {reason!r} already",
         any(c.get("reason") == reason for c in rec.get("corrections") or [])),
    ) if bad]
    if why:
        raise LedgerError(f"{rec.get('run_id')} is not judged again: {'; '.join(why)}; nothing is written")
    before = {k: rec.get(k) for k in RECHECK_FIELDS}
    logs, trial, note, matches, n_trials = read_log(Path(rec["work_dir"]), rec["code_file"])
    if note is not None:
        status = "failed"
    else:
        status, note = trial_status(trial, rec["train_steps"], rec["stopped_cap"])
    if trial is not None and trial.points:
        last = trial.last()
        rec.update(final_step=last.step, final_val_loss=last.val_loss, final_train_time_s=last.train_time,
                   n_val_points=len(trial.points))
    if len(logs) == 1:
        rec.update(track3_log_path=str(logs[0]), track3_log_sha256=sha256_file(logs[0]))
    rec.update(status=status, status_note=note, code_in_log_matches=matches, trials_in_log=n_trials)
    summary_values8(rec)
    after = {k: rec.get(k) for k in RECHECK_FIELDS}
    if dry_run:
        return path, before, after, []
    rec["corrections"] = list(rec.get("corrections") or []) + [
        dict(time=now_text(), commit=repo_head(), reason=reason, before=before, after=after)]
    check_required(rec)
    write_ledger(path, rec)
    return path, before, after, add_wandb_tag([rec["run_id"]], tag=CORRECTED_TAG)


def optional_int(text):
    return None if text in (None, "") else int(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--todo", choices=("todo2", "todo3", "todo8"), default="todo2")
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
    la.add_argument("--todo", choices=("todo2", "todo3", "todo8"), default="todo2")
    la.add_argument("--stage")
    la.add_argument("--batch-tokens", type=int)
    la.add_argument("--train-steps", type=int)
    la.add_argument("--ledger-dir", required=True)
    pc = sub.add_parser("precheck")
    pc.add_argument("--todo", choices=("todo3", "todo8"), default="todo3")
    pc.add_argument("--batch-tokens", required=True, type=int)
    pc.add_argument("--train-steps", required=True, type=int)
    pc.add_argument("--retry-of-job", default="")
    pc.add_argument("--ledger-dir", required=True)
    ch = sub.add_parser("cap-h")
    ch.add_argument("--todo", choices=("todo3", "todo8"), default="todo3")
    ch.add_argument("--batch-tokens", required=True, type=int)
    ch.add_argument("--train-steps", required=True, type=int)
    ss = sub.add_parser("save-steps")
    ss.add_argument("--batch-tokens", required=True, type=int)
    ss.add_argument("--train-steps", required=True, type=int)
    inv = sub.add_parser("invalidate")
    inv.add_argument("--job", required=True)
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    rc = sub.add_parser("recheck8")
    rc.add_argument("--job", required=True)
    rc.add_argument("--reason", required=True)
    rc.add_argument("--ledger-dir", required=True)
    rc.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "latest":
        if args.todo == "todo2" and (args.stage is None or args.batch_tokens is not None or args.train_steps is not None):
            ap.error("latest --todo todo2 takes --stage (and no --batch-tokens, --train-steps)")
        if args.todo != "todo2" and (args.stage is not None
                                     or (args.batch_tokens is None) != (args.train_steps is None)):
            ap.error(f"latest --todo {args.todo} takes no --stage, and --batch-tokens and --train-steps together or "
                     "neither")
    try:
        if args.cmd == "start":
            kw = dict(eval_tokens=optional_int(args.eval_tokens), record_tokens=optional_int(args.record_tokens),
                      record_enabled=optional_int(args.record_enabled), retry_of_job=args.retry_of_job or None,
                      ledger_dir=args.ledger_dir, gpu_memory_total=args.gpu_memory or None,
                      gpu_driver=args.gpu_driver or None, inductor_cache=args.inductor_cache_dir or None,
                      triton_cache=args.triton_cache_dir or None,
                      save_steps=tuple(int(x) for x in args.save_steps.split(",")) if args.save_steps else None,
                      save_dir=args.save_dir or None, probe_seed=optional_int(args.probe_seed))
            common = (args.job_id, args.commit, args.gpu_model, args.cap_h, args.manifest,
                      parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host)
            if args.todo == "todo3":
                rec = start_record3(args.batch_tokens, args.train_steps, *common, check=args.check, mode=args.mode,
                                    **kw)
            elif args.todo == "todo8":
                rec = start_record8(args.batch_tokens, args.train_steps, *common, check=args.check, mode=args.mode,
                                    **kw)
            else:
                rec = start_record(args.check, args.mode, args.batch_tokens, args.train_steps, *common, **kw)
            print(f"ledger {start(args.ledger_dir, rec)}")
        elif args.cmd == "finish":
            if args.todo in ("todo3", "todo8"):
                if (args.check, args.mode) != (CHECK3, MODE3):
                    raise LedgerError(f"a {args.todo.upper()} run is check {CHECK3}, mode {MODE3}, not {args.check} "
                                      f"{args.mode}")
                rid, status = (finish3 if args.todo == "todo3" else finish8)(
                    args.ledger_dir, args.batch_tokens, args.train_steps, args.job_id, args.torchrun_exit,
                    args.stopped_cap)
            else:
                rid, status = finish(args.ledger_dir, args.check, args.mode, args.batch_tokens, args.train_steps,
                                     args.job_id, args.torchrun_exit, args.stopped_cap)
            print(f"run {rid} {status}")
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.job, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
        elif args.cmd == "recheck8":
            path, before, after, warnings = recheck8(args.ledger_dir, args.job, args.reason, args.dry_run)
            print(f"{'DRY_RUN: ' if args.dry_run else ''}{path}")
            for k in RECHECK_FIELDS:
                mark = "  " if before[k] == after[k] else "* "
                print(f"{mark}{k}: {before[k]!r} -> {after[k]!r}")
            print("DRY_RUN: nothing was written" if args.dry_run
                  else f"written: the values before are in corrections; W&B tag {CORRECTED_TAG}")
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
        elif args.cmd == "precheck":
            pre = precheck3 if args.todo == "todo3" else precheck8
            for line in pre(args.ledger_dir, args.batch_tokens, args.train_steps, args.retry_of_job or None):
                print(line)
        elif args.cmd == "cap-h":
            if args.todo == "todo3":
                check_settings3(CHECK3, MODE3, args.batch_tokens, args.train_steps, EVAL, RECORD, 1)
                print(cap_hours(args.batch_tokens, args.train_steps))
            else:
                check_batch_steps8(args.batch_tokens, args.train_steps)
                print(cap_hours8(args.batch_tokens, args.train_steps))
        elif args.cmd == "save-steps":
            check_batch_steps8(args.batch_tokens, args.train_steps)
            print(",".join(map(str, save_steps8(args.batch_tokens, args.train_steps) or ())))
        elif args.todo in ("todo3", "todo8"):
            last, invalid = (latest3, invalid_jobs3) if args.todo == "todo3" else (latest8, invalid_jobs8)
            rec = last(args.ledger_dir, args.batch_tokens, args.train_steps)
            if rec is None:
                ignored = invalid(args.ledger_dir)
                which = "" if args.batch_tokens is None else f" of B {args.batch_tokens} K {args.train_steps}"
                print(f"no valid {args.todo.upper()} ledger{which} in {args.ledger_dir}"
                      + (f" (invalid jobs ignored: {', '.join(ignored)})" if ignored else ""))
                return 2
            print(f"{rec['job_id']} {rec['run_id']} {rec['status']}")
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
