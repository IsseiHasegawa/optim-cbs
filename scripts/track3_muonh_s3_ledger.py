"""Ledger records of exp03 stream M stage 3 (spec 11-4a sec. 7 and 10 K, todo/todo9.md stage 3): role check, for
the check job exp03-todo9-s3-check; spec 11-4c sec. 4 adds the roles of the stage-3 runs on Anvil (their routes start
with run-, below the check job's). Standard library only, so that the login node can read them too (track3_muonh_s3 is
imported for its settings and OPEN_KEYS_S3; its torch parts are not loaded).

One ledger per sub-run that trains (decision 113: fused_beta has none; its result is <job dir>/s3_fused.json and goes
into the check's verdict), $PROJECT/ledger/runs/<run_id>.json, run_id exp03-step5-muonh-s3_check_<sub-run>_j<jobid>.
Every sub-run runs in the job directory $PROJECT/runs/exp03/exp03-todo9-s3-check_j<jobid>/ (its data/fineweb10B link;
the Track 3 logs in its logs/): a save's data_position and a probe row's block hold the absolute path of the shards,
which sec. 7.2 (i) 1 and 3 compare. Each sub-run has its own directory <job dir>/<sub-run>/ with sweep/ (SWEEP_OUT),
ckpt/ (the saves), console.txt, stderr.txt, gpu_memory.csv, gpu_clock.csv, the caches and closed.tgz.
    sub-runs   the training sub-runs in the order of sec. 7.1: <name> <code> <det|prod> per line
    run-id     --sub-run <name> --job-id <job>
    job-name   exp03-todo9-s3-check
    cap-h      ceil((1.3 x 9,660 + 900) / 3,600) = 4 (sec. 7.1, the formula of spec 11-2 sec. 6)
    check-plan --out <json>: the made-up plan of sec. 7.1 (theta 0.01, t0 -0.1 and 0.35, open: no estimate)
    env        --sub-run <name>: the sub-run's settings as K=V lines, paths apart (start checks the same)
    precheck   no running check ledger (a check job in the queue or one to finish with --stopped)
    start      --sub-run <name> ... --env K=V ...: the protocol 13.2 fields; refused if a setting is not sec. 7.1's
    finish     --run-id <id> --torchrun-exit <code> [--stopped-cap] [--stopped] | --not-started: complete, failed or
               stopped from summary.json (the stage-3 copy's eval lines are not #37's, so not from the Track 3 log),
               the open fields (OPEN_KEYS_S3) of hparams.json, summary.json, s3_summary.json and det_run_meta.json
    record     --run-id <id> [--check-exit ...] [--check-path ...] [--tree-clean-at-end ...]: each written once
    close      --run-id <id>: <sub-run dir>/closed.tgz of the closed files of SWEEP_OUT and its SHA-256
    upload     --run-id <id>: W&B, the OPEN_KEYS_S3 fields and the status only (sec. 10 K)
    status     run_id, status, job, sub-run, the exit codes and elapsed of each check ledger
Spec 11-4c sec. 4: the runs adapt_up, adapt_s1, simple, rep_up, nocal_up, nocal_s1 (the stage-3 copy) and fixed
(stage 2's copy), one ledger per run, run_id exp03-step5-muonh-s3_<label>_j<jobid> with the label
<role>_mu<level>_T<tokens> or fixed_mu<level>_B<batch tokens>_K<steps>; a job runs the runs of its job file
($PROJECT/runs/exp03/s3_jobs/<NN>.json, written by the submit) in the job directory <job name>_j<jobid>/, each in
<job dir>/<label>/.
    job-check  --job-file --sha256 [--cap-h]: the job file's SHA-256, fields and types (sec. 7 item 8), the code's
               SHA-256 against it; prints CAP_H and one line per run: index, label, role, cap in seconds, copy
    run-env    --job-file --index --run-dir: a run's settings (sec. 3) and paths as K=V lines
    run-rid    --label --job-id: a run's run_id (run-id is the check job's)
    run-start  ...: the fields of sec. 4; refused unless the settings are sec. 3's and the job file's, the plan is
               s3_plan_v<k>.json of the job file's k and 600 (adapt_*, rep_up, simple) or s3_nocal_plan.json holding
               sec. 2's value (nocal_*), and no ledger of the same label is running
    run-finish --run-id <id> --torchrun-exit <code> [--stopped-cap] [--stopped] | --not-started: the copy's runs from
               summary.json (complete: finished, last_eval_tokens = T), fixed from the Track 3 log as stage 2's
    run-record --run-id <id> [--check-exit ...] [--blind-path ...] [--tree-clean-at-end ...]
               [--calibration-run <recheck_open.json>]: each written once; --invalid "<reason>" (alone; --run-rid is
               another name of --run-id): a complete run that is no point is marked invalid (revision 1 item 2)
    run-close  --run-id <id>: <run dir>/closed.tgz and its SHA-256
    run-upload --run-id <id>: W&B, a run of the stage-3 copy only (the OPEN_KEYS_S3 fields and the status); fixed runs
               go through scripts/upload_track3_muonh_wandb.py as stage 2's
    run-status run_id, status, job, role, level, T (or B and K), final val loss, elapsed, calibration_run
No ledger field holds theta, an estimate, a squared gradient norm, the plan's SHA-256 or the text of a reason: every
write refuses a key of track3_muonh_ledger.CLOSED_KEYS at any depth.
"""
import argparse
import hashlib
import json
import math
import re
import stat
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_log as T3LOG  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, gpu_memory, now_text, parse_versions, read_ledger, sha256_file, trial_status,
)

REPO = SL.REPO
EXPERIMENT, TODO, STAGE = "exp03", "todo9", "s3"
GROUP = "exp03-step5-muonh-s3"
ROLES = ("check",)
JOB_NAME = "exp03-todo9-s3-check"
JOB_PREFIX = "exp03-todo9-s3-"
COPY_S2, COPY_S3 = ML.COPY, "scripts/track3_sweep37_adapt.py"
CHECK_TOOL = "scripts/track3_muonh_s3_check.py"
# Sec. 7: the code the check job runs, recorded in every ledger (code_sha256)
CODE_FILES_S3 = (COPY_S3, "scripts/track3_muonh_s3.py", "scripts/track3_muonh_composite.py", CHECK_TOOL, COPY_S2,
                 "scripts/track3_sweep_common.py", ML.TABLE_FILE, ML.CBS_FILE, "scripts/track3_cbs_probe.py",
                 "scripts/track3_cbs_estimators.py", ML.ORIG)
RECORDED_FILES_S3 = ("scripts/track3_muonh_s3_ledger.py", "experiments/exp03_track3_baseline/todo9_s3_check.sbatch",
                     "experiments/exp03_track3_baseline/todo9_s3_check_submit.sh")
RUN_ID = re.compile(rf"^{GROUP}_check_(?P<sub>[a-z0-9_]+)_j(?P<job>[0-9]+)$")
CUBLAS = ":4096:8"
DET_SEED = 1  # track3_muonh_s3_check.DET_SEED, decision 112 (that module is not imported: its tools need torch)
PATH_KEYS = ("SWEEP_OUT", "SWEEP_SAVE_DIR", "MUONH_S3_PLAN", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
# Sec. 7.1: theta 0.01 does not depend on an estimate (sec. 10 J), so this plan is open
CHECK_PLAN = {"theta": "0.01", "t0_neg": "-0.1", "t0_stop": "0.35"}
FORCED_JUMP = "0:131072,131072000:262144,141557760:524288,162529280:1048576,204472320:2097152"
FORCED_ONE = "0:131072,131072000:2097152"
_BASE = {"MUONH_S3_LEVEL": "0950", "MUONH_S3_MULT": "1000", "SWEEP_RECORD": "1"}
_DET_S2 = {"MUONH_SETTING": "dang", "SWEEP_TRAIN_STEPS": "300", "SWEEP_RECORD": "1"}


def _forced(points, normalize):
    return {**_BASE, "MUONH_S3_MODE": "forced", "MUONH_S3_FORCED": points, "MUONH_S3_NORMALIZE": normalize,
            "MUONH_S3_TRACE": "1"}


# Sec. 7.1 in its order: code, deterministic (det-run) or not, the minutes of the table [guessed], the settings
SUB_RUNS = {
    "det_s2": dict(code=COPY_S2, det=True, minutes=15, env={
        **_DET_S2, "SWEEP_BATCH_TOKENS": "524288", "MUONH_PROBE": "grid", "SWEEP_SAVE_STEPS": "250"}),
    "det_s3": dict(code=COPY_S3, det=True, minutes=15, env={
        **_BASE, "MUONH_S3_MODE": "fixed", "MUONH_S3_B": "524288", "MUONH_S3_TOKENS": "157286400",
        "MUONH_S3_PROBE": "on", "SWEEP_SAVE_STEPS": "250"}),
    "det_q_s2": dict(code=COPY_S2, det=True, minutes=8, env={
        **_DET_S2, "SWEEP_BATCH_TOKENS": "131072", "SWEEP_SAVE_STEPS": "1,250"}),
    "det_q_s3": dict(code=COPY_S3, det=True, minutes=8, env={
        **_BASE, "MUONH_S3_MODE": "fixed", "MUONH_S3_B": "131072", "MUONH_S3_TOKENS": "39321600",
        "MUONH_S3_PROBE": "off", "SWEEP_SAVE_STEPS": "1,250"}),
    "jump_on": dict(code=COPY_S3, det=False, minutes=13, env={
        **_forced(FORCED_JUMP, "on"), "MUONH_S3_TOKENS": "288358400"}),
    "jump_off": dict(code=COPY_S3, det=False, minutes=13, env={
        **_forced(FORCED_JUMP, "off"), "MUONH_S3_TOKENS": "288358400"}),
    "one_on": dict(code=COPY_S3, det=False, minutes=10, env={
        **_forced(FORCED_ONE, "on"), "MUONH_S3_TOKENS": "209715200"}),
    "one_off": dict(code=COPY_S3, det=False, minutes=10, env={
        **_forced(FORCED_ONE, "off"), "MUONH_S3_TOKENS": "209715200"}),
    "simple_neg": dict(code=COPY_S3, det=False, minutes=8, plan=True, env={
        **_BASE, "MUONH_S3_MODE": "simple", "MUONH_S3_TOKENS": "131072000", "MUONH_S3_PLAN_KEY": "t0_neg"}),
    "simple_stop": dict(code=COPY_S3, det=False, minutes=8, plan=True, env={
        **_BASE, "MUONH_S3_MODE": "simple", "MUONH_S3_TOKENS": "131072000", "MUONH_S3_PLAN_KEY": "t0_stop"}),
    "alg1_up": dict(code=COPY_S3, det=False, minutes=17, plan=True, env={
        **_BASE, "MUONH_S3_MODE": "adapt", "MUONH_S3_ESTIMATOR": "muonh_up", "MUONH_S3_TOKENS": "393216000",
        "MUONH_S3_PLAN_KEY": "theta", "MUONH_S3_PROBE": "on"}),
    "alg1_s1": dict(code=COPY_S3, det=False, minutes=17, plan=True, env={
        **_BASE, "MUONH_S3_MODE": "adapt", "MUONH_S3_ESTIMATOR": "s1_d0", "MUONH_S3_TOKENS": "393216000",
        "MUONH_S3_PLAN_KEY": "theta", "MUONH_S3_PROBE": "on"}),
}
T_JOB_S = 9660  # sec. 7.1: about 161 minutes [guessed]
STAGE_LIMIT_SU = 200  # decision 99
SAVE_BYTES = 1_500_000_000  # decision 16-6: 1.5 GB per save
RESULT_FIELDS = ("check_exit", "check_path", "tree_clean_at_end")
NOT_STARTED = ("USR1 (300 s before the time limit) came after the ledger's start and before the copy was started; the "
               "copy was not run (as spec 11-3b sec. 8)")


# ----------------------------------------------------------------------------- names, caps, settings

def check_sub(sub):
    if sub not in SUB_RUNS:
        raise LedgerError(f"unknown sub-run {sub!r} (only {', '.join(SUB_RUNS)})")


def run_id(sub, job):
    check_sub(sub)
    job = str(job)
    if not re.fullmatch(r"[0-9]+|<jobid>", job):
        raise LedgerError(f"the job id must be digits, not {job!r}")
    rid = f"{GROUP}_check_{sub}_j{job}"
    if len(rid) > ML.MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {ML.MAX_ID}")
    return rid


def cap_hours():
    x = (Fraction(13, 10) * T_JOB_S + 900) / 3600
    return -(-x.numerator // x.denominator)


def tokens_of(sub):
    """(T, the batch at step 0) of a sub-run."""
    env = SUB_RUNS[sub]["env"]
    if "SWEEP_BATCH_TOKENS" in env:
        B = int(env["SWEEP_BATCH_TOKENS"])
        return int(env["SWEEP_TRAIN_STEPS"]) * B, B
    if env["MUONH_S3_MODE"] == "fixed":
        return int(env["MUONH_S3_TOKENS"]), int(env["MUONH_S3_B"])
    if env["MUONH_S3_MODE"] == "forced":
        return int(env["MUONH_S3_TOKENS"]), int(env["MUONH_S3_FORCED"].split(",")[0].split(":")[1])
    if env["MUONH_S3_MODE"] == "simple":
        T = int(env["MUONH_S3_TOKENS"])
        n, _ = S3.simple_next(0, T, (0, False), S3.simple_schedule(CHECK_PLAN[env["MUONH_S3_PLAN_KEY"]], T))
        return T, S3.B_MIN * 2 ** n
    return int(env["MUONH_S3_TOKENS"]), S3.B_MIN


def check_env(sub, env, sub_dir, work_dir, plan=None):
    """The settings the job exports must be the sub-run's of sec. 7.1; the paths those of the job directory."""
    settings = {k: v for k, v in env.items() if k not in PATH_KEYS}
    want = SUB_RUNS[sub]["env"]
    if settings != want:
        raise LedgerError(f"{sub} runs with {want}, not {settings}")
    sub_dir = Path(sub_dir)
    expect = {"SWEEP_OUT": str(sub_dir / "sweep"), "TORCHINDUCTOR_CACHE_DIR": str(sub_dir / "inductor_cache"),
              "TRITON_CACHE_DIR": str(sub_dir / "triton_cache"),
              "SWEEP_SAVE_DIR": str(sub_dir / "ckpt") if "SWEEP_SAVE_STEPS" in want else None,
              "MUONH_S3_PLAN": str(Path(work_dir) / "check_plan.json") if SUB_RUNS[sub].get("plan") else None}
    for k, v in expect.items():
        if env.get(k) != v:
            raise LedgerError(f"{sub}: {k} is {env.get(k)!r}, {v!r} expected")
    if SUB_RUNS[sub].get("plan"):
        try:
            got = json.loads(Path(env["MUONH_S3_PLAN"]).read_text())
        except (OSError, ValueError) as e:
            raise LedgerError(f"{sub}: the check plan cannot be read ({type(e).__name__})") from None
        if got != CHECK_PLAN:
            raise LedgerError(f"{sub}: the check plan is not sec. 7.1's made-up plan")


def code_files():
    return {rel: sha256_file(REPO / rel) for rel in CODE_FILES_S3}


def recorded_files():
    return {rel: sha256_file(REPO / rel) for rel in RECORDED_FILES_S3}


def code_digest():
    h = hashlib.sha256()
    for rel in CODE_FILES_S3:
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- reading the ledgers

def ledger_path(ledger_dir, rid):
    if not RUN_ID.match(rid) or RUN_ID.match(rid)["sub"] not in SUB_RUNS:
        raise LedgerError(f"{rid} is not a stage-3 check run_id")
    return Path(ledger_dir) / f"{rid}.json"


def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_ledger(path)
        if (rec.get("experiment"), rec.get("todo"), rec.get("stage")) == (EXPERIMENT, TODO, STAGE) and \
                rec.get("role_name") in ROLES:
            out.append(rec)
    return out


def precheck(ledger_dir):
    recs = [r for r in load_all(ledger_dir) if not SL.is_invalid(r)]
    running = [r["run_id"] for r in recs if r["status"] == "running"]
    if running:
        raise LedgerError(f"check ledgers are running: {running} (a job in the queue, or one to finish with --stopped)")
    jobs = sorted({r["job_id"] for r in recs}, key=int)
    return [f"no running check ledger; check jobs so far: {', '.join(jobs) or 'none'}"]


# ----------------------------------------------------------------------------- start

def start_record(ledger_dir, sub, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, sub_dir, host,
                 env=None, gpu_clock_query=None, gpu_tried=None, gpu_memory_total=None, gpu_driver=None,
                 cublas=None, inductor_cache=None, triton_cache=None):
    """The ledger of one sub-run at its start; LedgerError, nothing written, if a setting or a check fails."""
    check_sub(sub)
    if cap_h != cap_hours():
        raise LedgerError(f"the time limit of the check job is {cap_hours()} h (sec. 7.1), not {cap_h}")
    rid = run_id(sub, job_id)
    sub_dir = Path(sub_dir)
    work_dir = sub_dir.parent
    if sub_dir.name != sub or work_dir.name != f"{JOB_NAME}_j{job_id}":
        raise LedgerError(f"the sub-run directory is <runs>/{JOB_NAME}_j{job_id}/{sub}, not {sub_dir}")
    env = dict(env or {})
    check_env(sub, env, sub_dir, work_dir)
    spec = SUB_RUNS[sub]
    want_cublas = CUBLAS if spec["det"] else None
    if cublas != want_cublas:
        raise LedgerError(f"{sub}: CUBLAS_WORKSPACE_CONFIG is {cublas!r}, {want_cublas!r} expected")
    lines = precheck(ledger_dir) if sub == next(iter(SUB_RUNS)) else []
    T, B = tokens_of(sub)
    digest = code_digest()
    manifest_sha = sha256_file(manifest)
    s3 = spec["code"] == COPY_S3
    rec = dict(
        run_id=rid, protocol_revision=commit, role="step5_muonh_s3_check", method="muonh_s3", horizon_ot=f"s3_T{T}",
        global_sequences=B // 1024, tokens_per_update=B, seed_role="verify",
        seed=f"det-run:{DET_SEED}" if spec["det"] else "torch_default", model_parameters=ML.MODEL_PARAMETERS,
        planned_tokens=T, gpu_model=gpu_model, gpu_count=1, estimated_gpu_hours=round(spec["minutes"] / 60, 3),
        hard_gpu_hour_cap=cap_h, data_manifest_hash=manifest_sha, optimizer_config_hash=digest,
        lr_schedule_hash=digest, experiment=EXPERIMENT, todo=TODO, stage=STAGE, wandb_group=GROUP, role_name="check",
        sub_run=sub, mode="det" if spec["det"] else "prod", job_name=JOB_NAME, level="0950", lr_mult="1000",
        code_file=spec["code"], launcher=f"{CHECK_TOOL} det-run" if spec["det"] else None, env=env,
        cublas_workspace_config=cublas, tokens=T, batch_tokens_start=B,
        save_steps=[int(x) for x in env["SWEEP_SAVE_STEPS"].split(",")] if "SWEEP_SAVE_STEPS" in env else None,
        save_dir=env.get("SWEEP_SAVE_DIR"), saves=None, plan_path=env.get("MUONH_S3_PLAN"),
        plan_key=env.get("MUONH_S3_PLAN_KEY"), code_sha256=code_files(), recorded_sha256=recorded_files(),
        manifest_sha256=manifest_sha, data_manifest_path=str(manifest),
        reserved_shards=ML.reserved_shards(work_dir / "data" / "fineweb10B"), job_id=str(job_id),
        precheck_lines=lines, status="running", status_note=None, status_detail=None, diverged=None, host=host,
        hostname=host, cap_h=cap_h, gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver,
        gpu_clock_query=gpu_clock_query, gpu_tried=list(gpu_tried or []), software=versions,
        pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze), work_dir=str(sub_dir),
        job_dir=str(work_dir), sweep_out=str(sub_dir / "sweep"), console_path=str(sub_dir / "console.txt"),
        stderr_path=str(sub_dir / "stderr.txt"), torchinductor_cache_dir=inductor_cache,
        triton_cache_dir=triton_cache, start_time=now_text(), start_epoch=time.time(), end_time=None,
        elapsed_s=None, track3_log_path=None, track3_log_sha256=None, torchrun_exit_code=None, stopped_cap=None,
        stopped_by_hand=None, final_val_loss=None, consumed_tokens=None, open_fields=None, stage3_copy=s3,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        **{k: None for k in RESULT_FIELDS}, closed_sha256=None, closed_path=None, closed_members=None,
        wandb_run_name=rid, wandb_status="not_attempted", wandb_url=None)
    check_required(rec)
    return rec


def start(ledger_dir, rec):
    ledger_path(ledger_dir, rec["run_id"])
    return ML.start(ledger_dir, rec)


# ----------------------------------------------------------------------------- finish

def open_files(rec):
    """{file: its fields that OPEN_KEYS_S3 lets through} of the open files of SWEEP_OUT."""
    out = {}
    for name in ("hparams.json", "summary.json", S3.SUMMARY_FILE, "det_run_meta.json"):
        data = ML.read_json(Path(rec["sweep_out"]) / name)
        if isinstance(data, dict):
            out[name] = S3.open_fields(data)
    return out


def run_status(rec, opened, torchrun_exit):
    """(status, note, diverged): complete when summary.json says finished with every token of T and every val loss
    finite, and torchrun ended with 0."""
    summary = opened.get("summary.json") or {}
    if summary.get("val_loss_all_finite") is False:
        return "failed", "a val loss is NaN or Inf", True
    if rec["stage3_copy"]:
        done = summary.get("tokens") == rec["tokens"]
    else:
        done = summary.get("final_val_loss") is not None
    if summary.get("finished") is True and done and torchrun_exit == 0:
        return "complete", None, False
    return "failed", f"summary.json finished {summary.get('finished')}, torchrun exit {torchrun_exit}", False


def track3_log(rec):
    """The Track 3 log of the sub-run: the first line of its console is the log's path (the copy prints it first),
    relative to the job directory."""
    try:
        first = Path(rec["console_path"]).read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    path = Path(rec["job_dir"]) / first
    return path if re.fullmatch(r"logs/[0-9a-f-]+\.txt", first) and path.is_file() else None


def finish(ledger_dir, rid, torchrun_exit=None, stopped_cap=False, by_hand=False, not_started=False):
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rid} has status {rec['status']}, not running; it is not changed")
    if not_started:
        if torchrun_exit is not None or stopped_cap or by_hand:
            raise LedgerError("--not-started takes no --torchrun-exit, --stopped-cap or --stopped")
        if Path(rec["console_path"]).exists():
            raise LedgerError(f"{rid}: {rec['console_path']} exists, so the copy was started; finish it with "
                              "--torchrun-exit")
    elif torchrun_exit is None and not by_hand:
        raise LedgerError("--torchrun-exit is required (it may be left out only with --stopped or --not-started)")
    opened = open_files(rec)
    if not_started:
        status, note, diverged, detail = "stopped", NOT_STARTED, False, "not_started"
    else:
        status, note, diverged = run_status(rec, opened, torchrun_exit)
        detail = "diverged" if diverged else status
        if status != "complete" and (stopped_cap or by_hand):
            status, note = "stopped", ML.BY_HAND if by_hand else "stopped by the time limit"
    log = track3_log(rec)
    summary = opened.get("summary.json") or {}
    if rec["stage3_copy"]:
        consumed = summary.get("tokens")
    else:  # stage 2's copy reads K batches of B when it is complete
        consumed = rec["tokens"] if status == "complete" else None
    mem_max, mem_samples, mem_note = gpu_memory(Path(rec["work_dir"]))
    rec.update(status=status, status_note=note, status_detail=detail, diverged=diverged, end_time=now_text(),
               elapsed_s=time.time() - rec["start_epoch"], torchrun_exit_code=torchrun_exit,
               stopped_cap=bool(stopped_cap), stopped_by_hand=bool(by_hand), open_fields=opened,
               final_val_loss=summary.get("final_val_loss"), consumed_tokens=consumed,
               track3_log_path=str(log) if log else None, track3_log_sha256=sha256_file(log) if log else None,
               saves=SL.save_lines(rec) if rec.get("save_steps") else None, gpu_memory_used_max_mib=mem_max,
               gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
    bad = ML.closed_keys(rec)
    if bad:
        raise LedgerError(f"{rid}: closed fields {bad}; nothing is written")
    check_required(rec)
    ML.write(path, rec)
    return rid, status


# ----------------------------------------------------------------------------- after finish

def record(ledger_dir, rid, **fields):
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    given = {k: v for k, v in fields.items() if v is not None}
    unknown = sorted(set(given) - set(RESULT_FIELDS))
    if unknown:
        raise LedgerError(f"record takes {RESULT_FIELDS}, not {unknown}")
    done = sorted(k for k in given if rec.get(k) is not None)
    if done:
        raise LedgerError(f"{rid}: {done} are written already; nothing is changed")
    rec.update(given)
    ML.write(path, rec)
    return {k: rec[k] for k in given}


def close(ledger_dir, rid):
    """<sub-run dir>/closed.tgz of the closed files of SWEEP_OUT (the files are kept) and its SHA-256."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    if rec.get("closed_sha256"):
        raise LedgerError(f"{rid} is closed already ({rec['closed_path']})")
    sweep = Path(rec["sweep_out"])
    names = S3.CLOSED_FILES_S3 + ML.CLOSED_FILES
    files = [sweep / n for n in dict.fromkeys(names) if (sweep / n).is_file()]
    if not files:
        raise LedgerError(f"none of {sorted(set(names))} is in {sweep}")
    out = Path(rec["work_dir"]) / "closed.tgz"
    with tarfile.open(out, "x:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"{sweep.name}/{f.name}")
    rec.update(closed_path=str(out), closed_sha256=sha256_file(out),
               closed_members=[dict(name=f"{sweep.name}/{f.name}", bytes=f.stat().st_size, sha256=sha256_file(f))
                               for f in files])
    ML.write(path, rec)
    return dict(closed_path=rec["closed_path"], closed_sha256=rec["closed_sha256"])


def wandb_config(rec):
    """Sec. 10 K: the OPEN_KEYS_S3 fields (each open file's, filtered again here) and the status, nothing else."""
    opened = {name: S3.open_fields(fields) for name, fields in (rec.get("open_fields") or {}).items()}
    return dict(status=rec["status"], open=opened)


def upload(ledger_dir, rid):
    """Returns the exit code: 0 uploaded, 1 failed (recorded in the ledger), 2 refused (nothing changed)."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec.get("wandb_status") == "ok" or rec["status"] == "running":
        print(f"{rid}: wandb_status {rec.get('wandb_status')}, status {rec['status']}; not uploaded", file=sys.stderr)
        return 2
    if ML.closed_keys(rec):  # a ledger changed by hand: nothing of it is sent
        print(f"{rid}: the ledger has closed fields {ML.closed_keys(rec)}; not uploaded", file=sys.stderr)
        return 2
    config = wandb_config(rec)
    closed = ML.closed_keys(config)
    try:
        if closed:
            raise LedgerError(f"closed fields {closed}")
        import wandb
        run = wandb.init(entity=SL.WANDB_ENTITY, project=SL.WANDB_PROJECT, group=rec["wandb_group"], name=rid, id=rid,
                         job_type=rec["role"], config=config, resume="allow")
        run.summary.update(dict(status=rec["status"]))
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - a failed upload is recorded and never fails the job
        rec.update(wandb_status="failed", wandb_error=type(e).__name__)
        ML.write(path, rec)
        print(f"{rid}: W&B upload failed ({type(e).__name__})", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    ML.write(path, rec)
    print(f"{rid}: uploaded {url}")
    return 0


STATUS_COLUMNS = ("run_id", "status", "job", "sub_run", "torchrun_exit", "check_exit", "elapsed_s")


def status_rows(ledger_dir):
    out = []
    for r in sorted(load_all(ledger_dir), key=lambda r: (int(r["job_id"]), r["run_id"])):
        elapsed = r.get("elapsed_s")
        out.append(dict(run_id=r["run_id"], status=r["status"] + (" (invalid)" if SL.is_invalid(r) else ""),
                        job=r["job_id"], sub_run=r["sub_run"], torchrun_exit=r.get("torchrun_exit_code"),
                        check_exit=r.get("check_exit"), elapsed_s=None if elapsed is None else int(round(elapsed))))
    return out


# ============================================================================= spec 11-4c: the stage-3 runs on Anvil
# Everything below adds the runs of spec 11-4c sec. 3 to this module; the check job's part above is not changed.

RUN_ROLES = ("adapt_up", "adapt_s1", "simple", "rep_up", "nocal_up", "nocal_s1", "fixed")
COPY_ROLES = RUN_ROLES[:-1]  # the stage-3 copy; fixed runs stage 2's copy
PROBE_ROLES = ("adapt_up", "adapt_s1", "rep_up", "nocal_up", "nocal_s1")
ESTIMATOR_OF = dict(adapt_up="muonh_up", adapt_s1="s1_d0", rep_up="muonh_up", nocal_up="muonh_up", nocal_s1="s1_d0")
BASE_LEVEL, MAIN_LEVELS = "0950", ("0929", "0975")
LEVEL_ORDER = (BASE_LEVEL,) + MAIN_LEVELS
# Sec. 3: the multiplier stage 2 selected (results/todo9_s2_plan_20261101T1354.json levels[].lr.selected)
MULT_OF = {"0950": "1000", "0929": "1000", "0975": "0707"}
T_FIRST = 1_703_936_000  # decision 51: the first budget
T_UNIT, T_MAX = S3.T_UNIT, S3.T_MAX  # decision 51: a multiple of 13,107,200 tokens, at most 5,439,488,000
FIXED_BATCHES = tuple(sorted(S3.T_STEP))  # the batches of the time table (t(b) of sec. 6)
# Sec. 3: the first ten runs of each main level, (batch, K) in the order of the job (batch up, Bridges-2's order).
# Here since revision 4 item 1, whose job file check needs them; the plan tool reads them from here.
FIRST_TEN = {"0929": ((131072, 13000), (131072, 11800), (262144, 6500), (262144, 6000), (524288, 3250),
                      (524288, 3400), (1048576, 1625), (1048576, 2050), (2097152, 813), (2097152, 1550)),
             "0975": ((131072, 13000), (131072, 11525), (262144, 6500), (262144, 5925), (524288, 3250),
                      (524288, 3400), (1048576, 1625), (1048576, 2125), (2097152, 813), (2097152, 1625))}
# Revision 2 D-b (todo9.md "主の2水準の固定batchの最初の10本のjobの分け方"): the first ten of a main level are two jobs,
# a (1/4x two, 1/2x two, 1x K 3250) and b (1x K 3400, 2x two, 4x two), in the order of the ten
PARTS, PART_SPLIT = ("a", "b"), 5
NOCAL_PLAN, NOCAL_KEY, NOCAL_THETA = "s3_nocal_plan.json", "theta_nocal", "0.4983766898"  # sec. 2: 4.0261^(-1/2)
PLAN_FILE = re.compile(r"s3_plan_v(?P<k>[1-9][0-9]*)\.json")
# Revision 2 D-b: the first ten fixed runs of a main level are two jobs, -a and -b, each retried as -<a|b>-r<n>
JOB_NAME_RUN = re.compile(r"exp03-todo9-s3-(?:b(?P<nn>[0-9]{2,})|fixed-mu(?P<level>0929|0975)-(?P<part>[ab])"
                          r"(?:-r(?P<retry>[1-9][0-9]*))?)")
RUN_ID_COPY = re.compile(rf"{GROUP}_(?P<role>{'|'.join(COPY_ROLES)})_mu(?P<level>0929|0950|0975)"
                         r"_T(?P<tokens>[1-9][0-9]*)_j(?P<job>[0-9]+)")
RUN_ID_FIXED = re.compile(rf"{GROUP}_fixed_mu(?P<level>0929|0950|0975)_B(?P<batch>[1-9][0-9]*)"
                          r"_K(?P<steps>[1-9][0-9]*)_j(?P<job>[0-9]+)")
CLUSTER = "anvil"
# Sec. 6 (C11): e = T x t(1/4x) / 1/4x x 1.2 x p + 600 s (p 1.22 with the probe), e = K x t(b) x 1.2 + 600 s (fixed);
# the cap of a run 1.3 e + 900 s, the job's --time ceil(sum of the caps / 3600) h. 600 s is a guess [guessed].
SECONDS_PER_TOKEN = Fraction(repr(S3.T_STEP[131072])) / 131072
MARGIN, PROBE_FACTOR, START_SECONDS = Fraction(6, 5), Fraction("1.22"), 600
CAP_FACTOR, CAP_EXTRA = Fraction(13, 10), 900
JOB_MAX_H = 12  # revision 2 D-a (sec. 7, C3: 24 h before): a job M or R longer than this is split
# Revision 4 item 1: a job of the first ten cannot be split (todo9.md) and its --time follows sec. 6's caps, so its
# check keeps sec. 7's value before revision 2
JOB_MAX_H_FIRST_TEN = 24
K_MIN = 25  # the K rule's step (track3_sweep_plan.STEP; that module needs numpy)
RUN_RESULT_FIELDS = ("check_exit", "check_path", "blind_exit", "blind_path", "blind_gate_ok", "tree_clean_at_end")
# Recorded in the runs' ledgers (recorded_sha256), never compared: the tools of spec 11-4c
RECORDED_FILES_RUNS = ("scripts/track3_muonh_s3_ledger.py", "scripts/track3_muonh_s3_plan.py",
                       "experiments/exp03_track3_baseline/todo9_s3_anvil.sbatch",
                       "experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh")
# Sec. 7 item 8: the fields of a run of a job file and their types (None allowed where the role has no such value)
JOB_RUN_FIELDS = dict(label=str, role=str, level=str, mult=str, tokens=int, batch_tokens=int, train_steps=int,
                      setting=str, plan_path=str, plan_key=str, plan_version=int, priority=int, retry_of=str, cap_s=int)
JOB_FIELDS = ("code_sha256", "runs")
PRIORITIES = (1, 2, 3, 4, 5, 6)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def label_of(e):
    """The run's label (sec. 3): its run_id without the group's prefix and _j<jobid>."""
    if e["role"] == "fixed":
        return f"fixed_mu{e['level']}_B{e['batch_tokens']}_K{e['train_steps']}"
    return f"{e['role']}_mu{e['level']}_T{e['tokens']}"


def run_id_of(label, job):
    job = str(job)
    if not re.fullmatch(r"[0-9]+|<jobid>", job):
        raise LedgerError(f"the job id must be digits, not {job!r}")
    rid = f"{GROUP}_{label}_j{job}"
    if len(rid) > ML.MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {ML.MAX_ID}")
    return rid


def parse_run_id(rid):
    """dict(label, role, level, tokens, batch_tokens, train_steps, job) of a stage-3 run's run_id, or None."""
    m = RUN_ID_COPY.fullmatch(rid or "")
    if m:
        return dict(role=m["role"], level=m["level"], tokens=int(m["tokens"]), batch_tokens=None, train_steps=None,
                    job=m["job"], label=rid[len(GROUP) + 1:rid.rindex("_j")])
    m = RUN_ID_FIXED.fullmatch(rid or "")
    if m:
        return dict(role="fixed", level=m["level"], tokens=None, batch_tokens=int(m["batch"]),
                    train_steps=int(m["steps"]), job=m["job"], label=rid[len(GROUP) + 1:rid.rindex("_j")])
    return None


def priority_of(role, level, tokens=None):
    """Sec. 5.5 (R2's 4): 1 the base level's first adapt_up, 2 the main levels' fixed batches, adapt_up and the three
    repeats, 3 the base level's later adapt_up, simple and interval, 4 adapt_s1, 5 the main levels' simple, 6 nocal."""
    if role == "adapt_up":
        if level == BASE_LEVEL:
            return 1 if tokens == T_FIRST else 3
        return 2
    if role == "rep_up":
        return 2
    if role == "fixed":
        return 3 if level == BASE_LEVEL else 2
    if role == "simple":
        return 3 if level == BASE_LEVEL else 5
    if role == "adapt_s1":
        return 4
    return 6


def fixed_setting(level, batch):
    """Stage 2's setting of a level's selected multiplier at batch (as track3_muonh_s2_ledger.setting_for): the base
    level's x1 is dang, dang_interp at 1/2x; the other levels s2_mu<level>_x<mult>."""
    if level == BASE_LEVEL:
        return "dang_interp" if batch in HP.INTERP["dang_interp"] else "dang"
    return f"s2_mu{level}_x{MULT_OF[level]}"


def method_of(e):
    if e["role"] != "fixed":
        return "muonh_s3"
    return {"dang": "muonh_dang_tuned", "dang_interp": "muonh_dang_interp"}.get(e["setting"], "muonh_s2")


def run_seconds(e):
    """e of sec. 6 in seconds, a fraction."""
    if e["role"] == "fixed":
        work = e["train_steps"] * Fraction(repr(S3.T_STEP[e["batch_tokens"]]))
    else:
        work = e["tokens"] * SECONDS_PER_TOKEN * (PROBE_FACTOR if e["role"] in PROBE_ROLES else 1)
    return work * MARGIN + START_SECONDS


def run_cap_s(e):
    """The cap of a run, 1.3 e + 900 s, in whole seconds (rounded up)."""
    x = CAP_FACTOR * run_seconds(e) + CAP_EXTRA
    return -(-x.numerator // x.denominator)


def job_cap_h(caps):
    """The job's --time: ceil(sum of the caps / 3600) hours."""
    return -(-sum(caps) // 3600)


def plan_key_of(role):
    if role in ("adapt_up", "adapt_s1", "rep_up"):
        return f"theta_{ESTIMATOR_OF[role]}"
    if role == "simple":
        return "t0"
    if role in ("nocal_up", "nocal_s1"):
        return NOCAL_KEY
    return None


def run_env(e):
    """The settings a run exports (sec. 3), paths apart."""
    if e["role"] == "fixed":
        return {"SWEEP_BATCH_TOKENS": str(e["batch_tokens"]), "SWEEP_TRAIN_STEPS": str(e["train_steps"]),
                "SWEEP_RECORD": "1", "MUONH_SETTING": e["setting"], "MUONH_PROBE": "off", "MUONH_TRAIN_CBS": "off",
                "MUONH_NS": "off", "MUONH_CBS_DETERMINISM": "keep"}
    env = {"MUONH_S3_MODE": "simple" if e["role"] == "simple" else "adapt", "MUONH_S3_LEVEL": e["level"],
           "MUONH_S3_MULT": e["mult"], "MUONH_S3_TOKENS": str(e["tokens"])}
    if e["role"] != "simple":
        env.update(MUONH_S3_ESTIMATOR=ESTIMATOR_OF[e["role"]], MUONH_S3_PROBE="on")
    env.update(MUONH_S3_PLAN_KEY=plan_key_of(e["role"]), SWEEP_RECORD="1")
    return env


def path_env(e, run_dir):
    """The paths a run exports: its own sweep/ and caches under <job dir>/<label>/ (C12), the plan for the copy."""
    run_dir = Path(run_dir)
    out = {"SWEEP_OUT": str(run_dir / "sweep"), "TORCHINDUCTOR_CACHE_DIR": str(run_dir / "inductor_cache"),
           "TRITON_CACHE_DIR": str(run_dir / "triton_cache")}
    if e["role"] != "fixed":
        out["MUONH_S3_PLAN"] = e["plan_path"]
    return out


def entry_problems(e):
    """What is wrong with one run of a job file (sec. 7 item 8): names and types, the role's fields, the values of sec.
    3 and the cap of sec. 6. The texts hold no value of a plan (the job file has none)."""
    if not isinstance(e, dict):
        return ["a run is not an object"]
    bad = [f"field {k}" for k in sorted(set(e) ^ set(JOB_RUN_FIELDS))]
    if bad:
        return [f"a run has the wrong fields ({', '.join(bad)})"]
    for k, t in JOB_RUN_FIELDS.items():
        v = e[k]
        if v is not None and (not isinstance(v, t) or (t is int and isinstance(v, bool))):
            bad.append(f"{k} is not {t.__name__}")
    if bad:
        return bad
    role, level = e["role"], e["level"]
    if role not in RUN_ROLES:
        return [f"unknown role {role!r}"]
    if level not in LEVEL_ORDER:
        return [f"unknown level {level!r}"]
    if e["mult"] != MULT_OF[level]:
        bad.append(f"mult {e['mult']} is not level {level}'s {MULT_OF[level]}")
    if role == "fixed":
        need = dict(tokens=None, plan_path=None, plan_key=None, plan_version=None)
        if e["batch_tokens"] not in FIXED_BATCHES:
            bad.append(f"batch {e['batch_tokens']} is not one of {FIXED_BATCHES}")
        elif e["setting"] != fixed_setting(level, e["batch_tokens"]):
            bad.append(f"setting {e['setting']!r} is not {fixed_setting(level, e['batch_tokens'])!r}")
        if e["train_steps"] is None or e["train_steps"] < K_MIN:
            bad.append(f"K {e['train_steps']} is below {K_MIN}")
    else:
        need = dict(batch_tokens=None, train_steps=None, setting=None, plan_key=plan_key_of(role))
        T = e["tokens"]
        if T is None or T % T_UNIT or not T_UNIT <= T <= T_MAX:
            bad.append(f"T {T} is not a multiple of {T_UNIT} in {T_UNIT}..{T_MAX}")
        if role in ("rep_up", "nocal_up", "nocal_s1") and T != T_FIRST:
            bad.append(f"{role} runs T {T_FIRST}, not {T}")
        if role in ("nocal_up", "nocal_s1"):
            if level != BASE_LEVEL:
                bad.append(f"{role} is the base level's only")
            need["plan_version"] = None
            if not isinstance(e["plan_path"], str) or Path(e["plan_path"]).name != NOCAL_PLAN:
                bad.append(f"{role}'s plan is {NOCAL_PLAN}")
        else:
            m = PLAN_FILE.fullmatch(Path(e["plan_path"]).name) if isinstance(e["plan_path"], str) else None
            if m is None or e["plan_version"] != int(m["k"]):
                bad.append("the plan is not s3_plan_v<k>.json with k the run's plan_version")
    for k, v in need.items():
        if e[k] != v:
            bad.append(f"{role}'s {k} must be {v!r}")
    if e["priority"] != priority_of(role, level, e["tokens"]):
        bad.append(f"priority {e['priority']} is not sec. 5.5's {priority_of(role, level, e['tokens'])}")
    if e["retry_of"] is not None and (parse_run_id(e["retry_of"]) or {}).get("label") != e["label"]:
        bad.append("retry_of is not a run_id of the same label")
    if not bad:
        if e["label"] != label_of(e):
            bad.append(f"label {e['label']!r} is not {label_of(e)!r}")
        if e["cap_s"] != run_cap_s(e):
            bad.append(f"cap_s {e['cap_s']} is not sec. 6's {run_cap_s(e)}")
    return bad


def first_ten_part(runs):
    """Revision 4 item 1: (level, part) if a job's runs are first-ten runs of one part of one main level (a job -a or -b
    or a retry of one: fixed runs of the level, among that part's five, in their order); None for a job M or R."""
    if not runs or any(e["role"] != "fixed" for e in runs):
        return None
    level = runs[0]["level"]
    ten = FIRST_TEN.get(level)
    if ten is None or any(e["level"] != level for e in runs):
        return None
    at = [ten.index(x) if x in ten else -1 for x in ((e["batch_tokens"], e["train_steps"]) for e in runs)]
    if -1 in at or at != sorted(set(at)) or len({i // PART_SPLIT for i in at}) != 1:
        return None
    return level, PARTS[at[0] // PART_SPLIT]


def job_problems(data):
    """What is wrong with a job file (sec. 7 item 8): its fields, each run's, unique labels, the code's SHA-256 of every
    file of CODE_FILES_S3 and its --time: at most 12 h for a job M or R (revision 2 D-a), 24 h for a job of the first
    ten (revision 4 item 1), told apart by its runs."""
    if not isinstance(data, dict) or set(data) != set(JOB_FIELDS):
        return [f"the job file's fields are not {JOB_FIELDS}"]
    bad = []
    code = data["code_sha256"]
    if not isinstance(code, dict) or set(code) != set(CODE_FILES_S3) or \
            any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in code.values()):
        bad.append("code_sha256 is not a SHA-256 of each file of CODE_FILES_S3")
    runs = data["runs"]
    if not isinstance(runs, list) or not runs:
        return bad + ["runs is not a list of runs"]
    for i, e in enumerate(runs):
        bad += [f"run {i}: {x}" for x in entry_problems(e)]
    if bad:
        return bad
    labels = [e["label"] for e in runs]
    if len(set(labels)) != len(labels):
        bad.append("a label is twice in the job")
    first_ten = first_ten_part(runs)
    limit = JOB_MAX_H_FIRST_TEN if first_ten else JOB_MAX_H
    if job_cap_h([e["cap_s"] for e in runs]) > limit:
        kind = "a job of the first ten" if first_ten else "a job M or R"
        bad.append(f"the job's --time is above {limit} h ({kind}, revision 4 item 1)")
    return bad


def read_job_file(path, sha=None):
    """The job file after its SHA-256 (if given) and its fields are checked; LedgerError names what is wrong."""
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise LedgerError(f"the job file {path} cannot be read ({type(e).__name__})") from None
    if sha is not None and hashlib.sha256(raw).hexdigest() != sha:
        raise LedgerError(f"the job file {path} does not have the SHA-256 the job was given")
    try:
        data = json.loads(raw)
    except ValueError:
        raise LedgerError(f"the job file {path} is not JSON") from None
    bad = job_problems(data)
    if bad:
        raise LedgerError(f"the job file {path}: {'; '.join(bad)}")
    return data


def plan_problems(e):
    """Sec. 4: the plan a run of the copy reads. adapt_*, rep_up and simple: s3_plan_v<k>.json, k the job file's
    plan_version, readable by its owner only (600), never opened; nocal_*: s3_nocal_plan.json holding sec. 2's value."""
    path = Path(e["plan_path"])
    if e["role"] in ("nocal_up", "nocal_s1"):
        try:
            got = json.loads(path.read_text())
        except (OSError, ValueError) as x:
            return [f"the plan {path} cannot be read ({type(x).__name__})"]
        return [] if got == {NOCAL_KEY: NOCAL_THETA} else [f"the plan {path} is not sec. 2's {NOCAL_PLAN}"]
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as x:
        return [f"the plan {path} is missing ({type(x).__name__})"]
    if not path.is_file() or mode != 0o600:
        return [f"the plan {path} is not a file readable by its owner only (600)"]
    return []


def runs_ledger_path(ledger_dir, rid):
    if parse_run_id(rid) is None:
        raise LedgerError(f"{rid} is not a stage-3 run's run_id")
    return Path(ledger_dir) / f"{rid}.json"


def load_runs(ledger_dir):
    """The ledgers of the stage-3 runs (not the check job's), invalid ones included."""
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        if parse_run_id(path.stem) is None:
            continue
        rec = read_ledger(path)
        if (rec.get("experiment"), rec.get("todo"), rec.get("stage")) == (EXPERIMENT, TODO, STAGE) and \
                rec.get("role_name") in RUN_ROLES:
            out.append(rec)
    return out


def run_start_record(ledger_dir, job_file, job_sha, index, job_id, job_name, commit, submit_commit, gpu_model, cap_h,
                     manifest, versions, pip_freeze, run_dir, host, env=None, gpu_clock_query=None, gpu_tried=None,
                     gpu_memory_total=None, gpu_driver=None, cublas=None, inductor_cache=None, triton_cache=None):
    """The ledger of one run of a job at its start (sec. 4); LedgerError, nothing written, if a check fails."""
    data = read_job_file(job_file, job_sha)
    runs = data["runs"]
    if not is_int(index) or not 0 <= index < len(runs):
        raise LedgerError(f"the job file has {len(runs)} runs; there is no run {index}")
    e = runs[index]
    if not JOB_NAME_RUN.fullmatch(job_name or ""):
        raise LedgerError(f"the job name {job_name!r} is not exp03-todo9-s3-b<NN> or "
                          "exp03-todo9-s3-fixed-mu<level>-<a|b>[-r<n>]")
    want_h = job_cap_h([x["cap_s"] for x in runs])
    if cap_h != want_h:
        raise LedgerError(f"the job's time limit is {want_h} h (the sum of its runs' caps), not {cap_h}")
    if commit != submit_commit:
        raise LedgerError(f"HEAD {commit} is not the commit the job was submitted from ({submit_commit})")
    now = code_files()
    if data["code_sha256"] != now:
        files = sorted(k for k in now if data["code_sha256"].get(k) != now[k])
        raise LedgerError(f"the code differs from the job file's (checked at the submission): {files}")
    rid = run_id_of(e["label"], job_id)
    run_dir = Path(run_dir)
    job_dir = run_dir.parent
    if run_dir.name != e["label"] or job_dir.name != f"{job_name}_j{job_id}":
        raise LedgerError(f"the run directory is <runs>/{job_name}_j{job_id}/{e['label']}, not {run_dir}")
    env = dict(env or {})
    want = dict(run_env(e), **path_env(e, run_dir))
    if env != want:
        differ = sorted(k for k in set(env) | set(want) if env.get(k) != want.get(k))
        raise LedgerError(f"{e['label']} runs with the settings of sec. 3 and the job file; these differ: {differ}")
    if cublas is not None:
        raise LedgerError(f"CUBLAS_WORKSPACE_CONFIG is {cublas!r}; stage 3 runs in the normal mode, unset")
    if e["role"] != "fixed":
        bad = plan_problems(e)
        if bad:
            raise LedgerError(f"{e['label']}: {'; '.join(bad)}")
    running = [r["run_id"] for r in load_runs(ledger_dir) if not SL.is_invalid(r) and r["status"] == "running"
               and r.get("run_label") == e["label"]]
    if running:
        raise LedgerError(f"{e['label']} is running in {running} (a job in the queue, or one to finish with --stopped)")
    manifest_sha = sha256_file(manifest)
    digest = code_digest()
    fixed = e["role"] == "fixed"
    B = e["batch_tokens"] if fixed else S3.B_MIN
    rec = dict(
        run_id=rid, protocol_revision=commit, role=f"step5_muonh_s3_{e['role']}", method=method_of(e),
        horizon_ot=f"sweep_K{e['train_steps']}" if fixed else f"s3_T{e['tokens']}", global_sequences=B // 1024,
        tokens_per_update=B, seed_role="repro" if e["role"] == "rep_up" else "dev", seed="torch_default",
        model_parameters=ML.MODEL_PARAMETERS,
        planned_tokens=e["batch_tokens"] * e["train_steps"] if fixed else e["tokens"], gpu_model=gpu_model,
        gpu_count=1, estimated_gpu_hours=round(float(run_seconds(e)) / 3600, 3), hard_gpu_hour_cap=cap_h,
        data_manifest_hash=manifest_sha, optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT, todo=TODO, stage=STAGE, wandb_group=GROUP, role_name=e["role"], mode="prod",
        job_name=job_name, level=e["level"], lr_mult=e["mult"], cluster=CLUSTER, submit_commit=submit_commit,
        job_file=str(job_file), job_file_sha256=job_sha, job_index=index, priority=e["priority"],
        run_label=e["label"], config=f"{e['role']}_mu{e['level']}",
        repeat_of_config=f"adapt_up_mu{e['level']}" if e["role"] == "rep_up" else None,
        plan_path=e["plan_path"], plan_key=e["plan_key"],
        plan_version=e["plan_version"] if e["role"] in ("adapt_up", "adapt_s1", "rep_up") else None,
        plan_file_version=e["plan_version"], retry_of=e["retry_of"], calibration_run=None, cap_s=e["cap_s"],
        code_file=COPY_S2 if fixed else COPY_S3, env=env, cublas_workspace_config=None, tokens=e["tokens"],
        batch_tokens_start=None, setting=e["setting"], batch_tokens=e["batch_tokens"],
        train_steps=e["train_steps"], save_steps=None, save_dir=None, saves=None,
        hparams_row=HP.hparams(e["setting"], e["batch_tokens"])._asdict() if fixed else None,
        code_sha256=now, recorded_sha256={rel: sha256_file(REPO / rel) for rel in RECORDED_FILES_RUNS},
        manifest_sha256=manifest_sha,
        data_manifest_path=str(manifest), reserved_shards=ML.reserved_shards(job_dir / "data" / "fineweb10B"),
        job_id=str(job_id), status="running", status_note=None, status_detail=None, diverged=None, host=host,
        hostname=host, cap_h=cap_h, gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver,
        gpu_clock_query=gpu_clock_query, gpu_tried=list(gpu_tried or []), software=versions,
        pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze), work_dir=str(run_dir),
        job_dir=str(job_dir), sweep_out=str(run_dir / "sweep"), console_path=str(run_dir / "console.txt"),
        stderr_path=str(run_dir / "stderr.txt"), torchinductor_cache_dir=inductor_cache,
        triton_cache_dir=triton_cache, start_time=now_text(), start_epoch=time.time(), end_time=None,
        elapsed_s=None, track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None,
        torchrun_exit_code=None, stopped_cap=None, stopped_by_hand=None, final_step=None, final_val_loss=None,
        final_val_loss_full=None, final_train_time_s=None, n_val_points=None, trials_in_log=None,
        consumed_tokens=None, discarded_tokens=None, hparams=None, hparams_match=None, open_fields=None,
        stage3_copy=not fixed, gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        **{k: None for k in RUN_RESULT_FIELDS}, closed_sha256=None, closed_path=None, closed_members=None,
        wandb_run_name=rid, wandb_status="not_attempted", wandb_url=None)
    check_required(rec)
    return rec


def run_start(ledger_dir, rec):
    runs_ledger_path(ledger_dir, rec["run_id"])
    return ML.start(ledger_dir, rec)


def copy_status(rec, opened, torchrun_exit):
    """Sec. 4: a run of the stage-3 copy is complete when summary.json says finished with its last eval at T, every val
    loss is finite and torchrun ended with 0."""
    summary = opened.get("summary.json") or {}
    if summary.get("val_loss_all_finite") is False:
        return "failed", "a val loss is NaN or Inf", True
    if summary.get("finished") is True and summary.get("last_eval_tokens") == rec["tokens"] and torchrun_exit == 0:
        return "complete", None, False
    return "failed", (f"summary.json finished {summary.get('finished')}, last_eval_tokens "
                      f"{summary.get('last_eval_tokens')}, torchrun exit {torchrun_exit}"), False


def fixed_log(rec):
    """(the Track 3 log, its trial, why there is none, whether its code is the copy's, the number of trials): the log is
    the first line of the run's console, relative to the job directory (the job's runs share it as their cwd)."""
    log = track3_log(rec)
    if log is None:
        return None, None, "no Track 3 log named by the first line of the console", None, None
    try:
        parsed = T3LOG.read(log)
    except T3LOG.LogError as x:
        return log, None, f"the log cannot be read: {x}", None, None
    matches = parsed.code == (REPO / rec["code_file"]).read_bytes() + b"\n"
    if len(parsed.trials) > 1:
        return log, None, f"{len(parsed.trials)} trials in the log, 1 run", matches, len(parsed.trials)
    return log, parsed.trials[0] if parsed.trials else None, None, matches, len(parsed.trials)


def run_finish(ledger_dir, rid, torchrun_exit=None, stopped_cap=False, by_hand=False, not_started=False):
    """complete, failed or stopped: the stage-3 copy from summary.json (as the check job's), fixed from the Track 3 log
    as stage 2's K rule's runs (diverged a NaN or Inf val loss; the log's final val loss and summary.json's in
    final_val_loss and final_val_loss_full). Returns (run_id, status)."""
    path = runs_ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rid} has status {rec['status']}, not running; it is not changed")
    if not_started:
        if torchrun_exit is not None or stopped_cap or by_hand:
            raise LedgerError("--not-started takes no --torchrun-exit, --stopped-cap or --stopped")
        if Path(rec["console_path"]).exists():
            raise LedgerError(f"{rid}: {rec['console_path']} exists, so the copy was started; finish it with "
                              "--torchrun-exit")
    elif torchrun_exit is None and not by_hand:
        raise LedgerError("--torchrun-exit is required (it may be left out only with --stopped or --not-started)")
    summary = ML.read_json(Path(rec["sweep_out"]) / "summary.json") or {}
    if not_started:
        rec.update(status="stopped", status_note=NOT_STARTED, status_detail="not_started", diverged=False)
    elif rec["stage3_copy"]:
        opened = {}
        for name in ("hparams.json", "summary.json", S3.SUMMARY_FILE):
            data = ML.read_json(Path(rec["sweep_out"]) / name)
            if isinstance(data, dict):
                opened[name] = S3.open_fields(data)
        status, note, diverged = copy_status(rec, opened, torchrun_exit)
        detail = "diverged" if diverged else status
        if status != "complete" and (stopped_cap or by_hand):
            status, note = "stopped", ML.BY_HAND if by_hand else "stopped by the time limit"
        osum = opened.get("summary.json") or {}
        log = track3_log(rec)
        rec.update(status=status, status_note=note, status_detail=detail, diverged=diverged, open_fields=opened,
                   final_val_loss=osum.get("final_val_loss"), consumed_tokens=osum.get("tokens"),
                   final_step=osum.get("train_steps"), last_eval_tokens=osum.get("last_eval_tokens"),
                   batch_tokens_start=(opened.get("hparams.json") or {}).get("start_batch"),
                   track3_log_path=str(log) if log else None, track3_log_sha256=sha256_file(log) if log else None)
    else:
        log, trial, note, matches, n_trials = fixed_log(rec)
        if note is None:
            status, note = trial_status(trial, rec["train_steps"], bool(stopped_cap or by_hand))
        else:
            status = "failed"
        if status == "failed" and torchrun_exit not in (0, None):
            note = f"{note}; torchrun exit {torchrun_exit}"
        rec["status"], rec["status_note"] = status, note
        ML.map_status(rec, by_hand)
        if trial is not None and trial.points:
            last = trial.last()
            rec.update(final_step=last.step, final_val_loss=last.val_loss, final_train_time_s=last.train_time,
                       n_val_points=len(trial.points))
        rec.update(diverged=rec["status_detail"] == "diverged", code_in_log_matches=matches, trials_in_log=n_trials,
                   track3_log_path=str(log) if log else None, track3_log_sha256=sha256_file(log) if log else None,
                   final_val_loss_full=summary.get("final_val_loss"),
                   discarded_tokens=(summary.get("shard_plan") or {}).get("discarded_tokens"),
                   consumed_tokens=rec["batch_tokens"] * rec["train_steps"] if rec["status"] == "complete" else None)
        used = ML.read_json(Path(rec["sweep_out"]) / "hparams.json")
        if isinstance(used, dict):
            keep = ("setting", "batch_tokens", "row", "groups", "table_sha256", "cbs_sha256", "muonh_config")
            rec["hparams"] = {k: used.get(k) for k in keep}
            rec["hparams_match"] = (used.get("setting") == rec["setting"] and
                                    used.get("batch_tokens") == rec["batch_tokens"] and
                                    used.get("row") == rec["hparams_row"])
    mem_max, mem_samples, mem_note = gpu_memory(Path(rec["work_dir"]))
    rec.update(end_time=now_text(), elapsed_s=time.time() - rec["start_epoch"], torchrun_exit_code=torchrun_exit,
               stopped_cap=bool(stopped_cap), stopped_by_hand=bool(by_hand), gpu_memory_used_max_mib=mem_max,
               gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
    bad = ML.closed_keys(rec)
    if bad:
        raise LedgerError(f"{rid}: closed fields {bad}; nothing is written")
    check_required(rec)
    ML.write(path, rec)
    return rid, rec["status"]


LOG_MATCH = 5e-6  # stage 2's: final_val_loss_full against the log's 5 digits (track3_sweep_plan.LOG_MATCH)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def copy_point(r):
    """The point (T, steps, L) of a run of the stage-3 copy, or None (sec. 5.2: complete is checked apart)."""
    summ = (r.get("open_fields") or {}).get("summary.json") or {}
    if finite(r.get("final_val_loss")) and summ.get("finished") is True and \
            summ.get("last_eval_tokens") == r["tokens"]:
        return dict(T=r["tokens"], steps=summ.get("train_steps"), L=float(r["final_val_loss"]))
    return None


def check_verdict(rec):
    try:
        return json.loads(Path(rec["check_path"]).read_text()).get("verdict")
    except (OSError, TypeError, ValueError, AttributeError):
        return None


def fixed_point(r):
    """The point (K, L) of a fixed run (sec. 5.2: s2_check passed, its loss within 5e-6 of the log's), or None."""
    full, log = r.get("final_val_loss_full"), r.get("final_val_loss")
    if r.get("check_exit") == 0 and check_verdict(r) == "pass" and finite(full) and finite(log) and \
            abs(full - log) <= LOG_MATCH:
        return dict(K=r["train_steps"], L=float(full))
    return None


def point_of(rec):
    return copy_point(rec) if rec["stage3_copy"] else fixed_point(rec)


def calibration_check(rec, recheck_path):
    """Sec. 5.2 (C5): the run is a calibration run of the recheck (passed false, the estimator of its role, plan_version
    below the new plan's version); returns the new version. LedgerError if not."""
    try:
        got = json.loads(Path(recheck_path).read_text())
    except (OSError, ValueError) as x:
        raise LedgerError(f"{recheck_path} cannot be read ({type(x).__name__})") from None
    role = rec["role_name"]
    if role not in ("adapt_up", "adapt_s1", "rep_up"):
        raise LedgerError(f"{rec['run_id']} is {role}; only adapt_* and rep_up runs become calibration runs (C5)")
    m = PLAN_FILE.fullmatch(Path(str(got.get("plan_path"))).name) if isinstance(got, dict) else None
    if not isinstance(got, dict) or got.get("passed") is not False or m is None:
        raise LedgerError(f"{recheck_path} is not a recheck that made a new plan (passed false, s3_plan_v<k>.json)")
    if got.get("estimator") != ESTIMATOR_OF[role]:
        raise LedgerError(f"{recheck_path} recalibrated {got.get('estimator')}; {rec['run_id']} runs "
                          f"{ESTIMATOR_OF[role]}")
    k = int(m["k"])
    if not is_int(rec.get("plan_version")) or rec["plan_version"] >= k:
        raise LedgerError(f"{rec['run_id']} ran plan version {rec.get('plan_version')}, not below the new version {k}")
    return k


def run_record(ledger_dir, rid, calibration_run=None, invalid=None, **fields):
    """The results after finish, each written once; --calibration-run writes the path and SHA-256 of the
    recheck_open.json that made the run a calibration run (sec. 4, 5.2); --invalid (revision 1 item 2) marks a complete
    run that is no point of sec. 5.2 invalid, with the reason and the time (the plan then counts it as not there)."""
    path = runs_ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    if invalid is not None:
        if fields and any(v is not None for v in fields.values()) or calibration_run is not None:
            raise LedgerError("--invalid is written alone")
        return run_invalidate(path, rec, invalid)
    given = {k: v for k, v in fields.items() if v is not None}
    unknown = sorted(set(given) - set(RUN_RESULT_FIELDS))
    if unknown:
        raise LedgerError(f"record takes {RUN_RESULT_FIELDS} and --calibration-run, not {unknown}")
    if "blind_path" in given and "blind_gate_ok" not in given:
        out = ML.read_json(given["blind_path"])
        given["blind_gate_ok"] = isinstance(out, dict) and out.get("gate_ok") is True
    if calibration_run is not None:
        calibration_check(rec, calibration_run)
        given["calibration_run"] = dict(path=str(Path(calibration_run).resolve()),
                                        sha256=sha256_file(calibration_run))
    done = sorted(k for k in given if rec.get(k) is not None)
    if done:
        raise LedgerError(f"{rid}: {done} are written already; nothing is changed")
    rec.update(given)
    ML.write(path, rec)
    return {k: rec[k] for k in given}


def run_invalidate(path, rec, reason):
    """Revision 1 item 2: only a complete run that is no point (s2_check failed, the log's 5 digits do not match, the
    tokens are not the plan's); a point, a failed or stopped run (retried as it is), a diverged one (--record-ack of
    the submit) or one marked already is refused. W&B gets the tag invalid, as stage 2's invalidate."""
    rid = rec["run_id"]
    if not isinstance(reason, str) or not reason.strip():
        raise LedgerError("--invalid must say why the run cannot be used")
    if SL.is_invalid(rec) or "invalid" in rec:
        raise LedgerError(f"{rid} is marked already; nothing is written")
    if rec["status"] != "complete" or rec.get("diverged"):
        raise LedgerError(f"{rid} is {rec['status']}{' (diverged)' if rec.get('diverged') else ''}; --invalid is for a "
                          "complete run that is no point of sec. 5.2")
    if point_of(rec) is not None:
        raise LedgerError(f"{rid} is a point of sec. 5.2; it is not marked invalid")
    rec.update(invalid=True, invalid_reason=reason, invalidated_at=now_text())
    ML.write(path, rec)
    for w in SL.add_wandb_tag([rid]):
        print(f"WARNING: {w}", file=sys.stderr)
    return dict(invalid=True, invalid_reason=reason, invalidated_at=rec["invalidated_at"])


def run_close(ledger_dir, rid):
    """<run dir>/closed.tgz of the closed files of SWEEP_OUT (the stage-3 copy's as the check job's, fixed's as stage
    2's) and its SHA-256; the files are kept."""
    path = runs_ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    if rec.get("closed_sha256"):
        raise LedgerError(f"{rid} is closed already ({rec['closed_path']})")
    sweep = Path(rec["sweep_out"])
    names = (S3.CLOSED_FILES_S3 + ML.CLOSED_FILES) if rec["stage3_copy"] else ML.CLOSED_FILES
    files = [sweep / n for n in dict.fromkeys(names) if (sweep / n).is_file()]
    if not files:
        raise LedgerError(f"none of {sorted(set(names))} is in {sweep}")
    out = Path(rec["work_dir"]) / "closed.tgz"
    with tarfile.open(out, "x:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"{sweep.name}/{f.name}")
    rec.update(closed_path=str(out), closed_sha256=sha256_file(out),
               closed_members=[dict(name=f"{sweep.name}/{f.name}", bytes=f.stat().st_size, sha256=sha256_file(f))
                               for f in files])
    ML.write(path, rec)
    return dict(closed_path=rec["closed_path"], closed_sha256=rec["closed_sha256"])


def run_upload(ledger_dir, rid):
    """Sec. 9: a run of the stage-3 copy to W&B with its OPEN_KEYS_S3 fields and status only (as the check job's);
    fixed runs go through upload_track3_muonh_wandb.py as stage 2's. Exit code as upload."""
    path = runs_ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if not rec["stage3_copy"]:
        print(f"{rid}: a fixed run is uploaded with scripts/upload_track3_muonh_wandb.py (stage 2's way)",
              file=sys.stderr)
        return 2
    if rec.get("wandb_status") == "ok" or rec["status"] == "running":
        print(f"{rid}: wandb_status {rec.get('wandb_status')}, status {rec['status']}; not uploaded", file=sys.stderr)
        return 2
    if ML.closed_keys(rec):
        print(f"{rid}: the ledger has closed fields {ML.closed_keys(rec)}; not uploaded", file=sys.stderr)
        return 2
    config = wandb_config(rec)
    try:
        if ML.closed_keys(config):
            raise LedgerError(f"closed fields {ML.closed_keys(config)}")
        import wandb
        run = wandb.init(entity=SL.WANDB_ENTITY, project=SL.WANDB_PROJECT, group=rec["wandb_group"], name=rid, id=rid,
                         job_type=rec["role"], config=config, resume="allow")
        run.summary.update(dict(status=rec["status"]))
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - a failed upload is recorded and never fails the job
        rec.update(wandb_status="failed", wandb_error=type(e).__name__)
        ML.write(path, rec)
        print(f"{rid}: W&B upload failed ({type(e).__name__})", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    ML.write(path, rec)
    print(f"{rid}: uploaded {url}")
    return 0


RUN_STATUS_COLUMNS = ("run_id", "status", "job", "role", "level", "T_or_B_K", "final_val_loss", "elapsed_s",
                      "calibration_run")


def run_status_rows(ledger_dir):
    """Sec. 4: one row per stage-3 run's ledger."""
    out = []
    for r in sorted(load_runs(ledger_dir), key=lambda r: (int(r["job_id"]), r["run_id"])):
        elapsed = r.get("elapsed_s")
        size = f"T{r['tokens']}" if r["stage3_copy"] else f"B{r['batch_tokens']}_K{r['train_steps']}"
        loss = r.get("final_val_loss") if r["stage3_copy"] else r.get("final_val_loss_full")
        out.append(dict(run_id=r["run_id"], status=r["status"] + (" (invalid)" if SL.is_invalid(r) else ""),
                        job=r["job_id"], role=r["role_name"], level=r["level"], T_or_B_K=size, final_val_loss=loss,
                        elapsed_s=None if elapsed is None else int(round(elapsed)),
                        calibration_run="yes" if r.get("calibration_run") else "no"))
    return out


def add_run_commands(sub):
    """The routes of spec 11-4c's runs (the check job's routes above are not changed)."""
    p = sub.add_parser("job-check")
    p.add_argument("--job-file", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--cap-h", type=int)
    p = sub.add_parser("run-env")
    p.add_argument("--job-file", required=True)
    p.add_argument("--index", required=True, type=int)
    p.add_argument("--run-dir", required=True)
    p = sub.add_parser("run-rid")
    p.add_argument("--label", required=True)
    p.add_argument("--job-id", required=True)
    st = sub.add_parser("run-start")
    st.add_argument("--ledger-dir", required=True)
    st.add_argument("--index", required=True, type=int)
    for name in ("--job-file", "--job-sha256", "--job-id", "--job-name", "--run-dir", "--commit", "--submit-commit",
                 "--gpu-model", "--manifest", "--versions", "--pip-freeze", "--host", "--gpu-clock-query"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    for name in ("--gpu-memory", "--gpu-driver", "--inductor-cache-dir", "--triton-cache-dir", "--gpu-tried"):
        st.add_argument(name, default="")
    st.add_argument("--env", action="append", default=[])
    fi = sub.add_parser("run-finish")
    fi.add_argument("--run-id", required=True)
    fi.add_argument("--ledger-dir", required=True)
    fi.add_argument("--torchrun-exit", default="")
    fi.add_argument("--stopped-cap", action="store_true")
    fi.add_argument("--stopped", action="store_true")
    fi.add_argument("--not-started", action="store_true")
    re_ = sub.add_parser("run-record")
    re_.add_argument("--run-id", "--run-rid", dest="run_id", required=True)  # revision 1 item 2 writes --run-rid
    re_.add_argument("--ledger-dir", required=True)
    for name in ("--check-exit", "--check-path", "--blind-exit", "--blind-path", "--tree-clean-at-end",
                 "--calibration-run"):
        re_.add_argument(name, default="")
    re_.add_argument("--invalid")
    for name in ("run-close", "run-upload"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--ledger-dir", required=True)
    p = sub.add_parser("run-status")
    p.add_argument("--ledger-dir", required=True)


def run_command(args):
    """Runs one of the routes of add_run_commands; returns the exit code, or None if args.cmd is not one of them."""
    import os
    if args.cmd == "job-check":
        data = read_job_file(args.job_file, args.sha256)
        h = job_cap_h([e["cap_s"] for e in data["runs"]])
        if args.cap_h is not None and args.cap_h != h:
            raise LedgerError(f"CAP_H is {args.cap_h}; the job file's runs give {h} h")
        now = code_files()
        differ = sorted(k for k in now if data["code_sha256"].get(k) != now[k])
        if differ:
            raise LedgerError(f"the SHA-256 of {differ} differ from the job file's (checked at the submission)")
        print(f"cap_h {h}")
        for i, e in enumerate(data["runs"]):
            print(i, e["label"], e["role"], e["cap_s"], COPY_S2 if e["role"] == "fixed" else COPY_S3)
    elif args.cmd == "run-env":
        e = read_job_file(args.job_file)["runs"][args.index]
        for k, v in dict(run_env(e), **path_env(e, args.run_dir)).items():
            print(f"{k}={v}")
    elif args.cmd == "run-rid":
        print(run_id_of(args.label, args.job_id))
    elif args.cmd == "run-start":
        rec = run_start_record(
            args.ledger_dir, args.job_file, args.job_sha256, args.index, args.job_id, args.job_name, args.commit,
            args.submit_commit, args.gpu_model, args.cap_h, args.manifest, parse_versions(args.versions),
            args.pip_freeze, args.run_dir, args.host, env=ML.parse_env(args.env), gpu_clock_query=args.gpu_clock_query,
            gpu_tried=[x for x in args.gpu_tried.split(",") if x], gpu_memory_total=args.gpu_memory or None,
            gpu_driver=args.gpu_driver or None, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            inductor_cache=args.inductor_cache_dir or None, triton_cache=args.triton_cache_dir or None)
        print(f"ledger {run_start(args.ledger_dir, rec)}")
    elif args.cmd == "run-finish":
        rid, status = run_finish(args.ledger_dir, args.run_id, ML.optional_int(args.torchrun_exit), args.stopped_cap,
                                 args.stopped, args.not_started)
        print(f"run {rid} {status}")
    elif args.cmd == "run-record":
        got = run_record(args.ledger_dir, args.run_id, calibration_run=args.calibration_run or None,
                         invalid=args.invalid, check_exit=ML.optional_int(args.check_exit),
                         check_path=args.check_path or None,
                         blind_exit=ML.optional_int(args.blind_exit), blind_path=args.blind_path or None,
                         tree_clean_at_end=ML.yes_no(args.tree_clean_at_end))
        print(f"recorded {args.run_id}: {json.dumps(got, sort_keys=True)}")
    elif args.cmd == "run-close":
        got = run_close(args.ledger_dir, args.run_id)
        print(f"closed {args.run_id}: {got['closed_path']} sha256 {got['closed_sha256']}")
    elif args.cmd == "run-upload":
        return run_upload(args.ledger_dir, args.run_id)
    elif args.cmd == "run-status":
        rows = run_status_rows(args.ledger_dir)
        print(" ".join(RUN_STATUS_COLUMNS))
        for r in rows:
            print(" ".join("-" if r[k] is None else str(r[k]).replace(" ", "_") for k in RUN_STATUS_COLUMNS))
        print(f"{len(rows)} stage-3 run ledgers")
    else:
        return None
    return 0


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sub-runs")
    p = sub.add_parser("run-id")
    p.add_argument("--sub-run", required=True)
    p.add_argument("--job-id", required=True)
    sub.add_parser("job-name")
    sub.add_parser("cap-h")
    p = sub.add_parser("check-plan")
    p.add_argument("--out", required=True)
    p = sub.add_parser("env")
    p.add_argument("--sub-run", required=True)
    p = sub.add_parser("precheck")
    p.add_argument("--ledger-dir", required=True)
    st = sub.add_parser("start")
    st.add_argument("--sub-run", required=True)
    st.add_argument("--ledger-dir", required=True)
    for name in ("--job-id", "--sub-dir", "--commit", "--gpu-model", "--manifest", "--versions", "--pip-freeze",
                 "--host", "--gpu-clock-query"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    for name in ("--gpu-memory", "--gpu-driver", "--inductor-cache-dir", "--triton-cache-dir", "--gpu-tried"):
        st.add_argument(name, default="")
    st.add_argument("--env", action="append", default=[])
    fi = sub.add_parser("finish")
    fi.add_argument("--run-id", required=True)
    fi.add_argument("--ledger-dir", required=True)
    fi.add_argument("--torchrun-exit", default="")
    fi.add_argument("--stopped-cap", action="store_true")
    fi.add_argument("--stopped", action="store_true")
    fi.add_argument("--not-started", action="store_true")
    re_ = sub.add_parser("record")
    re_.add_argument("--run-id", required=True)
    re_.add_argument("--ledger-dir", required=True)
    for name in ("--check-exit", "--check-path", "--tree-clean-at-end"):
        re_.add_argument(name, default="")
    for name in ("close", "upload"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--ledger-dir", required=True)
    p = sub.add_parser("status")
    p.add_argument("--ledger-dir", required=True)
    add_run_commands(sub)
    args = ap.parse_args(argv)
    try:
        code = run_command(args)
        if code is not None:
            return code
        if args.cmd == "sub-runs":
            for name, spec in SUB_RUNS.items():
                print(name, spec["code"], "det" if spec["det"] else "prod")
        elif args.cmd == "run-id":
            print(run_id(args.sub_run, args.job_id))
        elif args.cmd == "job-name":
            print(JOB_NAME)
        elif args.cmd == "cap-h":
            print(cap_hours())
        elif args.cmd == "check-plan":
            with open(args.out, "x") as f:
                f.write(json.dumps(CHECK_PLAN, indent=1) + "\n")
            print(f"check plan {args.out}")
        elif args.cmd == "env":
            check_sub(args.sub_run)
            for k, v in SUB_RUNS[args.sub_run]["env"].items():
                print(f"{k}={v}")
        elif args.cmd == "precheck":
            print("\n".join(precheck(args.ledger_dir)))
        elif args.cmd == "start":
            import os
            rec = start_record(args.ledger_dir, args.sub_run, args.job_id, args.commit, args.gpu_model, args.cap_h,
                               args.manifest, parse_versions(args.versions), args.pip_freeze, args.sub_dir, args.host,
                               env=ML.parse_env(args.env), gpu_clock_query=args.gpu_clock_query,
                               gpu_tried=[x for x in args.gpu_tried.split(",") if x],
                               gpu_memory_total=args.gpu_memory or None, gpu_driver=args.gpu_driver or None,
                               cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                               inductor_cache=args.inductor_cache_dir or None,
                               triton_cache=args.triton_cache_dir or None)
            print(f"ledger {start(args.ledger_dir, rec)}")
            for line in rec["precheck_lines"]:
                print(f"  {line}")
        elif args.cmd == "finish":
            rid, status = finish(args.ledger_dir, args.run_id, ML.optional_int(args.torchrun_exit), args.stopped_cap,
                                 args.stopped, args.not_started)
            print(f"run {rid} {status}")
        elif args.cmd == "record":
            got = record(args.ledger_dir, args.run_id, check_exit=ML.optional_int(args.check_exit),
                         check_path=args.check_path or None, tree_clean_at_end=ML.yes_no(args.tree_clean_at_end))
            print(f"recorded {args.run_id}: {json.dumps(got, sort_keys=True)}")
        elif args.cmd == "close":
            got = close(args.ledger_dir, args.run_id)
            print(f"closed {args.run_id}: {got['closed_path']} sha256 {got['closed_sha256']}")
        elif args.cmd == "upload":
            return upload(args.ledger_dir, args.run_id)
        elif args.cmd == "status":
            rows = status_rows(args.ledger_dir)
            print(" ".join(STATUS_COLUMNS))
            for r in rows:
                print(" ".join("-" if r[k] is None else str(r[k]).replace(" ", "_") for k in STATUS_COLUMNS))
            print(f"{len(rows)} stage-3 check ledgers")
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
