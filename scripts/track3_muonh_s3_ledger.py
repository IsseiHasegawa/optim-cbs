"""Ledger records of exp03 stream M stage 3 (spec 11-4a sec. 7 and 10 K, todo/todo9.md stage 3): role check only, for
the check job exp03-todo9-s3-check; 11-4c adds the other roles. Standard library only, so that the login node can read
them too (track3_muonh_s3 is imported for its settings and OPEN_KEYS_S3; its torch parts are not loaded).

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
No ledger field holds theta, an estimate, a squared gradient norm, the plan's SHA-256 or the text of a reason: every
write refuses a key of track3_muonh_ledger.CLOSED_KEYS at any depth.
"""
import argparse
import hashlib
import json
import re
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, gpu_memory, now_text, parse_versions, read_ledger, sha256_file,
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
    args = ap.parse_args(argv)
    try:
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
