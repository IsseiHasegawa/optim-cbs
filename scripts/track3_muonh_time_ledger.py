"""Ledger records of exp03 stream M's time job (spec 11-3a sec. 6, todo/todo9.md "段階2の準備：時間の専用job").
Standard library only, so that the login node can read them too. scripts/track3_muonh_ledger.py (stage 0),
track3_sweep_ledger.py and track3_ledger.py are imported, not changed, and their constants are only read: stage 0's
B, K, roles and glob are fixed there, so the time job's ledgers are written and read here only.

One job runs five runs of the MuonH copy, one after the other, in ORDER (decision 23): 1x, 1/4x, 4x, 1/2x, 2x, each
K = 240. One run = one ledger, $PROJECT/ledger/runs/<run_id>.json, run_id
exp03-step5-muonh-time_timing_B<batch tokens>_K240_j<jobid>; its directory is
$PROJECT/runs/exp03/exp03-todo9-time_j<jobid>/<run_id>/. Neither the run_id nor the glob of these ledgers matches stage
0's (track3_muonh_ledger.RUN_ID, load_all), so the stage-0 tools never read them; the W&B upload of stage 0
(upload_track3_muonh_wandb.py) sends them unchanged.
    run-id     --batch <B> --job-id <job>
    cap-h      the time limit in hours (decision 23: 3)
    precheck   [--retry-of <job>]: no running time or stage-0 ledger; no job with a table (revision 1 item 5: one of its
               ledgers, not invalid, has time_table_sha256); when an earlier time job exists, --retry-of names the
               latest (a rerun, decided by the user when its table did not meet todo9.md's conditions)
    start      --batch <B> ... --env K=V ...: the protocol 13.2 fields and those of sec. 6; the settings given must be
               the batch's of sec. 4; the first run of a job runs the precheck, a later one starts only after the runs
               before it in ORDER are complete with steps_exit 0 (and probe_seconds_exit 0 after a probe run) and
               hparams_match true (revision 1 item 6)
    finish     --run-id <id> --torchrun-exit <code> [--stopped-cap] [--stopped] | --not-started: complete, failed or
               stopped from the Track 3 log (finish_path), printed with hparams_match; --stopped closes a run stopped
               by hand before invalidate; --not-started closes a run whose copy was never started (USR1 after the
               ledger's start, revision 1 item 2) as stopped, status_detail not_started
    record     --run-id <id> [--blind-exit ...] [--steps-exit ...] [--time-table-path ...] ...: the results after
               finish in their own fields, each written once; --blind-path also writes blind_gate_ok, read from that
               output; --time-table-path also writes time_table_sha256; --other-jobs-file reads sacct's rows
    close      --run-id <id>: <run dir>/closed.tgz of the closed files of SWEEP_OUT and its SHA-256 (as stage 0)
    add-note   --run-id <id> --text <text>: a line added to status_note
    invalidate <run_id> --reason <text>: invalid and the reason in the ledger, then the W&B tag invalid; a running
               ledger is refused (finish --stopped first)

No ledger field holds an estimate, a squared gradient norm or the text of a reason (decision 12): every write refuses a
record with a key of track3_muonh_ledger.CLOSED_KEYS at any depth (its write), and the W&B upload checks the same.
"""
import argparse
import json
import re
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, now_text, parse_versions, read_ledger, sha256_file,
)

REPO = SL.REPO
EXPERIMENT, TODO, STAGE = "exp03", "todo9", "time"
GROUP = "exp03-step5-muonh-time"
ROLE, ROLE_NAME = "step5_muonh_time", "timing"
JOB_NAME = "exp03-todo9-time"
K = 240
WARMUP = 10  # sec. 5.1: the updates n <= 10 are not used
PROBE_STEPS = (30, 65, 100, 135, 170, 205)
# Sec. 4 (decision 23): the order of the runs; not the order of the batch sizes, so that the time of day (load, the
# GPU's temperature) and the batch are less confounded, and the three runs with the probe come first.
ORDER = (524288, 131072, 2097152, 262144, 1048576)
SETTING = {524288: "dang", 131072: "dang", 2097152: "dang", 262144: "dang_interp", 1048576: "dang"}
METHOD = {"dang": "muonh_dang_tuned", "dang_interp": "muonh_dang_interp"}
PROBE_BATCHES = (524288, 131072, 2097152)
RUN_ID = re.compile(r"^exp03-step5-muonh-time_timing_B(?P<batch>131072|262144|524288|1048576|2097152)_K240"
                    r"_j(?P<job>[0-9]+)$")
# Decision 23: 3 h, 6 SU a job, 12 SU with the reruns. T is the upper end of sec. 4's estimate (80-88 minutes);
# ceil((1.3 T + 900) / 3600) gives the same 3 h.
CAP_H = 3
T_SECONDS = 88 * 60
JOB_LIMIT_SU, LIMIT_SU = 6, 12
NEW_FILES = ("scripts/track3_muonh_time.py", "scripts/track3_muonh_time_ledger.py",
             "experiments/exp03_track3_baseline/todo9_time.sbatch",
             "experiments/exp03_track3_baseline/todo9_time_submit.sh")
RECORDED_FILES = ML.RECORDED_FILES + NEW_FILES  # recorded in recorded_sha256, never compared
PATH_KEYS = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
RESULT_FIELDS = ("blind_exit", "blind_path", "blind_gate_ok", "steps_exit", "steps_path", "probe_seconds_exit",
                 "probe_seconds_path", "time_table_path", "time_table_sha256", "tree_clean_at_end", "other_jobs")
SACCT_FIELDS = ("job_id", "job_name", "state", "start", "end", "nodes")  # the sbatch's sacct --format, in order
NOT_STARTED = ("USR1 (300 s before the time limit) came after the ledger's start and before the copy was started; the "
               "copy was not run (spec 11-3a revision 1 item 2)")


# ----------------------------------------------------------------------------- names, caps, settings

def check_batch(batch):
    if batch not in ORDER:
        raise LedgerError(f"batch tokens {batch!r} are not a batch of the time job ({', '.join(map(str, ORDER))})")


def run_id(batch, job):
    check_batch(batch)
    job = str(job)
    if not re.fullmatch(r"[0-9]+|<jobid>", job):
        raise LedgerError(f"the job id must be digits, not {job!r}")
    rid = f"{GROUP}_{ROLE_NAME}_B{batch}_K{K}_j{job}"
    if len(rid) > ML.MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {ML.MAX_ID}")
    return rid


def cap_hours():
    return CAP_H


def formula_hours(seconds):
    """ceil((1.3 T + 900) / 3600) of spec 11-2 sec. 6, in fractions; the cap of decision 23 is checked against it."""
    x = (Fraction(13, 10) * seconds + 900) / 3600
    return -(-x.numerator // x.denominator)


def env_of(batch):
    """The settings of the batch's run (sec. 4), as the job exports them; the paths are checked apart."""
    check_batch(batch)
    env = {"SWEEP_BATCH_TOKENS": str(batch), "SWEEP_TRAIN_STEPS": str(K), "SWEEP_RECORD": "0",
           "SWEEP_EVAL_TOKENS": str(K * batch), "MUONH_SETTING": SETTING[batch]}
    if batch in PROBE_BATCHES:
        env.update(MUONH_PROBE="steps", MUONH_CBS_STEPS=",".join(map(str, PROBE_STEPS)))
    else:
        env.update(MUONH_PROBE="off")
    env.update(MUONH_TRAIN_CBS="off", MUONH_NS="off", MUONH_CBS_DETERMINISM="keep")
    return env


def check_env(batch, env, work_dir):
    settings = {k: v for k, v in env.items() if k not in PATH_KEYS}
    want = env_of(batch)
    if settings != want:
        raise LedgerError(f"B {batch} runs with {want}, not {settings}")
    for k, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor_cache"), ("TRITON_CACHE_DIR", "triton_cache")):
        if env.get(k) != str(Path(work_dir) / name):
            raise LedgerError(f"B {batch}: {k} is {env.get(k)!r}, {str(Path(work_dir) / name)!r} expected")


def recorded_files():
    return {rel: sha256_file(REPO / rel) for rel in RECORDED_FILES}


# ----------------------------------------------------------------------------- reading the ledgers

def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_ledger(path)
        if (rec.get("experiment"), rec.get("todo"), rec.get("stage"), rec.get("role_name")) == (
                EXPERIMENT, TODO, STAGE, ROLE_NAME):
            out.append(rec)
    return out


def ledger_path(ledger_dir, rid):
    if not RUN_ID.match(rid):
        raise LedgerError(f"{rid} is not a run_id of the time job")
    return Path(ledger_dir) / f"{rid}.json"


def has_table(recs):
    """Revision 1 item 5: one ledger of the job, not invalid, with time_table_sha256 is enough (not all five)."""
    return any(r.get("time_table_sha256") for r in recs if not SL.is_invalid(r))


# ----------------------------------------------------------------------------- precheck

def precheck(ledger_dir, retry_of=None):
    """Sec. 6 before a job makes anything; returns the lines to print."""
    retry_of = str(retry_of) if retry_of else None
    if retry_of is not None and not re.fullmatch(r"[0-9]+", retry_of):
        raise LedgerError(f"--retry-of must be a job id, not {retry_of!r}")
    s0 = [r["run_id"] for r in ML.load_all(ledger_dir) if r.get("status") == "running"]
    if s0:
        raise LedgerError(f"stage-0 ledgers are running: {s0} (the time job runs alone, decision 13)")
    mine = load_all(ledger_dir)
    running = [r["run_id"] for r in mine if r["status"] == "running"]
    if running:
        raise LedgerError(f"running time ledgers: {running} (a job in the queue, or one to finish with --stopped)")
    lines = ["no running stage-0 or time ledger"]
    jobs = {}
    for r in mine:
        jobs.setdefault(r["job_id"], []).append(r)
    tabled = sorted((j for j, rs in jobs.items() if has_table(rs)), key=int)
    if tabled:
        # Decision 23: one table only, so that none is chosen after its values are seen (protocol 7.2)
        raise LedgerError(f"job {', '.join(tabled)} has a table (time_table_sha256 in a ledger that is not invalid); "
                          "a new job runs only when that table does not meet todo9.md's conditions, after its ledgers "
                          "are made invalid with the reason")
    if jobs:
        last = max(jobs, key=int)
        if retry_of is None:
            raise LedgerError(f"time jobs {', '.join(sorted(jobs, key=int))} exist: a new job reruns the latest, "
                              f"--retry-of {last} (todo9_time_submit.sh retry {last})")
        if retry_of != last:
            raise LedgerError(f"a new job reruns the latest time job, {last}, not {retry_of}")
        states = ", ".join(f"B{r['batch_tokens']}={r['status']}" + (" (invalid)" if SL.is_invalid(r) else "")
                           for r in sorted(jobs[last], key=lambda r: ORDER.index(r["batch_tokens"])))
        lines.append(f"rerun of job {last} ({states})")
    elif retry_of is not None:
        raise LedgerError(f"no time ledger of job {retry_of}: nothing to rerun")
    else:
        lines.append("no time ledger yet")
    return lines


def after_runs_before(ledger_dir, batch, job_id, retry_of):
    """A later run of a job starts only after the runs before it in ORDER (sec. 6, the condition to go on)."""
    i = ORDER.index(batch)
    mine = [r for r in load_all(ledger_dir) if r["job_id"] == str(job_id)]
    have = sorted(r["batch_tokens"] for r in mine)
    if have != sorted(ORDER[:i]):
        raise LedgerError(f"run {i + 1} (B {batch}) of job {job_id} starts after B {list(ORDER[:i])}, not after "
                          f"{have}")
    now = ML.code_files()
    for r in mine:
        why = [text for text, bad in (
            ("invalid", SL.is_invalid(r)),
            (f"status {r['status']}", r["status"] != "complete"),
            (f"steps_exit {r.get('steps_exit')!r}", r.get("steps_exit") != 0),
            (f"probe_seconds_exit {r.get('probe_seconds_exit')!r}",
             r["batch_tokens"] in PROBE_BATCHES and r.get("probe_seconds_exit") != 0),
            (f"hparams_match {r.get('hparams_match')!r}", r.get("hparams_match") is not True),  # revision 1 item 6
            ("another code", r.get("code_sha256") != now),
            (f"retry_of_job {r.get('retry_of_job')!r}", r.get("retry_of_job") != retry_of),
        ) if bad]
        if why:
            raise LedgerError(f"B {batch} of job {job_id} is not started: {r['run_id']} {', '.join(why)}")
    return [f"after {', '.join(f'B{b}' for b in ORDER[:i])} of job {job_id}: complete, steps_exit 0"
            + (", probe_seconds_exit 0" if set(ORDER[:i]) & set(PROBE_BATCHES) else "")
            + ", hparams_match true, the same code"]


# ----------------------------------------------------------------------------- start

def start_record(ledger_dir, batch, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host,
                 env=None, retry_of=None, gpu_memory_total=None, gpu_driver=None, cublas=None, inductor_cache=None,
                 triton_cache=None):
    """The ledger of one run at its start; LedgerError, nothing written, if a setting or a check fails."""
    check_batch(batch)
    if cap_h != CAP_H:
        raise LedgerError(f"the time limit of the time job is {CAP_H} h (decision 23), not {cap_h}")
    rid = run_id(batch, job_id)
    work_dir = Path(work_dir)
    if work_dir.name != rid or work_dir.parent.name != f"{JOB_NAME}_j{job_id}":
        raise LedgerError(f"the run directory is <runs>/{JOB_NAME}_j{job_id}/{rid}, not {work_dir}")
    env = dict(env or {})
    check_env(batch, env, work_dir)
    if cublas is not None:
        raise LedgerError(f"CUBLAS_WORKSPACE_CONFIG is {cublas!r}; the time job runs in the normal mode, unset")
    retry_of = str(retry_of) if retry_of else None
    if batch == ORDER[0]:
        lines = precheck(ledger_dir, retry_of)
    else:
        lines = after_runs_before(ledger_dir, batch, job_id, retry_of)
    retry_run = None
    if retry_of:
        earlier = [r for r in load_all(ledger_dir) if r["job_id"] == retry_of and r["batch_tokens"] == batch]
        retry_run = earlier[0]["run_id"] if earlier else None
    setting = SETTING[batch]
    digest = ML.code_digest()
    manifest_sha = sha256_file(manifest)
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE, method=METHOD[setting], horizon_ot=f"sweep_K{K}",
        global_sequences=batch // 1024, tokens_per_update=batch, seed_role="repro", seed="torch_default",
        model_parameters=ML.MODEL_PARAMETERS, planned_tokens=K * batch, gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=round(T_SECONDS / 3600 / len(ORDER), 3), hard_gpu_hour_cap=cap_h,
        data_manifest_hash=manifest_sha, optimizer_config_hash=digest, lr_schedule_hash=digest, experiment=EXPERIMENT,
        todo=TODO, stage=STAGE, role_name=ROLE_NAME, mode="prod", job_name=JOB_NAME, order=ORDER.index(batch) + 1,
        setting=setting, hparams_row=HP.hparams(setting, batch)._asdict(), muonh_config=ML.muonh_config(env),
        sweep_config=ML.sweep_config(env), env=env, cublas_workspace_config=None, batch_tokens=batch,
        train_steps=K, warmup=WARMUP, save_steps=None, save_dir=None, saves=None,
        code_file=ML.COPY, code_sha256=ML.code_files(), recorded_sha256=recorded_files(),
        manifest_sha256=manifest_sha, data_manifest_path=str(manifest),
        reserved_shards=ML.reserved_shards(work_dir / "data" / "fineweb10B"),
        job_id=str(job_id), retry_of=retry_run, retry_of_job=retry_of, precheck_lines=lines,
        status="running", status_note=None, status_detail=None, host=host, hostname=host, cap_h=cap_h,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver, software=versions, pip_freeze_path=str(pip_freeze),
        pip_freeze_sha256=sha256_file(pip_freeze), work_dir=str(work_dir), sweep_out=str(work_dir / "sweep"),
        console_path=str(work_dir / "console.txt"), stderr_path=str(work_dir / "stderr.txt"),  # revision 1 item 1
        # null: stage 0's probe_out is the observation code's output; a value would send finish_path to probe_status
        probe_out=None, probe_steps=None, probe_stop_step=None,
        torchinductor_cache_dir=inductor_cache, triton_cache_dir=triton_cache,
        start_time=now_text(), start_epoch=time.time(), end_time=None, elapsed_s=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, torchrun_exit_code=None,
        stopped_cap=None, stopped_by_hand=None, final_step=None, final_val_loss=None, final_val_loss_full=None,
        final_train_time_s=None, n_val_points=None, trials_in_log=None, consumed_tokens=None,
        consumed_tokens_lower_bound=None, discarded_tokens=None, hparams=None, hparams_match=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        **{k: None for k in RESULT_FIELDS},
        closed_sha256=None, closed_path=None, closed_members=None,
        wandb_run_name=rid, wandb_group=GROUP, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def start(ledger_dir, rec):
    """As track3_muonh_ledger.start (its write refuses the closed fields), for a time run_id only."""
    ledger_path(ledger_dir, rec["run_id"])
    return ML.start(ledger_dir, rec)


# ----------------------------------------------------------------------------- finish

def hparams_values(rec):
    """hparams.json of the copy and whether its setting, batch and row are the run's."""
    used = ML.read_json(Path(rec["sweep_out"]) / "hparams.json") if rec.get("sweep_out") else None
    if not isinstance(used, dict):
        rec.update(hparams=None, hparams_match=None)
        return
    keep = ("setting", "batch_tokens", "row", "groups", "table_sha256", "cbs_sha256", "muonh_config")
    rec["hparams"] = {k: used.get(k) for k in keep}
    rec["hparams_match"] = (used.get("setting") == rec["setting"] and used.get("batch_tokens") == rec["batch_tokens"]
                            and used.get("row") == rec["hparams_row"])


def finish(ledger_dir, rid, torchrun_exit=None, stopped_cap=False, by_hand=False, not_started=False):
    """complete, failed or stopped from the Track 3 log (finish_path of track3_sweep_ledger, statuses mapped as
    stage 0's); returns (run_id, status). not_started: the job stopped before it started the copy (revision 1 item 2),
    so there is no Track 3 log to read; the run is stopped by the time limit, status_detail not_started."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rid} has status {rec['status']}, not running; it is not changed")
    if not_started:
        if torchrun_exit is not None or stopped_cap or by_hand:
            raise LedgerError("--not-started takes no --torchrun-exit, --stopped-cap or --stopped")
        # the job makes console.txt when it starts the copy, and the copy makes logs/
        started = [p for p in (Path(rec["console_path"]), Path(rec["work_dir"]) / "logs") if p.exists()]
        if started:
            raise LedgerError(f"{rid}: {[str(p) for p in started]} exist, so the copy was started; finish it with "
                              "--torchrun-exit")
    elif torchrun_exit is None and not by_hand:
        raise LedgerError("--torchrun-exit is required (it may be left out only with --stopped or --not-started)")

    def more(rec):
        if not_started:
            rec.update(status="stopped", status_detail="not_started", status_note=NOT_STARTED, stopped_by_hand=False,
                       stopped_cap=True)
        else:
            ML.map_status(rec, by_hand)
            rec["stopped_cap"] = bool(stopped_cap)
        summary = ML.read_json(Path(rec["sweep_out"]) / "summary.json") or {}
        plan = summary.get("shard_plan") or {}
        rec.update(final_val_loss_full=summary.get("final_val_loss"), discarded_tokens=plan.get("discarded_tokens"))
        hparams_values(rec)
        rec["consumed_tokens"], rec["consumed_tokens_lower_bound"] = ML.consumed_tokens(rec)
        bad = ML.closed_keys(rec)
        if bad:
            raise LedgerError(f"{rec['run_id']}: closed fields {bad} (decision 12); nothing is written")

    SL.finish_path(path, torchrun_exit, stopped_cap or by_hand or not_started, more=more)
    return rid, read_ledger(path)["status"]


# ----------------------------------------------------------------------------- after finish

def sacct_rows(text):
    """[{job_id, job_name, state, start, end, nodes}] of `sacct -X -P -n --format=JobID,JobName,State,Start,End,
    NodeList` rows."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != len(SACCT_FIELDS):
            raise LedgerError(f"a sacct row has {len(fields)} fields, {len(SACCT_FIELDS)} expected: {line!r}")
        out.append(dict(zip(SACCT_FIELDS, fields)))
    return out


def record(ledger_dir, rid, **fields):
    """The results after finish, each written once. blind_path without blind_gate_ok reads it from that output (false
    if it cannot be read); time_table_path writes time_table_sha256 of that file."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    given = {k: v for k, v in fields.items() if v is not None}
    unknown = sorted(set(given) - set(RESULT_FIELDS))
    if unknown:
        raise LedgerError(f"record takes {RESULT_FIELDS}, not {unknown}")
    if "time_table_sha256" in given:
        raise LedgerError("time_table_sha256 is computed from --time-table-path, not given")
    if "blind_path" in given and "blind_gate_ok" not in given:
        out = ML.read_json(given["blind_path"])
        given["blind_gate_ok"] = isinstance(out, dict) and out.get("gate_ok") is True
    if "blind_gate_ok" in given and not isinstance(given["blind_gate_ok"], bool):
        raise LedgerError(f"blind_gate_ok must be true or false, not {given['blind_gate_ok']!r}")
    if "time_table_path" in given:
        given["time_table_sha256"] = sha256_file(given["time_table_path"])
    if "other_jobs" in given and not isinstance(given["other_jobs"], list):
        raise LedgerError(f"other_jobs must be a list, not {given['other_jobs']!r}")
    done = sorted(k for k in given if rec.get(k) is not None)
    if done:
        raise LedgerError(f"{rid}: {done} are written already; nothing is changed")
    rec.update(given)
    ML.write(path, rec)
    return {k: rec[k] for k in given}


def close(ledger_dir, rid):
    """<run dir>/closed.tgz of the closed files of SWEEP_OUT (cbs_probe.jsonl of a probe run, metrics.jsonl of every
    run; the files are kept) and its SHA-256 in closed_sha256, as track3_muonh_ledger.close."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    if rec.get("closed_sha256"):
        raise LedgerError(f"{rid} is closed already ({rec['closed_path']})")
    sweep = Path(rec["sweep_out"])
    files = [sweep / n for n in ML.CLOSED_FILES if (sweep / n).is_file()]
    if not files:
        raise LedgerError(f"none of {ML.CLOSED_FILES} is in {sweep}")
    out = Path(rec["work_dir"]) / "closed.tgz"
    with tarfile.open(out, "x:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"{sweep.name}/{f.name}")
    rec.update(closed_path=str(out), closed_sha256=sha256_file(out),
               closed_members=[dict(name=f"{sweep.name}/{f.name}", bytes=f.stat().st_size, sha256=sha256_file(f))
                               for f in files])
    ML.write(path, rec)
    return dict(closed_path=rec["closed_path"], closed_sha256=rec["closed_sha256"])


def add_note(ledger_dir, rid, text):
    if not text or not text.strip():
        raise LedgerError("--text must say what is noted")
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    rec["status_note"] = text if not rec.get("status_note") else f"{rec['status_note']}; {text}"
    ML.write(path, rec)
    return rec["status_note"]


def invalidate(ledger_dir, rid, reason):
    """Mark one ledger invalid (nothing else changes, no file is removed), then tag its W&B run invalid. A ledger
    still running is refused: finish --stopped first."""
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the run cannot be used")
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is running; close it first: finish --run-id {rid} --stopped")
    if "invalid" in rec:
        raise LedgerError(f"{rid} is marked already; nothing is written")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        raise LedgerError(f"{tmp} exists; nothing is written")
    rec.update(invalid=True, invalid_reason=reason, invalidated_at=now_text())
    # as track3_muonh_ledger.invalidate: the record as read plus three keys
    with open(tmp, "x") as f:
        f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"invalid: {path}")
    return path, SL.add_wandb_tag([rid])


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run-id")
    p.add_argument("--batch", required=True, type=int)
    p.add_argument("--job-id", required=True)
    sub.add_parser("cap-h")
    p = sub.add_parser("precheck")
    p.add_argument("--retry-of", default="")
    p.add_argument("--ledger-dir", required=True)
    st = sub.add_parser("start")
    st.add_argument("--batch", required=True, type=int)
    for name in ("--job-id", "--ledger-dir", "--work-dir", "--commit", "--gpu-model", "--manifest", "--versions",
                 "--pip-freeze", "--host"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    for name in ("--retry-of", "--gpu-memory", "--gpu-driver", "--inductor-cache-dir", "--triton-cache-dir"):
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
    for name in ("--blind-exit", "--blind-path", "--steps-exit", "--steps-path", "--probe-seconds-exit",
                 "--probe-seconds-path", "--time-table-path", "--tree-clean-at-end", "--other-jobs-file"):
        re_.add_argument(name, default="")
    for name in ("close", "add-note"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--ledger-dir", required=True)
        if name == "add-note":
            p.add_argument("--text", required=True)
    inv = sub.add_parser("invalidate")
    inv.add_argument("run_id")
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run-id":
            print(run_id(args.batch, args.job_id))
        elif args.cmd == "cap-h":
            print(cap_hours())
        elif args.cmd == "precheck":
            print("\n".join(precheck(args.ledger_dir, args.retry_of or None)))
        elif args.cmd == "start":
            import os
            rec = start_record(args.ledger_dir, args.batch, args.job_id, args.commit, args.gpu_model, args.cap_h,
                               args.manifest, parse_versions(args.versions), args.pip_freeze, args.work_dir,
                               args.host, env=ML.parse_env(args.env), retry_of=args.retry_of or None,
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
            # the job reads the last word for the condition to go on (revision 1 item 6)
            match = read_ledger(ledger_path(args.ledger_dir, rid)).get("hparams_match")
            print(f"run {rid} {status} hparams_match {json.dumps(match)}")
        elif args.cmd == "record":
            other = sacct_rows(Path(args.other_jobs_file).read_text()) if args.other_jobs_file else None
            got = record(args.ledger_dir, args.run_id, blind_exit=ML.optional_int(args.blind_exit),
                         blind_path=args.blind_path or None, steps_exit=ML.optional_int(args.steps_exit),
                         steps_path=args.steps_path or None,
                         probe_seconds_exit=ML.optional_int(args.probe_seconds_exit),
                         probe_seconds_path=args.probe_seconds_path or None,
                         time_table_path=args.time_table_path or None,
                         tree_clean_at_end=ML.yes_no(args.tree_clean_at_end), other_jobs=other)
            print(f"recorded {args.run_id}: {json.dumps(got, sort_keys=True)}")
        elif args.cmd == "close":
            got = close(args.ledger_dir, args.run_id)
            print(f"closed {args.run_id}: {got['closed_path']} sha256 {got['closed_sha256']}")
        elif args.cmd == "add-note":
            print(f"status_note: {add_note(args.ledger_dir, args.run_id, args.text)}")
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.run_id, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
