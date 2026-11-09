"""Ledger records of exp03 TODO12, the MuonW / MuonH / Muon comparison (spec 14-1 sec. 7, todo/todo12.md). Standard
library only, so that the login node can read them too; scripts/track3_ledger.py and scripts/track3_sweep_ledger.py
are imported, not changed.

One run = one file, $PROJECT/ledger/runs/<run_id>.json (CLAUDE.md sec. 6).
    s1-plan                 the 17 sub-runs of the stage 1 check job, one per line, in the order the job runs them
    s1-env --sub-run <s> --run-dir <dir> --job-id <job> --project <dir>
                            the environment of one sub-run, one KEY=VALUE per line (the job runs it with exactly these)
    s1-precheck [--retry-of-job <job>]
                            before a stage 1 job: no valid stage 1 ledger, unless <job> is the latest valid stage 1 job
                            and did not complete (retry is for a job that did not run to its end, never for its values)
    start --sub-run <s> ... the ledger of one sub-run with status running and every required field filled; refused if
                            a field is empty, the working tree is not clean, the time limit is not CAP_H or the file
                            exists
    finish --run-id <id> --torchrun-exit <code> [--stopped-cap]
                            the values after the run: status complete or failed, the time-limit mark, the probe saves,
                            hparams.json, the initial weights' SHA-256, the rows of the matrix record, the save lines. A
                            required field the run did not produce makes the run failed and is named in missing_outputs,
                            so that no required field is left empty without a reason (protocol sec. 13.2)
    invalidate --job <job> --reason <text>
                            marks every TODO12 ledger of the job invalid (nothing removed) and tags its W&B runs
                            invalid; a training ledger (stage 2 or 3) only while no job of its stage and test is in
                            squeue -u $USER (spec 14-3 revision 3, R14; refused if the queue cannot be read), and the
                            ledger of a stage 3-1 condition's run only while no job of its condition (method, B, beta)
                            is (spec 14-4 sec. 6)
    run-id --sub-run <s> --job-id <job>     cap-h

The training runs of stage 2 on, one run per job of todo12_train.sbatch (spec 14-3 sec. 4). A run is named by its
identity: --stage --test --method --setting --seed --batch-tokens --train-steps --record-matrix [--mu] [--lr-mult]
[--save-steps] (stage 2 refuses --mu, --lr-mult, --save-steps and a record off).
    train-code-check --stage <2|3>
                            the seven files training reads against the stage's table: TRAIN_CODE_SHA256 for stage 2
                            (spec 14-3 sec. 1), TRAIN_CODE_SHA256_S3 for stage 3 (spec 14-4 sec. 4)
    train-run-id ...        the run_id (at most 64 characters)
    train-env <identity> --run-dir <dir> --job-id <job> --project <dir>
                            the run's environment, one KEY=VALUE per line (the job runs it with exactly these)
    train-precheck <identity> [--retry-of-job <job>]
                            no valid ledger of the same identity; a retry only of that identity's latest valid run and
                            only if (spec 14-3 revision 1, R1) its status is not complete, step K is seen nowhere
                            (revision 2, R8: the ledger's final_step and final_val_loss_text, the Track 3 log,
                            <SWEEP_OUT>/metrics.jsonl, the Slurm output logs/<job name>-<job id>.out; one of them that
                            should be there and cannot be read refuses too), it did not diverge (the ledger's mark, and
                            no NaN or Inf in the log's val lines, read from the log even if train-finish did not run)
                            and its job is not in the queue; at most MAX_RETRIES + 1 runs of one identity, valid and
                            invalid, in the method's generation (revision 4, R19; the same without a retry), and for a
                            stage 3-1 condition's run in the condition's generation (spec 14-4 sec. 6). The reason
                            (time limit, node failure, ...) is printed only and never decides (T11)
    train-start <identity> ...
                            the ledger with status running and every required field filled; refused unless
                            SLURM_CLUSTER_NAME is EXPECTED_CLUSTER, which becomes cluster (R10); SLURM_JOB_ID and the
                            run's environment (env_snapshot, R7: no value of a name with KEY, TOKEN, SECRET or PASSWORD)
                            are recorded; seed_role is development for a stage 3-1 run (spec 14-4 sec. 4), else repeat
    train-finish --run-id <id> --torchrun-exit <code> --run-check <json> [--stopped-cap] [--tree-changed <head>
                 [--tree-note <text>]]
                            complete or failed, the reasons in status_note and missing_outputs; the record check's
                            result in run_check_ok (the status does not depend on it), false too if summary.json's config
                            or hparams.json's cmp.config differ from the ledger's identity (R12); refused unless
                            SLURM_JOB_ID is the ledger's job_id (R10)
    train-list --stage <s> --test <t>
                            the training ledgers of a stage and test, one per line: valid|invalid, job, method, seed,
                            status, run_id (for the submit script)
    train-blocked --stage <s> --test <t>
                            '<method> <why>' for each method whose seeds missing, retry and the check after the answer
                            must not submit (revision 3, R14; revision 4, R16, R20): an invalid run of it reached step
                            K or diverged and a valid run of it started before the latest such invalidated_at (or that
                            time cannot be read)
    train-cluster           EXPECTED_CLUSTER, which the submit script compares with scontrol's ClusterName (R18)

run_id (proposal P7): exp03-step6-muoncmp-s1_check_<sub-run>_j<jobid> for the stage 1 check job (B, K and the seed are
in the ledger); exp03-step6-muoncmp-s<stage>_<test>_<method>_B<batch tokens>_K<steps>_s<seed>_j<jobid> for the training
runs of stage 2 on (train_run_id), whose <test> has at most 7 characters (revision 1, R3). Both stop above 64
characters.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_log  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    GPU_MEMORY_CSV, LedgerError, check_required, gpu_memory, now_text, parse_versions, read_ledger, sha256_file,
    write_ledger,
)

REPO = Path(__file__).resolve().parent.parent
EXPERIMENT, TODO, CLUSTER = "exp03", "todo12", "bridges2"
MAX_ID = 64
MAX_TEST = 7  # spec 14-1 revision 1, R3: the <test> of a training run's name
GROUP_PREFIX = "exp03-step6-muoncmp-s"  # + the stage
STAGE1, ROLE1, JOB_NAME1 = 1, "step6_muoncmp_s1_check", "exp03-todo12-s1-check"
# spec 14-1 revision 3, R19 (was 4) [guess, sec. 14]: about 2.3-3 h expected (2.3 h without the 17 W&B uploads);
# SU are counted from the elapsed time, so the longer limit costs nothing unless it is used (12 SU at most)
CAP_H = 6
MODEL_PARAMETERS = SL.MODEL_PARAMETERS  # the same model as #36 and #37
COPIES = {"w": "scripts/track3_cmp_w.py", "h": "scripts/track3_cmp_h.py"}
PAIR_OF = {"muonw": "w", "muon1": "w", "muonh": "h", "muon2": "h"}
RECORD_OF = {"w": "rec36", "h": "rec37"}  # the method name of the rec setting: <method>_rec36 or <method>_rec37
# Spec 14-1 sec. 7: the code files whose SHA-256 the ledger keeps (with the run's copy)
CODE = ("scripts/track3_cmp_common.py", "scripts/track3_cmp_hparams.py", "scripts/track3_sweep_common.py",
        "scripts/track3_cbs_probe.py", "scripts/track3_cbs_estimators.py", "scripts/track3_probe.py",
        "scripts/track3_probe_compare.py", "scripts/track3_log.py")
PROBE = "scripts/track3_probe.py"
STATUSES = ("running", "complete", "failed")

# Spec 14-1 sec. 8: the settings every stage 1 sub-run shares
S1_SETTING, S1_B, S1_K = "rec", 524288, 3250
S1_RECORD_TOKENS = 13_107_200
EVAL_DET, EVAL_PROD = 13_107_200, 65_536_000  # det: every 25 steps (the record's flush runs too); prod: every 125
CUBLAS = ":4096:8"
S1_SAVE_STEP = 250


def _sub(name, method, mode, seed, record, restore, probe_steps, save, tests):
    return dict(name=name, method=method, mode=mode, seed=seed, record=record, restore=restore,
                probe_steps=probe_steps, save=save, tests=tests)


# Spec 14-1 sec. 8, the table of the 17 sub-runs, in the order the job runs them
S1_SUBRUNS = (
    _sub("det-muonw", "muonw", "det", 0, True, False, (0, 1, 50), False, "ctl B1 B2 B3 B4 B5"),
    _sub("det2-muonw", "muonw", "det", 0, True, False, (0, 1, 50), False, "ctl"),
    _sub("det-muon1", "muon1", "det", 0, True, False, (0, 1, 50), False, "B1 B2 B3"),
    _sub("det-muonh", "muonh", "det", 0, True, False, (0, 1, 50), False, "ctl B1 B2 B3 B4 B5"),
    _sub("det2-muonh", "muonh", "det", 0, True, False, (0, 1, 50), False, "ctl"),
    _sub("det-muon2", "muon2", "det", 0, True, False, (0, 1, 50), False, "B1 B2 B3"),
    _sub("rst-muon1", "muon1", "det", 0, True, True, (0, 1, 50), False, "B4"),
    _sub("rst-muon2", "muon2", "det", 0, True, True, (0, 1, 50), False, "B4"),
    _sub("norec-muonw", "muonw", "det", 0, False, False, (0, 1, 50), False, "B5"),
    _sub("norec-muonh", "muonh", "det", 0, False, False, (0, 1, 50), False, "B5"),
    _sub("seed1-muonw", "muonw", "det", 1, True, False, (0,), False, "B1"),
    _sub("short-muonw", "muonw", "prod", 0, True, False, (250,), True, "B6 B7 14-2"),
    _sub("short-muon1", "muon1", "prod", 0, True, False, (250,), True, "B6 14-2"),
    _sub("short-muonh", "muonh", "prod", 0, True, False, (250,), True, "B6 B7 14-2"),
    _sub("short-muon2", "muon2", "prod", 0, True, False, (250,), True, "B6 14-2"),
    _sub("shortnorec-muonw", "muonw", "prod", 0, False, False, (250,), False, "B7"),
    _sub("shortnorec-muonh", "muonh", "prod", 0, False, False, (250,), False, "B7"),
)
S1_BY_NAME = {s["name"]: s for s in S1_SUBRUNS}
# Spec 14-1 sec. 14 [guess]: det about 6 min each (seed1 stops at s = 0), prod about 9-11 min each
ESTIMATED_GPU_HOURS = dict(det=0.1, prod=0.19)


def group(stage):
    return f"{GROUP_PREFIX}{stage}"


def method_name(method, setting):
    """The ledger's method: <method>_rec36 / _rec37 for the records' settings, <method>_dang for Dang et al.'s."""
    if method not in PAIR_OF:
        raise LedgerError(f"unknown method {method!r} (only {', '.join(PAIR_OF)})")
    if setting == "rec":
        return f"{method}_{RECORD_OF[PAIR_OF[method]]}"
    if setting == "dang":
        return f"{method}_dang"
    raise LedgerError(f"unknown setting {setting!r} (rec or dang)")


def _checked(rid):
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def s1_run_id(sub_run, job):
    if sub_run not in S1_BY_NAME:
        raise LedgerError(f"unknown stage 1 sub-run {sub_run!r} (only {', '.join(S1_BY_NAME)})")
    return _checked(f"{group(STAGE1)}_check_{sub_run}_j{job}")


def train_run_id(stage, test, method, batch, steps, seed, job):
    """The run_id of a training run of stage 2 on (spec 14-1 sec. 7); <test> has at most MAX_TEST characters
    (revision 1, R3), so that the longest name, B131072_K52000 or B2097152_K3252 with an 8-digit job id, fits 64."""
    if len(test) > MAX_TEST:
        raise LedgerError(f"the test name {test!r} has {len(test)} characters, at most {MAX_TEST} (spec 14-1 R3)")
    if method not in PAIR_OF:
        raise LedgerError(f"unknown method {method!r} (only {', '.join(PAIR_OF)})")
    return _checked(f"{group(stage)}_{test}_{method}_B{batch}_K{steps}_s{seed}_j{job}")


S1_RUN_ID = re.compile(rf"^{group(STAGE1)}_check_(?P<sub>[a-z0-9-]+)_j(?P<job>[0-9]+)$")


def s1_env(sub_run, run_dir, job_id, project):
    """{variable: value} of one stage 1 sub-run (spec 14-1 sec. 8). The job runs the sub-run with exactly these (and
    removes every other SWEEP_*, PROBE_*, CMP_* and CUBLAS_WORKSPACE_CONFIG)."""
    s = S1_BY_NAME.get(sub_run)
    if s is None:
        raise LedgerError(f"unknown stage 1 sub-run {sub_run!r} (only {', '.join(S1_BY_NAME)})")
    run = Path(run_dir)
    det = s["mode"] == "det"
    env = dict(
        SWEEP_BATCH_TOKENS=str(S1_B), SWEEP_TRAIN_STEPS=str(S1_K), SWEEP_RECORD="1",
        SWEEP_RECORD_TOKENS=str(S1_RECORD_TOKENS), SWEEP_EVAL_TOKENS=str(EVAL_DET if det else EVAL_PROD),
        SWEEP_OUT=str(run / "sweep"),
        CMP_METHOD=s["method"], CMP_SETTING=S1_SETTING, CMP_SEED=str(s["seed"]),
        CMP_RECORD_MATRIX="1" if s["record"] else "0", CMP_RESTORE="1" if s["restore"] else "0",
        PROBE_TARGET=str(REPO / COPIES[PAIR_OF[s["method"]]]), PROBE_OUT=str(run / "probe"),
        PROBE_STEPS=",".join(map(str, s["probe_steps"])), PROBE_STOP=str(max(s["probe_steps"])),
        PROBE_DETERMINISTIC="1" if det else "0",
        TORCHINDUCTOR_CACHE_DIR=str(run / "inductor_cache"), TRITON_CACHE_DIR=str(run / "triton_cache"),
    )
    if det:
        env.update(PROBE_SEED=str(s["seed"]), CUBLAS_WORKSPACE_CONFIG=CUBLAS)
    if s["save"]:
        env.update(SWEEP_SAVE_STEPS=str(S1_SAVE_STEP),
                   SWEEP_SAVE_DIR=str(Path(project) / "checkpoints" / s1_run_id(sub_run, job_id)))
    return env


def code_files(copy):
    return {rel: sha256_file(REPO / rel) for rel in (copy, *CODE)}


def code_digest(copy):
    h = hashlib.sha256()
    for rel in (copy, *CODE):
        h.update(rel.encode() + b"\0" + (REPO / rel).read_bytes())
    return h.hexdigest()


def tree_is_clean():
    out = subprocess.run(["git", "-C", str(REPO), "--no-optional-locks", "status", "--porcelain"],
                         capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


# ----------------------------------------------------------------------------- the records

def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP_PREFIX}*_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("todo") == TODO:
            out.append(rec)
    return out


def s1_jobs(ledger_dir, valid_only=True):
    """{job id: [records]} of the stage 1 check jobs."""
    jobs = {}
    for r in load_all(ledger_dir):
        if r.get("stage") == STAGE1 and r.get("role") == ROLE1 and not (valid_only and SL.is_invalid(r)):
            jobs.setdefault(r["job_id"], []).append(r)
    return jobs


def s1_complete(recs):
    return (sorted(r["sub_run"] for r in recs) == sorted(S1_BY_NAME)
            and all(r.get("status") == "complete" for r in recs))


def s1_precheck(ledger_dir, retry_of_job=None):
    """Lines to print; LedgerError if a stage 1 job may not be submitted (spec 14-1 sec. 8)."""
    jobs = s1_jobs(ledger_dir)
    if not retry_of_job:
        if jobs:
            raise LedgerError(f"valid stage 1 ledgers exist (jobs {', '.join(sorted(jobs, key=int))}); a job that "
                              "did not complete is retried with todo12_s1_submit.sh retry <jobid>")
        return ["no valid stage 1 ledger"]
    if not re.fullmatch(r"[0-9]+", str(retry_of_job)):
        raise LedgerError(f"the job retried must be a job id, not {retry_of_job!r}")
    if not jobs:
        raise LedgerError("there is no valid stage 1 job to retry")
    last = max(jobs, key=int)
    if last != str(retry_of_job):
        raise LedgerError(f"job {retry_of_job} is not the latest valid stage 1 job ({last}); nothing to retry")
    if s1_complete(jobs[last]):
        raise LedgerError(f"stage 1 job {last} completed every sub-run; there is nothing to retry")
    states = ",".join(f"{r['sub_run']}={r['status']}" for r in sorted(jobs[last], key=lambda r: r["sub_run"]))
    return [f"retry of stage 1 job {last} ({len(jobs[last])} of {len(S1_SUBRUNS)} ledgers: {states})"]


# Spec 14-1 sec. 7: the fields that must not be empty at start (with the protocol's REQUIRED_AT_START) and those that
# finish fills from the run
REQUIRED_CMP = (
    "experiment", "todo", "stage", "role", "method", "wandb_group", "run_id", "job_id", "job_name", "cluster",
    "hostname", "gpu_name", "torch_version", "cuda_version", "triton_version", "pip_freeze_sha256", "manifest_sha256",
    "commit", "tree_clean", "code_sha256", "env", "deterministic", "cache_dirs", "cap_h", "start_time",
    "sub_run", "batch_tokens", "train_steps", "probe_steps", "probe_stop_step", "work_dir", "probe_out", "sweep_out",
)
REQUIRED_AT_FINISH = ("status", "end_time", "elapsed_s", "torchrun_exit_code", "stopped_cap", "hparams",
                      "init_sha256", "matrix_rows")
RUN_OUTPUTS = ("hparams", "init_sha256", "matrix_rows")  # empty only for a run that did not make them (failed)


def empty(v):
    return v is None or v == "" or v == {} or v == []


def check_cmp_required(rec, names):
    missing = [k for k in names if k not in rec or (empty(rec[k]) and not isinstance(rec[k], bool))]
    if missing:
        raise LedgerError(f"{rec.get('run_id')}: required ledger fields are empty: {missing} (protocol sec. 13.2)")


def start_record(sub_run, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host,
                 project, retry_of_job=None, gpu_memory=None, gpu_driver=None, job_name=JOB_NAME1, tree_clean=None):
    s = S1_BY_NAME.get(sub_run)
    if s is None:
        raise LedgerError(f"unknown stage 1 sub-run {sub_run!r} (only {', '.join(S1_BY_NAME)})")
    if cap_h != CAP_H:
        raise LedgerError(f"the time limit is {CAP_H} h (spec 14-1 sec. 8), not {cap_h}")
    if job_name != JOB_NAME1:
        raise LedgerError(f"the job name is {JOB_NAME1}, not {job_name}")
    if retry_of_job and not re.fullmatch(r"[0-9]+", str(retry_of_job)):
        raise LedgerError(f"--retry-of-job must be a job id, not {retry_of_job!r}")
    work_dir = Path(work_dir)
    if work_dir.name != sub_run:
        raise LedgerError(f"the run directory of {sub_run} must end in /{sub_run}, not {work_dir}")
    clean = tree_is_clean() if tree_clean is None else tree_clean
    if clean is not True:
        raise LedgerError("the working tree is not clean (git status --porcelain is not empty)")
    if not isinstance(versions, dict):
        raise LedgerError("versions must be a JSON object")
    rid = s1_run_id(sub_run, job_id)
    pair = PAIR_OF[s["method"]]
    copy = COPIES[pair]
    env = s1_env(sub_run, work_dir, job_id, project)
    digest = code_digest(copy)
    stop = max(s["probe_steps"])
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE1, method=method_name(s["method"], S1_SETTING),
        horizon_ot=f"track3_K{S1_K}_stop_s{stop}", global_sequences=S1_B // 1024, tokens_per_update=S1_B,
        seed_role="check", seed=s["seed"], model_parameters=MODEL_PARAMETERS, planned_tokens=stop * S1_B,
        gpu_model=gpu_model, gpu_count=1, estimated_gpu_hours=ESTIMATED_GPU_HOURS[s["mode"]], hard_gpu_hour_cap=cap_h,
        data_manifest_hash=sha256_file(manifest), optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT,
        todo=TODO, stage=STAGE1, sub_run=sub_run, tests=s["tests"], pair=pair, cmp_method=s["method"],
        setting=S1_SETTING, mode=s["mode"], deterministic=s["mode"] == "det", record_matrix=s["record"],
        restore=s["restore"], batch_tokens=S1_B, train_steps=S1_K, probe_steps=list(s["probe_steps"]),
        probe_stop_step=stop, save_steps=[S1_SAVE_STEP] if s["save"] else [],
        save_dir=env.get("SWEEP_SAVE_DIR"), wandb_group=group(STAGE1), job_id=str(job_id), job_name=job_name,
        cluster=CLUSTER, hostname=host, host=host, gpu_name=gpu_model, gpu_memory_total=gpu_memory,
        gpu_driver=gpu_driver, software=versions, torch_version=versions.get("torch"),
        cuda_version=versions.get("cuda"), triton_version=versions.get("triton"),
        pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze), data_manifest_path=str(manifest),
        manifest_sha256=sha256_file(manifest), commit=commit, tree_clean=clean, code_file=copy,
        code_sha256=code_files(copy), env=env,
        cache_dirs=dict(inductor=env["TORCHINDUCTOR_CACHE_DIR"], triton=env["TRITON_CACHE_DIR"]), cap_h=cap_h,
        retry_of_job=str(retry_of_job) if retry_of_job else None, work_dir=str(work_dir), probe_out=env["PROBE_OUT"],
        sweep_out=env["SWEEP_OUT"], status="running", status_note=None, start_time=now_text(), start_epoch=time.time(),
        end_time=None, elapsed_s=None, torchrun_exit_code=None, stopped_cap=None, diverged=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, probe_saved=None,
        probe_stopped_at=None, final_step=None, final_val_loss=None, final_train_time_s=None, n_val_points=None,
        hparams=None, init_sha256=None, matrix_rows=None, matrix_file_bytes=None, saves=[], missing_outputs=[],
        wandb_run_name=rid, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    check_cmp_required(rec, REQUIRED_CMP)
    return rec


def start(ledger_dir, rec):
    return SL.start(ledger_dir, rec)


def _matrix_rows(rec):
    """(rows, file bytes, problem or None) of the matrix record; 0 rows for a run with the record off."""
    out = Path(rec["sweep_out"])
    meta, data = out / "matrix_geometry.json", out / "matrix_geometry.f64"
    if not rec["record_matrix"]:
        if meta.exists() or data.exists():
            return None, None, "the record is off, but matrix_geometry files exist"
        return 0, 0, None
    try:
        m = json.loads(meta.read_text())
    except (OSError, ValueError) as e:
        return None, None, f"{meta} cannot be read: {type(e).__name__}: {e}"
    size = data.stat().st_size if data.is_file() else None
    if size != m.get("rows", -1) * m.get("values_per_row", 0) * 8:
        return None, size, f"{data} has {size} bytes, {m.get('rows')} rows x {m.get('values_per_row')} x 8 expected"
    return m["rows"], size, None


def finish(path, torchrun_exit, stopped_cap):
    """The end of the sub-run whose ledger is path; returns (run_id, status)."""
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    work = Path(rec["work_dir"])
    end, end_epoch = now_text(), time.time()
    logs, trial, note, matches, n_trials = SL.read_log(work, rec["code_file"])
    diverged = False
    if note is not None:
        status = "failed"
    else:
        state, note, saved, stopped_at = SL.probe_status(rec, trial, stopped_cap)
        rec.update(probe_saved=saved, probe_stopped_at=stopped_at)
        diverged = state == "diverged"
        status = "complete" if state == "complete" and torchrun_exit == 0 else "failed"
        if state == "complete" and torchrun_exit != 0:
            note = f"every save is there, but torchrun exit {torchrun_exit}"
    if trial is not None and trial.points:
        last = trial.last()
        rec.update(final_step=last.step, final_val_loss=last.val_loss, final_train_time_s=last.train_time,
                   n_val_points=len(trial.points))
    if len(logs) == 1:
        rec.update(track3_log_path=str(logs[0]), track3_log_sha256=sha256_file(logs[0]))
    hp_path = Path(rec["sweep_out"]) / "hparams.json"
    missing = []
    try:
        rec["hparams"] = json.loads(hp_path.read_text())
        rec["init_sha256"] = (rec["hparams"].get("cmp") or {}).get("init_sha256")
        if not rec["init_sha256"]:
            missing.append(dict(field="init_sha256", why=f"{hp_path} has no cmp.init_sha256"))
    except (OSError, ValueError) as e:
        missing += [dict(field=k, why=f"{hp_path} cannot be read: {type(e).__name__}") for k in ("hparams",
                                                                                                "init_sha256")]
    rows, size, problem = _matrix_rows(rec)
    rec.update(matrix_rows=rows, matrix_file_bytes=size)
    if problem:
        missing.append(dict(field="matrix_rows", why=problem))
    if rec.get("save_steps"):
        rec["saves"] = SL.save_lines(rec)
    rec.update(end_time=end, elapsed_s=end_epoch - rec["start_epoch"], torchrun_exit_code=torchrun_exit,
               stopped_cap=bool(stopped_cap), diverged=diverged, code_in_log_matches=matches, trials_in_log=n_trials)
    for k in RUN_OUTPUTS:
        if empty(rec.get(k)) and not any(m["field"] == k for m in missing):
            missing.append(dict(field=k, why="not made by the run"))
    rec["missing_outputs"] = missing
    if missing and status == "complete":
        status = "failed"
        note = f"required outputs missing: {', '.join(m['field'] for m in missing)}"
    elif missing:
        note = f"{note}; missing: {', '.join(m['field'] for m in missing)}" if note else (
            f"missing: {', '.join(m['field'] for m in missing)}")
    if status == "failed" and torchrun_exit != 0 and note and "torchrun exit" not in note:
        note = f"{note}; torchrun exit {torchrun_exit}"
    rec.update(status=status, status_note=note)
    check_required(rec)
    check_cmp_required(rec, REQUIRED_CMP)
    check_cmp_required(rec, [k for k in REQUIRED_AT_FINISH if k not in {m["field"] for m in missing}])
    write_ledger(path, rec)
    return rec["run_id"], status


# ----------------------------------------------------------------------------- invalidate

def queue_job_names():
    """The names of this user's jobs in squeue (spec 14-3 revision 3, R14); LedgerError if squeue cannot tell."""
    user = os.environ.get("USER") or getpass.getuser()
    try:
        res = subprocess.run(["squeue", "-u", user, "-h", "-o", "%j"], capture_output=True, text=True)
    except OSError as e:
        raise LedgerError(f"squeue cannot be run ({type(e).__name__}: {e}); whether a job is in the queue is unknown")
    if res.returncode != 0:
        raise LedgerError(f"squeue -u {user} failed (exit {res.returncode}: {res.stderr.strip()}); whether a job is in "
                          "the queue is unknown")
    return [x.strip() for x in res.stdout.splitlines() if x.strip()]


def invalidate(ledger_dir, job, reason, queue_names=queue_job_names, queue_jobs=None):
    """Mark every TODO12 ledger of the job invalid (as scripts/track3_sweep_ledger.py invalidate, not changed). A
    training ledger (stage 2 or 3) is marked only while no job of its stage and test is in the queue (spec 14-3
    revision 3, R14): then every run of the generation it ends started before the mark, which the verdict and missing
    compare with. The ledger of a stage 3-1 condition's run is marked only while no job of the same condition (method,
    B and beta, told by the job's name and --comment) is in the queue (spec 14-4 sec. 6, V4), and the queue is then
    read with queue_jobs (squeue -o "%j|%k"). Stage 1's ledgers are marked as before."""
    job = str(job)
    if not re.fullmatch(r"[0-9]+", job):
        raise LedgerError(f"--job must be a job id, not {job!r}")
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the job cannot be used")
    paths = sorted(Path(ledger_dir).glob(f"{GROUP_PREFIX}*_*.json"))
    found = [(p, read_ledger(p)) for p in paths]
    found = [(p, r) for p, r in found if r.get("experiment") == EXPERIMENT and r.get("todo") == TODO
             and r.get("job_id") == job]
    if not found:
        raise LedgerError(f"no TODO12 ledger of job {job} in {ledger_dir}; nothing is written")
    names = sorted({train_job_name(r["stage"], r["test"]) for _, r in found
                    if is_train(r) and s31_condition(r) is None})
    s31 = [r for _, r in found if is_train(r) and s31_condition(r) is not None]
    if s31:
        try:
            queued = (queue_jobs or queue_name_comments)()
            jobs = [(n, s31_queue_condition(n, c)) for n, c in queued]
        except LedgerError as e:
            raise LedgerError(f"{e}; a stage 3-1 ledger is marked only when the jobs of its condition are known to be "
                              "out of the queue (spec 14-4 sec. 6); nothing is written")
        busy = sorted({n for r in s31 for n, c in jobs
                       if c == (r["cmp_method"], r["batch_tokens"], s31_beta(r["test"]))})
        if busy:
            raise LedgerError(f"a job of the same stage 3-1 condition is in the queue ({', '.join(busy)}; squeue -u "
                              "$USER); its ledgers are marked invalid only when no job of the condition waits or runs "
                              "(spec 14-4 sec. 6, V4); nothing is written")
    if names:
        try:
            queued = set(queue_names())
        except LedgerError as e:
            raise LedgerError(f"{e}; a training ledger is marked only when its stage's jobs are known to be out of the "
                              "queue (spec 14-3 revision 3, R14); nothing is written")
        busy = [n for n in names if n in queued]
        if busy:
            raise LedgerError(f"a {', '.join(busy)} job is in the queue (squeue -u $USER); a training ledger is marked "
                              "invalid only when no job of its stage and test waits or runs (spec 14-3 revision 3, "
                              "R14); nothing is written")
    done = [r["run_id"] for _, r in found if "invalid" in r]
    if done:
        raise LedgerError(f"already marked: {', '.join(done)}; nothing is written")
    stale = [str(p.with_name(p.name + ".tmp")) for p, _ in found if p.with_name(p.name + ".tmp").exists()]
    if stale:
        raise LedgerError(f"{', '.join(stale)} exist; nothing is written")
    when = now_text()
    for p, rec in found:
        # as read, plus three keys at its end: write_ledger would recompute nonfinite_fields
        rec.update(invalid=True, invalid_reason=reason, invalidated_at=when)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "x") as f:
            f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
        tmp.replace(p)
        print(f"invalid: {p}")
    return [p for p, _ in found], SL.add_wandb_tag([r["run_id"] for _, r in found])


# ----------------------------------------------------------------------------- training runs (spec 14-3 sec. 4)

# Spec 14-3 sec. 1: the files training reads, with the SHA-256 stage 1 tested (todo12.md stage 1, "結果の使い道").
# Stage 3's table is TRAIN_CODE_SHA256_S3 (spec 14-4 sec. 4). Stage 2's is not changed, so that stage 2's verdict can
# be made again in the same way.
TRAIN_CODE_SHA256 = {
    "scripts/track3_cmp_w.py": "fce8b6d80d8908ca49d852a2719b89f97d0953960511d425ede0e4345113a414",
    "scripts/track3_cmp_h.py": "965cd44233802e45d8f9a6a9124dc3ed6bc1edf44417056d1669b580522794aa",
    "scripts/track3_cmp_common.py": "c9e88a13f83d820e7ae11c21dce356f0d23d8233bf6ab8ed8ea22cdd102d4ea3",
    "scripts/track3_cmp_hparams.py": "4d8c38950c3142851ebe1645783d1a571229fe97cb238c0c16cd67d457eea67a",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
}
# Spec 14-4 sec. 3 and 4 (U13): the table with the rows of todo12.md stage 3-1 (U2, U3); the other six are stage 2's
TRAIN_CODE_SHA256_S3 = {
    **TRAIN_CODE_SHA256,
    "scripts/track3_cmp_hparams.py": "47e4cd354b32e5229acf2e1cf0eeb700ef882a433343bc8e6a9b5eb8f8f62a12",
}
TRAIN_CODE_BY_STAGE = {2: TRAIN_CODE_SHA256, 3: TRAIN_CODE_SHA256_S3}
TRAIN_STAGES = (2, 3)
# Spec 14-4 sec. 5 (U17, the review's S5): the tests of stage 3-1, which no other part of stage 3 uses. A condition's
# run is lr<beta><point>; the two runs checked against Dang et al. (E2) are dref.
S31_TEST = re.compile(r"lr(95|975|929)(c|n1|p1|n2|p2)")
DREF_TEST = "dref"
S31_JOB_PREFIX = "exp03-todo12-s3-"
SETTINGS = ("rec", "dang")
TEST_NAME = re.compile(r"[a-z0-9]{1,7}")  # spec 14-3 sec. 3: T12_TEST, 1-7 lower-case letters and digits
MB_TOKENS = 65536  # the batch tokens are a positive multiple of one microbatch (track3_sweep_common.MB_TOKENS)
MIN_K = 25
MAX_RETRIES = 2  # todo12.md stage 2 "判定": at most 2 retries of one seed (T11)
TRAIN_ROLE = "step6_muoncmp_s{stage}_{test}"
TRAIN_JOB_NAME = "exp03-todo12-s{stage}-{test}"
TRAIN_RUN_ID = re.compile(rf"^{GROUP_PREFIX}(?P<stage>[23])_(?P<test>[a-z0-9]{{1,7}})_(?P<method>muonw|muon1|muonh|muon2)"
                          r"_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_s(?P<seed>[0-9]+)_j(?P<job>[0-9]+)$")
# [guess] seconds per step at 1x with the record on (stage 1 B7, job 50181561: MuonW 1.1059 s, MuonH 1.1015 s),
# scaled by the batch, plus compile and evals; only the ledger's estimated_gpu_hours uses it
SECONDS_PER_STEP_1X, OVERHEAD_H = 1.106, 0.15
# The same rule as track3_cmp_common._NUMBER (CMP_MU, CMP_LR_MULT); that module needs torch, this one must not
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")
# Spec 14-3 revision 2, R10 [unverified]: the SLURM_CLUSTER_NAME train-start expects. It is checked before submitting
# on a Bridges-2 login node (scontrol show config | grep -i ClusterName); spec 14-3 is revised if it differs.
EXPECTED_CLUSTER = CLUSTER
# R8: the training job's Slurm output (#SBATCH --output=logs/%x-%j.out, relative to the repository root)
SLURM_OUT = "logs/{job_name}-{job_id}.out"
# R12: the eval and record intervals in tokens (track3_sweep_common's defaults, which train-env leaves as they are)
EVAL_TOKENS, RECORD_TOKENS = 65_536_000, 13_107_200
# R7: the variables train-start writes into env_snapshot, and the words that keep a variable's value out of it
SNAPSHOT_PREFIXES = ("TORCH", "PYTORCH", "NVIDIA", "CUDA", "LD_", "PYTHON", "OMP_", "WANDB_", "SLURM_")
SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
# Spec 14-3 sec. 4: the fields of a training run that must not be empty at start, and the keys that are always there
# but may be empty
REQUIRED_TRAIN = tuple(k for k in REQUIRED_CMP if k not in ("sub_run", "probe_steps", "probe_stop_step", "probe_out")
                       ) + ("test", "pair", "cmp_method", "setting", "seed", "lr_mult", "record_matrix", "cap_min",
                            "submit_commit", "gpu_memory_log")
KEYS_MAY_BE_EMPTY = ("mu", "retry_of", "save_steps")
REQUIRED_AT_FINISH_TRAIN = REQUIRED_AT_FINISH + ("run_check_ok", "run_check_path")


class TrainId(NamedTuple):
    """The identity of a training run (spec 14-3 sec. 4): two ledgers with equal TrainId are the same run."""
    stage: int
    test: str
    cmp_method: str
    setting: str
    batch_tokens: int
    train_steps: int
    seed: int
    mu: float | None
    lr_mult: float
    record_matrix: bool
    save_steps: tuple


def _number(name, text):
    if not _NUMBER.fullmatch(text):
        raise LedgerError(f"{name} must be a number, not {text!r}")
    v = float(text)
    if not math.isfinite(v):
        raise LedgerError(f"{name} must be finite, not {text!r}")
    return v


def train_id(stage, test, method, setting, seed, batch_tokens, train_steps, record_matrix, mu=None, lr_mult=None,
             save_steps=None):
    """TrainId of the job's inputs as text (the CMP_* and T12_* values; None or "" for one not given). LedgerError if
    one is missing, out of range or not known, and for stage 2 if CMP_MU, CMP_LR_MULT or T12_SAVE_STEPS is given or
    the record is off (spec 14-3 sec. 3)."""
    stage, seed, batch_tokens, train_steps = str(stage), str(seed), str(batch_tokens), str(train_steps)
    if stage not in ("2", "3"):
        raise LedgerError(f"the stage must be 2 or 3, not {stage!r}")
    st = int(stage)
    if not TEST_NAME.fullmatch(str(test)):
        raise LedgerError(f"the test name must be 1-7 lower-case letters and digits, not {test!r}")
    if method not in PAIR_OF:
        raise LedgerError(f"unknown method {method!r} (only {', '.join(PAIR_OF)})")
    if setting not in SETTINGS:
        raise LedgerError(f"unknown setting {setting!r} (only {', '.join(SETTINGS)})")
    if not re.fullmatch(r"0|[1-9][0-9]*", seed):
        raise LedgerError(f"the seed must be an integer >= 0 without leading zeros, not {seed!r}")
    if not re.fullmatch(r"[1-9][0-9]*", batch_tokens) or int(batch_tokens) % MB_TOKENS:
        raise LedgerError(f"the batch tokens must be a positive multiple of {MB_TOKENS}, not {batch_tokens!r}")
    if not re.fullmatch(r"[1-9][0-9]*", train_steps) or int(train_steps) < MIN_K:
        raise LedgerError(f"the number of steps must be an integer of at least {MIN_K}, not {train_steps!r}")
    K = int(train_steps)
    if str(record_matrix) not in ("0", "1"):
        raise LedgerError(f"the record of the matrices must be 0 or 1, not {record_matrix!r}")
    given = {name: v for name, v in (("CMP_MU", mu), ("CMP_LR_MULT", lr_mult), ("T12_SAVE_STEPS", save_steps))
             if v not in (None, "")}
    if st == 2 and given:
        raise LedgerError(f"stage 2 runs the records' settings: {', '.join(given)} must not be given")
    if st == 2 and str(record_matrix) != "1":
        raise LedgerError("stage 2 runs with the record of the matrices on (CMP_RECORD_MATRIX=1)")
    mu_v = None
    if "CMP_MU" in given:
        mu_v = _number("CMP_MU", given["CMP_MU"])
        if not 0 <= mu_v < 1:
            raise LedgerError(f"CMP_MU must be in [0, 1), not {mu!r}")
    lr_v = 1.0
    if "CMP_LR_MULT" in given:
        lr_v = _number("CMP_LR_MULT", given["CMP_LR_MULT"])
        if not lr_v > 0:
            raise LedgerError(f"CMP_LR_MULT must be positive, not {lr_mult!r}")
    saves = ()
    if "T12_SAVE_STEPS" in given:
        text = given["T12_SAVE_STEPS"]
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", text):
            raise LedgerError(f"T12_SAVE_STEPS must be comma-separated steps, not {text!r}")
        saves = tuple(int(x) for x in text.split(","))
        if list(saves) != sorted(set(saves)) or saves[-1] > K:
            raise LedgerError(f"T12_SAVE_STEPS must be ascending steps in 1..{K} without repeats, not {text!r}")
    return TrainId(st, str(test), method, setting, int(batch_tokens), K, int(seed), mu_v, lr_v,
                   str(record_matrix) == "1", saves)


def ledger_train_id(rec):
    """TrainId of a ledger as written by train_start_record (None where a field is missing)."""
    saves = rec.get("save_steps")
    return TrainId(rec.get("stage"), rec.get("test"), rec.get("cmp_method"), rec.get("setting"),
                   rec.get("batch_tokens"), rec.get("train_steps"), rec.get("seed"), rec.get("mu"), rec.get("lr_mult"),
                   rec.get("record_matrix"), tuple(saves) if isinstance(saves, list) else saves)


def train_role(stage, test):
    return TRAIN_ROLE.format(stage=stage, test=test)


def train_job_name(stage, test):
    return TRAIN_JOB_NAME.format(stage=stage, test=test)


def tid_run_id(tid, job):
    return train_run_id(tid.stage, tid.test, tid.cmp_method, tid.batch_tokens, tid.train_steps, tid.seed, job)


def train_env(tid, run_dir, job_id, project):
    """{variable: value} of one training run (spec 14-3 sec. 3). The job runs torchrun with exactly these (and removes
    every other SWEEP_*, PROBE_*, CMP_* and CUBLAS_WORKSPACE_CONFIG); SWEEP_EVAL_TOKENS and SWEEP_RECORD_TOKENS are not
    given, so the defaults 65,536,000 and 13,107,200 hold, and SWEEP_OUT is <run dir>/sweep by default."""
    run = Path(run_dir)
    env = dict(SWEEP_BATCH_TOKENS=str(tid.batch_tokens), SWEEP_TRAIN_STEPS=str(tid.train_steps), SWEEP_RECORD="1",
               CMP_METHOD=tid.cmp_method, CMP_SETTING=tid.setting, CMP_SEED=str(tid.seed),
               CMP_RECORD_MATRIX="1" if tid.record_matrix else "0")
    if tid.mu is not None:
        env["CMP_MU"] = repr(tid.mu)
    if tid.lr_mult != 1.0:
        env["CMP_LR_MULT"] = repr(tid.lr_mult)
    if tid.save_steps:
        env.update(SWEEP_SAVE_STEPS=",".join(map(str, tid.save_steps)),
                   SWEEP_SAVE_DIR=str(Path(project) / "checkpoints" / tid_run_id(tid, job_id)))
    env.update(TORCHINDUCTOR_CACHE_DIR=str(run / "inductor_cache"), TRITON_CACHE_DIR=str(run / "triton_cache"))
    return env


def train_code_files(copy):
    """{path: SHA-256} of the files a training run reads: the seven of spec 14-3 sec. 1 and the list of spec 14-1
    sec. 7 (the copy, track3_probe.py, track3_probe_compare.py, track3_log.py)."""
    return {rel: sha256_file(REPO / rel) for rel in dict.fromkeys((*TRAIN_CODE_SHA256, copy, *CODE))}


def train_code_check(stage):
    """[(path, SHA-256 now, expected, ok)] of the seven files training reads, against the table of the stage (spec
    14-4 sec. 4); LedgerError for a stage without one."""
    if stage not in TRAIN_CODE_BY_STAGE:
        raise LedgerError(f"no table of the code training reads for stage {stage!r} (only "
                          f"{', '.join(map(str, TRAIN_CODE_BY_STAGE))})")
    out = []
    for rel, want in TRAIN_CODE_BY_STAGE[stage].items():
        try:
            got = sha256_file(REPO / rel)
        except OSError as e:
            got = f"unreadable: {type(e).__name__}"
        out.append((rel, got, want, got == want))
    return out


def is_train(rec):
    return (rec.get("stage") in TRAIN_STAGES and isinstance(rec.get("test"), str)
            and rec.get("role") == train_role(rec.get("stage"), rec.get("test")))


def is_s31_test(test):
    """True for a test of stage 3-1 (spec 14-4 sec. 5): a condition's run (S31_TEST) or a run checked against Dang et
    al. (dref)."""
    return isinstance(test, str) and (S31_TEST.fullmatch(test) is not None or test == DREF_TEST)


def is_s31_condition_test(test):
    """True for the test of a condition's run of stage 3-1 (S31_TEST; dref is not one)."""
    return isinstance(test, str) and S31_TEST.fullmatch(test) is not None


def train_runs(ledger_dir, tid=None, valid_only=True):
    """The training ledgers (of one identity if tid is given), invalid ones left out unless valid_only is False."""
    out = [r for r in load_all(ledger_dir) if is_train(r) and not (valid_only and SL.is_invalid(r))]
    return out if tid is None else [r for r in out if ledger_train_id(r) == tid]


def job_in_queue(job):
    """True if squeue -h -j <job> lists the job. squeue reports a job it no longer knows as an invalid id (exit 1);
    that counts as not in the queue. Any other failure stops (the state cannot be told)."""
    try:
        res = subprocess.run(["squeue", "-h", "-j", str(job)], capture_output=True, text=True)
    except OSError as e:
        raise LedgerError(f"squeue cannot be run ({type(e).__name__}: {e}); whether job {job} is queued is unknown")
    if res.stdout.strip():
        return True
    if res.returncode == 0 or "invalid job id" in res.stderr.lower():
        return False
    raise LedgerError(f"squeue -h -j {job} failed (exit {res.returncode}: {res.stderr.strip()}); whether job {job} is "
                      "queued is unknown")


class LogState(NamedTuple):
    logs: list  # the Track 3 logs of the run directory
    has_k: bool  # a line of one of them starts with step:K/K val_loss:
    nonfinite: list  # [(step, value text)] of their val lines whose value is NaN or Inf
    n_val: int  # their val lines


def log_state(rec):
    """The run's Track 3 logs, read from the files so that a run whose train-finish never ran is told too (spec 14-3
    revision 1, R1). has_k is looked for in the whole file (wider than val_lines, so that no reading misses it);
    nonfinite and n_val come from val_lines, the reading train-finish uses. No logs directory is no log (the job
    stopped before training). A run directory that is gone or a log that cannot be read stops: then neither can be
    told, and a run whose final loss may be out must not be retried."""
    work, K = Path(rec["work_dir"]), rec["train_steps"]
    if not work.is_dir():
        raise LedgerError(f"{rec['run_id']}: its run directory {work} is not there, so whether its log has the step {K}"
                          " val line cannot be told; it is not retried, ask the user")
    logs_dir = work / "logs"
    if logs_dir.exists() and not (logs_dir.is_dir() and os.access(logs_dir, os.R_OK | os.X_OK)):
        raise LedgerError(f"{rec['run_id']}: {logs_dir} cannot be read; it is not retried, ask the user")
    want = f"step:{K}/{K} val_loss:".encode()
    logs = sorted(logs_dir.glob("*.txt"))
    has_k, nonfinite, n_val = False, [], 0
    for p in logs:
        try:
            has_k = has_k or any(line.startswith(want) for line in p.read_bytes().splitlines())
            vals = val_lines(p)
        except OSError as e:
            raise LedgerError(f"{rec['run_id']}: {p} cannot be read ({type(e).__name__}: {e}); it is not retried, "
                              "ask the user")
        n_val += len(vals)
        nonfinite += [(s, v) for s, _, v, _ in vals if _num(v) is not None and not math.isfinite(_num(v))]
    return LogState(logs, has_k, nonfinite, n_val)


def slurm_out(rec, repo=None):
    """The Slurm output of the run's job (R8): logs/<job name>-<job id>.out under the repository root."""
    return (Path(repo) if repo else REPO) / SLURM_OUT.format(job_name=rec["job_name"], job_id=rec["job_id"])


def eval_row_at(path, K):
    """True if metrics.jsonl has an eval row of step K; a line that is not JSON (one cut off by a stopped job) is read
    as text, so that no reading misses it."""
    step = re.compile(rf'"step":\s*{K}(?![0-9])')
    for line in Path(path).read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            if '"eval"' in line and step.search(line):
                return True
            continue
        if isinstance(row, dict) and row.get("kind") == "eval" and row.get("step") == K:
            return True
    return False


class StepKState(NamedTuple):
    where: list  # where step K is seen (empty: nowhere)
    unreadable: list  # what should be there and cannot be read (then step K cannot be ruled out)
    log: LogState  # None if the Track 3 logs cannot be read


def step_k_state(rec, repo=None):
    """Whether the run reached step K, by everything it leaves (spec 14-3 revision 1, R1 (2), and revision 2, R8): the
    ledger's final_step K or final_val_loss_text, the step K val line of a Track 3 log, the step K eval row of
    <SWEEP_OUT>/metrics.jsonl, the step K val line of the job's Slurm output. What should be there but cannot be read
    goes into unreadable: the Slurm output always (every ledger is written inside its job), metrics.jsonl when a Track
    3 log has val lines (the Recorder opens it before the first eval). Reads no value."""
    K = rec.get("train_steps")
    where, unreadable, log = [], [], None
    if rec.get("final_step") == K:
        where.append(f"the ledger's final_step is {K}")
    if rec.get("final_val_loss_text"):
        where.append("the ledger has a final_val_loss_text")
    try:
        log = log_state(rec)
        if log.has_k:
            where.append(f"its Track 3 log has the step {K} val line")
    except (LedgerError, KeyError, TypeError) as e:
        unreadable.append(f"the Track 3 log: {e}")
    try:
        metrics = Path(rec.get("sweep_out") or Path(rec["work_dir"]) / "sweep") / "metrics.jsonl"
        if metrics.exists():
            if eval_row_at(metrics, K):
                where.append(f"{metrics} has the step {K} eval row")
        elif log is None or log.n_val:
            unreadable.append(f"{metrics} is not there" + (" although the Track 3 log has val lines" if log else ""))
    except (OSError, KeyError, TypeError) as e:
        unreadable.append(f"metrics.jsonl cannot be read ({type(e).__name__}: {e})")
    try:
        out = slurm_out(rec, repo)
        want = f"step:{K}/{K} val_loss:".encode()
        if any(want in line for line in out.read_bytes().splitlines()):
            where.append(f"the Slurm output {out} has the step {K} val line")
    except (OSError, KeyError) as e:
        unreadable.append(f"the Slurm output cannot be read ({type(e).__name__}: {e})")
    return StepKState(where, unreadable, log)


def retry_reason(rec, logs):
    """Why the run did not end, for the display only (R1: the reason never decides whether the run is retried)."""
    why = []
    if rec.get("status") == "running":
        why.append("the ledger still says running (node failure, or the job ended before train-finish)")
    if rec.get("stopped_cap") is True:
        why.append("stopped by the time limit")
    if rec.get("tree_changed") is True:
        why.append(f"the tree's commit changed (HEAD {rec.get('head_after')} after the run)")
    if not logs:
        why.append("no Track 3 log (the job stopped before training)")
    if rec.get("status_note"):
        why.append(f"status_note: {rec['status_note']}")
    return "; ".join(why) or f"status {rec.get('status')}"


def retry_case(rec, in_queue=job_in_queue, repo=None):
    """The line that lets the run be retried; LedgerError unless all of spec 14-3 revision 1's R1 (1)-(4) hold:
    status not complete; step K seen nowhere (revision 2, R8: the ledger, the Track 3 log, metrics.jsonl, the Slurm
    output; one of them that should be there and cannot be read refuses too); not diverged (the ledger's mark and the
    log's values); its job not in the queue. R1 (5), the number of retries, is train_precheck's. A run that reached
    step K already shows its final loss, so retrying it would let a value choose the run (T11); such a run's seed is
    incomplete and goes to the user (todo12.md stage 2, R4)."""
    rid, K, status = rec["run_id"], rec["train_steps"], rec.get("status")
    if status == "complete":
        raise LedgerError(f"{rid} is complete; a complete run is never retried (T11)")
    st = step_k_state(rec, repo)
    if st.where:
        raise LedgerError(f"{rid}: {'; '.join(st.where)}, so its final loss is out; it is not retried (T11), its seed "
                          "is incomplete: ask the user (todo12.md stage 2, spec 14-3 revision 2 R4)")
    if st.unreadable:
        raise LedgerError(f"{rid}: {'; '.join(st.unreadable)}; whether it reached step {K} cannot be told, so it is "
                          "not retried: ask the user (nothing of its values was read)")
    if rec.get("diverged") is True:
        raise LedgerError(f"{rid} diverged (the ledger's mark); a diverged run is not retried")
    if st.log.nonfinite:
        step, v = st.log.nonfinite[0]
        raise LedgerError(f"{rid}: val_loss {v} at step {step} in its Track 3 log (diverged); a diverged run is not "
                          "retried")
    if in_queue(rec["job_id"]):
        raise LedgerError(f"job {rec['job_id']} of {rid} is still in the queue; wait for it to end")
    return (f"status {status}, step {K} seen nowhere (the ledger, its {len(st.log.logs)} Track 3 log(s), "
            f"metrics.jsonl, the Slurm output), not diverged, job {rec['job_id']} not in the queue; reason (shown "
            f"only, it does not decide): {retry_reason(rec, st.log.logs)}")


def train_precheck(ledger_dir, tid, retry_of_job=None, in_queue=job_in_queue, repo=None):
    """Lines to print; LedgerError if the run may not start (spec 14-3 sec. 4 and revision 1, R1: a retry only of the
    identity's latest valid run and retry_case's (1)-(4); revision 4, R19: at most MAX_RETRIES + 1 runs of the identity,
    valid and invalid, in the method's generation, with or without a retry; for a run of a stage 3-1 condition, in the
    condition's generation, spec 14-4 sec. 6)."""
    runs = train_runs(ledger_dir, tid)
    cond = s31_condition(tid)
    if cond is not None:
        # V4: 3-1's points are counted per condition (method, B, beta); a test holds several batches
        generation, since = s31_generation(ledger_dir, cond, repo)
        generation = [r for r in generation if ledger_train_id(r) == tid]
        rule = "todo12.md stage 3-1, U12; spec 14-4 sec. 6"
    else:
        generation, since = train_generation(ledger_dir, tid, repo)
        rule = "todo12.md stage 2, spec 14-3 revision 4 R19"
    if len(generation) > MAX_RETRIES:
        raise LedgerError(f"this identity has {len(generation)} runs, valid and invalid, "
                          f"{'since ' + since if since else 'in all'} ({', '.join(r['run_id'] for r in generation)}); "
                          f"at most {MAX_RETRIES + 1}, the first and {MAX_RETRIES} retries ({rule}), ask the user")
    if not retry_of_job:
        if runs:
            raise LedgerError(f"a valid ledger of the same run exists ({', '.join(r['run_id'] for r in runs)}); a run "
                              "that did not end is retried with --retry-of-job <its job>")
        return ["no valid ledger of this run"]
    if not re.fullmatch(r"[0-9]+", str(retry_of_job)):
        raise LedgerError(f"the job retried must be a job id, not {retry_of_job!r}")
    if not runs:
        raise LedgerError(f"there is no valid ledger of this run; job {retry_of_job} is not retried")
    latest = max(runs, key=lambda r: int(r["job_id"]))
    if latest["job_id"] != str(retry_of_job):
        raise LedgerError(f"job {retry_of_job} is not the latest valid run of this identity ({latest['run_id']})")
    case = retry_case(latest, in_queue, repo)
    return [f"retry of {latest['run_id']}: {case}; retry {len(generation)} of at most {MAX_RETRIES}"]


def epoch_of(text):
    """Seconds since the epoch of a time with its offset as now_text writes it (invalidated_at), or None if the text is
    not one (no offset included: the time could not be placed)."""
    if not isinstance(text, str):
        return None
    try:
        t = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    return t.timestamp() if t.tzinfo is not None else None


def started_after(rec, t):
    """True if the run's start_epoch is a number later than t; a missing or other start_epoch is not later."""
    v = rec.get("start_epoch")
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > t


def invalid_marks(rec, repo=None):
    """(marks, unknown) of an invalid run (spec 14-3 revision 3, R14, widened by revision 4, R16): marks say where it
    reached step K (step_k_state) or that it diverged (the ledger's diverged, or NaN or Inf in its Track 3 log's val
    lines); unknown, only when there is no mark, what could not be read (then neither can be ruled out)."""
    st = step_k_state(rec, repo)
    marks = list(st.where)
    if rec.get("diverged") is True:
        marks.append("diverged (the ledger's mark)")
    if st.log is not None and st.log.nonfinite:
        step, v = st.log.nonfinite[0]
        marks.append(f"val_loss {v} at step {step} in its Track 3 log (diverged)")
    return marks, ([] if marks else st.unreadable)


def counted_invalid(runs, method, repo=None):
    """[(record, why)] of the invalid runs of method among runs that R14 and R16 count: they reached step K or
    diverged, or whether they did cannot be told (why then says so)."""
    out = []
    for r in runs:
        if r.get("cmp_method") == method and SL.is_invalid(r):
            marks, unknown = invalid_marks(r, repo)
            if marks or unknown:
                out.append((r, "; ".join(marks) or "cannot be told: " + "; ".join(unknown)))
    return out


def train_generation(ledger_dir, tid, repo=None):
    """(runs, since) for R19 (spec 14-3 revision 4): the runs of the identity, valid and invalid, of the method's
    current generation, which starts after the latest invalidated_at of the method's counted invalid runs (R14, R16);
    since is that time, or None if there is none (then every run of the identity counts). LedgerError if that time
    cannot be read."""
    mine = [r for r in train_runs(ledger_dir, valid_only=False) if (r.get("stage"), r.get("test"),
                                                                     r.get("cmp_method")) == (tid.stage, tid.test,
                                                                                              tid.cmp_method)]
    same = [r for r in mine if ledger_train_id(r) == tid]
    counted = counted_invalid(mine, tid.cmp_method, repo)
    if not counted:
        return same, None
    unknown = [r["run_id"] for r, _ in counted if epoch_of(r.get("invalidated_at")) is None]
    if unknown:
        raise LedgerError(f"the invalidated_at of {', '.join(unknown)} cannot be read, so the runs of this generation "
                          "cannot be counted (spec 14-3 revision 4 R19); ask the user")
    last = max((r for r, _ in counted), key=lambda r: epoch_of(r["invalidated_at"]))
    return [r for r in same if started_after(r, epoch_of(last["invalidated_at"]))], last["invalidated_at"]


def train_blocked(ledger_dir, stage, test, repo=None):
    """{method: why} of the methods whose seeds missing, retry and the check after the answer must not submit (spec
    14-3 revision 3, R14, which revised revision 2's R5; widened by revision 4, R16 and R20): an invalid run of the
    method reached step K or diverged (or whether it did cannot be told), and a valid run of the method started
    (start_epoch) before the latest invalidated_at of those runs, or that time cannot be read. Job ids are not compared:
    they only give the order of submission, and runs submitted together all have ids above the first. Such a method
    goes on only with all its seeds run anew after a revision record (todo12.md stage 2)."""
    runs = [r for r in train_runs(ledger_dir, valid_only=False) if r.get("stage") == stage and r.get("test") == test]
    out = {}
    for m in sorted({r.get("cmp_method") for r in runs}):
        reached = counted_invalid(runs, m, repo)
        if not reached:
            continue
        seen = "; ".join(r["run_id"] + ": " + w for r, w in reached)
        unknown = [r["run_id"] for r, _ in reached if epoch_of(r.get("invalidated_at")) is None]
        if unknown:
            out[m] = (f"invalid run(s) that reached step K or diverged ({seen}) whose invalidated_at cannot be read "
                      f"({', '.join(unknown)}): spec 14-3 revision 3 R14 and revision 4 R16, ask the user")
            continue
        top_run = max((r for r, _ in reached), key=lambda r: epoch_of(r["invalidated_at"]))
        top = epoch_of(top_run["invalidated_at"])
        older = sorted(r["run_id"] for r in runs if r.get("cmp_method") == m and not SL.is_invalid(r)
                       and not started_after(r, top))
        if older:
            out[m] = (f"invalid run(s) that reached step K or diverged ({seen}), the latest marked at "
                      f"{top_run['invalidated_at']}, and valid runs that did not start after it ({', '.join(older)}): "
                      "spec 14-3 revision 3 R14 and revision 4 R16, rerun all the method's seeds after a revision "
                      "record and the earlier runs marked invalid")
    return out


# ----------------------------------------------------------------------------- stage 3-1 (spec 14-4 sec. 6)

def s31_condition(x):
    """(cmp_method, setting, batch_tokens, mu) of a run of a stage 3-1 condition (spec 14-4 sec. 6, V4: the method, B
    and beta), from a ledger or a TrainId whose test is S31_TEST; None for any other run (dref included)."""
    if isinstance(x, TrainId):
        stage, test, key = x.stage, x.test, (x.cmp_method, x.setting, x.batch_tokens, x.mu)
    else:
        stage, test = x.get("stage"), x.get("test")
        key = (x.get("cmp_method"), x.get("setting"), x.get("batch_tokens"), x.get("mu"))
    return key if stage == 3 and is_s31_condition_test(test) else None


def s31_runs(ledger_dir, condition):
    """The ledgers, valid and invalid, of the condition's stage 3-1 runs (every S31_TEST of it)."""
    return [r for r in train_runs(ledger_dir, valid_only=False) if s31_condition(r) == condition]


def latest_mark(counted, what):
    """The record with the latest invalidated_at of counted ([(record, why)]); LedgerError if one cannot be read."""
    unknown = [r["run_id"] for r, _ in counted if epoch_of(r.get("invalidated_at")) is None]
    if unknown:
        raise LedgerError(f"the invalidated_at of {', '.join(unknown)} cannot be read, so {what}; ask the user")
    return max((r for r, _ in counted), key=lambda r: epoch_of(r["invalidated_at"]))


def s31_generation(ledger_dir, condition, repo=None):
    """(runs, since) of a stage 3-1 condition (spec 14-4 sec. 6, V4, D3): its runs, valid and invalid, of the current
    generation, which starts after the latest invalidated_at of its invalid runs that reached step K or diverged (or
    whether they did cannot be told, as R14 and R16 count them); all its runs if there is none (since None).
    LedgerError if that time cannot be read."""
    runs = s31_runs(ledger_dir, condition)
    counted = counted_invalid(runs, condition[0], repo)
    if not counted:
        return runs, None
    last = latest_mark(counted, "the runs of this condition's generation cannot be counted (spec 14-4 sec. 6)")
    return [r for r in runs if started_after(r, epoch_of(last["invalidated_at"]))], last["invalidated_at"]


def s31_blocked(ledger_dir, repo=None):
    """{condition: why} of the stage 3-1 conditions that missing, ext and retry must not submit (spec 14-4 sec. 6): an
    invalid run of the condition reached step K or diverged (or whether it did cannot be told), and a valid run of it
    did not start after the latest invalidated_at of those runs, or that time cannot be read. Such a condition goes on
    only with all its points run anew after a revision record (todo12.md stage 3-1, D3)."""
    runs = [r for r in train_runs(ledger_dir, valid_only=False) if s31_condition(r) is not None]
    out = {}
    for cond in sorted({s31_condition(r) for r in runs}, key=repr):
        mine = [r for r in runs if s31_condition(r) == cond]
        reached = counted_invalid(mine, cond[0], repo)
        if not reached:
            continue
        seen = "; ".join(r["run_id"] + ": " + w for r, w in reached)
        try:
            top_run = latest_mark(reached, "the condition's generation cannot be told")
        except LedgerError as e:
            out[cond] = f"invalid run(s) that reached step K or diverged ({seen}): {e} (spec 14-4 sec. 6)"
            continue
        top = epoch_of(top_run["invalidated_at"])
        older = sorted(r["run_id"] for r in mine if not SL.is_invalid(r) and not started_after(r, top))
        if older:
            out[cond] = (f"invalid run(s) that reached step K or diverged ({seen}), the latest marked at "
                         f"{top_run['invalidated_at']}, and valid runs that did not start after it ({', '.join(older)})"
                         ": spec 14-4 sec. 6, rerun all the condition's points after a revision record and the earlier "
                         "runs marked invalid (D3)")
    return out


def s31_beta(test):
    """The beta text of a stage 3-1 condition's test (95, 975 or 929), or None for another test."""
    m = S31_TEST.fullmatch(test) if isinstance(test, str) else None
    return m[1] if m else None


def s31_queue_condition(name, comment):
    """(method, B, beta text) of a queued stage 3-1 condition job, told by its name exp03-todo12-s3-<test> and its
    --comment "<HEAD> <method> B<B> <test>" (spec 14-4 sec. 6 and 8); None if the name is not one of such a job;
    LedgerError if it is and the comment cannot be read (then the condition cannot be told)."""
    if not name.startswith(S31_JOB_PREFIX) or not is_s31_condition_test(name[len(S31_JOB_PREFIX):]):
        return None
    test = name[len(S31_JOB_PREFIX):]
    words = comment.split()
    if (len(words) != 4 or words[1] not in PAIR_OF or not re.fullmatch(r"B[1-9][0-9]*", words[2])
            or words[3] != test):
        raise LedgerError(f"the queued job {name} has the comment {comment!r}, not '<HEAD> <method> B<B> {test}'; its "
                          "condition cannot be told")
    return words[1], int(words[2][1:]), s31_beta(test)


def queue_name_comments():
    """[(name, comment)] of this user's jobs, squeue -u $USER -h -o "%j|%k" (spec 14-4 sec. 6); LedgerError if squeue
    cannot tell."""
    user = os.environ.get("USER") or getpass.getuser()
    try:
        res = subprocess.run(["squeue", "-u", user, "-h", "-o", "%j|%k"], capture_output=True, text=True)
    except OSError as e:
        raise LedgerError(f"squeue cannot be run ({type(e).__name__}: {e}); whether a job is in the queue is unknown")
    if res.returncode != 0:
        raise LedgerError(f"squeue -u {user} failed (exit {res.returncode}: {res.stderr.strip()}); whether a job is in "
                          "the queue is unknown")
    out = []
    for line in res.stdout.splitlines():
        if line.strip():
            name, _, comment = line.partition("|")
            out.append((name.strip(), comment.strip()))
    return out


def env_snapshot(environ):
    """The variables of environ that can change how training runs or what it records (spec 14-3 revision 2, R7):
    {"values": {name: value}, "names_without_values": [name]}; a name holding KEY, TOKEN, SECRET or PASSWORD (in any
    case) is written without its value."""
    values, hidden = {}, []
    for name in sorted(environ):
        if name.startswith(SNAPSHOT_PREFIXES):
            if any(w in name.upper() for w in SECRET_WORDS):
                hidden.append(name)
            else:
                values[name] = environ[name]
    return dict(values=values, names_without_values=hidden)


def train_start_record(tid, job_id, job_name, commit, submit_commit, gpu_model, cap_min, manifest, versions,
                       pip_freeze, work_dir, host, project, ledger_dir, retry_of_job=None, gpu_memory=None,
                       gpu_driver=None, tree_clean=None, environ=None):
    environ = os.environ if environ is None else environ
    # R10: the cluster is the one the job runs on, not a constant; a job on another cluster is not a stage 2 run
    cluster = environ.get("SLURM_CLUSTER_NAME")
    if cluster != EXPECTED_CLUSTER:
        raise LedgerError(f"SLURM_CLUSTER_NAME is {cluster!r}, not {EXPECTED_CLUSTER!r} (spec 14-3 revision 2, R10)")
    if not isinstance(cap_min, int) or isinstance(cap_min, bool) or cap_min <= 0:
        raise LedgerError(f"CAP_MIN must be a positive number of minutes, not {cap_min!r}")
    want_name = train_job_name(tid.stage, tid.test)
    if job_name != want_name:
        raise LedgerError(f"the job name is {want_name}, not {job_name}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(submit_commit)):
        raise LedgerError(f"SUBMIT_COMMIT must be a 40-digit commit, not {submit_commit!r}")
    if commit != submit_commit:
        raise LedgerError(f"HEAD {commit} is not the commit {submit_commit} the job was submitted from")
    work_dir = Path(work_dir)
    if work_dir.name != "run" or work_dir.parent.name != f"{job_name}_j{job_id}":
        raise LedgerError(f"the run directory must be <...>/{job_name}_j{job_id}/run, not {work_dir}")
    clean = tree_is_clean() if tree_clean is None else tree_clean
    if clean is not True:
        raise LedgerError("the working tree is not clean (git status --porcelain is not empty)")
    if not isinstance(versions, dict):
        raise LedgerError("versions must be a JSON object")
    retry_of = None
    if retry_of_job:
        if not re.fullmatch(r"[0-9]+", str(retry_of_job)):
            raise LedgerError(f"--retry-of-job must be a job id, not {retry_of_job!r}")
        earlier = [r for r in train_runs(ledger_dir, tid) if r["job_id"] == str(retry_of_job)]
        if len(earlier) != 1:
            raise LedgerError(f"{len(earlier)} valid ledgers of this run with job {retry_of_job} (1 expected)")
        retry_of = earlier[0]["run_id"]
    rid = tid_run_id(tid, job_id)
    pair = PAIR_OF[tid.cmp_method]
    copy = COPIES[pair]
    env = train_env(tid, work_dir, job_id, project)
    digest = code_digest(copy)
    cap_h = cap_min / 60
    # Spec 14-4 sec. 4 (U8, protocol 7.1): the runs of stage 3-1 choose the lr (and check it), so their seed 0 is a
    # development seed, kept apart from the seeds the comparisons repeat with
    seed_role = "development" if tid.stage == 3 and is_s31_test(tid.test) else "repeat"
    rec = dict(
        run_id=rid, protocol_revision=commit, role=train_role(tid.stage, tid.test),
        method=method_name(tid.cmp_method, tid.setting), horizon_ot=f"track3_K{tid.train_steps}",
        global_sequences=tid.batch_tokens // 1024, tokens_per_update=tid.batch_tokens, seed_role=seed_role,
        seed=tid.seed, model_parameters=MODEL_PARAMETERS, planned_tokens=tid.train_steps * tid.batch_tokens,
        gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=round(tid.train_steps * tid.batch_tokens / S1_B * SECONDS_PER_STEP_1X / 3600 + OVERHEAD_H,
                                  2),
        hard_gpu_hour_cap=cap_h, data_manifest_hash=sha256_file(manifest), optimizer_config_hash=digest,
        lr_schedule_hash=digest, experiment=EXPERIMENT,
        todo=TODO, stage=tid.stage, test=tid.test, pair=pair, cmp_method=tid.cmp_method, setting=tid.setting,
        mode="prod", deterministic=False, record_matrix=tid.record_matrix, mu=tid.mu, lr_mult=tid.lr_mult,
        batch_tokens=tid.batch_tokens, train_steps=tid.train_steps, save_steps=list(tid.save_steps),
        save_dir=env.get("SWEEP_SAVE_DIR"), wandb_group=group(tid.stage), job_id=str(job_id), job_name=job_name,
        cluster=cluster, slurm_job_id=environ.get("SLURM_JOB_ID"), slurm_cluster_name=cluster,
        finish_slurm_job_id=None, finish_slurm_cluster_name=None, env_snapshot=env_snapshot(environ),
        hostname=host, host=host, gpu_name=gpu_model, gpu_memory_total=gpu_memory,
        gpu_driver=gpu_driver, software=versions, torch_version=versions.get("torch"),
        cuda_version=versions.get("cuda"), triton_version=versions.get("triton"),
        pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze), data_manifest_path=str(manifest),
        manifest_sha256=sha256_file(manifest), commit=commit, submit_commit=submit_commit, tree_clean=clean,
        code_file=copy, code_sha256=train_code_files(copy), env=env,
        cache_dirs=dict(inductor=env["TORCHINDUCTOR_CACHE_DIR"], triton=env["TRITON_CACHE_DIR"]), cap_min=cap_min,
        cap_h=cap_h, retry_of=retry_of, retry_of_job=str(retry_of_job) if retry_of_job else None,
        work_dir=str(work_dir), sweep_out=str(work_dir / "sweep"), gpu_memory_log=str(work_dir / GPU_MEMORY_CSV),
        status="running", status_note=None, start_time=now_text(), start_epoch=time.time(), end_time=None,
        elapsed_s=None, torchrun_exit_code=None, stopped_cap=None, diverged=None, tree_changed=None, head_after=None,
        tree_changed_note=None, config_mismatches=None, track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, trials_in_log=None, final_step=None,
        final_val_loss_text=None, final_val_loss=None, final_train_time_s=None, n_val_points=None, val_curve=None,
        step_seconds=None, gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None, hparams=None,
        init_sha256=None, matrix_rows=None, matrix_file_bytes=None, saves=[], summary_finished=None,
        run_check_ok=None, run_check_path=None, run_check_note=None, missing_outputs=[],
        wandb_run_name=rid, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    check_cmp_required(rec, REQUIRED_TRAIN)
    absent = [k for k in KEYS_MAY_BE_EMPTY if k not in rec]
    if absent:
        raise LedgerError(f"{rid}: keys missing: {absent}")
    return rec


def val_lines(log_path):
    """[(step, total, val_loss text, train_time text)] of the val lines of a Track 3 log, by the rules of
    track3_log.parse (after the first ==== line; tuned_hparams lines skipped), the value kept as the text it printed
    (track3_log.Point holds floats only)."""
    lines = Path(log_path).read_bytes().splitlines()
    start = next((i for i, x in enumerate(lines) if x.startswith(track3_log.SEPARATOR)), len(lines))
    out = []
    for raw in lines[start:]:
        text = raw.decode("utf-8", errors="replace")
        if text.startswith(track3_log.SKIPPED_PREFIXES):
            continue
        m = track3_log.VAL_LINE.match(text)
        if m:
            out.append((int(m[1]), int(m[2]), m[3], m[4]))
    return out


def _num(text):
    """float of a value printed in the log, or None if it is not a number."""
    try:
        return float(text)
    except ValueError:
        return None


def save_seconds_between(rec, first, last):
    """The seconds of the save lines of steps first <= s < last (metrics.jsonl): pair w's train_time includes them
    (spec 14-1 R20)."""
    return sum(s.get("seconds") or 0.0 for s in _save_rows(rec) if first <= s.get("step", -1) < last)


def _save_rows(rec):
    path = Path(rec["sweep_out"]) / "metrics.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line) if line.strip() else None
        except ValueError:
            continue
        if r and r.get("kind") == "save":
            out.append(r)
    return out


def _same(got, want):
    """Equal and of the same type, so that True does not pass for 1 nor 1 for 1.0."""
    return type(got) is type(want) and got == want


def config_mismatches(rec, summary, hparams):
    """What the run actually ran with against the ledger's identity (spec 14-3 revision 2, R12): summary.json's config
    (batch tokens, K, the eval and record intervals, the record on, the save steps) and hparams.json's cmp.config
    (method, setting, seed, mu, lr_mult, record_matrix). Empty if all agree."""
    out = []
    cfg = summary.get("config") if isinstance(summary, dict) else None
    if not isinstance(cfg, dict):
        out.append("summary.json has no config to compare")
    else:
        for key, want in (("batch_tokens", rec["batch_tokens"]), ("train_steps", rec["train_steps"]),
                          ("eval_tokens", EVAL_TOKENS), ("record_tokens", RECORD_TOKENS), ("record", True),
                          ("save_steps", list(rec["save_steps"]))):
            if not _same(cfg.get(key), want):
                out.append(f"summary.json config {key} {cfg.get(key)!r}, the ledger's run has {want!r}")
    cmp = hparams.get("cmp") if isinstance(hparams, dict) else None
    ccfg = cmp.get("config") if isinstance(cmp, dict) else None
    if not isinstance(ccfg, dict):
        out.append("hparams.json has no cmp.config to compare")
    else:
        for key, want in (("method", rec["cmp_method"]), ("setting", rec["setting"]), ("seed", rec["seed"]),
                          ("mu", rec["mu"]), ("lr_mult", rec["lr_mult"]), ("record_matrix", rec["record_matrix"])):
            if not _same(ccfg.get(key), want):
                out.append(f"hparams.json cmp.config {key} {ccfg.get(key)!r}, the ledger's run has {want!r}")
    return out


def train_finish(path, torchrun_exit, run_check, stopped_cap, tree_changed_head=None, environ=None, tree_note=None):
    """The end of the training run whose ledger is path (spec 14-3 sec. 4); returns (run_id, status)."""
    environ = os.environ if environ is None else environ
    rec = read_ledger(path)
    if not is_train(rec):
        raise LedgerError(f"{path} is not a TODO12 training ledger")
    if rec["status"] != "running":
        raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    # R10: only the run's own job ends its ledger
    if environ.get("SLURM_JOB_ID") != rec["job_id"]:
        raise LedgerError(f"SLURM_JOB_ID is {environ.get('SLURM_JOB_ID')!r}, not the ledger's job_id {rec['job_id']}; "
                          "train-finish runs only inside the run's own job (spec 14-3 revision 2, R10)")
    rec.update(finish_slurm_job_id=environ.get("SLURM_JOB_ID"),
               finish_slurm_cluster_name=environ.get("SLURM_CLUSTER_NAME"))
    work, K = Path(rec["work_dir"]), rec["train_steps"]
    end, end_epoch = now_text(), time.time()
    problems = []  # [{field, why}]: each reason the run is not complete
    logs, trial, note, matches, n_trials = SL.read_log(work, rec["code_file"])
    if note is not None:
        problems.append(dict(field="track3_log", why=note))
    vals = []
    if len(logs) == 1:
        rec.update(track3_log_path=str(logs[0]), track3_log_sha256=sha256_file(logs[0]))
        vals = val_lines(logs[0])
    if torchrun_exit != 0:
        problems.append(dict(field="torchrun_exit_code", why=f"torchrun exit {torchrun_exit}"))
    # a value that is not a number at all is the log's problem (track3_log's note above), not a divergence
    nonfinite = [(s, v) for s, _, v, _ in vals if _num(v) is not None and not math.isfinite(_num(v))]
    diverged = bool(nonfinite)
    if diverged:
        problems.append(dict(field="val_loss", why=f"val_loss {nonfinite[0][1]} at step {nonfinite[0][0]} (diverged)"))
    if trial is not None and trial.malformed:
        problems.append(dict(field="track3_log", why=f"malformed val_loss lines {[n for n, _ in trial.malformed]}"))
    if any(total != K for _, total, _, _ in vals):
        problems.append(dict(field="track3_log", why=f"a val line of another train_steps than {K}"))
    at_k = [(v, t) for s, total, v, t in vals if s == K and total == K]
    if len(at_k) != 1:
        problems.append(dict(field="final_val_loss_text",
                             why=f"{len(at_k)} step:{K}/{K} val_loss lines in the log (1 expected)"))
    if len(at_k) == 1:
        rec.update(final_val_loss_text=at_k[0][0], final_val_loss=_num(at_k[0][0]))
    if vals:
        rec.update(final_step=vals[-1][0], final_train_time_s=_num(vals[-1][3]), n_val_points=len(vals),
                   val_curve=[[s, v] for s, _, v, _ in vals])
        first = next(((s, _num(t)) for s, _, _, t in vals if s > 0), None)
        if (len(at_k) == 1 and first is not None and first[0] < K and first[1] is not None
                and _num(at_k[0][1]) is not None):
            spent = _num(at_k[0][1]) - first[1]
            if rec["pair"] == "w" and rec.get("save_steps"):
                spent -= save_seconds_between(rec, first[0], K)
            rec["step_seconds"] = spent / (K - first[0])
    try:
        summary = json.loads((Path(rec["sweep_out"]) / "summary.json").read_text())
        rec["summary_finished"] = summary.get("finished")
    except (OSError, ValueError) as e:
        summary = None
        problems.append(dict(field="summary_finished", why=f"summary.json cannot be read: {type(e).__name__}"))
    if summary is not None and summary.get("finished") is not True:
        problems.append(dict(field="summary_finished", why=f"summary.json finished is {summary.get('finished')!r}"))
    if matches is not True:
        problems.append(dict(field="code_in_log_matches",
                             why=f"the code in the log is not {rec['code_file']} ({matches!r})"))
    hp_path = Path(rec["sweep_out"]) / "hparams.json"
    try:
        rec["hparams"] = json.loads(hp_path.read_text())
        rec["init_sha256"] = (rec["hparams"].get("cmp") or {}).get("init_sha256")
        if not rec["init_sha256"]:
            problems.append(dict(field="init_sha256", why=f"{hp_path} has no cmp.init_sha256"))
    except (OSError, ValueError) as e:
        problems += [dict(field=k, why=f"{hp_path} cannot be read: {type(e).__name__}") for k in ("hparams",
                                                                                                 "init_sha256")]
    rows, size, problem = _matrix_rows(rec)
    rec.update(matrix_rows=rows, matrix_file_bytes=size)
    if problem:
        problems.append(dict(field="matrix_rows", why=problem))
    elif rec["record_matrix"] and rows != K:
        problems.append(dict(field="matrix_rows", why=f"{rows} rows in the matrix record, {K} expected"))
    if rec.get("save_steps"):
        rec["saves"] = SL.save_lines(rec)
    mem_max, mem_samples, mem_note = gpu_memory(work)
    rec.update(gpu_memory_used_max_mib=mem_max, gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
    try:
        check = json.loads(Path(run_check).read_text())
        ok = check.get("verdict") == "pass" and not check.get("reasons")
        rec.update(run_check_ok=ok, run_check_note=None if ok else "; ".join(check.get("reasons") or ["not pass"]))
    except (OSError, ValueError, AttributeError) as e:
        rec.update(run_check_ok=False, run_check_note=f"{run_check} cannot be read: {type(e).__name__}: {e}")
    rec["run_check_path"] = str(run_check)
    # R12: a run that ran with other settings than its ledger names fails the record check (stopped in the verdict)
    bad = config_mismatches(rec, summary, rec.get("hparams"))
    rec["config_mismatches"] = bad
    if bad:
        rec.update(run_check_ok=False, run_check_note="; ".join(([rec["run_check_note"]] if rec.get("run_check_note")
                                                                 else []) + bad))
    rec.update(tree_changed=tree_changed_head is not None, head_after=tree_changed_head,
               tree_changed_note=tree_note if tree_changed_head is not None else None)
    for k in RUN_OUTPUTS:
        if empty(rec.get(k)) and not any(m["field"] == k for m in problems):
            problems.append(dict(field=k, why="not made by the run"))
    status = "failed" if problems else "complete"
    note = "; ".join(m["why"] for m in problems) or None
    if stopped_cap:
        note = f"stopped by the time limit; {note}" if note else "stopped by the time limit"
    rec.update(status=status, status_note=note, missing_outputs=problems, end_time=end,
               elapsed_s=end_epoch - rec["start_epoch"], torchrun_exit_code=torchrun_exit,
               stopped_cap=bool(stopped_cap), diverged=diverged, code_in_log_matches=matches, trials_in_log=n_trials)
    check_required(rec)
    check_cmp_required(rec, REQUIRED_TRAIN)
    check_cmp_required(rec, [k for k in REQUIRED_AT_FINISH_TRAIN if k not in {m["field"] for m in problems}])
    write_ledger(path, rec)
    return rec["run_id"], status


def train_list(ledger_dir, stage, test):
    """Lines 'valid|invalid <job> <method> <seed> <status> <run_id>' of the training ledgers of a stage and test."""
    out = []
    for r in sorted(train_runs(ledger_dir, valid_only=False), key=lambda r: int(r.get("job_id") or 0)):
        if r.get("stage") == stage and r.get("test") == test:
            out.append(f"{'invalid' if SL.is_invalid(r) else 'valid'} {r['job_id']} {r['cmp_method']} {r['seed']} "
                       f"{r['status']} {r['run_id']}")
    return out


def _add_id_args(p):
    for name in ("--stage", "--test", "--method", "--setting", "--seed", "--batch-tokens", "--train-steps",
                 "--record-matrix"):
        p.add_argument(name, required=True)
    for name in ("--mu", "--lr-mult", "--save-steps"):
        p.add_argument(name, default="")


def _tid(args):
    return train_id(args.stage, args.test, args.method, args.setting, args.seed, args.batch_tokens, args.train_steps,
                    args.record_matrix, args.mu, args.lr_mult, args.save_steps)


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("s1-plan")
    ev = sub.add_parser("s1-env")
    for name in ("--sub-run", "--run-dir", "--job-id", "--project"):
        ev.add_argument(name, required=True)
    pc = sub.add_parser("s1-precheck")
    pc.add_argument("--ledger-dir", required=True)
    pc.add_argument("--retry-of-job", default="")
    st = sub.add_parser("start")
    for name in ("--sub-run", "--job-id", "--commit", "--gpu-model", "--manifest", "--versions", "--pip-freeze",
                 "--work-dir", "--host", "--project", "--ledger-dir"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    st.add_argument("--job-name", default=JOB_NAME1)
    st.add_argument("--retry-of-job", default="")
    st.add_argument("--gpu-memory", default="")
    st.add_argument("--gpu-driver", default="")
    fi = sub.add_parser("finish")
    fi.add_argument("--run-id", required=True)
    fi.add_argument("--ledger-dir", required=True)
    fi.add_argument("--torchrun-exit", required=True, type=int)
    fi.add_argument("--stopped-cap", action="store_true")
    inv = sub.add_parser("invalidate")
    inv.add_argument("--job", required=True)
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    rid = sub.add_parser("run-id")
    rid.add_argument("--sub-run", required=True)
    rid.add_argument("--job-id", required=True)
    sub.add_parser("cap-h")
    # spec 14-3 sec. 4: the training runs of stage 2 on
    tc = sub.add_parser("train-code-check")
    tc.add_argument("--stage", required=True, type=int, choices=sorted(TRAIN_CODE_BY_STAGE))
    tr = sub.add_parser("train-run-id")
    _add_id_args(tr)
    tr.add_argument("--job-id", required=True)
    te = sub.add_parser("train-env")
    _add_id_args(te)
    for name in ("--run-dir", "--job-id", "--project"):
        te.add_argument(name, required=True)
    tp = sub.add_parser("train-precheck")
    _add_id_args(tp)
    tp.add_argument("--ledger-dir", required=True)
    tp.add_argument("--retry-of-job", default="")
    ts = sub.add_parser("train-start")
    _add_id_args(ts)
    for name in ("--job-id", "--job-name", "--commit", "--submit-commit", "--gpu-model", "--manifest", "--versions",
                 "--pip-freeze", "--work-dir", "--host", "--project", "--ledger-dir"):
        ts.add_argument(name, required=True)
    ts.add_argument("--cap-min", required=True, type=int)
    ts.add_argument("--retry-of-job", default="")
    ts.add_argument("--gpu-memory", default="")
    ts.add_argument("--gpu-driver", default="")
    tf = sub.add_parser("train-finish")
    tf.add_argument("--run-id", required=True)
    tf.add_argument("--ledger-dir", required=True)
    tf.add_argument("--torchrun-exit", required=True, type=int)
    tf.add_argument("--run-check", required=True)
    tf.add_argument("--stopped-cap", action="store_true")
    tf.add_argument("--tree-changed", default="")
    tf.add_argument("--tree-note", default="")
    tl = sub.add_parser("train-list")
    tl.add_argument("--stage", required=True, type=int)
    tl.add_argument("--test", required=True)
    tl.add_argument("--ledger-dir", required=True)
    sub.add_parser("train-cluster")
    tb = sub.add_parser("train-blocked")
    tb.add_argument("--stage", required=True, type=int)
    tb.add_argument("--test", required=True)
    tb.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "s1-plan":
            print("\n".join(s["name"] for s in S1_SUBRUNS))
        elif args.cmd == "s1-env":
            for k, v in s1_env(args.sub_run, args.run_dir, args.job_id, args.project).items():
                print(f"{k}={v}")
        elif args.cmd == "s1-precheck":
            print("\n".join(s1_precheck(args.ledger_dir, args.retry_of_job or None)))
        elif args.cmd == "start":
            rec = start_record(args.sub_run, args.job_id, args.commit, args.gpu_model, args.cap_h, args.manifest,
                               parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host,
                               args.project, args.retry_of_job or None, args.gpu_memory or None,
                               args.gpu_driver or None, args.job_name)
            print(f"ledger {start(args.ledger_dir, rec)}")
        elif args.cmd == "finish":
            if not S1_RUN_ID.match(args.run_id):
                raise LedgerError(f"{args.run_id} is not a stage 1 run_id of TODO12")
            rid, status = finish(Path(args.ledger_dir) / f"{args.run_id}.json", args.torchrun_exit, args.stopped_cap)
            print(f"run {rid} {status}")
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.job, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
        elif args.cmd == "run-id":
            print(s1_run_id(args.sub_run, args.job_id))
        elif args.cmd == "cap-h":
            print(CAP_H)
        elif args.cmd == "train-code-check":
            bad = 0
            for rel, got, want, ok in train_code_check(args.stage):
                print(f"{rel}: {'OK' if ok else f'DIFFERS ({got}, {want} expected)'}")
                bad += not ok
            if bad:
                name = "TRAIN_CODE_SHA256" if args.stage == 2 else "TRAIN_CODE_SHA256_S3"
                raise LedgerError(f"{bad} of the {len(TRAIN_CODE_BY_STAGE[args.stage])} files training reads differ "
                                  f"from {name}, the table of stage {args.stage} (spec 14-3 sec. 1, spec 14-4 sec. 4)")
        elif args.cmd == "train-run-id":
            print(tid_run_id(_tid(args), args.job_id))
        elif args.cmd == "train-env":
            for k, v in train_env(_tid(args), args.run_dir, args.job_id, args.project).items():
                print(f"{k}={v}")
        elif args.cmd == "train-precheck":
            print("\n".join(train_precheck(args.ledger_dir, _tid(args), args.retry_of_job or None)))
        elif args.cmd == "train-start":
            rec = train_start_record(_tid(args), args.job_id, args.job_name, args.commit, args.submit_commit,
                                     args.gpu_model, args.cap_min, args.manifest, parse_versions(args.versions),
                                     args.pip_freeze, args.work_dir, args.host, args.project, args.ledger_dir,
                                     args.retry_of_job or None, args.gpu_memory or None, args.gpu_driver or None)
            print(f"ledger {start(args.ledger_dir, rec)}")
        elif args.cmd == "train-finish":
            if not TRAIN_RUN_ID.match(args.run_id):
                raise LedgerError(f"{args.run_id} is not a training run_id of TODO12")
            rid, status = train_finish(Path(args.ledger_dir) / f"{args.run_id}.json", args.torchrun_exit,
                                       args.run_check, args.stopped_cap, args.tree_changed or None,
                                       tree_note=args.tree_note or None)
            print(f"run {rid} {status}")
        elif args.cmd == "train-list":
            for line in train_list(args.ledger_dir, args.stage, args.test):
                print(line)
        elif args.cmd == "train-cluster":
            print(EXPECTED_CLUSTER)
        elif args.cmd == "train-blocked":
            for m, why in train_blocked(args.ledger_dir, args.stage, args.test).items():
                print(f"{m} {why}")
    except (LedgerError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
