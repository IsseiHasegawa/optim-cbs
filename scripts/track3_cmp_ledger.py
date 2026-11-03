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
                            marks every TODO12 ledger of the job invalid (nothing removed) and tags its W&B runs invalid
    run-id --sub-run <s> --job-id <job>     cap-h

run_id (proposal P7): exp03-step6-muoncmp-s1_check_<sub-run>_j<jobid> for the stage 1 check job (B, K and the seed are
in the ledger); exp03-step6-muoncmp-s<stage>_<test>_<method>_B<batch tokens>_K<steps>_s<seed>_j<jobid> for the training
runs of stage 2 on (train_run_id), whose <test> has at most 7 characters (revision 1, R3). Both stop above 64
characters.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, now_text, parse_versions, read_ledger, sha256_file, write_ledger,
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

def invalidate(ledger_dir, job, reason):
    """Mark every TODO12 ledger of the job invalid (as scripts/track3_sweep_ledger.py invalidate, not changed)."""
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
    except (LedgerError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
