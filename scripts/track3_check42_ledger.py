"""Ledger records of exp03 TODO11, the 4.2 check (spec 13-3 sec. 5, todo/todo11.md). Standard library only, so that the
login node can read them too; scripts/track3_gns_ledger.py and scripts/track3_sweep_ledger.py are imported, not
changed. The two points (POINTS) are kept here, so that the measurement, the analysis and the ledger read one table.

One job = one ledger, $PROJECT/ledger/runs/<run_id>.json, run_id exp03-step5-check42_muonw_j<jobid>.
    precheck   --manifest <file> [--retry-of-job <job>]: both parent TODO8 ledgers complete, valid, first runs
               (is_round1) with hparams_match true and the manifest of both; the two saves exist with the SHA-256 of
               spec 13-3 sec. 1 and of the parents' save lines; the training files, the TODO7 probe and the modules of
               specs 13-1 and 13-2 have the SHA-256 of spec 13-3 sec. 1; no valid check42 ledger, unless a retry of the
               latest one that did not end (timeout, failed or still running: never a stopped or complete one)
    start      the protocol 13.2 fields filled (no null); refused if a check above fails
    finish     --probe-exit <code> [--stopped-cap]: reads <results dir>/point_step*.json and stopped.json; status
               complete (both points, no stop, exit 0), stopped (a stop condition, spec 13-3 sec. 3.2 step 7),
               timeout (the time limit) or failed
    note       --text <text>: adds a line to status_note (the end-of-job check of the working tree), the status kept
    cap-h      the time limit in hours (1)
    run-id     --job-id <job>
    invalidate --job <jobid> --reason <text>: marks the check42 ledger of the job invalid (nothing removed) and tags
               the W&B run invalid
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_gns_ledger as GL  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, gpu_memory, now_text, parse_versions, read_ledger, sha256_file, write_ledger,
)

REPO = SL.REPO
EXPERIMENT, ROLE, GROUP, METHOD, TODO = "exp03", "step5_check", "exp03-step5-check42", "muonw_dang_tuned", "todo11"
MAX_ID = 64
JOB_NAME = "exp03-check42"
CAP_H = 1  # spec 13-3 sec. 6: --time=1:00:00
ESTIMATED_GPU_HOURS = round(20 / 60, 3)  # spec 13-3 sec. 6 and 9: about 20 minutes for the two points [guess]
MEASURE, LEDGER = "scripts/track3_cbs_check42.py", "scripts/track3_check42_ledger.py"
ANALYSIS = "scripts/track3_check42_analysis.py"
RESULTS, ANALYSIS_DIR = "check42", "analysis"  # under the work directory
PROBE_SEQUENCES, PROBE_TOKENS = 65_536, 67_108_864  # the reference: TODO7's region, 65,536 sequences of 1024 tokens
STATUSES = ("running", "complete", "failed", "stopped", "timeout")
RETRYABLE = ("running", "failed", "timeout")  # a job that did not end; a stopped job is not retried (spec 13-3 sec. 6)
RUN_ID = re.compile(rf"^{GROUP}_muonw_j(?P<job>[0-9]+)$")

# Spec 13-3 sec. 1: the two points, measured in this order, and TODO7's values of them (point_step<step>.json)
POINTS = (
    dict(name="P1", label="1x j=7 (step 2844)", parent_run_id="exp03-step4-todo8_muonw_B524288_K3250_j49883652",
         parent_job_id="49883652", batch_tokens=524288, train_steps=3250, step=2844, j=7,
         save_sha256="906c3496060d501c6b5073782483c78541ff82c7dc439a3d3be96a24c52370d4",
         todo7_val_loss=3.3257176876068115, todo7_job="49913947",
         todo7=dict(num_s1_seq=264599.4829265047, den_s1=2028.9623346486312, d_low=1579.364717111861,
                    tr_sigma=2338019.322389546, grad_sq=2535.4806540198924)),
    dict(name="P2", label="4x j=1 (step 102)", parent_run_id="exp03-step4-todo8_muonw_B2097152_K813_j49883655",
         parent_job_id="49883655", batch_tokens=2097152, train_steps=813, step=102, j=1,
         save_sha256="8bc79113006f8bbe4f4eaca9b8dbb718e7c7d5929c1f14d03956a1fd9270bd12",
         todo7_val_loss=4.437229156494141, todo7_job="49924400",
         todo7=dict(num_s1_seq=228753.14699270722, den_s1=8628.398827316081, d_low=8482.131434292518,
                    tr_sigma=2505370.7657929305, grad_sq=121484.38793373978)),
)
DATA_SHA256 = "8a9cde7b995c987730849f964d0abf98841e43cf6371ee2b859bb80574020259"  # TODO7's train region
# Spec 13-3 sec. 1: the files the measurement stands on (the training's three as spec 10-6 sec. 1)
CODE_SHA256 = {
    **GL.TRAINING_SHA256,
    "scripts/track3_gns_probe.py": "bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
}


def run_id(job):
    rid = f"{GROUP}_muonw_j{job}"
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def code_files():
    """SHA-256 of the measurement, the ledger, the analysis and the files of sec. 1 (spec 13-3 sec. 5)."""
    return {rel: sha256_file(REPO / rel) for rel in (MEASURE, LEDGER, ANALYSIS, *CODE_SHA256)}


def code_digest():
    h = hashlib.sha256()
    for rel in (MEASURE, LEDGER, ANALYSIS, *CODE_SHA256):
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- the parents and the checks

def save_line(rec, step):
    """The parent's save line of the step."""
    found = [s for s in rec.get("saves") or [] if s.get("step") == step]
    if len(found) != 1:
        raise LedgerError(f"{rec['run_id']} has {len(found)} save lines of step {step} (1 expected)")
    return found[0]


def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("role") == ROLE and rec.get("todo") == TODO:
            out.append(rec)
    return out


def valid(ledger_dir):
    return [r for r in load_all(ledger_dir) if not SL.is_invalid(r)]


def parents_checked(ledger_dir, manifest):
    """[(point, parent ledger, save line)] after the checks of the parents, their saves and the manifest; LedgerError
    with the reasons otherwise. Returns the lines to print as well."""
    lines, out = [], []
    manifest_sha = sha256_file(manifest)
    for pt in POINTS:
        rec = GL.parent_of(ledger_dir, pt["parent_job_id"])
        why = [text for text, bad in (
            (f"run_id {rec.get('run_id')}, {pt['parent_run_id']} expected", rec.get("run_id") != pt["parent_run_id"]),
            (f"batch {rec.get('batch_tokens')} and K {rec.get('train_steps')}, {pt['batch_tokens']} and "
             f"{pt['train_steps']} expected", (rec.get("batch_tokens"), rec.get("train_steps"))
             != (pt["batch_tokens"], pt["train_steps"])),
            (f"status {rec.get('status')!r}, not complete", rec.get("status") != "complete"),
            ("it is marked invalid", SL.is_invalid(rec)),
            ("is_round1 is not true (not the first run of its batch)", rec.get("is_round1") is not True),
            (f"hparams_match {rec.get('hparams_match')!r}, not true", rec.get("hparams_match") is not True),
        ) if bad]
        if why:
            raise LedgerError(f"the parent of {pt['name']} ({pt['parent_run_id']}) cannot be measured: "
                              f"{'; '.join(why)}")
        if manifest_sha != rec.get("manifest_sha256") or manifest_sha != rec.get("data_manifest_hash"):
            raise LedgerError(f"the manifest {manifest} has SHA-256 {manifest_sha}, the parent {rec['run_id']}'s is "
                              f"{rec.get('manifest_sha256')}")
        line = save_line(rec, pt["step"])
        path = Path(line.get("path") or "")
        if line.get("sha256") != pt["save_sha256"]:
            raise LedgerError(f"{rec['run_id']}'s save line of step {pt['step']} says SHA-256 {line.get('sha256')}, "
                              f"spec 13-3 sec. 1 says {pt['save_sha256']}")
        if not path.is_file():
            raise LedgerError(f"{path} is missing")
        if sha256_file(path) != pt["save_sha256"]:
            raise LedgerError(f"{path}: its SHA-256 differs from spec 13-3 sec. 1 and the save line")
        lines.append(f"{pt['name']}: parent {rec['run_id']} complete, first run, hparams_match true; save of step "
                     f"{pt['step']} (j = {pt['j']}) {path} with the SHA-256 of sec. 1")
        out.append((pt, rec, line))
    hashes = {r["data_manifest_hash"] for _, r, _ in out}
    if len(hashes) != 1:
        raise LedgerError(f"the parents' data_manifest_hash differ: {sorted(hashes)}")
    lines.append(f"manifest sha256 {manifest_sha} = both parents'")
    return out, lines


def precheck(ledger_dir, manifest, retry_of_job=None):
    """Spec 13-3 sec. 5 before a check42 job makes anything; returns ([(point, parent, save line)], lines to print)."""
    parents, lines = parents_checked(ledger_dir, manifest)
    got = {rel: sha256_file(REPO / rel) for rel in CODE_SHA256}
    if got != CODE_SHA256:
        bad = sorted(rel for rel in CODE_SHA256 if got[rel] != CODE_SHA256[rel])
        raise LedgerError(f"these files differ from spec 13-3 sec. 1: {bad}")
    lines.append("training files, TODO7 probe and the modules of specs 13-1 and 13-2: sha256 = spec 13-3 sec. 1")
    same = valid(ledger_dir)
    if not retry_of_job:
        if same:
            raise LedgerError(f"valid check42 ledgers exist ({', '.join(r['run_id'] for r in same)}); a job that did "
                              "not end is retried with check42_submit.sh retry <jobid>")
        lines.append("no valid check42 ledger")
        return parents, lines
    last = max(same, key=lambda r: int(r["job_id"])) if same else None
    if last is None or last["job_id"] != str(retry_of_job):
        raise LedgerError(f"job {retry_of_job} is not the latest valid check42 job "
                          f"({last['run_id'] if last else 'there is none'}); nothing to retry")
    if last["status"] not in RETRYABLE:
        raise LedgerError(f"{last['run_id']} has status {last['status']}: only a job that did not end (time limit, "
                          "node failure) is retried, never a stopped or complete one")
    lines.append(f"retry of {last['run_id']} (status {last['status']})")
    return parents, lines


# ----------------------------------------------------------------------------- start, finish, note

def start_record(ledger_dir, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze, work_dir, host,
                 retry_of_job=None, gpu_memory_total=None, gpu_driver=None):
    if cap_h != CAP_H:
        raise LedgerError(f"the time limit is {CAP_H} h (spec 13-3 sec. 6), not {cap_h}")
    parents, _ = precheck(ledger_dir, manifest, retry_of_job)
    rid = run_id(job_id)
    retry_of = None
    if retry_of_job:
        earlier = [r for r in load_all(ledger_dir) if r["job_id"] == str(retry_of_job)]
        retry_of = earlier[0]["run_id"] if earlier else None
    work_dir = Path(work_dir)
    digest = code_digest()
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE, method=METHOD,
        horizon_ot=",".join(f"sweep_K{pt['train_steps']}" for pt in POINTS),
        global_sequences=PROBE_SEQUENCES, tokens_per_update=PROBE_TOKENS, seed_role="probe", seed="torch_default",
        model_parameters=SL.MODEL_PARAMETERS, planned_tokens=PROBE_TOKENS * len(POINTS), gpu_model=gpu_model,
        gpu_count=1, estimated_gpu_hours=ESTIMATED_GPU_HOURS, hard_gpu_hour_cap=cap_h,
        data_manifest_hash=parents[0][1]["data_manifest_hash"], optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT, todo=TODO,
        parents=[dict(point=pt["name"], run_id=rec["run_id"], job_id=rec["job_id"], batch_tokens=rec["batch_tokens"],
                      train_steps=rec["train_steps"], step=pt["step"], j=pt["j"]) for pt, rec, _ in parents],
        steps=[pt["step"] for pt in POINTS],
        parent_checkpoint=[str(line["path"]) for _, _, line in parents],
        ckpt_sha256={str(pt["step"]): line["sha256"] for pt, _, line in parents},
        code_sha256=code_files(), manifest_sha256=sha256_file(manifest), data_manifest_path=str(manifest),
        data_region=None, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
        software=versions, torch=versions.get("torch") if isinstance(versions, dict) else None, gpu=gpu_model,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver, host=host, hostname=host, cap_h=cap_h,
        job_id=str(job_id), retry_of=retry_of, retry_of_job=str(retry_of_job) if retry_of_job else None,
        work_dir=str(work_dir), results_dir=str(work_dir / RESULTS), analysis_dir=str(work_dir / ANALYSIS_DIR),
        artifact_paths=[], status="running", status_note=None, start_time=now_text(), start_epoch=time.time(),
        end_time=None, elapsed_s=None, probe_exit_code=None, stopped_cap=None, points=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        wandb_run_name=rid, wandb_group=GROUP, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def point_summary(p):
    t7 = p.get("todo7_check") or {}
    return dict(point=p.get("point"), step=p.get("step"), j=p.get("j"), val_loss=p.get("val_loss"),
                todo7_max_rel_diff=max((t7.get("rel_diff") or {}).values(), default=None),
                total_seconds=(p.get("seconds") or {}).get("total"),
                max_memory_allocated_bytes=p.get("max_memory_allocated_bytes"))


def finish(path, probe_exit, stopped_cap):
    """Write the end of the job whose ledger is path; returns (run_id, status)."""
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rec['run_id']} has status {rec['status']}, not running; it is not changed")
    res = Path(rec["results_dir"])
    files = sorted(res.glob("point_step*.json")) if res.is_dir() else []
    points, bad = [], []
    for f in files:
        try:
            points.append(json.loads(f.read_text()))
        except (OSError, ValueError) as e:
            bad.append(f"{f.name}: {e}")
    stopped = None
    if (res / "stopped.json").is_file():
        try:
            stopped = json.loads((res / "stopped.json").read_text()).get("reason")
        except (OSError, ValueError) as e:
            stopped = f"stopped.json cannot be read: {e}"
    got = sorted(p.get("step") for p in points)
    note = None
    if stopped_cap:
        status, note = "timeout", f"stopped by the time limit after steps {got}"
    elif stopped is not None:
        status, note = "stopped", f"stop condition: {stopped}"
    elif bad:
        status, note = "failed", f"point files cannot be read: {bad}"
    elif got != sorted(rec["steps"]):
        status, note = "failed", f"points of steps {got}, {sorted(rec['steps'])} expected; probe exit {probe_exit}"
    elif probe_exit == 0:
        status = "complete"
    else:
        status, note = "failed", f"probe exit {probe_exit}"
    if points:
        rec["data_region"] = points[0].get("data_region")
    order = {pt["step"]: k for k, pt in enumerate(POINTS)}
    mem_max, mem_samples, mem_note = gpu_memory(Path(rec["work_dir"]))
    end = time.time()
    rec.update(status=status, status_note=note, end_time=now_text(), elapsed_s=end - rec["start_epoch"],
               probe_exit_code=probe_exit, stopped_cap=stopped_cap,
               points=[point_summary(p) for p in sorted(points, key=lambda p: order.get(p.get("step"), 99))],
               artifact_paths=[str(f) for f in files] + ([str(res / "stopped.json")] if stopped is not None else []),
               gpu_memory_used_max_mib=mem_max, gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
    check_required(rec)
    write_ledger(path, rec)
    return rec["run_id"], status


def add_note(path, text):
    """A line added to status_note after finish (the status is not changed)."""
    if not text or not text.strip():
        raise LedgerError("--text must say what is noted")
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rec['run_id']} is still running; finish it first")
    rec["status_note"] = text if not rec.get("status_note") else f"{rec['status_note']}; {text}"
    write_ledger(path, rec)
    return rec["status_note"]


# ----------------------------------------------------------------------------- invalidate

def invalidate(ledger_dir, job, reason):
    """Mark the check42 ledger of the job invalid (as TODO7's invalidate, which is not changed)."""
    job = str(job)
    if not re.fullmatch(r"[0-9]+", job):
        raise LedgerError(f"--job must be a job id, not {job!r}")
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the job cannot be used")
    found = [(p, read_ledger(p)) for p in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json"))]
    found = [(p, r) for p, r in found if r.get("experiment") == EXPERIMENT and r.get("job_id") == job]
    if not found:
        raise LedgerError(f"no check42 ledger of job {job} in {ledger_dir}; nothing is written")
    done = [r["run_id"] for _, r in found if "invalid" in r]
    if done:
        raise LedgerError(f"already marked: {', '.join(done)}; nothing is written")
    when = now_text()
    for path, rec in found:
        # as read, plus three keys at its end: write_ledger would recompute nonfinite_fields
        rec.update(invalid=True, invalid_reason=reason, invalidated_at=when)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "x") as f:
            f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        print(f"invalid: {path}")
    return [p for p, _ in found], SL.add_wandb_tag([r["run_id"] for _, r in found])


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("precheck")
    st = sub.add_parser("start")
    for p in (pc, st):
        p.add_argument("--manifest", required=True)
        p.add_argument("--retry-of-job", default="")
        p.add_argument("--ledger-dir", required=True)
    for name in ("--job-id", "--commit", "--gpu-model", "--versions", "--pip-freeze", "--work-dir", "--host"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    st.add_argument("--gpu-memory", default="")
    st.add_argument("--gpu-driver", default="")
    fi = sub.add_parser("finish")
    fi.add_argument("--run-id", required=True)
    fi.add_argument("--ledger-dir", required=True)
    fi.add_argument("--probe-exit", required=True, type=int)
    fi.add_argument("--stopped-cap", action="store_true")
    no = sub.add_parser("note")
    no.add_argument("--run-id", required=True)
    no.add_argument("--ledger-dir", required=True)
    no.add_argument("--text", required=True)
    sub.add_parser("cap-h")
    rid = sub.add_parser("run-id")
    rid.add_argument("--job-id", required=True)
    inv = sub.add_parser("invalidate")
    inv.add_argument("--job", required=True)
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "precheck":
            _, lines = precheck(args.ledger_dir, args.manifest, args.retry_of_job or None)
            print("\n".join(lines))
        elif args.cmd == "start":
            rec = start_record(args.ledger_dir, args.job_id, args.commit, args.gpu_model, args.cap_h, args.manifest,
                               parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host,
                               args.retry_of_job or None, args.gpu_memory or None, args.gpu_driver or None)
            print(f"ledger {SL.start(args.ledger_dir, rec)}")
        elif args.cmd in ("finish", "note"):
            if not RUN_ID.match(args.run_id):
                raise LedgerError(f"{args.run_id} is not a check42 run_id")
            path = Path(args.ledger_dir) / f"{args.run_id}.json"
            if args.cmd == "finish":
                rid, status = finish(path, args.probe_exit, args.stopped_cap)
                print(f"run {rid} {status}")
            else:
                print(f"status_note: {add_note(path, args.text)}")
        elif args.cmd == "cap-h":
            print(CAP_H)
        elif args.cmd == "run-id":
            print(run_id(args.job_id))
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.job, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
