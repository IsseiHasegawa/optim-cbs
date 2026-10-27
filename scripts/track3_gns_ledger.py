"""Ledger records of exp03 TODO7, the gradient noise scale probe of TODO8's first runs (spec 10-6 sec. 4). Standard
library only, so that the login node can read them too; scripts/track3_sweep_ledger.py is imported, not changed.

One job = one ledger, $PROJECT/ledger/runs/<run_id>.json, run_id exp03-step4-todo7_gns_muonw_B<B>_K<parent K>_j<jobid>
(+ _pilot for the pilot).
    parent     --parent-job <TODO8 job>: prints the parent's run_id, B, K, save dir and the 8 save steps
    precheck   --mode pilot|run --parent-job <job> --manifest <file> [--retry-of-job <job>]: the parent TODO8 ledger
               is complete, valid, its first run (is_round1) with hparams_match true and the manifest of the parent;
               its 8 saves exist with the SHA-256 of its save lines; the three training files have the SHA-256 of
               spec 10-6 sec. 1; no valid TODO7 ledger of the same parent and mode, unless a retry of the latest one
               that is not complete
    start      as TODO8's start: the protocol 13.2 fields filled (no null); refused if a check above fails
    finish     --probe-exit <code> [--stopped-cap]: reads <results dir>/point_step*.json and stopped.json; status
               complete (every step written, no stop; probe exit 0, or 3 = a main time above 900 s, noted), timeout
               (the time limit) or failed. The pilot's fp32 record (fp32_step*.json, not a point) only sets
               fp32_status (ok, failed or none) and fp32_note; it never changes the status
    pilot-gate the latest valid pilot: complete, its val loss within 5e-4 of the parent's final val loss (every digit
               of the TODO8 ledger), its main time at most 900 s, no stop; prints T_pilot and the run's CAP_H =
               ceil((8 x 1.3 x T_pilot + 900) / 3600) h; exit 1 with the reasons if not. fp32_status is printed,
               not judged
    cap-h      --mode pilot (1 h) or run (pilot-gate's)
    invalidate --job <jobid> --reason <text>: marks the TODO7 ledgers of the job invalid (nothing removed) and tags the
               W&B runs invalid, as TODO8's invalidate (which is not changed)
"""
import argparse
import hashlib
import json
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, gpu_memory, now_text, parse_versions, read_ledger, sha256_file, write_ledger,
)

REPO = SL.REPO
EXPERIMENT, ROLE7, GROUP7, METHOD7, TODO7 = "exp03", "step4_gns", "exp03-step4-todo7", "muonw_dang_tuned", "todo7"
MODES = ("pilot", "run")
MAX_ID = 64
PROBE, LEDGER = "scripts/track3_gns_probe.py", "scripts/track3_gns_ledger.py"
ANALYSIS = "scripts/track3_gns_analysis.py"
# Spec 10-6 sec. 1: the training files of the parent runs (scripts/track3_gns_probe.py CODE_SHA256 has the same values;
# a test checks that the two agree)
TRAINING_SHA256 = {
    "scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
}
PILOT_PARENT_JOB, PILOT_STEP = "49883652", 3250  # spec 10-6 sec. 5: the pilot is 1x's last save
PROBE_SEQUENCES, PROBE_TOKENS = 65_536, 67_108_864  # 1024 microbatches of 64 sequences of 1024 tokens
VAL_MATCH, MAIN_SECONDS = 5e-4, 900  # todo7.md
PILOT_CAP_H = 1
EXIT_SLOW = 3  # scripts/track3_gns_probe.py: a main time above 900 s, the results written
RUN_ID7 = re.compile(rf"^{GROUP7}_gns_muonw_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_j(?P<job>[0-9]+)(?P<pilot>_pilot)?$")


def run_id7(batch, steps, job, mode):
    if mode not in MODES:
        raise LedgerError(f"mode must be pilot or run, not {mode!r}")
    rid = f"{GROUP7}_gns_muonw_B{batch}_K{steps}_j{job}" + ("_pilot" if mode == "pilot" else "")
    if len(rid) > MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid


def run_cap_hours(t_pilot):
    """ceil((8 x 1.3 x T_pilot + 900) / 3600) hours (spec 10-6 sec. 5), in fractions."""
    x = (Fraction(8) * Fraction(13, 10) * Fraction(t_pilot) + 900) / 3600
    return -(-x.numerator // x.denominator)


def code_files7():
    """SHA-256 of the probe, the ledger, the analysis and the three training files (spec 10-6 sec. 4)."""
    return {rel: sha256_file(REPO / rel) for rel in (PROBE, LEDGER, ANALYSIS, *TRAINING_SHA256)}


def code_digest7():
    h = hashlib.sha256()
    for rel in (PROBE, LEDGER, ANALYSIS, *TRAINING_SHA256):
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- the parent and the checks

def parent_of(ledger_dir, parent_job):
    """The TODO8 ledger of the job (exactly one)."""
    parent_job = str(parent_job)
    if not re.fullmatch(r"[0-9]+", parent_job):
        raise LedgerError(f"the parent job must be a job id, not {parent_job!r}")
    found = [r for r in SL.load_all8(ledger_dir) if r.get("job_id") == parent_job]
    if len(found) != 1:
        raise LedgerError(f"{len(found)} TODO8 ledgers of job {parent_job} in {ledger_dir} (1 expected)")
    return found[0]


def parent_saves(rec):
    """(save dir, {step: save line}) of the parent; LedgerError unless its 8 saves are the steps of the table."""
    want = SL.tuned().save_steps(rec["train_steps"])
    saves = {s["step"]: s for s in rec.get("saves") or []}
    if sorted(saves) != want:
        raise LedgerError(f"{rec['run_id']} saved steps {sorted(saves)}, {want} expected")
    return Path(rec["save_dir"]), saves


def load_all7(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP7}_*.json")):
        rec = read_ledger(path)
        if rec.get("experiment") == EXPERIMENT and rec.get("role") == ROLE7 and rec.get("todo") == TODO7:
            out.append(rec)
    return out


def valid7(ledger_dir):
    return [r for r in load_all7(ledger_dir) if not SL.is_invalid(r)]


def precheck7(ledger_dir, mode, parent_job, manifest, retry_of_job=None):
    """Spec 10-6 sec. 4 before a TODO7 job makes anything; returns (parent ledger, lines to print)."""
    if mode not in MODES:
        raise LedgerError(f"mode must be pilot or run, not {mode!r}")
    rec = parent_of(ledger_dir, parent_job)
    why = [text for text, bad in (
        (f"status {rec.get('status')!r}, not complete", rec.get("status") != "complete"),
        ("it is marked invalid", SL.is_invalid(rec)),
        ("is_round1 is not true (not the first run of its batch)", rec.get("is_round1") is not True),
        (f"hparams_match {rec.get('hparams_match')!r}, not true", rec.get("hparams_match") is not True),
    ) if bad]
    if why:
        raise LedgerError(f"the parent {rec['run_id']} cannot be measured: {'; '.join(why)}")
    lines = [f"parent {rec['run_id']}: complete, first run, hparams_match true"]
    manifest_sha = sha256_file(manifest)
    if manifest_sha != rec.get("manifest_sha256") or manifest_sha != rec.get("data_manifest_hash"):
        raise LedgerError(f"the manifest {manifest} has SHA-256 {manifest_sha}, the parent's is "
                          f"{rec.get('manifest_sha256')}")
    lines.append(f"manifest sha256 {manifest_sha} = the parent's")
    got = {rel: sha256_file(REPO / rel) for rel in TRAINING_SHA256}
    if got != TRAINING_SHA256:
        raise LedgerError(f"the training files differ from spec 10-6 sec. 1: {got}")
    lines.append("training files sha256 = spec 10-6 sec. 1")
    save_dir, saves = parent_saves(rec)
    for step, line in sorted(saves.items()):
        path = save_dir / f"step{step:06d}.pt"
        if not path.is_file():
            raise LedgerError(f"{path} is missing")
        if sha256_file(path) != line.get("sha256"):
            raise LedgerError(f"{path}: its SHA-256 differs from the parent's save line {line.get('sha256')}")
    lines.append(f"{len(saves)} saves in {save_dir} with the SHA-256 of the save lines")
    same = [r for r in valid7(ledger_dir) if r.get("parent_job_id") == rec["job_id"] and r.get("mode") == mode]
    if not retry_of_job:
        if same:
            raise LedgerError(f"valid TODO7 ledgers of parent job {rec['job_id']}, mode {mode} exist "
                              f"({', '.join(r['run_id'] for r in same)}); a job that did not end is retried with "
                              "todo7_submit.sh retry <jobid>")
        lines.append(f"no valid TODO7 ledger of parent job {rec['job_id']}, mode {mode}")
        return rec, lines
    last = max(same, key=lambda r: int(r["job_id"])) if same else None
    if last is None or last["job_id"] != str(retry_of_job):
        raise LedgerError(f"job {retry_of_job} is not the latest valid TODO7 job of parent {rec['job_id']}, mode "
                          f"{mode} ({last['run_id'] if last else 'there is none'}); nothing to retry")
    if last["status"] == "complete":
        raise LedgerError(f"{last['run_id']} is complete; there is nothing to retry")
    lines.append(f"retry of {last['run_id']} (status {last['status']})")
    return rec, lines


def steps_of(mode, parent):
    return [PILOT_STEP] if mode == "pilot" else SL.tuned().save_steps(parent["train_steps"])


# ----------------------------------------------------------------------------- start and finish

def start_record7(ledger_dir, mode, parent_job, job_id, commit, gpu_model, cap_h, manifest, versions, pip_freeze,
                  work_dir, host, retry_of_job=None, gpu_memory_total=None, gpu_driver=None):
    parent, _ = precheck7(ledger_dir, mode, parent_job, manifest, retry_of_job)
    if mode == "pilot" and parent["job_id"] != PILOT_PARENT_JOB:
        raise LedgerError(f"the pilot's parent is job {PILOT_PARENT_JOB}, not {parent['job_id']}")
    B, K = parent["batch_tokens"], parent["train_steps"]
    rid = run_id7(B, K, job_id, mode)
    steps = steps_of(mode, parent)
    save_dir, saves = parent_saves(parent)
    retry_of = None
    if retry_of_job:
        earlier = [r for r in load_all7(ledger_dir) if r["job_id"] == str(retry_of_job)]
        retry_of = earlier[0]["run_id"] if earlier else None
    work_dir = Path(work_dir)
    digest = code_digest7()
    rec = dict(
        run_id=rid, protocol_revision=commit, role=ROLE7, method=METHOD7, horizon_ot=f"sweep_K{K}",
        global_sequences=PROBE_SEQUENCES, tokens_per_update=PROBE_TOKENS, seed_role="probe", seed="torch_default",
        model_parameters=SL.MODEL_PARAMETERS, planned_tokens=PROBE_TOKENS * len(steps), gpu_model=gpu_model,
        gpu_count=1, estimated_gpu_hours=round(len(steps) * MAIN_SECONDS / 3600, 3), hard_gpu_hour_cap=cap_h,
        data_manifest_hash=parent["data_manifest_hash"], optimizer_config_hash=digest, lr_schedule_hash=digest,
        experiment=EXPERIMENT, todo=TODO7, mode=mode,
        parent_run_id=parent["run_id"], parent_job_id=parent["job_id"], parent_batch_tokens=B,
        parent_train_steps=K, steps=steps,
        parent_checkpoint=[str(save_dir / f"step{s:06d}.pt") for s in steps],
        ckpt_sha256={str(s): saves[s]["sha256"] for s in steps},
        code_sha256=code_files7(), manifest_sha256=sha256_file(manifest), data_manifest_path=str(manifest),
        data_region=None, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
        software=versions, torch=versions.get("torch") if isinstance(versions, dict) else None, gpu=gpu_model,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver, host=host, hostname=host, cap_h=cap_h,
        job_id=str(job_id), retry_of=retry_of, retry_of_job=str(retry_of_job) if retry_of_job else None,
        work_dir=str(work_dir), results_dir=str(work_dir / "gns"), artifact_paths=[],
        status="running", status_note=None, start_time=now_text(), start_epoch=time.time(), end_time=None,
        elapsed_s=None, probe_exit_code=None, stopped_cap=None, points=None, main_seconds_max=None,
        fp32_status=None, fp32_note=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        wandb_run_name=rid, wandb_group=GROUP7, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def point_summary(p):
    m = p.get("main", {})
    return dict(step=p.get("step"), j=p.get("j"), val_loss=p.get("val_loss"), b_s1_tokens=m.get("b_s1_tokens"),
                b_simple_tokens=m.get("b_simple_tokens"), denominator_undetermined=p.get("denominator_undetermined"),
                main_seconds=(p.get("seconds") or {}).get("main"))


def fp32_record(files):
    """(fp32_status, fp32_note) of the fp32 record files (spec 10-6 revision 1): none without one, failed if one
    failed or cannot be read, else ok."""
    if not files:
        return "none", None
    status, notes = "ok", []
    for f in files:
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError) as e:
            status = "failed"
            notes.append(f"{f.name} cannot be read: {e}")
            continue
        if r.get("status") == "ok":
            notes.append(f"step {r.get('step')}: fp32 R=256 B_S1 {r.get('b_s1_tokens')} tokens (bf16 "
                         f"{r.get('bf16_b_s1_tokens')}), B_simple {r.get('b_simple_tokens')} tokens (bf16 "
                         f"{r.get('bf16_b_simple_tokens')})")
        else:
            status = "failed"
            notes.append(f"step {r.get('step')}: {r.get('status')}: {r.get('error_type')}: {r.get('error')}")
    return status, "; ".join(notes)


def finish7(path, probe_exit, stopped_cap):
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
        status, note = "failed", f"stop condition: {stopped}"
    elif bad:
        status, note = "failed", f"point files cannot be read: {bad}"
    elif got != rec["steps"]:
        status, note = "failed", f"points of steps {got}, {rec['steps']} expected; probe exit {probe_exit}"
    elif probe_exit == 0:
        status = "complete"
    elif probe_exit == EXIT_SLOW:
        status, note = "complete", f"the main time of a step is above {MAIN_SECONDS} s (probe exit {EXIT_SLOW})"
    else:
        status, note = "failed", f"probe exit {probe_exit}"
    if points:
        rec["data_region"] = points[0].get("data_region")
    fp32_files = sorted(res.glob("fp32_step*.json")) if res.is_dir() else []
    fp32_status, fp32_note = fp32_record(fp32_files)
    mem_max, mem_samples, mem_note = gpu_memory(Path(rec["work_dir"]))
    end = time.time()
    rec.update(status=status, status_note=note, end_time=now_text(), elapsed_s=end - rec["start_epoch"],
               probe_exit_code=probe_exit, stopped_cap=stopped_cap, fp32_status=fp32_status, fp32_note=fp32_note,
               points=[point_summary(p) for p in sorted(points, key=lambda p: p.get("step"))],
               main_seconds_max=max((p["seconds"]["main"] for p in points if p.get("seconds")), default=None),
               artifact_paths=[str(f) for f in files] + [str(f) for f in fp32_files]
               + ([str(res / "stopped.json")] if stopped is not None else []),
               gpu_memory_used_max_mib=mem_max, gpu_memory_samples=mem_samples, gpu_memory_note=mem_note)
    check_required(rec)
    write_ledger(path, rec)
    return rec["run_id"], status


# ----------------------------------------------------------------------------- the pilot's gate

def pilot_gate(ledger_dir):
    """(passed, lines, T_pilot, run CAP_H) of the latest valid pilot (spec 10-6 sec. 5)."""
    pilots = [r for r in valid7(ledger_dir) if r.get("mode") == "pilot"]
    if not pilots:
        return False, ["no valid pilot ledger"], None, None
    rec = max(pilots, key=lambda r: int(r["job_id"]))
    lines, ok = [f"pilot {rec['run_id']} (status {rec['status']})"], True
    lines.append(f"fp32 record (not judged): {rec.get('fp32_status') or 'not recorded'}"
                 + (f": {rec['fp32_note']}" if rec.get("fp32_note") else ""))
    if rec["status"] != "complete":
        return False, lines + [f"the pilot is not complete: {rec.get('status_note')}"], None, None
    point_files = [Path(p) for p in rec.get("artifact_paths") or [] if Path(p).name.startswith("point_step")]
    if len(point_files) != 1:
        return False, lines + [f"{len(point_files)} point files, 1 expected"], None, None
    point = json.loads(point_files[0].read_text())
    parent = parent_of(ledger_dir, rec["parent_job_id"])
    full = parent.get("final_val_loss_full")
    diff = None if full is None else point["val_loss"] - full
    if diff is None or not abs(diff) <= VAL_MATCH:
        ok = False
        lines.append(f"FAIL: val loss {point['val_loss']} vs the parent's final {full}: |diff| > {VAL_MATCH}")
    else:
        lines.append(f"val loss {point['val_loss']} vs the parent's final {full}: diff {diff:+.2e} (<= {VAL_MATCH})")
    t = point["seconds"]["main"]
    if not t <= MAIN_SECONDS:
        ok = False
        lines.append(f"FAIL: main time {t:.1f} s > {MAIN_SECONDS} s")
    else:
        lines.append(f"main time {t:.1f} s (<= {MAIN_SECONDS} s)")
    if rec.get("probe_exit_code") != 0:
        ok = False
        lines.append(f"FAIL: the probe ended with exit {rec.get('probe_exit_code')}")
    if not ok:
        return False, lines, t, None
    cap = run_cap_hours(t)
    lines.append(f"run CAP_H = ceil((8 x 1.3 x {t:.1f} + 900) / 3600) = {cap} h")
    return True, lines, t, cap


# ----------------------------------------------------------------------------- invalidate

def invalidate7(ledger_dir, job, reason):
    """Mark the TODO7 ledgers of the job invalid (as TODO8's invalidate, which is not changed)."""
    job = str(job)
    if not re.fullmatch(r"[0-9]+", job):
        raise LedgerError(f"--job must be a job id, not {job!r}")
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the job cannot be used")
    found = [(p, read_ledger(p)) for p in sorted(Path(ledger_dir).glob(f"{GROUP7}_*.json"))]
    found = [(p, r) for p, r in found if r.get("experiment") == EXPERIMENT and r.get("job_id") == job]
    if not found:
        raise LedgerError(f"no TODO7 ledger of job {job} in {ledger_dir}; nothing is written")
    done = [r["run_id"] for _, r in found if "invalid" in r]
    if done:
        raise LedgerError(f"already marked: {', '.join(done)}; nothing is written")
    when = now_text()
    for path, rec in found:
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
    pa = sub.add_parser("parent")
    pa.add_argument("--parent-job", required=True)
    pa.add_argument("--ledger-dir", required=True)
    pc = sub.add_parser("precheck")
    st = sub.add_parser("start")
    for p in (pc, st):
        p.add_argument("--mode", required=True, choices=MODES)
        p.add_argument("--parent-job", required=True)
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
    gate = sub.add_parser("pilot-gate")
    gate.add_argument("--ledger-dir", required=True)
    ch = sub.add_parser("cap-h")
    ch.add_argument("--mode", required=True, choices=MODES)
    ch.add_argument("--ledger-dir", required=True)
    inv = sub.add_parser("invalidate")
    inv.add_argument("--job", required=True)
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    rid = sub.add_parser("run-id")
    rid.add_argument("--mode", required=True, choices=MODES)
    rid.add_argument("--parent-job", required=True)
    rid.add_argument("--job-id", required=True)
    rid.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "parent":
            rec = parent_of(args.ledger_dir, args.parent_job)
            save_dir, saves = parent_saves(rec)
            print(rec["run_id"], rec["batch_tokens"], rec["train_steps"], save_dir,
                  ",".join(map(str, sorted(saves))))
        elif args.cmd == "precheck":
            _, lines = precheck7(args.ledger_dir, args.mode, args.parent_job, args.manifest,
                                 args.retry_of_job or None)
            print("\n".join(lines))
        elif args.cmd == "start":
            rec = start_record7(args.ledger_dir, args.mode, args.parent_job, args.job_id, args.commit,
                                args.gpu_model, args.cap_h, args.manifest, parse_versions(args.versions),
                                args.pip_freeze, args.work_dir, args.host, args.retry_of_job or None,
                                args.gpu_memory or None, args.gpu_driver or None)
            print(f"ledger {SL.start(args.ledger_dir, rec)}")
        elif args.cmd == "finish":
            if not RUN_ID7.match(args.run_id):
                raise LedgerError(f"{args.run_id} is not a TODO7 run_id")
            rid, status = finish7(Path(args.ledger_dir) / f"{args.run_id}.json", args.probe_exit, args.stopped_cap)
            print(f"run {rid} {status}")
        elif args.cmd == "pilot-gate":
            ok, lines, _, _ = pilot_gate(args.ledger_dir)
            print("\n".join(lines))
            return 0 if ok else 1
        elif args.cmd == "cap-h":
            if args.mode == "pilot":
                print(PILOT_CAP_H)
            else:
                ok, lines, _, cap = pilot_gate(args.ledger_dir)
                if not ok:
                    raise LedgerError("the pilot does not allow a run: " + "; ".join(lines))
                print(cap)
        elif args.cmd == "run-id":
            rec = parent_of(args.ledger_dir, args.parent_job)
            print(run_id7(rec["batch_tokens"], rec["train_steps"], args.job_id, args.mode))
        elif args.cmd == "invalidate":
            _, warnings = invalidate7(args.ledger_dir, args.job, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
