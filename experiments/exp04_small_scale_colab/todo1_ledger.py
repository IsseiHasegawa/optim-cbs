"""Records of the exp04 TODO1 trials (spec 17-1 sec. 8). Standard library only.

    python todo1_ledger.py classify --run-id <run_id> [--evidence <file>] [--drive <dir>]

A trial's record (its ledger) is <work dir>/ledger.json on the Colab disk and <drive>/<run_id>/ledger.json on Google
Drive. todo1_run.py makes it with status running before torchrun starts, and its supervisor closes it with one status
(the first rule that holds, spec sec. 8): tool_error, stopped_by_user, stopped_cap, nonfinite, memcheck_stopped,
complete, oom, exception. A closed record never replaces a Drive record that is no longer running: it is written next
to it as ledger.late_finish.json. Files are strict JSON (NaN and +-inf become null, listed in nonfinite_fields); the
19 required fields (protocol sec. 13.2, scripts/train.py REQUIRED_AT_START) are never changed after the start.

classify closes a Drive record left running (todo1.md revisions 4 and 6). From the runtime that started the trial: it
refuses while the supervisor or torchrun lives, else the status is tool_error. From another runtime: interrupted if
the last heartbeat (or the start, without one) is more than 600 s old, stopped_by_user instead if a stop request was
accepted; refused if it is not that old.
"""
import argparse
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402

sys.path.insert(0, str(K.REPO / "scripts"))
import track3_log  # noqa: E402

REQUIRED_AT_START = (
    "run_id", "protocol_revision", "role", "method", "horizon_ot", "global_sequences", "tokens_per_update",
    "seed_role", "seed", "model_parameters", "planned_tokens", "gpu_model", "gpu_count", "estimated_gpu_hours",
    "hard_gpu_hour_cap", "data_manifest_hash", "optimizer_config_hash", "lr_schedule_hash", "experiment",
)
TOKENS_PER_UPDATE, GLOBAL_SEQUENCES, MODEL_PARAMETERS = 524288, 512, 162_354_816
ESTIMATED_GPU_HOURS, HARD_GPU_HOUR_CAP = 3.0, 6.0
# Any of these ends TODO1 with no verdict, and no later trial starts (todo1.md revision 6)
STOP_AND_ASK = ("oom", "nonfinite", "exception", "tool_error", "stopped_by_user", "stopped_cap")
STATUSES = ("running", "interrupted", "complete", "memcheck_stopped") + STOP_AND_ASK
OOM_MARKS = ("CUDA out of memory", "OutOfMemoryError")
RUNNING_LINE = re.compile(r"^Running PyTorch (\S+) compiled for CUDA (\S+) on (.+) with world_size (\d+)$")
# Copied to Drive while the trial runs and at its end (todo1.md "record"); the Track 3 logs are added by name
RUN_FILES = ("torchrun.out", "gpu_memory.csv", "supervisor.out", "started.json", "pip_freeze.txt", "env_probe.json")
# One write of a Drive record at a time in a process: a periodic copy that reads "running" must not overwrite the
# closed record written meanwhile by the end of the trial
PUSH_LOCK = threading.RLock()


def final_step(role):
    return K.MEMCHECK_STEP if role == "memcheck" else K.TRAIN_STEPS


def trial_role(rec):
    return K.parse_run_id(rec["run_id"])[0]


def new_record(*, role, attempt, retry_of, commit, probe, manifest_sha, session_id, units_before, units_before_epoch,
               work_dir, drive_dir, run_env, test_mode):
    rid = K.run_id(role, attempt)
    code_sha = K.sha256_file(K.code_path())
    now = time.time()
    rec = dict(
        run_id=rid, protocol_revision=commit, role="memcheck" if role == "memcheck" else "colab_repro",
        method="muon_track3_36", horizon_ot="track3_fixed", global_sequences=GLOBAL_SEQUENCES,
        tokens_per_update=TOKENS_PER_UPDATE, seed_role="repro", seed="torch_default",
        model_parameters=MODEL_PARAMETERS, planned_tokens=K.TRAIN_STEPS * TOKENS_PER_UPDATE,
        gpu_model=probe.get("gpu_name"), gpu_count=1, estimated_gpu_hours=ESTIMATED_GPU_HOURS,
        hard_gpu_hour_cap=HARD_GPU_HOUR_CAP, data_manifest_hash=manifest_sha, optimizer_config_hash=code_sha,
        lr_schedule_hash=code_sha, experiment=K.EXPERIMENT,
        trial_role=role, rep=0 if role == "memcheck" else int(role[1]), attempt=attempt, retry_of=retry_of,
        session_id=session_id, runtime_id=K.runtime_id(), boot_id=K.boot_id(), test_mode=test_mode,
        code_file=K.CODE_REL, code_sha256=code_sha, train_steps=K.TRAIN_STEPS, final_eval_step=final_step(role),
        env_probe=probe, pip_freeze_sha256=probe.get("pip_freeze_sha256"),
        software={k: probe.get(k) for k in K.VERSION_KEYS},
        start_time=K.iso(), start_epoch=now, units_before=units_before, units_before_epoch=units_before_epoch,
        work_dir=str(work_dir), drive_dir=str(drive_dir),
        smi_interval_s=K.SMI_MEMCHECK_S if role == "memcheck" else K.SMI_RUN_S,
        torchrun=probe.get("torchrun"), env=K.env_record(run_env),
        heartbeats=[], stop_requests_accepted=[], stop_requests_ignored=[],
        status="running", status_note=None, drive_pending=False,
        wandb_run_name=rid, wandb_group=K.GROUP, wandb_status="not_attempted", wandb_url=None,
    )
    check_required(rec)
    return rec


def check_required(rec, start=None):
    empty = [k for k in REQUIRED_AT_START if rec.get(k) is None or rec.get(k) == ""]
    if empty:
        raise K.ToolError(f"{rec.get('run_id')}: required ledger fields are empty: {empty} (CLAUDE.md 4.4)")
    if start is not None:
        changed = [k for k in REQUIRED_AT_START if rec.get(k) != start.get(k)]
        if changed:
            raise K.ToolError(f"{rec.get('run_id')}: required ledger fields changed after the start: {changed}")


# ----------------------------------------------------------------------------- logs

def complete_part(data):
    """The bytes up to the last newline: a line still being written is not read (spec sec. 7 step 5)."""
    cut = data.rfind(b"\n")
    return data[:cut + 1] if cut >= 0 else b""


def log_files(folder):
    return sorted((Path(folder) / "logs").glob("*.txt"))


def eval_steps(work):
    """The steps of the complete validation lines of the trial's logs (values are not kept: the monitor and the
    display never need them, todo1.md revision 5)."""
    steps = []
    for path in log_files(work):
        try:
            data = complete_part(path.read_bytes())
        except OSError:
            continue
        for raw in data.splitlines():
            m = track3_log.VAL_LINE.match(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
            if m:
                steps.append((int(m[1]), int(m[2])))
    return steps


def final_line_seen(work, role):
    """The last evaluation line is in the log: step 250 for the memory check, step 3,250 otherwise (complete lines
    that match VAL_LINE only)."""
    return (final_step(role), K.TRAIN_STEPS) in eval_steps(work)


def running_line(data):
    for raw in data.splitlines():
        m = RUNNING_LINE.match(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        if m:
            return dict(torch=m[1], cuda=m[2], gpu=m[3], world_size=int(m[4]))
    return None


def read_trial_log(path):
    """(Log or None, error text, Running PyTorch line) of one Track 3 log."""
    data = Path(path).read_bytes()
    try:
        return track3_log.parse(data), None, running_line(data)
    except track3_log.LogError as e:
        return None, str(e), running_line(data)


def smi_rows(path):
    """[(timestamp text, memory.used MiB)] of gpu_memory.csv, and the lines that cannot be read."""
    rows, bad = [], []
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except OSError:
        return rows, ["missing"]
    for n, line in enumerate(lines, 1):
        fields = [f.strip() for f in line.split(",")]
        try:
            if len(fields) != 4:
                raise ValueError(f"{len(fields)} fields")
            K.parse_smi_time(fields[0])
            rows.append((fields[0], int(fields[1])))
        except ValueError as e:
            bad.append(f"line {n}: {e}")
    return rows, bad


def oom_lines(work):
    path = Path(work) / "torchrun.out"
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return []
    return [x for x in text.splitlines() if any(m in x for m in OOM_MARKS)][:20]


WORKER_EXIT = re.compile(r"(exitcode\s*:\s*-?\d+.*|Signal \d+ \(SIG\w+\).*|.*ChildFailedError.*)")


def worker_reports(work):
    """torchrun's report of its worker's end (exit code, signal), best effort."""
    try:
        text = (Path(work) / "torchrun.out").read_text(errors="replace")
    except OSError:
        return []
    return [m.group(0).strip() for m in map(WORKER_EXIT.search, text.splitlines()) if m][:20]


# ----------------------------------------------------------------------------- status and finish

def status_of(*, role, tool_error, stop_kind, exit_code, logs, code_matches, oom):
    """(status, note) by the order of spec sec. 8. logs: [(path, Log or None, error)]."""
    if tool_error:
        return "tool_error", tool_error
    if stop_kind == "user":
        return "stopped_by_user", "a stop request was accepted while training ran"
    if stop_kind == "cap":
        return "stopped_cap", f"training still ran {K.CAP_S / 3600:g} h after torchrun started"
    for path, log, _ in logs:
        for trial in (log.trials if log else []):
            bad = [p for p in trial.points if p.val_loss != p.val_loss or abs(p.val_loss) == float("inf")]
            if bad:
                return "nonfinite", f"val_loss {bad[0].val_loss} at step {bad[0].step} in {Path(path).name}"
    if stop_kind == "memcheck":
        return "memcheck_stopped", f"stopped by the tool at the step {K.MEMCHECK_STEP} line"
    problems = []
    if exit_code != 0:
        problems.append(f"torchrun exit {exit_code}")
    if len(logs) != 1:
        problems.append(f"{len(logs)} Track 3 logs, 1 expected")
    else:
        _, log, err = logs[0]
        if log is None:
            problems.append(f"the log cannot be read: {err}")
        elif len(log.trials) != 1:
            problems.append(f"{len(log.trials)} trials in the log, 1 expected")
        else:
            t = log.trials[0]
            if any(p.total != K.TRAIN_STEPS for p in t.points):
                problems.append(f"a val line of another total than {K.TRAIN_STEPS}")
            if t.malformed:
                problems.append(f"malformed val_loss lines {[n for n, _ in t.malformed]}")
            try:
                if t.val(K.TRAIN_STEPS) is None:
                    problems.append(f"no val loss at step {K.TRAIN_STEPS}")
            except track3_log.LogError as e:
                problems.append(str(e))
    if code_matches is not True:
        problems.append(f"code_in_log_matches is {code_matches}")
    if not problems:
        return "complete", None
    if exit_code != 0 and oom:
        return "oom", f"{'; '.join(problems)}; torchrun.out: {oom[0]}"
    return "exception", "; ".join(problems)


def finish_fields(work, rec, *, exit_code, tool_error, stop_kind):
    """The end of a trial from its work dir (spec sec. 8 finish); the status included."""
    work = Path(work)
    paths = log_files(work)
    logs, header = [], None
    for p in paths:
        log, err, line = read_trial_log(p)
        logs.append((p, log, err))
        header = header or line
    code = K.code_path().read_bytes()
    matches = None
    if len(logs) == 1 and logs[0][1] is not None:
        matches = logs[0][1].code == code + b"\n"
    oom = oom_lines(work)
    status, note = status_of(role=trial_role(rec), tool_error=tool_error, stop_kind=stop_kind, exit_code=exit_code,
                             logs=logs, code_matches=matches, oom=oom)
    points = []
    if len(logs) == 1 and logs[0][1] is not None and logs[0][1].trials:
        points = logs[0][1].trials[0].points
    rows, bad = smi_rows(work / "gpu_memory.csv")
    mem_max = max((u for _, u in rows), default=None)
    first_max = next((t for t, u in rows if u == mem_max), None)
    last = points[-1] if points else None
    compare = None
    try:
        compare = logs[0][1].trials[0].val(K.TRAIN_STEPS) if points else None
    except track3_log.LogError:
        compare = None
    return dict(
        status=status, status_note=note, end_time=K.iso(), end_epoch=time.time(), torchrun_exit_code=exit_code,
        track3_logs=[p.name for p in paths], track3_log_sha256=K.sha256_file(paths[0]) if len(paths) == 1 else None,
        track3_log_sha256s={p.name: K.sha256_file(p) for p in paths}, code_in_log_matches=matches,
        running_pytorch=header, val_points=[[p.step, p.val_loss, p.train_time] for p in points],
        final_step=last.step if last else None, final_val_loss=last.val_loss if last else None,
        final_train_time_s=last.train_time if last else None, compare_step=K.TRAIN_STEPS, compare_val_loss=compare,
        gpu_memory_used_max_mib=mem_max, gpu_memory_max_first_at=first_max, gpu_memory_samples=len(rows),
        gpu_memory_bad_lines=bad, oom_lines=oom, worker_reports=worker_reports(work),
    )


def late_name(folder):
    name, k = "ledger.late_finish.json", 1
    while (Path(folder) / name).exists():
        k += 1
        name = f"ledger.late_finish.{k}.json"
    return name


def run_file_names(work):
    work = Path(work)
    names = [n for n in RUN_FILES if (work / n).exists()]
    names += [f"logs/{p.name}" for p in log_files(work)]
    names += [p.name for p in sorted(work.glob("stop_request*.json"))]
    return names


def copy_run_files_plain(work, drive_dir):
    """Copy the trial's files to Drive; raises on the first failure (the caller runs it in a timed thread)."""
    for n in run_file_names(work):
        K.drive_copy(Path(work) / n, Path(drive_dir) / n)


def push_ledger(rec, drive_dir, final):
    """Write the record to <drive_dir>/ledger.json if the Drive record is still running (or missing). A final record
    that meets a closed Drive record goes to ledger.late_finish.json beside it; a running copy is then dropped.
    Returns the name written (None if nothing was)."""
    drive_dir = Path(drive_dir)
    path = drive_dir / "ledger.json"
    text = K.json_text(rec)
    with PUSH_LOCK:
        current = K.read_json(path) if path.exists() else None
        if current is None or current.get("status") == "running":
            K._drive_write_once(path, text, create=False)
            return "ledger.json"
        if not final:
            return None
        name = late_name(drive_dir)
        K._drive_write_once(drive_dir / name, text, create=True)
        return name


def push_closed(rec, work, drive_dir):
    """The end of a trial to Drive: its files, then its record; up to DRIVE_TRIES tries, each in a daemon thread given
    up after DRIVE_TIMEOUT_S (spec sec. 3). Returns (ok, the record's name on Drive or the errors)."""
    errors = []
    for _ in range(K.DRIVE_TRIES):
        def both():
            copy_run_files_plain(work, drive_dir)
            return push_ledger(rec, drive_dir, final=True)
        ok, value = K.call_with_timeout(both)
        if ok:
            return True, value
        errors.append(f"{type(value).__name__}: {value}")
    return False, errors


def close_local_and_drive(work, rec):
    """Close the record on the local disk first, then copy it to Drive (spec sec. 3). Until Drive has it the local
    record says drive_pending: true, so a later command copies it again."""
    work = Path(work)
    rec["drive_pending"] = True
    K.write_local(work / "ledger.json", K.json_text(rec))
    ok, note = push_closed(dict(rec, drive_pending=False), work, rec["drive_dir"])
    rec["drive_pending"] = not ok
    rec["drive_push_note"] = note if ok else f"failed: {note}"
    K.write_local(work / "ledger.json", K.json_text(rec))
    return ok, note


def repush_pending():
    """Every command starts here (spec sec. 3): closed local records whose Drive copy failed are copied again."""
    root = K.work_root()
    if not root.is_dir() or not K.drive_mounted():
        return []
    done = []
    for path in sorted(root.glob("*/ledger.json")):
        try:
            rec = K.read_json(path)
        except (OSError, ValueError):
            continue
        if rec.get("drive_pending") and rec.get("status") != "running":
            ok, note = push_closed(dict(rec, drive_pending=False), path.parent, rec["drive_dir"])
            if ok:
                rec.update(drive_pending=False, drive_push_note=note)
                K.write_local(path, K.json_text(rec))
                done.append(rec["run_id"])
    return done


# ----------------------------------------------------------------------------- Drive views

def trials_by_role(drive):
    out = {r: [] for r in K.ROLES}
    for rid, rec in K.drive_trials(drive).items():
        role, attempt = K.parse_run_id(rid)
        out[role].append((attempt, rid, rec))
    return {r: sorted(v) for r, v in out.items()}


def r1_started(drive):
    """An r1 trial has begun: Drive holds at least one r1 ledger (user's decision 2026-12-10)."""
    return any(rec is not None for _, _, rec in trials_by_role(drive)["r1"])


def drive_log(drive, rec):
    """The Track 3 log of a trial on Drive, found by the SHA-256 its record names (never a local path)."""
    want = rec.get("track3_log_sha256")
    folder = Path(drive) / rec["run_id"]
    if not want or not folder.is_dir():
        return None
    for path in sorted(folder.rglob("*.txt")):
        if K.sha256_file(path) == want:
            return path
    return None


def write_stop_and_ask(drive, role, kind, reasons, probe=None):
    """Record a stop-and-ask found by a check before a trial (user's decision 2026-12-10, todo1.md revision 7): every
    later start refuses and the verdict gives no verdict with this reason."""
    rec = dict(role=role, kind=kind, reasons=list(reasons), env_probe=probe, at=K.iso(), epoch=time.time(),
               runtime_id=K.runtime_id(), boot_id=K.boot_id(), test_mode=K.test_mode())
    path = Path(drive) / "stop_and_ask" / f"{K.compact()}_{role}.json"
    k = 1
    while path.exists():
        k += 1
        path = path.with_name(f"{K.compact()}_{role}_{k}.json")
    K.drive_write(path, K.plain_json_text(rec), create=True)
    return path


# ----------------------------------------------------------------------------- classify

def supervisor_alive(work, run_id):
    pid_file = Path(work) / "supervisor.pid"
    if not pid_file.exists():
        return False
    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        return False
    return K.pid_alive(pid) and run_id in K.command_line(pid)


def torchrun_alive(work):
    started = Path(work) / "started.json"
    if not started.exists():
        return False
    try:
        pid = K.read_json(started).get("torchrun_pid")
    except (OSError, ValueError):
        return False
    return K.pid_alive(pid)


def last_lines(path, n=3):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return None
    return lines[-n:]


def classify(run_id, drive, evidence=None, now=None):
    """Close a Drive record left running (spec sec. 8). Returns the new status; raises ToolError to refuse."""
    now = time.time() if now is None else now
    folder = Path(drive) / run_id
    path = folder / "ledger.json"
    if not path.exists():
        raise K.ToolError(f"{path} does not exist")
    rec = K.read_json(path)
    if rec.get("status") != "running":
        raise K.ToolError(f"{run_id} has status {rec.get('status')}, not running; it is not changed")
    if rec.get("test_mode") and not K.test_mode():
        raise K.ToolError(f"{run_id} is a test record (test_mode); refused")
    current = K.runtime_id()
    if current is None:
        raise K.ToolError("this runtime has no runtime id yet: run session.py begin first (notebook cell 13b order)")
    start_record = dict(rec)
    work = Path(rec.get("work_dir") or K.work_root() / run_id)
    beats = rec.get("heartbeats") or []
    last = beats[-1]["epoch"] if beats else rec["start_epoch"]
    age = now - last
    if current == rec.get("runtime_id"):
        if supervisor_alive(work, run_id) or torchrun_alive(work):
            raise K.ToolError(f"{run_id}: its supervisor or torchrun still runs in this runtime; nothing is changed")
        rec.update(status="tool_error", status_note="classified in the runtime that started it: the supervisor and "
                   "torchrun are gone and the record was never closed (todo1.md revision 6)")
    else:
        if age <= K.STALE_S:
            raise K.ToolError(f"{run_id}: the last heartbeat is {age:.0f} s old, at most {K.STALE_S} s; it may still "
                              "run in another runtime; nothing is changed")
        accepted = rec.get("stop_requests_accepted") or []
        if accepted:
            rec.update(status="stopped_by_user", status_note="classified from another runtime; a stop request had "
                       "been accepted")
        else:
            rec.update(status="interrupted", status_note=f"classified from another runtime; the last heartbeat was "
                       f"{age:.0f} s old")
    # What Drive holds of the trial, so that a partial curve can be shown (todo1.md revision 6, transparency)
    files = {}
    for name in ("gpu_memory.csv", "torchrun.out"):
        p = folder / name
        files[name] = dict(last_lines=last_lines(p), mtime=p.stat().st_mtime if p.exists() else None)
    logs = log_files(folder)
    steps = eval_steps(folder)
    for p in logs:
        files[f"logs/{p.name}"] = dict(mtime=p.stat().st_mtime, sha256=K.sha256_file(p))
    rec["classify_evidence"] = dict(last_heartbeat=beats[-1] if beats else None, heartbeat_age_s=age,
                                    last_eval_step=steps[-1][0] if steps else None, drive_files=files)
    if len(logs) == 1:
        # The Drive copy is the only copy left; the verdict and W&B find it by this SHA-256
        rec["track3_log_sha256"] = K.sha256_file(logs[0])
        log, _, line = read_trial_log(logs[0])
        if log is not None and log.trials:
            rec["val_points"] = [[p.step, p.val_loss, p.train_time] for p in log.trials[0].points]
        rec["running_pytorch"] = line
    if evidence:
        ev = Path(evidence)
        dst = folder / "evidence" / ev.name
        K.drive_write(dst.with_suffix(dst.suffix + ".sha256"), K.sha256_file(ev) + "\n", create=True)
        ok, err = K.call_with_timeout(lambda: K.drive_copy(ev, dst))
        if not ok:
            raise K.ToolError(f"the evidence could not be copied to Drive: {err}")
        rec["classify_evidence_file"] = dict(path=str(dst.relative_to(drive)), sha256=K.sha256_file(ev))
    rec.update(classified_at=K.iso(), classified_epoch=now, classified_by_runtime_id=current,
               classified_by_boot_id=K.boot_id())
    check_required(rec, start_record)
    K.drive_write(path, K.json_text(rec))
    return rec["status"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify")
    c.add_argument("--run-id", required=True)
    c.add_argument("--evidence")
    c.add_argument("--drive")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else K.default_drive()
    try:
        K.require_drive()
        repush_pending()
        status = classify(args.run_id, drive, args.evidence)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"{args.run_id}: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
